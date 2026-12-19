"""Benchmark residual-corrected Schur hierarchy and near/far Gram-tail bounds.

Generates ``runs/continuum_spectral/residual_schur_results.json`` with:
  A. Fixed-M=6 hierarchy (j=0,1,2) on the asymmetric 3D cube (216 modes).
  B. Cutoff scaling (M=4,6,8) on the symmetric 3D triplet sector (j=0,1,2).
  C. Near/far weighted Gram tail on 1D finite well (M=32, M_near=32..128)
     and 3D nonseparable discontinuous quantum dot (M=6, M_near=6,8,10).
  D. Adaptive fixed-M multi-shift spectral slicing on the asymmetric cube.
"""

from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from pathlib import Path

from flint import ctx

from nnschrodinger.solver.residual_schur import (
    build_cosine_residual_sectors,
    build_near_far_step_box,
    near_far_count_bounds,
    residual_count_bounds,
)


def _smart_bracket(envelope_fn, count_fn, level_idx: int, theta_est: float, pad_init: float = 1e-12):
    """Propose tight certified [a, b] around 0-based eigenvalue ``level_idx`` using midpoint shifts.

    Uses the floating-point midpoint eigenvalue of ``S_lo(theta)`` and ``S_hi(theta)``
    to propose candidate shifts, then certifies strictly via Arb ``count_fn``.
    """
    from scipy.sparse.linalg import eigsh
    from nnschrodinger.solver.verified_inertia import midpoint_sparse

    lo_env, hi_env = envelope_fn(theta_est)
    # Estimate shift directly from the k-th eigenvalue (0-based) of S_lo(theta) and S_hi(theta).
    n = len(lo_env)
    k_req = min(level_idx + 1, n - 1)
    if n <= 32:
        import numpy as np
        from scipy.linalg import eigvalsh
        lo_vals = eigvalsh(midpoint_sparse(lo_env).toarray())
        hi_vals = eigvalsh(midpoint_sparse(hi_env).toarray())
    else:
        lo_vals = eigsh(midpoint_sparse(lo_env), k=k_req, which="SA", tol=1e-13)[0]
        hi_vals = eigsh(midpoint_sparse(hi_env), k=k_req, which="SA", tol=1e-13)[0]
        lo_vals.sort()
        hi_vals.sort()

    lo_est = theta_est + float(lo_vals[level_idx])
    hi_est = theta_est + float(hi_vals[level_idx])

    pad = max(pad_init, abs(lo_est) * 1e-13)
    lo_shift = None
    for _ in range(20):
        cand = lo_est - pad
        cb = count_fn(cand)
        if cb.maximum is not None and cb.maximum <= level_idx:
            lo_shift = cand
            break
        pad *= 4.0

    pad = max(pad_init, abs(hi_est) * 1e-13)
    hi_shift = None
    for _ in range(20):
        cand = hi_est + pad
        cb = count_fn(cand)
        if cb.minimum >= level_idx + 1:
            hi_shift = cand
            break
        pad *= 4.0

    if lo_shift is None or hi_shift is None:
        raise RuntimeError(f"failed to certify bracket for level {level_idx} near {theta_est}")
    return lo_shift, hi_shift


def _bisect_bracket(count_fn, lo: float, hi: float, before: int, after: int, tol: float):
    """Find certified [a, b] with max_count(a) <= before and min_count(b) >= after."""
    a_lo, a_hi = lo, hi
    while a_hi - a_lo > tol:
        mid = 0.5 * (a_lo + a_hi)
        cb = count_fn(mid)
        if cb.maximum is not None and cb.maximum <= before:
            a_lo = mid
        else:
            a_hi = mid
    b_lo, b_hi = a_lo, hi
    while b_hi - b_lo > tol:
        mid = 0.5 * (b_lo + b_hi)
        cb = count_fn(mid)
        if cb.minimum >= after:
            b_hi = mid
        else:
            b_lo = mid
    return a_lo, b_hi


def run_experiment_a() -> dict:
    """Fixed M=6 residual-corrected hierarchy on asymmetric 3D cube (lambda_2, lambda_3, lambda_4)."""
    terms = {
        (2, 2, 0): 12,
        (2, 0, 2): 12,
        (0, 2, 2): 12,
        (1, 0, 0): 1,
        (0, 1, 0): 2,
        (0, 0, 1): 3,
    }
    sectors = build_cosine_residual_sectors(6, terms, (1, 1, 1))
    sec = sectors[0]
    q_32 = float(sec.contraction_factor(32.0).upper())

    # Exact reference from full-block M=20 benchmark (within ~4e-12)
    targets = [
        ("lambda_2", 1, 2, 31.13339, 1e-3),
        ("lambda_3", 2, 3, 31.25151, 1e-3),
        ("lambda_4", 3, 4, 31.49572, 1e-3),
    ]

    results = []
    for order in (0, 1, 2):
        t0 = time.perf_counter()
        cb_32, _, n_modes = sec.count_bounds(32.0, order)
        sep_32 = float(sec.envelope_separation_bound(32.0, order).upper())
        levels = {}
        for name, before, after, center, _ in targets:
            a, b = _smart_bracket(
                lambda t, o=order: sec.envelopes(t, o)[:2],
                lambda t, o=order: residual_count_bounds(sectors, t, order=o),
                before,
                center,
                pad_init=1e-12,
            )
            levels[name] = {"lower": a, "upper": b, "width": b - a}
        elapsed = time.perf_counter() - t0
        results.append({
            "order": order,
            "retained_modes": len(sec.modes),
            "residual_modes": n_modes,
            "q_at_32": q_32,
            "sep_bound_at_32": sep_32,
            "count_at_32": [cb_32.minimum, cb_32.maximum],
            "levels": levels,
            "elapsed_s": elapsed,
        })
        print(
            f"[Exp A] j={order} M=6 (216 modes) res_modes={n_modes} "
            f"sep={sep_32:.3e} w(lam2)={levels['lambda_2']['width']:.3e} "
            f"w(lam4)={levels['lambda_4']['width']:.3e} t={elapsed:.2f}s"
        )
    return {"cutoff": 6, "q_at_32": q_32, "orders": results}


def run_experiment_b() -> dict:
    """Cutoff scaling M=4,6,8 on symmetric 3D cube (single odd-even-even triplet sector)."""
    terms = {(2, 2, 0): 12, (2, 0, 2): 12, (0, 2, 2): 12}
    rows = []
    for cutoff in (4, 6, 8):
        all_secs = build_cosine_residual_sectors(cutoff, terms, (1, 1, 1))
        # Select sector with parity (odd, even, even) -> first mode is (1, 2, 2)
        sec = next(s for s in all_secs if s.modes[0] == (1, 2, 2))
        for order in (0, 1, 2):
            t0 = time.perf_counter()
            sep = float(sec.envelope_separation_bound(32.0, order).upper())
            cb, q, nm = sec.count_bounds(32.0, order)
            dt = time.perf_counter() - t0
            rows.append({
                "cutoff": cutoff,
                "sector_dim": len(sec.modes),
                "order": order,
                "q_at_32": float(q.upper()),
                "residual_modes": nm,
                "sep_bound_at_32": sep,
                "count_at_32": [cb.minimum, cb.maximum],
                "elapsed_s": dt,
            })
            print(
                f"[Exp B] M={cutoff} dim={len(sec.modes)} j={order} "
                f"q={float(q.upper()):.4f} res={nm} sep={sep:.3e} t={dt:.3f}s"
            )
    # Compute empirical slopes of sep_bound vs M between M=6 and M=8 for each order
    slopes = {}
    for order in (0, 1, 2):
        s6 = next(r["sep_bound_at_32"] for r in rows if r["cutoff"] == 6 and r["order"] == order)
        s8 = next(r["sep_bound_at_32"] for r in rows if r["cutoff"] == 8 and r["order"] == order)
        slopes[str(order)] = math.log(s6 / s8) / math.log(8 / 6)
        print(f"[Exp B] slope j={order} (M=6->8): {slopes[str(order)]:.2f}")
    return {"rows": rows, "slopes_6_to_8": slopes}


def run_experiment_c() -> dict:
    """Near/far weighted Gram tail on 1D finite well and 3D discontinuous quantum dot."""
    # C1: 1D finite well on (0, 16), depth 50 on (7, 9), ground state E0 ~ -48.981047959473
    well_boxes = [(-50, ((Fraction(7), Fraction(9)),))]
    ref_1d = -48.981047959473
    c1 = []
    for m_near in (32, 64, 128, 256):
        t0 = time.perf_counter()
        blocks = build_near_far_step_box(32, m_near, well_boxes, (16,))
        a, b = _smart_bracket(
            lambda t: (blocks[0].envelope(t, "lower"), blocks[0].envelope(t, "upper")),
            lambda t: near_far_count_bounds(blocks, t),
            0,
            ref_1d,
            pad_init=1e-9,
        )
        dt = time.perf_counter() - t0
        ok = a <= ref_1d <= b
        c1.append({
            "cutoff": 32,
            "near_cutoff": m_near,
            "lower": a,
            "upper": b,
            "width": b - a,
            "contains_ref": ok,
            "elapsed_s": dt,
        })
        print(f"[Exp C1] 1D well M=32 M_near={m_near:3d}: [{a:.6f}, {b:.6f}] width={b-a:.4e} ok={ok} t={dt:.2f}s")

    # C2: 3D nonseparable quantum dot + off-center barrier on (0, 1)^3
    # Match benchmark_step_box.py potential exactly:
    dot_boxes = [
        (-40, ((Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)))),
        (20, ((Fraction(1, 2), Fraction(7, 8)),
              (Fraction(1, 4), Fraction(5, 8)),
              (Fraction(1, 8), Fraction(1, 2)))),
    ]
    c2 = []
    for m_near in (6, 8, 10):
        t0 = time.perf_counter()
        blocks = build_near_far_step_box(6, m_near, dot_boxes, (1, 1, 1))
        a, b = _smart_bracket(
            lambda t: (blocks[0].envelope(t, "lower"), blocks[0].envelope(t, "upper")),
            lambda t: near_far_count_bounds(blocks, t),
            0,
            -9.78,
            pad_init=1e-8,
        )
        dt = time.perf_counter() - t0
        c2.append({
            "cutoff": 6,
            "near_cutoff": m_near,
            "n_near_modes": len(blocks[0].near_modes),
            "lower": a,
            "upper": b,
            "width": b - a,
            "elapsed_s": dt,
        })
        print(
            f"[Exp C2] 3D dot M=6 M_near={m_near:2d} (near={len(blocks[0].near_modes):3d}): "
            f"[{a:.6f}, {b:.6f}] width={b-a:.4f} t={dt:.2f}s"
        )
    return {"well_1d": c1, "dot_3d": c2}


def run_experiment_d() -> dict:
    """Adaptive fixed-M=6 10-shift spectral slicing on asymmetric cube."""
    terms = {
        (2, 2, 0): 12,
        (2, 0, 2): 12,
        (0, 2, 2): 12,
        (1, 0, 0): 1,
        (0, 1, 0): 2,
        (0, 0, 1): 3,
    }
    t0 = time.perf_counter()
    sectors = build_cosine_residual_sectors(6, terms, (1, 1, 1))
    sec = sectors[0]
    shifts = [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0]
    entries = []
    for s in shifts:
        ts = time.perf_counter()
        cb, order_used, q, nm = sec.adaptive_count(s, max_order=2)
        entries.append({
            "shift": s,
            "count": [cb.minimum, cb.maximum],
            "order_used": order_used,
            "q": float(q.upper()),
            "residual_modes": nm,
            "elapsed_s": time.perf_counter() - ts,
        })
    total = time.perf_counter() - t0
    print(f"[Exp D] 10-shift adaptive M=6: counts={[e['count'][0] for e in entries]} orders={[e['order_used'] for e in entries]} total={total:.3f}s")
    return {"cutoff": 6, "shifts": entries, "total_s": total}


def main() -> None:
    ctx.prec = 128
    out = {
        "precision_bits": 128,
        "experiment_a": run_experiment_a(),
        "experiment_b": run_experiment_b(),
        "experiment_c": run_experiment_c(),
        "experiment_d": run_experiment_d(),
    }
    path = Path("runs/continuum_spectral/residual_schur_results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
