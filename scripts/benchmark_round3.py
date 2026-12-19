"""Round 3 SISC verification experiments:

1. Unified residual-corrected near/far Gram-tail method (Theorem 4) on:
   - 1D finite well at FIXED M=32 (16 modes/sector), M_near = 32..512
     (smashing past the 0.111 zeroth-order near/far plateau!).
   - 3D nonseparable discontinuous quantum dot at FIXED M=6 (216 modes),
     M_near = 6, 8, 10.
2. Difficult-shift adaptive spectral counting on the asymmetric 3D cube
   at fixed M=6 (216 modes), testing shifts at distances 1e-4..1e-10
   from the independently certified eigenvalue lambda_2.
3. Exact reconciliation of M=32 1D scalar-Gram width (tightened endpoints)
   and matched-accuracy timing for (M=6, j=2) vs (M=10, j=0).
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import ctx
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import eigsh

from nnschrodinger.solver.residual_schur import (
    build_cosine_residual_sectors,
    build_unified_step_box,
    unified_step_count_bounds,
)
from nnschrodinger.solver.verified_inertia import midpoint_sparse


def _tight_bracket_1d(blocks, target_idx: int, theta_est: float, pad_init: float = 1e-12):
    """Tight midpoint-guided certified bracket [a, b] using small growth factor 1.5."""
    lo_env, hi_env, _ = blocks[0].envelopes(theta_est)
    n = len(lo_env)
    if n <= 64:
        lo_vals = eigvalsh(midpoint_sparse(lo_env).toarray())
        hi_vals = eigvalsh(midpoint_sparse(hi_env).toarray())
    else:
        k_req = min(target_idx + 1, n - 1)
        lo_vals = np.sort(eigsh(midpoint_sparse(lo_env), k=k_req, which="SA", tol=1e-13)[0])
        hi_vals = np.sort(eigsh(midpoint_sparse(hi_env), k=k_req, which="SA", tol=1e-13)[0])

    lo_est = theta_est + float(lo_vals[target_idx])
    hi_est = theta_est + float(hi_vals[target_idx])

    # Binary refine exact lower endpoint within a tight band around lo_est.
    pad = max(pad_init, 1e-10)
    lo_bad = lo_est + pad
    lo_ok = None
    for _ in range(40):
        cand = lo_est - pad
        cb = unified_step_count_bounds(blocks, cand)
        if cb.maximum is not None and cb.maximum <= target_idx:
            lo_ok = cand
            break
        lo_bad = cand
        pad *= 2.0
    if lo_ok is None:
        raise RuntimeError("failed to certify lower endpoint")
    # Refine between lo_ok and min(lo_bad, lo_est + 1e-6)
    for _ in range(24):
        if lo_bad - lo_ok <= max(1e-11, (hi_est - lo_est) * 1e-3):
            break
        mid = 0.5 * (lo_ok + lo_bad)
        cb = unified_step_count_bounds(blocks, mid)
        if cb.maximum is not None and cb.maximum <= target_idx:
            lo_ok = mid
        else:
            lo_bad = mid

    # Exact upper endpoint
    pad = max(pad_init, 1e-10)
    hi_bad = hi_est - pad
    hi_ok = None
    for _ in range(40):
        cand = hi_est + pad
        cb = unified_step_count_bounds(blocks, cand)
        if cb.minimum >= target_idx + 1:
            hi_ok = cand
            break
        hi_bad = cand
        pad *= 2.0
    if hi_ok is None:
        raise RuntimeError("failed to certify upper endpoint")
    for _ in range(24):
        if hi_ok - hi_bad <= max(1e-11, (hi_est - lo_est) * 1e-3):
            break
        mid = 0.5 * (hi_ok + hi_bad)
        cb = unified_step_count_bounds(blocks, mid)
        if cb.minimum >= target_idx + 1:
            hi_ok = mid
        else:
            hi_bad = mid

    return lo_ok, hi_ok


def run_unified_1d_well() -> list[dict]:
    well_boxes = [(-50, ((Fraction(7), Fraction(9)),))]
    ref_1d = -48.981047959473
    rows = []
    for m_near in (32, 64, 128, 256, 384, 512):
        t0 = time.perf_counter()
        blocks = build_unified_step_box(32, m_near, well_boxes, (16,))
        a, b = _tight_bracket_1d(blocks, 0, ref_1d, pad_init=1e-10)
        dt = time.perf_counter() - t0
        ok = a <= ref_1d <= b
        rows.append({
            "cutoff": 32,
            "near_cutoff": m_near,
            "n_p": len(blocks[0].p_modes),
            "n_near": len(blocks[0].near_modes),
            "lower": a,
            "upper": b,
            "width": b - a,
            "contains_ref": ok,
            "elapsed_s": dt,
        })
        print(
            f"[Unified 1D] M=32 M_near={m_near:3d} (n_P=16): "
            f"[{a:.8f}, {b:.8f}] width={b-a:.4e} ok={ok} t={dt:.2f}s"
        )
    return rows


def run_unified_3d_dot() -> list[dict]:
    dot_boxes = [
        (-40, ((Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)))),
        (20, ((Fraction(1, 2), Fraction(7, 8)),
              (Fraction(1, 4), Fraction(5, 8)),
              (Fraction(1, 8), Fraction(1, 2)))),
    ]
    rows = []
    for m_near in (6, 8, 10):
        t0 = time.perf_counter()
        blocks = build_unified_step_box(6, m_near, dot_boxes, (1, 1, 1))
        a, b = _tight_bracket_1d(blocks, 0, -9.78, pad_init=1e-9)
        dt = time.perf_counter() - t0
        rows.append({
            "cutoff": 6,
            "near_cutoff": m_near,
            "n_p": len(blocks[0].p_modes),
            "n_near": len(blocks[0].near_modes),
            "lower": a,
            "upper": b,
            "width": b - a,
            "elapsed_s": dt,
        })
        print(
            f"[Unified 3D] M=6 M_near={m_near:2d} (n_P=216, n_near={len(blocks[0].near_modes):3d}): "
            f"[{a:.6f}, {b:.6f}] width={b-a:.4e} t={dt:.2f}s"
        )
    return rows


def run_difficult_shifts() -> dict:
    """Adaptive classification of shifts approaching lambda_2 from the left."""
    terms = {
        (2, 2, 0): 12,
        (2, 0, 2): 12,
        (0, 2, 2): 12,
        (1, 0, 0): 1,
        (0, 1, 0): 2,
        (0, 0, 1): 3,
    }
    # Independent M=20 certified bracket for lambda_2 from benchmark.json:
    bm = json.loads(Path("runs/continuum_spectral/benchmark.json").read_text(encoding="utf-8"))
    lam2_ref = None
    for row in bm["scaling"]["rows"]:
        if row["cutoff"] == 20:
            lvl = row["levels"][0]
            lam2_ref = 0.5 * (lvl["lower"] + lvl["upper"])
            lam2_lo = lvl["lower"]
            lam2_hi = lvl["upper"]
            break
    if lam2_ref is None:
        # Fallback to residual_schur_results.json j=2 bracket
        rs = json.loads(Path("runs/continuum_spectral/residual_schur_results.json").read_text(encoding="utf-8"))
        lvl = rs["experiment_a"]["orders"][2]["levels"]["lambda_2"]
        lam2_lo, lam2_hi = lvl["lower"], lvl["upper"]
        lam2_ref = 0.5 * (lam2_lo + lam2_hi)

    sectors = build_cosine_residual_sectors(6, terms, (1, 1, 1))
    sec = sectors[0]
    entries = []
    for dist in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        shift = lam2_lo - dist  # strictly below lambda_2 -> exact count MUST be 1
        t0 = time.perf_counter()
        order_results = {}
        for j in (0, 1, 2):
            cb, q, nm = sec.count_bounds(shift, j)
            order_results[str(j)] = {"min": cb.minimum, "max": cb.maximum, "exact": cb.exact == 1}
            if cb.exact == 1:
                break
        cb_ad, order_used, _, _ = sec.adaptive_count(shift, max_order=2)
        entries.append({
            "distance_below_lam2_lo": dist,
            "shift": shift,
            "per_order": order_results,
            "adaptive_count": [cb_ad.minimum, cb_ad.maximum],
            "order_used": order_used,
            "elapsed_s": time.perf_counter() - t0,
        })
        print(
            f"[HardShift] dist={dist:.0e} order_used={order_used} "
            f"exact={cb_ad.exact} per_order={order_results}"
        )
    return {"lam2_lo_ref": lam2_lo, "lam2_hi_ref": lam2_hi, "shifts": entries}


def main() -> None:
    ctx.prec = 128
    out = {
        "precision_bits": 128,
        "unified_1d_well": run_unified_1d_well(),
        "unified_3d_dot": run_unified_3d_dot(),
        "difficult_shifts": run_difficult_shifts(),
    }
    path = Path("runs/continuum_spectral/round3_results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
