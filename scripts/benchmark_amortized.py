"""Matched-accuracy multi-shift benchmark for Theorem 7 (AmortizedStepBlock).

Compares head-to-head on identical W = P + Q_near subspaces:
  1. Unamortized UnifiedStepBlock (full Q_near solve + Arb multiply per shift).
  2. AmortizedStepBlock (one-time compressed (n_P + r) x (n_P + r) operators,
     microsecond r x r float64 proposal + tiny Arb certification per shift).
  3. Full-space scalar-Gram baseline on W (direct inertia on dim(W)).

Saves ``runs/continuum_spectral/amortized_results.json``.
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import ctx

from nnschrodinger.solver.amortized_schur import AmortizedStepBlock
from nnschrodinger.solver.continuum_spectral import count_bounds, step_box
from nnschrodinger.solver.residual_schur import build_unified_step_box, unified_step_count_bounds


def bench_1d_well() -> dict:
    """1D finite well: M=32 (16/sector), M_near=256 (128/sector), rank r=16."""
    boxes = [(-50, ((Fraction(7), Fraction(9)),))]
    shifts = np.linspace(-49.5, -45.0, 20).tolist()
    ref_1d = -48.981047959473

    # Build unified blocks (shared W)
    t0 = time.perf_counter()
    u_blocks = build_unified_step_box(32, 256, boxes, (16,))
    t_build = time.perf_counter() - t0

    # Unamortized per-shift timing (20 shifts)
    t0 = time.perf_counter()
    u_counts = [unified_step_count_bounds(u_blocks, s) for s in shifts]
    t_unamort = time.perf_counter() - t0
    u_per_shift = t_unamort / len(shifts)

    # Amortized setup + per-shift timing (rank=16, single anchor shift -48.5)
    t0 = time.perf_counter()
    a_blocks = [
        AmortizedStepBlock.from_unified(b, anchor_shifts=(-48.5,), rank=16)
        for b in u_blocks
    ]
    t_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    a_counts = []
    for s in shifts:
        mn, mx, unres = 0, 0, False
        for blk in a_blocks:
            cb = blk.count_bounds(s)
            mn += cb.minimum
            if cb.maximum is None:
                unres = True
            else:
                mx += cb.maximum
        a_counts.append((mn, None if unres else mx))
    t_amort_online = time.perf_counter() - t0
    a_per_shift = t_amort_online / len(shifts)

    # Check exact agreement across all 20 shifts
    agree = sum(
        1 for u, a in zip(u_counts, a_counts)
        if u.exact is not None and a[0] == a[1] and u.exact == a[0]
    )

    # Full-space scalar-Gram baseline at M=256 (128/sector)
    t0 = time.perf_counter()
    fs_blocks = step_box(256, boxes, (16,))
    t_fs_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    fs_counts = [count_bounds(fs_blocks, s) for s in shifts]
    t_fs_online = time.perf_counter() - t0
    fs_per_shift = t_fs_online / len(shifts)

    # Bracket width check for Amortized vs Unified near ground state
    def _a_cb(t: float):
        mn, mx, unres = 0, 0, False
        for blk in a_blocks:
            cb = blk.count_bounds(t)
            mn += cb.minimum
            if cb.maximum is None:
                unres = True
            else:
                mx += cb.maximum
        return mn, (None if unres else mx)

    lo, hi = -48.982, ref_1d
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        _, mx = _a_cb(mid)
        if mx is not None and mx <= 0:
            lo = mid
        else:
            hi = mid
    a_lo = lo
    lo, hi = ref_1d, -48.980
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        mn, _ = _a_cb(mid)
        if mn >= 1:
            hi = mid
        else:
            lo = mid
    a_hi = hi

    res = {
        "n_shifts": len(shifts),
        "cutoff": 32,
        "near_cutoff": 256,
        "rank": 16,
        "build_s": t_build,
        "unamort_total_s": t_unamort,
        "unamort_per_shift_s": u_per_shift,
        "amort_setup_s": t_setup,
        "amort_online_s": t_amort_online,
        "amort_per_shift_s": a_per_shift,
        "speedup_per_shift": u_per_shift / a_per_shift,
        "fullspace_build_s": t_fs_build,
        "fullspace_online_s": t_fs_online,
        "fullspace_per_shift_s": fs_per_shift,
        "speedup_vs_fullspace_per_shift": fs_per_shift / a_per_shift,
        "exact_agree_of_20": agree,
        "ground_bracket": [a_lo, a_hi, a_hi - a_lo],
        "contains_ref": a_lo <= ref_1d <= a_hi,
        "projected_100_shifts_s": {
            "unamort": t_build + 100 * u_per_shift,
            "amort": t_build + t_setup + 100 * a_per_shift,
            "fullspace": t_fs_build + 100 * fs_per_shift,
        },
    }
    print(
        f"[Amort 1D] M=32, M_near=256, r=16 | agree={agree}/20 | "
        f"bracket_w={a_hi-a_lo:.4e} ok={res['contains_ref']} | "
        f"per_shift: amort={a_per_shift*1e3:.2f}ms vs unamort={u_per_shift*1e3:.2f}ms "
        f"({res['speedup_per_shift']:.1f}x) vs fullspace={fs_per_shift*1e3:.2f}ms "
        f"({res['speedup_vs_fullspace_per_shift']:.1f}x) | setup={t_setup:.3f}s"
    )
    return res


def bench_3d_dot() -> dict:
    """3D nonseparable quantum dot: M=6 (216 modes), M_near=8 (296 near, W=512), rank r=32."""
    boxes = [
        (-40, ((Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)))),
        (20, ((Fraction(1, 2), Fraction(7, 8)),
              (Fraction(1, 4), Fraction(5, 8)),
              (Fraction(1, 8), Fraction(1, 2)))),
    ]
    shifts = [-10.5, -10.0, -9.9, -9.5, -9.0, -5.0, 0.0, 5.0, 8.0, 10.0]

    t0 = time.perf_counter()
    u_blocks = build_unified_step_box(6, 8, boxes, (1, 1, 1))
    t_build = time.perf_counter() - t0

    # Time 3 representative unamortized shifts (so total stays fast)
    t0 = time.perf_counter()
    u_sample = [unified_step_count_bounds(u_blocks, s) for s in shifts[:4]]
    u_per_shift = (time.perf_counter() - t0) / 4.0

    # Amortized setup + all 10 shifts (anchor -9.78, rank=16)
    t0 = time.perf_counter()
    a_blk = AmortizedStepBlock.from_unified(u_blocks[0], anchor_shifts=(-9.78,), rank=16)
    t_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    a_counts = [a_blk.count_bounds(s) for s in shifts]
    t_amort_online = time.perf_counter() - t0
    a_per_shift = t_amort_online / len(shifts)

    agree = sum(
        1 for u, a in zip(u_sample, a_counts[:4])
        if u.exact is not None and a.exact is not None and u.exact == a.exact
    )
    print(
        f"[Amort 3D] M=6, M_near=8 (W=512), r=16 | sample_agree={agree}/4 | "
        f"per_shift: amort={a_per_shift:.3f}s vs unamort={u_per_shift:.3f}s "
        f"({u_per_shift/a_per_shift:.2f}x) | setup={t_setup:.2f}s | "
        f"counts={[c.exact for c in a_counts]}"
    )
    return {
        "n_shifts": len(shifts),
        "cutoff": 6,
        "near_cutoff": 8,
        "rank": 16,
        "build_s": t_build,
        "unamort_per_shift_s": u_per_shift,
        "amort_setup_s": t_setup,
        "amort_online_s": t_amort_online,
        "amort_per_shift_s": a_per_shift,
        "speedup_per_shift": u_per_shift / a_per_shift,
        "sample_agree_of_4": agree,
        "counts": [[c.minimum, c.maximum] for c in a_counts],
    }


def main() -> None:
    ctx.prec = 128
    out = {
        "precision_bits": 128,
        "well_1d": bench_1d_well(),
        "dot_3d": bench_3d_dot(),
    }
    path = Path("runs/continuum_spectral/amortized_results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
