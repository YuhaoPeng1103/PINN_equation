"""Second independent 3D continuous benchmark: discontinuous step-box potentials.

1. Separable 3D cross-well on (0, 16)^3: ground state 3 * E_0(1D) verified
   against the independent 1D ball-arithmetic matching root.
2. Nonseparable asymmetric 3D quantum-dot + off-center barrier on (0, 1)^3:
   certified Schur brackets cross-checked against Zimmermann-Mertins using
   the exact tail_gram residual.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psutil
import scipy
from flint import arb, arb_mat, ctx
import flint
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import eigsh

from continuum_spectral import matching_reference, midpoint_matrix
from nnschrodinger.solver.continuum_spectral import _ball, _inertia, step_box
from nnschrodinger.solver.verified_inertia import midpoint_sparse, reduced_inertia_with_timings

ROOT = Path(__file__).resolve().parents[1]
PRECISION = 128


def _towards(value: arb, direction: float) -> float:
    return math.nextafter(float(value.lower() if direction < 0 else value.upper()), direction)


def _schur_ground_bracket(block, theta: float, vector: np.ndarray) -> dict:
    # Propose lower shift from the midpoint lowest eigenvalue of the lower envelope at theta.
    env_at_theta = block.envelope(theta, "lower")
    delta_est = float(eigsh(midpoint_sparse(env_at_theta), k=1, which="SA", tol=1e-12)[0][0])
    lo_guess = theta + delta_est
    lo_pad = 1e-8
    lo_shift = None
    lo_count = None
    for _ in range(14):
        candidate = lo_guess - lo_pad
        c = reduced_inertia_with_timings(block.envelope(candidate, "lower"))[0]
        if c is not None and c == 0:
            lo_shift, lo_count = candidate, c
            break
        lo_pad *= 4
    if lo_shift is None:
        raise ArithmeticError("failed to certify lower endpoint for ground state")

    hi_pad = 1e-12
    hi_shift = None
    hi_count = None
    for _ in range(14):
        candidate = theta + hi_pad
        c = reduced_inertia_with_timings(block.envelope(candidate, "upper"))[0]
        if c is not None and c >= 1:
            hi_shift, hi_count = candidate, c
            break
        hi_pad *= 4
    if hi_shift is None:
        raise ArithmeticError("failed to certify upper endpoint for ground state")

    return {
        "lower": lo_shift,
        "upper": hi_shift,
        "width": _towards(_ball(hi_shift) - _ball(lo_shift), math.inf),
        "count_at_lower": lo_count,
        "count_at_upper": hi_count,
    }


def _zm_ground_bracket_tail_gram(block, beta: float) -> dict:
    """Zimmermann-Mertins 1-vector lower bound + Ritz upper bound using tail_gram."""
    # Certify N(beta) >= 1 using scalar tail on the same block
    gap = block.tail_kinetic + block.potential_min - _ball(beta)
    if not gap > 0:
        raise ArithmeticError("beta exceeds tail threshold")
    lower_beta = block.envelope(beta, "lower")
    c_beta_lo, _ = reduced_inertia_with_timings(lower_beta)
    c_beta_hi, _ = reduced_inertia_with_timings(block.envelope(beta, "ritz"))
    if c_beta_lo is None or c_beta_hi is None or c_beta_lo != c_beta_hi or c_beta_lo < 1:
        raise ArithmeticError(f"failed to certify N({beta}) >= 1: lo={c_beta_lo}, hi={c_beta_hi}")

    matrix = midpoint_sparse(block.ritz)
    vals, vecs = eigsh(matrix, k=1, sigma=-200.0, which="LM", tol=1e-13)
    vec = vecs[:, 0]
    u = [_ball(v) for v in vec]
    # Residual = (A - beta) u
    res = [arb(0) for _ in u]
    for i, row in enumerate(block.envelope(beta, "ritz")):
        for j, val in row.items():
            res[i] += val * u[j]
            if i != j:
                res[j] += val * u[i]
    # Tail contribution = u^T G u
    tail_sq = arb(0)
    for i, row in enumerate(block.tail_gram):
        for j, val in row.items():
            factor = 1 if i == j else 2
            tail_sq += factor * u[i] * val * u[j]

    mass = sum(x * x for x in u)
    comp = sum(x * y for x, y in zip(u, res))
    metric = sum(y * y for y in res) + tail_sq
    if not (comp < 0 and metric > 0):
        raise ArithmeticError("ZM ground state signs not proved")
    mu_upper = comp / metric
    # Need an upper ball bound on mu = comp / metric < 0, so lambda_1 >= beta + 1 / mu_upper
    zm_lower = _towards(_ball(beta) + 1 / _ball(_towards(mu_upper, math.inf)), -math.inf)
    ritz_val = comp / mass + _ball(beta)
    ritz_upper = _towards(ritz_val, math.inf)
    return {
        "beta": beta,
        "count_at_beta": c_beta_lo,
        "lower": zm_lower,
        "upper": ritz_upper,
        "width": _towards(_ball(ritz_upper) - _ball(zm_lower), math.inf),
    }


def _matching_1d_l4() -> tuple[float, float]:
    """Ball-verified ground-state root of k*tan(k) = kappa*coth(kappa) on (-2, 2)."""
    def residual(energy: float) -> arb:
        e = _ball(energy)
        k = (2 * (e + 50)).sqrt()
        kappa = (-2 * e).sqrt()
        return k * k.tan() - kappa / kappa.tanh()

    lo, hi = -49.5, -48.8
    if not (residual(lo) < 0 and residual(hi) > 0):
        raise ArithmeticError("1D L=4 matching bracket failed")
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        val = residual(mid)
        if val < 0:
            lo = mid
        elif val > 0:
            hi = mid
        else:
            break
    return lo, hi


def run_separable_3d_well(cutoffs: tuple[int, ...] = (10, 12, 14)) -> dict:
    """Separable 3D cross-well on (0, 4)^3; ground state = 3 * E_0(1D)."""
    ref_lo, ref_hi = _matching_1d_l4()
    ref_3d_lo = 3 * ref_lo
    ref_3d_hi = 3 * ref_hi

    # Odd-parity-in-x,y,z sector (1,1,1) contains the ground state.
    boxes = [
        (-50, ((1, 3), (0, 4), (0, 4))),
        (-50, ((0, 4), (1, 3), (0, 4))),
        (-50, ((0, 4), (0, 4), (1, 3))),
    ]
    rows = []
    for cutoff in cutoffs:
        t0 = perf_counter()
        blocks = step_box(cutoff, boxes, (4, 4, 4))
        # Ground state sits in the all-odd sector (modes all odd: index 0 of blocks)
        even_sector = blocks[0]
        # Verify all other 7 sectors have count 0 at shift -146 (above ground -146.94, below excited -143.9)
        other_counts = [
            reduced_inertia_with_timings(b.envelope(-146.0, "lower"))[0]
            for b in blocks[1:]
        ]
        if any(c != 0 for c in other_counts):
            raise AssertionError(f"unexpected low states in other sectors: {other_counts}")

        matrix = midpoint_sparse(even_sector.ritz)
        vals, vecs = eigsh(matrix, k=1, sigma=-160.0, which="LM", tol=1e-13)
        bracket = _schur_ground_bracket(even_sector, float(vals[0]), vecs[:, 0])
        if not (bracket["lower"] <= ref_3d_lo and ref_3d_hi <= bracket["upper"]):
            raise AssertionError(f"3D separable bracket {bracket} missed reference [{ref_3d_lo}, {ref_3d_hi}]")
        rows.append({
            "cutoff": cutoff,
            "sector_dim": len(even_sector.modes),
            "elapsed_s": perf_counter() - t0,
            **bracket,
        })
    return {
        "reference_3d_1d_matching": {"lower": ref_3d_lo, "upper": ref_3d_hi},
        "cutoffs": rows,
    }


def run_nonseparable_3d_dot(cutoffs: tuple[int, ...] = (6, 8)) -> dict:
    """Asymmetric nonseparable 3D quantum-dot + barrier on (0, 1)^3."""
    boxes = [
        (-40, ((Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)),
               (Fraction(1, 4), Fraction(3, 4)))),
        (20, ((Fraction(1, 2), Fraction(7, 8)),
              (Fraction(1, 4), Fraction(5, 8)),
              (Fraction(1, 8), Fraction(1, 2)))),
    ]
    rows = []
    for cutoff in cutoffs:
        t0 = perf_counter()
        block, = step_box(cutoff, boxes, (1, 1, 1))
        t_asm = perf_counter() - t0
        matrix = midpoint_sparse(block.ritz)
        vals, vecs = eigsh(matrix, k=2, sigma=-40.0, which="LM", tol=1e-13)
        schur = _schur_ground_bracket(block, float(vals[0]), vecs[:, 0])
        t_schur = perf_counter() - t0

        # Independent ZM cross-check using beta between ground and first excited state
        beta = 0.5 * (float(vals[0]) + float(vals[1]))
        zm = _zm_ground_bracket_tail_gram(block, beta)
        if max(schur["lower"], zm["lower"]) > min(schur["upper"], zm["upper"]):
            raise AssertionError(f"Schur {schur} and ZM {zm} disjoint!")

        rows.append({
            "cutoff": cutoff,
            "dimension": len(block.modes),
            "assembly_s": t_asm,
            "schur_total_s": t_schur,
            "peak_rss_mib": psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
            "schur": schur,
            "zm": zm,
            "intersection": [max(schur["lower"], zm["lower"]), min(schur["upper"], zm["upper"])],
        })
    return {"cutoffs": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "continuum_spectral" / "step_box_3d.json")
    args = parser.parse_args()

    ctx.prec = PRECISION
    sep = run_separable_3d_well()
    nonsep = run_nonseparable_3d_dot()
    payload = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "flint": flint.__version__,
            "psutil": psutil.__version__,
            "precision_bits": PRECISION,
        },
        "separable_3d_well": sep,
        "nonseparable_3d_dot": nonsep,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    for r in sep["cutoffs"]:
        print(f"Sep M={r['cutoff']} (dim={r['sector_dim']}): [{r['lower']:.6f}, {r['upper']:.6f}] width={r['width']:.3e} ({r['elapsed_s']:.2f}s)")
    for r in nonsep["cutoffs"]:
        print(f"Nonsep M={r['cutoff']} (dim={r['dimension']}): Schur [{r['schur']['lower']:.6f}, {r['schur']['upper']:.6f}] width={r['schur']['width']:.3e}; ZM [{r['zm']['lower']:.6f}, {r['zm']['upper']:.6f}] width={r['zm']['width']:.3e} ({r['schur_total_s']:.2f}s)")


if __name__ == "__main__":
    main()
