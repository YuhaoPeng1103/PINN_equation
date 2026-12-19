"""Compare Schur spectral slicing vs. Zimmermann-Mertins on pre-fixed shift counts.

Task: certify exact continuous spectral counts N(t_j) at a uniform grid of
pre-fixed shifts t_j = 15, 20, ..., 60 on the asymmetric 3D cosine cube,
returning exact window counts N(t_{j+1}) - N(t_j) with zero undecided shifts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil
import scipy
from flint import arb, arb_mat, ctx
import flint
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import eigsh

from continuum_spectral import PAIR_TERMS, midpoint_matrix
from nnschrodinger.solver.continuum_spectral import _ball, _inertia, cosine_box
from nnschrodinger.solver.verified_inertia import midpoint_sparse, reduced_inertia_with_timings

ROOT = Path(__file__).resolve().parents[1]
TERMS = {**PAIR_TERMS, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3}
SHIFTS = (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
BETA = 68.0
CUTOFFS = (6, 8, 10, 12)
PRECISION = 128


def _memory_mib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _towards(value: arb, direction: float) -> float:
    return math.nextafter(float(value.lower() if direction < 0 else value.upper()), direction)


def _schur_slice_cutoff(cutoff: int) -> dict:
    t0 = perf_counter()
    block, = cosine_box(cutoff, TERMS, (1, 1, 1))
    assembly_s = perf_counter() - t0

    stage_totals = {
        "assembly": assembly_s,
        "envelope": 0.0,
        "partition": 0.0,
        "sparse_solve": 0.0,
        "interval_residual": 0.0,
        "small_inertia": 0.0,
    }
    shift_records = []
    undecided = 0
    for shift in SHIFTS:
        t_env = perf_counter()
        try:
            env_lo = block.envelope(shift, "lower")
            env_hi = block.envelope(shift, "upper")
        except ValueError:
            stage_totals["envelope"] += perf_counter() - t_env
            undecided += 1
            shift_records.append({"shift": shift, "count": None, "reason": "tail_threshold"})
            continue
        stage_totals["envelope"] += perf_counter() - t_env

        c_lo, t_lo = reduced_inertia_with_timings(env_lo)
        c_hi, t_hi = reduced_inertia_with_timings(env_hi)
        for key in ("partition", "sparse_solve", "interval_residual", "small_inertia"):
            stage_totals[key] += t_lo[key] + t_hi[key]

        if c_lo is None or c_hi is None:
            undecided += 1
            shift_records.append({
                "shift": shift, "count": None,
                "lower_bound": c_hi, "upper_bound": c_lo,
                "reason": "pivot_unresolved",
            })
        elif c_lo != c_hi:
            undecided += 1
            shift_records.append({
                "shift": shift, "count": None,
                "lower_bound": c_hi, "upper_bound": c_lo,
                "reason": "counts_differ",
            })
        else:
            shift_records.append({
                "shift": shift, "count": c_lo,
                "lower_bound": c_hi, "upper_bound": c_lo,
                "reason": "certified",
            })

    return {
        "cutoff": cutoff,
        "dimension": len(block.modes),
        "elapsed_s": perf_counter() - t0,
        "peak_rss_mib": _memory_mib(),
        "undecided": undecided,
        "shifts": shift_records,
        "stage_timings_s": stage_totals,
    }


def _prove_beta_for_slicing(beta: float) -> tuple[int, dict]:
    for cutoff in (4, 6, 8, 10):
        block, = cosine_box(cutoff, TERMS, (1, 1, 1))
        gap = block.tail_kinetic + block.potential_min - _ball(beta)
        if not gap > 0:
            continue
        ritz = block.envelope(beta, "ritz")
        lower = [row.copy() for row in ritz]
        for _, coupling in block.coupling:
            for i, a in coupling.items():
                for j, b in coupling.items():
                    if i <= j:
                        lower[i][j] = lower[i].get(j, arb(0)) - a * b / gap
        c_ritz, _ = reduced_inertia_with_timings(ritz)
        c_lo, _ = reduced_inertia_with_timings(lower)
        if c_ritz is not None and c_ritz == c_lo:
            return c_ritz, {"shift": beta, "cutoff": cutoff, "count": c_ritz}
    raise ArithmeticError(f"scalar tail test failed to certify N({beta})")


def _pencil_upper(a: arb_mat, b: arb_mat, index: int, guess: float) -> float:
    padding = 2e-13
    for _ in range(12):
        shift = float(guess + padding)
        shifted = [{j: a[i, j] - _ball(shift) * b[i, j] for j in range(i, a.nrows())}
                   for i in range(a.nrows())]
        count = _inertia(shifted)
        if count is not None and count > index:
            return shift
        padding *= 4
    raise ArithmeticError(f"unresolved pencil upper endpoint for index {index}")


def _verified_pencil_values(a: arb_mat, b: arb_mat) -> list[float]:
    size = a.nrows()
    if _inertia([{j: b[i, j] for j in range(i, size)} for i in range(size)]) != 0:
        raise ArithmeticError("pencil metric was not proved positive definite")
    ma, mb = (midpoint_matrix([{j: m[i, j] for j in range(i, size)} for i in range(size)])
              for m in (a, b))
    guesses = eigvalsh(ma, mb)
    return [_pencil_upper(a, b, i, guess) for i, guess in enumerate(guesses)]


def _zm_slice_cutoff(cutoff: int, k_total: int) -> dict:
    t0 = perf_counter()
    block, = cosine_box(cutoff, TERMS, (1, 1, 1))
    matrix = midpoint_sparse(block.ritz)
    initial = np.random.default_rng(20261218).normal(size=matrix.shape[0])
    _, vectors = eigsh(matrix, k=k_total, sigma=0, which="LM", v0=initial, tol=1e-13)

    u = [[_ball(value) for value in row] for row in vectors]
    residual = [[arb(0) for _ in range(k_total)] for _ in u]
    for i, row in enumerate(block.envelope(BETA, "ritz")):
        for j, value in row.items():
            for k in range(k_total):
                residual[i][k] += value * u[j][k]
                if i != j:
                    residual[j][k] += value * u[i][k]
    tail = arb_mat([
        [sum(entry * u[j][k] for j, entry in row.items()) for k in range(k_total)]
        for _, row in block.coupling
    ])
    x, y = arb_mat(u), arb_mat(residual)
    compression = x.transpose() * y
    metric = y.transpose() * y + tail.transpose() * tail
    mu_upper = _verified_pencil_values(compression, metric)
    if mu_upper[-1] >= 0:
        raise ArithmeticError("not all inverse Ritz values were proved negative")
    mass = x.transpose() * x
    ritz_upper = _verified_pencil_values(compression + _ball(BETA) * mass, mass)

    brackets = [
        (_towards(_ball(BETA) + 1 / _ball(mu_upper[k_total - 1 - i]), -math.inf), ritz_upper[i])
        for i in range(k_total)
    ]

    shift_records = []
    undecided = 0
    for shift in SHIFTS:
        if shift < brackets[0][0]:
            shift_records.append({"shift": shift, "count": 0, "reason": "certified"})
            continue
        if shift > brackets[-1][1]:
            shift_records.append({"shift": shift, "count": k_total, "reason": "certified"})
            continue
        resolved = None
        for idx in range(k_total - 1):
            if brackets[idx][1] < shift < brackets[idx + 1][0]:
                resolved = idx + 1
                break
        if resolved is not None:
            shift_records.append({"shift": shift, "count": resolved, "reason": "certified"})
        else:
            undecided += 1
            shift_records.append({"shift": shift, "count": None, "reason": "shift_in_bracket"})

    return {
        "cutoff": cutoff,
        "dimension": len(block.modes),
        "elapsed_s": perf_counter() - t0,
        "peak_rss_mib": _memory_mib(),
        "undecided": undecided,
        "shifts": shift_records,
    }


def _worker(method: str) -> dict:
    ctx.prec = PRECISION
    t_total = perf_counter()
    records = []
    beta_cert = None
    k_total = None
    if method == "lehmann":
        t_beta = perf_counter()
        k_total, beta_cert = _prove_beta_for_slicing(BETA)
        beta_time = perf_counter() - t_beta
    else:
        beta_time = 0.0

    for cutoff in CUTOFFS:
        rec = _schur_slice_cutoff(cutoff) if method == "schur" else _zm_slice_cutoff(cutoff, k_total)
        records.append(rec)
        if rec["undecided"] == 0:
            break

    cumulative = beta_time + sum(r["elapsed_s"] for r in records)
    peak_mib = max(r["peak_rss_mib"] for r in records)
    return {
        "method": method,
        "beta_cert": beta_cert,
        "beta_time_s": beta_time,
        "cumulative_s": cumulative,
        "total_wall_s": perf_counter() - t_total,
        "peak_rss_mib": peak_mib,
        "attained_cutoff": records[-1]["cutoff"] if records[-1]["undecided"] == 0 else None,
        "cutoffs": records,
    }


def _fresh_run(method: str) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", method],
        capture_output=True, text=True, check=True, env=env,
    )
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("schur", "lehmann"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "continuum_spectral" / "spectral_slicing.json")
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(_worker(args.worker)))
        return

    results = {}
    for method in ("schur", "lehmann"):
        runs = [_fresh_run(method) for _ in range(args.repeats)]
        times = sorted(r["cumulative_s"] for r in runs)
        peaks = sorted(r["peak_rss_mib"] for r in runs)
        rep = runs[args.repeats // 2]
        results[method] = {
            "median_cumulative_s": times[args.repeats // 2],
            "median_peak_rss_mib": peaks[args.repeats // 2],
            "all_cumulative_s": times,
            "all_peak_rss_mib": peaks,
            "representative": rep,
        }

    # Cross-check that both methods certify identical counts at every shift.
    schur_counts = [s["count"] for s in results["schur"]["representative"]["cutoffs"][-1]["shifts"]]
    zm_counts = [s["count"] for s in results["lehmann"]["representative"]["cutoffs"][-1]["shifts"]]
    if schur_counts != zm_counts:
        raise AssertionError(f"count mismatch: schur={schur_counts} vs lehmann={zm_counts}")

    windows = [
        {"left": SHIFTS[i], "right": SHIFTS[i + 1], "count": schur_counts[i + 1] - schur_counts[i]}
        for i in range(len(SHIFTS) - 1)
    ]
    payload = {
        "shifts": list(SHIFTS),
        "beta": BETA,
        "certified_counts": schur_counts,
        "windows": windows,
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
        "methods": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    print("Schur median:", results["schur"]["median_cumulative_s"], "s,",
          results["schur"]["median_peak_rss_mib"], "MiB, cutoff=",
          results["schur"]["representative"]["attained_cutoff"])
    print("ZM    median:", results["lehmann"]["median_cumulative_s"], "s,",
          results["lehmann"]["median_peak_rss_mib"], "MiB, cutoff=",
          results["lehmann"]["representative"]["attained_cutoff"])
    print("Counts:", schur_counts)


if __name__ == "__main__":
    main()
