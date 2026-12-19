"""Compare certified indexed brackets at common width targets on one full 3D block."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
from flint import arb, arb_mat, ctx
import flint
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import eigsh

from continuum_spectral import PAIR_TERMS, _collocation_reference, midpoint_matrix
from nnschrodinger.solver.continuum_spectral import _ball, _inertia, cosine_box
from nnschrodinger.solver.verified_inertia import midpoint_sparse, reduced_inertia

ROOT = Path(__file__).resolve().parents[1]
TERMS = {**PAIR_TERMS, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3}
INDICES = (1, 2, 3)
CUTOFFS = tuple(range(6, 13))
TARGETS = (1e-4, 1e-6, 1e-8, 1e-10)
BETA = 42.0
PRECISION = 128
SMALL_PERTURBATION = Fraction(1, 128)
NEAR_TERMS = {**PAIR_TERMS, (1, 0, 0): SMALL_PERTURBATION,
              (0, 1, 0): 2 * SMALL_PERTURBATION, (0, 0, 1): 3 * SMALL_PERTURBATION}


def _block(cutoff, terms=TERMS):
    block, = cosine_box(cutoff, terms, (1, 1, 1))
    return block


def _ritz_trials(block):
    matrix = midpoint_sparse(block.ritz)
    initial = np.random.default_rng(20261218).normal(size=matrix.shape[0])
    return eigsh(matrix, k=4, sigma=0, which="LM", v0=initial, tol=1e-13)


def _towards(value, direction):
    return math.nextafter(float(value.lower() if direction < 0 else value.upper()), direction)


def _bracket(index, lower, upper, **checks):
    if not lower < upper:
        raise ArithmeticError(f"invalid enclosure for level {index + 1}")
    return {"index": index + 1, "lower": lower, "upper": upper,
            "width": _towards(_ball(upper) - _ball(lower), math.inf), **checks}


def _schur_endpoint(block, theta, vector, index, side):
    # A first-order estimate of the envelope's zero only proposes a shift.
    potential = block.potential_min if side == "lower" else block.potential_max
    correction = sum(
        sum(float(entry.mid()) * vector[j] for j, entry in row.items())**2
        / (float(energy.mid()) + float(potential.mid()) - theta)
        for energy, row in block.coupling
    )
    direction = -1 if side == "lower" else 1
    padding = 2e-12
    for attempt in range(1, 13):
        shift = theta - correction + direction * padding
        count = reduced_inertia(block.envelope(shift, side))
        if count is not None and (count <= index if side == "lower" else count > index):
            return shift, count, attempt
        padding *= 4
    raise ArithmeticError(f"unresolved {side} endpoint for level {index + 1}")


def _schur_brackets(block, values, vectors):
    intervals = []
    for index in INDICES:
        lo, n_lo, tries_lo = _schur_endpoint(block, values[index], vectors[:, index], index, "lower")
        hi, n_hi, tries_hi = _schur_endpoint(block, values[index], vectors[:, index], index, "upper")
        intervals.append(_bracket(index, lo, hi, count_at_lower_at_most=n_lo,
                                  count_at_upper_at_least=n_hi, shift_checks=tries_lo + tries_hi))
    return intervals


def _prove_beta(terms):
    """Coarse scalar tail test, without either kinetically weighted envelope."""
    for cutoff in (4, 5, 6, 8):
        block = _block(cutoff, terms)
        gap = block.tail_kinetic + block.potential_min - _ball(BETA)
        if not gap > 0:
            continue
        ritz = block.envelope(BETA, "ritz")
        lower = [row.copy() for row in ritz]
        for _, coupling in block.coupling:
            for i, a in coupling.items():
                for j, b in coupling.items():
                    if i <= j:
                        lower[i][j] = lower[i].get(j, arb(0)) - a * b / gap
        counts = [reduced_inertia(matrix) for matrix in (ritz, lower)]
        if counts == [4, 4]:
            return {"shift": BETA, "cutoff": cutoff, "counts": counts}
    raise ArithmeticError("scalar tail test did not certify the Lehmann shift")


def _pencil_upper(a, b, index, guess):
    padding = 2e-13
    for _ in range(10):
        shift = float(guess + padding)
        shifted = [{j: a[i, j] - _ball(shift) * b[i, j] for j in range(i, a.nrows())}
                   for i in range(a.nrows())]
        count = _inertia(shifted)
        if count is not None and count > index:
            return shift
        padding *= 4
    raise ArithmeticError("unresolved small-pencil Ritz upper endpoint")


def _verified_pencil_values(a, b):
    size = a.nrows()
    if _inertia([{j: b[i, j] for j in range(i, size)} for i in range(size)]) != 0:
        raise ArithmeticError("pencil metric was not proved positive definite")
    ma, mb = (midpoint_matrix([{j: m[i, j] for j in range(i, size)} for i in range(size)])
              for m in (a, b))
    guesses = eigvalsh(ma, mb)
    return [_pencil_upper(a, b, i, guess) for i, guess in enumerate(guesses)]


def _lehmann_brackets(block, vectors):
    """Zimmermann-Mertins lower bounds + Rayleigh-Ritz upper bounds."""
    u = [[_ball(value) for value in row] for row in vectors]
    width = vectors.shape[1]
    residual = [[arb(0) for _ in range(width)] for _ in u]
    for i, row in enumerate(block.envelope(BETA, "ritz")):
        for j, value in row.items():
            for k in range(width):
                residual[i][k] += value * u[j][k]
                if i != j:
                    residual[j][k] += value * u[i][k]
    tail = arb_mat([
        [sum(entry * u[j][k] for j, entry in row.items()) for k in range(width)]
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
    return [
        _bracket(i, _towards(_ball(BETA) + 1 / _ball(mu_upper[3 - i]), -math.inf),
                 ritz_upper[i], inverse_ritz_upper=mu_upper[3 - i])
        for i in INDICES
    ]


def _memory():
    import psutil

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.rss, info.peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return info.rss, peak if sys.platform == "darwin" else peak * 1024


def _worker(method, cutoffs, *, stop=False, verify_counts=False, near=False):
    ctx.prec = PRECISION
    start_rss, _ = _memory()
    start = perf_counter()
    terms = NEAR_TERMS if near else TERMS
    beta = _prove_beta(terms) if method == "lehmann" else None
    rows = []
    for cutoff in cutoffs:
        stage_start = perf_counter()
        row = {"cutoff": cutoff, "dimension": cutoff**3}
        try:
            block = _block(cutoff, terms)
            values, vectors = _ritz_trials(block)
            brackets = (_schur_brackets(block, values, vectors) if method == "schur"
                        else _lehmann_brackets(block, vectors))
            row["enclosures"] = brackets
            row["max_width"] = max(interval["width"] for interval in brackets)
            if verify_counts:
                shifts = [25.0, 31.19245, 31.37362, 40.0]
                if near:
                    if any(a["upper"] >= b["lower"] for a, b in zip(brackets[:-1], brackets[1:])):
                        raise ArithmeticError("near-triplet brackets are not disjoint")
                    shifts[1:3] = [
                        (left["upper"] + right["lower"]) / 2
                        for left, right in zip(brackets[:-1], brackets[1:], strict=True)
                    ]
                counts = [[reduced_inertia(block.envelope(t, side)) for side in ("upper", "lower")]
                          for t in shifts]
                if counts != [[i, i] for i in (1, 2, 3, 4)]:
                    raise ArithmeticError("the replay shifts did not resolve")
                row.update({"shifts": shifts, "counts": counts})
        except (ArithmeticError, ValueError) as exc:
            row["unresolved"] = str(exc)
        row.update({"stage_seconds": perf_counter() - stage_start,
                    "elapsed_seconds": perf_counter() - start,
                    "peak_rss_bytes": _memory()[1]})
        rows.append(row)
        if stop and row.get("max_width", math.inf) <= min(TARGETS):
            break
    return {"method": method, "common_shift_certificate": beta, "start_rss_bytes": start_rss,
            "rows": rows}


def _fresh_run(method, cutoffs, *flags):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, __file__, "--worker", method, "--cutoffs", *map(str, cutoffs), *flags]
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    return json.loads(result.stdout)


def _check_overlap(a, b, reference):
    for x, y in zip(a["enclosures"], b["enclosures"], strict=True):
        assert x["index"] == y["index"]
        assert max(x["lower"], y["lower"]) <= min(x["upper"], y["upper"])
        value = reference[x["index"] - 1]
        for row in (x, y):
            assert row["lower"] - 1e-10 <= value <= row["upper"] + 1e-10


def _projection_width_floor(lehmann, largest):
    """Optimistic width floor for Liu's composite estimate over the tested cutoffs."""
    first = next(row for row in lehmann["rows"] if "enclosures" in row)
    if first["cutoff"] > largest["cutoff"]:
        return None
    ctx.prec = PRECISION
    # For N >= first["cutoff"], monotonicity bounds the standard Ritz value
    # by the upper certificate at that first cutoff. Use the largest omitted
    # kinetic threshold and grant the composite method zero potential shift.
    r = _ball(first["enclosures"][-1]["upper"])
    tau = arb.pi()**2 / 2 * ((largest["cutoff"] + 1)**2 + 2)
    ceiling = r / (1 + r / tau)
    floor = _ball(largest["enclosures"][-1]["lower"]) - ceiling
    return {"index": 4, "cutoffs": [first["cutoff"], largest["cutoff"]],
            "composite_lower_endpoint_at_most": _towards(ceiling, math.inf),
            "certificate_width_at_least": _towards(floor, -math.inf)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("schur", "lehmann"))
    parser.add_argument("--cutoffs", nargs="+", type=int, default=CUTOFFS)
    parser.add_argument("--scale-cutoffs", nargs="+", type=int, default=(8, 10, 12, 16, 20))
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--verify-counts", action="store_true")
    parser.add_argument("--near", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/continuum_spectral/benchmark.json")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args.worker, args.cutoffs, stop=args.stop,
                                 verify_counts=args.verify_counts, near=args.near), allow_nan=False))
        return
    if args.repetitions < 1 or min(*args.cutoffs, *args.scale_cutoffs) < 4:
        parser.error("use positive repetitions and cutoffs of at least four")
    methods = {method: [] for method in ("schur", "lehmann")}
    for repetition in range(args.repetitions):
        for method in (methods if repetition % 2 == 0 else reversed(methods)):
            run = _fresh_run(method, sorted(set(args.cutoffs)), "--stop")
            methods[method].append(run)
            print(method, repetition + 1, len(run["rows"]), flush=True)
    # Each scale point has its own process peak and excludes work at other cutoffs.
    scale = [_fresh_run("schur", [cutoff], "--verify-counts")["rows"][0]
             for cutoff in sorted(set(args.scale_cutoffs))]
    near_cutoff = min(16, max(args.scale_cutoffs))
    near = _fresh_run("schur", [near_cutoff], "--verify-counts", "--near")["rows"][0]
    assert "unresolved" not in near, near
    near_lehmann = _fresh_run("lehmann", [near_cutoff], "--near")
    near_reference = _collocation_reference({frequency: float(a) for frequency, a in NEAR_TERMS.items()},
                                            cutoff=20)
    _check_overlap(near, near_lehmann["rows"][0], near_reference)
    reference = _collocation_reference(TERMS, cutoff=20)
    for result in methods.values():
        for run in result:
            for row in run["rows"]:
                if "enclosures" in row:
                    _check_overlap(row, row, reference)
    last_schur = next(row for row in reversed(methods["schur"][0]["rows"]) if "enclosures" in row)
    last_lehmann = next(row for row in reversed(methods["lehmann"][0]["rows"]) if "enclosures" in row)
    for row in scale:
        assert "unresolved" not in row, row
        _check_overlap(row, last_lehmann, reference)
    _check_overlap(last_schur, last_lehmann, reference)
    report = {"targets": TARGETS, "methods": methods, "scaling": scale,
              "liu_composite_width_floor": _projection_width_floor(methods["lehmann"][0], scale[-1]),
              "near_triplet": {"perturbation": str(SMALL_PERTURBATION), "result": near,
                               "lehmann_replay": near_lehmann, "collocation_diagnostic": near_reference},
              "collocation_diagnostic": reference, "precision_bits": PRECISION,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "python_flint": flint.__version__,
                              "os": platform.platform(), "processor": platform.processor(),
                              "blas_threads": 1, "memory_metric": "process lifetime peak RSS"}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.name!a}")


if __name__ == "__main__":
    main()
