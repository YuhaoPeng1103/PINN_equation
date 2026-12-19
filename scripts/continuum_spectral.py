"""Reproduce verified continuous-spectrum experiments without neural retraining."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from flint import arb, ctx
import numpy as np
from scipy.fft import dst, dstn
from scipy.linalg import eigh, eigh_tridiagonal, eigvalsh
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnschrodinger.solver.continuum_spectral import (  # noqa: E402
    _ball,
    _inertia,
    cosine_box,
    count_bounds,
    finite_well,
)

PAIR_TERMS = {(2, 2, 0): 12, (2, 0, 2): 12, (0, 2, 2): 12}


def midpoint_matrix(rows) -> np.ndarray:
    matrix = np.zeros((len(rows), len(rows)))
    for j, row in enumerate(rows):
        for k, value in row.items():
            matrix[j, k] = matrix[k, j] = float(value.mid())
    return matrix


def _eigenvalue(blocks, shift, side, index):
    eigenvalues = []
    for block in blocks:
        matrix = midpoint_matrix(block.envelope(shift, side))
        keep = min(index, len(matrix) - 1)
        eigenvalues.extend(eigvalsh(matrix, subset_by_index=(0, keep)))
    return np.partition(eigenvalues, index)[index]


def _endpoint(blocks, index, ritz, side):
    """Use a floating-point root to propose a shift, then verify the real count."""
    lower = side == "lower"
    padding = 2e-11
    if side == "ritz":
        proposal = ritz
    else:
        threshold = min(float(block.tail_kinetic + block.potential_min) for block in blocks)
        right = min(ritz + 1e-9, threshold - 1e-6)
        step = 1.0
        while _eigenvalue(blocks, right - step, side, index) <= 0:
            step *= 2
        proposal = brentq(
            lambda shift: _eigenvalue(blocks, shift, side, index),
            right - step,
            right,
            xtol=5e-13,
        )
    for _ in range(12):
        shift = proposal - padding if lower else proposal + padding
        count = count_bounds(blocks, shift, ritz_upper=side == "ritz")
        proved = (
            count.maximum is not None and count.maximum <= index
            if lower else count.minimum > index
        )
        if proved:
            return shift, count.maximum if lower else count.minimum
        padding *= 4
    raise RuntimeError(f"unresolved endpoint for index {index} ({side})")


def indexed_enclosure(blocks, index, *, use_ritz=False):
    ritz = _eigenvalue(blocks, 0.0, "ritz", index)
    lower, below_lower = _endpoint(blocks, index, ritz, "lower")
    upper, below_upper = _endpoint(blocks, index, ritz, "ritz" if use_ritz else "upper")
    return {
        "index": index + 1,
        "lower": lower,
        "upper": upper,
        "width": upper - lower,
        "count_at_lower_at_most": below_lower,
        "count_at_upper_at_least": below_upper,
        "ritz_proposal": float(ritz),
    }


def _projection_lower_bounds(blocks, index, ground_ritz, target_ritz):
    """Standard and tail-refined projection bounds from Liu (2026)."""
    def verified_ritz_lower(proposal, target):
        padding = 2e-11
        for _ in range(12):
            shift = proposal - padding
            inertias = [_inertia(block.envelope(shift, "ritz")) for block in blocks]
            if None not in inertias and sum(inertias) <= target:
                return _ball(shift)
            padding *= 4
        raise RuntimeError("could not verify lower endpoint of a Ritz value")

    shift = math.nextafter(float(min(block.potential_min.lower() for block in blocks)), -math.inf)
    potential_min = _ball(shift)
    potential_max = max(block.potential_max.upper() for block in blocks)
    omitted = min(block.tail_kinetic.lower() for block in blocks)
    first = verified_ritz_lower(ground_ritz, 0) - potential_min
    target = verified_ritz_lower(target_ritz, index) - potential_min
    assert first > 0 and omitted > 0
    ratio = (potential_max - potential_min) / first
    constant = (1 + min((ratio**2).upper(), ratio.upper())) / omitted
    lower = target / (1 + constant * target) + potential_min
    # Lemma 4.5: prove an upper bound on the largest generalized eigenvalue
    # of (B*B, A-v_min I), accounting for all reflection sectors.
    gram_bounds = []
    for block in blocks:
        shifted = block.envelope(shift, "ritz")
        gram = [{} for _ in shifted]
        for _, row in block.coupling:
            for j, entry in row.items():
                for k, other in row.items():
                    if j <= k:
                        gram[j][k] = gram[j].get(k, arb(0)) + entry * other
        midpoint_max = eigvalsh(
            midpoint_matrix(gram), midpoint_matrix(shifted),
            subset_by_index=(len(shifted) - 1, len(shifted) - 1),
        )[0]
        padding = 2e-11
        for _ in range(12):
            bound = _ball(midpoint_max + padding)
            check = [{k: bound * value for k, value in row.items()} for row in shifted]
            for j, row in enumerate(gram):
                for k, value in row.items():
                    check[j][k] = check[j].get(k, arb(0)) - value
            if _inertia(check) == 0:
                gram_bounds.append(bound)
                break
            padding *= 4
        else:
            raise RuntimeError("could not prove upper bound on tail Gram quotient")
    refined_constant = (1 + max(gram_bounds) / first) / omitted
    refined = target / (1 + refined_constant * target) + potential_min
    return {
        "range_lower": math.nextafter(float(lower.lower()), -math.inf),
        "tail_refined_lower": math.nextafter(float(refined.lower()), -math.inf),
        "tail_gram_quotient_upper": _outward(max(gram_bounds)),
    }


def _sector_temple_bound(block):
    """Use the full residual and an independent lower bound for the next sector level."""
    # The second kinetic value in the infinite sector is retained on this cube.
    second_squared_index = sorted(sum(n * n for n in mode) for mode in block.modes)[1]
    second_kinetic = arb.pi()**2 * second_squared_index / 2
    assert second_kinetic < block.tail_kinetic
    beta = second_kinetic + block.potential_min
    _, vectors = eigh(midpoint_matrix(block.ritz), subset_by_index=(0, 0))
    vector = vectors[:, 0].tolist()
    norm_squared = sum(_ball(c)**2 for c in vector)
    rayleigh = block.energy(vector) / norm_squared
    shift = float(rayleigh.mid())
    # Evaluating at any real shift bounds the variance, minimized at the Rayleigh quotient.
    residual_squared = block.residual_squared(vector, shift) / norm_squared
    assert beta > rayleigh
    lower = rayleigh - residual_squared / (beta - rayleigh)
    return {"lower": math.nextafter(float(lower.lower()), -math.inf),
            "upper": _outward(rayleigh),
            "next_sector_level_lower": math.nextafter(float(beta.lower()), -math.inf)}


def _outward(value: arb) -> float:
    return math.nextafter(float(value.upper()), math.inf)


def angle_bound(blocks, coefficients, shift, window):
    """Certify a one-column trial space using the count and full L² residual."""
    left, right = window
    counts = [count_bounds(blocks, edge).exact for edge in window]
    if None in counts or counts[1] - counts[0] != 1 or not left < shift < right:
        raise ValueError("window does not isolate one state around the trial shift")
    norm_squared = sum(_ball(c)**2 for column in coefficients for c in column)
    if not norm_squared > 0:
        raise ValueError("zero trial vector")
    residual_squared = sum(
        block.residual_squared(column, shift)
        for block, column in zip(blocks, coefficients, strict=True)
    )
    # Taking the upper endpoint before sqrt also allows residuals consistent with zero.
    residual = (residual_squared / norm_squared).upper().sqrt()
    gap = _ball(right) - _ball(shift)
    if counts[0]:
        gap = min(gap, _ball(shift) - _ball(left))
    return {"window": window, "counts": counts, "residual_upper": _outward(residual),
            "sin_angle_upper": _outward(residual / gap)}


def matching_reference():
    """Independent even ground-state matching at ±1 with hard walls at ±8."""
    def matching(energy):
        k = (2 * (energy + 50)).sqrt()
        decay = (-2 * energy).sqrt()
        return k * k.tan() - decay / (7 * decay).tanh()

    energy = brentq(lambda shift: float(matching(_ball(shift))), -49.9, -48.8, xtol=1e-14)
    lo, hi = energy - 1e-12, energy + 1e-12
    assert matching(_ball(lo)) < 0 < matching(_ball(hi))
    return lo, hi


def _finite_difference_control():
    size = 4001
    h = 16 / (size - 1)
    # Integer index comparisons keep the interface-node convention explicit.
    indices = np.arange(1, size - 1)
    runs = {}
    for convention, mask in {
        "exclude_interface": abs(16 * indices - 8 * (size - 1)) < size - 1,
        "include_interface": abs(16 * indices - 8 * (size - 1)) <= size - 1,
    }.items():
        runs[convention] = float(eigh_tridiagonal(
            1 / h**2 - 50.0 * mask, np.full(size - 3, -0.5 / h**2),
            eigvals_only=True, select="i", select_range=(0, 0),
        )[0])
    return runs


def step_experiment(cutoffs):
    rows = []
    reference = matching_reference()
    for cutoff in cutoffs:
        start = perf_counter()
        blocks = finite_well(cutoff)
        row = indexed_enclosure(blocks, 0, use_ritz=True)
        assert row["lower"] <= reference[0] <= reference[1] <= row["upper"]
        rows.append({"cutoff": cutoff, **row, "elapsed_seconds": perf_counter() - start})

    trials = []
    for seed in range(3):
        path = Path(f"runs/seeds/certs5_rayleigh/finite_well_0/seed{seed}/wavefunction.npz")
        with np.load(ROOT / path) as samples:
            assert np.allclose(samples["x"], np.linspace(-8, 8, samples["x"].size), rtol=0)
            sine = dst(samples["psi"][1:-1], type=1, norm="ortho")[:max(cutoffs)]
        columns = [sine[[mode[0] - 1 for mode in block.modes]].tolist() for block in blocks]
        quotient = sum(
            block.energy(column)
            for block, column in zip(blocks, columns, strict=True)
        ) / sum(_ball(c)**2 for c in sine)
        shift = float(quotient.mid())
        trial = angle_bound(blocks, columns, shift, (-49.7, -46.5))
        lower = _ball(rows[-1]["lower"])
        gap = _ball(trial["window"][1]) - lower
        energy_angle = ((quotient - lower) / gap).upper().sqrt()
        trials.append({"seed": seed, "file": path.as_posix(), "shift": shift, **trial,
                       "energy_upper": _outward(quotient),
                       "energy_sin_angle_upper": _outward(energy_angle)})
    control = _finite_difference_control()
    assert control["include_interface"] < reference[0] < reference[1] < control["exclude_interface"]
    return {"rows": rows, "matching_reference": reference, "fd_4001": control, "neural_trials": trials}


def _collocation_reference(terms, cutoff=18):
    """Numerical cross-check by independent sampled-potential DST collocation."""
    modes = np.arange(1, cutoff + 1)
    potential = np.zeros((cutoff,) * 3)
    for frequencies, amplitude in terms.items():
        factors = [np.cos(frequency * np.pi * modes / (cutoff + 1)) for frequency in frequencies]
        a, b, c = np.ix_(*factors)
        potential += amplitude * a * b * c
    i, j, k = np.ix_(modes, modes, modes)
    kinetic = (np.pi**2 / 2) * (i**2 + j**2 + k**2)

    def action(vector):
        grid = vector.reshape(potential.shape)
        transformed = dstn(grid, type=1, norm="ortho")
        return (dstn(kinetic * transformed, type=1, norm="ortho") + potential * grid).ravel()

    dimension = cutoff**3
    initial = np.random.default_rng(414).normal(size=dimension)
    operator = LinearOperator((dimension, dimension), matvec=action, dtype=np.float64)
    return sorted(eigsh(operator, k=5, which="SA", tol=1e-13, ncv=36,
                        v0=initial, return_eigenvectors=False))


def cube_experiment(cutoffs):
    cases = []
    for split in (0, 1):
        terms = {**PAIR_TERMS, (2, 0, 0): split}
        reference = _collocation_reference(terms)
        rows = []
        indices = (0, 1) if split == 0 else (0, 1, 3)
        for cutoff in cutoffs:
            start = perf_counter()
            blocks = cosine_box(cutoff, terms, (1, 1, 1))
            enclosures = []
            for index in indices:
                interval = indexed_enclosure(blocks, index)
                ritz_upper, _ = _endpoint(blocks, index, interval["ritz_proposal"], "ritz")
                interval["ritz_upper"] = ritz_upper
                if split == 0:
                    ground_ritz = interval["ritz_proposal"] if index == 0 else enclosures[0]["ritz_proposal"]
                    interval["projection_baselines"] = _projection_lower_bounds(
                        blocks, index, ground_ritz, interval["ritz_proposal"]
                    )
                    if index == 1:
                        sector = next(
                            block for block in blocks if block.modes[0] == (2, 1, 1)
                        )
                        sector_ritz = _eigenvalue([sector], 0.0, "ritz", 0)
                        interval["sector_projection_baselines"] = _projection_lower_bounds(
                            [sector], 0, sector_ritz, sector_ritz
                        )
                        temple = _sector_temple_bound(sector)
                        assert temple["lower"] <= reference[index] <= temple["upper"]
                        interval["sector_temple"] = temple
                # Allow reference-solver roundoff when the enclosure reaches machine precision.
                assert interval["lower"] - 1e-10 <= reference[index] <= interval["upper"] + 1e-10
                enclosures.append(interval)
            rows.append({"cutoff": cutoff, "dimension": cutoff**3,
                         "max_block_dimension": max(len(block.modes) for block in blocks),
                         "enclosures": enclosures, "elapsed_seconds": perf_counter() - start})
        cluster_edges = (25.0, 40.0)
        cluster_counts = [count_bounds(blocks, edge).exact for edge in cluster_edges]
        assert cluster_counts == [1, 4]
        sector_counts = [[count_bounds([block], edge).exact for edge in cluster_edges]
                         for block in blocks]
        assert sorted(b - a for a, b in sector_counts) == [0, 0, 0, 0, 0, 1, 1, 1]
        interior_shift = 31.2
        internal_count = count_bounds(blocks, interior_shift).exact
        assert internal_count == (1 if split == 0 else 3)
        interior_sector_counts = [count_bounds([block], interior_shift).exact for block in blocks]
        if split:
            assert [
                block.modes[0] for block, (before, _), middle
                in zip(blocks, sector_counts, interior_sector_counts, strict=True)
                if middle == before + 1
            ] == [(1, 1, 2), (1, 2, 1)]
        trial_angles = []
        for block, (before, after) in zip(blocks, sector_counts, strict=True):
            if after - before == 1:
                values, vectors = eigh(midpoint_matrix(block.ritz), subset_by_index=(before, before))
                trial_angles.append(angle_bound(
                    [block], [vectors[:, 0].tolist()], float(values[0]), cluster_edges
                ))
        cases.append({"split": split, "rows": rows, "collocation_reference": reference,
                      "cluster_edges": cluster_edges, "cluster_counts": cluster_counts,
                      "sector_counts": sector_counts, "count_at_31_2": internal_count,
                      "sector_counts_at_31_2": interior_sector_counts,
                      "sector_signs": [[(-1)**(n + 1) for n in block.modes[0]] for block in blocks],
                      "cluster_trial_angles": trial_angles,
                      "cluster_sin_angle_upper": max(row["sin_angle_upper"] for row in trial_angles)})
    return cases


def cube_no_reflection():
    terms = {**PAIR_TERMS, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3}
    cutoff = 6
    blocks = cosine_box(cutoff, terms, (1, 1, 1))
    assert len(blocks) == 1
    enclosures = [indexed_enclosure(blocks, index) for index in range(1, 4)]
    reference = _collocation_reference(terms)
    for row in enclosures:
        assert row["lower"] <= reference[row["index"] - 1] <= row["upper"]
    shifts = [25.0] + [
        (left["upper"] + right["lower"]) / 2
        for left, right in zip(enclosures[:-1], enclosures[1:], strict=True)
    ] + [40.0]
    counts = [count_bounds(blocks, edge).exact for edge in shifts]
    assert counts == [1, 2, 3, 4]
    return {"cutoff": cutoff, "dimension": cutoff**3, "shifts": shifts, "counts": counts,
            "enclosures": enclosures, "collocation_reference": reference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-cutoffs", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--cube-cutoffs", nargs="+", type=int, default=[4, 6, 8])
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/continuum_spectral/results.json")
    args = parser.parse_args()
    ctx.prec = 128
    result = {"precision_bits": ctx.prec,
              "step": step_experiment(sorted(set(args.step_cutoffs))),
              "cube": cube_experiment(sorted(set(args.cube_cutoffs))),
              "cube_no_reflection": cube_no_reflection()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.name!a}")


if __name__ == "__main__":
    main()
