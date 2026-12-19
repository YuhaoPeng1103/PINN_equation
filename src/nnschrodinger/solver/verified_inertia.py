"""Verify the inertia of a sparse symmetric enclosure by eliminating an SPD block."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from flint import arb, arb_mat
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .continuum_spectral import Rows, _ball, _inertia


def midpoint_sparse(rows: Rows) -> csc_matrix:
    """Symmetric midpoint matrix, used only to propose vectors and linear solves."""
    entries, indices_i, indices_j = [], [], []
    for i, row in enumerate(rows):
        for j, value in row.items():
            midpoint = float(value.mid())
            entries.append(midpoint)
            indices_i.append(i)
            indices_j.append(j)
            if i != j:
                entries.append(midpoint)
                indices_i.append(j)
                indices_j.append(i)
    return csc_matrix((entries, (indices_i, indices_j)), shape=(len(rows), len(rows)))


def reduced_inertia_with_timings(rows: Rows) -> tuple[int | None, dict[str, float]]:
    """Return ``(negative_inertia, stage_timings)`` for a sparse symmetric enclosure.

    For the diagonally dominant block D, numerical solves supply X approximating
    D**-1 E. With R = E - D X, the exact Schur complement lies between
    L - E.T X - X.T R and that same matrix minus ||R||_F**2 / delta times
    the identity. Here delta > 0 is a proved lower bound for D.
    """
    t0 = perf_counter()
    size = len(rows)
    margins = [row.get(i, arb(0)) for i, row in enumerate(rows)]
    for i, row in enumerate(rows):
        for j, entry in row.items():
            if i != j:
                radius = abs(entry)
                margins[i] -= radius
                margins[j] -= radius
    low = [i for i, margin in enumerate(margins) if not margin > 1]
    high = [i for i, margin in enumerate(margins) if margin > 1]
    timings: dict[str, float] = {
        "partition": perf_counter() - t0,
        "sparse_solve": 0.0,
        "interval_residual": 0.0,
        "small_inertia": 0.0,
        "low_dim": float(len(low)),
        "high_dim": float(len(high)),
    }
    if not low:
        return 0, timings
    if not high:
        t_in = perf_counter()
        count = _inertia(rows)
        timings["small_inertia"] = perf_counter() - t_in
        return count, timings

    t_part = perf_counter()
    delta = min(margins[i].lower() for i in high)
    low_index = {index: j for j, index in enumerate(low)}
    high_index = {index: j for j, index in enumerate(high)}
    p = len(low)
    coupling = [[arb(0) for _ in low] for _ in high]
    positive = [{} for _ in high]
    retained = [{} for _ in low]
    for i, row in enumerate(rows):
        for j, entry in row.items():
            if i in high_index and j in high_index:
                positive[high_index[i]][high_index[j]] = entry
            elif i in low_index and j in low_index:
                retained[low_index[i]][low_index[j]] = entry
            elif i in high_index:
                coupling[high_index[i]][low_index[j]] = entry
            else:
                coupling[high_index[j]][low_index[i]] = entry
    timings["partition"] += perf_counter() - t_part

    t_solve = perf_counter()
    rhs = np.array([[float(value.mid()) for value in row] for row in coupling])
    try:
        approximation = splu(midpoint_sparse(positive)).solve(rhs)
    except RuntimeError:
        timings["sparse_solve"] = perf_counter() - t_solve
        return None, timings
    if not np.isfinite(approximation).all():
        timings["sparse_solve"] = perf_counter() - t_solve
        return None, timings
    timings["sparse_solve"] = perf_counter() - t_solve

    t_res = perf_counter()
    solution = [[_ball(value) for value in row] for row in approximation]
    residual = [row.copy() for row in coupling]
    for i, row in enumerate(positive):
        for j, entry in row.items():
            for k in range(p):
                residual[i][k] -= entry * solution[j][k]
                if i != j:
                    residual[j][k] -= entry * solution[i][k]

    x = arb_mat(solution)
    r = arb_mat(residual)
    correction = arb_mat(coupling).transpose() * x + x.transpose() * r
    # Use nonnegative point bounds before squaring balls that may straddle zero.
    residual_bounds = [abs(value).upper() for row in residual for value in row]
    error = sum(bound * bound for bound in residual_bounds).upper() / delta
    upper = [{j: row.get(j, arb(0)) - correction[i, j] for j in range(i, p)}
             for i, row in enumerate(retained)]
    lower = [row.copy() for row in upper]
    for i, row in enumerate(lower):
        row[i] -= error
    timings["interval_residual"] = perf_counter() - t_res

    t_in = perf_counter()
    count = _inertia(upper)
    result = count if count is not None and count == _inertia(lower) else None
    timings["small_inertia"] = perf_counter() - t_in
    return result, timings


def reduced_inertia(rows: Rows) -> int | None:
    """Return a proven negative inertia, or refuse when the signs cannot be fixed."""
    count, _ = reduced_inertia_with_timings(rows)
    return count
