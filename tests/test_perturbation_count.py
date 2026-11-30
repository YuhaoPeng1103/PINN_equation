"""Weyl 计数的测试。

锁三件事：

1. 扰动为零时，`perturbed_count` 必须与同一矩阵的惯性计数一致
   （两条路径独立：一条是 Kronecker 和 + 区间算术，一条是稀疏 LU）；
2. 扰动小于局部谱隙时给出**正确**的计数，且与稠密对角化一致；
3. 扰动大于谱隙时必须**拒绝**并给出理由，而不是沉默地退回浮点。
"""

from __future__ import annotations

import numpy as np
import pytest

from nnschrodinger.solver.certify2d import Grid2D, count_eigenvalues_below_2d, _sparse_operator
from nnschrodinger.solver.certify3d import count_eigenvalues_below_3d, make_grid_3d
from nnschrodinger.solver.perturbation_count import (
    perturbed_count_2d,
    perturbed_count_3d,
)


def _bump(t):
    return np.sin(np.pi * t / 4.0)


def _grid_2d(n: int, lam: float, sigma: float | None = None) -> Grid2D:
    x = np.linspace(-2.0, 2.0, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return Grid2D(x, x.copy(), 0.5 * (X**2 + Y**2) + lam * _bump(X) * _bump(Y))


def test_zero_perturbation_reproduces_the_inertia_count():
    grid = _grid_2d(41, 0.0)
    parts = (0.5 * grid.x**2, 0.5 * grid.y**2)
    certificate = perturbed_count_2d(grid, 1.45, parts)
    assert certificate.certified
    assert certificate.count == count_eigenvalues_below_2d(grid, 1.45)


def test_small_perturbation_is_certified_and_correct():
    grid = _grid_2d(41, 0.2)
    parts = (0.5 * grid.x**2, 0.5 * grid.y**2)
    certificate = perturbed_count_2d(grid, 1.45, parts)
    assert certificate.certified
    assert certificate.perturbation_norm < certificate.gap
    dense = int(np.count_nonzero(
        np.linalg.eigvalsh(_sparse_operator(grid, 0.0).toarray()) < 1.45
    ))
    assert certificate.count == dense


def test_perturbation_larger_than_the_gap_is_refused():
    grid = _grid_2d(41, 0.8)
    parts = (0.5 * grid.x**2, 0.5 * grid.y**2)
    certificate = perturbed_count_2d(grid, 1.45, parts)
    assert not certificate.certified
    assert certificate.count == -1
    assert "谱隙" in certificate.reason or "refus" in certificate.reason.lower()


def test_three_dimensions_agree_with_the_inertia_count():
    lam = 0.3
    grid = make_grid_3d(
        15,
        4.0,
        lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2)
        + lam * _bump(X) * _bump(Y) * _bump(Z),
        center=True,
    )
    parts = tuple(0.5 * grid.x**2 for _ in range(3))
    certificate = perturbed_count_3d(grid, 2.2, parts)
    assert certificate.certified
    assert certificate.count == count_eigenvalues_below_3d(grid, 2.2)
