"""三维证书的测试。

锁四件事：

1. ``count_eigenvalues_below_3d`` 的惯性计数必须与**稠密特征分解**一致；
2. 对称 RCM 预置换不改变计数（惯性在合同变换下不变），这是三维可行的
   前提，也是 §2.2 里写进论文的那句话；
3. 精确离散本征向量得到有效证书，且区间包含独立算出的 Kronecker 参考值；
4. 稀疏算子与 ``apply_h_3d`` 逐点一致（两套实现，同一 stencil）。
"""

from __future__ import annotations

import numpy as np
import pytest

from nnschrodinger.solver.certify3d import (
    Grid3D,
    _sparse_operator_3d,
    apply_h_3d,
    certify_eigenpair_3d,
    count_eigenvalues_below_3d,
    discrete_rayleigh_quotient_3d,
    make_grid_3d,
    normalize_3d,
    residual_norm_3d,
)


def _harmonic_grid(n: int = 9, half: float = 3.0) -> Grid3D:
    return make_grid_3d(n, 2.0 * half, lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2), center=True)


def _exact_1d(n: int, half: float) -> np.ndarray:
    from scipy.linalg import eigh_tridiagonal

    x = np.linspace(-half, half, n)
    h = x[1] - x[0]
    diag = 1.0 / h**2 + 0.5 * x[1:-1] ** 2
    off = np.full(x.size - 3, -0.5 / h**2)
    return np.sort(eigh_tridiagonal(diag, off, eigvals_only=True))


def test_count_matches_dense_diagonalization():
    grid = _harmonic_grid(9)
    matrix = _sparse_operator_3d(grid, 0.0).toarray()
    eigenvalues = np.linalg.eigvalsh(matrix)
    for shift in (0.4, 0.9, 1.4, 3.0):
        expected = int((eigenvalues < shift).sum())
        assert count_eigenvalues_below_3d(grid, shift) == expected


def test_symmetric_reordering_leaves_the_count_unchanged():
    grid = _harmonic_grid(11)
    for shift in (0.5, 1.2, 2.5):
        assert count_eigenvalues_below_3d(grid, shift, reorder=True) == (
            count_eigenvalues_below_3d(grid, shift, reorder=False)
        )


def test_sparse_operator_agrees_with_apply_h():
    grid = _harmonic_grid(7)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=grid.shape)
    psi[0, :, :] = psi[-1, :, :] = 0.0
    psi[:, 0, :] = psi[:, -1, :] = 0.0
    psi[:, :, 0] = psi[:, :, -1] = 0.0
    flat = psi[1:-1, 1:-1, 1:-1].reshape(-1)
    dense = _sparse_operator_3d(grid, 0.0) @ flat
    np.testing.assert_allclose(dense, apply_h_3d(psi, grid).reshape(-1), rtol=0, atol=1e-12)


def test_exact_eigenvector_is_certified_against_the_kronecker_reference():
    from scipy.sparse.linalg import eigsh

    n, half = 15, 3.0
    grid = _harmonic_grid(n, half)
    values, vectors = eigsh(_sparse_operator_3d(grid, 0.0).tocsr(), k=1, sigma=-1.0, which="LM")
    psi = np.zeros(grid.shape)
    psi[1:-1, 1:-1, 1:-1] = vectors[:, 0].reshape(n - 2, n - 2, n - 2)
    reference = 3.0 * _exact_1d(n, half)[0]
    certificate = certify_eigenpair_3d(psi, grid, isolate=True)
    assert certificate.valid
    assert certificate.state_index == 0
    assert certificate.interval_lower <= reference <= certificate.interval_upper
    assert certificate.width < 1e-9


def test_rayleigh_quotient_and_residual_of_a_normalised_state():
    grid = _harmonic_grid(9)
    psi = np.zeros(grid.shape)
    psi[1:-1, 1:-1, 1:-1] = 1.0
    unit, norm = normalize_3d(psi, grid)
    assert norm > 0
    energy = discrete_rayleigh_quotient_3d(unit, grid)
    residual = residual_norm_3d(unit, grid, energy)
    assert np.isfinite(energy) and residual > 0
    # the Rayleigh quotient is stationary: the residual of the constant field is
    # bounded by the operator scale times the field's deviation from an eigenvector
    assert residual < 50.0
