"""三维定态薛定谔方程离散后验证书。

与 ``certify2d.py`` 的关系
--------------------------
证书逻辑（Weinstein 括号、Temple 界、Davis–Kahan 夹角界、拒绝语义）与
一维、二维版本逐字相同，只有两件事是三维特有的：

1. **计数**：``H_h − σI`` 的五点→七点差分矩阵在三维下用无主元稀疏 LU 的
   惯性来数负主元。三维的带宽是 $(N-2)^2$，NATURAL 排序的填充会退化成
   $O(n^{7/3})$，25³ 就要十几秒、41³ 不可行。因此这里在分解前先做一次
   **对称的** reverse Cuthill–McKee 置换，
       P A Pᵀ = L D Lᵀ,   P 为对称置换，
   惯性在合同变换下不变（Sylvester 定律），所以计数不变；但填充量下降
   约 40%（25³：1.24e7 → 7.2e6 个非零元）、耗时降到约 1/2.5，且倍数随 n
   增大而增大。置换后仍然要求 ``perm_r == perm_c == 单位置换``——
   也就是说库函数本身没有再做主元交换——否则扰动 shift 重试或拒绝。

2. **存储**：内部未知量按 ``(i, j, k)`` 行主序展平，内积权重为
   ``hx·hy·hz``；边界固定为 Dirichlet（ψ=0）。

适用范围与一维/二维版完全一致，必须写进论文：
* 证书对**离散** H_h 严格；到连续算子还有 O(h²) 的离散误差。
* 只处理被谱隙隔离的单个本征值；简并簇请用 ``certify_subspace`` 的思路，
  三维版未实现。
* 稀疏 LU 的惯性是浮点意义下的严格计数，带有与二维版相同的护栏
  （主元退化检查 + 分辨率下限），不是区间算术。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .certify import (
    EigenpairCertificate,
    IsolatingInterval,
    _roundoff_margin,
    eigenfunction_angle_bound,
    temple_bounds,
    weinstein_interval,
)


@dataclass(frozen=True)
class Grid3D:
    """长方体张量网格与势能采样。``potential[i, j, k] = V(x_i, y_j, z_k)``。"""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    potential: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=float).reshape(-1)
        y = np.asarray(self.y, dtype=float).reshape(-1)
        z = np.asarray(self.z, dtype=float).reshape(-1)
        potential = np.asarray(self.potential, dtype=float)
        for name, axis in (("x", x), ("y", y), ("z", z)):
            if axis.size < 3:
                raise ValueError("每个方向至少需要 3 个网格点")
            step = float(axis[1] - axis[0])
            if step <= 0.0 or not np.allclose(np.diff(axis), step, rtol=1e-10, atol=0.0):
                raise ValueError(f"{name} 必须是严格递增的等距网格")
        if potential.shape != (x.size, y.size, z.size):
            raise ValueError(
                f"potential 形状应为 {(x.size, y.size, z.size)}，收到 {potential.shape}"
            )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "potential", potential)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x.size, self.y.size, self.z.size)

    @property
    def hx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def hy(self) -> float:
        return float(self.y[1] - self.y[0])

    @property
    def hz(self) -> float:
        return float(self.z[1] - self.z[0])

    @property
    def cell(self) -> float:
        return self.hx * self.hy * self.hz

    @property
    def n_interior(self) -> int:
        return (self.x.size - 2) * (self.y.size - 2) * (self.z.size - 2)


def make_grid_3d(n: int, length: float = 1.0, potential=None, center: bool = False) -> Grid3D:
    """n³ 个节点的立方网格。

    ``center=False`` 时为 ``[0,L]^3``；``center=True`` 时为 ``[-L/2,L/2]^3``，
    原点落在内部节点上（中心势、库仑型势要用这个）。
    """
    lo = -0.5 * float(length) if center else 0.0
    axis = np.linspace(lo, lo + float(length), int(n))
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")
    values = (
        np.zeros_like(X)
        if potential is None
        else np.asarray(potential(X, Y, Z), dtype=float)
    )
    return Grid3D(x=axis, y=axis, z=axis, potential=values)


def _check_psi(psi: np.ndarray, grid: Grid3D) -> np.ndarray:
    psi = np.asarray(psi, dtype=float)
    if psi.shape != grid.shape:
        raise ValueError(f"psi 形状应为 {grid.shape}，收到 {psi.shape}")
    if not np.all(np.isfinite(psi)):
        raise ValueError("psi 含非有限值")
    if grid.cell * float(np.sum(psi[1:-1, 1:-1, 1:-1] ** 2)) <= 0.0:
        raise ValueError("psi 在内部节点上恒为零，无法归一化")
    return psi


def normalize_3d(psi: np.ndarray, grid: Grid3D) -> tuple[np.ndarray, float]:
    """按内部节点的离散 L2 范数归一化；返回 (归一化全场, 原范数)。"""
    psi = _check_psi(psi, grid)
    interior = psi[1:-1, 1:-1, 1:-1]
    norm = float(np.sqrt(grid.cell * np.sum(interior**2)))
    unit = psi.copy()
    unit[1:-1, 1:-1, 1:-1] = interior / norm
    return unit, norm


def apply_h_3d(psi: np.ndarray, grid: Grid3D) -> np.ndarray:
    """``H_h ψ`` 在内部节点上的取值（边界取零）。"""
    psi = np.asarray(psi, dtype=float)
    interior = psi[1:-1, 1:-1, 1:-1]
    out = 0.5 * (2.0 / grid.hx**2 + 2.0 / grid.hy**2 + 2.0 / grid.hz**2) * interior
    out = out - 0.5 / grid.hx**2 * (psi[:-2, 1:-1, 1:-1] + psi[2:, 1:-1, 1:-1])
    out = out - 0.5 / grid.hy**2 * (psi[1:-1, :-2, 1:-1] + psi[1:-1, 2:, 1:-1])
    out = out - 0.5 / grid.hz**2 * (psi[1:-1, 1:-1, :-2] + psi[1:-1, 1:-1, 2:])
    out = out + grid.potential[1:-1, 1:-1, 1:-1] * interior
    return out


def discrete_rayleigh_quotient_3d(psi: np.ndarray, grid: Grid3D) -> float:
    unit, _ = normalize_3d(psi, grid)
    h_psi = apply_h_3d(unit, grid)
    return float(grid.cell * np.sum(unit[1:-1, 1:-1, 1:-1] * h_psi))


def residual_norm_3d(psi: np.ndarray, grid: Grid3D, energy: float) -> float:
    unit, _ = normalize_3d(psi, grid)
    r = apply_h_3d(unit, grid) - float(energy) * unit[1:-1, 1:-1, 1:-1]
    return float(np.sqrt(grid.cell * np.sum(r**2)))


def _sparse_operator_3d(grid: Grid3D, shift: float):
    """内部未知量上的 ``H_h − shift·I``（稀疏 CSC，(i,j,k) 行主序）。"""
    from scipy import sparse

    nx, ny, nz = grid.shape
    mx, my, mz = nx - 2, ny - 2, nz - 2
    n = mx * my * mz
    if n == 0:
        raise ValueError("网格没有内部节点")
    v = grid.potential[1:-1, 1:-1, 1:-1]
    diag = 0.5 * (2.0 / grid.hx**2 + 2.0 / grid.hy**2 + 2.0 / grid.hz**2) + v - float(shift)
    r = np.arange(n).reshape(mx, my, mz)
    rows = [r.ravel()]
    cols = [r.ravel()]
    vals = [np.asarray(diag).ravel()]

    def _link(src, dst, weight):
        rows.append(src.ravel())
        cols.append(dst.ravel())
        vals.append(np.full(src.size, weight))

    ox = -0.5 / grid.hx**2
    oy = -0.5 / grid.hy**2
    oz = -0.5 / grid.hz**2
    _link(r[:-1, :, :], r[1:, :, :], ox)
    _link(r[1:, :, :], r[:-1, :, :], ox)
    _link(r[:, :-1, :], r[:, 1:, :], oy)
    _link(r[:, 1:, :], r[:, :-1, :], oy)
    _link(r[:, :, :-1], r[:, :, 1:], oz)
    _link(r[:, :, 1:], r[:, :, :-1], oz)
    matrix = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return matrix.tocsc()


def _symmetric_reordering(matrix):
    """对称 RCM 置换矩阵 P（``P @ A @ P.T`` 的带宽显著小于 A）。"""
    from scipy.sparse import csc_matrix, identity
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n = matrix.shape[0]
    perm = reverse_cuthill_mckee(matrix, symmetric_mode=True)
    if perm.size != n:
        return identity(n, format="csc"), np.arange(n)
    P = csc_matrix(
        (np.ones(n), (np.arange(n), perm)),
        shape=(n, n),
    )
    return P, perm


def count_eigenvalues_below_3d(grid: Grid3D, shift: float, reorder: bool = True) -> int:
    """三维惯性计数；``reorder=True`` 时先做对称 RCM 置换（惯性不变）。"""
    from scipy.sparse.linalg import splu

    shift = float(shift)
    if not np.isfinite(shift):
        raise ValueError("shift 必须是有限数")
    n = grid.n_interior
    if n == 0:
        return 0
    scale = max(
        1.0,
        abs(shift),
        0.5 * (2.0 / grid.hx**2 + 2.0 / grid.hy**2 + 2.0 / grid.hz**2)
        + float(np.max(np.abs(grid.potential))),
    )
    tol = 1e-13 * scale
    identity = np.arange(n)
    for attempt in range(6):
        sigma = shift if attempt == 0 else shift + scale * 1e-11 * (10.0 ** (attempt - 1))
        matrix = _sparse_operator_3d(grid, sigma)
        if reorder:
            P, _ = _symmetric_reordering(matrix)
            matrix = (P @ matrix @ P.T).tocsc()
        lu = splu(
            matrix,
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        no_pivoting = np.array_equal(np.asarray(lu.perm_r), identity) and np.array_equal(
            np.asarray(lu.perm_c), identity
        )
        pivots = lu.U.diagonal()
        if no_pivoting and float(np.min(np.abs(pivots))) > tol:
            return int(np.count_nonzero(pivots < 0.0))
    raise ValueError("三维惯性计数遇到退化主元/主元交换；请扰动 shift 后重试")


def approximate_spectrum_3d(grid: Grid3D, k: int) -> np.ndarray:
    """shift-invert Lanczos 的 k 个最小本征值；只用来**提议**区间端点。"""
    from scipy.sparse.linalg import eigsh

    n = grid.n_interior
    k = int(max(1, min(int(k), n - 2)))
    lower = float(np.min(grid.potential[1:-1, 1:-1, 1:-1])) - 2.0 * (
        2.0 / min(grid.hx, grid.hy, grid.hz) ** 2
    )
    matrix = _sparse_operator_3d(grid, 0.0).tocsr()
    P, _ = _symmetric_reordering(matrix)
    matrix = (P @ matrix @ P.T).tocsr()
    values = eigsh(
        matrix,
        k=k,
        sigma=lower if lower < float(np.min(grid.potential[1:-1, 1:-1, 1:-1])) else -1.0,
        which="LM",
        return_eigenvectors=False,
    )
    return np.sort(np.asarray(values, dtype=float))


def _verified_interval_3d(grid: Grid3D, energy: float, lower: float, upper: float):
    if not (lower < energy < upper):
        return None
    if count_eigenvalues_below_3d(grid, upper) - count_eigenvalues_below_3d(grid, lower) != 1:
        return None
    scale = max(1.0, abs(energy), float(np.max(np.abs(grid.potential))))
    gap = min(energy - lower, upper - energy)
    if gap <= 1e-9 * scale:
        return None
    return IsolatingInterval(
        lower=float(lower),
        upper=float(upper),
        gap=float(gap),
        state_index=int(count_eigenvalues_below_3d(grid, lower)),
    )


def isolating_interval_3d(
    grid: Grid3D,
    energy: float,
    approx: np.ndarray | None = None,
) -> IsolatingInterval:
    """构造并**验证**一个只含一个本征值、且严格夹住 η 的区间。"""
    energy = float(energy)
    if not np.isfinite(energy):
        raise ValueError("energy 必须是有限数")
    k = count_eigenvalues_below_3d(grid, energy)
    spec = (
        np.sort(np.asarray(approx, dtype=float).reshape(-1))
        if approx is not None
        else approximate_spectrum_3d(grid, k + 3)
    )
    best: IsolatingInterval | None = None
    for state in (k - 1, k):
        if not (0 <= state < spec.size - 1):
            continue
        if state > 0:
            lower = spec[state - 1] + 0.1 * (spec[state] - spec[state - 1])
        else:
            lower = spec[0] - max(1.0, spec[1] - spec[0])
        upper = spec[state + 1] - 0.1 * (spec[state + 1] - spec[state])
        candidate = _verified_interval_3d(grid, energy, lower, upper)
        if candidate is not None and (best is None or candidate.gap > best.gap):
            best = candidate
    if best is not None:
        return best
    raise ValueError("无法由近似谱构造单态区间（可能简并或近似谱过粗）")


def certify_eigenpair_3d(
    psi: np.ndarray,
    grid: Grid3D,
    lower: float | None = None,
    upper: float | None = None,
    gap: float | None = None,
    isolate: bool = False,
    approx: np.ndarray | None = None,
) -> EigenpairCertificate:
    """三维近似本征对的后验证书；语义与一维/二维版本一致。"""
    psi = _check_psi(psi, grid)
    energy = discrete_rayleigh_quotient_3d(psi, grid)
    residual = residual_norm_3d(psi, grid, energy)
    margin = _roundoff_margin(energy)
    w_lo, w_hi = weinstein_interval(energy, residual)
    w_lo -= margin
    w_hi += margin

    state_index: int | None = None
    if isolate and (lower is None or upper is None):
        try:
            iso = isolating_interval_3d(grid, energy, approx=approx)
        except ValueError as exc:
            return EigenpairCertificate(
                energy=energy,
                residual_norm=residual,
                weinstein_lower=w_lo,
                weinstein_upper=w_hi,
                interval_lower=None,
                interval_upper=None,
                temple_lower=None,
                temple_upper=None,
                spectral_gap=None,
                eigenfunction_angle_bound=None,
                valid=False,
                reason=f"no isolating interval: {exc}",
            )
        lower, upper = iso.lower, iso.upper
        state_index = iso.state_index
        gap = iso.gap if gap is None else min(float(gap), iso.gap)

    if lower is None or upper is None:
        return EigenpairCertificate(
            energy=energy,
            residual_norm=residual,
            weinstein_lower=w_lo,
            weinstein_upper=w_hi,
            interval_lower=None,
            interval_upper=None,
            temple_lower=None,
            temple_upper=None,
            spectral_gap=None,
            eigenfunction_angle_bound=None,
            valid=False,
            reason="no Temple interval supplied; Weinstein bound only",
        )

    lower = float(lower)
    upper = float(upper)
    scale = max(1.0, abs(energy), float(np.max(np.abs(grid.potential))))
    if not (lower < energy < upper) or min(energy - lower, upper - energy) <= 1e-9 * scale:
        return EigenpairCertificate(
            energy=energy,
            residual_norm=residual,
            weinstein_lower=w_lo,
            weinstein_upper=w_hi,
            interval_lower=None,
            interval_upper=None,
            temple_lower=None,
            temple_upper=None,
            spectral_gap=None,
            eigenfunction_angle_bound=None,
            valid=False,
            reason="resolution floor: the interval is not resolvable",
        )

    gamma = min(energy - lower, upper - energy)
    try:
        t_lo, t_hi = temple_bounds(energy, residual, lower, upper)
    except ValueError:
        return EigenpairCertificate(
            energy=energy,
            residual_norm=residual,
            weinstein_lower=w_lo,
            weinstein_upper=w_hi,
            interval_lower=lower,
            interval_upper=upper,
            temple_lower=None,
            temple_upper=None,
            spectral_gap=gamma,
            eigenfunction_angle_bound=None,
            valid=False,
            reason="Temple condition fails (rho^2 >= (b-eta)(eta-a))",
        )
    angle = eigenfunction_angle_bound(residual, gamma)
    return EigenpairCertificate(
        energy=energy,
        residual_norm=residual,
        weinstein_lower=w_lo,
        weinstein_upper=w_hi,
        interval_lower=float(t_lo - margin),
        interval_upper=float(t_hi + margin),
        temple_lower=float(t_lo),
        temple_upper=float(t_hi),
        spectral_gap=gamma,
        eigenfunction_angle_bound=angle,
        valid=True,
        reason="Temple interval verified by 3D inertia counting",
        state_index=state_index,
    )
