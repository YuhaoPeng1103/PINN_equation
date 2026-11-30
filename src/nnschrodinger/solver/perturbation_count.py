"""不可分离势的严格计数：Weyl 扰动 + 可分离（Kronecker 和）计数。

问题
----
``certified_separable_count_2d`` 只在 $V=V_x(x)+V_y(y)$ 时给出定向舍入下的
**严格**计数；一般二维势只能读浮点稀疏 LU 的惯性（论文 §2.2 的护栏）。
这是全文最硬的一条限制：核心主张（"计数是定理"）在一般二维/三维上并未
被验证。

做法
----
把 $H_h$ 拆成可分离部分与对角扰动：$H_h=H_s+W$，其中 $H_s$ 是 Kronecker
和（谱可精确计数），$W=\\operatorname{diag}(V-V_s)$ 是乘子算子。对实对称
矩阵，Weyl 不等式给出按序本征值的
$$|\\lambda_i(H_h)-\\lambda_i(H_s)|\\le\\|W\\|_2=\\max_i|W_i|$$
（对角算子的 2-范数就是最大对角元，与内积权重无关）。于是：**若 $\\sigma$
到 $\\sigma(H_s)$ 的距离大于 $\\|W\\|_2$，则 $N_{H_h}(\\sigma)=N_{H_s}(\\sigma)$**，
而后者由一维定向舍入计数逐对（逐三元组）求和得到——全程不分解二维/三维
矩阵，也不做区间消元。

代价是 $O(d\\cdot n\\log)$ 的一维计数，与 $n^d$ 的稀疏分解相比是"矩阵无关"
的；代价的代价是**适用范围**：$\\|W\\|_2$ 必须小于 $\\sigma$ 处的局部谱隙。
对 $V=\\tfrac12r^2+\\lambda x^2y^2$ 在 $[-2,2]^2$ 上，$\\|W\\|_2=8\\lambda$
而基态谱隙约为 1，所以 $\\lambda\\lesssim0.1$ 时可认证，再大就拒绝——拒绝是
有理由的拒绝，不是静默的浮点猜测。

用法
----
    cert = perturbed_count_2d(grid, shift, (Vx, Vy))
    cert.certified, cert.count, cert.perturbation_norm, cert.gap
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np

from .certified_count import (
    CountCertificate,
    certified_eigenvalue_brackets_1d,
    certified_sturm_count_1d,
)


@dataclass(frozen=True)
class PerturbedCount:
    """带扰动的严格计数及其可审计的余量。"""

    count: int
    certified: bool
    shift: float
    dimension: int
    perturbation_norm: float
    gap: float | None
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _brackets(axis, potential, ceiling, width, extra: int = 2):
    """``ceiling`` 以下的全部本征值，加上补出来的 ``extra`` 个，的严格区间。

    ``certified_eigenvalue_brackets_1d`` 要求 ``upper`` 位于第 ``m`` 个本征值
    之上，所以先二分找一个够高的 ``upper``，再要 ``m`` 个区间。
    """
    certificate = certified_sturm_count_1d(axis, potential, ceiling)
    if not certificate.certified:
        return None
    wanted = min(certificate.count + extra, axis.size - 2)
    if wanted <= 0:
        return np.empty((0, 2))

    low = float(np.min(potential[1:-1])) - 1.0
    upper = max(float(ceiling), low + 1.0)
    probe = certified_sturm_count_1d(axis, potential, upper)
    step = max(1.0, upper - low)
    while probe.certified and probe.count < wanted and step < 1e6 * max(1.0, abs(low)):
        upper = low + 2.0 * (upper - low)
        probe = certified_sturm_count_1d(axis, potential, upper)
        step *= 2.0
    if not probe.certified or probe.count < wanted:
        return None
    return certified_eigenvalue_brackets_1d(axis, potential, wanted, upper, width)


def _sum_grids(brackets, dtype=float):
    """把一维区间列表变成"和"的下界/上界数组（d ≤ 3，向量化）。"""
    arrays = [np.asarray(b, dtype=dtype).reshape(-1, 2) for b in brackets]
    lows = [a[:, 0] for a in arrays]
    highs = [a[:, 1] for a in arrays]
    if any(a.size == 0 for a in lows):
        return np.empty((0,)), np.empty((0,))
    if len(lows) == 1:
        return lows[0], highs[0]
    if len(lows) == 2:
        return (
            (lows[0][:, None] + lows[1][None, :]).ravel(),
            (highs[0][:, None] + highs[1][None, :]).ravel(),
        )
    if len(lows) == 3:
        low = (
            lows[0][:, None, None] + lows[1][None, :, None] + lows[2][None, None, :]
        ).ravel()
        high = (
            highs[0][:, None, None] + highs[1][None, :, None] + highs[2][None, None, :]
        ).ravel()
        return low, high
    raise ValueError("目前只支持 1–3 维")


def perturbed_count(
    axes,
    separable_potentials,
    shift: float,
    perturbation_norm: float,
    width: float | None = None,
) -> PerturbedCount:
    """由可分离部分 + Weyl 界给出不可分离势的严格计数。"""
    shift = float(shift)
    perturbation_norm = float(perturbation_norm)
    if not math.isfinite(shift) or perturbation_norm < 0:
        raise ValueError("shift 必须有限、扰动范数必须非负")
    axes = [np.asarray(a, dtype=float).reshape(-1) for a in axes]
    potentials = [np.asarray(p, dtype=float).reshape(-1) for p in separable_potentials]
    dimension = int(np.prod([a.size - 2 for a in axes]))

    minima = [float(np.min(p[1:-1])) for p in potentials]
    reason = ""
    for extra in (2, 4, 8, 16):
        brackets = []
        for k, (axis, potential) in enumerate(zip(axes, potentials)):
            # 该轴上可能参与"和小于 shift"的本征值都满足
            # λ < shift − Σ_{j≠k} min V_j；再多取 extra 个用于找上邻。
            ceiling = shift - sum(m for j, m in enumerate(minima) if j != k)
            b = _brackets(axis, potential, ceiling, width, extra=extra)
            if b is None:
                reason = "一维定向舍入计数被拒绝"
                brackets = None
                break
            brackets.append(b)
        if brackets is None:
            continue

        low, high = _sum_grids(brackets)
        if low.size == 0:
            reason = "没有可用的谱区间"
            continue

        below = high < shift
        above = low > shift
        if np.any(~(below | above)):
            reason = "某个本征值与 shift 无法分辨（区间跨零）"
            continue
        count = int(np.count_nonzero(below))
        a_hi = float(np.max(high[below])) if np.any(below) else -math.inf
        b_lo = float(np.min(low[above])) if np.any(above) else math.inf

        # 枚举的封闭性：任何未枚举的本征值都大于本轴最后一个区间上端 U_k，
        # 因此它参与的"和"至少是 U_k + Σ_{j≠k} min_j。若这个下界大于已找到的
        # 上邻 b_lo，则真正的上邻一定在枚举里，b_lo 才是可信的。
        closed = math.inf
        for k, b in enumerate(brackets):
            arr = np.asarray(b, dtype=float).reshape(-1, 2)
            closed = min(closed, float(arr[-1, 1]) + sum(
                m for j, m in enumerate(minima) if j != k))
        if not math.isfinite(b_lo) or b_lo > closed + abs(shift) * 1e-15:
            reason = "上邻不在已枚举的区间内"
            continue

        gap = min(shift - a_hi, b_lo - shift)
        if not math.isfinite(gap):
            reason = "缺少一侧的相邻本征值"
            continue
        if gap <= perturbation_norm:
            return PerturbedCount(-1, False, shift, dimension, perturbation_norm, gap,
                                  f"扰动范数 {perturbation_norm:.3e} "
                                  f"不小于谱隙 {gap:.3e}")
        return PerturbedCount(count, True, shift, dimension, perturbation_norm, gap)

    return PerturbedCount(-1, False, shift, dimension, perturbation_norm, None, reason)


def _separable_split(potential: np.ndarray, parts: tuple[np.ndarray, ...]):
    """把 V 拆成 Σ parts 并返回对角扰动 W（浮点差，向上取绝对值最大）。"""
    sep = np.zeros_like(potential)
    for k, part in enumerate(parts):
        shape = [1] * potential.ndim
        shape[k] = part.size
        sep = sep + np.asarray(part).reshape(shape)
    return potential - sep


def perturbation_norm_2d(grid, parts) -> float:
    """‖W‖₂ 的向上舍入上界（对角算子，范数即最大对角元）。"""
    w = _separable_split(grid.potential[1:-1, 1:-1], tuple(np.asarray(p)[1:-1] for p in parts))
    scale = max(1.0, float(np.max(np.abs(grid.potential))))
    bound = float(np.max(np.abs(w)))
    # 存下来的对角元之差最多带几个 ulp 的误差，向上外推一档
    return float(np.nextafter(bound + 8.0 * np.finfo(float).eps * scale, np.inf))


def perturbed_count_2d(grid, shift: float, parts, width: float | None = None) -> PerturbedCount:
    """二维：``V ≈ V_x(x) + V_y(y)``，余项作为对角扰动。"""
    parts = tuple(np.asarray(p, dtype=float).reshape(-1) for p in parts)
    return perturbed_count(
        [grid.x, grid.y], parts, shift, perturbation_norm_2d(grid, parts), width
    )


def perturbation_norm_3d(grid, parts) -> float:
    w = _separable_split(
        grid.potential[1:-1, 1:-1, 1:-1], tuple(np.asarray(p)[1:-1] for p in parts)
    )
    scale = max(1.0, float(np.max(np.abs(grid.potential))))
    bound = float(np.max(np.abs(w)))
    return float(np.nextafter(bound + 8.0 * np.finfo(float).eps * scale, np.inf))


def perturbed_count_3d(grid, shift: float, parts, width: float | None = None) -> PerturbedCount:
    """三维：``V ≈ V_x + V_y + V_z``，余项作为对角扰动。"""
    parts = tuple(np.asarray(p, dtype=float).reshape(-1) for p in parts)
    return perturbed_count(
        [grid.x, grid.y, grid.z], parts, shift, perturbation_norm_3d(grid, parts), width
    )
