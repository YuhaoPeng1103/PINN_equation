"""双势阱的隧道劈裂：把一个物理量certify 下来（论文 §5.10）。

$V=\\kappa(x^2-1)^2$ 的基态与第一激发态被势垒分开，劈裂 $\\Delta=\\lambda_1-\\lambda_0$
随 $\\kappa$ 指数变小——这是氨分子翻转、质子转移这类问题的标准模型，也是
"能量算得准、劈裂完全错"的经典陷阱：两个态各自能量到 $10^{-3}$，劈裂却可能
差一个量级。

本脚本对每个 $\\kappa$：用稠密三对角分解拿到两个离散本征向量，分别用
``certify_eigenpair`` 认证（各自需要自己的单态区间），再把两个区间相减得到
$\\Delta$ 的**严格**区间。劈裂小到计数分辨率以下时，协议会拒绝——拒绝发生的
位置就是这张表的右端。

用法：
    python scripts/exp11_double_well.py
输出 runs/double_well/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnschrodinger.solver.certify import certify_eigenpair  # noqa: E402


def _rayleigh(full, x, potential) -> float:
    """离散 Rayleigh 商（h 权重）。它比存下来的 LAPACK 本征值准 ε‖H‖ 的量级，
    所以拿它当参考值，劈裂的比较才有意义。"""
    from nnschrodinger.solver.certify import discrete_rayleigh_quotient

    return float(discrete_rayleigh_quotient(full, x, potential))


def _eigenpairs(n: int, half: float, kappa: float, count: int = 4):
    from scipy.linalg import eigh_tridiagonal

    x = np.linspace(-half, half, n)
    h = x[1] - x[0]
    potential = kappa * (x**2 - 1.0) ** 2
    diag = 1.0 / h**2 + potential[1:-1]
    off = np.full(n - 3, -0.5 / h**2)
    values, vectors = eigh_tridiagonal(diag, off, select="i", select_range=(0, count))
    return x, potential, np.asarray(values), np.asarray(vectors)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2001)
    ap.add_argument("--half", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/double_well/summary.json")
    args = ap.parse_args()

    kappas = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0)
    rows = []
    for kappa in kappas:
        x, potential, values, vectors = _eigenpairs(args.n, args.half, kappa)
        eta0 = _rayleigh(np.concatenate(([0.0], vectors[:, 0], [0.0])), x, potential)
        eta1 = _rayleigh(np.concatenate(([0.0], vectors[:, 1], [0.0])), x, potential)
        row = {"kappa": kappa, "lambda0": eta0, "lambda1": eta1,
               "splitting_reference": float(eta1 - eta0),
               "splitting_lapack": float(values[1] - values[0])}
        def full(index):
            psi = np.zeros(args.n)
            psi[1:-1] = vectors[:, index]
            return psi

        t0 = time.time()
        c0 = certify_eigenpair(full(0), x, potential, isolate=True)
        c1 = certify_eigenpair(full(1), x, potential, isolate=True)
        row["seconds"] = time.time() - t0
        row["state0"] = c0.to_dict()
        row["state1"] = c1.to_dict()
        if c0.valid and c1.valid:
            low = c1.temple_lower - c0.temple_upper
            high = c1.temple_upper - c0.temple_lower
            row["splitting_lower"] = float(low)
            row["splitting_upper"] = float(high)
            row["splitting_width"] = float(high - low)
            row["contains_reference"] = bool(low <= row["splitting_reference"] <= high)
        else:
            row["reason"] = c0.reason or c1.reason
        rows.append(row)
        if "splitting_lower" in row:
            print(f"kappa={kappa:5.1f} Delta={row['splitting_reference']:.4e} "
                  f"bracket=[{row['splitting_lower']:.4e},{row['splitting_upper']:.4e}] "
                  f"width={row['splitting_width']:.2e} contains={row['contains_reference']} "
                  f"{row['seconds']:.2f}s")
        else:
            print(f"kappa={kappa:5.1f} Delta={row['splitting_reference']:.4e} refused: "
                  f"{row.get('reason','')[:60]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": args.n,
        "half": args.half,
        "potential": "kappa*(x^2-1)^2",
        "rows": rows,
        "certified": sum(1 for r in rows if "splitting_lower" in r),
        "total": len(rows),
    }
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"{payload['certified']}/{payload['total']} certified; wrote {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
