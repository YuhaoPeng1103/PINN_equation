"""不可分离势的严格计数：适用范围与代价（论文 §4.6 的表）。

两件事：
1. **阈值**：固定网格，把扰动幅度 λ 加大，看 Weyl 条件
   ‖W‖₂ < dist(σ, σ(H_s)) 什么时候失效；失效前计数与稠密解一致。
2. **代价**：固定 λ，把网格加密。Kronecker 和路线的成本只随 n 线性增长，
   而同一矩阵的稀疏分解是 O(n^{3/2})（2D）到 O(n^{7/3})（3D）。

用法：
    python scripts/perturbation_count_study.py
输出 runs/perturbation/summary.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnschrodinger.solver.certify2d import (  # noqa: E402
    Grid2D,
    _sparse_operator,
    count_eigenvalues_below_2d,
)
from nnschrodinger.solver.certify3d import (  # noqa: E402
    _sparse_operator_3d,
    count_eigenvalues_below_3d,
    make_grid_3d,
)
from nnschrodinger.solver.perturbation_count import (  # noqa: E402
    perturbed_count_2d,
    perturbed_count_3d,
)

HALF = 2.0
SIGMA_2D = 1.45
SIGMA_3D = 2.2


def _bump(t):
    """|s| ≤ 1 在 [-2,2] 上的平滑非可分扰动因子。"""
    return np.sin(np.pi * t / (2.0 * HALF))


def _grid_2d(n: int, lam: float) -> Grid2D:
    x = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return Grid2D(x, x.copy(), 0.5 * (X**2 + Y**2) + lam * _bump(X) * _bump(Y))


def _grid_3d(n: int, lam: float):
    return make_grid_3d(
        n,
        2.0 * HALF,
        lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2)
        + lam * _bump(X) * _bump(Y) * _bump(Z),
        center=True,
    )


def _time(fn, repeat: int = 1):
    times = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def threshold_2d(n: int, lams) -> dict:
    rows = []
    for lam in lams:
        grid = _grid_2d(n, lam)
        parts = (0.5 * grid.x**2, 0.5 * grid.y**2)
        cert, seconds = _time(lambda: perturbed_count_2d(grid, SIGMA_2D, parts), 3)
        dense = int(np.count_nonzero(
            np.linalg.eigvalsh(_sparse_operator(grid, 0.0).toarray()) < SIGMA_2D
        ))
        rows.append(
            {
                "lambda": lam,
                "perturbation_norm": cert.perturbation_norm,
                "gap": cert.gap,
                "certified": cert.certified,
                "count": cert.count,
                "dense_count": dense,
                "matches_dense": (not cert.certified) or cert.count == dense,
                "seconds": seconds,
                "reason": cert.reason,
            }
        )
        print(f"2D lam={lam:5.3f} |W|={cert.perturbation_norm:6.3f} "
              f"gap={0 if cert.gap is None else cert.gap:6.3f} "
              f"cert={str(cert.certified):5s} count={cert.count:2d} dense={dense:2d} "
              f"{cert.reason[:34]}")
    return {"n": n, "shift": SIGMA_2D, "half": HALF, "rows": rows}


def scaling_2d(sizes, lam: float) -> list[dict]:
    rows = []
    for n in sizes:
        grid = _grid_2d(n, lam)
        parts = (0.5 * grid.x**2, 0.5 * grid.y**2)
        cert, seconds = _time(lambda: perturbed_count_2d(grid, SIGMA_2D, parts), 3)
        entry = {
            "n": n,
            "unknowns": grid.n_interior,
            "certified": cert.certified,
            "count": cert.count,
            "kron_seconds": seconds,
            "gap": cert.gap,
        }
        if n <= 321:
            def _lu():
                from scipy.sparse.linalg import splu

                matrix = _sparse_operator(grid, SIGMA_2D)
                lu = splu(matrix.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                          options={"SymmetricMode": True})
                return (int(np.count_nonzero(lu.U.diagonal() < 0.0)),
                        int(lu.L.nnz + lu.U.nnz))

            (lu_count, fill), lu_seconds = _time(_lu, 1)
            assert lu_count == cert.count or not cert.certified
            entry.update({"lu_seconds": lu_seconds, "lu_fill": fill,
                          "lu_count": lu_count})
        rows.append(entry)
        print(f"2D n={n:4d} N={grid.n_interior:6d} cert={cert.certified} "
              f"count={cert.count} kron {seconds*1e3:7.1f} ms" +
              (f"  LU {entry['lu_seconds']:7.2f} s / {entry['lu_fill']} nnz"
               if "lu_seconds" in entry else "  LU not attempted"))
    return rows


def scaling_3d(sizes, lam: float) -> list[dict]:
    rows = []
    for n in sizes:
        grid = _grid_3d(n, lam)
        parts = tuple(0.5 * grid.x**2 for _ in range(3))
        cert, seconds = _time(lambda: perturbed_count_3d(grid, SIGMA_3D, parts), 3)
        entry = {
            "n": n,
            "unknowns": grid.n_interior,
            "certified": cert.certified,
            "count": cert.count,
            "kron_seconds": seconds,
            "gap": cert.gap,
        }
        if n <= 31:
            count, lu_seconds = _time(lambda: count_eigenvalues_below_3d(grid, SIGMA_3D), 1)
            assert count == cert.count or not cert.certified
            entry.update({"lu_seconds": lu_seconds, "lu_count": count})
        rows.append(entry)
        print(f"3D n={n:3d} N={grid.n_interior:6d} cert={cert.certified} "
              f"count={cert.count} kron {seconds*1e3:7.1f} ms" +
              (f"  LU {entry['lu_seconds']:7.2f} s" if "lu_seconds" in entry
               else "  LU not attempted"))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs/perturbation/summary.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    lams = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
    threshold = threshold_2d(81, lams)

    sizes_2d = (81, 161, 241, 321, 401)
    sizes_3d = (21, 31, 41) if args.quick else (21, 31, 41, 51)
    payload = {
        "environment": {"python": platform.python_version(), "machine": platform.platform()},
        "threshold_2d": threshold,
        "scaling_2d": scaling_2d(sizes_2d, 0.25),
        "scaling_3d": scaling_3d(sizes_3d, 0.30),
        "lambda_scaling": 0.25,
        "lambda_3d": 0.30,
        "shift_3d": SIGMA_3D,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
