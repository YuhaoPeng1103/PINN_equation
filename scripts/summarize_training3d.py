"""把三维训练 run 的证据整理成一份 summary.json（论文 §5.6 的数字来源）。

训练脚本只保存场和证书记录；这里补上"独立参考值"与包含性判断，使正文
引用的每个数字都能落到一个文件里：

    python scripts/summarize_training3d.py runs/training3d/harmonic_n21_seed0
输出 <run>/summary.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnschrodinger.solver.certify3d import (  # noqa: E402
    approximate_spectrum_3d,
    certify_eigenpair_3d,
    make_grid_3d,
)


def _kronecker_reference(n: int, half: float = 3.0) -> float:
    """可分谐振子的离散参考：三个一维离散本征值之和。"""
    from scipy.linalg import eigh_tridiagonal

    x = np.linspace(-half, half, n)
    h = x[1] - x[0]
    diag = 1.0 / h**2 + 0.5 * x[1:-1] ** 2
    off = np.full(n - 3, -0.5 / h**2)
    return float(3.0 * np.min(eigh_tridiagonal(diag, off, eigvals_only=True)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--half", type=float, default=3.0)
    args = ap.parse_args()

    run = args.run if args.run.is_absolute() else ROOT / args.run
    record = json.loads((run / "record.json").read_text(encoding="utf-8"))
    data = np.load(run / "psi.npz")
    n = int(record["n"])
    grid = make_grid_3d(
        n, 2.0 * args.half, lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2), center=True
    )
    approx = approximate_spectrum_3d(grid, 4)
    reference = _kronecker_reference(n, args.half)

    rows = {}
    for name in ("psi", "filtered"):
        cert = certify_eigenpair_3d(data[name], grid, isolate=True, approx=approx)
        rows[name] = {
            "valid": cert.valid,
            "energy": cert.energy,
            "width": cert.width,
            "angle_bound": cert.eigenfunction_angle_bound,
            "state_index": cert.state_index,
            "residual": cert.residual_norm,
            "abs_error": abs(cert.energy - reference),
            "contains_reference": bool(
                cert.valid and cert.interval_lower <= reference <= cert.interval_upper
            ),
            "efficiency": (
                cert.width / abs(cert.energy - reference)
                if cert.valid and abs(cert.energy - reference) > 0
                else None
            ),
        }

    summary = {
        "run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
        "n": n,
        "unknowns": grid.n_interior,
        "epochs": record["epochs"],
        "train_seconds": record["train_seconds"],
        "reference": reference,
        "reference_source": "Kronecker sum of three 1-D discrete eigenvalues",
        "raw": rows["psi"],
        "filtered": rows["filtered"],
        "filter": record.get("best", {}),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for key, label in (("psi", "raw"), ("filtered", "filtered")):
        r = rows[key]
        key = label
        print(f"{key:9s} valid={r['valid']} width={r['width']:.3e} "
              f"err={r['abs_error']:.3e} contains={r['contains_reference']} "
              f"eff={r['efficiency']:.1f}")
    print(f"lambda_h = {reference:.7f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
