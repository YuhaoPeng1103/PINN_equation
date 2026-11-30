"""三维训练 + 证书：把 §5.6 的三维实验从"ARPACK 向量"补到"训练出来的网络"。

为什么单独一个脚本：现有 ``exp6_certificate_training_2d.py`` 把二维的
网格、掩码、DST 滤波都写死了，三维不是加一个维度参数就能复用。这里只做
一件事——在一个小三维网格上训练一个 PPINN 型网络（残差 + 能量项 + 硬掩码），
然后按 §3.2 的办法用证书选 DST 截断阶数——所以代码保持最短。

用法：
    python scripts/exp10_training_3d.py --n 21 --epochs 4000 --seed 0
输出 runs/training3d/<potential>_n<n>_seed<seed>/{psi.npz,record.json}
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

from nnschrodinger.solver.certify3d import (  # noqa: E402
    approximate_spectrum_3d,
    certify_eigenpair_3d,
    make_grid_3d,
)


def _mask_3d(x, y, z, half: float):
    """(x+a)(a-x)(y+a)(a-y)(z+a)(a-z)，归一化到峰值 1（硬 Dirichlet）。"""
    m = (x + half) * (half - x) * (y + half) * (half - y) * (z + half) * (half - z)
    return m / float(np.max(m))


def train(n: int, epochs: int, seed: int, width: int, depth: int, name: str):
    import torch

    from nnschrodinger.solver.networks import build_mlp

    torch.manual_seed(seed)
    half, length = 3.0, 6.0
    if name == "harmonic":
        potential = lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2)  # noqa: E731
    else:
        potential = lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2) + 0.5 * X**2 * Y**2  # noqa: E731
    grid = make_grid_3d(n, length, potential, center=True)
    h = grid.hx
    m = n - 2

    axis = grid.x[1:-1]
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")
    coords = torch.tensor(np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1), dtype=torch.float64)
    mask = torch.tensor(_mask_3d(X, Y, Z, half).ravel(), dtype=torch.float64)
    v = torch.tensor(grid.potential[1:-1, 1:-1, 1:-1], dtype=torch.float64)
    cell = grid.cell

    model = build_mlp(in_dim=3, out_dim=1, width=width, depth=depth, fourier=False, seed=seed).double()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    def hess(u):
        """H_h u on the interior (u is zero on the boundary)."""
        out = (3.0 / h**2) * u + v * u
        out = out - (0.5 / h**2) * (
            torch.nn.functional.pad(u[:-1, :, :], (0, 0, 0, 0, 1, 0))
            + torch.nn.functional.pad(u[1:, :, :], (0, 0, 0, 0, 0, 1))
            + torch.nn.functional.pad(u[:, :-1, :], (0, 0, 1, 0, 0, 0))
            + torch.nn.functional.pad(u[:, 1:, :], (0, 0, 0, 1, 0, 0))
            + torch.nn.functional.pad(u[:, :, :-1], (1, 0, 0, 0, 0, 0))
            + torch.nn.functional.pad(u[:, :, 1:], (0, 1, 0, 0, 0, 0))
        )
        return out

    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        optimiser.zero_grad()
        raw = model(coords).reshape(m, m, m) * mask.reshape(m, m, m)
        norm = torch.sqrt(cell * torch.sum(raw**2))
        u = raw / norm
        hu = hess(u)
        eta = cell * torch.sum(u * hu)
        residual = hu - eta * u
        loss = cell * torch.sum(residual**2) + 10.0 * eta
        loss.backward()
        optimiser.step()
        if epoch % max(1, epochs // 8) == 0 or epoch == 1:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss),
                    "energy": float(eta),
                    "residual": float(torch.sqrt(cell * torch.sum(residual**2))),
                    "seconds": time.time() - t0,
                }
            )
            print(f"  epoch {epoch:5d}  E={float(eta):.8f}  rho={history[-1]['residual']:.3e}  "
                  f"loss={float(loss):.3e}  {time.time()-t0:.0f}s")

    with torch.no_grad():
        raw = (model(coords).reshape(m, m, m) * mask.reshape(m, m, m)).numpy()
    psi = np.zeros(grid.shape)
    psi[1:-1, 1:-1, 1:-1] = raw
    return grid, psi, history, time.time() - t0


def dst3(values):
    from scipy.fft import dstn

    return dstn(dstn(dstn(values, type=1, norm="ortho", axes=0), type=1, norm="ortho", axes=1),
                type=1, norm="ortho", axes=2)


def filter_3d(psi, cutoff: int):
    out = np.zeros_like(psi)
    coefficients = dst3(psi[1:-1, 1:-1, 1:-1])
    coefficients[cutoff:, :, :] = 0.0
    coefficients[:, cutoff:, :] = 0.0
    coefficients[:, :, cutoff:] = 0.0
    out[1:-1, 1:-1, 1:-1] = dst3(coefficients)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--potential", default="harmonic")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or ROOT / "runs/training3d" / f"{args.potential}_n{args.n}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    grid, psi, history, elapsed = train(
        args.n, args.epochs, args.seed, args.width, args.depth, args.potential
    )
    approx = approximate_spectrum_3d(grid, 4)

    raw = certify_eigenpair_3d(psi, grid, isolate=True, approx=approx)
    print(f"raw: valid={raw.valid} index={raw.state_index} width={raw.width} "
          f"angle={raw.eigenfunction_angle_bound} reason={raw.reason}")

    scan = []
    best = None
    m = args.n - 2
    for cutoff in range(1, min(m, 14) + 1):
        filtered = filter_3d(psi, cutoff)
        cert = certify_eigenpair_3d(filtered, grid, isolate=True, approx=approx)
        same_state = cert.valid and raw.valid and cert.state_index == raw.state_index
        change = float(np.linalg.norm(filtered - psi) / np.linalg.norm(psi))
        scan.append(
            {
                "cutoff": cutoff,
                "valid": cert.valid,
                "width": cert.width,
                "state_index": cert.state_index,
                "same_state": same_state,
                "residual": cert.residual_norm,
                "energy": cert.energy,
                "angle": cert.eigenfunction_angle_bound,
                "rel_change": change,
            }
        )
        if same_state and cert.width is not None:
            if best is None or cert.width < best["width"]:
                best = dict(scan[-1])
                best["psi"] = filtered

    record = {
        "potential": args.potential,
        "n": args.n,
        "unknowns": grid.n_interior,
        "seed": args.seed,
        "width": args.width,
        "depth": args.depth,
        "epochs": args.epochs,
        "train_seconds": elapsed,
        "history": history,
        "approx_spectrum": approx.tolist(),
        "raw": raw.to_dict(),
        "scan": scan,
        "best": {k: v for k, v in (best or {}).items() if k != "psi"},
    }
    np.savez_compressed(out / "psi.npz", psi=psi, filtered=best["psi"] if best else psi)
    (out / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    if best:
        print(f"best cutoff {best['cutoff']}: width {best['width']:.3e}, "
              f"angle {best['angle']:.3e}, rel change {best['rel_change']:.1e}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
