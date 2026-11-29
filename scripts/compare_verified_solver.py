"""Head-to-head against a general-purpose verified eigensolver (Arb).

The question a referee asks about a protocol paper is: why not hand the matrix
to an existing verified solver?  This script answers it with numbers.

Two tasks on the same assembled matrix H_h:

* ours: certify an approximate eigenvector (Temple interval + verified count),
  which returns an eigenvalue enclosure, a state index and a refusal reason;
* Arb: ``acb_mat.eig`` returns rigorous enclosures of the eigenvalues of the
  matrix, and nothing else.

Reported per case: enclosure width, wall time, and---for the degenerate
level---whether the two enclosures can be assigned to individual states at all.

Usage:
    python scripts/compare_verified_solver.py [--n 21]
Output:
    runs/compare_verified/summary.json, summary.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnschrodinger.solver.certify2d import (  # noqa: E402
    Grid2D,
    _sparse_operator,
    certify_eigenpair_2d,
)

OUT = ROOT / "runs" / "compare_verified"


def _grid(name: str, n: int) -> Grid2D:
    x = np.linspace(0.0, 1.0, n)
    y = x.copy()
    if name == "well2d":
        potential = np.zeros((n, n))
    elif name == "harmonic2d":
        # centred oscillator on [-1, 1]^2: V = 0.5 (x^2 + y^2)
        c = np.linspace(-1.0, 1.0, n)
        potential = 0.5 * (c[:, None] ** 2 + c[None, :] ** 2)
        x, y = c, c.copy()
    else:  # pragma: no cover
        raise SystemExit(f"unknown potential {name}")
    return Grid2D(x=x, y=y, potential=potential)


def _embed(vec: np.ndarray, grid: Grid2D) -> np.ndarray:
    psi = np.zeros(grid.shape)
    psi[1:-1, 1:-1] = vec.reshape(grid.shape[0] - 2, grid.shape[1] - 2)
    return psi


def _ours(psi: np.ndarray, grid: Grid2D) -> dict:
    start = time.perf_counter()
    cert = certify_eigenpair_2d(psi, grid, isolate=True)
    elapsed = time.perf_counter() - start
    width = cert.width
    return {
        "valid": cert.valid,
        "width": width,
        "time_s": elapsed,
        "state_index": cert.state_index,
        "reason": cert.reason,
    }


def _arb(matrix: np.ndarray, k: int) -> dict:
    import flint

    start = time.perf_counter()
    eig = flint.acb_mat(matrix.tolist()).eig(multiple=True)
    elapsed = time.perf_counter() - start
    # eig() returns the eigenvalues in no particular order; sort by midpoint
    mid = [float(v.real) for v in eig]
    order = np.argsort(mid)
    rows = []
    for idx in order[:k]:
        v = eig[int(idx)]
        rad = float(v.real.rad()) if hasattr(v.real, "rad") else float(abs(v.real - mid[int(idx)]))
        im_rad = float(v.imag.rad()) if hasattr(v.imag, "rad") else 0.0
        rows.append({"mid": mid[int(idx)], "radius": rad, "imag_radius": im_rad})
    return {"time_s": elapsed, "eigenvalues": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=21)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"n_grid": args.n, "method": "Arb acb_mat.eig vs this certificate",
              "cases": []}

    for name in ("well2d", "harmonic2d"):
        grid = _grid(name, args.n)
        matrix = _sparse_operator(grid, 0.0).toarray()
        values, vectors = np.linalg.eigh(matrix)
        arb = _arb(matrix, 4)

        pair = None
        if len(arb["eigenvalues"]) >= 3:
            e1, e2 = arb["eigenvalues"][1], arb["eigenvalues"][2]
            pair = {
                "mid_gap": abs(e2["mid"] - e1["mid"]),
                "width_sum": e1["radius"] + e2["radius"],
                "separable": abs(e2["mid"] - e1["mid"]) > (e1["radius"] + e2["radius"]),
            }

        for state in (0, 1):
            psi = _embed(vectors[:, state], grid)
            ours = _ours(psi, grid)
            arb_row = arb["eigenvalues"][state]
            report["cases"].append({
                "potential": name,
                "state": state,
                "dense_eigenvalue": float(values[state]),
                "ours": ours,
                "arb": {
                    "mid": arb_row["mid"],
                    "width": 2.0 * arb_row["radius"],
                    "time_s": arb["time_s"],
                },
                "degeneracy": float(values[2] - values[1]) if name == "well2d" else None,
                "arb_pair": pair,
            })
        del matrix

    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        f"# Verified-solver comparison ({args.n}x{args.n})",
        "",
        "| case | state | dense lambda | ours: width | ours: time | Arb: width "
        "| Arb: time | Arb state index |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in report["cases"]:
        ours = c["ours"]
        arb = c["arb"]
        lines.append(
            f"| {c['potential']} | {c['state']} | {c['dense_eigenvalue']:.10f} "
            f"| {'refused' if not ours['valid'] else format(ours['width'], '.3e')} "
            f"| {ours['time_s']*1e3:.1f} ms "
            f"| {arb['width']:.3e} | {arb['time_s']:.2f} s | none |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8", "replace"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
