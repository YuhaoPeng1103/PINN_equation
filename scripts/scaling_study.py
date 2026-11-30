"""规模化实验：惯性计数与证书在 2D/3D、不同网格上的代价。

论文 §2.2 只给了 81×81 的计数耗时（0.03 s）和一个 N=2001 的一维数字。
审稿人自然会问两件事：(a) 这套东西在更大的二维网格上怎么长；(b) 三维
能不能做。本脚本把这两件事测成一张表，写入 ``runs/scaling/summary.json``，
正文的数和表都由它生成（``paper/make_tables.py``）。

测的东西
--------
1. ``count_2d``：``count_eigenvalues_below_2d`` 在 n=41..121 上的中位耗时
   与 L+U 的非零元个数；
2. ``count_3d``：``count_eigenvalues_below_3d`` 在 n=15..41 上的同一组量；
3. ``reorder_3d``：同一矩阵 NATURAL 排序与对称 RCM 置换的填充与耗时对比
   （惯性在合同变换下不变，所以置换合法；这是三维可行的关键）；
4. ``certificates``：三维基态证书——可分谐振子（参考值由一维离散谱的
   Kronecker 和给出，与网络、ARPACK 都无关）与不可分势
   V=½r²+x²y²z²（参考值由稠密 LAPACK 给出，n≤15）。

用法：
    python scripts/scaling_study.py            # 完整
    python scripts/scaling_study.py --quick    # 跳过 n=41 的三维计数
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
    count_eigenvalues_below_2d,
    _sparse_operator,
)
from nnschrodinger.solver.certify3d import (  # noqa: E402
    make_grid_3d,
    _sparse_operator_3d,
    _symmetric_reordering,
    approximate_spectrum_3d,
    certify_eigenpair_3d,
    count_eigenvalues_below_3d,
)


def _median_time(fn, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def _factor_count(matrix, reorder: bool):
    """One no-pivot factorisation: (negative-pivot count, L+U nonzeros, seconds)."""
    from scipy.sparse.linalg import splu

    mat = matrix.tocsc()
    if reorder:
        P, _ = _symmetric_reordering(mat)
        mat = (P @ mat @ P.T).tocsc()
    t0 = time.perf_counter()
    lu = splu(
        mat,
        permc_spec="NATURAL",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    seconds = time.perf_counter() - t0
    pivots = lu.U.diagonal()
    assert np.all(np.abs(pivots) > 0.0)
    return int(np.count_nonzero(pivots < 0.0)), int(lu.L.nnz + lu.U.nnz), seconds


def _count_scan_2d(sizes, repeat: int):
    rows = []
    for n in sizes:
        axis = np.linspace(0.0, 1.0, n)
        X, Y = np.meshgrid(axis, axis, indexing="ij")
        grid = Grid2D(axis, axis, 0.5 * (X**2 + Y**2))
        shift = 1.0
        matrix = _sparse_operator(grid, shift)
        counts, fills, times = [], [], []
        for _ in range(repeat):
            c, f, t = _factor_count(matrix, reorder=False)
            counts.append(c)
            fills.append(f)
            times.append(t)
        assert len(set(counts)) == 1
        assert count_eigenvalues_below_2d(grid, shift) == counts[0]
        rows.append(
            {
                "n": n,
                "unknowns": grid.n_interior,
                "count": counts[0],
                "seconds": float(np.median(times)),
                "seconds_min": float(np.min(times)),
                "seconds_max": float(np.max(times)),
                "fill": fills[0],
            }
        )
        print(f"2D n={n:4d} N={grid.n_interior:6d} count {np.median(times)*1e3:8.1f} ms "
              f"fill {fills[0]:9d}")
    return rows


def _count_scan_3d(sizes, repeat: int):
    rows = []
    for n in sizes:
        grid = make_grid_3d(n, 6.0, lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2), center=True)
        shift = 1.0
        matrix = _sparse_operator_3d(grid, shift)
        counts, fills, times = [], [], []
        # the n=41 factorisation takes minutes; one sample is enough there
        for _ in range(repeat if n <= 31 else 1):
            c, f, t = _factor_count(matrix, reorder=True)
            counts.append(c)
            fills.append(f)
            times.append(t)
        assert len(set(counts)) == 1
        assert count_eigenvalues_below_3d(grid, shift) == counts[0]
        rows.append(
            {
                "n": n,
                "unknowns": grid.n_interior,
                "count": counts[0],
                "seconds": float(np.median(times)),
                "seconds_min": float(np.min(times)),
                "seconds_max": float(np.max(times)),
                "fill": fills[0],
            }
        )
        print(f"3D n={n:4d} N={grid.n_interior:6d} count {np.median(times):8.2f} s "
              f"fill {fills[0]:9d}")
    return rows


def _reorder_comparison(n: int = 25):
    from scipy.sparse.linalg import splu

    grid = make_grid_3d(n, 1.0, lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2))
    matrix = _sparse_operator_3d(grid, 1.0)

    def factor(mat):
        t0 = time.perf_counter()
        lu = splu(
            mat.tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        return time.perf_counter() - t0, int(lu.L.nnz + lu.U.nnz)

    t_nat, fill_nat = factor(matrix)
    P, _ = _symmetric_reordering(matrix)
    t_rcm, fill_rcm = factor(P @ matrix @ P.T)
    print(f"3D n={n}: NATURAL {t_nat:.2f} s / {fill_nat} nnz, "
          f"RCM {t_rcm:.2f} s / {fill_rcm} nnz")
    return {
        "n": n,
        "unknowns": grid.n_interior,
        "natural_seconds": t_nat,
        "natural_fill": fill_nat,
        "rcm_seconds": t_rcm,
        "rcm_fill": fill_rcm,
    }


def _reference_1d(n: int, length: float, potential, center: bool = True) -> np.ndarray:
    from scipy.linalg import eigh_tridiagonal

    lo = -0.5 * length if center else 0.0
    axis = np.linspace(lo, lo + length, n)
    h = axis[1] - axis[0]
    diag = 1.0 / h**2 + potential(axis[1:-1])
    off = np.full(axis.size - 3, -0.5 / h**2)
    return np.sort(eigh_tridiagonal(diag, off, eigvals_only=True))


def _potential_3d(name):
    if name == "harmonic":
        return lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2)
    if name == "anharmonic":
        # the 3-D member of the anharmonic family used in two dimensions:
        # separable only after a rotation, so the count cannot use Kronecker sums
        return lambda X, Y, Z: 0.5 * (X**2 + Y**2 + Z**2) + 0.5 * X**2 * Y**2
    if name == "coulomb":
        # softened Coulomb centre: the standard model of a donor or a quantum
        # dot.  Bounded at the origin, so the grid sees a finite potential, but
        # the eigenfunction keeps a Coulomb-like cusp there.
        return lambda X, Y, Z: -1.0 / np.sqrt(X**2 + Y**2 + Z**2 + 1.0)
    raise ValueError(name)


def _certificate_3d(n: int, name: str):
    from scipy.sparse.linalg import eigsh

    length = 6.0
    grid = make_grid_3d(n, length, _potential_3d(name), center=True)
    op = _sparse_operator_3d(grid, 0.0).tocsr()
    P, perm = _symmetric_reordering(op)
    op = (P @ op @ P.T).tocsr()
    t0 = time.perf_counter()
    values, vectors = eigsh(op, k=3, sigma=-1.0, which="LM")
    t_solve = time.perf_counter() - t0
    order = np.argsort(values)
    # y = P x  =>  x = y[argsort(perm)] : undo the symmetric reordering
    psi_flat = vectors[:, order[0]][np.argsort(perm)]
    psi = np.zeros(grid.shape)
    psi[1:-1, 1:-1, 1:-1] = psi_flat.reshape(n - 2, n - 2, n - 2)
    approx = np.sort(values)
    t0 = time.perf_counter()
    cert = certify_eigenpair_3d(psi, grid, isolate=True, approx=approx)
    t_cert = time.perf_counter() - t0

    # A perturbed copy: the certificate is source-agnostic, so a synthetic
    # perturbation of known relative size calibrates width against true error
    # in three dimensions without a training run.
    t = np.linspace(0.0, 1.0, n - 2)
    field = np.einsum("i,j,k->ijk", np.sin(np.pi * t), np.sin(np.pi * t), np.sin(np.pi * t))
    field /= np.linalg.norm(field)
    base = psi[1:-1, 1:-1, 1:-1]
    noisy = np.zeros(grid.shape)
    noisy[1:-1, 1:-1, 1:-1] = base + 1e-3 * np.linalg.norm(base) * field
    t0 = time.perf_counter()
    cert_pert = certify_eigenpair_3d(noisy, grid, isolate=True, approx=approx)
    t_cert_pert = time.perf_counter() - t0

    if name == "harmonic":
        one_d = _reference_1d(n, length, lambda x: 0.5 * x**2)
        reference = float(3.0 * one_d[0])
        reference_source = "Kronecker sum of three 1-D discrete eigenvalues"
    elif name in ("coulomb", "anharmonic") and n == 21:
        reference = float(
            np.linalg.eigvalsh(_sparse_operator_3d(grid, 0.0).toarray())[0]
        )
        reference_source = "dense LAPACK (eigvalsh) of the same matrix"
    else:
        reference = None
        reference_source = "none (matrix too large for a dense reference)"

    row = {
        "dimension": 3,
        "potential": name,
        "n": n,
        "unknowns": grid.n_interior,
        "energy": cert.energy,
        "residual": cert.residual_norm,
        "valid": cert.valid,
        "reason": cert.reason,
        "width": cert.width,
        "angle_bound": cert.eigenfunction_angle_bound,
        "state_index": cert.state_index,
        "reference": reference,
        "reference_source": reference_source,
        "abs_error": None if reference is None else abs(cert.energy - reference),
        "contains_reference": (
            None
            if reference is None
            else bool(cert.valid and cert.interval_lower <= reference <= cert.interval_upper)
        ),
        "solve_seconds": t_solve,
        "certificate_seconds": t_cert,
        "ratio_certificate_to_solve": t_cert / t_solve if t_solve > 0 else None,
        "perturbed": {
            "relative_size": 1e-3,
            "valid": cert_pert.valid,
            "reason": cert_pert.reason,
            "width": cert_pert.width,
            "angle_bound": cert_pert.eigenfunction_angle_bound,
            "abs_error": (
                None if reference is None else abs(cert_pert.energy - reference)
            ),
            "width_over_error": (
                cert_pert.width / abs(cert_pert.energy - reference)
                if cert_pert.valid
                and reference is not None
                and abs(cert_pert.energy - reference) > 0
                else None
            ),
            "certificate_seconds": t_cert_pert,
        },
    }
    p = row["perturbed"]
    print(f"3D n={n} {name}: valid={cert.valid} width={cert.width} "
          f"contains={row['contains_reference']}; perturbed valid={p['valid']} "
          f"width={p['width']} ratio={p['width_over_error']} "
          f"cert {t_cert:.2f} s / solve {t_solve:.2f} s")
    return row


def _coulomb_continuum() -> float:
    """Continuum ground energy of -1/sqrt(r^2+1) by the radial equation.

    u(r) = r psi(r) obeys -u''/2 + V u = E u with u(0) = u(R) = 0; a fine
    finite-difference solve on (0, 30] gives the eigenvalue to ~1e-8, which is
    far below the discretization gap of the three-dimensional grids.
    """
    from scipy.linalg import eigh_tridiagonal

    count, radius = 40000, 30.0
    r = np.linspace(0.0, radius, count + 2)[1:-1]
    h = radius / (count + 1)
    diag = 1.0 / h**2 - 1.0 / np.sqrt(r**2 + 1.0)
    off = np.full(r.size - 1, -0.5 / h**2)
    return float(np.min(eigh_tridiagonal(diag, off, eigvals_only=True)))


def _slope(rows) -> float:
    x = np.log([r["unknowns"] for r in rows])
    y = np.log([r["seconds"] for r in rows])
    return float(np.polyfit(x, y, 1)[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs/scaling/summary.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    two = _count_scan_2d((41, 61, 81, 101, 121), args.repeat)
    three_sizes = (15, 21, 25, 31) if args.quick else (15, 21, 25, 31, 41)
    three = _count_scan_3d(three_sizes, args.repeat)
    reorder = _reorder_comparison(25)
    certs = [_certificate_3d(31, "harmonic"), _certificate_3d(21, "coulomb")]

    continuum = _coulomb_continuum()
    for row in certs:
        if row["potential"] == "coulomb":
            row["continuum"] = continuum
            row["continuum_source"] = "radial equation on (0,30], 40000 nodes"

    payload = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.platform(),
        },
        "count_2d": two,
        "count_3d": three,
        "reorder_3d": reorder,
        "slope_2d": _slope(two),
        "slope_3d": _slope(three),
        "certificates": certs,
        "coulomb_continuum": continuum,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"log-log slope: 2D {payload['slope_2d']:.2f}, 3D {payload['slope_3d']:.2f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
