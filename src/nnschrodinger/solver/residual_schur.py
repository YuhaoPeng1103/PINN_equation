"""Residual-corrected two-sided Schur hierarchy and near/far Gram-tail bounds.

This module implements two certified continuations of ``continuum_spectral``:

1. **Residual-corrected Schur hierarchy** (finite-band cosine potentials):
   Given an approximate tail solve ``X ≈ C(t)^{-1} B`` with residual
   ``R = B - C X`` and quadratic form ``K_X = B* X + X* B - X* C X``,
   the exact identity

       B* C^{-1} B = K_X + R* C^{-1} R

   gives two-sided certified Schur envelopes without trusting ``X``:

       S_lo^X(t) = A - t I - K_X - R* D_-(t)^{-1} R
                 ⪯ S(t)
                 ⪯ A - t I - K_X - R* D_+(t)^{-1} R = S_hi^X(t).

   With defect correction ``X_{j+1} = X_j + D_0^{-1} (B - C X_j)`` where
   ``D_0 = Q (T + c - t) Q`` and ``c = (v_- + v_+) / 2``, ``r = (v_+ - v_-) / 2``,
   the residual satisfies ``R_{j+1} = -E D_0^{-1} R_j`` with contraction factor
   ``q = r / (tau_Q + c - t) < 1`` whenever ``t < tau_Q + v_-``. Thus the
   envelope separation scales as ``O(M^{-4(j+1)})`` at fixed low index and
   converges geometrically as ``O(q^{2j})`` at fixed retained cutoff ``M``.

2. **Multi-resolution near/far weighted Gram tail** (discontinuous box potentials):
   Splitting ``Q = Q_near + Q_far`` with exact far-tail Gram matrix
   ``G_far = G - B_near* B_near`` yields genuine two-sided kinetically
   weighted envelopes for operators with infinite coupling tails.

All verified operations use ``python-flint`` Arb ball arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, product

from flint import arb, arb_mat

from nnschrodinger.solver.continuum_spectral import (
    CountBounds,
    Rows,
    _ball,
    _product_sign,
    _sine_times_cosine,
    _step_1d_matrix,
)
from nnschrodinger.solver.verified_inertia import reduced_inertia

Mode = tuple[int, ...]
SparseVec = dict[int, arb]
CouplingMap = dict[Mode, SparseVec]


def _multiply_mode_by_potential(
    mode: Mode,
    terms: dict[tuple[int, ...], int | Fraction],
    constant_shift: Fraction = Fraction(0),
) -> list[tuple[Mode, Fraction]]:
    """Exact action of (V - constant_shift) on a single Dirichlet sine mode."""
    column: dict[Mode, Fraction] = {}
    if constant_shift:
        column[mode] = -constant_shift
    for freq, coefficient in terms.items():
        if not coefficient:
            continue
        for factors in product(*(_sine_times_cosine(n, f) for n, f in zip(mode, freq))):
            target = tuple(index for index, _ in factors)
            weight = Fraction(coefficient)
            for _, factor in factors:
                weight *= factor
            if weight:
                column[target] = column.get(target, Fraction(0)) + weight
    return [(target, weight) for target, weight in column.items() if weight]


def _add_rank1_upper(
    rows: Rows,
    vec: SparseVec,
    scale: arb,
    sign: int = -1,
) -> None:
    """Update upper-triangular ``rows`` by ``sign * scale * vec * vec^T``."""
    keys = sorted(vec)
    for pos, j in enumerate(keys):
        vj = vec[j] * scale
        rj = rows[j]
        for k in keys[pos:]:
            delta = vj * vec[k]
            rj[k] = rj.get(k, arb(0)) + delta if sign > 0 else rj.get(k, arb(0)) - delta


def _add_sym_outer_upper(
    rows: Rows,
    u: SparseVec,
    v: SparseVec,
    sign: int = -1,
) -> None:
    """Update upper-triangular ``rows`` by ``sign * (u * v^T + v * u^T) / 2``."""
    half = arb(1) / 2
    # Wait: for our telescoping identity R_k* Z_k and Z_k* R_{k+1},
    # we sum over all modes m: r_m * z_m^T. Each sum is mathematically symmetric,
    # so we symmetrize each (j, k) pair explicitly in ball arithmetic.
    for j, uj in u.items():
        for k, vk in v.items():
            if j <= k:
                delta = uj * vk * (1 if j == k else half)
                rows[j][k] = rows[j].get(k, arb(0)) + (delta if sign > 0 else -delta)
            else:
                delta = uj * vk * half
                rows[k][j] = rows[k].get(j, arb(0)) + (delta if sign > 0 else -delta)


def _apply_shifted_tail_operator(
    residual: CouplingMap,
    divisor: dict[Mode, arb],
    retained_set: set[Mode],
    terms_shifted: dict[tuple[int, ...], Fraction],
    kinetic_weights: list[arb],
) -> tuple[CouplingMap, CouplingMap]:
    """Given R_k, return (Z_k = D_0^{-1} R_k, R_{k+1} = -Q(V - c)Q Z_k).

    Caches the exact rational sparse action of (V - c) on each omitted mode.
    """
    z_map: CouplingMap = {}
    r_next: CouplingMap = {}
    for mode, r_vec in residual.items():
        inv_d = 1 / divisor[mode]
        z_vec = {j: val * inv_d for j, val in r_vec.items()}
        z_map[mode] = z_vec
        for target, weight in _multiply_mode_by_potential(mode, terms_shifted):
            if target in retained_set:
                continue
            w_ball = -_ball(weight)  # minus sign from R_{k+1} = -E Z_k
            dest = r_next.setdefault(target, {})
            for j, val in z_vec.items():
                dest[j] = dest.get(j, arb(0)) + w_ball * val
    return z_map, r_next


@dataclass(frozen=True)
class CosineResidualSector:
    """One symmetry sector of a finite-band cosine potential with defect-correction support."""

    modes: tuple[Mode, ...]
    ritz: Rows
    tail_kinetic: arb
    potential_min: arb
    potential_max: arb
    potential_center: Fraction
    terms_shifted: dict[tuple[int, ...], Fraction]
    kinetic_weights: tuple[arb, ...]
    coupling: CouplingMap
    retained_set: frozenset[Mode]

    def contraction_factor(self, shift: float) -> arb:
        """Rigorous upper bound on q = r / (tau_Q + c - t)."""
        shift_ball = _ball(shift)
        center = _ball(self.potential_center)
        radius = (self.potential_max - self.potential_min) / 2
        denom = self.tail_kinetic + center - shift_ball
        if not denom > radius:
            raise ValueError("shift reaches or exceeds the positive-tail threshold")
        return radius / denom

    def _mode_kinetic(self, mode: Mode) -> arb:
        return sum(k * n * n for k, n in zip(self.kinetic_weights, mode))

    def residual_sequence(
        self, shift: float, order: int
    ) -> tuple[Rows, CouplingMap, arb]:
        """Compute (K_{X_j}, R_j, q) for defect-correction order j = ``order``.

        Note: returns the *shifted* Ritz-minus-K matrix ``A - tI - K_{X_j}``
        already on the upper triangle, plus the final residual ``R_j`` and
        contraction factor ``q``.
        """
        if order < 0:
            raise ValueError("order must be nonnegative")
        shift_ball = _ball(shift)
        center = _ball(self.potential_center)
        radius = (self.potential_max - self.potential_min) / 2
        denom_floor = self.tail_kinetic + center - shift_ball
        if not denom_floor > radius:
            raise ValueError("shift reaches or exceeds the verified tail threshold")
        q_bound = radius / denom_floor

        base = [row.copy() for row in self.ritz]
        for idx, row in enumerate(base):
            row[idx] -= shift_ball

        if order == 0:
            return base, self.coupling, q_bound

        # Build exact diagonal divisor D_0 = tau_m + c - t on visited modes.
        r_curr: CouplingMap = self.coupling
        div_cache: dict[Mode, arb] = {}
        # Precompute kinetic multiplier cache for terms_shifted.
        for step in range(order):
            for mode in r_curr:
                if mode not in div_cache:
                    val = self._mode_kinetic(mode) + center - shift_ball
                    if not val > radius:
                        raise ValueError("omitted mode violates positive-tail threshold")
                    div_cache[mode] = val

            z_curr: CouplingMap = {}
            r_next: CouplingMap = {}
            for mode, r_vec in r_curr.items():
                inv_d = 1 / div_cache[mode]
                z_vec = {j: val * inv_d for j, val in r_vec.items()}
                z_curr[mode] = z_vec
                # Accumulate -R_k^T Z_k into base (since K_{k+1} = K_k + R_k^T Z_k + Z_k^T R_{k+1}).
                _add_rank1_upper(base, r_vec, inv_d, sign=-1)
                for target, weight in _multiply_mode_by_potential(mode, self.terms_shifted):
                    if target in self.retained_set:
                        continue
                    w_ball = -_ball(weight)
                    dest = r_next.setdefault(target, {})
                    for j, val in z_vec.items():
                        dest[j] = dest.get(j, arb(0)) + w_ball * val

            # Accumulate -Z_k^T R_{k+1} into base (symmetrized).
            # Note: R_{k+1} = -E Z_k, so -Z_k^T R_{k+1} = +Z_k^T E Z_k.
            for mode, r_next_vec in r_next.items():
                z_vec = z_curr.get(mode)
                if z_vec is None:
                    continue
                _add_sym_outer_upper(base, z_vec, r_next_vec, sign=-1)

            r_curr = r_next

        return base, r_curr, q_bound

    def envelopes(
        self, shift: float, order: int = 0
    ) -> tuple[Rows, Rows, arb, int]:
        """Return ``(S_lo^{X_j}, S_hi^{X_j}, q, n_residual_modes)``."""
        shift_ball = _ball(shift)
        base, r_final, q_bound = self.residual_sequence(shift, order)
        lower = [row.copy() for row in base]
        upper = [row.copy() for row in base]

        v_min = self.potential_min
        v_max = self.potential_max
        for mode, r_vec in r_final.items():
            tau_m = self._mode_kinetic(mode)
            inv_lo = 1 / (tau_m + v_min - shift_ball)
            inv_hi = 1 / (tau_m + v_max - shift_ball)
            _add_rank1_upper(lower, r_vec, inv_lo, sign=-1)
            _add_rank1_upper(upper, r_vec, inv_hi, sign=-1)

        return lower, upper, q_bound, len(r_final)

    def count_bounds(self, shift: float, order: int = 0) -> tuple[CountBounds, arb, int]:
        """Return ``(CountBounds, q_bound, n_residual_modes)`` at fixed ``order``."""
        lower, upper, q_bound, n_modes = self.envelopes(shift, order)
        n_hi = reduced_inertia(upper)
        n_lo = reduced_inertia(lower)
        minimum = 0 if n_hi is None else n_hi
        maximum = None if n_lo is None else n_lo
        return CountBounds(minimum, maximum), q_bound, n_modes

    def adaptive_count(
        self, shift: float, max_order: int = 3
    ) -> tuple[CountBounds, int, arb, int]:
        """Adaptively increase correction order ``j = 0, ..., max_order`` until exact."""
        best_min = 0
        best_max: int | None = None
        last_q = arb(0)
        last_modes = 0
        for order in range(max_order + 1):
            cb, q_bound, n_modes = self.count_bounds(shift, order)
            last_q = q_bound
            last_modes = n_modes
            if cb.minimum > best_min:
                best_min = cb.minimum
            if cb.maximum is not None:
                best_max = cb.maximum if best_max is None else min(best_max, cb.maximum)
            if best_max is not None and best_min == best_max:
                return CountBounds(best_min, best_max), order, q_bound, n_modes
        return CountBounds(best_min, best_max), max_order, last_q, last_modes

    def envelope_separation_bound(self, shift: float, order: int) -> arb:
        """Exact diagonal-weighted operator-norm upper bound on ``S_hi^{X_j} - S_lo^{X_j}``."""
        shift_ball = _ball(shift)
        _, r_final, _ = self.residual_sequence(shift, order)
        v_min = self.potential_min
        v_max = self.potential_max
        diff_v = v_max - v_min
        total = arb(0)
        for mode, r_vec in r_final.items():
            tau_m = self._mode_kinetic(mode)
            weight = diff_v / ((tau_m + v_min - shift_ball) * (tau_m + v_max - shift_ball))
            row_sq = sum(val * val for val in r_vec.values())
            total += weight * row_sq
        return total  # Frobenius upper bound on ||S_hi - S_lo||_2


def build_cosine_residual_sectors(
    cutoff: int,
    terms: dict[tuple[int, ...], int | Fraction],
    lengths: tuple[int | Fraction, ...],
) -> list[CosineResidualSector]:
    """Build symmetry-reduced sectors supporting residual-corrected Schur hierarchy."""
    if cutoff < 1 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("positive cutoff and box lengths are required")
    dimension = len(lengths)
    if any(len(freq) != dimension or any(f < 0 for f in freq) for freq in terms):
        raise ValueError("invalid cosine frequencies")

    frequencies = [set(freq[axis] for freq in terms) - {0} for axis in range(dimension)]
    if all(len(axis) <= 1 for axis in frequencies):
        corners = [
            sum(coefficient * _product_sign(freq, signs) for freq, coefficient in terms.items())
            for signs in product((-1, 1), repeat=dimension)
        ]
        v_min_f, v_max_f = min(Fraction(x) for x in corners), max(Fraction(x) for x in corners)
    else:
        constant = Fraction(terms.get((0,) * dimension, 0))
        radius = sum(abs(Fraction(coeff)) for freq, coeff in terms.items() if any(freq))
        v_min_f, v_max_f = constant - radius, constant + radius

    v_center_f = (v_min_f + v_max_f) / 2
    terms_shifted: dict[tuple[int, ...], Fraction] = {
        k: Fraction(v) for k, v in terms.items() if v
    }
    zero_key = (0,) * dimension
    new_const = terms_shifted.get(zero_key, Fraction(0)) - v_center_f
    if new_const:
        terms_shifted[zero_key] = new_const
    elif zero_key in terms_shifted:
        del terms_shifted[zero_key]

    kinetic = tuple(arb.pi() ** 2 / (2 * _ball(length) ** 2) for length in lengths)
    parities = [(None,) if any(f % 2 for f in axis) else (1, 0) for axis in frequencies]
    sectors = []
    for sector in product(*parities):
        axes = [
            tuple(n for n in range(1, cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        if not all(axes):
            raise ValueError("cutoff must cover every reflection sector")
        modes = tuple(product(*axes))
        indices = {mode: j for j, mode in enumerate(modes)}
        rows: Rows = [{j: sum(k * n * n for k, n in zip(kinetic, mode))} for j, mode in enumerate(modes)]
        omitted: CouplingMap = {}
        for j, mode in enumerate(modes):
            for target, weight in _multiply_mode_by_potential(mode, terms):
                k = indices.get(target)
                if k is None:
                    omitted.setdefault(target, {})[j] = _ball(weight)
                elif j <= k:
                    rows[j][k] = rows[j].get(k, arb(0)) + _ball(weight)

        low = sum(k * axis[0] ** 2 for k, axis in zip(kinetic, axes))
        gaps = [
            k * ((axis[-1] + (1 if parity is None else 2)) ** 2 - axis[0] ** 2)
            for k, axis, parity in zip(kinetic, axes, sector)
        ]
        tail_floor = low.lower() + min(gap.lower() for gap in gaps)
        sectors.append(
            CosineResidualSector(
                modes=modes,
                ritz=rows,
                tail_kinetic=tail_floor,
                potential_min=_ball(v_min_f),
                potential_max=_ball(v_max_f),
                potential_center=v_center_f,
                terms_shifted=terms_shifted,
                kinetic_weights=kinetic,
                coupling=omitted,
                retained_set=frozenset(modes),
            )
        )
    return sectors


def residual_count_bounds(
    sectors: list[CosineResidualSector], shift: float, order: int = 0
) -> CountBounds:
    """Sum verified count bounds across sectors at fixed correction ``order``."""
    minimum = 0
    maximum = 0
    unresolved = False
    for sector in sectors:
        cb, _, _ = sector.count_bounds(shift, order)
        minimum += cb.minimum
        if cb.maximum is None:
            unresolved = True
        else:
            maximum += cb.maximum
    return CountBounds(minimum, None if unresolved else maximum)


# ---------------------------------------------------------------------------
# Priority 2: Multi-resolution near/far weighted Gram tail for step potentials
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NearFarStepBlock:
    """A discontinuous box-potential sector with near/far omitted-mode split.

    For ``Q = Q_near + Q_far``:
      * ``S_lo = A - tI - sum_{m in Q_near} b_m b_m^T / (tau_m + v_- - t)
                        - G_far / (tau_far + v_- - t)``
      * ``S_hi = A - tI - sum_{m in Q_near} b_m b_m^T / (tau_m + v_+ - t)``
    where ``G_far = P V^2 P - (P V P)^2 - B_near^T B_near = B_far^T B_far >= 0``.
    """

    modes: tuple[Mode, ...]
    near_modes: tuple[Mode, ...]
    ritz: Rows
    near_kinetic: tuple[arb, ...]
    near_coupling: tuple[SparseVec, ...]
    far_gram: Rows
    far_tail_kinetic: arb
    potential_min: arb
    potential_max: arb

    def envelope(self, shift: float, side: str) -> Rows:
        if side not in ("lower", "upper", "ritz"):
            raise ValueError("side must be lower, upper or ritz")
        shift_ball = _ball(shift)
        rows = [row.copy() for row in self.ritz]
        for idx, row in enumerate(rows):
            row[idx] -= shift_ball
        if side == "ritz":
            return rows

        far_denom = self.far_tail_kinetic + self.potential_min - shift_ball
        if not far_denom > 0:
            raise ValueError("shift reaches the verified far-tail threshold")

        potential = self.potential_min if side == "lower" else self.potential_max
        for tau_m, row_vec in zip(self.near_kinetic, self.near_coupling):
            inv_d = 1 / (tau_m + potential - shift_ball)
            _add_rank1_upper(rows, row_vec, inv_d, sign=-1)

        if side == "lower":
            for j, row in enumerate(self.far_gram):
                rj = rows[j]
                for k, entry in row.items():
                    rj[k] = rj.get(k, arb(0)) - entry / far_denom
        return rows

    def count_bounds(self, shift: float) -> CountBounds:
        try:
            lower = self.envelope(shift, "lower")
            upper = self.envelope(shift, "upper")
        except ValueError:
            n_hi = reduced_inertia(self.envelope(shift, "ritz"))
            return CountBounds(0 if n_hi is None else n_hi, None)
        n_hi = reduced_inertia(upper)
        n_lo = reduced_inertia(lower)
        return CountBounds(0 if n_hi is None else n_hi, None if n_lo is None else n_lo)


def build_near_far_step_box(
    cutoff: int,
    near_cutoff: int,
    boxes: list[tuple[int | Fraction, tuple[tuple[int | Fraction, int | Fraction], ...]]],
    lengths: tuple[int | Fraction, ...],
) -> list[NearFarStepBlock]:
    """Build multi-resolution near/far weighted Gram blocks for box potentials."""
    if cutoff < 1 or near_cutoff < cutoff:
        raise ValueError("require 1 <= cutoff <= near_cutoff")
    dimension = len(lengths)
    if not boxes:
        raise ValueError("at least one box term is required")

    scaled_boxes: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    for weight, bounds in boxes:
        if len(bounds) != dimension:
            raise ValueError("box dimension must match lengths")
        scaled_axes = []
        for (a, b), length in zip(bounds, lengths):
            fa = Fraction(a) / Fraction(length)
            fb = Fraction(b) / Fraction(length)
            if not (0 <= fa < fb <= 1):
                raise ValueError("box interval must satisfy 0 <= a < b <= length")
            scaled_axes.append((fa, fb))
        scaled_boxes.append((Fraction(weight), tuple(scaled_axes)))

    # Exact piecewise-constant extrema.
    grid_points = []
    for axis in range(dimension):
        pts = sorted(
            {Fraction(0), Fraction(1)}
            | {b[axis][0] for _, b in scaled_boxes}
            | {b[axis][1] for _, b in scaled_boxes}
        )
        grid_points.append([Fraction(pts[i] + pts[i + 1], 2) for i in range(len(pts) - 1)])
    cell_values = []
    for midpoints in product(*grid_points):
        val = Fraction(0)
        for weight, bounds in scaled_boxes:
            if all(a <= m <= b for m, (a, b) in zip(midpoints, bounds)):
                val += weight
        cell_values.append(val)
    v_min_f, v_max_f = min(cell_values), max(cell_values)

    sym_axes = [
        all(b[axis][0] + b[axis][1] == 1 for _, b in scaled_boxes)
        for axis in range(dimension)
    ]
    parities = [(1, 0) if sym else (None,) for sym in sym_axes]
    kinetic = [arb.pi() ** 2 / (2 * _ball(length) ** 2) for length in lengths]

    # Pairwise intersections for V^2.
    sq_boxes: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    for w1, b1 in scaled_boxes:
        for w2, b2 in scaled_boxes:
            inter = tuple((max(a1, a2), min(x1, x2)) for (a1, x1), (a2, x2) in zip(b1, b2))
            if all(a < x for a, x in inter):
                sq_boxes.append((w1 * w2, inter))

    def _assemble_rect(
        row_axes: list[tuple[int, ...]],
        col_axes: list[tuple[int, ...]],
        terms: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]],
        symmetric: bool = False,
    ) -> arb_mat:
        row_modes = tuple(product(*row_axes))
        col_modes = tuple(product(*col_axes))
        nr, nc = len(row_modes), len(col_modes)
        mat = arb_mat(nr, nc)
        for weight, bounds in terms:
            if weight == 0:
                continue
            w_ball = _ball(weight)
            # Precompute 1D rectangular matrices on union of modes for each axis.
            union_axes = [tuple(sorted(set(ra) | set(ca))) for ra, ca in zip(row_axes, col_axes)]
            mats_1d = [_step_1d_matrix(ua, a, b) for ua, (a, b) in zip(union_axes, bounds)]
            idx_1d = [{m: i for i, m in enumerate(ua)} for ua in union_axes]
            for r_idx, m_row in enumerate(row_modes):
                c_start = r_idx if symmetric else 0
                for c_idx in range(c_start, nc):
                    m_col = col_modes[c_idx]
                    prod = w_ball
                    for d_i in range(dimension):
                        prod *= mats_1d[d_i][idx_1d[d_i][m_row[d_i]]][idx_1d[d_i][m_col[d_i]]]
                    mat[r_idx, c_idx] += prod
                    if symmetric and r_idx != c_idx:
                        mat[c_idx, r_idx] += prod
        return mat

    blocks: list[NearFarStepBlock] = []
    for sector in product(*parities):
        p_axes = [
            tuple(n for n in range(1, cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        all_axes = [
            tuple(n for n in range(1, near_cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        if not all(p_axes):
            raise ValueError("cutoff must cover every reflection sector")
        p_modes = tuple(product(*p_axes))
        p_set = set(p_modes)
        all_modes = tuple(product(*all_axes))
        near_modes = tuple(m for m in all_modes if m not in p_set)
        n_p = len(p_modes)

        v_pp = _assemble_rect(p_axes, p_axes, scaled_boxes, symmetric=True)
        v2_pp = _assemble_rect(p_axes, p_axes, sq_boxes, symmetric=True)
        gram_total = v2_pp - v_pp * v_pp

        # Assemble B_near = Q_near V P.
        near_kinetic: list[arb] = []
        near_coupling: list[SparseVec] = []
        b_near_sq = arb_mat(n_p, n_p)
        if near_modes:
            # Build 1D overlap matrices once per box term.
            term_1d = []
            for weight, bounds in scaled_boxes:
                if weight == 0:
                    continue
                mats = [_step_1d_matrix(ax, a, b) for ax, (a, b) in zip(all_axes, bounds)]
                idxs = [{m: i for i, m in enumerate(ax)} for ax in all_axes]
                term_1d.append((_ball(weight), mats, idxs))

            b_mat = arb_mat(len(near_modes), n_p)
            for m_idx, m_row in enumerate(near_modes):
                near_kinetic.append(sum(k * n * n for k, n in zip(kinetic, m_row)))
                vec: SparseVec = {}
                for c_idx, m_col in enumerate(p_modes):
                    entry = arb(0)
                    for w_ball, mats, idxs in term_1d:
                        prod = w_ball
                        for d_i in range(dimension):
                            prod *= mats[d_i][idxs[d_i][m_row[d_i]]][idxs[d_i][m_col[d_i]]]
                        entry += prod
                    b_mat[m_idx, c_idx] = entry
                    vec[c_idx] = entry
                near_coupling.append(vec)
            b_near_sq = b_mat.transpose() * b_mat

        far_gram_mat = gram_total - b_near_sq
        far_gram = [{k: far_gram_mat[j, k] for k in range(j, n_p)} for j in range(n_p)]
        ritz = [{k: v_pp[j, k] for k in range(j, n_p)} for j in range(n_p)]
        for j, mode in enumerate(p_modes):
            ritz[j][j] += sum(k * n * n for k, n in zip(kinetic, mode))

        low = sum(k * axis[0] ** 2 for k, axis in zip(kinetic, all_axes))
        gaps = [
            k * ((axis[-1] + (1 if parity is None else 2)) ** 2 - axis[0] ** 2)
            for k, axis, parity in zip(kinetic, all_axes, sector)
        ]
        far_tail_floor = low.lower() + min(gap.lower() for gap in gaps)

        blocks.append(
            NearFarStepBlock(
                modes=p_modes,
                near_modes=near_modes,
                ritz=ritz,
                near_kinetic=tuple(near_kinetic),
                near_coupling=tuple(near_coupling),
                far_gram=far_gram,
                far_tail_kinetic=far_tail_floor,
                potential_min=_ball(v_min_f),
                potential_max=_ball(v_max_f),
            )
        )
    return blocks


def near_far_count_bounds(blocks: list[NearFarStepBlock], shift: float) -> CountBounds:
    minimum = 0
    maximum = 0
    unresolved = False
    for block in blocks:
        cb = block.count_bounds(shift)
        minimum += cb.minimum
        if cb.maximum is None:
            unresolved = True
        else:
            maximum += cb.maximum
    return CountBounds(minimum, None if unresolved else maximum)


# ---------------------------------------------------------------------------
# Unified Theorem (Theorems 2 + 3): Residual-corrected near/far Gram-tail
# Schur envelopes for discontinuous potentials (convergent at fixed dim(P)).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnifiedStepBlock:
    """Discontinuous box-potential sector with finite W = P + Q_near and exact V, V^2.

    Given any float-proposed approximate near-tail solve ``X_N ≈ (Q_N C Q_N)^{-1} Q_N B``,
    form ``u_P = [I_P; -X_N]`` in ``W = P + Q_near``. Then in exact Arb arithmetic:

      * ``M_0   = u_P^T (H_W - t I) u_P = A - t I - K_{X_N}``
      * ``R_N   = Q_N (H_W - t I) u_P = B_N - C_N X_N``
      * ``G_far = u_P^T (V2_W - V_W^2) u_P = R_far^* R_far >= 0``

    giving two-sided certified envelopes of dimension ``dim(P)`` ONLY:

      * ``S_lo = M_0 - R_N^T D_{N,-}^{-1} R_N - G_far / (tau_far + v_- - t)``
      * ``S_hi = M_0 - R_N^T D_{N,+}^{-1} R_N``
    """

    p_modes: tuple[Mode, ...]
    near_modes: tuple[Mode, ...]
    v_w: arb_mat
    v2_w: arb_mat
    tau_w: tuple[arb, ...]
    far_tail_kinetic: arb
    potential_min: arb
    potential_max: arb

    def envelopes(self, shift: float) -> tuple[Rows, Rows, arb]:
        """Return ``(S_lo, S_hi, residual_norm_sq)`` at fixed ``shift``."""
        import numpy as np
        from scipy.linalg import cho_factor, cho_solve

        n_p = len(self.p_modes)
        n_q = len(self.near_modes)
        n_w = n_p + n_q
        shift_ball = _ball(shift)

        far_denom = self.far_tail_kinetic + self.potential_min - shift_ball
        if not far_denom > 0:
            raise ValueError("shift reaches the verified far-tail threshold")

        # Build exact Arb ball matrices: G_w = V2_w - V_w^2, H_w = T_w + V_w - t I.
        g_w = self.v2_w - self.v_w * self.v_w
        h_w = arb_mat(self.v_w)
        for i in range(n_w):
            h_w[i, i] += self.tau_w[i] - shift_ball

        # Propose X_N ≈ (Q_N (H_w - tI) Q_N)^{-1} Q_N B in float64 (zero trust required!).
        u_p = arb_mat(n_w, n_p)
        for i in range(n_p):
            u_p[i, i] = arb(1)
        if n_q > 0:
            c_float = np.array(
                [[float(h_w[n_p + i, n_p + j].mid()) for j in range(n_q)] for i in range(n_q)],
                dtype=np.float64,
            )
            b_float = np.array(
                [[float(h_w[n_p + i, j].mid()) for j in range(n_p)] for i in range(n_q)],
                dtype=np.float64,
            )
            try:
                fac = cho_factor(c_float, lower=True, check_finite=False)
                x_float = cho_solve(fac, b_float, check_finite=False)
            except np.linalg.LinAlgError:
                x_float = np.linalg.solve(c_float, b_float)
            for i in range(n_q):
                for j in range(n_p):
                    u_p[n_p + i, j] = _ball(float(-x_float[i, j]))

        # Exact certified matrices in Arb ball arithmetic.
        hu = h_w * u_p  # (n_w, n_p)
        m0 = u_p.transpose() * hu  # (n_p, n_p) = A - t I - K_{X_N}

        lower = [{k: m0[j, k] for k in range(j, n_p)} for j in range(n_p)]
        upper = [{k: m0[j, k] for k in range(j, n_p)} for j in range(n_p)]

        # Add near-tail residual correction R_N^T D_{N,±}^{-1} R_N (strictly accounts for inexact X_N!).
        if n_q > 0:
            for i in range(n_q):
                tau_m = self.tau_w[n_p + i]
                inv_lo = 1 / (tau_m + self.potential_min - shift_ball)
                inv_hi = 1 / (tau_m + self.potential_max - shift_ball)
                row_vec = {j: hu[n_p + i, j] for j in range(n_p)}
                _add_rank1_upper(lower, row_vec, inv_lo, sign=-1)
                _add_rank1_upper(upper, row_vec, inv_hi, sign=-1)

        # Exact infinite far-tail Gram correction G_far = u_P^T (V2_W - V_W^2) u_P.
        g_far = u_p.transpose() * (g_w * u_p)
        far_norm_sq = sum(g_far[j, j] for j in range(n_p))
        for j in range(n_p):
            rj = lower[j]
            for k in range(j, n_p):
                rj[k] = rj.get(k, arb(0)) - g_far[j, k] / far_denom

        return lower, upper, far_norm_sq

    def count_bounds(self, shift: float) -> CountBounds:
        try:
            lower, upper, _ = self.envelopes(shift)
        except ValueError:
            # Fall back to Ritz lower count only.
            n_p = len(self.p_modes)
            shift_ball = _ball(shift)
            ritz = [
                {k: self.v_w[j, k] + (self.tau_w[j] - shift_ball if j == k else arb(0)) for k in range(j, n_p)}
                for j in range(n_p)
            ]
            n_hi = reduced_inertia(ritz)
            return CountBounds(0 if n_hi is None else n_hi, None)
        n_hi = reduced_inertia(upper)
        n_lo = reduced_inertia(lower)
        return CountBounds(0 if n_hi is None else n_hi, None if n_lo is None else n_lo)


def build_unified_step_box(
    cutoff: int,
    near_cutoff: int,
    boxes: list[tuple[int | Fraction, tuple[tuple[int | Fraction, int | Fraction], ...]]],
    lengths: tuple[int | Fraction, ...],
) -> list[UnifiedStepBlock]:
    """Build ``UnifiedStepBlock`` sectors for any sum of axis-aligned box potentials."""
    if cutoff < 1 or near_cutoff < cutoff:
        raise ValueError("require 1 <= cutoff <= near_cutoff")
    dimension = len(lengths)
    if not boxes:
        raise ValueError("at least one box term is required")

    scaled_boxes: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    for weight, bounds in boxes:
        if len(bounds) != dimension:
            raise ValueError("box dimension must match lengths")
        scaled_axes = []
        for (a, b), length in zip(bounds, lengths):
            fa = Fraction(a) / Fraction(length)
            fb = Fraction(b) / Fraction(length)
            if not (0 <= fa < fb <= 1):
                raise ValueError("box interval must satisfy 0 <= a < b <= length")
            scaled_axes.append((fa, fb))
        scaled_boxes.append((Fraction(weight), tuple(scaled_axes)))

    grid_points = []
    for axis in range(dimension):
        pts = sorted(
            {Fraction(0), Fraction(1)}
            | {b[axis][0] for _, b in scaled_boxes}
            | {b[axis][1] for _, b in scaled_boxes}
        )
        grid_points.append([Fraction(pts[i] + pts[i + 1], 2) for i in range(len(pts) - 1)])
    cell_values = []
    for midpoints in product(*grid_points):
        val = Fraction(0)
        for weight, bounds in scaled_boxes:
            if all(a <= m <= b for m, (a, b) in zip(midpoints, bounds)):
                val += weight
        cell_values.append(val)
    v_min_f, v_max_f = min(cell_values), max(cell_values)

    sym_axes = [
        all(b[axis][0] + b[axis][1] == 1 for _, b in scaled_boxes)
        for axis in range(dimension)
    ]
    parities = [(1, 0) if sym else (None,) for sym in sym_axes]
    kinetic = [arb.pi() ** 2 / (2 * _ball(length) ** 2) for length in lengths]

    sq_boxes: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    for w1, b1 in scaled_boxes:
        for w2, b2 in scaled_boxes:
            inter = tuple((max(a1, a2), min(x1, x2)) for (a1, x1), (a2, x2) in zip(b1, b2))
            if all(a < x for a, x in inter):
                sq_boxes.append((w1 * w2, inter))

    def _assemble_on_modes(
        axes_modes: list[tuple[int, ...]],
        ordered_modes: tuple[Mode, ...],
        terms: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]],
    ) -> arb_mat:
        n = len(ordered_modes)
        mat = arb_mat(n, n)
        for weight, bounds in terms:
            if weight == 0:
                continue
            w_ball = _ball(weight)
            mats_1d = [_step_1d_matrix(ax, a, b) for ax, (a, b) in zip(axes_modes, bounds)]
            idx_1d = [{m: i for i, m in enumerate(ax)} for ax in axes_modes]
            for r_idx, m_row in enumerate(ordered_modes):
                for c_idx in range(r_idx, n):
                    m_col = ordered_modes[c_idx]
                    prod = w_ball
                    for d_i in range(dimension):
                        prod *= mats_1d[d_i][idx_1d[d_i][m_row[d_i]]][idx_1d[d_i][m_col[d_i]]]
                    mat[r_idx, c_idx] += prod
                    if r_idx != c_idx:
                        mat[c_idx, r_idx] += prod
        return mat

    blocks: list[UnifiedStepBlock] = []
    for sector in product(*parities):
        p_axes = [
            tuple(n for n in range(1, cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        all_axes = [
            tuple(n for n in range(1, near_cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        if not all(p_axes):
            raise ValueError("cutoff must cover every reflection sector")
        p_modes = tuple(product(*p_axes))
        p_set = set(p_modes)
        all_modes = tuple(product(*all_axes))
        near_modes = tuple(m for m in all_modes if m not in p_set)
        ordered_modes = p_modes + near_modes

        v_w = _assemble_on_modes(all_axes, ordered_modes, scaled_boxes)
        v2_w = _assemble_on_modes(all_axes, ordered_modes, sq_boxes)
        tau_w = tuple(sum(k * m * m for k, m in zip(kinetic, mode)) for mode in ordered_modes)

        low = sum(k * axis[0] ** 2 for k, axis in zip(kinetic, all_axes))
        gaps = [
            k * ((axis[-1] + (1 if parity is None else 2)) ** 2 - axis[0] ** 2)
            for k, axis, parity in zip(kinetic, all_axes, sector)
        ]
        far_tail_floor = low.lower() + min(gap.lower() for gap in gaps)

        blocks.append(
            UnifiedStepBlock(
                p_modes=p_modes,
                near_modes=near_modes,
                v_w=v_w,
                v2_w=v2_w,
                tau_w=tau_w,
                far_tail_kinetic=far_tail_floor,
                potential_min=_ball(v_min_f),
                potential_max=_ball(v_max_f),
            )
        )
    return blocks


def unified_step_count_bounds(blocks: list[UnifiedStepBlock], shift: float) -> CountBounds:
    minimum = 0
    maximum = 0
    unresolved = False
    for block in blocks:
        cb = block.count_bounds(shift)
        minimum += cb.minimum
        if cb.maximum is None:
            unresolved = True
        else:
            maximum += cb.maximum
    return CountBounds(minimum, None if unresolved else maximum)
