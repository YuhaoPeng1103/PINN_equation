"""Verified spectral counts for Dirichlet Schrödinger operators on boxes.

All intersections with the continuous operator use ball arithmetic. The
finite matrices enclose analytic integrals of the given potential.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, product

from flint import arb, arb_mat, fmpq


Rows = list[dict[int, arb]]  # Upper triangle, with implicit zeros.


def _ball(value: int | float | Fraction) -> arb:
    value = Fraction(value)
    return arb(fmpq(value.numerator, value.denominator))


def _inertia(rows: Rows) -> int | None:
    """Enclose each no-pivot LDL pivot. Refuse an unresolved sign."""
    rows = [row.copy() for row in rows]
    negative = 0
    for index, row in enumerate(rows):
        pivot = row.get(index, arb(0))
        if pivot < 0:
            negative += 1
        elif not pivot > 0:
            return None
        neighbors = sorted((j, entry) for j, entry in row.items() if j > index)
        for position, (j, entry) in enumerate(neighbors):
            factor = entry / pivot
            for k, other in neighbors[position:]:
                rows[j][k] = rows[j].get(k, arb(0)) - factor * other
    return negative


@dataclass(frozen=True)
class SpectralBlock:
    """A symmetry sector with A=P H P and a verified description of Q V P."""

    modes: tuple[tuple[int, ...], ...]
    ritz: Rows
    tail_kinetic: arb
    potential_min: arb
    potential_max: arb
    # A finite list of nonzero coupling rows, with their kinetic energies.
    coupling: tuple[tuple[arb, dict[int, arb]], ...] = ()
    # For an infinite coupling use its entire Gram matrix instead.
    tail_gram: Rows | None = None

    def envelope(self, shift: float, side: str) -> Rows:
        """Return an enclosure of a lower/upper Schur form or the Ritz form."""
        if side not in ("lower", "upper", "ritz"):
            raise ValueError("side must be lower, upper or ritz")
        shift_ball = _ball(shift)
        rows = [row.copy() for row in self.ritz]
        for index, row in enumerate(rows):
            row[index] -= shift_ball
        if side == "ritz":
            return rows
        denominator = self.tail_kinetic + self.potential_min - shift_ball
        if not denominator > 0:
            raise ValueError("shift reaches the verified tail threshold")
        if self.tail_gram is not None:
            if side == "lower":
                for j, row in enumerate(self.tail_gram):
                    for k, entry in row.items():
                        rows[j][k] = rows[j].get(k, arb(0)) - entry / denominator
            return rows

        potential = self.potential_min if side == "lower" else self.potential_max
        for energy, coupling_row in self.coupling:
            inverse = 1 / (energy + potential - shift_ball)
            for j, k in combinations_with_replacement(sorted(coupling_row), 2):
                correction = coupling_row[j] * coupling_row[k] * inverse
                rows[j][k] = rows[j].get(k, arb(0)) - correction
        return rows

    def residual_squared(self, coefficients: list[float], shift: float) -> arb:
        """Enclose ||(H-shift)u||² for the specified, unnormalized sine polynomial."""
        if len(coefficients) != len(self.modes):
            raise ValueError("one coefficient is required per mode")
        values = [_ball(value) for value in coefficients]
        residual = [arb(0) for _ in values]
        for j, row in enumerate(self.envelope(shift, "ritz")):
            for k, entry in row.items():
                residual[j] += entry * values[k]
                if k != j:
                    residual[k] += entry * values[j]
        squared = sum(value**2 for value in residual)
        if self.tail_gram is not None:
            for j, row in enumerate(self.tail_gram):
                for k, entry in row.items():
                    factor = 1 if j == k else 2
                    squared += factor * values[j] * entry * values[k]
        else:
            for _, row in self.coupling:
                squared += sum(entry * values[j] for j, entry in row.items())**2
        return squared

    def energy(self, coefficients: list[float]) -> arb:
        """Enclose the unnormalized form value <u,H u>."""
        if len(coefficients) != len(self.modes):
            raise ValueError("one coefficient is required per mode")
        values = [_ball(value) for value in coefficients]
        return sum(
            (1 if j == k else 2) * values[j] * entry * values[k]
            for j, row in enumerate(self.ritz)
            for k, entry in row.items()
        )


@dataclass(frozen=True)
class CountBounds:
    minimum: int
    maximum: int | None

    @property
    def exact(self) -> int | None:
        """When resolved, the shift is also excluded from the operator spectrum."""
        return self.minimum if self.minimum == self.maximum else None


def count_bounds(
    blocks: list[SpectralBlock], shift: float, *, ritz_upper: bool = False
) -> CountBounds:
    """Bound the strict count of the direct sum represented by the given sectors."""
    if not blocks:
        raise ValueError("at least one spectral block is required")
    minimum = 0
    maximum = 0
    unresolved = False
    for block in blocks:
        try:
            lower = block.envelope(shift, "lower")
            upper = block.envelope(shift, "ritz" if ritz_upper else "upper")
        except ValueError:
            # Min-max still bounds the count from below when a tail cannot be eliminated.
            lower = None
            upper = block.envelope(shift, "ritz")
        upper_inertia = _inertia(upper)
        lower_inertia = None if lower is None else _inertia(lower)
        if upper_inertia is not None:
            minimum += upper_inertia
        if lower_inertia is None:
            unresolved = True
        else:
            maximum += lower_inertia
    return CountBounds(minimum, None if unresolved else maximum)


def _sine_times_cosine(mode: int, frequency: int) -> list[tuple[int, Fraction]]:
    if frequency == 0:
        return [(mode, Fraction(1))]
    return [
        (abs(index), Fraction(1 if index > 0 else -1, 2))
        for index in (mode + frequency, mode - frequency)
        if index != 0
    ]


def cosine_box(
    cutoff: int,
    terms: dict[tuple[int, ...], int | Fraction],
    lengths: tuple[int | Fraction, ...],
) -> list[SpectralBlock]:
    """Use all tensor sine indices 1..cutoff for a finite cosine polynomial.

    The potential is sum_f terms[f] prod_i cos(pi*f_i*x_i/lengths[i]).
    Reflection sectors are used on axes with exclusively even frequencies.
    """
    if cutoff < 1 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("positive cutoff and box lengths are required")
    dimension = len(lengths)
    if any(len(freq) != dimension or any(f < 0 for f in freq) for freq in terms):
        raise ValueError("invalid cosine frequencies")
    frequencies = [set(freq[axis] for freq in terms) - {0} for axis in range(dimension)]
    if all(len(axis) <= 1 for axis in frequencies):
        # Multi-affine in one cosine variable per coordinate. Extrema occur at corners.
        corners = [
            sum(coefficient * _product_sign(freq, signs) for freq, coefficient in terms.items())
            for signs in product((-1, 1), repeat=dimension)
        ]
        lower, upper = min(corners), max(corners)
    else:
        constant = terms.get((0,) * dimension, 0)
        radius = sum(abs(coefficient) for freq, coefficient in terms.items() if any(freq))
        lower, upper = constant - radius, constant + radius

    kinetic = [arb.pi()**2 / (2 * _ball(length)**2) for length in lengths]
    parities = [(None,) if any(f % 2 for f in axis) else (1, 0) for axis in frequencies]
    blocks = []
    for sector in product(*parities):
        axes = [
            tuple(n for n in range(1, cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        if not all(axes):
            raise ValueError("cutoff must cover every reflection sector")
        modes = tuple(product(*axes))
        indices = {mode: j for j, mode in enumerate(modes)}
        rows = [{j: sum(k * n**2 for k, n in zip(kinetic, mode))} for j, mode in enumerate(modes)]
        omitted: dict[tuple[int, ...], dict[int, arb]] = {}
        for j, mode in enumerate(modes):
            column: dict[tuple[int, ...], Fraction] = {}
            for freq, coefficient in terms.items():
                for factors in product(*(_sine_times_cosine(n, f) for n, f in zip(mode, freq))):
                    target = tuple(index for index, _ in factors)
                    weight = Fraction(coefficient)
                    for _, factor in factors:
                        weight *= factor
                    column[target] = column.get(target, Fraction(0)) + weight
            for target, weight in column.items():
                if not weight:
                    continue
                k = indices.get(target)
                if k is None:
                    omitted.setdefault(target, {})[j] = _ball(weight)
                elif j <= k:
                    rows[j][k] = rows[j].get(k, arb(0)) + _ball(weight)

        low = sum(k * axis[0]**2 for k, axis in zip(kinetic, axes))
        gaps = [
            k * ((axis[-1] + (1 if parity is None else 2))**2 - axis[0]**2)
            for k, axis, parity in zip(kinetic, axes, sector)
        ]
        # min of proved lower endpoints also works for anisotropic rational lengths.
        tail_floor = low.lower() + min(gap.lower() for gap in gaps)
        coupling = tuple(
            (sum(k * n**2 for k, n in zip(kinetic, mode)), entries)
            for mode, entries in omitted.items()
        )
        blocks.append(SpectralBlock(modes, rows, tail_floor, _ball(lower), _ball(upper), coupling))
    return blocks


def _product_sign(frequencies: tuple[int, ...], signs: tuple[int, ...]) -> int:
    result = 1
    for frequency, sign in zip(frequencies, signs):
        if frequency:
            result *= sign
    return result


def finite_well(
    cutoff: int, depth: int = 50, half_width: Fraction = Fraction(1), length: int = 16
) -> list[SpectralBlock]:
    """Centered step potential on (0,length), with Dirichlet walls."""
    if cutoff < 2 or depth <= 0 or not 0 < half_width < Fraction(length, 2):
        raise ValueError("require cutoff >= 2 and a nonempty proper well of positive depth")
    left = Fraction(1, 2) - Fraction(half_width) / length
    right = 1 - left
    kinetic = arb.pi()**2 / (2 * length**2)

    def integral_cos(index: int) -> arb:
        if index == 0:
            return _ball(right - left)
        a = fmpq(left.numerator * index, left.denominator)
        b = fmpq(right.numerator * index, right.denominator)
        return (arb(b).sin_pi() - arb(a).sin_pi()) / (index * arb.pi())

    integrals = [integral_cos(index) for index in range(2 * cutoff + 1)]
    blocks = []
    for first in (1, 2):
        modes = tuple(range(first, cutoff + 1, 2))
        matrix = arb_mat([
            [-depth * (integrals[abs(j - k)] - integrals[j + k]) for k in modes]
            for j in modes
        ])
        # V²=-depth*V pointwise, so G=P V² P - (P V P)² encloses the whole tail.
        gram = -depth * matrix - matrix * matrix
        tail = [{k: gram[j, k] for k in range(j, len(modes))} for j in range(len(modes))]
        ritz = [{k: matrix[j, k] for k in range(j, len(modes))} for j in range(len(modes))]
        for j, mode in enumerate(modes):
            ritz[j][j] += kinetic * mode**2
        blocks.append(SpectralBlock(
            tuple((mode,) for mode in modes), ritz, kinetic * (modes[-1] + 2)**2,
            _ball(-depth), arb(0), tail_gram=tail,
        ))
    return blocks


def _step_1d_matrix(
    modes: tuple[int, ...], left: Fraction, right: Fraction
) -> list[list[arb]]:
    """Compute <phi_j, 1_[left, right] phi_k> on (0, 1) for 1D sine modes."""
    max_index = 2 * max(modes)
    integrals = [_ball(right - left)]
    for index in range(1, max_index + 1):
        a = fmpq(left.numerator * index, left.denominator)
        b = fmpq(right.numerator * index, right.denominator)
        integrals.append((arb(b).sin_pi() - arb(a).sin_pi()) / (index * arb.pi()))
    return [
        [integrals[abs(j - k)] - integrals[j + k] for k in modes]
        for j in modes
    ]


def step_box(
    cutoff: int,
    boxes: list[tuple[int | Fraction, tuple[tuple[int | Fraction, int | Fraction], ...]]],
    lengths: tuple[int | Fraction, ...],
) -> list[SpectralBlock]:
    """Build SpectralBlock(s) for a sum of axis-aligned box-indicator potentials.

    Each entry in ``boxes`` is ``(weight, ((a_1, b_1), ..., (a_d, b_d)))``
    representing ``weight * prod_i 1_[a_i, b_i](x_i)`` on ``prod_i (0, lengths[i])``.
    Reflection sectors are used along axes where every box is symmetric about
    ``lengths[i] / 2``.
    """
    if cutoff < 1 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("positive cutoff and box lengths are required")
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

    # Exact piecewise-constant extrema over the Cartesian breakpoint grid.
    grid_points = []
    for axis in range(dimension):
        pts = sorted({Fraction(0), Fraction(1)} | {b[axis][0] for _, b in scaled_boxes} | {b[axis][1] for _, b in scaled_boxes})
        grid_points.append([Fraction(pts[i] + pts[i + 1], 2) for i in range(len(pts) - 1)])
    cell_values = []
    for midpoints in product(*grid_points):
        val = Fraction(0)
        for weight, bounds in scaled_boxes:
            if all(a <= m <= b for m, (a, b) in zip(midpoints, bounds)):
                val += weight
        cell_values.append(val)
    lower, upper = min(cell_values), max(cell_values)

    # Check reflection symmetry per axis: symmetric iff every box satisfies a + b == 1.
    sym_axes = [
        all(b[axis][0] + b[axis][1] == 1 for _, b in scaled_boxes)
        for axis in range(dimension)
    ]
    parities = [(1, 0) if sym else (None,) for sym in sym_axes]
    kinetic = [arb.pi()**2 / (2 * _ball(length)**2) for length in lengths]

    # Pairwise intersections for V^2.
    sq_boxes: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    for w1, b1 in scaled_boxes:
        for w2, b2 in scaled_boxes:
            inter = tuple((max(a1, a2), min(x1, x2)) for (a1, x1), (a2, x2) in zip(b1, b2))
            if all(a < x for a, x in inter):
                sq_boxes.append((w1 * w2, inter))

    def _assemble_potential(
        axes_modes: list[tuple[int, ...]],
        terms: list[tuple[Fraction, tuple[tuple[Fraction, Fraction], ...]]],
    ) -> arb_mat:
        modes = tuple(product(*axes_modes))
        n = len(modes)
        mat = arb_mat(n, n)
        for weight, bounds in terms:
            if weight == 0:
                continue
            w_ball = _ball(weight)
            mats_1d = [_step_1d_matrix(ax, a, b) for ax, (a, b) in zip(axes_modes, bounds)]
            idx_1d = [{m: i for i, m in enumerate(ax)} for ax in axes_modes]
            for r_idx, m_row in enumerate(modes):
                for c_idx in range(r_idx, n):
                    m_col = modes[c_idx]
                    prod = w_ball
                    for d_i in range(dimension):
                        prod *= mats_1d[d_i][idx_1d[d_i][m_row[d_i]]][idx_1d[d_i][m_col[d_i]]]
                    mat[r_idx, c_idx] += prod
                    if r_idx != c_idx:
                        mat[c_idx, r_idx] += prod
        return mat

    blocks = []
    for sector in product(*parities):
        axes = [
            tuple(n for n in range(1, cutoff + 1) if parity is None or n % 2 == parity)
            for parity in sector
        ]
        if not all(axes):
            raise ValueError("cutoff must cover every reflection sector")
        modes = tuple(product(*axes))
        n = len(modes)
        v_mat = _assemble_potential(axes, scaled_boxes)
        v2_mat = _assemble_potential(axes, sq_boxes)
        gram = v2_mat - v_mat * v_mat
        tail = [{k: gram[j, k] for k in range(j, n)} for j in range(n)]
        ritz = [{k: v_mat[j, k] for k in range(j, n)} for j in range(n)]
        for j, mode in enumerate(modes):
            ritz[j][j] += sum(k * m**2 for k, m in zip(kinetic, mode))

        low = sum(k * axis[0]**2 for k, axis in zip(kinetic, axes))
        gaps = [
            k * ((axis[-1] + (1 if parity is None else 2))**2 - axis[0]**2)
            for k, axis, parity in zip(kinetic, axes, sector)
        ]
        tail_floor = low.lower() + min(gap.lower() for gap in gaps)
        blocks.append(SpectralBlock(
            modes, ritz, tail_floor, _ball(lower), _ball(upper), tail_gram=tail,
        ))
    return blocks
