from fractions import Fraction

import pytest

flint = pytest.importorskip("flint")

from nnschrodinger.solver.continuum_spectral import (  # noqa: E402
    CountBounds,
    _inertia,
    cosine_box,
    count_bounds,
    finite_well,
)
from nnschrodinger.solver.verified_inertia import reduced_inertia  # noqa: E402


def test_inertia_refuses_zero_and_unresolved_pivots():
    arb = flint.arb
    assert _inertia([{0: arb(0), 1: arb(1)}, {1: arb(0)}]) is None
    assert _inertia([{0: arb(0, 1)}]) is None
    assert _inertia([{0: arb(1), 1: arb(2)}, {1: arb(1)}]) == 1


def test_free_cube_counts_with_multiplicity_and_tail_refusal():
    with flint.ctx.workprec(128):
        blocks = cosine_box(2, {}, (1, 1, 1))
        assert count_bounds(blocks, 20.0).exact == 1
        assert count_bounds(blocks, 33.0).exact == 4
        bounds = count_bounds(blocks, 60.0)
        assert bounds.minimum >= 4
        assert bounds.maximum is None


def test_exact_folded_sine_coupling_and_full_residual():
    with flint.ctx.workprec(128):
        # cos(2 pi x) sin(pi x) = (sin(3 pi x) - sin(pi x))/2.
        odd, _ = cosine_box(2, {(2,): 2}, (1,))
        kinetic = flint.arb.pi()**2 / 2
        assert (odd.ritz[0][0] - (kinetic - 1)).contains(0)
        assert odd.coupling[0][1] == {0: flint.arb(1)}
        expected = (kinetic - 1 - 4)**2 + 1
        assert (odd.residual_squared([1.0], 4.0) - expected).contains(0)


def test_step_ground_state_count_on_bounded_domain():
    with flint.ctx.workprec(128):
        blocks = finite_well(128, half_width=Fraction(1))
        assert count_bounds(blocks, -49.0) == CountBounds(0, 0)
        assert count_bounds(blocks, -48.9) == CountBounds(1, 1)
        gap = count_bounds(blocks, -48.981)
        # Between the two Schur surrogates the correct output is a count interval.
        assert gap == CountBounds(0, 1)


def test_nonseparable_cluster_and_splitting():
    with flint.ctx.workprec(128):
        potential = {(2, 2, 0): 12, (2, 0, 2): 12, (0, 2, 2): 12}
        blocks = cosine_box(6, potential, (1, 1, 1))
        assert count_bounds(blocks, 25.0).exact == 1
        assert count_bounds(blocks, 40.0).exact == 4
        assert count_bounds(blocks, 31.2).exact == 1
        potential[(2, 0, 0)] = 1
        split = cosine_box(6, potential, (1, 1, 1))
        assert count_bounds(split, 31.2).exact == 3
        assert count_bounds(split, 40.0).exact == 4


def test_weighted_upper_envelope_resolves_more_than_ritz_count():
    with flint.ctx.workprec(128):
        potential = {(2, 2, 0): 12, (2, 0, 2): 12, (0, 2, 2): 12}
        blocks = cosine_box(4, potential, (1, 1, 1))
        assert count_bounds(blocks, 31.4085).exact == 4
        assert count_bounds(blocks, 31.4085, ritz_upper=True) == CountBounds(1, 4)


def test_reduced_inertia_verifies_the_schur_sign():
    arb = flint.arb
    rows = [{0: arb("0.5"), 1: arb(2)}, {1: arb(5)}]
    assert reduced_inertia(rows) == _inertia(rows) == 1


def test_reduced_inertia_rejects_an_inaccurate_linear_solve(monkeypatch):
    from nnschrodinger.solver import verified_inertia

    class InaccurateSolve:
        def solve(self, rhs):
            return rhs * 0

    monkeypatch.setattr(verified_inertia, "splu", lambda _: InaccurateSolve())
    arb = flint.arb
    rows = [{0: arb("0.5"), 1: arb(2)}, {1: arb(5)}]
    assert reduced_inertia(rows) is None


def test_step_box_matches_1d_finite_well():
    from fractions import Fraction
    from nnschrodinger.solver.continuum_spectral import finite_well, step_box

    fw = finite_well(16)
    sb = step_box(16, [(-50, ((7, 9),))], (16,))
    assert len(sb) == 2
    assert float(sb[0].potential_min) == float(fw[0].potential_min) == -50.0
    assert float(sb[0].potential_max) == float(fw[0].potential_max) == 0.0
    assert count_bounds(sb, -49.5) == count_bounds(fw, -49.5)
    assert count_bounds(sb, -48.5) == count_bounds(fw, -48.5)
    sb64 = step_box(64, [(-50, ((7, 9),))], (16,))
    assert count_bounds(sb64, -49.6).exact == 0
    assert count_bounds(sb64, -48.0).exact == 1


def test_step_box_asymmetric_3d_counts():
    from fractions import Fraction
    from nnschrodinger.solver.continuum_spectral import step_box

    boxes = [
        (-40, ((Fraction(1, 4), Fraction(3, 4)), (Fraction(1, 4), Fraction(3, 4)), (Fraction(1, 4), Fraction(3, 4)))),
        (20, ((Fraction(1, 2), Fraction(7, 8)), (Fraction(1, 4), Fraction(5, 8)), (Fraction(1, 8), Fraction(1, 2)))),
    ]
    blocks = step_box(4, boxes, (1, 1, 1))
    assert len(blocks) == 1
    assert float(blocks[0].potential_min) == -40.0
    assert float(blocks[0].potential_max) == 20.0
    assert count_bounds(blocks, -20.0).exact == 0
    assert count_bounds(blocks, 0.0).minimum >= 1


def test_reduced_inertia_with_timings_matches_count():
    from nnschrodinger.solver.verified_inertia import reduced_inertia_with_timings

    blocks = cosine_box(4, {(1, 0, 0): 1, (0, 1, 0): 2}, (1, 1, 1))
    env = blocks[0].envelope(15.0, "lower")
    count, timings = reduced_inertia_with_timings(env)
    assert count == reduced_inertia(env)
    assert all(timings[k] >= 0.0 for k in ("partition", "sparse_solve", "interval_residual", "small_inertia"))
