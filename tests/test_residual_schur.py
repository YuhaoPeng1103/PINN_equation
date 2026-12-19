"""Unit tests for residual-corrected Schur hierarchy and near/far Gram tail."""

from __future__ import annotations

from fractions import Fraction

import pytest

pytest.importorskip("flint")

from flint import ctx

from nnschrodinger.solver.continuum_spectral import (
    count_bounds,
    cosine_box,
    step_box,
)
from nnschrodinger.solver.residual_schur import (
    build_cosine_residual_sectors,
    build_near_far_step_box,
    near_far_count_bounds,
    residual_count_bounds,
)


def _bisect_enclosure(count_fn, lo: float, hi: float, target_before: int, target_after: int, iters: int = 45):
    """Find certified bracket [a, b] with N(a) <= target_before and N(b) >= target_after."""
    # Find largest a with max_count <= target_before
    a_lo, a_hi = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a_lo + a_hi)
        cb = count_fn(mid)
        if cb.maximum is not None and cb.maximum <= target_before:
            a_lo = mid
        else:
            a_hi = mid
    # Find smallest b with min_count >= target_after
    b_lo, b_hi = a_lo, hi
    for _ in range(iters):
        mid = 0.5 * (b_lo + b_hi)
        cb = count_fn(mid)
        if cb.minimum >= target_after:
            b_hi = mid
        else:
            b_lo = mid
    return a_lo, b_hi


def test_order0_matches_baseline_counts():
    ctx.prec = 128
    terms = {(2, 2, 0): 12, (2, 0, 2): 12, (0, 2, 2): 12}
    base = cosine_box(6, terms, (1, 1, 1))
    res = build_cosine_residual_sectors(6, terms, (1, 1, 1))
    for shift in (25.0, 31.0, 32.0, 40.0):
        cb0 = count_bounds(base, shift)
        cbr = residual_count_bounds(res, shift, order=0)
        assert cbr.minimum == cb0.minimum
        assert cbr.maximum == cb0.maximum


def test_residual_hierarchy_tightens_at_fixed_cutoff():
    ctx.prec = 128
    # Asymmetric nonseparable cube (no reflection reduction)
    terms = {
        (2, 2, 0): 12,
        (2, 0, 2): 12,
        (0, 2, 2): 12,
        (1, 0, 0): 1,
        (0, 1, 0): 2,
        (0, 0, 1): 3,
    }
    sectors = build_cosine_residual_sectors(6, terms, (1, 1, 1))
    assert len(sectors) == 1
    sec = sectors[0]

    # Contraction factor q must be strictly < 1 at shift = 32
    q = sec.contraction_factor(32.0)
    assert q < 1

    # Envelope separation Frobenius bound must shrink geometrically with order
    bounds = [float(sec.envelope_separation_bound(32.0, j).upper()) for j in range(3)]
    assert bounds[1] < bounds[0] * 1e-2
    assert bounds[2] < bounds[1] * 1e-2

    # Eigenvalue 2 (index 1->2) brackets must nest and shrink sharply at fixed M=6
    brackets = []
    for j in range(3):
        a, b = _bisect_enclosure(
            lambda t, order=j: residual_count_bounds(sectors, t, order=order),
            31.0,
            31.2,
            1,
            2,
            iters=42,
        )
        brackets.append((a, b))
    widths = [b - a for a, b in brackets]
    assert widths[1] < widths[0] * 1e-2
    assert widths[2] < widths[1] * 1e-2
    # All brackets must overlap (contain the same true eigenvalue lambda_2)
    assert max(a for a, _ in brackets) <= min(b for _, b in brackets)


def test_near_far_matches_scalar_gram_when_equal_cutoff():
    ctx.prec = 128
    # 1D centered finite well scaled to (0, 16)
    boxes = [(-50, ((Fraction(7), Fraction(9)),))]
    base = step_box(16, boxes, (16,))
    nf = build_near_far_step_box(16, 16, boxes, (16,))
    for shift in (-49.5, -48.0, -45.0):
        cb0 = count_bounds(base, shift)
        cbn = near_far_count_bounds(nf, shift)
        assert cbn.minimum == cb0.minimum
        assert cbn.maximum == cb0.maximum


def test_near_far_tightens_both_sides_on_1d_well():
    ctx.prec = 128
    # Known reference ground state E0 ~ -48.981047959473
    boxes = [(-50, ((Fraction(7), Fraction(9)),))]
    nf_base = build_near_far_step_box(32, 32, boxes, (16,))
    nf_ext = build_near_far_step_box(32, 64, boxes, (16,))
    a0, b0 = _bisect_enclosure(lambda t: near_far_count_bounds(nf_base, t), -50.0, -47.0, 0, 1, iters=32)
    a1, b1 = _bisect_enclosure(lambda t: near_far_count_bounds(nf_ext, t), -50.0, -47.0, 0, 1, iters=32)
    assert (b1 - a1) < (b0 - a0) * 0.5
    assert a1 > a0  # lower bound strictly improved
    assert b1 < b0  # upper bound strictly improved (beats Ritz!)
    ref = -48.981047959473
    assert a1 <= ref <= b1
