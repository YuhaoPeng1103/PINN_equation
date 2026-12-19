"""Amortized multi-shift residual-corrected Schur certification (Theorem 7).

Given a fixed finite-dimensional subspace ``W = P + Q_near`` and ANY
shift-independent reduced near-tail basis ``U : R^r -> Q_near L^2``
(constructed once in float64 from one or more anchor shifts, e.g., by
solving ``(Q_near (H - t_0) Q_near) X_0 = Q_near B`` and taking an
orthonormal SVD/QR basis of the columns), define

    Phi = block_diag(I_P, U) : R^{n_P + r} -> W L^2.

One-time Arb-certified precomputation produces ONLY tiny
``(n_P + r) x (n_P + r)`` matrices:

    H_Phi = Phi^T H_W Phi,      M_Phi = Phi^T Phi,
    G_far = Phi^T (V2_W - V_W^2) Phi,
    G_0   = F_0^T F_0,  G_1 = F_0^T F_1 + F_1^T F_0,  G_2 = F_1^T F_1,

where ``F_0 = Q_near H_W Phi`` and ``F_1 = Q_near Phi``.

Then for **every** shift ``t < tau_Q + v_-``:
  1. Propose ``alpha(t) ≈ (Q_r (H_Phi - t M_Phi) Q_r)^{-1} Q_r (H_Phi - t M_Phi) P``
     in float64 (tiny ``r x r`` solve!), and store ``alpha(t)`` as an exact
     dyadic point matrix in Arb.
  2. Set ``u_P(t) = [I_P; -alpha(t)]``.
  3. Compute the exact certified ``dim(P) x dim(P)`` envelopes:

         M_0(t)   = u_P(t)^T (H_Phi - t M_Phi) u_P(t)
         G_N(t)   = u_P(t)^T (G_0 - t G_1 + t^2 G_2) u_P(t)
         G_far(t) = u_P(t)^T G_far u_P(t)
         S_lo(t)  = M_0(t) - G_N(t)/(tau_Q + v_- - t) - G_far(t)/(tau_far + v_- - t)
         S_hi(t)  = M_0(t) - G_N(t)/(tau_Q + v_+ - t)

Online per-shift cost is **completely independent of |Q_near| and |Q_far|**,
with zero trust placed in either ``U`` or ``alpha(t)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from flint import arb, arb_mat
from scipy.linalg import cho_factor, cho_solve

from nnschrodinger.solver.continuum_spectral import CountBounds, _ball
from nnschrodinger.solver.residual_schur import UnifiedStepBlock
from nnschrodinger.solver.verified_inertia import reduced_inertia


def _to_float_mat(mat: arb_mat) -> np.ndarray:
    nr, nc = mat.nrows(), mat.ncols()
    return np.array([[float(mat[i, j].mid()) for j in range(nc)] for i in range(nr)], dtype=np.float64)


def _from_float_mat(arr: np.ndarray) -> arb_mat:
    nr, nc = arr.shape
    out = arb_mat(nr, nc)
    for i in range(nr):
        for j in range(nc):
            out[i, j] = _ball(float(arr[i, j]))
    return out


def build_anchor_basis(
    block: UnifiedStepBlock,
    anchor_shifts: tuple[float, ...],
    rank: int,
) -> np.ndarray:
    """Build an orthonormal float64 reduced near-tail basis ``U`` (|Q_near| x r).

    Solves ``(Q_near (H - t_a) Q_near) X_a = Q_near B`` in float64 at each anchor
    shift ``t_a``, then compresses the concatenated columns via thin SVD to
    ``min(rank, cols)`` orthonormal directions. No rigor is required here —
    all certification happens in Arb ball arithmetic inside ``AmortizedStepBlock``.
    """
    n_p = len(block.p_modes)
    n_q = len(block.near_modes)
    if n_q == 0 or rank <= 0:
        return np.zeros((n_q, 0), dtype=np.float64)

    v_f = _to_float_mat(block.v_w)
    tau_f = np.array([float(t.mid()) for t in block.tau_w], dtype=np.float64)
    h_f = v_f.copy()
    np.fill_diagonal(h_f, h_f.diagonal() + tau_f)
    b_f = h_f[n_p:, :n_p]
    c_base = h_f[n_p:, n_p:]

    cols = []
    for t_a in anchor_shifts:
        c_a = c_base.copy()
        np.fill_diagonal(c_a, c_a.diagonal() - t_a)
        try:
            fac = cho_factor(c_a, lower=True, check_finite=False)
            x_a = cho_solve(fac, b_f, check_finite=False)
        except np.linalg.LinAlgError:
            x_a = np.linalg.solve(c_a, b_f)
        cols.append(x_a)
    stacked = np.hstack(cols)
    u_svd, s_vals, _ = np.linalg.svd(stacked, full_matrices=False)
    # Keep up to `rank` significant directions
    keep = min(rank, int(np.sum(s_vals > s_vals[0] * 1e-14)))
    keep = max(1, keep)
    return np.ascontiguousarray(u_svd[:, :keep])


@dataclass(frozen=True)
class AmortizedStepBlock:
    """Precomputed ``(n_P + r) x (n_P + r)`` certified operators for fast multi-shift counting."""

    n_p: int
    rank: int
    h_phi: arb_mat
    m_phi: arb_mat
    g_far_phi: arb_mat
    g_0: arb_mat
    g_1: arb_mat
    g_2: arb_mat
    tail_kinetic: arb
    near_kinetic_max: arb
    far_tail_kinetic: arb
    potential_min: arb
    potential_max: arb
    # Cached float64 blocks for microsecond per-shift alpha(t) proposals.
    h_phi_f: np.ndarray
    m_phi_f: np.ndarray

    @classmethod
    def from_unified(
        cls,
        block: UnifiedStepBlock,
        anchor_shifts: tuple[float, ...],
        rank: int,
        u_basis: np.ndarray | None = None,
    ) -> "AmortizedStepBlock":
        n_p = len(block.p_modes)
        n_q = len(block.near_modes)
        n_w = n_p + n_q
        if u_basis is None:
            u_basis = build_anchor_basis(block, anchor_shifts, rank)
        r = u_basis.shape[1]

        # Exact dyadic Phi = diag(I_P, U_dyadic) in Arb.
        phi = arb_mat(n_w, n_p + r)
        for i in range(n_p):
            phi[i, i] = arb(1)
        for i in range(n_q):
            for j in range(r):
                val = float(u_basis[i, j])
                if val != 0.0:
                    phi[n_p + i, n_p + j] = _ball(val)

        # Build exact H_W = T_W + V_W and G_W = V2_W - V_W^2 in Arb once.
        h_w = arb_mat(block.v_w)
        for i in range(n_w):
            h_w[i, i] += block.tau_w[i]
        g_w = block.v2_w - block.v_w * block.v_w

        h_phi = phi.transpose() * (h_w * phi)
        m_phi = phi.transpose() * phi
        g_far_phi = phi.transpose() * (g_w * phi)

        # Extract Q_near rows of (H_W * Phi) and Phi for exact near-tail residual Gram.
        if n_q > 0 and r > 0:
            h_w_phi = h_w * phi
            f0 = arb_mat(n_q, n_p + r)
            f1 = arb_mat(n_q, n_p + r)
            for i in range(n_q):
                for j in range(n_p + r):
                    f0[i, j] = h_w_phi[n_p + i, j]
                    f1[i, j] = phi[n_p + i, j]
            g_0 = f0.transpose() * f0
            f0t_f1 = f0.transpose() * f1
            g_1 = f0t_f1 + f0t_f1.transpose()
            g_2 = f1.transpose() * f1
        elif n_q > 0:
            h_w_phi = h_w * phi
            f0 = arb_mat(n_q, n_p)
            for i in range(n_q):
                for j in range(n_p):
                    f0[i, j] = h_w_phi[n_p + i, j]
            g_0 = f0.transpose() * f0
            g_1 = arb_mat(n_p, n_p)
            g_2 = arb_mat(n_p, n_p)
        else:
            g_0 = arb_mat(n_p, n_p)
            g_1 = arb_mat(n_p, n_p)
            g_2 = arb_mat(n_p, n_p)

        # Near-tail kinetic lower bound tau_Q = min(tau_w[n_p:]) (or far_tail if empty).
        if n_q > 0:
            tau_q = min(t.lower() for t in block.tau_w[n_p:])
            tau_max = max(t.upper() for t in block.tau_w[n_p:])
        else:
            tau_q = block.far_tail_kinetic
            tau_max = block.far_tail_kinetic

        return cls(
            n_p=n_p,
            rank=r,
            h_phi=h_phi,
            m_phi=m_phi,
            g_far_phi=g_far_phi,
            g_0=g_0,
            g_1=g_1,
            g_2=g_2,
            tail_kinetic=tau_q,
            near_kinetic_max=tau_max,
            far_tail_kinetic=block.far_tail_kinetic,
            potential_min=block.potential_min,
            potential_max=block.potential_max,
            h_phi_f=_to_float_mat(h_phi),
            m_phi_f=_to_float_mat(m_phi),
        )

    def envelopes(self, shift: float) -> tuple[list[dict[int, arb]], list[dict[int, arb]], arb, arb]:
        """Return ``(S_lo, S_hi, tr(G_N), tr(G_far))`` in tiny ``(n_P + r)`` Arb arithmetic."""
        t = _ball(shift)
        near_lo = self.tail_kinetic + self.potential_min - t
        near_hi = self.near_kinetic_max + self.potential_max - t
        far_lo = self.far_tail_kinetic + self.potential_min - t
        if not (near_lo > 0 and near_hi > 0 and far_lo > 0):
            raise ValueError("shift reaches the verified tail threshold")

        n_p, r = self.n_p, self.rank
        u_p = arb_mat(n_p + r, n_p)
        for i in range(n_p):
            u_p[i, i] = arb(1)
        if r > 0:
            # Tiny r x r float64 solve!
            c_r = self.h_phi_f[n_p:, n_p:] - shift * self.m_phi_f[n_p:, n_p:]
            b_r = self.h_phi_f[n_p:, :n_p] - shift * self.m_phi_f[n_p:, :n_p]
            try:
                fac = cho_factor(c_r, lower=True, check_finite=False)
                alpha = cho_solve(fac, b_r, check_finite=False)
            except np.linalg.LinAlgError:
                alpha = np.linalg.solve(c_r, b_r)
            for i in range(r):
                for j in range(n_p):
                    u_p[n_p + i, j] = _ball(float(-alpha[i, j]))

        m0 = u_p.transpose() * ((self.h_phi - t * self.m_phi) * u_p)
        gn_mat = self.g_0 - t * self.g_1 + (t * t) * self.g_2
        g_n = u_p.transpose() * (gn_mat * u_p)
        g_far = u_p.transpose() * (self.g_far_phi * u_p)

        inv_n_lo = 1 / near_lo
        inv_n_hi = 1 / near_hi
        inv_f_lo = 1 / far_lo

        lower = [
            {k: m0[j, k] - g_n[j, k] * inv_n_lo - g_far[j, k] * inv_f_lo for k in range(j, n_p)}
            for j in range(n_p)
        ]
        upper = [
            {k: m0[j, k] - g_n[j, k] * inv_n_hi for k in range(j, n_p)}
            for j in range(n_p)
        ]
        tr_gn = sum(g_n[j, j] for j in range(n_p))
        tr_gfar = sum(g_far[j, j] for j in range(n_p))
        return lower, upper, tr_gn, tr_gfar

    def count_bounds(self, shift: float) -> CountBounds:
        try:
            lower, upper, _, _ = self.envelopes(shift)
        except ValueError:
            t = _ball(shift)
            ritz = [
                {k: self.h_phi[j, k] - (t if j == k else arb(0)) for k in range(j, self.n_p)}
                for j in range(self.n_p)
            ]
            n_hi = reduced_inertia(ritz)
            return CountBounds(0 if n_hi is None else n_hi, None)
        n_hi = reduced_inertia(upper)
        n_lo = reduced_inertia(lower)
        return CountBounds(0 if n_hi is None else n_hi, None if n_lo is None else n_lo)
