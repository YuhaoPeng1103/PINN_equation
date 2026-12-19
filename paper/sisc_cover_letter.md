# Cover Letter — *SIAM Journal on Scientific Computing* (SISC)

**Section:** Numerical Algorithms for Scientific Computing  
**Title:** *Residual-Corrected Schur Complements and Amortized Gram Tails for Verified Continuous Spectral Counts*  
**Authors:** Zhiwen Song, Chunyang Chen, and Yuhao Peng\* (\*Corresponding author: `pngyuo@cug.edu.cn`, ORCID: `0009-0004-3302-9050`)  
**Affiliation:** School of Mathematics and Physics, China University of Geosciences (Wuhan), Wuhan, Hubei 430074, China  

Dear Editors,

We are pleased to submit our manuscript, *"Residual-Corrected Schur Complements and Amortized Gram Tails for Verified Continuous Spectral Counts,"* for consideration as a Research Article in the *SIAM Journal on Scientific Computing* under the *Numerical Algorithms for Scientific Computing* section.

Computing rigorous eigenvalue enclosures and exact cluster multiplicities for continuous Schrödinger operators remains challenging when potentials are discontinuous or multiple shifts must be classified. We develop an adaptive, ball-arithmetic-certified framework that decouples enclosure accuracy from the retained inertia dimension for both finite-band and discontinuous box potentials. Wrapping any approximate tail solve in an exact residual identity produces two-sided Loewner envelopes that verify continuous spectral counts directly via reduced positive-block elimination. We establish a unified near/far Gram-tail method eliminating the zeroth-order plateau for discontinuous potentials (Theorem 4), prove dominance over full-space scalar-Gram certification on the enlarged space (Theorem 5), derive a regularity-dependent $O(N^{-3})$ rate for coordinate-aligned step potentials (Theorem 6), introduce an amortized multi-shift scheme with $O((n_P+r)^3)$ online arithmetic cost (Theorem 7), and prove a constructive block inverse-Krylov rank bound $r = O(n_P \log N)$ preserving the cubic rate uniformly over compact shift windows (Theorem 8).

All source code, benchmark scripts, and JSON outputs reproducing the tables and figures at 128-bit Arb precision are openly available in the MIT-licensed repository referenced in the manuscript. This manuscript is original, has not been published elsewhere, and is not currently under consideration by another journal. All authors have read and approved the final manuscript.

## Responses to SISC Mandatory Submission Questions

1. **Decisive Advancement:** The manuscript converts fixed-cutoff Schur-complement enclosures into an arbitrarily refinable, rigorously certified counting framework that covers both smooth finite-band and discontinuous potentials at fixed retained inertia dimension, backed by a full-space scalar-Gram dominance theorem, a regularity-dependent $O(N^{-3})$ convergence rate, an amortized multi-shift algorithm achieving $6.40\times$–$35.2\times$ setup-inclusive end-to-end speedups in 1D (and $5.91\times$ estimated in 3D), and a constructive $O(n_P \log N)$ uniform rank–accuracy theorem.
2. **Broad Interest:** The methodology connects validated numerics, spectral Galerkin discretizations, Feshbach–Schur reductions, and offline/online reduced-basis compression. It is directly useful to numerical analysts and computational scientists requiring certified eigenvalue counts, gap verification, or multiplicity proofs independently of floating-point eigensolver accuracy.
3. **Differentiation from Previous Work:** Relative to Herbst, Levitt, and Cancès (2020), we eliminate the positive omitted block and wrap any approximate tail solve in two-sided residual envelopes rather than bounding the retained-block complement from below. Relative to Dusson, Sigal, and Stamm (2023) (whose odd-degree Neumann expansion our centered iteration explicitly reproduces), we convert the expansion into computable Loewner envelopes that certify continuous inertia directly. Relative to Liu (2026) and Carstensen and Stiebert (2026), we provide a spectral Schur-complement framework with exact infinite far-tail Gram control and amortized multi-shift certification. Relative to Rozza, Huynh, and Patera (2008) and Zimmerling, Druskin, and Simoncini (2025), we couple offline/online residual Gram precomputation with two-sided operator inertia and infinite-tail bounds.

Thank you for your consideration.

Sincerely,

Yuhao Peng (Corresponding Author)  
School of Mathematics and Physics  
China University of Geosciences (Wuhan)  
Wuhan, Hubei 430074, China  
Email: `pngyuo@cug.edu.cn`  
ORCID: `0009-0004-3302-9050`
