# JCP submission package

Article type: **Full Length Article**.
Target: *Journal of Computational Physics* (Elsevier), Editorial Manager
<https://www.editorialmanager.com/jcomp/>.

## Files to upload at the "Attach Files" step

| File | Purpose |
|---|---|
| `paper/main.tex`, `paper/sections/*.tex`, `paper/tables/*.tex`, `paper/figures/`, `paper/refs.bib` | Editable LaTeX source |
| `paper/main.pdf` | Compiled manuscript, 60 pages |
| `paper/cover_letter.pdf` (and `.docx` if asked) | Cover letter, 2 pages, addressed to the Editors of JCP |
| `paper/highlights.docx` (and `.txt`) | 5 highlights, each ≤ 85 characters (JCP accepts highlights; not mandatory) |
| `paper/declaration-of-interests.docx` | Elsevier "Declaration of interests" one-pager |
| `paper/submission/nn-schrodinger-certify.zip` | Program archive: source, 155-test suite, drivers, `runs/` evidence, README, MIT licence |

Rebuild the archive after any change with
`python scripts/make_submission_archive.py`
(it is not tracked by git, since it duplicates the tree).

### Manuscript choices for this submission

| Choice | Where |
|---|---|
| Journal name | `\journal{Journal of Computational Physics}` in `main.tex` |
| Method-first title, application second | `main.tex` |
| Abstract 243 words (JCP limit 250); keywords 5 (JCP allows 1–7); highlights 5, longest 76 chars (limit 85) | `main.tex`, `highlights.txt` |
| Software statement instead of a program summary; a release snapshot is archived with a DOI on acceptance | `main.tex`, *Code availability* |

The paper is positioned as a verification protocol, not as a machine-learning
method paper: the title, abstract and the first two paragraphs of the
Introduction lead with the decision problem (is the interval known to contain
exactly one eigenvalue?), state that the certificate is agnostic to the source
of the approximation, and present neural solvers as the motivating case. The
neural experiments remain the bulk of the results.

### Fixes made after the pre-submission review (2026-11-29)

Two adversarial reviews of the manuscript and the code were run before
submitting; the following were found and fixed, and the affected artefacts
were regenerated.

| Defect | Fix |
|---|---|
| The explicit-interval branch of `certify_eigenpair_2d` did not enforce the resolution floor of Algorithm 1: a caller could get `valid=True` for an interval narrower than the inertia count can resolve | floor check added, mirroring the automatic constructor; regression test `test_explicit_interval_below_the_floor_is_refused` |
| `certified_eigenvalue_brackets_1d` accepted a bracket after an interior refusal without re-checking that it isolates one eigenvalue; a near-degenerate pair could shift the next bracket | both endpoints re-counted (`count(low)=i`, `count(high)=i+1`), otherwise the routine refuses; two regression tests |
| `exp8_subspace_certificate.py` built the "exact" pair with ARPACK and then used it as its own reference for the true angle | reference is now a dense LAPACK solve; exact rows are labelled self-consistency checks |
| `filter_certificates2d.py` scored containment against the same ARPACK spectrum that proposes the interval | scored against `runs/reference2d/dense_ref.json`; an ARPACK fallback, if ever used, is recorded as `arpack-fallback` |
| §5 said the two count refusals occur "in each scan"; the infinite-well scan has none | corrected |
| The abstract called $4\times10^{-12}$ a degenerate *state*; it is an exact eigenvector, not a network output | made explicit; the 39 enclosures are now split into 27 leak-free and 12 leak-audit runs |
| No citation for the Lehmann--Goerisch method, for verified-computing packages, or for the finite-element a posteriori literature | five references added (Lehmann 1949, 1950; Goerisch--Haunhorst 1985; Neymeyr 2002; Heuveline--Rannacher 2001) and cited in the Introduction |

Test count 143 → 146. The exact-pair row of the subspace table changed from
$\Theta\le8.2\times10^{-13}$ to $3.4\times10^{-12}$ because the reference
basis is now dense; the network rows are unchanged ($5.6$--$6.3\times10^{-3}$).

### Revision of 2026-11-30 (after the first editorial read)

Three additions, each with a driver and a stored record, plus a structural cut.

| Addition | Where | Evidence |
|---|---|---|
| Three-dimensional certificate: seven-point stencil, Sylvester inertia of a no-pivot sparse LU after a symmetric RCM pre-permutation (inertia is invariant under congruence) | §4.1, §5.4 | `scripts/scaling_study.py`, `runs/scaling/summary.json`; one count 50 ms at 2197 unknowns to 97 s at 59319 |
| A trained 3D network certified raw and filtered | §5.4 | `scripts/exp10_training_3d.py` + `summarize_training3d.py`, `runs/training3d/harmonic_n21_seed0/summary.json` |
| Certified count for a non-separable potential by Weyl's inequality (matrix-free) | §4.2 | `scripts/perturbation_count_study.py`, `runs/perturbation/summary.json`; certified to lambda=0.35, refused at 0.40 |
| Tunnel splitting of a symmetric double well, certified over 3.4 orders | §5.3 | `scripts/exp11_double_well.py`, `runs/double_well/summary.json` |

Structure: 36 numbered subsections collapsed to 22 (6 sections, no
subsubsections), by demoting the second half of a topic to a run-in paragraph
rather than by deleting evidence. The manuscript grew 55 → 60 pages.

Three guide constraints were re-checked against the current Guide for Authors:
no page limit for regular articles (only short notes are capped at 4 pages),
abstract ≤ 250 words, highlights 3–5 of ≤ 85 characters.

### Restructuring for this submission (2026-11-29)

The manuscript was cut from nine numbered sections to six by merging rather
than by deleting evidence:

| Before | After |
|---|---|
| 2 The certificate, 3 The protocol, 4 Certified clusters, 5 Implementation, 6 Certified counting, 7 Numerical experiments, 8 Discussion, 9 Conclusion | 2 The certificate (clusters folded in as 2.7), 3 The protocol (implementation folded in as 3.5), 4 Certified counting, 5 Numerical experiments, 6 Discussion and conclusions |

Figures were de-duplicated rather than renumbered:

- the three reference-eigenfunction panels of the 2D figure repeated the
  network row almost exactly; they are replaced by pointwise difference panels,
  which show where the error sits instead of showing the same mode twice;
- the convergence panel of the filter figure plotted the same quantity as
  Table 11; the panel was removed and the table kept;
- the degeneracy figure keeps its four panels (two different functions, each
  from a network and from the exact solve), which is the comparison, not a
  repetition.

One new subsection was added (5.6, Table 7): a head-to-head with the Arb
verified eigensolver on the same matrix (`scripts/compare_verified_solver.py`,
`runs/compare_verified/`). This is the only place where the paper answers the
"why not use an existing verified solver" question with numbers.

### The program archive

JCP's guide asks authors to make software available so that published results
can be reproduced. Upload `nn-schrodinger-certify.zip` — 847 files, 11.9 MB —
built from the repository root by `scripts/make_submission_archive.py`:

- `src/` — the certificate (`certify/`), the directed-rounding counter, the
  subspace certificate, the networks and the FD operators;
- `tests/` — the 146-test suite (`python tests/run_tests.py`);
- `scripts/` — the drivers that regenerate every table and figure;
- `runs/` — the JSON/CSV/npz evidence for every number quoted in the paper;
- `examples/certify_demo.py`, `README.md` (English), `README.zh.md`,
  `LICENSE` (MIT), `requirements.txt`.

If the system offers a "Research data" or "Software" item type, attach the
same zip there as well; a Zenodo DOI should be created after acceptance.

## What must be entered in the submission system

- Article type: **Full Length Article**.
- Title, author list and order: Chunyang Chen, Yuhao Peng (Peng corresponding,
  `pngyuo@cug.edu.cn`). Both are equal first authors.
- Abstract: 199 words.
- Keywords: 5.
- Funding: none — the standard sentence is in the manuscript under *Funding*.
- Competing interests: nothing to declare (both the document and the
  manuscript section).
- Data availability: the statement points at the repository; add the link at
  the data-linking step.
- Generative AI: declared in the manuscript (Claude, Anthropic, for drafting,
  editing and implementation).
- **Suggested referees: add three to five.** Cross-disciplinary papers of this
  kind are hard to place, and the editor can only send the paper out to people
  who are named. Editorial Manager asks for name, affiliation, e-mail and a
  one-line reason; the addresses must be real.
- If the system asks whether the manuscript has been submitted elsewhere,
  answer truthfully.

## Compliance checks performed

- Abstract 199 words ≤ 200; keywords 5 (JCP asks for 4–6); highlights 5
  bullets, longest 78 characters ≤ 85.
- References numbered `[n]` in order of appearance (`elsarticle-num`), which
  is Elsevier's numeric style; 29 references, 24 with DOIs resolved on
  2026-10-28 and five listed by volume and pages (`tancik2020` has no DOI).
- Software statement, CRediT, funding, data availability, competing interests
  and the generative-AI declaration are all present.
- Build: `pdflatex; bibtex; pdflatex; pdflatex` exits 0, 0 overfull boxes,
  0 undefined references, 55 pages. `main.bbl` is non-empty (29 entries).
- Length: 55 pages against JCP's "about 35 pages for a full article" guidance.
  The body ends on p. 49; pp. 50–54 are the appendix (failure modes and the
  reproduced configurations). It is long because the paper carries its own
  audit; trim only if a referee asks.

## Not supplied (journal-side)

- Publishing agreement and licence choice — after acceptance.
- Zenodo DOI for the archived release — after acceptance.
