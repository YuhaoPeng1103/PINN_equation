# JCP submission package

Article type: **Full Length Article**.
Target: *Journal of Computational Physics* (Elsevier), Editorial Manager
<https://www.editorialmanager.com/jcomp/>.

History: this manuscript was submitted to *Computer Physics Communications*
(COMPHY-D-26-01348R1) and closed without review — the editor could not find
referees and returned no report. Everything below is the package for the JCP
submission, which is the same manuscript with the CPC-only elements removed.

## Files to upload at the "Attach Files" step

| File | Purpose |
|---|---|
| `paper/main.tex`, `paper/sections/*.tex`, `paper/tables/*.tex`, `paper/figures/`, `paper/refs.bib` | Editable LaTeX source |
| `paper/main.pdf` | Compiled manuscript, 54 pages |
| `paper/cover_letter.pdf` (and `.docx` if asked) | Cover letter, 2 pages, addressed to the Editors of JCP |
| `paper/highlights.docx` (and `.txt`) | 5 highlights, each ≤ 85 characters (JCP accepts highlights; not mandatory) |
| `paper/declaration-of-interests.docx` | Elsevier "Declaration of interests" one-pager |
| `paper/submission/nn-schrodinger-certify.zip` | Program archive: source, 146-test suite, drivers, `runs/` evidence, README, MIT licence |

Rebuild the archive after any change with
`python scripts/make_submission_archive.py`
(it is not tracked by git, since it duplicates the tree).

### What changed from the CPC version

| Change | Where |
|---|---|
| Journal name | `\journal{Journal of Computational Physics}` in `main.tex` |
| CPC Program Summary block deleted (41 lines) | `main.tex` — JCP has no such block |
| "Will be deposited in the CPC Program Library" → "release snapshot archived with a DOI on acceptance" | `main.tex`, *Code availability* |
| Abstract trimmed 209 → 195 words (JCP asks for about 200 max) | `main.tex` |
| Keywords 7 → 5 | `main.tex` |
| Cover letter rewritten for JCP, with a one-sentence disclosure of the CPC outcome | `paper/cover_letter.md` |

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

Nothing else in the manuscript changed.

### The program archive

JCP's guide asks authors to make software available so that published results
can be reproduced. Upload `nn-schrodinger-certify.zip` — 819 files, 11.0 MB —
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
- Abstract: 195 words.
- Keywords: 5.
- Funding: none — the standard sentence is in the manuscript under *Funding*.
- Competing interests: nothing to declare (both the document and the
  manuscript section).
- Data availability: the statement points at the repository; add the link at
  the data-linking step.
- Generative AI: declared in the manuscript (Claude, Anthropic, for drafting,
  editing and implementation).
- **Suggested referees: add three to five.** This is the item that sank the
  CPC submission — the editor could not find anyone. Editorial Manager asks
  for name, affiliation, e-mail and a one-line reason; the authors must supply
  the addresses, the letter does not invent them.
- Previous submission: answer "yes, to Computer Physics Communications,
  rejected without review (no referees available)". The cover letter says the
  same, so the two agree.

## Compliance checks performed

- Abstract 195 words ≤ 200; keywords 5 (JCP asks for 4–6); highlights 5
  bullets, longest 78 characters ≤ 85.
- References numbered `[n]` in order of appearance (`elsarticle-num`), which
  is Elsevier's numeric style; 29 references, the 24 original DOIs resolved on
  2026-10-28 and the five added in revision listed by volume and pages
  (`tancik2020` has no DOI and is cited by volume and pages).
- Software statement, CRediT, funding, data availability, competing interests
  and the generative-AI declaration are all present.
- Build: `pdflatex; bibtex; pdflatex; pdflatex` exits 0, 0 overfull boxes,
  0 undefined references, 54 pages. `main.bbl` is non-empty (29 entries).
- Length: 54 pages against JCP's "about 35 pages for a full article" guidance.
  The body ends on p. 49; pp. 50–54 are the appendix (failure modes and the
  reproduced configurations). It is long because the paper carries its own
  audit; trim only if a referee asks.

## Not supplied (journal-side)

- Publishing agreement and licence choice — after acceptance.
- Zenodo DOI for the archived release — after acceptance.
