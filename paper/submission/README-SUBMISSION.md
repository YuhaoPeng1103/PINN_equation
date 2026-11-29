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
| `paper/submission/nn-schrodinger-certify.zip` | Program archive: source, 143-test suite, drivers, `runs/` evidence, README, MIT licence |

Rebuild the archive after any change with
`python scripts/make_submission_archive.py`
(it is not tracked by git, since it duplicates the tree).

### What changed from the CPC version

| Change | Where |
|---|---|
| Journal name | `\journal{Journal of Computational Physics}` in `main.tex` |
| CPC Program Summary block deleted (41 lines) | `main.tex` — JCP has no such block |
| "Will be deposited in the CPC Program Library" → "release snapshot archived with a DOI on acceptance" | `main.tex`, *Code availability* |
| Abstract trimmed 209 → 194 words (JCP asks for about 200 max) | `main.tex` |
| Keywords 7 → 5 | `main.tex` |
| Cover letter rewritten for JCP, with a one-sentence disclosure of the CPC outcome | `paper/cover_letter.md` |

Nothing else in the manuscript changed: the sections, tables, figures,
references and the 143-test suite are untouched.

### The program archive

JCP's guide asks authors to make software available so that published results
can be reproduced. Upload `nn-schrodinger-certify.zip` — 819 files, 11.0 MB —
built from the repository root by `scripts/make_submission_archive.py`:

- `src/` — the certificate (`certify/`), the directed-rounding counter, the
  subspace certificate, the networks and the FD operators;
- `tests/` — the 143-test suite (`python tests/run_tests.py`);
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
- Abstract: 194 words.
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

- Abstract 194 words ≤ 200; keywords 5 (JCP asks for 4–6); highlights 5
  bullets, longest 78 characters ≤ 85.
- References numbered `[n]` in order of appearance (`elsarticle-num`), which
  is Elsevier's numeric style; 24 references, DOIs resolved on 2026-10-28
  (`tancik2020` has no DOI and is cited by volume and pages).
- Software statement, CRediT, funding, data availability, competing interests
  and the generative-AI declaration are all present.
- Build: `pdflatex; bibtex; pdflatex; pdflatex` exits 0, 0 overfull boxes,
  0 undefined references, 54 pages. `main.bbl` is non-empty (24 entries).
- Length: 54 pages against JCP's "about 35 pages for a full article" guidance.
  The body ends on p. 49; pp. 50–54 are the appendix (failure modes and the
  reproduced configurations). It is long because the paper carries its own
  audit; trim only if a referee asks.

## Not supplied (journal-side)

- Publishing agreement and licence choice — after acceptance.
- Zenodo DOI for the archived release — after acceptance.
