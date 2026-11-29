"""Build a paste-ready review packet for an external LLM.

The manuscript is extracted from the compiled PDF (text only, figures are
listed by caption) together with a structured referee prompt and the facts a
reviewer needs (venue, length, review history).
"""
from __future__ import annotations

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUT = PAPER / "submission" / "gpt_review_packet.md"

PROMPT = """\
# Role

You are an associate editor of the *Journal of Computational Physics* (Elsevier)
who also referees in numerical analysis. You have handled papers on a posteriori
error estimation, verified computation, eigenvalue problems, and on neural
network solvers of PDEs. You are deciding whether to send this manuscript out,
and what you would tell the authors.

# Manuscript

Below is the full text of a submission (LaTeX compiled to PDF, text extracted;
figures are not included, only their captions). Read it before answering.

Context you should know:

- Target journal: Journal of Computational Physics, article type Full Length
  Article. The journal's guidance for a full article is about 35 pages; this
  manuscript is 54 pages, of which pages 50-54 are an appendix.
- Cross-disciplinary work of this kind is hard for editors to place; assume no
  referee has seen it yet.
- The authors supply the software: 146 tests, drivers that regenerate every
  table and figure, and the run records behind every number.

# What I need from you

Answer as the editor, not as a cheerleader. Be concrete and rank by impact.

1. **Desk decision.** Would you send this out, or return it without review?
   If you would return it, name the single reason in one sentence.
2. **Novelty, stated in one sentence** that you would accept as the paper's
   contribution. Then say whether the manuscript itself states it that clearly,
   and where it overclaims.
3. **Prior work.** Name the specific lines of work a referee from this
   community would expect to see engaged (authors, methods, not just topics),
   and say which of them the manuscript handles badly or not at all.
4. **Acceptance probability.** Give a range for acceptance at JCP *as the
   manuscript stands*, and a separate range *after* the five changes you rank
   highest. State the assumptions behind both numbers.
5. **The five changes** that would most raise the probability of acceptance,
   ordered, each with: what to change, where, and why it moves the number.
   Distinguish "needs new experiments" from "needs rewriting".
6. **Length.** Is 54 pages a problem for this journal, and if so what would you
   cut first without weakening the paper?
7. **Anything that would make you recommend rejection** even after revision.

Do not summarise the paper back to me. Do not compliment. If the honest answer
is that the contribution is too thin for JCP, say so and say which venue would
fit better.
"""


def extract() -> str:
    doc = fitz.open(PAPER / "main.pdf")
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        pages.append(f"\n\n----- page {i} -----\n\n{text}")
    return "".join(pages)


def main() -> None:
    body = extract()
    OUT.write_text(PROMPT + "\n\n# Manuscript text\n" + body, encoding="utf-8", newline="\n")
    words = len(body.split())
    print(f"wrote {OUT.name}: {words} words of manuscript text, {OUT.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
