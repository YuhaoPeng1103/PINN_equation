"""Render paper/cover_letter.md into an upload-ready .docx and .pdf.

The Markdown source is the single source of truth.  Paragraphs are rejoined
before inline markup is parsed, because the source is hard-wrapped and both
emphasis and the quoted title span line breaks.

Usage (from the repository root)::

    python paper/make_cover_letter.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

PAPER = Path(__file__).resolve().parent
SRC = PAPER / "cover_letter.md"
DOCX = PAPER / "cover_letter.docx"
PDF = PAPER / "cover_letter.pdf"

SIGNATURE = "Yours sincerely,"


def read_blocks() -> list[str]:
    """Return the letter as blocks: one per paragraph, one per signature line.

    The heading is dropped.  Body paragraphs are hard-wrapped in the source and
    are rejoined; the signature block keeps its line structure, because the
    affiliation and e-mail must not run together on one line.
    """
    text = SRC.read_text(encoding="utf-8")
    raw = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    assert raw[0].lstrip("# ").lower() == "cover letter", raw[0]
    blocks: list[str] = []
    for block in raw[1:]:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if any("cug.edu.cn" in line for line in lines):
            blocks.extend(lines)
        else:
            blocks.append(" ".join(lines))
    return blocks


def add_runs(paragraph, line: str) -> None:
    """Add text to a paragraph, honouring **bold** and *italic*."""
    for token in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", line):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)


def build_docx(blocks: list[str]) -> None:
    """Write the .docx; blocks already carry the signature line structure."""
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.15

    salutation, body = blocks[0], blocks[1:]
    add_runs(doc.add_paragraph(), salutation)

    sig_at = next(i for i, b in enumerate(body) if b == SIGNATURE)
    for block in body[:sig_at]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, block)

    # signature block: no space between the four lines
    doc.add_paragraph()
    for block in body[sig_at + 1:]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        add_runs(p, block)

    doc.save(str(DOCX))


def _escape(text: str) -> str:
    """Escape the LaTeX specials that appear in the letter."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _smart_quotes(text: str) -> str:
    """Straight quotes to typographic ones (the letter quotes a title)."""
    out = []
    opening = True
    for ch in text:
        if ch == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def _to_latex(line: str) -> str:
    """Markdown-lite to LaTeX: **bold**, *italic*, bare URLs."""
    out = []
    for token in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|https?://\S+)", line):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            out.append(r"\textbf{" + _escape(_smart_quotes(token[2:-2])) + "}")
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            out.append(r"\emph{" + _escape(_smart_quotes(token[1:-1])) + "}")
        elif token.startswith("http"):
            out.append(r"\url{" + token + "}")
        else:
            out.append(_escape(_smart_quotes(token)))
    return "".join(out)


def build_pdf(blocks: list[str]) -> None:
    """Compile the letter with xelatex (no pandoc dependency)."""
    salutation, body = blocks[0], blocks[1:]
    sig_at = next(i for i, b in enumerate(body) if b == SIGNATURE)
    paragraphs = [salutation] + body[:sig_at]
    signature = body[sig_at + 1:]

    tex = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[a4paper,margin=1in]{geometry}",
        r"\usepackage{fontspec}",
        r"\setmainfont{Times New Roman}",
        r"\usepackage[colorlinks=true,urlcolor=black,linkcolor=black]{hyperref}",
        r"\usepackage{microtype}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{0.8em}",
        r"\begin{document}",
    ]
    tex += [_to_latex(p) + "\n" for p in paragraphs]
    tex.append(r"\vspace{0.5em}")
    tex += [_to_latex(line) + r"\\" for line in signature]
    tex.append(r"\end{document}")

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "cover_letter.tex"
        src.write_text("\n".join(tex), encoding="utf-8", newline="\n")
        subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={tmp}", str(src)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        shutil.copyfile(Path(tmp) / "cover_letter.pdf", PDF)


def main() -> None:
    blocks = read_blocks()
    build_docx(blocks)
    build_pdf(blocks)
    print(f"wrote {DOCX.name} ({DOCX.stat().st_size} bytes)")
    print(f"wrote {PDF.name} ({PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
