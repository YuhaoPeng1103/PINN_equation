"""把 highlights.txt 渲染成 Elsevier 的 Highlights 文件（.docx）。

Elsevier 要求 3–5 条、每条不超过 85 个字符；源文件是唯一真相，
这个脚本只负责排版，避免手改 docx 之后与源文件不一致。

用法（仓库根目录）：
    python paper/make_highlights.py
输出 paper/highlights.docx
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt

PAPER = Path(__file__).resolve().parent
SRC = PAPER / "highlights.txt"
OUT = PAPER / "highlights.docx"
LIMIT = 85


def main() -> int:
    lines = [line.strip() for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert 3 <= len(lines) <= 5, f"需要 3–5 条，收到 {len(lines)}"
    for line in lines:
        assert len(line) <= LIMIT, f"超过 {LIMIT} 字符（{len(line)}）: {line}"

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)

    heading = doc.add_paragraph()
    run = heading.add_run("Highlights")
    run.bold = True
    for line in lines:
        doc.add_paragraph(line, style="List Bullet")

    doc.save(OUT)
    print(f"wrote {OUT.name}: {len(lines)} highlights, "
          f"longest {max(len(l) for l in lines)} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
