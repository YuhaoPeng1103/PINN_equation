"""Static consistency check for the manuscript sources.

Reports duplicate labels, labels never referenced, and \\ref targets that no
label defines.  It is a development aid; the LaTeX log remains authoritative.
"""

import re
import sys
from pathlib import Path

LABEL = re.compile(r"\\label\{([^}]*)\}")
REF = re.compile(r"\\(?:ref|eqref|autoref)\{([^}]*)\}")
INPUT = re.compile(r"\\input\{([^}]*)\}")


def expanded_text(document: Path, directory: Path) -> str:
    text = document.read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    return INPUT.sub(
        lambda match: expanded_text(directory / match[1], directory)
        if match[1].endswith(".tex")
        else expanded_text(directory / (match[1] + ".tex"), directory),
        text,
    )


def check(document: Path) -> int:
    print(document.name)
    text = expanded_text(document, document.parent)
    labels = LABEL.findall(text)
    refs = set(REF.findall(text))
    problems = 0

    dups = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dups:
        problems += len(dups)
        print("duplicate labels:", dups)

    unused = [lab for lab in labels if lab not in refs]
    print(f"{len(labels)} labels, {len(unused)} never referenced")
    for lab in unused:
        print("  unreferenced:", lab)

    missing = sorted(refs - set(labels))
    if missing:
        problems += len(missing)
        print("references with no label:")
        for lab in missing:
            print("  missing:", lab)

    return 1 if problems else 0


def main() -> int:
    here = Path(__file__).resolve().parent
    documents = [Path(name) for name in sys.argv[1:]] or [here / "main.tex", here / "supplement.tex"]
    return max(check(document) for document in documents)


if __name__ == "__main__":
    sys.exit(main())
