#!/usr/bin/env python
"""List every [TODO] left in the two manuscript drafts.

A TODO is a note about work still to be done. It is written as ONE line that
starts with "[TODO] ", with a blank line before and after it. The other checks
ignore such lines (via strip_todo / blank_todo below), so a note can sit next to
paper text without disturbing the checks on that text. Because they are ignored
there, this script also fails on any "todo" written another way, and
build_pdfs.py refuses to build while any remain.

Exits 0 only when no TODO is left.

Usage:
    python scripts/todo_check.py [--dir FOLDER]
"""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = ("manuscript_v6_draft.md", "manuscript_supplement_v6_draft.md")
TODO_LINE = re.compile(r"^\[TODO\] [^\n]*", re.M)
ANY_TODO = re.compile(r"\btodo\b", re.I)


def strip_todo(text: str) -> str:
    """Remove each TODO line and the blank line after it."""
    return re.sub(r"^\[TODO\] [^\n]*\n\n?", "", text, flags=re.M)


def blank_todo(text: str) -> str:
    """Empty each TODO line but keep it, so that line numbers stay right."""
    return TODO_LINE.sub("", text)


def scan(path: Path) -> tuple[list[tuple[int, str, str]], list[str]]:
    lines = path.read_text().split("\n")
    todos, problems, heading = [], [], "(top)"
    for i, line in enumerate(lines):
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
        if not ANY_TODO.search(line):
            continue
        where = f"{path.name}:{i + 1}"
        if not line.startswith("[TODO] "):
            problems.append(f"{where}: 'todo' not written as a '[TODO] ' line: {line[:80]}")
            continue
        if (i > 0 and lines[i - 1].strip()) or (i + 1 < len(lines) and lines[i + 1].strip()):
            problems.append(f"{where}: a TODO needs a blank line before and after")
        if "{{" in line:
            problems.append(f"{where}: a TODO must not contain a placeholder")
        todos.append((i + 1, heading, line[len("[TODO] "):]))
    return todos, problems


def main() -> int:
    folder = ROOT / "_local" / "manuscript_src"
    if "--dir" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--dir") + 1])
    total, bad = 0, []
    for name in DRAFTS:
        todos, problems = scan(folder / name)
        total += len(todos)
        bad += problems
        print(f"\n== {name}: {len(todos)} TODO")
        for line, heading, text in todos:
            print(f"  {line:4}  [{heading[:34]}] {text}")
    for p in bad:
        print("    FAIL " + p)
    print(f"\n{total} TODO left" + (f", {len(bad)} badly written" if bad else ""))
    return 1 if total or bad else 0


if __name__ == "__main__":
    sys.exit(main())
