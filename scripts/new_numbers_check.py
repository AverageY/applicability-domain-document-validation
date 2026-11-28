#!/usr/bin/env python
"""New-number check: did a rewrite introduce a number the old paper never had?

Compares the filled main text and SI with an earlier copy of both. Moving,
deleting or repeating a number is fine, including between the two files. A
value that appears in neither old file is listed, and the check fails.

Covers decimals (any number of places), percentages (integer ones too) and
comma-grouped counts such as 3,570. A minus sign is part of the value, a plus
sign is not. Section numbers and the reference list and literature-search
sections are ignored.

Limits: it compares SETS of values. A number replaced by a different number
that already appears somewhere in the old paper passes, as does a changed
plain integer ("27 of 39"). It is a net for invented, mistyped or re-rounded
values, not proof that each number sits in the right sentence.

Usage:
    python scripts/new_numbers_check.py --baseline FOLDER [--dir FOLDER] [--show-removed]
"""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from number_lock import strip_biblio  # noqa: E402
from xref_check import MAIN, SI, SECTION_REF  # noqa: E402

VALUE = re.compile(
    r"(?<![\w.])"
    r"([−-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)%?)"
    r"(?!\w|[.,]\d)")


def blank(m: re.Match) -> str:
    """Erase a match but keep its newlines, so line numbers stay right."""
    return re.sub(r"[^\n]", " ", m.group(0))


def values(path: Path) -> dict[str, list[str]]:
    # strip_biblio removes whole sections, so locate lines in the original.
    raw = path.read_text()
    text = strip_biblio(raw)
    text = SECTION_REF.sub(blank, text)
    text = re.sub(r"^#{1,6} (?:S?\d+(?:\.\d+)?\.?)(?=\s)", blank, text, flags=re.M)
    found: dict[str, list[str]] = {}
    for line in text.split("\n"):
        for m in VALUE.finditer(line):
            v = m.group(1)
            if not ("." in v or "%" in v or "," in v):
                continue
            key = v.replace("−", "-").replace(",", "")
            snippet = line[max(0, m.start() - 50):m.end() + 30].strip()
            found.setdefault(key, []).append(f"{path.name}: ...{snippet}...")
    return found


def collect(folder: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in (MAIN, SI):
        for key, where in values(folder / name).items():
            out.setdefault(key, []).extend(where)
    return out


def arg(flag: str, default: Path | None = None) -> Path | None:
    return Path(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main() -> int:
    base = arg("--baseline")
    here = arg("--dir", ROOT / "_local" / "manuscript_src")
    if base is None:
        print("--baseline FOLDER is required (a folder holding the old "
              f"{MAIN} and {SI})")
        return 2
    for folder in (base, here):
        gone = [n for n in (MAIN, SI) if not (folder / n).exists()]
        if gone:
            print(f"{folder} lacks {', '.join(gone)}")
            return 2
    if base.resolve() == here.resolve():
        print("baseline and current folder are the same; nothing to compare")
        return 2
    old, new = collect(base), collect(here)
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    print(f"distinct values: baseline {len(old)}, current {len(new)} | "
          f"new {len(added)} | no longer present {len(removed)}")
    for key in added:
        print(f"    NEW {key}")
        for where in new[key]:
            print(f"        {where}")
    if "--show-removed" in sys.argv:
        for key in removed:
            print(f"    GONE {key}  (was {old[key][0]})")
    print("\n" + ("NEW-NUMBER CHECK PASSED" if not added else
                  f"NEW-NUMBER CHECK FAILED: {len(added)} value(s) not in the baseline"))
    return 1 if added else 0


if __name__ == "__main__":
    sys.exit(main())
