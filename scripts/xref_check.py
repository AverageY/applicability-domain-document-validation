#!/usr/bin/env python
"""Cross-reference check: every pointer in the paper has a target.

Reads the filled main text and SI and fails on:
  - a section reference (§x.y) with no matching main-text heading;
  - a Figure / Table reference with no matching caption (S-numbered ones must
    be captioned in the SI, the others in the main text);
  - an "SI Sn" reference with no matching SI heading;
  - section, figure, table or SI numbering that repeats, skips or is out of
    order, and an SI contents list that disagrees with the SI headings;
  - a citation with no reference-list entry, an entry never cited, or entries
    not numbered in order of first citation;
  - a figure image file that does not exist.
Captions that nothing refers to are reported as warnings.

Limits: this proves a target EXISTS, not that it is the right one. A reference
that points at a different, existing section after renumbering still passes.
A bare "S2" is not checked, because S and S2 are also condition names; write
"SI S2" to refer to an SI section. The cover letter and README are not read.

Usage:
    python scripts/xref_check.py [--dir FOLDER]
"""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from todo_check import blank_todo  # noqa: E402

MAIN, SI = "manuscript_v6.md", "manuscript_supplement_v6.md"

NUM = r"\d+(?:\.\d+)?"
# "§3.3", "§§2.3–2.5", "§3.3 to §3.5", "§4.1, §4.3". A continuation without its
# own § must look like x.y, so that "§3.6 and 2 others" is not read as §2.
SECTION_REF = re.compile(
    rf"(?:§+\s*|\b[Ss]ections?\s+){NUM}"
    rf"(?:\s*(?:to|and|or|,|–|-)\s*(?:§+\s*{NUM}|\d+\.\d+(?![\d%])))*")
FLOAT_REF = re.compile(
    r"\b(Figure|Fig\.|Table)(s?)\s+(S?\d+)((?:\s*(?:and|to|–|-)\s*S?\d+(?![\d.%]))*)")
SI_REF = re.compile(r"\bSI\s+S\d+(?:\s*(?:and|to|or|,|–|-)\s*S\d+)*")
CAPTION = re.compile(r"^\*\*(Figure|Table) (S?\d+)\.", re.M)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def consecutive(label: str, numbers: list[int], errors: list[str]) -> None:
    if numbers != list(range(1, len(numbers) + 1)):
        errors.append(f"{label} numbering is {numbers}, expected 1..{len(numbers)} in order")


def check(folder: Path) -> tuple[list[str], list[str], dict]:
    texts = {n: blank_todo((folder / n).read_text()) for n in (MAIN, SI)}
    main, si = texts[MAIN], texts[SI]
    errors: list[str] = []
    warnings: list[str] = []
    counts = {"section": 0, "figure/table": 0, "SI section": 0, "citation": 0}

    # --- targets -----------------------------------------------------------
    sections = re.findall(r"^#{2,3} (\d+(?:\.\d+)?)\s", main, re.M)
    consecutive("main section", [int(s) for s in sections if "." not in s], errors)
    for top in [s for s in sections if "." not in s]:
        consecutive(f"subsections of §{top}",
                    [int(s.split(".")[1]) for s in sections if s.startswith(top + ".")],
                    errors)
    for s in sections:
        if "." in s and s.split(".")[0] not in sections:
            errors.append(f"heading {s} has no parent heading {s.split('.')[0]}")

    si_heads = re.findall(r"^## S(\d+)\.", si, re.M)
    consecutive("SI section", [int(x) for x in si_heads], errors)
    contents = re.findall(r"^- S(\d+)\.", si, re.M)
    if contents and contents != si_heads:
        errors.append(f"SI contents list S{contents} differs from SI headings S{si_heads}")

    captions: dict[tuple[str, str], str] = {}
    for name, text in texts.items():
        for m in CAPTION.finditer(text):
            kind, num = m.group(1), m.group(2)
            if (kind, num) in captions:
                errors.append(f"{name}: {kind} {num} is captioned twice")
            captions[(kind, num)] = name
            if num.startswith("S") != (name == SI):
                errors.append(f"{name}: {kind} {num} is captioned in the wrong file")
        for kind in ("Figure", "Table"):
            nums = [int(m.group(2).lstrip("S")) for m in CAPTION.finditer(text)
                    if m.group(1) == kind]
            consecutive(f"{name} {kind}", nums, errors)

    # --- references --------------------------------------------------------
    used: set[tuple[str, str]] = set()
    for name, text in texts.items():
        body = text.split("\n## References")[0]
        for m in SECTION_REF.finditer(body):
            for s in re.findall(NUM, m.group(0)):
                counts["section"] += 1
                if s not in sections:
                    errors.append(f"{name}:{line_of(body, m.start())}: §{s} has no heading "
                                  f"(in {m.group(0)!r})")
        for m in FLOAT_REF.finditer(body):
            if body[max(0, m.start() - 2):m.start()] == "**":
                continue                                    # the caption itself
            kind = "Table" if m.group(1) == "Table" else "Figure"
            nums = [m.group(3)] + re.findall(r"S?\d+", m.group(4))
            joined = re.fullmatch(r"\s*(?:to|–|-)\s*S?\d+", m.group(4))
            if joined:                                      # expand a range
                lo, hi = (int(x.lstrip("S")) for x in nums)
                pre = "S" if nums[0].startswith("S") else ""
                nums = [f"{pre}{i}" for i in range(lo, hi + 1)] or nums
            for num in nums:
                counts["figure/table"] += 1
                used.add((kind, num))
                if (kind, num) not in captions:
                    errors.append(f"{name}:{line_of(body, m.start())}: {kind} {num} "
                                  "has no caption")
        for m in SI_REF.finditer(body):
            for s in re.findall(r"S(\d+)", m.group(0)[2:]):
                counts["SI section"] += 1
                if s not in si_heads:
                    errors.append(f"{name}:{line_of(body, m.start())}: SI S{s} has no heading")
        for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
            if not (folder / m.group(1)).exists():
                errors.append(f"{name}:{line_of(text, m.start())}: image {m.group(1)} missing")
    for kind, num in sorted(set(captions) - used):
        warnings.append(f"{kind} {num} is captioned but nothing refers to it")

    # --- citations ---------------------------------------------------------
    body, _, reflist = main.partition("\n## References")
    items = [int(x) for x in re.findall(r"^(\d+)\.\s", reflist, re.M)]
    consecutive("reference list", items, errors)
    pairs = re.findall(r"\^\[(\d+)\]\(#ref(\d+)\)", body)
    counts["citation"] = len(pairs)
    for shown, anchor in pairs:
        if shown != anchor:
            errors.append(f"citation shows {shown} but links to ref{anchor}")
    first = list(dict.fromkeys(int(a) for a, _ in pairs))
    for n in first:
        if n not in items:
            errors.append(f"citation {n} has no reference-list entry")
    for n in items:
        if n not in first:
            errors.append(f"reference {n} is listed but never cited")
    if first != sorted(first):
        bad = next(i for i, (a, b) in enumerate(zip(first, sorted(first))) if a != b)
        errors.append("references are not numbered in order of first citation "
                      f"(first break: [{first[bad]}] appears before [{sorted(first)[bad]}])")
    return errors, warnings, counts


def main() -> int:
    folder = ROOT / "_local" / "manuscript_src"
    if "--dir" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--dir") + 1])
    errors, warnings, counts = check(folder)
    print("references checked: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for w in warnings:
        print("    WARN " + w)
    for e in errors:
        print("    FAIL " + e)
    print("\n" + ("XREF CHECK PASSED" if not errors else
                  f"XREF CHECK FAILED: {len(errors)} problem(s)"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
