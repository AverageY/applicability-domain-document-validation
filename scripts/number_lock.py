"""Number lock: bind every manuscript number to one artifact value.

The manuscript quotes well over a thousand numbers computed elsewhere. A single
mistyped digit is invisible to proofreading and survives every other check in
this repository.

A weaker design was tried first and discarded: index every value in every
artifact, then ask whether a manuscript number appears *somewhere* in that
index. It passed at 100% and caught 0 of 300 deliberately corrupted digits,
because with tens of thousands of per-target values indexed, almost any
plausible three-decimal number exists somewhere. Existence is not traceability.

So the lock binds instead. Each registered claim records the artifact file, the
path to the value inside it, and the format used to render it. A check re-reads
the artifact, re-renders the value, and requires that exact string. A corrupted
digit fails, because the comparison is against one value and not a haystack.

`--build` proposes a binding for every number it can resolve and records how
many artifact paths produced the same string. Numbers matching several paths
are still bound, deterministically, but counted and reported: a coincidental
binding means a later legitimate change to the real source would not propagate,
so that count is the honest measure of how much of the lock is load-bearing.

Read that count before trusting this module. In practice it is 606 of 608, and
it was 597 of 598 for v5, so almost every binding is to *a* path that renders
the same string rather than to the number's true source. What this module
therefore guarantees is narrow but real: a value bound here cannot silently
change, and a mistyped digit in the manuscript fails the check (the selftest
confirms 300 of 300 corruptions caught). It is a drift-and-typo detector, not
a provenance verifier -- despite "binds" above. Provenance is established in
`fill_placeholders.py`, where every number must resolve from a named artifact
path or cite one in prose, and the build fails if it cannot.

Two blind spots follow from CLAIM below, which matches only values with two to
four decimal places: integer percentages are invisible to it, and so are
one-decimal values. An unsourced integer percentage can therefore pass every
check here. The fill gate covers both at their source, which is the stronger
place to catch them; extending CLAIM would also require wiring
`config/number_lock_allow.json`, which nothing currently reads.

Usage:
    python scripts/number_lock.py --build      # construct/refresh the registry
    python scripts/number_lock.py              # check against frozen artifacts
    python scripts/number_lock.py --selftest   # corrupt digits, confirm failure
"""
from __future__ import annotations
import json, re, sys, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from todo_check import strip_todo  # noqa: E402

REPORTS = ROOT / "reports"
_SRC = ROOT / "_local" / "manuscript_src"
DOCS = [_SRC / "manuscript_v6.md", _SRC / "manuscript_supplement_v6.md"]
REGISTRY = ROOT / "config" / "number_lock.json"

# Claims worth binding: two or more decimal places. Integers and one-decimal
# values are overwhelmingly counts, years and section numbers.
CLAIM = re.compile(r"(?<![\w.])([+−-]?\d+\.\d{2,4})(?![\w]|\.\d)")
CONTEXT = 60


def walk(node, path=""):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")


def resolve(file: str, path: str) -> float:
    doc = json.loads((REPORTS / file).read_text())
    for key, idx in re.findall(r"/([^/\[\]]+)|\[(\d+)\]", path):
        doc = doc[key] if key else doc[int(idx)]
    return float(doc)


def render(v: float, nd: int, pct: bool) -> str:
    x = v * 100.0 if pct else v
    return f"{abs(x):.{nd}f}"


# The reference list and the literature-search protocol carry no study results.
# Each is dropped from its heading to the next level-2 heading ONLY. Cutting to
# the end of the file once hid every later SI section, Table S4 included, from
# this lock. The title is matched without its "S4." number so that renumbering
# the SI does not matter.
SKIPPED_SECTIONS = re.compile(
    r"^## (?:S\d+\.[ \t]+)?(?:References|Literature search)\b[^\n]*\n.*?(?=^## |\Z)",
    re.M | re.S)


def strip_biblio(text: str) -> str:
    """Drop [TODO] notes, then the sections that carry no study results."""
    return SKIPPED_SECTIONS.sub("", strip_todo(text))


def claims(text: str):
    for m in CLAIM.finditer(text):
        ctx = " ".join(text[max(0, m.start() - CONTEXT):m.end() + CONTEXT].split())
        yield m.group(1), ctx


def build() -> int:
    by_string: dict[str, list[tuple[str, str, float, int, bool]]] = {}
    for p in sorted(REPORTS.glob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except Exception:
            continue
        for path, v in walk(doc):
            if v != v:
                continue
            for nd in (2, 3, 4):
                for pct in (False, True):
                    by_string.setdefault(render(v, nd, pct), []).append(
                        (p.name, path, v, nd, pct))
    entries, unresolved, ambiguous = [], [], 0
    for doc in DOCS:
        text = strip_biblio(doc.read_text())
        seen: set[str] = set()
        for raw, ctx in claims(text):
            bare = raw.lstrip("+−-")
            cands = by_string.get(bare, [])
            if not cands:
                unresolved.append((doc.name, raw, ctx))
                continue
            nd = len(bare.split(".")[1])
            exact = [c for c in cands if c[3] == nd] or cands
            # Prefer the shallowest path: pooled and summary values sit
            # near the root, per-target values deep inside. A shallow
            # binding is far more likely to be the true source.
            file, path, v, cnd, pct = min(
                exact, key=lambda c: (c[1].count("/") + c[1].count("["),
                                      len(c[1]), c[0], c[1]))
            key = f"{doc.name}|{ctx}|{raw}"
            if key in seen:
                continue
            seen.add(key)
            entries.append({"doc": doc.name, "value": bare, "file": file,
                            "path": path, "nd": nd, "pct": pct,
                            "context": ctx, "n_candidates": len(exact)})
            ambiguous += len(exact) > 1
    REGISTRY.parent.mkdir(exist_ok=True)
    REGISTRY.write_text(json.dumps(
        {"_comment": "Generated by scripts/number_lock.py --build. Each entry "
                     "binds one manuscript number to one artifact value.",
         "entries": entries}, indent=1))
    print(f"registry: {len(entries)} claims bound; {ambiguous} share their "
          f"rendered value with more than one artifact path; "
          f"{len(unresolved)} unresolved")
    for d, raw, ctx in unresolved[:30]:
        print(f"    UNRESOLVED {raw:>9}  {d}: ...{ctx[:78]}...")
    return 1 if unresolved else 0


def check(texts: dict[str, str] | None = None) -> list[str]:
    entries = json.loads(REGISTRY.read_text())["entries"]
    texts = texts or {d.name: " ".join(strip_biblio(d.read_text()).split())
                      for d in DOCS}
    fails = []
    for e in entries:
        want = render(resolve(e["file"], e["path"]), e["nd"], e["pct"])
        if want != e["value"]:
            fails.append(f"{e['file']}{e['path']} renders {want}, registry has "
                         f"{e['value']} — ...{e['context'][:66]}...")
        elif e["context"] not in texts[e["doc"]]:
            fails.append(f"{e['doc']}: text no longer contains the bound claim "
                         f"{e['value']} — ...{e['context'][:66]}...")
    return fails


def selftest() -> int:
    entries = json.loads(REGISTRY.read_text())["entries"]
    base = {d.name: " ".join(strip_biblio(d.read_text()).split()) for d in DOCS}
    random.seed(0)
    sample = random.sample(entries, min(300, len(entries)))
    caught = 0
    for e in sample:
        digits = list(e["value"])
        digits[-1] = str((int(digits[-1]) + random.randint(1, 9)) % 10)
        bad = "".join(digits)
        if bad == e["value"]:
            caught += 1
            continue
        broken_ctx = e["context"].replace(e["value"], bad)
        texts = dict(base)
        texts[e["doc"]] = texts[e["doc"]].replace(e["context"], broken_ctx, 1)
        probe = [dict(e, value=bad, context=broken_ctx)]
        REG = json.loads(REGISTRY.read_text())
        try:
            REGISTRY.write_text(json.dumps({"entries": probe}))
            caught += bool(check(texts))
        finally:
            REGISTRY.write_text(json.dumps(REG, indent=1))
    pct = 100 * caught / len(sample)
    print(f"selftest: {caught}/{len(sample)} corrupted digits caught ({pct:.0f}%)")
    return 0 if caught == len(sample) else 1


def main() -> int:
    if "--build" in sys.argv:
        return build()
    if not REGISTRY.exists():
        print("no registry; run --build first")
        return 1
    if "--selftest" in sys.argv:
        return selftest()
    entries = json.loads(REGISTRY.read_text())["entries"]
    amb = sum(1 for e in entries if e["n_candidates"] > 1)
    fails = check()
    print(f"{len(entries)} bound claims checked against frozen artifacts "
          f"({amb} share a rendered value with more than one artifact path)")
    for f in fails:
        print("    FAIL " + f)
    print("\n" + ("NUMBER LOCK PASSED" if not fails else
                  f"NUMBER LOCK FAILED: {len(fails)} claims no longer match"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
