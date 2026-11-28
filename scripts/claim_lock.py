"""Claim lock: bind every load-bearing assertion to a predicate over artifacts.

`number_lock.py` checks that the manuscript's digits match the artifacts.
`fill_placeholders.py` checks that every number has a source. Neither checks
that a *sentence* says something the data support, and that is where this
project's real errors have lived:

  - "Removing chemical families does nothing" stayed in the text while the
    artifact said the holdout costs 0.056 with an interval excluding zero.
  - An audit artifact asserted "a small GAIN, CI includes 0" beside a delta of
    -0.054, because the conclusion was a hardcoded string.
  - CDK4 was listed among below-chance cells though its AUC sits ABOVE its own
    permutation null.
  - 2.7 called an interval "the more conservative of the two" where it is
    narrower.

None of those is a wrong digit, so every digit-level check passed. What they
have in common is that each is a claim about a RELATION between numbers -- a
direction, an ordering, whether an interval covers zero, which of two intervals
is wider -- and a relation is machine-checkable even when the prose around it
is not.

So each entry below states a claim in English, names the sections that rest on
it, and gives a predicate over artifact values. A failing predicate means the
manuscript now asserts something its own frozen artifacts contradict.

Two further guards:

  - `verdict` entries pin the PASS/FAIL string of every artifact that computes
    one. These are pre-registered tests, and a flip is exactly the signal that
    prose needs re-reading: E4_group_means flipping PASS -> FAIL is what
    exposed the Butina distance-ordering bug. Pinning them means a flip fails
    the build instead of sitting unnoticed in a JSON file.
  - `forbid` lists phrases that must not appear while a predicate holds, for
    the specific failure where a number is updated and its sentence is not.

What this cannot check: a mechanism story. "Greedy centroid assignment
fractures dense series into small peripheral clusters" cited no number, so no
predicate can falsify it. The only defence against a fluent explanation of an
artifact is to pre-register the prediction and let the verdict stand when it is
inconvenient.

Usage:
    python scripts/claim_lock.py                 # check; non-zero on failure
    python scripts/claim_lock.py --seed-verdicts # refresh the pinned verdicts
    python scripts/claim_lock.py -v              # show every check, not just failures
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from todo_check import strip_todo  # noqa: E402

REPORTS = ROOT / "reports"
SRC = ROOT / "_local" / "manuscript_src"
REGISTRY = ROOT / "config" / "claim_lock.json"
DOCS = [SRC / "manuscript_v6.md", SRC / "manuscript_supplement_v6.md"]

_cache: dict[str, object] = {}


def load(name: str):
    if name not in _cache:
        _cache[name] = json.loads((REPORTS / name).read_text())
    return _cache[name]


def ref(spec: str):
    """Resolve "file.json:dotted.path", with [i] for list indices.

    Keys are matched greedily rather than by splitting on ".", because real keys
    in these artifacts contain dots and punctuation: the gate sweep is keyed by
    cutoff ("0.35") and R13's cells by contrast ("A->B|equal").
    """
    fname, _, path = spec.partition(":")
    node = load(fname.strip())
    path = path.strip()
    while path:
        m = re.match(r"^\[(\d+)\]\.?", path)
        if m:
            node = node[int(m.group(1))]
            path = path[m.end():]
            continue
        if not isinstance(node, dict):
            raise KeyError(f"not a dict at {path!r}")
        cands = sorted((k for k in node
                        if path == k or path.startswith(k + ".") or path.startswith(k + "[")),
                       key=len, reverse=True)
        if not cands:
            raise KeyError(f"no key for {path!r}")
        k = cands[0]
        node = node[k]
        path = path[len(k):].lstrip(".")
    return node


def manuscript_text() -> str:
    return " ".join(" ".join(strip_todo(d.read_text()).split())
                    for d in DOCS if d.exists()).lower()


# --- predicates -------------------------------------------------------------
# Each returns (ok, detail). Keep them few and literal; a predicate nobody can
# read is worse than no predicate.

def _num(x):
    return float(x)


def p_ci_excludes_zero(c):
    lo, hi = (_num(v) for v in ref(c["ci"]))
    want = c.get("direction", "any")
    ok = (hi < 0) if want == "negative" else (lo > 0) if want == "positive" else (hi < 0 or lo > 0)
    return ok, f"[{lo:+.3f}, {hi:+.3f}] direction={want}"


def p_ci_includes_zero(c):
    lo, hi = (_num(v) for v in ref(c["ci"]))
    return lo <= 0 <= hi, f"[{lo:+.3f}, {hi:+.3f}]"


def p_greater(c):
    a, b = _num(ref(c["left"])), _num(ref(c["right"]))
    m = float(c.get("margin", 0.0))
    return a > b + m, f"{a:.4f} > {b:.4f} + {m}"


def p_ordered(c):
    vals = [_num(ref(r)) for r in c["values"]]
    ok = all(x > y for x, y in zip(vals, vals[1:]))
    return ok, " > ".join(f"{v:.4f}" for v in vals)


def p_ratio_within(c):
    a, b = _num(ref(c["numerator"])), _num(ref(c["denominator"]))
    lo, hi = c["range"]
    r = a / b if b else float("nan")
    return lo <= r <= hi, f"ratio {r:.3f} in [{lo}, {hi}]"


def p_width_at_least(c):
    alo, ahi = (_num(v) for v in ref(c["ci"]))
    blo, bhi = (_num(v) for v in ref(c["at_least_as_wide_as"]))
    wa, wb = ahi - alo, bhi - blo
    return wa >= wb, f"width {wa:.4f} vs {wb:.4f}"


def p_ci_width_at_least(c):
    lo, hi = (_num(v) for v in ref(c["ci"]))
    want = float(c["min_width"])
    return (hi - lo) >= want, f"width {hi - lo:.3f} >= {want}"


def p_equals(c):
    got, want = ref(c["value"]), c["expected"]
    if isinstance(want, (int, float)):
        return abs(_num(got) - float(want)) <= float(c.get("tol", 0.0005)), f"{got} vs {want}"
    return str(got).strip() == str(want).strip(), f"{str(got)[:60]!r} vs {str(want)[:60]!r}"


def p_ci_covers(c):
    """The interval contains a stated value -- e.g. an AUC interval covering 0.5.

    Several claims in the paper are of the form "still indistinguishable from
    chance", which is an interval covering 0.5, not an interval covering zero.
    """
    lo, hi = (_num(v) for v in ref(c["ci"]))
    want = float(c["value"])
    return lo <= want <= hi, f"[{lo:.4f}, {hi:.4f}] covers {want}"


def p_verdict(c):
    got = str(ref(c["value"])).strip()
    want = str(c["expected"]).strip()
    return got.startswith(want) if c.get("prefix") else got == want, f"{got[:70]!r}"


PREDICATES = {
    "ci_excludes_zero": p_ci_excludes_zero,
    "ci_includes_zero": p_ci_includes_zero,
    "ci_covers": p_ci_covers,
    "greater_than": p_greater,
    "ordered_decreasing": p_ordered,
    "ratio_within": p_ratio_within,
    "ci_at_least_as_wide": p_width_at_least,
    "ci_width_at_least": p_ci_width_at_least,
    "equals": p_equals,
    "verdict_equals": p_verdict,
}


def main() -> int:
    if "--seed-verdicts" in sys.argv:
        return seed_verdicts()
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    reg = json.loads(REGISTRY.read_text())
    text = manuscript_text()
    blocking, warnings, checked = [], [], 0

    for e in reg["claims"]:
        kind = e["check"]["kind"]
        fn = PREDICATES.get(kind)
        if fn is None:
            blocking.append((e, f"unknown predicate {kind!r}"))
            continue
        try:
            ok, detail = fn(e["check"])
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        checked += 1

        # a predicate that holds may still forbid phrasings that contradict it
        phrase_hits = []
        if ok:
            for phrase in e.get("forbid", []):
                if phrase.lower() in text:
                    phrase_hits.append(phrase)

        if ok and not phrase_hits:
            if verbose:
                print(f"  OK    {e['id']:38} {detail}")
            continue
        why = detail if not ok else "text contains: " + "; ".join(repr(p) for p in phrase_hits)
        (warnings if e.get("severity") == "warn" else blocking).append((e, why))

    for e, why in warnings:
        print(f"\nWARN  {e['id']}\n      claim: {e['claim']}\n      {why}")
        if e.get("note"):
            print(f"      note: {e['note']}")
    for e, why in blocking:
        secs = ", ".join(e.get("sections", [])) or "unstated"
        print(f"\nFAIL  {e['id']}\n      claim: {e['claim']}\n      {why}"
              f"\n      re-read: {secs}")

    print(f"\n{checked} claims checked, {len(blocking)} failing, {len(warnings)} warnings")
    if blocking:
        print("\nCLAIM LOCK FAILED: the manuscript asserts something its own frozen "
              "artifacts no longer support. Re-read the sections named above before "
              "changing this registry.")
        return 1
    print("CLAIM LOCK PASSED")
    return 0


def seed_verdicts() -> int:
    """Refresh the pinned verdict strings from the current artifacts.

    Run this ONLY after reading the sections a changed verdict affects. Re-pinning
    a flipped verdict without re-reading the prose defeats the entire guard.
    """
    reg = json.loads(REGISTRY.read_text())
    changed = 0
    for e in reg["claims"]:
        if e["check"]["kind"] != "verdict_equals":
            continue
        got = str(ref(e["check"]["value"])).strip()
        if e["check"]["expected"] != got:
            print(f"  re-pinned {e['id']}: {e['check']['expected'][:40]!r} -> {got[:40]!r}")
            e["check"]["expected"] = got
            changed += 1
    REGISTRY.write_text(json.dumps(reg, indent=1) + "\n")
    print(f"{changed} verdict(s) re-pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
