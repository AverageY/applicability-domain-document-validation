#!/usr/bin/env python
"""Fill {{TOKEN}} placeholders in the v6 draft from the frozen artifacts.

Resolution order per token:
  1. an explicit override (values corrected during the audit);
  2. the artifact file and JSON path named in the manifest, formatted to match
     the manuscript's existing print format;
  3. the manifest's recorded value, which the audit verified against artifacts.

Anything that resolves to none of these is left as a visible {{TOKEN}} and
listed in the gap report, so an unfilled number can never pass silently.

Tier 1. Writes manuscript_v6.md and fill_report.md into the manuscript
source folder (_local/manuscript_src), which is not published.
"""
from __future__ import annotations
import json, re, sys, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS, REPORTS = ROOT / "_local" / "manuscript_src", ROOT / "reports"

# Values corrected during the audit; these win over everything else.
# Values that outrank the artifact. This dict is resolution step 1, so an entry
# here is immune to a producer re-run AND to the unsourced-number gate below --
# which is how S2_SHARE_GE06 and B_SHARE_GE06 kept printing 12% and 29% after
# R2_S_shares was re-run and gave 10% and 24%. Both were removed on 2026-11-26.
# Add an entry only for a number no artifact path can express, and expect
# check_overrides() to fail the build if the artifact later disagrees.
OVERRIDE = {
    # the registry's own size; no JSON path expresses "number of entries"
    "N_CAND": "49", "N_CAND_NONKINASE": "16",
    # R10 stores coverage unrounded; the manuscript prints one decimal
    "COV_CAL_B": "2.3%",
}

# Numbers allowed to carry no artifact of their own. Both exemptions are
# deliberate and narrow; anything else without a source fails the build.
#   REF<n>_*  values quoted from a cited paper, which this repo cannot produce.
ALLOW_UNSOURCED = re.compile(r"^REF\d+_")
#   OWN_OTHER_RATIO renders as "6:1", a spoken ratio rather than a number, so
#   fmt_like cannot format it. Its path documents the division; the quotient is
#   0.5544/0.0903 = 6.1.
ALLOW_UNRESOLVED = {"OWN_OTHER_RATIO"}

_cache = {}
def load(f):
    if f not in _cache:
        _cache[f] = json.loads((REPORTS / Path(f).name).read_text())
    return _cache[f]

def _node(obj, path):
    """walk() without the numeric requirement: return whatever node path names.

    Supports dotted keys, [n] list indices, and [field==value] to pick one
    record out of a list of records.
    """
    path = path.strip().strip("`")
    while path:
        m = re.match(r"^\[(\d+)\]\.?", path)
        if m:
            obj = obj[int(m.group(1))]; path = path[m.end():]; continue
        m = re.match(r"^\[\s*(\w+)\s*==\s*([^\]]+?)\s*\]\.?", path)
        if m:
            key, want = m.group(1), m.group(2).strip().strip("'\"")
            obj = next(r for r in obj if str(r.get(key)) == want)
            path = path[m.end():]; continue
        if not isinstance(obj, dict): raise KeyError(path)
        c = sorted([k for k in obj if path == k or path.startswith(k + ".") or path.startswith(k + "[")],
                   key=len, reverse=True)
        if not c: raise KeyError(path)
        k = c[0]; obj = obj[k]; path = path[len(k):].lstrip(".")
    return obj

def walk(obj, path):
    path = path.strip().strip("`")
    neg = path.startswith("-")
    if neg: path = path[1:].strip()
    obj = _node(obj, path)
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise TypeError("not numeric")
    return -obj if neg else obj

# ---------------------------------------------------------------------------
# Expression resolution.
#
# Many manifest paths are derivations, not plain JSON pointers:
#
#   a ; b                      a point estimate followed by its interval
#   a - b,  a / b              differences and ratios
#   (a - 0.5) / (b - 0.5)      margin-over-chance fractions
#   SUM|COUNT|MIN|MAX|MEDIAN|LEN(x.<target>.y)    aggregations over targets
#   list[field==value].leaf    one record picked out of a list
#
# walk() cannot evaluate any of these. Before this layer existed they raised,
# were swallowed by a bare `except`, and fell through to the manifest's
# remembered value -- which the report then labelled "audit-verified" even
# though nothing had re-derived it. Resolving them here turns those remembered
# numbers into live bindings that fail loudly when an artifact changes.
#
# Binary operators must be surrounded by spaces, because key names themselves
# contain hyphens (e.g. `deltas.S-A.mean`). A plain pointer is always tried
# first, so hyphenated keys keep working.
# ---------------------------------------------------------------------------
AGG = {"SUM": lambda xs: float(sum(xs)), "COUNT": lambda xs: float(len(xs)),
       "MIN": lambda xs: float(min(xs)), "MAX": lambda xs: float(max(xs)),
       "MEDIAN": lambda xs: float(statistics.median(xs)),
       "LEN": lambda xs: float(len(xs))}

def _unescape(path):
    """Manifest cells are markdown table cells, so a literal | arrives as \\|."""
    return path.replace("\\|", "|")

def _expand(f, path):
    """Resolve a path containing the <target> wildcard to its list of leaves."""
    pre, rest = path.split("<target>", 1)
    m = re.match(r"([^.]*)\.?(.*)$", rest)
    suffix, tail = m.group(1), m.group(2)
    node = _node(load(f), pre.rstrip("."))
    out = []
    for k, sub in node.items():
        if suffix and not k.endswith(suffix):
            continue
        out.append(_node(sub, tail) if tail else sub)
    if not out:
        raise KeyError(f"<target> matched nothing: {path}")
    return out

def _agg(f, expr):
    """Evaluate SUM/COUNT/MIN/MAX/MEDIAN/LEN, optionally with a predicate."""
    m = re.fullmatch(r"(SUM|COUNT|MIN|MAX|MEDIAN|LEN)\((.+)\)", expr.strip())
    if not m:
        return None
    kind, inner = m.group(1), m.group(2).strip()
    cond = None
    # Spaces around the operator are required: the <target> wildcard contains a
    # bare "<", which must not be mistaken for a comparison.
    cm = re.fullmatch(r"(.+?)\s+(<|>|==|!=)\s+(.+)", inner)
    if cm:
        inner, op, rhs = cm.group(1).strip(), cm.group(2), cm.group(3).strip()
        try:
            cond = (op, float(rhs))
        except ValueError:
            cond = (op, rhs.strip("'\""))     # a string class label, e.g. kinase
    if cond and isinstance(cond[1], str):
        op, want = cond
        vals = [str(x) for x in _expand(f, inner)]
        hit = sum(1 for v in vals if (v == want if op == "==" else v != want))
        return float(hit)
    if "<target>" not in inner:
        node = _node(load(f), inner)
        if kind in ("LEN", "COUNT"):
            return float(len(node))
        vals = [float(x) for x in (node.values() if isinstance(node, dict) else node)]
    else:
        vals = [float(x) for x in _expand(f, inner)]
    if cond:
        op, thr = cond
        test = {"<": lambda v: v < thr, ">": lambda v: v > thr,
                "==": lambda v: v == thr, "!=": lambda v: v != thr}[op]
        return float(sum(1 for v in vals if test(v)))
    return AGG[kind](vals)

def _scalar(f, path):
    """Resolve one path or arithmetic expression to a single float."""
    path = path.strip()
    a = _agg(f, path)
    if a is not None:
        return a
    try:
        return walk(load(f), path)          # plain pointer wins; keeps hyphens working
    except Exception:
        pass
    parts = re.split(r" ([-+*/]) ", path)   # spaces required around operators
    if len(parts) < 3:
        raise KeyError(path)
    expr = []
    for p in parts:
        if p in ("+", "-", "*", "/"):
            expr.append(p); continue
        s, lead, trail = p.strip(), "", ""
        # Strip only parentheses that are unbalanced within this atom, so that a
        # function call such as LEN(targets) keeps its own closing bracket.
        while s.startswith("(") and s.count(")") < s.count("("):
            lead += "("; s = s[1:].strip()
        while s.endswith(")") and s.count("(") < s.count(")"):
            trail += ")"; s = s[:-1].strip()
        try:
            v = float(s)                    # a bare literal such as the 0.5 of a margin
        except ValueError:
            v = _scalar(f, s)
        expr.append(f"{lead}{v!r}{trail}")
    joined = " ".join(expr)
    if not re.fullmatch(r"[-+*/()\d.eE\s]+", joined):
        raise ValueError(f"unsafe expression: {joined}")
    return float(eval(joined, {"__builtins__": {}}, {}))  # numerals/operators only

def md_quote(f, path, recorded):
    """Verify a number that an artifact documents in prose rather than in JSON.

    Not every verified number reaches a JSON file. Some live in the markdown
    companion of an artifact -- a construction note, a reconciliation, a
    one-off check. Those were previously indistinguishable from numbers with no
    source at all, because the manifest could only bind JSON paths, so the
    report labelled them UNTRACED and a reader could reasonably conclude the
    number was invented.

    A row may instead cite `contains: <literal text>` against a .md artifact.
    The check is real: the text must appear verbatim in that file, and the
    recorded value must appear inside the cited text. That proves the number is
    written down in a frozen artifact, which is what UNTRACED should have meant.
    """
    m = re.fullmatch(r"contains:\s*(.+)", path.strip(), re.S)
    if not m:
        return None
    phrase = m.group(1).strip()
    body = (REPORTS / Path(f).name).read_text()
    if phrase not in body:
        raise KeyError(f"cited text absent from {f}: {phrase[:60]!r}")
    bare = recorded.strip().lstrip("+").rstrip("%")
    if bare and bare not in phrase:
        raise ValueError(f"recorded {recorded!r} not inside cited text")
    return recorded

def resolve(f, path):
    """Resolve a manifest path to a float, or to a list for a composite."""
    path = _unescape(path).strip().strip("`")
    if ";" not in path:
        return _scalar(f, path)
    vals = []
    for part in path.split(";"):
        part = part.strip()
        if part.startswith("[") and part.endswith("]") and "==" not in part:
            for sub in part[1:-1].split(","):
                vals.append(_scalar(f, sub.strip()))
            continue
        try:
            vals.append(_scalar(f, part))
        except Exception:
            node = _node(load(f), part.lstrip("-").strip())
            if not isinstance(node, (list, tuple)):
                raise
            sign = -1.0 if part.strip().startswith("-") else 1.0
            vals.extend(sign * float(x) for x in node)
    return vals

# A comma counts as a thousands separator only between digit groups, so that a
# list such as "37, 37, 34" keeps its separators instead of parsing as one number.
_NUM = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")

def fmt_multi(vals, template):
    """Render several values into the shape of a composite recorded value.

    "+0.096 [+0.063, +0.138]" has three numeric slots; each resolved value is
    formatted with fmt_like against the slot it replaces, so signs, decimal
    places and percent signs all follow the manuscript's own print format.
    """
    slots = _NUM.findall(template)
    if len(slots) != len(vals):
        raise ValueError(f"{len(vals)} values for {len(slots)} slots")
    parts = _NUM.split(template)
    out = []
    for i, slot in enumerate(slots):
        out.append(parts[i]); out.append(fmt_like(vals[i], slot))
    out.append(parts[-1])
    return "".join(out)

def fmt_like(val, template):
    """Render val in the same shape as the template string.

    Percent scaling is the subtle part. Some artifacts store a percentage as
    0.82 meaning 82%, others store it as 0.8157 already meaning 0.8%. Choosing
    by magnitude alone silently turns 0.8% into 81.6%, so the scaling is picked
    as whichever one agrees with the value the manifest records.
    """
    t = template.strip()
    pct = "%" in t
    core = t.replace(",", "").replace("%", "").replace("+", "").replace("−", "-").strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", core):
        raise ValueError("template not a plain number")
    nd = len(core.split(".")[1]) if "." in core else 0
    if pct:
        want = float(core)
        val = val if abs(val - want) <= abs(val * 100 - want) else val * 100
    s = f"{val:,.{nd}f}" if abs(val) >= 1000 else f"{val:.{nd}f}"
    if t.startswith("+") and val > 0: s = "+" + s
    return s + ("%" if pct else "")

def main():
    src = DOCS / "manuscript_v6_draft.md"
    text = src.read_text()
    rows = {}
    for line in (DOCS / "manuscript_v6_placeholders.md").read_text().splitlines():
        m = re.match(r"\|\s*`([A-Z0-9_]+)`\s*\|(.*?)\|(.*?)\|(.*?)\|(.*?)\|\s*$", line)
        if m:
            tok, what, v5, f, path = [x.strip() for x in m.groups()]
            rows[tok] = (what, v5, f, path)

    used = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", text)))
    filled, by_src, gaps, unresolved = {}, {}, [], []
    for tok in used:
        if tok in OVERRIDE:
            filled[tok] = OVERRIDE[tok]; by_src[tok] = "audit override"; continue
        if tok not in rows:
            gaps.append((tok, "no manifest row")); continue
        what, v5, f, path = rows[tok]
        if ("UNTRACED" not in f and "UNTRACED" not in path and v5 not in ("", "n/a", "-")
                and not v5.lower().startswith("n/a") and "\\" not in v5):
            try:
                quoted = md_quote(f, path, v5) if f.endswith(".md") else None
                if quoted is not None:
                    filled[tok] = quoted
                    by_src[tok] = f"markdown-verified: {Path(f).name}"
                    continue
                got = resolve(f, path)
                filled[tok] = (fmt_multi(got, v5) if isinstance(got, list)
                               else fmt_like(got, v5))
                by_src[tok] = f"artifact: {Path(f).name}"
                continue
            except Exception as e:
                # record why, so a silent fallback can never pass unnoticed
                unresolved.append((tok, f, path, v5, f"{type(e).__name__}: {e}"))
        if v5 and v5 not in ("", "n/a", "-") and not v5.lower().startswith("n/a") \
                and re.search(r"\d", v5) and "\\" not in v5:
            filled[tok] = v5
            by_src[tok] = "manifest value (audit-verified)" if "UNTRACED" not in f else "manifest value (UNTRACED)"
        else:
            gaps.append((tok, f"no resolvable value ({f})"))

    # cross-check: an artifact value that disagrees with the recorded value by
    # more than rounding is a scaling or path bug, not a correction.
    #
    # Composites ("+0.096 [+0.063, +0.138]") are compared SLOT BY SLOT. A plain
    # float() on the whole string raises, and an earlier version of this check
    # swallowed that exception and skipped the token, so 32 composite tokens --
    # every interval in Table 1, every S-condition delta -- were never
    # drift-checked at all. Three of them carried recorded values whose SIGN
    # disagreed with the artifact. Nothing rendered wrong, because `fmt_multi`
    # raises on a slot-count mismatch and the values come from the artifact,
    # but `fmt_like` picks percent scaling by agreeing with the recorded slot,
    # so a stale slot can silently rescale its own value. That is the bug that
    # once printed 0.019 as "0%".
    def _slots(s):
        out = []
        for m in _NUM.findall(s):
            try:
                out.append(float(m.replace("\u2212", "-").replace(",", "").rstrip("%")))
            except ValueError:
                return None
        return out

    drift = []
    for tok, val in filled.items():
        if not by_src.get(tok, "").startswith("artifact"): continue
        rec = rows[tok][1]
        a, b = _slots(val), _slots(rec)
        if a is None or b is None or not b or len(a) != len(b):
            continue
        if any(abs(x) > 1e-9 and abs(x - y) > max(0.02 * abs(x), 0.0011)
               for x, y in zip(a, b)):
            drift.append((tok, rec, val, by_src[tok]))

    out = re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda m: filled.get(m.group(1), m.group(0)), text)
    (DOCS / "manuscript_v6.md").write_text(out)

    rep = ["# Placeholder fill report", "",
           f"- tokens used in the draft: **{len(used)}**",
           f"- filled: **{len(filled)}**",
           f"- left unfilled: **{len(gaps)}**", "", "## Source of each filled value", "",
           "| source | count |", "|---|---|"]
    from collections import Counter
    for k, v in Counter(by_src.values()).most_common():
        rep.append(f"| {k} | {v} |")
    if unresolved:
        rep += ["", "## Named an artifact but could not be resolved", "",
                "These fell back to the manifest's recorded value. The number is NOT",
                "re-derived from the artifact, so a change in the artifact would not",
                "propagate here. Each row needs either a fixable path or a producer.", "",
                "| token | recorded | artifact | path | why |", "|---|---|---|---|---|"]
        for tok, f, path, v5, why in sorted(unresolved):
            rep.append(f"| `{tok}` | {v5} | {f} | `{path}` | {why} |")
    if drift:
        rep += ["", "## Artifact value disagrees with the recorded value", "",
                "Each row is either a correction the artifact supplies or a bug in the",
                "path or the scaling. Check every one.", "",
                "| token | recorded | filled from artifact | source |", "|---|---|---|---|"]
        rep += [f"| `{t}` | {r} | {v} | {s_} |" for t, r, v, s_ in drift]
    if gaps:
        rep += ["", "## Unfilled (still visible as {{TOKEN}} in the text)", "",
                "| token | reason |", "|---|---|"]
        rep += [f"| `{t}` | {r} |" for t, r in gaps]
    untr = [t for t in filled if by_src[t] == "manifest value (UNTRACED)"]
    if untr:
        rep += ["", "## Filled from the manifest but with no producing artifact", "",
                "These carry the value the manuscript has always quoted, with no artifact",
                "to re-derive them from. Numbers quoted from cited papers belong here;",
                "anything else is unsourced and fails the build.", ""]
        rep += [f"- `{t}` = {filled[t]}" for t in sorted(untr)]
    (DOCS / "fill_report.md").write_text("\n".join(rep) + "\n")

    print(f"tokens used {len(used)} | filled {len(filled)} | unfilled {len(gaps)} | drift {len(drift)}")
    for t_, r_, v_, _s in drift:
        print(f"   DRIFT {t_:<28} recorded {r_:<22} filled {v_}")
    for k, v in Counter(by_src.values()).most_common():
        print(f"   {k:<38}{v}")
    leftover = len(re.findall(r"\{\{[A-Z0-9_]+\}\}", out))
    print(f"\nremaining placeholders in output: {leftover}")
    print(f"wrote {DOCS/'manuscript_v6.md'} and {DOCS/'fill_report.md'}")

    # The gate. A number with no artifact behind it used to be reported and then
    # tolerated, so a "needs a producer" note could sit in the report across
    # review rounds without ever blocking anything. Anything unsourced now fails
    # the build, with two deliberate exemptions.
    # An override must not silently contradict its own artifact.
    override_conflicts = []
    for tok in OVERRIDE:
        if tok not in rows:
            continue
        _, v5, af, path = rows[tok]
        if "UNTRACED" in af or "UNTRACED" in path:
            continue
        try:
            got = resolve(af, path)
            shown = fmt_multi(got, OVERRIDE[tok]) if isinstance(got, list) else fmt_like(got, OVERRIDE[tok])
        except Exception:
            continue
        if shown != OVERRIDE[tok]:
            override_conflicts.append((tok, OVERRIDE[tok], shown, af, path))
    for tok, ov, shown, af, path in override_conflicts:
        print(f"\nOVERRIDE   {tok} is pinned to {ov} but {af}:{path} now gives {shown}")

    bad = [t for t in untr if not ALLOW_UNSOURCED.match(t)]
    stuck = [t for t, *_ in unresolved if t not in ALLOW_UNRESOLVED]
    if bad or stuck or gaps or leftover or override_conflicts:
        for t, r in gaps:
            print(f"\nUNFILLED   {t} ({r}) -- left as a literal placeholder in the output")
        if leftover:
            print(f"\n{leftover} placeholder(s) remain in the manuscript text")
        for t in sorted(bad):
            print(f"\nUNSOURCED  {t} = {filled[t]}  (no artifact, not a cited-paper number)")
        for t in sorted(stuck):
            print(f"\nUNRESOLVED {t}  names an artifact but the path does not evaluate")
        print("\nFAILED: every number must resolve from an artifact, cite one in prose "
              "(`contains: ...` against a .md), or be an exempt value above.")
        return 1
    print(f"all {len(filled)} numbers resolve from artifacts, cited prose, or an "
          f"explicit exemption")
    return 0


if __name__ == "__main__":
    sys.exit(main())
