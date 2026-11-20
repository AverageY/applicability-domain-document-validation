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
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS, REPORTS = ROOT / "_local" / "manuscript_src", ROOT / "reports"

# Values corrected during the audit; these win over everything else.
OVERRIDE = {
    "N_CAND": "49", "N_CAND_NONKINASE": "16",      # registry is internally consistent at 49
    "S2_SHARE_GE06": "12%", "B_SHARE_GE06": "29%", # v5 rounded down
    "COV_CAL_B": "2.3%",
}

_cache = {}
def load(f):
    if f not in _cache:
        _cache[f] = json.loads((REPORTS / Path(f).name).read_text())
    return _cache[f]

def walk(obj, path):
    path = path.strip().strip("`")
    neg = path.startswith("-")
    if neg: path = path[1:].strip()
    while path:
        m = re.match(r"^\[(\d+)\]\.?", path)
        if m:
            obj = obj[int(m.group(1))]; path = path[m.end():]; continue
        if not isinstance(obj, dict): raise KeyError(path)
        c = sorted([k for k in obj if path == k or path.startswith(k + ".") or path.startswith(k + "[")],
                   key=len, reverse=True)
        if not c: raise KeyError(path)
        k = c[0]; obj = obj[k]; path = path[len(k):].lstrip(".")
    if not isinstance(obj, (int, float)): raise TypeError("not numeric")
    return -obj if neg else obj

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
    filled, by_src, gaps = {}, {}, []
    for tok in used:
        if tok in OVERRIDE:
            filled[tok] = OVERRIDE[tok]; by_src[tok] = "audit override"; continue
        if tok not in rows:
            gaps.append((tok, "no manifest row")); continue
        what, v5, f, path = rows[tok]
        if ("UNTRACED" not in f and "UNTRACED" not in path and v5 not in ("", "n/a", "-")
                and not v5.lower().startswith("n/a") and "\\" not in v5):
            try:
                filled[tok] = fmt_like(walk(load(f), path), v5)
                by_src[tok] = f"artifact: {Path(f).name}"
                continue
            except Exception:
                pass
        if v5 and v5 not in ("", "n/a", "-") and not v5.lower().startswith("n/a") \
                and re.search(r"\d", v5) and "\\" not in v5:
            filled[tok] = v5
            by_src[tok] = "manifest value (audit-verified)" if "UNTRACED" not in f else "manifest value (UNTRACED)"
        else:
            gaps.append((tok, f"no resolvable value ({f})"))

    # cross-check: an artifact value that disagrees with the recorded value by
    # more than rounding is a scaling or path bug, not a correction
    drift = []
    for tok, val in filled.items():
        if not by_src.get(tok, "").startswith("artifact"): continue
        rec = rows[tok][1]
        try:
            a = float(re.sub(r"[,%+]", "", val).replace("\u2212", "-"))
            b = float(re.sub(r"[,%+]", "", rec).replace("\u2212", "-"))
        except Exception:
            continue
        if abs(b) > 1e-9 and abs(a - b) > max(0.02 * abs(b), 0.0011):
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
                "These carry the value the manuscript has always quoted. The audit could not",
                "find a script or artifact that generates them. Seven are numbers from cited",
                "papers and belong here. The rest should get a producer before submission.", ""]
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


if __name__ == "__main__":
    main()
