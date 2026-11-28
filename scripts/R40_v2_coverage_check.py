#!/usr/bin/env python3
"""Compare the v2 paper and SI with the rewritten paper and SI. Reads only.

Lists (1) number placeholders used in v2 and not now, (2) decimals, percentages and comma
counts printed in v2 and nowhere now, and (3) v2 sentences with no close match now.
(3) is a reading aid: a low word overlap does not prove content was lost, and a high one
does not prove it was kept. Someone has to read the list.

Usage: python scripts/R40_v2_coverage_check.py [--threshold 0.5] [--out report.json]
The v2 copy is local only: backups/pre_rewrite_20261127-121949/manuscript_src/.
NEVER save its report in reports/: number_lock.py --build treats every JSON there as a result and will bind
paper numbers to the word-overlap scores.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "backups" / "pre_rewrite_20261127-121949" / "manuscript_src"
NEW = ROOT / "_local" / "manuscript_src"
FILES = ["manuscript_v6", "manuscript_supplement_v6"]
STOP = set("the a an of in on to and or for with that this it is are was were be been by as at from we our "
           "its their they which than not no does do did can may also these those each all more less one two".split())


def body(path):
    t = path.read_text(encoding="utf-8").split("\n## References")[0]
    return "\n".join(l for l in t.splitlines() if not l.startswith("[TODO]"))


def numbers(t):
    t = re.sub(r"\^\[\d+\]\(#ref\d+\)|`[^`]*`|!\[[^\]]*\]\([^)]*\)|10\.\d{4,}/\S+", " ", t)
    t = t.replace("−", "-")
    found = re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+\.\d+%?|\d+%)(?![\w])", t)
    return {x for x in found}


def sentences(t):
    out = []
    for i, line in enumerate(t.splitlines(), 1):
        if not line.strip() or line.startswith(("#", "|", "!", "---")):
            continue
        for s in re.split(r"(?<=[.?])\s+(?=[A-Z*§(])", line):
            if len(s.split()) >= 5:
                out.append((i, s.strip()))
    return out


def words(s):
    s = re.sub(r"\^\[\d+\]\(#ref\d+\)|§\s?[\d.]+|\bSI S[\d.]+", " ", s.lower())
    return {w.rstrip("s") for w in re.findall(r"[a-z][a-z²-]+|\d+(?:\.\d+)?", s) if w not in STOP}


def main():
    thr = float(sys.argv[sys.argv.index("--threshold") + 1]) if "--threshold" in sys.argv else 0.5
    old_draft = "".join(body(OLD / f"{f}_draft.md") for f in FILES)
    new_draft = "".join(body(NEW / f"{f}_draft.md") for f in FILES)
    ph = lambda t: set(re.findall(r"\{\{\s*([A-Za-z0-9_]+)", t))
    lost_ph = sorted(ph(old_draft) - ph(new_draft))
    old = {f: body(OLD / f"{f}.md") for f in FILES}
    new_all = "\n".join(body(NEW / f"{f}.md") for f in FILES)
    new_nums = numbers(new_all)
    lost_nums = {}
    for f, t in old.items():
        for i, line in enumerate(t.splitlines(), 1):
            for x in numbers(line) - new_nums:
                lost_nums.setdefault(x, []).append(f"{f}:{i}")
    # compare each old sentence with the best new sentence and with a pair of neighbours
    ns = [words(s) for _, s in sentences(new_all)]
    pool = ns + [a | b for a, b in zip(ns, ns[1:])]
    weak, total = [], 0
    for f, t in old.items():
        for i, s in sentences(t):
            w = words(s)
            if len(w) < 4:
                continue
            total += 1
            best = max(len(w & n) / len(w) for n in pool)
            if best < thr:
                weak.append({"file": f, "line": i, "overlap": round(best, 2), "sentence": s})
    res = {"placeholders_old": len(ph(old_draft)), "placeholders_missing": lost_ph,
           "numbers_missing": {k: v[:4] for k, v in sorted(lost_nums.items())},
           "sentences_old": total, "threshold": thr, "weak": weak}
    print(f"placeholders in v2: {res['placeholders_old']}, not used now: {len(lost_ph)}")
    print(f"numbers printed in v2 and nowhere now: {len(lost_nums)}")
    print(f"v2 sentences compared: {total}, weak matches below {thr}: {len(weak)}")
    if "--out" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()
        if (ROOT / "reports") in out.parents:
            raise SystemExit("refusing to write into reports/: the number lock would read it as a result")
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
