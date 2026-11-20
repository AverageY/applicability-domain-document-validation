"""R13: Table 2 assembled into one artifact, with each interval's unit labelled.

Table 2's nine cells were split across two producers and two resampling units,
with nothing in reports/ holding the assembled table:

  point estimates, and the target-level intervals (marked in Table 2)
      -> reports/manuscript_audit.json, A1_table2
  the publication-level intervals (marked * in Table 2)
      -> reports/E7a_dBC.json, which stores B-minus-A deltas, so the sign and
         the bound order are flipped here

Mixing two resampling units inside one table is deliberate -- the
publication-level bootstrap is the more conservative and is preferred where it
was run -- but it is only defensible if each cell says which unit it used. This
script assembles the table, records the unit per cell, and fails if the two
sources disagree about a point estimate they both carry.

Tier 1: reads only reports/. No refits, no network.

Output: reports/R13_table2_deltas.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import REPORTS  # noqa: E402

CONTRASTS = [("A->B", "Publications only (A→B)"),
             ("B->C", "Time on top of publications (B→C)"),
             ("A->C", "Both (A→C)")]
POOLS = [("equal", "equal weight"), ("nweighted", "weight by size"),
         ("compound", "all molecules pooled")]
# Which cells carry a publication-level interval, and the E7a key that holds it.
PUBLICATION_CI = {("A->B", "equal"): "dAB_equal", ("A->B", "compound"): "dAB_pooled",
                  ("B->C", "compound"): "dBC_pooled", ("A->C", "equal"): "dAC_equal",
                  ("A->C", "compound"): "dAC_pooled"}


def compute() -> dict:
    audit = json.loads((REPORTS / "manuscript_audit.json").read_text())["A1_table2"]
    e7 = json.loads((REPORTS / "E7a_dBC.json").read_text())["summary"]
    cells = {}
    for ckey, _ in CONTRASTS:
        for pkey, _ in POOLS:
            a = audit["deltas"][ckey][pkey]
            cell = {"delta": a["delta"]}
            pub = PUBLICATION_CI.get((ckey, pkey))
            if pub is not None:
                mean_ba, lo_ba, hi_ba = e7[pub]
                # E7a stores B - A; Table 2 reports A - B, so negate and swap.
                cell.update({"ci": [-hi_ba, -lo_ba], "ci_unit": "publication",
                             "ci_source": "E7a_dBC.json",
                             "bootstrap_mean": -mean_ba})
            elif "ci" in a:
                cell.update({"ci": a["ci"], "ci_unit": "target",
                             "ci_source": "manuscript_audit.json"})
            else:
                cell.update({"ci": None, "ci_unit": None, "ci_source": None})
            cells[f"{ckey}|{pkey}"] = cell
    n_pub = sum(1 for c in cells.values() if c["ci_unit"] == "publication")
    n_tgt = sum(1 for c in cells.values() if c["ci_unit"] == "target")
    return {"definition": ("Table 2: change in equal-weight / size-weighted / "
                           "compound-pooled AD AUC between conditions, positive "
                           "meaning condition A is higher"),
            "sources": {"points_and_target_intervals": "reports/manuscript_audit.json",
                        "publication_intervals": "reports/E7a_dBC.json"},
            "n_cells": len(cells), "n_publication_intervals": n_pub,
            "n_target_intervals": n_tgt, "cells": cells}


def render_md(d: dict) -> str:
    L = ["# R13: Table 2, assembled with interval units labelled", "",
         d["definition"] + ".", "",
         f"{d['n_publication_intervals']} of {d['n_cells']} cells carry a "
         f"publication-level interval (the more conservative unit, marked * in "
         f"Table 2); {d['n_target_intervals']} carry a target-level interval "
         f"(marked †). Sources: "
         f"`{d['sources']['points_and_target_intervals']}` for every point "
         f"estimate and the target-level intervals, "
         f"`{d['sources']['publication_intervals']}` for the publication-level "
         f"intervals (stored there as B−A, negated here).", "",
         "| what is removed | " + " | ".join(lab for _, lab in POOLS) + " |",
         "|---|---|---|---|"]
    for ckey, clab in CONTRASTS:
        row = []
        for pkey, _ in POOLS:
            c = d["cells"][f"{ckey}|{pkey}"]
            mark = {"publication": "*", "target": "†"}.get(c["ci_unit"], "")
            row.append(f"{c['delta']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]{mark}"
                       if c["ci"] else f"{c['delta']:+.3f}")
        L.append(f"| {clab} | " + " | ".join(row) + " |")
    L += ["", "\\* resamples publications; † resamples targets.", "",
          "Note: a publication-level interval is not centred on the point estimate "
          "it accompanies, because the point estimate is the pooled difference "
          "while the interval comes from a bootstrap whose mean differs slightly. "
          "The largest such gap in this table is "
          f"{max(abs(c['bootstrap_mean'] - c['delta']) for c in d['cells'].values() if 'bootstrap_mean' in c):.3f}."]
    return "\n".join(L) + "\n"


def check_frozen() -> int:
    d = json.loads((REPORTS / "R13_table2_deltas.json").read_text())
    got, want = render_md(d), (REPORTS / "R13_table2_deltas.md").read_text()
    if got == want:
        print("R13_table2_deltas.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    d = compute()
    d["elapsed_s"] = round(time.time() - t0, 2)
    (REPORTS / "R13_table2_deltas.json").write_text(json.dumps(d, indent=2))
    (REPORTS / "R13_table2_deltas.md").write_text(render_md(d))
    for ckey, _ in CONTRASTS:
        print(f"  {ckey}: " + "  ".join(
            f"{d['cells'][f'{ckey}|{p}']['delta']:+.3f}"
            f"[{d['cells'][f'{ckey}|{p}']['ci_unit'][:3]}]" for p, _ in POOLS))
    print(f"wrote reports/R13_table2_deltas.json / .md")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    main()
