#!/usr/bin/env python
"""E8 combined report: assembles the manuscript's Table 7 (metric and method
breadth) from the frozen full-panel artifacts.

This script reads the full-panel artifacts. It must not read `E8b_model_scores.json`:
that is the six-target prototype whose conformal score used an IN-SAMPLE
difficulty model, and it reports the conformal score "at chance in every cell",
contradicting the manuscript's Table 7. That artifact is superseded; see
`reports/E8b_model_scores.md` and `reports/E8b_model_scores_full.md` for the
superseded-banner note.

Inputs (all frozen, all 39 targets):
  reports/ad_metric_breadth.json   — the six similarity metrics
  reports/E8b_model_scores_full.json — RF tree variance, bagged-LightGBM variance
  reports/E8b_conformal_oof.json   — split-conformal width, OOF difficulty model
  reports/R8_table7_uq_ci.json     — target bootstrap CIs for the three above

Output: reports/E8_metric_method_breadth.md  (== manuscript Table 7)

Note on the reliability-score rows: all three model-based scores are evaluated
against the PRIMARY LightGBM model's errors (the frozen panel_lgbm_* labels),
not against their own model's errors. That keeps the rows comparable with the
similarity AD, which is also scored against LightGBM's errors; it does not
measure a score's ability to rank its own model's mistakes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import REPORTS  # noqa: E402

SIM_ROWS = [
    ("Max-Tanimoto ECFP4 (primary)", "max_tanimoto_ecfp4"),
    ("kNN-5 mean ECFP4", "knn5_mean_ecfp4"),
    ("kNN-10 mean ECFP4", "knn10_mean_ecfp4"),
    ("Max-Tanimoto ECFP6", "max_tanimoto_ecfp6"),
    ("Max-Tanimoto MACCS", "max_tanimoto_maccs"),
    ("Neighbour count > 0.4", "n_neighbors_gt04"),
]
UQ_ROWS = [
    ("Random-forest tree variance", "rf_tree_variance"),
    ("Bagged-LightGBM variance", "lgb_bag_variance"),
    ("Split-conformal width (OOF)", "conformal_width_oof"),
]


def main() -> None:
    sim = json.loads((REPORTS / "ad_metric_breadth.json").read_text())
    uq = json.loads((REPORTS / "R8_table7_uq_ci.json").read_text())
    full = json.loads((REPORTS / "E8b_model_scores_full.json").read_text())
    oof = json.loads((REPORTS / "E8b_conformal_oof.json").read_text())

    n_sim = sim["n_targets"]
    n_uq = uq["n_targets"]
    if n_sim != 39 or n_uq != 39:
        raise SystemExit(f"expected 39 targets in both inputs, got {n_sim} and {n_uq}")
    if len(full["targets"]) != 39 or len(oof["targets"]) != 39:
        raise SystemExit("E8b inputs are not the full 39-target panel")

    L = [
        "# E8: Metric and method breadth (manuscript Table 7)",
        "",
        f"Six similarity-based AD metrics and three model-based reliability scores, "
        f"all on the full {n_sim}-target panel, equal-target-mean AUC for detecting "
        f">1-log errors. Similarity rows are point estimates (the primary metric's "
        f"intervals are in Table 2). The three model-based rows carry 95% percentile "
        f"bootstrap intervals over targets ({uq['n_boot']:,} draws).",
        "",
        "The conformal row uses the corrected construction: its difficulty model is "
        "trained on five-fold OUT-OF-FOLD residuals "
        f"(`{oof['construction']}`). The in-sample-residual version in "
        "`E8b_model_scores_full.json` is superseded and must not be quoted.",
        "",
        "All three model-based scores are evaluated against the primary LightGBM "
        "model's errors, as is the similarity AD, so the rows are directly "
        "comparable; a score's ability to rank its own model's errors is not "
        "measured here.",
        "",
        "| score | A | B | C | drop A→B |",
        "|---|---|---|---|---|",
    ]
    for label, key in SIM_ROWS:
        m = sim["metrics"][key]
        L.append(f"| {label} | {m['A']:.3f} | {m['B']:.3f} | {m['C']:.3f} | "
                 f"{-m['dAB']:+.3f} |")
    for label, key in UQ_ROWS:
        s = uq["scores"][key]
        cells = " | ".join(
            f"{s[c]['mean']:.3f} [{s[c]['ci'][0]:.3f}, {s[c]['ci'][1]:.3f}]"
            for c in ("A", "B", "C"))
        d = s["drop_AB"]
        L.append(f"| {label} | {cells} | {d['mean']:+.3f} |")

    drops_sim = [-sim["metrics"][k]["dAB"] for _, k in SIM_ROWS]
    drops_uq = [uq["scores"][k]["drop_AB"]["mean"] for _, k in UQ_ROWS]
    all_pos = all(d > 0 for d in drops_sim + drops_uq)
    uq_ci_excl = all(uq["scores"][k]["drop_AB"]["ci"][0] > 0 for _, k in UQ_ROWS)

    L += [
        "",
        f"All six similarity metrics degrade from A to B and from A to C; the A→B "
        f"drop ranges from {min(drops_sim):+.3f} to {max(drops_sim):+.3f}. The three "
        f"model-based scores degrade too, by {min(drops_uq):+.3f} to "
        f"{max(drops_uq):+.3f}, with every interval excluding zero"
        f"{'' if uq_ci_excl else ' (CHECK: an interval includes zero)'}.",
        "",
        f"**Verdict: {'PASS' if all_pos and uq_ci_excl else 'CHECK'} — the A→B drop is "
        "not specific to one AD definition or to similarity-based scoring. On future "
        "publications the three model-based scores retain a modest margin "
        f"({min(uq['scores'][k]['C']['mean'] for _, k in UQ_ROWS):.3f}–"
        f"{max(uq['scores'][k]['C']['mean'] for _, k in UQ_ROWS):.3f}) where the "
        f"similarity AD reaches chance "
        f"({sim['metrics']['max_tanimoto_ecfp4']['C']:.3f}).**",
    ]

    out = REPORTS / "E8_metric_method_breadth.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
