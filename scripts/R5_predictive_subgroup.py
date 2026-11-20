#!/usr/bin/env python
"""R5: does the AD A->B drop survive on the targets where the model actually
generalises across publications?

Reviewer objection: in condition B the mean R^2 is negative, so |error| is
close to |y - ybar|, and the AD may merely be ranking how extreme a molecule's
potency is. The paper already reports the R^2 >= 0 split (23 targets). This
script adds the stricter splits the reviewer asked for: R^2 >= 0.10 / 0.20 /
0.25 / 0.30, Spearman rho >= 0.40 / 0.45, and the top quartile of condition-B
R^2, using only frozen per-target outputs (no refits).

Inputs:  reports/panel_matched_lgbm.json  (per-target R^2 and rho per cell)
         reports/panel_ad_pool_lgbm.json  (per-target AD AUC per cell)
Output:  reports/R5_predictive_subgroup.json
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    pa = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]

    rows = []
    for t in sorted(pm):
        if t not in pa:
            continue
        rows.append({
            "target": t,
            "r2_B": float(pm[t]["cells"]["unseen_same"]["r2"]),
            "rho_B": float(pm[t]["cells"]["unseen_same"]["rho"]),
            "auc_A": float(pa[t]["seen_same"]["auc"]),
            "auc_B": float(pa[t]["unseen_same"]["auc"]),
        })

    def summarise(label: str, sel: list[dict]) -> dict:
        if not sel:
            return {"label": label, "n": 0}
        a = float(np.mean([r["auc_A"] for r in sel]))
        b = float(np.mean([r["auc_B"] for r in sel]))
        return {"label": label, "n": len(sel), "auc_A": a, "auc_B": b,
                "drop_AB": a - b, "targets": [r["target"] for r in sel]}

    top_q = sorted(rows, key=lambda r: -r["r2_B"])[: max(1, len(rows) // 4)]
    groups = {
        "all": summarise("all targets", rows),
        "r2_ge_0": summarise("condition-B R2 >= 0", [r for r in rows if r["r2_B"] >= 0]),
        "r2_ge_0.10": summarise("condition-B R2 >= 0.10", [r for r in rows if r["r2_B"] >= 0.10]),
        "r2_ge_0.20": summarise("condition-B R2 >= 0.20", [r for r in rows if r["r2_B"] >= 0.20]),
        "r2_ge_0.25": summarise("condition-B R2 >= 0.25", [r for r in rows if r["r2_B"] >= 0.25]),
        "r2_ge_0.30": summarise("condition-B R2 >= 0.30", [r for r in rows if r["r2_B"] >= 0.30]),
        "rho_ge_0.40": summarise("condition-B Spearman >= 0.40", [r for r in rows if r["rho_B"] >= 0.40]),
        "rho_ge_0.45": summarise("condition-B Spearman >= 0.45", [r for r in rows if r["rho_B"] >= 0.45]),
        "top_quartile_r2": summarise("top quartile of condition-B R2", top_q),
    }

    out = {
        "model": "lgbm",
        "definition": ("equal-target-mean AD AUC (max Tanimoto ECFP4) in conditions A and B, "
                       "restricted to target subgroups defined by frozen condition-B model skill"),
        "n_targets": len(rows),
        "groups": groups,
    }
    (REPORTS / "R5_predictive_subgroup.json").write_text(json.dumps(out, indent=2))
    for g in groups.values():
        if g["n"]:
            print(f"  {g['label']:38} n={g['n']:2d}  A={g['auc_A']:.3f}  "
                  f"B={g['auc_B']:.3f}  drop={g['drop_AB']:+.3f}")
    print("wrote reports/R5_predictive_subgroup.json")


if __name__ == "__main__":
    main()
