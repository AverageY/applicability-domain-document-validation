#!/usr/bin/env python
"""R8: target-level bootstrap CIs for the model-based reliability scores in
Table 7, so they can sit beside the similarity metrics with uncertainty.

Inputs (frozen): reports/E8b_model_scores_full.json  (RF variance, bagged-LGBM variance)
                 reports/E8b_conformal_oof.json      (corrected OOF conformal width)
Output:          reports/R8_table7_uq_ci.json

Equal-target-mean AUC; percentile bootstrap over the 39 targets (10,000 draws,
seed 42). The document-clustered A->B drop CIs are already reported by the
producers and are not recomputed here.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CELLS = ("A", "B", "C")
N_BOOT = 10_000
RNG = np.random.default_rng(42)


def ci(values, lo=2.5, hi=97.5):
    v = np.asarray(values, dtype=float)
    draws = RNG.choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, lo)), float(np.percentile(draws, hi))]


def main() -> None:
    full = json.loads((REPORTS / "E8b_model_scores_full.json").read_text())["per_target"]
    conf = json.loads((REPORTS / "E8b_conformal_oof.json").read_text())["per_target"]
    targets = sorted(set(full) & set(conf))

    series = {
        "rf_tree_variance": {c: [full[t][c]["rf_variance"] for t in targets] for c in CELLS},
        "lgb_bag_variance": {c: [full[t][c]["lgb_bag_variance"] for t in targets] for c in CELLS},
        "conformal_width_oof": {c: [conf[t][c] for t in targets] for c in CELLS},
    }

    out = {"n_targets": len(targets), "n_boot": N_BOOT,
           "definition": "equal-target-mean AUC; percentile bootstrap over targets",
           "scores": {}}
    for name, cells in series.items():
        rec = {}
        for c in CELLS:
            rec[c] = {"mean": float(np.mean(cells[c])), "ci": ci(cells[c])}
        drops = np.array(cells["A"]) - np.array(cells["B"])
        rec["drop_AB"] = {"mean": float(drops.mean()), "ci": ci(drops)}
        out["scores"][name] = rec
        print(f"{name:22} A {rec['A']['mean']:.3f} [{rec['A']['ci'][0]:.3f},{rec['A']['ci'][1]:.3f}]  "
              f"B {rec['B']['mean']:.3f} [{rec['B']['ci'][0]:.3f},{rec['B']['ci'][1]:.3f}]  "
              f"C {rec['C']['mean']:.3f} [{rec['C']['ci'][0]:.3f},{rec['C']['ci'][1]:.3f}]  "
              f"drop {rec['drop_AB']['mean']:+.3f} [{rec['drop_AB']['ci'][0]:+.3f},{rec['drop_AB']['ci'][1]:+.3f}]")

    (REPORTS / "R8_table7_uq_ci.json").write_text(json.dumps(out, indent=2))
    print("wrote reports/R8_table7_uq_ci.json")


if __name__ == "__main__":
    main()
