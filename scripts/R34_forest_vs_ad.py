#!/usr/bin/env python
"""R34: random-forest disagreement minus the similarity AD, paired by target.

The saved results give each score's mean and interval, but no interval for the
difference between the two scores. This takes the per-target AUCs that
E8b_model_scores_full.py saved (both scores against the same errors) and
bootstraps their difference over targets: 10,000 draws, seed 42, the count the
score intervals use. Fits no model. Added after the means were written up.

Controls, each of which stops the run if it fails: the mean of each score must
reproduce E8b's pooled value, and the AD's per-target AUC must reproduce the
panel's.

Writes reports/R34_forest_vs_ad.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import REPORTS  # noqa: E402

CELLS = {"A": "seen_same", "B": "unseen_same", "C": "unseen_future"}
N_BOOT = 10_000
SEED = 42


def main() -> None:
    saved = json.loads((REPORTS / "E8b_model_scores_full.json").read_text())
    panel = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
    out = {"definition": "AUC of random-forest tree variance minus AUC of max-Tanimoto ECFP4, "
                         "per target, same errors", "n_boot": N_BOOT, "seed": SEED, "cells": {}}
    for cell, key in CELLS.items():
        names = sorted(t for t, v in saved["per_target"].items()
                       if v.get(cell) and v[cell].get("rf_variance") is not None
                       and v[cell].get("ad_max_tanimoto") is not None)
        forest = np.array([saved["per_target"][t][cell]["rf_variance"] for t in names])
        ad = np.array([saved["per_target"][t][cell]["ad_max_tanimoto"] for t in names])
        for label, got, want in (("forest", forest, saved["pooled"][cell]["rf_variance"]),
                                 ("AD", ad, saved["pooled"][cell]["ad_max_tanimoto"])):
            if abs(got.mean() - want) > 1e-9:
                raise SystemExit(f"control failed: {label} mean in {cell}")
        for t, v in zip(names, ad):
            if abs(v - panel[t][key]["auc"]) > 1e-9:
                raise SystemExit(f"control failed: AD AUC of {t} in {cell}")
        diff = forest - ad
        rng = np.random.default_rng(SEED)
        draws = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
        out["cells"][cell] = {"n_targets": len(names), "mean": float(diff.mean()),
                              "ci": [float(np.percentile(draws, 2.5)),
                                     float(np.percentile(draws, 97.5))],
                              "n_forest_higher": int((diff > 0).sum())}
    (REPORTS / "R34_forest_vs_ad.json").write_text(json.dumps(out, indent=2))
    for c, v in out["cells"].items():
        print(f"{c}: {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] "
              f"n={v['n_targets']} forest higher on {v['n_forest_higher']}")


if __name__ == "__main__":
    main()
