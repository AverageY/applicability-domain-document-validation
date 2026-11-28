#!/usr/bin/env python
"""R36: calculations behind sentences that state no number. Fits no model.

Each of these supports a worded claim in the SI, so that the claim can be
checked against a saved result.

  1. AURKA and CDK9, condition B: the share of error against non-error pairs,
     which the AD AUC compares, that lie inside the largest publication.
  2. Similarity matching (E1, method b): how many molecules each condition
     keeps with the cap per group, and without it.
  3. Condition B, molecules below 0.5 similarity, all targets pooled: the AD
     AUC inside this one group.
  4. Condition B, every target with an AD AUC below 0.5: the shares of item 1.

Reads data/processed and reports/ only.
Writes reports/R36_text_claim_checks.json.
"""
from __future__ import annotations
import inspect, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
import E1_matched_composition as E1  # noqa: E402

LIMIT = 1.0
LOW_GROUP = 0.5
TWO_TARGETS = ("AURKA", "CDK9")


def pair_share(target: str) -> dict:
    d = pd.read_csv(PROCESSED / f"panel_ad_lgbm_{target}_unseen_same.csv")
    y = (d["err"] > LIMIT).to_numpy()
    doc = d["doc_id"].astype(str).to_numpy()
    top = pd.Series(doc).value_counts().index[0]
    inside = doc == top
    return {"largest_publication_share": float(inside.mean()),
            "pairs_inside_largest": float((y & inside).sum() * (~y & inside).sum()
                                          / (y.sum() * (~y).sum()))}


def matching_counts(data: dict) -> dict:
    defaults = inspect.signature(E1.subsample_equalize_sim).parameters
    n_bins, cap = defaults["n_bins"].default, defaults["min_per_bin"].default
    with_cap = without_cap = 0
    for cells in data.values():
        sims = np.concatenate([cells[c]["sim"].to_numpy() for c in E1.CELLS])
        bins = np.linspace(np.quantile(sims, 0.02), np.quantile(sims, 0.98), n_bins + 1)
        counts = np.array([np.histogram(cells[c]["sim"].to_numpy(), bins=bins)[0]
                           for c in E1.CELLS])
        with_cap += int(np.minimum(counts.min(axis=0), cap).sum())
        without_cap += int(counts.min(axis=0).sum())
    return {"n_groups": n_bins, "cap": cap, "kept_with_cap": with_cap,
            "kept_without_cap": without_cap, "kept_share": with_cap / without_cap}


def main() -> None:
    data = E1.load_all()
    y, risk = [], []
    for cells in data.values():
        b = cells["unseen_same"]
        m = b["sim"] < LOW_GROUP
        y += list(b["err"][m] > LIMIT)
        risk += list(b["score"][m])
    pool = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
    low = sorted(t for t, v in pool.items() if v["unseen_same"]["auc"] < 0.5)
    out = {"two_targets": {t: pair_share(t) for t in TWO_TARGETS},
           "b_targets_below_chance": {t: pair_share(t) for t in low},
           "matching": matching_counts(data),
           "b_below_0.5": {"n": len(y), "ad_auc_inside_group": float(roc_auc_score(y, risk))}}
    (REPORTS / "R36_text_claim_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
