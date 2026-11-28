#!/usr/bin/env python
"""R48: three facts behind corrections made after review. Fits no model.

1. AURKA and CDK9, condition B: the AD AUC inside the largest publication of each
   target's test set.
2. The within-publication shuffle (E7): the pairs below 0.45 whose adjusted
   two-sided p is below 0.05, and on which side of their shuffled range they lie.
   E7 adjusts with Benjamini-Hochberg over all its pairs.
3. The size-weighted B to C drop. Table 1 weights each condition by its own test
   sizes, so a target can weigh differently in B and in C. Here each target gets
   the same weight in both.

Controls, which must pass before anything is written: the within-publication
rows reproduce each target's saved AD AUC; the number of pairs below 0.45 equals
E7's; the size-weighted B and C values equal the saved pooled report.

Reads data/processed and reports/ only. Writes reports/R48_review_checks.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

TWO = ("AURKA", "CDK9")
LINE = 0.45
ALPHA = 0.05
N_BOOT = 2000
SEED = 42


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def cell(t: str, c: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv")


def auc(d: pd.DataFrame) -> float:
    return float(roc_auc_score(d["err"] > 1.0, 1.0 - d["sim"]))


def main() -> None:
    pool = load("panel_ad_pool_lgbm.json")
    targets = sorted(pool["targets"])

    within = {}
    for t in TWO:
        d = cell(t, "unseen_same")
        require(abs(auc(d) - pool["targets"][t]["unseen_same"]["auc"]) < 1e-9, f"saved AD AUC of {t}")
        counts = d["doc_id"].value_counts()
        inside = d[d["doc_id"] == counts.index[0]]
        within[t] = {"auc": auc(inside), "n": int(len(inside)),
                     "n_large_errors": int((inside["err"] > 1.0).sum()),
                     "share_of_test_set": float(len(inside) / len(d)), "n_publications": int(len(counts))}

    e7 = load("E7_permutation_null.json")
    below = {k: v for k, v in e7["results"].items() if v["obs_auc"] < LINE}
    require(len(below) == e7["n_below_045"], "number of pairs below the line")
    marked = {}
    for k, v in sorted(below.items()):
        if v["p_fdr"] >= ALPHA:
            continue
        lo, hi = v["null_ci"]
        side = "below" if v["obs_auc"] < lo else "above" if v["obs_auc"] > hi else "inside"
        marked[k] = {"auc": v["obs_auc"], "range": [lo, hi], "shuffle_mean": v["null_mean"], "side": side,
                     "share_of_shuffles_at_or_below": v["p_below"]}

    values = {c: np.array([pool["targets"][t][c]["auc"] for t in targets]) for c in ("unseen_same", "unseen_future")}
    sizes = {c: np.array([len(cell(t, c)) for t in targets], dtype=float) for c in values}
    own = {c: float(np.average(values[c], weights=sizes[c])) for c in values}
    for c in values:
        require(abs(own[c] - pool["pooled"][c]["mean_auc_nweighted"]) < 1e-9, f"size-weighted {c}")
    table = load("R13_table2_deltas.json")["cells"]["B->C|nweighted"]
    require(abs(abs(table["delta"]) - abs(own["unseen_same"] - own["unseen_future"])) < 1e-9,
            "the printed size-weighted B to C drop")
    d = values["unseen_same"] - values["unseen_future"]
    shared = {}
    for name, w in (("mean_of_B_and_C_sizes", (sizes["unseen_same"] + sizes["unseen_future"]) / 2),
                    ("B_sizes", sizes["unseen_same"]), ("C_sizes", sizes["unseen_future"])):
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        draws = (d[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
        shared[name] = {"drop": float(np.average(d, weights=w)),
                        "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}

    out = {"within_largest_publication_B": within,
           "shuffle_within_publications": {"line": LINE, "alpha": ALPHA, "n_pairs": len(e7["results"]),
                                           "n_below_line": len(below), "marked": marked},
           "B_to_C_size_weighted": {"own_sizes_each_condition": own["unseen_same"] - own["unseen_future"],
                                    "same_weight_in_both": shared, "n_boot": N_BOOT, "seed": SEED}}
    (REPORTS / "R48_review_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print("controls passed")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
