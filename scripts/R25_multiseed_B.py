#!/usr/bin/env python
"""R25: multi-seed condition-B sensitivity.

The primary condition-B holdout is one seeded 20% publication split (seed 42).
R23 shows that for a few targets a single withheld document carries most of the
condition-B test cell, so one draw can put a whole profiling set on the test
side. This repeats condition B at three seeds for the primary LightGBM model,
holding the matched training size, the model and the AD definition fixed.

It also reports the seed-42 cell sizes and a sensitivity that drops targets
whose largest withheld document is more than half of the B test set.

Writes reports/R25_multiseed_B.json. Touches nothing else.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix, similarity_to_reference  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import (CUT, FRAC, SEED, build, fit_predict)  # noqa: E402

SEEDS = (42, 43, 44)
ERR = 1.0
N_BOOT = 2000


def unseen_for_seed(pre: pd.DataFrame, seed: int):
    """Condition B at an arbitrary seed; otherwise identical to unseen_cell."""
    docs = pre["doc_id"].unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(docs)
    target = FRAC * len(pre)
    test_docs, n = [], 0
    for d in docs:
        test_docs.append(d)
        n += int((pre["doc_id"] == d).sum())
        if n >= target:
            break
    train = pre[~pre["doc_id"].isin(test_docs)].copy()
    test = pre[pre["doc_id"].isin(test_docs)].copy()
    shared = set(train["scaffold"].dropna()) & set(test["scaffold"].dropna())
    test = test[~test["scaffold"].isin(shared)].copy()
    return train, test


def score(train: pd.DataFrame, test: pd.DataFrame):
    if len(test) < 30 or test["doc_id"].nunique() < 3:
        return None
    pred = fit_predict(train, test)
    y = (np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy()) > ERR)
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    ref_mat, ref_sums = fingerprint_matrix(train["smiles"].tolist())
    sim = similarity_to_reference(pred["smiles"].tolist(), ref_mat, ref_sums)
    return {"auc": float(roc_auc_score(y, 1.0 - sim)),
            "n": int(len(pred)), "n_docs": int(pred["doc_id"].nunique())}


def boot(vals, n=N_BOOT, seed=SEED):
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(a) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    draws = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return float(a.mean()), [float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]


def main() -> int:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    pub = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
    per = {}
    for t in sorted(pm):
        try:
            pre, _ = build(t, CUT)
            n_train = int(pm[t]["n_train"])
            rec = {"n_train": n_train,
                   "A": float(pub[t]["seen_same"]["auc"]),
                   "B_published": float(pub[t]["unseen_same"]["auc"]),
                   "seeds": {}}
            for seed in SEEDS:
                tr, te = unseen_for_seed(pre, seed)
                tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED)
                res = score(tr, te)
                if res is None:
                    rec["seeds"][str(seed)] = None
                    continue
                sizes = te.groupby("doc_id").size()
                rec["seeds"][str(seed)] = {
                    "auc": res["auc"], "n": res["n"], "n_docs": res["n_docs"],
                    "largest_doc_share": float(sizes.max() / len(te)),
                    "n_large_docs": int((sizes / len(te) > 0.5).sum()),
                }
            per[t] = rec
            b42 = rec["seeds"].get("42")
            print(f"  {t:10} B42 {b42['auc']:.4f} (pub {rec['B_published']:.4f}) "
                  f"B43 {rec['seeds'].get('43', {}).get('auc', float('nan')):.4f} "
                  f"B44 {rec['seeds'].get('44', {}).get('auc', float('nan')):.4f} "
                  f"topdoc {b42['largest_doc_share']:.2f}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per), "seeds": list(SEEDS),
           "definition": ("condition B repeated at three publication seeds; "
                          "primary LightGBM, matched training size, fixed AD"),
           "equal_target": {}, "exclude_large_doc": {}, "per_target": per}
    for seed in SEEDS:
        vals = [(t, per[t]["seeds"].get(str(seed))) for t in per]
        ok = [(t, v) for t, v in vals if v is not None]
        b_mean, b_ci = boot([v["auc"] for _, v in ok])
        d_mean, d_ci = boot([per[t]["A"] - v["auc"] for t, v in ok])
        out["equal_target"][str(seed)] = {
            "n_targets": len(ok), "B": b_mean, "B_ci": b_ci,
            "A_minus_B": d_mean, "A_minus_B_ci": d_ci,
        }
    # targets with a >50% single-document B cell at the primary seed
    large = [t for t in per if per[t]["seeds"].get("42")
             and per[t]["seeds"]["42"]["largest_doc_share"] > 0.5]
    out["exclude_large_doc"]["targets"] = sorted(large)
    for seed in SEEDS:
        vals = []
        for t in per:
            v = per[t]["seeds"].get(str(seed))
            if v is None or t in large:
                continue
            vals.append(per[t]["A"] - v["auc"])
        m, ci = boot(vals)
        out["exclude_large_doc"][str(seed)] = {
            "n_targets": len(vals), "A_minus_B": m, "A_minus_B_ci": ci}
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R25_multiseed_B.json").write_text(json.dumps(out, indent=2))

    print("\nequal-target condition B:")
    for s, v in out["equal_target"].items():
        print(f"  seed {s}: B {v['B']:.4f} {v['B_ci']} | A-B "
              f"{v['A_minus_B']:+.4f} {v['A_minus_B_ci']} | n={v['n_targets']}")
    print(f"  large-document targets excluded: {large}")
    for s, v in out["exclude_large_doc"].items():
        if s in SEEDS:
            print(f"  seed {s} without them: A-B {v['A_minus_B']:+.4f} "
                  f"{v['A_minus_B_ci']} | n={v['n_targets']}")
    print(f"wrote reports/R25_multiseed_B.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
