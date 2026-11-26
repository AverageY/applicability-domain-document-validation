#!/usr/bin/env python
"""R27: Condition B with side-specific labels.

The published Condition B aggregates each compound's pre-2020 label over ALL
pre-cut measurements, then withholds publications by modal document. That
leaves 1.3% of training compounds carrying a withheld-publication measurement
and 3.3% of withheld test compounds carrying a training-publication measurement
(§4.4). This recomputes B with labels that never cross the split:

  - training compounds: median over training-side measurements only
  - test compounds: median over withheld-side measurements only
  - compounds measured on both sides are dropped from both

The test-document selection, scaffold pruning, matched training size, seed and
model are the published ones. A is unchanged; the comparison is A minus B.

Writes reports/R27_clean_B_labels.json. Touches nothing else.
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
from btkml.curate import aggregate_compounds  # noqa: E402
from document_split_matched import (CUT, FRAC, SEED, build, fit_predict)  # noqa: E402
import assay_control as ac  # noqa: E402

RUNG = "eq_valid_conf9_biochem_wt"
ERR = 1.0
N_BOOT = 2000


def test_docs_for_seed(pre: pd.DataFrame, seed: int = SEED) -> set:
    docs = pre["doc_id"].unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(docs)
    target = FRAC * len(pre)
    chosen, n = [], 0
    for d in docs:
        chosen.append(d)
        n += int((pre["doc_id"] == d).sum())
        if n >= target:
            break
    return set(chosen)


def mode_doc(meas: pd.DataFrame) -> pd.Series:
    return (meas.groupby("inchikey")["doc_id"]
            .agg(lambda s: s.value_counts().index[0]).rename("doc_id"))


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
            test_docs = test_docs_for_seed(pre)
            chem = ac.standardize_measurements(ac.load_chembl(t))
            a = chem[ac.rung_mask(chem, RUNG)].copy()
            a = a[a["year"] <= CUT].copy()
            trm = a[~a["doc_id"].isin(test_docs)].copy()
            tem = a[a["doc_id"].isin(test_docs)].copy()
            both = set(trm["inchikey"].dropna()) & set(tem["inchikey"].dropna())
            trm = trm[~trm["inchikey"].isin(both)].copy()
            tem = tem[~tem["inchikey"].isin(both)].copy()
            if len(trm) < 300 or len(tem) < 30:
                print(f"  skip {t}: too small after clean split", flush=True)
                continue
            tr = aggregate_compounds(trm).merge(mode_doc(trm), on="inchikey", how="left")
            te = aggregate_compounds(tem).merge(mode_doc(tem), on="inchikey", how="left")
            shared = set(tr["scaffold"].dropna()) & set(te["scaffold"].dropna())
            te = te[~te["scaffold"].isin(shared)].copy()
            trs = tr.sample(n=min(n_train, len(tr)), random_state=SEED)
            res = score(trs, te)
            if res is None:
                print(f"  skip {t}: B not scorable after clean labels", flush=True)
                continue
            a_auc = float(pub[t]["seen_same"]["auc"])
            b_pub = float(pub[t]["unseen_same"]["auc"])
            sizes = te.groupby("doc_id").size()
            rec = {"n_train": int(len(trs)), "n_train_available": int(len(tr)),
                   "n_test": res["n"], "n_docs": res["n_docs"],
                   "n_both_dropped": int(len(both)),
                   "largest_doc_share": float(sizes.max() / len(te)),
                   "A": a_auc, "B_published": b_pub, "B_clean": res["auc"],
                   "A_minus_B_published": a_auc - b_pub,
                   "A_minus_B_clean": a_auc - res["auc"]}
            per[t] = rec
            print(f"  {t:10} clean B {res['auc']:.4f} (pub {b_pub:.4f}) "
                  f"drop {a_auc-res['auc']:.4f} (pub {a_auc-b_pub:.4f}) "
                  f"both {len(both)}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per),
           "rung": RUNG, "definition": ("condition B with training-side and "
                                        "withheld-side medians computed separately; "
                                        "compounds measured on both sides dropped"),
           "equal_target": {}, "per_target": per}
    for key in ("B_published", "B_clean", "A_minus_B_published", "A_minus_B_clean"):
        m, ci = boot([v[key] for v in per.values()])
        out["equal_target"][key] = {"mean": m, "ci": ci,
                                    "n_targets": sum(1 for v in per.values()
                                                     if v.get(key) is not None)}
    out["n_both_dropped"] = int(sum(v["n_both_dropped"] for v in per.values()))
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R27_clean_B_labels.json").write_text(json.dumps(out, indent=2))

    print("\nequal-target:")
    for k, v in out["equal_target"].items():
        print(f"  {k:22} {v['mean']:.4f} {v['ci']} | n={v['n_targets']}")
    print(f"  compounds dropped from both sides: {out['n_both_dropped']}")
    print(f"wrote reports/R27_clean_B_labels.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
