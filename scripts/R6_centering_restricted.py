#!/usr/bin/env python
"""R6: does the condition-A label-centering result survive when restricted to
test publications that actually have a well-defined training-side mean?

Reviewer objection: E6d centres labels by each publication's training-side
mean but leaves publications with zero training compounds uncentred
(fillna(0)), so covered publications are cleaned while uncovered ones keep
their full offset. That could mechanically widen the inside/outside error gap
and inflate the centred AD AUC. This script recomputes the comparison on the
subset of test compounds whose publication has at least MIN_TRAIN training
compounds, where the centring is well defined and prediction and label scales
agree.

Same construction and seeds as E6d_necessity.py. Inputs: frozen condition-A
AD tables (data/processed/panel_ad_lgbm_*_seen_same.csv).
Output: reports/R6_centering_restricted.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, build, fit_predict, seen_cell  # noqa: E402

MIN_TRAIN = 5


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def max_sim(te_smiles, tr_df):
    ref_mat, ref_sums = fingerprint_matrix(tr_df["smiles"].tolist())
    q_mat, q_sums = fingerprint_matrix(te_smiles)
    return sim_matrix(q_mat, q_sums, ref_mat, ref_sums).max(axis=1)


def main() -> None:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    frozen = json.loads((REPORTS / "E6d_necessity.json").read_text())["pooled"]

    per = {}
    for name in names:
        try:
            pre, _ = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        tr, te = seen_cell(pre)
        if len(te) < 50:
            continue
        adf_p = PROCESSED / f"panel_ad_lgbm_{name}_seen_same.csv"
        if not adf_p.exists():
            continue
        adf = pd.read_csv(adf_p)
        if len(adf) != len(te):
            continue
        y_raw = (adf["err"] > 1.0).to_numpy()
        s_raw = 1.0 - adf["sim"].to_numpy()
        if y_raw.sum() < 5 or (~y_raw).sum() < 5:
            continue

        doc_mean = tr.groupby("doc_id")["pchembl"].mean()
        doc_n = tr.groupby("doc_id").size()
        tr_c = tr.copy()
        tr_c["pchembl"] = tr_c["pchembl"] - tr_c["doc_id"].map(doc_mean).fillna(0.0)
        te_c = te.copy()
        te_c["pchembl"] = te_c["pchembl"] - te_c["doc_id"].map(doc_mean).fillna(0.0)

        pred = fit_predict(tr_c, te_c)
        err_c = np.abs(pred["pred"].to_numpy() - te_c["pchembl"].to_numpy())
        y_c = err_c > 1.0
        if y_c.sum() < 5 or (~y_c).sum() < 5:
            continue
        sim_c = max_sim(te["smiles"].tolist(), tr_c)

        # unrestricted (reproduces E6d) and restricted (>= MIN_TRAIN)
        auc_raw_all = float(roc_auc_score(y_raw, s_raw))
        auc_c_all = float(roc_auc_score(y_c, 1.0 - sim_c))

        n_tr = te["doc_id"].map(doc_n).fillna(0).to_numpy()
        m = n_tr >= MIN_TRAIN
        rec = {"n_test": int(len(te)), "n_restricted": int(m.sum()),
               "auc_raw_all": auc_raw_all, "auc_centered_all": auc_c_all}
        if m.sum() >= 30 and y_raw[m].sum() >= 5 and (~y_raw[m]).sum() >= 5:
            rec["auc_raw_restricted"] = float(roc_auc_score(y_raw[m], s_raw[m]))
            if y_c[m].sum() >= 5 and (~y_c[m]).sum() >= 5:
                rec["auc_centered_restricted"] = float(roc_auc_score(y_c[m], 1.0 - sim_c[m]))
            rec["n_err_restricted"] = int(y_raw[m].sum())
        per[name] = rec
        print(f"  {name:9} n={len(te):4d} restr={int(m.sum()):4d} "
              f"raw {auc_raw_all:.3f}->restr {rec.get('auc_raw_restricted', float('nan')):.3f} | "
              f"cent {auc_c_all:.3f}->restr {rec.get('auc_centered_restricted', float('nan')):.3f}",
              flush=True)

    def mean_of(key):
        v = [r[key] for r in per.values() if key in r]
        return float(np.mean(v)) if v else None

    pooled = {
        "n_targets": len(per),
        "min_train_compounds": MIN_TRAIN,
        "auc_raw_all": mean_of("auc_raw_all"),
        "auc_centered_all": mean_of("auc_centered_all"),
        "auc_raw_restricted": mean_of("auc_raw_restricted"),
        "auc_centered_restricted": mean_of("auc_centered_restricted"),
        "restricted_frac_of_test": float(np.sum([r["n_restricted"] for r in per.values()])
                                        / np.sum([r["n_test"] for r in per.values()])),
        "n_targets_restricted_viable": sum(1 for r in per.values() if "auc_centered_restricted" in r),
    }
    pooled["change_all"] = pooled["auc_centered_all"] - pooled["auc_raw_all"]
    pooled["change_restricted"] = (pooled["auc_centered_restricted"] - pooled["auc_raw_restricted"]
                                   if pooled["auc_centered_restricted"] is not None else None)
    out = {"pooled": pooled, "per_target": per,
           "self_check_E6d": {"frozen_auc_raw": frozen["auc_raw"],
                              "frozen_auc_centered": frozen["auc_centered"],
                              "reproduced_auc_raw": pooled["auc_raw_all"],
                              "reproduced_auc_centered": pooled["auc_centered_all"]},
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R6_centering_restricted.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(pooled, indent=1))
    print("wrote reports/R6_centering_restricted.json")


if __name__ == "__main__":
    main()
