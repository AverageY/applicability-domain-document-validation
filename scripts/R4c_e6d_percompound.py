#!/usr/bin/env python
"""R4c: E6d's centered-label same/other split, per-compound definitions.

E6d (document-centered labels necessity test) reported its same/other AD split
under the publication-level te_docs labeling. This rerun uses the identical
pipeline (same centering, same refits, same seeds) but computes the same/
other AUCs with the correct per-compound definition: own publication vs all
other publications, via masking of one full similarity matrix.

Output: reports/R4c_e6d_percompound.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.ad import fingerprint_matrix  # noqa: E402
from document_split_matched import (CUT, build, seen_cell, fit_predict)  # noqa: E402

TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])


def sim_block(q, qs, ref, rs):
    inter = q.astype(np.float32) @ ref.astype(np.float32).T
    return inter / np.maximum(qs[:, None] + rs[None, :] - inter, 1e-6)


def full_sim(te_s, tr_s, chunk=200):
    qm, qs = fingerprint_matrix(te_s)
    rm, rs = fingerprint_matrix(tr_s)
    out = np.zeros((len(te_s), len(tr_s)), dtype=np.float32)
    for i in range(0, len(te_s), chunk):
        out[i:i + chunk] = sim_block(qm[i:i + chunk], qs[i:i + chunk], rm, rs)
    return out


def main():
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    per = {}
    agg = {"auc_own": [], "auc_other": [], "auc_any": []}
    for name in TARGETS:
        try:
            pre, _ = build(name, CUT)
            tr, te = seen_cell(pre)
            if len(te) < 50:
                continue
            adf = pd.read_csv(PROCESSED / f"panel_ad_lgbm_{name}_seen_same.csv")
            if len(adf) != len(te):
                continue
            # ---- centered labels exactly as E6d ----
            doc_mean = tr.groupby("doc_id")["pchembl"].mean()
            tr_c = tr.copy()
            tr_c["pchembl"] = tr_c["pchembl"] - tr_c["doc_id"].map(doc_mean).fillna(0.0)
            te_c = te.copy()
            te_c["pchembl"] = te_c["pchembl"] - te_c["doc_id"].map(doc_mean).fillna(0.0)
            pred = fit_predict(tr_c, te_c)
            err_c = np.abs(pred["pred"].to_numpy() - te_c["pchembl"].to_numpy())
            y_c = (err_c > 1.0).astype(int)
            if y_c.sum() < 5 or (1 - y_c).sum() < 5:
                continue
            # capped training as E6d
            trc = tr.sample(n=min(pm["targets"][name]["n_train"], len(tr)),
                            random_state=42).reset_index(drop=True)
            S = full_sim(te["smiles"].tolist(), trc["smiles"].tolist())
            own = te["doc_id"].to_numpy()[:, None] == trc["doc_id"].to_numpy()[None, :]
            s_own = np.where(own, S, -1.0).max(axis=1)
            s_other = np.where(own, -1.0, S).max(axis=1)
            s_any = S.max(axis=1)
            a_own = float(roc_auc_score(y_c, 1 - s_own))
            a_other = float(roc_auc_score(y_c, 1 - s_other))
            a_any = float(roc_auc_score(y_c, 1 - s_any))
            agg["auc_own"].append(a_own); agg["auc_other"].append(a_other); agg["auc_any"].append(a_any)
            per[name] = {"auc_own": a_own, "auc_other": a_other, "auc_any": a_any}
            print(f"  {name:10} own {a_own:.3f} | other {a_other:.3f} | any {a_any:.3f}", flush=True)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
    pooled = {k: float(np.mean(v)) for k, v in agg.items()}
    out = {"n_targets": len(per), "pooled": pooled, "per_target": per,
           "definition": "per-compound own/other, centered labels (E6d pipeline)",
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R4c_e6d_percompound.json").write_text(json.dumps(out, indent=2))
    print(f"\npooled: own {pooled['auc_own']:.3f} | other {pooled['auc_other']:.3f} | any {pooled['auc_any']:.3f}")
    print(f"wrote reports/R4c_e6d_percompound.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
