#!/usr/bin/env python
"""R4: per-compound same/other decomposition audit.

The frozen fig_neighbor_provenance / E5 same-other split used a PUBLICATION-
level labeling: tr_same = training compounds from publications *represented in
the test set*, tr_other = publications absent from test. In condition A the
scaffold-group split leaves nearly every publication represented on both
sides, so tr_same is ~89% of training (not the molecule's own publication)
and tr_other is the small absent-publication pool.

This script recomputes, with the correct PER-COMPOUND definition (own
publication vs all other publications):
  1. neighbour shares: share of test compounds with a >=0.7 neighbour from
     their own publication / from other publications / from either (39+6 targets);
  2. the AD decomposition: AUC of the AD built only from own-publication
     training compounds vs only from other-publication training compounds
     (per-compound masking of one precomputed similarity matrix), pooled
     equal-weight, with the frozen error labels.

Output: reports/R4_percompound_decomposition.json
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
from document_split_matched import CUT, SEED, build, seen_cell  # noqa: E402

POOL = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
TARGETS = sorted(POOL)


def sim_block(q, q_s, ref, r_s):
    q = q.astype(np.float32)
    inter = q @ ref.astype(np.float32).T
    denom = q_s[:, None] + r_s[None, :] - inter
    return inter / np.maximum(denom, 1e-6)


def full_sim(te_smiles, tr_smiles, chunk=200):
    q_mat, q_sums = fingerprint_matrix(te_smiles)
    r_mat, r_sums = fingerprint_matrix(tr_smiles)
    out = np.zeros((len(te_smiles), len(tr_smiles)), dtype=np.float32)
    for i in range(0, len(te_smiles), chunk):
        out[i:i + chunk] = sim_block(q_mat[i:i + chunk], q_sums[i:i + chunk], r_mat, r_sums)
    return out


def process_target(t: str):
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    n_train = pm["targets"][t]["n_train"]
    pre, _ = build(t, CUT)
    tr, te = seen_cell(pre)
    tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED).reset_index(drop=True)
    te = te.reset_index(drop=True)
    pred = pd.read_csv(PROCESSED / f"panel_lgbm_{t}_seen_same.csv")
    if len(pred) != len(te):
        return None
    err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
    y = err > 1.0
    if y.sum() < 5 or (~y).sum() < 5:
        return None

    S = full_sim(te["smiles"].tolist(), tr["smiles"].tolist())
    te_doc = te["doc_id"].to_numpy()
    tr_doc = tr["doc_id"].to_numpy()
    # mask: same publication (per compound) vs other publications
    same_mask = te_doc[:, None] == tr_doc[None, :]
    S_same = np.where(same_mask, S, -1.0).max(axis=1)          # own-pub max sim
    S_other = np.where(same_mask, -1.0, S).max(axis=1)         # other-pub max sim
    S_any = S.max(axis=1)

    out = {
        "n": int(len(te)),
        "share_own_ge07": float((S_same >= 0.7).mean()),
        "share_other_ge07": float((S_other >= 0.7).mean()),
        "share_any_ge07": float((S_any >= 0.7).mean()),
        "auc_own": float(roc_auc_score(y, 1.0 - S_same)) if (S_same > -1).all() or True else None,
        "auc_other": float(roc_auc_score(y, 1.0 - S_other)),
        "auc_any": float(roc_auc_score(y, 1.0 - S_any)),
        "n_tr_same": int(same_mask.sum()), "n_tr": int(len(tr)),
    }
    # compounds with no own-pub training get sim 0 -> risk 1 (worst); keep as-is
    return out


def main():
    t0 = time.time()
    per = {}
    for i, t in enumerate(TARGETS):
        try:
            r = process_target(t)
        except Exception as e:
            print(f"  skip {t}: {e}", flush=True)
            r = None
        if r:
            per[t] = r
            print(f"  {t:10} own {r['share_own_ge07']:.3f} | other {r['share_other_ge07']:.3f} | "
                  f"auc_own {r['auc_own']:.3f} | auc_other {r['auc_other']:.3f} | auc_any {r['auc_any']:.3f}", flush=True)
    pooled = {k: float(np.mean([per[t][k] for t in per]))
              for k in ("share_own_ge07", "share_other_ge07", "share_any_ge07",
                        "auc_own", "auc_other", "auc_any")}
    out = {"n_targets": len(per), "per_target": per, "pooled": pooled,
           "definition": "per-compound own-publication vs other-publication (condition A, capped matched training)",
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R4_percompound_decomposition.json").write_text(json.dumps(out, indent=2))
    print(f"\npooled: own {pooled['share_own_ge07']:.3f} | other {pooled['share_other_ge07']:.3f} | "
          f"auc_own {pooled['auc_own']:.3f} | auc_other {pooled['auc_other']:.3f} | auc_any {pooled['auc_any']:.3f}")
    print(f"wrote reports/R4_percompound_decomposition.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
