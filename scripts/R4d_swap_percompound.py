#!/usr/bin/env python
"""R4d: the per-compound size-matched swap (AD side).

Extends R4 with the swap's decisive quantities under the correct per-compound
definition (own publication vs all others):
  - stand-in rate: share of test molecules that HAVE an own-publication
    training neighbour and an other-publication neighbour within ±0.02 of it;
  - on the stand-in subset vs the rest: AUC of the full AD (max sim to all
    training) and of the own-removed AD (max sim to training minus the
    molecule's own publication) — the gap recovered where a stand-in exists.

No model refits: scores are masked similarities; labels are the frozen
LightGBM errors. Condition A, capped matched training, 39 targets.

Output: reports/R4d_swap_percompound.json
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

TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
TOL = 0.02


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
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    agg = {"standin_rate": [], "auc_full_on_standin": [], "auc_ownrem_on_standin": [],
           "auc_full_on_rest": [], "auc_ownrem_on_rest": []}
    per = {}
    for t in TARGETS:
        try:
            pre, _ = build(t, CUT)
            tr, te = seen_cell(pre)
            tr = tr.sample(n=min(pm[t]["n_train"], len(tr)), random_state=SEED).reset_index(drop=True)
            te = te.reset_index(drop=True)
            pred = pd.read_csv(PROCESSED / f"panel_lgbm_{t}_seen_same.csv")
            if len(pred) != len(te):
                continue
            y = (np.abs(pred["pred"] - pred["pchembl"]) > 1.0).astype(int)
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            S = full_sim(te["smiles"].tolist(), tr["smiles"].tolist())
            own = te["doc_id"].to_numpy()[:, None] == tr["doc_id"].to_numpy()[None, :]
            s_own = np.where(own, S, -1.0).max(axis=1)
            s_other = np.where(own, -1.0, S).max(axis=1)
            s_any = S.max(axis=1)
            has_own = s_own > 0
            standin = has_own & (s_other >= s_own - TOL)
            agg["standin_rate"].append(standin.mean())
            for mask, tag in ((standin, "standin"), (~standin, "rest")):
                m = standin if tag == "standin" else ~standin
                if m.sum() >= 20 and y[m].sum() >= 3 and (1 - y[m]).sum() >= 3:
                    agg[f"auc_full_on_{tag}"].append(roc_auc_score(y[m], 1 - s_any[m]))
                    agg[f"auc_ownrem_on_{tag}"].append(roc_auc_score(y[m], 1 - s_other[m]))
            per[t] = {"standin": float(standin.mean()), "n": int(len(te))}
        except Exception as e:
            print(f"  skip {t}: {e}", flush=True)
    pooled = {k: float(np.mean(v)) if v else None for k, v in agg.items()}
    # gap recovery on the stand-in subset, relative to the rest
    if pooled["auc_ownrem_on_rest"] and pooled["auc_full_on_standin"] and pooled["auc_ownrem_on_standin"]:
        base = pooled["auc_ownrem_on_rest"]                      # no stand-in: own-removed behaviour
        top = pooled["auc_full_on_standin"]                      # stand-in present: full-AD behaviour
        got = pooled["auc_ownrem_on_standin"]                    # own-removed but stand-in exists
        recovery = (got - base) / (top - base) if top > base else None
    else:
        recovery = None
    out = {"n_targets": len(per), "pooled": pooled, "gap_recovery_standin": recovery,
           "tol": TOL, "definition": "per-compound own publication; ±0.02 stand-in",
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R4d_swap_percompound.json").write_text(json.dumps(out, indent=2))
    print(f"stand-in rate: {pooled['standin_rate']:.3f}")
    print(f"stand-in subset: full {pooled['auc_full_on_standin']:.3f} | own-removed {pooled['auc_ownrem_on_standin']:.3f}")
    print(f"rest:           full {pooled['auc_full_on_rest']:.3f} | own-removed {pooled['auc_ownrem_on_rest']:.3f}")
    print(f"gap recovery on stand-in subset: {recovery:.3f}" if recovery else "gap recovery: n/a")
    print(f"wrote reports/R4d_swap_percompound.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
