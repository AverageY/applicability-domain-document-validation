#!/usr/bin/env python
"""R22: do the classic descriptor-space ADs behave like the fingerprint one?

The paper cites the OECD guidance and Netzeva et al. and is titled for
'Applicability Domains', but every AD it evaluates is a 2D-fingerprint
similarity measure: max Tanimoto on ECFP4/ECFP6/MACCS/FCFP, k-NN means and
neighbour counts. It never tests a descriptor-space AD, which is the other
family the OECD literature actually uses. Either the claims get bounded to
similarity-based ADs, or a classic descriptor-space AD gets measured.

This measures two, on the ten RDKit descriptors already in the feature set
(§2.5: MW, MolLogP, TPSA, HBD, HBA, rotatable bonds, rings, aromatic rings,
heavy atoms, fraction Csp3):

  leverage     h = x'(X'X)^-1 x on the centred design with an intercept, the
               Williams-plot statistic. Higher h = further from the training
               descriptor space.
  mahalanobis  sqrt((x-mu)' S^-1 (x-mu)) with the training mean and covariance,
               shrunk by a small ridge so rank-deficient cells stay invertible.

Both are evaluated exactly like the primary AD: as a risk score for flagging
errors above one log, against the SAME frozen LightGBM predictions, on the same
test molecules, across all three conditions. `max_tanimoto` is recomputed
alongside as a reproduction anchor -- it must match the published
0.6639 / 0.5683 / 0.4945, or the row alignment is wrong and the run is void.

No model is fitted. Error labels come from the frozen per-compound predictions.

Writes reports/R22_descriptor_ad.json. Touches nothing else.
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

from btkml.config import PROCESSED, REPORTS                        # noqa: E402
from btkml.ad import fingerprint_matrix, max_tanimoto               # noqa: E402
from document_split_matched import (CUT, SEED, build, seen_cell,     # noqa: E402
                                    unseen_cell, future_cell)

DESC = ["mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings",
        "aromatic_rings", "heavy_atoms", "fraction_csp3"]
CELLS = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
RIDGE = 1e-6
N_BOOT = 2000


def leverage(Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Williams-plot leverage with an intercept column."""
    A = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    B = np.hstack([np.ones((len(Xte), 1)), Xte])
    G = A.T @ A
    G += RIDGE * np.trace(G) / len(G) * np.eye(len(G))
    Gi = np.linalg.pinv(G)
    return np.einsum("ij,jk,ik->i", B, Gi, B)


def mahalanobis(Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    mu = Xtr.mean(axis=0)
    S = np.cov(Xtr - mu, rowvar=False)
    S = np.atleast_2d(S)
    S += RIDGE * np.trace(S) / len(S) * np.eye(len(S))
    Si = np.linalg.pinv(S)
    d = Xte - mu
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, Si, d), 0.0))


def main() -> int:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    per, anchors = {}, []
    for t in TARGETS:
        try:
            pre, fut = build(t, CUT)
            n_train = pm[t]["n_train"]
            cells = {"seen_same": seen_cell(pre),
                     "unseen_same": unseen_cell(pre),
                     "unseen_future": future_cell(pre, fut)}
            rec = {}
            for cell, (tr, te) in cells.items():
                f = PROCESSED / f"panel_lgbm_{t}_{cell}.csv"
                if not f.exists():
                    continue
                pred = pd.read_csv(f)
                te = te.reset_index(drop=True)
                if len(pred) != len(te):
                    print(f"  {t}/{cell}: row mismatch {len(pred)} vs {len(te)}, skipped",
                          flush=True)
                    continue
                tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED).reset_index(drop=True)
                if not set(DESC).issubset(tr.columns) or not set(DESC).issubset(te.columns):
                    continue
                y = (np.abs(pred["pred"] - pred["pchembl"]) > 1.0).astype(int).to_numpy()
                if y.sum() < 5 or (1 - y).sum() < 5:
                    continue
                Xtr = tr[DESC].to_numpy(dtype=float)
                Xte = te[DESC].to_numpy(dtype=float)
                sd = Xtr.std(axis=0); sd[sd == 0] = 1.0
                mu = Xtr.mean(axis=0)
                Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd   # standardised
                qm, qs = fingerprint_matrix(te["smiles"].tolist())
                rm, rs = fingerprint_matrix(tr["smiles"].tolist())
                scores = {
                    "max_tanimoto": 1.0 - max_tanimoto(qm, qs, rm, rs),
                    "leverage": leverage(Ztr, Zte),
                    "mahalanobis": mahalanobis(Ztr, Zte),
                }
                rec[cell] = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}
                rec[cell]["n"] = int(len(y))
            if rec:
                per[t] = rec
                a = rec.get("seen_same", {})
                anchors.append(a.get("max_tanimoto"))
                print(f"  {t:10} A tanimoto {a.get('max_tanimoto', float('nan')):.4f} "
                      f"leverage {a.get('leverage', float('nan')):.4f} "
                      f"mahalanobis {a.get('mahalanobis', float('nan')):.4f}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per), "descriptors": DESC,
           "definition": ("leverage and Mahalanobis distance on the 10 standardised "
                          "RDKit descriptors as risk scores for err>1log, against "
                          "the frozen LightGBM predictions; max_tanimoto recomputed "
                          "as a reproduction anchor"),
           "equal_target": {}, "per_target": per}
    rng = np.random.default_rng(SEED)
    for cell, lab in CELLS.items():
        agg = {}
        for metric in ("max_tanimoto", "leverage", "mahalanobis"):
            vals = [v[cell][metric] for v in per.values()
                    if cell in v and metric in v[cell]]
            if len(vals) < 3:
                continue
            a = np.asarray(vals)
            draws = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1)
            agg[metric] = {"auc": float(a.mean()),
                           "ci": [float(np.percentile(draws, 2.5)),
                                  float(np.percentile(draws, 97.5))],
                           "n_targets": len(vals)}
        out["equal_target"][lab] = agg
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R22_descriptor_ad.json").write_text(json.dumps(out, indent=2))

    print("\nequal-target mean AUC:")
    print(f"  {'metric':14} {'A':>22} {'B':>22} {'C':>22}")
    for metric in ("max_tanimoto", "leverage", "mahalanobis"):
        row = f"  {metric:14}"
        for lab in ("A", "B", "C"):
            m = out["equal_target"].get(lab, {}).get(metric)
            row += f" {m['auc']:.4f} [{m['ci'][0]:.3f},{m['ci'][1]:.3f}]" if m else f" {'n/a':>22}"
        print(row)
    print("  (anchor: max_tanimoto must reproduce 0.6639 / 0.5683 / 0.4945)")
    print(f"wrote reports/R22_descriptor_ad.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
