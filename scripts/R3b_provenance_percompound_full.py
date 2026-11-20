#!/usr/bin/env python
"""R3b: per-compound own/other neighbour provenance at FULL training size.

R3 measured full-size provenance with the PUBLICATION-level definition that
R4's docstring deprecates; R4 uses the correct per-compound definition but on
the CAPPED training set. Neither supports the manuscript's "9%; 10% at full
training size". This script is R4's masking on R3's uncapped training set.
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
from btkml.ad import fingerprint_matrix
from btkml.config import REPORTS, PROCESSED
from document_split_matched import CUT, SEED, build, seen_cell

TARGETS = sorted(json.loads((REPORTS/"panel_ad_pool_lgbm.json").read_text())["targets"])
THR = (0.6, 0.7)

def masked_maxima(te_s, tr_s, te_doc, tr_doc, chunk=128):
    qm, qs = fingerprint_matrix(te_s); rm, rs = fingerprint_matrix(tr_s)
    rm32 = rm.astype(np.float32)
    own = np.full(len(te_s), -1.0, np.float32)
    oth = np.full(len(te_s), -1.0, np.float32)
    for i in range(0, len(te_s), chunk):
        q = qm[i:i+chunk].astype(np.float32)
        inter = q @ rm32.T
        S = inter / np.maximum(qs[i:i+chunk, None] + rs[None, :] - inter, 1e-6)
        m = te_doc[i:i+chunk, None] == tr_doc[None, :]
        own[i:i+chunk] = np.where(m, S, -1.0).max(axis=1)
        oth[i:i+chunk] = np.where(m, -1.0, S).max(axis=1)
    return own, oth

def main():
    per, t0 = {}, time.time()
    for t in TARGETS:
        try:
            pre, _ = build(t, CUT)
            tr, te = seen_cell(pre)          # FULL training, no cap (as R3)
            tr = tr.reset_index(drop=True); te = te.reset_index(drop=True)
            own, oth = masked_maxima(te["smiles"].tolist(), tr["smiles"].tolist(),
                                     te["doc_id"].to_numpy(), tr["doc_id"].to_numpy())
            anym = np.maximum(own, oth)
            per[t] = {"n_test": int(len(te)), "n_train_full": int(len(tr))}
            for th in THR:
                per[t][f"own_{th}"] = float((own >= th).mean())
                per[t][f"other_{th}"] = float((oth >= th).mean())
                per[t][f"any_{th}"] = float((anym >= th).mean())
            print(f"  {t:10} n_tr={len(tr):6d} own07={per[t]['own_0.7']:.3f} other07={per[t]['other_0.7']:.3f}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {e}", flush=True)
    ns = np.array([per[t]["n_test"] for t in per], float)
    out = {"n_targets": len(per), "definition": "per-compound own vs other publication, FULL (uncapped) seen_cell training",
           "per_target": per, "target_mean": {}, "pooled": {}}
    for th in THR:
        for kind in ("own", "other", "any"):
            v = np.array([per[t][f"{kind}_{th}"] for t in per])
            out["target_mean"][f"{kind}_{th}"] = float(v.mean())
            out["pooled"][f"{kind}_{th}"] = float(np.average(v, weights=ns))
    out["elapsed_s"] = round(time.time()-t0, 1)
    (REPORTS / "R3b_provenance_percompound_full.json").write_text(json.dumps(out, indent=2))
    print("\nTARGET-MEAN:", json.dumps(out["target_mean"], indent=1))
    print("POOLED:", json.dumps(out["pooled"], indent=1))

main()
