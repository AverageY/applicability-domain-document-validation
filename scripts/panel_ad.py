#!/usr/bin/env python
"""Applicability-domain AUC in every matched cell, over the whole panel.

For each target and cell, score every test compound by its max Tanimoto similarity
to the cell's actual training set, then compute the AUC for detecting >1-log
errors using 1 - similarity (higher = less chemical support). Per-row scores are
saved so the pooled analysis can bootstrap documents without recomputing
fingerprints.

Outputs
  data/processed/panel_ad_{model}_{target}_{cell}.csv   (doc_id, err, sim, ...)
  reports/panel_ad.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix, similarity_to_reference  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import build, future_cell, seen_cell, unseen_cell  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
SEED = 42


def splits_for(target: str):
    pre, fut = build(target)
    return {"seen_same": seen_cell(pre), "unseen_same": unseen_cell(pre),
            "unseen_future": future_cell(pre, fut)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--targets", nargs="*", default=None)
    args = ap.parse_args()

    matched = json.loads((REPORTS / f"panel_matched_{args.model}.json").read_text())
    out_path = REPORTS / f"panel_ad_{args.model}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {"model": args.model,
                                                                     "targets": {}}
    for target in sorted(matched["targets"]):
        if args.targets and target not in args.targets:
            continue
        if target in out["targets"]:
            continue
        n = matched["targets"][target]["n_train"]
        splits = splits_for(target)
        res = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_{args.model}_{target}_{cell}.csv"
            if not p.exists():
                res = None
                break
            test = pd.read_csv(p)
            tr, _ = splits[cell]
            tr = tr.sample(n=min(n, len(tr)), random_state=SEED)
            ref_mat, ref_sums = fingerprint_matrix(tr["smiles"].tolist())
            sim = similarity_to_reference(test["smiles"].tolist(), ref_mat, ref_sums)
            err = np.abs(test["pred"].to_numpy() - test["pchembl"].to_numpy())
            test = test.copy()
            test["sim"] = sim
            test["err"] = err
            test[["doc_id", "sim", "err"]].to_csv(
                PROCESSED / f"panel_ad_{args.model}_{target}_{cell}.csv", index=False)
            y = err > 1.0
            res[cell] = {
                "n": int(len(test)), "n_docs": int(test["doc_id"].nunique()),
                "frac_gt1": float(y.mean()),
                "auc_gt1": float(roc_auc_score(y, 1.0 - sim)) if y.any() and (~y).any() else None,
                "median_sim": float(np.median(sim)),
            }
            print(f"{target:8} {cell:14} n={res[cell]['n']:5d} "
                  f"auc={res[cell]['auc_gt1']} frac>1={res[cell]['frac_gt1']:.2f}",
                  flush=True)
        if res:
            out["targets"][target] = res
            out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path} ({len(out['targets'])} targets)")


if __name__ == "__main__":
    main()
