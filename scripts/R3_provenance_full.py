#!/usr/bin/env python
"""R3: Neighbour provenance at FULL training size (no 3,000 cap) — checks whether the 61% vs 2%
shares, measured on capped training sets, differ at full size. Pure fingerprint computation, no fits.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, build, seen_cell  # noqa: E402

THRESHOLDS = [0.6, 0.7]


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def main():
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    same_counts = {str(t): 0 for t in THRESHOLDS}
    other_counts = {str(t): 0 for t in THRESHOLDS}
    n_total = 0
    per_target = {}
    for i, name in enumerate(names):
        try:
            pre, _ = build(name, CUT)
            tr, te = seen_cell(pre)  # FULL training, no cap
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        te_docs = set(te["doc_id"].dropna())
        tr_same = tr[tr["doc_id"].isin(te_docs)]
        tr_other = tr[~tr["doc_id"].isin(te_docs)]
        te_mat, te_sums = fingerprint_matrix(te["smiles"].tolist())
        s = sim_matrix(te_mat, te_sums, *fingerprint_matrix(tr_same["smiles"].tolist())).max(axis=1) \
            if len(tr_same) else np.zeros(len(te))
        o = sim_matrix(te_mat, te_sums, *fingerprint_matrix(tr_other["smiles"].tolist())).max(axis=1) \
            if len(tr_other) else np.zeros(len(te))
        n_total += len(te)
        for t in THRESHOLDS:
            same_counts[str(t)] += int((s >= t).sum())
            other_counts[str(t)] += int((o >= t).sum())
        per_target[name] = {"n_train_full": int(len(tr)),
                            "share_same_07": float((s >= 0.7).mean()),
                            "share_other_07": float((o >= 0.7).mean())}
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(names)}", flush=True)

    out = {"n_targets": len(per_target), "n_test_total": n_total,
           "shares": {str(t): {"same_publication": same_counts[str(t)] / n_total,
                               "other_publication": other_counts[str(t)] / n_total}
                      for t in THRESHOLDS},
           "per_target": per_target,
           "note": "full seen_cell training set, no 3,000 cap; compare with "
                   "fig_neighbor_provenance.json (capped at n_train per target)"}
    (REPORTS / "R3_provenance_full_size.json").write_text(json.dumps(out, indent=2))
    for t in THRESHOLDS:
        q = out["shares"][str(t)]
        print(f"thr {t}: same {100*q['same_publication']:.0f}%  other {100*q['other_publication']:.0f}%  (full size)")


if __name__ == "__main__":
    main()
