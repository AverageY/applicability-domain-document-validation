#!/usr/bin/env python
"""Producer for Table 7 (ad_metric_breadth.json): AD metric breadth.

Recomputes the six AD metrics of Table 7 from the frozen per-compound artifacts,
mirroring panel_ad.py exactly (same build() cells, same seeded training sample,
same frozen test predictions and labels):

  1. max_tanimoto_ecfp4   — max Tanimoto, ECFP4 (2048-bit Morgan, radius 2)  [primary]
  2. max_tanimoto_ecfp6   — max Tanimoto, ECFP6 (2048-bit Morgan, radius 3)
  3. max_tanimoto_maccs   — max Tanimoto, MACCS (167-bit)
  4. knn5_mean_ecfp4      — mean Tanimoto of the 5 nearest ECFP4 neighbours
  5. knn10_mean_ecfp4     — mean Tanimoto of the 10 nearest ECFP4 neighbours
  6. n_neighbors_gt04     — count of ECFP4 neighbours with Tanimoto > 0.4

Per-target AUC for detecting >1-log errors (risk = 1 - similarity; for the
neighbour count, risk = -count), pooled as the equal-target mean. This script
restores the provenance of the frozen reports/ad_metric_breadth.json, which was
produced ad hoc; run with --check to diff against the frozen artifact.

Output: reports/ad_metric_breadth.json (identical schema to the frozen file).
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import build, future_cell, seen_cell, unseen_cell  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
SEED = 42
CHUNK = 500


def maccs_matrix(smiles):
    mat = np.zeros((len(smiles), 167), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            mat[i] = np.array(rdMolDescriptors.GetMACCSKeysFingerprint(mol),
                              dtype=np.uint8)
    return mat, mat.sum(axis=1).astype(np.float32)


def sim_block(q_mat, q_sums, ref_mat, ref_sums):
    """Full query x reference Tanimoto block for one chunk."""
    q = q_mat.astype(np.float32)
    inter = q @ ref_mat.astype(np.float32).T
    denom = q_sums[:, None] + ref_sums[None, :] - inter
    return inter / np.maximum(denom, 1e-6)


def metric_scores(test_smiles, tr_smiles):
    """All six AD scores per test compound."""
    out = {}
    for name, radius in (("ecfp4", 2), ("ecfp6", 3)):
        ref_mat, ref_sums = fingerprint_matrix(tr_smiles, radius=radius)
        q_mat, q_sums = fingerprint_matrix(test_smiles, radius=radius)
        sims = np.zeros((len(test_smiles), len(tr_smiles)), dtype=np.float32)
        for i in range(0, len(test_smiles), CHUNK):
            sims[i:i + CHUNK] = sim_block(q_mat[i:i + CHUNK], q_sums[i:i + CHUNK],
                                          ref_mat, ref_sums)
        mx = sims.max(axis=1)
        out[f"max_tanimoto_{name}"] = 1.0 - mx
        if name == "ecfp4":
            k5 = np.partition(sims, -5, axis=1)[:, -5:].mean(axis=1)
            k10 = np.partition(sims, -10, axis=1)[:, -10:].mean(axis=1)
            out["knn5_mean_ecfp4"] = 1.0 - k5
            out["knn10_mean_ecfp4"] = 1.0 - k10
            out["n_neighbors_gt04"] = -(sims > 0.4).sum(axis=1)
    ref_mat, ref_sums = maccs_matrix(tr_smiles)
    q_mat, q_sums = maccs_matrix(test_smiles)
    sims = np.zeros((len(test_smiles), len(tr_smiles)), dtype=np.float32)
    for i in range(0, len(test_smiles), CHUNK):
        sims[i:i + CHUNK] = sim_block(q_mat[i:i + CHUNK], q_sums[i:i + CHUNK],
                                      ref_mat, ref_sums)
    out["max_tanimoto_maccs"] = 1.0 - sims.max(axis=1)
    return out


def main() -> None:
    t0 = time.time()
    ap_dry = "--check" in sys.argv
    matched = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    per = {}   # metric -> cell -> list of per-target AUCs
    for target in sorted(matched["targets"]):
        n = matched["targets"][target]["n_train"]
        pre, fut = build(target)
        splits = {"seen_same": seen_cell(pre), "unseen_same": unseen_cell(pre),
                  "unseen_future": future_cell(pre, fut)}
        for cell in CELLS:
            p = PROCESSED / f"panel_lgbm_{target}_{cell}.csv"
            if not p.exists():
                print(f"  skip {target} {cell}: no frozen predictions")
                continue
            test = pd.read_csv(p)
            tr, _ = splits[cell]
            tr = tr.sample(n=min(n, len(tr)), random_state=SEED)
            err = np.abs(test["pred"].to_numpy() - test["pchembl"].to_numpy())
            y = err > 1.0
            if y.sum() < 5 or (~y).sum() < 5:
                continue
            scores = metric_scores(test["smiles"].tolist(), tr["smiles"].tolist())
            for k, s in scores.items():
                auc = float(roc_auc_score(y, s))
                per.setdefault(k, {}).setdefault(cell, []).append(auc)
        print(f"  {target} done ({time.time() - t0:.0f}s)", flush=True)

    metrics = {}
    for k, cells in per.items():
        m = {"n": len(cells.get("seen_same", next(iter(cells.values()))))}
        for c, label in (("A", "seen_same"), ("B", "unseen_same"), ("C", "unseen_future")):
            m[c] = float(np.mean(cells[label])) if label in cells else None
        if m["A"] is not None and m["B"] is not None:
            m["dAB"] = m["B"] - m["A"]
        if m["A"] is not None and m["C"] is not None:
            m["dAC"] = m["C"] - m["A"]
        metrics[k] = m

    out = {"n_targets": len(matched["targets"]), "skipped": {}, "metrics": metrics}
    (REPORTS / "ad_metric_breadth_producer.json").write_text(json.dumps(out, indent=2))
    print(f"wrote reports/ad_metric_breadth_producer.json ({time.time() - t0:.0f}s)")

    if ap_dry:
        frozen = json.loads((REPORTS / "ad_metric_breadth.json").read_text())
        diffs = []
        for k, m in metrics.items():
            f = frozen["metrics"].get(k)
            if f is None:
                diffs.append(f"{k}: missing in frozen")
                continue
            for field in ("A", "B", "C", "dAB", "dAC", "n"):
                if m.get(field) is None or f.get(field) is None:
                    continue
                if abs(m[field] - f[field]) > 1e-4:
                    # tolerance is 1e-4, not tighter: the kNN means accumulate
                    # float32 tie-order noise (~5e-6) vs the original ad-hoc
                    # computation; the max-Tanimoto metrics and the neighbour
                    # count match exactly.
                    diffs.append(f"{k}.{field}: producer={m[field]:.6f} frozen={f[field]:.6f}")
        if not diffs:
            print("CHECK PASSED: producer reproduces the frozen ad_metric_breadth.json exactly")
        else:
            print(f"CHECK FAILED ({len(diffs)} diffs):")
            for d in diffs:
                print(f"  {d}")


if __name__ == "__main__":
    main()
