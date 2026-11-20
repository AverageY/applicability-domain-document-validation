#!/usr/bin/env python
"""Matched 2x2 cells with a message-passing GNN (Chemprop), as a model-family check.

Uses the same splits and the same matched training size as
document_split_panel.py. Chemprop is invoked through its CLI so the architecture
and training loop are the library defaults, not a hand-tuned variant:

  message-passing neural network, depth 3, hidden 300, 30 epochs, one model.

Predictions are written in the same schema as the tree models
(data/processed/panel_gnn_{target}_{cell}.csv) so all downstream analysis is
model-agnostic.

Usage:
    python scripts/document_split_gnn.py --targets BTK EGFR --epochs 30
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import shutil
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import build, future_cell, seen_cell, unseen_cell  # noqa: E402

SEED = 42
MAX_TRAIN = 3000
CELLS = ["seen_same", "unseen_same", "unseen_future"]
import os, shutil
CHEMPROP = os.environ.get("CHEMPROP") or shutil.which("chemprop") or str(ROOT / ".venv" / "bin" / "chemprop")


def run(cmd: list[str], cwd: Path) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONHASHSEED=str(SEED))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")


def fit_cell(train: pd.DataFrame, test: pd.DataFrame, work: Path, epochs: int) -> pd.DataFrame:
    work.mkdir(parents=True, exist_ok=True)
    tr = train.sample(frac=1.0, random_state=SEED)
    n_val = max(64, int(0.1 * len(tr)))
    val, tr = tr.iloc[:n_val], tr.iloc[n_val:]
    tr = tr.assign(split="train")
    val = val.assign(split="val")
    both = pd.concat([tr, val], ignore_index=True)
    both[["smiles", "pchembl", "split"]].to_csv(work / "data.csv", index=False)
    te = test.copy()
    te["mol_id"] = [f"m{i}" for i in range(len(te))]
    te[["mol_id", "smiles"]].to_csv(work / "test.csv", index=False)

    run([CHEMPROP, "train", "-i", str(work / "data.csv"), "-o", str(work / "model"),
         "--splits-column", "split",
         "--task-type", "regression", "--epochs", str(epochs), "--batch-size", "64",
         "--num-workers", "0", "--ensemble-size", "1", "--message-hidden-dim", "300",
         "--depth", "3", "--ffn-hidden-dim", "300", "-q"], work)
    ckpt = sorted((work / "model").glob("model_*/best.pt"))
    if not ckpt:
        ckpt = sorted((work / "model").glob("model_*/checkpoints/*.ckpt"))
    if not ckpt:
        raise RuntimeError(f"no checkpoint in {work / 'model'}")
    run([CHEMPROP, "predict", "-s", "smiles", "-i", str(work / "test.csv"),
         "-o", str(work / "preds.csv"), "--model-path", str(ckpt[0]),
         "--num-workers", "0"], work)
    raw = pd.read_csv(work / "preds.csv")
    pred = pd.DataFrame({"mol_id": raw["mol_id"], "pred": raw.iloc[:, -1]})
    out = te.merge(pred, on="mol_id", how="left")
    if out["pred"].isna().any():
        raise RuntimeError("missing GNN predictions")
    return out.drop(columns=["mol_id"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    reg = json.loads((REPORTS / "target_registry.json").read_text())
    names = args.targets or [t for t in sorted(reg) if reg[t].get("target_chembl_id")]
    out_path = REPORTS / "panel_matched_gnn.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {"model": "gnn",
                                                                     "targets": {}}
    for name in names:
        if name in out["targets"]:
            continue
        raw = ROOT / "data" / "raw" / "chembl" / f"chembl_{name}_IC50_full.csv"
        if not raw.exists():
            print(f"skip {name}: no activities", flush=True)
            continue
        try:
            pre, fut = build(name)
            tr_s, te_s = seen_cell(pre)
            tr_u, te_u = unseen_cell(pre)
            tr_f, te_f = future_cell(pre, fut)
            n_match = min(len(tr_s), len(tr_u), len(tr_f), MAX_TRAIN)
            if n_match < 300:
                print(f"skip {name}: {n_match} matched training compounds", flush=True)
                continue
            tr_s = tr_s.sample(n=n_match, random_state=SEED)
            tr_u = tr_u.sample(n=n_match, random_state=SEED)
            tr_f = tr_f.sample(n=n_match, random_state=SEED)
            res = {"n_train": int(n_match), "cells": {}}
            for cell, tr, te in [("seen_same", tr_s, te_s), ("unseen_same", tr_u, te_u),
                                 ("unseen_future", tr_f, te_f)]:
                if len(te) < 30 or te["doc_id"].nunique() < 3:
                    continue
                t0 = time.time()
                work = Path(tempfile.mkdtemp(dir=ROOT / "data" / "interim",
                                             prefix=f"gnn_{name}_{cell}_"))
                try:
                    pred = fit_cell(tr, te, work, args.epochs)
                finally:
                    shutil.rmtree(work, ignore_errors=True)
                pred.to_csv(PROCESSED / f"panel_gnn_{name}_{cell}.csv", index=False)
                res["cells"][cell] = {"n": int(len(pred)),
                                      "n_docs": int(pred["doc_id"].nunique()),
                                      "fit_seconds": round(time.time() - t0, 1)}
                print(f"{name:8} {cell:14} n={len(pred):5d} "
                      f"({res['cells'][cell]['fit_seconds']:.0f}s)", flush=True)
            if len(res["cells"]) == 3:
                out["targets"][name] = res
                out_path.write_text(json.dumps(out, indent=2))
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
    print(f"\nwrote {out_path} ({len(out['targets'])} targets)")


if __name__ == "__main__":
    main()
