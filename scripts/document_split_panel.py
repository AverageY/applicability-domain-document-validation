#!/usr/bin/env python
"""Matched 2x2 document/time control over the expanded target panel.

Same protocol as document_split_matched.py, generalised over targets and model
families. For every target:

  seen_same      scaffold split inside pre-2020 (documents overlap)
  unseen_same    document-grouped split inside pre-2020, scaffold-disjoint
  unseen_future  post-2020 test, scaffold-disjoint from pre-2020

All cells are trained on the same number of compounds (the smallest cell,
capped at MAX_TRAIN), with the same seed. Predictions are saved per cell so the
delta bootstrap and the AD analysis reuse exactly these fits.

Models
  lgbm   LightGBM, the model used in the paper
  rf     Random forest on the same features (different inductive bias)

Usage:
    python scripts/document_split_panel.py --model lgbm
    python scripts/document_split_panel.py --model rf --targets BTK EGFR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")
import lightgbm as lgb  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.features import make_features  # noqa: E402
from btkml.model import REG_PARAMS  # noqa: E402
from document_decomposition import decompose  # noqa: E402
from document_split_matched import build, future_cell, seen_cell, unseen_cell  # noqa: E402

CUT = 2019
FRAC = 0.20
SEED = 42
MAX_TRAIN = 3000
# N_ESTIMATORS = 2497 was retired: it was a leaked early-stop choice. The lgbm
# branch of fit_predict now early-stops on a training-side carve (VAL_SEED).
VAL_SEED = 43
CELLS = ["seen_same", "unseen_same", "unseen_future"]


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, model: str) -> pd.DataFrame:
    Xtr, _ = make_features(train, radii=(2, 3))
    Xte, _ = make_features(test, radii=(2, 3))
    y = train["pchembl"].to_numpy()
    if model == "lgbm":
        # Per-fit early stopping on a training-side
        # carve (VAL_SEED), refit at the selected count.
        params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
        Xa = np.asarray(Xtr)
        idx = np.random.default_rng(VAL_SEED).permutation(len(train))
        n_val = max(64, int(0.15 * len(train)))
        val_i, fit_i = idx[:n_val], idx[n_val:]
        probe = lgb.LGBMRegressor(n_estimators=4000, **params)
        probe.fit(Xa[fit_i], y[fit_i], eval_set=[(Xa[val_i], y[val_i])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        best = int(probe.best_iteration_ or 4000)
        est = lgb.LGBMRegressor(n_estimators=best, **params)
    elif model == "rf":
        est = RandomForestRegressor(
            n_estimators=500, max_features="sqrt", min_samples_leaf=2,
            n_jobs=-1, random_state=SEED)
    else:
        raise ValueError(model)
    est.fit(Xtr, y)
    out = test.copy()
    out["pred"] = est.predict(Xte)
    return out


def metrics(df: pd.DataFrame) -> dict:
    y = df["pchembl"].to_numpy()
    p = df["pred"].to_numpy()
    dec = decompose(df, "doc_id", min_n=10)
    return {
        "n": int(len(df)), "n_docs": int(df["doc_id"].nunique()),
        "r2": float(r2_score(y, p)),
        "rho": float(spearmanr(y, p).statistic),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "between_share": dec.get("between_share_mse"),
        "r2_within": dec.get("r2_within"),
        "rho_within": dec.get("rho_within_weighted"),
    }


def run_target(name: str, model: str, max_train: int) -> dict | None:
    pre, fut = build(name)
    tr_s, te_s = seen_cell(pre)
    tr_u, te_u = unseen_cell(pre)
    tr_f, te_f = future_cell(pre, fut)
    n_match = min(len(tr_s), len(tr_u), len(tr_f), max_train)
    if n_match < 300:
        print(f"skip {name}: only {n_match} matched training compounds", flush=True)
        return None
    tr_s = tr_s.sample(n=n_match, random_state=SEED)
    tr_u = tr_u.sample(n=n_match, random_state=SEED)
    tr_f = tr_f.sample(n=n_match, random_state=SEED)

    res = {"n_train": int(n_match), "cells": {}}
    for cell, tr, te in [("seen_same", tr_s, te_s), ("unseen_same", tr_u, te_u),
                         ("unseen_future", tr_f, te_f)]:
        if len(te) < 30 or te["doc_id"].nunique() < 3:
            print(f"skip {name}/{cell}: {len(te)} rows, {te['doc_id'].nunique()} docs",
                  flush=True)
            continue
        t0 = time.time()
        pred = fit_predict(tr, te, model)
        pred.to_csv(PROCESSED / f"panel_{model}_{name}_{cell}.csv", index=False)
        m = metrics(pred)
        m["fit_seconds"] = round(time.time() - t0, 1)
        res["cells"][cell] = m
        print(f"{name:8} {cell:14} train={n_match:5d} test={m['n']:5d} "
              f"docs={m['n_docs']:3d} R2={m['r2']:+.3f} rho={m['rho']:+.3f} "
              f"btw={100 * (m['between_share'] or 0):.1f}% "
              f"({m['fit_seconds']:.0f}s)", flush=True)
    if len(res["cells"]) < 3:
        return None
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "rf"])
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--min-ic50", type=int, default=1000)
    ap.add_argument("--max-train", type=int, default=MAX_TRAIN)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    reg = json.loads((REPORTS / "target_registry.json").read_text())
    raw = ROOT / "data" / "raw" / "chembl"
    names = []
    for name in sorted(reg):
        if not reg[name].get("target_chembl_id"):
            continue
        if args.targets and name not in args.targets:
            continue
        f = raw / f"chembl_{name}_IC50_full.csv"
        if not f.exists():
            continue
        n = sum(1 for _ in open(f)) - 1
        if n < args.min_ic50:
            print(f"skip {name}: {n} IC50 rows", flush=True)
            continue
        names.append(name)

    out_path = ROOT / (args.out or f"reports/panel_matched_{args.model}.json")
    out = {"model": args.model, "cut": CUT, "fraction": FRAC,
           "max_train": args.max_train, "targets": {}}
    if out_path.exists():
        out = json.loads(out_path.read_text())

    print(f"{len(names)} targets for model={args.model}", flush=True)
    for name in names:
        if name in out["targets"]:
            print(f"skip {name}: already in {out_path.name}", flush=True)
            continue
        try:
            r = run_target(name, args.model, args.max_train)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if r:
            out["targets"][name] = r
            out_path.write_text(json.dumps(out, indent=2))
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path} ({len(out['targets'])} targets)")


if __name__ == "__main__":
    main()
