#!/usr/bin/env python
"""Matched 3-cell document/time control on the clean ChEMBL panel.

Cells:
  seen-document, same period    scaffold split within pre-2020 (documents overlap)
  unseen-document, same period  document-grouped split within pre-2020,
                                additionally scaffold-disjoint from training
  unseen-document, future       post-2020 test, scaffold-disjoint from pre-2020

All cells are trained on the same number of compounds (the smallest of the three
training sets), with the same model and seed.  The "seen-document, future" cell is
structurally empty: a post-2020 paper cannot be in pre-2020 training.

For each cell we report R2, Spearman, the within/between decomposition, and
document-level bootstrap CIs (documents are the resampling unit).

Outputs:
  reports/document_split_matched.json
  data/processed/document_split_{target}_{cell}.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import assay_control as ac  # noqa: E402
import lightgbm as lgb  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.curate import aggregate_compounds  # noqa: E402
from btkml.features import make_features  # noqa: E402
from btkml.model import REG_PARAMS  # noqa: E402
from btkml.splits import scaffold_split  # noqa: E402
from document_decomposition import decompose  # noqa: E402

TARGETS = ["BTK", "EGFR", "PIK3CA", "JAK3", "MAPK14", "ABL1", "AURKA"]
POWERED = {"BTK", "EGFR", "PIK3CA", "JAK3"}
CUT = 2019
FRAC = 0.20
SEED = 42
B = 300
# The fixed N_ESTIMATORS = 2497 was chosen on an early-stopping carve whose indices
# coincided with the reported test split, so it is not used. fit_predict() selects the
# iteration count per fit via early stopping on a training-side-only validation carve (VAL_SEED).
VAL_SEED = 43


def build(name: str, cut: int = CUT):
    """Time-consistent cell construction.

    Leaky behaviour to avoid: compound labels were medians over ALL rung
    measurements — including post-cut documents (9.3% of training labels
    panel-wide) — the modal document was taken over all measurements, and
    first_year was the minimum year over the FILTERED rung measurements, so
    old compounds whose cleanest measurement arrived late landed in the
    future cell (SYK: 47% of "future" compounds had pre-2020 raw
    measurements).

    Required behaviour: the pre-cut arm is aggregated from pre-cut rung
    measurements ONLY (labels, ranges, modal document); first_year is the
    minimum year over ALL raw standardised measurements; the future arm
    contains only compounds whose raw first year is > cut, labelled by their
    own measurements. Pre-era compounds whose rung-filtered measurements all
    arrived after the cut are dropped from both arms (old chemistry must not
    masquerade as future novelty); drop counts are logged.

    `cut` is parameterised so the temporal-boundary sensitivity (cuts 2017 /
    2018 / 2019 / 2020) can be run without touching this logic.

    Known residual approximation (~1% of train compounds): a
    training label can include a measurement from a non-modal document that
    happens to be held out in the unseen-document cell.
    """
    chem = ac.standardize_measurements(ac.load_chembl(name))
    a = chem[ac.rung_mask(chem, "eq_valid_conf9_biochem_wt")].copy()

    raw_first = chem.groupby("inchikey")["year"].min()

    a_pre = a[a["year"] <= cut]
    comp_pre = aggregate_compounds(a_pre)
    mode_pre = (a_pre.groupby("inchikey")["doc_id"]
                .agg(lambda s: s.value_counts().index[0]).rename("doc_id"))
    comp_pre = comp_pre.merge(mode_pre, on="inchikey", how="left")
    comp_pre = comp_pre.merge(raw_first.rename("first_year"), on="inchikey",
                              how="left")
    pre = comp_pre[comp_pre["doc_id"].notna()
                   & (comp_pre["first_year"] <= cut)].reset_index(drop=True)

    a_fut = a[a["year"] >= cut + 1]
    comp_fut = aggregate_compounds(a_fut)
    mode_fut = (a_fut.groupby("inchikey")["doc_id"]
                .agg(lambda s: s.value_counts().index[0]).rename("doc_id"))
    comp_fut = comp_fut.merge(mode_fut, on="inchikey", how="left")
    comp_fut = comp_fut.merge(raw_first.rename("first_year"), on="inchikey",
                              how="left")
    fut = comp_fut[comp_fut["doc_id"].notna()
                   & (comp_fut["first_year"] >= cut + 1)].reset_index(drop=True)

    n_old_dropped = int(((raw_first <= cut)
                         & ~raw_first.index.isin(comp_pre["inchikey"])).sum())
    n_undated = int(raw_first.isna().sum())
    print(f"build({name}, cut={cut}): pre={len(pre)} fut={len(fut)} | "
          f"dropped {n_old_dropped} pre-era compounds with no pre-cut rung "
          f"measurements, {n_undated} undated compounds", flush=True)
    return pre, fut


def seen_cell(pre: pd.DataFrame):
    tr, te = scaffold_split(pre, FRAC, SEED)
    return pre.iloc[tr].copy(), pre.iloc[te].copy()


def unseen_cell(pre: pd.DataFrame):
    docs = pre["doc_id"].unique().tolist()
    rng = np.random.default_rng(SEED)
    rng.shuffle(docs)
    target = FRAC * len(pre)
    test_docs, n = [], 0
    for d in docs:
        test_docs.append(d)
        n += int((pre["doc_id"] == d).sum())
        if n >= target:
            break
    train = pre[~pre["doc_id"].isin(test_docs)].copy()
    test = pre[pre["doc_id"].isin(test_docs)].copy()
    shared = set(train["scaffold"].dropna()) & set(test["scaffold"].dropna())
    test = test[~test["scaffold"].isin(shared)].copy()
    return train, test


def future_cell(pre: pd.DataFrame, fut: pd.DataFrame):
    shared = set(pre["scaffold"].dropna()) & set(fut["scaffold"].dropna())
    test = fut[~fut["scaffold"].isin(shared)].copy()
    return pre.copy(), test


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """The iteration count is chosen per fit by
    early stopping on a 15% validation carve from the TRAINING side only
    (seed VAL_SEED), then refit on the full training set — never on any
    reported test split."""
    Xtr, _ = make_features(train, radii=(2, 3))
    Xte, _ = make_features(test, radii=(2, 3))
    Xtr = np.asarray(Xtr)
    y = train["pchembl"].to_numpy()
    params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
    idx = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_val = max(64, int(0.15 * len(train)))
    val_i, fit_i = idx[:n_val], idx[n_val:]
    probe = lgb.LGBMRegressor(n_estimators=4000, **params)
    probe.fit(Xtr[fit_i], y[fit_i], eval_set=[(Xtr[val_i], y[val_i])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(probe.best_iteration_ or 4000)
    model = lgb.LGBMRegressor(n_estimators=best, **params)
    model.fit(Xtr, y)
    out = test.copy()
    out["pred"] = model.predict(np.asarray(Xte))
    return out


def metrics(df: pd.DataFrame) -> dict:
    y = df["pchembl"].to_numpy()
    p = df["pred"].to_numpy()
    dec = decompose(df, "doc_id", min_n=10)
    return {
        "n": int(len(df)),
        "n_docs": int(df["doc_id"].nunique()),
        "r2": float(r2_score(y, p)),
        "rho": float(spearmanr(y, p).statistic),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "between_share": dec.get("between_share_mse"),
        "r2_within": dec.get("r2_within"),
        "rho_within": dec.get("rho_within_weighted"),
        "sd_ratio": dec.get("sd_ratio"),
        "slope": dec.get("slope"),
        "r_paper_means": dec.get("r_paper_means"),
    }


def bootstrap(df: pd.DataFrame, n_boot: int = B) -> dict:
    docs = df["doc_id"].unique()
    rng = np.random.default_rng(SEED)
    keys = ["r2", "rho", "between_share", "r2_within", "rho_within", "sd_ratio", "slope"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        sample = rng.choice(docs, size=len(docs), replace=True)
        s = pd.concat([df[df["doc_id"] == d] for d in sample], ignore_index=True)
        if len(s) < 30 or s["doc_id"].nunique() < 3:
            continue
        m = metrics(s)
        for k in keys:
            v = m.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in vals.items() if v}


def main() -> None:
    out: dict = {"cut": CUT, "fraction": FRAC, "bootstrap": B,
                 "powered": sorted(POWERED), "targets": {}}
    for name in TARGETS:
        pre, fut = build(name)
        tr_seen, te_seen = seen_cell(pre)
        tr_un, te_un = unseen_cell(pre)
        tr_fu, te_fu = future_cell(pre, fut)
        n_match = min(len(tr_seen), len(tr_un), len(tr_fu))
        rng = np.random.default_rng(SEED)
        tr_seen = tr_seen.sample(n=n_match, random_state=SEED)
        tr_un = tr_un.sample(n=n_match, random_state=SEED)
        tr_fu = tr_fu.sample(n=n_match, random_state=SEED)

        res = {"n_train": int(n_match), "cells": {}}
        for cell, train, test in [
            ("seen_same", tr_seen, te_seen),
            ("unseen_same", tr_un, te_un),
            ("unseen_future", tr_fu, te_fu),
        ]:
            if len(test) < 30 or test["doc_id"].nunique() < 3:
                print(f"skip {name}/{cell}: too few test rows/docs", flush=True)
                continue
            pred = fit_predict(train, test)
            pred.to_csv(PROCESSED / f"document_split_{name}_{cell}.csv", index=False)
            m = metrics(pred)
            m["ci"] = bootstrap(pred)
            res["cells"][cell] = m
            # small cells (e.g. ABL1 after the clean rebuild) can have no
            # documents with >=10 test compounds, so the decomposition fields
            # are None; print defensively instead of crashing.
            def _f(x, spec="+.3f"):
                return "  n/a" if x is None else format(x, spec)
            print(f"{name:7} {cell:14} train={n_match:5d} test={m['n']:5d} "
                  f"docs={m['n_docs']:3d} R2={_f(m['r2'])} rho={_f(m['rho'])} "
                  f"btw={_f(m['between_share'], '5.1f')}% R2w={_f(m['r2_within'])} "
                  f"rhoW={_f(m['rho_within'])}", flush=True)
        out["targets"][name] = res

    (REPORTS / "document_split_matched.json").write_text(json.dumps(out, indent=2))
    print("\nwrote reports/document_split_matched.json")


if __name__ == "__main__":
    main()
