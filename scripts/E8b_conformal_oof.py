#!/usr/bin/env python
"""E8b conformal, corrected: difficulty model trained on OUT-OF-FOLD residuals.

The frozen E8b conformal score trained its
difficulty model sigma-hat on the main model's IN-SAMPLE residuals (near-zero
overfitting noise), so it failed to rank difficulty even in condition A. This
script recomputes the conformal score on the full 39-target panel with the
standard construction:

  - training split into fit (85%) / calibration (15%) as before (VAL_SEED);
  - within the fit split, 5-fold cross-validation: the main model is fit on
    four folds and predicts the held-out fifth, giving OUT-OF-FOLD absolute
    residuals for every fit-set molecule (seeded fold assignment);
  - sigma-hat (LightGBM, 500 trees) is trained on those OOF residuals;
  - calibration scores s = |res_cal| / sigma-hat(X_cal) with res_cal from the
    main model fit on the full fit split (calibration molecules are
    out-of-sample for it);
  - test score = q * sigma-hat(X_test), q = 0.9 quantile of s_cal.

Everything else (targets, cells, labels, features, threads, seeds) matches
E8b_model_scores_full.py. Only the conformal score is recomputed; the RF and
bagged-LightGBM scores are unchanged and stay in the frozen artifact.

Output: reports/E8b_conformal_oof.json
"""
from __future__ import annotations
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.features import make_features  # noqa: E402
from btkml.model import REG_PARAMS  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import (CUT, SEED, VAL_SEED, build,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)

TARGETS = ['ABL1', 'ACHE', 'AKT1', 'ALOX5', 'AURKA', 'BRAF', 'BTK', 'CDK4', 'CDK9', 'CHK1', 'COX2', 'DPP4', 'EGFR', 'ERALPHA', 'ERK2', 'FGFR1', 'FXA', 'GR', 'GSK3B', 'IGF1R', 'JAK1', 'JAK2', 'JAK3', 'KDR', 'LCK', 'MAOA', 'MAPK14', 'MET', 'MTOR', 'PDE5A', 'PIK3CA', 'PIK3CB', 'PIK3CD', 'PIM1', 'ROCK1', 'SRC', 'SYK', 'THROMBIN', 'TYK2']
N_FOLDS = 5
N_WORKERS = 10
FOLD_SEED = 4242


def features(df):
    X, _ = make_features(df, radii=(2, 3))
    return np.asarray(X)


def conformal_width_oof(train, test):
    """Normalized split-conformal with sigma-hat trained on OOF residuals."""
    Xtr, Xte = features(train), features(test)
    y = train["pchembl"].to_numpy()
    idx = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_cal = max(64, int(0.15 * len(train)))
    cal_i, fit_i = idx[:n_cal], idx[n_cal:]

    # ---- 5-fold OOF residuals on the fit split ----
    folds = np.random.default_rng(FOLD_SEED).permutation(len(fit_i))
    fold_id = np.empty(len(fit_i), dtype=int)
    for k in range(N_FOLDS):
        fold_id[folds[k::N_FOLDS]] = k
    oof_res = np.zeros(len(fit_i), dtype=float)
    params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
    params["n_jobs"] = 1
    for k in range(N_FOLDS):
        in_f = fold_id != k
        out_f = fold_id == k
        mk = lgb.LGBMRegressor(n_estimators=2000, **params)
        mk.fit(Xtr[fit_i][in_f], y[fit_i][in_f])
        oof_res[out_f] = np.abs(y[fit_i][out_f] - mk.predict(Xtr[fit_i][out_f]))

    # ---- sigma-hat on OOF residuals ----
    diff = lgb.LGBMRegressor(n_estimators=500, **params)
    diff.fit(Xtr[fit_i], oof_res)

    # ---- main model on the full fit split; calibration scores ----
    main = lgb.LGBMRegressor(n_estimators=2000, **params)
    main.fit(Xtr[fit_i], y[fit_i])
    res_cal = np.abs(y[cal_i] - main.predict(Xtr[cal_i]))
    sig_cal = np.maximum(diff.predict(Xtr[cal_i]), 0.1)
    s_cal = res_cal / sig_cal
    q = float(np.quantile(s_cal, 0.9))
    sig_te = np.maximum(diff.predict(Xte), 0.1)
    return q * sig_te


def process_target(name):
    try:
        pre, fut = build(name, CUT)
    except Exception as e:
        print(f"  skip {name}: {e}", flush=True)
        return None
    tr_a, te_a = seen_cell(pre)
    tr_b, te_b = unseen_cell(pre)
    tr_c, te_c = future_cell(pre, fut)
    n_match = min(len(tr_a), len(tr_b), len(tr_c), 3000)
    per = {}
    for cell, tr, te in [("A", tr_a, te_a), ("B", tr_b, te_b), ("C", tr_c, te_c)]:
        trn = tr.sample(n=min(n_match, len(tr)), random_state=SEED)
        pred_p = PROCESSED / f"panel_lgbm_{name}_{'seen_same' if cell=='A' else 'unseen_same' if cell=='B' else 'unseen_future'}.csv"
        pred = pd.read_csv(pred_p)
        err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
        y = err > 1.0
        if y.sum() < 5 or (~y).sum() < 5 or len(pred) != len(te):
            print(f"  skip {name} {cell}: label alignment", flush=True)
            per[cell] = None
            continue
        try:
            s = conformal_width_oof(trn, te)
        except Exception as e:
            print(f"    conformal failed {name} {cell}: {e}")
            per[cell] = None
            continue
        if len(s) != len(y):
            per[cell] = None
            continue
        per[cell] = float(roc_auc_score(y, s)) if y.sum() >= 5 and (~y).sum() >= 5 else None
        print(f"  {name:8} {cell}: conformal_oof={per[cell]:.3f}", flush=True)
    return per


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        results = list(ex.map(process_target, TARGETS))
    per = {n: r for n, r in zip(TARGETS, results) if r is not None}

    pooled = {c: float(np.mean([per[t][c] for t in per if per[t].get(c) is not None]))
              for c in ("A", "B", "C")}
    d = [per[t]["B"] - per[t]["A"] for t in per
         if per[t].get("A") is not None and per[t].get("B") is not None]
    rng = np.random.default_rng(42)
    draws = [float(np.mean(np.array(d)[rng.integers(0, len(d), len(d))])) for _ in range(2000)]
    drop = {"mean": float(np.mean(d)),
            "ci": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]}

    out = {"targets": list(per.keys()), "per_target": per,
           "pooled": pooled, "drop_AB": drop,
           "construction": "5-fold OOF residuals for sigma-hat; q=0.9; all else as E8b_full",
           "n_workers": N_WORKERS, "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E8b_conformal_oof.json").write_text(json.dumps(out, indent=2))
    print(f"\npooled conformal(OOF) A/B/C: {pooled['A']:.3f} / {pooled['B']:.3f} / {pooled['C']:.3f}")
    print(f"A->B drop: {drop['mean']:+.3f} [{drop['ci'][0]:+.3f}, {drop['ci'][1]:+.3f}]")
    print(f"wrote reports/E8b_conformal_oof.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
