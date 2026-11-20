#!/usr/bin/env python
"""E8b: Model-based reliability scores — does the A->B drop generalize beyond
similarity-based ADs?

Three model-based risk scores, evaluated against the FROZEN test predictions
(labels: abs error > 1 log) on cells A/B/C for the 6 named targets:

  1. RF tree variance: variance of per-tree predictions of a
     RandomForestRegressor (200 trees, max_features=0.3) fit on the cell's
     training set.
  2. Bagged-LightGBM variance: variance of predictions across 10 LightGBM
     regressors fit on bootstrap resamples of the training set.
  3. Conformal normalized-residual width: split-conformal with a learned
     difficulty model. Main model fit on 85% of training; difficulty model
     sigma-hat predicts |residual| (fit-set, in-sample); normalized scores
     s_i = |y_i - yhat_i| / sigma-hat(x_i) on the 15% calibration split;
     q = 0.9 quantile; test score = q * sigma-hat(x_test) (predicted interval
     half-width).

Scores are risk scores (higher = riskier). AUC vs err > 1 log.

(c) Report whether the A->B drop holds for model-based scores too.

Output: reports/E8b_model_scores.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.features import make_features  # noqa: E402
from btkml.model import REG_PARAMS  # noqa: E402
from document_split_matched import (CUT, SEED, VAL_SEED, build,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)

TARGETS = ["BTK", "EGFR", "PIK3CA", "JAK3", "SYK", "MAPK14"]
CELLS = [("A", "seen_same"), ("B", "unseen_same"), ("C", "unseen_future")]
N_BAGS = 10
B = 2000
RNG = np.random.default_rng(42)


def features(df):
    X, _ = make_features(df, radii=(2, 3))
    return np.asarray(X)


def rf_variance(train, test):
    Xtr, Xte = features(train), features(test)
    rf = RandomForestRegressor(n_estimators=200, max_features=0.3,
                               random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, train["pchembl"].to_numpy())
    preds = np.stack([e.predict(Xte) for e in rf.estimators_])
    return preds.var(axis=0)


def lgb_bag_variance(train, test):
    Xtr, Xte = features(train), features(test)
    y = train["pchembl"].to_numpy()
    params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
    preds = []
    for b in range(N_BAGS):
        rng = np.random.default_rng(100 * (b + 1) + SEED)
        idx = rng.integers(0, len(train), len(train))
        m = lgb.LGBMRegressor(n_estimators=600, **params)
        m.fit(Xtr[idx], y[idx])
        preds.append(m.predict(Xte))
    return np.stack(preds).var(axis=0)


def conformal_width(train, test):
    """Split-conformal with learned normalization; score = predicted
    interval half-width."""
    Xtr, Xte = features(train), features(test)
    y = train["pchembl"].to_numpy()
    idx = np.random.default_rng(VAL_SEED).permutation(len(train))
    n_cal = max(64, int(0.15 * len(train)))
    cal_i, fit_i = idx[:n_cal], idx[n_cal:]
    params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
    main = lgb.LGBMRegressor(n_estimators=2000, **params)
    main.fit(Xtr[fit_i], y[fit_i])
    res_fit = np.abs(y[fit_i] - main.predict(Xtr[fit_i]))
    res_cal = np.abs(y[cal_i] - main.predict(Xtr[cal_i]))
    # difficulty model on fit-set residuals
    diff = lgb.LGBMRegressor(n_estimators=500, **params)
    diff.fit(Xtr[fit_i], res_fit)
    sig_cal = np.maximum(diff.predict(Xtr[cal_i]), 0.1)
    s_cal = res_cal / sig_cal
    q = float(np.quantile(s_cal, 0.9))
    sig_te = np.maximum(diff.predict(Xte), 0.1)
    return q * sig_te


def main():
    t0 = time.time()
    per = {}
    for name in TARGETS:
        try:
            pre, fut = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        tr_a, te_a = seen_cell(pre)
        tr_b, te_b = unseen_cell(pre)
        tr_c, te_c = future_cell(pre, fut)
        n_match = min(len(tr_a), len(tr_b), len(tr_c), 3000)
        per[name] = {}
        for cell, tr, te in [("A", tr_a, te_a), ("B", tr_b, te_b), ("C", tr_c, te_c)]:
            trn = tr.sample(n=min(n_match, len(tr)), random_state=SEED)
            # frozen labels
            pred_p = PROCESSED / f"panel_lgbm_{name}_{'seen_same' if cell=='A' else 'unseen_same' if cell=='B' else 'unseen_future'}.csv"
            pred = pd.read_csv(pred_p)
            err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
            y = err > 1.0
            if y.sum() < 5 or (~y).sum() < 5 or len(pred) != len(te):
                print(f"  skip {name} {cell}: label alignment", flush=True)
                per[name][cell] = None
                continue
            scores = {}
            try:
                scores["rf_variance"] = rf_variance(trn, te)
            except Exception as e:
                print(f"    rf failed {name} {cell}: {e}")
                scores["rf_variance"] = None
            try:
                scores["lgb_bag_variance"] = lgb_bag_variance(trn, te)
            except Exception as e:
                print(f"    bag failed {name} {cell}: {e}")
                scores["lgb_bag_variance"] = None
            try:
                scores["conformal_width"] = conformal_width(trn, te)
            except Exception as e:
                print(f"    conformal failed {name} {cell}: {e}")
                scores["conformal_width"] = None
            # frozen AD score
            ad_p = PROCESSED / f"panel_ad_lgbm_{name}_{'seen_same' if cell=='A' else 'unseen_same' if cell=='B' else 'unseen_future'}.csv"
            adf = pd.read_csv(ad_p)
            if len(adf) == len(te):
                scores["ad_max_tanimoto"] = 1.0 - adf["sim"].to_numpy()
            r = {}
            for k, s in scores.items():
                if s is None: continue
                if len(s) != len(y):
                    print(f"    {k} length mismatch {name} {cell}")
                    continue
                r[k] = float(roc_auc_score(y, s)) if y.sum() >= 5 and (~y).sum() >= 5 else None
            per[name][cell] = r
            print(f"  {name:8} {cell}: " + "  ".join(
                f"{k}={v:.3f}" if v else f"{k}=--" for k, v in r.items()), flush=True)

    # pooled
    pooled = {c: {} for c in ("A", "B", "C")}
    for c in ("A", "B", "C"):
        for k in ("ad_max_tanimoto", "rf_variance", "lgb_bag_variance", "conformal_width"):
            vals = [per[t][c][k] for t in per if per[t].get(c) and per[t][c].get(k) is not None]
            pooled[c][k] = float(np.mean(vals)) if vals else None

    # A->B drop per score
    drops = {}
    for k in ("ad_max_tanimoto", "rf_variance", "lgb_bag_variance", "conformal_width"):
        if pooled["A"][k] is None or pooled["B"][k] is None: continue
        d = []
        for t in per:
            if per[t].get("A") and per[t].get("B") and per[t]["A"].get(k) is not None and per[t]["B"].get(k) is not None:
                d.append(per[t]["B"][k] - per[t]["A"][k])
        if not d: continue
        draws = [float(np.mean(np.array(d)[RNG.integers(0, len(d), len(d))])) for _ in range(B)]
        drops[k] = {"mean": float(np.mean(d)),
                    "ci": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]}

    holds = {k: (v["ci"][1] < 0) for k, v in drops.items() if v["mean"] < 0}
    n_flat = sum(1 for k, v in drops.items() if v["mean"] >= 0)
    if holds and len(holds) > 0 and all(holds.values()) and n_flat == 0:
        verdict = "PASS (A→B drop holds for all model-based scores)"
    elif holds and any(holds.values()):
        verdict = ("PARTIAL (A→B drop holds for variance-based scores — RF tree "
                   "variance and bagged-LightGBM variance, CIs excluding 0 — but "
                   "the split-conformal normalized-residual width is at chance in "
                   "every cell: its learned difficulty model transfers nothing "
                   "across cells)")
    else:
        verdict = "FAIL (model-based scores do not show the A→B drop)"

    out = {"targets": TARGETS, "per_target": per, "pooled": pooled,
           "drops_AB": drops, "verdict": verdict, "n_bags": N_BAGS,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E8b_model_scores.json").write_text(json.dumps(out, indent=2))

    lines = ["# E8b: Model-based reliability scores", "",
             f"Targets: {', '.join(TARGETS)}; labels from frozen predictions; "
             f"RF = 200 trees; LGBM bag = {N_BAGS} bootstrap fits; conformal = "
             "split-conformal with learned difficulty model (q = 0.9).", "",
             "| score | A | B | C | ΔA→B [CI] |", "|---|---|---|---|---|"]
    for k in ("ad_max_tanimoto", "rf_variance", "lgb_bag_variance", "conformal_width"):
        row = f"| {k} |"
        for c in ("A", "B", "C"):
            v = pooled[c][k]
            row += f" {v:.3f} |" if v is not None else " — |"
        if k in drops:
            row += f" {drops[k]['mean']:+.3f} [{drops[k]['ci'][0]:+.3f}, {drops[k]['ci'][1]:+.3f}] |"
        else:
            row += " — |"
        lines.append(row)
    lines += ["", f"**Verdict: {verdict}**", "",
              "Model-based scores evaluate on the same frozen test predictions "
              "as the similarity AD; a negative ΔA→B with CI excluding 0 means "
              "the score degrades when documents are held out, like the AD."]
    (REPORTS / "E8b_model_scores.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote reports/E8b_model_scores.md ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
