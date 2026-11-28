#!/usr/bin/env python
"""R4b: per-compound recomputation of every E5/E5b-derived number in §3.3.

Corrects the publication-level te_docs labeling to per-compound own/other
publications, and recomputes:
  1. shares at >=0.7 and >=0.6: own-pub, other-pub, any, and the overlap
     (both) decomposition;
  2. the range-matched comparison: AUC of same-score and other-score on
     common-support 0.05-wide bins (>=20 pooled compounds in both). Each score
     is scored on its own set of targets, so the per-target values, both
     counts and the paired difference on the targets with both are saved too;
  3. within-band: mean AUC of the other-score within narrow bands of
     same-score (does other add ranking info on top of same?);
  4. the subgroup with a cross-publication >=0.6 neighbour: n, share, error
     rate vs the rest, median own-publication similarity.

Condition A, capped matched training, frozen LightGBM labels, 39 targets.
Output: reports/R4b_e5b_percompound.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.ad import fingerprint_matrix  # noqa: E402
from document_split_matched import CUT, SEED, build, seen_cell  # noqa: E402

POOLJ = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
TARGETS = sorted(POOLJ)
MIN_BIN_N = 20
N_BOOT = 2000       # target-level draws for the paired difference
BOOT_SEED = 42


def target_interval(by_target: dict) -> dict:
    """Equal-weight mean over targets with a target-level percentile bootstrap."""
    names = sorted(by_target)
    v = np.array([by_target[t] for t in names])
    rng = np.random.default_rng(BOOT_SEED)
    draws = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return {"by_target": {t: float(by_target[t]) for t in names}, "n_targets": len(names),
            "mean": float(v.mean()), "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "n_targets_below_half": int((v < 0.5).sum()), "n_boot": N_BOOT, "seed": BOOT_SEED}


def common_targets(same: dict, other: dict) -> dict:
    """The two range-matched means cover different targets. Compare them on both."""
    names = sorted(set(same) & set(other))
    d = np.array([same[t] - other[t] for t in names])
    rng = np.random.default_rng(BOOT_SEED)
    draws = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return {"same": {t: float(same[t]) for t in sorted(same)},
            "other": {t: float(other[t]) for t in sorted(other)},
            "n_same": len(same), "n_other": len(other), "n_both": len(names),
            "same_on_both": float(np.mean([same[t] for t in names])),
            "other_on_both": float(np.mean([other[t] for t in names])),
            "difference_on_both": float(d.mean()),
            "difference_ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "n_boot": N_BOOT, "seed": BOOT_SEED}


def sim_block(q, qs, ref, rs):
    inter = q.astype(np.float32) @ ref.astype(np.float32).T
    return inter / np.maximum(qs[:, None] + rs[None, :] - inter, 1e-6)


def full_sim(te_s, tr_s, chunk=200):
    qm, qs = fingerprint_matrix(te_s)
    rm, rs = fingerprint_matrix(tr_s)
    out = np.zeros((len(te_s), len(tr_s)), dtype=np.float32)
    for i in range(0, len(te_s), chunk):
        out[i:i + chunk] = sim_block(qm[i:i + chunk], qs[i:i + chunk], rm, rs)
    return out


def main():
    t0 = time.time()
    n_band_targets = 0
    n_band_cells = 0
    n_sample_targets = 0
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    per = {}
    cs_same, cs_other = {}, {}
    band_by_target = {}
    agg = {"share_own07": [], "share_other07": [], "share_any07": [], "share_both07": [],
           "share_own06": [], "share_other06": [], "share_any06": [],
           "auc_same_cs": [], "auc_other_cs": [], "within_band": [],
           "sub_n": [], "sub_share": [], "sub_err": [], "rest_err": [], "sub_med_own": []}
    # compound-weighted (pooled) accumulators for the subgroup check
    acc = {"sub_err_num": 0.0, "sub_n_den": 0, "rest_err_num": 0.0,
           "rest_n_den": 0, "err_num": 0.0, "n_den": 0}
    for t in TARGETS:
        try:
            pre, _ = build(t, CUT)
            tr, te = seen_cell(pre)
            tr = tr.sample(n=min(pm[t]["n_train"], len(tr)), random_state=SEED).reset_index(drop=True)
            te = te.reset_index(drop=True)
            pred = pd.read_csv(PROCESSED / f"panel_lgbm_{t}_seen_same.csv")
            if len(pred) != len(te):
                continue
            err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
            y = (err > 1.0).astype(int)
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            S = full_sim(te["smiles"].tolist(), tr["smiles"].tolist())
            own = te["doc_id"].to_numpy()[:, None] == tr["doc_id"].to_numpy()[None, :]
            s_own = np.where(own, S, -1.0).max(axis=1)
            s_other = np.where(own, -1.0, S).max(axis=1)
            s_any = S.max(axis=1)
            r_own, r_other, r_any = 1 - s_own, 1 - s_other, 1 - s_any

            o7, a7, b7 = s_own >= 0.7, s_other >= 0.7, s_any >= 0.7
            agg["share_own07"].append(o7.mean()); agg["share_other07"].append(a7.mean())
            agg["share_any07"].append(b7.mean()); agg["share_both07"].append((o7 & a7).mean())
            agg["share_own06"].append((s_own >= 0.6).mean()); agg["share_other06"].append((s_other >= 0.6).mean())
            agg["share_any06"].append((s_any >= 0.6).mean())

            # common-support bins (E5b's statistic: pooled AUC across common bins)
            edges = np.arange(0.0, 1.0001, 0.05)
            b_same = np.digitize(s_own, edges) - 1
            b_other = np.digitize(s_other, edges) - 1
            common = [b for b in range(len(edges) - 1)
                      if (b_same == b).sum() >= MIN_BIN_N and (b_other == b).sum() >= MIN_BIN_N]
            if common:
                m_same = np.isin(b_same, common)
                m_other = np.isin(b_other, common)
                if y[m_same].sum() >= 10 and (1 - y[m_same]).sum() >= 10:
                    agg["auc_same_cs"].append(roc_auc_score(y[m_same], r_own[m_same]))
                    cs_same[t] = agg["auc_same_cs"][-1]
                if y[m_other].sum() >= 10 and (1 - y[m_other]).sum() >= 10:
                    agg["auc_other_cs"].append(roc_auc_score(y[m_other], r_other[m_other]))
                    cs_other[t] = agg["auc_other_cs"][-1]

            # within-band (E5b's spec: 0.1-wide same-score bands, does other rank inside?)
            wb = []
            for lo in np.arange(0.0, 1.0, 0.1):
                m = (s_own >= lo) & (s_own < lo + 0.1)
                if m.sum() >= 60 and y[m].sum() >= 10 and (1 - y[m]).sum() >= 10:
                    if len(np.unique(s_other[m])) >= 5:
                        wb.append(roc_auc_score(y[m], r_other[m]))
            if wb:
                agg["within_band"].append(np.mean(wb))
                band_by_target[t] = float(np.mean(wb))
                n_band_targets += 1
                n_band_cells += len(wb)

            # subgroup: cross-pub >=0.6 neighbour
            sub = s_other >= 0.6
            if sub.sum() >= 10 and (~sub).sum() >= 10:
                n_sample_targets += 1
                agg["sub_n"].append(int(sub.sum())); agg["sub_share"].append(sub.mean())
                agg["sub_err"].append(y[sub].mean()); agg["rest_err"].append(y[~sub].mean())
                agg["sub_med_own"].append(float(np.median(s_own[sub])))
                acc["sub_err_num"] += float(y[sub].sum()); acc["sub_n_den"] += int(sub.sum())
                acc["rest_err_num"] += float(y[~sub].sum()); acc["rest_n_den"] += int((~sub).sum())
                acc["err_num"] += float(y.sum()); acc["n_den"] += int(len(y))
            per[t] = {"n": int(len(te))}
        except Exception as e:
            print(f"  skip {t}: {e}", flush=True)

    pooled = {k: float(np.mean(v)) if v else None for k, v in agg.items()}
    pooled_rates = {
        "sub_err_pooled": acc["sub_err_num"] / acc["sub_n_den"] if acc["sub_n_den"] else None,
        "rest_err_pooled": acc["rest_err_num"] / acc["rest_n_den"] if acc["rest_n_den"] else None,
        "overall_err_pooled": acc["err_num"] / acc["n_den"] if acc["n_den"] else None,
        "share_sub_pooled": acc["sub_n_den"] / acc["n_den"] if acc["n_den"] else None,
        "n_total": acc["n_den"],
        "n_band_targets": n_band_targets,
        "n_band_cells": n_band_cells,
        "n_sample_targets": n_sample_targets,
    }
    both = common_targets(cs_same, cs_other)
    if (abs(float(np.mean(list(both["same"].values()))) - pooled["auc_same_cs"]) > 1e-12
            or abs(float(np.mean(list(both["other"].values()))) - pooled["auc_other_cs"]) > 1e-12):
        raise SystemExit("control failed: per-target range-matched values against the means")
    bands = target_interval(band_by_target)
    if abs(bands["mean"] - pooled["within_band"]) > 1e-12 or bands["n_targets"] != n_band_targets:
        raise SystemExit("control failed: per-target within-band values against the mean")
    out = {"range_matched_targets": both, "within_band_targets": bands, "n_targets": len(per), "pooled": pooled, "pooled_rates": pooled_rates,
           "sub_n_total": int(np.sum(agg["sub_n"])),
           "definition": "per-compound own/other publications; condition A; capped matched training",
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R4b_e5b_percompound.json").write_text(json.dumps(out, indent=2))
    for k, v in pooled.items():
        print(f"  {k:16} {v:.3f}" if v is not None else f"  {k:16} None")
    print(f"  sub_n_total      {out['sub_n_total']}")
    print(f"wrote reports/R4b_e5b_percompound.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
