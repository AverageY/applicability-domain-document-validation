#!/usr/bin/env python
"""Pooled applicability-domain AUC over the panel.

Per target and cell, document-bootstrap the AUC for detecting >1-log errors from
1 - max Tanimoto. Then pool across targets with a hierarchical bootstrap
(resample targets, then one of that target's document replicates).

Two summaries are reported:
  * mean AUC per cell across targets;
  * mean paired Delta AUC (seen - unseen, unseen - future, seen - future) inside
    target, which removes between-target differences in error base rate.

Output: reports/panel_ad_pool_{model}.json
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

from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
PAIRS = [("seen_same", "unseen_same"), ("unseen_same", "unseen_future"),
         ("seen_same", "unseen_future")]
B = 1000
SEED = 42


def auc_draws(df: pd.DataFrame) -> np.ndarray:
    """Document-resampling draws of AUC for >1-log errors."""
    docs = df["doc_id"].unique()
    groups = {d: g for d, g in df.groupby("doc_id")}
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(B):
        pick = rng.choice(docs, size=len(docs), replace=True)
        s = pd.concat([groups[d] for d in pick], ignore_index=True)
        y = s["err"].to_numpy() > 1.0
        if y.all() or (~y).all():
            continue
        out.append(roc_auc_score(y, 1.0 - s["sim"].to_numpy()))
    a = np.asarray(out)
    if len(a) == 0:
        return a
    # keep every replicate array the same length so targets can be stacked
    rng = np.random.default_rng(SEED + 1)
    return a[rng.integers(0, len(a), size=B)]


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    args = ap.parse_args()

    ad = json.loads((REPORTS / f"panel_ad_{args.model}.json").read_text())
    per_target, draws, comp = {}, {}, {}
    for target, cells in sorted(ad["targets"].items()):
        per_target[target] = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_ad_{args.model}_{target}_{cell}.csv"
            if not p.exists():
                per_target = {k: v for k, v in per_target.items() if k != target}
                break
            df = pd.read_csv(p)
            comp[(target, cell)] = ((df["err"] > 1.0).to_numpy(),
                                    1.0 - df["sim"].to_numpy())
            d = auc_draws(df)
            if len(d) < 100:
                per_target = {k: v for k, v in per_target.items() if k != target}
                break
            draws[f"{target}|{cell}"] = d
            per_target[target][cell] = {"auc": float(roc_auc_score(
                df["err"] > 1.0, 1.0 - df["sim"])), "ci": ci(d), "n": int(len(df)),
                "n_docs": int(df["doc_id"].nunique())}
        else:
            continue
    names = sorted(per_target)
    rng = np.random.default_rng(SEED)
    out = {"model": args.model, "targets": per_target, "pooled": {}}

    def hier(arrays: list[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
        """Hierarchical bootstrap: resample targets, then one document replicate.

        AUDIT C6 fix (2026-11-19): with weights, the resampled statistic is the
        weighted mean across picked targets. The pooled output now reports the
        equal-target, n-weighted, and compound-pooled estimates side by side,
        because the B->C delta is weighting-sensitive (equal-target only)."""
        k = len(arrays)
        M = np.vstack(arrays)
        wts = np.ones(k) if weights is None else np.asarray(weights, float)
        d = np.empty(B)
        for i in range(B):
            picks = rng.integers(0, k, size=k)
            cols = rng.integers(0, M.shape[1], size=k)
            vals = M[picks, cols]
            ww = wts[picks]
            d[i] = (ww * vals).sum() / ww.sum()
        return d

    for cell in CELLS:
        arrs = [draws[f"{t}|{cell}"] for t in names]
        mean = float(np.mean([per_target[t][cell]["auc"] for t in names]))
        hb = hier(arrs)
        ns = np.array([per_target[t][cell]["n"] for t in names], float)
        pts = np.array([per_target[t][cell]["auc"] for t in names])
        hb_w = hier(arrs, ns)
        ys = np.concatenate([comp[(t, cell)][0] for t in names])
        ss = np.concatenate([comp[(t, cell)][1] for t in names])
        out["pooled"][cell] = {
            "n_targets": len(names), "mean_auc": mean,
            "cluster_ci": ci(hb), "cluster_mean": float(hb.mean()),
            "mean_auc_nweighted": float(np.average(pts, weights=ns)),
            "nweighted_ci": ci(hb_w),
            "compound_pooled_auc": float(roc_auc_score(ys, ss)),
            "n_below_chance": int(sum(per_target[t][cell]["auc"] < 0.5 for t in names)),
        }
        print(f"{cell:14} mean AUC={mean:.3f} CI={ci(hb)} | n-weighted "
              f"{out['pooled'][cell]['mean_auc_nweighted']:.3f} CI={ci(hb_w)} | "
              f"compound-pooled {out['pooled'][cell]['compound_pooled_auc']:.3f} "
              f"| below 0.5: {out['pooled'][cell]['n_below_chance']}/{len(names)}")

    for a, b in PAIRS:
        arrs = [draws[f"{t}|{a}"] - draws[f"{t}|{b}"] for t in names]
        points = np.array([per_target[t][a]["auc"] - per_target[t][b]["auc"] for t in names])
        hb = hier(arrs)
        wts = np.array([0.5 * (per_target[t][a]["n"] + per_target[t][b]["n"])
                        for t in names], float)
        hb_w = hier(arrs, wts)
        out["pooled"][f"{a}_minus_{b}"] = {
            "mean_delta": float(points.mean()),
            "cluster_ci": ci(hb), "n_negative": int((points < 0).sum()),
            "mean_delta_nweighted": float(np.average(points, weights=wts)),
            "nweighted_ci": ci(hb_w),
            "compound_pooled_delta": float(
                out["pooled"][a]["compound_pooled_auc"]
                - out["pooled"][b]["compound_pooled_auc"]),
            "n_targets": len(names),
            "per_target": dict(zip(names, points.round(4).tolist())),
        }
        print(f"Delta {a} - {b}: {points.mean():+.3f} {ci(hb)} | n-weighted "
              f"{np.average(points, weights=wts):+.3f} {ci(hb_w)} | compound "
              f"{out['pooled'][f'{a}_minus_{b}']['compound_pooled_delta']:+.3f} "
              f"| negative={int((points < 0).sum())}/{len(names)}")

    path = REPORTS / f"panel_ad_pool_{args.model}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
