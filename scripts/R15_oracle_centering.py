#!/usr/bin/env python
"""R15: oracle within-publication centering diagnostic (manuscript section 3.6).

QUESTION. Does the AD collapse under publication holdout because each held-out
paper carries an unknown assay offset? If so, deleting that offset should
restore the AD.

DESIGN. Inside each held-out publication, subtract that publication's own mean
from BOTH the labels and the predictions. Any constant per-publication offset
is removed exactly. This is an ORACLE: it uses the held-out publication's own
mean, which a practitioner would never have. It is a diagnostic, not a method,
and it is an upper bound on what removing offsets could ever buy.

READING IT. The model R2 is the positive control. If R2 improves, the offsets
were real and the manipulation bit. If the AD AUC then stays flat, the offsets
are not what breaks the AD.

Restricted to publications contributing at least MIN_PER_DOC test compounds,
because a publication with one compound is centered to exactly zero error and
carries no information.

Reads frozen data/processed/panel_{lgbm,ad_lgbm}_*.csv. No refitting.
Writes reports/R15_oracle_centering.json and .md

Tier 1: offline, from frozen artifacts.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["unseen_same", "unseen_future"]
MIN_PER_DOC = 5  # matches section 3.6's "at least five compounds" restriction
ERR_THR = 1.0


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def load(target, cell, model="lgbm"):
    p_main = PROCESSED / f"panel_{model}_{target}_{cell}.csv"
    p_ad = PROCESSED / f"panel_ad_{model}_{target}_{cell}.csv"
    if not (p_main.exists() and p_ad.exists()):
        return None
    m = pd.read_csv(p_main, usecols=["doc_id", "pchembl", "pred"])
    a = pd.read_csv(p_ad, usecols=["doc_id", "sim", "err"])
    if len(m) != len(a) or not (m["doc_id"].fillna("") == a["doc_id"].fillna("")).all():
        return None  # row alignment not guaranteed, skip rather than guess
    m["sim"] = a["sim"].to_numpy()
    return m.dropna(subset=["doc_id", "pchembl", "pred", "sim"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--min-per-doc", type=int, default=MIN_PER_DOC)
    args = ap.parse_args()

    targets = sorted({p.name.split(f"panel_ad_{args.model}_")[1].rsplit("_seen_same")[0]
                      for p in PROCESSED.glob(f"panel_ad_{args.model}_*_seen_same.csv")})

    out, skipped = {}, []
    for cell in CELLS:
        rows_raw, rows_cen, aucs_raw, aucs_cen = [], [], [], []
        pool_s, pool_raw, pool_cen = [], [], []
        for t in targets:
            d = load(t, cell, args.model)
            if d is None:
                skipped.append((t, cell))
                continue
            # keep only publications with enough test compounds to center
            keep = d.groupby("doc_id")["pchembl"].transform("size") >= args.min_per_doc
            d = d[keep]
            if len(d) < 20:
                continue
            g = d.groupby("doc_id")
            lab_c = d["pchembl"] - g["pchembl"].transform("mean")
            pre_c = d["pred"] - g["pred"].transform("mean")
            err_raw = (d["pchembl"] - d["pred"]).abs().to_numpy()
            err_cen = (lab_c - pre_c).abs().to_numpy()
            for name, err, bag in (("raw", err_raw, aucs_raw), ("cen", err_cen, aucs_cen)):
                y = err > ERR_THR
                if y.any() and (~y).any():
                    bag.append(roc_auc_score(y, 1.0 - d["sim"].to_numpy()))
            rows_raw.append(r2(d["pchembl"], d["pred"]))
            rows_cen.append(r2(lab_c, pre_c))
            pool_s.append(1.0 - d["sim"].to_numpy())
            pool_raw.append(err_raw)
            pool_cen.append(err_cen)
        # The equal-target and compound-pooled schemes can disagree in DIRECTION
        # here, so both are reported. The robust claim is that neither restores
        # the AD to its condition-A level.
        pooled = {}
        if pool_s:
            S = np.concatenate(pool_s)
            pooled = {
                "auc_raw": float(roc_auc_score(np.concatenate(pool_raw) > ERR_THR, S)),
                "auc_centered": float(roc_auc_score(np.concatenate(pool_cen) > ERR_THR, S)),
                "n_compounds": int(len(S)),
            }
        out[cell] = {
            "n_targets": len(rows_raw),
            "compound_pooled": pooled,
            "auc_raw": float(np.mean(aucs_raw)) if aucs_raw else None,
            "auc_centered": float(np.mean(aucs_cen)) if aucs_cen else None,
            "r2_raw": float(np.mean(rows_raw)) if rows_raw else None,
            "r2_centered": float(np.mean(rows_cen)) if rows_cen else None,
        }

    res = {
        "definition": "oracle within-publication centering of BOTH labels and "
                      "predictions; equal-weight target means; publications with "
                      f"at least {args.min_per_doc} test compounds",
        "model": args.model, "err_threshold_log": ERR_THR,
        "min_per_doc": args.min_per_doc,
        "cells": out, "n_skipped_misaligned": len(skipped),
        "reading": "R2 is the positive control. R2 improving with AUC flat means "
                   "publication offsets are real but are not what breaks the AD.",
    }
    (REPORTS / "R15_oracle_centering.json").write_text(json.dumps(res, indent=2))

    md = ["# R15. Oracle within-publication centering", "",
          "| cell | targets | AD AUC raw | AD AUC centered | R2 raw | R2 centered |",
          "|---|---|---|---|---|---|"]
    for c, v in out.items():
        f = lambda x: f"{x:.3f}" if isinstance(x, float) else "-"
        md.append(f"| {c} | {v['n_targets']} | {f(v['auc_raw'])} | {f(v['auc_centered'])} "
                  f"| {f(v['r2_raw'])} | {f(v['r2_centered'])} |")
    (REPORTS / "R15_oracle_centering.md").write_text("\n".join(md) + "\n")

    for c, v in out.items():
        pl = v.get("compound_pooled") or {}
        print(f"{c}: n={v['n_targets']}  equal-target AUC {v['auc_raw']:.3f} -> "
              f"{v['auc_centered']:.3f}   compound-pooled "
              f"{pl.get('auc_raw', float('nan')):.3f} -> {pl.get('auc_centered', float('nan')):.3f}"
              f"   R2 {v['r2_raw']:.3f} -> {v['r2_centered']:.3f}")
    if skipped:
        print(f"skipped (row misalignment): {len(skipped)}")
    print("wrote reports/R15_oracle_centering.{json,md}")


if __name__ == "__main__":
    main()
