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
# Two baselines. "r2_centered" centres labels as well, so its total sum of
# squares is taken inside publications: it compares the corrected model with each
# publication's own mean label. "r2_centered_target_baseline" keeps the same
# residuals and uses the target's test-set mean, the same baseline as "r2_raw"
# and as R2 everywhere else in the paper. "r2_publication_mean_only" is the R2,
# on that second baseline, of predicting every molecule by its publication's mean
# label with no model at all.
N_BOOT = 2000        # target-level draws for the paired drops against condition A
BOOT_SEED = 42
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
    auc_by_cell = {}
    # Condition A gets the same treatment, so that B and C can be compared with it
    # like for like. It is saved beside "cells", which keeps B and C only.
    for cell in CELLS + ["seen_same"]:
        rows_raw, rows_cen, aucs_raw, aucs_cen = [], [], [], []
        pool_s, pool_raw, pool_cen = [], [], []
        rows_tb, rows_pm = [], []
        by_target = {}
        auc_by_cell[cell] = {"raw": {}, "cen": {}}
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
                    auc_by_cell[cell][name][t] = float(bag[-1])
            rows_raw.append(r2(d["pchembl"], d["pred"]))
            rows_cen.append(r2(lab_c, pre_c))
            by_target[t] = {"r2": rows_cen[-1], "n_molecules": int(len(d)),
                            "n_publications": int(d["doc_id"].nunique())}
            y_all = d["pchembl"].to_numpy(float)
            ss_tot = float(((y_all - y_all.mean()) ** 2).sum())
            tb = 1.0 - float(((lab_c - pre_c) ** 2).sum()) / ss_tot
            share_within = float((lab_c ** 2).sum()) / ss_tot
            # Control 1: the same number from an explicit corrected predictor.
            corrected = (d["pred"] + g["pchembl"].transform("mean")
                         - g["pred"].transform("mean"))
            if abs(r2(y_all, corrected) - tb) > 1e-9:
                raise SystemExit(f"control failed: corrected predictor, {t} {cell}")
            # Control 2: the algebraic link between the two baselines.
            if abs((1.0 - tb) - (1.0 - rows_cen[-1]) * share_within) > 1e-9:
                raise SystemExit(f"control failed: baseline identity, {t} {cell}")
            pm = r2(y_all, g["pchembl"].transform("mean"))
            if abs(pm - (1.0 - share_within)) > 1e-9:
                raise SystemExit(f"control failed: publication-mean R2, {t} {cell}")
            rows_tb.append(tb)
            rows_pm.append(pm)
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
        # The mean of r2_centered is sensitive to single targets, so the median,
        # the count above zero and the two lowest targets are saved beside it.
        lowest = sorted(by_target, key=lambda t: by_target[t]["r2"])[:2]
        rest = [v["r2"] for t, v in by_target.items() if t not in lowest]
        out[cell] = {
            "n_targets": len(rows_raw),
            "compound_pooled": pooled,
            "auc_raw": float(np.mean(aucs_raw)) if aucs_raw else None,
            "auc_centered": float(np.mean(aucs_cen)) if aucs_cen else None,
            "r2_raw": float(np.mean(rows_raw)) if rows_raw else None,
            "r2_centered": float(np.mean(rows_cen)) if rows_cen else None,
            "r2_centered_target_baseline": float(np.mean(rows_tb)) if rows_tb else None,
            "r2_centered_target_baseline_median": float(np.median(rows_tb)) if rows_tb else None,
            "n_targets_r2_centered_target_baseline_ge0": int(sum(v >= 0 for v in rows_tb)),
            "r2_publication_mean_only": float(np.mean(rows_pm)) if rows_pm else None,
            "r2_centered_median": float(np.median(rows_cen)) if rows_cen else None,
            "n_targets_r2_centered_above0": int(sum(v > 0 for v in rows_cen)),
            "r2_centered_two_lowest": lowest,
            "r2_centered_mean_without_two_lowest": float(np.mean(rest)) if rest else None,
            "r2_centered_by_target": by_target,
        }

    condition_a = out.pop("seen_same")

    def paired(later: str, kind: str) -> dict:
        """Condition A minus a later condition, target by target, on the filtered molecules."""
        a, b = auc_by_cell["seen_same"][kind], auc_by_cell[later][kind]
        names = sorted(set(a) & set(b))
        d = np.array([a[t] - b[t] for t in names])
        rng = np.random.default_rng(BOOT_SEED)
        draws = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
        return {"n_targets": len(d), "mean": float(d.mean()),
                "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}

    drops = {step: {"offsets_kept": paired(cell, "raw"), "offsets_removed": paired(cell, "cen")}
             for step, cell in (("A_to_B", "unseen_same"), ("A_to_C", "unseen_future"))}

    res = {
        "definition": "oracle within-publication centering of BOTH labels and "
                      "predictions; equal-weight target means; publications with "
                      f"at least {args.min_per_doc} test compounds",
        "model": args.model, "err_threshold_log": ERR_THR,
        "min_per_doc": args.min_per_doc,
        "cells": out, "condition_A": condition_a, "paired_drops": drops,
        "n_boot": N_BOOT, "seed": BOOT_SEED, "n_skipped_misaligned": len(skipped),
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
    md += ["", "## R2 on the target's test-set mean, the baseline of the raw column", "",
           "R2 centered above uses each publication's own mean as the baseline, so it "
           "cannot be compared with R2 raw. The columns below can.", "",
           "| cell | R2 raw | R2 offset-corrected, mean | median | targets >= 0 | "
           "R2 of publication means alone |", "|---|---|---|---|---|---|"]
    for c, v in out.items():
        md.append(f"| {c} | {v['r2_raw']:.3f} | {v['r2_centered_target_baseline']:.3f} "
                  f"| {v['r2_centered_target_baseline_median']:.3f} "
                  f"| {v['n_targets_r2_centered_target_baseline_ge0']} of {v['n_targets']} "
                  f"| {v['r2_publication_mean_only']:.3f} |")
    md += ["", "## R2 centered (each publication's own mean as the baseline), by target", "",
           "| cell | mean | median | targets above 0 | two lowest (publications) "
           "| mean without them |", "|---|---|---|---|---|---|"]
    for c, v in out.items():
        low = ", ".join(f"{t} {v['r2_centered_by_target'][t]['r2']:.2f} "
                        f"({v['r2_centered_by_target'][t]['n_publications']})"
                        for t in v["r2_centered_two_lowest"])
        md.append(f"| {c} | {v['r2_centered']:.3f} | {v['r2_centered_median']:.3f} "
                  f"| {v['n_targets_r2_centered_above0']} of {v['n_targets']} | {low} "
                  f"| {v['r2_centered_mean_without_two_lowest']:.3f} |")
    md += ["", "## Condition A treated the same way, and paired drops from A (same filtered molecules)", "",
           f"Condition A, AD AUC: offsets kept {condition_a['auc_raw']:.3f}, removed {condition_a['auc_centered']:.3f}.", "",
           "| step | offsets kept | offsets removed |", "|---|---|---|"]
    for step, v in drops.items():
        cell_ = lambda x: f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
        md.append(f"| {step.replace('_', ' ')} | {cell_(v['offsets_kept'])} | {cell_(v['offsets_removed'])} |")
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
