#!/usr/bin/env python
"""Decompose temporal error into between-document and within-document components.

For each target and panel (clean WT-biochemical / raw all-assay ChEMBL), assign
each test compound to a document (`doc_id`) and an assay (`assay_id`) using three
strategies:
  modal     - document with the most measurements for that compound (primary)
  earliest  - document with the earliest year
  closest   - document whose mean pIC50 is closest to the compound's label

For each assignment report:
  * between-document share of MSE
        sum_d n_d * mean_err_d^2 / sum_i err_i^2
  * within-document R^2 (y and pred centred per document)
  * n-weighted mean within-document Spearman
  * between-document share of the residual left by a per-year mean correction
  * between/within split of the pooled R^2 (sst_between share, r2_between)

Documents with n_d >= 10 are used for the within-document metrics; coverage is
reported.  Also computed at n_d >= 5 as a sensitivity check.

Outputs:
  reports/document_decomposition.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import assay_control as ac  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402

TARGETS = ["BTK", "EGFR", "PIK3CA", "JAK3", "MAPK14", "ABL1", "AURKA"]
PANELS = {
    "clean": {"rung": "eq_valid_conf9_biochem_wt", "suffix": "chembl_clean_wt_biochem"},
    "raw": {"rung": "all", "suffix": "chembl_all"},
    "in_time": {"rung": "eq_valid_conf9_biochem_wt",
                "path": "in_time_control_predictions_{name}.csv"},
}
UNITS = ["doc_id", "assay_id"]
ASSIGNMENTS = ["modal", "earliest", "closest"]
MIN_N = 10
MIN_N_SENS = 5


def modal(series: pd.Series) -> str:
    vc = series.value_counts()
    return vc.index[0] if len(vc) else ""


def assign(sub: pd.DataFrame, pred: pd.DataFrame, unit: str, strategy: str) -> pd.Series:
    if strategy == "modal":
        return sub.groupby("inchikey")[unit].agg(modal)
    if strategy == "earliest":
        return sub.sort_values(["year", unit]).groupby("inchikey")[unit].first()
    if strategy == "closest":
        docmean = (sub.groupby(["inchikey", unit])["pchembl_calc"].mean()
                   .reset_index())
        label = pred.set_index("inchikey")["pchembl"]
        docmean["dist"] = (docmean["pchembl_calc"]
                           - docmean["inchikey"].map(label)).abs()
        idx = docmean.groupby("inchikey")["dist"].idxmin()
        return docmean.loc[idx].set_index("inchikey")[unit]
    raise ValueError(strategy)


def decompose(df: pd.DataFrame, unit: str, min_n: int = MIN_N) -> dict:
    y = df["pchembl"].to_numpy()
    p = df["pred"].to_numpy()
    err = p - y
    mse = float(np.mean(err ** 2))
    r2 = float(1 - mse / np.var(y))
    rho = float(spearmanr(y, p).statistic)

    sizes = df.groupby(unit)["pred"].size()
    keep = df[unit].map(sizes) >= min_n
    d = df[keep].copy()
    if len(d) < 30 or d[unit].nunique() < 3:
        return {"n_test": int(len(df)), "n_used": int(len(d)),
                "skip": "too few in large groups"}

    d["err"] = d["pred"] - d["pchembl"]
    g = d.groupby(unit)
    n = g["pred"].size()
    mean_err = g["err"].mean()
    between_ms = float((n * mean_err ** 2).sum())
    within_ms = float(g["err"].apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    total_ms = between_ms + within_ms

    ybar = g["pchembl"].transform("mean")
    pbar = g["pred"].transform("mean")
    yc = d["pchembl"] - ybar
    pc = d["pred"] - pbar
    r2_within = float(1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum())

    grand = d["pchembl"].mean()
    sst_between = float((n * (g["pchembl"].mean() - grand) ** 2).sum())
    sst_total = float(((d["pchembl"] - grand) ** 2).sum())
    sse_between = between_ms
    r2_between = float(1 - sse_between / sst_between) if sst_between > 0 else float("nan")

    rhos, weights = [], []
    for _, gg in g:
        if gg["pchembl"].nunique() < 3 or gg["pred"].nunique() < 3:
            continue
        r = spearmanr(gg["pchembl"], gg["pred"]).statistic
        if not np.isnan(r):
            rhos.append(r)
            weights.append(len(gg))
    rho_within = float(np.average(rhos, weights=weights)) if rhos else float("nan")

    # paper-level compression: uncoupled SD ratio and slope of predicted on true paper means
    mt = g["pchembl"].mean()
    mp = g["pred"].mean()
    nd = g["pred"].size()
    sd_true = float(mt.std())
    sd_pred = float(mp.std())
    sd_ratio = float(sd_pred / sd_true) if sd_true > 0 else float("nan")
    if len(mt) > 2 and mt.std() > 0:
        slope = float(np.polyfit(mt, mp, 1)[0])
        r_paper = float(pearsonr(mt, mp).statistic)
        r_error = float(pearsonr(mt, mp - mt).statistic)
    else:
        slope = r_paper = r_error = float("nan")

    rng = np.random.default_rng(12345)
    ratios, slopes = [], []
    mtv, mpv = mt.to_numpy(), mp.to_numpy()
    for _ in range(2000):
        idx = rng.integers(0, len(mtv), len(mtv))
        a, b = mtv[idx], mpv[idx]
        if np.std(a) > 0:
            ratios.append(np.std(b) / np.std(a))
            slopes.append(np.polyfit(a, b, 1)[0])
    sd_ratio_ci = ([float(np.percentile(ratios, 2.5)),
                    float(np.percentile(ratios, 97.5))] if ratios else [float("nan")] * 2)
    slope_ci = ([float(np.percentile(slopes, 2.5)),
                 float(np.percentile(slopes, 97.5))] if slopes else [float("nan")] * 2)
    docs = [
        {"doc_id": str(k), "n": int(nd.loc[k]),
         "true_mean": float(mt.loc[k]), "pred_mean": float(mp.loc[k])}
        for k in mt.index
    ]

    # year-corrected residual decomposition
    d["err_y"] = d["err"] - d["err"].groupby(d["first_year"]).transform("mean")
    gy = d.groupby(unit)
    ny = gy["err_y"].size()
    mey = gy["err_y"].mean()
    between_y = float((ny * mey ** 2).sum())
    within_y = float(gy["err_y"].apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    total_y = between_y + within_y

    return {
        "n_test": int(len(df)),
        "n_used": int(len(d)),
        "frac_used": float(len(d) / len(df)),
        "n_groups": int(d[unit].nunique()),
        "r2_pooled": r2,
        "rho_pooled": rho,
        "between_share_mse": float(between_ms / total_ms) if total_ms else float("nan"),
        "within_share_mse": float(within_ms / total_ms) if total_ms else float("nan"),
        "sst_between_share": float(sst_between / sst_total) if sst_total else float("nan"),
        "r2_between": r2_between,
        "r2_within": r2_within,
        "rho_within_weighted": rho_within,
        "n_docs": int(len(mt)),
        "sd_true": sd_true,
        "sd_pred": sd_pred,
        "sd_ratio": sd_ratio,
        "sd_ratio_ci": sd_ratio_ci,
        "slope": slope,
        "slope_ci": slope_ci,
        "r_paper_means": r_paper,
        "r_paper_error": r_error,
        "docs": docs,
        "between_share_year_residual": float(between_y / total_y) if total_y else float("nan"),
        "mse_year_residual": float(np.mean(d["err_y"] ** 2)),
    }


def build_panel(name: str, panel: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    cfg = PANELS[panel]
    if "path" in cfg:
        p = PROCESSED / cfg["path"].format(name=name)
    else:
        p = PROCESSED / f"assay_control_predictions_{name}_{cfg['suffix']}.csv"
    if not p.exists():
        return None
    pred = pd.read_csv(p)
    chem = ac.standardize_measurements(ac.load_chembl(name))
    a = chem[ac.rung_mask(chem, cfg["rung"])].copy()
    a["pchembl_calc"] = 9.0 - np.log10(a["ic50_nm"].clip(lower=1e-6))
    sub = a[a["inchikey"].isin(set(pred["inchikey"]))].copy()
    # keep only measurements that aggregate_compounds would use
    has_eq = sub.groupby("inchikey")["relation"].transform(lambda s: (s == "=").any())
    sub = sub[(sub["relation"] == "=") | (~has_eq)].copy()
    return pred, sub


def main() -> None:
    out: dict = {"min_group_size": MIN_N, "targets": {}}
    for name in TARGETS:
        out["targets"][name] = {}
        for panel in PANELS:
            built = build_panel(name, panel)
            if built is None:
                continue
            pred, sub = built
            res = {"n_test": int(len(pred)), "assignments": {}}
            for strat in ASSIGNMENTS:
                res["assignments"][strat] = {}
                for unit in UNITS:
                    if unit not in sub.columns:
                        continue
                    mapping = assign(sub, pred, unit, strat).rename(unit)
                    merged = pred.merge(mapping, on="inchikey", how="left")
                    n_missing = int(merged[unit].isna().sum())
                    merged = merged[merged[unit].notna()].copy()
                    r = decompose(merged, unit, MIN_N)
                    r["n_missing"] = n_missing
                    r["sens_n5"] = decompose(merged, unit, MIN_N_SENS)
                    res["assignments"][strat][unit] = r
            out["targets"][name][panel] = res

            d = res["assignments"]["modal"].get("doc_id", {})
            print(f"{name:7} {panel:5} n={res['n_test']:5d} "
                  f"used={d.get('n_used','-'):>5} ({100*d.get('frac_used',0):3.0f}%) "
                  f"R2={d.get('r2_pooled',float('nan')):+.3f} "
                  f"btw={100*d.get('between_share_mse',float('nan')):4.1f}% "
                  f"R2w={d.get('r2_within',float('nan')):+.3f} "
                  f"rhoW={d.get('rho_within_weighted',float('nan')):+.3f} "
                  f"btwY={100*d.get('between_share_year_residual',float('nan')):4.1f}%",
                  flush=True)

    (REPORTS / "document_decomposition.json").write_text(json.dumps(out, indent=2))
    print("\nwrote reports/document_decomposition.json")


if __name__ == "__main__":
    main()
