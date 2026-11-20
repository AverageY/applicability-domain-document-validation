#!/usr/bin/env python
"""Assay-heterogeneity control for the temporal collapse.

The temporal result mixes assay types (wild-type vs mutant, biochemical vs
cell-based, direct vs homologous target, journal vs patent). This script rebuilds
the BTK measurement table with the assay metadata needed to separate them and
re-runs the same temporal split on successively cleaner subsets.

Pre-registered interpretation (agreed with the reviewer):
  clean wild-type biochemical subset R2 <= 0.1  -> the temporal finding is general
  clean wild-type biochemical subset R2 >= 0.3  -> the finding is mostly assay drift

Outputs:
  reports/assay_control.json
  data/processed/assay_control_predictions_<rung>.csv
  reports/fig8_assay_control.png

Usage:
    python scripts/assay_control.py              # ChEMBL ladder
    python scripts/assay_control.py --with-bindingdb
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import PROCESSED, REPORTS, RAW  # noqa: E402
from btkml.curate import aggregate_compounds, standardize_frame  # noqa: E402
from btkml.evaluate import regression_metrics  # noqa: E402
from btkml.features import make_features  # noqa: E402
from btkml.model import REG_PARAMS, fit_regressor  # noqa: E402
from btkml.splits import carve_validation, scaffold_split  # noqa: E402

SEED = 42
CUT = 2019

# BAO formats: 0000357 = single protein (biochemical); 0000019 = generic assay format;
# 0000219 = cell-based; 0000221 = tissue-based; 0000218 = organism-based.
BIOCHEM_FORMATS = {"BAO_0000357"}
CELL_FORMATS = {"BAO_0000219", "BAO_0000221", "BAO_0000218"}


def _mutation_from_variant(x):
    if pd.isna(x):
        return None
    try:
        d = ast.literal_eval(x) if isinstance(x, str) else x
        return d.get("mutation")
    except Exception:  # noqa: BLE001
        return None


def load_chembl(name: str = "BTK") -> pd.DataFrame:
    act = pd.read_csv(RAW / "chembl" / f"chembl_{name}_IC50_full.csv", low_memory=False)
    assays = pd.read_csv(RAW / "chembl" / f"chembl_{name}_assays.csv", low_memory=False)
    assays["assay_mutation"] = assays["variant_sequence"].apply(_mutation_from_variant)
    act = act.merge(assays[["assay_chembl_id", "confidence_score", "assay_mutation"]],
                    left_on="assay_chembl_id", right_on="assay_chembl_id", how="left")
    act = act.drop(columns=["relation"], errors="ignore").rename(columns={
        "molecule_chembl_id": "source_id",
        "canonical_smiles": "smiles",
        "standard_relation": "relation",
        "document_year": "year",
        "target_organism": "species",
        "target_pref_name": "target_name",
        "assay_chembl_id": "assay_id",
        "document_chembl_id": "doc_id",
    })
    act["source"] = "chembl"
    act["pubmed_id"] = pd.NA
    act["ic50_nm"] = pd.to_numeric(act["standard_value"], errors="coerce")
    # standard_value is in standard_units; normalise to nM
    act["ic50_nm"] = act["ic50_nm"] * act["standard_units"].map(
        {"nM": 1.0, "uM": 1e3, "µM": 1e3, "mM": 1e6, "M": 1e9, "pM": 1e-3})
    keep = ["source", "source_id", "smiles", "ic50_nm", "relation", "assay_type",
            "assay_id", "doc_id", "year", "target_name", "species", "pubmed_id",
            "assay_description", "assay_variant_mutation", "data_validity_comment",
            "potential_duplicate", "bao_format", "bao_label", "confidence_score",
            "assay_mutation"]
    act = act[[c for c in keep if c in act.columns]].copy()
    return act


def load_bindingdb() -> pd.DataFrame | None:
    p = RAW / "bindingdb" / "bindingdb_BTK_IC50_full.csv"
    if not p.exists():
        return None
    b = pd.read_csv(p, low_memory=False)
    b = b.rename(columns={"monomer_id": "source_id"})
    b["source"] = "bindingdb"
    # Parse censored IC50 strings ("<0.5", ">100000") as relations, not values.
    # Coercing them to NaN silently drops ~23% of rows,
    # with a strong patent-vs-journal bias.
    raw_ic50 = b["ic50_nm"].astype(str).str.strip()
    b["relation"] = np.select(
        [raw_ic50.str.startswith("<"), raw_ic50.str.startswith(">")],
        ["<", ">"], default="=")
    b["ic50_nm"] = pd.to_numeric(
        raw_ic50.str.replace(r"^[<>]=?\s*", "", regex=True), errors="coerce")
    b["assay_type"] = pd.NA
    b["assay_description"] = pd.NA
    b["assay_variant_mutation"] = pd.NA
    b["data_validity_comment"] = pd.NA
    b["potential_duplicate"] = 0
    b["bao_format"] = pd.NA
    b["bao_label"] = pd.NA
    b["confidence_score"] = pd.NA
    b["assay_mutation"] = pd.NA
    b["ic50_nm"] = pd.to_numeric(b["ic50_nm"], errors="coerce")
    b["year"] = (b["pub_date"].astype(str).str.extract(r"(\d{4})")[0]
                 if "pub_date" in b.columns else pd.NA)
    b["year"] = pd.to_numeric(b["year"], errors="coerce")
    b["patent"] = b.get("patent", pd.NA)
    keep = ["source", "source_id", "smiles", "ic50_nm", "relation", "assay_type",
            "assay_id", "year", "target_name", "species", "pubmed_id",
            "assay_description", "assay_variant_mutation", "data_validity_comment",
            "potential_duplicate", "bao_format", "bao_label", "confidence_score",
            "assay_mutation", "patent", "target_seq1"]
    return b[[c for c in keep if c in b.columns]].copy()


def standardize_measurements(meas: pd.DataFrame) -> pd.DataFrame:
    """Apply the project's standardisation and structural/property filters."""
    from btkml.config import MAX_HEAVY_ATOMS, MAX_MW, MIN_HEAVY_ATOMS, MIN_MW
    df = standardize_frame(meas)
    df = df[df["inchikey"].notna()].copy()
    df["ic50_nm"] = pd.to_numeric(df["ic50_nm"], errors="coerce")
    df = df[df["ic50_nm"].notna() & (df["ic50_nm"] > 0)]
    df = df[df["has_carbon"]]
    df = df[df["heavy_atoms"].between(MIN_HEAVY_ATOMS, MAX_HEAVY_ATOMS)
            & df["mw"].between(MIN_MW, MAX_MW)]
    return df.reset_index(drop=True)


def rung_mask(a: pd.DataFrame, rung: str) -> pd.Series:
    eq = a["relation"].fillna("=") == "="
    valid = a["data_validity_comment"].isna()
    conf9 = a["confidence_score"] == 9
    biochem = a["bao_format"].isin(BIOCHEM_FORMATS)
    wt = a["assay_mutation"].isna() & a["assay_variant_mutation"].isna()
    masks = {
        "all": pd.Series(True, index=a.index),
        "eq": eq,
        "eq_valid": eq & valid,
        "eq_valid_conf9": eq & valid & conf9,
        "eq_valid_conf9_biochem": eq & valid & conf9 & biochem,
        "eq_valid_conf9_biochem_wt": eq & valid & conf9 & biochem & wt,
        "eq_valid_conf9_biochem_wt_nodup": eq & valid & conf9 & biochem & wt
                                              & (a["potential_duplicate"] == 0),
    }
    return masks[rung]


def run_temporal(df: pd.DataFrame) -> dict:
    y = df["pchembl"].to_numpy()
    X, _ = make_features(df, radii=(2, 3))
    fy = df["first_year"].to_numpy()
    has_year = ~pd.isna(fy)
    tr_all = np.where(has_year & (fy <= CUT))[0]
    te_all = np.where(has_year & (fy >= CUT + 1))[0]
    shared = set(df.iloc[tr_all]["scaffold"].dropna()) & set(df.iloc[te_all]["scaffold"].dropna())
    te = np.array([i for i in te_all if df.iloc[i]["scaffold"] not in shared])
    tr_fit, val = carve_validation(df, tr_all, df["scaffold"], 0.2, SEED, True)

    out: dict = {"n_compounds": int(len(df)), "n_train": int(len(tr_fit)),
                 "n_test": int(len(te)), "shared_scaffolds": int(len(shared))}
    if len(tr_fit) < 200 or len(te) < 30:
        out["skip"] = "too few compounds"
        return out

    model = fit_regressor(X[tr_fit], y[tr_fit], X[val], y[val])
    pred = model.predict(X[te])
    met = regression_metrics(y[te], pred)
    met.update({
        "bias": float(np.mean(pred - y[te])),
        "calibration_slope": float(LinearRegression().fit(
            pred.reshape(-1, 1), y[te]).coef_[0]) if len(np.unique(pred)) > 1 else float("nan"),
        "test_sd": float(np.std(y[te])),
        "test_mean": float(np.mean(y[te])),
    })
    out["temporal"] = met
    out["predictions"] = pd.DataFrame({
        "inchikey": df.iloc[te]["inchikey"].to_numpy(),
        "smiles": df.iloc[te]["smiles"].to_numpy(),
        "first_year": fy[te], "pchembl": y[te], "pred": pred,
        "scaffold": df.iloc[te]["scaffold"].to_numpy(),
    })

    # same-size in-time control: scaffold 80:20 inside pre-2020, fixed trees
    pre = np.where(has_year & (fy <= CUT))[0]
    Xp, yp = X[pre], y[pre]
    ddf = df.iloc[pre].reset_index(drop=True)
    tr_c, te_c = scaffold_split(ddf, 0.2, SEED)
    params = {k: v for k, v in REG_PARAMS.items() if k != "n_estimators"}
    import lightgbm as lgb
    # The fixed n_estimators=2497 was a leaked early-stop
    # choice; select the count per fit on a training-side carve (seed 43).
    idx = np.random.default_rng(43).permutation(len(tr_c))
    _nv = max(64, int(0.15 * len(tr_c)))
    probe = lgb.LGBMRegressor(n_estimators=4000, **params)
    probe.fit(Xp[tr_c[idx[_nv:]]], yp[tr_c[idx[_nv:]]],
              eval_set=[(Xp[tr_c[idx[:_nv]]], yp[tr_c[idx[:_nv]]])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    mc = lgb.LGBMRegressor(n_estimators=int(probe.best_iteration_ or 4000), **params)
    mc.fit(Xp[tr_c], yp[tr_c])
    pred_c = mc.predict(Xp[te_c])
    met_c = regression_metrics(yp[te_c], pred_c)
    met_c.update({"bias": float(np.mean(pred_c - yp[te_c])),
                  "n_test": int(len(te_c)), "n_train": int(len(tr_c))})
    out["in_time_control"] = met_c
    return out


def binding_mask(b: pd.DataFrame, kind: str | None,
                 canon: str) -> pd.Series | None:
    if b is None or kind is None:
        return None
    if kind == "all":
        return pd.Series(True, index=b.index)
    if kind == "journal":
        return b["patent"].isna()
    if kind == "wtseq":
        return b["target_seq1"].astype(str) == canon
    if kind == "journal_wtseq":
        return b["patent"].isna() & (b["target_seq1"].astype(str) == canon)
    raise ValueError(kind)


# (name, ChEMBL rung, BindingDB filter)
SPECS = [
    ("chembl_all", "all", None),
    ("chembl_eq", "eq", None),
    ("chembl_clean_wt_biochem", "eq_valid_conf9_biochem_wt", None),
    ("chembl_all_plus_bdb_all", "all", "all"),
    ("chembl_all_plus_bdb_journal", "all", "journal"),
    ("chembl_all_plus_bdb_journal_wtseq", "all", "journal_wtseq"),
    ("clean_plus_bdb_all", "eq_valid_conf9_biochem_wt", "all"),
    ("clean_plus_bdb_journal", "eq_valid_conf9_biochem_wt", "journal"),
    ("clean_plus_bdb_journal_wtseq", "eq_valid_conf9_biochem_wt", "journal_wtseq"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-bindingdb", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--name", default="BTK")
    args = ap.parse_args()

    chembl = standardize_measurements(load_chembl(args.name))
    print(f"{args.name}: ChEMBL standardised measurements: {len(chembl)}", flush=True)
    binding = None
    canon = None
    if args.with_bindingdb:
        raw_b = load_bindingdb()
        if raw_b is not None:
            binding = standardize_measurements(raw_b)
            canon = str(raw_b["target_seq1"].astype(str).value_counts().index[0])
            print(f"BindingDB standardised measurements: {len(binding)} "
                  f"(canonical sequence {len(canon)} aa)", flush=True)

    specs = SPECS if not args.only else [s for s in SPECS if s[0] in args.only]
    if not specs:
        raise SystemExit(f"no matching rungs; choose from {[s[0] for s in SPECS]}")

    results = {}
    for name, chem_rung, bdb_kind in specs:
        if bdb_kind is not None and binding is None:
            print(f"skip {name} (needs --with-bindingdb)", flush=True)
            continue
        a = chembl[rung_mask(chembl, chem_rung)].copy()
        n_chem = len(a)
        n_bdb = 0
        if bdb_kind is not None:
            bm = binding_mask(binding, bdb_kind, canon)
            bsub = binding[bm].copy()
            n_bdb = len(bsub)
            a = pd.concat([a, bsub], ignore_index=True)
        compounds = aggregate_compounds(a)
        compounds["first_year"] = compounds["inchikey"].map(
            a.groupby("inchikey")["year"].min())
        compounds = compounds[compounds["first_year"].notna()].reset_index(drop=True)
        res = run_temporal(compounds)
        res["n_measurements_used"] = int(len(a))
        res["n_chembl_measurements"] = int(n_chem)
        res["n_bindingdb_measurements"] = int(n_bdb)
        res["n_unique_compounds"] = int(len(compounds))
        res["rung"] = name
        results[name] = res
        t = res.get("temporal", {})
        c = res.get("in_time_control", {})
        print(f"{name:32} n={res['n_unique_compounds']:5d} "
              f"test={res.get('n_test','-'):>5} "
              f"R2={t.get('r2','n/a')} RMSE={t.get('rmse','n/a')} "
              f"rho={t.get('spearman','n/a')} bias={t.get('bias','n/a')} "
              f"slope={t.get('calibration_slope','n/a')} | ctrl R2={c.get('r2','n/a')}",
              flush=True)
        if "predictions" in res:
            res["predictions"].to_csv(
                PROCESSED / f"assay_control_predictions_{args.name}_{name}.csv", index=False)

    # strip prediction frames before JSON
    out = {}
    for k, v in results.items():
        out[k] = {kk: vv for kk, vv in v.items() if kk != "predictions"}
    (REPORTS / f"assay_control_{args.name}.json").write_text(json.dumps(out, indent=2))
    print(f"wrote reports/assay_control_{args.name}.json", flush=True)

    names = [s[0] for s in specs if s[0] in results and "temporal" in results[s[0]]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, [results[n]["temporal"]["r2"] for n in names], 0.4,
                label="temporal R²", color="#c44e52")
    axes[0].bar(x + 0.2, [results[n]["in_time_control"]["r2"] for n in names], 0.4,
                label="in-time control R²", color="#4c72b0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([n.replace("eq_valid_conf9_", "").replace("eq_valid_", "")
                             .replace("eq_", "") for n in names], rotation=35, ha="right")
    axes[0].axhline(0, color="#888", lw=0.7)
    axes[0].set_ylabel("R²")
    axes[0].set_title("Temporal vs in-time R² by assay filter")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot(x, [results[n]["temporal"]["rmse"] for n in names], "o-",
                 color="#c44e52", label="temporal RMSE")
    axes[1].plot(x, [results[n]["in_time_control"]["rmse"] for n in names], "s--",
                 color="#4c72b0", label="in-time RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n.replace("eq_valid_conf9_", "").replace("eq_valid_", "")
                             .replace("eq_", "") for n in names], rotation=35, ha="right")
    axes[1].set_ylabel("RMSE (pIC50)")
    axes[1].set_title("Absolute error by assay filter")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / f"fig8_assay_control_{args.name}.png", dpi=150)
    plt.close(fig)
    print(f"wrote reports/fig8_assay_control_{args.name}.png", flush=True)


if __name__ == "__main__":
    main()
