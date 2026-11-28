#!/usr/bin/env python
"""R32: group-level results as the text defines them. Fits no model.

1. Within-publication residual AUC. The text defines the label as
   |e - mean_publication(e)| > 1, with e = prediction - measurement (signed).
   ad_mechanism.py instead used e = |prediction - measurement| and labelled only
   values more than 1 ABOVE the publication mean. This script computes the
   defined quantity, which is also what R18 counts and what R15 centres. The old
   artifact is left unchanged. Target-level percentile bootstrap, 2,000 draws,
   seed 42; a target needs at least 5 marked and 5 unmarked molecules.
2. Group-mean retention for groups of at least 5 members (condition A). E4
   divides by the AUC on all molecules. This also divides by the AUC on the same
   molecules, for publications, Butina 0.4 clusters and scaffolds, and records
   how many molecules each keeps. Group counts and single-molecule groups are
   recorded too.

Controls, each of which stops the run if it fails: the old definition must
reproduce ad_mechanism.json, the event shares must reproduce R18, and the
all-molecule retentions must reproduce E4.

Reads data/processed and reports/ only.
Writes reports/R32_group_level_checks.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
import E4_group_means as E4  # noqa: E402

CELLS = ("seen_same", "unseen_same", "unseen_future")
LIMIT = 1.0
MIN_CLASS = 5
MIN_GROUP = 5
N_BOOT = 2000
SEED = 42


def interval(values) -> list[float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    draws = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def check(name: str, got: float, want: float, tol: float = 1e-9) -> None:
    if abs(got - want) > tol:
        raise SystemExit(f"control failed: {name}: {got} != saved {want}")


def residuals(targets: list[str]) -> dict:
    old = json.loads((REPORTS / "ad_mechanism.json").read_text())["pooled"]
    counted = json.loads((REPORTS / "R18_remaining_descriptives.json").read_text())
    shares_saved = counted["within_publication_rare_event_share"]
    out = {}
    for cell in CELLS:
        aucs, old_aucs, shares, old_shares = {}, [], [], []
        for t in targets:
            ad = pd.read_csv(PROCESSED / f"panel_ad_lgbm_{t}_{cell}.csv")
            pred = pd.read_csv(PROCESSED / f"panel_lgbm_{t}_{cell}.csv")
            signed = pd.Series((pred["pred"] - pred["pchembl"]).to_numpy())
            if len(ad) != len(signed) or not np.allclose(signed.abs(), ad["err"], atol=1e-6):
                raise SystemExit(f"{t} {cell}: the two prediction files do not match")
            score = 1.0 - ad["sim"].to_numpy()
            pubs = ad["doc_id"]
            y = ((signed - signed.groupby(pubs).transform("mean")).abs() > LIMIT).to_numpy()
            old_y = ((ad["err"] - ad.groupby("doc_id")["err"].transform("mean")) > LIMIT).to_numpy()
            shares.append(y.mean())
            old_shares.append(old_y.mean())
            if y.sum() >= MIN_CLASS and (~y).sum() >= MIN_CLASS:
                aucs[t] = float(roc_auc_score(y, score))
            if old_y.sum() >= MIN_CLASS and (~old_y).sum() >= MIN_CLASS:
                old_aucs.append(roc_auc_score(old_y, score))
        check(f"old definition {cell}", float(np.mean(old_aucs)), old[cell]["auc_within"]["mean"])
        check(f"old definition n {cell}", len(old_aucs), old[cell]["auc_within"]["n_targets"])
        check(f"event share {cell}", float(np.mean(shares)), shares_saved[cell]["mean"])
        values = list(aucs.values())
        out[cell] = {"auc": float(np.mean(values)), "ci": interval(values),
                     "n_targets": len(values), "marked_share": float(np.mean(shares)),
                     "old_definition_marked_share": float(np.mean(old_shares)),
                     "per_target": aucs}
    return out


def retention() -> dict:
    saved = json.loads((REPORTS / "E4_group_means.json").read_text())["retention"]
    data = E4.load_all()
    groups = ("document", "butina_04", "butina_06", "scaffold")
    full_auc = []
    rows = {g: {"group": [], "same": [], "kept": [], "n_groups": [], "single": []}
            for g in groups}
    for t, cells in sorted(data.items()):
        df = cells["seen_same"].copy()
        y = (df["err"] > LIMIT).to_numpy()
        if y.sum() < MIN_CLASS or (~y).sum() < MIN_CLASS:
            continue
        full_auc.append(roc_auc_score(y, df["score"]))
        smiles = df["smiles"].dropna().tolist()
        df["butina_04"] = df["smiles"].map(E4.butina_labels(smiles, 0.4))
        df["butina_06"] = df["smiles"].map(E4.butina_labels(smiles, 0.6))
        df["document"] = df["doc_id"]
        for g in groups:
            sizes = df.groupby(g)["score"].transform("size")
            counts = df.groupby(g).size()
            rows[g]["n_groups"].append(int(len(counts)))
            rows[g]["single"].append(float((counts == 1).mean()))
            auc = E4.group_mean_auc(df, g, min_group=MIN_GROUP)
            if auc is None:
                continue
            keep = (sizes >= MIN_GROUP).to_numpy()
            rows[g]["group"].append(auc)
            rows[g]["same"].append(roc_auc_score(y[keep], df["score"].to_numpy()[keep]))
            rows[g]["kept"].append(float(keep.mean()))
    out = {}
    for g, r in rows.items():
        against_all = (np.mean(r["group"]) - 0.5) / (np.mean(full_auc) - 0.5)
        if f"{g}_min5" in saved and g != "butina_06":
            check(f"retention {g}", float(against_all), saved[f"{g}_min5"]["seen_same"])
        out[g] = {"n_targets": len(r["group"]),
                  "retention_vs_all_molecules": float(against_all),
                  "retention_vs_same_molecules": float(
                      (np.mean(r["group"]) - 0.5) / (np.mean(r["same"]) - 0.5)),
                  "molecules_kept": float(np.mean(r["kept"])),
                  "mean_n_groups": float(np.mean(r["n_groups"])),
                  "single_molecule_group_share": float(np.mean(r["single"]))}
    return out


def main() -> None:
    targets = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
    out = {"definition": "label |signed error - publication mean signed error| > 1",
           "n_boot": N_BOOT, "seed": SEED, "min_class": MIN_CLASS, "min_group": MIN_GROUP,
           "within_publication": residuals(targets), "retention_min5": retention()}
    (REPORTS / "R32_group_level_checks.json").write_text(json.dumps(out, indent=2))
    for c, v in out["within_publication"].items():
        print(f"{c:14} AUC {v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] n={v['n_targets']} "
              f"marked {v['marked_share']:.1%}")
    for g, v in out["retention_min5"].items():
        print(f"{g:10} all {v['retention_vs_all_molecules']:.3f} same {v['retention_vs_same_molecules']:.3f} "
              f"kept {v['molecules_kept']:.0%} groups {v['mean_n_groups']:.0f} single {v['single_molecule_group_share']:.0%}")


if __name__ == "__main__":
    main()
