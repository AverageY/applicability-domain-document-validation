"""R12: Table 1's three model rows, reproducible offline.

The repository ships AD similarity/error files for the primary model only
(`panel_ad_lgbm_*.csv`, 117 files); there are none for the random forest or the
GNN, and no `panel_ad_pool_{rf,gnn}.json`. Table 1's random-forest and
graph-neural-network rows therefore had no producer output in the repository.

They are nonetheless computable from what ships, because the AD similarity is
model-independent by construction: the random forest is fitted on LightGBM's
training rows, and the GNN's similarities were computed against the tree models'
training rows (section 2.5). Only the error label differs between models. This
script therefore takes `sim` from the frozen `panel_ad_lgbm_*` files and
recomputes `err` from each model's own frozen predictions.

Two premises are asserted rather than assumed, and the script fails loudly if
either breaks:
  P1  `err` in panel_ad_lgbm_* equals |pred - obs| from panel_lgbm_* exactly.
  P2  each model's prediction file is row-aligned with the LightGBM one.

Intervals are a target-level percentile bootstrap for every row, so the three
rows share a resampling unit and are directly comparable. (Table 1 as printed
gives the LightGBM row a hierarchical target-then-document interval; that one
remains in panel_ad_pool_lgbm.json and is the wider of the two.)

Tier 1: reads only data/processed/. No refits, no network.

Output: reports/R12_model_rows.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
CELL_LABEL = {"seen_same": "A: publications seen",
              "unseen_same": "B: publications withheld",
              "unseen_future": "C: future publications"}
MODELS = [("lgbm", "LightGBM"), ("rf", "Random forest"), ("gnn", "Graph neural network")]
ERR_THRESH = 1.0
MIN_PER_CLASS = 5
N_BOOT = 2000
SEED = 42


def check_premises() -> dict:
    """P1 and P2. Returns the measured deviations so they ship in the artifact."""
    worst_err, misaligned = 0.0, []
    for p in sorted(PROCESSED.glob("panel_ad_lgbm_*.csv")):
        stem = p.name[len("panel_ad_lgbm_"):-4]
        base = PROCESSED / f"panel_lgbm_{stem}.csv"
        ad, pr = pd.read_csv(p), pd.read_csv(base)
        if len(ad) != len(pr):
            raise ValueError(f"P1: row-count mismatch {stem}")
        worst_err = max(worst_err, float(np.abs(
            ad["err"].to_numpy() - np.abs(pr["pred"].to_numpy() - pr["pchembl"].to_numpy())
        ).max()))
        keys = pr["inchikey"].to_numpy()
        for m, _ in MODELS[1:]:
            other = PROCESSED / f"panel_{m}_{stem}.csv"
            if not other.exists():
                misaligned.append(f"{m}/{stem}: missing")
                continue
            o = pd.read_csv(other)
            if len(o) != len(pr) or not (o["inchikey"].to_numpy() == keys).all():
                misaligned.append(f"{m}/{stem}: row mismatch")
    if worst_err > 1e-9:
        raise ValueError(f"P1 failed: max |err - |pred-obs|| = {worst_err:.3e}")
    if misaligned:
        raise ValueError(f"P2 failed for {len(misaligned)} files, e.g. {misaligned[:3]}")
    return {"P1_max_abs_err_deviation": worst_err,
            "P2_misaligned_files": len(misaligned)}


def per_target_auc(model: str, cell: str) -> dict[str, float]:
    out = {}
    for p in sorted(PROCESSED.glob(f"panel_ad_lgbm_*_{cell}.csv")):
        target = p.name[len("panel_ad_lgbm_"):-len(f"_{cell}.csv")]
        pred = PROCESSED / f"panel_{model}_{target}_{cell}.csv"
        if not pred.exists():
            continue
        ad, pr = pd.read_csv(p), pd.read_csv(pred)
        y = np.abs(pr["pred"].to_numpy() - pr["pchembl"].to_numpy()) > ERR_THRESH
        if y.sum() < MIN_PER_CLASS or (~y).sum() < MIN_PER_CLASS:
            continue
        out[target] = float(roc_auc_score(y, 1.0 - ad["sim"].to_numpy()))
    return out


def boot_ci(v: np.ndarray, rng) -> list[float]:
    d = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def compute() -> dict:
    premises = check_premises()
    rng = np.random.default_rng(SEED)
    models = {}
    for key, label in MODELS:
        cells = {}
        for c in CELLS:
            pt = per_target_auc(key, c)
            v = np.array(list(pt.values()))
            cells[c] = {"mean": float(v.mean()), "ci": boot_ci(v, rng),
                        "n_targets": len(v), "per_target": pt}
        models[key] = {"label": label, "cells": cells}
    a = models["lgbm"]["cells"]["seen_same"]["per_target"]
    b = models["lgbm"]["cells"]["unseen_same"]["per_target"]
    shared = sorted(set(a) & set(b))
    paired = {t: {"A": a[t], "B": b[t], "drop": a[t] - b[t]} for t in shared}
    drops = np.array([paired[t]["drop"] for t in shared])
    return {"definition": ("equal-weight-per-target AD AUC for flagging >1-log errors; "
                           "sim from the frozen panel_ad_lgbm_* files, err recomputed from "
                           "each model's own frozen predictions"),
            "interval": f"target-level percentile bootstrap, {N_BOOT} draws, seed {SEED}",
            "err_threshold_log": ERR_THRESH, "n_boot": N_BOOT, "seed": SEED,
            "premises": premises, "models": models,
            "paired_AB_primary": {"n_targets": len(shared),
                                  "n_declining": int((drops > 0).sum()),
                                  "n_improving": int((drops <= 0).sum()),
                                  "mean_drop": float(drops.mean()),
                                  "median_drop": float(np.median(drops)),
                                  "improving_targets": sorted(
                                      t for t in shared if paired[t]["drop"] <= 0),
                                  "per_target": paired}}


def render_md(d: dict) -> str:
    L = ["# R12: Table 1 model rows, reproduced offline", "",
         d["definition"] + ".", "",
         f"Intervals: {d['interval']}. Premises checked: "
         f"max |err − |pred−obs|| = {d['premises']['P1_max_abs_err_deviation']:.1e}, "
         f"misaligned prediction files = {d['premises']['P2_misaligned_files']}.", "",
         "| model | " + " | ".join(CELL_LABEL[c] for c in CELLS) + " |",
         "|---|---|---|---|"]
    for key, label in MODELS:
        cells = d["models"][key]["cells"]
        L.append(f"| {label} | " + " | ".join(
            f"{cells[c]['mean']:.3f} [{cells[c]['ci'][0]:.3f}, {cells[c]['ci'][1]:.3f}]"
            for c in CELLS) + " |")
    p = d["paired_AB_primary"]
    L += ["", f"Per-target A→B change for the primary model: "
          f"{p['n_declining']} of {p['n_targets']} targets decline, "
          f"{p['n_improving']} improve; mean {p['mean_drop']:+.3f}, "
          f"median {p['median_drop']:+.3f}.", "",
          "Targets where the AD improves under publication holdout: "
          + ", ".join(p["improving_targets"]) + "."]
    return "\n".join(L) + "\n"


def check_frozen() -> int:
    d = json.loads((REPORTS / "R12_model_rows.json").read_text())
    got, want = render_md(d), (REPORTS / "R12_model_rows.md").read_text()
    if got == want:
        print("R12_model_rows.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    d = compute()
    for key, label in MODELS:
        c = d["models"][key]["cells"]
        print(f"  {label:22} " + "  ".join(
            f"{c[x]['mean']:.3f} [{c[x]['ci'][0]:.3f},{c[x]['ci'][1]:.3f}]" for x in CELLS))
    p = d["paired_AB_primary"]
    print(f"  paired A->B: {p['n_declining']}/{p['n_targets']} decline, "
          f"median {p['median_drop']:+.3f}")
    d["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R12_model_rows.json").write_text(json.dumps(d, indent=2))
    (REPORTS / "R12_model_rows.md").write_text(render_md(d))
    print(f"wrote reports/R12_model_rows.json / .md ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    main()
