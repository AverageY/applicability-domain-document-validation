#!/usr/bin/env python
"""R44: the paired A to B drop of the AD AUC for each model family. No refits.

R12 saves the AD AUC of every target for all three models, but a paired interval
for the drop only through other reports for the primary model. Two separate
intervals that overlap do not show whether a paired drop is zero.

For each model this takes, per target, the A AUC minus the B AUC, and gives the
equal-weight mean with a target-level percentile bootstrap, using R12's number of
draws and seed. For the GNN, which is one training run without a set seed, the
interval does not cover variation between training runs.

Controls, which must pass before anything is written:
  - R12's saved mean for every model and condition follows from its per-target values;
  - R12's nine saved intervals are reproduced exactly by replaying its random stream;
  - the LightGBM paired drop equals R12's saved value and E1's raw A to B drop.

Reads reports/ only. Writes reports/R44_model_paired_drops.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
REPORTS = ROOT / "reports"
from R12_model_rows import CELLS, MODELS, boot_ci  # noqa: E402

CHECK_DRAWS = 100_000   # only to see whether an interval end depends on draw noise


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def main() -> None:
    r12 = json.loads((REPORTS / "R12_model_rows.json").read_text())
    e1 = json.loads((REPORTS / "E1_matched_composition.json").read_text())

    rng = np.random.default_rng(r12["seed"])
    for model, _ in MODELS:
        for c in CELLS:
            cell = r12["models"][model]["cells"][c]
            v = np.array(list(cell["per_target"].values()))
            require(abs(v.mean() - cell["mean"]) < 1e-12, f"{model} {c} mean")
            require(np.allclose(boot_ci(v, rng), cell["ci"], atol=1e-12, rtol=0),
                    f"{model} {c} interval")

    models = {}
    for model, label in MODELS:
        a = r12["models"][model]["cells"]["seen_same"]["per_target"]
        b = r12["models"][model]["cells"]["unseen_same"]["per_target"]
        require(set(a) == set(b), f"{model}: A and B cover different targets")
        names = sorted(a)
        d = np.array([a[t] - b[t] for t in names])
        many = np.random.default_rng(r12["seed"])
        draws = d[many.integers(0, len(d), size=(CHECK_DRAWS, len(d)))].mean(axis=1)
        models[model] = {
            "label": label, "n_targets": len(names), "mean_drop": float(d.mean()),
            "ci": boot_ci(d, np.random.default_rng(r12["seed"])),
            "ci_many_draws": [float(np.percentile(draws, 2.5)),
                              float(np.percentile(draws, 97.5))],
            "median_drop": float(np.median(d)),
            "n_targets_declining": int((d > 0).sum())}

    primary = models["lgbm"]["mean_drop"]
    require(abs(primary - r12["paired_AB_primary"]["mean_drop"]) < 1e-12
            and abs(primary + e1["raw"]["dAB_equal"]) < 1e-12, "LightGBM paired drop")

    out = {"source": "R12_model_rows.json",
           "interval": "target-level percentile bootstrap of the paired per-target drop",
           "n_boot": r12["n_boot"], "seed": r12["seed"], "check_draws": CHECK_DRAWS,
           "controls": {"saved_means_and_intervals_reproduced": len(MODELS) * len(CELLS)},
           "models": models}
    (REPORTS / "R44_model_paired_drops.json").write_text(json.dumps(out, indent=2) + "\n")
    print("controls passed: 9 means and 9 intervals reproduced; LightGBM drop matches two reports")
    for m, v in models.items():
        print(f"  {v['label']:22} drop {v['mean_drop']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
              f"  ({CHECK_DRAWS} draws: [{v['ci_many_draws'][0]:+.4f}, {v['ci_many_draws'][1]:+.4f}])"
              f"  declines on {v['n_targets_declining']}/{v['n_targets']}, median {v['median_drop']:+.4f}")


if __name__ == "__main__":
    main()
