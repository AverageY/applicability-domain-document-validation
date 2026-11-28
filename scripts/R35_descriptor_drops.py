#!/usr/bin/env python
"""R35: paired drops of the two descriptor-space scores. Fits no model.

R22 saves each score's mean and interval per condition, but no interval for a
drop. This takes R22's per-target AUCs and bootstraps A minus B and A minus C
over targets: 2,000 draws, seed 42. Added after the text was written up.

Control, which stops the run if it fails: each per-condition mean must
reproduce R22's.

Reads reports/R22_descriptor_ad.json. Writes reports/R35_descriptor_drops.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import REPORTS  # noqa: E402

CELLS = {"A": "seen_same", "B": "unseen_same", "C": "unseen_future"}
N_BOOT = 2000
SEED = 42


def main() -> None:
    saved = json.loads((REPORTS / "R22_descriptor_ad.json").read_text())
    per = saved["per_target"]
    for label, cell in CELLS.items():
        for metric in ("leverage", "mahalanobis"):
            got = float(np.mean([v[cell][metric] for v in per.values() if cell in v]))
            if abs(got - saved["equal_target"][label][metric]["auc"]) > 1e-9:
                raise SystemExit(f"control failed: {metric} mean in {label}")
    out = {"source": "R22_descriptor_ad.json", "n_boot": N_BOOT, "seed": SEED, "drops": {}}
    for metric in ("leverage", "mahalanobis"):
        out["drops"][metric] = {}
        for name, later in (("A_minus_B", "unseen_same"), ("A_minus_C", "unseen_future")):
            diff = np.array([v["seen_same"][metric] - v[later][metric] for v in per.values()
                             if "seen_same" in v and later in v])
            rng = np.random.default_rng(SEED)
            draws = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
            row = {"n_targets": int(len(diff)), "mean": float(diff.mean()),
                   "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
            out["drops"][metric][name] = row
            print(f"{metric:12} {name}: {row['mean']:+.3f} [{row['ci'][0]:+.3f}, "
                  f"{row['ci'][1]:+.3f}] n={row['n_targets']}")
    (REPORTS / "R35_descriptor_drops.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
