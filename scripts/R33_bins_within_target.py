#!/usr/bin/env python
"""R33: error at matched similarity, within the same targets. Fits no model.

fig_similarity_bins.py pools molecules over targets, so the target mix of a
similarity group can differ between conditions. Here, inside each target and
group, the share of errors above 1 log in condition A is subtracted from the
share in condition B (and in C). A target enters a group only with at least 10
molecules from both conditions. Differences are averaged with equal weight per
target, with a 2,000-draw target-level percentile bootstrap (seed 42). A group
with fewer than 3 such targets gets no result. The intervals are not adjusted
for the number of groups.

Added after the pooled comparison was written up. Control: the pooled shares
must reproduce reports/fig_similarity_bins.json, or the run stops.

Reads data/processed and reports/ only.
Writes reports/R33_bins_within_target.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from fig_similarity_bins import BINS, EDGES, ERR_THRESH  # noqa: E402

MIN_MOLECULES = 10
MIN_TARGETS = 3
N_BOOT = 2000
SEED = 42
CELLS = ("seen_same", "unseen_same", "unseen_future")


def main() -> None:
    targets = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
    saved = json.loads((REPORTS / "fig_similarity_bins.json").read_text())["cells"]
    frames = {c: {t: pd.read_csv(PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv") for t in targets}
              for c in CELLS}
    group = {c: {t: np.digitize(f["sim"], EDGES[1:-1], right=False) for t, f in frames[c].items()}
             for c in CELLS}
    for c in CELLS:
        err = np.concatenate([frames[c][t]["err"].to_numpy() for t in targets]) > ERR_THRESH
        where = np.concatenate([group[c][t] for t in targets])
        for i in range(len(BINS)):
            want = saved[c]["bins"][i]
            m = where == i
            if int(m.sum()) != want["n"] or abs(float(err[m].mean()) - want["error_rate"]) > 1e-12:
                raise SystemExit(f"control failed: pooled {c} group {i} does not reproduce")

    out = {"min_molecules": MIN_MOLECULES, "min_targets": MIN_TARGETS, "n_boot": N_BOOT,
           "seed": SEED, "groups": list(BINS), "minus_A": {}}
    for c in CELLS[1:]:
        rows = []
        for i, label in enumerate(BINS):
            diffs = {}
            for t in targets:
                a, other = group["seen_same"][t] == i, group[c][t] == i
                if a.sum() >= MIN_MOLECULES and other.sum() >= MIN_MOLECULES:
                    diffs[t] = float((frames[c][t]["err"].to_numpy()[other] > ERR_THRESH).mean()
                                     - (frames["seen_same"][t]["err"].to_numpy()[a] > ERR_THRESH).mean())
            row = {"group": label, "n_targets": len(diffs), "mean": None, "ci": None,
                   "n_higher": int(sum(v > 0 for v in diffs.values())), "per_target": diffs}
            if len(diffs) >= MIN_TARGETS:
                v = np.array(list(diffs.values()))
                rng = np.random.default_rng(SEED)
                draws = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
                row["mean"] = float(v.mean())
                row["ci"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
            rows.append(row)
        out["minus_A"][c] = rows
    (REPORTS / "R33_bins_within_target.json").write_text(json.dumps(out, indent=2))
    for c, rows in out["minus_A"].items():
        for r in rows:
            ci = "" if r["ci"] is None else f"{r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
            print(f"{c:14} {r['group']:9} targets {r['n_targets']:2d} {ci}")


if __name__ == "__main__":
    main()
