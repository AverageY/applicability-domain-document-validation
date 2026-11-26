#!/usr/bin/env python
"""R20b: equal-target aggregates over R20's per-target arms.

`B_reinstated_only` is scorable on 27 of 39 targets, so the manifest's
MEDIAN(<target>...) aggregation cannot walk it. This reduces R20's per_target
block to the aggregates the manuscript cites. Reads R20 only; fits nothing.
"""
import json, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "reports" / "R20_prune_reinstatement.json").read_text())
out = {"source": "R20_prune_reinstatement.json", "arms": {}}
for arm in ("A", "B_pruned", "B_full", "B_reinstated_only",
            "C_pruned", "C_full", "C_reinstated_only"):
    vals = [v[arm] for v in r["per_target"].values() if v.get(arm)]
    if not vals:
        continue
    out["arms"][arm] = {"n_targets": len(vals), **{
        k: float(st.mean([v[k] for v in vals]))
        for k in ("err_rate", "share_ge07", "median_sim", "auc")}}
(ROOT / "reports" / "R20b_reinstated_summary.json").write_text(json.dumps(out, indent=2))
for a, v in out["arms"].items():
    print(f"  {a:22} n={v['n_targets']:2d} err={v['err_rate']:.4f} "
          f"sim={v['median_sim']:.4f} auc={v['auc']:.4f}")
