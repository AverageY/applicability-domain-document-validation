#!/usr/bin/env python
"""R20b: equal-target aggregates over R20's per-target arms.

`B_reinstated_only` is scorable on 27 of 39 targets, so the manifest's
MEDIAN(<target>...) aggregation cannot walk it. This reduces R20's per_target
block to the aggregates the manuscript cites. Reads R20 only; fits nothing.

`arms` averages each arm over ITS OWN scorable targets, so its arms do not share
a panel (survivors: 39, reinstated: 27 in condition B). Never compare two
entries of `arms` that differ in `n_targets`. Reinstated-versus-survivor
comparisons come from `matched`, which restricts both sides to the targets where
the reinstated arm is scorable and carries a paired target-level interval on the
error-rate gap.
"""
import json, statistics as st
from pathlib import Path
import numpy as np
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

N_BOOT, SEED = 2000, 42
out["matched"] = {}
for cell in ("B", "C"):
    kept, back = f"{cell}_pruned", f"{cell}_reinstated_only"
    names = sorted(t for t, v in r["per_target"].items() if v.get(kept) and v.get(back))
    if not names:
        continue
    block = {"n_targets": len(names), "targets": names}
    for label, arm in (("survivors", kept), ("reinstated", back)):
        block[label] = {k: float(st.mean([r["per_target"][t][arm][k] for t in names]))
                        for k in ("err_rate", "share_ge07", "median_sim")}
    gap = np.array([r["per_target"][t][kept]["err_rate"]
                    - r["per_target"][t][back]["err_rate"] for t in names])
    rng = np.random.default_rng(SEED)
    draws = gap[rng.integers(0, len(gap), size=(N_BOOT, len(gap)))].mean(axis=1)
    block["err_gap_survivors_minus_reinstated"] = {
        "mean": float(gap.mean()),
        "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    out["matched"][cell] = block

(ROOT / "reports" / "R20b_reinstated_summary.json").write_text(json.dumps(out, indent=2))
for a, v in out["arms"].items():
    print(f"  {a:22} n={v['n_targets']:2d} err={v['err_rate']:.4f} "
          f"sim={v['median_sim']:.4f} auc={v['auc']:.4f}")
for c, m in out["matched"].items():
    s, b, g = m["survivors"], m["reinstated"], m["err_gap_survivors_minus_reinstated"]
    print(f"  matched {c} n={m['n_targets']}: survivors err={s['err_rate']:.4f} "
          f"sim={s['median_sim']:.4f} | reinstated err={b['err_rate']:.4f} "
          f"sim={b['median_sim']:.4f} | gap {g['mean']:+.4f} "
          f"[{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]")
