#!/usr/bin/env python
"""R1: Gate threshold sweep — coverage and error separation at multiple
max-Tanimoto cutoffs, cells A/B/C, 39 targets (pure recombination from the
frozen panel_ad CSVs; no model fits).

The 'gate separates nothing' result is specific to
the low deployed cutoff (0.35); higher cutoffs trade coverage for separation.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS

CELLS = ["seen_same", "unseen_same", "unseen_future"]
THRESHOLDS = [0.30, 0.35, 0.40, 0.50, 0.60, 0.70]


def main():
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])
    data = {c: {"sim": [], "err": []} for c in CELLS}
    for t in names:
        for c in CELLS:
            p = PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv"
            if p.exists():
                df = pd.read_csv(p)
                data[c]["sim"].append(df["sim"].to_numpy())
                data[c]["err"].append(df["err"].to_numpy())
    data = {c: (np.concatenate(v["sim"]), np.concatenate(v["err"]))
            for c, v in data.items()}

    out = {}
    for thr in THRESHOLDS:
        out[str(thr)] = {}
        for c in CELLS:
            sim, err = data[c]
            inside = sim >= thr
            n = len(sim)
            rec = {"coverage": float(inside.mean()), "n_in": int(inside.sum())}
            for lab, m in [("in", inside), ("out", ~inside)]:
                rec[f"rmse_{lab}"] = float(np.sqrt((err[m] ** 2).mean())) if m.sum() else None
                rec[f"prev_{lab}"] = float((err[m] > 1.0).mean()) if m.sum() else None
            out[str(thr)][c] = rec

    (REPORTS / "R1_gate_threshold_sweep.json").write_text(json.dumps(out, indent=2))
    L = ["# R1: Gate threshold sweep (39 targets, frozen data)", "",
         "| threshold | cell | coverage | RMSE in | RMSE out | err-rate in | err-rate out |",
         "|---|---|---|---|---|---|---|"]
    for thr in THRESHOLDS:
        for c in CELLS:
            r = out[str(thr)][c]
            L.append(f"| {thr} | {c} | {r['coverage']:.3f} | {r['rmse_in']:.3f} | "
                     f"{r['rmse_out']:.3f} | {r['prev_in']:.3f} | {r['prev_out']:.3f} |")
    (REPORTS / "R1_gate_threshold_sweep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
