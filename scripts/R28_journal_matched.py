#!/usr/bin/env python
"""R28: all-document baseline on the journal-only target panel.

R26 refits conditions A, B and C after filtering to documents with a journal
record, but only 30 of 39 targets have viable journal-only cells. Comparing the
R26 ladder to the 39-target all-document ladder confounds document type with
losing nine targets. This reduces the all-document panel to the same 30 targets
so the two ladders are paired.

Reads only frozen outputs: R26's per-target keys and the 39-target panel AD
AUCs. Fits nothing.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
B = 2000
SEED = 42
CELLS = {"A": "seen_same", "B": "unseen_same", "C": "unseen_future"}


def main() -> int:
    r26 = json.loads((REPORTS / "R26_journal_only.json").read_text())
    panel = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
    names = sorted(r26["per_target"])
    out = {"source": ["R26_journal_only.json", "panel_ad_pool_lgbm.json"],
           "n_targets": len(names), "targets": names,
           "excluded": sorted(set(panel) - set(names)),
           "definition": ("all-document condition A/B/C AUC reduced to the 30 "
                          "targets with viable journal-only cells; equal weight "
                          "per target; target-level percentile bootstrap"),
           "cells": {}, "journal_minus_all_document": {}}
    rng = np.random.default_rng(SEED)
    for cell, key in CELLS.items():
        vals = np.array([panel[t][key]["auc"] for t in names], dtype=float)
        draws = vals[rng.integers(0, len(vals), size=(B, len(vals)))].mean(axis=1)
        out["cells"][cell] = {
            "auc": float(vals.mean()),
            "ci": [float(np.percentile(draws, 2.5)),
                   float(np.percentile(draws, 97.5))],
            "n_targets": int(len(vals)),
            "journal_only_auc": r26["equal_target"][cell]["auc"],
        }
        out["journal_minus_all_document"][cell] = (
            r26["equal_target"][cell]["auc"] - float(vals.mean()))
    out["journal_minus_all_document"]["A_to_B_step_all_document"] = (
        out["cells"]["A"]["auc"] - out["cells"]["B"]["auc"])
    out["journal_minus_all_document"]["A_to_B_step_journal_only"] = (
        r26["equal_target"]["A"]["auc"] - r26["equal_target"]["B"]["auc"])
    (REPORTS / "R28_journal_matched.json").write_text(json.dumps(out, indent=2))
    for c in CELLS:
        d = out["cells"][c]
        print(f"  {c}: all-document {d['auc']:.3f} {d['ci']} | "
              f"journal-only {d['journal_only_auc']:.3f} | "
              f"delta {out['journal_minus_all_document'][c]:+.3f}")
    print(f"wrote reports/R28_journal_matched.json  n={len(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
