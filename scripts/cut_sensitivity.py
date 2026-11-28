#!/usr/bin/env python
"""Temporal-cut sensitivity for the AD headline.

The primary design anchors the future cell at 2020 (cut=2019). A reviewer can
ask whether the collapse is an artifact of that boundary (COVID-year assay
portfolios, publication shifts, ChEMBL indexing lag). This script re-runs the
matched three-cell AD analysis at later cuts (default 2020-2025), using the
time-consistent build() and the per-fit early-stopped LightGBM from
document_split_matched. For each cut and target: build cells, train, score the
AD (max Tanimoto to the cell's actual training rows), compute the AUC for
>1-log errors. Targets whose cells are not viable at a cut are skipped and
counted. Pooling is equal-target with a target-cluster bootstrap.

Output: reports/cut_sensitivity.json / reports/cut_sensitivity.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix, similarity_to_reference  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import (SEED, build, fit_predict,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)

MAX_TRAIN = 3000
MIN_TRAIN = 300
B = 1000
RNG = np.random.default_rng(7)
CELLS = ("seen_same", "unseen_same", "unseen_future")


def run_target(name: str, cut: int) -> tuple[dict | None, str | None]:
    try:
        pre, fut = build(name, cut)
    except Exception as exc:  # noqa: BLE001
        return None, f"build failed: {type(exc).__name__}"
    tr_s, te_s = seen_cell(pre)
    tr_u, te_u = unseen_cell(pre)
    tr_f, te_f = future_cell(pre, fut)
    n = min(len(tr_s), len(tr_u), len(tr_f), MAX_TRAIN)
    if n < MIN_TRAIN:
        return None, "n_match<300"
    cells = {}
    for cell, tr, te in (("seen_same", tr_s, te_s), ("unseen_same", tr_u, te_u),
                         ("unseen_future", tr_f, te_f)):
        if len(te) < 30 or te["doc_id"].nunique() < 3:
            return None, f"{cell} test too small"
        tr = tr.sample(n=n, random_state=SEED)
        pred = fit_predict(tr, te)
        ref_mat, ref_sums = fingerprint_matrix(tr["smiles"].tolist())
        sim = similarity_to_reference(pred["smiles"].tolist(), ref_mat, ref_sums)
        err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
        y = err > 1.0
        if y.sum() < 5 or (~y).sum() < 5:
            return None, f"{cell} degenerate labels"
        cells[cell] = {"auc": float(roc_auc_score(y, 1.0 - sim)),
                       "n": int(len(pred)),
                       "n_docs": int(pred["doc_id"].nunique())}
    return cells, None


def cluster_boot_delta(per_target: dict, a: str, b: str) -> list[float]:
    names = [t for t in per_target if a in per_target[t] and b in per_target[t]]
    d = np.array([per_target[t][b]["auc"] - per_target[t][a]["auc"] for t in names])
    if len(d) < 5:
        return [None, None]
    draws = [float(np.mean(d[RNG.integers(0, len(d), len(d))])) for _ in range(B)]
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", nargs="*", type=int,
                    default=[2020, 2021, 2022, 2023, 2024, 2025])
    ap.add_argument("--targets", nargs="*", default=None)
    args = ap.parse_args()

    # target list: the primary (cut=2019) panel run's targets
    try:
        primary = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
        names = sorted(primary["targets"])
    except FileNotFoundError:
        reg = json.loads((REPORTS / "target_registry.json").read_text())
        names = sorted(n for n in reg if reg[n].get("target_chembl_id"))
    if args.targets:
        names = [n for n in names if n in args.targets]
    print(f"{len(names)} targets; cuts={args.cuts}", flush=True)

    out = {"cuts": {}, "primary_cut": 2019}
    for cut in args.cuts:
        per, skipped = {}, {}
        for name in names:
            cells, why = run_target(name, cut)
            if cells is None:
                skipped[name] = why
                continue
            per[name] = cells
            print(f"cut={cut} {name:8} A={cells['seen_same']['auc']:.3f} "
                  f"B={cells['unseen_same']['auc']:.3f} "
                  f"C={cells['unseen_future']['auc']:.3f}", flush=True)
        pooled = {}
        for cell in CELLS:
            vals = [per[t][cell]["auc"] for t in per]
            pooled[cell] = {"mean": float(np.mean(vals)) if vals else None,
                            "n": len(vals)}
        for a, b in (("seen_same", "unseen_same"),
                     ("unseen_same", "unseen_future"),
                     ("seen_same", "unseen_future")):
            ci = cluster_boot_delta(per, a, b)
            pooled[f"{a}_minus_{b}"] = {"ci": ci, "n": None}
        out["cuts"][str(cut)] = {"pooled": pooled, "targets": per,
                                 "skipped": skipped}
        m = pooled
        print(f"== cut={cut}: n={len(per)} skipped={len(skipped)} "
              f"A={m['seen_same']['mean']} B={m['unseen_same']['mean']} "
              f"C={m['unseen_future']['mean']}", flush=True)

    (REPORTS / "cut_sensitivity.json").write_text(json.dumps(out, indent=2))
    lines = ["# Temporal-cut sensitivity (AD headline, LGBM, equal-target pooling)",
             "", "Each difference is the later condition minus the earlier one. In `cut_sensitivity.json`, a key named x_minus_y therefore holds y minus x.",
             "", "| cut | n targets | A: seen | B: unseen-same | C: future | "
             "Δ B−A [CI] | Δ C−B [CI] | Δ C−A [CI] |", "|---|---|---|---|---|---|---|---|"]
    for cut, blk in out["cuts"].items():
        m = blk["pooled"]
        def f(k): 
            v = m[k]["mean"]
            return "—" if v is None else f"{v:.3f}"
        def d(k):
            ci = m[k]["ci"]
            return "—" if not ci or ci[0] is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
        lines.append(f"| {cut} | {m['seen_same']['n']} | {f('seen_same')} | "
                     f"{f('unseen_same')} | {f('unseen_future')} | "
                     f"{d('seen_same_minus_unseen_same')} | "
                     f"{d('unseen_same_minus_unseen_future')} | "
                     f"{d('seen_same_minus_unseen_future')} |")
    (REPORTS / "cut_sensitivity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
