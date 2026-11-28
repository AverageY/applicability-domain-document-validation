#!/usr/bin/env python
"""R18: the last manuscript numbers that lacked a producer.

Covers the within-publication rare-event share, the naive below-chance
expectation, the Butina retention range across constructions, the recomputed
document retention on the >=5-member subset, and the gate gap at 0.35 under a
publication-level bootstrap.

Tier 1. Writes only reports/R18_remaining_descriptives.{json,md}
"""
from __future__ import annotations
import json, glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
GATE, ERR = 0.35, 1.0
RNG = np.random.default_rng(42)


def ad_frames():
    out = {}
    for f in sorted(glob.glob(str(PROCESSED / "panel_ad_lgbm_*_seen_same.csv"))):
        t = re.search(r"lgbm_(.+)_seen_same", f).group(1)
        c = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_ad_lgbm_{t}_{cell}.csv"
            if p.exists(): c[cell] = pd.read_csv(p)
        if len(c) == 3: out[t] = c
    return out


def pred_frames():
    out = {}
    for f in sorted(glob.glob(str(PROCESSED / "panel_lgbm_*_seen_same.csv"))):
        t = re.search(r"lgbm_(.+)_seen_same", f).group(1)
        c = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_lgbm_{t}_{cell}.csv"
            if p.exists(): c[cell] = pd.read_csv(p, usecols=["doc_id", "pchembl", "pred"])
        if len(c) == 3: out[t] = c
    return out


def main():
    ad, pred = ad_frames(), pred_frames()
    out = {"n_targets": len(ad)}

    # --- within-publication rare-event share ---------------------------------
    # residual from the molecule's own publication mean, share exceeding 1 log
    shares = {}
    for c in CELLS:
        per = []
        for v in pred.values():
            d = v[c]
            g = d.groupby("doc_id")
            resid = (d["pchembl"] - g["pchembl"].transform("mean")) - \
                    (d["pred"] - g["pred"].transform("mean"))
            per.append(float((resid.abs() > ERR).mean()))
        shares[c] = {"mean": float(np.mean(per)), "min": float(np.min(per)),
                     "max": float(np.max(per)), "median": float(np.median(per))}
    out["within_publication_rare_event_share"] = shares

    # --- naive below-chance expectation --------------------------------------
    # how many of the target-condition cells would fall below 0.45 if each cell's
    # AUC were centred at 0.5 with the spread the permutation null reports
    e7 = json.loads((REPORTS / "E7_permutation_null.json").read_text())["results"]
    from math import erf, sqrt
    exp_naive = 0.0
    for cell in e7.values():
        sd = cell.get("null_sd")
        if sd and sd > 0:
            z = (0.45 - 0.5) / sd
            exp_naive += 0.5 * (1 + erf(z / sqrt(2)))
    out["below_045_expected_under_naive_null"] = exp_naive
    out["n_cells"] = len(e7)

    # --- Butina retention range across constructions -------------------------
    e4 = json.loads((REPORTS / "E4_group_means.json").read_text())["retention"]
    bu = [v for k, v in e4.items() if "butina" in k.lower()]
    vals = [x for d in bu for x in d.values() if isinstance(x, (int, float)) and np.isfinite(x)]
    out["butina_retention"] = {"values": sorted(float(v) for v in vals),
                               "min": float(np.min(vals)), "max": float(np.max(vals))}
    doc5 = e4.get("document_min5", {})
    out["document_min5_retention"] = {k: v for k, v in doc5.items()
                                      if isinstance(v, (int, float)) and np.isfinite(v)}

    # --- gate gap at 0.35 under a publication-level bootstrap ----------------
    out["gate_gap_035_publication_bootstrap"] = {}
    for c in ("seen_same", "unseen_same"):
        pool = []
        for v in ad.values():
            d = v[c]
            for doc, grp in d.groupby("doc_id"):
                ins, outs = grp[grp["sim"] >= GATE], grp[grp["sim"] < GATE]
                if len(ins) and len(outs):
                    pool.append((ins["err"] > ERR).mean() - (outs["err"] > ERR).mean())
        pool = np.asarray(pool, float)
        draws = [float(np.mean(RNG.choice(pool, len(pool), replace=True))) for _ in range(2000)]
        out["gate_gap_035_publication_bootstrap"][c] = {
            "mean": float(pool.mean()), "n_publications": int(len(pool)),
            "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}

    (REPORTS / "R18_remaining_descriptives.json").write_text(json.dumps(out, indent=2))
    w = out["within_publication_rare_event_share"]
    print("within-publication residual >1 log (share of compounds):")
    for c in CELLS:
        print(f"   {c:<15} mean {100*w[c]['mean']:.1f}%  range {100*w[c]['min']:.1f}-{100*w[c]['max']:.1f}%")
    print(f"\nbelow-0.45 cells expected under a null centred at 0.5: {exp_naive:.1f} of {len(e7)}")
    b = out["butina_retention"]
    print(f"Butina retention across constructions: {b['min']:.2f} to {b['max']:.2f}")
    print(f"document_min5 retention: " + ", ".join(f"{k}={v:.2f}" for k, v in out['document_min5_retention'].items()))
    for c, v in out["gate_gap_035_publication_bootstrap"].items():
        print(f"gate gap {c:<13} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  (n_pub={v['n_publications']})")
    print("\nwrote reports/R18_remaining_descriptives.json")


if __name__ == "__main__":
    main()
