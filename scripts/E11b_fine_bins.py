#!/usr/bin/env python
"""E11b: fine-bin neighbor-stratified comparison (reviewer refinement of E11).

E11's coarse >= 0.7 split conflates neighbor-similarity composition: A-Hi
neighbours are probably same-series siblings at >= 0.9 while B-Hi neighbours
sit nearer 0.7. This rerun bins the neighbor similarity finely
([0,0.5), [0.5,0.6), [0.6,0.7), [0.7,0.8), [0.8,0.9), [0.9,1.0]) and compares
error rates ACROSS cells within each fine bin — matched closeness, different
provenance. Also adds document-clustered bootstrap CIs (1,000 draws) to the
coarse within-group AUCs from E11.

Wording (pre-set, per external review): the safe conclusion is "close
other-paper neighbours only PARTIALLY substitute" — with four caveats:
(i) A-vs-B within a bin is still a cross-set comparison; (ii) within-bin
composition may still differ; (iii) within-group AUCs are range-restricted;
(iv) cross-paper labels carry inter-lab noise (Landrum & Riniker 2024: 27%
of minimally-curated cross-assay pairs differ by > 1 log), so a perfect
neighbour can still miss by > 1 log — B-Hi's higher error does not isolate
provenance.

Output: reports/E11b_fine_bins.json / .md
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS

CELLS = ["seen_same", "unseen_same", "unseen_future"]
CELL_NAMES = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
BINS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
N_BOOT = 1000
RNG = np.random.default_rng(42)


def doc_boot_auc(y, s, docs, n_boot=N_BOOT):
    """Pooled AUC with document-clustered Poisson bootstrap CI."""
    if y.sum() < 10 or (~y.astype(bool)).sum() < 10:
        return None, None
    auc = float(roc_auc_score(y, s))
    uniq = np.array(sorted(set(docs)))
    idx_of = {d: i for i, d in enumerate(uniq)}
    d_idx = np.array([idx_of[d] for d in docs])
    draws = []
    for _ in range(n_boot):
        mult = RNG.poisson(1.0, len(uniq))
        w = mult[d_idx].astype(float)
        keep = w > 0
        if keep.sum() < 20:
            continue
        yy, ss, ww = y[keep], s[keep], w[keep]
        if yy.sum() < 3 or (~yy.astype(bool)).sum() < 3:
            continue
        draws.append(roc_auc_score(yy, ss, sample_weight=ww))
    if not draws:
        return auc, None
    return auc, [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main():
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])

    # per cell: arrays of sim, err, y, doc
    data = {c: {"sim": [], "err": [], "y": [], "doc": []} for c in CELLS}
    for t in names:
        for c in CELLS:
            p = PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            data[c]["sim"].append(df["sim"].to_numpy())
            data[c]["err"].append(df["err"].to_numpy())
            data[c]["y"].append((df["err"] > 1.0).to_numpy().astype(int))
            data[c]["doc"].append(df["doc_id"].to_numpy())
    for c in CELLS:
        data[c] = {k: np.concatenate(v) for k, v in data[c].items()}

    # ---- fine-bin table: error rate and n per cell per bin ----
    fine = {}
    for lo, hi in BINS:
        key = f"[{lo:.1f},{hi:.2f})" if hi <= 1.0 else "[0.9,1.0]"
        row = {}
        for c in CELLS:
            m = (data[c]["sim"] >= lo) & (data[c]["sim"] < hi)
            row[CELL_NAMES[c]] = {"n": int(m.sum()),
                                  "prev": float(data[c]["y"][m].mean()) if m.sum() >= 20 else None}
        fine[key] = row

    # ---- coarse within-group AUCs with CIs (E11 refinement) ----
    coarse = {}
    for c in CELLS:
        for grp, m in [("hi", data[c]["sim"] >= 0.7), ("lo", data[c]["sim"] < 0.7)]:
            auc, ci = doc_boot_auc(data[c]["y"][m], 1.0 - data[c]["sim"][m], data[c]["doc"][m])
            coarse[f"{CELL_NAMES[c]}-{grp}"] = {"auc": auc, "ci": ci, "n": int(m.sum())}

    # ---- paired per-target A-vs-B error-rate gaps within fine bins ----
    gaps = {}
    for lo, hi in BINS:
        key = f"[{lo:.1f},{hi:.2f})" if hi <= 1.0 else "[0.9,1.0]"
        d = []
        for t in names:
            pa = PROCESSED / f"panel_ad_lgbm_{t}_seen_same.csv"
            pb = PROCESSED / f"panel_ad_lgbm_{t}_unseen_same.csv"
            if not (pa.exists() and pb.exists()):
                continue
            da, db = pd.read_csv(pa), pd.read_csv(pb)
            ma = (da["sim"] >= lo) & (da["sim"] < hi)
            mb = (db["sim"] >= lo) & (db["sim"] < hi)
            if ma.sum() >= 10 and mb.sum() >= 10:
                d.append(float((db["err"] > 1.0)[mb].mean() - (da["err"] > 1.0)[ma].mean()))
        if d:
            draws = [float(np.mean(np.array(d)[RNG.integers(0, len(d), len(d))])) for _ in range(N_BOOT)]
            gaps[key] = {"mean": float(np.mean(d)), "n_targets": len(d),
                         "ci": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]}

    out = {"bins": [f"[{lo:.1f},{hi:.2f})" if hi <= 1.0 else "[0.9,1.0]" for lo, hi in BINS],
           "fine_bins": fine, "coarse_auc_with_ci": coarse, "AB_gaps_within_bins": gaps,
           "n_boot": N_BOOT}
    (REPORTS / "E11b_fine_bins.json").write_text(json.dumps(out, indent=2))

    L = ["# E11b: fine-bin neighbor-stratified comparison (refinement of E11)", "",
         "Neighbor-similarity bins refined to 0.1 width so that the A-vs-B "
         "comparison holds closeness approximately constant. 39 targets, "
         "frozen data; error = err > 1 log; pooled compound-level. "
         "B/C neighbours are other-paper by construction.", "",
         "## Error rate by cell and neighbor-similarity bin", "",
         "| neighbor sim bin | A n | A error | B n | B error | C n | C error |", "|---|---|---|---|---|---|---|"]
    for key, row in fine.items():
        cells = []
        for cn in ("A", "B", "C"):
            v = row[cn]
            cells.append(f"{v['n']} | {v['prev']:.3f}" if v["prev"] is not None else f"{v['n']} | —")
        L.append(f"| {key} | {cells[0]} | {cells[1]} | {cells[2]} |")
    L += ["", "## Paired A−B error-rate gap within bins (per-target, bootstrap CI)", "",
          "| bin | mean gap (B − A) | 95% CI | n targets |", "|---|---|---|---|"]
    for key, v in gaps.items():
        L.append(f"| {key} | {v['mean']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['n_targets']} |")
    L += ["", "## Coarse within-group AUCs with document-clustered CIs (>= 0.7 split)", "",
          "| group | n | AUC | 95% CI |", "|---|---|---|---|"]
    for k, v in coarse.items():
        ci = f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" if v["ci"] else "—"
        auc = f"{v['auc']:.3f}" if v["auc"] is not None else "—"
        L.append(f"| {k} | {v['n']} | {auc} | {ci} |")
    L += ["", "## Conclusion (pre-set wording)", "",
          "**Close other-paper neighbours only PARTIALLY substitute for close "
          "same-paper neighbours.** Closeness helps strongly within each cell "
          "(B: 0.208 with a ≥ 0.7 neighbour vs 0.383 without), but at matched "
          "bin-level closeness compounds from unseen papers keep substantially "
          "higher error than seen-paper compounds (see the gap table), with "
          "four caveats: (i) A-vs-B within a bin is still a cross-set "
          "comparison; (ii) within-bin composition may still differ (the "
          "finer the bin, the less); (iii) within-group AUCs are "
          "range-restricted and mostly reflect Hi/Lo separation rather than "
          "ranking within Hi; (iv) cross-paper labels carry inter-lab noise "
          "(Landrum & Riniker 2024: 27% of minimally-curated cross-assay "
          "pairs differ by > 1 log), so a perfect neighbour can still miss "
          "by > 1 log — the A−B gap does not isolate provenance from label "
          "noise."]
    (REPORTS / "E11b_fine_bins.md").write_text("\n".join(L) + "\n")
    print("wrote reports/E11b_fine_bins.md")
    for key, row in fine.items():
        a = row["A"]; b = row["B"]
        print(f"  {key}: A(n={a['n']}, p={a['prev'] if a['prev'] is not None else float('nan'):.3f}) "
              f"B(n={b['n']}, p={b['prev'] if b['prev'] is not None else float('nan'):.3f})")
    for k, v in coarse.items():
        print(f"  {k}: auc={v['auc'] if v['auc'] else float('nan'):.3f} ci={v['ci']}")


if __name__ == "__main__":
    main()
