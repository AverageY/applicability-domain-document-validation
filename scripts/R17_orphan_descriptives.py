#!/usr/bin/env python
"""R17: panel descriptives the manuscript quoted without an artifact behind them.

Each quantity here was computed during analysis and typed into the text rather
than written to reports/. None of them is a new result. This script re-derives
them from the frozen per-compound data and the existing artifacts so that every
number in the manuscript has a producer.

Tier 1: reads data/processed/ and reports/ only. No refitting, no raw data.
Writes only reports/R17_orphan_descriptives.{json,md}
"""
from __future__ import annotations
import json, glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
GATE, ERR = 0.35, 1.0
RNG = np.random.default_rng(42)


def load_ad():
    out = {}
    for f in sorted(glob.glob(str(PROCESSED / "panel_ad_lgbm_*_seen_same.csv"))):
        t = re.search(r"lgbm_(.+)_seen_same", f).group(1)
        c = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_ad_lgbm_{t}_{cell}.csv"
            if p.exists():
                c[cell] = pd.read_csv(p)
        if len(c) == 3:
            out[t] = c
    return out


def load_pred():
    out = {}
    for f in sorted(glob.glob(str(PROCESSED / "panel_lgbm_*_seen_same.csv"))):
        t = re.search(r"lgbm_(.+)_seen_same", f).group(1)
        c = {}
        for cell in CELLS:
            p = PROCESSED / f"panel_lgbm_{t}_{cell}.csv"
            if p.exists():
                c[cell] = pd.read_csv(p, usecols=["doc_id", "pchembl", "pred"])
        if len(c) == 3:
            out[t] = c
    return out


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss if ss > 0 else float("nan")


def boot_ci(v, n=2000):
    v = np.asarray(v, float)
    d = [np.mean(RNG.choice(v, len(v), replace=True)) for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ad, pred = load_ad(), load_pred()
    out = {"n_targets": len(ad), "definitions": {}}

    # --- panel size descriptives ---
    ns = [len(v[c]) for v in ad.values() for c in CELLS]
    pubs = [v[c]["doc_id"].nunique() for v in ad.values() for c in CELLS]
    out["panel"] = {
        "test_n": {"median": float(np.median(ns)), "q1": float(np.percentile(ns, 25)),
                   "q3": float(np.percentile(ns, 75))},
        "publications": {"median": float(np.median(pubs)), "q1": float(np.percentile(pubs, 25)),
                         "q3": float(np.percentile(pubs, 75))},
        "publication_size_median": float(np.median(
            [s for v in ad.values() for s in v["seen_same"].groupby("doc_id").size()])),
    }

    # --- continuous AD metric ---
    out["rho_risk_abs_error"] = {
        c: float(np.mean([spearmanr(1 - v[c]["sim"], v[c]["err"]).statistic for v in ad.values()]))
        for c in CELLS}

    # --- model R2 per cell ---
    out["model_r2"] = {}
    for c in CELLS:
        vals = [r2(v[c]["pchembl"], v[c]["pred"]) for v in pred.values()]
        out["model_r2"][c] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}

        # --- how far a few very poor targets pull the mean down ---
        names = dict(zip(pred, vals))
        low = sorted(names, key=names.get)[:3]
        out["model_r2"][c]["tail"] = {
            "n_below_minus1": int(sum(x < -1 for x in vals)),
            "lowest_3": {t: float(names[t]) for t in low},
            "mean_without_lowest_3": float(np.mean([x for t, x in names.items() if t not in low])),
        }

    # control: the means must match the table computed separately from the same predictions
    table = json.loads((REPORTS / "si_table_s2.json").read_text())["LightGBM"]
    for c in CELLS:
        if abs(table[c]["r2"] - out["model_r2"][c]["mean"]) > 5e-4:
            raise ValueError(f"mean R2 in {c} differs from reports/si_table_s2.json")

    # --- AD drop split by whether the model keeps non-negative R2 in condition B ---
    auc = {t: {c: roc_auc_score(v[c]["err"] > ERR, 1 - v[c]["sim"]) for c in CELLS}
           for t, v in ad.items()}
    r2b = {t: r2(v["unseen_same"]["pchembl"], v["unseen_same"]["pred"]) for t, v in pred.items()}
    for lab, keep in (("r2_ge_0", lambda x: x >= 0), ("r2_lt_0", lambda x: x < 0)):
        sel = [t for t in auc if t in r2b and keep(r2b[t])]
        out.setdefault("ad_drop_by_model_r2", {})[lab] = {
            "n": len(sel),
            "A": float(np.mean([auc[t]["seen_same"] for t in sel])),
            "B": float(np.mean([auc[t]["unseen_same"] for t in sel])),
            "drop": float(np.mean([auc[t]["seen_same"] - auc[t]["unseen_same"] for t in sel])),
        }

    # --- gate: equal-weight inside-minus-outside error gap at 0.35 ---
    out["gate_gap_035"] = {}
    for c in ("seen_same", "unseen_same", "unseen_future"):
        gaps = []
        for v in ad.values():
            d = v[c]
            ins, outs = d[d["sim"] >= GATE], d[d["sim"] < GATE]
            if len(ins) and len(outs):
                gaps.append((ins["err"] > ERR).mean() - (outs["err"] > ERR).mean())
        out["gate_gap_035"][c] = {"mean": float(np.mean(gaps)), "ci": boot_ci(gaps), "n": len(gaps)}

    # --- kinase stratification ---
    cls = {k: v["class"] for k, v in
           json.loads((REPORTS / "target_registry.json").read_text()).items()}
    out["by_class"] = {}
    for grp, is_kin in (("kinase", True), ("non_kinase", False)):
        sel = [t for t in ad if str(cls.get(t, "")).lower().startswith("kin") == is_kin]
        lad = [float(np.mean([auc[t][c] for t in sel])) for c in CELLS]
        out["by_class"][grp] = {"n": len(sel), "A": lad[0], "B": lad[1], "C": lad[2],
                                "drop_AB": lad[0] - lad[1]}

    # --- condition B restricted to the S/S2 panel, without refitting ---
    s_targets = sorted(json.loads((REPORTS / "E3_cell_S_audit.json").read_text())["per_target"])
    sel = [t for t in auc if t in s_targets]
    out["cond_B_plain_restriction"] = {
        "n_targets": len(sel), "auc": float(np.mean([auc[t]["unseen_same"] for t in sel]))}

    # --- swap MAE, averaged from the existing per-target artifact ---
    e2b = json.loads((REPORTS / "E2b_similarity_swap_full.json").read_text())["per_target"]
    mb = float(np.mean([v["mae_A_sub"] for v in e2b.values() if v.get("mae_A_sub") is not None]))
    ma = float(np.mean([v["mae_other_only"] for v in e2b.values() if v.get("mae_other_only") is not None]))
    out["swap_mae"] = {"before": mb, "after": ma, "pct_increase": 100 * (ma - mb) / mb,
                       "n_targets": len(e2b),
                       "source": "mean over E2b_similarity_swap_full.json per_target"}

    (REPORTS / "R17_orphan_descriptives.json").write_text(json.dumps(out, indent=2))
    p = out["panel"]
    print(f"test n   median/Q1/Q3 : {p['test_n']['median']:.0f} / {p['test_n']['q1']:.0f} / {p['test_n']['q3']:.0f}")
    print(f"pubs     median/Q1/Q3 : {p['publications']['median']:.0f} / {p['publications']['q1']:.0f} / {p['publications']['q3']:.0f}")
    print(f"pub size median       : {p['publication_size_median']:.0f}")
    print(f"rho(risk,|err|)       : " + "  ".join(f"{out['rho_risk_abs_error'][c]:+.3f}" for c in CELLS))
    print(f"model R2 median       : " + "  ".join(f"{out['model_r2'][c]['median']:+.3f}" for c in CELLS))
    for lab, v in out["ad_drop_by_model_r2"].items():
        print(f"AD drop {lab:<8} n={v['n']:<3} {v['A']:.3f} -> {v['B']:.3f}  drop {v['drop']:.3f}")
    for c in ("seen_same", "unseen_same"):
        g = out["gate_gap_035"][c]
        print(f"gate gap {c:<13} {g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    for g, v in out["by_class"].items():
        print(f"{g:<11} n={v['n']:<3} {v['A']:.3f} {v['B']:.3f} {v['C']:.3f}  drop {v['drop_AB']:.3f}")
    print(f"cond B on {out['cond_B_plain_restriction']['n_targets']} S-panel targets: "
          f"{out['cond_B_plain_restriction']['auc']:.3f}")
    s = out["swap_mae"]
    print(f"swap MAE {s['before']:.3f} -> {s['after']:.3f}  (+{s['pct_increase']:.0f}%)")
    print("\nwrote reports/R17_orphan_descriptives.json")


if __name__ == "__main__":
    main()
