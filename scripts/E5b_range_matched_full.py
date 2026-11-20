#!/usr/bin/env python
"""E5b: Range-matched same-doc vs other-doc AD.

REVIEWER CONCERN (fixed before running): in ChEMBL, high similarity almost
implies same paper, so AD_other's chance AUC (0.501) may be range restriction
— the other-doc score simply never reaches the high-similarity region where
errors are rare.

TEST:
  1. Quantify the premise: distribution of sim_same vs sim_other; share of
     test compounds whose best other-doc neighbor is >= 0.6 / >= 0.7.
  2. Restrict both scores to COMMON-SUPPORT similarity bins (0.05-wide bins
     where both scores have >= 20 pooled compounds) and recompute AUCs.
  3. Per-bin error rates: P(err > 1 | sim_same in bin b) vs
     P(err > 1 | sim_other in bin b) for every common bin — the direct
     matched-similarity comparison.
  4. AUC of AD_other restricted to compounds whose sim_other >= 0.6: among
     compounds with a HIGH-similarity other-doc neighbor, is error rarer?

PASS (document beyond range): in common bins the same-doc error rate is
clearly below the other-doc rate, and AUC_other on common support stays near
0.5 while AUC_same stays high.
FAIL (range explanation): the curves overlap in common bins — equal-similarity
other-doc neighbors predict error as well as same-doc ones.

Output: reports/E5b_range_matched.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, build, seen_cell  # noqa: E402
from E5_coverage_conditioning import compute_ad_split  # noqa: E402

TARGETS = ['ABL1', 'ACHE', 'AKT1', 'ALOX5', 'AURKA', 'BRAF', 'BTK', 'CDK4', 'CDK9', 'CHK1', 'COX2', 'DPP4', 'EGFR', 'ERALPHA', 'ERK2', 'FGFR1', 'FXA', 'GR', 'GSK3B', 'IGF1R', 'JAK1', 'JAK2', 'JAK3', 'KDR', 'LCK', 'MAOA', 'MAPK14', 'MET', 'MTOR', 'PDE5A', 'PIK3CA', 'PIK3CB', 'PIK3CD', 'PIM1', 'ROCK1', 'SRC', 'SYK', 'THROMBIN', 'TYK2']
BIN_W = 0.05
MIN_BIN_N = 20


def main():
    t0 = time.time()
    rows = []
    for name in TARGETS:
        try:
            pre, _ = build(name, CUT)
            tr, te = seen_cell(pre)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        pred_p = PROCESSED / f"panel_lgbm_{name}_seen_same.csv"
        if not pred_p.exists() or len(pd.read_csv(pred_p)) != len(te):
            print(f"  skip {name}: prediction alignment", flush=True)
            continue
        pred = pd.read_csv(pred_p)
        err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
        y = (err > 1.0)
        sim_same, sim_other, sim_full = compute_ad_split(tr, te)
        for i in range(len(te)):
            rows.append({"target": name, "y": int(y[i]), "err": float(err[i]),
                         "sim_same": float(sim_same[i]), "sim_other": float(sim_other[i]),
                         "sim_full": float(sim_full[i])})
        print(f"  {name:8} n={len(te)}  same>=0.6: {(sim_same>=0.6).mean():.2f}  "
              f"other>=0.6: {(sim_other>=0.6).mean():.2f}", flush=True)

    df = pd.DataFrame(rows)
    print(f"pooled n = {len(df)} compounds across {df['target'].nunique()} targets")

    # ---- 1. premise quantification ----
    premise = {
        "share_sim_same_ge_06": float((df["sim_same"] >= 0.6).mean()),
        "share_sim_other_ge_06": float((df["sim_other"] >= 0.6).mean()),
        "share_sim_same_ge_07": float((df["sim_same"] >= 0.7).mean()),
        "share_sim_other_ge_07": float((df["sim_other"] >= 0.7).mean()),
        "share_same_ge_other": float((df["sim_same"] >= df["sim_other"]).mean()),
        "median_sim_same": float(df["sim_same"].median()),
        "median_sim_other": float(df["sim_other"].median()),
    }

    # ---- 2. common-support bins ----
    bins = np.arange(0.0, 1.0 + BIN_W, BIN_W)
    df["bin_same"] = np.digitize(df["sim_same"], bins) - 1
    df["bin_other"] = np.digitize(df["sim_other"], bins) - 1
    common = []
    for b in range(len(bins) - 1):
        n_same = int((df["bin_same"] == b).sum())
        n_other = int((df["bin_other"] == b).sum())
        if n_same >= MIN_BIN_N and n_other >= MIN_BIN_N:
            common.append(b)
    lo = bins[min(common)] if common else None
    hi = bins[max(common) + 1] if common else None

    in_cs_same = df["bin_same"].isin(common)
    in_cs_other = df["bin_other"].isin(common)

    def auc_on(mask, score_col):
        sub = df[mask]
        if sub["y"].sum() < 10 or (sub["y"] == 0).sum() < 10:
            return None, len(sub)
        return float(roc_auc_score(sub["y"].to_numpy(), 1.0 - sub[score_col].to_numpy())), len(sub)

    auc_same_cs, n_same_cs = auc_on(in_cs_same, "sim_same")
    auc_other_cs, n_other_cs = auc_on(in_cs_other, "sim_other")
    auc_same_all, _ = auc_on(pd.Series(True, index=df.index), "sim_same")
    auc_other_all, _ = auc_on(pd.Series(True, index=df.index), "sim_other")

    # ---- 3. per-bin error rates in common bins ----
    bin_table = []
    for b in common:
        ms, mo = df["bin_same"] == b, df["bin_other"] == b
        if ms.sum() < MIN_BIN_N or mo.sum() < MIN_BIN_N:
            continue
        bin_table.append({
            "bin": f"[{bins[b]:.2f}, {bins[b+1]:.2f})",
            "rate_same": float(df.loc[ms, "y"].mean()),
            "n_same": int(ms.sum()),
            "rate_other": float(df.loc[mo, "y"].mean()),
            "n_other": int(mo.sum()),
        })

    # ---- 4. high-similarity other-doc neighbors ----
    hi_other = df["sim_other"] >= 0.6
    hi_result = {
        "n_sim_other_ge_06": int(hi_other.sum()),
        "err_rate_other_ge_06": float(df.loc[hi_other, "y"].mean()) if hi_other.sum() else None,
        "err_rate_other_lt_06": float(df.loc[~hi_other, "y"].mean()),
        "auc_other_ge_06": None,
    }
    if hi_other.sum() >= 40:
        sub = df[hi_other]
        if sub["y"].sum() >= 10 and (sub["y"] == 0).sum() >= 10:
            hi_result["auc_other_ge_06"] = float(roc_auc_score(
                sub["y"].to_numpy(), 1.0 - sub["sim_other"].to_numpy()))
    # their same-doc similarity (are high-other-sim compounds also high-same-sim?)
    if hi_other.sum():
        hi_result["median_sim_same_of_those"] = float(df.loc[hi_other, "sim_same"].median())

    # ---- verdict (pre-set) ----
    if bin_table:
        gaps = [r["rate_other"] - r["rate_same"] for r in bin_table
                if r["n_same"] >= MIN_BIN_N and r["n_other"] >= MIN_BIN_N]
        mean_gap = float(np.mean(gaps))
        curves_separate = mean_gap > 0.05  # same-doc bin has >=5pp fewer errors
    else:
        mean_gap, curves_separate = None, False
    other_flat = auc_other_cs is not None and auc_other_cs < 0.55
    same_high = auc_same_cs is not None and auc_same_cs > 0.60

    # ---- 5. DECONFOUNDED test: within same-doc similarity bands, does
    # other-doc similarity rank errors at all? (The raw bin table above is
    # compositional: the two columns are different compounds whose values on
    # the OTHER score differ.) ----
    within = []
    df["band_same"] = np.digitize(df["sim_same"], np.arange(0.0, 1.0, 0.1)) - 1
    for b in range(10):
        m = df["band_same"] == b
        sub = df[m]
        if len(sub) < 60 or sub["y"].sum() < 10 or (sub["y"] == 0).sum() < 10:
            continue
        if sub["sim_other"].nunique() < 5:
            continue
        a = float(roc_auc_score(sub["y"].to_numpy(), 1.0 - sub["sim_other"].to_numpy()))
        a_s = float(roc_auc_score(sub["y"].to_numpy(), 1.0 - sub["sim_same"].to_numpy()))
        within.append({"same_band": f"[{0.1*b:.1f},{0.1*b+0.1:.1f})", "n": len(sub),
                       "auc_other_within": a, "auc_same_within": a_s})
    within_auc_other = float(np.mean([w["auc_other_within"] for w in within])) if within else None

    # ---- 6. 2x2 error table: same-doc coverage x other-doc coverage ----
    sm, om = df["sim_same"] >= 0.6, df["sim_other"] >= 0.6
    xtab = {}
    for lab, m in [("same_hi_other_hi", sm & om), ("same_hi_other_lo", sm & ~om),
                   ("same_lo_other_hi", ~sm & om), ("same_lo_other_lo", ~sm & ~om)]:
        xtab[lab] = {"n": int(m.sum()), "err_rate": float(df.loc[m, "y"].mean()) if m.sum() else None}

    if within_auc_other is not None and within_auc_other < 0.55 and other_flat and same_high:
        verdict = ("PASS (document beyond range): even within same-doc similarity bands "
                   "the other-doc score carries no rank information (mean within-band "
                   "AUC < 0.55), and on common support AD_other stays at chance while "
                   "AD_same stays high. The E5 same/other split is not range restriction.")
    elif within_auc_other is not None and within_auc_other > 0.58:
        verdict = ("FAIL (range/similarity explanation): within same-doc bands the "
                   "other-doc score still ranks errors (mean within-band AUC > 0.58) — "
                   "general chemical similarity, not same-paper membership, carries "
                   "much of the signal.")
    else:
        verdict = ("INCONCLUSIVE — partial conditional signal; report the within-band "
                   "AUCs and the 2x2 table.")

    out = {"n_compounds": len(df), "targets": sorted(df["target"].unique()),
           "premise": premise, "common_bins": [f"[{bins[b]:.2f},{bins[b+1]:.2f})" for b in common],
           "aucs": {"same_all": auc_same_all, "other_all": auc_other_all,
                    "same_common_support": auc_same_cs, "other_common_support": auc_other_cs,
                    "n_same_cs": n_same_cs, "n_other_cs": n_other_cs},
           "bin_table": bin_table, "high_sim_other": hi_result,
           "within_band": within,
           "mean_within_band_auc_other": within_auc_other,
           "cross_tab": xtab,
           "mean_bin_gap_other_minus_same": mean_gap,
           "note_bin_table": "the raw bin table is COMPOSITIONAL/confounded: its "
                             "two columns are different compounds (a compound in a "
                             "low same-doc bin usually sits in a high other-doc "
                             "bin). Use the within-band AUCs and the 2x2 table "
                             "for the unconfounded comparison.",
           "verdict": verdict,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E5b_range_matched_full.json").write_text(json.dumps(out, indent=2))

    L = ["# E5b: Range-matched same-doc vs other-doc AD", "",
         f"n = {len(df)} test compounds, {len(out['targets'])} targets, cell A, "
         "frozen cells/predictions.", "",
         "## Premise check (is high similarity almost always same-paper?)", "",
         "| quantity | value |", "|---|---|"]
    for k, v in premise.items():
        L.append(f"| {k} | {v:.3f} |")
    L += ["", "## AUCs (error > 1 log)", "",
          "| score | all compounds | common support only |", "|---|---|---|",
          f"| AD_same | {auc_same_all:.3f} | {auc_same_cs:.3f} (n={n_same_cs}) |",
          f"| AD_other | {auc_other_all:.3f} | {auc_other_cs:.3f} (n={n_other_cs}) |",
          "", f"Common-support bins ({BIN_W}-wide, >= {MIN_BIN_N} compounds per score): "
          f"{', '.join(out['common_bins']) if out['common_bins'] else 'none'}", "",
          "## Per-bin error rates at matched similarity", "",
          "| similarity bin | P(err>1 \\| same-doc sim in bin) | n | "
          "P(err>1 \\| other-doc sim in bin) | n |", "|---|---|---|---|---|"]
    for r in bin_table:
        L.append(f"| {r['bin']} | {r['rate_same']:.3f} | {r['n_same']} | "
                 f"{r['rate_other']:.3f} | {r['n_other']} |")
    if mean_gap is not None:
        L += ["", f"Mean gap (other-doc rate − same-doc rate) across common bins: "
              f"{mean_gap:+.3f}. **Caution: this table is compositional** — the two "
              "columns are different compounds (a compound whose best same-doc "
              "neighbour is weak usually has a strong other-doc neighbour, and vice "
              "versa), so the gap mixes the scores. The unconfounded tests are below."]
    L += ["", "## Within same-doc similarity bands: does other-doc similarity rank errors?",
          "", "| same-doc band | n | AUC of sim_other within band | AUC of sim_same within band |",
          "|---|---|---|---|"]
    for w in within:
        L.append(f"| {w['same_band']} | {w['n']} | {w['auc_other_within']:.3f} | "
                 f"{w['auc_same_within']:.3f} |")
    if within_auc_other is not None:
        L += ["", f"Mean within-band AUC of the other-doc score: {within_auc_other:.3f} "
              "(0.5 = no conditional signal beyond same-doc similarity)."]
    L += ["", "## 2x2 error rates (same-doc / other-doc coverage at 0.6)", "",
          "| group | n | P(err > 1) |", "|---|---|---|"]
    for lab in ("same_hi_other_hi", "same_hi_other_lo", "same_lo_other_hi", "same_lo_other_lo"):
        v = xtab[lab]
        er = f"{v['err_rate']:.3f}" if v["err_rate"] is not None else "—"
        L.append(f"| {lab} | {v['n']} | {er} |")
    L += ["", "Key cell: same_lo_other_hi vs same_lo_other_lo — among compounds "
          "poorly covered by their own paper, does a strong other-paper "
          "neighbour reduce error?"]
    L += ["", "## High-similarity other-doc neighbors", "",
          f"Compounds with sim_other >= 0.6: {hi_result['n_sim_other_ge_06']} "
          f"({100*premise['share_sim_other_ge_06']:.1f}% of all); their error rate "
          f"{hi_result['err_rate_other_ge_06'] if hi_result['err_rate_other_ge_06'] is not None else float('nan'):.3f} "
          f"vs {hi_result['err_rate_other_lt_06']:.3f} for the rest; "
          f"AUC of sim_other within this subset: "
          f"{hi_result['auc_other_ge_06'] if hi_result['auc_other_ge_06'] is not None else float('nan'):.3f}; "
          f"their median sim_same: {hi_result.get('median_sim_same_of_those', float('nan')):.3f}.", "",
          f"**Verdict: {verdict}**"]
    (REPORTS / "E5b_range_matched_full.md").write_text("\n".join(L) + "\n")
    print(f"wrote reports/E5b_range_matched.md ({time.time()-t0:.0f}s)")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
