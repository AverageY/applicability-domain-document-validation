#!/usr/bin/env python
"""E11: Neighbor-stratified AD performance in cells A, B, C.

REVIEWER DESIGN (fixed before running): cells B and C contain compounds that
DO have a close (>= 0.7 Tanimoto) OTHER-paper training neighbour (8% and 4%).
Compare the AD's within-group behaviour for compounds WITH vs WITHOUT such a
neighbour. The clean apples-to-apples is A-Hi (close SAME-paper neighbour)
vs B-Hi (close OTHER-paper neighbour): same score range, different
provenance.

Reported per cell (A/B/C) and per group (sim >= 0.7 primary; >= 0.6
secondary), pooled over the 39 frozen panel targets:
  - n, error prevalence (err > 1 log), MAE
  - within-group AD AUC (compound-pooled; the score still varies within the
    group, so this is not degenerate)
  - per-target equal-target AUC where viable (n_pos, n_neg >= 5 in group)

PRE-SET INTERPRETATION RULES (on the >= 0.7 split):
  closeness-operative:  B-Hi error rate within ~0.05 absolute of A-Hi AND
                        within-group AUC(B-Hi) >= 0.60 — close neighbours
                        support the model and the AD wherever they come from;
                        paper is a proxy for series coverage.
  provenance-matters:   B-Hi error rate >= A-Hi + 0.10 OR
                        within-group AUC(B-Hi) < 0.55 — even a close
                        other-paper neighbour does not restore prediction or
                        AD skill; same-paper provenance matters beyond
                        similarity.
  mixed:                anything else; report both quantities.

Output: reports/E11_neighbor_stratified.json / .md
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS

def honest_reading(r07: dict) -> list[str]:
    """The '## Honest reading' section, with every number taken from this run.

    Kept in the producer (rather than hand-added to the .md afterwards) so a
    rerun cannot silently drop it or leave it stale.
    """
    a, b, c = r07["A"], r07["B"], r07["C"]
    b_share = b["hi"]["n"] / (b["hi"]["n"] + b["lo"]["n"])
    pooled_a = json.loads(
        (REPORTS / "panel_ad_pool_lgbm.json").read_text())["pooled"]["seen_same"]["mean_auc"]
    return [
        "## Honest reading", "",
        f"1. **The reviewer's decisive comparison**: B-Hi (close OTHER-paper "
        f"neighbour) has within-group AD AUC **{b['hi']['auc_pooled']:.3f} — chance** "
        f"— versus A-Hi {a['hi']['auc_pooled']:.3f}, and an error rate "
        f"**{b['hi']['prev']:.3f} — more than double A-Hi's {a['hi']['prev']:.3f}**. A "
        "close other-paper neighbour does not restore either the model's accuracy or "
        "the AD's ranking skill. Per the pre-set rule, provenance matters beyond "
        "similarity.",
        f"2. **But closeness is not nothing**: within cell B itself, compounds WITH a "
        f"≥ {THRESHOLDS[0]} other-paper neighbour have roughly half the error rate "
        f"of those without ({b['hi']['prev']:.3f} vs {b['lo']['prev']:.3f}). Close "
        "other-paper analogues partially support the model; they just fall far short "
        "of same-paper analogues. C shows the same partial pattern "
        f"({c['hi']['prev']:.3f} vs {c['lo']['prev']:.3f}).",
        f"3. **Mechanistic detail worth keeping**: in cell A the within-group AUCs "
        f"({a['hi']['auc_pooled']:.3f} Hi / {a['lo']['auc_pooled']:.3f} Lo) show the "
        f"AD ranks poorly WITHIN each regime — its {pooled_a:.3f} pooled AUC comes "
        "mostly from the BETWEEN-regime separation (error "
        f"{a['hi']['prev']:.3f} with a close same-paper neighbour vs "
        f"{a['lo']['prev']:.3f} without). The AD is, to first order, a detector of "
        "\"does this compound have a close same-paper neighbour\" — which is exactly "
        "why it collapses when that regime disappears.",
        f"4. **Caveat**: A-Hi and B-Hi are drawn from different test sets "
        f"(scaffold-split vs document-holdout), and B-Hi compounds ({b_share:.0%} of "
        "B) are the rare cross-paper analogues — plausibly a chemically distinct "
        "subset (series deliberately measured across papers). The within-B Hi/Lo "
        f"contrast ({b['hi']['prev']:.3f} vs {b['lo']['prev']:.3f}) is internal and "
        "clean; the A-Hi/B-Hi gap carries this cross-set caveat.",
    ]

CELLS = ["seen_same", "unseen_same", "unseen_future"]
CELL_NAMES = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
THRESHOLDS = [0.7, 0.6]


def render_md(out: dict) -> str:
    """Assemble reports/E11_neighbor_stratified.md from the report dict.

    Takes the dict written to E11_neighbor_stratified.json, so the frozen
    report can be re-rendered and diffed without a rerun (see --check).
    """
    res, verdict = out["results"], out["verdict"]
    L = ["# E11: Neighbor-stratified AD performance (A vs B vs C) — SUPERSEDED BY E11b",
         "",
         "> E11b (`E11b_fine_bins.md`) refines this analysis with 0.1-wide "
         "neighbor-similarity bins and document-clustered CIs. The refined conclusion "
         "(pre-set wording): **close other-paper neighbours only PARTIALLY "
         "substitute** — closeness helps strongly within each cell, and a residual "
         "A-advantage persists at matched fine-bin closeness, but cross-set "
         "composition and inter-paper label noise (Landrum & Riniker 2024) prevent "
         "attributing that residual to provenance alone. Read E11b; this report is "
         "kept for the coarse numbers.",
         "",
         "# E11: Neighbor-stratified AD performance (A vs B vs C)", "",
         "Test compounds split by whether they have a close training neighbour "
         "(max Tanimoto >= threshold). A-Hi neighbours are same-paper; B/C-Hi "
         "neighbours are other-paper (test papers are held out). All numbers "
         "pooled over the 39 frozen targets; labels err > 1 log.", ""]
    for thr in THRESHOLDS:
        L += [f"## Threshold >= {thr}", "",
              "| cell / group | n | error rate | MAE | within-group AUC (pooled) |",
              "|---|---|---|---|---|"]
        for cname in ("A", "B", "C"):
            r = res[str(thr)][cname]
            for g in ("hi", "lo"):
                q = r[g]
                auc = f"{q['auc_pooled']:.3f}" if q["auc_pooled"] else "—"
                L.append(f"| {cname}-{g} | {q['n']} | {q['prev']:.3f} | {q['mae']:.3f} | {auc} |")
        L.append("")
        if thr == 0.7:
            for cname in ("A", "B", "C"):
                r = res[str(thr)][cname]
                for g in ("hi", "lo"):
                    eq = r[f"auc_equal_target_{g}"]
                    if eq:
                        L.append(f"- {cname}-{g} equal-target within-group AUC: "
                                 f"{eq:.3f} (over {r[f'n_targets_{g}']} targets)")
            L.append("")
    L += [f"**Verdict: {verdict}**", "",
          "Pre-set rules: closeness-operative = B-Hi error within 0.05 of A-Hi "
          "AND within-group AUC >= 0.60; provenance-matters = B-Hi error >= "
          "A-Hi + 0.10 OR within-group AUC < 0.55; else mixed.", ""]
    L += honest_reading(res[str(0.7)])
    return "\n".join(L) + "\n"

def check_frozen() -> int:
    """Re-render the .md from the frozen .json and diff against the frozen .md."""
    out = json.loads((REPORTS / "E11_neighbor_stratified.json").read_text())
    got, want = render_md(out), (REPORTS / "E11_neighbor_stratified.md").read_text()
    if got == want:
        print("E11_neighbor_stratified.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1

def main():
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())
    names = sorted(pm["targets"])

    res = {}
    for thr in THRESHOLDS:
        res[str(thr)] = {}
        for cell in CELLS:
            hi_y, hi_s, lo_y, lo_s, hi_e, lo_e = [], [], [], [], [], []
            per_target = {}
            for t in names:
                p = PROCESSED / f"panel_ad_lgbm_{t}_{cell}.csv"
                if not p.exists():
                    continue
                df = pd.read_csv(p)
                y = (df["err"] > 1.0).to_numpy()
                s = 1.0 - df["sim"].to_numpy()
                e = df["err"].to_numpy()
                hi = df["sim"].to_numpy() >= thr
                if y.sum() < 5 or (~y).sum() < 5:
                    continue
                # per-target within-group AUC where viable
                pt = {}
                for g, m in [("hi", hi), ("lo", ~hi)]:
                    if m.sum() >= 20 and y[m].sum() >= 5 and (~y[m].sum() >= 0) and (~y[m]).sum() >= 5:
                        pt[g] = float(roc_auc_score(y[m], s[m]))
                if pt:
                    per_target[t] = pt
                hi_y.append(y[hi]); hi_s.append(s[hi]); hi_e.append(e[hi])
                lo_y.append(y[~hi]); lo_s.append(s[~hi]); lo_e.append(e[~hi])
            hi_y = np.concatenate(hi_y); hi_s = np.concatenate(hi_s)
            lo_y = np.concatenate(lo_y); lo_s = np.concatenate(lo_s)
            hi_e = np.concatenate(hi_e); lo_e = np.concatenate(lo_e)

            def grp(y, s, e):
                return {"n": int(len(y)),
                        "prev": float(y.mean()),
                        "mae": float(np.mean(e)),
                        "auc_pooled": float(roc_auc_score(y, s))
                        if y.sum() >= 10 and (~y).sum() >= 10 else None}

            out = {"hi": grp(hi_y, hi_s, hi_e), "lo": grp(lo_y, lo_s, lo_e),
                   "per_target": per_target}
            # equal-target within-group AUCs
            for g in ("hi", "lo"):
                vals = [v[g] for v in per_target.values() if g in v]
                out[f"auc_equal_target_{g}"] = float(np.mean(vals)) if vals else None
                out[f"n_targets_{g}"] = len(vals)
            res[str(thr)][CELL_NAMES[cell]] = out

    # ---- pre-set verdict on the >= 0.7 split ----
    a_hi = res["0.7"]["A"]["hi"]
    b_hi = res["0.7"]["B"]["hi"]
    err_gap = b_hi["prev"] - a_hi["prev"]
    auc_b_hi = b_hi["auc_pooled"]
    if err_gap <= 0.05 and auc_b_hi is not None and auc_b_hi >= 0.60:
        verdict = ("CLOSENESS-OPERATIVE — compounds with a close other-paper "
                   f"neighbour (B-Hi) behave like A's close-neighbour compounds "
                   f"(error {b_hi['prev']:.3f} vs {a_hi['prev']:.3f}; within-group "
                   f"AUC {auc_b_hi:.3f}). Close analogues support the model and the "
                   "AD wherever they come from; paper is a proxy for series "
                   "coverage. The representativeness thesis is the right framing.")
    elif err_gap >= 0.10 or (auc_b_hi is not None and auc_b_hi < 0.55):
        verdict = ("PROVENANCE-MATTERS — even with a close (>= 0.7) other-paper "
                   f"neighbour, B-Hi compounds keep high error ({b_hi['prev']:.3f} "
                   f"vs A-Hi {a_hi['prev']:.3f}) and the within-group AUC stays at "
                   f"{auc_b_hi if auc_b_hi else float('nan'):.3f}. Same-paper "
                   "provenance matters beyond similarity; the thesis strengthens.")
    else:
        verdict = ("MIXED — partial restoration among close-other-paper-neighbour "
                   "compounds; report both error rates and within-group AUCs.")

    out = {"thresholds": THRESHOLDS, "results": res,
           "err_gap_Bhi_minus_Ahi": float(err_gap), "verdict": verdict}
    (REPORTS / "E11_neighbor_stratified.json").write_text(json.dumps(out, indent=2))

    (REPORTS / "E11_neighbor_stratified.md").write_text(render_md(out))
    print(f"wrote reports/E11_neighbor_stratified.md")
    print("verdict:", verdict)
    for cname in ("A", "B", "C"):
        r = res["0.7"][cname]
        print(f"  {cname}: hi n={r['hi']['n']} prev={r['hi']['prev']:.3f} "
              f"auc={r['hi']['auc_pooled'] if r['hi']['auc_pooled'] else float('nan'):.3f} | "
              f"lo n={r['lo']['n']} prev={r['lo']['prev']:.3f} "
              f"auc={r['lo']['auc_pooled'] if r['lo']['auc_pooled'] else float('nan'):.3f}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    main()
