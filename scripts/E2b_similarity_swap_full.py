#!/usr/bin/env python
"""E2b: Similarity-matched same-doc/other-doc swap (redesigned causal test).

REVIEWER DESIGN (fixed before running): "For each test compound, drop its
same-paper neighbors and add other-paper compounds with equal similarity
(+-0.02). If high-similarity other-paper compounds don't exist, report that
as the finding."

STRUCTURAL NOTE discovered while implementing: replacement candidates come
from the other-document training pool, which is already entirely inside the
training set — so "adding" them is a no-op. Removing the same-document
compounds leaves at most |other_tr| training rows, and arms at size |tr| are
impossible without same-document compounds. The executable, faithful form:

  Arms (per target):
    A-raw    — frozen cell A (size |tr|, same-doc neighbours present).
    A-sub    — full tr (same + other doc) subsampled to |other_tr| — the
               size-matched reference that RETAINS same-doc compounds.
    other-only — tr with ALL same-doc compounds removed (size |other_tr|).
               For test compounds whose best other-doc neighbour is within
               ±0.02 of their best same-doc neighbour (the COVERAGE subset),
               the AD score is preserved by construction; for the rest it is
               not — and that is the coverage finding.

  The decisive comparison is on the COVERAGE subset: A-sub vs other-only at
  equal size and (approximately) equal AD score values. If other-only matches
  A-sub there, similarity is the operative variable; if it drops, the paper
  matters beyond similarity.

  5 replicates for A-sub (subsample variance); other-only is deterministic.

PASS (similarity operative): on the coverage subset, other-only retains
  >= 70% of the A-sub margin above its non-coverage behaviour.
FAIL (paper beyond similarity): on the coverage subset, other-only drops
  toward its non-coverage level.
COVERAGE FINDING: fraction of test compounds with an existing ±0.02
  other-doc match, overall and by same-doc similarity band — expected to be
  small at high similarity (high-similarity neighbours are almost always
  same-paper).

Output: reports/E2b_similarity_swap.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.ad import fingerprint_matrix  # noqa: E402
from btkml.config import PROCESSED, REPORTS  # noqa: E402
from document_split_matched import CUT, build, fit_predict, seen_cell  # noqa: E402

TARGETS = ['ABL1', 'ACHE', 'AKT1', 'ALOX5', 'AURKA', 'BRAF', 'BTK', 'CDK4', 'CDK9', 'CHK1', 'COX2', 'DPP4', 'EGFR', 'ERALPHA', 'ERK2', 'FGFR1', 'FXA', 'GR', 'GSK3B', 'IGF1R', 'JAK1', 'JAK2', 'JAK3', 'KDR', 'LCK', 'MAOA', 'MAPK14', 'MET', 'MTOR', 'PDE5A', 'PIK3CA', 'PIK3CB', 'PIK3CD', 'PIM1', 'ROCK1', 'SRC', 'SYK', 'THROMBIN', 'TYK2']
N_REPS = 5
TOL = 0.02


def sim_matrix(q_mat, q_sums, ref_mat, ref_sums, chunk=200):
    ref32 = ref_mat.astype(np.float32)
    out = np.zeros((len(q_mat), len(ref_mat)), dtype=np.float32)
    for i in range(0, len(q_mat), chunk):
        q = q_mat[i:i + chunk].astype(np.float32)
        inter = q @ ref32.T
        denom = q_sums[i:i + chunk, None] + ref_sums[None, :] - inter
        out[i:i + chunk] = inter / np.maximum(denom, 1e-6)
    return out


def fit_auc(train, te, M_to_keep, keep_mask, y_out=None):
    """Fit on train, return AD AUC etc. using precomputed te x pool sims."""
    pred = fit_predict(train, te)
    err = np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy())
    y = err > 1.0
    sim = M_to_keep[:, keep_mask].max(axis=1) if keep_mask is not None else M_to_keep.max(axis=1)
    ok = y.sum() >= 5 and (~y).sum() >= 5
    return {"auc": float(roc_auc_score(y, 1.0 - sim)) if ok else None,
            "mae": float(np.mean(err)),
            "mean_sim": float(np.mean(sim)),
            "y": y.astype(int).tolist(), "s": (1.0 - sim).astype(float).tolist(),
            "err": err.tolist()}


def auc_subset(rec, mask):
    y = np.array(rec["y"])[mask]
    s = np.array(rec["s"])[mask]
    if y.sum() < 5 or (~y.astype(bool)).sum() < 5:
        return None
    return float(roc_auc_score(y, s))


def main():
    t0 = time.time()
    per = {}
    for name in TARGETS:
        try:
            pre, _ = build(name, CUT)
        except Exception as e:
            print(f"  skip {name}: {e}", flush=True)
            continue
        tr, te = seen_cell(pre)
        pred_p = PROCESSED / f"panel_lgbm_{name}_seen_same.csv"
        if not pred_p.exists() or len(pd.read_csv(pred_p)) != len(te):
            print(f"  skip {name}: alignment", flush=True)
            continue

        te_docs = set(te["doc_id"].dropna())
        same_tr = tr[tr["doc_id"].isin(te_docs)]
        other_tr = tr[~tr["doc_id"].isin(te_docs)]
        te_ik = set(te["inchikey"].dropna())
        te_scaff = set(te["scaffold"].dropna())
        other_tr = other_tr[(~other_tr["inchikey"].isin(te_ik))
                            & (~other_tr["scaffold"].isin(te_scaff))]
        if len(other_tr) < 200 or len(same_tr) < 50:
            print(f"  skip {name}: pools too small", flush=True)
            continue

        te_mat, te_sums = fingerprint_matrix(te["smiles"].tolist())
        same_mat, same_sums = fingerprint_matrix(same_tr["smiles"].tolist())
        other_mat, other_sums = fingerprint_matrix(other_tr["smiles"].tolist())
        M_ts = sim_matrix(te_mat, te_sums, same_mat, same_sums)     # te x same_tr
        M_to = sim_matrix(te_mat, te_sums, other_mat, other_sums)   # te x other_tr

        s_star = M_ts.max(axis=1)
        within = (np.abs(M_to - s_star[:, None]) <= TOL)
        cov = within.any(axis=1)

        bands = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.0)]
        cov_by_band = {}
        for lo, hi in bands:
            m = (s_star >= lo) & (s_star < hi)
            if m.sum() >= 10:
                cov_by_band[f"[{lo:.1f},{hi:.1f})"] = {
                    "n": int(m.sum()), "match_coverage": float(cov[m].mean())}

        # ---- A-raw (frozen predictions, AD = max over full training) ----
        frozen = pd.read_csv(pred_p)
        err0 = np.abs(frozen["pred"].to_numpy() - frozen["pchembl"].to_numpy())
        y0 = (err0 > 1.0).astype(int)
        sim_raw = np.maximum(M_ts.max(axis=1), M_to.max(axis=1))
        rec_raw = {"auc": float(roc_auc_score(y0, 1.0 - sim_raw))
                   if y0.sum() >= 5 and (y0 == 0).sum() >= 5 else None,
                   "mae": float(np.mean(err0)), "mean_sim": float(np.mean(sim_raw)),
                   "y": y0.tolist(), "s": (1.0 - sim_raw).astype(float).tolist(),
                   "err": err0.tolist()}

        # ---- other-only (deterministic) ----
        rec_other = fit_auc(other_tr, te, M_to, None)

        # ---- A-sub (5 reps: full tr subsampled to |other_tr|) ----
        recs_sub = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(1000 * (rep + 1) + 7)
            sub_idx = rng.choice(np.arange(len(tr)), size=len(other_tr), replace=False)
            sub = tr.iloc[sub_idx]
            # AD sims: te x (sub) — recompute directly for correctness
            sub_mat, sub_sums = fingerprint_matrix(sub["smiles"].tolist())
            M_tsub = sim_matrix(te_mat, te_sums, sub_mat, sub_sums)
            recs_sub.append(fit_auc(sub, te, M_tsub, None))
            print(f"    rep {rep+1}/{N_REPS} done ({time.time()-t0:.0f}s)", flush=True)

        r = {"n_test": len(te), "n_same_tr": int(len(same_tr)),
             "n_other_tr": int(len(other_tr)),
             "auc_A_raw": rec_raw["auc"], "mae_A_raw": rec_raw["mae"],
             "mean_sim_A_raw": rec_raw["mean_sim"],
             "auc_other_only": rec_other["auc"], "mae_other_only": rec_other["mae"],
             "mean_sim_other_only": rec_other["mean_sim"],
             "auc_A_sub": float(np.mean([x["auc"] for x in recs_sub if x["auc"] is not None])),
             "mae_A_sub": float(np.mean([x["mae"] for x in recs_sub])),
             "mean_sim_A_sub": float(np.mean([x["mean_sim"] for x in recs_sub])),
             "match_coverage": float(cov.mean()),
             "match_coverage_by_band": cov_by_band,
             "n_coverage": int(cov.sum())}
        # subset AUCs
        r["auc_coverage_subset"] = {
            "A_raw": auc_subset(rec_raw, cov),
            "A_sub_mean": (float(np.mean([v for v in (auc_subset(x, cov) for x in recs_sub) if v is not None]))
                            if any(auc_subset(x, cov) is not None for x in recs_sub) else None),
            "other_only": auc_subset(rec_other, cov),
        }
        nc = ~cov
        r["auc_noncoverage_subset"] = {
            "A_raw": auc_subset(rec_raw, nc),
            "other_only": auc_subset(rec_other, nc),
        }
        # error rates on coverage subset per arm
        def err_rate(rec, mask):
            e = np.array(rec["err"])[mask]
            return float((e > 1.0).mean()) if mask.sum() >= 10 else None
        r["err_rate_coverage_subset"] = {
            "A_raw": err_rate(rec_raw, cov), "other_only": err_rate(rec_other, cov),
            "A_sub_mean": float(np.mean([err_rate(x, cov) for x in recs_sub
                                          if err_rate(x, cov) is not None])),
        }
        per[name] = r
        print(f"  {name:8} A_raw={r['auc_A_raw']:.3f} A_sub={r['auc_A_sub']:.3f} "
              f"other-only={r['auc_other_only']:.3f}  coverage={r['match_coverage']:.2f} "
              f"(cov-subset: A_sub={r['auc_coverage_subset']['A_sub_mean'] if r['auc_coverage_subset']['A_sub_mean'] else float('nan'):.3f} "
              f"vs other={r['auc_coverage_subset']['other_only'] if r['auc_coverage_subset']['other_only'] else float('nan'):.3f})", flush=True)

    # pooled
    pooled = {}
    for k in ("auc_A_raw", "auc_A_sub", "auc_other_only", "match_coverage",
              "mean_sim_A_raw", "mean_sim_A_sub", "mean_sim_other_only"):
        vals = [per[t][k] for t in per if per[t][k] is not None]
        pooled[k] = float(np.mean(vals)) if vals else None
    for sub in ("auc_coverage_subset", "auc_noncoverage_subset"):
        pooled[sub] = {}
        for arm in per[list(per)[0]][sub]:
            vals = [per[t][sub][arm] for t in per if per[t][sub][arm] is not None]
            pooled[sub][arm] = float(np.mean(vals)) if vals else None

    # verdict on the coverage subset: does other-only hold up where the
    # AD score was preserved by construction?
    a_sub_cov = pooled["auc_coverage_subset"]["A_sub_mean"]
    o_cov = pooled["auc_coverage_subset"]["other_only"]
    o_ncov = pooled["auc_noncoverage_subset"]["other_only"]
    if all(v is not None for v in (a_sub_cov, o_cov)):
        margin = a_sub_cov - (o_ncov if o_ncov is not None else 0.5)
        preserved = (o_cov - (o_ncov if o_ncov is not None else 0.5)) / margin if margin > 0.02 else float("nan")
    else:
        preserved = float("nan")

    if preserved == preserved and preserved >= 0.7:
        verdict = ("PASS (similarity operative): on the score-preserving coverage "
                   "subset, removing same-paper training costs little — equal-"
                   "similarity other-paper neighbours do the same job.")
    elif preserved == preserved and preserved <= 0.3:
        verdict = ("FAIL (paper beyond similarity): even on the coverage subset — "
                   "where each compound's AD score is preserved by an equal-"
                   "similarity other-paper neighbour — removing same-paper training "
                   "collapses the AUC.")
    else:
        verdict = ("INCONCLUSIVE — partial preservation on the coverage subset "
                   "(or the subset is too small); the coverage numbers themselves "
                   "are the structural finding.")

    out = {"targets": sorted(per), "n_reps_A_sub": N_REPS, "tol": TOL,
           "per_target": per, "pooled": pooled,
           "preserved_fraction_coverage": float(preserved) if preserved == preserved else None,
           "verdict": verdict, "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "E2b_similarity_swap_full.json").write_text(json.dumps(out, indent=2))

    L = ["# E2b: Similarity-matched same-doc/other-doc swap", "",
         f"Targets: {', '.join(sorted(per))}; ±{TOL} tolerance; A-sub = {N_REPS} "
         "subsample replicates; other-only deterministic; all swap arms at size "
         "|other_tr|.", "",
         "## Match coverage (the structural finding)", "",
         f"An other-paper training compound within ±{TOL} of the best same-paper "
         f"neighbour exists for {100*pooled['match_coverage']:.0f}% of test "
         "compounds (pooled). By best-same-doc-similarity band:", "",
         "| target / band | n | match coverage |", "|---|---|---|"]
    for t in sorted(per):
        for b, v in per[t]["match_coverage_by_band"].items():
            L.append(f"| {t} {b} | {v['n']} | {v['match_coverage']:.2f} |")
    L += ["", "## Pooled AUCs (all compounds)", "",
          "| arm | AD AUC | MAE | mean max-sim |", "|---|---|---|---|"]
    for arm, k, mk, sk in [("A-raw (frozen, size |tr|)", "auc_A_raw", "mae_A_raw", "mean_sim_A_raw"),
                           ("A-sub (size |other_tr|, same-doc kept)", "auc_A_sub", "mae_A_sub", "mean_sim_A_sub"),
                           ("other-only (same-doc removed)", "auc_other_only", "mae_other_only", "mean_sim_other_only")]:
        L.append(f"| {arm} | {pooled[k]:.3f} | "
                 f"{float(np.mean([per[t][mk] for t in per])):.3f} | {pooled[sk]:.3f} |")
    L += ["", "## The decisive comparison: coverage subset (AD score preserved)", "",
          "| arm | AUC on coverage subset | AUC on non-coverage subset |", "|---|---|---|",
          f"| A-raw | {pooled['auc_coverage_subset']['A_raw']:.3f} | {pooled['auc_noncoverage_subset']['A_raw']:.3f} |",
          f"| A-sub | {pooled['auc_coverage_subset']['A_sub_mean']:.3f} | — |",
          f"| other-only | {pooled['auc_coverage_subset']['other_only']:.3f} | {pooled['auc_noncoverage_subset']['other_only']:.3f} |",
          "",
          f"Preserved fraction on the coverage subset: "
          f"{100*out['preserved_fraction_coverage'] if out['preserved_fraction_coverage'] is not None else float('nan'):.0f}%.", "",
          "## Per-target", "",
          "| target | A-raw | A-sub | other-only | coverage | cov-subset A-sub | cov-subset other |", "|---|---|---|---|---|---|---|"]
    for t in sorted(per):
        r = per[t]
        cs = r["auc_coverage_subset"]
        L.append(f"| {t} | {r['auc_A_raw']:.3f} | {r['auc_A_sub']:.3f} | {r['auc_other_only']:.3f} | "
                 f"{r['match_coverage']:.2f} | {cs['A_sub_mean'] if cs['A_sub_mean'] else float('nan'):.3f} | "
                 f"{cs['other_only'] if cs['other_only'] else float('nan'):.3f} |")
    L += ["", f"**Verdict: {verdict}**", "",
          "If match coverage is low at high similarity (0.7–1.0 band), that is the "
          "finding: close neighbours in the training set are almost always "
          "same-paper, so 'same-paper close analogue' and 'close analogue' cannot "
          "be separated there — the causal question is answerable only on the "
          "coverage subset."]
    (REPORTS / "E2b_similarity_swap_full.md").write_text("\n".join(L) + "\n")
    print(f"\nwrote reports/E2b_similarity_swap.md ({time.time()-t0:.0f}s)")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
