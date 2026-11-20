#!/usr/bin/env python
"""Why does the AD lose error-detection power across the matched cells?

Hypothesis: total error = document-level offset + within-document residual.
The AD (1 - max Tanimoto) is a per-compound chemical score; it can rank
within-document errors (chemical support) but cannot see document-level
offsets (assay/paper context). If so:

  AUC_within  (detect within-doc residuals > 1 log)  stays high in all cells
  AUC_between (detect doc-mean errors  > 1 log)      sits at chance in all cells
  between-share of MSE grows across cells and drags the pooled AUC down.

Also checks the two artifact explanations:
  - score-range compression: SD / quantiles of (1 - sim) per cell, plus an
    AUC recomputed on the common-support similarity band only
  - small-n instability: per-target document-bootstrap CIs of the total AUC

Outputs
  reports/ad_mechanism.json         pooled + per-target numbers
  reports/ad_mechanism.md           compact tables
  data/processed/ad_mechanism_targets.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402

MODEL = "lgbm"
CELLS = ["seen_same", "unseen_same", "unseen_future"]
N_DOC_BOOT = 500          # per-target doc bootstrap for the total AUC
N_CLUSTER_BOOT = 2000     # target-cluster bootstrap for pooled means
RNG = np.random.default_rng(42)


def safe_auc(y: np.ndarray, score: np.ndarray, min_pos: int = 5) -> float | None:
    if y.sum() < min_pos or (~y).sum() < min_pos:
        return None
    return float(roc_auc_score(y, score))


def load_cell(target: str, cell: str) -> pd.DataFrame | None:
    p = PROCESSED / f"panel_ad_{MODEL}_{target}_{cell}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if len(df) < 20:
        return None
    df["score"] = 1.0 - df["sim"].to_numpy()
    return df


def cell_stats(df: pd.DataFrame) -> dict:
    score = df["score"].to_numpy()
    err = df["err"].to_numpy()
    y_tot = err > 1.0
    res = {
        "n": int(len(df)),
        "n_docs": int(df["doc_id"].nunique()),
        "frac_gt1": float(y_tot.mean()),
        "sd_score": float(score.std()),
        "q05_score": float(np.quantile(score, 0.05)),
        "q95_score": float(np.quantile(score, 0.95)),
        "median_sim": float(df["sim"].median()),
    }

    # ---- document decomposition of the error -------------------------------
    # Exact uncentered decomposition of squared ABSOLUTE error, single-weighted:
    # between = sum_d n_d * mu_d^2 / N; within = total - between (identity).
    # Weighting rows by document size double-counts n_d, and centring the between
    # term would break between+within = total, so neither is done.
    # NOTE: shares on |err| (all documents) run much higher than the signed
    # docs>=10 shares reported by panel_delta (S3.6); both definitions are
    # labelled and kept distinct.
    g = df.groupby("doc_id")["err"]
    doc_mean = g.transform("mean")
    doc_n = g.transform("size")
    resid = err - doc_mean                      # within-document residual
    y_wit = resid > 1.0
    y_bet = doc_mean > 1.0                      # compound inherits its doc's label

    N = len(err)
    doc_mu = g.mean()
    doc_sz = g.size()
    total_mse = float(np.mean(err ** 2))
    between_mse = float((doc_mu ** 2 * doc_sz).sum() / N)
    within_mse = total_mse - between_mse
    assert abs(between_mse + within_mse - total_mse) <= 1e-9 * max(total_mse, 1.0)
    res["between_share"] = between_mse / total_mse if total_mse > 0 else None
    res["between_mse"], res["within_mse"], res["total_mse"] = between_mse, within_mse, total_mse

    res["auc_total"] = safe_auc(y_tot, score)

    # Document-mean control — replace every compound's similarity with its document's
    # average similarity, recompute the total AUC. This is an information-deletion test:
    # if the signal is paper-level, discarding molecule-level variation costs nothing.
    # Persisted here so the number ships as a JSON artifact alongside every other statistic.
    doc_mean_sim = df.groupby("doc_id")["sim"].transform("mean").to_numpy()
    res["auc_docmean"] = safe_auc(y_tot, 1.0 - doc_mean_sim)
    res["frac_wit_gt1"] = float(y_wit.mean())
    res["auc_within"] = safe_auc(y_wit, score)
    res["frac_bet_gt1"] = float(y_bet.mean())
    res["auc_between"] = safe_auc(y_bet, score)

    # doc-level continuous version on docs with >=10 compounds.
    # This is Spearman of doc-mean RISK (1 - similarity) vs doc-mean
    # error — positive = riskier (less similar) papers are the more erroneous
    # ones. Label as risk-vs-error wherever reported; similarity-vs-error is
    # the negative of this.
    big = df[doc_n >= 10]
    ds = big.groupby("doc_id").agg(s=("score", "mean"), e=("err", "mean"), k=("err", "size"))
    res["n_docs_ge10"] = int(len(ds))
    res["doc_spearman"] = (float(spearmanr(ds["s"], ds["e"]).statistic)
                           if len(ds) >= 8 else None)

    # ---- per-target doc bootstrap of the total AUC -------------------------
    idx_docs = {d: np.where(df["doc_id"].to_numpy() == d)[0]
                for d in df["doc_id"].unique()}
    docs = list(idx_docs)
    draws = []
    score_v, y_v = score, y_tot
    for _ in range(N_DOC_BOOT):
        pick = RNG.choice(docs, size=len(docs), replace=True)
        ii = np.concatenate([idx_docs[d] for d in pick])
        a = safe_auc(y_v[ii], score_v[ii], min_pos=5)
        if a is not None:
            draws.append(a)
    res["auc_total_boot_ci"] = [float(np.quantile(draws, 0.025)),
                                float(np.quantile(draws, 0.975))] if draws else None
    return res


def common_support_auc(dfs: dict[str, pd.DataFrame]) -> dict | None:
    """Recompute the total AUC on the similarity band shared by all three cells."""
    if len(dfs) < 3:
        return None
    lo = max(np.quantile(d["score"], 0.05) for d in dfs.values())
    hi = min(np.quantile(d["score"], 0.95) for d in dfs.values())
    if hi <= lo:
        return {"band": [float(lo), float(hi)], "kept": {c: 0 for c in dfs}}
    out = {"band": [float(lo), float(hi)], "kept": {}}
    for c, d in dfs.items():
        m = (d["score"] >= lo) & (d["score"] <= hi)
        dd = d[m]
        out["kept"][c] = int(len(dd))
        out[c] = safe_auc((dd["err"] > 1.0).to_numpy(), dd["score"].to_numpy())
    return out


def cluster_boot(values: list[float], n: int = N_CLUSTER_BOOT) -> list[float]:
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) < 5:
        return [None, None]
    means = [float(np.mean(v[RNG.integers(0, len(v), len(v))])) for _ in range(n)]
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    targets = set()
    for p in PROCESSED.glob(f"panel_ad_{MODEL}_*_*.csv"):
        for cell in CELLS:
            if p.name.endswith(f"_{cell}.csv"):
                targets.add(p.name[: -len(f"_{cell}.csv")].split(f"panel_ad_{MODEL}_")[1])
    targets = sorted(targets)
    per_target, pooled = {}, {}
    for t in targets:
        dfs = {c: load_cell(t, c) for c in CELLS}
        dfs = {c: d for c, d in dfs.items() if d is not None}
        if len(dfs) < 3:
            continue  # pooled design needs all three cells
        per_target[t] = {c: cell_stats(d) for c, d in dfs.items()}
        cs = common_support_auc(dfs)
        if cs:
            per_target[t]["common_support"] = cs

    # ---------------- pooled per cell ---------------------------------------
    for cell in CELLS:
        pooled[cell] = {}
        for key in ["auc_total", "auc_docmean", "auc_within", "auc_between", "between_share",
                    "sd_score", "frac_gt1", "doc_spearman"]:
            vals = [per_target[t][cell][key] for t in per_target]
            ok = [v for v in vals if v is not None]
            pooled[cell][key] = {
                "mean": float(np.mean(ok)) if ok else None,
                "n_targets": len(ok),
                "cluster_ci": cluster_boot(ok),
            }
        # Mixture check: compare the
        # prediction and the observation on the SAME matched subset of targets
        # (those with all three channels measurable), never against the
        # 39-target pooled mean.
        pred, obs_same = [], []
        for t in per_target:
            s = per_target[t][cell]["between_share"]
            aw = per_target[t][cell]["auc_within"]
            ab = per_target[t][cell]["auc_between"]
            at = per_target[t][cell]["auc_total"]
            if None not in (s, aw, ab):
                pred.append((1 - s) * aw + s * ab)
                if at is not None:
                    obs_same.append(at)
        pooled[cell]["mixture_predicted_auc"] = {
            "mean": float(np.mean(pred)) if pred else None,
            "n_targets": len(pred),
            "observed_same_subset": float(np.mean(obs_same)) if obs_same else None}

    # ---------------- cross-target coupling ----------------------------------
    coupling = {}
    for step, (a, b) in {"A_to_B": ("seen_same", "unseen_same"),
                         "B_to_C": ("unseen_same", "unseen_future")}.items():
        d_auc, d_share, tnames = [], [], []
        for t in per_target:
            v1, v2 = per_target[t][a], per_target[t][b]
            if None not in (v1["auc_total"], v2["auc_total"], v1["between_share"], v2["between_share"]):
                d_auc.append(v2["auc_total"] - v1["auc_total"])
                d_share.append(v2["between_share"] - v1["between_share"])
                tnames.append(t)
        if len(d_auc) >= 8:
            r = float(spearmanr(d_share, d_auc).statistic)
            r_p = float(np.mean(d_auc))
        else:
            r, r_p = None, None
        coupling[step] = {"n": len(d_auc), "spearman_dshare_vs_dauc": r,
                          "mean_d_auc": r_p,
                          "targets": tnames, "d_auc": d_auc, "d_share": d_share}

    # ---------------- small-n / below-chance audit ---------------------------
    audit = {}
    for t in per_target:
        for cell in CELLS:
            s = per_target[t][cell]
            if s["auc_total"] is not None and s["auc_total"] < 0.45:
                lo, hi = s["auc_total_boot_ci"]
                audit[f"{t}_{cell}"] = {
                    "auc": s["auc_total"], "boot_ci": [lo, hi],
                    "ci_excludes_half": bool(hi < 0.5 or lo > 0.5),
                    "n": s["n"], "n_docs": s["n_docs"],
                    "frac_gt1": s["frac_gt1"]}

    # ---------------- write out ----------------------------------------------
    out = {"model": MODEL, "n_targets_pooled": len(per_target),
           "pooled": pooled, "coupling": coupling, "below_chance_audit": audit,
           "per_target": per_target}
    (REPORTS / "ad_mechanism.json").write_text(json.dumps(out, indent=2))

    rows = []
    for t in per_target:
        for cell in CELLS:
            s = per_target[t][cell]
            rows.append({"target": t, "cell": cell, **{k: s[k] for k in
                        ["n", "n_docs", "auc_total", "auc_docmean", "auc_within", "auc_between",
                         "between_share", "sd_score", "frac_gt1", "doc_spearman",
                         "auc_total_boot_ci"]}})
    pd.DataFrame(rows).to_csv(PROCESSED / "ad_mechanism_targets.csv", index=False)

    # ---------------- compact md ---------------------------------------------
    lines = ["# AD mechanism: component AUCs vs error composition", ""]
    hdr = ("| cell | total AUC | doc-mean AUC | within AUC | between AUC | between-share(|err|,all docs) | "
           "SD(1-sim) | Spearman(risk,doc-err) | mixture-pred |")
    lines += [hdr, "|---|---|---|---|---|---|---|---|"]
    def _fmt3(x):
        return "—" if x is None else f"{x:.3f}"

    for cell in CELLS:
        p = pooled[cell]
        def f(k):
            m, ci = p[k]["mean"], p[k]["cluster_ci"]
            if m is None:
                return "—"
            if not ci or ci[0] is None:
                return f"{m:.3f}"
            return f"{m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
        mp = p["mixture_predicted_auc"]
        if mp["mean"] is None:
            mix_s = "—"
        else:
            obs = mp.get("observed_same_subset")
            obs_s = "—" if obs is None else f"{obs:.3f}"
            mix_s = f"{mp['mean']:.3f} vs obs(subset) {obs_s} (n={mp['n_targets']})"
        lines.append(f"| {cell} | {f('auc_total')} | {f('auc_docmean')} | {f('auc_within')} | "
                     f"{f('auc_between')} | {f('between_share')} | "
                     f"{_fmt3(p['sd_score']['mean'])} | {f('doc_spearman')} | "
                     f"{mix_s} |")
    lines += ["", "## coupling (does the growth of the document layer predict the AD drop?)", ""]
    for step, c in coupling.items():
        lines.append(f"- {step}: Spearman(delta between-share, delta AUC) = "
                     f"{_fmt3(c['spearman_dshare_vs_dauc'])} over {c['n']} targets; "
                     f"mean delta AUC = {_fmt3(c['mean_d_auc'])}")
    lines += ["", "## below-chance cells (AUC < 0.45)", ""]
    for k, v in audit.items():
        lines.append(f"- {k}: AUC {v['auc']:.3f}, CI {v['boot_ci']}, "
                     f"n={v['n']}, docs={v['n_docs']}, "
                     f"{'STABLE below chance' if v['ci_excludes_half'] else 'consistent with noise'}")
    (REPORTS / "ad_mechanism.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
