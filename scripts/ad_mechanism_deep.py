#!/usr/bin/env python
"""Deep replication + robustness of the AD mechanism result.

1. Model-family replication: the matched cells share identical training sets
   across LightGBM / random forest / Chemprop GNN, so the panel_ad_lgbm
   similarity scores transfer; only the errors change. Recomputes the
   mechanism components (total / within / between AUCs, doc-level Spearman)
   per model family.
2. Purer document-level test: AUC_between restricted to compounds in
   documents with >=10 test compounds (no small-doc label leakage).
3. Threshold sensitivity: total AUC at >0.5, >1.0, >1.5 log errors.
4. Per-target doc-Spearman decline (seen vs future), paired cluster bootstrap.

Outputs: reports/ad_mechanism_deep.json, reports/ad_mechanism_deep.md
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

CELLS = ["seen_same", "unseen_same", "unseen_future"]
MODELS = ["lgbm", "rf", "gnn"]
RNG = np.random.default_rng(42)
N_BOOT = 2000


def safe_auc(y, score, min_pos=5):
    y = np.asarray(y, bool)
    if y.sum() < min_pos or (~y).sum() < min_pos:
        return None
    return float(roc_auc_score(y, score))


def mech_stats(df: pd.DataFrame, thr: float = 1.0) -> dict:
    """df needs doc_id, sim, err. Light version (no doc bootstrap)."""
    score = 1.0 - df["sim"].to_numpy()
    err = df["err"].to_numpy()
    g = df.groupby("doc_id")["err"]
    doc_mean = g.transform("mean")
    doc_n = g.transform("size")
    resid = err - doc_mean

    big = doc_n >= 10
    ds = df[big].groupby("doc_id").agg(s=("sim", "mean"), e=("err", "mean"))
    # doc_spearman = Spearman(doc-mean RISK (1 - sim) vs doc-mean error);
    # positive = less-similar papers are the more erroneous ones. Similarity-vs-
    # error is the negative of this value.
    out = {
        "n": int(len(df)),
        "auc_total": safe_auc(err > thr, score),
        "auc_within": safe_auc(resid > thr, score),
        "auc_between": safe_auc(doc_mean > thr, score),
        "auc_between_ge10": (safe_auc((doc_mean > thr)[big], score[big])
                             if big.sum() > 30 else None),
        "doc_spearman": (float(spearmanr(1 - ds["s"], ds["e"]).statistic)
                         if len(ds) >= 8 else None),
    }
    return out


def load_merge(model: str, target: str, cell: str) -> pd.DataFrame | None:
    """panel_ad_lgbm sims + this model's errors, row-aligned."""
    p_ad = PROCESSED / f"panel_ad_lgbm_{target}_{cell}.csv"
    p_m = PROCESSED / f"panel_{model}_{target}_{cell}.csv"
    if not (p_ad.exists() and p_m.exists()):
        return None
    ad = pd.read_csv(p_ad)
    m = pd.read_csv(p_m)
    if len(ad) != len(m) or list(ad["doc_id"]) != list(m["doc_id"]):
        return None  # alignment broken; refuse silently
    if model == "lgbm":
        return ad  # err already present
    df = ad.copy()
    df["err"] = (m["pred"] - m["pchembl"]).abs().to_numpy()
    return df


def cluster_boot(vals, n=N_BOOT):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) < 5:
        return None
    means = [float(np.mean(v[RNG.integers(0, len(v), len(v))])) for _ in range(n)]
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main() -> None:
    # -------- 1+2: per-model mechanism, plus purity/threshold extras ----------
    per_model = {}
    for model in MODELS:
        per_target = {}
        for t in sorted({p.name.split("panel_ad_lgbm_")[1].removesuffix(".csv").rsplit("_seen_same")[0]
                         for p in PROCESSED.glob("panel_ad_lgbm_*_seen_same.csv")}):
            dfs = {c: load_merge(model, t, c) for c in CELLS}
            dfs = {c: d for c, d in dfs.items() if d is not None and len(d) >= 20}
            if len(dfs) < 3:
                continue
            per_target[t] = {c: mech_stats(d) for c, d in dfs.items()}
        pooled = {}
        for c in CELLS:
            pooled[c] = {}
            for k in ["auc_total", "auc_within", "auc_between", "auc_between_ge10",
                      "doc_spearman"]:
                vals = [per_target[t][c][k] for t in per_target]
                ok = [v for v in vals if v is not None]
                pooled[c][k] = {"mean": float(np.mean(ok)) if ok else None,
                                "n": len(ok), "ci": cluster_boot(ok)}
        # per-target doc-spearman decline seen -> future (paired)
        diffs = [per_target[t]["unseen_future"]["doc_spearman"] -
                 per_target[t]["seen_same"]["doc_spearman"]
                 for t in per_target
                 if None not in (per_target[t]["unseen_future"]["doc_spearman"],
                                 per_target[t]["seen_same"]["doc_spearman"])]
        pooled["doc_spearman_decline_future_vs_seen"] = {
            "mean": float(np.mean(diffs)) if diffs else None,
            "n_targets_with_both": len(diffs),
            "n_declining": int(np.sum(np.array(diffs) < 0)) if diffs else None,
            "ci": cluster_boot(diffs)}
        per_model[model] = {"pooled": pooled, "per_target": per_target,
                            "n_targets": len(per_target)}

    # -------- 3: threshold sensitivity (lgbm) ----------------------------------
    thr_sens = {}
    for thr in [0.5, 1.0, 1.5]:
        per_target = per_model["lgbm"]["per_target"]
        thr_sens[thr] = {}
        for c in CELLS:
            vals = []
            for t in per_target:
                df = load_merge("lgbm", t, c)
                if df is None:
                    continue
                vals.append(safe_auc(df["err"].to_numpy() > thr, 1 - df["sim"].to_numpy()))
            ok = [v for v in vals if v is not None]
            thr_sens[thr][c] = {"mean": float(np.mean(ok)) if ok else None,
                                "n": len(ok), "ci": cluster_boot(ok)}

    out = {"per_model": {m: {"pooled": per_model[m]["pooled"],
                             "n_targets": per_model[m]["n_targets"]}
                         for m in MODELS},
           "threshold_sensitivity": thr_sens,
           "per_target_detail": {m: per_model[m]["per_target"] for m in MODELS}}
    (REPORTS / "ad_mechanism_deep.json").write_text(json.dumps(out, indent=2))

    # -------- compact md -------------------------------------------------------
    lines = ["# AD mechanism: model-family replication + robustness", ""]
    for m in MODELS:
        lines += [f"## {m} ({per_model[m]['n_targets']} targets)", "",
                  "| cell | total | within | between | between (docs>=10) | Spearman(risk,doc-err) |",
                  "|---|---|---|---|---|---|"]
        for c in CELLS:
            p = per_model[m]["pooled"][c]
            def f(k):
                v = p[k]
                if v["mean"] is None:
                    return "—"
                if not v["ci"]:
                    return f"{v['mean']:.3f}"
                return f"{v['mean']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]"
            lines.append(f"| {c} | {f('auc_total')} | {f('auc_within')} | "
                         f"{f('auc_between')} | {f('auc_between_ge10')} | {f('doc_spearman')} |")
        d = per_model[m]["pooled"]["doc_spearman_decline_future_vs_seen"]
        if d["mean"] is None:
            lines += ["", "doc-Spearman decline: not computable", ""]
        else:
            ci = f" [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]" if d["ci"] else ""
            lines += ["", f"doc-Spearman decline (future − seen): {d['mean']:.3f}{ci}, "
                      f"{d['n_declining']}/{d['n_targets_with_both']} targets decline", ""]
    lines += ["## threshold sensitivity (lgbm, total AUC)", "",
              "| threshold | seen | unseen-same | future |", "|---|---|---|---|"]
    for thr in ["0.5", "1.0", "1.5"]:
        r = thr_sens[float(thr)]
        lines.append(f"| >{thr} log | {r['seen_same']['mean']:.3f} | "
                     f"{r['unseen_same']['mean']:.3f} | {r['unseen_future']['mean']:.3f} |")
    (REPORTS / "ad_mechanism_deep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
