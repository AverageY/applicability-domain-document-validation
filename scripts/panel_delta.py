#!/usr/bin/env python
"""Document-bootstrap decomposition and pooled estimates over the panel.

Fast implementation: per-document sufficient statistics are precomputed once, so
2,000 document resamples cost a few matrix products per cell instead of a Python
groupby loop.

Pooling uses a hierarchical bootstrap that resamples targets with replacement and,
within each selected target, draws one of that target's document-bootstrap
replicates. This keeps the target-level clustering explicit and does not assume
the targets are independent observations.

Outputs
  reports/panel_delta_{model}.json
  reports/panel_draws_{model}.npz     (bootstrap replicates used for pooling)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
PAIRS = [("seen_same", "unseen_same"), ("unseen_same", "unseen_future"),
         ("seen_same", "unseen_future")]
B = 2000
SEED = 42
MIN_DOC_N = 10
METRICS = ("between_share", "between_mse", "mse")


def doc_stats(df: pd.DataFrame, min_doc_n: int = MIN_DOC_N) -> dict:
    """Per-document sufficient statistics for MSE / between / within."""
    sizes = df.groupby("doc_id")["pred"].size()
    d = df[df["doc_id"].map(sizes) >= min_doc_n].copy()
    err = d["pred"].to_numpy() - d["pchembl"].to_numpy()
    d["err"] = err
    g = d.groupby("doc_id")["err"]
    stats = pd.DataFrame({"n": g.size(), "s1": g.sum(),
                          "s2": d.assign(e2=err ** 2).groupby("doc_id")["e2"].sum()})
    return {"doc_id": stats.index.to_numpy(), "n": stats["n"].to_numpy(float),
            "s1": stats["s1"].to_numpy(float), "s2": stats["s2"].to_numpy(float)}


def point(st: dict) -> dict:
    n, s1, s2 = st["n"], st["s1"], st["s2"]
    total = s2.sum() / n.sum()
    between = (s1 ** 2 / n).sum() / n.sum()
    return {"mse": float(total), "between_mse": float(between),
            "within_mse": float(total - between),
            "between_share": float(between / total) if total else float("nan")}


def boot_draws(st: dict, seed: int, b: int = B) -> dict:
    """Document-resampling draws of share, MSE and between-MSE."""
    n, s1, s2 = st["n"], st["s1"], st["s2"]
    d = len(n)
    rng = np.random.default_rng(seed)
    # proper bootstrap multiplicities: each replicate draws d documents with
    # replacement, so counts follow Multinomial(d, 1/d, ..., 1/d).
    M = rng.multinomial(d, np.full(d, 1.0 / d), size=b).astype(np.float32)
    nb = M @ n
    s2b = M @ s2
    btwb = M @ (s1 ** 2 / n)
    mse = s2b / nb
    return {"mse": mse, "between_mse": btwb / nb, "between_share": (btwb / nb) / mse}


def paired_delta(a: dict, b: dict, seed: int, b_draws: int = B) -> dict:
    """Paired document bootstrap of the difference between two cells.

    The seen and unseen in-time test sets share documents, so the two cell
    estimates are not independent. Documents are drawn once from the union of the
    two cells and the same multiplicities are applied to both cells; documents
    that belong to only one cell contribute zero to the other. This preserves the
    shared-document correlation and is the appropriate interval for a contrast
    between cells.
    """
    union = np.union1d(a["doc_id"], b["doc_id"])
    pos = {d: i for i, d in enumerate(union)}
    U = len(union)
    arrs = {}
    for tag, st in (("a", a), ("b", b)):
        idx = np.array([pos[d] for d in st["doc_id"]], dtype=int)
        for k in ("n", "s1", "s2"):
            v = np.zeros(U)
            v[idx] = st[k]
            arrs[f"{tag}_{k}"] = v
    rng = np.random.default_rng(seed)
    M = rng.multinomial(U, np.full(U, 1.0 / U), size=b_draws).astype(np.float32)
    out = {}
    for tag in ("a", "b"):
        n, s1, s2 = arrs[f"{tag}_n"], arrs[f"{tag}_s1"], arrs[f"{tag}_s2"]
        nb = M @ n
        mse = (M @ s2) / nb
        share = ((M @ (s1 ** 2 / np.where(n > 0, n, np.inf))) / nb) / mse
        out[f"mse_{tag}"] = mse
        out[f"between_mse_{tag}"] = (M @ (s1 ** 2 / np.where(n > 0, n, np.inf))) / nb
        out[f"between_share_{tag}"] = share
    res = {k: out[f"{k}_a"] - out[f"{k}_b"]
           for k in ("mse", "between_mse", "between_share")}
    return {k: fill_nonfinite(v, seed + 7) for k, v in res.items()}


def fill_nonfinite(a: np.ndarray, seed: int) -> np.ndarray:
    """Replace degenerate replicates by resampling valid ones.

    A union bootstrap can occasionally draw no document from one of the two
    cells, which makes that replicate undefined. The rate is small; replacing
    those replicates keeps every target's array the same length for pooling.
    """
    ok = np.isfinite(a)
    if ok.all() or not ok.any():
        return a
    rng = np.random.default_rng(seed)
    src = np.flatnonzero(ok)
    out = a.copy()
    bad = np.flatnonzero(~ok)
    out[bad] = a[rng.choice(src, size=len(bad), replace=True)]
    return out


def ci(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def load_cell(model: str, target: str, cell: str) -> pd.DataFrame | None:
    p = PROCESSED / f"panel_{model}_{target}_{cell}.csv"
    return pd.read_csv(p) if p.exists() else None


def run_target(model: str, target: str, min_doc_n: int = MIN_DOC_N,
               min_docs: int = 5) -> tuple[dict, dict] | None:
    stats, pts, draws = {}, {}, {}
    for i, cell in enumerate(CELLS):
        df = load_cell(model, target, cell)
        if df is None:
            return None
        stats[cell] = doc_stats(df, min_doc_n)
        if len(stats[cell]["n"]) < min_docs:
            print(f"skip {target}: {len(stats[cell]['n'])} documents with "
                  f">={min_doc_n} compounds in {cell} (<{min_docs})", flush=True)
            return None
        pts[cell] = point(stats[cell])
        draws[cell] = boot_draws(stats[cell], seed=SEED + 17 * i)
    res = {"points": pts,
           "ci": {c: {k: ci(draws[c][k]) for k in METRICS} for c in CELLS},
           "delta": {}}
    delta_arrays = {}
    for a, b in PAIRS:
        key = f"{a}_minus_{b}"
        res["delta"][key] = {}
        pd_draws = paired_delta(stats[a], stats[b], seed=SEED + 101)
        for k in METRICS:
            d = pd_draws[k]
            # point estimate is the difference of the two point estimates; the
            # bootstrap supplies the interval. The mean of bootstrap ratios is
            # biased for small document counts and is not used as the estimate.
            res["delta"][key][k] = {"mean": float(pts[a][k] - pts[b][k]),
                                    "boot_mean": float(d.mean()), "ci": ci(d),
                                    "se": float(d.std(ddof=1))}
            delta_arrays[f"{key}|{k}"] = d
    return res, delta_arrays


def random_effects(means: np.ndarray, ses: np.ndarray) -> tuple[float, list[float], dict]:
    """DerSimonian-Laird random-effects meta-analysis over target-level estimates.

    Targets are treated as exchangeable clusters, so this reports the average
    effect in the panel and how much of the variance is between targets rather
    than sampling noise.
    """
    w = 1.0 / np.maximum(ses, 1e-6) ** 2
    fixed = float((w * means).sum() / w.sum())
    Q = float((w * (means - fixed) ** 2).sum())
    dfree = max(len(means) - 1, 1)
    c = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (Q - dfree) / c) if c > 0 else 0.0
    I2 = max(0.0, (Q - dfree) / Q) if Q > 0 else 0.0
    wr = 1.0 / (np.maximum(ses, 1e-6) ** 2 + tau2)
    mu = float((wr * means).sum() / wr.sum())
    se = float(1.0 / np.sqrt(wr.sum()))
    return mu, [mu - 1.96 * se, mu + 1.96 * se], {
        "Q": Q, "df": dfree, "I2": I2, "tau2": tau2,
        "p_heterogeneity": float(chi2.sf(Q, dfree)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--class", dest="klass", default=None,
                    choices=["kinase", "other"])
    ap.add_argument("--min-doc-n", type=int, default=MIN_DOC_N)
    ap.add_argument("--min-docs", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    matched = json.loads((REPORTS / f"panel_matched_{args.model}.json").read_text())
    reg = json.loads((REPORTS / "target_registry.json").read_text())
    keep = set(args.targets) if args.targets else None
    if args.klass:
        keep = {t for t, v in reg.items() if v.get("class") == args.klass}
    per_target, all_arrays = {}, {}
    for target in sorted(matched["targets"]):
        if keep is not None and target not in keep:
            continue
        r = run_target(args.model, target, args.min_doc_n, args.min_docs)
        if r is None:
            print(f"skip {target}: missing cell predictions", flush=True)
            continue
        per_target[target], arr = r
        for k, v in arr.items():
            all_arrays[f"{target}|{k}"] = v
        s = r[0]["delta"]["seen_same_minus_unseen_same"]["between_share"]
        f = r[0]["delta"]["unseen_same_minus_unseen_future"]["between_share"]
        print(f"{target:8} n={len(arr['seen_same_minus_unseen_same|between_share'])} "
              f"dshare(doc)={s['mean']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]  "
              f"dshare(time)={f['mean']:+.3f} "
              f"[{f['ci'][0]:+.3f},{f['ci'][1]:+.3f}]", flush=True)

    names = sorted(per_target)
    k = len(names)
    rng = np.random.default_rng(SEED)
    out = {"model": args.model, "targets": per_target, "pooled": {}}
    for a, b in PAIRS:
        pair = f"{a}_minus_{b}"
        out["pooled"][pair] = {}
        for metric in ("between_share", "between_mse"):
            M = np.vstack([all_arrays[f"{t}|{pair}|{metric}"] for t in names])
            means = np.array([per_target[t]["delta"][pair][metric]["mean"] for t in names])
            ses = np.array([per_target[t]["delta"][pair][metric]["se"] for t in names])
            w = 1.0 / np.maximum(ses, 1e-6) ** 2
            fixed = float((w * means).sum() / w.sum())
            fixed_se = float(1.0 / np.sqrt(w.sum()))
            # hierarchical: resample target clusters, then one replicate inside
            # each. The cluster bootstrap statistic
            # matches the reported point estimate. `mean` (unweighted mean of
            # per-target deltas) is paired with cluster_mean/cluster_ci computed
            # under the same unweighted statistic; the inverse-variance-weighted
            # bootstrap is reported separately as ivw_cluster_*.
            draws_mean = np.empty(B)
            draws_ivw = np.empty(B)
            for i in range(B):
                picks = rng.integers(0, k, size=k)
                cols = rng.integers(0, B, size=k)
                vals = M[picks, cols]
                ww = w[picks]
                draws_ivw[i] = (ww * vals).sum() / ww.sum()
                draws_mean[i] = vals.mean()
            re_mean, re_ci, het = random_effects(means, ses)
            out["pooled"][pair][metric] = {
                "n_targets": int(k),
                "mean": float(means.mean()),
                "mean_range": [float(means.min()), float(means.max())],
                "fixed_effect": fixed,
                "fixed_effect_ci": [fixed - 1.96 * fixed_se, fixed + 1.96 * fixed_se],
                "random_effects": re_mean,
                "random_effects_ci": re_ci,
                "heterogeneity": het,
                "cluster_mean": float(draws_mean.mean()),
                "cluster_ci": ci(draws_mean),
                "ivw_cluster_mean": float(draws_ivw.mean()),
                "ivw_cluster_ci": ci(draws_ivw),
                "n_negative": int((means < 0).sum()),
                "per_target": {t: float(v) for t, v in zip(names, means)},
            }
        b_blk = out["pooled"][pair]["between_share"]
        print(f"\nPOOLED {pair} share: mean={b_blk['mean']:+.3f} "
              f"fixed={b_blk['fixed_effect']:+.3f} {b_blk['fixed_effect_ci']} "
              f"cluster={b_blk['cluster_mean']:+.3f} {b_blk['cluster_ci']} "
              f"negative={b_blk['n_negative']}/{k}", flush=True)

    path = ROOT / (args.out or f"reports/panel_delta_{args.model}.json")
    path.write_text(json.dumps(out, indent=2))
    draws_path = path.with_name(path.stem.replace("panel_delta", "panel_draws") + ".npz")
    np.savez_compressed(draws_path, **all_arrays)
    print(f"\nwrote {path} and {draws_path.name}")


if __name__ == "__main__":
    main()
