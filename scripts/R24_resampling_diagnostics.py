#!/usr/bin/env python
"""R24: two resampling diagnostics the paper's own inference depends on.

Both read the frozen per-compound AD files and fit nothing.

=== (a) Poisson-bootstrap target dropout (Table 1's starred intervals) ===

`E7a_clustered_bootstrap.py` resamples documents with Poisson(1) multiplicities
and then, at line 123, drops any target-cell that falls below 20 surviving
molecules or becomes single-class:

    if keep.sum() < 20:   # target-cell vanished in this draw
        continue

The equal-target mean is then taken over however many targets survived THAT
draw. Condition C cells sit at the design minimum of 3 documents, where a
Poisson(1) draw zeroes each document with probability e^-1 = 0.368, so losing
two or three of three is common. If the cells that vanish are disproportionately
the low-AUC ones, the bootstrapped condition-C mean is biased upward and B->C
is compressed -- which is what the artifact shows: plug-in +0.074 against a
bootstrap mean of +0.055.

This measures the dropout rate per cell, the AUC of the cells that drop out
against those that survive, and recomputes the interval under a stratified
scheme so the bias can be reported rather than inferred. The stratified scheme
resamples each target-cell's OWN documents (k of k, with replacement) on every
draw, applies no minimum-size filter, and redraws the rare sample in which the
AUC is undefined (one class only), so no cell can leave a replicate. It has its
own random stream and shares no draws with the Poisson ("plain") arm.

=== (b) Block-level permutation null for below-chance cells (§3.7) ===

§3.7 compares 20 observed cells below AUC 0.45 against 20.4 "expected" from the
document-block permutation, and concludes there is no excess. But that
permutation shuffles error labels WITHIN each publication, which freezes every
cell's observed BETWEEN-publication similarity-error association, including
inverted ones. A cell at 0.32 because a high-similarity paper happened to be
error-rich stays near 0.32 under every such permutation, so its own expected
count approaches 1 and observed necessarily matches expected. The comparison is
close to tautological, which is also why CDK4 sits ABOVE its own null.

The null that actually tests the question keeps errors clustered by publication
but makes publication identity independent of similarity: permute the per-
document error RATES across documents, then redraw each document's errors as
Binomial(n_doc, permuted_rate). Document sizes and the distribution of
document-level error rates are preserved; only the link between a document's
similarity and its error rate is destroyed.

Writes reports/R24_resampling_diagnostics.json. Touches nothing else.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS            # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
N_BOOT = 2000
N_PERM = 500
BELOW = 0.45
SEED = 42


def fast_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    """Rank-based AUC, ties averaged. y in {0,1}, s = risk score.

    scipy's rankdata is a C implementation; a Python tie-scanning loop here
    costs O(n) interpreted iterations per call, and this is called ~300k times.
    """
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float | None:
    """Exactly E7a's own weighted AUC, so the dropout audit measures E7a."""
    if y.sum() == 0 or (~y.astype(bool)).sum() == 0:
        return None
    return float(roc_auc_score(y, s, sample_weight=w))


def load_all():
    data = {}
    for c in CELLS:
        for p in PROCESSED.glob(f"panel_ad_lgbm_*_{c}.csv"):
            if not p.name.endswith(f"_{c}.csv"):
                continue
            t = p.name[len("panel_ad_lgbm_"):-len(f"_{c}.csv")]
            df = pd.read_csv(p)
            df["y"] = (df["err"] > 1.0).astype(int)
            df["s"] = 1.0 - df["sim"]
            data.setdefault(t, {})[c] = df
    return {t: d for t, d in data.items() if len(d) == 3}


# ---------------------------------------------------------------- (a) dropout
def dropout_audit(data) -> dict:
    rng = np.random.default_rng(SEED)
    names = sorted(data)
    packed = {t: {c: (data[t][c]["y"].to_numpy(),
                      data[t][c]["s"].to_numpy(),
                      data[t][c]["doc_id"].to_numpy()) for c in CELLS} for t in names}
    docs_all = sorted({d for t in names for c in CELLS
                       for d in pd.unique(packed[t][c][2]) if pd.notna(d)})
    doc_idx = {d: i for i, d in enumerate(docs_all)}
    observed = {c: {t: fast_auc(*packed[t][c][:2]) for t in names} for c in CELLS}

    drops = {c: {t: 0 for t in names} for c in CELLS}
    means_plain, means_strat = {c: [] for c in CELLS}, {c: [] for c in CELLS}
    n_docs = {c: {t: int(len(pd.unique(packed[t][c][2]))) for t in names} for c in CELLS}

    # Precompute, once per (target, cell): the global doc index of every compound
    # and its local doc index. Rebuilding these per draw -- a Python list
    # comprehension over up to 22,000 compounds, 234,000 times -- is what made a
    # first version of this script unusable.
    gidx, linv, lsize = {}, {}, {}
    for t in names:
        for c in CELLS:
            d = packed[t][c][2]
            gidx[(t, c)] = np.array([doc_idx.get(x, -1) for x in d], dtype=np.int64)
            uq, inv = np.unique(d.astype(str), return_inverse=True)
            linv[(t, c)] = inv
            lsize[(t, c)] = len(uq)

    for _ in range(N_BOOT):
        mult = rng.poisson(1.0, len(docs_all))
        padded = np.concatenate([mult, [1]])        # index -1 -> weight 1
        for c in CELLS:
            kept_plain = []
            for t in names:
                y, s, _ = packed[t][c]
                w = padded[gidx[(t, c)]].astype(float)
                m = w > 0
                ok = m.sum() >= 20 and y[m].sum() >= 3 and (1 - y[m]).sum() >= 3
                if ok:
                    a = weighted_auc(y, s, w)
                    if a is not None:
                        kept_plain.append(a)
                else:
                    drops[c][t] += 1
                    # Discarded on purpose. The published plain-arm numbers were
                    # drawn from this stream with one such call per dropped cell;
                    # keeping it leaves them bit-identical.
                    rng.integers(0, lsize[(t, c)], size=lsize[(t, c)])
            if kept_plain: means_plain[c].append(float(np.mean(kept_plain)))

    # Stratified arm: every cell resamples its own documents on every draw, so
    # every target contributes to every replicate.
    rng_strat = np.random.default_rng(SEED + 1)
    n_redraws = {c: 0 for c in CELLS}
    for _ in range(N_BOOT):
        for c in CELLS:
            kept_strat = []
            for t in names:
                y, s, _ = packed[t][c]
                if observed[c][t] is None:      # one class in the full cell
                    raise ValueError(f"{t}/{c}: AUC undefined on the observed cell")
                inv, k = linv[(t, c)], lsize[(t, c)]
                while True:
                    cnt = np.bincount(rng_strat.integers(0, k, size=k), minlength=k)
                    w2 = cnt[inv].astype(float)
                    if (w2 * y).sum() > 0 and (w2 * (1 - y)).sum() > 0:
                        break
                    n_redraws[c] += 1
                kept_strat.append(weighted_auc(y, s, w2))
            assert len(kept_strat) == len(names)
            means_strat[c].append(float(np.mean(kept_strat)))

    out = {"n_boot": N_BOOT, "stratified_single_class_redraws": n_redraws,
           "per_cell": {}, "drop_bias": {}}
    for c in CELLS:
        rate = {t: drops[c][t] / N_BOOT for t in names}
        dropper = [t for t in names if rate[t] > 0.05]
        auc_drop = [observed[c][t] for t in dropper if observed[c][t] is not None]
        auc_keep = [observed[c][t] for t in names
                    if rate[t] <= 0.05 and observed[c][t] is not None]
        plug = float(np.mean([v for v in observed[c].values() if v is not None]))
        out["per_cell"][c] = {
            "plug_in_equal_target": plug,
            "bootstrap_mean_plain": float(np.mean(means_plain[c])) if means_plain[c] else None,
            "bootstrap_ci_plain": [float(np.percentile(means_plain[c], 2.5)),
                                   float(np.percentile(means_plain[c], 97.5))] if means_plain[c] else None,
            "bootstrap_mean_stratified": float(np.mean(means_strat[c])) if means_strat[c] else None,
            "bootstrap_ci_stratified": [float(np.percentile(means_strat[c], 2.5)),
                                        float(np.percentile(means_strat[c], 97.5))] if means_strat[c] else None,
            "mean_dropout_rate": float(np.mean(list(rate.values()))),
            "max_dropout_rate": float(max(rate.values())),
            "n_targets_dropping_over_5pct": len(dropper),
            "mean_auc_of_droppers": float(np.mean(auc_drop)) if auc_drop else None,
            "mean_auc_of_keepers": float(np.mean(auc_keep)) if auc_keep else None,
            "worst_droppers": sorted(((round(rate[t], 3), t, n_docs[c][t])
                                      for t in dropper), reverse=True)[:6],
        }
    for a, b in (("seen_same", "unseen_same"), ("unseen_same", "unseen_future"),
                 ("seen_same", "unseen_future")):
        pa, pb = out["per_cell"][a], out["per_cell"][b]
        out["drop_bias"][f"{a}->{b}"] = {
            "plug_in_drop": pa["plug_in_equal_target"] - pb["plug_in_equal_target"],
            "bootstrap_drop_plain": (pa["bootstrap_mean_plain"] - pb["bootstrap_mean_plain"])
            if pa["bootstrap_mean_plain"] and pb["bootstrap_mean_plain"] else None,
            "bootstrap_drop_stratified": (pa["bootstrap_mean_stratified"] - pb["bootstrap_mean_stratified"])
            if pa["bootstrap_mean_stratified"] and pb["bootstrap_mean_stratified"] else None,
        }
    return out


# ------------------------------------------------- (b) block-level permutation
def block_permutation(data) -> dict:
    rng = np.random.default_rng(SEED)
    names = sorted(data)
    out = {"n_perm": N_PERM, "below": BELOW, "per_cell": {}, "cells": {}}
    tot_obs = tot_exp = 0
    for c in CELLS:
        obs_below = exp_below = 0.0
        n_cells = 0
        for t in names:
            df = data[t][c]
            y = df["y"].to_numpy(); s = df["s"].to_numpy()
            doc = df["doc_id"].fillna("__NA__").to_numpy()
            a_obs = fast_auc(y, s)
            if a_obs is None:
                continue
            n_cells += 1
            obs_below += int(a_obs < BELOW)
            uq, inv = np.unique(doc, return_inverse=True)
            n_per = np.bincount(inv, minlength=len(uq))
            e_per = np.bincount(inv, weights=y, minlength=len(uq))
            rate = np.divide(e_per, n_per, out=np.zeros_like(e_per), where=n_per > 0)
            hits = 0
            for _ in range(N_PERM):
                perm_rate = rng.permutation(rate)          # break doc <-> similarity
                yk = (rng.random(len(y)) < perm_rate[inv]).astype(int)
                a = fast_auc(yk, s)
                if a is not None and a < BELOW:
                    hits += 1
            exp_below += hits / N_PERM
            out["cells"].setdefault(c, {})[t] = {
                "auc": a_obs, "p_below_block_null": hits / N_PERM,
                "n_docs": int(len(uq)), "n": int(len(y))}
        out["per_cell"][c] = {"n_cells": n_cells, "observed_below": int(obs_below),
                              "expected_below_block_null": round(exp_below, 2)}
        tot_obs += obs_below; tot_exp += exp_below
    out["total"] = {"observed_below": int(tot_obs),
                    "expected_below_block_null": round(tot_exp, 2)}
    return out


def main() -> int:
    t0 = time.time()
    data = load_all()
    print(f"R24: {len(data)} targets x {len(CELLS)} cells", flush=True)
    print("(a) Poisson-bootstrap dropout audit ...", flush=True)
    a = dropout_audit(data)
    print("(b) block-level permutation null ...", flush=True)
    b = block_permutation(data)
    out = {"n_targets": len(data),
           "dropout_audit": a, "block_permutation": b,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R24_resampling_diagnostics.json").write_text(json.dumps(out, indent=2))

    print("\n(a) dropout and its effect on the equal-target mean:")
    for c, v in a["per_cell"].items():
        print(f"  {c:16} plug-in {v['plug_in_equal_target']:.4f} | boot plain "
              f"{v['bootstrap_mean_plain']:.4f} | boot stratified "
              f"{v['bootstrap_mean_stratified']:.4f} | mean dropout "
              f"{v['mean_dropout_rate']*100:5.1f}% (max {v['max_dropout_rate']*100:.0f}%)")
        print(f"                   droppers>5%: {v['n_targets_dropping_over_5pct']}  "
              f"their AUC {v['mean_auc_of_droppers']} vs keepers {v['mean_auc_of_keepers']}")
    print("\n  drops:")
    for k, v in a["drop_bias"].items():
        print(f"    {k:28} plug-in {v['plug_in_drop']:+.4f} | plain "
              f"{v['bootstrap_drop_plain']:+.4f} | stratified {v['bootstrap_drop_stratified']:+.4f}")
    print("\n(b) cells below 0.45, observed vs the BLOCK-level null:")
    for c, v in b["per_cell"].items():
        print(f"  {c:16} observed {v['observed_below']:2d}  expected "
              f"{v['expected_below_block_null']:5.2f}  (of {v['n_cells']} cells)")
    print(f"  TOTAL            observed {b['total']['observed_below']}  expected "
          f"{b['total']['expected_below_block_null']}   "
          f"(§3.7 reports 20 vs 20.4 under the WITHIN-publication null)")
    print(f"\nwrote reports/R24_resampling_diagnostics.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
