#!/usr/bin/env python
"""R47: target-level intervals for results that were printed without one. No refits.

  1. The same-publication and other-publication AD scores of condition A, and
     their paired differences from the full AD and from each other.
  2. The publication swap: the paired difference in AD AUC and in mean absolute
     error between the random training sample and training without the test
     publications.
  3. The journals-only rerun: the paired C minus B difference, and the paired
     difference from the all-document results on the same targets.
  4. The two one-factor changes: the pooled shares of the grouped A to B drop,
     with targets resampled.

All intervals are 95% percentile bootstraps over targets, paired by target. They
come from ONE split each, and say nothing about another split.

Controls, which must pass before anything is written: every point estimate must
reproduce the saved value that the paper prints.

Reads data/processed and reports/ only. Writes reports/R47_missing_intervals.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from R14_bin_decomposition import binned_auc  # noqa: E402

N_BOOT = 2000              # the usual count in the paper
SEED = 42
CHECK_DRAWS = 100_000      # only to see whether an interval end depends on draw noise
CELLS = ("seen_same", "unseen_same", "unseen_future")


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def interval(values: np.ndarray, draws: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"n_targets": int(len(v)), "mean": float(v.mean()), "ci": interval(v),
            "ci_many_draws": interval(v, CHECK_DRAWS), "n_above_zero": int((v > 0).sum()),
            "median": float(np.median(v))}


def neighbour_scores() -> dict:
    r4 = load("R4_percompound_decomposition.json")
    pool = load("panel_ad_pool_lgbm.json")["targets"]
    per = r4["per_target"]
    names = sorted(per)
    col = {k: np.array([per[t][k] for t in names]) for k in ("auc_own", "auc_other", "auc_any")}
    for k, v in col.items():
        require(abs(v.mean() - r4["pooled"][k]) < 1e-12, f"saved mean of {k}")
    full = np.array([pool[t]["seen_same"]["auc"] for t in names])
    require(np.allclose(col["auc_any"], full, atol=1e-9), "the full score in R4 against the main condition A AUC")
    levels = {k: {"mean": float(v.mean()), "ci": interval(v)} for k, v in col.items()}
    return {"levels": levels,
            "same_minus_full": summary(col["auc_own"] - col["auc_any"]),
            "other_minus_full": summary(col["auc_other"] - col["auc_any"]),
            "same_minus_other": summary(col["auc_own"] - col["auc_other"]),
            "other_minus_half": summary(col["auc_other"] - 0.5)}


def swap() -> dict:
    e = load("E2b_similarity_swap_full.json")
    per = e["per_target"]
    names = sorted(per)
    col = lambda k: np.array([per[t][k] for t in names])
    for k in ("auc_A_sub", "auc_other_only"):
        require(abs(col(k).mean() - e["pooled"][k]) < 1e-12, f"saved mean of {k}")
    random_mae, held_mae = col("mae_A_sub"), col("mae_other_only")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(names), size=(N_BOOT, len(names)))
    ratio = held_mae[idx].mean(axis=1) / random_mae[idx].mean(axis=1) - 1
    return {"auc_random": float(col("auc_A_sub").mean()), "auc_without": float(col("auc_other_only").mean()),
            "auc_random_minus_without": summary(col("auc_A_sub") - col("auc_other_only")),
            "mae_random": float(random_mae.mean()), "mae_without": float(held_mae.mean()),
            "mae_without_minus_random": summary(held_mae - random_mae),
            "mae_rise_share": float(held_mae.mean() / random_mae.mean() - 1),
            "mae_rise_share_ci": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]}


def journals() -> dict:
    r26, r28 = load("R26_journal_only.json"), load("R28_journal_matched.json")
    pool = load("panel_ad_pool_lgbm.json")["targets"]
    names = r28["targets"]
    jo = {c: np.array([r26["per_target"][t][letter]["auc"] for t in names])   # R26 names them A, B, C
          for c, letter in zip(CELLS, "ABC")}
    full = {c: np.array([pool[t][c]["auc"] for t in names]) for c in CELLS}
    for c, letter in zip(CELLS, "ABC"):
        require(abs(jo[c].mean() - r28["cells"][letter]["journal_only_auc"]) < 1e-12, f"journals-only mean {letter}")
        require(abs(full[c].mean() - r28["cells"][letter]["auc"]) < 1e-12, f"all-document mean {letter}")
    a, b, c = CELLS
    require(abs((jo[a] - jo[b]).mean() - r28["journal_minus_all_document"]["A_to_B_step_journal_only"]) < 1e-12,
            "journals-only A to B step")
    return {"n_targets": len(names),
            "journals_C_minus_B": summary(jo[c] - jo[b]),
            "all_documents_C_minus_B": summary(full[c] - full[b]),
            "change_B": summary(jo[b] - full[b]),
            "change_C": summary(jo[c] - full[c]),
            "change_A_to_B_drop": summary((jo[a] - jo[b]) - (full[a] - full[b])),
            "journals_A_to_B_drop": summary(jo[a] - jo[b])}


def one_factor() -> dict:
    bins, saved = load("fig_similarity_bins.json"), load("R14_bin_decomposition.json")
    edges = np.array(bins["edges"], dtype=float)
    n_groups = len(edges) - 1
    counts = {}
    for cell in CELLS[:2]:
        names = sorted(p.name[len("panel_ad_lgbm_"):-len(f"_{cell}.csv")]
                       for p in PROCESSED.glob(f"panel_ad_lgbm_*_{cell}.csv"))
        n, k = np.zeros((len(names), n_groups)), np.zeros((len(names), n_groups))
        for i, t in enumerate(names):
            d = pd.read_csv(PROCESSED / f"panel_ad_lgbm_{t}_{cell}.csv")
            g = np.clip(np.searchsorted(edges, d["sim"].to_numpy(), side="right") - 1, 0, n_groups - 1)
            np.add.at(n[i], g, 1)
            np.add.at(k[i], g, (d["err"] > 1.0).to_numpy().astype(float))
        want = bins["cells"][cell]["bins"]
        require([int(x) for x in n.sum(0)] == [w["n"] for w in want], f"molecules per group, {cell}")
        require(np.allclose(k.sum(0) / n.sum(0), [w["error_rate"] for w in want], atol=1e-12), f"error shares, {cell}")
        counts[cell] = (names, n, k)
    names_a, na, ka = counts[CELLS[0]]
    names_b, nb, kb = counts[CELLS[1]]
    require(names_a == names_b, "A and B cover different targets")

    def shares(idx):
        NA, KA, NB, KB = na[idx].sum(0), ka[idx].sum(0), nb[idx].sum(0), kb[idx].sum(0)
        pa = np.divide(KA, NA, out=np.zeros_like(KA), where=NA > 0)
        pb = np.divide(KB, NB, out=np.zeros_like(KB), where=NB > 0)
        a, b = binned_auc(NA, pa), binned_auc(NB, pb)
        return a - b, (a - binned_auc(NB, pa)) / (a - b), (a - binned_auc(NA, pb)) / (a - b)

    point = shares(np.arange(len(names_a)))
    cf = saved["counterfactual"]
    require(abs(point[1] - cf["range_restriction"]["share_of_drop"]) < 1e-12 and
            abs(point[2] - cf["error_floor_elevation"]["share_of_drop"]) < 1e-12, "saved one-factor shares")
    rng = np.random.default_rng(SEED)
    draws = np.array([shares(rng.integers(0, len(names_a), len(names_a))) for _ in range(N_BOOT)])
    q = lambda i: [float(np.percentile(draws[:, i], 2.5)), float(np.percentile(draws[:, i], 97.5))]
    return {"n_targets": len(names_a), "drop": float(point[0]), "drop_ci": q(0),
            "lower_similarity_share": float(point[1]), "lower_similarity_ci": q(1),
            "more_errors_share": float(point[2]), "more_errors_ci": q(2),
            "share_of_draws_each_over_half": float(np.mean((draws[:, 1] > 0.5) & (draws[:, 2] > 0.5))),
            "share_of_draws_both_above_zero": float(np.mean((draws[:, 1] > 0) & (draws[:, 2] > 0))),
            "share_of_draws_sum_over_one": float(np.mean(draws[:, 1] + draws[:, 2] > 1))}


def main() -> None:
    out = {"interval": "target-level percentile bootstrap, paired by target, one split",
           "n_boot": N_BOOT, "seed": SEED, "check_draws": CHECK_DRAWS,
           "neighbour_scores": neighbour_scores(), "publication_swap": swap(),
           "journals": journals(), "one_factor": one_factor()}
    (REPORTS / "R47_missing_intervals.json").write_text(json.dumps(out, indent=2) + "\n")
    print("controls passed")
    f = lambda v: f"{v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] ({CHECK_DRAWS}: [{v['ci_many_draws'][0]:+.4f}, {v['ci_many_draws'][1]:+.4f}]) above 0 on {v['n_above_zero']}/{v['n_targets']}, median {v['median']:+.4f}"
    s = out["neighbour_scores"]
    for k, v in s["levels"].items():
        print(f"  {k:10} {v['mean']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]")
    for k in ("same_minus_full", "other_minus_full", "same_minus_other", "other_minus_half"):
        print(f"  {k:18} {f(s[k])}")
    w = out["publication_swap"]
    print(f"swap: AUC {w['auc_random']:.4f} vs {w['auc_without']:.4f}: {f(w['auc_random_minus_without'])}")
    print(f"      MAE {w['mae_random']:.4f} vs {w['mae_without']:.4f}: {f(w['mae_without_minus_random'])}; rise {w['mae_rise_share']:.1%} [{w['mae_rise_share_ci'][0]:.1%}, {w['mae_rise_share_ci'][1]:.1%}]")
    j = out["journals"]
    for k in ("journals_C_minus_B", "all_documents_C_minus_B", "change_B", "change_C", "change_A_to_B_drop"):
        print(f"journals {k:24} {f(j[k])}")
    o = out["one_factor"]
    print(f"one factor: drop {o['drop']:.4f} {o['drop_ci']}; lower similarity {o['lower_similarity_share']:.1%} [{o['lower_similarity_ci'][0]:.1%}, {o['lower_similarity_ci'][1]:.1%}]; "
          f"more errors {o['more_errors_share']:.1%} [{o['more_errors_ci'][0]:.1%}, {o['more_errors_ci'][1]:.1%}]; each over half in {o['share_of_draws_each_over_half']:.0%} of draws, both above 0 in {o['share_of_draws_both_above_zero']:.0%}, sum over 1 in {o['share_of_draws_sum_over_one']:.0%}")


if __name__ == "__main__":
    main()
