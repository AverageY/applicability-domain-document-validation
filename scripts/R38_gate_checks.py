#!/usr/bin/env python
"""R38: checks behind the SI text on cutoffs and calibration (S7).

Recombines saved predictions only (data/processed/panel_ad_lgbm_*.csv). No
refits and no network.

  - the inside-minus-outside large-error gap per target (the primary estimate)
    at 0.35 and at the stricter cutoffs 0.5, 0.6 and 0.7, with 2,000-draw
    target-level intervals, and the targets with few molecules on one side;
  - pooled RMSE against the equal-target mean RMSE, also without the three
    targets that hold the most condition-B squared error;
  - the pooled gap with and without those three targets, and the per-target gap
    weighted by each target's number of molecules;
  - for the calibration of R10, how many molecules each feasible split rests on
    and how often the evaluation half still meets the 15% limit, per seed;
  - over the five seeds together, per condition: how often the limit is met, how
    far it is missed when it is, the mean error share on the evaluation half,
    and the share of large errors with no cutoff at all;
  - at each stricter cutoff, the change in the per-target gap from 0.35 on the
    targets that have molecules on both sides;
  - every cutoff of R10's grid applied to the whole test set of a condition, all
    targets pooled: which of them keep the large-error share within the 15%
    limit, with R10's rule on the number of molecules inside.

Controls: the 0.35 per-target gaps must reproduce R17 and the feasible counts
and mean optimism must reproduce R10, or the run stops.

Writes reports/R38_gate_checks.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from btkml.config import REPORTS  # noqa: E402
import R10_calibrated_gate as R10  # noqa: E402

SEED = 42
N_BOOT = 2000
CUTS = (0.35, 0.5, 0.6, 0.7)
LARGE = 1.0
FEW = 10          # a side with fewer molecules than this is counted as small
N_TOP = 3
TOP_CELL = "unseen_same"


def interval(v: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    draws = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def gaps_at(data: dict, cut: float) -> dict:
    gap, size, n_in, n_out = [], [], [], []
    for df in data.values():
        ins = df["sim"] >= cut
        if ins.sum() and (~ins).sum():
            big = df["err"] > LARGE
            gap.append(big[ins].mean() - big[~ins].mean())
            size.append(len(df))
            n_in.append(int(ins.sum()))
            n_out.append(int((~ins).sum()))
    g = np.array(gap)
    return {"n_targets": len(g), "mean": float(g.mean()), "ci": interval(g),
            "weighted_by_target_size": float(np.average(g, weights=size)),
            "min_n_in": min(n_in), "min_n_out": min(n_out),
            "targets_few_in": sum(x < FEW for x in n_in),
            "targets_few_out": sum(x < FEW for x in n_out)}


def gap_by_target(data: dict, cut: float) -> dict:
    out = {}
    for t, df in data.items():
        ins = df["sim"] >= cut
        if ins.sum() and (~ins).sum():
            big = df["err"] > LARGE
            out[t] = float(big[ins].mean() - big[~ins].mean())
    return out


def change_from_lenient(data: dict, cut: float) -> dict:
    """Gap at cut minus gap at CUTS[0], per target. Negative: the stricter cutoff separates better."""
    strict, lenient = gap_by_target(data, cut), gap_by_target(data, CUTS[0])
    names = sorted(set(strict) & set(lenient))
    d = np.array([strict[t] - lenient[t] for t in names])
    return {"n_targets": len(d), "mean": float(d.mean()), "ci": interval(d)}


def pooled_gap(data: dict, names: list[str], cut: float) -> float:
    s = np.concatenate([data[t]["sim"].to_numpy() for t in names])
    big = np.concatenate([data[t]["err"].to_numpy() for t in names]) > LARGE
    return float(big[s >= cut].mean() - big[s < cut].mean())


def rmse(data: dict, names: list[str]) -> dict:
    sq = {t: float((data[t]["err"] ** 2).sum()) for t in names}
    n = {t: len(data[t]) for t in names}
    return {"pooled": float(np.sqrt(sum(sq.values()) / sum(n.values()))),
            "equal_target": float(np.mean([np.sqrt(sq[t] / n[t]) for t in names]))}


def whole_set_sweep(data: dict, names: list[str]) -> dict:
    """R10's cutoff rules applied to all test molecules of a condition, with no split."""
    s = np.concatenate([data[t]["sim"].to_numpy() for t in names])
    big = np.concatenate([data[t]["err"].to_numpy() for t in names]) > LARGE
    rows = []
    for cut in R10.GRID:
        inside = s >= cut
        if inside.sum() < R10.MIN_INSIDE:
            continue
        rows.append({"cutoff": float(cut), "share_large_inside": float(big[inside].mean()),
                     "n_inside": int(inside.sum()), "coverage": float(inside.mean())})
    low = min(rows, key=lambda r: r["share_large_inside"])
    return {"n_targets": len(names), "n_molecules": int(len(s)), "n_cutoffs_scored": len(rows),
            "highest_cutoff_scored": max(r["cutoff"] for r in rows), "lowest_share": low,
            "meeting_limit": [r for r in rows if r["share_large_inside"] <= R10.TARGET_ERR],
            "at_035": next(r for r in rows if abs(r["cutoff"] - CUTS[0]) < 1e-9)}


def calibration_splits(data: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    kept, passed_at, fail_on_whole = [], [], 0
    split_targets = [d for d in data.values() if d["doc_id"].nunique() >= R10.MIN_DOCS]
    s = np.concatenate([d["sim"].to_numpy() for d in split_targets])
    big = np.concatenate([d["err"].to_numpy() for d in split_targets]) > LARGE
    for _ in range(R10.N_SPLIT):
        cal, ev = R10.split_by_publication(data, rng)
        if len(cal) + len(ev) != len(s):
            raise SystemExit("control failed: the two halves do not make up the whole test set")
        cut = R10.pick_cutoff(cal)
        if cut is not None:
            kept.append((R10.score(cal, cut), R10.score(ev, cut)))
            whole_fails = bool(big[s >= cut].mean() > R10.TARGET_ERR)
            fail_on_whole += whole_fails
            if kept[-1][1]["err_in"] <= R10.TARGET_ERR:
                if whole_fails:
                    raise SystemExit("control failed: passed on both halves but not on the whole test set")
                passed_at.append(float(cut))
    opt = [e["err_in"] - c["err_in"] for c, e in kept]
    cal_n = [c["n_in"] for c, _ in kept]
    ev_n = [e["n_in"] for _, e in kept]
    return {"n_feasible": len(kept), "optimism_mean": float(np.mean(opt)),
            "n_optimism_positive": sum(x > 0 for x in opt),
            "n_delivered_within_limit": sum(e["err_in"] <= R10.TARGET_ERR for _, e in kept),
            "cal_n_in_range": [min(cal_n), max(cal_n)],
            "eval_n_in_range": [min(ev_n), max(ev_n)],
            "eval_n_in_median": float(np.median(ev_n)),
            "eval_err_in": [float(e["err_in"]) for _, e in kept],
            "cutoffs_passing_on_both_halves": passed_at,
            "n_cutoff_fails_on_whole_set": int(fail_on_whole)}


def across_seeds(data: dict, by_seed: list[dict]) -> dict:
    """The five seeds of one condition taken together."""
    e = np.array([x for v in by_seed for x in v["eval_err_in"]])
    excess = e[e > R10.TARGET_ERR] - R10.TARGET_ERR
    every = np.concatenate([d["err"].to_numpy() for d in data.values()]) > LARGE
    seed_means = [float(np.mean(v["eval_err_in"])) for v in by_seed]
    return {"n_cutoff_fails_on_whole_set": int(sum(v["n_cutoff_fails_on_whole_set"] for v in by_seed)),
            "cutoffs_passing_on_both_halves": sorted(c for v in by_seed for c in v["cutoffs_passing_on_both_halves"]),
            "n_feasible": int(len(e)), "n_within_limit": int((e <= R10.TARGET_ERR).sum()),
            "n_missed": int(len(excess)),
            "miss_excess_median": float(np.median(excess)),
            "miss_excess_max": float(excess.max()),
            "mean_eval_err_in": float(e.mean()),
            "seed_mean_eval_err_in_range": [min(seed_means), max(seed_means)],
            "n_seeds_mean_above_limit": int(sum(m > R10.TARGET_ERR for m in seed_means)),
            "large_error_share_without_cutoff": float(every.mean()),
            "n_molecules_without_cutoff": int(len(every))}


def main() -> None:
    data = {c: R10.load(c) for c in R10.CELLS}
    r17 = json.loads((REPORTS / "R17_orphan_descriptives.json").read_text())["gate_gap_035"]
    r10 = json.loads((REPORTS / "R10_calibrated_gate.json").read_text())

    gaps = {str(cut): {R10.CELLS[c]: gaps_at(data[c], cut) for c in data} for cut in CUTS}
    for c, name in R10.CELLS.items():
        got, want = gaps["0.35"][name]["mean"], r17[c]["mean"]
        if abs(got - want) > 1e-9:
            raise SystemExit(f"control failed: {name} gap {got} against R17 {want}")

    sq = {t: float((d["err"] ** 2).sum()) for t, d in data[TOP_CELL].items()}
    top = sorted(sq, key=sq.get, reverse=True)[:N_TOP]
    pooling = {}
    for c, name in R10.CELLS.items():
        every = sorted(data[c])
        rest = [t for t in every if t not in top]
        pooling[name] = {
            "rmse": rmse(data[c], every), "rmse_without_top": rmse(data[c], rest),
            "pooled_gap": pooled_gap(data[c], every, CUTS[0]),
            "pooled_gap_without_top": pooled_gap(data[c], rest, CUTS[0]),
            "per_target_gap_without_top": gaps_at({t: data[c][t] for t in rest}, CUTS[0])["mean"]}

    calib = {}
    for seed in R10.ROBUSTNESS_SEEDS:
        calib[str(seed)] = {}
        for c, name in R10.CELLS.items():
            got = calibration_splits(data[c], seed)
            want = r10["robustness_per_seed"][str(seed)][name]
            if (got["n_feasible"] != want["n_feasible"]
                    or abs(got["optimism_mean"] - want["optimism_err_in"]) > 1e-9):
                raise SystemExit(f"control failed: seed {seed} {name} against R10")
            calib[str(seed)][name] = got

    seeds_together = {name: across_seeds(data[c], [calib[s][name] for s in calib])
                      for c, name in R10.CELLS.items()}
    for name, v in seeds_together.items():
        kept = sum(calib[s][name]["n_delivered_within_limit"] for s in calib)
        if kept != v["n_within_limit"]:
            raise SystemExit(f"control failed: {name} within-limit count across seeds")
    strict_change = {str(cut): {name: change_from_lenient(data[c], cut)
                                for c, name in R10.CELLS.items()} for cut in CUTS[1:]}
    for cut, by in strict_change.items():
        for name, v in by.items():
            # Every target has both sides at 0.35, so the change must equal the difference of means
            # taken over the same targets.
            data_c = data[[c for c, n in R10.CELLS.items() if n == name][0]]
            a, b = gap_by_target(data_c, float(cut)), gap_by_target(data_c, CUTS[0])
            same = float(np.mean([a[t] for t in a]) - np.mean([b[t] for t in a]))
            if abs(same - v["mean"]) > 1e-12 or v["n_targets"] != gaps[cut][name]["n_targets"]:
                raise SystemExit(f"control failed: change from 0.35 at {cut} {name}")

    whole = {name: whole_set_sweep(data[c], sorted(data[c])) for c, name in R10.CELLS.items()}
    for c, name in R10.CELLS.items():
        s = np.concatenate([d["sim"].to_numpy() for d in data[c].values()])
        big = np.concatenate([d["err"].to_numpy() for d in data[c].values()]) > LARGE
        gap = float(big[s >= CUTS[0]].mean() - big[s < CUTS[0]].mean())
        if (abs(gap - pooling[name]["pooled_gap"]) > 1e-12
                or abs(whole[name]["at_035"]["share_large_inside"] - big[s >= CUTS[0]].mean()) > 1e-12):
            raise SystemExit(f"control failed: whole-set sweep at {CUTS[0]}, {name}")
    kept = {name: sorted(t for t, d in data[c].items() if d["doc_id"].nunique() >= R10.MIN_DOCS)
            for c, name in R10.CELLS.items()}
    whole_calibrated_targets = {name: whole_set_sweep(data[c], kept[name]) for c, name in R10.CELLS.items()}

    skipped = {name: sorted(t for t, d in data[c].items()
                            if d["doc_id"].nunique() < R10.MIN_DOCS)
               for c, name in R10.CELLS.items()}

    out = {"seed": SEED, "n_boot": N_BOOT, "few_below": FEW,
           "targets_skipped_in_calibration": skipped,
           "per_target_gap": gaps,
           "top_squared_error_targets_B": top,
           "top_share_squared_error_B": float(sum(sq[t] for t in top) / sum(sq.values())),
           "pooling": pooling, "calibration_splits": calib,
           "calibration_across_seeds": seeds_together,
           "gap_change_from_035": strict_change,
           "whole_set_sweep": whole, "whole_set_sweep_calibrated_targets": whole_calibrated_targets}
    (REPORTS / "R38_gate_checks.json").write_text(json.dumps(out, indent=2))

    for cut, by in gaps.items():
        for name, v in by.items():
            print(f"gap {cut} {name} n={v['n_targets']} {v['mean']:+.3f} "
                  f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] byN {v['weighted_by_target_size']:+.3f} "
                  f"few_in {v['targets_few_in']} few_out {v['targets_few_out']} "
                  f"min {v['min_n_in']}/{v['min_n_out']}")
    print(top, round(out["top_share_squared_error_B"], 3))
    for name, v in pooling.items():
        print(name, {k: (round(x, 3) if isinstance(x, float) else
                         {a: round(b, 3) for a, b in x.items()}) for k, x in v.items()})
    for seed, by in calib.items():
        for name, v in by.items():
            print(seed, name, {k: v[k] for k in v if k not in ("optimism_mean", "eval_err_in")})
    for name, v in seeds_together.items():
        print("five seeds", name, v)
    for name in whole:
        for lab, v in (("all targets", whole[name]), ("calibrated targets", whole_calibrated_targets[name])):
            print(f"whole set {name} ({lab}): lowest {v['lowest_share']} | meeting the limit {len(v['meeting_limit'])}: "
                  f"{v['meeting_limit'][:2]}")
    for cut, by in strict_change.items():
        for name, v in by.items():
            print(f"change from 0.35 at {cut} {name} n={v['n_targets']} {v['mean']:+.4f} "
                  f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")


if __name__ == "__main__":
    main()
