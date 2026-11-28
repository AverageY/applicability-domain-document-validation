#!/usr/bin/env python
"""R42: condition C against chance at the later time cutoffs.

cut_sensitivity.py saved intervals for the differences between conditions only,
and the later cutoffs keep fewer targets than the main design. From saved
per-target AUCs, this script adds for each cutoff:

  1. a 95% target-level interval for the mean AUC of C (and of A and B);
  2. the main-design (cutoff 2019) A, B and C on the same targets, and the
     paired per-target change in C from the main design to the cutoff.

The draws match cut_sensitivity.py (B target-level draws, seed 7).

Controls, which must pass before anything is written:
  - the saved mean A, B and C at every cutoff;
  - every saved difference interval in cut_sensitivity.json, exactly;
  - the main mean A, B and C, from two saved reports that must agree per target;
  - the saved main-design target-level interval for C in R12, exactly.

No refits. Reads reports/ only.

Output: reports/R42_cut_c_intervals.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CELLS = ("seen_same", "unseen_same", "unseen_future")
PAIRS = (("seen_same", "unseen_same"), ("unseen_same", "unseen_future"),
         ("seen_same", "unseen_future"))
CUT_SEED = 7            # cut_sensitivity.py: RNG = np.random.default_rng(7)
CHECK_DRAWS = 100_000   # only to see whether an interval end depends on draw noise


def saved_constant(script: str, pattern: str) -> int:
    text = (ROOT / "scripts" / script).read_text()
    return int(re.search(pattern, text, re.M).group(1))


def boot(v: np.ndarray, rng, n: int) -> list[float]:
    draws = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def main() -> None:
    cut = json.loads((REPORTS / "cut_sensitivity.json").read_text())
    pool = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())
    r12 = json.loads((REPORTS / "R12_model_rows.json").read_text())
    n_draws = saved_constant("cut_sensitivity.py", r"^B = (\d+)")
    cuts = {y: v for y, v in cut["cuts"].items() if v["targets"]}
    controls = {}

    # saved means per cutoff
    worst = 0.0
    for blk in cuts.values():
        for c in CELLS:
            got = np.mean([t[c]["auc"] for t in blk["targets"].values()])
            worst = max(worst, abs(got - blk["pooled"][c]["mean"]))
    require(worst < 1e-12, "saved cutoff means")
    controls["cutoff_means_max_abs_deviation"] = float(worst)

    # saved difference intervals, replaying cut_sensitivity.py's random stream
    rng = np.random.default_rng(CUT_SEED)
    n_ci, worst = 0, 0.0
    for blk in cuts.values():
        per = blk["targets"]
        names = sorted(per)   # the order in which cut_sensitivity.py ran them
        for a, b in PAIRS:
            d = np.array([per[t][b]["auc"] - per[t][a]["auc"] for t in names])
            draws = [float(np.mean(d[rng.integers(0, len(d), len(d))]))
                     for _ in range(n_draws)]
            got = [np.quantile(draws, .025), np.quantile(draws, .975)]
            want = blk["pooled"][f"{a}_minus_{b}"]["ci"]
            worst = max(worst, float(np.max(np.abs(np.subtract(got, want)))))
            n_ci += 1
    require(worst < 1e-12, f"saved difference intervals (max deviation {worst})")
    controls["difference_intervals_reproduced"] = n_ci
    controls["difference_intervals_max_abs_deviation"] = worst

    # main design: two saved sources must agree per target and in the mean
    main_pt = {c: r12["models"]["lgbm"]["cells"][c]["per_target"] for c in CELLS}
    worst = 0.0
    for c in CELLS:
        for t, v in main_pt[c].items():
            worst = max(worst, abs(v - pool["targets"][t][c]["auc"]))
        worst = max(worst, abs(np.mean(list(main_pt[c].values()))
                               - pool["pooled"][c]["mean_auc"]))
    require(worst < 1e-9, f"main per-target AUCs and means (max deviation {worst})")
    controls["main_two_sources_max_abs_deviation"] = float(worst)

    # saved main interval for C, replaying R12's random stream (A, B, then C)
    rng = np.random.default_rng(r12["seed"])
    for c in CELLS:
        got = boot(np.array(list(main_pt[c].values())), rng, r12["n_boot"])
        want = r12["models"]["lgbm"]["cells"][c]["ci"]
        require(np.allclose(got, want, atol=1e-12, rtol=0), f"R12 interval {c}")
    controls["main_target_intervals_reproduced"] = len(CELLS)

    out_cuts = {}
    for year, blk in cuts.items():
        per = blk["targets"]
        names = sorted(per)
        require(all(t in main_pt[c] for t in names for c in CELLS),
                f"cutoff {year} has a target missing from the main design")
        at_cut, same = {}, {}
        for c in CELLS:
            v = np.array([per[t][c]["auc"] for t in names])
            m = np.array([main_pt[c][t] for t in names])
            at_cut[c] = {"mean": float(v.mean()),
                         "ci": boot(v, np.random.default_rng(CUT_SEED), n_draws)}
            same[c] = {"mean": float(m.mean()),
                       "ci": boot(m, np.random.default_rng(CUT_SEED), n_draws)}
        c_cut = np.array([per[t]["unseen_future"]["auc"] for t in names])
        c_main = np.array([main_pt["unseen_future"][t] for t in names])
        diff = c_cut - c_main
        out_cuts[year] = {
            "n_targets": len(names), "targets": names,
            "at_cutoff": at_cut,
            "main_design_same_targets": same,
            "C_change_from_main_same_targets": {
                "mean": float(diff.mean()),
                "ci": boot(diff, np.random.default_rng(CUT_SEED), n_draws),
                "n_targets_higher": int((diff > 0).sum())},
            "C_interval_many_draws": boot(c_cut, np.random.default_rng(CUT_SEED),
                                          CHECK_DRAWS)}

    out = {"source": ["cut_sensitivity.json", "R12_model_rows.json",
                      "panel_ad_pool_lgbm.json"],
           "interval": "target-level percentile bootstrap, one fresh generator per interval",
           "n_boot": n_draws, "seed": CUT_SEED, "check_draws": CHECK_DRAWS,
           "primary_cut": cut["primary_cut"], "controls": controls,
           "main_design_all_targets": {
               c: {"mean": pool["pooled"][c]["mean_auc"], "n_targets": len(main_pt[c])}
               for c in CELLS},
           "cuts": out_cuts}
    (REPORTS / "R42_cut_c_intervals.json").write_text(json.dumps(out, indent=2) + "\n")

    print("controls:", json.dumps(controls))
    f = lambda x: f"{x['mean']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
    for year, r in out_cuts.items():
        d = r["C_change_from_main_same_targets"]
        lo, hi = r["C_interval_many_draws"]
        print(f"\n{year}  n={r['n_targets']}")
        print(f"  C at cutoff            {f(r['at_cutoff']['unseen_future'])}"
              f"   ({CHECK_DRAWS} draws: [{lo:.3f}, {hi:.3f}])")
        for c, lab in zip(CELLS, "ABC"):
            print(f"  main design {lab}, same     {f(r['main_design_same_targets'][c])}")
        print(f"  C change, same targets {d['mean']:+.3f} [{d['ci'][0]:+.3f}, "
              f"{d['ci'][1]:+.3f}]  higher on {d['n_targets_higher']}/{r['n_targets']}")
        print(f"  at cutoff A {f(r['at_cutoff']['seen_same'])}"
              f"  B {f(r['at_cutoff']['unseen_same'])}")


if __name__ == "__main__":
    main()
