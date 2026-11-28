#!/usr/bin/env python
"""R45: the two matched A to B drops of E1, repeated many times. Fits no model.

E1 matches the test sets by keeping a random part of the molecules. One such
draw can give a drop whose interval excludes zero, and another can give one
whose interval includes it. This script repeats both matches with E1's own
functions, one seed per repeat, with the targets in alphabetical order.

For each target it averages the A minus B AUC over the repeats in which the
target can be scored in both conditions. Which targets can be scored changes
between repeats, so three sets of targets are reported: those scored in every
repeat, in at least half and at least once. Each gets the equal-weight mean with
a target-level percentile bootstrap. That interval resamples targets only.
Averaging over repeats removes most of the luck of a single draw.

The single repeats are summarised too: how their drops spread, and how often the
interval of one repeat lies above zero.

Stability, saved with the results: the same numbers for further blocks of seeds,
and each averaged interval with many more bootstrap draws.

Controls, which must pass before anything is written:
  - E1.main() reproduces every value of the saved E1 report, except the run time;
  - E1 gives its targets in alphabetical order;
  - the unmatched drop on all targets equals the saved value;
  - in every repeat, each target keeps the same number of molecules in A, B and
    C, and for the match with errors also the same number with a large error.

Reads data/processed and reports/ only.
Writes reports/R45_matching_draws.json.
"""
from __future__ import annotations
import contextlib, io, json, sys, tempfile
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
import E1_matched_composition as E1  # noqa: E402

A, B, C = E1.CELLS
LIMIT = 1.0
MIN_CLASS = 5              # the rule inside E1.cluster_boot_delta
N_REPEATS = 1000
EXTRA_BLOCKS = 2           # further blocks of N_REPEATS seeds, for stability
N_BOOT = 2000              # target-level draws, the usual count in the paper
BOOT_SEED = 42
SINGLE_BOOT_SEED = 10_000  # plus the repeat's seed
CHECK_DRAWS = 100_000      # only to see whether an interval end depends on draw noise
MATCHES = {"similarity": "subsample_equalize_sim",
           "similarity_and_error": "subsample_equalize_sim_err"}


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def scored(df) -> bool:
    y = (df["err"] > LIMIT).to_numpy()
    return bool(y.sum() >= MIN_CLASS and (~y).sum() >= MIN_CLASS)


def auc(df) -> float:
    return float(roc_auc_score((df["err"] > LIMIT).to_numpy(), df["score"].to_numpy()))


def interval(values: np.ndarray, seed: int, draws: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def repeat_block(data, raw, name: str, first_seed: int, single_intervals: bool):
    """All repeats of one match for the seeds first_seed ... first_seed + N_REPEATS - 1."""
    function = getattr(E1, MATCHES[name])
    per = {t: [] for t in data}
    rows = []
    for seed in range(first_seed, first_seed + N_REPEATS):
        E1.RNG = np.random.default_rng(seed)
        sub = function(data)
        for t, cells in sub.items():
            require(len(cells[A]) == len(cells[B]) == len(cells[C]),
                    f"{name} seed {seed}: unequal molecule counts for {t}")
            if name == "similarity_and_error":
                counts = {int((cells[c]["err"] > LIMIT).sum()) for c in E1.CELLS}
                require(len(counts) == 1, f"{name} seed {seed}: unequal error counts for {t}")
        drops = {t: auc(sub[t][A]) - auc(sub[t][B]) for t in data
                 if scored(sub[t][A]) and scored(sub[t][B])}
        for t, v in drops.items():
            per[t].append(v)
        values = np.array(list(drops.values()))
        same = float(np.mean([raw[t] for t in drops]))
        row = {"drop": float(values.mean()), "n": len(drops),
               "share": float(values.mean()) / same}
        if single_intervals:
            row["lower"] = interval(values, SINGLE_BOOT_SEED + seed, N_BOOT)[0]
        rows.append(row)
    return per, rows


def target_sets(per, raw) -> dict:
    rules = {"every": lambda n: n == N_REPEATS,
             "half": lambda n: n >= N_REPEATS / 2,
             "ever": lambda n: n > 0}
    out = {}
    for key, rule in rules.items():
        names = sorted(t for t in per if rule(len(per[t])))
        values = np.array([np.mean(per[t]) for t in names])
        same = float(np.mean([raw[t] for t in names]))
        out[key] = {"n_targets": len(names), "targets": names,
                    "targets_left_out": sorted(set(raw) - set(names)),
                    "drop": float(values.mean()),
                    "ci": interval(values, BOOT_SEED, N_BOOT),
                    "ci_many_draws": interval(values, BOOT_SEED, CHECK_DRAWS),
                    "raw_drop_same_targets": same,
                    "share_like_for_like": float(values.mean()) / same}
    return out


def single_summary(rows) -> dict:
    col = lambda k: np.array([r[k] for r in rows])
    out = {"median_drop": float(np.median(col("drop"))),
           "drop_p2_5": float(np.percentile(col("drop"), 2.5)),
           "drop_p97_5": float(np.percentile(col("drop"), 97.5)),
           "min_drop": float(col("drop").min()),
           "share_of_repeats_drop_above_zero": float(np.mean(col("drop") > 0)),
           "median_share_like_for_like": float(np.median(col("share"))),
           "n_scored_min": int(col("n").min()), "n_scored_max": int(col("n").max())}
    if "lower" in rows[0]:
        out["share_of_repeats_interval_above_zero"] = float(np.mean(col("lower") > 0))
    return out


def main() -> None:
    saved = json.loads((REPORTS / "E1_matched_composition.json").read_text())
    reports = E1.REPORTS
    with tempfile.TemporaryDirectory() as folder:
        E1.REPORTS = Path(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            E1.main()
        rerun = json.loads((Path(folder) / "E1_matched_composition.json").read_text())
    E1.REPORTS = reports
    differing = [k for k in saved if k != "elapsed_s" and saved[k] != rerun[k]]
    require(not differing and set(saved) == set(rerun), f"the E1 rerun differs in {differing}")

    data = E1.load_all()
    require(list(data) == sorted(data), "E1 does not give its targets in alphabetical order")
    names = [t for t in data if scored(data[t][A]) and scored(data[t][B])]
    raw = {t: auc(data[t][A]) - auc(data[t][B]) for t in names}
    raw_all = float(np.mean([raw[t] for t in names]))
    require(abs(raw_all + saved["raw"]["dAB_equal"]) < 1e-12, "unmatched drop on all targets")
    require(set(names) == set(data), "a target cannot be scored without matching")

    out = {"source": "E1_matched_composition.py: its two subsampling functions, one seed per repeat",
           "n_repeats": N_REPEATS, "seeds": [0, N_REPEATS - 1], "min_per_kind": MIN_CLASS,
           "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "check_draws": CHECK_DRAWS,
           "all_targets": {"n_targets": len(names), "raw_drop": raw_all},
           "controls": {"saved_E1_values_reproduced": len(saved) - 1},
           # E1's single seed-42 draw at the time of this run. A reader of this
           # report can tell from it whether E1's matching has changed since.
           "e1_single_draw": {k: saved[k] for k in ("b_sim_equalized", "c_sim_err_equalized")}}
    for name in MATCHES:
        per, rows = repeat_block(data, raw, name, 0, single_intervals=True)
        entry = {"sets": target_sets(per, raw), "single_repeats": single_summary(rows),
                 "other_seed_blocks": []}
        for k in range(1, EXTRA_BLOCKS + 1):
            first = k * N_REPEATS
            per_k, rows_k = repeat_block(data, raw, name, first, single_intervals=True)
            sets = target_sets(per_k, raw)
            for s in sets.values():
                del s["targets"], s["targets_left_out"]
            entry["other_seed_blocks"].append(
                {"seeds": [first, first + N_REPEATS - 1], "sets": sets,
                 "single_repeats": single_summary(rows_k)})
        out[name] = entry
        print(f"done: {name}", flush=True)

    (REPORTS / "R45_matching_draws.json").write_text(json.dumps(out, indent=2) + "\n")
    print("controls passed")
    for name in MATCHES:
        r = out[name]
        print(f"\n== {name}")
        blocks = [{"seeds": out["seeds"], "sets": r["sets"], "single_repeats": r["single_repeats"]}]
        for blk in blocks + r["other_seed_blocks"]:
            s1 = blk["single_repeats"]
            print(f"  seeds {blk['seeds'][0]}-{blk['seeds'][1]}: single repeats median {s1['median_drop']:+.4f} "
                  f"[{s1['drop_p2_5']:+.4f}, {s1['drop_p97_5']:+.4f}], scored {s1['n_scored_min']}-{s1['n_scored_max']}, "
                  f"interval above zero in {s1['share_of_repeats_interval_above_zero']:.1%}")
            for key, v in blk["sets"].items():
                print(f"    {key:5} n={v['n_targets']}  drop {v['drop']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                      f"  ({CHECK_DRAWS}: [{v['ci_many_draws'][0]:+.4f}, {v['ci_many_draws'][1]:+.4f}])"
                      f"  raw {v['raw_drop_same_targets']:.4f}  share {v['share_like_for_like']:.1%}")


if __name__ == "__main__":
    main()
