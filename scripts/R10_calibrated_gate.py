"""R10: Can the AD gate be calibrated honestly? (publication-split calibration)

Table 9 selects a similarity cutoff and evaluates it on the SAME compounds, a
limitation the manuscript flags in section 4.3 ("the cutoffs were selected and
evaluated on the same held-out publications, so the separation figures are
optimistic"). This script measures that optimism.

Design. Within each condition, the test compounds are split BY PUBLICATION into
a calibration half and an evaluation half (publication-disjoint, so no paper
contributes to both). A practitioner's criterion is applied on the calibration
half only -- "use the most permissive cutoff whose inside-the-domain error rate
is at most 15%" -- and the chosen cutoff is then scored on the evaluation half.
Repeated over N_SPLIT publication splits with a fixed seed per condition.

Reported per condition:
  n_feasible        splits in which ANY grid cutoff met the 15% promise on the
                    calibration half (a cutoff that cannot be found is itself
                    the finding)
  cutoff            median and range of the chosen cutoffs
  coverage          fraction of molecules admitted, calibration vs evaluation
  err_in / err_out  error rate inside / outside the domain
  optimism          evaluation inside-error minus calibration inside-error:
                    how much worse the gate performs than it promised

Tier 1: reads only data/processed/panel_ad_lgbm_*.csv. No refits, no network.

Output: reports/R10_calibrated_gate.json / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS

CELLS = {"seen_same": "A", "unseen_same": "B", "unseen_future": "C"}
LABELS = {"A": "publications seen (conventional)",
          "B": "publications withheld",
          "C": "future publications"}
GRID = np.round(np.arange(0.20, 0.901, 0.025), 3)
TARGET_ERR = 0.15     # the promise: inside-domain error rate at most 15%
MIN_INSIDE = 20       # a cutoff must admit at least this many molecules to count
MIN_DOCS = 4          # a target needs this many publications to be splittable
N_SPLIT = 20
SEED = 42
# The headline run uses SEED; because feasibility is a count over only N_SPLIT
# splits, the run is repeated over these seeds and the ranges are reported, so
# no claim rests on one draw.
ROBUSTNESS_SEEDS = [42, 43, 7, 2024, 12345]


def load(cell: str) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(PROCESSED.glob(f"panel_ad_lgbm_*_{cell}.csv")):
        t = p.name[len("panel_ad_lgbm_"):-len(f"_{cell}.csv")]
        out[t] = pd.read_csv(p)
    return out


def pick_cutoff(df: pd.DataFrame) -> float | None:
    """Most permissive grid cutoff whose inside-domain error rate <= TARGET_ERR.

    Returns None when no cutoff on the grid meets the promise -- the gate is
    infeasible for this calibration sample.
    """
    y = (df["err"] > 1.0).to_numpy()
    s = df["sim"].to_numpy()
    for c in GRID:
        ins = s >= c
        if ins.sum() < MIN_INSIDE:
            continue
        if y[ins].mean() <= TARGET_ERR:
            return float(c)
    return None


def score(df: pd.DataFrame, c: float) -> dict:
    y = (df["err"] > 1.0).to_numpy()
    s = df["sim"].to_numpy()
    ins = s >= c
    return {"coverage": float(ins.mean()),
            "err_in": float(y[ins].mean()) if ins.sum() else None,
            "err_out": float(y[~ins].mean()) if (~ins).sum() else None,
            "n_in": int(ins.sum()), "n_out": int((~ins).sum())}


def split_by_publication(data: dict[str, pd.DataFrame], rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Publication-disjoint calibration/evaluation halves, pooled over targets."""
    cal_parts, ev_parts = [], []
    for df in data.values():
        docs = df["doc_id"].dropna().unique()
        if len(docs) < MIN_DOCS:
            continue
        perm = rng.permutation(docs)
        half = len(perm) // 2
        cal_parts.append(df[df["doc_id"].isin(set(perm[:half]))])
        ev_parts.append(df[df["doc_id"].isin(set(perm[half:]))])
    return (pd.concat(cal_parts, ignore_index=True),
            pd.concat(ev_parts, ignore_index=True))


def run_cell(cell: str, seed: int = SEED) -> dict:
    data = load(cell)
    # One RNG per condition, so the conditions are independent of each other and
    # of the order they are run in.
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(N_SPLIT):
        cal, ev = split_by_publication(data, rng)
        c = pick_cutoff(cal)
        reps.append({"cutoff": c} if c is None
                    else {"cutoff": c, "cal": score(cal, c), "ev": score(ev, c)})
    ok = [r for r in reps if r["cutoff"] is not None]
    res = {"condition_label": LABELS[CELLS[cell]],
           "n_targets": len(data), "n_reps": len(reps), "n_feasible": len(ok),
           "target_inside_error": TARGET_ERR}
    if not ok:
        return res
    cuts = [r["cutoff"] for r in ok]
    res["cutoff_median"] = float(np.median(cuts))
    res["cutoff_range"] = [float(min(cuts)), float(max(cuts))]
    for half, key in (("calibration_half", "cal"), ("evaluation_half", "ev")):
        res[half] = {k: float(np.mean([r[key][k] for r in ok]))
                     for k in ("coverage", "err_in", "err_out")}
    cal_in = np.array([r["cal"]["err_in"] for r in ok])
    ev_in = np.array([r["ev"]["err_in"] for r in ok])
    opt = ev_in - cal_in
    res["optimism_err_in"] = float(opt.mean())
    res["optimism_ci"] = [float(np.percentile(opt, 2.5)), float(np.percentile(opt, 97.5))]
    gap = np.array([r["ev"]["err_out"] - r["ev"]["err_in"] for r in ok])
    res["held_out_gap_mean"] = float(gap.mean())
    res["held_out_gap_ci"] = [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))]
    return res


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# R10: Can the AD gate be calibrated honestly?", "",
         f"Cutoff chosen on a publication-disjoint calibration half under the "
         f"criterion \"most permissive cutoff with inside-domain error ≤ "
         f"{100*TARGET_ERR:.0f}%\", then scored on the evaluation half. "
         f"{N_SPLIT} publication splits per condition, seed {SEED}; LightGBM, "
         f"all {r['A']['n_targets']} panel targets, labels err > 1 log.", "",
         "| condition | cutoff found in | cutoff (median) | eval coverage | "
         "promised error | delivered error | optimism |",
         "|---|---|---|---|---|---|---|"]
    for nm in ("A", "B", "C"):
        d = r[nm]
        if not d.get("n_feasible"):
            L.append(f"| {nm}: {d['condition_label']} | 0/{d['n_reps']} | — | "
                     "— | — | — | — |")
            continue
        L.append(f"| {nm}: {d['condition_label']} | {d['n_feasible']}/{d['n_reps']} | "
                 f"{d['cutoff_median']:.3f} | {d['evaluation_half']['coverage']:.3f} | "
                 f"{d['calibration_half']['err_in']:.3f} | "
                 f"{d['evaluation_half']['err_in']:.3f} | "
                 f"{d['optimism_err_in']:+.3f} |")
    L += ["", "Optimism = evaluation inside-domain error − calibration "
          "inside-domain error; positive means the gate delivers worse accuracy "
          "than the cutoff promised. 95% intervals are percentiles over the "
          "feasible splits.", ""]
    for nm in ("A", "B", "C"):
        d = r[nm]
        if not d.get("n_feasible"):
            L.append(f"- **{nm}**, {d['condition_label']}: no cutoff on the grid "
                     f"[{GRID[0]:.2f}, {GRID[-1]:.2f}] met the "
                     f"{100*TARGET_ERR:.0f}% promise in any of {d['n_reps']} splits.")
            continue
        L.append(f"- **{nm}**, {d['condition_label']}: feasible in "
                 f"{d['n_feasible']}/{d['n_reps']} splits, cutoff "
                 f"{d['cutoff_median']:.3f} (range {d['cutoff_range'][0]:.3f}"
                 f"–{d['cutoff_range'][1]:.3f}); optimism "
                 f"{d['optimism_err_in']:+.3f} "
                 f"[{d['optimism_ci'][0]:+.3f}, {d['optimism_ci'][1]:+.3f}]; "
                 f"honest inside/outside gap on the evaluation half "
                 f"{d['held_out_gap_mean']:+.3f} "
                 f"[{d['held_out_gap_ci'][0]:+.3f}, {d['held_out_gap_ci'][1]:+.3f}].")
    rb = out.get("robustness_ranges")
    if rb:
        L += ["", f"Robustness over {len(out['robustness_seeds'])} seeds "
              f"({', '.join(str(s) for s in out['robustness_seeds'])}), each a full "
              f"{N_SPLIT}-split run:", ""]
        for nm in ("A", "B", "C"):
            d, b = r[nm], rb[nm]
            fr = b["n_feasible_range"]
            opt = ("—" if b["optimism_range"] is None
                   else f"{b['optimism_range'][0]:+.3f} to {b['optimism_range'][1]:+.3f}")
            cov = ("—" if b["eval_coverage_range"] is None
                   else f"{b['eval_coverage_range'][0]:.3f}–{b['eval_coverage_range'][1]:.3f}")
            fs = f"{fr[0]}" if fr[0] == fr[1] else f"{fr[0]}–{fr[1]}"
            L.append(f"- **{nm}**: feasible in {fs} of {d['n_reps']} "
                     f"splits; optimism {opt}; evaluation coverage {cov}.")
    feas = {nm: r[nm].get("n_feasible", 0) for nm in ("A", "B", "C")}
    opt = {nm: r[nm].get("optimism_err_in") for nm in ("A", "B", "C")}
    L += ["", f"**Verdict: {out['verdict']}**", "",
          "Pre-set reading: the gate calibrates honestly in a condition if a "
          f"cutoff is found in every split and |optimism| < 0.02; it fails if a "
          "cutoff is missing in a quarter or more of the splits OR optimism "
          "exceeds 0.05. Observed: "
          + "; ".join(f"{nm} {feas[nm]}/{N_SPLIT} feasible, optimism "
                      + ("n/a" if opt[nm] is None else f"{opt[nm]:+.3f}")
                      for nm in ("A", "B", "C")) + "."]
    return "\n".join(L) + "\n"


def verdict_of(res: dict) -> str:
    def cls(d):
        n, o = d.get("n_feasible", 0), d.get("optimism_err_in")
        if n == 0:
            return "infeasible"
        if n < 0.75 * d["n_reps"] or (o is not None and o > 0.05):
            return "fails"
        if n == d["n_reps"] and o is not None and abs(o) < 0.02:
            return "honest"
        return "marginal"
    c = {nm: cls(res[nm]) for nm in ("A", "B", "C")}
    if c["A"] == "honest" and c["B"] in ("fails", "infeasible") and c["C"] in ("fails", "infeasible"):
        return ("CALIBRATION-IS-CONDITION-DEPENDENT — under conventional "
                "validation the gate calibrates honestly, but under publication "
                "holdout and on future data a cutoff meeting the same promise is "
                "often unavailable and, where available, optimistic. Table 9's "
                "separation figures are optimistic for exactly the conditions "
                "that matter.")
    return ("MIXED — " + ", ".join(f"{nm}: {v}" for nm, v in c.items())
            + "; read the per-condition rows rather than a headline.")


def check_frozen() -> int:
    out = json.loads((REPORTS / "R10_calibrated_gate.json").read_text())
    got = render_md(out)
    want = (REPORTS / "R10_calibrated_gate.md").read_text()
    if got == want:
        print("R10_calibrated_gate.md: PASS (re-render is byte-identical)")
        return 0
    import difflib
    sys.stdout.writelines(difflib.unified_diff(
        want.splitlines(True), got.splitlines(True), "frozen", "re-rendered"))
    return 1


def main() -> None:
    t0 = time.time()
    res = {}
    for cell, nm in CELLS.items():
        res[nm] = run_cell(cell)
        d = res[nm]
        if d.get("n_feasible"):
            print(f"condition {nm}: feasible {d['n_feasible']}/{d['n_reps']}  "
                  f"cutoff {d['cutoff_median']:.3f}  "
                  f"eval coverage {d['evaluation_half']['coverage']:.3f}  "
                  f"promised {d['calibration_half']['err_in']:.3f}  "
                  f"delivered {d['evaluation_half']['err_in']:.3f}  "
                  f"optimism {d['optimism_err_in']:+.3f}", flush=True)
        else:
            print(f"condition {nm}: no feasible cutoff in {d['n_reps']} splits", flush=True)
    # Robustness: repeat the whole design over several seeds and record ranges.
    sweep = {}
    for s in ROBUSTNESS_SEEDS:
        per = {}
        for cell, nm in CELLS.items():
            d = res[nm] if s == SEED else run_cell(cell, s)
            per[nm] = {"n_feasible": d["n_feasible"],
                       "optimism_err_in": d.get("optimism_err_in"),
                       "eval_coverage": (d["evaluation_half"]["coverage"]
                                         if d.get("n_feasible") else None)}
        sweep[str(s)] = per
    robust = {}
    for nm in ("A", "B", "C"):
        vals = [sweep[str(s)][nm] for s in ROBUSTNESS_SEEDS]
        feas = [v["n_feasible"] for v in vals]
        opts = [v["optimism_err_in"] for v in vals if v["optimism_err_in"] is not None]
        covs = [v["eval_coverage"] for v in vals if v["eval_coverage"] is not None]
        robust[nm] = {"n_feasible_range": [min(feas), max(feas)],
                      "optimism_range": [min(opts), max(opts)] if opts else None,
                      "eval_coverage_range": [min(covs), max(covs)] if covs else None}
        print(f"  robustness {nm}: feasible {robust[nm]['n_feasible_range']}, "
              f"optimism {robust[nm]['optimism_range']}")

    out = {"definition": ("cutoff chosen on a publication-disjoint calibration half of "
                          "the same condition and scored on the evaluation half; "
                          f"criterion = most permissive cutoff with inside-domain error "
                          f"<= {TARGET_ERR:.0%}; {N_SPLIT} publication splits, seed {SEED}"),
           "grid": GRID.tolist(), "target_inside_error": TARGET_ERR,
           "n_splits": N_SPLIT, "seed": SEED,
           "results": res,
           "robustness_seeds": ROBUSTNESS_SEEDS,
           "robustness_per_seed": sweep, "robustness_ranges": robust,
           "verdict": verdict_of(res),
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R10_calibrated_gate.json").write_text(json.dumps(out, indent=2))
    (REPORTS / "R10_calibrated_gate.md").write_text(render_md(out))
    print("\nverdict:", out["verdict"])
    print(f"wrote reports/R10_calibrated_gate.json / .md ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_frozen())
    main()
