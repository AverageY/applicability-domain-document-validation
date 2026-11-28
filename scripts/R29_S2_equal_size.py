#!/usr/bin/env python
"""R29: compare condition S2 with A, S and B at the SAME training size.

E3 builds S2 by pruning training molecules that resemble the test set and then
sampling min(n_match, survivors). On many targets too few survive, so S2 trains
on fewer molecules than A, S and B, and S2 minus A then mixes the pruning with a
smaller training set. This cuts A, S and B to S2's training size.

Design, fixed before the first run:
  - affected targets: those where S2 n_train < n_match in the saved E3 results.
    For each, A, S and B are drawn from their own training pools at
    k = S2 n_train, with the pipeline's sampler and seed, refit and scored on
    their unchanged test sets. One draw each.
  - the other targets already have equal sizes. Their saved values are used and
    nothing is refit.
  - S2 itself is not refit: the saved E3 value is used.
  - control: the two affected targets with the smallest n_match are first refit
    at the full n_match and must reproduce the saved A, S and B AUCs. The run
    stops otherwise.
  - every refit test set must have the saved number of test molecules.
  - reported for all targets and for the affected ones alone, whatever the
    direction: mean AUC per condition, paired differences with a 2,000-draw
    target-level bootstrap (seed 42), and the margin over chance retained.

Writes reports/R29_S2_equal_size.json. Run it on a COPY of the repository:
build() rewrites data/interim/standardized_cache.json.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, SEED, build, seen_cell, unseen_cell  # noqa: E402
from E3_cell_S_audit import (TRAIN_CAP, auc_for_cell, butina_labels_from_fps,  # noqa: E402
                             cluster_holdout, morgan_fp)

N_BOOT = 2000
CELLS = ("A", "S", "B")


def cells_for(name: str, saved: dict) -> dict:
    """Rebuild E3's A, S and B training pools and test sets for one target."""
    pre, _ = build(name, CUT)
    fps = [morgan_fp(s) for s in pre["smiles"].tolist()]
    valid = [i for i, f in enumerate(fps) if f is not None]
    pre_v = pre.iloc[valid].reset_index(drop=True)
    fps_v = [fps[i] for i in valid]
    a = seen_cell(pre_v)
    b = unseen_cell(pre_v)
    labels = butina_labels_from_fps(fps_v, len(fps_v), 0.4)
    s_tr, s_te, _ = cluster_holdout(pre_v, labels)
    n_match = min(len(a[0]), len(b[0]), len(s_tr), TRAIN_CAP)
    if n_match != saved["n_match"]:
        raise SystemExit(f"{name}: matched size {n_match} != saved {saved['n_match']}")
    return {"A": a, "S": (s_tr, s_te), "B": b}


def score(name, cell, pools, size, saved):
    res = auc_for_cell(pools[cell][0], pools[cell][1], size)
    if res is not None and res["n_test"] != saved[cell]["n_test"]:
        raise SystemExit(f"{name} {cell}: test size {res['n_test']} != saved "
                         f"{saved[cell]['n_test']}")
    return res


def summarise(per: dict, names: list[str]) -> dict:
    def col(key, cell):
        return np.array([per[t][key][cell] for t in names])
    values = {f"{c}_full": col("full", c) for c in CELLS}
    values.update({f"{c}_equal": col("equal", c) for c in CELLS})
    values["S2"] = np.array([per[t]["S2"] for t in names])
    means = {k: float(v.mean()) for k, v in values.items()}

    def diff(x, y):
        d = values[x] - values[y]
        rng = np.random.default_rng(SEED)
        draws = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
        return {"mean": float(d.mean()),
                "ci": [float(np.percentile(draws, 2.5)),
                       float(np.percentile(draws, 97.5))]}

    pairs = (("S2", "A_full"), ("S2", "B_full"), ("S2", "S_full"),
             ("S2", "A_equal"), ("S2", "B_equal"), ("S2", "S_equal"),
             ("S_equal", "A_equal"), ("B_equal", "A_equal"),
             ("A_equal", "A_full"), ("S_equal", "S_full"), ("B_equal", "B_full"))

    def retained(x, base):
        return float((means[x] - 0.5) / (means[base] - 0.5))

    return {"n_targets": len(names), "mean_auc": means,
            "differences": {f"{x} - {y}": diff(x, y) for x, y in pairs},
            "margin_retained": {
                "S2 of A_full": retained("S2", "A_full"),
                "S2 of A_equal": retained("S2", "A_equal"),
                "B_full of A_full": retained("B_full", "A_full"),
                "B_equal of A_equal": retained("B_equal", "A_equal")}}


def main() -> None:
    t0 = time.time()
    e3 = json.loads((REPORTS / "E3_cell_S_audit.json").read_text())["per_target"]
    names = sorted(e3)
    affected = [t for t in names if e3[t]["S2"]["n_train"] < e3[t]["n_match"]]
    control = sorted(affected, key=lambda t: (e3[t]["n_match"], t))[:2]
    print(f"targets {len(names)} | affected {len(affected)} | control {control}",
          flush=True)

    cache, control_log = {}, {}
    for name in control:
        pools = cache[name] = cells_for(name, e3[name])
        for c in CELLS:
            got = score(name, c, pools, e3[name]["n_match"], e3[name])["auc"]
            want = e3[name][c]["auc"]
            control_log[f"{name} {c}"] = {"saved": want, "refit": got}
            print(f"  control {name} {c}: saved {want:.6f} refit {got:.6f}", flush=True)
            if abs(got - want) > 1e-6:
                raise SystemExit("control failed: saved values are not reproduced")

    per, dropped = {}, {}
    for i, name in enumerate(names, 1):
        s = e3[name]
        rec = {"n_match": s["n_match"], "k": s["S2"]["n_train"],
               "affected": name in affected, "S2": s["S2"]["auc"],
               "full": {c: s[c]["auc"] for c in CELLS}}
        if name not in affected:
            rec["equal"] = dict(rec["full"])
        else:
            pools = cache.pop(name, None) or cells_for(name, s)
            got = {c: score(name, c, pools, rec["k"], s) for c in CELLS}
            if any(v is None for v in got.values()):
                dropped[name] = [c for c, v in got.items() if v is None]
                print(f"  [{i}/{len(names)}] {name}: not scorable {dropped[name]}",
                      flush=True)
                continue
            rec["equal"] = {c: got[c]["auc"] for c in CELLS}
            rec["equal_detail"] = got
        per[name] = rec
        e = rec["equal"]
        print(f"  [{i}/{len(names)}] {name:9} k={rec['k']:5}/{rec['n_match']:5} "
              f"A={e['A']:.3f} S={e['S']:.3f} B={e['B']:.3f} S2={rec['S2']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    kept = sorted(per)
    out = {"source": "E3_cell_S_audit.json", "seed": SEED, "n_boot": N_BOOT,
           "n_affected": len(affected), "control": control_log,
           "not_scorable": dropped,
           "all": summarise(per, kept),
           "affected": summarise(per, [t for t in kept if per[t]["affected"]]),
           "per_target": per, "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R29_S2_equal_size.json").write_text(json.dumps(out, indent=2))
    for label in ("all", "affected"):
        m = out[label]
        print(f"\n{label} (n={m['n_targets']})")
        print("  " + " ".join(f"{k}={v:.3f}" for k, v in m["mean_auc"].items()))
        for k, v in m["differences"].items():
            print(f"  {k:22} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
        for k, v in m["margin_retained"].items():
            print(f"  margin retained, {k:20} {v:.0%}")
    print(f"\nwrote reports/R29_S2_equal_size.json ({out['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
