#!/usr/bin/env python
"""R4d: the per-compound size-matched swap (AD side).

Extends R4 with the swap's decisive quantities under the correct per-compound
definition (own publication vs all others). For each condition-A test molecule
let s_own be the best similarity to a training molecule from its OWN
publication and s_other the best to any OTHER publication. Then:

  - `standin`     has_own & |s_other - s_own| <= TOL   -- a near-tie: another
                  publication supplies an EQUALLY close neighbour.
  - `atleast`     has_own & s_other >= s_own - TOL     -- another publication
                  supplies a neighbour AT LEAST AS CLOSE (near-tie or better).
  - `owncloser`   has_own & s_own - s_other > TOL      -- the own publication
                  is strictly closer: these molecules have something to lose.
  - `othercloser` has_own & s_other - s_own > TOL      -- another publication
                  is strictly closer: nothing to lose.
  - `noown`       ~has_own                             -- no own-publication
                  training neighbour at all: nothing to lose.
  - `rest`        ~standin                             -- kept for continuity
                  with earlier versions of this artifact.

Both `standin` and `atleast` are reported because they answer different
questions and the manuscript makes both claims. "Could another paper have
supplied this neighbour?" is `atleast`. "Is another paper's neighbour equally
close, within TOL?" is `standin`. `atleast` = `standin` + `othercloser`.

The informative contrast for the substitution argument is `standin` against
`owncloser`, NOT against `rest`: `rest` absorbs `othercloser` and `noown`,
which cannot lose anything when their own publication is removed, so a
`standin`-vs-`rest` gap is close to the whole-population gap by construction.

Each group's AUC is a mean over only the targets whose cell is viable (>= 20
molecules and >= 3 of each class), so the groups do NOT share a panel. The
per-group target count is reported in `n_targets_auc` and must be quoted
alongside any AUC taken from here. `ci` carries 2,000-draw target-level
percentile intervals on each group's cost, and `paired` carries the
standin-minus-owncloser cost difference over the targets viable for both.

No model refits: scores are masked similarities; labels are the frozen
LightGBM errors. Condition A, capped matched training, 39 targets.

Output: reports/R4d_swap_percompound.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS  # noqa: E402
from btkml.ad import fingerprint_matrix  # noqa: E402
from document_split_matched import CUT, SEED, build, seen_cell  # noqa: E402

TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
TOL = 0.02


def sim_block(q, qs, ref, rs):
    inter = q.astype(np.float32) @ ref.astype(np.float32).T
    return inter / np.maximum(qs[:, None] + rs[None, :] - inter, 1e-6)


def full_sim(te_s, tr_s, chunk=200):
    qm, qs = fingerprint_matrix(te_s)
    rm, rs = fingerprint_matrix(tr_s)
    out = np.zeros((len(te_s), len(tr_s)), dtype=np.float32)
    for i in range(0, len(te_s), chunk):
        out[i:i + chunk] = sim_block(qm[i:i + chunk], qs[i:i + chunk], rm, rs)
    return out


GROUPS = ["standin", "atleast", "owncloser", "othercloser", "noown", "rest"]
BOOT = 2000
BSEED = 42


def boot_ci(vals, n=BOOT, seed=BSEED):
    """Target-level percentile interval on the mean of `vals`."""
    if len(vals) < 3:
        return None
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, dtype=float)
    draws = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    agg = {"standin_rate": [], "auc_full_on_standin": [], "auc_ownrem_on_standin": [],
           "auc_full_on_rest": [], "auc_ownrem_on_rest": []}
    shares = {g: [] for g in GROUPS}
    aucs = {g: {"full": [], "ownrem": []} for g in GROUPS}
    costs = {g: {} for g in GROUPS}          # target -> cost, for pairing
    per = {}
    for t in TARGETS:
        try:
            pre, _ = build(t, CUT)
            tr, te = seen_cell(pre)
            tr = tr.sample(n=min(pm[t]["n_train"], len(tr)), random_state=SEED).reset_index(drop=True)
            te = te.reset_index(drop=True)
            pred = pd.read_csv(PROCESSED / f"panel_lgbm_{t}_seen_same.csv")
            if len(pred) != len(te):
                continue
            y = (np.abs(pred["pred"] - pred["pchembl"]) > 1.0).astype(int)
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            S = full_sim(te["smiles"].tolist(), tr["smiles"].tolist())
            own = te["doc_id"].to_numpy()[:, None] == tr["doc_id"].to_numpy()[None, :]
            s_own = np.where(own, S, -1.0).max(axis=1)
            s_other = np.where(own, -1.0, S).max(axis=1)
            s_any = S.max(axis=1)
            has_own = s_own > 0
            # Two predicates, both reported -- see the module docstring. The
            # near-tie rule (`standin`) matches the manuscript's "within 0.02";
            # the one-sided rule (`atleast`) answers whether another paper
            # could have supplied the neighbour at all, which is the question
            # the substitution argument actually asks.
            standin = has_own & (np.abs(s_other - s_own) <= TOL)
            othercloser = has_own & ((s_other - s_own) > TOL)
            owncloser = has_own & ((s_own - s_other) > TOL)
            noown = ~has_own
            masks = {"standin": standin, "atleast": standin | othercloser,
                     "owncloser": owncloser, "othercloser": othercloser,
                     "noown": noown, "rest": ~standin}
            # partition sanity: the four disjoint groups must cover everything
            assert (standin | othercloser | owncloser | noown).all()
            assert not (standin & othercloser).any()
            assert not (standin & owncloser).any()

            agg["standin_rate"].append(standin.mean())
            for g, m in masks.items():
                shares[g].append(float(m.mean()))
                if m.sum() >= 20 and y[m].sum() >= 3 and (1 - y[m]).sum() >= 3:
                    af = roc_auc_score(y[m], 1 - s_any[m])
                    ar = roc_auc_score(y[m], 1 - s_other[m])
                    aucs[g]["full"].append(af)
                    aucs[g]["ownrem"].append(ar)
                    costs[g][t] = af - ar
                    if g in ("standin", "rest"):
                        agg[f"auc_full_on_{g}"].append(af)
                        agg[f"auc_ownrem_on_{g}"].append(ar)
            per[t] = {"standin": float(standin.mean()),
                      "atleast": float(masks["atleast"].mean()),
                      "owncloser": float(owncloser.mean()),
                      "othercloser": float(othercloser.mean()),
                      "noown": float(noown.mean()), "n": int(len(te))}
        except Exception as e:
            print(f"  skip {t}: {e}", flush=True)
    pooled = {k: float(np.mean(v)) if v else None for k, v in agg.items()}
    # gap recovery on the stand-in subset, relative to the rest
    if pooled["auc_ownrem_on_rest"] and pooled["auc_full_on_standin"] and pooled["auc_ownrem_on_standin"]:
        base = pooled["auc_ownrem_on_rest"]                      # no stand-in: own-removed behaviour
        top = pooled["auc_full_on_standin"]                      # stand-in present: full-AD behaviour
        got = pooled["auc_ownrem_on_standin"]                    # own-removed but stand-in exists
        recovery = (got - base) / (top - base) if top > base else None
    else:
        recovery = None
    # per-group shares (equal-target means), AUCs, costs, intervals
    groups = {}
    for g in GROUPS:
        f, r = aucs[g]["full"], aucs[g]["ownrem"]
        groups[g] = {
            "share": float(np.mean(shares[g])) if shares[g] else None,
            "n_targets_share": len(shares[g]),
            "auc_full": float(np.mean(f)) if f else None,
            "auc_ownrem": float(np.mean(r)) if r else None,
            "cost": float(np.mean(f) - np.mean(r)) if f and r else None,
            "n_targets_auc": len(f),
            "cost_ci": boot_ci(list(costs[g].values())),
        }
    # the honest contrast: stand-in vs own-closer, paired on targets viable for both
    both = sorted(set(costs["standin"]) & set(costs["owncloser"]))
    diffs = [costs["owncloser"][t] - costs["standin"][t] for t in both]
    paired = {"n_targets": len(both),
              "cost_standin": float(np.mean([costs["standin"][t] for t in both])) if both else None,
              "cost_owncloser": float(np.mean([costs["owncloser"][t] for t in both])) if both else None,
              "diff_owncloser_minus_standin": float(np.mean(diffs)) if diffs else None,
              "diff_ci": boot_ci(diffs)}

    out = {"n_targets": len(per), "pooled": pooled, "gap_recovery_standin": recovery,
           "tol": TOL, "definition": "per-compound own publication; ±0.02 stand-in",
           "groups": groups, "paired_standin_vs_owncloser": paired,
           "auc_viability": "per target: >=20 molecules in the group and >=3 of each class",
           "note": ("Group AUCs are means over DIFFERENT target subsets -- quote "
                    "groups.<g>.n_targets_auc with any AUC taken from here. "
                    "'rest' absorbs othercloser+noown, which cannot lose a "
                    "neighbour, so standin-vs-rest overstates the contrast; "
                    "use paired_standin_vs_owncloser."),
           "per_target": per,
           "elapsed_s": round(time.time() - t0, 1)}
    (REPORTS / "R4d_swap_percompound.json").write_text(json.dumps(out, indent=2))
    print(f"shares (equal-target means over {len(per)} targets):")
    for g in GROUPS:
        gg = groups[g]
        ci = gg["cost_ci"]
        cis = f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""
        cost = f"{gg['cost']:.4f}" if gg["cost"] is not None else "n/a"
        print(f"  {g:<12} share {gg['share']:.4f} | AUC full "
              f"{gg['auc_full'] if gg['auc_full'] is None else round(gg['auc_full'], 4)} "
              f"-> ownrem {gg['auc_ownrem'] if gg['auc_ownrem'] is None else round(gg['auc_ownrem'], 4)} "
              f"| cost {cost}{cis} | n_auc {gg['n_targets_auc']}")
    print(f"paired standin vs owncloser on {paired['n_targets']} targets: "
          f"{paired['cost_standin']:.4f} vs {paired['cost_owncloser']:.4f}, "
          f"diff {paired['diff_owncloser_minus_standin']:+.4f} {paired['diff_ci']}")
    print(f"gap recovery on stand-in subset: {recovery:.3f}" if recovery else "gap recovery: n/a")
    print(f"wrote reports/R4d_swap_percompound.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
