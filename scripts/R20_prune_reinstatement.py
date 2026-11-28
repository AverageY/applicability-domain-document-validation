#!/usr/bin/env python
"""R20: estimate the scaffold-pruning bias by reinstating the pruned test molecules.

Conditions B and C drop any held-out molecule whose Bemis-Murcko scaffold also
appears in training. §4.4 states the direction of the resulting bias (it inflates
the measured A->B drop, because the pruned molecules are the cross-publication
ones most likely to have a close neighbour) but not the magnitude, and said
bounding it "means refitting every cell".

That is what this does. The key fact is that the prune is applied to the TEST
side only -- `unseen_cell` and `future_cell` compute `train` BEFORE pruning and
the prune never touches it -- so reinstating the pruned molecules leaves the
training set, the matched training size, the seed and the model identical. One
fit per cell therefore scores BOTH populations:

  pruned   the published test set (scaffold-disjoint from training)
  full     the same set with the pruned molecules reinstated

Because both come from one model, the contrast carries no refit noise, and the
`pruned` arm is a direct reproduction check against the published AUC
(0.6639 / 0.5683 / 0.4945 equal-weight). A mismatch there invalidates the run.

Exact InChIKey collisions with training are still removed from the reinstated
set: those are real label leakage, not the scaffold question under test.

This is a SENSITIVITY analysis, not a replacement condition. The reinstated set
is no longer scaffold-disjoint, which the rest of the paper maintains
throughout, so it gives an estimate of the pruning bias, not a bound on it, and
cannot stand in for condition B.

Writes reports/R20_prune_reinstatement.json. Touches nothing else.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS                                   # noqa: E402
from btkml.ad import fingerprint_matrix, max_tanimoto               # noqa: E402
from document_split_matched import (CUT, SEED, FRAC, build,         # noqa: E402
                                    seen_cell, fit_predict)

TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
ERR = 1.0
N_BOOT = 2000
GE = 0.7


def unseen_cell_both(pre: pd.DataFrame):
    """Condition B, returning the test set before and after the scaffold prune.

    Copied from document_split_matched.unseen_cell so the shuffle, the 20%
    accumulation and the seed are bit-identical; the only change is that the
    unpruned test set is also returned.
    """
    docs = pre["doc_id"].unique().tolist()
    rng = np.random.default_rng(SEED)
    rng.shuffle(docs)
    target = FRAC * len(pre)
    test_docs, n = [], 0
    for d in docs:
        test_docs.append(d)
        n += int((pre["doc_id"] == d).sum())
        if n >= target:
            break
    train = pre[~pre["doc_id"].isin(test_docs)].copy()
    test_full = pre[pre["doc_id"].isin(test_docs)].copy()
    shared = set(train["scaffold"].dropna()) & set(test_full["scaffold"].dropna())
    test_pruned = test_full[~test_full["scaffold"].isin(shared)].copy()
    return train, test_pruned, test_full


def future_cell_both(pre: pd.DataFrame, fut: pd.DataFrame):
    shared = set(pre["scaffold"].dropna()) & set(fut["scaffold"].dropna())
    return pre.copy(), fut[~fut["scaffold"].isin(shared)].copy(), fut.copy()


def drop_inchikey_overlap(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Exact-structure collisions are label leakage, not the scaffold question."""
    if "inchikey" not in train.columns or "inchikey" not in test.columns:
        return test
    return test[~test["inchikey"].isin(set(train["inchikey"].dropna()))].copy()


def score(train: pd.DataFrame, scored: pd.DataFrame):
    """AD AUC and >=0.7 neighbour share for one test population."""
    if len(scored) < 20:
        return None
    y = (np.abs(scored["pred"] - scored["pchembl"]) > ERR).astype(int).to_numpy()
    if y.sum() < 3 or (1 - y).sum() < 3:
        return None
    qm, qs = fingerprint_matrix(scored["smiles"].tolist())
    rm, rs = fingerprint_matrix(train["smiles"].tolist())
    sim = max_tanimoto(qm, qs, rm, rs)
    return {"n": int(len(scored)), "auc": float(roc_auc_score(y, 1.0 - sim)),
            "err_rate": float(y.mean()), "share_ge07": float((sim >= GE).mean()),
            "median_sim": float(np.median(sim))}


def boot(per, key, n=N_BOOT, seed=SEED):
    vals = [v[key] for v in per.values() if v.get(key) is not None]
    if len(vals) < 3:
        return None, None
    a = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    draws = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return float(a.mean()), [float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]


def main() -> int:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    per = {}
    for t in TARGETS:
        try:
            pre, fut = build(t, CUT)
            n_train = pm[t]["n_train"]
            rec = {}
            # condition A, unchanged -- the reproduction anchor
            tr_a, te_a = seen_cell(pre)
            tr_a = tr_a.sample(n=min(n_train, len(tr_a)), random_state=SEED).reset_index(drop=True)
            pred_a = fit_predict(tr_a, te_a.reset_index(drop=True))
            rec["A"] = score(tr_a, pred_a)

            for cell, (tr, te_p, te_f) in {
                    "B": unseen_cell_both(pre),
                    "C": future_cell_both(pre, fut)}.items():
                # Survival is decided by the ORIGINAL prune, which compared the
                # test scaffolds against the FULL pre-subsample training set.
                # Recomputing it after subsampling would prune less and silently
                # change the published arm, so carry the index set instead.
                surviving_idx = set(te_p.index)
                tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED).reset_index(drop=True)
                te_f = drop_inchikey_overlap(tr, te_f)
                surv = te_f.index.isin(surviving_idx)
                te_f = te_f.reset_index(drop=True)
                # one fit, both populations scored from it
                pred_f = fit_predict(tr, te_f)
                rec[f"{cell}_pruned"] = score(tr, pred_f[surv])
                rec[f"{cell}_full"] = score(tr, pred_f)
                rec[f"{cell}_reinstated_only"] = score(tr, pred_f[~surv])
            per[t] = rec
            a = rec.get("A", {}) or {}
            bp = rec.get("B_pruned", {}) or {}
            bf = rec.get("B_full", {}) or {}
            print(f"  {t:10} A {a.get('auc', float('nan')):.4f} | "
                  f"B pruned {bp.get('auc', float('nan')):.4f} -> full "
                  f"{bf.get('auc', float('nan')):.4f}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per), "err_threshold_log": ERR,
           "definition": ("test-side scaffold prune reinstated; training set, "
                          "matched size, seed and model identical, one fit per "
                          "cell scoring both populations"),
           "caveat": ("SENSITIVITY ANALYSIS. The reinstated set is not "
                      "scaffold-disjoint from training. It gives an estimate of the "
                      "pruning bias, not a bound on it, and does not replace "
                      "condition B or C."),
           "equal_target": {}, "per_target": per}
    for k in ["A", "B_pruned", "B_full", "B_reinstated_only",
              "C_pruned", "C_full", "C_reinstated_only"]:
        sub = {t: v[k] for t, v in per.items() if v.get(k)}
        m, ci = boot(sub, "auc")
        sh, _ = boot(sub, "share_ge07")
        out["equal_target"][k] = {"auc": m, "auc_ci": ci, "share_ge07": sh,
                                  "n_targets": len(sub)}
    e = out["equal_target"]
    for cell in ("B", "C"):
        paired = [(per[t][f"{cell}_pruned"]["auc"], per[t][f"{cell}_full"]["auc"])
                  for t in per if per[t].get(f"{cell}_pruned") and per[t].get(f"{cell}_full")]
        if paired:
            d = np.array([f - p for p, f in paired])
            rng = np.random.default_rng(SEED)
            dr = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
            out[f"reinstatement_lift_{cell}"] = {
                "n_targets": len(d), "mean": float(d.mean()),
                "ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]}
        if e["A"]["auc"] and e[f"{cell}_pruned"]["auc"] and e[f"{cell}_full"]["auc"]:
            out[f"drop_A_{cell}_published_basis"] = e["A"]["auc"] - e[f"{cell}_pruned"]["auc"]
            out[f"drop_A_{cell}_reinstated"] = e["A"]["auc"] - e[f"{cell}_full"]["auc"]
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R20_prune_reinstatement.json").write_text(json.dumps(out, indent=2))

    print("\nequal-target means:")
    for k, v in e.items():
        if v["auc"] is not None:
            print(f"  {k:22} AUC {v['auc']:.4f} {v['auc_ci']} "
                  f"| >=0.7 share {v['share_ge07']:.4f} | n_targets {v['n_targets']}")
    for cell in ("B", "C"):
        if f"drop_A_{cell}_reinstated" in out:
            print(f"  A->{cell} drop: published-basis "
                  f"{out[f'drop_A_{cell}_published_basis']:+.4f} -> reinstated "
                  f"{out[f'drop_A_{cell}_reinstated']:+.4f}")
    print(f"wrote reports/R20_prune_reinstatement.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
