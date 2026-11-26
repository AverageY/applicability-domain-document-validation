#!/usr/bin/env python
"""R21: is the 6:1 own-to-other neighbour ratio a property of ChEMBL or of
Bemis-Murcko grouping?

§3.3 and §4.3 rest on one number: in condition A, 55% of test molecules have an
own-publication neighbour at ECFP4 Tanimoto >= 0.7 and 9% have one from another
publication, a 6:1 dominance, which §4.3 then recommends as a one-number
diagnostic for any validation set.

The objection: condition A splits by Bemis-Murcko scaffold, which FORBIDS two
different papers working on the same canonical core from spanning training and
test, while still ALLOWING one paper's own SAR series to cross the scaffold
boundary at 0.7-0.9 via a ring or linker edit. That asymmetry could suppress
the other-publication share and manufacture part of the 6:1 ratio.

So the same provenance bookkeeping is run under three splits of the same pool,
at the same 20% test fraction, the same seed and the same matched training cap:

  scaffold     as published -- reproduces Figure 2 (55% / 9%)
  random       20% of compounds at random; same-core cross-paper pairs allowed
  publication  whole documents withheld, test side NOT scaffold-pruned

If the ratio collapses under the random split, it is substantially a grouping
artefact and §4.3's diagnostic needs rewording. If it holds, it is a property
of how ChEMBL is organised, which is the paper's claim.

No model is fitted: this is similarity and doc_id bookkeeping only.

Writes reports/R21_split_provenance.json. Touches nothing else.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS                                  # noqa: E402
from btkml.ad import fingerprint_matrix                           # noqa: E402
from document_split_matched import CUT, SEED, FRAC, build, seen_cell  # noqa: E402

TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
CUTS = (0.6, 0.7)


def sim_matrix(te_smiles, tr_smiles, chunk=200):
    qm, qs = fingerprint_matrix(te_smiles)
    rm, rs = fingerprint_matrix(tr_smiles)
    out = np.zeros((len(te_smiles), len(tr_smiles)), dtype=np.float32)
    r32 = rm.astype(np.float32)
    for i in range(0, len(te_smiles), chunk):
        q = qm[i:i + chunk].astype(np.float32)
        inter = q @ r32.T
        out[i:i + chunk] = inter / np.maximum(qs[i:i + chunk, None] + rs[None, :] - inter, 1e-6)
    return out


def provenance(tr: pd.DataFrame, te: pd.DataFrame) -> dict | None:
    if len(te) < 20 or len(tr) < 20:
        return None
    S = sim_matrix(te["smiles"].tolist(), tr["smiles"].tolist())
    own = te["doc_id"].to_numpy()[:, None] == tr["doc_id"].to_numpy()[None, :]
    s_own = np.where(own, S, -1.0).max(axis=1)
    s_oth = np.where(own, -1.0, S).max(axis=1)
    s_any = S.max(axis=1)
    out = {"n_test": int(len(te)), "n_train": int(len(tr))}
    for c in CUTS:
        tag = f"{c:g}".replace("0.", "0")
        out[f"own_ge{tag}"] = float((s_own >= c).mean())
        out[f"other_ge{tag}"] = float((s_oth >= c).mean())
        out[f"any_ge{tag}"] = float((s_any >= c).mean())
    return out


def random_cell(pre: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pre))
    n_te = int(round(FRAC * len(pre)))
    return pre.iloc[idx[n_te:]].copy(), pre.iloc[idx[:n_te]].copy()


def publication_cell_unpruned(pre: pd.DataFrame):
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
    return (pre[~pre["doc_id"].isin(test_docs)].copy(),
            pre[pre["doc_id"].isin(test_docs)].copy())


def main() -> int:
    t0 = time.time()
    pm = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    per = {}
    for t in TARGETS:
        try:
            pre, _ = build(t, CUT)
            n_train = pm[t]["n_train"]
            rec = {}
            for name, (tr, te) in {
                    "scaffold": seen_cell(pre),
                    "random": random_cell(pre),
                    "publication": publication_cell_unpruned(pre)}.items():
                tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED)
                rec[name] = provenance(tr, te)
            per[t] = rec
            s, r = rec.get("scaffold") or {}, rec.get("random") or {}
            print(f"  {t:10} scaffold own/other {s.get('own_ge07', float('nan')):.3f}/"
                  f"{s.get('other_ge07', float('nan')):.3f}   random "
                  f"{r.get('own_ge07', float('nan')):.3f}/"
                  f"{r.get('other_ge07', float('nan')):.3f}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per), "cuts": list(CUTS),
           "definition": ("own/other/any >=cut neighbour shares for the SAME pool "
                          "under three splits at the same 20% fraction, seed and "
                          "matched training cap; equal-target means"),
           "equal_target": {}, "per_target": per}
    for name in ("scaffold", "random", "publication"):
        sub = [v[name] for v in per.values() if v.get(name)]
        agg = {"n_targets": len(sub)}
        for k in sub[0]:
            if k.startswith(("own_", "other_", "any_")):
                agg[k] = float(np.mean([s[k] for s in sub]))
        for tag in ("06", "07"):
            o, x = agg.get(f"own_ge{tag}"), agg.get(f"other_ge{tag}")
            agg[f"ratio_ge{tag}"] = float(o / x) if o and x else None
        out["equal_target"][name] = agg
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R21_split_provenance.json").write_text(json.dumps(out, indent=2))

    print("\nequal-target means (>=0.7):")
    for name, a in out["equal_target"].items():
        rat = a.get("ratio_ge07")
        print(f"  {name:12} own {a.get('own_ge07'):.4f}  other {a.get('other_ge07'):.4f}  "
              f"any {a.get('any_ge07'):.4f}  ratio {rat if rat is None else round(rat, 2)}"
              f"  n={a['n_targets']}")
    print(f"wrote reports/R21_split_provenance.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
