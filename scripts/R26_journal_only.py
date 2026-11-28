#!/usr/bin/env python
"""R26: does the A -> B -> C ladder survive on journal articles only?

R23 shows that 48% of condition-A compounds and 55% of the compounds withheld
in condition B come from documents with no journal record (patents or deposited
profiling sets). The paper now says this, but it does not run the obvious
follow-up: refit the three conditions on journal-article documents only.

This is the clean version, not a frozen-prediction subset. It drops every
measurement from a document without a journal BEFORE compounds are aggregated,
so labels, modal documents and the compound set come from journal documents
only. It then builds A/B/C, refits the primary LightGBM model at the same
matched-size logic and scores the AD. Filtering the finished compound table by
modal document is not enough: its labels are medians over all documents.

A compound's first year still comes from ALL raw measurements, as in the main
panel: it defines whether the chemistry is new, so an earlier patent counts.

Writes reports/R26_journal_only.json. Touches nothing else.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import assay_control as ac  # noqa: E402
from btkml.ad import fingerprint_matrix, similarity_to_reference  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from btkml.curate import aggregate_compounds  # noqa: E402
from document_split_matched import (CUT, SEED, fit_predict,  # noqa: E402
                                    future_cell, seen_cell, unseen_cell)
from R23_document_types import journal_map  # noqa: E402

RUNG = "eq_valid_conf9_biochem_wt"
TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])
MAX_TRAIN = 3000
ERR = 1.0
N_BOOT = 2000


def build_from_docs(name: str, keep: dict, cut: int = CUT):
    """document_split_matched.build() restricted to measurements whose document
    maps to True in `keep`. With every document kept it returns exactly what
    build() returns."""
    chem = ac.standardize_measurements(ac.load_chembl(name))
    a = chem[ac.rung_mask(chem, RUNG)].copy()
    a = a[a["doc_id"].map(keep).fillna(False).astype(bool)]
    raw_first = chem.groupby("inchikey")["year"].min()

    arms = []
    for window, is_future in ((a[a["year"] <= cut], False),
                              (a[a["year"] >= cut + 1], True)):
        comp = aggregate_compounds(window)
        mode = (window.groupby("inchikey")["doc_id"]
                .agg(lambda s: s.value_counts().index[0]).rename("doc_id"))
        comp = comp.merge(mode, on="inchikey", how="left")
        comp = comp.merge(raw_first.rename("first_year"), on="inchikey", how="left")
        in_era = (comp["first_year"] >= cut + 1 if is_future
                  else comp["first_year"] <= cut)
        arms.append(comp[comp["doc_id"].notna() & in_era].reset_index(drop=True))
    return arms[0], arms[1]


def score(train: pd.DataFrame, test: pd.DataFrame):
    if len(test) < 30 or test["doc_id"].nunique() < 3:
        return None
    pred = fit_predict(train, test)
    y = (np.abs(pred["pred"].to_numpy() - pred["pchembl"].to_numpy()) > ERR)
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    ref_mat, ref_sums = fingerprint_matrix(train["smiles"].tolist())
    sim = similarity_to_reference(pred["smiles"].tolist(), ref_mat, ref_sums)
    return {"auc": float(roc_auc_score(y, 1.0 - sim)),
            "n": int(len(pred)), "n_docs": int(pred["doc_id"].nunique())}


def boot(vals, n=N_BOOT, seed=SEED):
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(a) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    draws = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    return float(a.mean()), [float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]


def main() -> int:
    t0 = time.time()
    per = {}
    for t in TARGETS:
        try:
            jm = journal_map(t)
            if not jm:
                print(f"  skip {t}: no journal map", flush=True)
                continue
            prej, futj = build_from_docs(t, jm)
            if len(prej) < 300 or len(futj) < 30:
                print(f"  skip {t}: journal-only too small "
                      f"({len(prej)} pre, {len(futj)} fut)", flush=True)
                continue
            cells = {"A": seen_cell(prej), "B": unseen_cell(prej),
                     "C": future_cell(prej, futj)}
            n_train = min(len(cells["A"][0]), len(cells["B"][0]),
                          len(cells["C"][0]), MAX_TRAIN)
            if n_train < 300:
                print(f"  skip {t}: n_train={n_train}", flush=True)
                continue
            rec = {"n_train": int(n_train),
                   "n_pre": int(len(prej)), "n_fut": int(len(futj))}
            for cell, (tr, te) in cells.items():
                tr = tr.sample(n=min(n_train, len(tr)), random_state=SEED)
                rec[cell] = score(tr, te)
            per[t] = rec
            print(f"  {t:10} A {rec['A']['auc'] if rec['A'] else float('nan'):.4f} "
                  f"B {rec['B']['auc'] if rec['B'] else float('nan'):.4f} "
                  f"C {rec['C']['auc'] if rec['C'] else float('nan'):.4f} "
                  f"n_train {n_train}", flush=True)
        except Exception as e:
            print(f"  skip {t}: {type(e).__name__}: {e}", flush=True)

    out = {"n_targets": len(per),
           "definition": ("measurements from documents without a journal removed "
                          "before compound aggregation, so labels and modal "
                          "documents are journal-only; first_year from all raw "
                          "measurements; LightGBM refit, matched-size logic "
                          "unchanged"),
           "equal_target": {}, "common_targets": {}, "per_target": per}
    for cell in ("A", "B", "C"):
        vals = [v[cell]["auc"] for v in per.values() if v.get(cell)]
        m, ci = boot(vals)
        out["equal_target"][cell] = {"n_targets": len(vals), "auc": m, "ci": ci}
    common = [t for t, v in per.items()
              if all(v.get(c) for c in ("A", "B", "C"))]
    out["common_targets"]["n"] = len(common)
    for cell in ("A", "B", "C"):
        vals = [per[t][cell]["auc"] for t in common]
        m, ci = boot(vals)
        out["common_targets"][cell] = {"auc": m, "ci": ci}
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R26_journal_only.json").write_text(json.dumps(out, indent=2))

    print("\njournal-only equal-target:")
    for c, v in out["equal_target"].items():
        print(f"  {c}: {v['auc']:.4f} {v['ci']} | n={v['n_targets']}")
    print(f"  common A/B/C targets: {len(common)}")
    for c in ("A", "B", "C"):
        v = out["common_targets"][c]
        print(f"    {c}: {v['auc']:.4f} {v['ci']}")
    print(f"wrote reports/R26_journal_only.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
