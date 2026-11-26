#!/usr/bin/env python
"""R23: separate journal articles from patents and deposited sets.

§2.2 says: 'ChEMBL documents also include patents and deposited profiling sets,
which we cannot separate (§4.4)', and §4.4 repeats 'Our curated extract carries
document identifiers only, so we cannot separate these types.'

Both statements are false. The frozen raw extract already carries
`document_journal` alongside `document_chembl_id`. A document with no journal is
a patent or a deposited set; a document with one is a journal article. No
re-query of ChEMBL is needed, and the panel is already frozen, so this is pure
bookkeeping over data that shipped with the paper.

This matters beyond wording. The paper uses 'paper' and 'document'
interchangeably (§1) and §2.3 reports single documents carrying 50.7% of CDK9
and 49.8% of AURKA -- shares no medicinal-chemistry SAR article would have.
AURKA and CDK9 in condition B are also two of the four FDR-significant
below-chance cells (§3.7). If their dominant documents are deposited profiling
panels, those cells have a concrete explanation rather than an anomalous one.

Reported per target and per condition, on the CURATED panel (the compounds that
actually enter the analysis), not the raw extract:

  - share of documents, and of compounds, with no journal
  - the largest document in each target and its type
  - for condition B specifically, the non-journal share of the withheld
    compounds, which is what the holdout concentration is made of

Writes reports/R23_document_types.json. Touches nothing else.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import PROCESSED, REPORTS, RAW       # noqa: E402

CELLS = ["seen_same", "unseen_same", "unseen_future"]
TARGETS = sorted(json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"])


def journal_map(target: str) -> dict[str, bool]:
    """document_chembl_id -> has a journal (i.e. is a journal article)."""
    p = Path(RAW) / "chembl" / f"chembl_{target}_IC50_full.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, usecols=["document_chembl_id", "document_journal"],
                     low_memory=False)
    has = df.groupby("document_chembl_id")["document_journal"].apply(
        lambda s: bool(s.notna().any() and (s.astype(str).str.strip() != "").any()))
    return has.to_dict()


def main() -> int:
    t0 = time.time()
    per, missing = {}, []
    for t in TARGETS:
        jm = journal_map(t)
        if not jm:
            missing.append(t)
            continue
        rec = {}
        for c in CELLS:
            f = PROCESSED / f"panel_ad_lgbm_{t}_{c}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f, usecols=["doc_id", "err"])
            df["doc_id"] = df["doc_id"].astype(str)
            known = df[df["doc_id"].isin(jm)]
            if known.empty:
                continue
            is_art = known["doc_id"].map(jm)
            sizes = known.groupby("doc_id").size().sort_values(ascending=False)
            top = sizes.index[0]
            rec[c] = {
                "n_compounds": int(len(known)),
                "n_compounds_unmapped": int(len(df) - len(known)),
                "n_docs": int(known["doc_id"].nunique()),
                "frac_docs_no_journal": float(1 - np.mean(
                    [jm[d] for d in known["doc_id"].unique()])),
                "frac_compounds_no_journal": float(1 - is_art.mean()),
                "largest_doc": top,
                "largest_doc_n": int(sizes.iloc[0]),
                "largest_doc_share": float(sizes.iloc[0] / len(known)),
                "largest_doc_is_article": bool(jm[top]),
            }
        if rec:
            per[t] = rec
            b = rec.get("unseen_same", {})
            print(f"  {t:10} B: {b.get('frac_compounds_no_journal', float('nan')):.3f} "
                  f"of withheld compounds non-journal | largest doc "
                  f"{b.get('largest_doc_share', float('nan')):.3f} of cell, "
                  f"{'ARTICLE' if b.get('largest_doc_is_article') else 'NON-JOURNAL'}",
                  flush=True)

    out = {"n_targets": len(per), "targets_missing_raw_extract": missing,
           "definition": ("document_journal from the frozen raw ChEMBL extract; "
                          "a document with no journal is a patent or deposited "
                          "set. Computed on the curated per-compound panel."),
           "pooled": {}, "per_target": per}
    for c in CELLS:
        sub = [v[c] for v in per.values() if c in v]
        if not sub:
            continue
        nc = sum(s["n_compounds"] for s in sub)
        out["pooled"][c] = {
            "n_targets": len(sub),
            "n_compounds": nc,
            "frac_compounds_no_journal_pooled": float(
                sum(s["frac_compounds_no_journal"] * s["n_compounds"] for s in sub) / nc),
            "frac_compounds_no_journal_target_mean": float(
                np.mean([s["frac_compounds_no_journal"] for s in sub])),
            "frac_docs_no_journal_target_mean": float(
                np.mean([s["frac_docs_no_journal"] for s in sub])),
            "n_targets_largest_doc_non_journal": int(
                sum(1 for s in sub if not s["largest_doc_is_article"])),
        }
    # the four extreme-holdout targets named in §2.3 and §3.7
    watch = ["CDK9", "AURKA", "BRAF", "AKT1", "SYK", "PIK3CD"]
    out["extreme_holdout_targets"] = {
        t: {"largest_doc": per[t]["unseen_same"]["largest_doc"],
            "largest_doc_share": per[t]["unseen_same"]["largest_doc_share"],
            "is_article": per[t]["unseen_same"]["largest_doc_is_article"]}
        for t in watch if t in per and "unseen_same" in per[t]}
    out["elapsed_s"] = round(time.time() - t0, 1)
    (REPORTS / "R23_document_types.json").write_text(json.dumps(out, indent=2))

    print("\npooled, by condition:")
    for c, v in out["pooled"].items():
        print(f"  {c:16} non-journal: {v['frac_compounds_no_journal_pooled']*100:5.1f}% of "
              f"compounds (pooled), {v['frac_docs_no_journal_target_mean']*100:5.1f}% of "
              f"documents (target mean) | largest doc is non-journal in "
              f"{v['n_targets_largest_doc_non_journal']}/{v['n_targets']} targets")
    print("\nthe targets §2.3/§3.7 single out:")
    for t, v in out["extreme_holdout_targets"].items():
        print(f"  {t:10} largest withheld doc {v['largest_doc']} = "
              f"{v['largest_doc_share']*100:.1f}% of the cell, "
              f"{'journal article' if v['is_article'] else 'NON-JOURNAL (patent/deposited set)'}")
    if missing:
        print(f"\nno raw extract for: {missing}")
    print(f"wrote reports/R23_document_types.json ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
