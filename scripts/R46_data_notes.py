#!/usr/bin/env python
"""R46: two facts about the data that the paper states. Fits no model.

1. Which candidate targets did not qualify, and why. The registry lists the
   candidates. A candidate without a ChEMBL id was never downloaded. The others
   are checked with the rules of document_split_panel.py: downloaded IC50
   records, then training size, then test size and test publications.

2. How the publication of a molecule is chosen when two or more report it
   equally often. build() takes value_counts().index[0]. This script reads the
   publication that build() really assigned and compares it, for every tie,
   with the tied publication whose record comes first in the downloaded file.

Controls, which must pass before anything is written:
  - the rebuilt split sizes of every qualified target equal panel_matched_lgbm.json;
  - exactly the targets of that file pass the rules;
  - loading and standardisation keep the row order of the downloaded file.

Needs data/raw. Standardising structures writes data/interim, so run it on a copy
of the repository if the cache must not change.
Writes reports/R46_data_notes.json.
"""
from __future__ import annotations
import contextlib, io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
import assay_control as ac  # noqa: E402
from document_split_matched import CUT, build, future_cell, seen_cell, unseen_cell  # noqa: E402
import document_split_panel as panel  # noqa: E402

CELLS = (("seen_same", seen_cell), ("unseen_same", unseen_cell), ("unseen_future", None))
RUNG = "eq_valid_conf9_biochem_wt"      # the filter build() applies
MIN_RECORDS = 1000                       # --min-ic50 of document_split_panel.py
MIN_TRAIN = 300                          # its rules on each target
MIN_TEST, MIN_DOCS = 30, 3


def require(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"CONTROL FAILED: {what}")


def splits(pre, fut) -> dict:
    return {name: (future_cell(pre, fut) if fn is None else fn(pre)) for name, fn in CELLS}


def tie_check(name: str, built: dict) -> dict:
    """Compare the publication build() assigned with the file order, for every tie."""
    loaded = ac.load_chembl(name)
    loaded["file_row"] = np.arange(len(loaded))
    raw = pd.read_csv(ac.RAW / "chembl" / f"chembl_{name}_IC50_full.csv", low_memory=False)
    require(len(raw) == len(loaded) and
            (raw["document_chembl_id"].fillna("").values == loaded["doc_id"].fillna("").values).all(),
            f"{name}: loading changes the row order")
    chem = ac.standardize_measurements(loaded)
    require(chem["file_row"].is_monotonic_increasing, f"{name}: standardisation changes the row order")
    a = chem[ac.rung_mask(chem, RUNG)]
    out = {}
    for period, part in (("pre", a[a["year"] <= CUT]), ("fut", a[a["year"] >= CUT + 1])):
        assigned = dict(zip(built[period]["inchikey"], built[period]["doc_id"]))
        ties = follow = molecules = 0
        for key, rows in part[part["inchikey"].isin(assigned)].groupby("inchikey"):
            counts = rows["doc_id"].value_counts()
            if not len(counts):
                continue
            molecules += 1
            tied = set(counts.index[counts == counts.iloc[0]])
            if len(tied) < 2:
                continue
            ties += 1
            among = rows[rows["doc_id"].isin(tied)]
            follow += assigned[key] == among.loc[among["file_row"].idxmin(), "doc_id"]
        require(molecules == len(assigned), f"{name} {period}: molecules without rows")
        out[period] = {"molecules": molecules, "tied": ties, "tied_taking_first_in_file": int(follow)}
    return out


def main() -> None:
    registry = json.loads((REPORTS / "target_registry.json").read_text())
    saved = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    not_downloaded, few_records, failed, passed = {}, {}, {}, []
    ties = {p: {"molecules": 0, "tied": 0, "tied_taking_first_in_file": 0} for p in ("pre", "fut")}
    for name in sorted(registry):
        if not registry[name].get("target_chembl_id"):
            not_downloaded[name] = registry[name].get("error")
            continue
        file = ac.RAW / "chembl" / f"chembl_{name}_IC50_full.csv"
        require(file.exists(), f"{name}: no downloaded file")
        records = int(len(pd.read_csv(file, low_memory=False)))
        if records < MIN_RECORDS:
            few_records[name] = records
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            pre, fut = build(name)
            cells = splits(pre, fut)
        n_train = int(min(min(len(tr) for tr, _ in cells.values()), panel.MAX_TRAIN))
        tests = {c: {"n": int(len(te)), "n_docs": int(te["doc_id"].nunique())} for c, (_, te) in cells.items()}
        small = [c for c, v in tests.items() if v["n"] < MIN_TEST or v["n_docs"] < MIN_DOCS]
        if n_train < MIN_TRAIN or small:
            failed[name] = {"n_train": n_train, "train_too_small": n_train < MIN_TRAIN,
                            "test_sets_too_small": small, "test_sets": tests}
            continue
        passed.append(name)
        require(name in saved and saved[name]["n_train"] == n_train and
                all(saved[name]["cells"][c][k] == tests[c][k] for c in tests for k in ("n", "n_docs")),
                f"{name}: rebuilt sizes differ from panel_matched_lgbm.json")
        for period, got in tie_check(name, {"pre": pre, "fut": fut}).items():
            for k, v in got.items():
                ties[period][k] += int(v)
        print(f"  checked {name}", flush=True)
    require(sorted(passed) == sorted(saved), "the targets that pass differ from the saved panel")

    out = {"candidates": len(registry), "qualified": len(passed),
           "not_downloaded": not_downloaded, "too_few_records": few_records,
           "failed_split_rules": failed,
           "rules": {"min_records": MIN_RECORDS, "min_train": MIN_TRAIN,
                     "min_test": MIN_TEST, "min_publications": MIN_DOCS},
           "ties": {"learning_period": ties["pre"], "later_period": ties["fut"]},
           "pandas": pd.__version__}
    (REPORTS / "R46_data_notes.json").write_text(json.dumps(out, indent=2) + "\n")
    print("controls passed")
    print("candidates", out["candidates"], "| qualified", out["qualified"], "| not downloaded", not_downloaded,
          "| too few records", few_records)
    for n, v in failed.items():
        print(f"  {n}: training {v['n_train']}" + (" (too small)" if v["train_too_small"] else "")
              + f" | small test sets {v['test_sets_too_small']}")
    print("ties:", out["ties"])


if __name__ == "__main__":
    main()
