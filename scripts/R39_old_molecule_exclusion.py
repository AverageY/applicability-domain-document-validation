#!/usr/bin/env python
"""R39: how many molecules does the time split leave out, and why.

The learning set needs an accepted measurement from CUT or earlier. The future
set needs a first year after CUT. A molecule that was reported by CUT but has
accepted measurements only from later is therefore in neither set. This counts
that group and every other reason for leaving out a molecule that has at least
one accepted measurement. No model is fitted.

"Accepted" means the panel's assay filter. A first year counts every
measurement that passes the molecule filters, whatever its assay. A molecule is
counted once for each target and the counts are summed over targets.

Control: for every target, the smallest of the three training pools (capped)
must equal the training size saved for the main results.

Writes reports/R39_old_molecule_exclusion.json. Run it on a COPY of the
repository: build() rewrites data/interim/standardized_cache.json.
"""
from __future__ import annotations
import contextlib, io, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import assay_control as ac  # noqa: E402
from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, build, future_cell, seen_cell, unseen_cell  # noqa: E402
from document_split_panel import MAX_TRAIN  # noqa: E402

RUNG = "eq_valid_conf9_biochem_wt"
KEYS = ("accepted", "in_learning", "in_future", "left_out_old_rule",
        "left_out_no_year", "left_out_no_publication", "left_out_unexplained",
        "one_measurement", "one_measurement_used", "one_measurement_old_rule",
        "never_accepted")


def count(name: str, saved_n_train: int) -> dict:
    chem = ac.standardize_measurements(ac.load_chembl(name))
    acc = chem[ac.rung_mask(chem, RUNG)]
    with contextlib.redirect_stdout(io.StringIO()):
        pre, fut = build(name, CUT)
    sizes = [len(cell[0]) for cell in (seen_cell(pre), unseen_cell(pre), future_cell(pre, fut))]
    if min(*sizes, MAX_TRAIN) != saved_n_train:
        raise SystemExit(f"{name}: training size {min(*sizes, MAX_TRAIN)} != saved {saved_n_train}")

    every, accepted = set(chem["inchikey"]), set(acc["inchikey"])
    learning, future = set(pre["inchikey"]), set(fut["inchikey"])
    if learning & future:
        raise SystemExit(f"{name}: a molecule is in both periods")
    first = chem.groupby("inchikey")["year"].min()
    old = set(first[first <= CUT].index)
    acc_early = set(acc[acc["year"] <= CUT]["inchikey"])
    acc_late = set(acc[acc["year"] > CUT]["inchikey"])

    rest = accepted - learning - future
    old_rule = {m for m in rest if m in old and m in acc_late and m not in acc_early}
    # the period a molecule would belong to, if its record were complete
    due_early = {m for m in rest - old_rule if m in old and m in acc_early}
    due_late = {m for m in rest - old_rule if m not in old and m in acc_late}
    no_pub = set()
    for molecules, rows in ((due_early, acc[acc["year"] <= CUT]), (due_late, acc[acc["year"] > CUT])):
        with_pub = set(rows[rows["doc_id"].notna()]["inchikey"])
        no_pub |= molecules - with_pub
    no_year = {m for m in rest - old_rule - no_pub if m not in acc_early and m not in acc_late}

    per_molecule = acc.groupby("inchikey").size()
    single = set(per_molecule[per_molecule == 1].index)
    return {"accepted": len(accepted), "in_learning": len(learning), "in_future": len(future),
            "left_out_old_rule": len(old_rule), "left_out_no_year": len(no_year),
            "left_out_no_publication": len(no_pub),
            "left_out_unexplained": len(rest - old_rule - no_pub - no_year),
            "one_measurement": len(single),
            "one_measurement_used": len(single & (learning | future)),
            "one_measurement_old_rule": len(single & old_rule),
            "never_accepted": len(every - accepted)}


def main() -> None:
    saved = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    per = {name: count(name, saved[name]["n_train"]) for name in sorted(saved)}
    total = {k: sum(v[k] for v in per.values()) for k in KEYS}
    parts = ("in_learning", "in_future", "left_out_old_rule", "left_out_no_year",
             "left_out_no_publication", "left_out_unexplained")
    if sum(total[k] for k in parts) != total["accepted"]:
        raise SystemExit("the groups do not add up to the accepted molecules")
    share = {"old_rule": total["left_out_old_rule"] / total["accepted"],
             "used": (total["in_learning"] + total["in_future"]) / total["accepted"],
             "one_measurement_used": total["one_measurement_used"] / total["one_measurement"]}
    out = {"cut": CUT, "n_targets": len(per), "control": "all saved training sizes reproduced",
           "total": total, "share": share, "per_target": per}
    (REPORTS / "R39_old_molecule_exclusion.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in KEYS:
        print(f"{k:26s}{total[k]:>9,}")
    print({k: f"{100 * v:.2f}%" for k, v in share.items()})


if __name__ == "__main__":
    main()
