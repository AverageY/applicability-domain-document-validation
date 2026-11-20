"""Panel-wide condition-B measurement-level overlap, BOTH directions.

(a) train side: training compounds whose pre-cut measurements include one from
    a withheld publication (the "~1%" claim in the manuscript);
(b) test side: condition-B test compounds whose pre-cut measurements include
    one from a publication that IS in the training set -- i.e. compounds whose
    label partly derives from a publication the model saw. Undisclosed; its
    direction attenuates the A->B drop, so it is conservative.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
import assay_control as ac
from btkml.config import REPORTS
from document_split_matched import CUT, FRAC, SEED, build, unseen_cell

T = sorted(json.loads((REPORTS/"panel_ad_pool_lgbm.json").read_text())["targets"])
rows = []
for name in T:
    chem = ac.standardize_measurements(ac.load_chembl(name))
    a_pre = chem[ac.rung_mask(chem, "eq_valid_conf9_biochem_wt")]
    a_pre = a_pre[a_pre["year"] <= CUT]
    pre, _ = build(name, CUT)
    tr, te = unseen_cell(pre)
    docs = pre["doc_id"].unique().tolist(); rng = np.random.default_rng(SEED); rng.shuffle(docs)
    target = FRAC*len(pre); held = []; n = 0
    for d in docs:
        held.append(d); n += int((pre["doc_id"] == d).sum())
        if n >= target: break
    held = set(held); train_docs = set(tr["doc_id"])
    # (a) train-side
    touched_tr = set(a_pre[a_pre["doc_id"].isin(held)]["inchikey"])
    n_leak_tr = len(set(tr["inchikey"]) & touched_tr)
    # (b) test-side: test compounds with a measurement from any TRAINING document
    touched_te = set(a_pre[a_pre["doc_id"].isin(train_docs)]["inchikey"])
    n_leak_te = len(set(te["inchikey"]) & touched_te)
    rows.append({"target": name, "n_train": len(tr), "n_leak_train": n_leak_tr,
                 "pct_train": 100*n_leak_tr/max(len(tr), 1),
                 "n_test": len(te), "n_leak_test": n_leak_te,
                 "pct_test": 100*n_leak_te/max(len(te), 1)})
    print(f"  {name:10} train {rows[-1]['pct_train']:5.2f}%  test {rows[-1]['pct_test']:5.2f}%", flush=True)
df = pd.DataFrame(rows)
summ = {"train_side": {"pooled_pct": 100*df.n_leak_train.sum()/df.n_train.sum(),
                       "target_mean_pct": float(df.pct_train.mean()),
                       "median_pct": float(df.pct_train.median()),
                       "max_pct": float(df.pct_train.max()),
                       "max_target": df.loc[df.pct_train.idxmax(), "target"],
                       "n_above_2pct": int((df.pct_train > 2).sum())},
        "test_side": {"pooled_pct": 100*df.n_leak_test.sum()/df.n_test.sum(),
                      "target_mean_pct": float(df.pct_test.mean()),
                      "median_pct": float(df.pct_test.median()),
                      "max_pct": float(df.pct_test.max()),
                      "max_target": df.loc[df.pct_test.idxmax(), "target"],
                      "n_above_10pct": int((df.pct_test > 10).sum())},
        "definition": ("train side: training compounds with a pre-cut measurement from a withheld "
                       "publication. test side: condition-B test compounds with a pre-cut "
                       "measurement from a training publication (label partly from a seen "
                       "publication; attenuates the A->B drop)."),
        "n_targets": len(df), "per_target": rows}
(REPORTS / "R9_condition_B_overlap_audit.json").write_text(json.dumps(summ, indent=2))
print("\n=== TRAIN SIDE ==="); print(json.dumps(summ["train_side"], indent=1))
print("=== TEST SIDE ==="); print(json.dumps(summ["test_side"], indent=1))
