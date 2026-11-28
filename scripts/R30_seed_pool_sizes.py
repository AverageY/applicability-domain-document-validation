#!/usr/bin/env python
"""R30: training-pool sizes for the condition-B seeds used in R25.

R25 samples min(n_train, pool) molecules for training. At seed 42 the pool always
reaches the matched size n_train. At other seeds it need not. This rebuilds each
pool and records its size. It fits no model and computes no result.

Every rebuilt test set must have the size saved by R25, or the run stops. R25
does not score a target with too few test molecules or publications; the saved
counts here show which rule applied.

It also repeats R25's paired A to B drop on the targets whose pool reached the
matched size. This uses R25's saved AUCs only, with a 2,000-draw target-level
bootstrap (seed 42). It was added after the shortfall was found. It compares
different target sets, so it does not measure the effect of training size.

Writes reports/R30_seed_pool_sizes.json. Run it on a COPY of the repository:
build() rewrites data/interim/standardized_cache.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import REPORTS  # noqa: E402
from document_split_matched import CUT, SEED, build  # noqa: E402
from R25_multiseed_B import SEEDS, unseen_for_seed  # noqa: E402

N_BOOT = 2000


def main() -> None:
    matched = json.loads((REPORTS / "panel_matched_lgbm.json").read_text())["targets"]
    saved = json.loads((REPORTS / "R25_multiseed_B.json").read_text())["per_target"]
    per = {}
    for t in sorted(matched):
        pre, _ = build(t, CUT)
        rec = {"n_matched": int(matched[t]["n_train"]), "seeds": {}}
        for seed in SEEDS:
            train, test = unseen_for_seed(pre, seed)
            res = saved[t]["seeds"].get(str(seed))
            if res is not None and len(test) != res["n"]:
                raise SystemExit(f"{t} seed {seed}: test size {len(test)} != saved {res['n']}")
            rec["seeds"][str(seed)] = {
                "pool": int(len(train)), "n_test": int(len(test)),
                "n_docs": int(test["doc_id"].nunique()), "scored": res is not None}
        per[t] = rec

    summary = {}
    for seed in SEEDS:
        s = str(seed)
        scored = {t: v for t, v in per.items() if v["seeds"][s]["scored"]}
        share = {t: min(1.0, v["seeds"][s]["pool"] / v["n_matched"]) for t, v in scored.items()}
        lowest = min(share, key=lambda t: (share[t], t))
        summary[s] = {
            "n_scored": len(scored),
            "n_short": sum(v < 1.0 for v in share.values()),
            "mean_share": sum(share.values()) / len(share),
            "lowest_share": share[lowest], "lowest_target": lowest,
            "unscored": {t: v["seeds"][s] for t, v in per.items() if not v["seeds"][s]["scored"]}}
        full = [t for t in scored if share[t] >= 1.0]
        d = np.array([saved[t]["A"] - saved[t]["seeds"][s]["auc"] for t in full])
        rng = np.random.default_rng(SEED)
        draws = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
        summary[s]["full_size_only"] = {
            "n_targets": len(full), "A_minus_B": float(d.mean()),
            "A_minus_B_ci": [float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]}
    out = {"source": "R25_multiseed_B.json", "n_boot": N_BOOT,
           "summary": summary, "per_target": per}
    (REPORTS / "R30_seed_pool_sizes.json").write_text(json.dumps(out, indent=2))
    for s, v in summary.items():
        print(f"seed {s}: scored {v['n_scored']} short {v['n_short']} "
              f"lowest {v['lowest_share']:.0%} ({v['lowest_target']}) "
              f"unscored {sorted(v['unscored'])}")


if __name__ == "__main__":
    main()
