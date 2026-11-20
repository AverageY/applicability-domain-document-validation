#!/usr/bin/env python
"""Producer for SI Table S2 (model performance across conditions).

Computes per-target R^2, RMSE, MAE, and Spearman rho between prediction and
observation from the frozen per-compound prediction CSVs
(panel_{model}_{target}_{cell}.csv), pooled as equal-target means, and emits
the SI table. Run with --check <si_md_path> to verify the rows against the SI
markdown.

Output: reports/si_table_s2.txt
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import PROCESSED, REPORTS  # noqa: E402

CELLS = [("A", "seen_same"), ("B", "unseen_same"), ("C", "unseen_future")]
MODELS = [("LightGBM", "panel_lgbm"), ("Random forest", "panel_rf"), ("GNN", "panel_gnn")]


def perf(csv_path: Path):
    rows = list(csv.DictReader(open(csv_path)))
    y = np.array([float(r["pchembl"]) for r in rows])
    yhat = np.array([float(r["pred"]) for r in rows])
    sse = float(((y - yhat) ** 2).sum()); sst = float(((y - y.mean()) ** 2).sum())
    return (1 - sse / sst, np.sqrt(sse / len(y)), float(np.abs(y - yhat).mean()),
            float(spearmanr(yhat, y).statistic))


def build_rows() -> tuple[list[str], dict]:
    """Returns the rendered table and the same values as a nested dict."""
    rows = ["| model | A: R² | RMSE | MAE | ρ | B: R² | RMSE | MAE | ρ | C: R² | RMSE | MAE | ρ |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    payload: dict = {}
    for label, pre in MODELS:
        cells = []
        payload[label] = {}
        for cname, cond in CELLS:
            vals = [perf(f) for f in sorted(PROCESSED.glob(f"{pre}_*_{cond}.csv"))
                    if "PPARG" not in f.name]
            r2, rmse, mae, rho = (np.mean([v[i] for v in vals]) for i in range(4))
            payload[label][cond] = {"r2": float(r2), "rmse": float(rmse),
                                    "mae": float(mae), "spearman": float(rho),
                                    "n_targets": len(vals)}
            cells += [f"{r2:+.3f}", f"{rmse:.3f}", f"{mae:.3f}", f"{rho:.3f}"]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return rows, payload


def main() -> None:
    rows, payload = build_rows()
    (REPORTS / "si_table_s2.txt").write_text("\n".join(rows) + "\n")
    # Also emit the values as JSON. The rendered table alone cannot be bound
    # by scripts/number_lock.py, which resolves claims to a path in an artifact.
    (REPORTS / "si_table_s2.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote reports/si_table_s2.txt ({len(rows) - 2} model rows)")
    if "--check" in sys.argv:
        si = Path(sys.argv[sys.argv.index("--check") + 1]).read_text()
        norm = lambda s: s.replace("−", "-")  # unicode -> ascii minus
        missing = [r for r in rows[2:] if norm(r) not in norm(si)]
        print(f"CHECK {'PASSED' if not missing and norm(rows[0]) in norm(si) else 'FAILED'}: "
              f"{len(rows) - 2 - len(missing)}/{len(rows) - 2} rows match")


if __name__ == "__main__":
    main()
