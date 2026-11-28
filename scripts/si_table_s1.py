#!/usr/bin/env python
"""Producer for SI Table S1 (per-target AD results).

Regenerates the per-target AUC / n table of the Supporting Information from
the frozen reports/panel_ad_pool_lgbm.json (39 targets x 3 conditions,
LightGBM, the primary model), in the exact SI format:

    | target | A AUC | B AUC | C AUC | A n | B n | C n |

Run with --check <si_md_path> to verify the table against the SI markdown
row by row (the SI's Table S1 was generated from this same artifact; this
script restores the provenance). Exits 1 if the check fails.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btkml.config import REPORTS  # noqa: E402

COND = (("A", "seen_same"), ("B", "unseen_same"), ("C", "unseen_future"))


def build_table(pool: dict | None = None) -> list[str]:
    if pool is None:
        pool = json.loads((REPORTS / "panel_ad_pool_lgbm.json").read_text())["targets"]
    rows = ["| target | A AUC | B AUC | C AUC | A n | B n | C n |",
            "|---|---|---|---|---|---|---|"]
    for t in sorted(pool):
        r = pool[t]
        cells = []
        for _, cond in COND:
            q = r.get(cond) or {}
            cells.append(f"{q['auc']:.3f}" if q.get("auc") else "—")
        for _, cond in COND:
            q = r.get(cond) or {}
            cells.append(str(q.get("n", "")))
        rows.append(f"| {t} | " + " | ".join(cells) + " |")
    return rows


def main() -> int:
    rows = build_table()
    table = "\n".join(rows)
    out = REPORTS / "si_table_s1.txt"
    out.write_text(table + "\n")
    print(f"wrote {out} ({len(rows) - 2} target rows)")

    if "--check" in sys.argv:
        si_path = Path(sys.argv[sys.argv.index("--check") + 1])
        si = si_path.read_text()
        missing = [r for r in rows[2:] if r not in si]
        if not missing and rows[0] in si and rows[1] in si:
            print(f"CHECK PASSED: all {len(rows) - 2} rows match {si_path.name}")
        else:
            print(f"CHECK FAILED ({len(missing)} rows not found in {si_path.name}):")
            for r in missing[:5]:
                print(f"  {r}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
