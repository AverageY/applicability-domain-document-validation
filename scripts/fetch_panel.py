#!/usr/bin/env python
"""Fetch ChEMBL activity + assay metadata for the expanded target panel.

Reuses the exact fields and pagination of fetch_assay_annotations.fetch_chembl so
that every target is curated identically. Existing files are skipped.

Usage:
    python scripts/fetch_panel.py                # all resolved targets
    python scripts/fetch_panel.py --names SRC EGFR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from btkml.config import RAW  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from btkml.http import CachedSession  # noqa: E402
from fetch_assay_annotations import fetch_chembl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None)
    args = ap.parse_args()

    reg = json.loads((ROOT / "reports" / "target_registry.json").read_text())
    todo = []
    for name, rec in sorted(reg.items()):
        tid = rec.get("target_chembl_id")
        if not tid:
            continue
        if args.names and name not in args.names:
            continue
        act = RAW / "chembl" / f"chembl_{name}_IC50_full.csv"
        assays = RAW / "chembl" / f"chembl_{name}_assays.csv"
        if act.exists() and assays.exists():
            print(f"skip {name}: already fetched", flush=True)
            continue
        todo.append((name, tid))

    print(f"fetching {len(todo)} targets", flush=True)

    def one(pair):
        name, tid = pair
        print(f"\n=== {name} ({tid}) ===", flush=True)
        try:
            fetch_chembl(CachedSession(), target_id=tid, name=name)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
