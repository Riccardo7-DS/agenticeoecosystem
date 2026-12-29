#!/usr/bin/env python
"""Check that every judge behaved the same for all candidates; makes no model calls.

Pass the evaluation files, or folders that hold them, of every candidate that will be
compared. Exits with 1 if a judge changed and 2 if there was too little to compare.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agenticeoecosystem.evaluation.judge_consistency import check_judge_consistency, describe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Judged results_*.json files or folders")
    parser.add_argument("--report", type=Path, help="Also write the full report as JSON")
    parser.add_argument("--accepted", type=Path,
                        help="JSON list of reviewed differences, copied from the report with a reason added")
    args = parser.parse_args()
    files = [file for path in args.paths
             for file in (sorted(path.rglob("results_*.json")) if path.is_dir() else [path])]
    accepted = json.loads(args.accepted.read_text(encoding="utf-8")) if args.accepted else []
    report = check_judge_consistency(files, accepted)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(describe(report))
    return {"consistent": 0, "changed": 1, "not_checked": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
