#!/usr/bin/env python3
"""Reproduce both baseline corruption mechanisms and write reports/baseline.json."""

from __future__ import annotations

import json
from pathlib import Path

from nullintent.arrow_baseline import run_baseline

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = run_baseline(ROOT)
    report_path = ROOT / "reports" / "baseline.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "inserted_nulls": report["inserted_nulls"],
                "removed_explicit_nulls": report["removed_explicit_nulls"],
                "trl_version": report["trl"]["trl_version"],
                "trl_utils_sha256": report["trl"]["trl_utils_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
