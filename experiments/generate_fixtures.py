#!/usr/bin/env python3
"""Generate deterministic synthetic fixtures and reports/fixtures.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from nullintent.synthetic import (
    DEFAULT_ROWS,
    DEFAULT_SEED,
    FIXTURE_SCHEMAS,
    write_fixtures,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    summary = write_fixtures(ROOT, rows=DEFAULT_ROWS, seed=DEFAULT_SEED)
    summary["seed"] = DEFAULT_SEED
    summary["schemas_sha256"] = hashlib.sha256((ROOT / FIXTURE_SCHEMAS).read_bytes()).hexdigest()
    report_path = ROOT / "reports" / "fixtures.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "rows": summary["rows"],
                "schemas": summary["schemas"],
                "compressed_fixture_bytes": summary["compressed_fixture_bytes"],
                "categories": summary["categories"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
