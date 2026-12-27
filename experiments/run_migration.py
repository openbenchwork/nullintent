#!/usr/bin/env python3
"""Run JSONL -> Datasets Json() -> Parquet -> reload and verify preservation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import datasets
import pyarrow as pa

from nullintent.arrow_baseline import (
    infer_arguments_with_arrow,
    iter_tool_calls,
)
from nullintent.migrate import (
    compare_exact_records,
    iter_sidecar_entries,
    migrate_jsonl,
    sidecar_bytes,
    verify_sidecar_exact,
)
from nullintent.synthetic import (
    FIXTURE_GZ,
    load_fixture_records,
    load_schemas,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    datasets.disable_progress_bars()
    work_dir = ROOT / ".runtime" / "migration"
    work_dir.mkdir(parents=True, exist_ok=True)
    schemas = load_schemas(ROOT)
    source_records = load_fixture_records(ROOT)
    output_parquet = work_dir / "migrated_json.parquet"

    result = migrate_jsonl(
        ROOT / FIXTURE_GZ,
        output_parquet,
        schemas=schemas,
        cache_dir=work_dir / "hf_cache",
        writer_batch_size=100,
        validate=True,
    )
    reloaded_records = [dict(row) for row in result["reloaded"]]
    exact = compare_exact_records(source_records, reloaded_records)

    # Field-presence sidecar fallback for pipelines that require fixed schemas.
    arguments_list = [call[3] for call in iter_tool_calls(source_records)]
    arrow_stored = infer_arguments_with_arrow(arguments_list, work_dir)
    sidecar_entries = list(iter_sidecar_entries(source_records))
    sidecar_check = verify_sidecar_exact(source_records, arrow_stored, sidecar_entries)
    compressed_sidecar, _ = sidecar_bytes(source_records)

    report = {
        "records": exact["records"],
        "source_records": result["source_records"],
        "reloaded_records": exact["reloaded_records"],
        "semantic_mismatches": exact["semantic_mismatches"],
        "presence_mismatches": exact["presence_mismatches"],
        "mismatched_record_ids": exact["mismatched_record_ids"],
        "migration_path": "JSONL -> Datasets Json() feature -> Parquet -> Dataset.from_parquet",
        "uses_json_feature": "Json" in result["features"],
        "features": result["features"],
        "parquet_bytes": result["parquet_bytes"],
        "fixed_arrow_sidecar": {
            "calls": sidecar_check["calls"],
            "mismatches": sidecar_check["mismatches"],
            "sidecar_entries": len(sidecar_entries),
            "sidecar_compressed_bytes": len(compressed_sidecar),
        },
        "pinned_versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
        },
    }
    report_path = ROOT / "reports" / "migration.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "records": report["records"],
                "semantic_mismatches": report["semantic_mismatches"],
                "presence_mismatches": report["presence_mismatches"],
                "uses_json_feature": report["uses_json_feature"],
                "sidecar_mismatches": report["fixed_arrow_sidecar"]["mismatches"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
