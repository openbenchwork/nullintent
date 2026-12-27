#!/usr/bin/env python3
"""Evaluate NullIntent compare on 300 altered records and 300 controls."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import datasets
import pyarrow as pa
from datasets import Dataset

from nullintent.arrow_baseline import infer_arguments_with_arrow, iter_tool_calls, load_trl_cleanup
from nullintent.compare import compare_record, iter_record_calls
from nullintent.jsonutil import flatten_changed_paths
from nullintent.migrate import migrate_jsonl, write_jsonl
from nullintent.synthetic import load_fixture_records, load_schemas

ROOT = Path(__file__).resolve().parents[1]


def reference_changed_paths(
    source_record: dict[str, Any], archive_record: dict[str, Any]
) -> set[str]:
    """Independent flat-map oracle for changed argument paths."""
    source_calls = {
        key: (base, args) for key, base, _name, args in iter_record_calls(source_record)
    }
    archive_calls = {
        key: (base, args) for key, base, _name, args in iter_record_calls(archive_record)
    }
    out: set[str] = set()
    for key in set(source_calls) | set(archive_calls):
        if key in source_calls and key in archive_calls:
            source_base, source_args = source_calls[key]
            _archive_base, archive_args = archive_calls[key]
            out.update(flatten_changed_paths(source_args, archive_args, source_base))
        elif key in source_calls:
            out.add(source_calls[key][0])
        else:
            out.add(archive_calls[key][0])
    return out


def evaluate_group(
    source_records: list[dict[str, Any]],
    archive_records: list[dict[str, Any]],
    sample_limit: int = 2,
) -> dict[str, Any]:
    truth_total = 0
    detected_matched = 0
    detected_total = 0
    extra_total = 0
    missing_total = 0
    changed_records = 0
    samples: list[dict[str, Any]] = []
    kind_counts: dict[str, int] = {}
    missing_samples: list[str] = []

    for source, archive in zip(source_records, archive_records, strict=True):
        truth = reference_changed_paths(source, archive)
        changes = compare_record(source, archive)
        detected = {change["path"] for change in changes}
        matched = truth & detected
        missing = truth - detected
        extra = detected - truth
        truth_total += len(truth)
        detected_matched += len(matched)
        detected_total += len(detected)
        extra_total += len(extra)
        missing_total += len(missing)
        if changes:
            changed_records += 1
            for change in changes:
                kind = change["kind"]
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if missing and len(missing_samples) < 20:
            missing_samples.extend(sorted(missing)[: 20 - len(missing_samples)])
        if len(samples) < sample_limit:
            samples.append(
                {
                    "record_id": source.get("id"),
                    "expected_paths": len(truth),
                    "detected_paths": len(detected),
                    "missing_paths": len(missing),
                    "extra_paths": len(extra),
                    "changes": changes[:8],
                }
            )

    return {
        "records": len(source_records),
        "changed_records": changed_records,
        "expected_paths": truth_total,
        "detected_paths": detected_total,
        "matched_paths": detected_matched,
        "missing_paths": missing_total,
        "extra_paths": extra_total,
        "missing_samples": missing_samples,
        "kind_counts": kind_counts,
        "samples": samples,
    }


def build_arrow_altered(records: list[dict[str, Any]], work_dir: Path) -> list[dict[str, Any]]:
    dataset = Dataset.from_list(records)
    path = work_dir / "arrow_altered.parquet"
    dataset.to_parquet(str(path))
    return [dict(row) for row in Dataset.from_parquet(str(path))]


def build_trl_cleaned_altered(
    records: list[dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
    work_dir: Path,
) -> list[dict[str, Any]]:
    args_list = [call[3] for call in iter_tool_calls(records)]
    arrow_stored = infer_arguments_with_arrow(args_list, work_dir / "arrow")
    cleanup, _info = load_trl_cleanup(ROOT)
    cleaned_args = [cleanup(args) for args in arrow_stored]

    cleaned_records = copy.deepcopy(records)
    iterator = iter(cleaned_args)
    for record in cleaned_records:
        for message in record.get("messages", []):
            for call in message.get("tool_calls") or []:
                call["function"]["arguments"] = next(iterator)
    assert next(iterator, None) is None

    jsonl_path = work_dir / "trl_cleaned.jsonl.gz"
    write_jsonl(jsonl_path, cleaned_records)
    parquet_path = work_dir / "trl_cleaned_json.parquet"
    migrate_jsonl(
        jsonl_path,
        parquet_path,
        schemas=schemas,
        cache_dir=work_dir / "hf_cache",
        writer_batch_size=50,
        validate=True,
    )
    return [dict(row) for row in Dataset.from_parquet(str(parquet_path))]


def build_controls(
    records: list[dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
    work_dir: Path,
) -> list[dict[str, Any]]:
    jsonl_path = work_dir / "controls.jsonl.gz"
    write_jsonl(jsonl_path, records)
    parquet_path = work_dir / "controls_json.parquet"
    migrate_jsonl(
        jsonl_path,
        parquet_path,
        schemas=schemas,
        cache_dir=work_dir / "hf_cache_controls",
        writer_batch_size=50,
        validate=True,
    )
    return [dict(row) for row in Dataset.from_parquet(str(parquet_path))]


def main() -> int:
    datasets.disable_progress_bars()
    work_dir = ROOT / ".runtime" / "compare"
    work_dir.mkdir(parents=True, exist_ok=True)
    schemas = load_schemas(ROOT)
    records = load_fixture_records(ROOT)
    if len(records) < 900:
        raise RuntimeError("fixtures must contain at least 900 records")

    arrow_source = records[0:150]
    cleanup_source = records[150:300]
    control_source = records[600:900]

    arrow_archive = build_arrow_altered(arrow_source, work_dir)
    cleanup_archive = build_trl_cleaned_altered(cleanup_source, schemas, work_dir)
    control_archive = build_controls(control_source, schemas, work_dir)

    arrow_eval = evaluate_group(arrow_source, arrow_archive)
    cleanup_eval = evaluate_group(cleanup_source, cleanup_archive)
    control_eval = evaluate_group(control_source, control_archive)

    altered_records = arrow_eval["records"] + cleanup_eval["records"]
    altered_paths_total = arrow_eval["expected_paths"] + cleanup_eval["expected_paths"]
    altered_paths_detected = arrow_eval["matched_paths"] + cleanup_eval["matched_paths"]
    path_recall = altered_paths_detected / altered_paths_total if altered_paths_total else 0.0
    combined_kind_counts: dict[str, int] = {}
    for counts in (arrow_eval["kind_counts"], cleanup_eval["kind_counts"]):
        for kind, value in counts.items():
            combined_kind_counts[kind] = combined_kind_counts.get(kind, 0) + value

    report = {
        "altered_records": altered_records,
        "unchanged_records": control_eval["records"],
        "altered_paths_total": altered_paths_total,
        "altered_paths_detected": altered_paths_detected,
        "path_recall": path_recall,
        "false_positives": control_eval["detected_paths"],
        "false_positive_records": control_eval["changed_records"],
        "kind_counts": combined_kind_counts,
        "arrow_altered": arrow_eval,
        "trl_cleanup_altered": cleanup_eval,
        "unchanged_controls": control_eval,
        "pinned_versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
        },
    }
    report_path = ROOT / "reports" / "comparison.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "altered_records": altered_records,
                "altered_paths_total": altered_paths_total,
                "altered_paths_detected": altered_paths_detected,
                "path_recall": path_recall,
                "unchanged_records": control_eval["records"],
                "false_positives": report["false_positives"],
                "kind_counts": combined_kind_counts,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
