#!/usr/bin/env python3
"""Evaluate archive-only abstention on 100 indistinguishable absent-vs-null pairs."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import datasets
import jsonschema
import pyarrow as pa

from nullintent.archive_only import audit_arguments
from nullintent.arrow_baseline import (
    arrow_arguments_type,
    iter_tool_calls,
    roundtrip_with_fixed_arrow_schema,
)
from nullintent.jsonutil import join_pointer
from nullintent.schemas import root_optional_nullable_fields
from nullintent.synthetic import load_fixture_records, load_schemas

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    work_dir = ROOT / ".runtime" / "ambiguity"
    work_dir.mkdir(parents=True, exist_ok=True)
    schemas = load_schemas(ROOT)
    records = load_fixture_records(ROOT)
    calls = list(iter_tool_calls(records))
    all_args = [call[3] for call in calls]
    arrow_type = arrow_arguments_type(all_args)

    pairs: list[dict[str, Any]] = []
    abstentions = 0
    invented_values = 0
    collapsed_pairs = 0
    source_distinct_pairs = 0
    valid_schema_pairs = 0

    for pair_index in range(100):
        record = records[pair_index]
        record_id = record["id"]
        call_id = tool_name = None
        base_args: dict[str, Any] | None = None
        for message in record["messages"]:
            for call in message.get("tool_calls") or []:
                function = call["function"]
                call_id = call["id"]
                tool_name = function["name"]
                base_args = function["arguments"]
                break
            if base_args is not None:
                break
        assert base_args is not None and tool_name in schemas and call_id is not None

        schema = schemas[tool_name]
        candidates = root_optional_nullable_fields(schema)
        target = candidates[(pair_index // 12) % len(candidates)]
        target_path = join_pointer("/arguments", target)

        variant_absent = copy.deepcopy(base_args)
        variant_absent.pop(target, None)
        variant_null = copy.deepcopy(base_args)
        variant_null[target] = None

        jsonschema.validate(variant_absent, schema)
        jsonschema.validate(variant_null, schema)
        valid_schema_pairs += 1
        source_distinct = (
            variant_absent != variant_null
            and target not in variant_absent
            and variant_null.get(target, 1) is None
        )
        source_distinct_pairs += int(source_distinct)

        stored_absent = roundtrip_with_fixed_arrow_schema(
            variant_absent, arrow_type, work_dir, f"pair_{pair_index:03d}_absent"
        )
        stored_null = roundtrip_with_fixed_arrow_schema(
            variant_null, arrow_type, work_dir, f"pair_{pair_index:03d}_null"
        )
        collapsed = (
            stored_absent == stored_null
            and target in stored_absent
            and stored_absent.get(target) is None
        )
        collapsed_pairs += int(collapsed)

        entries = audit_arguments(stored_absent, schema, "/arguments")
        target_entry = next((entry for entry in entries if entry["path"] == target_path), None)
        abstained = bool(
            target_entry is not None
            and target_entry["status"] == "ambiguous"
            and target_entry.get("abstain") is True
            and "value" not in target_entry
        )
        invented = bool(
            target_entry is not None
            and (
                not target_entry.get("abstain")
                or "value" in target_entry
                or target_entry["status"] not in {"ambiguous", "invalid"}
            )
        )
        # Also ensure no ambiguous entry carries a value anywhere in the audit.
        invented = invented or any(entry.get("abstain") and "value" in entry for entry in entries)
        abstentions += int(abstained)
        invented_values += int(invented)

        if len(pairs) < 8:
            pairs.append(
                {
                    "pair_id": pair_index,
                    "record_id": record_id,
                    "call_id": call_id,
                    "tool": tool_name,
                    "path": target_path,
                    "source_distinct": source_distinct,
                    "collapsed_in_arrow_parquet": collapsed,
                    "audit_entry": target_entry,
                    "abstained": abstained,
                    "invented_value": invented,
                }
            )

    report = {
        "pairs": 100,
        "source_distinct_pairs": source_distinct_pairs,
        "valid_schema_pairs": valid_schema_pairs,
        "collapsed_pairs": collapsed_pairs,
        "abstentions": abstentions,
        "invented_values": invented_values,
        "arrow_schema_fields": len(arrow_type),
        "samples": pairs,
        "pinned_versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
        },
    }
    report_path = ROOT / "reports" / "ambiguity.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "pairs": report["pairs"],
                "collapsed_pairs": collapsed_pairs,
                "abstentions": abstentions,
                "invented_values": invented_values,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
