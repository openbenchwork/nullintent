#!/usr/bin/env python3
"""Check the pre-registered NullIntent gate and emit reports/gate.json."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIXTURE_PATH = ROOT / "fixtures" / "conversations.jsonl.gz"
SCHEMAS_PATH = ROOT / "fixtures" / "schemas.json"
TRL_UTILS_PATH = ROOT / ".runtime" / "trl" / "trl" / "trainer" / "utils.py"

EXPECTED_TRL_VERSION = "1.20.0"
EXPECTED_TRL_UTILS_SHA256 = "2f0ba23387fe96cb60b165479bab49e32976c761be0dbbec08ee7d045444d77f"


def _load(name: str) -> dict[str, Any]:
    path = REPORTS / name
    if not path.exists():
        raise FileNotFoundError(f"Missing report {path}; run `make gate` to generate evidence.")
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    fixtures = _load("fixtures.json")
    baseline = _load("baseline.json")
    comparison = _load("comparison.json")
    migration = _load("migration.json")
    ambiguity = _load("ambiguity.json")

    fixture_exists = FIXTURE_PATH.exists()
    actual_fixture_bytes = FIXTURE_PATH.stat().st_size if fixture_exists else -1
    actual_fixture_sha = _sha256_file(FIXTURE_PATH) if fixture_exists else ""
    actual_fixture_lines = -1
    if fixture_exists:
        with gzip.open(FIXTURE_PATH, "rt", encoding="utf-8") as handle:
            actual_fixture_lines = sum(1 for line in handle if line.strip())

    actual_schemas = (
        len(json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))) if SCHEMAS_PATH.exists() else -1
    )
    fixture_file_consistent = (
        fixture_exists
        and actual_fixture_bytes == fixtures.get("compressed_fixture_bytes")
        and actual_fixture_sha == fixtures.get("fixture_sha256")
        and actual_fixture_lines == fixtures.get("rows")
        and actual_schemas == fixtures.get("schemas")
    )
    categories = fixtures.get("categories", {})
    required_categories = [
        "optional_nullable_fields",
        "nested_objects",
        "arrays",
        "heterogeneous_arg_sets",
        "explicit_null_tool_calls",
        "absent_optional_tool_calls",
    ]
    categories_populated = all(int(categories.get(key, 0)) > 0 for key in required_categories)
    s1_pass = bool(
        fixtures.get("rows") == 1200
        and fixtures.get("schemas") == 12
        and int(fixtures.get("compressed_fixture_bytes", 10**12)) <= 5 * 1024 * 1024
        and categories_populated
        and fixture_file_consistent
    )

    trl_file_present = TRL_UTILS_PATH.exists()
    actual_trl_sha = _sha256_file(TRL_UTILS_PATH) if trl_file_present else ""
    trl_info = baseline.get("trl", {})
    trl_source_ok = bool(
        trl_file_present
        and actual_trl_sha == EXPECTED_TRL_UTILS_SHA256
        and trl_info.get("trl_utils_sha256") == actual_trl_sha
        and trl_info.get("trl_version") == EXPECTED_TRL_VERSION
    )
    inserted_nulls = int(baseline.get("inserted_nulls", 0))
    removed_explicit_nulls = int(baseline.get("removed_explicit_nulls", 0))
    s2_pass = bool(inserted_nulls >= 100 and removed_explicit_nulls >= 100 and trl_source_ok)

    altered_records = int(comparison.get("altered_records", 0))
    unchanged_records = int(comparison.get("unchanged_records", 0))
    altered_paths_total = int(comparison.get("altered_paths_total", 0))
    altered_paths_detected = int(comparison.get("altered_paths_detected", 0))
    computed_path_recall = (
        altered_paths_detected / altered_paths_total if altered_paths_total > 0 else 0.0
    )
    false_positives = int(comparison.get("false_positives", 0))
    s3_pass = bool(
        altered_records == 300
        and unchanged_records == 300
        and altered_paths_total > 0
        and altered_paths_detected == altered_paths_total
        and computed_path_recall == 1.0
        and false_positives == 0
    )

    semantic_mismatches = int(migration.get("semantic_mismatches", 0))
    presence_mismatches = int(migration.get("presence_mismatches", 0))
    migration_records = int(migration.get("records", 0))
    uses_json_feature = bool(migration.get("uses_json_feature", False))
    s4_pass = bool(
        migration_records == 1200
        and semantic_mismatches == 0
        and presence_mismatches == 0
        and uses_json_feature
        and "Json(" in str(migration.get("features", ""))
    )

    ambiguity_pairs = int(ambiguity.get("pairs", 0))
    collapsed_pairs = int(ambiguity.get("collapsed_pairs", 0))
    abstentions = int(ambiguity.get("abstentions", 0))
    invented_values = int(ambiguity.get("invented_values", 0))
    s5_pass = bool(
        ambiguity_pairs == 100
        and collapsed_pairs == 100
        and abstentions == 100
        and invented_values == 0
    )

    criteria = [
        {
            "id": "S1",
            "description": (
                "1,200 synthetic agent conversations / 12 tool schemas "
                "(optional nullable fields, nested objects, arrays, heterogeneous arg sets); "
                "compressed fixtures <=5 MiB."
            ),
            "threshold": (
                "rows==1200; schemas==12; compressed_fixture_bytes<=5242880; "
                f"categories>0 for {required_categories}; fixture file matches report"
            ),
            "observed": {
                "rows": fixtures.get("rows"),
                "schemas": fixtures.get("schemas"),
                "compressed_fixture_bytes": fixtures.get("compressed_fixture_bytes"),
                "actual_fixture_bytes": actual_fixture_bytes,
                "actual_fixture_lines": actual_fixture_lines,
                "categories": categories,
                "fixture_file_consistent": fixture_file_consistent,
            },
            "passed": s1_pass,
        },
        {
            "id": "S2",
            "description": (
                ">=100 absent-to-null changes via ordinary Arrow struct inference and "
                ">=100 intentional-null deletions via TRL's actual cleanup utility."
            ),
            "threshold": (
                "inserted_nulls>=100; removed_explicit_nulls>=100; TRL 1.20.0 source hash verified"
            ),
            "observed": {
                "inserted_nulls": inserted_nulls,
                "removed_explicit_nulls": removed_explicit_nulls,
                "explicit_null_keys_in_source": baseline.get("explicit_null_keys_in_source"),
                "nulls_remaining_after_trl": baseline.get("nulls_remaining_after_trl"),
                "trl_version": trl_info.get("trl_version"),
                "trl_utils_sha256": trl_info.get("trl_utils_sha256"),
                "trl_utils_sha256_matches_pinned": bool(
                    trl_info.get("trl_utils_sha256") == expected_sha()
                ),
                "trl_source_ok": trl_source_ok,
            },
            "passed": s2_pass,
        },
        {
            "id": "S3",
            "description": (
                "Detect every changed argument path across 300 deliberately altered records; "
                "0 false positives across 300 unchanged records."
            ),
            "threshold": (
                "altered_records==300; unchanged_records==300; "
                "altered_paths_detected==altered_paths_total (path_recall==1.0); false_positives==0"
            ),
            "observed": {
                "altered_records": altered_records,
                "unchanged_records": unchanged_records,
                "altered_paths_total": altered_paths_total,
                "altered_paths_detected": altered_paths_detected,
                "path_recall": computed_path_recall,
                "false_positives": false_positives,
                "kind_counts": comparison.get("kind_counts"),
            },
            "passed": s3_pass,
        },
        {
            "id": "S4",
            "description": (
                "Preserve all 1,200 records semantically through JSONL -> Datasets Json() -> "
                "Parquet -> reload including exact field-presence distinctions; "
                "semantic_mismatches==0, presence_mismatches==0."
            ),
            "threshold": (
                "records==1200; semantic_mismatches==0; presence_mismatches==0; "
                "Datasets Json() feature present on reloaded Parquet"
            ),
            "observed": {
                "records": migration_records,
                "reloaded_records": migration.get("reloaded_records"),
                "semantic_mismatches": semantic_mismatches,
                "presence_mismatches": presence_mismatches,
                "uses_json_feature": uses_json_feature,
                "features": migration.get("features"),
                "fixed_arrow_sidecar": migration.get("fixed_arrow_sidecar"),
            },
            "passed": s4_pass,
        },
        {
            "id": "S5",
            "description": (
                "Correctly abstain on all 100 ambiguous archive-only pairs; "
                "abstentions==100, invented_values==0."
            ),
            "threshold": ("pairs==100; collapsed_pairs==100; abstentions==100; invented_values==0"),
            "observed": {
                "pairs": ambiguity_pairs,
                "collapsed_pairs": collapsed_pairs,
                "abstentions": abstentions,
                "invented_values": invented_values,
            },
            "passed": s5_pass,
        },
    ]

    kill_criteria = [
        {
            "id": "K1",
            "description": "Either baseline corruption mechanism is absent.",
            "observed": {
                "inserted_nulls": inserted_nulls,
                "removed_explicit_nulls": removed_explicit_nulls,
            },
            "triggered": inserted_nulls < 100 or removed_explicit_nulls < 100,
        },
        {
            "id": "K2",
            "description": "Any migrated record changes meaning.",
            "observed": {
                "semantic_mismatches": semantic_mismatches,
                "presence_mismatches": presence_mismatches,
            },
            "triggered": semantic_mismatches > 0 or presence_mismatches > 0,
        },
        {
            "id": "K3",
            "description": "Any unchanged control is flagged.",
            "observed": {"false_positives": false_positives},
            "triggered": false_positives > 0,
        },
        {
            "id": "K4",
            "description": "Archive-only recovery invents an original field value.",
            "observed": {"invented_values": invented_values},
            "triggered": invented_values > 0,
        },
    ]

    all_success_passed = all(item["passed"] for item in criteria)
    kill_triggered = any(item["triggered"] for item in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)

    gate = {
        "criteria_source": "proposals/batch-07-selected.md#nullintent (copied to GATE.md)",
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "pinned_versions": {
            "datasets": "4.8.3",
            "pyarrow": "27.0.0",
            "trl": EXPECTED_TRL_VERSION,
            "python": "3.12",
        },
    }
    output = REPORTS / "gate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "gate_passed": gate_passed,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "criteria": {item["id"]: item["passed"] for item in criteria},
        "kills": {item["id"]: item["triggered"] for item in kill_criteria},
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if gate_passed else 1


def expected_sha() -> str:
    return EXPECTED_TRL_UTILS_SHA256


if __name__ == "__main__":
    sys.exit(main())
