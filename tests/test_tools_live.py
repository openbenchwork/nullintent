from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

from nullintent.arrow_baseline import (
    collect_absent_to_null,
    collect_missing_null_paths,
    infer_arguments_with_arrow,
    iter_tool_calls,
    load_trl_cleanup,
)
from nullintent.cli import main as cli_main
from nullintent.jsonutil import json_equal
from nullintent.migrate import (
    apply_presence_sidecar,
    compare_exact_records,
    extract_present_paths,
    iter_jsonl,
    migrate_jsonl,
    read_sidecar,
    write_jsonl,
    write_sidecar,
)
from nullintent.synthetic import DEFAULT_ROWS, DEFAULT_SEED, write_fixtures

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TRL_UTILS_SHA256 = "2f0ba23387fe96cb60b165479bab49e32976c761be0dbbec08ee7d045444d77f"


@pytest.mark.live
def test_fixture_generation_is_deterministic_and_compressed_bounded(tmp_path: Path) -> None:
    summary = write_fixtures(tmp_path, rows=DEFAULT_ROWS, seed=DEFAULT_SEED)
    regenerated = (tmp_path / "fixtures" / "conversations.jsonl.gz").read_bytes()
    checked_in = (ROOT / "fixtures" / "conversations.jsonl.gz").read_bytes()
    # Compare decompressed JSONL content so this test is independent of the
    # platform zlib version used for gzip compression.
    assert gzip.decompress(regenerated) == gzip.decompress(checked_in)
    assert summary["uncompressed_sha256"] == hashlib.sha256(gzip.decompress(checked_in)).hexdigest()
    assert summary["rows"] == 1200
    assert summary["schemas"] == 12
    assert summary["compressed_fixture_bytes"] <= 5 * 1024 * 1024
    assert summary["compressed_fixture_bytes"] == len(regenerated)
    assert hashlib.sha256(regenerated).hexdigest() == summary["fixture_sha256"]


@pytest.mark.live
def test_fixtures_validate_against_all_12_schemas(records: list[dict], schemas: dict) -> None:
    used: set[str] = set()
    calls = 0
    for record in records:
        for message in record["messages"]:
            for call in message.get("tool_calls") or []:
                name = call["function"]["name"]
                used.add(name)
                jsonschema.validate(call["function"]["arguments"], schemas[name])
                calls += 1
    assert len(records) == 1200
    assert len(schemas) == 12
    assert used == set(schemas)
    assert calls == 2000
    for record in records:
        args = record["messages"][1]["tool_calls"][0]["function"]["arguments"]
        schema = schemas[record["messages"][1]["tool_calls"][0]["function"]["name"]]
        required = set(schema["required"])
        optional = set(schema["properties"]) - required
        assert any(key not in args for key in optional)
        assert any(value is None for value in args.values())


@pytest.mark.live
def test_trl_cleanup_loader_pins_real_source_and_behavior(project_root: Path) -> None:
    cleanup, info = load_trl_cleanup(project_root)
    assert info["trl_version"] == "1.20.0"
    assert info["trl_utils_sha256"] == EXPECTED_TRL_UTILS_SHA256
    example = {
        "a": None,
        "b": {"c": None, "d": 1},
        "items": [{"x": None, "y": 2}],
    }
    assert cleanup(example) == {"b": {"d": 1}, "items": [{"y": 2}]}


@pytest.mark.live
def test_arrow_inference_inserts_absent_fields_as_nulls(tmp_path: Path) -> None:
    stored = infer_arguments_with_arrow([{"a": 1, "nested": {"x": 2}}, {"a": None}, {}], tmp_path)
    assert stored[0] == {"a": 1, "nested": {"x": 2}}
    assert stored[1] == {"a": None, "nested": None}
    assert stored[2] == {"a": None, "nested": None}
    assert collect_absent_to_null({"a": 1, "nested": {"x": 2}}, stored[0]) == []
    assert collect_absent_to_null({"a": None}, stored[1]) == ["/nested"]
    assert collect_absent_to_null({}, stored[2]) == ["/a", "/nested"]


@pytest.mark.live
def test_baseline_mechanisms_thresholds_on_fixture_sample(
    tmp_path: Path, records: list[dict], project_root: Path
) -> None:
    cleanup, _info = load_trl_cleanup(project_root)
    sample_calls = list(iter_tool_calls(records))[:300]
    args_list = [call[3] for call in sample_calls]
    stored = infer_arguments_with_arrow(args_list, tmp_path)
    inserted = 0
    removed_explicit = 0
    for (_rid, _cid, _tool, source_args), arrow_args in zip(sample_calls, stored, strict=True):
        inserted += len(collect_absent_to_null(source_args, arrow_args))
        removed_explicit += len(collect_missing_null_paths(source_args, cleanup(arrow_args)))
    assert inserted >= 100
    assert removed_explicit >= 100


@pytest.mark.live
def test_migrate_jsonl_roundtrip_preserves_absent_and_null(
    tmp_path: Path, records: list[dict], schemas: dict
) -> None:
    subset = records[:5]
    input_path = tmp_path / "subset.jsonl.gz"
    write_jsonl(input_path, subset)
    output_path = tmp_path / "subset.parquet"
    result = migrate_jsonl(
        input_path,
        output_path,
        schemas=schemas,
        cache_dir=tmp_path / "cache",
        writer_batch_size=2,
    )
    reloaded = [dict(row) for row in result["reloaded"]]
    exact = compare_exact_records(subset, reloaded)
    assert exact["semantic_mismatches"] == 0
    assert exact["presence_mismatches"] == 0
    assert "Json(decode=True)" in result["features"]
    call = subset[0]["messages"][1]["tool_calls"][0]
    source_args = call["function"]["arguments"]
    reloaded_args = reloaded[0]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert source_args == reloaded_args
    schema = schemas[call["function"]["name"]]
    optional = set(schema["properties"]) - set(schema["required"])
    assert any(key not in source_args for key in optional)
    assert any(key not in reloaded_args for key in optional if key not in source_args)
    assert any(value is None for value in source_args.values())
    assert any(value is None for value in reloaded_args.values())


@pytest.mark.live
def test_sidecar_restores_absent_vs_null_and_nested_lists(tmp_path: Path) -> None:
    original = {
        "required": "x",
        "expiry": None,
        "nested": {"a": 1, "b": None},
        "items": [{"k": 1, "m": None}, {}],
        "empty_tags": [],
    }
    stored = infer_arguments_with_arrow([original, {"required": "y", "extra": 1}], tmp_path)[0]
    assert stored["extra"] is None
    paths = extract_present_paths(original)
    restored = apply_presence_sidecar(stored, paths)
    assert json_equal(original, restored)
    assert "expiry" in restored and restored["expiry"] is None
    assert "extra" not in restored
    assert restored["nested"] == {"a": 1, "b": None}
    sidecar_path = tmp_path / "presence.jsonl.gz"
    write_sidecar(
        [
            {
                "id": "r",
                "messages": [
                    {
                        "tool_calls": [
                            {
                                "id": "c",
                                "function": {
                                    "name": "t",
                                    "arguments": original,
                                },
                            }
                        ]
                    }
                ],
            }
        ],
        sidecar_path,
    )
    loaded = read_sidecar(sidecar_path)
    assert loaded[("r", "c")] == paths


@pytest.mark.live
def test_cli_compare_migrate_archive_only_and_fixed_arrow(
    tmp_path: Path, records: list[dict], schemas_path: Path
) -> None:
    subset = records[:6]
    source_path = tmp_path / "small.jsonl.gz"
    write_jsonl(source_path, subset)
    migrated_path = tmp_path / "migrated.parquet"
    migrate_report = tmp_path / "migrate.json"
    assert (
        cli_main(
            [
                "migrate",
                str(source_path),
                "--output",
                str(migrated_path),
                "--schemas",
                str(schemas_path),
                "--output-report",
                str(migrate_report),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
        == 0
    )
    assert json.loads(migrate_report.read_text())["records"] == 6

    compare_report = tmp_path / "compare.json"
    assert (
        cli_main(
            [
                "compare",
                str(source_path),
                str(migrated_path),
                "--output",
                str(compare_report),
            ]
        )
        == 0
    )
    comparison = json.loads(compare_report.read_text())
    assert comparison["records"] == 6
    assert comparison["changed_records"] == 0

    archive_report = tmp_path / "archive.json"
    assert (
        cli_main(
            [
                "archive-only",
                str(migrated_path),
                "--schemas",
                str(schemas_path),
                "--output",
                str(archive_report),
            ]
        )
        == 0
    )
    audit = json.loads(archive_report.read_text())
    assert audit["calls"] == sum(
        len(message.get("tool_calls") or []) for record in subset for message in record["messages"]
    )
    assert audit["ambiguous_count"] > 0

    fixed_parquet = tmp_path / "fixed.parquet"
    sidecar_path = tmp_path / "fixed.sidecar.jsonl.gz"
    fixed_report = tmp_path / "fixed.json"
    assert (
        cli_main(
            [
                "migrate",
                str(source_path),
                "--output",
                str(fixed_parquet),
                "--schemas",
                str(schemas_path),
                "--fixed-arrow",
                "--sidecar",
                str(sidecar_path),
                "--output-report",
                str(fixed_report),
            ]
        )
        == 0
    )
    assert json.loads(fixed_report.read_text())["lossless"] is False
    assert sidecar_path.exists()
    assert len(read_sidecar(sidecar_path)) == audit["calls"]


@pytest.mark.live
def test_check_gate_script_produces_passing_gate() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "check_gate.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout.strip())
    assert summary["gate_passed"] is True
    gate = json.loads((ROOT / "reports" / "gate.json").read_text())
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert all(c["passed"] for c in gate["criteria"])
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["gate_passed"] is True


@pytest.mark.live
def test_gate_reports_have_real_numeric_evidence() -> None:
    fixtures = json.loads((ROOT / "reports" / "fixtures.json").read_text())
    baseline = json.loads((ROOT / "reports" / "baseline.json").read_text())
    comparison = json.loads((ROOT / "reports" / "comparison.json").read_text())
    migration = json.loads((ROOT / "reports" / "migration.json").read_text())
    ambiguity = json.loads((ROOT / "reports" / "ambiguity.json").read_text())
    assert fixtures["rows"] == 1200
    assert fixtures["schemas"] == 12
    assert baseline["inserted_nulls"] >= 100
    assert baseline["removed_explicit_nulls"] >= 100
    assert baseline["nulls_remaining_after_trl"] == 0
    assert comparison["altered_records"] == 300
    assert comparison["altered_paths_detected"] == comparison["altered_paths_total"]
    assert comparison["false_positives"] == 0
    assert migration["records"] == 1200
    assert migration["semantic_mismatches"] == 0
    assert migration["presence_mismatches"] == 0
    assert ambiguity["pairs"] == 100
    assert ambiguity["collapsed_pairs"] == 100
    assert ambiguity["abstentions"] == 100
    assert ambiguity["invented_values"] == 0
    with gzip.open(ROOT / "fixtures" / "conversations.jsonl.gz", "rt") as handle:
        assert sum(1 for line in handle if line.strip()) == 1200
    first = next(iter_jsonl(ROOT / "fixtures" / "conversations.jsonl.gz"))
    assert first["id"] == "conv-0000"
