from __future__ import annotations

from pathlib import Path

import pytest
from datasets import Dataset

from nullintent.archive_only import audit_archive_file, audit_arguments, summarize_audit
from nullintent.migrate import conversation_features


def test_archive_only_abstains_on_optional_nullable_null(schemas: dict) -> None:
    entries = audit_arguments(
        {"record_id": "r1", "expiry": None}, schemas["update_record"], "/arguments"
    )
    expiry = next(e for e in entries if e["path"] == "/arguments/expiry")
    assert expiry["status"] == "ambiguous"
    assert expiry["abstain"] is True
    assert "value" not in expiry
    assert summarize_audit(entries)["ambiguous_entries_with_values"] == 0


def test_archive_only_resolves_required_nullable_and_observed_scalars() -> None:
    schema = {
        "type": "object",
        "properties": {
            "required_n": {"type": ["string", "null"]},
            "name": {"type": "string"},
            "opt": {"type": ["string", "null"]},
        },
        "required": ["required_n", "name"],
        "additionalProperties": False,
    }
    entries = audit_arguments({"required_n": None, "name": "x", "opt": None}, schema, "/arguments")
    by_path = {entry["path"]: entry for entry in entries}
    assert by_path["/arguments/required_n"]["status"] == "present_null"
    assert by_path["/arguments/required_n"]["abstain"] is False
    assert by_path["/arguments/name"]["status"] == "present"
    assert by_path["/arguments/name"]["value"] == "x"
    assert by_path["/arguments/opt"]["status"] == "ambiguous"
    assert by_path["/arguments/opt"]["abstain"] is True


def test_archive_only_abstains_in_nested_objects_and_array_items(schemas: dict) -> None:
    entries = audit_arguments(
        {
            "title": "t",
            "requester": "r",
            "ticket_context": {"channel": "web", "parent_id": None},
            "watchers": [{"email": "a@example.test", "name": None}],
        },
        schemas["create_ticket"],
        "/arguments",
    )
    by_path = {entry["path"]: entry for entry in entries}
    for path in [
        "/arguments/ticket_context/parent_id",
        "/arguments/watchers/0/name",
    ]:
        assert by_path[path]["status"] == "ambiguous"
        assert by_path[path]["abstain"] is True
        assert "value" not in by_path[path]


def test_archive_only_invalid_required_null_is_not_resolved() -> None:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    entries = audit_arguments({"name": None}, schema, "/arguments")
    name = next(entry for entry in entries if entry["path"] == "/arguments/name")
    assert name["status"] == "invalid"
    assert name["abstain"] is True
    assert "value" not in name


@pytest.mark.live
def test_archive_only_audit_parquet_file(tmp_path: Path, records: list[dict]) -> None:
    record = records[0]
    parquet_path = tmp_path / "archive_json.parquet"
    dataset = Dataset.from_list([record], features=conversation_features())
    dataset.to_parquet(str(parquet_path))
    report = audit_archive_file(parquet_path, {})
    assert report["records"] == 1
    # With no schemas, every call is skipped but records/calls are still counted.
    assert report["calls"] == len(record["messages"][1]["tool_calls"])
    assert report["skipped_unknown_tools"] == report["calls"]
