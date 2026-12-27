"""Archive-only schema-aware audit that abstains on indistinguishable nulls."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets import Dataset

from .jsonutil import join_pointer


def _schema_kinds(schema: dict[str, Any]) -> set[str]:
    kinds = schema.get("type")
    if kinds is None:
        return set()
    if isinstance(kinds, list):
        return set(kinds)
    return {kinds}


def _entry(path: str, status: str, *, abstain: bool, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": path, "status": status, "abstain": abstain}
    entry.update(extra)
    return entry


def audit_arguments(
    arguments: dict[str, Any],
    schema: dict[str, Any],
    base_path: str = "/arguments",
) -> list[dict[str, Any]]:
    """Audit a stored arguments object against a tool JSON Schema.

    A stored null in an optional nullable field is marked ambiguous: after
    Arrow struct inference it may represent an originally absent field or an
    intentional explicit null. No value is emitted for ambiguous entries.
    """
    entries: list[dict[str, Any]] = []

    def walk_node(value: Any, node_schema: dict[str, Any], path: str, *, required: bool) -> None:
        kinds = _schema_kinds(node_schema)
        nullable = "null" in kinds
        if value is None:
            if nullable and required:
                entries.append(_entry(path, "present_null", abstain=False, value=None))
            elif nullable and not required:
                entries.append(
                    _entry(
                        path,
                        "ambiguous",
                        abstain=True,
                        reason=(
                            "optional nullable field stored as null: cannot distinguish "
                            "an originally absent key from an intentional explicit null"
                        ),
                    )
                )
            elif required:
                entries.append(
                    _entry(
                        path,
                        "invalid",
                        abstain=True,
                        reason="required non-nullable field stored as null",
                    )
                )
            else:
                entries.append(
                    _entry(
                        path,
                        "ambiguous",
                        abstain=True,
                        reason=(
                            "optional non-nullable field stored as null: absent or "
                            "invalid archive value"
                        ),
                    )
                )
            return

        if "object" in kinds and isinstance(value, dict):
            entries.append(_entry(path, "present", abstain=False))
            walk_object(value, node_schema, path)
            return

        if "array" in kinds and isinstance(value, list):
            entries.append(_entry(path, "present", abstain=False))
            items_schema = node_schema.get("items", {})
            for index, item in enumerate(value):
                walk_node(
                    item,
                    items_schema,
                    join_pointer(path, index),
                    required=True,
                )
            return

        entries.append(_entry(path, "present", abstain=False, value=value))

    def walk_object(obj: dict[str, Any], obj_schema: dict[str, Any], path: str) -> None:
        properties = obj_schema.get("properties", {})
        required = set(obj_schema.get("required", []))
        for name in sorted(set(properties) | set(obj.keys())):
            child_path = join_pointer(path, name)
            if name not in properties:
                entries.append(
                    _entry(
                        child_path,
                        "ambiguous",
                        abstain=True,
                        reason="field is not declared in the tool schema",
                    )
                )
                continue
            if name not in obj:
                if name in required:
                    entries.append(
                        _entry(
                            child_path,
                            "invalid",
                            abstain=True,
                            reason="required field absent from stored arguments",
                        )
                    )
                else:
                    entries.append(_entry(child_path, "absent", abstain=False))
                continue
            walk_node(obj[name], properties[name], child_path, required=name in required)

    if not isinstance(arguments, dict):
        entries.append(
            _entry(
                base_path,
                "ambiguous",
                abstain=True,
                reason="stored arguments value is not an object",
            )
        )
    else:
        walk_object(arguments, schema, base_path)
    return entries


def summarize_audit(entries: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    invented = [
        entry
        for entry in entries
        if entry.get("abstain")
        and ("value" in entry or entry["status"] not in {"ambiguous", "invalid"})
    ]
    return {
        "entries": len(entries),
        "status_counts": counts,
        "abstentions": sum(1 for e in entries if e.get("abstain")),
        "ambiguous_entries_with_values": len(invented),
    }


def _iter_record_calls(
    record: dict[str, Any],
) -> Iterator[tuple[str, str, str | None, dict[str, Any], str]]:
    for message_index, message in enumerate(record.get("messages", [])):
        for call_index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {})
            base = f"/messages/{message_index}/tool_calls/{call_index}/function/arguments"
            yield (
                str(record.get("id")),
                str(call.get("id")),
                function.get("name"),
                function.get("arguments"),
                base,
            )


def audit_archive_file(
    parquet_path: Path,
    schemas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit every tool call in a Parquet archive, returning diagnostics."""
    import datasets

    datasets.disable_progress_bars()
    dataset = Dataset.from_parquet(str(parquet_path))
    total_entries = 0
    status_counts: dict[str, int] = {}
    ambiguous: list[dict[str, Any]] = []
    records = 0
    calls = 0
    skipped_unknown_tools = 0
    for record in dataset:
        records += 1
        for record_id, call_id, tool_name, arguments, base in _iter_record_calls(record):
            calls += 1
            if tool_name not in schemas:
                skipped_unknown_tools += 1
                continue
            entries = audit_arguments(arguments, schemas[tool_name], base)
            total_entries += len(entries)
            for entry in entries:
                status_counts[entry["status"]] = status_counts.get(entry["status"], 0) + 1
                if entry.get("abstain"):
                    ambiguous.append(
                        {
                            "record_id": record_id,
                            "call_id": call_id,
                            "tool": tool_name,
                            **entry,
                        }
                    )
    return {
        "records": records,
        "calls": calls,
        "skipped_unknown_tools": skipped_unknown_tools,
        "entries": total_entries,
        "status_counts": status_counts,
        "ambiguous_count": len(ambiguous),
        "ambiguous": ambiguous,
    }
