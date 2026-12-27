"""Record-level comparison between source JSONL and archived Parquet records."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from .jsonutil import MISSING, diff_values


def iter_record_calls(record: dict[str, Any]) -> Iterator[tuple[tuple[int, int], str, str, Any]]:
    """Yield ((message_index, call_index), pointer_base, tool_name, arguments)."""
    messages = record.get("messages", [])
    if not isinstance(messages, list):
        return
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call_index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            function = call.get("function", {})
            if not isinstance(function, dict):
                function = {}
            base = f"/messages/{message_index}/tool_calls/{call_index}/function/arguments"
            args = function.get("arguments", MISSING)
            yield (message_index, call_index), base, str(function.get("name", "")), args


def compare_record(source: dict[str, Any], archive: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every changed argument path between one source/archive pair."""
    source_calls = {key: (base, args) for key, base, _name, args in iter_record_calls(source)}
    archive_calls = {key: (base, args) for key, base, _name, args in iter_record_calls(archive)}
    changes: list[dict[str, Any]] = []
    for key in sorted(set(source_calls) | set(archive_calls)):
        if key in source_calls and key in archive_calls:
            base, source_args = source_calls[key]
            _archive_base, archive_args = archive_calls[key]
            changes.extend(diff_values(source_args, archive_args, base))
        elif key in source_calls:
            base, source_args = source_calls[key]
            changes.extend(
                diff_values(
                    source_args,
                    MISSING,
                    base,
                    source_present=True,
                    archive_present=False,
                )
            )
        else:
            base, archive_args = archive_calls[key]
            changes.extend(
                diff_values(
                    MISSING,
                    archive_args,
                    base,
                    source_present=False,
                    archive_present=True,
                )
            )
    return changes


def compare_record_streams(
    source_records: Iterable[dict[str, Any]],
    archive_records: Iterable[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    """Yield per-record diagnostics in order; strict on record counts."""
    source_iter = iter(source_records)
    archive_iter = iter(archive_records)
    index = 0
    while True:
        try:
            source = next(source_iter)
        except StopIteration:
            source = MISSING
        try:
            archive = next(archive_iter)
        except StopIteration:
            archive = MISSING
        if source is MISSING and archive is MISSING:
            return
        if source is MISSING or archive is MISSING:
            raise ValueError("source and archive record counts differ")
        changes = compare_record(source, archive)
        yield {
            "index": index,
            "record_id": source.get("id"),
            "changed_paths": len(changes),
            "changes": changes,
        }
        index += 1
