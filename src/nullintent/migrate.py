"""Lossless migration to Hugging Face Datasets ``Json()`` features + sidecar."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import datasets
import jsonschema
from datasets import Dataset, Features, Json, List, Value

from .jsonutil import join_pointer, json_equal, presence_signature


def conversation_features() -> Features:
    """Fixed conversation schema with ``Json()`` for arbitrary tool arguments."""
    return Features(
        {
            "id": Value("string"),
            "scenario": Value("string"),
            "messages": List(
                {
                    "role": Value("string"),
                    "content": Value("string"),
                    "tool_calls": List(
                        {
                            "id": Value("string"),
                            "type": Value("string"),
                            "function": {
                                "name": Value("string"),
                                "arguments": Json(),
                            },
                        }
                    ),
                    "tool_call_id": Value("string"),
                    "name": Value("string"),
                }
            ),
        }
    )


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:
        with path.open("rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


def validate_record_arguments(
    record: dict[str, Any], schemas: dict[str, dict[str, Any]] | None
) -> None:
    if not schemas:
        return
    for message in record.get("messages", []):
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            name = function.get("name")
            if name not in schemas:
                raise jsonschema.ValidationError(f"Unknown tool schema: {name}")
            jsonschema.validate(instance=function.get("arguments"), schema=schemas[name])


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate_jsonl(
    input_path: Path,
    output_parquet: Path,
    *,
    schemas: dict[str, dict[str, Any]] | None = None,
    cache_dir: Path | None = None,
    writer_batch_size: int = 100,
    validate: bool = True,
) -> dict[str, Any]:
    """Stream JSONL through Datasets ``Json()`` features and write Parquet."""
    datasets.disable_progress_bars()
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        cache_dir = output_parquet.parent / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Include input content in the Datasets cache fingerprint so a reused
    # cache directory can never serve a different input file.
    fingerprint = hashlib.sha256(
        f"{_file_sha256(input_path)}:{writer_batch_size}:{validate}".encode()
    ).hexdigest()

    def generator() -> Iterator[dict[str, Any]]:
        for record in iter_jsonl(input_path):
            if validate:
                validate_record_arguments(record, schemas)
            yield record

    dataset = Dataset.from_generator(
        generator,
        features=conversation_features(),
        cache_dir=str(cache_dir),
        writer_batch_size=writer_batch_size,
        fingerprint=fingerprint,
    )
    dataset.to_parquet(str(output_parquet))
    reloaded = Dataset.from_parquet(str(output_parquet))
    return {
        "dataset": dataset,
        "reloaded": reloaded,
        "source_records": len(dataset),
        "parquet_bytes": output_parquet.stat().st_size,
        "features": str(reloaded.features),
    }


def compare_exact_records(
    source_records: list[dict[str, Any]],
    reloaded_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check full-record strict semantic and field-presence equality."""
    if len(source_records) != len(reloaded_records):
        return {
            "records": len(source_records),
            "reloaded_records": len(reloaded_records),
            "semantic_mismatches": abs(len(source_records) - len(reloaded_records)) + 1,
            "presence_mismatches": abs(len(source_records) - len(reloaded_records)) + 1,
            "mismatched_record_ids": [],
        }
    semantic_mismatches = 0
    presence_mismatches = 0
    mismatched_ids: list[str] = []
    for source, reloaded in zip(source_records, reloaded_records, strict=True):
        semantic_bad = not json_equal(source, reloaded)
        presence_bad = presence_signature(source) != presence_signature(reloaded)
        if semantic_bad:
            semantic_mismatches += 1
        if presence_bad:
            presence_mismatches += 1
        if semantic_bad or presence_bad:
            mismatched_ids.append(str(source.get("id")))
    return {
        "records": len(source_records),
        "reloaded_records": len(reloaded_records),
        "semantic_mismatches": semantic_mismatches,
        "presence_mismatches": presence_mismatches,
        "mismatched_record_ids": mismatched_ids[:20],
    }


def extract_present_paths(arguments: Any) -> list[str]:
    """Sorted JSON Pointers for every object key present in arguments."""
    paths: set[str] = set()

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = join_pointer(path, key)
                paths.add(child_path)
                walk(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, join_pointer(path, index))

    walk(arguments, "")
    return sorted(paths)


def apply_presence_sidecar(stored_arguments: Any, present_paths: list[str]) -> Any:
    """Reconstruct source arguments from Arrow-inferred values + presence paths."""
    present = set(present_paths)

    def walk(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, child in value.items():
                child_path = join_pointer(path, key)
                if child_path in present:
                    result[key] = walk(child, child_path)
            return result
        if isinstance(value, list):
            return [walk(child, join_pointer(path, index)) for index, child in enumerate(value)]
        return value

    return walk(stored_arguments, "")


def _sidecar_entry(record_id: Any, call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function", {})
    return {
        "record_id": record_id,
        "call_id": call.get("id"),
        "tool": function.get("name"),
        "present": extract_present_paths(function.get("arguments")),
    }


def iter_sidecar_entries(records: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for record in records:
        for message in record.get("messages", []):
            for call in message.get("tool_calls") or []:
                yield _sidecar_entry(record.get("id"), call)


def sidecar_bytes(records: list[dict[str, Any]]) -> tuple[bytes, int]:
    lines = [
        json.dumps(entry, sort_keys=True, separators=(",", ":"))
        for entry in iter_sidecar_entries(records)
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    return compressed, len(lines)


def write_sidecar(records: list[dict[str, Any]], path: Path) -> int:
    lines = [
        json.dumps(entry, sort_keys=True, separators=(",", ":"))
        for entry in iter_sidecar_entries(records)
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".gz"):
        path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    else:
        path.write_bytes(raw)
    return len(lines)


def read_sidecar(path: Path) -> dict[tuple[str, str], list[str]]:
    if str(path).endswith(".gz"):
        data = gzip.open(path, "rt", encoding="utf-8").read().splitlines()
    else:
        data = path.read_text(encoding="utf-8").splitlines()
    out: dict[tuple[str, str], list[str]] = {}
    for line in data:
        if not line.strip():
            continue
        entry = json.loads(line)
        out[(str(entry["record_id"]), str(entry["call_id"]))] = entry["present"]
    return out


def verify_sidecar_exact(
    source_records: list[dict[str, Any]],
    arrow_stored_args: list[dict[str, Any]],
    sidecar_entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exact per-call check that fixed-Arrow + presence sidecar restores source."""
    if sidecar_entries is None:
        sidecar_entries = list(iter_sidecar_entries(source_records))
    source_args_list: list[dict[str, Any]] = []
    for record in source_records:
        for message in record.get("messages", []):
            for call in message.get("tool_calls") or []:
                source_args_list.append(call["function"]["arguments"])
    if len(source_args_list) != len(arrow_stored_args) or len(sidecar_entries) != len(
        source_args_list
    ):
        return {"calls": len(source_args_list), "mismatches": 1}
    mismatches = 0
    for source_args, stored_args, entry in zip(
        source_args_list, arrow_stored_args, sidecar_entries, strict=True
    ):
        restored = apply_presence_sidecar(stored_args, entry["present"])
        if not json_equal(source_args, restored):
            mismatches += 1
    return {"calls": len(source_args_list), "mismatches": mismatches}


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".gz"):
        raw = (
            "\n".join(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) for record in records
            )
            + "\n"
        ).encode("utf-8")
        path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    else:
        with path.open("wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
