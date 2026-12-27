"""Baseline corruption mechanisms: ordinary Arrow inference + TRL cleanup."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import datasets
import pyarrow as pa
from datasets import Dataset

from .jsonutil import join_pointer
from .synthetic import load_fixture_records


def iter_tool_calls(records: list[dict[str, Any]]):
    """Yield (record_id, call_id, tool_name, arguments) for every tool call."""
    for record in records:
        record_id = record.get("id")
        for message in record.get("messages", []):
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                yield (
                    record_id,
                    call.get("id"),
                    function.get("name"),
                    function.get("arguments"),
                )


def _trl_utils_path(project_root: Path) -> Path:
    override = os.environ.get("NULLINTENT_TRL_UTILS")
    if override:
        return Path(override)
    return project_root / ".runtime" / "trl" / "trl" / "trainer" / "utils.py"


def load_trl_cleanup(project_root: Path):
    """Load TRL's shipped ``remove_none_values`` without importing torch.

    The exact function definition is extracted from the installed/checked-out
    TRL 1.20.0 wheel source and compiled unchanged. Only its pure-Python globals
    (Mapping, TypeVar, TListOrMapping) are supplied, avoiding TRL's unrelated
    PyTorch/Transformers trainer imports. The source hash is returned so every
    report proves which upstream implementation was executed.
    """
    utils_path = _trl_utils_path(project_root)
    if not utils_path.exists():
        raise FileNotFoundError(
            f"TRL utils source not found at {utils_path}. "
            "Run `make install-trl` (uv pip install --no-deps --target "
            ".runtime/trl trl==1.20.0)."
        )
    source_bytes = utils_path.read_bytes()
    source_text = source_bytes.decode("utf-8")
    tree = ast.parse(source_text, filename=str(utils_path))
    func_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "remove_none_values"
    ]
    if len(func_nodes) != 1:
        raise RuntimeError(
            f"Expected exactly one remove_none_values in {utils_path}, found {len(func_nodes)}"
        )
    func_node = func_nodes[0]
    segment = ast.get_source_segment(source_text, func_node) or ""
    type_var = TypeVar("TListOrMapping", list, Mapping)
    namespace: dict[str, Any] = {
        "Mapping": Mapping,
        "TypeVar": TypeVar,
        "TListOrMapping": type_var,
    }
    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(utils_path), "exec"), namespace)
    cleanup = namespace["remove_none_values"]

    # Read the installed distribution version from wheel metadata when present.
    version = "unknown"
    dist_info = utils_path.parents[2] / "trl-1.20.0.dist-info" / "METADATA"
    if dist_info.exists():
        match = re.search(r"^Version:\s*(\S+)", dist_info.read_text(encoding="utf-8"), re.MULTILINE)
        if match:
            version = match.group(1)
    info = {
        "trl_version": version,
        "trl_utils_path": str(utils_path.relative_to(project_root))
        if utils_path.is_relative_to(project_root)
        else str(utils_path),
        "trl_utils_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "remove_none_values_sha256": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
        "function_line_count": len(segment.splitlines()),
    }
    return cleanup, info


def infer_arguments_with_arrow(
    arguments_list: list[dict[str, Any]],
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Pass tool arguments through ordinary HF Datasets/Arrow inference.

    No explicit feature schema is given, so Arrow infers the union of struct
    fields across all rows. Missing keys therefore become present nulls after
    Parquet write/reload.
    """
    rows = [
        {"call_index": index, "arguments": arguments}
        for index, arguments in enumerate(arguments_list)
    ]
    datasets.disable_progress_bars()
    dataset = Dataset.from_list(rows)
    work_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = work_dir / "ordinary_arrow_arguments.parquet"
    dataset.to_parquet(str(parquet_path))
    reloaded = Dataset.from_parquet(str(parquet_path))
    return list(reloaded["arguments"])


def arrow_arguments_type(arguments_list: list[dict[str, Any]]) -> pa.DataType:
    """Ordinary PyArrow struct type inferred from all argument dictionaries."""
    return pa.array(arguments_list).type


def roundtrip_with_fixed_arrow_schema(
    arguments: dict[str, Any],
    arrow_type: pa.DataType,
    work_dir: Path,
    stem: str,
) -> dict[str, Any]:
    """Serialize one record with an existing inferred Arrow struct schema."""
    schema = pa.schema([pa.field("arguments", arrow_type)])
    table = pa.Table.from_pylist([{"arguments": arguments}], schema=schema)
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / f"{stem}.parquet"
    import pyarrow.parquet as pq

    pq.write_table(table, path)
    loaded = pq.read_table(path, schema=schema)
    return loaded.to_pylist()[0]["arguments"]


def collect_absent_to_null(source: Any, stored: Any) -> list[str]:
    """Argument paths absent in source but present as null after inference."""
    out: list[str] = []

    def walk(s: Any, a: Any, path: str) -> None:
        if isinstance(s, dict) and isinstance(a, dict):
            for key, value in s.items():
                if key in a:
                    walk(value, a[key], join_pointer(path, key))
            for key, value in a.items():
                if key not in s and value is None:
                    out.append(join_pointer(path, key))
        elif isinstance(s, list) and isinstance(a, list):
            for index, (left, right) in enumerate(zip(s, a, strict=False)):
                walk(left, right, join_pointer(path, index))

    walk(source, stored, "")
    return out


def collect_missing_null_paths(source: Any, cleaned: Any) -> list[str]:
    """Paths holding explicit null in source that are absent in cleaned."""
    out: list[str] = []

    def walk(s: Any, c: Any, path: str) -> None:
        if isinstance(s, dict) and isinstance(c, dict):
            for key, value in s.items():
                child_path = join_pointer(path, key)
                if value is None:
                    if key not in c:
                        out.append(child_path)
                elif isinstance(value, dict):
                    if key in c and isinstance(c[key], dict):
                        walk(value, c[key], child_path)
                elif isinstance(value, list):
                    if key in c and isinstance(c[key], list):
                        walk(value, c[key], child_path)
        elif isinstance(s, list) and isinstance(c, list):
            for index, (left, right) in enumerate(zip(s, c, strict=False)):
                walk(left, right, join_pointer(path, index))

    walk(source, cleaned, "")
    return out


def _count_dict_nulls(value: Any) -> int:
    if isinstance(value, dict):
        return sum((1 if child is None else _count_dict_nulls(child)) for child in value.values())
    if isinstance(value, list):
        return sum(_count_dict_nulls(child) for child in value)
    return 0


def run_baseline(project_root: Path) -> dict[str, Any]:
    """Execute both real baseline corruption mechanisms on all fixtures."""
    work_dir = project_root / ".runtime" / "baseline"
    records = load_fixture_records(project_root)
    calls = list(iter_tool_calls(records))
    arguments_list = [call[3] for call in calls]
    stored_arguments = infer_arguments_with_arrow(arguments_list, work_dir)

    cleanup, trl_info = load_trl_cleanup(project_root)

    inserted_total = 0
    removed_explicit_total = 0
    explicit_null_total = 0
    nulls_remaining_after_trl = 0
    records_with_inserted: set[str] = set()
    records_with_removed: set[str] = set()
    inserted_samples: list[dict[str, Any]] = []
    removed_samples: list[dict[str, Any]] = []

    for (record_id, call_id, tool_name, source_args), arrow_args in zip(
        calls, stored_arguments, strict=True
    ):
        inserted = collect_absent_to_null(source_args, arrow_args)
        inserted_total += len(inserted)
        if inserted:
            records_with_inserted.add(str(record_id))
            if len(inserted_samples) < 5:
                inserted_samples.append(
                    {
                        "record_id": record_id,
                        "call_id": call_id,
                        "tool": tool_name,
                        "pointer": inserted[0],
                        "inserted_paths": len(inserted),
                    }
                )

        cleaned = cleanup(arrow_args)
        remaining = _count_dict_nulls(cleaned)
        nulls_remaining_after_trl += remaining
        missing_explicit = collect_missing_null_paths(source_args, cleaned)
        removed_explicit_total += len(missing_explicit)
        explicit_null_total += _count_dict_nulls(source_args)
        if missing_explicit:
            records_with_removed.add(str(record_id))
            if len(removed_samples) < 5:
                removed_samples.append(
                    {
                        "record_id": record_id,
                        "call_id": call_id,
                        "tool": tool_name,
                        "pointer": missing_explicit[0],
                        "removed_paths": len(missing_explicit),
                    }
                )

    return {
        "records": len(records),
        "tool_calls": len(calls),
        "inserted_nulls": inserted_total,
        "removed_explicit_nulls": removed_explicit_total,
        "explicit_null_keys_in_source": explicit_null_total,
        "nulls_remaining_after_trl": nulls_remaining_after_trl,
        "records_with_inserted_nulls": len(records_with_inserted),
        "records_with_removed_explicit_nulls": len(records_with_removed),
        "arrow_mechanism": {
            "description": "ordinary HF Datasets from_list Arrow struct inference + Parquet reload",
            "tool_calls": len(calls),
            "inserted_nulls": inserted_total,
            "records_with_inserted_nulls": len(records_with_inserted),
            "samples": inserted_samples,
        },
        "trl_cleanup_mechanism": {
            "description": "TRL remove_none_values applied to Arrow-loaded arguments",
            "tool_calls": len(calls),
            "removed_explicit_nulls": removed_explicit_total,
            "nulls_remaining_after_trl": nulls_remaining_after_trl,
            "records_with_removed_explicit_nulls": len(records_with_removed),
            "samples": removed_samples,
        },
        "trl": trl_info,
        "pinned_versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "pyarrow": pa.__version__,
            "datasets": datasets.__version__,
            "trl": trl_info["trl_version"],
        },
    }
