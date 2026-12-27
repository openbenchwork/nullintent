"""Deterministic synthetic agent conversations and fixture I/O."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .schemas import count_schema_features, get_tool_schemas

DEFAULT_ROWS = 1200
DEFAULT_SEED = 20261227
FIXTURE_GZ = Path("fixtures/conversations.jsonl.gz")
FIXTURE_SCHEMAS = Path("fixtures/schemas.json")


def _string_value(prop: str, rng: random.Random) -> str:
    if "email" in prop:
        return f"user{rng.randint(1, 999)}@example.test"
    if prop.endswith("_iso") or prop in {"start_iso"}:
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        return f"{date}T{rng.randint(0, 23):02d}:00:00Z"
    if prop in {"expiry", "due_date"}:
        return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if prop == "url":
        return f"https://example.test/items/{rng.randint(1, 999)}"
    if prop == "format":
        return rng.choice(["plain", "html", "markdown"])
    if prop == "tone":
        return rng.choice(["neutral", "formal", "friendly"])
    if prop == "strategy":
        return rng.choice(["rolling", "blue_green", "canary"])
    if prop == "direction":
        return rng.choice(["asc", "desc"])
    if prop == "environment":
        return rng.choice(["prod", "staging", "dev"])
    if prop == "severity":
        return rng.choice(["low", "medium", "high"])
    if prop == "channel":
        return rng.choice(["web", "email", "chat"])
    if prop == "aggregate":
        return rng.choice(["avg", "sum", "max"])
    if prop == "source":
        return rng.choice(["crm", "import", "api"])
    if prop in {"field", "dimension"}:
        return rng.choice(["region", "status", "owner", "created_at"])
    if prop == "action":
        return rng.choice(["validate", "apply", "verify"])
    if prop == "relation":
        return rng.choice(["blocks", "relates", "duplicates"])
    if prop == "region":
        return rng.choice(["us-east", "eu-west", "ap-south"])
    if prop == "status":
        return rng.choice(["open", "pending", "closed"])
    if prop == "currency":
        return rng.choice(["USD", "EUR", "GBP"])
    if prop == "target_lang":
        return rng.choice(["de", "fr", "ja", "es"])
    if prop == "source_lang":
        return rng.choice(["en", "pt", "it"])
    if prop == "window":
        return rng.choice(["5m", "1h", "24h"])
    if prop in {"requester", "owner"}:
        return f"person-{rng.randint(1, 99)}"
    return f"{prop[:12]}-{rng.randint(1, 999):03d}"


def _is_nullable(prop_schema: dict[str, Any]) -> bool:
    kinds = prop_schema.get("type")
    return isinstance(kinds, list) and "null" in kinds


def _non_null_types(prop_schema: dict[str, Any]) -> list[str]:
    kinds = prop_schema.get("type")
    if kinds is None:
        return []
    if isinstance(kinds, list):
        return [k for k in kinds if k != "null"]
    return [kinds]


def _gen_non_null(prop_name: str, prop_schema: dict[str, Any], rng: random.Random) -> Any:
    kinds = _non_null_types(prop_schema)
    if not kinds:
        return None
    kind = kinds[0]
    if kind == "string":
        return _string_value(prop_name, rng)
    if kind == "integer":
        return rng.randint(1, 500)
    if kind == "number":
        return round(rng.uniform(1.0, 500.0), 2)
    if kind == "boolean":
        return rng.choice([True, False])
    if kind == "object":
        return _populate_object(prop_schema, rng, root=False)
    if kind == "array":
        items = prop_schema.get("items", {})
        length = 0 if rng.random() < 0.15 else rng.randint(1, 3)
        if length == 0:
            return []
        item_kind = _non_null_types(items)[0] if _non_null_types(items) else "string"
        out = []
        for _ in range(length):
            if item_kind == "object":
                out.append(_populate_object(items, rng, root=False))
            else:
                out.append(_gen_non_null(f"{prop_name}_item", items, rng))
        return out
    raise ValueError(f"Unsupported schema kind: {kind}")


def _populate_object(schema: dict[str, Any], rng: random.Random, *, root: bool) -> dict[str, Any]:
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    result: dict[str, Any] = {}
    for name in sorted(required):
        result[name] = _gen_non_null(name, properties[name], rng)

    optional_names = [name for name in sorted(properties) if name not in required]
    if root:
        nullable_optionals = [n for n in optional_names if _is_nullable(properties[n])]
        # Every tool schema has at least two root optional nullable fields.
        null_key, absent_key = rng.sample(nullable_optionals, 2)
        skip = {null_key, absent_key}
    else:
        null_key = absent_key = None
        skip = set()

    for name in optional_names:
        if name in skip:
            continue
        if rng.random() >= 0.58:
            continue
        if _is_nullable(properties[name]) and rng.random() < 0.35:
            result[name] = None
        else:
            result[name] = _gen_non_null(name, properties[name], rng)

    if root:
        assert null_key is not None and absent_key is not None
        result[null_key] = None
        # absent_key is intentionally left out
    return result


def make_arguments(tool_name: str, schema: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    return _populate_object(schema, rng, root=True)


def iter_records(
    rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    schemas: dict[str, dict[str, Any]] | None = None,
) -> Iterator[dict[str, Any]]:
    if schemas is None:
        schemas = get_tool_schemas()
    tool_names = sorted(schemas)
    rng = random.Random(seed)
    for index in range(rows):
        conv_id = f"conv-{index:04d}"
        primary = tool_names[index % len(tool_names)]
        call_tools = [primary]
        if index % 3 != 0:
            call_tools.append(tool_names[(index * 7 + 5) % len(tool_names)])

        tool_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        for call_index, tool_name in enumerate(call_tools):
            call_id = f"call-{index:04d}-{call_index}"
            arguments = make_arguments(tool_name, schemas[tool_name], rng)
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                }
            )
            response = json.dumps(
                {"ok": True, "tool": tool_name, "case": index, "call_id": call_id},
                separators=(",", ":"),
            )
            tool_messages.append(
                {
                    "role": "tool",
                    "content": response,
                    "tool_calls": [],
                    "tool_call_id": call_id,
                    "name": tool_name,
                }
            )

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"Please run {', '.join(call_tools)} for case {index}.",
                "tool_calls": [],
                "tool_call_id": None,
                "name": None,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls,
                "tool_call_id": None,
                "name": None,
            },
            *tool_messages,
            {
                "role": "assistant",
                "content": f"Completed case {index}.",
                "tool_calls": [],
                "tool_call_id": None,
                "name": None,
            },
        ]
        yield {"id": conv_id, "scenario": "synthetic-agent-tool-use", "messages": messages}


def serialize_record(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def write_fixtures(
    project_root: Path,
    rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    schemas = get_tool_schemas()
    lines = [serialize_record(record) for record in iter_records(rows, seed, schemas)]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)

    fixture_gz = project_root / FIXTURE_GZ
    fixture_schemas = project_root / FIXTURE_SCHEMAS
    fixture_gz.parent.mkdir(parents=True, exist_ok=True)
    fixture_gz.write_bytes(compressed)
    fixture_schemas.write_text(
        json.dumps(schemas, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summarize_fixtures(project_root, schemas)


def load_schemas(project_root: Path) -> dict[str, dict[str, Any]]:
    path = project_root / FIXTURE_SCHEMAS
    return json.loads(path.read_text(encoding="utf-8"))


def iter_fixture_records(project_root: Path) -> Iterator[dict[str, Any]]:
    path = project_root / FIXTURE_GZ
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_fixture_records(project_root: Path) -> list[dict[str, Any]]:
    return list(iter_fixture_records(project_root))


def _iter_arguments(record: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for message in record.get("messages", []):
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                yield arguments


def summarize_fixtures(
    project_root: Path,
    schemas: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if schemas is None:
        schemas = load_schemas(project_root)
    fixture_gz = project_root / FIXTURE_GZ
    raw_bytes = fixture_gz.read_bytes()
    compressed_bytes = len(raw_bytes)
    records = load_fixture_records(project_root)
    raw_lines = gzip.decompress(raw_bytes)

    feature_counts = count_schema_features(schemas)
    tool_call_count = 0
    explicit_null_calls = 0
    absent_optional_calls = 0
    explicit_null_keys = 0
    signatures: set[tuple[str, tuple[str, ...]]] = set()
    schema_usage: dict[str, int] = {name: 0 for name in sorted(schemas)}

    def count_null_values(value: Any) -> int:
        if isinstance(value, dict):
            return sum(
                (1 if child is None else count_null_values(child)) for child in value.values()
            )
        if isinstance(value, list):
            return sum(count_null_values(child) for child in value)
        return 0

    for record in records:
        for message in record.get("messages", []):
            for call in message.get("tool_calls") or []:
                tool_call_count += 1
                name = call["function"]["name"]
                schema_usage[name] = schema_usage.get(name, 0) + 1
                args = call["function"]["arguments"]
                null_count = count_null_values(args)
                explicit_null_keys += null_count
                if null_count:
                    explicit_null_calls += 1
                required = set(schemas[name].get("required", []))
                optional = set(schemas[name].get("properties", {})) - required
                if any(key not in args for key in optional):
                    absent_optional_calls += 1
                signatures.add((name, tuple(sorted(args.keys()))))

    return {
        "rows": len(records),
        "schemas": len(schemas),
        "tool_calls": tool_call_count,
        "schema_usage": schema_usage,
        "compressed_fixture_bytes": compressed_bytes,
        "compressed_fixture_limit_bytes": 5 * 1024 * 1024,
        "uncompressed_lines": raw_lines.count(b"\n"),
        "uncompressed_bytes": len(raw_lines),
        "fixture_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "uncompressed_sha256": hashlib.sha256(raw_lines).hexdigest(),
        "categories": {
            "optional_nullable_fields": feature_counts["optional_nullable_fields"],
            "nested_objects": feature_counts["nested_objects"],
            "arrays": feature_counts["arrays"],
            "heterogeneous_arg_sets": len(signatures),
            "explicit_null_tool_calls": explicit_null_calls,
            "absent_optional_tool_calls": absent_optional_calls,
            "explicit_null_keys": explicit_null_keys,
        },
    }
