"""JSON helpers: strict equality, presence signatures, JSON Pointer diffs."""

from __future__ import annotations

from typing import Any

MISSING = object()


def escape_pointer_token(token: object) -> str:
    """Escape one RFC 6901 JSON Pointer reference token."""
    return str(token).replace("~", "~0").replace("/", "~1")


def join_pointer(base: str, token: object) -> str:
    """Append an escaped token to a JSON Pointer."""
    return f"{base}/{escape_pointer_token(token)}"


def json_type_tag(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: key order is irrelevant; absent != present null;
    bool != int; int != float; lists are ordered."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(json_equal(x, y) for x, y in zip(a, b, strict=True))
    if type(a) is not type(b):
        return False
    return a == b


def presence_signature(value: Any) -> Any:
    """Structure of keys/null-vs-scalar/array lengths, ignoring scalar values."""
    if isinstance(value, dict):
        return ("dict", tuple(sorted((k, presence_signature(v)) for k, v in value.items())))
    if isinstance(value, list):
        return ("list", tuple(presence_signature(v) for v in value))
    if value is None:
        return ("null",)
    return ("scalar", json_type_tag(value))


def diff_values(
    source: Any,
    archive: Any,
    path: str,
    source_present: bool = True,
    archive_present: bool = True,
    changes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return strict semantic/presence changes between two JSON values.

    ``path`` is the absolute JSON Pointer of the value being compared. Missing
    fields are represented explicitly so absent-vs-null stays observable.
    """
    if changes is None:
        changes = []

    if not source_present and not archive_present:
        return changes

    if not source_present:
        kind = "absent_to_null" if archive is None else "added"
        changes.append(
            {
                "path": path,
                "kind": kind,
                "source_present": False,
                "archive_present": True,
                "source_type": None,
                "archive_type": json_type_tag(archive),
            }
        )
        return changes

    if not archive_present:
        kind = "null_to_absent" if source is None else "removed"
        changes.append(
            {
                "path": path,
                "kind": kind,
                "source_present": True,
                "archive_present": False,
                "source_type": json_type_tag(source),
                "archive_type": None,
            }
        )
        return changes

    if isinstance(source, dict) and isinstance(archive, dict):
        keys: list[str] = list(source.keys())
        keys.extend(k for k in archive.keys() if k not in source)
        for key in keys:
            child_path = join_pointer(path, key)
            in_source = key in source
            in_archive = key in archive
            if not in_source:
                diff_values(
                    MISSING,
                    archive[key],
                    child_path,
                    source_present=False,
                    archive_present=True,
                    changes=changes,
                )
            elif not in_archive:
                diff_values(
                    source[key],
                    MISSING,
                    child_path,
                    source_present=True,
                    archive_present=False,
                    changes=changes,
                )
            else:
                diff_values(source[key], archive[key], child_path, changes=changes)
        return changes

    if isinstance(source, list) and isinstance(archive, list):
        max_len = max(len(source), len(archive))
        for index in range(max_len):
            child_path = join_pointer(path, index)
            if index >= len(source):
                diff_values(
                    MISSING,
                    archive[index],
                    child_path,
                    source_present=False,
                    archive_present=True,
                    changes=changes,
                )
            elif index >= len(archive):
                diff_values(
                    source[index],
                    MISSING,
                    child_path,
                    source_present=True,
                    archive_present=False,
                    changes=changes,
                )
            else:
                diff_values(source[index], archive[index], child_path, changes=changes)
        return changes

    if json_equal(source, archive):
        return changes

    source_tag = json_type_tag(source)
    archive_tag = json_type_tag(archive)
    kind = "type_changed" if source_tag != archive_tag else "value_changed"
    changes.append(
        {
            "path": path,
            "kind": kind,
            "source_present": True,
            "archive_present": True,
            "source_type": source_tag,
            "archive_type": archive_tag,
        }
    )
    return changes


def flatten_json(value: Any, path: str = "") -> dict[str, str]:
    """Independent flat presence/value map used as an experiment oracle.

    Each JSON node gets one entry: containers are tagged with their kind (and
    list length), leaves with their strict scalar type and value. Comparing
    two maps yields the set of changed node paths.
    """
    out: dict[str, str] = {}
    if isinstance(value, dict):
        out[path] = "dict"
        for key, child in value.items():
            out.update(flatten_json(child, join_pointer(path, key)))
    elif isinstance(value, list):
        out[path] = f"list:{len(value)}"
        for index, child in enumerate(value):
            out.update(flatten_json(child, join_pointer(path, index)))
    else:
        out[path] = f"{json_type_tag(value)}:{value!r}"
    return out


def flatten_changed_paths(source: Any, archive: Any, base: str = "") -> list[str]:
    """Changed node paths from two independent flat maps."""
    a = flatten_json(source, base)
    b = flatten_json(archive, base)
    return sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p))
