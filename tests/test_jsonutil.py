from __future__ import annotations

from nullintent.jsonutil import (
    diff_values,
    flatten_changed_paths,
    join_pointer,
    json_equal,
    presence_signature,
)


def test_json_pointer_escaping() -> None:
    assert join_pointer("/arguments", "a/b~c") == "/arguments/a~1b~0c"
    assert join_pointer("/arr", 0) == "/arr/0"


def test_json_equal_distinguishes_absent_null_and_types() -> None:
    assert json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1})
    assert not json_equal({}, {"a": None})
    assert not json_equal({"a": None}, {})
    assert not json_equal({"a": True}, {"a": 1})
    assert not json_equal({"a": 1}, {"a": 1.0})
    assert not json_equal({"a": [1, 2]}, {"a": [2, 1]})


def test_presence_signature_tracks_structure_not_scalar_values() -> None:
    assert presence_signature({"a": 1, "b": None}) == presence_signature({"a": 2, "b": None})
    assert presence_signature({"a": None}) != presence_signature({})
    assert presence_signature({"a": None}) != presence_signature({"a": "x"})
    assert presence_signature({"a": [1]}) != presence_signature({"a": [1, 2]})


def test_diff_detects_absent_to_null_with_pointer() -> None:
    changes = diff_values({"a": {"b": 1}}, {"a": {"b": 1, "x": None}}, "/arguments")
    assert changes == [
        {
            "path": "/arguments/a/x",
            "kind": "absent_to_null",
            "source_present": False,
            "archive_present": True,
            "source_type": None,
            "archive_type": "null",
        }
    ]


def test_diff_detects_null_to_absent() -> None:
    changes = diff_values({"expiry": None, "nested": {"x": None}}, {"nested": {}}, "/arguments")
    assert [(c["path"], c["kind"]) for c in changes] == [
        ("/arguments/expiry", "null_to_absent"),
        ("/arguments/nested/x", "null_to_absent"),
    ]


def test_diff_handles_arrays_and_missing_elements() -> None:
    changes = diff_values(
        {"arr": [{"x": 1}]},
        {"arr": [{"x": 1, "y": None}, {"z": 2}]},
        "/arguments",
    )
    assert [(c["path"], c["kind"]) for c in changes] == [
        ("/arguments/arr/0/y", "absent_to_null"),
        ("/arguments/arr/1", "added"),
    ]


def test_diff_type_and_value_changes() -> None:
    changes = diff_values({"n": 1, "s": "a"}, {"n": True, "s": "b"}, "/arguments")
    assert [(c["path"], c["kind"]) for c in changes] == [
        ("/arguments/n", "type_changed"),
        ("/arguments/s", "value_changed"),
    ]


def test_flat_oracle_matches_diff_on_corruption_shapes() -> None:
    cases = [
        ({"a": 1}, {"a": 1, "expiry": None}),
        ({"expiry": None, "nested": {"x": None}}, {"nested": {}}),
        ({"arr": [{"a": 1, "b": 2}]}, {"arr": [{"a": 1}]}),
    ]
    for source, archive in cases:
        diff_paths = {c["path"] for c in diff_values(source, archive, "/arguments")}
        flat_paths = set(flatten_changed_paths(source, archive, "/arguments"))
        assert diff_paths == flat_paths
