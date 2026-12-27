from __future__ import annotations

from nullintent.compare import compare_record, compare_record_streams


def _record(arguments: dict, *, content: str = "hi") -> dict:
    return {
        "id": "conv-test",
        "messages": [
            {
                "role": "user",
                "content": content,
                "tool_calls": [],
                "tool_call_id": None,
                "name": None,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-0",
                        "type": "function",
                        "function": {"name": "update_record", "arguments": arguments},
                    }
                ],
                "tool_call_id": None,
                "name": None,
            },
        ],
    }


def test_compare_record_no_changes_for_key_reorder() -> None:
    source = _record({"record_id": "r1", "expiry": None, "note": "x"})
    archive = _record({"note": "x", "record_id": "r1", "expiry": None})
    assert compare_record(source, archive) == []


def test_compare_record_locates_nested_tool_call_pointer() -> None:
    source = _record({"record_id": "r1"})
    archive = _record({"record_id": "r1", "expiry": None})
    changes = compare_record(source, archive)
    assert changes[0]["path"] == ("/messages/1/tool_calls/0/function/arguments/expiry")
    assert changes[0]["kind"] == "absent_to_null"


def test_compare_record_detects_deleted_intentional_null() -> None:
    source = _record({"record_id": "r1", "expiry": None})
    archive = _record({"record_id": "r1"})
    changes = compare_record(source, archive)
    assert [(c["path"], c["kind"]) for c in changes] == [
        (
            "/messages/1/tool_calls/0/function/arguments/expiry",
            "null_to_absent",
        )
    ]


def test_compare_streams_raise_on_count_mismatch() -> None:
    import pytest

    with pytest.raises(ValueError):
        list(compare_record_streams([_record({})], []))


def test_compare_streams_reports_each_record() -> None:
    source = [_record({"record_id": "r1"}), _record({"record_id": "r2"})]
    archive = [
        _record({"record_id": "r1"}),
        _record({"record_id": "r2", "note": None}),
    ]
    diagnostics = list(compare_record_streams(source, archive))
    assert [d["changed_paths"] for d in diagnostics] == [0, 1]
