"""Twelve synthetic JSON Schemas for agent tool arguments.

The schemas are deliberately heterogeneous: optional nullable fields, nested
objects, arrays of primitives and arrays of objects with optional fields.
Property names shared across schemas always have compatible JSON types so
ordinary dataset-wide Arrow struct inference is well-defined.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def _nullable(kind: str) -> dict[str, Any]:
    return {"type": [kind, "null"]}


def _obj(
    properties: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def _str() -> dict[str, Any]:
    return {"type": "string"}


def _int() -> dict[str, Any]:
    return {"type": "integer"}


def _num() -> dict[str, Any]:
    return {"type": "number"}


def _bool() -> dict[str, Any]:
    return {"type": "boolean"}


def _array(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def build_tool_schemas() -> dict[str, dict[str, Any]]:
    """Return the 12 pre-defined tool schemas keyed by tool name."""
    schemas: dict[str, dict[str, Any]] = {
        "update_record": _obj(
            {
                "record_id": _str(),
                "expiry": _nullable("string"),
                "note": _nullable("string"),
                "priority": _nullable("integer"),
                "metadata": _obj(
                    {
                        "source": _str(),
                        "label": _nullable("string"),
                        "verified": _bool(),
                    },
                    ["source"],
                ),
                "tags": _array(_str()),
            },
            ["record_id"],
        ),
        "create_ticket": _obj(
            {
                "title": _str(),
                "requester": _str(),
                "assignee": _nullable("string"),
                "due_date": _nullable("string"),
                "estimate_hours": _nullable("number"),
                "ticket_context": _obj(
                    {
                        "channel": _str(),
                        "parent_id": _nullable("string"),
                    },
                    ["channel"],
                ),
                "ticket_labels": _array(_str()),
                "watchers": _array(
                    _obj(
                        {
                            "email": _str(),
                            "name": _nullable("string"),
                        },
                        ["email"],
                    )
                ),
            },
            ["title", "requester"],
        ),
        "search_orders": _obj(
            {
                "query": _str(),
                "status": _nullable("string"),
                "limit": _nullable("integer"),
                "order_filters": _obj(
                    {
                        "region": _nullable("string"),
                        "min_total": _nullable("number"),
                        "include_cancelled": _nullable("boolean"),
                    }
                ),
                "order_sort": _array(
                    _obj(
                        {
                            "field": _str(),
                            "direction": _nullable("string"),
                        },
                        ["field"],
                    )
                ),
            },
            ["query"],
        ),
        "schedule_meeting": _obj(
            {
                "organizer": _str(),
                "start_iso": _str(),
                "agenda": _nullable("string"),
                "duration_minutes": _nullable("integer"),
                "meeting_room": _obj(
                    {
                        "building": _str(),
                        "floor": _nullable("integer"),
                    },
                    ["building"],
                ),
                "attendees": _array(
                    _obj(
                        {
                            "email": _str(),
                            "required": _nullable("boolean"),
                        },
                        ["email"],
                    )
                ),
            },
            ["organizer", "start_iso"],
        ),
        "send_email": _obj(
            {
                "to": _str(),
                "subject": _str(),
                "cc": _nullable("string"),
                "body_text": _nullable("string"),
                "email_options": _obj(
                    {
                        "html": _nullable("boolean"),
                        "priority": _nullable("integer"),
                    }
                ),
                "attachments": _array(
                    _obj(
                        {
                            "filename": _str(),
                            "mime": _nullable("string"),
                            "size_bytes": _nullable("integer"),
                        },
                        ["filename"],
                    )
                ),
            },
            ["to", "subject"],
        ),
        "refund_payment": _obj(
            {
                "payment_id": _str(),
                "amount_cents": _int(),
                "reason": _nullable("string"),
                "currency": _nullable("string"),
                "refund_split": _obj(
                    {
                        "fee_cents": _nullable("integer"),
                        "notify_customer": _nullable("boolean"),
                    }
                ),
                "refund_tags": _array(_str()),
            },
            ["payment_id", "amount_cents"],
        ),
        "deploy_service": _obj(
            {
                "service": _str(),
                "version": _str(),
                "region": _nullable("string"),
                "replicas": _nullable("integer"),
                "deploy_config": _obj(
                    {
                        "strategy": _str(),
                        "canary_percent": _nullable("integer"),
                        "rollout": _obj(
                            {
                                "batch_size": _nullable("integer"),
                                "auto_promote": _bool(),
                            },
                            ["auto_promote"],
                        ),
                    },
                    ["strategy"],
                ),
                "deploy_steps": _array(
                    _obj(
                        {
                            "action": _str(),
                            "timeout_seconds": _nullable("integer"),
                        },
                        ["action"],
                    )
                ),
            },
            ["service", "version"],
        ),
        "query_metrics": _obj(
            {
                "metric": _str(),
                "window": _nullable("string"),
                "step_seconds": _nullable("integer"),
                "metric_filters": _obj(
                    {
                        "aggregate": _nullable("string"),
                        "environment": _nullable("string"),
                        "threshold": _nullable("number"),
                    }
                ),
                "group_by": _array(
                    _obj(
                        {
                            "dimension": _str(),
                            "alias": _nullable("string"),
                        },
                        ["dimension"],
                    )
                ),
            },
            ["metric"],
        ),
        "manage_inventory": _obj(
            {
                "sku": _str(),
                "warehouse": _str(),
                "reorder_point": _nullable("integer"),
                "notes": _nullable("string"),
                "inventory_adjustment": _obj(
                    {
                        "delta": _nullable("integer"),
                        "reason_code": _nullable("string"),
                    }
                ),
                "inventory_bins": _array(
                    _obj(
                        {
                            "bin_id": _str(),
                            "quantity": _nullable("integer"),
                        },
                        ["bin_id"],
                    )
                ),
            },
            ["sku", "warehouse"],
        ),
        "open_issue": _obj(
            {
                "project": _str(),
                "title": _str(),
                "assignee": _nullable("string"),
                "milestone": _nullable("string"),
                "issue_meta": _obj(
                    {
                        "labels": _array(_str()),
                        "severity": _nullable("string"),
                    }
                ),
                "issue_links": _array(
                    _obj(
                        {
                            "url": _str(),
                            "relation": _nullable("string"),
                        },
                        ["url"],
                    )
                ),
            },
            ["project", "title"],
        ),
        "translate_text": _obj(
            {
                "text": _str(),
                "target_lang": _str(),
                "source_lang": _nullable("string"),
                "glossary_id": _nullable("string"),
                "translate_options": _obj(
                    {
                        "format": _nullable("string"),
                        "tone": _nullable("string"),
                        "preserve_terms": _array(_str()),
                    }
                ),
                "translator_notes": _array(
                    _obj(
                        {
                            "term": _str(),
                            "comment": _nullable("string"),
                        },
                        ["term"],
                    )
                ),
            },
            ["text", "target_lang"],
        ),
        "provision_cluster": _obj(
            {
                "cluster_name": _str(),
                "region": _str(),
                "node_count": _nullable("integer"),
                "owner": _nullable("string"),
                "cluster_spec": _obj(
                    {
                        "instance_type": _str(),
                        "disk_gb": _nullable("integer"),
                        "autoscaling": _obj(
                            {
                                "min_nodes": _nullable("integer"),
                                "max_nodes": _nullable("integer"),
                            }
                        ),
                    },
                    ["instance_type"],
                ),
                "cluster_tags": _array(
                    _obj(
                        {
                            "key": _str(),
                            "value": _nullable("string"),
                        },
                        ["key"],
                    )
                ),
            },
            ["cluster_name", "region"],
        ),
    }
    return schemas


def get_tool_schemas() -> dict[str, dict[str, Any]]:
    return deepcopy(build_tool_schemas())


def root_optional_nullable_fields(schema: dict[str, Any]) -> list[str]:
    required = set(schema.get("required", []))
    fields: list[str] = []
    for name, prop in schema.get("properties", {}).items():
        if name in required:
            continue
        kinds = prop.get("type")
        if isinstance(kinds, list) and "null" in kinds:
            fields.append(name)
    return sorted(fields)


def count_schema_features(schemas: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Count optional nullable fields, nested objects and arrays recursively."""
    counts = {"optional_nullable_fields": 0, "nested_objects": 0, "arrays": 0}

    def walk(schema: dict[str, Any]) -> None:
        required = set(schema.get("required", []))
        for name, prop in schema.get("properties", {}).items():
            kinds = prop.get("type")
            kind_list = kinds if isinstance(kinds, list) else [kinds]
            if "null" in kind_list and name not in required:
                counts["optional_nullable_fields"] += 1
            if "object" in kind_list:
                counts["nested_objects"] += 1
                walk(prop)
            if "array" in kind_list:
                counts["arrays"] += 1
                items = prop.get("items", {})
                item_kinds = items.get("type")
                item_list = item_kinds if isinstance(item_kinds, list) else [item_kinds]
                if "object" in item_list:
                    counts["nested_objects"] += 1
                    walk(items)

    for tool_schema in schemas.values():
        walk(tool_schema)
    return counts
