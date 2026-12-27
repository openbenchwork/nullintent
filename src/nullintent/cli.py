"""Command-line interface for NullIntent."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset

from .archive_only import audit_archive_file
from .compare import compare_record_streams
from .migrate import (
    iter_jsonl,
    migrate_jsonl,
    write_sidecar,
)


def _dump_report(report: dict[str, Any], output: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _load_schemas(path: str | None) -> dict[str, dict[str, Any]] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def command_compare(args: argparse.Namespace) -> int:
    source_path = Path(args.source)
    archive_path = Path(args.archive)
    archive_dataset = Dataset.from_parquet(str(archive_path))
    totals = {
        "records": 0,
        "changed_records": 0,
        "changed_paths": 0,
        "kind_counts": {},
    }
    diagnostics: list[str] = []
    for item in compare_record_streams(iter_jsonl(source_path), archive_dataset):
        totals["records"] += 1
        if item["changed_paths"]:
            totals["changed_records"] += 1
            totals["changed_paths"] += item["changed_paths"]
            for change in item["changes"]:
                kind = change["kind"]
                totals["kind_counts"][kind] = totals["kind_counts"].get(kind, 0) + 1
        if args.diagnostics:
            diagnostics.append(
                json.dumps(
                    item,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
    if args.diagnostics:
        diag_path = Path(args.diagnostics)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        payload = ("\n".join(diagnostics) + ("\n" if diagnostics else "")).encode("utf-8")
        if str(diag_path).endswith(".gz"):
            diag_path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
        else:
            diag_path.write_bytes(payload)
    report = {"source": str(source_path), "archive": str(archive_path), **totals}
    _dump_report(report, args.output)
    return 0


def command_migrate(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    schemas = _load_schemas(args.schemas)
    if args.fixed_arrow:
        records = list(iter_jsonl(input_path))
        if args.schemas:
            from .migrate import validate_record_arguments

            for record in records:
                validate_record_arguments(record, schemas)
        dataset = Dataset.from_list(records)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(str(output_path))
        sidecar_path = Path(args.sidecar or (str(output_path) + ".presence.jsonl.gz"))
        entries = write_sidecar(records, sidecar_path)
        report = {
            "mode": "fixed_arrow_with_sidecar",
            "records": len(records),
            "parquet": str(output_path),
            "sidecar": str(sidecar_path),
            "sidecar_entries": entries,
            "lossless": False,
        }
        _dump_report(report, args.output_report)
        return 0

    result = migrate_jsonl(
        input_path,
        output_path,
        schemas=schemas if args.schemas else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        writer_batch_size=args.writer_batch_size,
    )
    report = {
        "mode": "datasets_json",
        "records": result["source_records"],
        "parquet": str(output_path),
        "parquet_bytes": result["parquet_bytes"],
        "features": result["features"],
        "lossless": True,
    }
    if args.sidecar:
        sidecar_path = Path(args.sidecar)
        entries = write_sidecar(list(iter_jsonl(input_path)), sidecar_path)
        report["sidecar"] = str(sidecar_path)
        report["sidecar_entries"] = entries
    _dump_report(report, args.output_report)
    return 0


def command_archive_only(args: argparse.Namespace) -> int:
    schemas = _load_schemas(args.schemas)
    assert schemas is not None
    report = audit_archive_file(Path(args.archive), schemas)
    _dump_report(report, args.output)
    return 0


def command_sidecar_export(args: argparse.Namespace) -> int:
    records = list(iter_jsonl(Path(args.input)))
    sidecar_path = Path(args.output)
    entries = write_sidecar(records, sidecar_path)
    report = {
        "mode": "field_presence_sidecar",
        "entries": entries,
        "output": str(sidecar_path),
        "bytes": sidecar_path.stat().st_size,
    }
    _dump_report(report, args.report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nullintent",
        description=(
            "Detect and migrate absent-vs-null semantic changes in agent tool-call datasets."
        ),
    )
    parser.add_argument("--version", action="version", version="nullintent 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    compare = sub.add_parser("compare", help="compare source JSONL with archive Parquet")
    compare.add_argument("source", help="source JSONL or .jsonl.gz")
    compare.add_argument("archive", help="archive Parquet file")
    compare.add_argument("--output", "-o", help="write JSON summary here")
    compare.add_argument(
        "--diagnostics", help="write per-record JSON Pointer diagnostics JSONL(.gz)"
    )
    compare.set_defaults(func=command_compare)

    migrate = sub.add_parser("migrate", help="migrate JSONL to lossless Datasets Json() Parquet")
    migrate.add_argument("input", help="source JSONL or .jsonl.gz")
    migrate.add_argument("--output", "-o", required=True, help="output Parquet path")
    migrate.add_argument("--schemas", help="tool schemas JSON file for validation")
    migrate.add_argument(
        "--fixed-arrow", action="store_true", help="write fixed-schema Arrow Parquet + sidecar"
    )
    migrate.add_argument("--sidecar", help="write field-presence sidecar here")
    migrate.add_argument("--output-report", help="write JSON report here")
    migrate.add_argument("--cache-dir", help="Datasets generator cache directory")
    migrate.add_argument("--writer-batch-size", type=int, default=100)
    migrate.set_defaults(func=command_migrate)

    archive = sub.add_parser(
        "archive-only", help="audit an archive without source and abstain on ambiguity"
    )
    archive.add_argument("archive", help="archive Parquet file")
    archive.add_argument("--schemas", required=True, help="tool schemas JSON file")
    archive.add_argument("--output", "-o", help="write JSON diagnostics here")
    archive.set_defaults(func=command_archive_only)

    sidecar = sub.add_parser("sidecar", help="field-presence sidecar utilities")
    sidecar_sub = sidecar.add_subparsers(dest="sidecar_command", required=True)
    export = sidecar_sub.add_parser("export", help="export field-presence paths from JSONL")
    export.add_argument("input", help="source JSONL or .jsonl.gz")
    export.add_argument("--output", "-o", required=True, help="sidecar JSONL(.gz) path")
    export.add_argument("--report", help="write JSON summary here")
    export.set_defaults(func=command_sidecar_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    import datasets

    datasets.disable_progress_bars()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
