# NullIntent

**Detect and migrate absent-vs-null semantic changes in agent tool-call datasets.**

Agent tool arguments are arbitrary JSON objects. `{}` and `{"expiry": null}` can
mean different things: leave a field untouched versus explicitly clear it.
When conversations pass through ordinary Arrow struct inference and Parquet
(or through TRL's legacy `remove_none_values` cleanup), absent keys become
explicit `null` values and intentional `null` values get deleted.

NullIntent compares source JSONL with an archive, reports every changed
argument path as an RFC 6901 JSON Pointer, migrates records losslessly through
Hugging Face Datasets' `Json()` feature, offers a compact field-presence
sidecar for fixed-schema pipelines, and abstains on archive-only records where
the stored representation cannot distinguish absent from null.

- License: Apache-2.0 (code and synthetic fixtures)
- CPU-only, synthetic data only, no model weights, no paid APIs
- Pinned: Python 3.12, PyArrow 27.0.0, Datasets 4.8.3, TRL 1.20.0

## Gate result (pre-registered)

Criteria are pre-registered verbatim in [`GATE.md`](GATE.md), copied from
`proposals/batch-07-selected.md` before implementation. `make gate` regenerates
all evidence and writes [`reports/gate.json`](reports/gate.json).

| ID | Criterion | Observed | Result |
|---|---|---|---|
| S1 | 1,200 synthetic conversations / 12 tool schemas; fixtures ≤ 5 MiB | 1,200 rows, 12 schemas, 2,000 tool calls; compressed fixture 93,682 bytes; all feature categories populated | PASS |
| S2 | ≥100 absent→null via ordinary Arrow inference; ≥100 intentional null deletions via TRL's actual cleanup | 131,590 absent→null insertions; 2,805 explicit-null deletions via TRL 1.20.0 `remove_none_values` (source SHA-256 `2f0ba233…`) | PASS |
| S3 | Detect every changed argument path over 300 altered records; 0 false positives over 300 unchanged controls | 16,796 / 16,796 paths detected (path_recall 1.0; 16,434 absent→null + 362 null→absent); 0 false positives | PASS |
| S4 | Preserve all 1,200 records through JSONL → Datasets `Json()` → Parquet → reload, including exact field-presence | 1,200 records; `semantic_mismatches == 0`; `presence_mismatches == 0`; `Json(decode=True)` feature retained; sidecar fallback 0 mismatches over 2,000 calls | PASS |
| S5 | Correctly abstain on 100 ambiguous archive-only pairs | 100 pairs collapsed in Arrow/Parquet; 100 abstentions; 0 invented values | PASS |

All four kill criteria (baseline mechanism absent, migrated meaning change,
unchanged control flagged, archive-only invented value) were evaluated as not
triggered: `gate_passed: true`. See [`reports/findings.md`](reports/findings.md)
for the narrative and [`docs/methodology.md`](docs/methodology.md) for details.

## Quick start

```bash
make setup          # uv sync --extra dev + pinned TRL 1.20.0 source wheel in .runtime/
make gate           # regenerate fixtures/reports and run experiments/check_gate.py
make test           # pytest (28 tests; live tests use real Arrow/Datasets/Parquet/TRL)
make lint           # ruff check
make build          # uv build
```

`make gate` is deterministic and self-contained on CPU. It uses synthetic
conversations only; no model weights or hosted APIs are involved.

## CLI

```bash
# Compare source JSONL(.gz) with an archive Parquet file; emit JSON summary and
# optional per-record JSON Pointer diagnostics.
uv run nullintent compare fixtures/conversations.jsonl.gz \
  archive.parquet --output compare.json --diagnostics diagnostics.jsonl.gz

# Lossless migration through Datasets' Json() feature (streaming generator,
# bounded writer batches) with JSON Schema validation of tool arguments.
uv run nullintent migrate fixtures/conversations.jsonl.gz \
  --output migrated.parquet --schemas fixtures/schemas.json

# Fixed-schema fallback: ordinary Arrow Parquet + compact presence sidecar.
uv run nullintent migrate fixtures/conversations.jsonl.gz \
  --output fixed.parquet --fixed-arrow --sidecar presence.jsonl.gz

# Export/apply presence sidecar paths.
uv run nullintent sidecar export fixtures/conversations.jsonl.gz \
  --output presence.jsonl.gz

# Archive-only audit: reports ambiguity without guessing missing information.
uv run nullintent archive-only migrated.parquet \
  --schemas fixtures/schemas.json --output archive-only.json
```

The Python API mirrors these commands:

- `nullintent.compare.compare_record(source_record, archive_record)`
- `nullintent.compare.compare_record_streams(source_records, archive_records)`
- `nullintent.migrate.migrate_jsonl(input_path, output_parquet, schemas=...)`
- `nullintent.migrate.compare_exact_records(source_records, reloaded_records)`
- `nullintent.migrate.extract_present_paths` /
  `apply_presence_sidecar`
- `nullintent.archive_only.audit_arguments(arguments, schema, base_path)` and
  `audit_archive_file(parquet_path, schemas)`

### Change classification

`compare` reports strict semantic/presence changes using JSON Pointer paths
into the record (for example
`/messages/1/tool_calls/0/function/arguments/expiry`):

- `absent_to_null` — key missing in source, present with `null` in archive
- `null_to_absent` — key present with explicit `null` in source, missing in archive
- `added` / `removed` — other presence changes
- `type_changed` / `value_changed` — scalar/list value or type changes

Key order is ignored; absent is not equal to explicit `null`; `true` is not
equal to `1`; `1` is not equal to `1.0`.

## Repository layout

```
GATE.md                     pre-registered criteria, kill criteria, exact checks
src/nullintent/             library and CLI
  jsonutil.py               strict JSON equality, presence signatures, JSON Pointer diff
  schemas.py                12 synthetic tool JSON Schemas
  synthetic.py              deterministic fixture generator/reader
  arrow_baseline.py         ordinary Arrow inference + TRL remove_none_values loader
  compare.py                record-level compare and streaming diagnostics
  migrate.py                Datasets Json() migration, exact check, sidecar
  archive_only.py           schema-aware archive-only abstention
  cli.py                    compare / migrate / archive-only / sidecar commands
experiments/                deterministic report generators + check_gate.py
fixtures/                   checked-in synthetic gzip JSONL + schemas.json
reports/                    checked-in JSON evidence + findings.md + gate.json
docs/methodology.md         method, pinned environment, bounded scope
tests/                      unit + live real-tool tests
```

## Prior art and honest novelty status

The problem is explicitly documented upstream; NullIntent is a migration and
audit workflow, not a claim to discover an unknown upstream bug:

- [TRL MIGRATION.md](https://github.com/huggingface/trl/blob/main/MIGRATION.md)
  states that trainers no longer automatically strip `None` values and explains
  that Arrow/Parquet tabular backends insert `None` for missing keys in nested
  structures. It points users to `remove_none_values` or Datasets' Json dtype.
- [TRL dataset format docs](https://github.com/huggingface/trl/blob/main/docs/source/dataset_formats.md)
  recommend Datasets' `Json()` type for arbitrary tool arguments.
- [TRL `remove_none_values`](https://github.com/huggingface/trl/blob/main/trl/trainer/utils.py)
  recursively removes dictionary entries whose value is `None`, including
  intentional explicit nulls.
- [tooldata-lint](https://pypi.org/project/tooldata-lint/) already validates
  tool-schema consistency, argument encodings and response pairing in JSONL
  tool datasets.

This release reproduces the documented mechanisms on synthetic data and
supplies audit/migration/abstention mechanics. We did not run an exhaustive
search for every competing migration auditor and do not claim novelty beyond
the cited prior art. Findings are candidate/expected reproductions of TRL's
documented storage limitation, not maintainer-confirmed new bug reports.

## Limitations

- All fixtures are synthetic (seed `20261227`, 12 hand-built tool schemas);
  no real user datasets or model weights were used or downloaded.
- `migrate` targets the conversation/message/tool-call schema used here; it
  is not a generic arbitrary-schema converter.
- `compare` aligns tool calls by message index and tool-call index, not by
  call ID.
- TRL's shipped `remove_none_values` function is extracted verbatim from the
  pinned TRL 1.20.0 wheel and executed without importing TRL's unrelated
  PyTorch/Transformers trainer stack. The exact source SHA-256 is verified by
  `check_gate.py` (`2f0ba23387fe96cb60b165479bab49e32976c761be0dbbec08ee7d045444d77f`).
- Archive-only abstention is schema-aware and intentionally conservative: a
  stored null in an optional nullable field is always ambiguous. It does not
  attempt probabilistic recovery.
- Only Parquet/Arrow/Datasets representations are covered; Avro, ORC, CSV and
  custom stores are out of scope.
- No upstream issue or pull request was filed as part of this release.

## Development notes

See [`AGENTS.md`](AGENTS.md) for project commands and gotchas,
[`CHANGELOG.md`](CHANGELOG.md) for the `v0.1.0` entry and
[`reports/findings.md`](reports/findings.md) for the narrative report.
