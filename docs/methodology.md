# NullIntent methodology

This document records what was actually run, with which pinned tools, and what
was deliberately not run. Every number below is produced by deterministic code
in `experiments/` and stored in `reports/*.json`; `experiments/check_gate.py`
re-checks the pre-registered thresholds from those reports and from the
checked-in fixture file. No model weights, GPUs, paid APIs or external datasets
are used.

## Pinned environment

| Component | Version | Role |
|---|---|---|
| Python | 3.12 | runtime |
| PyArrow | 27.0.0 | Arrow struct inference / Parquet |
| Hugging Face Datasets | 4.8.3 | ordinary inference, `Json()` feature, Parquet I/O |
| TRL | 1.20.0 | real `remove_none_values` cleanup utility (wheel source) |
| jsonschema | `>=4.23,<5` | tool-argument validation against 12 JSON Schemas |

TRL's wheel is installed with `--no-deps` into ignored `.runtime/trl` so that
PyTorch/Transformers are not downloaded and model-weight-adjacent dependency
stacks are avoided. The pure-Python function `remove_none_values` is parsed
from the exact installed `trl/trainer/utils.py`, compiled unchanged (with only
`Mapping`/`TypeVar`/`TListOrMapping` injected), and executed. Both the file
SHA-256 (`2f0ba23387fe96cb60b165479bab49e32976c761be0dbbec08ee7d045444d77f`)
and the function-segment SHA-256 are recorded in `reports/baseline.json`, and
`check_gate.py` verifies the file hash against the pinned constant. Thus the
gate executes TRL's shipped cleanup implementation, not a reimplementation,
while keeping the run CPU-only and small.

## Fixtures (S1)

`experiments/generate_fixtures.py` calls `nullintent.synthetic.write_fixtures`
with seed `20261227`, producing:

- 1,200 conversations (`conv-0000` … `conv-1199`), stored in deterministic
  gzip JSONL `fixtures/conversations.jsonl.gz` (compressed with mtime=0).
- 12 hand-built JSON Schemas in `fixtures/schemas.json` (`update_record`,
  `create_ticket`, `search_orders`, `schedule_meeting`, `send_email`,
  `refund_payment`, `deploy_service`, `query_metrics`, `manage_inventory`,
  `open_issue`, `translate_text`, `provision_cluster`).
- Each tool call has required fields plus optional nullable fields; every call
  deliberately contains at least one explicit-null root optional field and at
  least one absent root optional field. Schemas also contain nested objects
  (including nested-in-nested rollout/autoscaling specs), arrays of strings and
  arrays of objects whose items have optional nullable fields.
- 1,200 primary calls (one per conversation, round-robin over all 12 tools) and
  800 secondary calls (records where `index % 3 != 0`), for 2,000 tool calls.
  Shared property names have compatible types across schemas so dataset-wide
  ordinary Arrow struct inference is valid.
- Observed: 1,200 rows, 12 schemas, 2,000 tool calls, compressed fixture
  93,682 bytes (limit 5,242,880), 60 optional nullable properties, 24 nested
  objects, 15 arrays, 150 distinct `(tool, arg-key-set)` signatures, 2,000
  calls with explicit null keys (2,805 explicit null keys total), 2,000 calls
  with at least one absent optional root key. All 2,000 calls validate against
  their schemas with `jsonschema`.

`check_gate.py` additionally opens the checked-in gzip fixture, counts its
lines, hashes its bytes and checks these against `reports/fixtures.json`
(`fixture_file_consistent=true`).

## Baseline corruption mechanisms (S2)

`experiments/run_baseline.py` runs both mechanisms on all 2,000 fixture tool
calls:

1. **Ordinary Arrow struct inference.** Arguments from every call are passed to
   `datasets.Dataset.from_list([{"call_index": i, "arguments": args}, ...])`
   with no explicit features, written to Parquet and reloaded through
   `Dataset.from_parquet`. Arrow infers the union of all argument struct fields
   across the 12 tool families; absent keys in a call become present values of
   `null` after reload. Counting recursively (including nested structs and
   structs inside list items), 131,590 absent→null changes occur across all
   1,200 records. A representative inserted path is
   `/watchers/0/name` (a field from `create_ticket`'s watcher schema absent in
   the source call, filled as null).
2. **TRL actual cleanup.** The reloaded Arrow arguments are passed through
   TRL 1.20.0's `remove_none_values`. The utility removes every dict entry whose
   value is `None` recursively, including the 131,590 spurious Arrow nulls and
   the original intentional explicit nulls. Counting original explicit-null
   keys whose path is absent afterwards gives 2,805 intentional-null deletions
   across all 1,200 records; zero null-valued dict entries remain after cleanup.
   A representative deleted path is `/due_date`.

Both mechanisms are therefore present with counts far above the pre-registered
≥100 thresholds, and neither kill condition K1 triggers.

## Compare accuracy (S3)

`experiments/run_compare.py` evaluates `nullintent.compare.compare_record` on
two disjoint groups of records:

- **150 Arrow-altered records** (`conv-0000` … `conv-0149`): serialized as a
  full conversation Parquet via ordinary `Dataset.from_list(records)` without
  `Json()`, then reloaded. 16,434 argument paths change, all classified as
  `absent_to_null`.
- **150 TRL-cleanup-altered records** (`conv-0150` … `conv-0299`): arguments
  are passed through ordinary Arrow inference and then TRL 1.20.0
  `remove_none_values`; the cleaned conversations are written as lossless
  Datasets `Json()` Parquet for the archive. 362 argument paths change, all
  classified as `null_to_absent`.
- **300 unchanged controls** (`conv-0600` … `conv-0899`): archived through the
  lossless `Json()` Parquet path. Zero argument paths change.

Ground truth is computed by an independent flat-map oracle
(`nullintent.jsonutil.flatten_changed_paths`), not by the comparator under
test: every JSON node is mapped to a tagged presence/value entry (containers
get kind tags and list lengths) and the symmetric difference of the maps gives
changed paths. Compared paths use absolute RFC 6901 pointers rooted at
`/messages/{i}/tool_calls/{j}/function/arguments/...`.

Observed: `altered_records=300`, `unchanged_records=300`,
`altered_paths_total=16,796`, `altered_paths_detected=16,796`,
`path_recall=1.0`, zero missed or extra paths, `false_positives=0` (0 changed
paths and 0 changed control records). Because the comparison detects strict
semantic changes and absent/present-null distinctions recursively, it catches
both corruption directions, nested object fields and array-item struct fields.

## Lossless migration and sidecar (S4)

`experiments/run_migration.py` calls `migrate_jsonl` on the complete 1,200-row
`fixtures/conversations.jsonl.gz` with the 12 schemas for validation. The
migrator reads the gzip JSONL as a streaming iterator into
`datasets.Dataset.from_generator` with explicit `Features` where every
tool-call `function.arguments` field is `datasets.Json()`; `writer_batch_size`
is 100. It writes Parquet with `Dataset.to_parquet`, reloads it with
`Dataset.from_parquet`, and checks every record with strict JSON equality
(`jsonutil.json_equal`) and a structural presence signature
(`jsonutil.presence_signature`). The reloaded feature string still contains
`Json(decode=True)`.

Observed: 1,200 source and 1,200 reloaded records, `semantic_mismatches=0`,
`presence_mismatches=0`; Parquet output 779,694 bytes. Explicit nulls, missing
keys, empty objects/lists, nested objects and nested list-item fields all
survive.

As a bounded fallback for fixed-schema pipelines, the same run applies
ordinary Arrow inference to all 2,000 call argument objects and reconstructs
each original argument object using only the Arrow values plus a presence
sidecar listing every present object-key JSON Pointer. The sidecar contains
2,000 entries and compresses to 24,251 bytes; reconstruction mismatches are 0.
This sidecar path is supplementary evidence, not a substitute for the `Json()`
gate path.

## Archive-only ambiguity (S5)

`experiments/run_ambiguity.py` constructs 100 pairs from the first 100
fixtures. For each pair, it selects a root optional nullable field of the
primary tool and builds two valid schema-conforming variants:

- variant A: target key removed (originally absent);
- variant B: target key set to `None` (intentional explicit null).

Both variants are serialized with the corpus-wide ordinary Arrow struct schema
(inferred by `pyarrow.array` over all fixture call arguments, 69 top-level
struct fields) through Parquet write/read. Because the Arrow field is nullable
and the schema is fixed, both variants collapse to identical stored dicts with
the target key present as `None` (100/100 collapsed, 100/100 distinct in
source, 100/100 schema-valid). `nullintent.archive_only.audit_arguments`
is then run on the collapsed stored arguments with the target tool schema. Its
rule: a stored null in an optional nullable field is `ambiguous` and carries
no `value`; a required nullable stored null is `present_null`; non-null scalars
are observed `present` values; a null in an optional non-nullable field is
abstained/invalid rather than guessed. Observed: `abstentions=100` (each target
path returned `status=ambiguous`, `abstain=true`, no `value` key) and
`invented_values=0` (no abstained entry anywhere carries a value or resolved
presence).

## Gate evaluation and determinism

`experiments/check_gate.py` reads `reports/fixtures.json`,
`baseline.json`, `comparison.json`, `migration.json` and `ambiguity.json`,
recomputes pass/fail booleans from raw counts (not from stored booleans), checks
the fixture file, fixture line count, schema count, and TRL source hash, and
writes `reports/gate.json` with `criteria`, `kill_criteria`,
`all_success_passed`, `kill_triggered` and `gate_passed`. It exits non-zero if
the gate fails. Reports contain no timestamps or absolute paths, so repeated
`make gate` runs produce identical report bytes on the same pinned environment.

## What was not run / exclusions

- No real-world agent datasets, no Hugging Face Hub downloads, no model weights,
  no training, no inference, no GPU, no paid APIs.
- TRL's trainer classes are not imported or run; only the shipped
  `remove_none_values` function source is executed from the pinned wheel.
- No exhaustive literature/registry search beyond the proposal's cited prior
  art was performed during this build.
- Archive-only recovery does not try probabilistic guessing and does not cover
  Avro/ORC/CSV or non-standard conversation schemas.
- No upstream issue/PR filing or maintainer contact was attempted.
