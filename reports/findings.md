# NullIntent findings

Generated from the checked-in reports on 2026-12-27. All numbers come from
real CPU-only runs of PyArrow 27.0.0, Hugging Face Datasets 4.8.3 and the
shipped TRL 1.20.0 `remove_none_values` function on synthetic fixtures. See
`reports/gate.json` and `docs/methodology.md` for the full methodology.

## Gate outcome

`gate_passed = true`; all success criteria S1–S5 passed and kill criteria
K1–K4 were not triggered.

| Criterion | Observed |
|---|---|
| S1 fixtures | 1,200 conversations, 12 schemas, 2,000 tool calls, 93,682-byte compressed fixture (limit 5 MiB) |
| S2 baseline mechanisms | 131,590 absent→null insertions via ordinary Arrow inference; 2,805 intentional explicit-null deletions via TRL `remove_none_values` |
| S3 compare | 16,796 / 16,796 changed paths detected over 300 altered records (`path_recall=1.0`); 0 false positives over 300 unchanged controls |
| S4 migrate | 1,200 records; 0 semantic mismatches; 0 field-presence mismatches through Datasets `Json()` → Parquet → reload |
| S5 ambiguity | 100/100 collapsed pairs abstained; 0 invented values |

## Findings

1. **Ordinary Arrow struct inference massively expands argument shapes.**
   Across 2,000 tool calls spanning 12 schemas, `Dataset.from_list` without
   explicit features inferred the union of every tool's fields and filled
   absent keys with nulls, producing 131,590 absent→null changes across all
   1,200 records (including nested structs and structs inside list items, e.g.
   `/watchers/0/name`). Every record was affected.

2. **TRL's cleanup removes intentional nulls along with spurious ones.**
   Applying TRL 1.20.0 `remove_none_values` to the Arrow-reloaded arguments
   deleted all 2,805 explicit-null keys that were present in the source
   conversations, and left zero null-valued dictionary entries. This matches
   TRL's migration documentation warning that legacy cleanup strips `None`
   values and that pre-Json datasets or non-Json saves need migration.

3. **JSON Pointer comparison catches both corruption directions with no
   false positives.** On 150 Arrow-inferred altered records, `compare`
   detected all 16,434 `absent_to_null` paths; on 150 TRL-cleaned altered
   records it detected all 362 `null_to_absent` paths. On 300 lossless
   `Json()` controls it reported zero changes. The independent flat-map oracle
   found no missed or extra paths.

4. **Datasets 4.8.3 `Json()` is lossless for these records.**
   All 1,200 records survived JSONL → streaming generator → `Json()` feature →
   Parquet → `Dataset.from_parquet` with exact equality and identical presence
   signatures. The compact fixed-schema fallback (ordinary Arrow Parquet plus
   a 24,251-byte presence sidecar for 2,000 calls) also reconstructed every
   argument object with zero mismatches.

5. **Archive-only ambiguity is real and can be handled without guessing.**
   All 100 constructed pairs (absent key vs explicit null, same schema) were
   distinct in source but collapsed to byte-identical Arrow/Parquet struct
   values. The schema-aware archive-only audit marked all 100 target paths
   `ambiguous` with no value field; it did not invent any original field value.

## Prior-art honesty

This reproduces a **documented** storage limitation, not a novel upstream bug
discovery. TRL's MIGRATION.md explicitly describes removed automatic `None`
stripping and the Arrow/Parquet cause, and TRL's dataset-format docs recommend
Datasets' `Json()` type for arbitrary tool arguments. `tooldata-lint` already
checks tool dataset schema/encoding/pairing consistency. NullIntent's
contribution is the locally reproducible audit/migration/abstention workflow
and evidence; no exhaustive competitor search was performed during this build,
and no upstream issue or PR was filed.

## Limitations

Synthetic conversations only; no real datasets or model weights. `migrate`
targets the message/tool-call schema used by these fixtures. `compare` aligns
calls by message/tool-call index. TRL's function is loaded verbatim from the
pinned wheel source without importing its heavy trainer stack, with source hash
verification. Archive-only mode is conservative and does not guess. Formats
outside Arrow/Parquet/Datasets are out of scope.
