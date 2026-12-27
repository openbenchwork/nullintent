# Changelog

## v0.1.0 — 2026-12-27

Initial release. Gate passed on pre-registered criteria S1–S5 with no kill
criterion triggered (`reports/gate.json`).

### Added

- `nullintent compare`: strict source-JSONL vs archive-Parquet comparison with
  absent-vs-null classification and RFC 6901 JSON Pointer diagnostics, streaming
  record diagnostics, and JSON output.
- `nullintent migrate`: streaming JSONL → Hugging Face Datasets `Json()` →
  Parquet → reload migration with JSON Schema validation and exact semantic /
  field-presence verification.
- Fixed-schema fallback via ordinary Arrow Parquet plus compact presence
  sidecar (`nullintent migrate --fixed-arrow --sidecar`, `nullintent sidecar
  export`, `apply_presence_sidecar`), verified to reconstruct all 2,000 fixture
  tool calls with zero mismatches.
- `nullintent archive-only`: schema-aware audit that abstains on optional
  nullable stored nulls and never invents original values (100/100 ambiguous
  pairs abstained, 0 invented values).
- Deterministic synthetic fixture corpus: 1,200 conversations, 12 JSON Schemas,
  2,000 tool calls, 131,590 Arrow-inferred inserted nulls and 2,805 intentional
  explicit-null deletions via TRL 1.20.0 `remove_none_values`; compressed
  fixture 93,682 bytes.
- Automated gate check `experiments/check_gate.py` writing `reports/gate.json`
  from real runs and checked-in evidence.
- 28 pytest tests (unit logic + live Arrow/Datasets/Parquet/TRL tests) and
  GitHub Actions CI (offline unit job + live gate job).

### Pinned

- Python 3.12
- PyArrow 27.0.0
- Hugging Face Datasets 4.8.3
- TRL 1.20.0 (`remove_none_values` source SHA-256 verified)

### Known limitations

- Synthetic data only; no real datasets, model weights or paid APIs.
- Conversation schema is specific to the standard messages/tool_calls shape.
- Archive-only mode is deliberately conservative; it does not guess ambiguous
  original presence.
- This reproduces TRL's documented Arrow/Parquet limitation; it is not a
  discovery of a new upstream bug. No upstream issue or PR was filed.
