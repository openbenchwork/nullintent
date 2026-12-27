# NullIntent — Pre-registered release gate

Copied from `proposals/batch-07-selected.md` (project 68, nullintent) before
implementation. Criteria are not weakened. All criteria are checked locally
from real CPU-only runs (PyArrow, Hugging Face Datasets 4.8.3, TRL actual
cleanup utility, synthetic data only, no model weights). Distribution and
adoption are post-release only and are not part of this gate.

## Pinned environment

- Python 3.12
- PyArrow (pinned in `pyproject.toml` / `uv.lock`)
- Hugging Face Datasets `4.8.3`
- TRL `1.20.0` (`remove_none_values` shipped in `trl/trainer/utils.py`)

## Success criteria

`make gate` runs all evidence targets (`make fixtures historical compare migrate
ambiguity`) and then `uv run python experiments/check_gate.py`. It is the exact
local check command for every row below.

| ID | Pre-registered criterion | Exact local check command | Report / fields |
|---|---|---|---|
| S1 | 1,200 synthetic agent conversations / 12 tool schemas (optional nullable fields, nested objects, arrays, heterogeneous arg sets); compressed fixtures <=5 MiB. | `make gate` | `reports/fixtures.json`: `rows == 1200`, `schemas == 12`, `compressed_fixture_bytes <= 5242880`, all declared feature categories populated; checked-in fixture file size/lines/sha match report |
| S2 | >=100 absent-to-null changes via ordinary Arrow struct inference and >=100 intentional-null deletions via TRL's actual cleanup utility. | `make gate` | `reports/baseline.json`: `inserted_nulls >= 100`, `removed_explicit_nulls >= 100`; TRL 1.20.0 source hash verified from checked-out wheel |
| S3 | Detect every changed argument path across 300 deliberately altered records; 0 false positives across 300 unchanged records. | `make gate` | `reports/comparison.json`: `altered_records == 300`, `path_recall == 1.0`, `unchanged_records == 300`, `false_positives == 0` |
| S4 | Preserve all 1,200 records semantically through JSONL→Datasets `Json()`→Parquet→reload incl exact field-presence distinctions; `semantic_mismatches == 0`, `presence_mismatches == 0`. | `make gate` | `reports/migration.json`: `records == 1200`, `semantic_mismatches == 0`, `presence_mismatches == 0`, `uses_json_feature == true` |
| S5 | Correctly abstain on all 100 ambiguous archive-only pairs; `abstentions == 100`, `invented_values == 0`. | `make gate` | `reports/ambiguity.json`: `pairs == 100`, `collapsed_pairs == 100`, `abstentions == 100`, `invented_values == 0` |

## Kill criteria

`make gate` evaluates every kill row below from the source reports and records
the result in `reports/gate.json`.

| ID | Pre-registered kill criterion | Exact local check command | Trigger condition (from `reports/gate.json` / source reports) |
|---|---|---|---|
| K1 | Either baseline corruption mechanism is absent. | `make gate` | `reports/baseline.json`: `inserted_nulls < 100` OR `removed_explicit_nulls < 100` |
| K2 | Any migrated record changes meaning. | `make gate` | `reports/migration.json`: `semantic_mismatches > 0` OR `presence_mismatches > 0` |
| K3 | Any unchanged control is flagged. | `make gate` | `reports/comparison.json`: `false_positives > 0` |
| K4 | Archive-only recovery invents an original field value. | `make gate` | `reports/ambiguity.json`: `invented_values > 0` |

## Gate decision rule

`gate_passed = all_success_passed and not kill_triggered`, computed by
`experiments/check_gate.py` from the checked-in evidence reports and written
to `reports/gate.json`. All report values must come from real execution; none
are hardcoded expected values.

- If `gate_passed` is true: proceed to public repo, CI, tag/release `v0.1.0`.
- If `gate_passed` is false: do NOT create/push a public repo, do NOT tag or
  release; report NOT RELEASED with observed values.

## Bounded scope / exclusions

- Synthetic conversations only; no real-user data, no model weights, no
  inference, no paid APIs, CPU-only.
- TRL's shipped `remove_none_values` source from the pinned wheel is executed
  without importing TRL's unrelated PyTorch/Transformers trainer stack; the
  exact source file hash and function source are recorded in
  `reports/baseline.json`.
- No external-adoption, maintainer-acceptance, stars, downloads, or upstream
  PR/issue criteria are part of this gate.
