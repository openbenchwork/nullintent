# AGENTS.md — nullintent

Project instructions for the `nullintent` repository (OpenBenchwork gated
project 68). Machine-wide and workspace rules still apply.

## Role

Detect and migrate absent-vs-null semantic changes in agent tool-call
arguments passing through Arrow/Parquet/Hugging Face Datasets and TRL cleanup.
Library + CLI under `src/nullintent`, deterministic evidence generators under
`experiments/`, synthetic fixtures under `fixtures/`, checked-in reports under
`reports/`.

## Commands

```bash
make setup          # uv sync --extra dev + install pinned TRL wheel no-deps into .runtime/trl
make fixtures       # regenerate fixtures/conversations.jsonl.gz + reports/fixtures.json
make historical     # baseline mechanisms -> reports/baseline.json
make compare        # 300 altered + 300 controls -> reports/comparison.json
make migrate        # 1,200-record Json() roundtrip -> reports/migration.json
make ambiguity      # 100 archive-only pairs -> reports/ambiguity.json
make gate           # all reports then experiments/check_gate.py -> reports/gate.json
make test           # uv run pytest
make lint           # uv run ruff check .
make build          # uv build
```

Run `uv sync --extra dev` before commands. `make install-trl` installs the
pinned `trl==1.20.0` wheel with `--no-deps` into ignored `.runtime/trl`; the
loader extracts the exact `remove_none_values` function source from the wheel
(AST) instead of importing TRL's unrelated torch/transformers stack. The
source SHA-256 is checked in `experiments/check_gate.py`.

## Gate and state

- `GATE.md` contains the pre-registered criteria copied from
  `proposals/batch-07-selected.md` (NullIntent). Do **not** weaken or edit
  thresholds. `reports/gate.json` is generated only by `make gate`.
- Local gate passed: S1–S5 true, K1–K4 not triggered. Public repo/CI/release
  work only proceeds on a passing gate.
- No services, timers, ports, secrets, model weights, paid APIs, or network
  inference. CPU-only; synthetic data only.
- `.runtime/` and `.venv/` are ignored; never commit binaries or caches.

## Gotchas

- `migrate_jsonl` fingerprints the Datasets generator cache with the input
  file SHA-256; changing that can reuse stale cache entries. `source_records`
  comes from `len(dataset)`, not a side-effect counter.
- `compare` must keep strict JSON equality: absent ≠ null, bool ≠ int,
  int ≠ float. Do not replace with Python `==`.
- The independent S3 oracle is `jsonutil.flatten_changed_paths`; do not
  compute ground truth with `compare.compare_record` (would be circular).
- TRL cleanup removes *all* null-valued dict keys, including intentional
  explicit nulls; 2,805 explicit nulls are deleted from the 1,200 fixtures.
- Regenerate reports with code only; never hand-edit numbers in `reports/*.json`.
- Live tests are marked `live`; unit-only CI job runs `pytest -m "not live"`
  and the live job installs TRL and runs `make gate` plus full pytest.

## Release checklist

1. `make gate` exits 0 and `reports/gate.json.gate_passed` is true.
2. `uv run ruff check .`, `uv run pytest`, `uv build` all pass.
3. CI green on GitHub Actions (`openbenchwork/nullintent`), then tag `v0.1.0`
   and publish release notes with observed gate numbers, prior art and limits.
