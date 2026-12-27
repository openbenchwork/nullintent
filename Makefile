UV ?= uv
TRL_UTILS := .runtime/trl/trl/trainer/utils.py

.PHONY: setup install-trl fixtures historical compare migrate ambiguity reports gate all test lint build clean

setup:
	uv sync --extra dev
	$(MAKE) install-trl

install-trl:
	@test -f $(TRL_UTILS) || uv pip install --no-deps --target .runtime/trl trl==1.20.0

fixtures:
	uv run python experiments/generate_fixtures.py

historical: fixtures install-trl
	uv run python experiments/run_baseline.py

compare: fixtures install-trl
	uv run python experiments/run_compare.py

migrate: fixtures
	uv run python experiments/run_migration.py

ambiguity: fixtures
	uv run python experiments/run_ambiguity.py

reports: fixtures historical compare migrate ambiguity

gate: reports
	uv run python experiments/check_gate.py

all: gate

test:
	uv run pytest

lint:
	uv run ruff check .

build:
	uv build

clean:
	rm -rf .runtime/reports-tmp dist build .pytest_cache .ruff_cache
