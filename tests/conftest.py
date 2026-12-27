from __future__ import annotations

from pathlib import Path

import pytest

from nullintent.synthetic import load_fixture_records, load_schemas

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def schemas() -> dict:
    return load_schemas(ROOT)


@pytest.fixture(scope="session")
def records() -> list[dict]:
    return load_fixture_records(ROOT)


@pytest.fixture(scope="session")
def schemas_path() -> Path:
    return ROOT / "fixtures" / "schemas.json"
