import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixture_data as fx  # noqa: E402
from ewaste_rag.api import Deps, assess  # noqa: E402
from fakes import FakeModel  # noqa: E402


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    """A database of fully reviewed fake content (fixed date)."""
    return fx.build_db(tmp_path_factory.mktemp("reviewed"))[1]


@pytest.fixture
def run(db):
    """run(request, model=None, db_path=None, **deps) -> response, with a fake model and fixed date."""
    def _run(request, model=None, db_path=None, **deps):
        return assess(request, Deps(model=model or FakeModel({"category": "no_match"}), db_path=db_path or db,
                                    today=fx.TODAY, **deps))
    return _run


@pytest.fixture
def run_with(tmp_path):
    """run_with(records, request, ...) builds a fresh database from the given fixture records first."""
    def _run(records, request, model=None, **deps):
        _, db_path = fx.build_db(tmp_path, records)
        return assess(request, Deps(model=model or FakeModel({"category": "no_match"}), db_path=db_path,
                                    today=fx.TODAY, **deps))
    return _run
