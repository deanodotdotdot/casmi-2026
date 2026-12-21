"""Repository-wide test isolation: lab job records go to a temporary runs root, never this checkout's build/lab/, and
the library's array cache (predict.search) stays off unless a test turns it on."""
import pytest


@pytest.fixture(autouse=True)
def private_lab_runs(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("MASS_SPEC_RUNS_ROOT", str(tmp_path_factory.mktemp("lab-runs")))
    monkeypatch.setenv("MASS_SPEC_LIBRARY_CACHE", "off")
