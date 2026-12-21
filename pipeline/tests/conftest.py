"""The pipeline's tests run from the repository root (`.venv/bin/python -m pytest -q pipeline/tests`).

Some of them compare this package with the legacy pipeline it was derived from (the formula scorer's ion space and
hits, the element tables, the spectrum conventions, the neutral-mass arithmetic), so the legacy packages go on
sys.path here, for the tests only: nothing under pipeline/formula imports them.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "legacy-pipeline")):
    if path not in sys.path:
        sys.path.append(path)

# GLACIER's term reads this box's stores and appends to its cache by default (pipeline/isomer_rank/simulated.py); the
# tests run as the Kaggle notebook does, reading and writing neither, unless a test names its own (a subprocess a test
# starts inherits this)
os.environ["PIPELINE_LOCAL_SIMULATIONS"] = "off"
os.environ.pop("PIPELINE_SIMULATION_CACHE", None)


def _clamp_xdist_worker_threads() -> bool:
    """Under pytest-xdist, cap BLAS/OpenMP/PyTorch CPU threads to 1 per worker so parallel workers do not oversubscribe
    a shared multi-agent machine. Respects an explicit positive integer `PIPELINE_TEST_THREADS` override if set."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        return False
    raw = os.environ.get("PIPELINE_TEST_THREADS", "1").strip()
    try:
        n_threads = max(1, int(raw))
    except ValueError:
        n_threads = 1
    threads = str(n_threads)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = threads
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(n_threads)
        except (ValueError, RuntimeError):
            pass
    return True


_clamp_xdist_worker_threads()


# ------------------------------------------------------------------------------------- tests skipped for a missing input
# The tests that need a built input (the ranker's checkpoint, GLACIER's, its store) skip without it. They read it from
# the shared inputs (pipeline/paths.py), so a worktree runs them too; the count of such skips is printed at the end, and
# --require-inputs makes them fail, for a run that must cover everything.
import pytest  # noqa: E402

MISSING_INPUT = ("is not installed", "is not here")  # the skip reasons that name a missing built input


def pytest_addoption(parser):
    parser.addoption("--require-inputs", action="store_true", help="fail, rather than skip, a test whose built input is missing (pipeline/paths.py)")


def _missing_input(report) -> bool:
    text = report.longrepr[2] if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3 else str(report.longrepr)
    return any(m in text for m in MISSING_INPUT)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped and item.config.getoption("--require-inputs") and _missing_input(report):
        from pipeline.paths import INPUTS
        report.outcome = "failed"
        report.longrepr = f"--require-inputs: a built input is missing from {INPUTS} ({report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr})"


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    n = sum(_missing_input(r) for r in terminalreporter.stats.get("skipped", []))
    if n:
        from pipeline.paths import INPUTS
        terminalreporter.write_line(f"{n} test(s) skipped because a built input is missing from {INPUTS} (pipeline/paths.py); "
                                    "--require-inputs makes them fail", yellow=True, bold=True)
