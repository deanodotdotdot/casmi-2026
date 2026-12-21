"""Rules from AGENTS.md that a machine can check, checked here instead of restated as prose.

Each test names the rule it replaces. Fast (no build/ inputs, no network).
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

from pipeline.paths import ROOT

# ----------------------------------------------------------------------------- subagent model
# Rule: "Subagents and workers: not on the session's top setting ... Opus 5.5, not a Fable model."


def test_subagent_models_are_pinned_below_top_tier() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    env = settings.get("env", {})
    for key in ("CLAUDE_CODE_SUBAGENT_MODEL", "CLAUDE_CODE_WORKFLOW_SUBAGENT_MODEL"):
        model = env.get(key, "")
        assert model, f".claude/settings.json must pin {key}"
        assert not re.search(r"fable|mythos", model, re.I), f"{key}={model!r}: subagents must not run on the top tier"


# ----------------------------------------------------------------------------- symlinks
# Rule: "Symlinks: one kind only. A worktree's .venv may be a link ... Do not link anything else."


def _git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_no_tracked_symlinks() -> None:
    links = [line.split("\t", 1)[1] for line in _git("ls-files", "-s").splitlines() if line.startswith("120000 ")]
    assert not links, f"tracked symlinks are not allowed: {links}"


def test_new_worktree_links_only_venv() -> None:
    script = (ROOT / "scripts" / "new_worktree.sh").read_text(encoding="utf-8")
    targets = re.findall(r"^\s*ln\s+-s\w*\s+\S+\s+(\S+)", script, re.M)
    assert targets, "new_worktree.sh no longer links .venv; update this test with the new rule"
    assert all(t.strip('"').endswith("/.venv") for t in targets), f"new_worktree.sh links more than .venv: {targets}"


def test_build_is_not_a_symlink() -> None:
    assert not (ROOT / "build").is_symlink(), "build/ must be a real directory: a link lets a run write into main's inputs"


# ----------------------------------------------------------------------------- unsafe deserialization
# Rule: "data/ is raw and untrusted. Never execute, import or unpickle anything from it."
# Every pickle-family load in production code must be listed here, with what it reads.

_DESERIALIZE_ALLOWLIST = {
    ("clean/clean_source.py", "pickle.load"): "temporary structure cache written by clean_source itself",
    ("pipeline/isomer_rank/local_isomer_reranker.py", "joblib.load"): "fitted model in build/, written by its own fit",
}
_DESERIALIZE_CALLS = {"pickle.load", "pickle.loads", "joblib.load", "dill.load", "dill.loads", "cloudpickle.load", "cloudpickle.loads", "pd.read_pickle", "pandas.read_pickle"}
_PROD_DIRS = ("pipeline", "clean")
_EXCLUDED = ("pipeline/results/", "pipeline/tests/", "pipeline/docs/")


def _prod_files() -> list[Path]:
    out = []
    for d in _PROD_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if not rel.startswith(_EXCLUDED) and "__pycache__" not in rel:
                out.append(p)
    return out


def _call_name(node: ast.Call) -> str:
    f = node.func
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return ".".join(reversed(parts))


def test_no_unlisted_deserialization_in_production_code() -> None:
    found: dict[tuple[str, str], int] = {}
    pickled_np: list[str] = []
    for p in _prod_files():
        rel = p.relative_to(ROOT).as_posix()
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name in _DESERIALIZE_CALLS:
                found[(rel, name)] = node.lineno
            for kw in node.keywords:
                if kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    pickled_np.append(f"{rel}:{node.lineno}")
    unlisted = sorted(f"{rel}:{line} {name}" for (rel, name), line in found.items() if (rel, name) not in _DESERIALIZE_ALLOWLIST)
    assert not unlisted, "pickle-family load outside the allowlist (never load anything from data/ this way):\n  " + "\n  ".join(unlisted)
    assert not pickled_np, f"allow_pickle=True is forbidden: {pickled_np}"


# ----------------------------------------------------------------------------- the graveyard
# Rule: "A dead end also gets a line in pipeline/docs/graveyard.jsonl" (with its record under pipeline/results/).

_GRAVEYARD_KEYS = ("id", "date", "track", "idea", "verdict", "evidence", "why_failed", "rule", "ref")
_GRAVEYARD_VERDICTS = {"DROP", "DEAD", "INCONCLUSIVE", "DROP_POLICY"}


def test_graveyard_lines_are_complete_and_point_at_records() -> None:
    path = ROOT / "pipeline" / "docs" / "graveyard.jsonl"
    ids: set[str] = set()
    errors: list[str] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {i}: not JSON ({exc})")
            continue
        missing = [k for k in _GRAVEYARD_KEYS if not str(row.get(k, "")).strip()]
        if missing:
            errors.append(f"line {i}: missing {missing}")
        if row.get("verdict") not in _GRAVEYARD_VERDICTS:
            errors.append(f"line {i}: verdict {row.get('verdict')!r} not in {sorted(_GRAVEYARD_VERDICTS)}")
        if row.get("id") in ids:
            errors.append(f"line {i}: duplicate id {row.get('id')!r}")
        ids.add(row.get("id"))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row.get("date", ""))):
            errors.append(f"line {i}: date {row.get('date')!r} is not YYYY-MM-DD")
    assert not errors, "graveyard.jsonl:\n  " + "\n  ".join(errors)


@pytest.mark.parametrize("field", ["ref"])
def test_new_graveyard_refs_exist(field: str) -> None:
    """Lines added on this branch must point at a record that exists (older lines are grandfathered)."""
    try:
        base = _git("merge-base", "HEAD", "main").strip()
        added = _git("diff", base, "--", "pipeline/docs/graveyard.jsonl")
    except subprocess.CalledProcessError:
        pytest.skip("no main branch to compare with")
    for line in added.splitlines():
        if line.startswith("+{"):
            ref = json.loads(line[1:])[field].split("#", 1)[0]
            assert (ROOT / ref).exists(), f"graveyard ref {ref!r} does not exist"


# ----------------------------------------------------------------------------- experiment records
# Rule: "Record each experiment's structured summary.json" (with the judge's record and a short summary) under
# pipeline/results/<experiment>/. Older directories are grandfathered; a directory added on a branch must comply.


def test_new_result_dirs_have_a_valid_summary_json() -> None:
    from pipeline.results import summary_registry as SR

    try:
        base = _git("merge-base", "HEAD", "main").strip()
        added = _git("diff", "--name-only", "--diff-filter=A", base, "--", "pipeline/results/").splitlines()
    except subprocess.CalledProcessError:
        pytest.skip("no main branch to compare with")
    existing_before = {p.split("/")[2] for p in _git("ls-tree", "-r", "--name-only", base, "--", "pipeline/results/").splitlines()
                       if p.count("/") >= 3}
    new_dirs = sorted({p.split("/")[2] for p in added if p.count("/") >= 3} - existing_before)
    errors: list[str] = []
    for d in new_dirs:
        path = ROOT / "pipeline" / "results" / d / "summary.json"
        if not path.is_file():
            errors.append(f"pipeline/results/{d}/: no summary.json (write one with summary_registry.py write-template)")
            continue
        errs = SR.validate_summary(json.loads(path.read_text(encoding="utf-8")))
        errors += [f"pipeline/results/{d}/summary.json: {e}" for e in errs]
    assert not errors, "\n  ".join(["new experiment records:"] + errors)


# ----------------------------------------------------------------------------- test-suite admission
# Rule replaced: "check cpu-budget before running CPU-heavy work". run_tests.sh now admits at most N suites at once and
# only above a memory floor (see the comment in the script).

_RUN_TESTS = ROOT / "scripts" / "run_tests.sh"


def _admit(tmp_path: Path, **env_over: str) -> subprocess.CompletedProcess:
    import os

    env = dict(os.environ, PIPELINE_TEST_WORKERS="1", PIPELINE_TEST_ADMIT_ONLY="1", PIPELINE_TEST_MAX_WAIT_S="0",
               PIPELINE_TEST_SLOT_DIR=str(tmp_path / "slots"), PIPELINE_TEST_MIN_FREE_GB="0")
    env.update(env_over)
    return subprocess.run(["bash", str(_RUN_TESTS), "fast"], env=env, capture_output=True, text=True, timeout=60)


def test_run_tests_admits_when_a_slot_is_free(tmp_path: Path) -> None:
    r = _admit(tmp_path, PIPELINE_TEST_SLOTS="2")
    assert r.returncode == 0, r.stderr
    assert "admitted slot=0" in r.stdout


def test_run_tests_refuses_when_all_slots_are_busy(tmp_path: Path) -> None:
    import fcntl

    (tmp_path / "slots").mkdir()
    with open(tmp_path / "slots" / "slot0", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = _admit(tmp_path, PIPELINE_TEST_SLOTS="1")
    assert r.returncode == 75 and "slots busy" in r.stderr, (r.returncode, r.stderr)


def test_run_tests_refuses_below_the_memory_floor(tmp_path: Path) -> None:
    r = _admit(tmp_path, PIPELINE_TEST_SLOTS="1", PIPELINE_TEST_MIN_FREE_GB="100000")
    assert r.returncode == 75 and "MemAvailable" in r.stderr, (r.returncode, r.stderr)
