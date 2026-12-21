"""`scripts/swarm_status.py worktree-audit` must not call a worktree safe to remove while it holds the only copy of
something: files in its `build/` (which git ignores) or files that the main checkout still reads.

On 1 December 2026 four worktrees were deleted whose branches read as merged and clean. All their products were in
`build/`, so git saw nothing. These tests build a small repository with one worktree of each kind.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pipeline.paths import ROOT

SWARM_SCRIPT = ROOT / "scripts" / "swarm_status.py"


def _swarm_mod():
    spec = importlib.util.spec_from_file_location("swarm_status_audit_mod", SWARM_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args], text=True)


def _repo_with_worktrees(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    main = tmp_path / "mass-spec"
    (main / "pipeline" / "evaluation").mkdir(parents=True)
    (main / "pipeline" / "results" / "old").mkdir(parents=True)
    (main / "scripts").mkdir()
    subprocess.check_call(["git", "init", "-q", "-b", "main", str(main)])
    (main / ".gitignore").write_text("/build\n*.pt\n__pycache__/\n.venv\n")
    # main's code names one sibling worktree as the default source of a build; a results script names another
    (main / "pipeline" / "evaluation" / "cube.py").write_text('SOURCE = ROOT.parent / "mass-spec-named" / "build" / "scores"\n')
    (main / "pipeline" / "results" / "old" / "script.py").write_text('OLD = "/x/mass-spec-clean/build/old"\n')
    (main / "scripts" / "notes.md").write_text("see mass-spec-clean\n")
    _git(main, "add", "-A")
    _git(main, "commit", "-q", "-m", "init")
    wts = {}
    for name in ("clean", "named", "named-2", "has-build", "has-checkpoint", "cube-source", "dirty", "unmerged"):
        wt = tmp_path / f"mass-spec-{name}"
        _git(main, "worktree", "add", "-q", "-b", name, str(wt), "main")
        wts[name] = wt
    for name in ("has-build", "named", "named-2", "cube-source"):
        (wts[name] / "build" / "run").mkdir(parents=True)
        (wts[name] / "build" / "run" / "scores.parquet").write_bytes(b"x" * 2048)
    (wts["clean"] / "build").mkdir()  # an empty build/ holds nothing
    (wts["clean"] / "pipeline" / "__pycache__").mkdir()  # a cache that git ignores holds no work
    (wts["clean"] / "pipeline" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"x")
    (wts["clean"] / ".venv").symlink_to(main)  # the one link a worktree may have
    (wts["has-checkpoint"] / "pipeline" / "run_7").mkdir()  # a checkpoint saved beside the code, outside build/
    (wts["has-checkpoint"] / "pipeline" / "run_7" / "model.pt").write_bytes(b"x" * 64)
    (wts["dirty"] / "pipeline" / "new.py").write_text("x = 1\n")
    (wts["unmerged"] / "pipeline" / "kept.py").write_text("y = 2\n")
    _git(wts["unmerged"], "add", "-A")
    _git(wts["unmerged"], "commit", "-q", "-m", "work that main lacks")
    # every worktree but `unmerged` sits at main's head; move main on so that they read as merged, not as fresh
    (main / "pipeline" / "evaluation" / "later.py").write_text("z = 3\n")
    _git(main, "add", "-A")
    _git(main, "commit", "-q", "-m", "main moves on")
    cube = main / "build" / "dev04_cube"
    cube.mkdir(parents=True)
    (cube / "manifest.json").write_text(json.dumps({"channels": {
        "ranker": {"source": str(wts["cube-source"] / "build" / "run" / "scores.parquet")},
        "live": {"source": "live:checkpoint.pt"},
    }}))
    return main, wts


def test_audit_keeps_worktrees_that_hold_build_files_or_that_main_reads(tmp_path: Path):
    mod = _swarm_mod()
    main, wts = _repo_with_worktrees(tmp_path)
    rows = {r["branch"]: r for r in mod.audit_worktrees(main, swarm_dir=None)}
    assert set(rows) == set(wts)

    assert rows["clean"]["category"] == "merged_clean"  # git clean, an empty build/, and only a results script and a note name it
    assert rows["clean"]["has_build_files"] is False and rows["clean"]["read_by_main"] == []

    assert rows["has-build"]["category"] == "merged_has_outputs"  # git cannot see build/, so git alone would call it clean
    assert rows["has-build"]["dirty_files"] == 0 and rows["has-build"]["has_build_files"] is True and rows["has-build"]["build_mb"] >= 1

    assert rows["has-checkpoint"]["category"] == "merged_has_outputs"  # `*.pt` is ignored anywhere in the tree
    assert rows["has-checkpoint"]["dirty_files"] == 0 and rows["has-checkpoint"]["has_build_files"] is False
    assert rows["has-checkpoint"]["ignored_outputs"] == ["pipeline/run_7/model.pt"]
    assert rows["clean"]["ignored_outputs"] == []  # the cache and the .venv link are not outputs

    assert rows["named"]["category"] == "read_by_main"
    assert rows["named"]["read_by_main"] == ["named in pipeline/evaluation/cube.py"]
    assert rows["named-2"]["category"] == "merged_has_outputs"  # "mass-spec-named" in main's code is not "mass-spec-named-2"

    assert rows["cube-source"]["category"] == "read_by_main"
    assert rows["cube-source"]["read_by_main"] == ["the dev04 cube's channel ranker was built from it"]

    assert rows["dirty"]["category"] == "merged_dirty" and rows["dirty"]["dirty_files"] == 1
    assert rows["unmerged"]["category"] == "unmerged_clean"


def test_audit_counts_only_safe_worktrees_as_reclaimable_and_says_why(tmp_path: Path):
    main, wts = _repo_with_worktrees(tmp_path)
    script = main / "scripts" / "swarm_status.py"  # the tool audits the repository it sits in
    shutil.copy(SWARM_SCRIPT, script)

    def run(*args: str) -> str:
        env = {"MASS_SPEC_SWARM_DIR": str(tmp_path / "swarm"), "PATH": os.environ["PATH"]}
        return subprocess.run([sys.executable, str(script), *args], cwd=main, capture_output=True, text=True, check=True, env=env).stdout

    aud = json.loads(run("--json", "worktree-audit"))
    by_branch = {r["branch"]: r for r in aud["worktrees"]}
    assert aud["merged_clean_mb"] == sum(r["size_mb"] for r in aud["worktrees"] if r["category"] == "merged_clean") == by_branch["clean"]["size_mb"]
    text = run("worktree-audit")
    assert "BuildMB" in text and "merged, clean and with no build outputs" in text
    assert "cube-source: the dev04 cube's channel ranker was built from it" in text
    assert "named: named in pipeline/evaluation/cube.py" in text
    assert "merged_has_outputs: git is clean, but the worktree holds files that git does not track" in text
    assert "has-checkpoint: outside build/: pipeline/run_7/model.pt" in text
    assert all(wt.is_dir() for wt in wts.values())  # the audit only reads: every worktree is still there


def test_audit_survives_a_missing_or_broken_cube_manifest(tmp_path: Path):
    mod = _swarm_mod()
    main, wts = _repo_with_worktrees(tmp_path)
    (main / "build" / "dev04_cube" / "manifest.json").write_text("{not json")
    rows = {r["branch"]: r for r in mod.audit_worktrees(main, swarm_dir=None)}
    assert rows["cube-source"]["category"] == "merged_has_outputs" and rows["named"]["category"] == "read_by_main"
    (main / "build" / "dev04_cube" / "manifest.json").unlink()
    assert mod._read_by_main(main, wts["cube-source"]) == []
    assert mod._has_build_files(tmp_path / "no-such-worktree") is False
