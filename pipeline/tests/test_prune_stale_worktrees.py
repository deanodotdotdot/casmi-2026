"""Unit tests for `scripts/prune_stale_worktrees.py`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prune_stale_worktrees as PSW  # noqa: E402
import swarm_status as SS  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    res = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(cwd), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _make_synthetic_worktree_repo(tmp_path: Path) -> dict[str, Path]:
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare", "-b", "main")

    main_repo = tmp_path / "mass-spec"
    main_repo.mkdir()
    _git(main_repo, "init", "-b", "main")
    _git(main_repo, "remote", "add", "origin", str(origin))

    # Tracked files including .gitignore (build/ ignored), active profile, and helper code
    (main_repo / ".gitignore").write_text("build/\n", encoding="utf-8")
    (main_repo / "pipeline" / "profiles").mkdir(parents=True)
    (main_repo / "pipeline" / "profiles" / "active.json").write_text(
        json.dumps(
            {
                "missing_ref": "$INPUTS/uninstalled_model/ckpt.pt",
                "installed_ref": "$INPUTS/installed_model/ckpt.pt",
            }
        ),
        encoding="utf-8",
    )
    (main_repo / "pipeline" / "helper.py").write_text(
        'SOURCE = "/home/test/mass-spec-wt-read-by-main/build/cache.parquet"\n',
        encoding="utf-8",
    )
    (main_repo / "README.md").write_text("# synthetic\n", encoding="utf-8")
    (main_repo / "build" / "installed_model").mkdir(parents=True)
    (main_repo / "build" / "installed_model" / "ckpt.pt").write_bytes(b"ok")

    _git(main_repo, "add", ".gitignore", "pipeline/profiles/active.json", "pipeline/helper.py", "README.md")
    _git(main_repo, "commit", "-m", "initial main")
    _git(main_repo, "push", "-u", "origin", "main")

    paths: dict[str, Path] = {"origin": origin, "main": main_repo}

    def _add_wt(key: str, folder: str, branch: str, *, push: bool = False, commit_msg: str | None = None) -> Path:
        wt = tmp_path / folder
        _git(main_repo, "worktree", "add", "-b", branch, str(wt), "main")
        if commit_msg:
            (wt / f"{key}.txt").write_text(f"{key}\n", encoding="utf-8")
            _git(wt, "add", f"{key}.txt")
            _git(wt, "commit", "-m", commit_msg)
        if push:
            _git(wt, "push", "-u", "origin", branch)
        paths[key] = wt
        return wt

    # 1. Current worktree
    _add_wt("current", "mass-spec-wt-current", "wt-current", push=True)

    # 2. Active swarm claim (clean & pushed, but actively claimed)
    _add_wt("claimed", "mass-spec-wt-claimed", "wt-claimed", push=True)

    # 3. Dirty worktree (pushed, with untracked file)
    wt_dirty = _add_wt("dirty", "mass-spec-wt-dirty", "wt-dirty", push=True)
    (wt_dirty / "untracked.tmp").write_text("dirty\n", encoding="utf-8")

    # 4. Unpushed local commit (not merged into main, not pushed to origin)
    _add_wt("unpushed", "mass-spec-wt-unpushed", "wt-unpushed", push=False, commit_msg="local only")

    # 5. Clean pushed worktree referenced by running process args
    _add_wt("proc_args", "mass-spec-wt-proc-args", "wt-proc-args", push=True)

    # 6. Clean pushed worktree referenced by running process cwd
    _add_wt("proc_cwd", "mass-spec-wt-proc-cwd", "wt-proc-cwd", push=True)

    # 7. Clean pushed worktree named in main's tracked pipeline/helper.py (read_by_main)
    _add_wt("read_by_main", "mass-spec-wt-read-by-main", "wt-read-by-main", push=True)

    # 8. Clean pushed worktree holding an UN-INSTALLED build/ artifact referenced by active profile
    wt_uninst = _add_wt("uninstalled_build", "mass-spec-wt-uninstalled-build", "wt-uninstalled-build", push=True)
    (wt_uninst / "build" / "uninstalled_model").mkdir(parents=True)
    (wt_uninst / "build" / "uninstalled_model" / "ckpt.pt").write_bytes(b"only-here")

    # 9. Clean pushed worktree holding an ALREADY-INSTALLED build/ artifact (SAFE_TO_PRUNE)
    wt_inst = _add_wt("installed_build", "mass-spec-wt-installed-build", "wt-installed-build", push=True)
    (wt_inst / "build" / "installed_model").mkdir(parents=True)
    (wt_inst / "build" / "installed_model" / "ckpt.pt").write_bytes(b"duplicate")

    # 10. Clean merged worktree (SAFE_TO_PRUNE)
    _add_wt("clean_merged", "mass-spec-wt-clean-merged", "wt-clean-merged", push=False)

    # 11. Clean unmerged-but-pushed worktree (SAFE_TO_PRUNE)
    _add_wt("clean_pushed", "mass-spec-wt-clean-pushed", "wt-clean-pushed", push=True, commit_msg="archived branch")

    # 12. Detached worktree OUTSIDE /tmp/claude-* (KEEP fail-closed)
    wt_det_norm = tmp_path / "mass-spec-detached-normal"
    _git(main_repo, "worktree", "add", "--detach", str(wt_det_norm), "main")
    paths["detached_normal"] = wt_det_norm

    # 13. Leaked detached worktree under tmp_claude (SAFE_TO_PRUNE even with scratch log)
    wt_tmp_stale = tmp_path / "tmp_claude-1001" / "s" / "999" / "br_ref"
    wt_tmp_stale.parent.mkdir(parents=True)
    _git(main_repo, "worktree", "add", "--detach", str(wt_tmp_stale), "main")
    (wt_tmp_stale / "smoke_off.log").write_text("scratch\n", encoding="utf-8")
    paths["tmp_claude_stale"] = wt_tmp_stale

    # 14. Detached worktree under tmp_claude WITH an active running process (KEEP)
    wt_tmp_active = tmp_path / "tmp_claude-1001" / "s" / "999" / "active_ref"
    _git(main_repo, "worktree", "add", "--detach", str(wt_tmp_active), "main")
    paths["tmp_claude_active"] = wt_tmp_active

    # Swarm claims: 1 active claim (`wt-claimed`) and 1 stale claim (`wt-clean-pushed`)
    swarm_dir = tmp_path / "mass-spec-swarm"
    cdir = swarm_dir / "claims"
    cdir.mkdir(parents=True)
    now_iso = SS._utc_now()
    (cdir / "wt-claimed.json").write_text(
        json.dumps(
            {
                "branch": "wt-claimed",
                "worktree": str(paths["claimed"]),
                "heartbeat_utc": now_iso,
                "pid": None,
                "status": "running",
            }
        ),
        encoding="utf-8",
    )
    (cdir / "wt-clean-pushed.json").write_text(
        json.dumps(
            {
                "branch": "wt-clean-pushed",
                "worktree": str(paths["clean_pushed"]),
                "heartbeat_utc": "2025-01-01T00:00:00Z",
                "pid": 99999999,
                "status": "running",
            }
        ),
        encoding="utf-8",
    )
    paths["swarm_dir"] = swarm_dir
    return paths


def test_parse_worktree_list_handles_branches_detached_locked_prunable():
    sample = (
        "worktree /repo/main\n"
        "HEAD 1111111111111111111111111111111111111111\n"
        "branch refs/heads/main\n"
        "\n"
        "worktree /tmp/claude-1001/s/1/br_ref\n"
        "HEAD 2222222222222222222222222222222222222222\n"
        "detached\n"
        "\n"
        "worktree /repo/locked-wt\n"
        "HEAD 3333333333333333333333333333333333333333\n"
        "branch refs/heads/feat/locked\n"
        "locked manual lock\n"
        "\n"
        "worktree /repo/gone-wt\n"
        "HEAD 4444444444444444444444444444444444444444\n"
        "branch refs/heads/feat/gone\n"
        "prunable gitdir file points to non-existent location\n"
    )
    parsed = PSW.parse_worktree_list(sample)
    assert len(parsed) == 4
    assert parsed[0]["branch"] == "main" and parsed[0]["detached"] is False
    assert parsed[1]["branch"] == "(detached)" and parsed[1]["detached"] is True
    assert parsed[2]["branch"] == "feat/locked" and parsed[2]["locked"] is True
    assert parsed[3]["branch"] == "feat/gone" and parsed[3]["prunable"] is True


def test_find_matching_processes_strict_boundaries_and_cwd():
    wt = Path("/home/dean/mass-spec-foo")
    procs = [
        {"pid": 101, "args": "python /home/dean/mass-spec-foo-2/run.py", "cwd": "/home/dean/mass-spec-foo-2"},
        {"pid": 102, "args": "/home/dean/mass-spec-foo/.venv/bin/python -I run.py", "cwd": "/home/dean"},
        {"pid": 103, "args": "bash", "cwd": "/home/dean/mass-spec-foo/pipeline"},
        {"pid": 104, "args": "python --dir=/home/dean/mass-spec-foo", "cwd": "/tmp"},
    ]
    hits = PSW.find_matching_processes(wt, procs)
    hit_pids = {h["pid"]: h["matched_by"] for h in hits}
    assert 101 not in hit_pids  # strict boundary: mass-spec-foo must NOT match mass-spec-foo-2
    assert hit_pids[102] == ["args"]
    assert hit_pids[103] == ["cwd"]
    assert hit_pids[104] == ["args"]


def test_prune_plan_all_safety_gates_and_execute_removes_only_safe(tmp_path: Path):
    paths = _make_synthetic_worktree_repo(tmp_path)
    tmp_prefix = str(tmp_path / "tmp_claude-")

    fake_procs = [
        {"pid": 5001, "args": f"{paths['proc_args']}/.venv/bin/python run.py", "cwd": str(tmp_path)},
        {"pid": 5002, "args": "bash", "cwd": str(paths["proc_cwd"])},
        {"pid": 5003, "args": f"python {paths['tmp_claude_active']}/smoke.py", "cwd": str(tmp_path)},
        # Prefix-collision trap: mentions mass-spec-wt-clean-merged-extra, NOT mass-spec-wt-clean-merged
        {"pid": 5004, "args": f"python {paths['clean_merged']}-extra/run.py", "cwd": f"{paths['clean_merged']}-extra"},
    ]

    plan = PSW.build_prune_plan(
        paths["main"],
        swarm_dir=paths["swarm_dir"],
        current_worktree=paths["current"],
        processes=fake_procs,
        size_mb_fn=lambda p: 100 if p.exists() else 0,
        tmp_prefixes=(tmp_prefix,),
    )
    assert plan["schema_version"] == PSW.SCHEMA_VERSION
    assert plan["dry_run"] is True

    by_path = {e["path"]: e for e in plan["worktrees"]}

    # Verify every KEEP gate fires for the exact right reason
    assert by_path[str(paths["main"])]["status"] == "KEEP"
    assert "main_checkout" in by_path[str(paths["main"])]["keep_reasons"]

    assert by_path[str(paths["current"])]["status"] == "KEEP"
    assert "current_worktree" in by_path[str(paths["current"])]["keep_reasons"]

    assert by_path[str(paths["claimed"])]["status"] == "KEEP"
    assert "active_swarm_claim" in by_path[str(paths["claimed"])]["keep_reasons"]

    assert by_path[str(paths["dirty"])]["status"] == "KEEP"
    assert any(r.startswith("dirty_working_tree:") for r in by_path[str(paths["dirty"])]["keep_reasons"])

    assert by_path[str(paths["unpushed"])]["status"] == "KEEP"
    assert "unpushed_and_unmerged" in by_path[str(paths["unpushed"])]["keep_reasons"]

    assert by_path[str(paths["proc_args"])]["status"] == "KEEP"
    assert any(r.startswith("running_processes:") for r in by_path[str(paths["proc_args"])]["keep_reasons"])

    assert by_path[str(paths["proc_cwd"])]["status"] == "KEEP"
    assert any(r.startswith("running_processes:") for r in by_path[str(paths["proc_cwd"])]["keep_reasons"])

    assert by_path[str(paths["read_by_main"])]["status"] == "KEEP"
    assert any(r.startswith("read_by_main:") for r in by_path[str(paths["read_by_main"])]["keep_reasons"])

    assert by_path[str(paths["uninstalled_build"])]["status"] == "KEEP"
    assert any(r.startswith("uninstalled_build_refs:") for r in by_path[str(paths["uninstalled_build"])]["keep_reasons"])

    assert by_path[str(paths["detached_normal"])]["status"] == "KEEP"
    assert "detached_non_tmp_head" in by_path[str(paths["detached_normal"])]["keep_reasons"]

    assert by_path[str(paths["tmp_claude_active"])]["status"] == "KEEP"
    assert any(r.startswith("running_processes:") for r in by_path[str(paths["tmp_claude_active"])]["keep_reasons"])

    # Verify exact SAFE_TO_PRUNE set (4 entries)
    expected_safe = {
        str(paths["installed_build"]),
        str(paths["clean_merged"]),
        str(paths["clean_pushed"]),
        str(paths["tmp_claude_stale"]),
    }
    actual_safe = set(plan["safe_to_prune_paths"])
    assert actual_safe == expected_safe
    assert by_path[str(paths["tmp_claude_stale"])]["prune_reason"] == "leaked_tmp_claude_detached"
    assert by_path[str(paths["clean_merged"])]["prune_reason"] == "clean_merged_unreferenced"
    assert by_path[str(paths["clean_pushed"])]["prune_reason"] == "clean_pushed_unreferenced"
    assert plan["summary"]["safe_to_prune_count"] == 4
    assert plan["summary"]["reclaimable_mb"] == 400

    # Dry-run execution must touch NOTHING on disk
    dry_res = PSW.execute_prune_plan(plan, main_repo=paths["main"], dry_run=True)
    assert dry_res["executed"] is False
    assert all(Path(p).exists() for p in expected_safe)

    # Defense-in-depth guard: forged SAFE_TO_PRUNE on main must be refused
    forged_plan = {
        "worktrees": [
            {**by_path[str(paths["main"])], "status": "SAFE_TO_PRUNE", "keep_reasons": []},
        ]
    }
    forged_res = PSW.execute_prune_plan(forged_plan, main_repo=paths["main"], dry_run=False)
    assert len(forged_res["removed"]) == 0
    assert len(forged_res["failed"]) == 1
    assert paths["main"].exists()

    # Real --execute removes ONLY the 4 SAFE_TO_PRUNE worktrees and leaves every KEEP worktree intact
    exec_res = PSW.execute_prune_plan(plan, main_repo=paths["main"], dry_run=False)
    assert exec_res["executed"] is True
    assert exec_res["failed"] == []
    assert len(exec_res["removed"]) == 4
    assert exec_res["reclaimed_mb"] == 400
    assert exec_res["git_worktree_prune_rc"] == 0

    for p in expected_safe:
        assert not Path(p).exists(), f"SAFE_TO_PRUNE worktree still exists: {p}"

    keep_keys = (
        "main",
        "current",
        "claimed",
        "dirty",
        "unpushed",
        "proc_args",
        "proc_cwd",
        "read_by_main",
        "uninstalled_build",
        "detached_normal",
        "tmp_claude_active",
    )
    for k in keep_keys:
        assert paths[k].exists(), f"KEEP worktree was unexpectedly removed: {k} ({paths[k]})"

    remaining_wts = {str(w["path"]) for w in PSW.parse_worktree_list(_git(paths["main"], "worktree", "list", "--porcelain"))}
    assert remaining_wts == {str(paths[k]) for k in keep_keys}


def test_cli_default_is_dry_run_and_writes_out_json(tmp_path: Path):
    paths = _make_synthetic_worktree_repo(tmp_path)
    out_json = tmp_path / "plan.json"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "prune_stale_worktrees.py"),
            "--repo",
            str(paths["main"]),
            "--swarm-dir",
            str(paths["swarm_dir"]),
            "--current-worktree",
            str(paths["current"]),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY-RUN (no worktrees modified)" in res.stdout
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["schema_version"] == PSW.SCHEMA_VERSION
    assert "main" in payload["kept_branches"]
    assert "wt-current" in payload["kept_branches"]
    assert "wt-claimed" in payload["kept_branches"]
    # Zero directories removed under default --dry-run
    assert paths["clean_merged"].exists()
    assert paths["clean_pushed"].exists()
    assert paths["installed_build"].exists()

    # Flag parsing: default is dry-run, --execute flips it, combining both is rejected
    assert PSW.build_arg_parser().parse_args([]).execute is False
    assert PSW.build_arg_parser().parse_args(["--dry-run"]).execute is False
    assert PSW.build_arg_parser().parse_args(["--execute"]).execute is True
    with pytest.raises(SystemExit):
        PSW.build_arg_parser().parse_args(["--dry-run", "--execute"])


def test_execute_rechecks_dirty_status_and_never_retries_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    paths = _make_synthetic_worktree_repo(tmp_path)
    tmp_prefix = str(tmp_path / "tmp_claude-")
    fake_procs = [
        {"pid": 5001, "args": f"{paths['proc_args']}/.venv/bin/python run.py", "cwd": str(tmp_path)},
        {"pid": 5002, "args": "bash", "cwd": str(paths["proc_cwd"])},
        {"pid": 5003, "args": f"python {paths['tmp_claude_active']}/smoke.py", "cwd": str(tmp_path)},
    ]
    plan = PSW.build_prune_plan(
        paths["main"],
        swarm_dir=paths["swarm_dir"],
        current_worktree=paths["current"],
        processes=fake_procs,
        size_mb_fn=lambda p: 100 if p.exists() else 0,
        tmp_prefixes=(tmp_prefix,),
    )
    assert set(plan["safe_to_prune_paths"]) == {
        str(paths["installed_build"]),
        str(paths["clean_merged"]),
        str(paths["clean_pushed"]),
        str(paths["tmp_claude_stale"]),
    }

    # Mutate three SAFE_TO_PRUNE worktrees AFTER the scan:
    # - clean_pushed gains an untracked file
    # - clean_merged gains an edited tracked file
    # - tmp_claude_stale gains an edited tracked file
    (paths["clean_pushed"] / "late_wip.py").write_text("wip = 1\n", encoding="utf-8")
    (paths["clean_merged"] / "README.md").write_text("# edited after scan\n", encoding="utf-8")
    (paths["tmp_claude_stale"] / "README.md").write_text("# edited tmp tracked\n", encoding="utf-8")

    real_git = PSW._git
    remove_calls: list[tuple[str, ...]] = []

    def _spy_git(repo: Path, *args: str, check: bool = True):
        if len(args) >= 2 and args[0] == "worktree" and args[1] == "remove":
            remove_calls.append(args)
        return real_git(repo, *args, check=check)

    monkeypatch.setattr(PSW, "_git", _spy_git)
    exec_res = PSW.execute_prune_plan(plan, main_repo=paths["main"], dry_run=False)

    assert [r["path"] for r in exec_res["removed"]] == [str(paths["installed_build"])]
    assert not paths["installed_build"].exists()
    # Ignored build/ worktree removed cleanly without --force; dirty ones never reached git worktree remove.
    assert remove_calls == [("worktree", "remove", str(paths["installed_build"]))]

    failed_by_path = {f["path"]: f["error"] for f in exec_res["failed"]}
    assert set(failed_by_path) == {
        str(paths["clean_pushed"]),
        str(paths["clean_merged"]),
        str(paths["tmp_claude_stale"]),
    }
    assert "became dirty after scan" in failed_by_path[str(paths["clean_pushed"])]
    assert "became dirty after scan" in failed_by_path[str(paths["clean_merged"])]
    assert "edited/staged tracked files" in failed_by_path[str(paths["tmp_claude_stale"])]

    assert (paths["clean_pushed"] / "late_wip.py").read_text(encoding="utf-8") == "wip = 1\n"
    assert (paths["clean_merged"] / "README.md").read_text(encoding="utf-8") == "# edited after scan\n"
    assert (paths["tmp_claude_stale"] / "README.md").read_text(encoding="utf-8") == "# edited tmp tracked\n"

    # Simulate a TOCTOU race where git status passes yet plain `git worktree remove` fails:
    # verify execute_prune_plan NEVER retries with `--force`.
    wt_race = tmp_path / "mass-spec-wt-race"
    _git(paths["main"], "worktree", "add", "-b", "wt-race", str(wt_race), "main")
    _git(wt_race, "push", "-u", "origin", "wt-race")

    monkeypatch.setattr(PSW, "_git", real_git)
    race_plan = PSW.build_prune_plan(
        paths["main"],
        swarm_dir=paths["swarm_dir"],
        current_worktree=paths["current"],
        processes=fake_procs,
        size_mb_fn=lambda p: 100 if p.exists() else 0,
        tmp_prefixes=(tmp_prefix,),
    )
    assert str(wt_race) in race_plan["safe_to_prune_paths"]
    single_race_plan = {
        "worktrees": [e for e in race_plan["worktrees"] if e["path"] == str(wt_race)],
    }

    race_remove_calls: list[tuple[str, ...]] = []

    def _fail_remove_git(repo: Path, *args: str, check: bool = True):
        if len(args) >= 2 and args[0] == "worktree" and args[1] == "remove":
            race_remove_calls.append(args)
            return subprocess.CompletedProcess(
                ["git", *args],
                returncode=128,
                stdout="",
                stderr="fatal: contains modified or untracked files, use --force to delete it\n",
            )
        return real_git(repo, *args, check=check)

    monkeypatch.setattr(PSW, "_git", _fail_remove_git)
    race_res = PSW.execute_prune_plan(single_race_plan, main_repo=paths["main"], dry_run=False)

    assert race_remove_calls == [("worktree", "remove", str(wt_race))]
    assert all("--force" not in call for call in race_remove_calls)
    assert race_res["removed"] == []
    assert len(race_res["failed"]) == 1
    assert race_res["failed"][0]["path"] == str(wt_race)
    assert wt_race.exists()


def test_tmp_claude_detached_requires_clean_tracked_and_branch_reachable_head(tmp_path: Path):
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare", "-b", "main")

    main_repo = tmp_path / "mass-spec"
    main_repo.mkdir()
    _git(main_repo, "init", "-b", "main")
    _git(main_repo, "remote", "add", "origin", str(origin))
    (main_repo / "README.md").write_text("# base\n", encoding="utf-8")
    _git(main_repo, "add", "README.md")
    _git(main_repo, "commit", "-m", "initial")
    _git(main_repo, "push", "-u", "origin", "main")

    # Local-only branch (unpushed)
    _git(main_repo, "checkout", "-b", "local-only-feat")
    (main_repo / "local.txt").write_text("local\n", encoding="utf-8")
    _git(main_repo, "add", "local.txt")
    _git(main_repo, "commit", "-m", "local only commit")
    local_sha = _git(main_repo, "rev-parse", "HEAD").strip()

    # Remote-only branch (pushed to origin, then local branch deleted)
    _git(main_repo, "checkout", "-b", "remote-only-feat", "main")
    (main_repo / "remote.txt").write_text("remote\n", encoding="utf-8")
    _git(main_repo, "add", "remote.txt")
    _git(main_repo, "commit", "-m", "remote only commit")
    remote_sha = _git(main_repo, "rev-parse", "HEAD").strip()
    _git(main_repo, "push", "-u", "origin", "remote-only-feat")
    _git(main_repo, "checkout", "main")
    _git(main_repo, "branch", "-D", "remote-only-feat")

    tmp_base = tmp_path / "tmp_claude-1001" / "s" / "42"
    tmp_base.mkdir(parents=True)
    tmp_prefix = str(tmp_path / "tmp_claude-")

    # 1. Reachable via local branch + untracked log -> SAFE_TO_PRUNE
    wt_ok_local = tmp_base / "ok_local"
    _git(main_repo, "worktree", "add", "--detach", str(wt_ok_local), local_sha)
    (wt_ok_local / "smoke_off.log").write_text("ok\n", encoding="utf-8")

    # 2. Reachable via remote-only branch + untracked log -> SAFE_TO_PRUNE
    wt_ok_remote = tmp_base / "ok_remote"
    _git(main_repo, "worktree", "add", "--detach", str(wt_ok_remote), remote_sha)
    (wt_ok_remote / "smoke_off.log").write_text("ok\n", encoding="utf-8")

    # 3. Unstaged edit to tracked file (+ untracked log) -> KEEP
    wt_edited = tmp_base / "edited_tracked"
    _git(main_repo, "worktree", "add", "--detach", str(wt_edited), "main")
    (wt_edited / "README.md").write_text("# modified\n", encoding="utf-8")
    (wt_edited / "smoke_off.log").write_text("log\n", encoding="utf-8")

    # 4. Staged edit to tracked file -> KEEP
    wt_staged_edit = tmp_base / "staged_edit"
    _git(main_repo, "worktree", "add", "--detach", str(wt_staged_edit), "main")
    (wt_staged_edit / "README.md").write_text("# staged change\n", encoding="utf-8")
    _git(wt_staged_edit, "add", "README.md")

    # 5. Staged new file -> KEEP
    wt_staged_new = tmp_base / "staged_new"
    _git(main_repo, "worktree", "add", "--detach", str(wt_staged_new), "main")
    (wt_staged_new / "staged_wip.py").write_text("x = 1\n", encoding="utf-8")
    _git(wt_staged_new, "add", "staged_wip.py")

    # 6. Clean detached worktree whose HEAD commit is unreachable from any local/remote branch -> KEEP
    wt_unreachable = tmp_base / "unreachable_head"
    _git(main_repo, "worktree", "add", "--detach", str(wt_unreachable), "main")
    (wt_unreachable / "orphan.txt").write_text("unbranched commit\n", encoding="utf-8")
    _git(wt_unreachable, "add", "orphan.txt")
    _git(wt_unreachable, "commit", "-m", "detached-only commit")

    # 7. Clean reachable at scan time, but receives an unbranched detached commit BEFORE execute
    wt_toctou_commit = tmp_base / "toctou_commit"
    _git(main_repo, "worktree", "add", "--detach", str(wt_toctou_commit), "main")
    (wt_toctou_commit / "smoke_off.log").write_text("log\n", encoding="utf-8")

    swarm_dir = tmp_path / "swarm"
    swarm_dir.mkdir()
    plan = PSW.build_prune_plan(
        main_repo,
        swarm_dir=swarm_dir,
        current_worktree=main_repo,
        processes=[],
        size_mb_fn=lambda p: 10 if p.exists() else 0,
        tmp_prefixes=(tmp_prefix,),
    )
    by_path = {e["path"]: e for e in plan["worktrees"]}

    assert set(plan["safe_to_prune_paths"]) == {
        str(wt_ok_local),
        str(wt_ok_remote),
        str(wt_toctou_commit),
    }
    for ok_p in (wt_ok_local, wt_ok_remote):
        entry = by_path[str(ok_p)]
        assert entry["status"] == "SAFE_TO_PRUNE"
        assert entry["tracked_dirty_files"] == 0
        assert entry["untracked_files"] == 1
        assert entry["head_reachable_from_branch"] is True

    for dirty_p in (wt_edited, wt_staged_edit, wt_staged_new):
        entry = by_path[str(dirty_p)]
        assert entry["status"] == "KEEP"
        assert entry["tracked_dirty_files"] == 1
        assert "dirty_tracked_files:1" in entry["keep_reasons"]

    unreach_entry = by_path[str(wt_unreachable)]
    assert unreach_entry["status"] == "KEEP"
    assert unreach_entry["dirty_files"] == 0
    assert unreach_entry["head_reachable_from_branch"] is False
    assert "detached_head_unreachable_from_branches" in unreach_entry["keep_reasons"]

    # Mutate wt_toctou_commit after scan with a new unbranched commit on detached HEAD
    (wt_toctou_commit / "late_commit.txt").write_text("save me\n", encoding="utf-8")
    _git(wt_toctou_commit, "add", "late_commit.txt")
    _git(wt_toctou_commit, "commit", "-m", "late detached commit")

    exec_res = PSW.execute_prune_plan(plan, main_repo=main_repo, dry_run=False)
    assert {r["path"] for r in exec_res["removed"]} == {str(wt_ok_local), str(wt_ok_remote)}
    assert not wt_ok_local.exists()
    assert not wt_ok_remote.exists()

    assert len(exec_res["failed"]) == 1
    assert exec_res["failed"][0]["path"] == str(wt_toctou_commit)
    assert "not reachable from any branch" in exec_res["failed"][0]["error"]
    assert wt_toctou_commit.exists()
    for kept_p in (wt_edited, wt_staged_edit, wt_staged_new, wt_unreachable):
        assert kept_p.exists()
