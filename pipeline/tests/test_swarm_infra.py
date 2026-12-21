"""Unit tests for multi-agent swarm infrastructure:
- `scripts/swarm_status.py` (claims without short-lived PIDs, normalized multi-path overlap warnings,
  heartbeats + dead-PID clearing, stale detection, release/archive, flock-safe `runs.jsonl` logging,
  `--limit 0`/negative handling, pre/post subcommand flag parity, corrupt JSON resilience, graveyard
  schema, and read-only `worktree-audit` active-claim classification)
- `scripts/new_worktree.sh` (non-integer/negative `--min-free-gb` validation, `--track` & arg validation,
  free-disk refusal guard, `--allow-low-disk`, non-stale automatic claim creation)
- `pipeline/tests/conftest.py` (xdist worker thread clamping & invalid `PIPELINE_TEST_THREADS` fallback)
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SWARM_SCRIPT = ROOT / "scripts" / "swarm_status.py"
NEW_WORKTREE = ROOT / "scripts" / "new_worktree.sh"
RUN_TESTS = ROOT / "scripts" / "run_tests.sh"
GRAVEYARD = ROOT / "pipeline" / "docs" / "graveyard.jsonl"


def _load_swarm_mod():
    spec = importlib.util.spec_from_file_location("swarm_status_mod", SWARM_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_graveyard_jsonl_valid_and_seeded():
    assert GRAVEYARD.is_file()
    lines = [ln.strip() for ln in GRAVEYARD.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 10
    mod = _load_swarm_mod()
    seen_ids = set()
    for ln in lines:
        rec = json.loads(ln)
        for req in ("id", "date", "track", "idea", "verdict", "evidence", "why_failed", "rule", "ref"):
            assert req in rec and str(rec[req]).strip(), f"missing/empty {req!r} in {rec}"
        assert rec["track"] in mod.VALID_TRACKS
        assert rec["id"] not in seen_ids
        seen_ids.add(rec["id"])


def test_swarm_claim_without_pid_stays_fresh_and_warns_on_normalized_multi_overlaps(tmp_path):
    swarm_dir = tmp_path / "swarm"
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm_dir)}

    # 1. Claim WITHOUT --pid must NOT record short-lived CLI PID and must stay non-stale!
    r1 = subprocess.run(
        [
            sys.executable,
            str(SWARM_SCRIPT),
            "claim",
            "--branch",
            "exp-track1-aprior",
            "--track",
            "track1",
            "--hypothesis",
            "Enable APRIOR Rank-1 unlocked",
            "--owns",
            "./pipeline/aprior/,pipeline//isomer_rank/fusion.py",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "claimed exp-track1-aprior" in r1.stdout
    assert "overlap" not in r1.stderr.lower()
    rec1 = json.loads((swarm_dir / "claims" / "exp-track1-aprior.json").read_text(encoding="utf-8"))
    assert rec1["pid"] is None
    assert rec1["owns"] == ["pipeline/aprior", "pipeline/isomer_rank/fusion.py"]

    # 2. Duplicate claim without --force is refused; invalid slug returns exit 2
    assert subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "exp-track1-aprior", "--track", "track1"],
        env=env, capture_output=True, text=True,
    ).returncode == 2
    assert subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "///", "--track", "track1"],
        env=env, capture_output=True, text=True,
    ).returncode == 2

    # 3. Second claim WITHOUT --pid overlapping on TWO paths must emit overlap warnings for BOTH!
    r2 = subprocess.run(
        [
            sys.executable,
            str(SWARM_SCRIPT),
            "claim",
            "--branch",
            "exp-track1-e180x",
            "--track",
            "track1",
            "--owns",
            "pipeline/isomer_rank/fusion.py,pipeline/aprior/scorer.py",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert r2.stderr.count("WARNING: ownership overlap") == 2
    assert "exp-track1-aprior" in r2.stderr

    # 4. Heartbeat updates status, note, and warns on newly overlapping --owns
    r_hb = subprocess.run(
        [
            sys.executable,
            str(SWARM_SCRIPT),
            "heartbeat",
            "--branch",
            "exp-track1-aprior",
            "--status",
            "review",
            "--note",
            "awaiting independent review",
            "--owns",
            "pipeline/aprior/,pipeline/isomer_rank/fusion.py",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "WARNING: ownership overlap" in r_hb.stderr
    rec = json.loads((swarm_dir / "claims" / "exp-track1-aprior.json").read_text(encoding="utf-8"))
    assert rec["status"] == "review"
    assert rec["note"] == "awaiting independent review"

    # 5. Log two judged runs atomically
    for i, verdict in enumerate(("DROP", "KEEP")):
        subprocess.run(
            [
                sys.executable,
                str(SWARM_SCRIPT),
                "log-run",
                "--branch",
                "exp-track1-aprior",
                "--track",
                "track1",
                "--verdict",
                verdict,
                "--summary",
                f"run {i}",
                "--metrics-json",
                json.dumps({"idx": i}),
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    # 6. Pre-subcommand flags (`--track track1 --json show`) must match post-subcommand flags!
    r_pre = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "--track", "track1", "--json", "show"],
        env=env, check=True, capture_output=True, text=True,
    )
    payload = json.loads(r_pre.stdout)
    assert payload["track_filter"] == "track1"
    assert len(payload["active_claims"]) == 2
    assert all(c["stale"] is False for c in payload["active_claims"])
    assert len(payload["overlaps"]) == 2
    assert len(payload["recent_runs"]) == 2
    assert payload["recent_runs"][0]["verdict"] == "KEEP"
    assert all(g["track"] == "track1" for g in payload["graveyard"])
    assert payload["health"]["disk_free_gb"] > 0

    # 7. --limit 0 returns empty list; --limit -1 exits 2
    r_lim0 = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show", "--limit", "0", "--json"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert json.loads(r_lim0.stdout)["recent_runs"] == []
    r_limneg = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show", "--limit", "-1", "--json"],
        env=env, capture_output=True, text=True,
    )
    assert r_limneg.returncode == 2

    # 8. Release archives claim cleanly and clears active claims/ directory
    subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "release", "--branch", "exp-track1-aprior", "--status", "merged"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert not (swarm_dir / "claims" / "exp-track1-aprior.json").exists()
    archived = list((swarm_dir / "claims_archive").glob("exp-track1-aprior_*.json"))
    assert len(archived) == 1
    arch_rec = json.loads(archived[0].read_text(encoding="utf-8"))
    assert arch_rec["status"] == "merged"
    assert "released_utc" in arch_rec


def test_swarm_stale_claim_corrupt_json_and_heartbeat_recovery(tmp_path):
    swarm_dir = tmp_path / "swarm"
    cdir = swarm_dir / "claims"
    cdir.mkdir(parents=True)
    # Non-dict JSON in claims/ and runs.jsonl must not crash show
    (cdir / "corrupt-list.json").write_text("[]\n", encoding="utf-8")
    (swarm_dir / "runs.jsonl").write_text("[]\n{bad\n", encoding="utf-8")
    # Dead PID + ancient heartbeat should be flagged stale
    (cdir / "dead-branch.json").write_text(
        json.dumps(
            {
                "branch": "dead-branch",
                "track": "track2",
                "hypothesis": "stale test",
                "owns": ["pipeline/foo.py"],
                "status": "running",
                "pid": 99999999,
                "host": os.uname().nodename,
                "started_utc": "2026-11-01T00:00:00Z",
                "heartbeat_utc": "2026-11-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm_dir)}
    r = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show", "--track", "track2", "--json"],
        env=env, check=True, capture_output=True, text=True,
    )
    payload = json.loads(r.stdout)
    assert len(payload["active_claims"]) == 1
    assert payload["active_claims"][0]["stale"] is True

    # Explicit fresh heartbeat clears dead PID and un-stales the claim
    subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "heartbeat", "--branch", "dead-branch", "--status", "running"],
        env=env, check=True, capture_output=True, text=True,
    )
    r2 = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show", "--track", "track2", "--json"],
        env=env, check=True, capture_output=True, text=True,
    )
    claim_after = json.loads(r2.stdout)["active_claims"][0]
    assert claim_after["stale"] is False
    assert claim_after["pid"] is None


def test_new_worktree_validation_disk_guard_and_fresh_claim(tmp_path):
    repo = tmp_path / "demo-repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / "scripts" / "new_worktree.sh").write_text(NEW_WORKTREE.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "scripts" / "swarm_status.py").write_text(SWARM_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    os.chmod(repo / "scripts" / "new_worktree.sh", 0o755)
    os.chmod(repo / "scripts" / "swarm_status.py", 0o755)

    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    swarm_dir = tmp_path / "swarm-state"
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm_dir)}

    # 1. Invalid --min-free-gb, --track, or >2 positional args fail upfront with exit 2
    for bad_args in (
        ["exp-bad", "--min-free-gb", "abc"],
        ["exp-bad", "--min-free-gb", "-5"],
        ["exp-bad", "--min-free-gb", "25.5"],
        ["exp-bad", "--track", "bogus"],
        ["exp-a", "main", "extra-arg"],
    ):
        rb = subprocess.run([str(repo / "scripts" / "new_worktree.sh"), *bad_args], env=env, capture_output=True, text=True)
        assert rb.returncode == 2, f"expected exit 2 for {bad_args}, got {rb.returncode}: {rb.stderr}"
        assert not (tmp_path / "demo-repo-exp-bad").exists()

    # 2. Impossible disk threshold refuses worktree creation
    r_fail = subprocess.run(
        [str(repo / "scripts" / "new_worktree.sh"), "exp-blocked", "--min-free-gb", "9999999"],
        env=env, capture_output=True, text=True,
    )
    assert r_fail.returncode == 1
    assert "ERROR: only" in r_fail.stderr
    assert not (tmp_path / "demo-repo-exp-blocked").exists()

    # 3. With --allow-low-disk, creates worktree + NON-STALE claim and worktree-audit marks it active_claimed
    r_ok = subprocess.run(
        [
            str(repo / "scripts" / "new_worktree.sh"),
            "exp-ok",
            "--min-free-gb",
            "9999999",
            "--allow-low-disk",
            "--track",
            "track1",
            "--hypothesis",
            "test claim",
            "--owns",
            "pipeline/aprior/",
        ],
        env=env, capture_output=True, text=True, check=True,
    )
    assert (tmp_path / "demo-repo-exp-ok").is_dir()
    assert (tmp_path / "demo-repo-exp-ok" / ".venv").is_symlink()
    assert "fast tests:" in r_ok.stdout

    # Verify claim is NOT stale immediately after new_worktree.sh exits!
    r_show = subprocess.run(
        [sys.executable, str(repo / "scripts" / "swarm_status.py"), "show", "--track", "track1", "--json"],
        env=env, capture_output=True, text=True, check=True,
    )
    claims = json.loads(r_show.stdout)["active_claims"]
    assert len(claims) == 1
    assert claims[0]["branch"] == "exp-ok"
    assert claims[0]["stale"] is False
    assert claims[0]["pid"] is None

    # Verify worktree-audit classifies active claimed worktree as active_claimed (not merged_clean)
    r_aud = subprocess.run(
        [sys.executable, str(repo / "scripts" / "swarm_status.py"), "--json", "worktree-audit"],
        env=env, capture_output=True, text=True, check=True,
    )
    aud = json.loads(r_aud.stdout)
    assert len(aud["worktrees"]) == 1
    assert aud["worktrees"][0]["category"] == "active_claimed"
    assert aud["merged_clean_mb"] == 0


def test_conftest_xdist_thread_clamping(monkeypatch):
    import pipeline.tests.conftest as ct

    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    saved_env = {k: os.environ.get(k) for k in thread_vars}
    torch_mod = sys.modules.get("torch")
    saved_torch_threads = torch_mod.get_num_threads() if torch_mod is not None else None
    try:
        monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
        monkeypatch.delenv("PIPELINE_TEST_THREADS", raising=False)
        assert ct._clamp_xdist_worker_threads() is True
        assert all(os.environ[k] == "1" for k in thread_vars)

        # Invalid, zero, and negative values safely fall back to "1"
        for bad in ("abc", "0", "-3", ""):
            monkeypatch.setenv("PIPELINE_TEST_THREADS", bad)
            assert ct._clamp_xdist_worker_threads() is True
            assert all(os.environ[k] == "1" for k in thread_vars)

        monkeypatch.setenv("PIPELINE_TEST_THREADS", "2")
        assert ct._clamp_xdist_worker_threads() is True
        assert all(os.environ[k] == "2" for k in thread_vars)

        monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
        assert ct._clamp_xdist_worker_threads() is False
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if torch_mod is not None and saved_torch_threads is not None:
            torch_mod.set_num_threads(saved_torch_threads)


def test_run_tests_script_help_and_usage():
    assert RUN_TESTS.is_file()
    r = subprocess.run([str(RUN_TESTS), "bad-mode"], capture_output=True, text=True)
    assert r.returncode == 2
    assert "usage:" in r.stderr


def test_audit_m7_jsonl_bad_utf8_slug_collision_and_empty_new_worktree_args(tmp_path):
    ss = _load_swarm_mod()
    # 1. _load_jsonl tolerates invalid UTF-8 bytes without crashing
    bad_jsonl = tmp_path / "runs.jsonl"
    bad_jsonl.write_bytes(b'{"branch":"ok"}\n\xff\xfe invalid utf8\n{"branch":"ok2"}\n')
    rows = ss._load_jsonl(bad_jsonl)
    assert [r["branch"] for r in rows] == ["ok", "ok2"]

    # 2. Active slug collision (`feat/a` vs `feat_a`) refused even with --force!
    swarm = tmp_path / "swarm"
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm)}
    r1 = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "feat/a", "--track", "track1", "--hypothesis", "first"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert "claimed feat/a" in r1.stdout
    r2 = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "feat_a", "--track", "track1", "--hypothesis", "collision", "--force"],
        env=env, capture_output=True, text=True,
    )
    assert r2.returncode == 2
    assert "slug collision" in r2.stderr

    # 3. new_worktree.sh accepts empty strings for --hypothesis "" and --owns "" (fails only at git/disk, not arg parse)
    r_empty = subprocess.run(
        [str(NEW_WORKTREE), "dummy", "--hypothesis", "", "--owns", "", "--help"],
        capture_output=True, text=True,
    )
    assert r_empty.returncode == 0
    assert "usage:" in r_empty.stdout

