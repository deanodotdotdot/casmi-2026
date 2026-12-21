"""Unit tests for fail-fast Colab chunk-reassembly timeouts, retries, and atomic `.tmp` safety."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pipeline import colab_client as CC


def test_compute_reassembly_timeouts_defaults_scaling_and_validation():
    # Standard bundles <= 1 GiB default to (180, 240) so 400 MB+ checkpoints never time out
    assert CC.compute_reassembly_timeouts(0) == (180, 240)
    assert CC.compute_reassembly_timeouts(100_000) == (180, 240)
    assert CC.compute_reassembly_timeouts(1 * 1024**3) == (180, 240)

    # Multi-GB bundles (> 1 GiB) scale modestly (+15s/GiB) and cap at (360, 420)
    assert CC.compute_reassembly_timeouts(1 * 1024**3 + 1) == (195, 255)
    assert CC.compute_reassembly_timeouts(2 * 1024**3) == (195, 255)
    assert CC.compute_reassembly_timeouts(3 * 1024**3) == (210, 270)
    assert CC.compute_reassembly_timeouts(20 * 1024**3) == (360, 420)

    # Explicit overrides
    assert CC.compute_reassembly_timeouts(100_000, remote_timeout=20) == (20, 80)
    assert CC.compute_reassembly_timeouts(100_000, local_timeout=260) == (180, 260)
    assert CC.compute_reassembly_timeouts(10 * 1024**3, remote_timeout=25, local_timeout=40) == (25, 40)

    # Validation errors
    with pytest.raises(ValueError, match="non-negative integer"):
        CC.compute_reassembly_timeouts(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        CC.compute_reassembly_timeouts(True)
    with pytest.raises(ValueError, match="positive integer"):
        CC.compute_reassembly_timeouts(100, remote_timeout=0)
    with pytest.raises(ValueError, match="positive integer"):
        CC.compute_reassembly_timeouts(100, local_timeout=0)
    with pytest.raises(ValueError, match="must be >="):
        CC.compute_reassembly_timeouts(100, remote_timeout=50, local_timeout=40)


def test_upload_file_chunked_fail_fast_timeouts_and_single_chunk(tmp_path):
    cfg = tmp_path / "sessions_test.json"
    cfg.write_text("{}", encoding="utf-8")

    # 1. Single-chunk upload uses fail-fast verification timeout (30s remote / 45s local / 3s backoff)
    small_src = tmp_path / "small.bin"
    small_payload = b"hello-colab" * 100
    small_src.write_bytes(small_payload)
    small_sha = hashlib.sha256(small_payload).hexdigest()

    exec_calls: list[dict] = []

    def _fake_cmd(cmd, *, timeout=300, check=True):
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _capture_exec(session, code, config, **kwargs):
        exec_calls.append({"code": code, **kwargs})
        if "UPLOAD_REASM_OK" in code:
            return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_REASM_OK {big_sha[:12]}\n", stderr="")
        return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_SHA_OK {small_sha[:12]}\n", stderr="")

    big_src = tmp_path / "big.bin"
    big_payload = os.urandom(50_000)
    big_src.write_bytes(big_payload)
    big_sha = hashlib.sha256(big_payload).hexdigest()

    got = CC.upload_file_chunked(
        "s1",
        small_src,
        "/content/small.bin",
        cfg,
        chunk_bytes=10_000,
        run_cmd=_fake_cmd,
        exec_fn=_capture_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert got == small_sha
    assert len(exec_calls) == 1
    assert exec_calls[0]["remote_timeout"] == 180
    assert exec_calls[0]["local_timeout"] == 240
    assert exec_calls[0]["retries"] == 3
    assert exec_calls[0]["backoff_s"] == pytest.approx(3.0)

    # 2. Multi-chunk upload respects explicit custom reassembly timeout/backoff overrides
    exec_calls.clear()
    got_big = CC.upload_file_chunked(
        "s1",
        big_src,
        "/content/big.bin",
        cfg,
        chunk_bytes=20_000,
        workers=2,
        retries=4,
        reassembly_remote_timeout=20,
        reassembly_local_timeout=35,
        reassembly_backoff_s=1.5,
        run_cmd=_fake_cmd,
        exec_fn=_capture_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert got_big == big_sha
    assert len(exec_calls) == 1
    assert exec_calls[0]["remote_timeout"] == 20
    assert exec_calls[0]["local_timeout"] == 35
    assert exec_calls[0]["retries"] == 4
    assert exec_calls[0]["backoff_s"] == pytest.approx(1.5)


def test_upload_reassembly_retry_recovery_on_websocket_timeout_and_atomic_tmp(tmp_path):
    """Simulate 2 dropped WebSockets (TimeoutExpired + RuntimeError) followed by real local reassembly."""
    cfg = tmp_path / "sessions_ws.json"
    cfg.write_text("{}", encoding="utf-8")

    payload = os.urandom(75_000)
    src = tmp_path / "bundle.tar.gz"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    remote_dir = tmp_path / "remote_vm"
    remote_dir.mkdir()
    remote_dst = remote_dir / "bundle.tar.gz"

    # Pre-seed a corrupt half-written .tmp file from an earlier aborted WebSocket run
    stale_tmp = Path(str(remote_dst) + ".tmp")
    stale_tmp.write_bytes(b"CORRUPT_HALF_WRITTEN_BYTES")

    exec_attempts = {"n": 0}
    seen_exec_timeouts: list[tuple[int, int]] = []
    sleeps: list[float] = []

    def _sim_colab_cmd(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        if sub == "upload":
            local_p = Path(cmd[6])
            remote_p = Path(cmd[7])
            remote_p.parent.mkdir(parents=True, exist_ok=True)
            remote_p.write_bytes(local_p.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="uploaded", stderr="")
        if sub == "exec":
            exec_attempts["n"] += 1
            remote_t = int(cmd[cmd.index("--timeout") + 1])
            seen_exec_timeouts.append((remote_t, int(timeout)))
            if exec_attempts["n"] == 1:
                raise subprocess.TimeoutExpired(cmd, timeout)
            if exec_attempts["n"] == 2:
                raise RuntimeError("Colab WebSocket dropped unexpectedly")
            # Attempt 3: execute the actual generated reassembly script locally
            script_path = Path(cmd[cmd.index("-f") + 1])
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if check and proc.returncode != 0:
                raise RuntimeError(f"exec failed: {proc.stderr}")
            return proc
        raise AssertionError(f"Unexpected colab subcommand: {cmd}")

    got_sha = CC.upload_file_chunked(
        "s-ws",
        src,
        str(remote_dst),
        cfg,
        chunk_bytes=25_000,
        workers=3,
        retries=3,
        run_cmd=_sim_colab_cmd,
        sleep_fn=sleeps.append,
        log=lambda *a: None,
    )
    assert got_sha == expected_sha
    assert exec_attempts["n"] == 3
    # Every attempt used default (remote_timeout=180, local_timeout=240)
    assert seen_exec_timeouts == [(180, 240), (180, 240), (180, 240)]
    # Short exponential backoff: 3.0s, 6.0s
    assert sleeps == [3.0, 6.0]
    # Reassembled file matches exact payload; stale .tmp and all .part* files are gone
    assert remote_dst.read_bytes() == payload
    assert not stale_tmp.exists()
    for i in range(3):
        assert not Path(f"{remote_dst}.part{i:04d}").exists()


def test_upload_reassembly_exhausted_retries_fails_fast(tmp_path):
    cfg = tmp_path / "sessions_fail.json"
    cfg.write_text("{}", encoding="utf-8")

    src = tmp_path / "bundle.bin"
    src.write_bytes(os.urandom(40_000))
    sleeps: list[float] = []
    exec_attempts = {"n": 0}

    def _always_timeout_exec(cmd, *, timeout=300, check=True):
        if cmd[3] == "upload":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if cmd[3] == "exec":
            exec_attempts["n"] += 1
            assert int(cmd[cmd.index("--timeout") + 1]) == 180
            assert timeout == 240
            raise subprocess.TimeoutExpired(cmd, timeout)
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with pytest.raises(RuntimeError, match="colab exec failed after 3 attempts"):
        CC.upload_file_chunked(
            "s-fail",
            src,
            "/content/bundle.bin",
            cfg,
            chunk_bytes=15_000,
            retries=3,
            run_cmd=_always_timeout_exec,
            sleep_fn=sleeps.append,
            log=lambda *a: None,
        )
    assert exec_attempts["n"] == 3
    assert sleeps == [3.0, 6.0]


def test_upload_reassembly_script_atomic_on_corruption_and_idempotent_on_retry(tmp_path):
    """Execute the generated reassembly script directly to verify atomic cleanup and idempotent retry."""
    cfg = tmp_path / "sessions_idem.json"
    cfg.write_text("{}", encoding="utf-8")

    payload = os.urandom(60_000)
    src = tmp_path / "model.pt"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    remote_dir = tmp_path / "vm"
    remote_dir.mkdir()
    remote_dst = remote_dir / "model.pt"
    captured_code: list[str] = []

    def _upload_to_local_vm(cmd, *, timeout=300, check=True):
        assert cmd[3] == "upload"
        Path(cmd[7]).write_bytes(Path(cmd[6]).read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _capture_code(session, code, config, **kwargs):
        captured_code.append(code)
        return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_REASM_OK {expected_sha[:12]}\n", stderr="")

    CC.upload_file_chunked(
        "s-idem",
        src,
        str(remote_dst),
        cfg,
        chunk_bytes=20_000,
        run_cmd=_upload_to_local_vm,
        exec_fn=_capture_code,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert len(captured_code) == 1
    reasm_code = captured_code[0]
    assert "SystemExit" not in reasm_code
    assert "UPLOAD_REASM_PROGRESS" in reasm_code

    # 1. Corrupt part0 while an existing valid-looking previous dst exists -> must fail atomically,
    #    clean up .tmp, and leave previous dst intact!
    part0 = Path(f"{remote_dst}.part0000")
    orig_part0 = part0.read_bytes()
    part0.write_bytes(b"\x00" * len(orig_part0))
    remote_dst.write_bytes(b"PREVIOUS_GOOD_FILE")

    bad_proc = subprocess.run([sys.executable, "-c", reasm_code], capture_output=True, text=True, check=False)
    assert bad_proc.returncode != 0
    assert "Remote SHA mismatch" in bad_proc.stderr
    assert not Path(str(remote_dst) + ".tmp").exists()
    assert remote_dst.read_bytes() == b"PREVIOUS_GOOD_FILE"

    # 2. Restore part0, run reasm_code -> replaces dst and deletes parts
    part0.write_bytes(orig_part0)
    ok1 = subprocess.run([sys.executable, "-c", reasm_code], capture_output=True, text=True, check=True)
    assert f"UPLOAD_REASM_OK {expected_sha[:12]}" in ok1.stdout
    assert remote_dst.read_bytes() == payload
    assert not part0.exists()

    # 3. Re-run the exact same reasm_code (simulating retry after lost WebSocket ack when parts are already deleted!)
    #    Also drop a stray .tmp to verify it gets cleaned up.
    stray_tmp = Path(str(remote_dst) + ".tmp")
    stray_tmp.write_bytes(b"STRAY")
    ok2 = subprocess.run([sys.executable, "-c", reasm_code], capture_output=True, text=True, check=True)
    assert f"UPLOAD_REASM_OK {expected_sha[:12]}" in ok2.stdout
    assert remote_dst.read_bytes() == payload
    assert not stray_tmp.exists()


def test_download_file_chunked_fail_fast_prep_retry_and_atomic_split(tmp_path):
    cfg = tmp_path / "sessions_dl.json"
    cfg.write_text("{}", encoding="utf-8")

    payload = os.urandom(70_000)
    expected_sha = hashlib.sha256(payload).hexdigest()
    remote_dir = tmp_path / "remote_vm"
    remote_dir.mkdir()
    remote_src = remote_dir / "scores.parquet"
    remote_src.write_bytes(payload)

    # Pre-seed a stale .tmp split file AND a leftover part from an earlier smaller chunk size
    stale_split_tmp = Path(f"{remote_src}.dlpart0000.tmp")
    stale_split_tmp.write_bytes(b"STALE_PART_DATA")
    stale_extra_part = Path(f"{remote_src}.dlpart0099")
    stale_extra_part.write_bytes(b"STALE_EXTRA_CHUNK")

    exec_calls: list[tuple[str, int, int]] = []
    prep_attempts = {"n": 0}
    sleeps: list[float] = []

    def _sim_dl_cmd(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        if sub == "exec":
            remote_t = int(cmd[cmd.index("--timeout") + 1])
            script_path = Path(cmd[cmd.index("-f") + 1])
            code = script_path.read_text(encoding="utf-8")
            kind = "prep" if "DL_META:" in code else "cleanup"
            exec_calls.append((kind, remote_t, int(timeout)))
            if kind == "prep":
                prep_attempts["n"] += 1
                if prep_attempts["n"] == 1:
                    raise subprocess.TimeoutExpired(cmd, timeout)
            proc = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True, check=False)
            if check and proc.returncode != 0:
                raise RuntimeError(proc.stderr)
            return proc
        if sub == "download":
            remote_p = Path(cmd[6])
            local_p = Path(cmd[7])
            local_p.write_bytes(remote_p.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    local_dst = tmp_path / "out" / "scores.parquet"
    got_sha = CC.download_file_chunked(
        "s-dl",
        str(remote_src),
        local_dst,
        cfg,
        chunk_bytes=25_000,
        workers=3,
        retries=3,
        run_cmd=_sim_dl_cmd,
        sleep_fn=sleeps.append,
        log=lambda *a: None,
    )
    assert got_sha == expected_sha
    assert local_dst.read_bytes() == payload
    assert not stale_split_tmp.exists()
    assert not stale_extra_part.exists()
    # Remote split parts cleaned up in finally
    for i in range(3):
        assert not Path(f"{remote_src}.dlpart{i:04d}").exists()
    # Prep retried once with (45, 60) and short 3s backoff; cleanup used (30, 45)
    assert exec_calls == [("prep", 45, 60), ("prep", 45, 60), ("cleanup", 30, 45)]
    assert sleeps == [3.0]


def test_colab_session_forwards_transfer_timeout_options_and_metadata_timeouts(tmp_path):
    seen_exec_kwargs: list[dict] = []

    def _sess_cmd(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
        if sub in ("sessions", "new", "stop", "upload", "download"):
            if sub == "download":
                Path(cmd[7]).write_bytes(b"abc")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        raise AssertionError(f"Unexpected subcommand: {cmd}")

    def _sess_exec(session, code, config, **kwargs):
        seen_exec_kwargs.append({"code": code, **kwargs})
        if "DL_META:" in code:
            sha = hashlib.sha256(b"abc").hexdigest()
            return subprocess.CompletedProcess([], 0, stdout="DL_META:" + json.dumps({"size": 3, "sha256": sha, "parts": []}) + "\n", stderr="")
        if "LAUNCHED_PID" in code:
            return subprocess.CompletedProcess([], 0, stdout="LAUNCHED_PID 123\n", stderr="")
        sha = hashlib.sha256(b"abc").hexdigest()
        return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_SHA_OK {sha[:12]}\n", stderr="")

    src = tmp_path / "f.bin"
    src.write_bytes(b"abc")
    dst = tmp_path / "f_dl.bin"

    with CC.ColabSession("s-fwd", tmp_path / "run", run_cmd=_sess_cmd, exec_fn=_sess_exec, log=lambda *a: None) as cs:
        cs.upload_file_chunked(
            src,
            "/content/f.bin",
            reassembly_remote_timeout=22,
            reassembly_local_timeout=37,
            reassembly_backoff_s=2.0,
        )
        cs.download_file_chunked(
            "/content/f.bin",
            dst,
            prep_remote_timeout=35,
            prep_local_timeout=50,
            prep_backoff_s=2.5,
        )
        cs.launch_detached("echo hi")

    assert len(seen_exec_kwargs) == 3
    assert seen_exec_kwargs[0]["remote_timeout"] == 22
    assert seen_exec_kwargs[0]["local_timeout"] == 37
    assert seen_exec_kwargs[0]["backoff_s"] == pytest.approx(2.0)

    assert seen_exec_kwargs[1]["remote_timeout"] == 35
    assert seen_exec_kwargs[1]["local_timeout"] == 50
    assert seen_exec_kwargs[1]["backoff_s"] == pytest.approx(2.5)

    assert seen_exec_kwargs[2]["remote_timeout"] == 30
    assert seen_exec_kwargs[2]["local_timeout"] == 45
    assert seen_exec_kwargs[2]["backoff_s"] == pytest.approx(3.0)


def test_colab_exec_rc0_traceback_missing_marker_fails_closed(tmp_path):
    """Real `colab exec` exits 0 even on cell tracebacks; missing/wrong markers MUST raise."""
    cfg = tmp_path / "sessions_rc0.json"
    cfg.write_text("{}", encoding="utf-8")

    def _ok_upload(cmd, *, timeout=300, check=True):
        return subprocess.CompletedProcess(cmd, 0, stdout="uploaded", stderr="")

    # 1. Single-chunk upload SHA verify returns rc=0 with traceback on stderr and no UPLOAD_SHA_OK marker
    small = tmp_path / "small.bin"
    small.write_bytes(b"payload-small")

    def _rc0_traceback_exec(session, code, config, **kwargs):
        return subprocess.CompletedProcess(
            [],
            0,
            stdout="",
            stderr="AssertionError: Remote SHA mismatch for /content/small.bin\n",
        )

    with pytest.raises(RuntimeError, match="Remote upload SHA-256 verification failed.*UPLOAD_SHA_OK"):
        CC.upload_file_chunked(
            "s-rc0",
            small,
            "/content/small.bin",
            cfg,
            chunk_bytes=10_000,
            run_cmd=_ok_upload,
            exec_fn=_rc0_traceback_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )

    # 2. Multi-chunk upload reassembly returns rc=0 with traceback (or wrong SHA prefix) and no matching UPLOAD_REASM_OK
    big = tmp_path / "big.bin"
    big.write_bytes(os.urandom(40_000))

    for bad_stdout, bad_stderr in (
        ("", "RuntimeError: Remote SHA mismatch for /content/big.bin\n"),
        ("UPLOAD_REASM_OK deadbeefcafe\n", ""),
    ):
        def _rc0_bad_reasm(session, code, config, _out=bad_stdout, _err=bad_stderr, **kwargs):
            return subprocess.CompletedProcess([], 0, stdout=_out, stderr=_err)

        with pytest.raises(RuntimeError, match="Remote chunk reassembly failed.*UPLOAD_REASM_OK"):
            CC.upload_file_chunked(
                "s-rc0",
                big,
                "/content/big.bin",
                cfg,
                chunk_bytes=15_000,
                run_cmd=_ok_upload,
                exec_fn=_rc0_bad_reasm,
                sleep_fn=lambda _s: None,
                log=lambda *a: None,
            )

    # 3. launch_detached_job returns rc=0 with traceback and no LAUNCHED_PID marker
    def _rc0_bad_launch(session, code, config, **kwargs):
        return subprocess.CompletedProcess([], 0, stdout="", stderr="PermissionError: /content/job\n")

    with pytest.raises(RuntimeError, match="Remote detached job launch failed.*LAUNCHED_PID"):
        CC.launch_detached_job("s-rc0", "echo hi", cfg, job_prefix="/content/job/run", exec_fn=_rc0_bad_launch)


def test_launch_detached_job_idempotent_across_lost_ack_retry(tmp_path):
    """If attempt 1 spawns the job and only the WebSocket ack drops, attempt 2 must NOT spawn a duplicate."""
    cfg = tmp_path / "sessions_launch.json"
    cfg.write_text("{}", encoding="utf-8")

    job_dir = tmp_path / "job"
    job_prefix = str(job_dir / "run")
    marker_file = tmp_path / "spawn_count.txt"
    remote_cmd = f"sh -c 'printf x >> {marker_file}'"

    attempts = {"n": 0}
    sleeps: list[float] = []

    def _lost_ack_then_retry(cmd, *, timeout=300, check=True):
        assert cmd[3] == "exec"
        attempts["n"] += 1
        script_path = Path(cmd[cmd.index("-f") + 1])
        # Always execute the script for real on the "remote VM"
        proc = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True, check=True)
        if attempts["n"] == 1:
            # Simulate WebSocket dropping right AFTER the remote script already spawned Popen!
            raise subprocess.TimeoutExpired(cmd, timeout)
        return proc

    out = CC.launch_detached_job(
        "s-launch",
        remote_cmd,
        cfg,
        job_prefix=job_prefix,
        run_cmd=_lost_ack_then_retry,
        sleep_fn=sleeps.append,
        log=lambda *a: None,
    )
    assert attempts["n"] == 2
    assert sleeps == [3.0]
    assert out.startswith("LAUNCHED_PID ")
    pid_from_file = Path(f"{job_prefix}.pid").read_text(encoding="utf-8").strip()
    assert out == f"LAUNCHED_PID {pid_from_file}"

    # Wait briefly for the tiny `printf x` detached shell to finish and confirm it ran ONCE, not twice
    import time
    for _ in range(50):
        if Path(f"{job_prefix}.rc").is_file():
            break
        time.sleep(0.05)
    assert Path(f"{job_prefix}.rc").read_text(encoding="utf-8").strip() == "0"
    assert marker_file.read_text(encoding="utf-8") == "x"


def test_4dec_2026_cu_balance_and_session_cap_defaults() -> None:
    assert CC.MIN_CU_BALANCE_GUARD == 150.0
    assert CC.DEFAULT_MAX_ACTIVE_SESSIONS == 6

    # Balance guard: strictly > 150.0 CU (lowered from 800.0 per explicit user direction on 7 Dec 2026)
    CC.enforce_min_cu_balance({"balance_cu": 150.1})
    with pytest.raises(RuntimeError, match="150"):
        CC.enforce_min_cu_balance({"balance_cu": 150.0})
    with pytest.raises(RuntimeError, match="150"):
        CC.enforce_min_cu_balance({"balance_cu": 149.9})

    # Active session cap: < 6 active assignments
    CC.enforce_max_active_sessions({"active_assignments": 5})
    with pytest.raises(RuntimeError, match="max-active-sessions"):
        CC.enforce_max_active_sessions({"active_assignments": 6})
