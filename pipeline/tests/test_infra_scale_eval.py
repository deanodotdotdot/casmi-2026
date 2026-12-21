"""Comprehensive fast unit tests for Items 3 & 4 (shared Colab client, Track 2 LAO runner,
content-addressed simulation cache, and locked CASMI baseline freezer).

Zero Colab GPU allocations, zero real CASMI reads, zero writes into shared `INPUTS`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import colab_client as CC
from pipeline import paths
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.evaluation import lao_runner as LR
from pipeline.evaluation import sim_cache as SC
from pipeline.tests.test_dev04_judge import _make_synthetic_cube

ROOT = Path(__file__).resolve().parents[2]


def _unlock_tree(root: Path) -> None:
    if not root.exists():
        return
    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts)):
        try:
            p.chmod(p.stat().st_mode | (0o700 if p.is_dir() else 0o600))
        except OSError:
            pass
    try:
        root.chmod(root.stat().st_mode | 0o700)
    except OSError:
        pass


# --------------------------------------------------------------------------------------------- Item 3A: colab_client


def test_colab_session_guards_fallback_and_guaranteed_stop(tmp_path):
    # 1. Fail-closed CU guard & active session cap (> 150 CU floor as of 7 Dec 2026)
    def _low_cu_cmd(cmd, *, timeout=300, check=True):
        return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 149.9\nActive assignments: 0\n", stderr="")

    with pytest.raises(RuntimeError, match="<= 150 CU"):
        with CC.ColabSession("s-low", tmp_path / "low", run_cmd=_low_cu_cmd, log=lambda *a: None):
            pass

    def _cap_cmd(cmd, *, timeout=300, check=True):
        return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 6\n", stderr="")

    with pytest.raises(RuntimeError, match="max-active-sessions"):
        with CC.ColabSession("s-cap", tmp_path / "cap", run_cmd=_cap_cmd, log=lambda *a: None):
            pass

    # 2. Automatic GPU fallback ("L4", "A100", "T4"): L4 fails -> A100 succeeds, --config placed first, stop in __exit__
    seen: list[list[str]] = []
    usage_n = {"n": 0}

    def _fallback_cmd(cmd, *, timeout=300, check=True):
        seen.append(list(cmd))
        assert cmd[1] == "--config", f"--config must precede subcommand: {cmd}"
        sub = cmd[3]
        if sub == "usage":
            usage_n["n"] += 1
            bal = "1500.0" if usage_n["n"] == 1 else "1498.5"
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Current balance: {bal}\nActive assignments: 0\n", stderr="")
        if sub == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="No active sessions\n", stderr="")
        if sub == "new":
            gpu = cmd[cmd.index("--gpu") + 1]
            if gpu == "L4":
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="L4 unavailable")
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{gpu} ready", stderr="")
        if sub == "stop":
            return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    ledger = tmp_path / "fb" / "cu_ledger.jsonl"
    with CC.ColabSession(
        "s-fb", tmp_path / "fb", ledger_path=ledger, run_cmd=_fallback_cmd, log=lambda *a: None
    ) as cs:
        assert cs.allocated_gpu == "A100"
        assert cs.gpus == ("L4", "A100", "T4")

    subcmds = [c[3] for c in seen]
    assert subcmds == ["usage", "sessions", "new", "new", "stop", "usage", "sessions"]
    rec = json.loads(ledger.read_text(encoding="utf-8").strip())
    assert rec["allocated_gpu"] == "A100"
    assert rec["status"] == "ok"
    assert rec["spent_cu"] == pytest.approx(1.5)

    # 3. Guaranteed `colab stop` on KeyboardInterrupt AND allocation TimeoutExpired
    for exc_to_raise in (KeyboardInterrupt(), subprocess.TimeoutExpired(["colab"], 360)):
        stop_seen: list[str] = []

        def _interrupt_cmd(cmd, *, timeout=300, check=True, _exc=exc_to_raise, _log=stop_seen):
            sub = cmd[3]
            _log.append(sub)
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
            if sub == "new":
                raise _exc
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with pytest.raises(type(exc_to_raise)):
            with CC.ColabSession("s-int", tmp_path / "int", run_cmd=_interrupt_cmd, log=lambda *a: None):
                pass
        assert "new" in stop_seen and "stop" in stop_seen
        assert stop_seen[-2:] == ["usage", "sessions"]


def test_colab_client_exec_python_retry_and_chunked_transfer(tmp_path):
    cfg = tmp_path / "sessions_test.json"
    cfg.write_text("{}", encoding="utf-8")

    # 1. exec_python retries transient TimeoutExpired and succeeds on attempt 3
    attempts = {"n": 0}
    sleeps: list[float] = []

    def _flaky_exec_cmd(cmd, *, timeout=300, check=True):
        attempts["n"] += 1
        assert cmd[1] == "--config" and cmd[3] == "exec"
        if attempts["n"] < 3:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout="EXEC_OK\n", stderr="")

    res = CC.exec_python(
        "s1",
        "print('EXEC_OK')",
        cfg,
        retries=3,
        backoff_s=2.0,
        run_cmd=_flaky_exec_cmd,
        sleep_fn=sleeps.append,
        log=lambda *a: None,
    )
    assert res.stdout.strip() == "EXEC_OK"
    assert attempts["n"] == 3
    assert sleeps == [2.0, 4.0]

    # 2. Parallel chunked upload with per-thread isolated --config copies + SHA-256 verification
    payload = os.urandom(100_000)
    src = tmp_path / "big.bin"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    remote_fs: dict[str, bytes] = {}
    used_cfgs: list[str] = []

    def _fake_upload_cmd(cmd, *, timeout=300, check=True):
        assert cmd[1] == "--config" and cmd[3] == "upload"
        used_cfgs.append(cmd[2])
        local_p = Path(cmd[6])
        remote_p = cmd[7]
        remote_fs[remote_p] = local_p.read_bytes()
        return subprocess.CompletedProcess(cmd, 0, stdout="uploaded", stderr="")

    def _fake_upload_exec(session, code, config, **kwargs):
        # Verify reassembly script references all parts and exact SHA-256
        assert expected_sha in code
        assert "UPLOAD_REASM_OK" in code
        return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_REASM_OK {expected_sha[:12]}\n", stderr="")

    got_sha = CC.upload_file_chunked(
        "s1",
        src,
        "/content/big.bin",
        cfg,
        chunk_bytes=30_000,
        workers=4,
        run_cmd=_fake_upload_cmd,
        exec_fn=_fake_upload_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert got_sha == expected_sha
    assert len(remote_fs) == 4  # ceil(100_000 / 30_000) == 4 chunks
    assert len(set(used_cfgs)) == 4  # each chunk thread got its own isolated --config copy
    rebuilt_up = b"".join(remote_fs[f"/content/big.bin.part{i:04d}"] for i in range(4))
    assert rebuilt_up == payload

    # 3. Parallel chunked download + SHA-256 verification
    dl_parts = [f"/content/big.bin.dlpart{i:04d}" for i in range(4)]
    dl_chunks = {dl_parts[i]: payload[i * 30_000 : (i + 1) * 30_000] for i in range(4)}
    dl_cfgs: list[str] = []

    def _fake_dl_exec(session, code, config, **kwargs):
        if "DL_META:" in code:
            meta = {"size": len(payload), "sha256": expected_sha, "parts": dl_parts}
            return subprocess.CompletedProcess([], 0, stdout="DL_META:" + json.dumps(meta) + "\n", stderr="")
        return subprocess.CompletedProcess([], 0, stdout="CLEANED\n", stderr="")

    def _fake_dl_cmd(cmd, *, timeout=300, check=True):
        assert cmd[1] == "--config" and cmd[3] == "download"
        dl_cfgs.append(cmd[2])
        remote_p = cmd[6]
        local_p = Path(cmd[7])
        local_p.write_bytes(dl_chunks[remote_p])
        return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")

    dst = tmp_path / "downloaded.bin"
    got_dl_sha = CC.download_file_chunked(
        "s1",
        "/content/big.bin",
        dst,
        cfg,
        chunk_bytes=30_000,
        workers=4,
        run_cmd=_fake_dl_cmd,
        exec_fn=_fake_dl_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert got_dl_sha == expected_sha
    assert dst.read_bytes() == payload
    assert len(set(dl_cfgs)) == 4


@pytest.mark.slow
def test_colab_client_tarball_extract_and_poll_watchdog(tmp_path):
    # 1. Code tarball packages production modules cleanly and excludes forbidden directories
    tar_p = tmp_path / "code.tar.gz"
    CC.build_code_tarball(tar_p)
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    assert "pipeline/colab_client.py" in names
    assert "pipeline/evaluation/lao_runner.py" in names
    assert "pipeline/evaluation/sim_cache.py" in names
    assert "pipeline/evaluation/frozen_baselines.py" in names
    assert "clean/adducts.py" in names
    assert not any(
        n.startswith(("pipeline/results/", "pipeline/tests/", "pipeline/docs/", "build/", "data/", ".venv/", "legacy-pipeline/"))
        for n in names
    )

    ext = tmp_path / "ext"
    ext.mkdir()
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(ext, filter="data")
    clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "PYTHONPATH": str(ext)}
    for rel_script in (
        "pipeline/isomer_rank/colab_batch_score.py",
        "pipeline/evaluation/lao_runner.py",
        "pipeline/evaluation/sim_cache.py",
        "pipeline/evaluation/frozen_baselines.py",
    ):
        r = subprocess.run(
            [sys.executable, "-I", str(ext / rel_script), "--help"],
            cwd=str(tmp_path),
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0

    # 2. launch_detached_job atomic rc.tmp && mv + poll_remote_job GPU heartbeat / stall / deadline
    cfg = tmp_path / "s.json"
    cfg.write_text("{}", encoding="utf-8")
    seen_launch: list[str] = []

    def _launch_exec(session, code, config, **kwargs):
        seen_launch.append(code)
        assert "run.rc.tmp && mv" in code
        return subprocess.CompletedProcess([], 0, stdout="LAUNCHED_PID 4242\n", stderr="")

    out_l = CC.launch_detached_job("s1", "echo hi", cfg, job_prefix="/content/job/run", exec_fn=_launch_exec)
    assert "4242" in out_l

    # Active GPU keeps silent job alive past stall_timeout_seconds=60
    clk = {"t": 0.0}
    polls = {"n": 0}

    def _poll_alive_exec(session, code, config, **kwargs):
        if "POLL_STATUS:" in code:
            polls["n"] += 1
            if polls["n"] >= 4:
                return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:DONE:0\nPOLL_LINES:1\nPOLL_ALIVE:0\n", stderr="")
            return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:RUNNING\nPOLL_LINES:0\nPOLL_ALIVE:1\n", stderr="")
        if "nvidia-smi" in code:
            return subprocess.CompletedProcess([], 0, stdout="88 %, 4000 MiB, 23000 MiB\n", stderr="")
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    res = CC.poll_remote_job(
        "s1",
        cfg,
        timeout_seconds=600,
        stall_timeout_seconds=60,
        poll_interval_seconds=30,
        exec_fn=_poll_alive_exec,
        sleep_fn=lambda s: clk.__setitem__("t", clk["t"] + float(s)),
        monotonic_fn=lambda: clk["t"],
        log=lambda *a: None,
    )
    assert res["rc"] == 0 and res["polls"] == 4

    # Hard deadline trips even if GPU is active
    clk2 = {"t": 0.0}

    def _poll_forever_exec(session, code, config, **kwargs):
        if "POLL_STATUS:" in code:
            return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:RUNNING\nPOLL_LINES:0\nPOLL_ALIVE:1\n", stderr="")
        return subprocess.CompletedProcess([], 0, stdout="90 %, 4000 MiB, 23000 MiB\n", stderr="")

    with pytest.raises(RuntimeError, match="hard wall-clock deadline"):
        CC.poll_remote_job(
            "s1",
            cfg,
            timeout_seconds=60,
            stall_timeout_seconds=60,
            deadline_grace_seconds=0,
            poll_interval_seconds=30,
            exec_fn=_poll_forever_exec,
            sleep_fn=lambda s: clk2.__setitem__("t", clk2["t"] + float(s)),
            monotonic_fn=lambda: clk2["t"],
            log=lambda *a: None,
        )


# --------------------------------------------------------------------------------------------- Item 4B: sim_cache + paths.py


def test_paths_exposes_sim_cache():
    assert paths.SIM_CACHE == paths.INPUTS / "sim_cache"
    assert "simulation cache" in paths.INPUT_FILES
    assert any("simulation cache" in ln for ln in paths.status())


def test_sim_cache_read_through_overlay_tamper_readonly_and_merge(tmp_path, monkeypatch):
    # 1. Key normalization uses clean.adducts.norm_adduct
    k1 = SC.normalize_key("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "AABBCC", "M+H", 35.0)
    assert k1 == ("LFQSCWFLJHTTHZ", "aabbcc", "[M+H]+", "e35")
    k2 = SC.normalize_key("LFQSCWFLJHTTHZ", "aabbcc", "[M+HCOO]-", "35ev")
    assert k2 == ("LFQSCWFLJHTTHZ", "aabbcc", "[M+CH2O2-H]-", "e35")
    with pytest.raises(ValueError, match="unsupported adduct"):
        SC.normalize_key("LFQSCWFLJHTTHZ", "aabbcc", "[M+CH3COONa-H]-", "e35")

    # 2. Populate shared cache, lock it read-only, then open SimCache with worktree-local overlay
    shared_dir = tmp_path / "shared_sim_cache"
    local_dir = tmp_path / "local_sim_cache"
    try:
        seed_cache = SC.SimCache(shared_dir=None, local_dir=shared_dir)
        seed_cache.put_many({
            ("AAAAAAAAAAAAAA", "m1", "[M+H]+", "e35"): {"score": 0.81},
            ("BBBBBBBBBBBBBB", "m1", "[M-H]-", "e35"): {"score": 0.42},
        })
        SC._set_tree_read_only(shared_dir)

        sc = SC.SimCache(shared_dir=shared_dir, local_dir=local_dir)
        hits = sc.lookup_many([
            ("AAAAAAAAAAAAAA", "m1", "M+H", 35),
            ("CCCCCCCCCCCCCC", "m1", "[M+H]+", "e35"),
        ])
        assert len(hits) == 1
        assert hits[("AAAAAAAAAAAAAA", "m1", "[M+H]+", "e35")]["score"] == pytest.approx(0.81)
        st = sc.stats()
        assert st["hits_shared"] == 1 and st["misses"] == 1

        # Put miss + override existing shared key -> writes ONLY to local_dir
        put_res = sc.put_many({
            ("CCCCCCCCCCCCCC", "m1", "[M+H]+", "e35"): {"score": 0.95},
            ("AAAAAAAAAAAAAA", "m1", "[M+H]+", "e35"): {"score": 0.88},
        })
        assert put_res["written"] == 2
        assert (local_dir / "manifest.json").is_file()

        # Reload verifies overlay: local wins on AAAAAAAAAAAAAA, shared still serves BBBBBBBBBBBBBB
        sc2 = SC.SimCache(shared_dir=shared_dir, local_dir=local_dir)
        hits2 = sc2.lookup_many([
            ("AAAAAAAAAAAAAA", "m1", "[M+H]+", "e35"),
            ("BBBBBBBBBBBBBB", "m1", "[M-H]-", "e35"),
            ("CCCCCCCCCCCCCC", "m1", "[M+H]+", "e35"),
        ])
        assert hits2[("AAAAAAAAAAAAAA", "m1", "[M+H]+", "e35")]["score"] == pytest.approx(0.88)
        assert hits2[("BBBBBBBBBBBBBB", "m1", "[M-H]-", "e35")]["score"] == pytest.approx(0.42)
        assert hits2[("CCCCCCCCCCCCCC", "m1", "[M+H]+", "e35")]["score"] == pytest.approx(0.95)

        # 3. Refuse writing inside shared INPUTS from a worktree (INPUTS != OUT)
        fake_inputs = tmp_path / "main_build"
        fake_out = tmp_path / "wt_build"
        monkeypatch.setattr(SC, "INPUTS", fake_inputs)
        monkeypatch.setattr(SC, "OUT", fake_out)
        bad_sc = SC.SimCache(shared_dir=None, local_dir=fake_inputs / "sim_cache")
        with pytest.raises(PermissionError, match="shared read-only INPUTS"):
            bad_sc.put_many({("DDDDDDDDDDDDDD", "m1", "[M+H]+", "e35"): {"score": 0.5}})

        # 4. SHA-256 tamper detection fails closed
        tamper_dir = tmp_path / "tamper_cache"
        t_sc = SC.SimCache(shared_dir=None, local_dir=tamper_dir)
        t_sc.put_many({("EEEEEEEEEEEEEE", "m1", "[M+H]+", "e35"): {"score": 0.5}})
        shard_p = next((tamper_dir / "shards").glob("shard_*.parquet"))
        shard_p.write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            SC.verify_cache_dir(tamper_dir)

        # 5. CLI `merge --src ... --dst ... --read-only` + `verify`
        merged_dst = tmp_path / "merged_cache"
        r_merge = subprocess.run(
            [
                sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "sim_cache.py"),
                "merge", "--src", str(shared_dir), "--src", str(local_dir), "--dst", str(merged_dst), "--read-only",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        m_payload = json.loads(r_merge.stdout)
        assert m_payload["total_entries"] == 3
        assert m_payload["read_only"] is True
        v_res = SC.verify_cache_dir(merged_dst)
        assert v_res["ok"] is True and v_res["n_entries"] == 3
        # Writing into read-only merged_dst fails closed
        ro_sc = SC.SimCache(shared_dir=None, local_dir=merged_dst)
        with pytest.raises(PermissionError, match="read-only"):
            ro_sc.put_many({("FFFFFFFFFFFFFF", "m1", "[M+H]+", "e35"): {"score": 0.1}})
    finally:
        _unlock_tree(shared_dir)
        _unlock_tree(tmp_path / "merged_cache")


# --------------------------------------------------------------------------------------------- Item 4A: build-casmi-locked


@pytest.mark.slow
def test_frozen_baselines_build_casmi_locked_guard_and_roundtrip(tmp_path):
    eval_runs = tmp_path / "eval_runs"
    for ds in FB.CASMI_DATASETS:
        d = eval_runs / ds / "up_to_3_spectra"
        (d / "formula_to_isomer").mkdir(parents=True)
        (d / "spectra").mkdir(parents=True)
        pq.write_table(pa.table({"molecule_id": [f"{ds}_m1"], "key": ["KEY1"]}), d / "hide_noref.parquet")
        pq.write_table(pa.table({"molecule_id": [f"{ds}_m1"], "key": ["KEY1"]}), d / "hide_twins.parquet")

    out_root = tmp_path / "fb_casmi_out"
    pass_rec = tmp_path / "pass.txt"
    pass_rec.write_text("Verdict: PASS\n", encoding="utf-8")
    blocked_rec = tmp_path / "blocked.txt"
    blocked_rec.write_text("Verdict: BLOCKED\n", encoding="utf-8")

    called = {"n": 0}

    def _fake_stage_run(candidates, spectra, out, hide=None, extra_hides=None, profile=None, **kwargs):
        called["n"] += 1
        assert profile == "wave_d_s4_t1a"
        targets = [Path(out)]
        if extra_hides:
            targets.extend(Path(dst) for _, dst in extra_hides.values())
        for t in targets:
            t.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"molecule_id": ["m1"]}), t / "molecules.parquet")
            pq.write_table(pa.table({"molecule_id": ["m1"], "key": ["KEY1"], "rank": [1]}), t / "ranked.parquet")
        return {"ok": True}

    # 1. Fail-closed WITHOUT --casmi-locked or WITHOUT PASS record (stage_runner NEVER called!)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.build_casmi_baselines("wave_d_s4_t1a", out_root, eval_runs_root=eval_runs, stage_runner=_fake_stage_run)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.build_casmi_baselines(
            "wave_d_s4_t1a", out_root, eval_runs_root=eval_runs,
            casmi_locked=True, reviewer_pass_record=blocked_rec, stage_runner=_fake_stage_run,
        )
    assert called["n"] == 0

    # CLI refuses without lock
    r_cli_bad = subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "frozen_baselines.py"),
            "build-casmi-locked", "--profile", "wave_d_s4_t1a", "--out", str(out_root), "--eval-runs-root", str(eval_runs),
        ],
        capture_output=True,
        text=True,
    )
    assert r_cli_bad.returncode != 0
    assert "STRICT CASMI LOCK" in r_cli_bad.stderr

    # Refuses non-CASMI dataset name
    with pytest.raises(ValueError, match="only accepts CASMI datasets"):
        FB.build_casmi_baselines(
            "wave_d_s4_t1a", out_root, datasets=["enveda_natural_products"],
            eval_runs_root=eval_runs, casmi_locked=True, reviewer_pass_record=pass_rec, stage_runner=_fake_stage_run,
        )

    # 2. Unlocked with BOTH casmi_locked=True AND PASS record -> builds 2 datasets x 3 modes, locks read-only!
    try:
        mf = FB.build_casmi_baselines(
            "wave_d_s4_t1a",
            out_root,
            eval_runs_root=eval_runs,
            casmi_locked=True,
            reviewer_pass_record=pass_rec,
            read_only=True,
            stage_runner=_fake_stage_run,
            log=lambda *a: None,
        )
        assert called["n"] == 2
        assert sorted(mf["entries"].keys()) == sorted(FB.CASMI_DATASETS)
        for ds in FB.CASMI_DATASETS:
            assert sorted(mf["entries"][ds].keys()) == sorted(FB.VALID_MODES)
            for m in FB.VALID_MODES:
                assert mf["entries"][ds][m]["is_casmi"] is True

        # Unlocked resolve/verify MUST fail closed; locked resolve/verify MUST succeed
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            FB.verify_snapshot("wave_d_s4_t1a", root=out_root)
        v_ok = FB.verify_snapshot("wave_d_s4_t1a", root=out_root, casmi_locked=True, reviewer_pass_record=pass_rec)
        assert v_ok["ok"] is True and v_ok["entries_verified"] == 6
    finally:
        _unlock_tree(out_root)


# --------------------------------------------------------------------------------------------- Item 3B: lao_runner


def test_lao_runner_zero_harm_admission_guards():
    # Invalid admission bounds fail closed
    with pytest.raises(ValueError, match="kmax"):
        LR.validate_admission_params(3, 4)
    with pytest.raises(ValueError, match="kmax"):
        LR.validate_admission_params(-1, 4)
    with pytest.raises(ValueError, match="min_place"):
        LR.validate_admission_params(1, 2)

    # Rank 1..(min_place-1) AND all library-promoted hits are unconditionally protected
    base = pd.DataFrame([
        {"molecule_id": "m1", "key": "PROMOTED_K1", "rank": 1, "source": "library", "promoted": True},
        {"molecule_id": "m1", "key": "PROMOTED_K2", "rank": 2, "source": "library", "promoted": True},
        {"molecule_id": "m1", "key": "PROMOTED_K3", "rank": 3, "source": "library", "promoted": True},
        {"molecule_id": "m1", "key": "PROMOTED_K4", "rank": 4, "source": "library", "promoted": True},
        {"molecule_id": "m1", "key": "IDX_K5", "rank": 5, "source": "index", "promoted": False},
    ])
    gen = [
        {"key": "PROMOTED_K1", "smiles": "CCO", "neural_score": 0.99},  # duplicate of base -> skipped
        {"key": "GEN_LOW", "smiles": "CCC", "neural_score": 0.20, "gen_rank": 1},
        {"key": "GEN_HIGH", "smiles": "CCCC", "neural_score": 0.95, "gen_rank": 2},
    ]
    out = LR.admit_generated_candidates("m1", base, gen, kmax=1, min_place=4)
    # All 4 promoted hits stay at ranks 1..4; GEN_HIGH enters at rank 5 with prior=0.0!
    assert out["key"].tolist()[:5] == ["PROMOTED_K1", "PROMOTED_K2", "PROMOTED_K3", "PROMOTED_K4", "GEN_HIGH"]
    gen_row = out[out["key"] == "GEN_HIGH"].iloc[0]
    assert int(gen_row["rank"]) == 5
    assert bool(gen_row["is_generated"]) is True
    assert gen_row["source"] == "generated"
    assert float(gen_row["prior"]) == 0.0
    assert int(out["is_generated"].sum()) == 1


@pytest.mark.slow
def test_lao_runner_end_to_end_condition_ab_cache_reuse_and_casmi_lock(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    fb_root = tmp_path / "frozen_baselines"
    FB.build_from_cube("wave_d_s4", fb_root, cube_dir=cube, read_only=False, log=lambda *a: None)

    # 1. CASMI lock refusal BEFORE reading anything (by dataset name AND by out_dir path with benign dataset name!)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        LR.run_lao_evaluation(
            lambda mid, df, ctx: [],
            profile="wave_d_s4",
            datasets=["casmi2022_transfer"],
            modes=("noref",),
            out_dir=tmp_path / "lao_casmi_bad",
            frozen_baselines_dir=fb_root,
            log=lambda *a: None,
        )
    casmi_out_dir = tmp_path / "casmi2022_out_leak"
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        LR.run_lao_evaluation(
            lambda mid, df, ctx: [],
            profile="wave_d_s4",
            datasets=["enveda_natural_products"],
            modes=("noref",),
            out_dir=casmi_out_dir,
            frozen_baselines_dir=fb_root,
            log=lambda *a: None,
        )
    assert not casmi_out_dir.exists()

    # 2. Load ground truth from synthetic cube so our synthetic generator recovers deleted answers in Condition B
    _, _, base_cube, _ = DC.load_cube(cube, channels=[])
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base_cube)

    def _oracle_recover_gen(molecule_id: str, base_ranked_df: pd.DataFrame, ctx: dict):
        # Propose the true answer key (already in base in Cond A -> deduplicated; missing in Cond B -> recovered!)
        # plus one synthetic decoy so Condition A also exercises novel scoring & admission at min_place=4.
        ans_keys = sorted(truth.get(molecule_id, set()))
        cands = []
        if ans_keys:
            cands.append({"key": ans_keys[0], "smiles": "CCO", "gen_rank": 1})
        cands.append({"key": f"GENDEC{abs(hash(molecule_id)) % 10000000:08d}", "smiles": "CCC", "gen_rank": 2})
        return cands

    scorer_calls = {"n": 0, "rows": 0}

    def _fake_scorer(cand_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
        scorer_calls["n"] += 1
        scorer_calls["rows"] += len(cand_df)
        out = cand_df.copy()
        # Give true answer ("CCO") higher neural score than decoy ("CCC")
        out["neural_score"] = np.where(out["smiles"] == "CCO", 0.92, 0.30)
        return out

    cache_local = tmp_path / "sim_cache_local"
    sc1 = SC.SimCache(shared_dir=None, local_dir=cache_local)

    # Run 1: populates SimCache
    res1 = LR.run_lao_evaluation(
        _oracle_recover_gen,
        profile="wave_d_s4",
        datasets=DC.DEV_DATASETS,
        modes=("noref", "twins"),
        kmax=1,
        min_place=4,
        score_mode="local",
        out_dir=tmp_path / "lao_run1",
        sim_cache=sc1,
        frozen_baselines_dir=fb_root,
        cube_dir=cube,
        scorer_fn=_fake_scorer,
        boot=50,
        no_log=True,
        log=lambda *a: None,
    )
    assert res1["schema_version"] == LR.SCHEMA_VERSION
    assert res1["cache_stats"]["cache_misses"] > 0
    assert scorer_calls["n"] > 0
    # Zero Place-1 harm in Condition A & positive recovery in Condition B!
    lao_nr = res1["lao"]["noref"]
    assert lao_nr["slices"]["dev_0_4"]["H_top1"] == 0.0
    assert lao_nr["slices"]["dev_0_4"]["G_mrr25"] > 0.0
    assert lao_nr["slices"]["dev_0_4"]["mean_gen_in_top25"] <= 1.0
    assert res1["dirs"] is not None
    assert "noref" in res1["dirs"]["report"]

    # Run 2: fresh SimCache instance reading the same local_dir -> 100% cache hits, scorer NEVER called!
    scorer_calls_before = scorer_calls["n"]
    sc2 = SC.SimCache(shared_dir=None, local_dir=cache_local)
    res2 = LR.run_lao_evaluation(
        _oracle_recover_gen,
        profile="wave_d_s4",
        datasets=DC.DEV_DATASETS,
        modes=("noref", "twins"),
        kmax=1,
        min_place=4,
        score_mode="local",
        out_dir=tmp_path / "lao_run2",
        sim_cache=sc2,
        frozen_baselines_dir=fb_root,
        cube_dir=cube,
        scorer_fn=_fake_scorer,
        boot=50,
        no_log=True,
        log=lambda *a: None,
    )
    assert res2["cache_stats"]["cache_misses"] == 0
    assert res2["cache_stats"]["cache_hits"] == res1["cache_stats"]["unique_novel_candidates"]
    assert scorer_calls["n"] == scorer_calls_before


@pytest.mark.slow
def test_lao_runner_cross_molecule_score_and_sim_cache_isolation(tmp_path):
    """Two different molecules proposing the SAME novel key must retain distinct query-dependent scores across Run 1 & Run 2."""
    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    fb_root = tmp_path / "frozen_baselines"
    FB.build_from_cube("wave_d_s4", fb_root, cube_dir=cube, read_only=False, log=lambda *a: None)

    env_mols = pq.read_table(fb_root / "wave_d_s4" / "enveda_natural_products" / "noref" / "molecules.parquet").to_pandas()
    mids = env_mols["molecule_id"].astype(str).tolist()
    assert len(mids) >= 2
    mol_a, mol_b = mids[0], mids[1]

    shared_key = "SHAREDNOVEL001"
    other_key = "OTHERNOVEL0002"

    def _shared_key_gen(molecule_id: str, base_ranked_df: pd.DataFrame, ctx: dict):
        if molecule_id in (mol_a, mol_b):
            return [
                {"key": shared_key, "smiles": "CCO", "gen_rank": 1},
                {"key": other_key, "smiles": "CCC", "gen_rank": 2},
            ]
        return []

    score_calls = {"n": 0}

    def _mol_dependent_scorer(cand_df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
        score_calls["n"] += 1
        out = cand_df.copy()
        scores = []
        for mid, k in zip(out["molecule_id"].astype(str), out["key"].astype(str)):
            if mid == mol_a:
                # For mol_a: shared_key wins (0.95 > 0.40)
                scores.append(0.95 if k == shared_key else 0.40)
            elif mid == mol_b:
                # For mol_b: other_key wins (0.90 > 0.15)
                scores.append(0.15 if k == shared_key else 0.90)
            else:
                scores.append(0.10)
        out["neural_score"] = scores
        return out

    cache_dir = tmp_path / "sim_cache_iso"
    for run_idx in (1, 2):
        sc = SC.SimCache(shared_dir=None, local_dir=cache_dir)
        res = LR.run_lao_evaluation(
            _shared_key_gen,
            profile="wave_d_s4",
            datasets=DC.DEV_DATASETS,
            modes=("noref",),
            kmax=1,
            min_place=4,
            score_mode="local",
            out_dir=tmp_path / f"lao_iso_{run_idx}",
            sim_cache=sc,
            frozen_baselines_dir=fb_root,
            cube_dir=cube,
            scorer_fn=_mol_dependent_scorer,
            boot=20,
            no_log=True,
            log=lambda *a: None,
        )
        if run_idx == 1:
            assert res["cache_stats"]["cache_misses"] == 4
            assert score_calls["n"] == 1
        else:
            assert res["cache_stats"]["cache_misses"] == 0
            assert res["cache_stats"]["cache_hits"] == 4
            assert score_calls["n"] == 1

        rk_a = pd.read_parquet(tmp_path / f"lao_iso_{run_idx}" / "cond_a" / "noref" / "enveda_natural_products" / "ranked.parquet")
        gen_a = rk_a[(rk_a["molecule_id"] == mol_a) & (rk_a["is_generated"].astype(bool))]
        gen_b = rk_a[(rk_a["molecule_id"] == mol_b) & (rk_a["is_generated"].astype(bool))]
        assert len(gen_a) == 1 and gen_a.iloc[0]["key"] == shared_key
        assert len(gen_b) == 1 and gen_b.iloc[0]["key"] == other_key
        assert float(gen_a.iloc[0]["score"]) == pytest.approx(0.95)
        assert float(gen_b.iloc[0]["score"]) == pytest.approx(0.90)


# --------------------------------------------------------------------------------------------- Zero forbidden imports


def test_zero_forbidden_imports_in_items_3_4_modules():
    for rel in (
        "pipeline/colab_client.py",
        "pipeline/isomer_rank/colab_batch_score.py",
        "pipeline/evaluation/lao_runner.py",
        "pipeline/evaluation/sim_cache.py",
        "pipeline/evaluation/frozen_baselines.py",
        "pipeline/paths.py",
    ):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pipeline.results"), f"{rel} imports {node.module}"
                assert "legacy" not in node.module.split(".")[0], f"{rel} imports {node.module}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pipeline.results"), f"{rel} imports {alias.name}"
                    assert "legacy" not in alias.name.split(".")[0], f"{rel} imports {alias.name}"
