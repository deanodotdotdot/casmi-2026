"""Unit tests for Wave 14/15 Process Bundle Part 1 (Items #1 & #2.1):
- `pipeline/colab_client.py`: 4h MAX_TIMEOUT_SECONDS (14400) + guardrails, >=180s/>=240s reassembly
  defaults, periodic mid-run checkpoint sync during poll, fast remote static-pack pull + fallback.
- `scripts/prepare_colab_static_packs.py`: `--dry-run` default ON, SHA-256 + INSTALLED.json +
  `banned_keys` verification via `identity.load_protected()`, Kaggle metadata, `--execute` refusal.
- `pipeline/colab_job.py`: shared runner tarball, `simulable_mask.npy` preflight, cumulative CU
  ledger (`max(spent_cu, elapsed_s * rate / 3600)`), resumed-segment-safe 100-step timing regex
  ignoring `global_step=`, guaranteed artifact + log download on error, `colab --config ... stop`
  in `finally:`.

0 CU, 0 real Colab/Kaggle network mutations, 0 CASMI reads.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline import colab_job as CJ  # noqa: E402
from scripts import prepare_colab_static_packs as PDSP  # noqa: E402


# --------------------------------------------------------------------------------------------- 1. 4h timeout & guardrails


def test_max_timeout_14400_and_long_run_guardrails(tmp_path: Path) -> None:
    # Legacy MAX_TIMEOUT_SECONDS = 3300 preserved for existing launchers!
    assert CC.MAX_TIMEOUT_SECONDS == 3300
    assert CC.MAX_LONG_TIMEOUT_SECONDS == 14400
    assert CC.DEFAULT_TIMEOUT_SECONDS == 2700
    assert CC.SHORT_COMMAND_MAX_TIMEOUT_SECONDS == 3600

    # <= 3300s still works with single-arg call (100% backward compatible)
    assert CC.validate_timeout_seconds(60) == 60
    assert CC.validate_timeout_seconds(2700) == 2700
    assert CC.validate_timeout_seconds(3300) == 3300

    # Without allow_long_timeout=True, > 3300s MUST still be rejected
    with pytest.raises(ValueError, match="3300"):
        CC.validate_timeout_seconds(3600)

    # > 14400s always rejected even with allow_long_timeout=True
    with pytest.raises(ValueError, match="14400"):
        CC.validate_timeout_seconds(14401, allow_long_timeout=True, max_cu_budget=20.0, stall_timeout_seconds=600)

    # > 3600s with allow_long_timeout=True but missing max_cu_budget or stall_timeout_seconds MUST raise
    with pytest.raises(ValueError, match="max_cu_budget"):
        CC.validate_timeout_seconds(7200, allow_long_timeout=True)
    with pytest.raises(ValueError, match="max_cu_budget"):
        CC.validate_timeout_seconds(14400, allow_long_timeout=True, max_cu_budget=0.0, stall_timeout_seconds=600)
    with pytest.raises(ValueError, match="stall_timeout_seconds"):
        CC.validate_timeout_seconds(14400, allow_long_timeout=True, max_cu_budget=15.0, stall_timeout_seconds=None)
    with pytest.raises(ValueError, match="stall_timeout_seconds"):
        CC.validate_timeout_seconds(14400, allow_long_timeout=True, max_cu_budget=15.0, stall_timeout_seconds=30)

    # > 3600s with allow_long_timeout=True, explicit max_cu_budget > 0, and stall_timeout_seconds >= 60 succeeds
    assert CC.validate_timeout_seconds(14400, allow_long_timeout=True, max_cu_budget=12.0, stall_timeout_seconds=600) == 14400

    # compute_cu_budget_check supports 4h L4 run when allow_long_timeout=True (4 * 2.73 = 10.92 CU <= 12.0 CU)
    chk = CC.compute_cu_budget_check("L4", None, 14400, 12.0, allow_long_timeout=True)
    assert chk["within_budget"] is True
    assert chk["worst_case_cu"] == pytest.approx(10.92, abs=0.01)

    # colab_job.run_colab_job refuses > 3600s without explicit max_cu_budget (no silent default!)
    with pytest.raises(ValueError, match="explicit --max-cu-budget"):
        CJ.run_colab_job(
            session="s-no-budget",
            remote_cmd="echo hi",
            out_dir=tmp_path / "nb",
            gpu="L4",
            timeout_seconds=7200,
            dry_run=True,
            log=lambda *a: None,
        )

    # poll_remote_job enforces allow_long_timeout & max_cu_budget for timeout_seconds > 3600
    cfg = tmp_path / "s.json"
    cfg.write_text("{}", encoding="utf-8")

    def _done_exec(session, code, config, **kwargs):
        return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:DONE:0\nPOLL_LINES:1\nPOLL_ALIVE:0\n", stderr="")

    with pytest.raises(ValueError, match="3300"):
        CC.poll_remote_job(
            "s-long",
            cfg,
            timeout_seconds=10800,
            stall_timeout_seconds=600,
            exec_fn=_done_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )

    with pytest.raises(ValueError, match="max_cu_budget"):
        CC.poll_remote_job(
            "s-long",
            cfg,
            timeout_seconds=10800,
            stall_timeout_seconds=600,
            allow_long_timeout=True,
            exec_fn=_done_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )

    res = CC.poll_remote_job(
        "s-long",
        cfg,
        timeout_seconds=14400,
        stall_timeout_seconds=600,
        allow_long_timeout=True,
        max_cu_budget=12.0,
        exec_fn=_done_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert res["rc"] == 0


# --------------------------------------------------------------------------------------------- 2. Reassembly defaults >=180 / >=240


def test_reassembly_defaults_raised_and_configurable() -> None:
    assert CC.DEFAULT_REASSEMBLY_REMOTE_TIMEOUT >= 180
    assert CC.DEFAULT_REASSEMBLY_LOCAL_TIMEOUT >= 240

    r_t, l_t = CC.compute_reassembly_timeouts(450 * 1024 * 1024)  # 450 MB checkpoint
    assert r_t >= 180
    assert l_t >= 240
    assert l_t >= r_t

    # Configurable overrides still work
    assert CC.compute_reassembly_timeouts(450 * 1024 * 1024, remote_timeout=200, local_timeout=280) == (200, 280)


# --------------------------------------------------------------------------------------------- 3. Periodic checkpoint sync during poll


def test_periodic_checkpoint_sync_during_poll(tmp_path: Path) -> None:
    cfg = tmp_path / "s.json"
    cfg.write_text("{}", encoding="utf-8")

    clk = {"t": 0.0}
    polls = {"n": 0}
    synced_calls: list[tuple[str, str, float]] = []

    def _poll_exec(session, code, config, **kwargs):
        if "POLL_STATUS:" in code:
            polls["n"] += 1
            if polls["n"] >= 7:
                return subprocess.CompletedProcess(
                    [], 0, stdout=f"POLL_STATUS:DONE:0\nPOLL_LINES:{polls['n']}\nPOLL_ALIVE:0\n", stderr=""
                )
            return subprocess.CompletedProcess(
                [], 0, stdout=f"POLL_STATUS:RUNNING\nPOLL_LINES:{polls['n']}\nPOLL_ALIVE:1\n", stderr=""
            )
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    def _fake_sync(remote_p: str, local_p: Path) -> None:
        synced_calls.append((remote_p, str(local_p), clk["t"]))
        if len(synced_calls) == 1:
            # First sync raises transient error -> must NOT abort poll!
            raise RuntimeError("transient network hiccup")
        local_p.write_bytes(b"ckpt-bytes")

    local_ckpt = tmp_path / "synced" / "resume_state.pt"
    res = CC.poll_remote_job(
        "s-sync",
        cfg,
        timeout_seconds=10800,
        stall_timeout_seconds=1200,
        poll_interval_seconds=600,
        allow_long_timeout=True,
        max_cu_budget=12.0,
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=[("/content/out/resume_state.pt", local_ckpt)],
        checkpoint_sync_interval_seconds=1800,
        checkpoint_sync_fn=_fake_sync,
        exec_fn=_poll_exec,
        sleep_fn=lambda s: clk.__setitem__("t", clk["t"] + float(s)),
        monotonic_fn=lambda: clk["t"],
        log=lambda *a: None,
    )
    assert res["rc"] == 0
    # At t=1800 (poll 3) and t=3600 (poll 6) -> 2 periodic syncs before poll 7 finishes at t=4200
    assert len(synced_calls) == 2
    assert synced_calls[0][2] == pytest.approx(1800.0)
    assert synced_calls[1][2] == pytest.approx(3600.0)
    assert len(res["checkpoint_syncs"]) == 2
    assert len(res["checkpoint_syncs"][0]["errors"]) == 1
    assert res["checkpoint_syncs"][1]["synced"] == ["/content/out/resume_state.pt"]
    assert local_ckpt.read_bytes() == b"ckpt-bytes"


# --------------------------------------------------------------------------------------------- 4. Static pack remote pull + fallback


def test_pull_static_pack_remote_success_and_fallback(tmp_path: Path) -> None:
    cfg = tmp_path / "s.json"
    cfg.write_text("{}", encoding="utf-8")

    local_pack = tmp_path / "pack"
    local_pack.mkdir()
    f1 = local_pack / "molecules.parquet"
    f1.write_bytes(b"fake-molecules-payload")
    sha1 = hashlib.sha256(b"fake-molecules-payload").hexdigest()

    # Case A: Fast Kaggle remote pull succeeds & verifies SHA-256 -> 0 uploads!
    upload_count = {"n": 0}

    def _no_upload_cmd(cmd, *, timeout=300, check=True):
        upload_count["n"] += 1
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _kaggle_ok_exec(session, code, config, **kwargs):
        assert "owner/w13-pack" in code
        assert sha1 in code
        payload = json.dumps({"source": "kagglehub", "verified": ["molecules.parquet"]})
        return subprocess.CompletedProcess([], 0, stdout=f"STATIC_PACK_PULL_OK:{payload}\n", stderr="")

    res_ok = CC.pull_static_pack_remote(
        "s-pull",
        "/content/pack",
        cfg,
        expected_sha256={"molecules.parquet": sha1},
        kaggle_dataset="owner/w13-pack",
        local_pack_dir=local_pack,
        run_cmd=_no_upload_cmd,
        exec_fn=_kaggle_ok_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert res_ok["source"] == "kagglehub"
    assert res_ok["fallback_used"] is False
    assert upload_count["n"] == 0

    # Case B: Remote pull fails -> automatic fallback to upload_file_chunked + SHA verify
    def _pull_fail_then_upload_exec(session, code, config, **kwargs):
        if "STATIC_PACK_PULL_OK" in code:
            return subprocess.CompletedProcess([], 1, stdout="", stderr="403 Forbidden: no kaggle creds")
        return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_SHA_OK {sha1[:12]}\n", stderr="")

    res_fb = CC.pull_static_pack_remote(
        "s-pull",
        "/content/pack",
        cfg,
        expected_sha256={"molecules.parquet": sha1},
        kaggle_dataset="owner/w13-pack",
        local_pack_dir=local_pack,
        fallback_to_upload=True,
        run_cmd=_no_upload_cmd,
        exec_fn=_pull_fail_then_upload_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert res_fb["source"] == "chunk_upload_fallback"
    assert res_fb["fallback_used"] is True
    assert res_fb["verified_files"] == ["molecules.parquet"]
    assert upload_count["n"] == 1

    # Case C: Remote pull fails with fallback_to_upload=False -> raises fail-closed
    with pytest.raises(RuntimeError, match="Static pack remote pull failed"):
        CC.pull_static_pack_remote(
            "s-pull",
            "/content/pack",
            cfg,
            expected_sha256={"molecules.parquet": sha1},
            kaggle_dataset="owner/w13-pack",
            local_pack_dir=local_pack,
            fallback_to_upload=False,
            run_cmd=_no_upload_cmd,
            exec_fn=_pull_fail_then_upload_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )

    # Case D: Remote pull with empty expected_sha256 MUST fail closed
    with pytest.raises(ValueError, match="expected_sha256 must be non-empty"):
        CC.pull_static_pack_remote(
            "s-pull",
            "/content/pack",
            cfg,
            expected_sha256={},
            kaggle_dataset="owner/w13-pack",
            local_pack_dir=local_pack,
            run_cmd=_no_upload_cmd,
            exec_fn=_kaggle_ok_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )


# --------------------------------------------------------------------------------------------- 5. prepare_colab_static_packs.py --dry-run


def test_prepare_colab_static_packs_dry_run_audit_and_execute_guard(tmp_path: Path) -> None:
    # Synthetic frozen dir for identity.load_protected()
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "final_slice_t1.txt").write_text("MOL_PROTECTED_1\n", encoding="utf-8")
    (frozen / "tier1.json").write_text(
        json.dumps({"molecules": {"MOL_PROTECTED_1": {"molecule_key": "BANNEDKEY12345"}}}),
        encoding="utf-8",
    )
    (frozen / "alias_keys_t1.json").write_text(
        json.dumps({"MOL_PROTECTED_1": ["ALIASBANNED999"]}),
        encoding="utf-8",
    )

    # Synthetic clean pack + synthetic leaked pack
    inputs = tmp_path / "build"
    clean_pack = inputs / "w13_unified_timstof_pack"
    clean_pack.mkdir(parents=True)
    pq_clean = clean_pack / "molecules.parquet"
    pq.write_table(pa.table({"molecule_key": ["SAFEKEY0000001", "SAFEKEY0000002"]}), pq_clean)
    sha_clean = CC.sha256_file(pq_clean)
    (clean_pack / "INSTALLED.json").write_text(
        json.dumps({"files": [{"path": "build/w13_unified_timstof_pack/molecules.parquet", "sha256": sha_clean}]}),
        encoding="utf-8",
    )

    alkali_pack = inputs / "w14_t25_iceberg_alkali_pack"
    alkali_pack.mkdir(parents=True)
    pq_alk = alkali_pack / "alkali_dehyd_sim_molecules.parquet"
    pq.write_table(pa.table({"inchikey": ["SAFEKEY0000003-UHFFFAOYSA-N"]}), pq_alk)
    sha_alk = CC.sha256_file(pq_alk)
    (alkali_pack / "INSTALLED.json").write_text(
        json.dumps({"files": {"alkali_dehyd_sim_molecules.parquet": {"sha256": sha_alk}}}),
        encoding="utf-8",
    )

    # Default CLI args have dry_run=True
    args = PDSP.build_argparser().parse_args([])
    assert args.dry_run is True

    out_json = tmp_path / "audit.json"
    report = PDSP.run_prepare_static_packs(
        inputs_dir=inputs,
        frozen_dir=frozen,
        kaggle_owner="testuser",
        dry_run=True,
        out_json=out_json,
    )
    assert report["dry_run"] is True
    assert report["kaggle_network_mutations"] == 0
    assert report["casmi_files_read"] == 0
    assert report["all_ok"] is True
    assert report["protected_n_ids"] == 1
    assert report["protected_n_keys"] == 2
    assert len(report["packs"]) == 2
    for p in report["packs"]:
        assert p["ok"] is True
        assert p["n_banned_hits"] == 0
        assert p["installed_sha_mismatches"] == []
        assert p["kaggle_metadata"]["isPrivate"] is True
        assert p["kaggle_metadata"]["id"].startswith("testuser/")
    assert out_json.is_file()

    # Injecting a protected alias key MUST fail banned_keys check!
    pq.write_table(pa.table({"inchikey14": ["SAFEKEY0000001", "ALIASBANNED999"]}), pq_alk)
    report_leak = PDSP.run_prepare_static_packs(
        inputs_dir=inputs,
        frozen_dir=frozen,
        kaggle_owner="testuser",
        dry_run=True,
    )
    assert report_leak["all_ok"] is False
    assert report_leak["packs"][1]["n_banned_hits"] == 1

    # Missing INSTALLED.json or missing file listed in INSTALLED.json MUST fail audit
    (alkali_pack / "INSTALLED.json").write_text(
        json.dumps({"files": {"alkali_dehyd_sim_molecules.parquet": {"sha256": sha_alk}, "missing_file.parquet": {"sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    pq.write_table(pa.table({"inchikey": ["SAFEKEY0000003-UHFFFAOYSA-N"]}), pq_alk)
    report_missing = PDSP.run_prepare_static_packs(
        inputs_dir=inputs,
        frozen_dir=frozen,
        kaggle_owner="testuser",
        dry_run=True,
    )
    assert report_missing["all_ok"] is False
    assert report_missing["packs"][1]["installed_missing_files"] == ["missing_file.parquet"]

    (alkali_pack / "INSTALLED.json").unlink()
    report_no_inst = PDSP.run_prepare_static_packs(
        inputs_dir=inputs,
        frozen_dir=frozen,
        kaggle_owner="testuser",
        dry_run=True,
    )
    assert report_no_inst["all_ok"] is False
    assert report_no_inst["packs"][1]["installed_manifest_present"] is False

    # Passing --execute (dry_run=False) MUST refuse without touching Kaggle!
    with pytest.raises(RuntimeError, match="AGENTS.md requires explicit user approval"):
        PDSP.run_prepare_static_packs(inputs_dir=inputs, frozen_dir=frozen, dry_run=False)


# --------------------------------------------------------------------------------------------- 6. colab_job.py CU ledger math


def test_colab_job_cumulative_cu_ledger_math(tmp_path: Path) -> None:
    ledger = tmp_path / "colab_cu_ledger.jsonl"
    entries = [
        # Case 1: spent_cu > elapsed * rate (e.g. spent_cu=3.5, L4 3600s = 2.73) -> 3.5
        {"allocated_gpu": "L4", "spent_cu": 3.5, "elapsed_s": 3600.0},
        # Case 2: stale Colab balance (spent_cu=0.0, L4 3600s = 2.73) -> 2.73
        {"allocated_gpu": "L4", "spent_cu": 0.0, "elapsed_s": 3600.0},
        # Case 3: unreadable post balance (spent_cu=None, A100 1800s = 6.0) -> 6.0
        {"allocated_gpu": "A100", "spent_cu": None, "elapsed_s": 1800.0},
    ]
    ledger.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    expected = round(3.5 + 2.73 + 6.0, 4)
    assert CJ.read_cumulative_cu(ledger) == pytest.approx(expected, abs=1e-4)

    # Cap enforcement: prior 12.23 + seg 10.92 + buffer 0.5 = 23.65 <= 25.0 OK, > 20.0 raises
    ok = CJ.enforce_cumulative_cu_cap(ledger, segment_worst_cu=10.92, hard_cap_cu=25.0, startup_buffer_cu=0.5)
    assert ok["projected_cumulative_cu"] == pytest.approx(23.65, abs=0.01)

    with pytest.raises(RuntimeError, match="hard_cap_cu"):
        CJ.enforce_cumulative_cu_cap(ledger, segment_worst_cu=10.92, hard_cap_cu=20.0, startup_buffer_cu=0.5)


# --------------------------------------------------------------------------------------------- 7. Resumed-segment timing regex


def test_colab_job_resumed_segment_timing_regex_ignores_global_step() -> None:
    sample_log = "\n".join([
        "[info] Resuming from /content/resume_state.pt (epoch=4, global_step=1200, best_val=0.42)",
        "[resume] loaded checkpoint global_step=1200 lr=1e-4 elapsed=0.0s",
        "Restored state with global_step=1200 | loss=0.91",
        "Info: step 50 warmup configured",  # no /TOTAL and no train metric -> ignored
        "[ep 5/30] step 1200/5000 | loss=0.812 | lr=1.0e-4 | elapsed=10.0s",
        "[ep 5/30] step 1250/5000 | loss=0.790 | lr=1.0e-4 | elapsed=35.0s",
        "[ep 5/30] step 1300/5000 | loss=0.771 | lr=1.0e-4 | elapsed=60.0s",
    ])
    rows = CJ.parse_training_step_timings(sample_log)
    assert [r["step"] for r in rows] == [1200, 1250, 1300]
    assert all("global_step=" not in r["line"] for r in rows)

    proj = CJ.project_cu_from_step_timings(sample_log, total_steps=5000, gpu="L4", min_delta_steps=100)
    assert proj is not None
    assert proj["segment_start_step"] == 1200
    assert proj["current_step"] == 1300
    assert proj["delta_steps"] == 100
    # 50.0s for 100 steps -> 0.5 s/step
    assert proj["sec_per_step"] == pytest.approx(0.5, abs=1e-4)
    # Remaining: 3700 steps * 0.5s = 1850s -> (1850/3600) * 2.73 = 1.4029 CU
    assert proj["projected_remaining_cu"] == pytest.approx((1850.0 / 3600.0) * 2.73, abs=1e-3)

    # Banner-only log with global_step= returns empty list and None projection
    banner_only = "Resuming from /content/resume_state.pt global_step=2400 loss=0.5 elapsed=1.0s\n"
    assert CJ.parse_training_step_timings(banner_only) == []
    assert CJ.project_cu_from_step_timings(banner_only, total_steps=5000, gpu="L4") is None

    # `| 0.42 s/step` MUST NOT be parsed as elapsed_s (would cause ~1000x under-projection)!
    sps_log = "\n".join([
        "step 1200/5000 | loss=1.2 | 0.42 s/step",
        "step 1300/5000 | loss=1.1 | 0.45 s/step",
    ])
    sps_rows = CJ.parse_training_step_timings(sps_log)
    assert len(sps_rows) == 2
    assert sps_rows[0]["elapsed_s"] is None
    assert sps_rows[1]["elapsed_s"] is None
    assert sps_rows[0]["sec_per_step"] == pytest.approx(0.42)
    assert sps_rows[1]["sec_per_step"] == pytest.approx(0.45)
    sps_proj = CJ.project_cu_from_step_timings(sps_log, total_steps=5000, gpu="L4", min_delta_steps=100)
    assert sps_proj is not None
    assert sps_proj["sec_per_step"] == pytest.approx(0.435, abs=1e-4)
    assert sps_proj["projected_remaining_cu"] == pytest.approx((3700 * 0.435 / 3600.0) * 2.73, abs=1e-3)


# --------------------------------------------------------------------------------------------- 8. simulable_mask preflight


def test_colab_job_simulable_mask_preflight(tmp_path: Path) -> None:
    # Optional missing -> ok
    assert CJ.preflight_simulable_mask(tmp_path / "missing.npy", require_exists=False)["present"] is False
    # Required missing -> raises
    with pytest.raises(FileNotFoundError):
        CJ.preflight_simulable_mask(tmp_path / "missing.npy", require_exists=True)

    # Valid 1D bool mask
    mask_p = tmp_path / "simulable_mask.npy"
    np.save(mask_p, np.array([True, False, True, True], dtype=np.bool_))
    info = CJ.preflight_simulable_mask(mask_p, expected_n_molecules=4, require_exists=True)
    assert info["present"] is True
    assert info["n_total"] == 4
    assert info["n_simulable"] == 3
    assert info["frac_simulable"] == pytest.approx(0.75)

    # Length mismatch -> raises
    with pytest.raises(ValueError, match="length mismatch"):
        CJ.preflight_simulable_mask(mask_p, expected_n_molecules=5)

    # All False -> raises
    all_false = tmp_path / "all_false.npy"
    np.save(all_false, np.zeros(4, dtype=np.bool_))
    with pytest.raises(ValueError, match="0 simulable"):
        CJ.preflight_simulable_mask(all_false)


# --------------------------------------------------------------------------------------------- 9. colab_job download-on-error + stop in finally


def test_colab_job_download_on_error_and_guaranteed_stop_in_finally(tmp_path: Path) -> None:
    out_dir = tmp_path / "job_out"
    seen_cmds: list[list[str]] = []
    downloaded_pairs: list[tuple[str, str]] = []
    in_session_when_downloading: list[bool] = []
    session_state = {"open": False}

    def _mock_run_cmd(cmd, *, timeout=300, check=True):
        seen_cmds.append(list(cmd))
        assert cmd[1] == "--config", f"--config must precede subcommand: {cmd}"
        sub = cmd[3]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
        if sub in ("sessions", "new", "stop", "upload"):
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if sub == "download":
            in_session_when_downloading.append(session_state["open"])
            remote_p = cmd[6]
            local_p = Path(cmd[7])
            downloaded_pairs.append((remote_p, str(local_p)))
            local_p.parent.mkdir(parents=True, exist_ok=True)
            if remote_p.endswith(".log"):
                local_p.write_bytes(b"step 100/5000 loss=0.9\nOOM error\n")
            else:
                local_p.write_bytes(b"saved-checkpoint-before-crash")
            return subprocess.CompletedProcess(cmd, 0, stdout="downloaded", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    def _mock_exec(session, code, config, **kwargs):
        if "UPLOAD_SHA_OK" in code:
            # Extract expected sha from generated script
            exp = code.split("exp = '", 1)[1].split("'", 1)[0]
            return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_SHA_OK {exp[:12]}\n", stderr="")
        if "UPLOAD_REASM_OK" in code:
            exp = code.split("exp = '", 1)[1].split("'", 1)[0]
            return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_REASM_OK {exp[:12]}\n", stderr="")
        if "CODE_UNPACK_OK" in code:
            return subprocess.CompletedProcess([], 0, stdout="CODE_UNPACK_OK /content/code\n", stderr="")
        if "LAUNCHED_PID" in code:
            return subprocess.CompletedProcess([], 0, stdout="LAUNCHED_PID 9999\n", stderr="")
        if "POLL_STATUS:" in code:
            # Remote job exits with non-zero rc=137 (OOM)
            return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:DONE:137\nPOLL_LINES:2\nPOLL_ALIVE:0\n", stderr="")
        if "DL_META:" in code:
            if ".log" in code:
                payload = b"step 100/5000 loss=0.9\nOOM error\n"
            else:
                payload = b"saved-checkpoint-before-crash"
            sha = hashlib.sha256(payload).hexdigest()
            return subprocess.CompletedProcess(
                [], 0, stdout="DL_META:" + json.dumps({"size": len(payload), "sha256": sha, "parts": []}) + "\n", stderr=""
            )
        return subprocess.CompletedProcess([], 0, stdout="tail line\n", stderr="")

    class _TrackingSession(CC.ColabSession):
        def __enter__(self):
            res = super().__enter__()
            session_state["open"] = True
            return res

        def __exit__(self, exc_type, exc_val, exc_tb):
            session_state["open"] = False
            return super().__exit__(exc_type, exc_val, exc_tb)

    local_ckpt = out_dir / "resume_state.pt"
    with pytest.raises(RuntimeError, match="rc=137"):
        CJ.run_colab_job(
            session="s-err-dl",
            remote_cmd="python3 train.py",
            out_dir=out_dir,
            gpu="L4",
            timeout_seconds=10800,
            stall_timeout_seconds=600,
            max_cu_budget=10.0,
            job_prefix="/content/job/train",
            download_artifacts=[("/content/out/resume_state.pt", local_ckpt)],
            session_factory=_TrackingSession,
            run_cmd=_mock_run_cmd,
            exec_fn=_mock_exec,
            sleep_fn=lambda _s: None,
            log=lambda *a: None,
        )

    # Both log and checkpoint MUST have been downloaded INSIDE the open ColabSession!
    assert in_session_when_downloading == [True, True]
    assert (out_dir / "train.log").read_bytes() == b"step 100/5000 loss=0.9\nOOM error\n"
    assert local_ckpt.read_bytes() == b"saved-checkpoint-before-crash"

    # Both ColabSession.__exit__ AND outer finally: issued `colab --config ... stop -s s-err-dl`
    stop_cmds = [c for c in seen_cmds if c[3] == "stop"]
    assert len(stop_cmds) >= 2
    for c in stop_cmds:
        assert c[1] == "--config"
        assert c[3:6] == ["stop", "-s", "s-err-dl"]


def test_colab_job_dry_run_and_tarball_contains_colab_job(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry"
    plan = CJ.run_colab_job(
        session="s-dry",
        remote_cmd="echo hello",
        out_dir=out_dir,
        gpu="L4",
        timeout_seconds=14400,
        stall_timeout_seconds=600,
        max_cu_budget=12.0,
        dry_run=True,
        log=lambda *a: None,
    )
    assert plan["dry_run"] is True
    assert plan["timeout_seconds"] == 14400
    assert plan["budget_check"]["within_budget"] is True
    tar_p = Path(plan["tarball_path"])
    assert tar_p.is_file()
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    assert "pipeline/colab_client.py" in names
    assert "pipeline/colab_job.py" in names
    assert "clean/adducts.py" in names


def test_colab_job_download_error_sets_status_and_cli_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "dl_err"

    def _ok_run_cmd(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
        if sub in ("sessions", "new", "stop", "upload"):
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if sub == "download":
            # Log downloads fine, artifact download fails
            if cmd[6].endswith(".log"):
                Path(cmd[7]).write_bytes(b"done\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            raise RuntimeError("missing remote artifact")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    def _ok_exec(session, code, config, **kwargs):
        if "UPLOAD_SHA_OK" in code:
            exp = code.split("exp = '", 1)[1].split("'", 1)[0]
            return subprocess.CompletedProcess([], 0, stdout=f"UPLOAD_SHA_OK {exp[:12]}\n", stderr="")
        if "CODE_UNPACK_OK" in code:
            return subprocess.CompletedProcess([], 0, stdout="CODE_UNPACK_OK /content/code\n", stderr="")
        if "LAUNCHED_PID" in code:
            return subprocess.CompletedProcess([], 0, stdout="LAUNCHED_PID 1234\n", stderr="")
        if "POLL_STATUS:" in code:
            return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:DONE:0\nPOLL_LINES:1\nPOLL_ALIVE:0\n", stderr="")
        if "DL_META:" in code:
            if ".log" in code:
                sha = hashlib.sha256(b"done\n").hexdigest()
                return subprocess.CompletedProcess([], 0, stdout="DL_META:" + json.dumps({"size": 5, "sha256": sha, "parts": []}) + "\n", stderr="")
            return subprocess.CompletedProcess([], 1, stdout="", stderr="FileNotFoundError")
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    res = CJ.run_colab_job(
        session="s-dl-err",
        remote_cmd="echo ok",
        out_dir=out_dir,
        gpu="L4",
        timeout_seconds=1200,
        download_artifacts=[("/content/out/missing.pt", out_dir / "missing.pt")],
        run_cmd=_ok_run_cmd,
        exec_fn=_ok_exec,
        sleep_fn=lambda _s: None,
        log=lambda *a: None,
    )
    assert res["status"] == "download_error"
    assert len(res["download_errors"]) == 1

    # CLI main() MUST return non-zero (1) when run_colab_job reports download_error
    monkeypatch.setattr(CJ, "run_colab_job", lambda **kwargs: res)
    rc = CJ.main(["-s", "s-dl-err", "--remote-cmd", "echo ok", "--out-dir", str(out_dir)])
    assert rc == 1
