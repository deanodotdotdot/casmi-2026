"""Comprehensive unit & integration tests for swarm CPU/compute infrastructure optimizations:

  1. `pipeline/threading_guard.py`:
     - `worker_env`, `configure_worker_threads` (env vars, PyTorch, Numba post-import JIT safety,
       interop-thread RuntimeError resilience), `mp_worker_initializer` in `ProcessPoolExecutor`
       and `multiprocessing.Pool`, `compute_core_budget` (live/stale claims, `SWARM_MAX_CORES` override).
  2. `scripts/swarm_status.py cpu-budget` & `show` + docs references check (`AGENTS.md`, `swarm_coordinator_prompt.md`).
  3. `pipeline/evaluation/frozen_baselines.py` + `pipeline/evaluation/judge.py dirs --baseline-profile` + `pipeline/paths.py`:
     - `build_from_cube` (bit-for-bit `max_rr_diff == 0.0`, read-only freeze), `register_live`,
       `resolve_baseline_dirs`, SHA-256 tamper detection, strict CASMI lock enforcement (fail-closed
       without BOTH `--casmi-locked` and valid `PASS` record, including `is_casmi=True` manifest flag),
       and end-to-end `judge.py dirs --baseline-profile` + `judge.py lao --baseline-profile`.
  4. `pipeline/isomer_rank/colab_batch_score.py`:
     - `--mode plan` (0-CU dry run, NEVER calls `colab`, budget check across primary AND all fallback GPUs,
       timeout <= 3300s), `--config` placement before every subcommand, >1,000 CU guard, 24 MB chunk
       split/reassembly + SHA-256 mismatch fail-closed, self-contained code bundle extraction & import
       outside repo + `--help`, CASMI lock enforcement, TF32-disabled & T4 clamping guards, `--mode local`
       schema & `.record.json` verification, and ZERO `pipeline.results.*` / `legacy-pipeline` imports.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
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

from pipeline import paths
from pipeline import threading_guard as TG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.tests.test_dev04_judge import _make_synthetic_cube

ROOT = Path(__file__).resolve().parents[2]
SWARM_SCRIPT = ROOT / "scripts" / "swarm_status.py"


def _inspect_worker_state(_x: int) -> dict:
    return {
        "env": {k: os.environ.get(k) for k in TG.THREAD_ENV_VARS},
        "nice": os.nice(0) if hasattr(os, "nice") else None,
    }


# --------------------------------------------------------------------------------------------- Item 1: threading_guard


def test_threading_guard_worker_env_and_configure_threads(monkeypatch):
    base = {"CUSTOM_VAR": "keep_me", "OMP_NUM_THREADS": "16"}
    env = TG.worker_env(2, base_env=base)
    assert base["OMP_NUM_THREADS"] == "16"  # base_env not mutated
    assert env["CUSTOM_VAR"] == "keep_me"
    for k in TG.CHILD_THREAD_ENV_VARS:
        assert env[k] == "2"

    for bad in (0, -1, True, False):
        with pytest.raises(ValueError):
            TG.worker_env(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TG.configure_worker_threads(bad)  # type: ignore[arg-type]

    # Save & restore env and torch/numba thread counts cleanly
    saved_env = {k: os.environ.get(k) for k in TG.CHILD_THREAD_ENV_VARS}
    import numba
    import torch

    saved_torch = torch.get_num_threads()
    saved_numba = numba.get_num_threads()
    try:
        # Calling configure_worker_threads AFTER numba & torch are imported must:
        # 1. set all 7 THREAD_ENV_VARS,
        # 2. set torch & numba threads safely without failing on already-initialized interop threads,
        # 3. NOT break subsequent @numba.njit compilation via _env_reloader!
        res = TG.configure_worker_threads(1, set_env=True, set_torch=True, set_numba=True)
        assert res["threads"] == 1
        assert res["env_set"] is True
        assert res["torch_threads"] == 1
        assert res["numba_threads"] == 1
        for k in TG.THREAD_ENV_VARS:
            assert os.environ[k] == "1"
        assert torch.get_num_threads() == 1
        assert numba.get_num_threads() == 1

        # Verify calling a second time when interop threads might already be set never raises
        res2 = TG.configure_worker_threads(2, set_env=True, set_torch=True, set_numba=True)
        assert res2["torch_threads"] == 2
        assert torch.get_num_threads() == 2

        # Regression guard: compiling & running a fresh @numba.njit kernel after configure_worker_threads MUST succeed!
        @numba.njit
        def _add_one(arr):
            out = np.empty_like(arr)
            for i in range(len(arr)):
                out[i] = arr[i] + 1
            return out

        got = _add_one(np.array([1, 2, 3], dtype=np.int64))
        assert got.tolist() == [2, 3, 4]
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        torch.set_num_threads(saved_torch)
        try:
            numba.set_num_threads(min(saved_numba, int(numba.config.NUMBA_NUM_THREADS)))
        except Exception:
            pass


@pytest.mark.slow
def test_threading_guard_mp_worker_initializer_in_pools():
    parent_nice = os.nice(0) if hasattr(os, "nice") else 0
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=mp.get_context("spawn"),
        initializer=TG.mp_worker_initializer,
        initargs=(1, 2),
    ) as ex:
        st = ex.submit(_inspect_worker_state, 0).result()
    for k in TG.THREAD_ENV_VARS:
        assert st["env"][k] == "1"
    if hasattr(os, "nice"):
        assert st["nice"] >= parent_nice + 2

    with mp.get_context("spawn").Pool(processes=1, initializer=TG.mp_worker_initializer, initargs=(1, 0)) as pool:
        st2 = pool.map(_inspect_worker_state, [0])[0]
    for k in TG.THREAD_ENV_VARS:
        assert st2["env"][k] == "1"


def test_compute_core_budget_claims_and_env_override(tmp_path, monkeypatch):
    swarm_dir = tmp_path / "swarm"
    cdir = swarm_dir / "claims"
    cdir.mkdir(parents=True)
    now_iso = TG.datetime.now(TG.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # 3 active claims + 1 stale claim (dead PID) + 1 corrupt file
    for i in range(3):
        (cdir / f"active-{i}.json").write_text(
            json.dumps({"branch": f"active-{i}", "heartbeat_utc": now_iso, "pid": None}),
            encoding="utf-8",
        )
    (cdir / "stale.json").write_text(
        json.dumps({"branch": "stale", "heartbeat_utc": "2025-01-01T00:00:00Z", "pid": 99999999, "host": os.uname().nodename}),
        encoding="utf-8",
    )
    (cdir / "bad.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(TG, "available_cpus", lambda: 32)
    monkeypatch.delenv("SWARM_MAX_CORES", raising=False)

    b = TG.compute_core_budget(reserve_cores=4, min_cores=2, swarm_state_dir=swarm_dir)
    assert b["nproc"] == 32
    assert b["active_claims"] == 3
    assert b["usable_cores"] == 28
    assert b["budget_cores"] == 9  # 28 // 3
    assert b["processes"] == 9
    assert b["threads_per_proc"] == 1
    assert b["nice"] == 10
    assert b["env_override"] is None

    # SWARM_MAX_CORES override is honored (clamped to nproc)
    monkeypatch.setenv("SWARM_MAX_CORES", "6")
    b_ov = TG.compute_core_budget(reserve_cores=4, min_cores=2, swarm_state_dir=swarm_dir)
    assert b_ov["budget_cores"] == 6
    assert b_ov["env_override"] == 6

    # Invalid SWARM_MAX_CORES values are ignored safely
    monkeypatch.setenv("SWARM_MAX_CORES", "not-an-int")
    b_bad = TG.compute_core_budget(reserve_cores=4, min_cores=2, swarm_state_dir=swarm_dir)
    assert b_bad["budget_cores"] == 9
    assert b_bad["env_override"] is None

    # Explicit max_cores caps even SWARM_MAX_CORES
    monkeypatch.setenv("SWARM_MAX_CORES", "20")
    b_cap = TG.compute_core_budget(reserve_cores=4, min_cores=2, max_cores=5, swarm_state_dir=swarm_dir)
    assert b_cap["budget_cores"] == 5


# --------------------------------------------------------------------------------------------- Item 2: swarm_status & docs


def test_swarm_status_cpu_budget_and_show_cli(tmp_path):
    swarm_dir = tmp_path / "swarm"
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(swarm_dir)}
    env.pop("SWARM_MAX_CORES", None)

    subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "exp-a", "--track", "track1"],
        env=env, check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "claim", "--branch", "exp-b", "--track", "track2"],
        env=env, check=True, capture_output=True, text=True,
    )

    r_txt = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "cpu-budget"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert "CPU budget:" in r_txt.stdout
    assert "OMP_NUM_THREADS=1" in r_txt.stdout
    assert "nice=10" in r_txt.stdout

    r_json = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "--json", "cpu-budget"],
        env=env, check=True, capture_output=True, text=True,
    )
    payload = json.loads(r_json.stdout)
    assert payload["active_claims"] == 2
    assert payload["nice"] == 10
    assert payload["threads_per_proc"] == 1
    assert payload["budget_cores"] >= 1

    # SWARM_MAX_CORES override works via CLI
    r_ov = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "cpu-budget", "--json"],
        env={**env, "SWARM_MAX_CORES": "3"},
        check=True, capture_output=True, text=True,
    )
    assert json.loads(r_ov.stdout)["budget_cores"] == 3

    # `show` includes live CPU budget in both text and JSON
    r_show_txt = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert "CPU:" in r_show_txt.stdout and "nice -n 10" in r_show_txt.stdout
    r_show_json = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "show", "--json"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert json.loads(r_show_json.stdout)["cpu_budget"]["active_claims"] == 2

    # Invalid flag returns exit 2
    r_bad = subprocess.run(
        [sys.executable, str(SWARM_SCRIPT), "cpu-budget", "--reserve-cores", "-1"],
        env=env, capture_output=True, text=True,
    )
    assert r_bad.returncode == 2


def test_agents_md_and_coordinator_prompt_references_valid():
    from pipeline.tests.test_docs_references import problems

    assert problems(ROOT / "AGENTS.md") == []
    assert problems(ROOT / "pipeline" / "docs" / "swarm_coordinator_prompt.md") == []


# --------------------------------------------------------------------------------------------- Item 3: frozen_baselines + judge.py dirs


def test_paths_exposes_frozen_baselines():
    assert paths.FROZEN_BASELINES == paths.INPUTS / "frozen_baselines"
    assert "frozen baselines" in paths.INPUT_FILES
    assert any("frozen baselines" in ln for ln in paths.status())


@pytest.mark.slow
def test_frozen_baselines_cube_build_tamper_casmi_lock_and_judge_dirs(tmp_path):
    cube = _make_synthetic_cube(tmp_path / "cube")
    J.freeze_baseline(cube, "wave_d_s4", J.preset_arrangement("wave_d_s4"))
    fb_root = tmp_path / "frozen_baselines"

    # 1. Build from cube with read-only lock -> exact 0.0 max_rr_diff parity & manifest fields
    mf = FB.build_from_cube("wave_d_s4", fb_root, cube_dir=cube, read_only=True, log=lambda *a: None)
    assert mf["schema_version"] == FB.SCHEMA_VERSION
    assert mf["profile"] == "wave_d_s4"
    assert mf["source"] == "dev04_cube"
    assert mf["profile_sha256"] and len(mf["profile_sha256"]) == 64
    assert mf["git_commit"]
    assert mf["verification"]["exact_parity"] is True
    assert mf["verification"]["max_rr_diff"] == 0.0
    assert mf["verification"]["max_place_diff"] == 0.0

    # Verify read-only prevents accidental overwrite
    with pytest.raises(PermissionError, match="read-only"):
        FB.build_from_cube("wave_d_s4", fb_root, cube_dir=cube, log=lambda *a: None)

    # Verify resolve_baseline_dirs + verify_snapshot
    v_res = FB.verify_snapshot("wave_d_s4", root=fb_root)
    assert v_res["ok"] is True
    assert v_res["entries_verified"] == 12
    resolved = FB.resolve_baseline_dirs("wave_d_s4", DC.DEV_DATASETS, ("noref", "twins"), root=fb_root)
    assert len(resolved) == 8
    for (ds, mode), p in resolved.items():
        assert (p / "ranked.parquet").is_file()
        assert (p / "molecules.parquet").is_file()
        assert mf["entries"][ds][mode]["is_casmi"] is False

    # 2. Tamper detection: unlock one parquet, corrupt it, and confirm SHA-256 verification fails closed!
    fb_tamper_root = tmp_path / "frozen_tamper"
    FB.build_from_cube("wave_d_s4", fb_tamper_root, cube_dir=cube, read_only=False, log=lambda *a: None)
    victim = fb_tamper_root / "wave_d_s4" / "enveda_natural_products" / "noref" / "ranked.parquet"
    victim.write_bytes(b"corrupted-parquet-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FB.resolve_baseline_dirs("wave_d_s4", ["enveda_natural_products"], ["noref"], root=fb_tamper_root)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FB.verify_snapshot("wave_d_s4", root=fb_tamper_root)

    # 3. Strict CASMI lock on build-from-cube, register-live, resolve, and verify!
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.build_from_cube("wave_d_s4", tmp_path / "fb_casmi_bad", cube_dir=cube, datasets=["casmi2022_transfer"])

    # Create a tiny valid live dir to attempt CASMI registration
    live_casmi_src = tmp_path / "live_casmi_src"
    live_casmi_src.mkdir()
    pq.write_table(pa.table({"molecule_id": ["c1"]}), live_casmi_src / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["c1"], "key": ["KEY1"], "rank": [1]}), live_casmi_src / "ranked.parquet")

    casmi_root = tmp_path / "fb_casmi"
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.register_live("wave_d_s4", "casmi2022_transfer", "noref", live_casmi_src, casmi_root)
    bad_rec = tmp_path / "blocked.txt"
    bad_rec.write_text("Verdict: BLOCKED\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.register_live(
            "wave_d_s4", "casmi2022_transfer", "noref", live_casmi_src, casmi_root,
            casmi_locked=True, reviewer_pass_record=bad_rec,
        )

    pass_rec = tmp_path / "pass.txt"
    pass_rec.write_text("Verdict: PASS\n", encoding="utf-8")
    cmf = FB.register_live(
        "wave_d_s4", "casmi2022_transfer", "noref", live_casmi_src, casmi_root,
        casmi_locked=True, reviewer_pass_record=pass_rec, log=lambda *a: None,
    )
    assert cmf["entries"]["casmi2022_transfer"]["noref"]["is_casmi"] is True
    assert cmf["source"] == "live_stage_run"

    # Resolving or verifying the CASMI snapshot without lock MUST fail closed with PermissionError
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.resolve_baseline_dirs("wave_d_s4", ["casmi2022_transfer"], ["noref"], root=casmi_root)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.verify_snapshot("wave_d_s4", root=casmi_root)
    # With lock + PASS record, both resolve and verify succeed
    c_res = FB.resolve_baseline_dirs(
        "wave_d_s4", ["casmi2022_transfer"], ["noref"], root=casmi_root,
        casmi_locked=True, reviewer_pass_record=pass_rec,
    )
    assert ("casmi2022_transfer", "noref") in c_res
    assert FB.verify_snapshot("wave_d_s4", root=casmi_root, casmi_locked=True, reviewer_pass_record=pass_rec)["ok"] is True

    # 4. End-to-end `judge.py dirs --baseline-profile` against BOTH dev04_cube snapshot AND live-registered snapshot
    env = {**os.environ, "MASS_SPEC_SWARM_DIR": str(tmp_path / "swarm")}

    # 4a. Identity vs dev04_cube snapshot -> exact 0.0000 diff & live_vs_cube_baseline=True
    r_cube_id = subprocess.run(
        [
            sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "dirs", "--cube", str(cube), "--tier", "dev04",
            "--baseline-profile", "wave_d_s4", "--frozen-baselines-dir", str(fb_root),
            "--noref-dir", str(fb_root / "wave_d_s4"),
            "--twins-dir", str(fb_root / "wave_d_s4"),
            "--boot", "100", "--json", "--no-log",
        ],
        env=env, check=True, capture_output=True, text=True,
    )
    p_cid = json.loads(r_cube_id.stdout)
    assert p_cid["baseline_profile"] == "wave_d_s4"
    assert p_cid["baseline_source"] == "dev04_cube"
    assert p_cid["live_vs_cube_baseline"] is True
    assert p_cid["report"]["noref"]["np_0_4"]["diff"] == 0.0
    assert p_cid["report"]["twins"]["np_0_4"]["diff"] == 0.0

    # 4b. Register live baseline dirs (decoy at rank 1, answer at rank 2) and evaluate an improved variant (answer at rank 1)
    _, _, base, _ = DC.load_cube(cube, channels=[])
    live_root = tmp_path / "fb_live"
    var_noref = tmp_path / "var_noref"
    var_twins = tmp_path / "var_twins"
    for ds in DC.DEV_DATASETS:
        sub_b = base[base["dataset"] == ds]
        mids = sorted(sub_b["molecule_id"].astype(str).unique().tolist())
        for mode in ("noref", "twins"):
            src_b = tmp_path / f"live_base_{ds}_{mode}"
            src_b.mkdir(parents=True)
            pq.write_table(pa.table({"molecule_id": mids}), src_b / "molecules.parquet")
            rows_b = []
            rows_v = []
            for m in mids:
                ans_k = sub_b.loc[(sub_b["molecule_id"] == m) & sub_b["is_answer"], "key"].iloc[0]
                dec_k = sub_b.loc[(sub_b["molecule_id"] == m) & (~sub_b["is_answer"]), "key"].iloc[0]
                # Baseline puts answer at rank 2 on noref, rank 1 on twins; variant puts answer at rank 1 on both
                if mode == "noref":
                    rows_b.append({"molecule_id": m, "key": dec_k, "rank": 1, "source": "index"})
                    rows_b.append({"molecule_id": m, "key": ans_k, "rank": 2, "source": "index"})
                else:
                    rows_b.append({"molecule_id": m, "key": ans_k, "rank": 1, "source": "index"})
                rows_v.append({"molecule_id": m, "key": ans_k, "rank": 1, "source": "index"})
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_b), preserve_index=False), src_b / "ranked.parquet")
            FB.register_live("wave_d_s4", ds, mode, src_b, live_root, log=lambda *a: None)

            dst_v = (var_noref if mode == "noref" else var_twins) / ds
            dst_v.mkdir(parents=True)
            pq.write_table(pa.table({"molecule_id": mids}), dst_v / "molecules.parquet")
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_v), preserve_index=False), dst_v / "ranked.parquet")

    r_live = subprocess.run(
        [
            sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "dirs", "--cube", str(cube), "--tier", "dev04",
            "--baseline-profile", "wave_d_s4", "--frozen-baselines-dir", str(live_root),
            "--noref-dir", str(var_noref), "--twins-dir", str(var_twins),
            "--boot", "100", "--json", "--no-log",
        ],
        env=env, check=True, capture_output=True, text=True,
    )
    p_live = json.loads(r_live.stdout)
    assert p_live["live_vs_cube_baseline"] is False
    assert p_live["baseline_source"] == "live_stage_run"
    assert p_live["verdict"] == "KEEP"
    assert p_live["report"]["noref"]["np_0_4"]["diff"] == 0.5

    # Combining --baseline-profile and --base-noref-dir is rejected cleanly
    r_conflict = subprocess.run(
        [
            sys.executable, str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "dirs", "--cube", str(cube),
            "--baseline-profile", "wave_d_s4", "--frozen-baselines-dir", str(live_root),
            "--base-noref-dir", str(var_noref), "--noref-dir", str(var_noref), "--no-log",
        ],
        env=env, capture_output=True, text=True,
    )
    assert r_conflict.returncode != 0
    assert "cannot combine --baseline-profile" in r_conflict.stderr

    # Unlock read-only snapshot so pytest tmp_path cleanup succeeds cleanly
    for p in sorted(fb_root.rglob("*"), key=lambda x: len(x.parts)):
        p.chmod(p.stat().st_mode | 0o700 if p.is_dir() else p.stat().st_mode | 0o600)
    fb_root.chmod(fb_root.stat().st_mode | 0o700)


# --------------------------------------------------------------------------------------------- Item 4: colab_batch_score


def _make_dummy_batch_inputs(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    cand_df = pd.DataFrame([
        {"molecule_id": "m1", "key": "KEY1A", "smiles": "CCO"},
        {"molecule_id": "m1", "key": "KEY1B", "smiles": "CC(=O)O"},
        {"molecule_id": "m2", "key": "KEY2A", "smiles": "CCO"},
    ])
    cand_p = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), cand_p)

    spec_df = pd.DataFrame([
        {
            "molecule_id": "m1",
            "adduct": "[M+H]+",
            "precursor_mz": 47.049,
            "ms2_mzs": [29.039, 45.033],
            "ms2_normalized_intensities": [0.5, 1.0],
            "instrument_type": "timsTOF",
            "collision_energy_ev": 35.0,
        },
        {
            "molecule_id": "m2",
            "adduct": "[M+Na]+",
            "precursor_mz": 69.031,
            "ms2_mzs": [41.038, 51.023],
            "ms2_normalized_intensities": [0.4, 1.0],
            "instrument_type": "timsTOF",
            "collision_energy_ev": 35.0,
        },
    ])
    spec_p = tmp_path / "spectra.parquet"
    pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), spec_p)

    ck_dir = tmp_path / "ckpts"
    ck_dir.mkdir()
    ckpts = {}
    for name in (
        "ranker_v2_v2_A_best_ema.pt",
        "ranker_v2_v2_B_best_ema.pt",
        "sim67.pt",
        "final30B.pt",
        "s3_arm3_v2.pt",
        "s3_neg_v2.pt",
        "flare_v1_last.pt",
        "flare_v2_ema.pt",
        "iceberg_timstof_inten_best.pt",
    ):
        p = ck_dir / name
        p.write_bytes(f"dummy-ckpt-{name}".encode("utf-8"))
        ckpts[name] = p
    return cand_p, spec_p, ckpts


def test_colab_batch_score_plan_budget_cli_config_and_cu_guard(tmp_path, monkeypatch):
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)

    # Plan mode MUST NEVER invoke subprocess/colab!
    def _forbid_run(*args, **kwargs):
        raise AssertionError("plan mode must never invoke subprocess/colab")

    monkeypatch.setattr(subprocess, "run", _forbid_run)

    plan = CBS.build_plan(
        cand_p,
        tmp_path / "out_plan",
        spectra_path=spec_p,
        scorers_sel=("ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"),
        gpu="L4",
        fallback_gpu="T4,A100",
        timeout_seconds=2700,
        max_cu_budget=10.0,
        ranker_ckpts=[ckpts["ranker_v2_v2_A_best_ema.pt"], ckpts["ranker_v2_v2_B_best_ema.pt"], ckpts["sim67.pt"], ckpts["final30B.pt"]],
        glacier_pos_ckpt=ckpts["s3_arm3_v2.pt"],
        glacier_neg_ckpt=ckpts["s3_neg_v2.pt"],
        flare_v1_ckpt=ckpts["flare_v1_last.pt"],
        flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        iceberg_ckpt=ckpts["iceberg_timstof_inten_best.pt"],
    )
    assert plan["zero_cu_dry_run"] is True
    assert plan["n_rows"] == 3
    assert plan["n_molecules"] == 2
    assert plan["n_unique_smiles"] == 2
    assert plan["cu_budget"]["within_budget"] is True
    assert "timeout -k 30 2700" in plan["remote_cmd"]

    # Budget check MUST fail when ANY fallback GPU (e.g., A100 = 9.0 CU at 2700s) exceeds max_cu_budget=5.0!
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        CBS.build_plan(
            cand_p,
            tmp_path / "out_over",
            spectra_path=spec_p,
            scorers_sel=("flare_v2",),
            gpu="L4",
            fallback_gpu="T4,A100",
            timeout_seconds=2700,
            max_cu_budget=5.0,
            flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        )

    # Hard remote timeout > 3300s MUST be rejected
    with pytest.raises(ValueError, match="3300"):
        CBS.validate_timeout_seconds(3600)

    # `--config <path>` MUST appear BEFORE every single colab subcommand!
    cfg = tmp_path / "sessions_test.json"
    cmds = [
        ("usage", CBS.build_usage_cmd(cfg)),
        ("sessions", CBS.build_sessions_cmd(cfg)),
        ("new", CBS.build_new_cmd("s1", "L4", cfg)),
        ("upload", CBS.build_upload_cmd("s1", tmp_path / "a", "/content/a", cfg)),
        ("exec", CBS.build_exec_file_cmd("s1", tmp_path / "s.py", cfg, remote_timeout=90)),
        ("download", CBS.build_download_cmd("s1", "/content/a", tmp_path / "a", cfg)),
        ("stop", CBS.build_stop_cmd("s1", cfg)),
    ]
    for subcmd, cmd in cmds:
        assert cmd[1] == "--config" and cmd[2] == str(cfg) and cmd[3] == subcmd, f"bad --config placement: {cmd}"

    # > 150 CU swarm balance guard (lowered from 800 CU on 7 Dec 2026)
    parsed_ok = CBS.parse_colab_usage("Current balance: 1,520.45\nUsage rate: 2.33\nActive assignments: 0\n")
    assert parsed_ok["balance_cu"] == 1520.45 and parsed_ok["active_assignments"] == 0
    CBS.enforce_min_cu_balance(parsed_ok)

    for low_txt in ("Current balance: 150.00\n", "Current balance: 99.25\n", "error reading balance\n"):
        u_low = CBS.parse_colab_usage(low_txt)
        with pytest.raises(RuntimeError, match="Refusing Colab GPU allocation"):
            CBS.enforce_min_cu_balance(u_low, allow_low_cu=False)
        CBS.enforce_min_cu_balance(u_low, allow_low_cu=True)


def test_colab_batch_score_chunk_split_reassembly_and_tamper_fail_closed(tmp_path):
    src = tmp_path / "payload.bin"
    raw = os.urandom(250_000)
    src.write_bytes(raw)

    cdir = tmp_path / "chunks"
    parts, expected_sha = CBS.split_file_chunks(src, cdir, chunk_bytes=64_000)
    assert len(parts) == 4
    dst = tmp_path / "rebuilt.bin"
    got_sha = CBS.reassemble_chunks(parts, dst, expected_sha)
    assert got_sha == expected_sha
    assert dst.read_bytes() == raw
    assert all(not p.exists() for p in parts)

    # Tampered chunk MUST raise SHA-256 mismatch and leave NO corrupt dst file behind!
    parts2, sha2 = CBS.split_file_chunks(src, tmp_path / "chunks2", chunk_bytes=64_000)
    b0 = bytearray(parts2[1].read_bytes())
    b0[0] ^= 0xFF
    parts2[1].write_bytes(bytes(b0))
    bad_dst = tmp_path / "bad_rebuilt.bin"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        CBS.reassemble_chunks(parts2, bad_dst, sha2)
    assert not bad_dst.exists()


def test_colab_batch_score_bundle_extract_import_outside_repo(tmp_path):
    bundle = tmp_path / "code_bundle.tar.gz"
    CBS.build_code_bundle(bundle)
    assert bundle.is_file()

    with tarfile.open(bundle, "r:gz") as tf:
        names = tf.getnames()
    assert "pipeline/isomer_rank/colab_batch_score.py" in names
    assert "pipeline/threading_guard.py" in names
    assert not any(n.startswith(("pipeline/results/", "pipeline/tests/", "pipeline/docs/", "build/", "data/", "legacy-pipeline/")) for n in names)

    ext_dir = tmp_path / "extracted_outside_repo"
    ext_dir.mkdir()
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(ext_dir, filter="data")

    # Run python -I from tmp_path (outside repo) with PYTHONPATH=ext_dir: import module AND run --help!
    clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "PYTHONPATH": str(ext_dir)}
    r_imp = subprocess.run(
        [
            sys.executable, "-I", "-c",
            f"import sys; sys.path.insert(0, {str(ext_dir)!r}); "
            "import pipeline.isomer_rank.colab_batch_score as m; "
            "assert m.SCHEMA_VERSION == 'colab_batch_score/v1'; print('IMPORT_OK')",
        ],
        cwd=str(tmp_path), env=clean_env, check=True, capture_output=True, text=True,
    )
    assert "IMPORT_OK" in r_imp.stdout

    r_help = subprocess.run(
        [sys.executable, "-I", str(ext_dir / "pipeline" / "isomer_rank" / "colab_batch_score.py"), "--help"],
        cwd=str(tmp_path), env=clean_env, check=True, capture_output=True, text=True,
    )
    assert "--mode" in r_help.stdout and "--scorers" in r_help.stdout


def test_colab_batch_score_casmi_lock_tf32_and_t4_clamping(tmp_path):
    cand_p, _, ckpts = _make_dummy_batch_inputs(tmp_path)
    casmi_spec = tmp_path / "casmi2022_transfer_spectra.parquet"
    casmi_spec.write_bytes(b"placeholder")

    # Refuse CASMI dataset AND CASMI spectra path without lock + PASS record
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(dataset="casmi2022_transfer", casmi_locked=False, reviewer_pass_record=None)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(spectra_path=casmi_spec, casmi_locked=False, reviewer_pass_record=None)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.build_plan(
            cand_p, tmp_path / "out_c", dataset="casmi2017", scorers_sel=("flare_v2",),
            flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        )

    pass_rec = tmp_path / "pass.txt"
    pass_rec.write_text("Verdict: PASS\n", encoding="utf-8")
    CBS.enforce_casmi_lock(dataset="casmi2022_transfer", casmi_locked=True, reviewer_pass_record=pass_rec)
    CBS.enforce_casmi_lock(spectra_path=casmi_spec, casmi_locked=True, reviewer_pass_record=pass_rec)

    # TF32 explicitly disabled
    import torch

    tf32 = CBS.disable_tf32()
    assert tf32["cuda_matmul_allow_tf32"] is False
    assert tf32["cudnn_allow_tf32"] is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False

    # T4 clamping (<18 GB VRAM or <24 GB RAM) vs L4 (24 GB VRAM, 53 GB RAM)
    t4_lim = CBS.detect_and_clamp_runtime_limits(
        glacier_batch_size=64, flare_mol_batch_size=256, iceberg_batch_size=32,
        processes=8, gpu_vram_gb=15.0, host_ram_gb=12.7,
    )
    assert t4_lim["clamped_for_t4"] is True
    assert t4_lim["glacier_batch_size"] <= CBS.T4_MAX_GLACIER_BATCH
    assert t4_lim["flare_mol_batch_size"] <= CBS.T4_MAX_FLARE_BATCH
    assert t4_lim["iceberg_batch_size"] <= CBS.T4_MAX_ICEBERG_BATCH
    assert t4_lim["processes"] <= CBS.T4_MAX_WORKERS
    assert t4_lim["bf16_enabled"] is False
    assert t4_lim["allow_tf32"] is False

    l4_lim = CBS.detect_and_clamp_runtime_limits(
        glacier_batch_size=64, flare_mol_batch_size=256, iceberg_batch_size=32,
        processes=8, gpu_vram_gb=24.0, host_ram_gb=53.0,
    )
    assert l4_lim["clamped_for_t4"] is False
    assert l4_lim["glacier_batch_size"] == 64
    assert l4_lim["flare_mol_batch_size"] == 256
    assert l4_lim["bf16_enabled"] is False
    assert l4_lim["allow_tf32"] is False


def test_colab_batch_score_local_mode_schema_and_record(tmp_path, monkeypatch):
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)

    # Lightweight deterministic scorer mocks so unit test verifies full --mode local orchestration,
    # output parquet schema, SHA-256 record, parity metadata, and counts in <1s without GPU/big checkpoints!
    from pipeline.flare import scorer as flare_scorer
    from pipeline.iceberg import scorer as iceberg_scorer
    from pipeline.isomer_rank import contrastive

    class _FakeRanker:
        def __init__(self, path, threads=1, log=print, device="cpu"):
            self.path = Path(path)

    monkeypatch.setattr(contrastive, "Ranker", _FakeRanker)
    monkeypatch.setattr(
        contrastive,
        "cosines_of_several",
        lambda rankers, mol_arr, *args, **kwargs: [
            {"cosine": np.linspace(0.4, 0.8, len(mol_arr)) + 0.01 * i, "counts": {"no_fingerprint": 0}}
            for i, _ in enumerate(rankers)
        ],
    )
    monkeypatch.setattr(
        CBS,
        "_score_glacier_v2_in_memory",
        lambda *args, **kwargs: (
            np.array([0.72, 0.41, np.nan], dtype=np.float64),  # m2 is [M+Na]+ only -> NaN!
            {"rows_scored": 2, "molecules_covered": 1, "n_failed": 0, "n_unsimulable": 0, "seconds": 0.01},
        ),
    )
    monkeypatch.setattr(
        flare_scorer,
        "score_shortlist_multi",
        lambda ckpt_list, mol_arr, short_all, *args, **kwargs: [
            {
                "flare_score": np.full(len(short_all), 0.65 + 0.05 * i, dtype=np.float64),
                "info": {"counts": {"rows_scored": len(short_all), "rows_unsimulable": 0}, "seconds": 0.01},
            }
            for i, _ in enumerate(ckpt_list)
        ],
    )
    monkeypatch.setattr(
        iceberg_scorer,
        "score_shortlist",
        lambda ckpt, spec, mols, mol_arr, short_all, smis, **kwargs: (
            # Verify backfill received glacier_scores with NaN only on m2!
            (np.where(np.isfinite(kwargs["glacier_scores"]), np.nan, 0.61),
             {"rows_scored": 1, "molecules_scored": 1, "sim_counts": {"raised": 0, "empty": 0}})
        ),
    )

    out_dir = tmp_path / "local_out"
    rec = CBS.score_candidates_local(
        cand_p,
        out_dir,
        spectra_path=spec_p,
        profile="wave_d_s4",
        scorers_sel=("ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"),
        device="cpu",
        threads=2,
        processes=1,
        use_local_stores=False,
        ranker_ckpts=[ckpts["ranker_v2_v2_A_best_ema.pt"], ckpts["ranker_v2_v2_B_best_ema.pt"], ckpts["sim67.pt"], ckpts["final30B.pt"]],
        glacier_pos_ckpt=ckpts["s3_arm3_v2.pt"],
        glacier_neg_ckpt=ckpts["s3_neg_v2.pt"],
        flare_v1_ckpt=ckpts["flare_v1_last.pt"],
        flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        iceberg_ckpt=ckpts["iceberg_timstof_inten_best.pt"],
    )

    scores_p = out_dir / "scores.parquet"
    rec_p = out_dir / "scores.record.json"
    assert scores_p.is_file() and rec_p.is_file()
    df = pd.read_parquet(scores_p)
    assert len(df) == 3
    for col in (
        "molecule_id", "key", "smiles",
        "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
        "cos_ens4_mean", "cos_ens4_zscore_mean",
        "glacier_v2_hybrid", "flare_v1_score", "flare_v2_score", "iceberg_hybrid",
    ):
        assert col in df.columns, f"missing column {col}"
    # Verify exact backfill behavior: m1 scored by GLACIER (iceberg NaN), m2 scored by ICEBERG (glacier NaN)!
    assert np.isfinite(df.loc[0, "glacier_v2_hybrid"]) and np.isnan(df.loc[0, "iceberg_hybrid"])
    assert np.isnan(df.loc[2, "glacier_v2_hybrid"]) and df.loc[2, "iceberg_hybrid"] == pytest.approx(0.61)

    loaded_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert loaded_rec["schema_version"] == CBS.SCHEMA_VERSION
    assert loaded_rec["parity_config"]["tf32_disabled"] is True
    assert loaded_rec["parity_config"]["bf16_enabled"] is False
    assert loaded_rec["parity_config"]["strip_stereo"] is False
    assert loaded_rec["output"]["scores_sha256"] == CBS.sha256_file(scores_p)
    assert loaded_rec["counts"]["n_failed"] == 0
    assert loaded_rec["counts"]["n_unsimulable"] == 0
    assert rec["output"]["n_rows"] == 3


def test_colab_batch_score_colab_lifecycle_stops_in_finally_and_logs_ledger(tmp_path, monkeypatch):
    """Mocked `--mode colab` test verifying >1000 CU guard, `--config` placement, unconditional `colab stop` in finally, and `cu_ledger.jsonl`."""
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)
    out_dir = tmp_path / "colab_fail_out"
    seen_cmds: list[list[str]] = []
    usage_calls = {"n": 0}

    def _fake_run_cmd(cmd: list[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        # Verify `--config <path>` is ALWAYS placed before every subcommand
        assert cmd[1] == "--config", f"missing leading --config: {cmd}"
        sub = cmd[3]
        if sub == "usage":
            usage_calls["n"] += 1
            bal = "1450.50" if usage_calls["n"] == 1 else "1450.10"
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Current balance: {bal}\nUsage rate: 2.33\nActive assignments: 0\n", stderr="")
        if sub == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="No active sessions\n", stderr="")
        if sub == "new":
            return subprocess.CompletedProcess(cmd, 0, stdout="Session created\n", stderr="")
        if sub == "stop":
            return subprocess.CompletedProcess(cmd, 0, stdout="Session stopped\n", stderr="")
        # Force failure on first exec so we verify finally: cleanup + cu_ledger recording!
        if check:
            raise RuntimeError("simulated remote exec failure")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="simulated remote exec failure")

    monkeypatch.setattr(CBS, "_run_cmd", _fake_run_cmd)
    monkeypatch.setattr(CBS.time, "sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="colab exec failed"):
        CBS.run_colab_mode(
            cand_p,
            out_dir,
            spectra_path=spec_p,
            scorers_sel=("flare_v2",),
            session="test-stop-1",
            gpu="L4",
            fallback_gpu="T4",
            timeout_seconds=1800,
            max_cu_budget=10.0,
            flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        )

    subcmds = [c[3] for c in seen_cmds]
    assert subcmds[0] == "usage"
    assert subcmds[1] == "sessions"
    assert "new" in subcmds
    assert "stop" in subcmds  # Unconditional stop inside finally:!
    assert subcmds[-2:] == ["usage", "sessions"]  # Post-stop audit!

    ledger_p = out_dir / "colab" / "cu_ledger.jsonl"
    assert ledger_p.is_file()
    entries = [json.loads(ln) for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 1
    assert entries[0]["session"] == "test-stop-1"
    assert entries[0]["allocated_gpu"] == "L4"
    assert entries[0]["status"] == "error"
    assert entries[0]["balance_before_cu"] == 1450.5
    assert entries[0]["balance_after_cu"] == 1450.1
    assert entries[0]["spent_cu"] == pytest.approx(0.4)


def test_zero_forbidden_imports_in_new_production_modules():
    """Ensure ZERO imports from `pipeline.results.*` or `legacy-pipeline` in production `pipeline/` modules."""
    for rel in (
        "pipeline/threading_guard.py",
        "pipeline/evaluation/frozen_baselines.py",
        "pipeline/isomer_rank/colab_batch_score.py",
        "pipeline/evaluation/judge.py",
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


# --------------------------------------------------------------------------------------------- Pre-merge audit regression tests


def test_frozen_baselines_src_dir_lock_record_json_and_rel_path_tamper(tmp_path):
    """Regression tests for HIGH #1 (register_live CASMI alias bypass) and HIGH #3 (rel_path/rel_dir tamper)."""
    fb_root = tmp_path / "fb_reg"

    # 1. CASMI src_dir path under benign dataset alias MUST fail closed without lock + PASS record!
    casmi_src = tmp_path / "casmi2022_transfer" / "noref"
    casmi_src.mkdir(parents=True)
    pq.write_table(pa.table({"molecule_id": ["c1"]}), casmi_src / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["c1"], "key": ["K1"], "rank": [1]}), casmi_src / "ranked.parquet")
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.register_live("wave_d_s4", "my_alias", "noref", casmi_src, fb_root)
    assert not (fb_root / "wave_d_s4").exists()

    # 2. Benign src_dir whose `record.json` input provenance mentions CASMI MUST also fail closed!
    benign_casmi_rec = tmp_path / "run_dir_a" / "noref"
    benign_casmi_rec.mkdir(parents=True)
    pq.write_table(pa.table({"molecule_id": ["c1"]}), benign_casmi_rec / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["c1"], "key": ["K1"], "rank": [1]}), benign_casmi_rec / "ranked.parquet")
    (benign_casmi_rec / "record.json").write_text(
        json.dumps({"input": {"spectra": "build/evaluation_runs/casmi2017/up_to_3_spectra/spectra.parquet"}}),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.register_live("wave_d_s4", "my_alias_rec", "noref", benign_casmi_rec, fb_root)

    # 3. Benign dev src_dir whose `config.simulated.provenance` mentions historical CASMI MUST NOT false-positive!
    dev_src = tmp_path / "enveda_run" / "noref"
    dev_src.mkdir(parents=True)
    pq.write_table(pa.table({"molecule_id": ["e1"]}), dev_src / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["e1"], "key": ["K1"], "rank": [1]}), dev_src / "ranked.parquet")
    (dev_src / "record.json").write_text(
        json.dumps({
            "input": {"spectra": "build/evaluation_runs/enveda_natural_products/up_to_3_spectra/spectra.parquet"},
            "config": {"simulated": {"provenance": {"external_check": "CASMI 2022 transfer historical note"}}},
        }),
        encoding="utf-8",
    )
    mf_dev = FB.register_live("wave_d_s4", "enveda_alias", "noref", dev_src, fb_root, log=lambda *a: None)
    assert mf_dev["entries"]["enveda_alias"]["noref"]["is_casmi"] is False

    # 4. Registering CASMI src_dir under alias WITH lock + PASS stamps `is_casmi=True` + reviewer record;
    #    subsequent unlocked resolve & verify MUST fail closed!
    pass_rec = tmp_path / "pass.txt"
    pass_rec.write_text("Verdict: PASS\n", encoding="utf-8")
    mf_locked = FB.register_live(
        "wave_d_s4", "my_alias_locked", "noref", casmi_src, fb_root,
        casmi_locked=True, reviewer_pass_record=pass_rec, log=lambda *a: None,
    )
    ent = mf_locked["entries"]["my_alias_locked"]["noref"]
    assert ent["is_casmi"] is True
    assert ent["reviewer_pass_record"] == str(pass_rec.resolve())
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.resolve_baseline_dirs("wave_d_s4", ["my_alias_locked"], ["noref"], root=fb_root)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.verify_snapshot("wave_d_s4", root=fb_root)

    # 5. HIGH #3: Manifest `rel_path` indirection tamper MUST fail closed!
    decoy_src = tmp_path / "decoy_run" / "noref"
    decoy_src.mkdir(parents=True)
    pq.write_table(pa.table({"molecule_id": ["d1"]}), decoy_src / "molecules.parquet")
    pq.write_table(pa.table({"molecule_id": ["d1"], "key": ["DK1"], "rank": [1]}), decoy_src / "ranked.parquet")
    fb_ind = tmp_path / "fb_indirection"
    FB.register_live("wave_d_s4", "my_alias", "noref", dev_src, fb_ind, log=lambda *a: None)
    FB.register_live("wave_d_s4", "decoy", "noref", decoy_src, fb_ind, log=lambda *a: None)

    mf_p = fb_ind / "wave_d_s4" / "manifest.json"
    mf_data = json.loads(mf_p.read_text(encoding="utf-8"))
    # Overwrite canonical file with tampered bytes while pointing manifest rel_path at valid decoy file
    (fb_ind / "wave_d_s4" / "my_alias" / "noref" / "ranked.parquet").write_bytes(b"TAMPERED")
    mf_data["entries"]["my_alias"]["noref"]["files"]["ranked.parquet"] = dict(
        mf_data["entries"]["decoy"]["noref"]["files"]["ranked.parquet"]
    )
    mf_p.write_text(json.dumps(mf_data, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match canonical file"):
        FB.resolve_baseline_dirs("wave_d_s4", ["my_alias"], ["noref"], root=fb_ind)
    with pytest.raises(ValueError, match="does not match canonical file"):
        FB.verify_snapshot("wave_d_s4", root=fb_ind)

    # Also verify `rel_dir` indirection tamper fails closed!
    mf_data["entries"]["my_alias"]["noref"] = dict(mf_data["entries"]["decoy"]["noref"])
    mf_p.write_text(json.dumps(mf_data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match canonical directory"):
        FB.resolve_baseline_dirs("wave_d_s4", ["my_alias"], ["noref"], root=fb_ind)


def test_colab_batch_score_candidates_lock_and_ckpt_basename_collision(tmp_path, monkeypatch):
    """Regression tests for HIGH #2 (CASMI --candidates lock) and HIGH #4 (checkpoint basename collision)."""
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)

    # HIGH #2: CASMI candidates path (raw OR symlink-resolved) MUST fail closed across plan, local, and colab!
    casmi_cand = tmp_path / "casmi2022_transfer_cands.parquet"
    casmi_cand.write_bytes(cand_p.read_bytes())
    cand_link = tmp_path / "benign_cands_link.parquet"
    cand_link.symlink_to(casmi_cand)

    for bad_c in (casmi_cand, cand_link):
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            CBS.enforce_casmi_lock(candidates_path=bad_c, casmi_locked=False, reviewer_pass_record=None)
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            CBS.build_plan(bad_c, tmp_path / "out_c1", spectra_path=spec_p, scorers_sel=("flare_v2",), flare_v2_ckpt=ckpts["flare_v2_ema.pt"])
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            CBS.score_candidates_local(bad_c, tmp_path / "out_c2", spectra_path=spec_p, scorers_sel=("flare_v2",), flare_v2_ckpt=ckpts["flare_v2_ema.pt"])
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            CBS.run_colab_mode(bad_c, tmp_path / "out_c3", spectra_path=spec_p, scorers_sel=("flare_v2",), flare_v2_ckpt=ckpts["flare_v2_ema.pt"])

    pass_rec = tmp_path / "pass.txt"
    pass_rec.write_text("Verdict: PASS\n", encoding="utf-8")
    plan_ok = CBS.build_plan(
        casmi_cand, tmp_path / "out_c_ok", spectra_path=spec_p, scorers_sel=("flare_v2",),
        flare_v2_ckpt=ckpts["flare_v2_ema.pt"], casmi_locked=True, reviewer_pass_record=pass_rec,
    )
    assert plan_ok["zero_cu_dry_run"] is True

    # HIGH #4: Distinct checkpoints with identical basename `best.pt` MUST stage to distinct role subdirs!
    dup_dirs = {}
    for role in ("rkA", "rkB", "flA", "flB"):
        d = tmp_path / role
        d.mkdir()
        p = d / "best.pt"
        p.write_bytes(f"payload-{role}".encode("utf-8"))
        dup_dirs[role] = p

    plan_dup = CBS.build_plan(
        cand_p,
        tmp_path / "out_dup",
        spectra_path=spec_p,
        scorers_sel=("ens4", "flare_v1", "flare_v2"),
        ranker_ckpts=[dup_dirs["rkA"], dup_dirs["rkB"]],
        flare_v1_ckpt=dup_dirs["flA"],
        flare_v2_ckpt=dup_dirs["flB"],
    )
    cmd = plan_dup["remote_cmd"]
    assert f"{CBS.REMOTE_ROOT}/checkpoints/ens4_0/best.pt" in cmd
    assert f"{CBS.REMOTE_ROOT}/checkpoints/ens4_1/best.pt" in cmd
    assert f"{CBS.REMOTE_ROOT}/checkpoints/flare_v1/best.pt" in cmd
    assert f"{CBS.REMOTE_ROOT}/checkpoints/flare_v2/best.pt" in cmd
    ckpt_uploads = {u["label"]: u["remote_path"] for u in plan_dup["upload_files"] if u["label"].startswith("ckpt:")}
    assert len(set(ckpt_uploads.values())) == 4

    # Verify mocked run_colab_mode uploads BOTH flA/best.pt and flB/best.pt to distinct remote paths!
    uploaded_pairs: list[tuple[str, str]] = []

    def _fake_upload(session, local_path, remote_path, config, **kwargs):
        uploaded_pairs.append((str(Path(local_path).resolve()), str(remote_path)))

    def _fake_run_cmd(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
        if sub in ("sessions", "new", "stop"):
            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

    exec_calls = {"n": 0}

    def _fake_exec_py(session, code, config, **kwargs):
        exec_calls["n"] += 1
        if exec_calls["n"] == 1:
            # Verify remote setup creates both checkpoint role subdirs
            assert f"{CBS.REMOTE_ROOT}/checkpoints/flare_v1" in code
            assert f"{CBS.REMOTE_ROOT}/checkpoints/flare_v2" in code
            return subprocess.CompletedProcess([], 0, stdout="REMOTE_ENV_OK\n", stderr="")
        if exec_calls["n"] == 2:
            return subprocess.CompletedProcess([], 0, stdout="EXTRACT_OK\n", stderr="")
        raise RuntimeError("stop-after-uploads")

    monkeypatch.setattr(CBS, "upload_file_chunked", _fake_upload)
    monkeypatch.setattr(CBS, "_run_cmd", _fake_run_cmd)
    monkeypatch.setattr(CBS, "_exec_python", _fake_exec_py)

    with pytest.raises(RuntimeError, match="stop-after-uploads"):
        CBS.run_colab_mode(
            cand_p, tmp_path / "out_dup_colab", spectra_path=spec_p,
            scorers_sel=("flare_v1", "flare_v2"),
            flare_v1_ckpt=dup_dirs["flA"], flare_v2_ckpt=dup_dirs["flB"],
        )
    assert (str(dup_dirs["flA"].resolve()), f"{CBS.REMOTE_ROOT}/checkpoints/flare_v1/best.pt") in uploaded_pairs
    assert (str(dup_dirs["flB"].resolve()), f"{CBS.REMOTE_ROOT}/checkpoints/flare_v2/best.pt") in uploaded_pairs


def test_colab_batch_score_profile_options_forwarded_and_fail_fast(tmp_path, monkeypatch):
    """Regression test for MEDIUM #5: preserve profile options with --ranker-ckpts, forward overrides, fail-fast on calibrated_mean."""
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)

    # 1. wave_d profile defaults ranker_combine to "mean" (NOT "zscore_mean") and preserves weight-set adduct_weights
    a_wd = CBS.resolve_stack_assets(
        "wave_d", ("ens4",),
        ranker_ckpts=[ckpts["sim67.pt"], ckpts["final30B.pt"]],
    )
    assert a_wd["ens4"]["ranker_combine"] == "mean"
    assert a_wd["ens4"]["adduct_weights"] == "formate_equal"
    assert a_wd["ens4"]["pooling"] == "weighted-mean"

    # 2. v31_r6_fl31B_v2_t2q profile forwards instrument overrides & FLARE v1/v2 adduct weights even with explicit ckpts!
    a_v31 = CBS.resolve_stack_assets(
        "v31_r6_fl31B_v2_t2q", ("ens4", "flare_v1", "flare_v2"),
        ranker_ckpts=[ckpts["sim67.pt"], ckpts["final30B.pt"]],
        flare_v1_ckpt=ckpts["flare_v1_last.pt"],
        flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
    )
    assert a_v31["ens4"]["ranker_combine"] == "zscore_mean"
    assert a_v31["ens4"]["instrument_override"] == "timsTOF->QTOF"
    assert a_v31["flare"]["instrument_override"] == "timsTOF->QTOF"
    assert a_v31["flare"]["v1_adduct_weights"] == "formate_equal"
    assert a_v31["flare"]["v2_adduct_weights"] == "formate_equal"

    # 3. Unsupported v3_template options fail fast upfront in resolve_stack_assets BEFORE GPU allocation!
    with pytest.raises(ValueError, match="calibrated_mean"):
        CBS.resolve_stack_assets("v3_template", ("ens4",), ranker_ckpts=[ckpts["sim67.pt"], ckpts["final30B.pt"]])
    with pytest.raises(ValueError, match="glacier_pos_mode"):
        CBS.resolve_stack_assets(
            "v3_template", ("glacier_v2",),
            glacier_pos_ckpt=ckpts["s3_arm3_v2.pt"], glacier_neg_ckpt=ckpts["s3_neg_v2.pt"],
        )

    # 4. Verify score_candidates_local forwards instrument_override, pooling, adduct_weights, and flare_strip_stereo!
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank import contrastive

    seen_rk_kw: dict = {}
    seen_fl_kw: dict = {}

    class _FakeRanker:
        def __init__(self, path, threads=1, log=print, device="cpu"):
            self.path = Path(path)

    def _fake_cos_several(rankers, mol_arr, *args, **kwargs):
        seen_rk_kw.update(kwargs)
        return [{"cosine": np.linspace(0.3, 0.7, len(mol_arr)) + 0.02 * i, "counts": {"no_fingerprint": 0}} for i, _ in enumerate(rankers)]

    def _fake_fl_multi(ckpt_list, mol_arr, short_all, *args, **kwargs):
        seen_fl_kw.update(kwargs)
        return [
            {"flare_score": np.full(len(short_all), 0.5, dtype=np.float64), "info": {"counts": {"rows_scored": len(short_all), "rows_unsimulable": 0}, "seconds": 0.01}}
            for _ in ckpt_list
        ]

    monkeypatch.setattr(contrastive, "Ranker", _FakeRanker)
    monkeypatch.setattr(contrastive, "cosines_of_several", _fake_cos_several)
    monkeypatch.setattr(flare_scorer, "score_shortlist_multi", _fake_fl_multi)

    rec = CBS.score_candidates_local(
        cand_p, tmp_path / "out_v31_local", spectra_path=spec_p,
        profile="v31_r6_fl31B_v2_t2q", scorers_sel=("ens4", "flare_v1", "flare_v2"),
        device="cpu", threads=1, processes=1, use_local_stores=False,
        ranker_ckpts=[ckpts["sim67.pt"], ckpts["final30B.pt"]],
        flare_v1_ckpt=ckpts["flare_v1_last.pt"],
        flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
    )
    assert seen_rk_kw["instrument_override"] == "timsTOF->QTOF"
    assert seen_rk_kw["weights"] == "formate_equal"
    assert seen_rk_kw["pooling"] == "weighted-mean"
    assert seen_fl_kw["instrument_override"] == "timsTOF->QTOF"
    assert seen_fl_kw["adduct_weights_tables"] == ["formate_equal", "formate_equal"]
    assert seen_fl_kw["pooling"] == "weighted-mean"
    assert seen_fl_kw["strip_stereo"] is False
    assert rec["parity_config"]["ens4_instrument_override"] == "timsTOF->QTOF"
    assert rec["parity_config"]["flare_instrument_override"] == "timsTOF->QTOF"


@pytest.mark.slow
def test_colab_batch_score_alloc_timeout_stop_active_cap_and_gpu_heartbeat(tmp_path, monkeypatch):
    """Regression tests for MEDIUM #6 (alloc timeout stop, atomic score.rc, GPU heartbeat vs stall) and LOWs."""
    cand_p, spec_p, ckpts = _make_dummy_batch_inputs(tmp_path)

    # 1. LOW: Swarm 2-GPU active session cap fails closed before `colab new`!
    CBS.enforce_max_active_sessions({"active_assignments": 1}, max_active_sessions=2)
    with pytest.raises(RuntimeError, match="max-active-sessions"):
        CBS.enforce_max_active_sessions({"active_assignments": 2}, max_active_sessions=2)
    with pytest.raises(RuntimeError, match="unable to read active assignments"):
        CBS.enforce_max_active_sessions({"active_assignments": None}, max_active_sessions=2)

    # 2. MEDIUM #6a: TimeoutExpired during `colab new` MUST still execute `colab stop` in finally:!
    seen_timeout_subs: list[str] = []

    def _run_cmd_alloc_timeout(cmd, *, timeout=300, check=True):
        sub = cmd[3]
        seen_timeout_subs.append(sub)
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
        if sub == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="No active sessions\n", stderr="")
        if sub == "new":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if sub == "stop":
            return subprocess.CompletedProcess(cmd, 0, stdout="Stopped\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(CBS, "_run_cmd", _run_cmd_alloc_timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        CBS.run_colab_mode(
            cand_p, tmp_path / "out_alloc_to", spectra_path=spec_p,
            scorers_sel=("flare_v2",), session="alloc-to-1",
            flare_v2_ckpt=ckpts["flare_v2_ema.pt"],
        )
    assert "new" in seen_timeout_subs and "stop" in seen_timeout_subs
    assert seen_timeout_subs[-2:] == ["usage", "sessions"]

    # 3. MEDIUM #6b/c: Structured poll parser, GPU util parser, and active GPU heartbeat vs dead stall!
    parsed = CBS._parse_poll_output("colab notice\nPOLL_STATUS:RUNNING\nPOLL_LINES:4\nPOLL_ALIVE:1\nPOLL_TAIL:hello\n")
    assert parsed == {"status": "RUNNING", "n_lines": 4, "pid_alive": True, "tail": ["hello"]}
    assert CBS._parse_gpu_util_pct("96 %, 4512 MiB, 23034 MiB\n") == 96.0
    assert CBS._parse_gpu_util_pct("0 %, 100 MiB, 23034 MiB\n") == 0.0
    assert CBS._parse_gpu_util_pct("nvidia-smi failed") is None

    # CLI exposes --stall-timeout-seconds and --max-active-sessions
    p_args = CBS.build_parser().parse_args([
        "--mode", "plan", "--candidates", str(cand_p), "--spectra", str(spec_p),
        "--out", str(tmp_path / "p_cli"), "--stall-timeout-seconds", "900", "--max-active-sessions", "2",
    ])
    assert p_args.stall_timeout_seconds == 900 and p_args.max_active_sessions == 2

    # Active GPU utilization (>0%) + live PID keeps silent 32k chunk alive past stall_timeout_seconds=60!
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(CBS.time, "monotonic", lambda: fake_now["t"])
    monkeypatch.setattr(CBS.time, "sleep", lambda s: fake_now.__setitem__("t", fake_now["t"] + float(s)))

    def _run_healthy_poll(gpu_util_str: str, pid_alive_flag: str, expect_done_at_poll: int | None):
        out_dir = tmp_path / f"out_hb_{pid_alive_flag}_{expect_done_at_poll}"
        scores_payload = b"PAR1-fake-scores"
        scores_sha = CBS.hashlib.sha256(scores_payload).hexdigest()
        rec_payload = json.dumps({"output": {"scores_sha256": scores_sha, "scores_parquet": "remote"}}).encode("utf-8")
        poll_n = {"n": 0}
        launch_codes: list[str] = []

        def _fake_cmd(cmd, *, timeout=300, check=True):
            sub = cmd[3]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 1500.0\nActive assignments: 0\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

        def _fake_exec(session, code, config, **kwargs):
            if "LAUNCHED_PID" in code:
                launch_codes.append(code)
                assert "score.rc.tmp && mv" in code
                return subprocess.CompletedProcess([], 0, stdout="LAUNCHED_PID 1234\n", stderr="")
            if "POLL_STATUS:" in code:
                poll_n["n"] += 1
                if expect_done_at_poll is not None and poll_n["n"] >= expect_done_at_poll:
                    return subprocess.CompletedProcess([], 0, stdout="POLL_STATUS:DONE:0\nPOLL_LINES:2\nPOLL_ALIVE:0\n", stderr="")
                return subprocess.CompletedProcess([], 0, stdout=f"POLL_STATUS:RUNNING\nPOLL_LINES:0\nPOLL_ALIVE:{pid_alive_flag}\n", stderr="")
            if "nvidia-smi" in code:
                return subprocess.CompletedProcess([], 0, stdout=gpu_util_str, stderr="")
            return subprocess.CompletedProcess([], 0, stdout="OK\n", stderr="")

        def _fake_dl(session, remote_path, local_path, config, **kwargs):
            local_path = Path(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith("scores.parquet"):
                local_path.write_bytes(scores_payload)
                return scores_sha
            local_path.write_bytes(rec_payload)
            return CBS.hashlib.sha256(rec_payload).hexdigest()

        monkeypatch.setattr(CBS, "_run_cmd", _fake_cmd)
        monkeypatch.setattr(CBS, "_exec_python", _fake_exec)
        monkeypatch.setattr(CBS, "upload_file_chunked", lambda *a, **k: None)
        monkeypatch.setattr(CBS, "download_file_chunked", _fake_dl)

        return CBS.run_colab_mode(
            cand_p, out_dir, spectra_path=spec_p, scorers_sel=("flare_v2",),
            flare_v2_ckpt=ckpts["flare_v2_ema.pt"], stall_timeout_seconds=60, timeout_seconds=600,
        )

    # 4 polls * 30s = 120s > stall_timeout_seconds=60, but active 95% GPU + live PID prevents false stall-kill!
    rec_alive = _run_healthy_poll("95 %, 8000 MiB, 23034 MiB\n", "1", expect_done_at_poll=4)
    assert rec_alive["mode"] == "colab"

    # Idle 0% GPU trips stall guard cleanly!
    with pytest.raises(RuntimeError, match="stalled"):
        _run_healthy_poll("0 %, 100 MiB, 23034 MiB\n", "1", expect_done_at_poll=None)

    # Dead PID trips stall guard even if nvidia-smi reports non-zero utilization!
    with pytest.raises(RuntimeError, match="stalled"):
        _run_healthy_poll("95 %, 8000 MiB, 23034 MiB\n", "0", expect_done_at_poll=None)

    # 4. LOW: Empty all_ds_mids in judge._extract_ranked_tables returns explicit typed 8-column molecules_df!
    empty_sub = pd.DataFrame(columns=["molecule_id", "key", "formula_rank"])
    empty_meta = pd.DataFrame(columns=["molecule_id", "n_spectra"])
    rk_empty, mol_empty = J._extract_ranked_tables(
        empty_sub,
        empty_meta,
        [],
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=bool),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        None,
        keep=100,
    )
    assert list(mol_empty.columns) == [
        "molecule_id", "isomer_status", "status", "n_spectra",
        "n_candidates", "n_with_reference", "n_promoted", "n_guesses",
    ]
    assert len(rk_empty) == 0 and len(mol_empty) == 0


def test_wave_d_s4_t1a_preset_and_frozen_baseline_parity(tmp_path):
    """`wave_d_s4_t1a` preset resolves `lib_t1a` channel + cutoff=0.75 and builds exact frozen baselines."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.evaluation import judge as J
    from pipeline.tests.test_dev04_judge import _make_synthetic_cube

    cube = _make_synthetic_cube(tmp_path / "cube")
    base = pd.read_parquet(cube / "base_candidates.parquet")

    # Build a synthetic lib_t1a channel that deliberately drops a false-promotion score (0.72 < 0.75)
    t1a_df = base[list(DC.KEY_COLS)].copy()
    t1a_df["lib_noref_t1a"] = (base["lib_noref_hg"].to_numpy(np.float64) * 0.90).astype(np.float32)
    t1a_df["lib_twins_t1a"] = base["lib_twins_hg"].to_numpy(np.float32)
    t1a_p = tmp_path / "lib_t1a.parquet"
    t1a_df.to_parquet(t1a_p, index=False)
    DC.register_channel(cube, "lib_t1a", t1a_p, source="synthetic_t1a")

    spec_t1a = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    assert spec_t1a["lib_cutoff"] == 0.75
    assert spec_t1a["lib_noref_col"] == ["lib_t1a", "lib_noref_t1a"]
    assert spec_t1a["lib_twins_col"] == ["lib_t1a", "lib_twins_t1a"]
    assert "lib_t1a" in J.needed_channels_for_spec(spec_t1a)

    J.freeze_baseline(cube, "wave_d_s4_t1a", spec_t1a)
    fb_root = tmp_path / "frozen_t1a"
    try:
        mf = FB.build_from_cube("wave_d_s4_t1a", fb_root, cube_dir=cube, read_only=True, log=lambda *a: None)
        assert mf["profile"] == "wave_d_s4_t1a"
        assert mf["verification"]["exact_parity"] is True
        assert mf["verification"]["max_rr_diff"] == 0.0
        assert FB.verify_snapshot("wave_d_s4_t1a", root=fb_root)["ok"] is True
    finally:
        for p in sorted(fb_root.rglob("*"), reverse=True):
            try:
                p.chmod(0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        if fb_root.exists():
            try:
                fb_root.chmod(0o755)
            except OSError:
                pass


def test_swarm_status_ram_budget_and_test_workers(tmp_path):
    """`cpu-budget` reports live RAM/disk headroom and computes safe CPU+RAM-bounded test workers."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("swarm_status_mod", ROOT / "scripts" / "swarm_status.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert "0.486" in mod.CHAMPION_SUMMARY
    assert "wave_d_s4_t1a" in mod.CHAMPION_SUMMARY
    assert mod._recommended_test_workers(28, 92.0) == 8
    assert mod._recommended_test_workers(4, 92.0) == 2
    assert mod._recommended_test_workers(2, 92.0) == 1
    assert mod._recommended_test_workers(28, 12.0) == 3
    assert mod._recommended_test_workers(28, 2.0) == 1
    assert mod._recommended_test_workers(16, None) == 8

    swarm_dir = tmp_path / "swarm"
    env = dict(os.environ)
    env["MASS_SPEC_SWARM_DIR"] = str(swarm_dir)
    env.pop("SWARM_MAX_CORES", None)
    res = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "swarm_status.py"), "cpu-budget", "--json", "--active-workers", "4"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    for k in ("budget_cores", "disk_free_gb", "mem_avail_gb", "swap_used_gb", "recommended_test_workers"):
        assert k in payload
    assert 1 <= int(payload["recommended_test_workers"]) <= 8


def test_new_worktree_ram_guard_and_run_tests_budget(tmp_path):
    """`new_worktree.sh` enforces RAM threshold and `run_tests.sh` auto-budgets workers + exports thread caps."""
    wt_script = ROOT / "scripts" / "new_worktree.sh"
    help_res = subprocess.run(["bash", str(wt_script), "--help"], capture_output=True, text=True, check=True)
    assert "--min-free-ram-gb" in help_res.stdout
    assert "--allow-low-ram" in help_res.stdout

    # Impossibly high RAM threshold must fail before touching git worktree
    low_ram = subprocess.run(
        ["bash", str(wt_script), "should-not-create-ram-test", "--min-free-ram-gb", "999999", "--allow-low-disk"],
        capture_output=True,
        text=True,
    )
    assert low_ram.returncode == 1
    assert "RAM available" in low_ram.stderr

    # run_tests.sh dry-run: auto-budgeted workers, nice=10, full thread caps exported
    run_script = ROOT / "scripts" / "run_tests.sh"
    env = dict(os.environ)
    env["MASS_SPEC_SWARM_DIR"] = str(tmp_path / "swarm_empty")
    env["PIPELINE_TEST_DRY_RUN"] = "1"
    env.pop("PIPELINE_TEST_WORKERS", None)
    env.pop("PIPELINE_TEST_NICE", None)
    env.pop("SWARM_MAX_CORES", None)
    dry = subprocess.run(["bash", str(run_script), "fast"], env=env, capture_output=True, text=True, check=True)
    out = dry.stdout.strip()
    assert "mode=fast " in out
    assert "threads=1 " in out
    assert "nice=10 " in out
    assert "OMP_NUM_THREADS=1 " in out
    assert "TORCH_NUM_THREADS=1 " in out
    assert "NUMBA_NUM_THREADS=1" in out

    # Explicit overrides still work cleanly
    env2 = dict(env)
    env2["PIPELINE_TEST_WORKERS"] = "3"
    env2["PIPELINE_TEST_NICE"] = "0"
    dry2 = subprocess.run(["bash", str(run_script), "full"], env=env2, capture_output=True, text=True, check=True)
    assert "mode=full workers=3 threads=1 nice=0 " in dry2.stdout.strip()


def test_no_sibling_worktree_paths_in_production_or_dashboard():
    """Unpinned production files and dashboard config must not reference removed sibling worktrees."""
    forbidden = (
        "mass-spec-exp-v31-clean-train",
        "mass-spec-exp-forensic-0cu",
        "mass-spec-read-water-final30b",
        "mass-spec-exp-setrank-structure",
    )
    checked = [
        ROOT / "pipeline" / "evaluation" / "dev04_cube.py",
        ROOT / "pipeline" / "evaluation" / "judge.py",
        ROOT / "pipeline" / "flare" / "eval_dev.py",
        ROOT / "pipeline" / "flare" / "colab_flare.py",
        ROOT / "pipeline" / "dashboard" / "inputs" / "remote_box.json",
    ]
    for path in checked:
        text = path.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"{path} still references sibling worktree {bad!r}"
