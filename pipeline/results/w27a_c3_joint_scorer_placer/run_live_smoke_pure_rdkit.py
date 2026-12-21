#!/usr/bin/env python3
"""Wave 27A Phase 2: Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Enforces AGENTS.md fast local verification cap (`2` molecules, `5` `stage.py` runs total, `< 5 min` CPU):
  1. `parity_main` (`main` repo, `w22b_0501_libguard`, OFF)
  2. `parity_branch` (branch repo, `w22b_0501_libguard`, OFF) -> exact `0.0` OFF parity vs `main`
  3. `cand_c1_sufmax2_frnt` (branch repo, `w27a_0506_libguard_mvnp_c1_sufmax2_frnt`, `A_noref`)
     -> confirms live non-NaN `g2_cos`, `g2_ent`, `fiora_entropy`, `fiora_cosine`, `gap_p2`, `t0_gf05` telemetry & `errors=0`
  4. `cand_c1_sufmax2_k1` (branch repo, `w27a_0506_libguard_mvnp_c1_sufmax2_k1`, `A_noref`) -> `rank1_locked_verified=True`
  5. `kaggle_commit_selftest` (branch repo, `w27a_0506_libguard_mvnp_c1_sufmax2_frnt`, `KAGGLE_KERNEL_RUN_TYPE=Batch`,
     2 lib-gated Enveda twins without `--hide`) -> live `commit_selftest PASS`
     (`c1_scorer_enabled=True`, `sufmax_enabled=True`, `u2_enabled=True`, `8/8` models reused, `errors=0`, `output_discarded_unchanged=True`).

Reuses shipped `/home/dean/mass-spec/build/w24b_u2_tier01_rxns/` (`0` new `build/` assets).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS
from scripts import fast_live_smoke as FLS

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "build" / "w27a_c3_joint_scorer_placer"
SMOKE_ROOT = WORK_DIR / "live_smoke_pure_rdkit"
OUT_JSON = RES_DIR / "live_smoke_pure_rdkit_summary.json"
MAIN_REPO = Path("/home/dean/mass-spec")
SHIPPED_ASSETS = INPUTS / "w24b_u2_tier01_rxns"

MIDS_A = ["ev-9e90a5499f0f0c88", "ev-094a8dcf313cf975"]
MIDS_SELFTEST = ["ev-544e0ab59c72400c", "ev-79a6d17846ae643c"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_one(job: dict[str, Any], *, processes: int = 3) -> dict[str, Any]:
    t0 = time.time()
    repo_root = Path(job["repo_root"])
    tdir = Path(job["tree_dir"])
    out_dir = Path(job["out_dir"])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = tdir / f"{job['name']}.log"

    cmd = [
        sys.executable,
        "-I",
        str(repo_root / "pipeline/isomer_rank/stage.py"),
        "--candidates",
        str(tdir / "formula_to_isomer"),
        "--spectra",
        str(tdir / "spectra.parquet"),
        "--out",
        str(out_dir),
        "--profile",
        str(job["profile"]),
        "--processes",
        str(processes),
    ]
    if job.get("use_hide", True):
        cmd += ["--hide", str(tdir / "hide_noref.parquet")]
    for kv in job.get("extra_sets") or ():
        cmd += ["--set", str(kv)]

    env = {
        **os.environ,
        "MASS_SPEC_DISABLE_FAST_CHEM": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if job.get("kaggle_batch"):
        env["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
    else:
        env.pop("KAGGLE_KERNEL_RUN_TYPE", None)

    _log(f"START {job['name']} (profile={job['profile']}, repo={repo_root.name}, kaggle={bool(job.get('kaggle_batch'))})")
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=600)
    log_path.write_text((res.stdout or "") + "\n--- STDERR ---\n" + (res.stderr or ""), encoding="utf-8")
    el = round(time.time() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"Job {job['name']} failed (rc={res.returncode}, log={log_path}):\n{(res.stderr or '')[-1500:]}")
    rec = json.loads((out_dir / "record.json").read_text(encoding="utf-8"))
    _log(f"DONE  {job['name']} in {el:.1f}s")
    return {"name": job["name"], "seconds": el, "out_dir": out_dir, "record": rec, "log_path": str(log_path)}


def main() -> int:
    t0 = time.time()
    assert SHIPPED_ASSETS.is_dir(), f"Missing shipped W24B assets dir: {SHIPPED_ASSETS}"
    # Clear worktree FLARE float32 disk cache so parity_branch and read-only parity_main both score live in float64 -> exact 0.0
    flare_cache_dir = ROOT / "build" / "flare" / "cache"
    if flare_cache_dir.exists():
        shutil.rmtree(flare_cache_dir, ignore_errors=True)
    tdir_a = SMOKE_ROOT / "tree_a" / "A_noref" / "enveda_natural_products"
    tdir_st = SMOKE_ROOT / "tree_selftest" / "A_noref" / "enveda_natural_products"
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    _log("Building 2-mol Enveda A_noref tree & 2-mol high-lib Enveda selftest tree...")
    ans_a, chosen_a = FLS.build_dev_trees(
        SMOKE_ROOT / "tree_a",
        n_tims=0,
        n_enveda=2,
        conditions=("A_noref",),
        must_enveda=MIDS_A,
    )
    ans_st, chosen_st = FLS.build_dev_trees(
        SMOKE_ROOT / "tree_selftest",
        n_tims=0,
        n_enveda=2,
        conditions=("A_noref",),
        must_enveda=MIDS_SELFTEST,
    )

    jobs = [
        {
            "name": "parity_main",
            "repo_root": MAIN_REPO,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_main",
            "profile": "w22b_0501_libguard",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "parity_branch",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_branch",
            "profile": "w22b_0501_libguard",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "cand_c1_sufmax2_frnt",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_c1_sufmax2_frnt",
            "profile": "w27a_0506_libguard_mvnp_c1_sufmax2_frnt",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "cand_c1_sufmax2_k1",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_c1_sufmax2_k1",
            "profile": "w27a_0506_libguard_mvnp_c1_sufmax2_k1",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w27a_0506_libguard_mvnp_c1_sufmax2_frnt",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [],
        },
    ]
    assert len(jobs) == 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

    # Run at most 3 concurrent jobs x 3 procs = 9 cores (within 14-core swarm budget)
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_run_one, j, processes=3) for j in jobs]
        for f in futs:
            r = f.result()
            results[r["name"]] = r

    # 1. Exact 0.0 OFF parity vs main
    off_par = FLS.compare_ranked_dirs(results["parity_main"]["out_dir"], results["parity_branch"]["out_dir"])
    assert off_par["all_equal"] and off_par["max_abs_diff"] == 0.0, f"OFF parity failed: {off_par}"

    # 2. Extract mass_vnp telemetry
    def _mv_tel(name: str) -> dict[str, Any]:
        rec = results[name]["record"]
        return dict(
            (rec.get("input") or {}).get("mass_vnp")
            or rec.get("mass_vnp")
            or (rec.get("config") or {}).get("mass_vnp")
            or {}
        )

    tel_frnt = _mv_tel("cand_c1_sufmax2_frnt")
    tel_k1 = _mv_tel("cand_c1_sufmax2_k1")
    tel_st = _mv_tel("kaggle_commit_selftest")

    for tag, tel, exp_mode, exp_r1 in (
        ("cand_c1_sufmax2_frnt", tel_frnt, "v2_u2_c1_sufmax2_frnt", True),
        ("cand_c1_sufmax2_k1", tel_k1, "v2_u2_c1_sufmax2_k1", False),
    ):
        assert tel.get("active") is True, f"{tag} mass_vnp not active: {tel}"
        assert tel.get("mode") == exp_mode, f"{tag} wrong mode: {tel}"
        assert tel.get("u2_enabled") is True, f"{tag} u2_enabled not True: {tel}"
        assert tel.get("c1_scorer_enabled") is True, f"{tag} c1_scorer_enabled not True: {tel}"
        assert tel.get("sufmax_enabled") is True, f"{tag} sufmax_enabled not True: {tel}"
        assert tel.get("matched_g2_weight") == 0.5 and tel.get("matched_fiora_weight") == 0.5, f"{tag} bad t0_gf05 weights: {tel}"
        assert tel.get("n_rxns") == 109 and tel.get("n_u2_rxns") == 42 and tel.get("n_tier2_parents") == 0, f"{tag} bad U2 meta: {tel}"
        assert tel.get("allow_rank1") is exp_r1, f"{tag} allow_rank1 mismatch: {tel}"
        assert tel.get("n_mol_errors") == 0, f"{tag} errors != 0: {tel}"
        assert tel.get("fast_chem_available") is False, f"{tag} pure-RDKit env not enforced: {tel}"
        ch = tel.get("c1_channel_health") or {}
        assert ch.get("n_s2", 0) > 0, f"{tag} no stage2 candidates scored: {ch}"
        assert ch.get("g2_cos_finite", 0) > 0 and ch.get("g2_ent_finite", 0) > 0, f"{tag} missing live GLACIER components: {ch}"
        assert ch.get("fiora_entropy_finite", 0) > 0 and ch.get("fiora_cosine_finite", 0) > 0, f"{tag} missing live FIORA components: {ch}"
        assert ch.get("score_p2_finite") == ch.get("n_s2"), f"{tag} non-finite C1 score_p2: {ch}"
        assert ch.get("db_g2_finite_slots", 0) > 0 and ch.get("db_fiora_finite_slots", 0) > 0, f"{tag} missing live DB t0_gf05 slots: {ch}"
        assert ch.get("r1_gap_p2_finite_mols", 0) > 0 and ch.get("r1_gap_p2_max") is not None, f"{tag} missing live gap_p2: {ch}"
        if not exp_r1:
            assert tel.get("rank1_locked_verified") is True, f"{tag} rank1_locked_verified failed: {tel}"

    cs = tel_st.get("commit_selftest") or {}
    assert tel_st.get("active") is True and tel_st.get("molecules_eligible") == 0, f"Selftest expected 0 eligible mols: {tel_st}"
    assert cs.get("triggered") is True, f"commit_selftest did not trigger: {tel_st}"
    assert cs.get("kaggle_run_type") == "Batch", f"Unexpected kaggle_run_type: {cs}"
    assert cs.get("u2_enabled") is True and cs.get("c1_scorer_enabled") is True and cs.get("sufmax_enabled") is True, f"Bad selftest flags: {cs}"
    assert cs.get("n_rxns") == 109 and cs.get("n_tier2_parents") == 0, f"Bad selftest U2 meta: {cs}"
    assert cs.get("n_mol_errors") == 0, f"Selftest errors != 0: {cs}"
    assert cs.get("output_discarded_unchanged") is True, f"Selftest output not discarded: {cs}"
    assert tel_st.get("total_inserted") == 0 and tel_st.get("molecules_inserted") == 0, f"Selftest modified output: {tel_st}"
    rm = cs.get("reused_models") or {}
    assert len(rm) == 8 and all(bool(v) for v in rm.values()), f"Expected 8/8 models reused in selftest: {rm}"

    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_base = FLS.score_ranked(results["parity_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_frnt = FLS.score_ranked(results["cand_c1_sufmax2_frnt"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_k1 = FLS.score_ranked(results["cand_c1_sufmax2_k1"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w27a_live_smoke_pure_rdkit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "base_profile": "w22b_0501_libguard",
        "shipped_assets_dir": str(SHIPPED_ASSETS),
        "profiles_tested": [
            "w27a_0506_libguard_mvnp_c1_sufmax2_frnt",
            "w27a_0506_libguard_mvnp_c1_sufmax2_k1",
        ],
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "off_parity": off_par,
        "scores_a_noref": {
            "base_off": sc_base,
            "w27a_c1_sufmax2_frnt": sc_frnt,
            "w27a_c1_sufmax2_k1": sc_k1,
        },
        "mass_vnp_telemetry": {
            "cand_c1_sufmax2_frnt": tel_frnt,
            "cand_c1_sufmax2_k1": tel_k1,
            "kaggle_commit_selftest": tel_st,
        },
        "job_seconds": {k: results[k]["seconds"] for k in results},
        "total_wall_seconds": round(time.time() - t0, 2),
        "all_checks_passed": True,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL 5 PURE-RDKIT LIVE SMOKE CHECKS PASSED -> {OUT_JSON} in {rep['total_wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
