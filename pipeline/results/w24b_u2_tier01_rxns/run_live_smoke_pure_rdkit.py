#!/usr/bin/env python3
"""Wave 24B Phase 3: Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Enforces AGENTS.md fast local verification cap (`2` molecules, `5` `stage.py` runs total, `< 5 min` CPU):
  1. `parity_main` (`main` repo, `w22b_0501_libguard`, OFF)
  2. `parity_branch` (branch repo, `w22b_0501_libguard`, OFF) -> exact `0.0` OFF parity vs `main`
  3. `cand_keep1` (branch repo, `w24b_0506_libguard_mvnp_v2_u2`, `A_noref`) -> `KEEP1` (`rank1_locked_verified=True`, `n_rxns=109`, `n_tier2_parents=0`)
  4. `cand_calr1` (branch repo, `w24b_0506_libguard_mvnp_v2_u2_calr1`, `A_noref`) -> `cal_r1` (`n_rxns=109`, `n_tier2_parents=0`)
  5. `kaggle_commit_selftest` (branch repo, `w24b_0506_libguard_mvnp_v2_u2`, `KAGGLE_KERNEL_RUN_TYPE=Batch`, 2 lib-gated Enveda twins without `--hide`) -> live `commit_selftest PASS` (`n_rxns=109`, `n_tier2_parents=0`, `errors=0`, `output_discarded_unchanged=True`).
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

from scripts import fast_live_smoke as FLS

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "build" / "w24b_u2_tier01_rxns"
ASSETS_DIR = WORK_DIR / "prod_assets"
SMOKE_ROOT = WORK_DIR / "live_smoke_pure_rdkit"
OUT_JSON = RES_DIR / "live_smoke_pure_rdkit_summary.json"
MAIN_REPO = Path("/home/dean/mass-spec")

MIDS_A = ["ev-9e90a5499f0f0c88", "ev-094a8dcf313cf975"]
MIDS_SELFTEST = ["ev-544e0ab59c72400c", "ev-79a6d17846ae643c"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_one(job: dict[str, Any], *, processes: int = 4) -> dict[str, Any]:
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
    summarize_only = "--summarize-only" in sys.argv
    assert ASSETS_DIR.is_dir(), f"Missing {ASSETS_DIR}"
    tdir_a = SMOKE_ROOT / "tree_a" / "A_noref" / "enveda_natural_products"
    tdir_st = SMOKE_ROOT / "tree_selftest" / "A_noref" / "enveda_natural_products"
    if not summarize_only:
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
    else:
        import pandas as pd
        from pipeline.evaluation import catalog
        ans_df = pd.read_parquet(catalog.entry("enveda_natural_products")["answers"], columns=["case_id", "plain_ik14"])
        amap = dict(zip(ans_df["case_id"].astype(str), ans_df["plain_ik14"].astype(str)))
        ans_a = {"enveda_natural_products": amap}
        chosen_a = {"enveda_natural_products": list(MIDS_A)}
        chosen_st = {"enveda_natural_products": list(MIDS_SELFTEST)}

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
            "name": "cand_keep1",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_keep1",
            "profile": "w24b_0506_libguard_mvnp_v2_u2",
            "use_hide": True,
            "extra_sets": [f"mass_vnp_dir={ASSETS_DIR}"],
        },
        {
            "name": "cand_calr1",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_calr1",
            "profile": "w24b_0506_libguard_mvnp_v2_u2_calr1",
            "use_hide": True,
            "extra_sets": [f"mass_vnp_dir={ASSETS_DIR}"],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w24b_0506_libguard_mvnp_v2_u2",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [f"mass_vnp_dir={ASSETS_DIR}"],
        },
    ]
    assert len(jobs) == 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

    # Run at most 2 concurrent jobs x 4 procs = 8 cores (within 9-core swarm budget)
    results: dict[str, dict[str, Any]] = {}
    if summarize_only:
        for j in jobs:
            rec = json.loads((Path(j["out_dir"]) / "record.json").read_text(encoding="utf-8"))
            results[j["name"]] = {
                "name": j["name"],
                "seconds": round(float((rec.get("timing_s") or {}).get("total", 0.0)), 2),
                "out_dir": Path(j["out_dir"]),
                "record": rec,
            }
    else:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_run_one, j, processes=4) for j in jobs]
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

    tel_k1 = _mv_tel("cand_keep1")
    tel_c1 = _mv_tel("cand_calr1")
    tel_st = _mv_tel("kaggle_commit_selftest")

    # Verify KEEP1 & cal_r1 invariants
    for tag, tel, exp_mode, exp_r1 in (
        ("cand_keep1", tel_k1, "v2_u2_k1_r2r3_t30_k25", False),
        ("cand_calr1", tel_c1, "v2_u2_cal_r1_r2r3_t30_k25", True),
    ):
        assert tel.get("active") is True, f"{tag} mass_vnp not active: {tel}"
        assert tel.get("mode") == exp_mode, f"{tag} wrong mode: {tel}"
        assert tel.get("u2_enabled") is True, f"{tag} u2_enabled not True: {tel}"
        assert tel.get("n_rxns") == 109, f"{tag} n_rxns != 109: {tel}"
        assert tel.get("n_u2_rxns") == 42, f"{tag} n_u2_rxns != 42: {tel}"
        assert tel.get("n_tier2_parents") == 0, f"{tag} n_tier2_parents != 0: {tel}"
        assert tel.get("allow_rank1") is exp_r1, f"{tag} allow_rank1 mismatch: {tel}"
        assert tel.get("n_mol_errors") == 0, f"{tag} errors != 0: {tel}"
        assert tel.get("fast_chem_available") is False, f"{tag} pure-RDKit env not enforced: {tel}"
        if not exp_r1:
            assert tel.get("rank1_locked_verified") is True, f"{tag} rank1_locked_verified failed: {tel}"

    # Verify Kaggle Batch commit_selftest invariants
    cs = tel_st.get("commit_selftest") or {}
    assert tel_st.get("active") is True and tel_st.get("molecules_eligible") == 0, f"Selftest expected 0 eligible mols: {tel_st}"
    assert cs.get("triggered") is True, f"commit_selftest did not trigger: {tel_st}"
    assert cs.get("kaggle_run_type") == "Batch", f"Unexpected kaggle_run_type: {cs}"
    assert cs.get("u2_enabled") is True and cs.get("n_rxns") == 109 and cs.get("n_tier2_parents") == 0, f"Bad selftest U2 meta: {cs}"
    assert cs.get("n_mol_errors") == 0, f"Selftest errors != 0: {cs}"
    assert cs.get("rank1_locked_verified") is True, f"Selftest rank1 lock failed: {cs}"
    assert cs.get("output_discarded_unchanged") is True, f"Selftest output not discarded: {cs}"
    assert tel_st.get("total_inserted") == 0 and tel_st.get("molecules_inserted") == 0, f"Selftest modified output: {tel_st}"

    # Score A_noref outcomes
    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_base = FLS.score_ranked(results["parity_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_k1 = FLS.score_ranked(results["cand_keep1"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_c1 = FLS.score_ranked(results["cand_calr1"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w24b_live_smoke_pure_rdkit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "base_profile": "w22b_0501_libguard",
        "profiles_tested": [
            "w24b_0506_libguard_mvnp_v2_u2",
            "w24b_0506_libguard_mvnp_v2_u2_calr1",
        ],
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "off_parity": off_par,
        "scores_a_noref": {
            "base_off": sc_base,
            "w24b_keep1": sc_k1,
            "w24b_calr1": sc_c1,
        },
        "mass_vnp_telemetry": {
            "cand_keep1": tel_k1,
            "cand_calr1": tel_c1,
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
