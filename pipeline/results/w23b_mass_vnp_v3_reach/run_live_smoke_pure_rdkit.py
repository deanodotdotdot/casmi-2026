#!/usr/bin/env python3
"""Wave 23B Phase-3 2-Molecule Live Pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`) End-to-End Smoke.

Strictly enforces AGENTS.md fast local CPU verification caps (2 Enveda molecules, 5 `stage.py` runs total):
  1. `parity_main_A` (`main` repo, `w18_0500_lse_fiora_v2`, Cond `A_noref`)
  2. `parity_branch_A` (branch repo, `w18_0500_lse_fiora_v2`, Cond `A_noref`) -> bit-exact `0.0` OFF parity
  3. `v3_k1_A` (branch repo, `w23b_0506_libguard_mvnp_v3`, Cond `A_noref`) -> live v3 KEEP1 (`H_top1 == 0`)
  4. `v3_calr1_B` (branch repo, `w23b_0506_libguard_mvnp_v3_calr1`, Cond `B_tier3a`) -> live v3 Class 3 rescue
  5. `commit_selftest_A` (branch repo, `w23b_0506_libguard_mvnp_v3`, unhidden `A_noref` + `KAGGLE_KERNEL_RUN_TYPE=Batch`)
     -> live Kaggle commit-smoke read-only self-test against all 2.99M v3 parents + 109 rxns!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import fast_live_smoke as FLS  # noqa: E402

MAIN_REPO = Path("/home/dean/mass-spec")
V3_ASSETS_DIR = ROOT / "build" / "w23b_mass_vnp_v3_reach" / "prod_assets_v3_c11"
WORK_ROOT = ROOT / "build" / "w23b_mass_vnp_v3_reach" / "live_smoke_pure_rdkit"
OUT_SUMMARY = Path(__file__).resolve().parent / "live_smoke_pure_rdkit_summary.json"
MIDS = ["ev-9e90a5499f0f0c88", "ev-094a8dcf313cf975"]
SELFTEST_MIDS = ["ev-bae9a025e3b61a5f", "ev-0676489579f48737"]


def _run_job(job: dict[str, Any], *, processes: int = 8) -> dict[str, Any]:
    repo_root = Path(job["repo_root"])
    tdir = Path(job["tree_dir"])
    out_dir = Path(job["out_dir"])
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
        job["profile"],
        "--processes",
        str(processes),
    ]
    if job.get("use_hide", True):
        cmd += ["--hide", str(tdir / "hide_noref.parquet")]
    for kv in job.get("extra_sets") or ():
        cmd += ["--set", kv]

    env = {
        **os.environ,
        "MASS_SPEC_DISABLE_FAST_CHEM": "1",
        "OMP_NUM_THREADS": str(processes),
        "MKL_NUM_THREADS": str(processes),
        "TORCH_NUM_THREADS": str(processes),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if job.get("kaggle_run_type"):
        env["KAGGLE_KERNEL_RUN_TYPE"] = str(job["kaggle_run_type"])
    else:
        env.pop("KAGGLE_KERNEL_RUN_TYPE", None)

    t0 = time.time()
    with open(log_path, "w") as fh:
        rc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 2)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_gb = round(ru.ru_maxrss / (1024.0 * 1024.0), 2)
    if rc != 0:
        tail = log_path.read_text()[-3000:]
        raise RuntimeError(f"stage.py failed (rc={rc}) for {job['name']}:\n{tail}")
    rec = json.loads((out_dir / "record.json").read_text()) if (out_dir / "record.json").is_file() else {}
    mvnp = (rec.get("input") or {}).get("mass_vnp")
    return {
        "name": job["name"],
        "profile": job["profile"],
        "cond": job["cond"],
        "seconds": elapsed,
        "peak_rss_gb": peak_gb,
        "out_dir": str(out_dir),
        "mass_vnp": mvnp,
    }


def run_commit_selftest_only() -> dict[str, Any]:
    """Run live end-to-end Kaggle `commit_selftest` (`KAGGLE_KERNEL_RUN_TYPE=Batch`, `eligible==0`)
    on 2 ref-matched Enveda molecules (`lib_max >= 0.95`) under `MASS_SPEC_DISABLE_FAST_CHEM=1`."""
    trees_root = WORK_ROOT / "trees_selftest"
    FLS.build_dev_trees(
        trees_root,
        n_tims=0,
        n_enveda=2,
        conditions=("A_noref",),
        must_enveda=SELFTEST_MIDS,
    )
    tdir = trees_root / "A_noref" / "enveda_natural_products"
    job = {
        "name": "commit_selftest_live",
        "repo_root": ROOT,
        "tree_dir": tdir,
        "out_dir": tdir / "out_commit_selftest_live",
        "profile": "w23b_0506_libguard_mvnp_v3",
        "cond": "A_unhidden_selftest_libge95",
        "use_hide": False,
        "kaggle_run_type": "Batch",
        "extra_sets": [f"mass_vnp_dir={V3_ASSETS_DIR}"],
    }
    res = _run_job(job, processes=8)
    st_mvnp = res["mass_vnp"] or {}
    st_info = st_mvnp.get("commit_selftest") or {}
    passed = bool(
        st_mvnp.get("molecules_eligible") == 0
        and st_info.get("triggered") is True
        and st_info.get("v3_enabled") is True
        and st_info.get("n_rxns") == 109
        and st_info.get("n_tier2_parents") == 1878908
        and st_info.get("stage1_candidates_total", 0) > 0
        and st_info.get("stage2_candidates_scored", 0) > 0
        and st_info.get("n_mol_errors") == 0
        and st_info.get("output_discarded_unchanged") is True
    )
    assert passed, f"Live commit_selftest did not pass: {st_mvnp}"
    return {
        "mids": list(SELFTEST_MIDS),
        "seconds": res["seconds"],
        "peak_rss_gb": res["peak_rss_gb"],
        "mass_vnp": st_mvnp,
        "passed": passed,
    }


def main() -> int:
    assert V3_ASSETS_DIR.is_dir(), f"Missing v3 assets dir: {V3_ASSETS_DIR}"
    if "--selftest-only" in sys.argv:
        st_res = run_commit_selftest_only()
        summary = json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))
        summary["runs"]["commit_selftest_live"] = {
            "profile": "w23b_0506_libguard_mvnp_v3",
            "cond": "A_unhidden_selftest_libge95",
            "mids": st_res["mids"],
            "seconds": st_res["seconds"],
            "peak_rss_gb": st_res["peak_rss_gb"],
        }
        summary["mass_vnp_telemetry"]["commit_selftest_live"] = st_res["mass_vnp"]
        summary["commit_selftest_passed"] = bool(st_res["passed"])
        summary["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[w23b_smoke] LIVE commit_selftest PASS in {st_res['seconds']}s -> {OUT_SUMMARY}", flush=True)
        return 0
    trees_root = WORK_ROOT / "trees"
    answers_by_ds, chosen = FLS.build_dev_trees(
        trees_root,
        n_tims=0,
        n_enveda=2,
        conditions=("A_noref", "B_tier3a"),
        must_enveda=MIDS,
    )
    ds = "enveda_natural_products"
    tdir_a = trees_root / "A_noref" / ds
    tdir_b = trees_root / "B_tier3a" / ds
    v3_set = [f"mass_vnp_dir={V3_ASSETS_DIR}"]

    jobs = [
        {
            "name": "parity_main_A",
            "repo_root": MAIN_REPO,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_main",
            "profile": "w18_0500_lse_fiora_v2",
            "cond": "A_noref",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "parity_branch_A",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_branch",
            "profile": "w18_0500_lse_fiora_v2",
            "cond": "A_noref",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "v3_k1_A",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_v3_k1",
            "profile": "w23b_0506_libguard_mvnp_v3",
            "cond": "A_noref",
            "use_hide": True,
            "extra_sets": v3_set,
        },
        {
            "name": "v3_calr1_B",
            "repo_root": ROOT,
            "tree_dir": tdir_b,
            "out_dir": tdir_b / "out_v3_calr1",
            "profile": "w23b_0506_libguard_mvnp_v3_calr1",
            "cond": "B_tier3a",
            "use_hide": True,
            "extra_sets": v3_set,
        },
        {
            "name": "commit_selftest_A",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_commit_selftest",
            "profile": "w23b_0506_libguard_mvnp_v3",
            "cond": "A_noref_unhidden_selftest",
            "use_hide": False,
            "kaggle_run_type": "Batch",
            "extra_sets": v3_set,
        },
    ]
    assert len(jobs) <= 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

    t0 = time.time()
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_run_job, j, processes=8): j for j in jobs}
        for fut, j in futs.items():
            res = fut.result()
            results[j["name"]] = res
            print(
                f"[w23b_smoke] done {j['name']}: {res['seconds']}s (peak_rss={res['peak_rss_gb']} GB)",
                flush=True,
            )

    off_parity = FLS.compare_ranked_dirs(tdir_a / "out_parity_main", tdir_a / "out_parity_branch")
    assert off_parity["all_equal"] is True and off_parity["max_abs_diff"] == 0.0, f"OFF parity failed: {off_parity}"

    ans_map = answers_by_ds[ds]
    mids = chosen[ds]
    base_a_sc = FLS.score_ranked(tdir_a / "out_parity_branch" / "ranked.parquet", ans_map, mids)
    v3_k1_a_sc = FLS.score_ranked(tdir_a / "out_v3_k1" / "ranked.parquet", ans_map, mids)
    v3_calr1_b_sc = FLS.score_ranked(tdir_b / "out_v3_calr1" / "ranked.parquet", ans_map, mids)

    st_mvnp = results["commit_selftest_A"]["mass_vnp"] or {}
    st_info = st_mvnp.get("commit_selftest") or {}

    summary = {
        "schema_version": "w23b_live_smoke/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "v3_assets_dir": str(V3_ASSETS_DIR),
        "chosen_mids": chosen,
        "n_jobs": len(jobs),
        "total_seconds": round(time.time() - t0, 2),
        "off_parity": off_parity,
        "runs": {
            k: {"profile": v["profile"], "cond": v["cond"], "seconds": v["seconds"], "peak_rss_gb": v["peak_rss_gb"]}
            for k, v in results.items()
        },
        "scores": {
            "enveda_natural_products:A_noref": {
                "base_w18_0501": base_a_sc,
                "v3_k1_libguard": v3_k1_a_sc,
                "rank1_harm_count": sum(
                    1
                    for m in mids
                    if base_a_sc["per_mol"][m]["rank"] == 1 and v3_k1_a_sc["per_mol"][m]["rank"] != 1
                ),
            },
            "enveda_natural_products:B_tier3a": {
                "v3_calr1_libguard": v3_calr1_b_sc,
            },
        },
        "mass_vnp_telemetry": {
            "v3_k1_A": results["v3_k1_A"]["mass_vnp"],
            "v3_calr1_B": results["v3_calr1_B"]["mass_vnp"],
            "commit_selftest_A": st_mvnp,
        },
        "commit_selftest_passed": bool(
            st_info.get("triggered") is True
            and st_info.get("v3_enabled") is True
            and st_info.get("n_rxns") == 109
            and st_info.get("n_mol_errors") == 0
            and st_info.get("output_discarded_unchanged") is True
        ),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w23b_smoke] ALL PASS in {summary['total_seconds']}s -> {OUT_SUMMARY}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
