#!/usr/bin/env python3
"""Wave 33A Phase 3: Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Enforces AGENTS.md fast local verification cap (`2` molecules, `4` `stage.py` runs total <= 5, `< 4 min` CPU):
  1. `parity_w29a_main` (`main` repo, `w29a_0508_w30a_fg3_r2r3_k1`, `A_noref`)
  2. `parity_w29a_branch` (branch repo, `w29a_0508_w30a_fg3_r2r3_k1`, `A_noref`)
     -> proves **bit-exact `0.0` parity** on merged single-ckpt `fiora_g3_s15_best.pt` (`metric=hybrid`,
        `metric_source=default_fallback`, `bundle_format=fiora_g3_single_v1`, `is_ensemble=False`)!
  3. `cand_w33a_r2r3_k1` (branch repo, `w33a_0508_w30a_fg3s2_r2r3_k1`, `A_noref`)
     -> verifies live `fiora_g3_s15_s2_ens50.pt` (`format=fiora_g3_ensemble_v1`, `combine=raw_mean`,
        `n_members=2`, `is_ensemble=True`, `metric=entropy`, `metric_source=checkpoint_metadata`,
        `shared_featurization=True`, `n_blended=1`, `n_skipped_nak=1`, `stdR==1.0`,
        `prior_shrinkage_pct==0.0`, `mass_vnp v2_u3b2_c1_r2r3_t30_k25`, `rank1_locked_verified=True`,
        `n_mol_errors=0`, `fast_chem_available=False`)!
  4. `kaggle_commit_selftest` (branch repo, `w33a_0508_w30a_fg3s2_r2r3_k1`, `KAGGLE_KERNEL_RUN_TYPE=Batch`,
     2 high-lib Enveda twins without `--hide`) -> live `commit_selftest PASS`
     (`output_discarded_unchanged=True`, `rank1_locked_verified=True`, `n_mol_errors=0`,
      `fiora_g3` ensemble active with `metric=entropy`, `fast_chem_available=False`).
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
WORK_DIR = ROOT / "build" / "w33a_fiora_g3_stage2_timstof"
ENS50_CKPT = WORK_DIR / "fiora_g3_s15_s2_ens50.pt"
EXPECTED_S15_SHA256 = "3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85"
EXPECTED_ENS50_SHA256 = "c063ba2c2d7a1894c7d68750a9c8770f04fb18399cbbbb009b6cf392548e7af6"
SMOKE_ROOT = WORK_DIR / "live_smoke_w33a"
OUT_JSON = RES_DIR / "phase3_live_smoke_report.json"
MAIN_REPO = Path("/home/dean/mass-spec")

# 1 Na/K mol (`ev-9e90a5499f0f0c88`: [M+H]+, [M+Na]+) + 1 non-Na/K mol (`ev-094a8dcf313cf975`: [M+H]+, [M-H]-)
MIDS_A = ["ev-9e90a5499f0f0c88", "ev-094a8dcf313cf975"]
# 2 high-lib Enveda twins (1 non-Na/K + 1 Na/K)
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
        "--threads",
        "4",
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
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=900)
    log_path.write_text((res.stdout or "") + "\n--- STDERR ---\n" + (res.stderr or ""), encoding="utf-8")
    el = round(time.time() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"Job {job['name']} failed (rc={res.returncode}, log={log_path}):\n{(res.stderr or '')[-1500:]}")
    rec = json.loads((out_dir / "record.json").read_text(encoding="utf-8"))
    _log(f"DONE  {job['name']} in {el:.1f}s")
    return {"name": job["name"], "seconds": el, "out_dir": out_dir, "record": rec, "log_path": str(log_path)}


def main() -> int:
    t0 = time.time()
    assert ENS50_CKPT.is_file(), f"Missing repacked W33A ens50 bundle: {ENS50_CKPT}"
    tdir_a = SMOKE_ROOT / "tree_a" / "A_noref" / "enveda_natural_products"
    tdir_st = SMOKE_ROOT / "tree_selftest" / "A_noref" / "enveda_natural_products"
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    _log("Building 2-mol Enveda A_noref tree & 2-mol high-lib Enveda selftest tree...")
    ans_a, chosen_a = FLS.build_dev_trees(
        SMOKE_ROOT / "tree_a", n_tims=0, n_enveda=2, conditions=("A_noref",), must_enveda=MIDS_A,
    )
    _ans_st, chosen_st = FLS.build_dev_trees(
        SMOKE_ROOT / "tree_selftest", n_tims=0, n_enveda=2, conditions=("A_noref",), must_enveda=MIDS_SELFTEST,
    )

    jobs = [
        {
            "name": "parity_w29a_main",
            "repo_root": MAIN_REPO,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_w29a_main",
            "profile": "w29a_0508_w30a_fg3_r2r3_k1",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "parity_w29a_branch",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_w29a_branch",
            "profile": "w29a_0508_w30a_fg3_r2r3_k1",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "cand_w33a_r2r3_k1",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_w33a_r2r3_k1",
            "profile": "w33a_0508_w30a_fg3s2_r2r3_k1",
            "use_hide": True,
            "extra_sets": [f"fiora_g3_checkpoint={ENS50_CKPT}"],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w33a_0508_w30a_fg3s2_r2r3_k1",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [f"fiora_g3_checkpoint={ENS50_CKPT}"],
        },
    ]
    assert len(jobs) <= 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_run_one, j, processes=3) for j in jobs]
        for f in futs:
            r = f.result()
            results[r["name"]] = r

    # 1. Exact 0.0 parity on merged W29A single-ckpt profile vs main!
    w29a_par = FLS.compare_ranked_dirs(results["parity_w29a_main"]["out_dir"], results["parity_w29a_branch"]["out_dir"])
    assert w29a_par["all_equal"] and w29a_par["max_abs_diff"] == 0.0, f"W29A parity vs main failed: {w29a_par}"

    def _rec_sub(name: str, key: str) -> dict[str, Any]:
        rec = results[name]["record"]
        cfg = rec.get("config") or {}
        scv2 = cfg.get("spectral_combiner_v2") if isinstance(cfg.get("spectral_combiner_v2"), dict) else {}
        return dict(
            scv2.get(key)
            or (rec.get("input") or {}).get(key)
            or rec.get(key)
            or cfg.get(key)
            or {}
        )

    fg3_w29 = _rec_sub("parity_w29a_branch", "fiora_g3")
    fg3_w33 = _rec_sub("cand_w33a_r2r3_k1", "fiora_g3")
    fv2_w33 = _rec_sub("cand_w33a_r2r3_k1", "fiora_v2")
    mv_w33 = _rec_sub("cand_w33a_r2r3_k1", "mass_vnp")
    fg3_st = _rec_sub("kaggle_commit_selftest", "fiora_g3")
    mv_st = _rec_sub("kaggle_commit_selftest", "mass_vnp")

    # 2. Verify W29A branch single-ckpt fallback telemetry
    assert fg3_w29.get("checkpoint_sha256") == EXPECTED_S15_SHA256, f"Bad w29a sha256: {fg3_w29}"
    assert fg3_w29.get("metric") == "hybrid" and fg3_w29.get("metric_source") == "default_fallback", f"Bad w29a metric: {fg3_w29}"
    assert fg3_w29.get("bundle_format") == "fiora_g3_single_v1" and fg3_w29.get("is_ensemble") is False and fg3_w29.get("n_members") == 1

    # 3. Verify live W33A `ens50` telemetry
    assert fg3_w33.get("active") is True and fg3_w33.get("routing") == "non_nak", f"Bad w33a fg3: {fg3_w33}"
    assert fg3_w33.get("checkpoint_sha256") == EXPECTED_ENS50_SHA256, f"Bad ens50 sha256: {fg3_w33}"
    assert fg3_w33.get("bundle_format") == "fiora_g3_ensemble_v1", f"Bad bundle_format: {fg3_w33}"
    assert fg3_w33.get("combine") == "raw_mean" and fg3_w33.get("is_ensemble") is True and fg3_w33.get("n_members") == 2
    assert fg3_w33.get("shared_featurization") is True
    assert fg3_w33.get("metric") == "entropy" and fg3_w33.get("metric_source") == "checkpoint_metadata", f"Bad w33a metric: {fg3_w33}"
    assert fg3_w33.get("null_ce_policy") == "merge204060"
    assert fg3_w33.get("n_non_nak_mols") == 1 and fg3_w33.get("n_nak_excluded_mols") == 1
    assert fg3_w33.get("n_blended") == 1 and fg3_w33.get("n_skipped_nak") == 1
    assert abs(float(fg3_w33.get("mean_std_ratio", 0.0)) - 1.0) < 1e-10
    assert float(fg3_w33.get("max_abs_std_ratio_err", 1.0)) < 1e-10
    assert float(fg3_w33.get("prior_shrinkage_pct", 1.0)) == 0.0

    assert fv2_w33.get("active") is True
    assert mv_w33.get("active") is True and mv_w33.get("mode") == "v2_u3b2_c1_r2r3_t30_k25"
    assert mv_w33.get("rank1_locked_verified") is True and mv_w33.get("allow_rank1") is False
    assert mv_w33.get("inserted_r1") == 0 and mv_w33.get("inserted_tail") == 0 and mv_w33.get("n_r1_swaps") == 0
    assert mv_w33.get("n_mol_errors") == 0 and mv_w33.get("fast_chem_available") is False

    # 4. Verify live KAGGLE_KERNEL_RUN_TYPE=Batch commit_selftest PASS!
    cs = mv_st.get("commit_selftest") or {}
    assert fg3_st.get("active") is True and fg3_st.get("bundle_format") == "fiora_g3_ensemble_v1"
    assert fg3_st.get("metric") == "entropy" and fg3_st.get("n_members") == 2 and fg3_st.get("n_blended") == 1 and fg3_st.get("n_skipped_nak") == 1
    assert float(fg3_st.get("max_abs_std_ratio_err", 1.0)) < 1e-10
    assert mv_st.get("active") is True and mv_st.get("molecules_eligible") == 0 and mv_st.get("fast_chem_available") is False
    assert cs.get("triggered") is True and cs.get("kaggle_run_type") == "Batch"
    assert cs.get("n_mol_errors") == 0 and cs.get("output_discarded_unchanged") is True
    assert mv_st.get("total_inserted") == 0 and mv_st.get("molecules_inserted") == 0

    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_w29 = FLS.score_ranked(results["parity_w29a_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_w33 = FLS.score_ranked(results["cand_w33a_r2r3_k1"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w33a_live_smoke_pure_rdkit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "fiora_g3_ens50_checkpoint": str(ENS50_CKPT),
        "fiora_g3_ens50_sha256": EXPECTED_ENS50_SHA256,
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "parity_w29a_branch_vs_main": w29a_par,
        "scores_a_noref": {"w29a_0508_w30a_fg3_r2r3_k1": sc_w29, "w33a_0508_w30a_fg3s2_r2r3_k1": sc_w33},
        "parity_w29a_branch_fiora_g3": fg3_w29,
        "cand_w33a_r2r3_k1_fiora_g3": fg3_w33,
        "cand_w33a_r2r3_k1_fiora_v2": fv2_w33,
        "cand_w33a_r2r3_k1_mass_vnp": mv_w33,
        "kaggle_commit_selftest_fiora_g3": fg3_st,
        "kaggle_commit_selftest_mass_vnp": mv_st,
        "timings_s": {k: v["seconds"] for k, v in results.items()},
        "total_seconds": round(time.time() - t0, 2),
        "all_passed": True,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(
        f"ALL W33A LIVE PURE-RDKIT SMOKES PASSED in {rep['total_seconds']:.1f}s! "
        f"(W29A parity max_diff=0.0, W33A ens50 format=fiora_g3_ensemble_v1 metric=entropy n_members=2 "
        f"stdR=1.0, mass_vnp rank1_locked=True, commit_selftest PASS)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
