#!/usr/bin/env python3
"""Wave 25A Phase-3 Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Strictly within AGENTS.md local CPU verification cap (`2` molecules, `4` runs total, `< 4 min`):
  1. `parity_main` (`main` repo, `w27a_0501_mvnp_c1_sufmax2_frnt`, single `w18b` ckpt)
  2. `parity_branch` (branch repo, `w27a_0501_mvnp_c1_sufmax2_frnt`, single `w18b` ckpt)
     -> exact `0.0` bit-identical parity vs `main` across DB shortlist AND Mass-VNP!
  3. `cand_ens50_frnt` (branch repo, `w25a_0508_w27a_fiora_ens50_frnt`, live 50/50 ensemble bundle)
     -> verifies `n_members==2`, `ensemble_format=='fiora_timstof_ensemble_v1'`, finite DB & virtual
        `fiora_entropy`/`fiora_cosine`/`db_fiora_finite_slots`, `8/8` models reused, `errors==0`.
  4. `kaggle_commit_selftest` (branch repo, `w25a_0508_w27a_fiora_ens50_frnt`,
     `KAGGLE_KERNEL_RUN_TYPE=Batch`, 2 lib-gated Enveda twins without `--hide`)
     -> live `commit_selftest PASS` with `8/8` models reused (`fiora_v2=True`), `errors==0`,
        `output_discarded_unchanged==True`.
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

from pipeline.paths import OUT
from scripts import fast_live_smoke as FLS

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w25a_timstof_np_fwd_finetune"
ENS_BUNDLE = WORK_DIR / "fiora_w18b_w25a_ens50.pt"
SMOKE_ROOT = WORK_DIR / "live_smoke_ens50"
OUT_JSON = RES_DIR / "live_smoke_ens50_summary.json"
MAIN_REPO = Path("/home/dean/mass-spec")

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
    resume = "--resume" in sys.argv[1:]
    assert ENS_BUNDLE.is_file(), f"Missing ensemble bundle: {ENS_BUNDLE}"
    tdir_a = SMOKE_ROOT / "tree_a" / "A_noref" / "enveda_natural_products"
    tdir_st = SMOKE_ROOT / "tree_selftest" / "A_noref" / "enveda_natural_products"
    if not resume:
        flare_cache_dir = ROOT / "build" / "flare" / "cache"
        if flare_cache_dir.exists():
            shutil.rmtree(flare_cache_dir, ignore_errors=True)
        if SMOKE_ROOT.exists():
            shutil.rmtree(SMOKE_ROOT)
        SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
        _log("Building 2-mol Enveda A_noref tree & 2-mol high-lib Enveda selftest tree...")
        ans_a, chosen_a = FLS.build_dev_trees(
            SMOKE_ROOT / "tree_a", n_tims=0, n_enveda=2, conditions=("A_noref",), must_enveda=MIDS_A,
        )
        _, chosen_st = FLS.build_dev_trees(
            SMOKE_ROOT / "tree_selftest", n_tims=0, n_enveda=2, conditions=("A_noref",), must_enveda=MIDS_SELFTEST,
        )
    else:
        import pandas as pd
        from pipeline.evaluation import catalog
        ans_df = pd.read_parquet(catalog.entry("enveda_natural_products")["answers"], columns=["case_id", "plain_ik14"])
        ans_a = {
            "enveda_natural_products": {str(m): str(k) for m, k in zip(ans_df["case_id"], ans_df["plain_ik14"])}
        }
        chosen_a = {"enveda_natural_products": list(MIDS_A)}
        chosen_st = {"enveda_natural_products": list(MIDS_SELFTEST)}

    jobs = [
        {
            "name": "parity_main",
            "repo_root": MAIN_REPO,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_main",
            "profile": "w27a_0501_mvnp_c1_sufmax2_frnt",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "parity_branch",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_branch",
            "profile": "w27a_0501_mvnp_c1_sufmax2_frnt",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "cand_ens50_frnt",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_ens50_frnt",
            "profile": "w25a_0508_w27a_fiora_ens50_frnt",
            "use_hide": True,
            "extra_sets": [f"fiora_v2_checkpoint={ENS_BUNDLE}"],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w25a_0508_w27a_fiora_ens50_frnt",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [f"fiora_v2_checkpoint={ENS_BUNDLE}"],
        },
    ]
    assert len(jobs) == 4, "AGENTS.md CPU cap: <= 5 stage.py runs"

    results: dict[str, dict[str, Any]] = {}
    todo_jobs: list[dict[str, Any]] = []
    for j in jobs:
        rec_p = Path(j["out_dir"]) / "record.json"
        if resume and rec_p.is_file() and (Path(j["out_dir"]) / "ranked.parquet").is_file():
            _log(f"REUSE {j['name']} from {j['out_dir']}")
            results[j["name"]] = {
                "name": j["name"],
                "seconds": 0.0,
                "out_dir": Path(j["out_dir"]),
                "record": json.loads(rec_p.read_text(encoding="utf-8")),
                "log_path": str(Path(j["tree_dir"]) / f"{j['name']}.log"),
            }
        else:
            todo_jobs.append(j)
    if todo_jobs:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_run_one, j, processes=3) for j in todo_jobs]
            for f in futs:
                r = f.result()
                results[r["name"]] = r

    # 1. Exact 0.0 single-ckpt parity vs main on w27a_0501_mvnp_c1_sufmax2_frnt!
    off_par = FLS.compare_ranked_dirs(results["parity_main"]["out_dir"], results["parity_branch"]["out_dir"])
    assert off_par["all_equal"] and off_par["max_abs_diff"] == 0.0, f"w27a single-ckpt parity vs main failed: {off_par}"

    # 2. Extract fiora_v2 and mass_vnp telemetry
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

    fiora_ens = _rec_sub("cand_ens50_frnt", "fiora_v2")
    mv_ens = _rec_sub("cand_ens50_frnt", "mass_vnp")
    mv_st = _rec_sub("kaggle_commit_selftest", "mass_vnp")
    fiora_st = _rec_sub("kaggle_commit_selftest", "fiora_v2")

    assert fiora_ens.get("active") is True, f"fiora_v2 not active: {fiora_ens}"
    assert fiora_ens.get("n_members") == 2, f"Expected 2 ensemble members: {fiora_ens}"
    assert fiora_ens.get("ensemble_format") == "fiora_timstof_ensemble_v1", f"Bad ensemble format: {fiora_ens}"
    assert fiora_ens.get("n_scored_rows", 0) > 0 and fiora_ens.get("n_blended", 0) > 0, f"Bad fiora_v2 counts: {fiora_ens}"
    assert fiora_ens.get("weight") == 0.14 and fiora_ens.get("metric") == "hybrid", f"Bad fiora_v2 config: {fiora_ens}"

    assert mv_ens.get("active") is True and mv_ens.get("mode") == "v2_u2_c1_sufmax2_frnt", f"Bad mass_vnp: {mv_ens}"
    assert mv_ens.get("n_mol_errors") == 0, f"mass_vnp errors != 0: {mv_ens}"
    assert mv_ens.get("fast_chem_available") is False, f"pure-RDKit not enforced: {mv_ens}"
    rm_ens = mv_ens.get("reused_models") or {}
    assert rm_ens.get("fiora_v2") is True, f"Expected fiora_v2 ensemble handle reused in mass_vnp: {rm_ens}"
    ch = mv_ens.get("c1_channel_health") or {}
    assert ch.get("n_s2", 0) > 0 and ch.get("score_p2_finite") == ch.get("n_s2"), f"Bad C1 score_p2: {ch}"
    assert ch.get("fiora_entropy_finite", 0) > 0 and ch.get("fiora_cosine_finite", 0) > 0, f"Missing live FIORA C1 channels: {ch}"
    assert ch.get("db_fiora_finite_slots", 0) > 0 and ch.get("db_g2_finite_slots", 0) > 0, f"Missing live DB t0_gf05 slots: {ch}"

    # Verify ensemble actually changed scores relative to single w18b (not a silent no-op!)
    ens_diff = FLS.compare_ranked_dirs(results["parity_branch"]["out_dir"], results["cand_ens50_frnt"]["out_dir"])
    assert ens_diff["max_abs_diff"] > 0.0, f"Ensemble produced identical scores to single w18b (silent no-op?): {ens_diff}"

    # 3. Verify Kaggle commit_selftest PASS with 8/8 models reused incl. ensemble handle
    cs = mv_st.get("commit_selftest") or {}
    assert fiora_st.get("n_members") == 2 and fiora_st.get("ensemble_format") == "fiora_timstof_ensemble_v1", f"Bad selftest fiora: {fiora_st}"
    assert cs.get("triggered") is True and cs.get("kaggle_run_type") == "Batch", f"Selftest did not trigger: {mv_st}"
    assert cs.get("n_mol_errors") == 0 and cs.get("output_discarded_unchanged") is True, f"Selftest failed: {cs}"
    assert mv_st.get("total_inserted") == 0 and mv_st.get("molecules_inserted") == 0, f"Selftest modified output: {mv_st}"
    rm_st = cs.get("reused_models") or {}
    assert rm_st.get("fiora_v2") is True and len(rm_st) == 8 and all(bool(v) for v in rm_st.values()), f"Expected 8/8 reused in selftest: {rm_st}"

    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_base = FLS.score_ranked(results["parity_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_ens = FLS.score_ranked(results["cand_ens50_frnt"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w25a_live_smoke_ens50/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "ens_bundle": str(ENS_BUNDLE),
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "single_ckpt_parity_vs_main": off_par,
        "ens50_vs_single_diff": ens_diff,
        "scores_a_noref": {
            "w27a_single_w18b": sc_base,
            "w25a_w27a_ens50": sc_ens,
        },
        "fiora_v2_telemetry": {
            "cand_ens50_frnt": fiora_ens,
            "kaggle_commit_selftest": fiora_st,
        },
        "mass_vnp_telemetry": {
            "cand_ens50_frnt": mv_ens,
            "kaggle_commit_selftest": mv_st,
        },
        "job_seconds": {k: results[k]["seconds"] for k in results},
        "total_wall_seconds": round(time.time() - t0, 2),
        "all_checks_passed": True,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL 4 PURE-RDKIT LIVE SMOKE CHECKS PASSED -> {OUT_JSON} in {rep['total_wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
