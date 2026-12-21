#!/usr/bin/env python3
"""Wave 30A Phase 3: Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Enforces AGENTS.md fast local verification cap (`2` molecules, `4` `stage.py` runs total <= 5, `< 5 min` CPU):
  1. `parity_main` (`main` repo, `w27a_0501_mvnp_c1_sufmax2_frnt`, `A_noref`)
  2. `parity_branch` (branch repo, `w27a_0501_mvnp_c1_sufmax2_frnt`, `A_noref`) -> exact `0.0` `w27a` parity vs `main`!
  3. `cand_w30a_frnt` (branch repo, `w30a_0508_w25a_w27a_u3_frnt`, `A_noref`, staged `prod_assets_winner`)
     -> verifies `n_rxns==277`, `n_u2_rxns==210`, `n_tier2_parents==0`, `u3_b2_enabled==True`,
        `fiora_v2 n_members==2`, `50/50` finite C1 channels, `errors==0`, `fast_chem_available==False`!
  4. `kaggle_commit_selftest` (branch repo, `w30a_0508_w25a_w27a_u3_frnt`, `KAGGLE_KERNEL_RUN_TYPE=Batch`,
     2 lib-gated Enveda twins without `--hide`) -> live `commit_selftest PASS`
     (`output_discarded_unchanged==True`, `u3_b2_enabled==True`, `n_rxns==277`, `n_tier2_parents==0`,
      `fiora_v2 n_members==2`, `8/8` models reused, `errors==0`).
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
WORK_DIR = ROOT / "build" / "w30a_u3_clean_np_rxns"
STAGED_ASSETS = WORK_DIR / "prod_assets_winner"
SMOKE_ROOT = WORK_DIR / "live_smoke_pure_rdkit"
OUT_JSON = RES_DIR / "live_smoke_pure_rdkit_summary.json"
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
    resume = "--resume" in sys.argv[1:]
    assert STAGED_ASSETS.is_dir(), f"Missing staged W30A assets dir: {STAGED_ASSETS}"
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
        _ans_st, chosen_st = FLS.build_dev_trees(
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
            "name": "cand_w30a_frnt",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_w30a_frnt",
            "profile": "w30a_0508_w25a_w27a_u3_frnt",
            "use_hide": True,
            "extra_sets": [f"mass_vnp_dir={STAGED_ASSETS}"],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w30a_0508_w25a_w27a_u3_frnt",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [f"mass_vnp_dir={STAGED_ASSETS}"],
        },
    ]
    assert len(jobs) <= 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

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

    # 1. Exact 0.0 w27a parity vs main!
    w27a_par = FLS.compare_ranked_dirs(results["parity_main"]["out_dir"], results["parity_branch"]["out_dir"])
    assert w27a_par["all_equal"] and w27a_par["max_abs_diff"] == 0.0, f"w27a parity vs main failed: {w27a_par}"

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

    fiora_w30 = _rec_sub("cand_w30a_frnt", "fiora_v2")
    mv_w30 = _rec_sub("cand_w30a_frnt", "mass_vnp")
    fiora_st = _rec_sub("kaggle_commit_selftest", "fiora_v2")
    mv_st = _rec_sub("kaggle_commit_selftest", "mass_vnp")

    # 2. Verify live w30a_0508_w25a_w27a_u3_frnt telemetry
    assert fiora_w30.get("active") is True and fiora_w30.get("n_members") == 2, f"Bad fiora_v2: {fiora_w30}"
    assert fiora_w30.get("ensemble_format") == "fiora_timstof_ensemble_v1", f"Bad ensemble format: {fiora_w30}"
    assert mv_w30.get("active") is True and mv_w30.get("mode") == "v2_u3b2_c1_sufmax2_frnt", f"Bad mode: {mv_w30}"
    assert mv_w30.get("u2_enabled") is True and mv_w30.get("u3_b2_enabled") is True, f"Bad u3_b2 flags: {mv_w30}"
    assert mv_w30.get("c1_scorer_enabled") is True and mv_w30.get("sufmax_enabled") is True, f"Bad c1/sufmax flags: {mv_w30}"
    assert mv_w30.get("n_rxns") == 277 and mv_w30.get("n_u2_rxns") == 210 and mv_w30.get("n_tier2_parents") == 0, f"Bad U3 meta: {mv_w30}"
    assert mv_w30.get("n_mol_errors") == 0 and mv_w30.get("fast_chem_available") is False, f"Bad errors/env: {mv_w30}"
    rm_w30 = mv_w30.get("reused_models") or {}
    assert rm_w30.get("fiora_v2") is True and rm_w30.get("ens4") is True and rm_w30.get("anacross") is True, f"Expected fiora_v2/ens4/anacross reused: {rm_w30}"
    ch = mv_w30.get("c1_channel_health") or {}
    assert ch.get("n_s2") == 50, f"Expected 50 stage2 candidates (2 mols x 25): {ch}"
    assert ch.get("score_p2_finite") == 50, f"Expected 50/50 finite C1 score_p2: {ch}"
    assert ch.get("g2_cos_finite") == 50 and ch.get("g2_ent_finite") == 50, f"Expected 50/50 finite g2 C1 channels: {ch}"
    assert ch.get("fiora_entropy_finite") == 50 and ch.get("fiora_cosine_finite") == 50, f"Expected 50/50 finite fiora C1 channels: {ch}"
    assert ch.get("db_g2_finite_slots", 0) > 0 and ch.get("db_fiora_finite_slots", 0) > 0, f"Missing live DB t0_gf05 slots: {ch}"

    # 3. Verify live KAGGLE_KERNEL_RUN_TYPE=Batch commit_selftest PASS!
    cs = mv_st.get("commit_selftest") or {}
    assert fiora_st.get("n_members") == 2 and fiora_st.get("ensemble_format") == "fiora_timstof_ensemble_v1", f"Bad selftest fiora: {fiora_st}"
    assert mv_st.get("active") is True and mv_st.get("molecules_eligible") == 0, f"Expected 0 eligible mols: {mv_st}"
    assert cs.get("triggered") is True and cs.get("kaggle_run_type") == "Batch", f"Selftest did not trigger: {mv_st}"
    assert cs.get("u3_b2_enabled") is True and cs.get("c1_scorer_enabled") is True and cs.get("sufmax_enabled") is True, f"Bad selftest flags: {cs}"
    assert cs.get("n_rxns") == 277 and cs.get("n_u2_rxns") == 210 and cs.get("n_tier2_parents") == 0, f"Bad selftest U3 meta: {cs}"
    assert cs.get("n_mol_errors") == 0 and cs.get("output_discarded_unchanged") is True, f"Selftest failed: {cs}"
    assert mv_st.get("total_inserted") == 0 and mv_st.get("molecules_inserted") == 0, f"Selftest mutated output: {mv_st}"
    rm_st = cs.get("reused_models") or {}
    assert len(rm_st) == 8 and all(bool(v) for v in rm_st.values()), f"Expected 8/8 models reused in selftest: {rm_st}"

    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_w27a = FLS.score_ranked(results["parity_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_w30a = FLS.score_ranked(results["cand_w30a_frnt"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w30a_live_smoke_pure_rdkit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "staged_assets_dir": str(STAGED_ASSETS),
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "w27a_parity_vs_main": w27a_par,
        "scores_a_noref": {"w27a_0501_frnt": sc_w27a, "w30a_0508_w25a_w27a_u3_frnt": sc_w30a},
        "cand_w30a_frnt_fiora_v2": fiora_w30,
        "cand_w30a_frnt_mass_vnp": mv_w30,
        "kaggle_commit_selftest_fiora_v2": fiora_st,
        "kaggle_commit_selftest_mass_vnp": mv_st,
        "timings_s": {k: v["seconds"] for k, v in results.items()},
        "total_seconds": round(time.time() - t0, 2),
        "all_passed": True,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(
        f"ALL LIVE PURE-RDKIT SMOKES PASSED in {rep['total_seconds']:.1f}s! "
        f"(w27a parity max_diff=0.0, n_rxns=277, n_tier2=0, fiora n_members=2, "
        f"50/50 finite C1 channels, 8/8 reused, commit_selftest PASS)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
