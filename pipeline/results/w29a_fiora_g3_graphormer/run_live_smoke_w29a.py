#!/usr/bin/env python3
"""Wave 29A Phase 3: Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

Enforces AGENTS.md fast local verification cap (`2` molecules, `4` `stage.py` runs total <= 5, `< 5 min` CPU):
  1. `parity_main` (`main` repo, `w20c_0501_mass_vnp_v2`, `A_noref`)
  2. `parity_branch` (branch repo, `w20c_0501_mass_vnp_v2`, `A_noref`) -> exact `0.0` OFF parity vs `main`!
  3. `cand_w29a_r2r3_k1` (branch repo, `w29a_0508_w30a_fg3_r2r3_k1`, `A_noref`, worktree `fiora_g3_s15_best.pt`)
     -> verifies `fiora_g3` active on 1 non-Na/K mol + skipped on 1 Na/K mol, `stdR == 1.0`, `0%` prior shrinkage,
        `mass_vnp mode == v2_u3b2_c1_r2r3_t30_k25`, `u3_b2_enabled == True`, `c1_scorer_enabled == True`,
        `sufmax_enabled == False`, `rank1_locked == True`, `n_rxns == 277`, `n_tier2_parents == 0`,
        `n_mol_errors == 0`, `fast_chem_available == False`!
  4. `kaggle_commit_selftest` (branch repo, `w29a_0508_w30a_fg3_r2r3_k1`, `KAGGLE_KERNEL_RUN_TYPE=Batch`,
     2 high-lib Enveda twins without `--hide`) -> live `commit_selftest PASS`
     (`output_discarded_unchanged == True`, `fiora_g3` active, `n_rxns == 277`, `n_mol_errors == 0`,
      `fast_chem_available == False`).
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
WORK_DIR = ROOT / "build" / "w29a_fiora_g3_graphormer"
FG3_CKPT = WORK_DIR / "colab_out_s15_s2" / "stage15" / "fiora_g3_s15_best.pt"
EXPECTED_FG3_SHA256 = "3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85"
SMOKE_ROOT = WORK_DIR / "live_smoke_w29a"
OUT_JSON = RES_DIR / "live_smoke_w29a_summary.json"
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
    resume = "--resume" in sys.argv[1:]
    assert FG3_CKPT.is_file(), f"Missing Stage-1.5 FIORA-G3 checkpoint: {FG3_CKPT}"
    tdir_a = SMOKE_ROOT / "tree_a" / "A_noref" / "enveda_natural_products"
    tdir_st = SMOKE_ROOT / "tree_selftest" / "A_noref" / "enveda_natural_products"
    if not resume:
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
            "profile": "w20c_0501_mass_vnp_v2",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "parity_branch",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_parity_branch",
            "profile": "w20c_0501_mass_vnp_v2",
            "use_hide": True,
            "extra_sets": [],
        },
        {
            "name": "cand_w29a_r2r3_k1",
            "repo_root": ROOT,
            "tree_dir": tdir_a,
            "out_dir": tdir_a / "out_cand_w29a_r2r3_k1",
            "profile": "w29a_0508_w30a_fg3_r2r3_k1",
            "use_hide": True,
            "extra_sets": [f"fiora_g3_checkpoint={FG3_CKPT}"],
        },
        {
            "name": "kaggle_commit_selftest",
            "repo_root": ROOT,
            "tree_dir": tdir_st,
            "out_dir": tdir_st / "out_kaggle_commit_selftest",
            "profile": "w29a_0508_w30a_fg3_r2r3_k1",
            "use_hide": False,
            "kaggle_batch": True,
            "extra_sets": [f"fiora_g3_checkpoint={FG3_CKPT}"],
        },
    ]
    assert len(jobs) <= 5, "AGENTS.md CPU cap: <= 5 stage.py runs"

    results: dict[str, dict[str, Any]] = {}
    todo_jobs: list[dict[str, Any]] = []
    for j in jobs:
        rec_p = Path(j["out_dir"]) / "record.json"
        if resume and rec_p.is_file() and (Path(j["out_dir"]) / "ranked.parquet").is_file():
            rec_obj = json.loads(rec_p.read_text(encoding="utf-8"))
            el_s = float((rec_obj.get("timing_s") or {}).get("total", 0.0))
            results[j["name"]] = {
                "name": j["name"],
                "seconds": round(el_s, 2),
                "out_dir": Path(j["out_dir"]),
                "record": rec_obj,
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

    # 1. Exact 0.0 OFF parity vs main!
    off_par = FLS.compare_ranked_dirs(results["parity_main"]["out_dir"], results["parity_branch"]["out_dir"])
    assert off_par["all_equal"] and off_par["max_abs_diff"] == 0.0, f"OFF parity vs main failed: {off_par}"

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

    fg3_on = _rec_sub("cand_w29a_r2r3_k1", "fiora_g3")
    fv2_on = _rec_sub("cand_w29a_r2r3_k1", "fiora_v2")
    mv_on = _rec_sub("cand_w29a_r2r3_k1", "mass_vnp")
    fg3_st = _rec_sub("kaggle_commit_selftest", "fiora_g3")
    mv_st = _rec_sub("kaggle_commit_selftest", "mass_vnp")

    # 2. Verify live `w29a_0508_w30a_fg3_r2r3_k1` telemetry
    assert fg3_on.get("active") is True and fg3_on.get("routing") == "non_nak", f"Bad fiora_g3: {fg3_on}"
    assert fg3_on.get("checkpoint_sha256") == EXPECTED_FG3_SHA256, f"Bad fg3 sha256: {fg3_on}"
    assert fg3_on.get("metric") == "hybrid" and fg3_on.get("null_ce_policy") == "merge204060", f"Bad fg3 opts: {fg3_on}"
    assert fg3_on.get("n_non_nak_mols") == 1 and fg3_on.get("n_nak_excluded_mols") == 1, f"Bad non_nak counts: {fg3_on}"
    assert fg3_on.get("n_blended") == 1 and fg3_on.get("n_skipped_nak") == 1, f"Bad blend counts: {fg3_on}"
    assert abs(float(fg3_on.get("mean_std_ratio", 0.0)) - 1.0) < 1e-10, f"Bad stdR: {fg3_on}"
    assert float(fg3_on.get("max_abs_std_ratio_err", 1.0)) < 1e-10, f"Bad stdR err: {fg3_on}"
    assert float(fg3_on.get("prior_shrinkage_pct", 1.0)) == 0.0, f"Nonzero prior shrinkage: {fg3_on}"

    assert fv2_on.get("active") is True, f"Bad fiora_v2: {fv2_on}"
    assert mv_on.get("active") is True and mv_on.get("mode") == "v2_u3b2_c1_r2r3_t30_k25", f"Bad mv mode: {mv_on}"
    assert mv_on.get("u2_enabled") is True and mv_on.get("u3_b2_enabled") is True, f"Bad u3_b2 flags: {mv_on}"
    assert mv_on.get("c1_scorer_enabled") is True and mv_on.get("sufmax_enabled") is False, f"Bad c1/sufmax flags: {mv_on}"
    assert mv_on.get("rank1_locked_verified") is True and mv_on.get("allow_rank1") is False, f"Bad KEEP1 lock: {mv_on}"
    assert mv_on.get("inserted_r1") == 0 and mv_on.get("inserted_tail") == 0 and mv_on.get("n_r1_swaps") == 0, f"Bad r2r3 counts: {mv_on}"
    assert mv_on.get("n_rxns") == 277 and mv_on.get("n_tier2_parents") == 0, f"Bad U3 meta: {mv_on}"
    assert mv_on.get("n_mol_errors") == 0 and mv_on.get("fast_chem_available") is False, f"Bad errors/env: {mv_on}"
    ch = mv_on.get("c1_channel_health") or {}
    assert ch.get("n_s2") == 50 and ch.get("score_p2_finite") == 50, f"Bad C1 channel health: {ch}"

    # 3. Verify live KAGGLE_KERNEL_RUN_TYPE=Batch commit_selftest PASS!
    cs = mv_st.get("commit_selftest") or {}
    assert fg3_st.get("active") is True and fg3_st.get("n_blended") == 1 and fg3_st.get("n_skipped_nak") == 1, f"Bad selftest fg3: {fg3_st}"
    assert float(fg3_st.get("max_abs_std_ratio_err", 1.0)) < 1e-10, f"Bad selftest stdR err: {fg3_st}"
    assert mv_st.get("active") is True and mv_st.get("molecules_eligible") == 0, f"Expected 0 eligible mols: {mv_st}"
    assert mv_st.get("fast_chem_available") is False, f"Expected fast_chem=OFF: {mv_st}"
    assert cs.get("triggered") is True and cs.get("kaggle_run_type") == "Batch", f"Selftest did not trigger: {mv_st}"
    assert cs.get("u3_b2_enabled") is True and cs.get("c1_scorer_enabled") is True and cs.get("sufmax_enabled") is False, f"Bad selftest flags: {cs}"
    assert cs.get("n_rxns") == 277 and cs.get("n_tier2_parents") == 0, f"Bad selftest U3 meta: {cs}"
    assert cs.get("n_mol_errors") == 0 and cs.get("output_discarded_unchanged") is True, f"Selftest failed: {cs}"
    assert mv_st.get("total_inserted") == 0 and mv_st.get("molecules_inserted") == 0, f"Selftest mutated output: {mv_st}"

    mids_a = chosen_a["enveda_natural_products"]
    ans_map = ans_a["enveda_natural_products"]
    sc_off = FLS.score_ranked(results["parity_branch"]["out_dir"] / "ranked.parquet", ans_map, mids_a)
    sc_on = FLS.score_ranked(results["cand_w29a_r2r3_k1"]["out_dir"] / "ranked.parquet", ans_map, mids_a)

    rep = {
        "schema_version": "w29a_live_smoke_pure_rdkit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {"MASS_SPEC_DISABLE_FAST_CHEM": "1"},
        "fiora_g3_checkpoint": str(FG3_CKPT),
        "fiora_g3_sha256": EXPECTED_FG3_SHA256,
        "n_jobs": len(jobs),
        "chosen_mids_a_noref": mids_a,
        "chosen_mids_kaggle_selftest": chosen_st["enveda_natural_products"],
        "off_parity_w20c_vs_main": off_par,
        "scores_a_noref": {"w20c_0501_mass_vnp_v2": sc_off, "w29a_0508_w30a_fg3_r2r3_k1": sc_on},
        "cand_w29a_r2r3_k1_fiora_g3": fg3_on,
        "cand_w29a_r2r3_k1_fiora_v2": fv2_on,
        "cand_w29a_r2r3_k1_mass_vnp": mv_on,
        "kaggle_commit_selftest_fiora_g3": fg3_st,
        "kaggle_commit_selftest_mass_vnp": mv_st,
        "timings_s": {k: v["seconds"] for k, v in results.items()},
        "total_seconds": round(time.time() - t0, 2),
        "all_passed": True,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(
        f"ALL LIVE PURE-RDKIT SMOKES PASSED in {rep['total_seconds']:.1f}s! "
        f"(OFF parity max_diff=0.0, fiora_g3 blended=1/nak_excl=1 stdR=1.0, "
        f"mass_vnp v2_u3b2_c1_r2r3_t30_k25 rank1_locked=True n_rxns=277, commit_selftest PASS)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
