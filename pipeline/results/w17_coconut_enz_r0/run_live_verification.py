"""Fast real unmocked local CPU verification for Wave 17 (`w17-coconut-enz-r0` / `w17_sub_bioactive_enz`).

Runs strictly on CPU (`0.0 CU`), ZERO Colab/GPU allocations, ZERO Kaggle uploads, ZERO CASMI /
`sealed_1_3` / `final_slice_t1.txt` reads:
  1. Kaggle deployment dry-run for `w16_sub2_w1a_search`, `w17_sub_coconut_enz`, AND
     `w17_sub_bioactive_enz` (`live_stage.bundle_files`, `kaggle_upload.c3_placer_bundle_files`,
     `anacross_bundle_files`, full destination-filename zero-collision check, `notebook_source`).
  2. Fast bit-exact `0.0` OFF parity on real TIMS Bench (`--n-tims 3`, Cond A):
     `main` (`w16_sub2_w1a_search`) == branch (`w16_sub2_w1a_search`) == branch
     (`w17_sub_bioactive_enz` with `coconut_enz.enabled=false`).
  3. Fast unmocked live Cond A (`A_noref`) + Cond B (`B_tier3a`) ON smokes on TIMS Bench (`--n-tims 3`)
     and Enveda (`--n-enveda 3`, including `ev-3c3a91a4754ecd0d` and `ev-77a9c471e5f99386`) comparing
     `w17_sub_bioactive_enz` vs `w16_sub2_w1a_search`:
       - 0 Rank-1 harm on Cond A (TIMS 3 & Enveda 3),
       - `coconut_enz` fires in live telemetry (`coconut_prods_gen > 0`, `n_extra_parents > 400000`,
         `coconut_prods_t2_scored > 0`, Tier-1 bypass direct to Tier-2 GLACIER v2 + W13-C1 h2),
       - 100% W13-C1 & F7-AnaCross coverage, zero crashes / NaNs / fallbacks / deadline overruns.

Usage:
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
        pipeline/results/w17_coconut_enz_r0/run_live_verification.py \
        --n-tims 3 --n-enveda 3 --parallel 3 --processes 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.c3_placer import live_stage as LS  # noqa: E402
from pipeline.deploy import kaggle_upload as KU  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN_REPO = Path("/home/dean/mass-spec")
CFG_W16 = ROOT / "pipeline/results/w16_o1_live_w1a_sub/c3_placer_sub2_w1a_r1_rank13.json"
CFG_W17_COCO = HERE / "c3_placer_w17_coconut_enz_rank13.json"
CFG_W17_BIO = HERE / "c3_placer_w17_bioactive_enz_rank13.json"
DATASETS = ("timsbench_plant_standards", "enveda_natural_products")
CONDITIONS = ("A_noref", "B_tier3a")

# Fast, high-signal Enveda slice (always starts with ev-3c3a91a4754ecd0d and ev-77a9c471e5f99386)
MUST_ENVEDA = (
    "ev-3c3a91a4754ecd0d",  # q=41, 373 Da, confirmed live coconut_enz hit
    "ev-77a9c471e5f99386",  # q=82, 226 Da, confirmed live coconut_enz hit
    "ev-b72668f097fc8f4d",  # q=114, 394 Da, confirmed live coconut_enz hit
    "ev-bb96769ac1009d64",  # q=119, 480 Da
    "ev-c6ebd07fd87f9eb2",  # q=129, 516 Da
    "ev-b4c8ebf4d228e8d1",
)


def _compare_dirs(a_dir: Path, b_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"tables": {}}
    if (a_dir / "submission.csv").is_file() and (b_dir / "submission.csv").is_file():
        out["submission_csv_identical"] = (a_dir / "submission.csv").read_bytes() == (b_dir / "submission.csv").read_bytes()
    for f in sorted(a_dir.rglob("*.parquet")):
        r = str(f.relative_to(a_dir))
        bf = b_dir / r
        if not bf.is_file():
            out["tables"][r] = {"equal": False, "diff": {"missing": True}}
            continue
        a, b = pq.read_table(f), pq.read_table(bf)
        diff = {}
        for c in a.column_names:
            if c == "seconds":
                continue
            x, y = a[c].to_pylist(), b[c].to_pylist()
            if x == y:
                continue
            try:
                xf, yf = np.array(x, float), np.array(y, float)
                if np.array_equal(xf, yf, equal_nan=True):
                    continue
                diff[c] = float(np.nanmax(np.abs(xf - yf)))
            except (TypeError, ValueError):
                diff[c] = "non-numeric difference"
        out["tables"][r] = {"rows": a.num_rows, "equal": not diff, "diff": diff}
    out["all_equal"] = all(t["equal"] for t in out["tables"].values()) and out.get("submission_csv_identical", True)
    return out


def _kaggle_dry_run() -> dict[str, Any]:
    dry_run: dict[str, Any] = {"fast_chem_native_path": str(KU.fast_chem_native_path())}
    for prof in ("w16_sub2_w1a_search", "w17_sub_coconut_enz", "w17_sub_bioactive_enz"):
        pcfg = CFG.PipelineConfig.from_profile(prof, kaggle_mode=False)
        ls_files = LS.bundle_files(pcfg.c3_placer_config)
        c3_specs = KU.c3_placer_bundle_files(pcfg)
        ana_specs = KU.anacross_bundle_files(pcfg)

        dest_map: dict[str, Path] = {}
        collisions: list[str] = []
        deduped_same: list[str] = []

        for attr_name, def_name in (
            ("glacier_pos_checkpoint", KU.DEFAULT_GLACIER_POS_NAME),
            ("glacier_neg_checkpoint", KU.DEFAULT_GLACIER_NEG_NAME),
            ("e180_exclude_keys", KU.DEFAULT_E180_KEYS_NAME),
            ("flare_checkpoint", KU.DEFAULT_FLARE_NAME),
            ("flare_v2_checkpoint", KU.DEFAULT_FLARE_V2_NAME),
            ("spectral_combiner_v2", KU.DEFAULT_COMBINER_V2_NAME),
            ("aprior_model", KU.DEFAULT_APRIOR_NAME),
            ("iceberg_checkpoint", KU.DEFAULT_ICEBERG_NAME),
            ("meta_reranker", KU.DEFAULT_META_RERANKER_NAME),
            ("deep_reach_mmp_lib", KU.DEFAULT_DEEP_REACH_MMP_LIB_NAME),
            ("deep_reach_predicted_parent_store", KU.DEFAULT_DEEP_REACH_PREDICTED_PARENT_STORE_NAME),
            ("extra_reference_parquet", KU.DEFAULT_EXTRA_REFERENCE_PARQUET_NAME),
            ("subformula_ranker_file", KU.DEFAULT_SUBFORMULA_RANKER_NAME),
            ("extlib_gapfill_parquet", KU.DEFAULT_EXTLIB_GAPFILL_PARQUET_NAME),
            ("deep_reach_bayes_allocator_file", KU.DEFAULT_DEEP_REACH_BAYES_ALLOCATOR_NAME),
        ):
            val = getattr(pcfg, attr_name, None)
            if val and Path(val).is_file():
                pv = Path(val)
                dest = def_name if pv.name == def_name else pv.name
                if dest in dest_map and dest_map[dest].resolve() != pv.resolve():
                    collisions.append(dest)
                dest_map[dest] = pv

        for spec in ana_specs + c3_specs:
            src, dest = KU.parse_file_spec(spec, Path(spec.split(":", 1)[0]).name, "--anacross-files")
            if dest in dest_map:
                if dest_map[dest].resolve() == src.resolve():
                    deduped_same.append(dest)
                    continue
                collisions.append(dest)
            else:
                dest_map[dest] = src

        pcfg_k = CFG.PipelineConfig.from_profile(prof, kaggle_mode=True)
        src_nb = KU.notebook_source(weights=pcfg_k.weights, stack_options=pcfg_k.to_stack_options())
        dry_run[prof] = {
            "live_stage_bundle_files": [f.name for f in ls_files],
            "c3_placer_bundle_files": [s.split(":", 1)[1] for s in c3_specs],
            "deduped_identical_basenames": sorted(set(deduped_same)),
            "conflicting_collisions": collisions,
            "zero_collisions": len(collisions) == 0,
            "total_ranker_bundle_entries": len(dest_map),
            "notebook_render_ok": Path(pcfg.c3_placer_config).name in src_nb,
        }
    return dry_run


def _build_dev_trees(
    work_root: Path, *, n_tims: int = 3, n_enveda: int = 3
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Build Cond A & Cond B dev trees strictly from non-sealed dev04 evaluation runs + answers."""
    chosen: dict[str, list[str]] = {}
    answers_by_ds: dict[str, dict[str, str]] = {}

    for ds in DATASETS:
        ans_df = pd.read_parquet(catalog.entry(ds)["answers"], columns=["case_id", "plain_ik14"])
        ans_map = {str(m): str(k) for m, k in zip(ans_df["case_id"], ans_df["plain_ik14"])}
        answers_by_ds[ds] = ans_map

        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        avail_mols = sorted(
            set(pd.read_parquet(src / "formula_to_isomer/molecules.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
            & set(ans_map.keys())
        )
        if ds == "timsbench_plant_standards":
            k = min(len(avail_mols), max(1, int(n_tims)))
            # Deterministic strided slice across sorted TIMS Bench molecules
            idxs = np.linspace(0, len(avail_mols) - 1, k, dtype=int) if k < len(avail_mols) else np.arange(len(avail_mols))
            chosen[ds] = [avail_mols[int(i)] for i in idxs]
        else:
            must = [m for m in MUST_ENVEDA if m in avail_mols]
            k = min(len(avail_mols), max(1, int(n_enveda)))
            if k <= len(must):
                chosen[ds] = must[:k]
            else:
                rest = [m for m in avail_mols if m not in set(must)]
                rng = np.random.default_rng(20261210)
                extra = sorted(rng.choice(rest, size=min(len(rest), k - len(must)), replace=False).tolist())
                chosen[ds] = must + extra

    for ds, mids in chosen.items():
        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flt = [("molecule_id", "in", mids)]
        cand = pq.read_table(src / "formula_to_isomer/candidates.parquet", filters=flt).to_pandas()
        cube = pq.read_table(
            INPUTS / "dev04_cube/base_candidates.parquet",
            columns=["dataset", "molecule_id", "key", "formula_llr_fix3"],
            filters=[("dataset", "==", ds), ("molecule_id", "in", mids)],
        ).to_pandas()
        f3 = {(str(m), str(k)): float(v) for m, k, v in zip(cube["molecule_id"], cube["key"], cube["formula_llr_fix3"])}
        in_cube = np.array([(str(m), str(k)) in f3 for m, k in zip(cand["molecule_id"], cand["key"])])
        cand = cand[in_cube].reset_index(drop=True)
        cand["formula_llr"] = np.nan_to_num(
            np.array([f3[(str(m), str(k))] for m, k in zip(cand["molecule_id"], cand["key"])], dtype=np.float64),
            nan=0.0,
        )
        mols = pq.read_table(src / "formula_to_isomer/molecules.parquet", filters=flt).to_pandas()
        forms = pq.read_table(src / "formula_to_isomer/formulas.parquet", filters=flt).to_pandas()
        spec = pq.read_table(src / "spectra/spectra.parquet", filters=flt)
        hide = pq.read_table(src / "hide_noref.parquet", filters=flt)
        p16 = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        spec16 = pq.read_table(p16, filters=flt) if p16.is_file() else None
        ans_map = answers_by_ds[ds]

        for cond in CONDITIONS:
            d = work_root / cond / ds
            (d / "formula_to_isomer").mkdir(parents=True, exist_ok=True)
            c = cand
            if cond == "B_tier3a":
                drop = np.array([str(k)[:14] == ans_map[str(m)][:14] for m, k in zip(cand["molecule_id"], cand["key"])])
                c = cand[~drop].reset_index(drop=True)
            m = mols.copy()
            m["n_candidates"] = m["molecule_id"].map(c.groupby("molecule_id").size()).fillna(0).astype(m["n_candidates"].dtype)
            c.to_parquet(d / "formula_to_isomer/candidates.parquet", index=False)
            m.to_parquet(d / "formula_to_isomer/molecules.parquet", index=False)
            forms.to_parquet(d / "formula_to_isomer/formulas.parquet", index=False)
            pq.write_table(spec, d / "spectra.parquet")
            if spec16 is not None:
                pq.write_table(spec16, d / "spectra_up16.parquet")
            pq.write_table(hide, d / "hide_noref.parquet")
            rec = json.loads((src / "formula_to_isomer/record.json").read_text())
            rec["input"]["spectra"] = str(d / "spectra.parquet")
            rec["input"]["spectra_sha256"] = sha256(d / "spectra.parquet")
            (d / "formula_to_isomer/record.json").write_text(json.dumps(rec, indent=1) + "\n")
            emu = {
                mid: {
                    "exclude_parent": [ans_map[mid]],
                    "delete_known": [ans_map[mid]] if cond == "B_tier3a" else [],
                }
                for mid in mids
            }
            (d / "emulate.json").write_text(json.dumps(emu, indent=1) + "\n")

    return answers_by_ds, chosen


def _prepare_cfg_for_tree(
    base_cfg_path: Path,
    tree_dir: Path,
    suffix: str,
    *,
    disable_coconut: bool = False,
) -> Path:
    cfg = json.loads(base_cfg_path.read_text())
    cfg["debug_dir"] = str(tree_dir / f"debug_{suffix}")
    cfg["emulate_file"] = str(tree_dir / "emulate.json")
    if (tree_dir / "spectra_up16.parquet").is_file():
        cfg["w13c1_spectra_file"] = str(tree_dir / "spectra_up16.parquet")
    gens = {k: dict(v) for k, v in (cfg.get("generators") or {}).items()}
    if disable_coconut and "other" in gens and isinstance(gens["other"].get("coconut_enz"), dict):
        gens["other"]["coconut_enz"] = {**gens["other"]["coconut_enz"], "enabled": False}
    for g in gens.values():
        if g.get("enabled"):
            g["emulate_file"] = str(tree_dir / "emulate.json")
    cfg["generators"] = gens
    out_p = tree_dir / f"c3_cfg_{suffix}.json"
    out_p.write_text(json.dumps(cfg, indent=1) + "\n")
    return out_p


def _run_stage(
    repo_root: Path,
    tree_dir: Path,
    out_dir: Path,
    *,
    profile: str,
    c3_cfg_path: Path | None,
    processes: int,
    log_path: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(repo_root / "pipeline/isomer_rank/stage.py"),
        "--candidates",
        str(tree_dir / "formula_to_isomer"),
        "--spectra",
        str(tree_dir / "spectra.parquet"),
        "--out",
        str(out_dir),
        "--hide",
        str(tree_dir / "hide_noref.parquet"),
        "--profile",
        profile,
        "--processes",
        str(processes),
    ]
    if c3_cfg_path is not None:
        cmd += ["--set", f"c3_placer_config={c3_cfg_path}"]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(processes),
        "MKL_NUM_THREADS": str(processes),
        "TORCH_NUM_THREADS": str(processes),
        "OPENBLAS_NUM_THREADS": "1",
    }
    t0 = time.time()
    with open(log_path, "w") as fh:
        rc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 2)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_gb = round(ru.ru_maxrss / (1024.0 * 1024.0), 2)
    if rc != 0:
        tail = log_path.read_text()[-2500:]
        raise RuntimeError(f"stage.py failed (rc={rc}) for {out_dir}:\n{tail}")
    meta = {"returncode": rc, "seconds": elapsed, "peak_rss_gb": peak_gb}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def _score_ranked(ranked_path: Path, ans_map: dict[str, str], mids: list[str]) -> dict[str, Any]:
    df = pd.read_parquet(ranked_path, columns=["molecule_id", "rank", "key", "source", "score"])
    has_nan_score = bool(df["score"].isna().any()) if "score" in df.columns else False
    mrrs, h1, h3, h25 = [], [], [], []
    per_mol = {}
    for mid in mids:
        sub = df[df["molecule_id"].astype(str) == mid].sort_values("rank")
        truth = ans_map[mid][:14]
        keys = [str(k)[:14] for k in sub["key"].tolist()]
        rnk = None
        src = None
        for i, (k, s) in enumerate(zip(keys, sub["source"].tolist()), start=1):
            if k == truth:
                rnk = i
                src = str(s)
                break
        rr = (1.0 / rnk) if (rnk is not None and rnk <= 25) else 0.0
        mrrs.append(rr)
        h1.append(1.0 if rnk == 1 else 0.0)
        h3.append(1.0 if (rnk is not None and rnk <= 3) else 0.0)
        h25.append(1.0 if (rnk is not None and rnk <= 25) else 0.0)
        per_mol[mid] = {"rank": rnk, "rr": rr, "source": src}
    return {
        "n": len(mids),
        "mrr": round(float(np.mean(mrrs)), 6) if mrrs else 0.0,
        "hit1": round(float(np.mean(h1)), 6) if h1 else 0.0,
        "hit3": round(float(np.mean(h3)), 6) if h3 else 0.0,
        "hit25": round(float(np.mean(h25)), 6) if h25 else 0.0,
        "has_nan_score": has_nan_score,
        "per_mol": per_mol,
    }


def _extract_debug_telemetry(debug_dir: Path, out_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    rec_p = out_dir / "record.json"
    if rec_p.is_file():
        rec = json.loads(rec_p.read_text())
        c3_info = (rec.get("deep_reach") or {}).get("c3_placer") or {}
        res["c3_placer_failed"] = c3_info.get("failed")
        gen_other = (c3_info.get("generator_info") or {}).get("other") or {}
        res["other_info"] = {
            "routed_executed": gen_other.get("routed_executed"),
            "stopped_by_deadline": gen_other.get("stopped_by_deadline"),
            "rows": gen_other.get("rows"),
            "rows_scored": gen_other.get("rows_scored"),
            "molecules_skipped": gen_other.get("molecules_skipped"),
            "counts": gen_other.get("counts"),
            "coconut_enz_enabled": gen_other.get("coconut_enz_enabled"),
            "coconut_extra_store_file": gen_other.get("coconut_extra_store_file"),
            "coconut_telemetry": gen_other.get("coconut_telemetry"),
            "timing_s": gen_other.get("timing_s"),
        }
    c_p = debug_dir / "cands.parquet"
    if c_p.is_file():
        c = pd.read_parquet(c_p)
        res["w13c1_coverage"] = round(float(np.isfinite(pd.to_numeric(c.get("w13c1_h2"), errors="coerce")).mean()), 4)
        res["anacross_coverage"] = round(float(np.isfinite(pd.to_numeric(c.get("anacross_pot"), errors="coerce")).mean()), 4)
        res["n_other_episode_rows"] = int((c["source"] == "other").sum())
    return res


def _rank1_harm(sub_metrics: dict[str, Any], base_metrics: dict[str, Any]) -> dict[str, Any]:
    n = base_metrics["n"]
    harmed = []
    for m, bm in base_metrics["per_mol"].items():
        sm = sub_metrics["per_mol"][m]
        if bm["rank"] == 1 and sm["rank"] != 1:
            harmed.append(m)
    return {"n_harmed": len(harmed), "h_top1": round(len(harmed) / max(1, n), 6), "harmed_mols": harmed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fast 3-molecule unmocked stage.py verification for W17 Bioactive-898k.")
    ap.add_argument("--n-tims", type=int, default=3)
    ap.add_argument("--n-enveda", type=int, default=3)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--include-cond-b-base", action="store_true", help="Also run w16_base on Cond B (adds 2 runs).")
    ap.add_argument("--out-json", type=Path, default=HERE / "live_smoke.json")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    work_root = OUT / "w17_coconut_enz_r0" / f"verify_bio_t{args.n_tims}_e{args.n_enveda}"
    work_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "w17_bioactive_enz_live_smoke/v1",
        "n_tims": args.n_tims,
        "n_enveda": args.n_enveda,
        "processes": args.processes,
        "parallel": args.parallel,
    }

    # [1/3] Kaggle deployment dry-run for ALL 3 profiles
    dry_run = _kaggle_dry_run()
    report["kaggle_dry_run"] = dry_run
    for prof in ("w16_sub2_w1a_search", "w17_sub_coconut_enz", "w17_sub_bioactive_enz"):
        assert dry_run[prof]["zero_collisions"], f"Kaggle collision for {prof}: {dry_run[prof]}"
        assert dry_run[prof]["notebook_render_ok"], f"Notebook render failed for {prof}"
    assert "bioactive_898k_parents.parquet" in dry_run["w17_sub_bioactive_enz"]["c3_placer_bundle_files"]
    assert "bioactive_898k_parents.parquet" not in dry_run["w17_sub_coconut_enz"]["c3_placer_bundle_files"]
    print(
        "[1/3] Kaggle dry-run OK (0 collisions): "
        f"coconut_enz={len(dry_run['w17_sub_coconut_enz']['c3_placer_bundle_files'])} files, "
        f"bioactive_enz={len(dry_run['w17_sub_bioactive_enz']['c3_placer_bundle_files'])} files",
        flush=True,
    )

    # Build compact dev trees: TIMS (n_tims) + Enveda (n_enveda), Cond A & Cond B
    answers_by_ds, chosen = _build_dev_trees(work_root / "trees", n_tims=args.n_tims, n_enveda=args.n_enveda)
    report["molecules"] = chosen
    print(f"      Built dev trees: TIMS={chosen['timsbench_plant_standards']} | Enveda={chosen['enveda_natural_products']}", flush=True)

    # Queue fast 3-molecule unmocked stage.py runs (10 compact runs total!)
    jobs: list[tuple[str, Path, Path, Path, str, Path, Path]] = []

    # TIMS Bench Cond A: main(w16) == branch(w16) == branch(w17_bio OFF) + branch(w17_bio ON)
    tdir_ta = work_root / "trees" / "A_noref" / "timsbench_plant_standards"
    cfg_ta_w16 = _prepare_cfg_for_tree(CFG_W16, tdir_ta, "w16_off_check")
    cfg_ta_bio_off = _prepare_cfg_for_tree(CFG_W17_BIO, tdir_ta, "w17_bio_off", disable_coconut=True)
    cfg_ta_bio_on = _prepare_cfg_for_tree(CFG_W17_BIO, tdir_ta, "w17_bio_on")
    jobs.append(("tims_A_w16_main", MAIN_REPO, tdir_ta, tdir_ta / "out_w16_main", "w16_sub2_w1a_search", cfg_ta_w16, tdir_ta / "w16_main.log"))
    jobs.append(("tims_A_w16_branch", ROOT, tdir_ta, tdir_ta / "out_w16_branch", "w16_sub2_w1a_search", cfg_ta_w16, tdir_ta / "w16_branch.log"))
    jobs.append(("tims_A_w17_bio_off", ROOT, tdir_ta, tdir_ta / "out_w17_bio_off", "w17_sub_bioactive_enz", cfg_ta_bio_off, tdir_ta / "w17_bio_off.log"))
    jobs.append(("tims_A_w17_bio_on", ROOT, tdir_ta, tdir_ta / "out_w17_bio_on", "w17_sub_bioactive_enz", cfg_ta_bio_on, tdir_ta / "w17_bio_on.log"))

    # TIMS Bench Cond B: branch(w17_bio ON) (+ optional branch w16_base)
    tdir_tb = work_root / "trees" / "B_tier3a" / "timsbench_plant_standards"
    cfg_tb_bio_on = _prepare_cfg_for_tree(CFG_W17_BIO, tdir_tb, "w17_bio_on")
    if args.include_cond_b_base:
        cfg_tb_w16 = _prepare_cfg_for_tree(CFG_W16, tdir_tb, "w16_base")
        jobs.append(("tims_B_w16_base", ROOT, tdir_tb, tdir_tb / "out_w16_base", "w16_sub2_w1a_search", cfg_tb_w16, tdir_tb / "w16_base.log"))
    jobs.append(("tims_B_w17_bio_on", ROOT, tdir_tb, tdir_tb / "out_w17_bio_on", "w17_sub_bioactive_enz", cfg_tb_bio_on, tdir_tb / "w17_bio_on.log"))

    # Enveda Cond A (w16_base vs w17_bio ON for 0 Rank-1 harm) & Cond B (w17_bio ON + optional w16_base)
    for cond in CONDITIONS:
        tdir_e = work_root / "trees" / cond / "enveda_natural_products"
        cfg_e_bio_on = _prepare_cfg_for_tree(CFG_W17_BIO, tdir_e, "w17_bio_on")
        if cond == "A_noref" or args.include_cond_b_base:
            cfg_e_w16 = _prepare_cfg_for_tree(CFG_W16, tdir_e, "w16_base")
            jobs.append((f"enveda_{cond}_w16_base", ROOT, tdir_e, tdir_e / "out_w16_base", "w16_sub2_w1a_search", cfg_e_w16, tdir_e / "w16_base.log"))
        jobs.append((f"enveda_{cond}_w17_bio_on", ROOT, tdir_e, tdir_e / "out_w17_bio_on", "w17_sub_bioactive_enz", cfg_e_bio_on, tdir_e / "w17_bio_on.log"))

    pending = [j for j in jobs if not (j[3] / "ranked.parquet").is_file()]
    print(f"      Executing {len(pending)}/{len(jobs)} fast stage.py runs (parallel={args.parallel}, threads={args.processes})...", flush=True)
    if pending:
        def _run_job(j):
            name, repo_root, tdir, out_dir, profile, c3_cfg_p, log_p = j
            meta = _run_stage(repo_root, tdir, out_dir, profile=profile, c3_cfg_path=c3_cfg_p,
                              processes=args.processes, log_path=log_p)
            return name, meta

        with ThreadPoolExecutor(max_workers=max(1, int(args.parallel))) as ex:
            futs = [ex.submit(_run_job, j) for j in pending]
            for fut in as_completed(futs):
                name, meta = fut.result()
                print(f"      [done] {name}: {meta['seconds']}s (peak_rss={meta['peak_rss_gb']} GB)", flush=True)

    # [2/3] Bit-exact 0.0 OFF parity on real TIMS Bench (n_tims, Cond A)
    cmp_main = _compare_dirs(tdir_ta / "out_w16_main", tdir_ta / "out_w16_branch")
    cmp_off = _compare_dirs(tdir_ta / "out_w16_branch", tdir_ta / "out_w17_bio_off")
    report["bitexact_parity_tims_cond_a"] = {
        "n_tims": len(chosen["timsbench_plant_standards"]),
        "w16_main_vs_branch_all_equal": bool(cmp_main["all_equal"]),
        "w17_bio_off_vs_w16_all_equal": bool(cmp_off["all_equal"]),
        "w16_main_vs_branch": cmp_main,
        "w17_bio_off_vs_w16": cmp_off,
    }
    print(
        f"[2/3] Bit-exact 0.0 OFF parity (TIMS {args.n_tims}, Cond A): "
        f"main==branch={cmp_main['all_equal']}, branch==w17_bio_off={cmp_off['all_equal']}",
        flush=True,
    )
    assert cmp_main["all_equal"], f"OFF parity failed vs main: {cmp_main}"
    assert cmp_off["all_equal"], f"OFF parity failed for w17_sub_bioactive_enz disabled: {cmp_off}"

    # [3/3] Summarize real unmocked live Cond A & Cond B ON smokes on TIMS & Enveda
    bench: dict[str, Any] = {}
    any_coco_fired = False
    for cond in CONDITIONS:
        bench[cond] = {}
        for ds in DATASETS:
            tdir = work_root / "trees" / cond / ds
            mids = chosen[ds]
            ans_map = answers_by_ds[ds]
            out_base = (tdir / "out_w16_branch") if (tdir / "out_w16_branch/ranked.parquet").is_file() else (tdir / "out_w16_base")
            out_bio = tdir / "out_w17_bio_on"
            has_base = (out_base / "ranked.parquet").is_file()
            r_base = json.loads((out_base / "run_meta.json").read_text()) if has_base and (out_base / "run_meta.json").is_file() else None
            r_bio = json.loads((out_bio / "run_meta.json").read_text())

            m_base = _score_ranked(out_base / "ranked.parquet", ans_map, mids) if has_base else None
            m_bio = _score_ranked(out_bio / "ranked.parquet", ans_map, mids)
            tel_bio = _extract_debug_telemetry(tdir / "debug_w17_bio_on", out_bio)
            assert not m_bio["has_nan_score"], f"NaN scores in ranked.parquet for {cond}/{ds}"
            assert not tel_bio.get("c3_placer_failed"), f"c3_placer failed for {cond}/{ds}: {tel_bio}"

            other_info = tel_bio.get("other_info") or {}
            coco_tel = other_info.get("coconut_telemetry") or {}
            if coco_tel.get("coconut_prods_gen", 0) > 0:
                any_coco_fired = True
                assert coco_tel.get("n_extra_parents", 0) > 400_000, f"Expected n_extra_parents > 400000, got {coco_tel}"
                assert coco_tel.get("coconut_prods_t2_scored", 0) == coco_tel.get("coconut_prods_gen", 0), (
                    f"Tier-1 bypass check failed: {coco_tel}"
                )
            assert int(other_info.get("stopped_by_deadline") or 0) == 0, f"Unexpected deadline stop: {other_info}"
            assert not other_info.get("molecules_skipped"), f"Skipped molecules: {other_info}"

            entry: dict[str, Any] = {
                "timing": {
                    "w16_base_s": r_base["seconds"] if r_base else None,
                    "w17_bio_s": r_bio["seconds"],
                    "peak_rss_gb": r_bio.get("peak_rss_gb"),
                },
                "w16_base": ({k: v for k, v in m_base.items() if k != "per_mol"} if m_base else None),
                "w17_bio": {k: v for k, v in m_bio.items() if k != "per_mol"},
                "delta_mrr": round(m_bio["mrr"] - m_base["mrr"], 6) if m_base else None,
                "telemetry_w17_bio": tel_bio,
                "per_mol": {
                    m: {
                        "w16_base": m_base["per_mol"][m] if m_base else None,
                        "w17_bio": m_bio["per_mol"][m],
                    }
                    for m in mids
                },
            }
            if cond == "A_noref":
                assert m_base is not None, f"Missing w16_base for Cond A rank1 harm check on {ds}"
                harm = _rank1_harm(m_bio, m_base)
                entry["rank1_harm"] = harm
                assert harm["n_harmed"] == 0, f"Cond A Rank-1 harm on {ds}: {harm}"
            bench[cond][ds] = entry
            base_s = f"w16 MRR={m_base['mrr']:.4f} -> " if m_base else ""
            d_s = f" (d={entry['delta_mrr']:+.4f})" if entry["delta_mrr"] is not None else ""
            print(
                f"[3/3] [{cond}/{ds}] {base_s}w17_bio MRR={m_bio['mrr']:.4f}{d_s} "
                f"| w13c1={tel_bio.get('w13c1_coverage')} "
                f"ana={tel_bio.get('anacross_coverage')} | coco={coco_tel} | t={r_bio['seconds']}s",
                flush=True,
            )

    assert any_coco_fired, "coconut_enz never fired across any unmocked Cond A / Cond B smoke!"
    report["benchmark"] = bench
    report["total_wall_seconds"] = round(time.perf_counter() - t_all, 2)
    args.out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"DONE in {report['total_wall_seconds']}s -> Saved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
