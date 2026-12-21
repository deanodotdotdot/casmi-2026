"""Run our full live pipelines (`w18_c2a_full16_lse` 0.500 & `w18c_grand3_lse_dreams_idf`) on Colab GPU.

Executes the exact production code from `deanodotdotdot/mass-spec-pipeline-code-w18c-sub2-grand3`
against the exact production datasets from `deanodotdotdot/mass-spec-*`, sharing stages 1-3
(`spectra`, `formula`, `formula_rank`, `formula_to_isomer`) and using `extra_hides` to output
`raw`, `twins`, and `noref` modes cleanly in a single GPU pass per profile.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ORIG = Path("/content/orig/ours")
EVAL_ROOT = Path("/content/eval_sets")
CODE_DIR = Path("/content/our_code")
OUT_ROOT = Path("/content/preds/ours")
WORK_ROOT = Path("/content/work_ours")


def log(msg: str) -> None:
    print(f"[run_ours {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack_our_code() -> None:
    src_root = ORIG / "mass-spec-pipeline-code-w18c-sub2-grand3"
    if not (CODE_DIR / "pipeline" / "run.py").is_file():
        CODE_DIR.mkdir(parents=True, exist_ok=True)
        cz = src_root / "code.zip"
        if cz.is_file():
            with zipfile.ZipFile(cz) as zf:
                zf.extractall(CODE_DIR)
            log(f"Unpacked {cz} -> {CODE_DIR}")
        elif (src_root / "code" / "pipeline" / "run.py").is_file():
            shutil.copytree(src_root / "code", CODE_DIR, dirs_exist_ok=True)
            log(f"Copied already-unzipped {src_root / 'code'} -> {CODE_DIR}")
        elif (src_root / "pipeline" / "run.py").is_file():
            shutil.copytree(src_root, CODE_DIR, dirs_exist_ok=True)
            log(f"Copied already-unzipped {src_root} -> {CODE_DIR}")
        else:
            raise FileNotFoundError(f"Cannot locate pipeline/run.py under {src_root}: {list(src_root.iterdir())}")
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    # Set fast_chem native .so if present
    fc = ORIG / "mass-spec-ranker-w18c-sub2-grand3" / "_fast_chem_native.so"
    if fc.is_file():
        os.environ["MASS_SPEC_FAST_CHEM_SO"] = str(fc)


def resolve_our_assets() -> dict[str, Path]:
    rank_dir = ORIG / "mass-spec-ranker-w18c-sub2-grand3"
    idx_dir = ORIG / "mass-spec-isomer-index"
    ref_dir = ORIG / "mass-spec-reference-spectra"
    ana_dir = ORIG / "mass-spec-analogue-structures"
    obt_dir = ORIG / "mass-spec-coconut-obtainable"

    # Build clean specialist directories expected by stage.py
    sp_dir = WORK_ROOT / "assets" / "specialist"
    sp_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("monotone_hgbr.json", "monotone_hgbr.joblib", "monotone_logistic.json", "specialist.record.json"):
        src = rank_dir / fn
        if src.is_file() and not (sp_dir / fn).exists():
            os.symlink(src, sp_dir / fn)

    sh_dir = WORK_ROOT / "assets" / "shift_specialist"
    sh_dir.mkdir(parents=True, exist_ok=True)
    for src_fn, dst_fn in (
        ("shift_monotone_hgbr.json", "monotone_hgbr.json"),
        ("shift_monotone_logistic.json", "monotone_logistic.json"),
        ("shift_specialist.record.json", "specialist.record.json"),
    ):
        src = rank_dir / src_fn
        if src.is_file() and not (sh_dir / dst_fn).exists():
            os.symlink(src, sh_dir / dst_fn)

    # DreaMS-Ana v2 staged dir (config.json expects sibling files in same directory)
    da_dir = WORK_ROOT / "assets" / "dreams_ana"
    da_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        "dreams_ana_v2_config.json",
        "dreams_ana_v2_index_694k.npz",
        "embedding_model.ckpt",
        "ms2deepscore_v4.pt",
        "ms2ds_v4_settings.json",
    ):
        src = rank_dir / fn
        if src.is_file() and not (da_dir / fn).exists():
            os.symlink(src, da_dir / fn)

    # Multi-checkpoint ens4 ranker directory
    r4_dir = WORK_ROOT / "assets" / "ranker_ens4"
    r4_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "sim67.pt", "final30B.pt"):
        src = rank_dir / fn
        assert src.is_file(), f"Missing ranker checkpoint {src}"
        if not (r4_dir / fn).exists():
            os.symlink(src, r4_dir / fn)

    assets = {
        "index": idx_dir,
        "reference": ref_dir,
        "ranker_dir": r4_dir,
        "rank_dir": rank_dir,
        "obtainable": obt_dir / "coconut_obtainable.parquet",
        "structures": ana_dir / "structures.parquet" if (ana_dir / "structures.parquet").is_file() else None,
        "np_scores": next(iter(ana_dir.glob("np_scores.parquet")), None),
        "index_np_score": next(iter(idx_dir.glob("index_np_score.npy")), None)
        or next(iter(ana_dir.glob("index_np_score.npy")), None),
        "sp_dir": sp_dir,
        "sh_dir": sh_dir,
        "da_cfg": da_dir / "dreams_ana_v2_config.json",
    }
    return assets


def build_profile_options(profile_name: str, assets: dict[str, Path]) -> tuple[str, dict]:
    """Load profile JSON from our unpacked code and remap $INPUTS / $ROOT paths to Colab asset paths."""
    prof_path = CODE_DIR / "pipeline" / "profiles" / f"{profile_name}.json"
    prof = json.loads(prof_path.read_text())
    opts = dict(prof["options"])
    rd = assets["rank_dir"]

    # Remap file-path options to downloaded Kaggle dataset files
    remap = {
        "glacier_pos_checkpoint": rd / "s3_arm3_v2.pt",
        "glacier_neg_checkpoint": rd / "s3_neg_v2.pt",
        "flare_checkpoint": rd / "flare_v1_last.pt",
        "flare_v2_checkpoint": rd / "flare_v2_ema.pt",
        "iceberg_checkpoint": rd / "iceberg_timstof_inten_best.pt",
        "spectral_combiner_v2": rd / "combiner_v2.json",
        "e180_exclude_keys": rd / "e180_only_keys.npy",
        "deep_reach_mmp_lib": rd / "coconut_mmp_lib.json",
        "deep_reach_specialist_dir": assets["sp_dir"],
        "deep_reach_shift_specialist_dir": assets["sh_dir"],
        "deep_reach_predicted_parent_store": rd / "coconut_glacier_parents.parquet",
        "extra_reference_parquet": rd / "metasci_clean.parquet",
        "subformula_ranker_file": rd / "w13c1_subformula_v2_last.pt",
        "anacross_checkpoints": [str(rd / "anacross_seed1.pt"), str(rd / "anacross_seed2.pt")],
        "anacross_ref_structs": rd / "ref_structs_v1.parquet",
        "anacross_ref_meta": rd / "ref_meta.npz",
        "dreams_ana_config": assets["da_cfg"],
        "idf_modcos_tables": rd / "idf_tables.npz",
    }
    for k, v in remap.items():
        if k in opts and opts[k] is not None:
            opts[k] = v if isinstance(v, list) else str(v)

    weights_name = opts.pop("weights")
    return weights_name, opts


def build_complete_hide_noref(
    ds_name: str,
    eval_dir: Path,
    ref_dir: Path,
    metasci_parquet: Path,
    out_path: Path,
) -> Path:
    """Build complete hide_noref parquet covering BOTH main reference AND extra metasci_clean.parquet."""
    gt = pd.read_parquet(eval_dir / "ground_truth.parquet")
    # Map molecule_id -> set of eval keys
    mol_keys: dict[str, set[str]] = {}
    for mid, grp in gt.groupby("molecule_id", sort=False):
        ks: set[str] = set()
        for col in ("metric_key", "plain_ik14", "accepted_keys_csv"):
            if col in grp.columns:
                for v in grp[col].dropna():
                    for p in str(v).split(","):
                        p = p.strip()
                        if p:
                            ks.add(p)
        mol_keys[str(mid)] = ks

    parts: list[pd.DataFrame] = []
    # 1. Existing prebuilt hide_noref.parquet (exact canonical repo hide for main reference)
    pre = eval_dir / "hide_noref.parquet"
    if pre.is_file():
        parts.append(pd.read_parquet(pre, columns=["molecule_id", "observation_key"]))
    else:
        # Build directly from reference keys.npy + spectrum_key.npy + spectrum_observation_key.npy (for MetaSci!)
        ref_keys = np.load(ref_dir / "keys.npy", allow_pickle=True)
        spec_key = np.load(ref_dir / "spectrum_key.npy")
        spec_obs = np.load(ref_dir / "spectrum_observation_key.npy", allow_pickle=True)
        def _dec(v) -> str:
            return v.decode("ascii") if isinstance(v, (bytes, np.bytes_)) else str(v)
        all_ks = set().union(*mol_keys.values()) if mol_keys else set()
        key_to_obs: dict[str, list[str]] = {}
        hit_kidx = {i: _dec(k) for i, k in enumerate(ref_keys) if _dec(k) in all_ks}
        if hit_kidx:
            hit_set = set(hit_kidx.keys())
            for si, ki in enumerate(spec_key):
                if int(ki) in hit_set:
                    key_to_obs.setdefault(hit_kidx[int(ki)], []).append(_dec(spec_obs[si]))
            rows = []
            for mid, ks in mol_keys.items():
                for k in ks:
                    for obs in key_to_obs.get(k, ()):
                        rows.append((mid, obs))
            if rows:
                parts.append(pd.DataFrame(rows, columns=["molecule_id", "observation_key"]))

    # 2. Also hide any exact-key matches in metasci_clean.parquet (`extra_reference_parquet`)
    if metasci_parquet.is_file():
        mc = pd.read_parquet(metasci_parquet, columns=["inchikey14", "observation_key"])
        mc_map: dict[str, list[str]] = {}
        for ik, obs in zip(mc["inchikey14"].astype(str), mc["observation_key"].astype(str)):
            mc_map.setdefault(ik, []).append(obs)
        rows = []
        for mid, ks in mol_keys.items():
            for k in ks:
                for obs in mc_map.get(k, ()):
                    rows.append((mid, obs))
        if rows:
            parts.append(pd.DataFrame(rows, columns=["molecule_id", "observation_key"]))

    if parts:
        comb = pd.concat(parts, ignore_index=True).drop_duplicates()
    else:
        comb = pd.DataFrame({"molecule_id": pd.Series(dtype=str), "observation_key": pd.Series(dtype=str)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comb.to_parquet(out_path, index=False)
    return out_path


def export_submission_and_diag(
    ranked_dir: Path,
    cand_dir: Path,
    eval_dir: Path,
    out_dir: Path,
) -> dict:
    """Convert our stage output `ranked.parquet` into exact competition `submission.csv` + rich diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(eval_dir / "sample_submission.csv", dtype=str)
    sample_ids = sample["molecule_id"].tolist()

    ranked = pq.read_table(ranked_dir / "ranked.parquet").to_pandas()
    mols_df = pq.read_table(ranked_dir / "molecules.parquet").to_pandas()
    rec = json.loads((ranked_dir / "record.json").read_text())

    # Build exact Top-25 submission CSV matching sample_ids order
    top25_map: dict[str, str] = {}
    for mid, grp in ranked.groupby("molecule_id", sort=False):
        g = grp.sort_values("rank").head(25)
        smis = [str(s) for s in g["smiles"].tolist() if isinstance(s, str) and s.strip()]
        # deduplicate while preserving order
        seen = set()
        uniq = []
        for s in smis:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        if uniq:
            top25_map[str(mid)] = ";".join(uniq[:25])

    sub_rows = [{"molecule_id": mid, "smiles": top25_map.get(mid, "C")} for mid in sample_ids]
    pd.DataFrame(sub_rows).to_csv(out_dir / "submission.csv", index=False)

    # Save top-50 ranked diagnostics + molecules table + record.json
    keep_cols = [
        c
        for c in (
            "molecule_id",
            "rank",
            "key",
            "smiles",
            "formula",
            "formula_rank",
            "score",
            "prior",
            "spectral",
            "simulated",
            "library",
            "promoted",
            "in_coconut",
            "in_taxonomy",
            "pmid_count",
            "patent_count",
            "origin",
            "source",
        )
        if c in ranked.columns
    ]
    ranked_top = ranked[ranked["rank"] <= 50][keep_cols].reset_index(drop=True)
    ranked_top.to_parquet(out_dir / "ranked_top50.parquet", index=False)
    mols_df.to_parquet(out_dir / "molecules.parquet", index=False)
    (out_dir / "record.json").write_text(json.dumps(rec, indent=2) + "\n")

    # Compute candidate pool & shortlist & top-25 recall diagnostics against ground_truth
    gt = pd.read_parquet(eval_dir / "ground_truth.parquet")
    mol_gt_keys: dict[str, set[str]] = {}
    mol_gt_form: dict[str, set[str]] = {}
    for mid, grp in gt.groupby("molecule_id", sort=False):
        ks: set[str] = set()
        for col in ("metric_key", "plain_ik14", "accepted_keys_csv"):
            if col in grp.columns:
                for v in grp[col].dropna():
                    for p in str(v).split(","):
                        p = p.strip()
                        if p:
                            ks.add(p)
        mol_gt_keys[str(mid)] = ks
        if "formula" in grp.columns:
            mol_gt_form[str(mid)] = set(grp["formula"].dropna().astype(str))

    cand_tbl = pq.read_table(cand_dir / "candidates.parquet", columns=["molecule_id", "key", "formula_rank"]).to_pandas()
    cand_keys_by_mol = cand_tbl.groupby("molecule_id")["key"].apply(set).to_dict()
    rank_by_mol: dict[str, dict[str, int]] = {}
    prom_by_mol: dict[str, bool] = {}
    for mid, grp in ranked.groupby("molecule_id", sort=False):
        rank_by_mol[str(mid)] = dict(zip(grp["key"].astype(str), grp["rank"].astype(int)))
        prom_by_mol[str(mid)] = bool(grp["promoted"].any()) if "promoted" in grp.columns else False

    in_pool = 0
    in_ranked = 0
    in_top25 = 0
    in_top1 = 0
    n_prom = 0
    mrr_sum = 0.0
    for mid in sample_ids:
        ks = mol_gt_keys.get(mid, set())
        if cand_keys_by_mol.get(mid, set()) & ks:
            in_pool += 1
        rmap = rank_by_mol.get(mid, {})
        hits = [rmap[k] for k in ks if k in rmap]
        if hits:
            best = min(hits)
            in_ranked += 1
            if best <= 25:
                in_top25 += 1
                mrr_sum += 1.0 / best
            if best == 1:
                in_top1 += 1
        if prom_by_mol.get(mid, False):
            n_prom += 1

    n = len(sample_ids)
    diag = {
        "n_molecules": n,
        "quick_mrr25_by_key": round(mrr_sum / max(1, n), 6),
        "hit1_by_key": round(in_top1 / max(1, n), 6),
        "hit25_by_key": round(in_top25 / max(1, n), 6),
        "in_cand_pool_count": in_pool,
        "in_ranked_count": in_ranked,
        "in_top25_count": in_top25,
        "n_promoted": n_prom,
        "timing_s": rec.get("timing_s", {}),
    }
    (out_dir / "diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    return diag


def run_dataset(
    ds_name: str,
    profiles: list[str],
    modes: list[str],
    assets: dict[str, Path],
    processes: int,
) -> None:
    from pipeline import config as CFG
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.formula_to_isomer.index import KEYS_FILE
    from pipeline.isomer_rank import stage as isomer_rank
    from pipeline.spectra import stage as spectra_step

    eval_dir = EVAL_ROOT / ds_name
    test_pq = eval_dir / "test.parquet"
    assert test_pq.is_file(), f"Missing {test_pq}"

    # Check if all requested (profile, mode) already done
    all_done = all((OUT_ROOT / p / f"{ds_name}__{m}" / "submission.csv").is_file() for p in profiles for m in modes)
    if all_done:
        log(f"Skipping {ds_name}: all requested profiles/modes already complete")
        return

    t_ds = time.time()
    work_ds = WORK_ROOT / ds_name
    work_ds.mkdir(parents=True, exist_ok=True)

    # Stages 1-3 (shared across w18_c2a_full16_lse and w18c_grand3_lse_dreams_idf — identical formula/isomer opts!)
    weights0, opts0 = build_profile_options(profiles[0], assets)
    pcfg0 = CFG.PipelineConfig(weights=weights0, **opts0).validate()
    f_kw = pcfg0.to_formula_kwargs()
    fr_kw = pcfg0.to_formula_rank_kwargs()
    iso_kw = pcfg0.to_isomer_kwargs()
    if assets["index_np_score"] is not None:
        iso_kw["index_np_score"] = assets["index_np_score"]

    cleaned = work_ds / "spectra"
    if not (work_ds / "formula_to_isomer" / "record.json").is_file():
        log(f"[{ds_name}] Stage 0-3: spectra -> formula -> formula_rank -> formula_to_isomer...")
        spectra_step.run(test_pq, cleaned, "raw", log=log)
        formula.run(cleaned, work_ds / "formula", processes=processes, log=log, **f_kw)
        formula_rank.run(
            work_ds / "formula", cleaned, work_ds / "formula_rank",
            restrict_to=assets["index"] / KEYS_FILE, processes=processes, log=log, **fr_kw,
        )
        formula_to_isomer.run(
            work_ds / "formula_rank", work_ds / "formula_to_isomer",
            index=assets["index"], log=log, **iso_kw,
        )
        log(f"[{ds_name}] Stages 0-3 complete in {time.time() - t_ds:.1f}s")
    else:
        log(f"[{ds_name}] Reusing cached stages 0-3 in {work_ds}")
    fr_dir = OUT_ROOT / "_shared_stages" / ds_name
    fr_dir.mkdir(parents=True, exist_ok=True)
    for pf in (work_ds / "formula_rank").glob("*.parquet"):
        if not (fr_dir / pf.name).is_file():
            shutil.copy2(pf, fr_dir / pf.name)

    # Build complete hide_noref parquet (main reference + metasci_clean.parquet)
    hide_noref_full = build_complete_hide_noref(
        ds_name, eval_dir, assets["reference"], assets["rank_dir"] / "metasci_clean.parquet", work_ds / "hide_noref_full.parquet"
    )
    hide_twins = eval_dir / "hide_twins.parquet"
    if not hide_twins.is_file():
        hide_twins = None

    # Shared GLACIER v2 pos/neg caches across profiles for this dataset
    sim_cache_dir = work_ds / "sim_cache"
    (sim_cache_dir / "pos").mkdir(parents=True, exist_ok=True)
    (sim_cache_dir / "neg").mkdir(parents=True, exist_ok=True)

    for prof_name in profiles:
        need_modes = [m for m in modes if not (OUT_ROOT / prof_name / f"{ds_name}__{m}" / "submission.csv").is_file()]
        if not need_modes:
            log(f"[{ds_name} | {prof_name}] already complete")
            continue

        t_p = time.time()
        w_name, opts = build_profile_options(prof_name, assets)
        opts["glacier_pos_cache"] = str(sim_cache_dir / "pos")
        opts["glacier_neg_cache"] = str(sim_cache_dir / "neg")
        opts["glacier_batch_size"] = 128
        pcfg = CFG.PipelineConfig(weights=w_name, **opts).validate()
        ir_kw = {k: v for k, v in pcfg.to_stage_kwargs().items() if k != "weights"}
        if assets["obtainable"] is not None:
            ir_kw["obtainable"] = assets["obtainable"]
        if assets["structures"] is not None:
            ir_kw["structures"] = assets["structures"]
        if assets["np_scores"] is not None:
            ir_kw["np_scores"] = assets["np_scores"]

        # Map each mode -> hide spec
        def _hide_spec(m: str):
            if m == "raw":
                return None
            if m == "noref":
                return hide_noref_full
            if m == "twins":
                return hide_twins if hide_twins is not None else None
            raise ValueError(f"Unknown mode: {m}")

        stage_base = work_ds / f"stage_{prof_name}"
        if stage_base.exists():
            shutil.rmtree(stage_base)
        stage_base.mkdir(parents=True, exist_ok=True)

        primary_m = need_modes[0]
        extra_hides = {m: (_hide_spec(m), stage_base / m) for m in need_modes[1:]}
        log(f"[{ds_name} | {prof_name}] Running isomer_rank primary={primary_m} extra={list(extra_hides.keys())}...")
        isomer_rank.run(
            work_ds / "formula_to_isomer",
            cleaned,
            stage_base / primary_m,
            reference=assets["reference"],
            hide=_hide_spec(primary_m),
            extra_hides=extra_hides or None,
            weights=w_name,
            ranker=assets["ranker_dir"],
            threads=processes,
            processes=processes,
            simulation_cache=sim_cache_dir,
            log=log,
            **ir_kw,
        )

        for m in need_modes:
            dst = OUT_ROOT / prof_name / f"{ds_name}__{m}"
            diag = export_submission_and_diag(stage_base / m, work_ds / "formula_to_isomer", eval_dir, dst)
            log(
                f"[{ds_name} | {prof_name} | {m}] DONE in {time.time()-t_p:.1f}s | "
                f"MRR@25(key)={diag['quick_mrr25_by_key']:.4f} Hit@1={diag['hit1_by_key']:.4f} "
                f"Hit@25={diag['hit25_by_key']:.4f} pool={diag['in_cand_pool_count']}/{diag['n_molecules']} "
                f"prom={diag['n_promoted']}"
            )
        # Clean stage intermediate parquets to keep SSD tidy (keep sim_cache & formula_to_isomer)
        shutil.rmtree(stage_base, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="", help="Comma-separated eval bundle names")
    ap.add_argument("--dataset-modes", default="", help="Per-dataset modes, e.g. casmi2022:raw+noref,pubnp_dev04:noref")
    ap.add_argument(
        "--profiles",
        default="w18_c2a_full16_lse,w18c_grand3_lse_dreams_idf",
        help="Comma-separated our pipeline profiles",
    )
    ap.add_argument("--modes", default="raw,noref,twins", help="Comma-separated modes per dataset")
    ap.add_argument("--processes", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()

    unpack_our_code()
    assets = resolve_our_assets()
    profiles = [x.strip() for x in args.profiles.split(",") if x.strip()]
    if args.dataset_modes:
        for item in [x.strip() for x in args.dataset_modes.split(",") if x.strip()]:
            ds, mstr = item.split(":", 1)
            run_dataset(ds.strip(), profiles, [m.strip() for m in mstr.split("+") if m.strip()], assets, args.processes)
    else:
        modes = [x.strip() for x in args.modes.split(",") if x.strip()]
        datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
        for ds in datasets:
            run_dataset(ds, profiles, modes, assets, args.processes)
    log("RUN_OURS_ALL_DONE")


if __name__ == "__main__":
    main()
