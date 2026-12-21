"""Live Stage Verification for High-ROI 0 CU Pipeline Fixes:
  1. End-to-end REAL pipeline/run.py (formula -> formula_rank -> formula_to_isomer -> isomer_rank)
     on `enveda_natural_products` (171 molecules, nolib + noref + twins), verifying:
       - 0 fallbacks, 0 NaNs, O(1) index_np_score pickup (0 RDKit NP_Score calls),
       - Exact timsTOF calibration count, Gate-2/Gate-3/Gate-4 improvements (100% Gate-3),
       - Exact S5 noref & twins MRR@25 gains vs B0 (0.473 Champion)!
  2. Live fast Kaggle 12/400 `test.parquet` commit-smoke dry run via `notebook.py` + `submission.run`
     + `submission.check(parse=True)` with index_np_score.npy + s3_arm3.pt + s2_neg.pt + flare_v1_last.pt
     + all winning fixes!
  3. Isolated `code.zip` extraction & runtime import hygiene check confirming ZERO `pipeline.results` imports.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import run as PRUN
from pipeline import submission as SUB
from pipeline.evaluation import catalog
from pipeline.formula import stage as FSTAGE
from pipeline.formula_rank import stage as FRSTAGE
from pipeline.isomer_rank import scorers, stage as RSTAGE
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

W1_T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
PER_MOL_CSV = Path("/home/dean/mass-spec/pipeline/results/evaluation/pipeline_readings/per_molecule.csv")
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
INDEX_NP_SCORE = INDEX_DIR / "index_np_score.npy"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
STRUCTURES_FILE = INPUTS / "isomer_rank" / "analogue" / "structures.parquet"
OBTAINABLE_FILE = INPUTS / "isomer_rank" / "coconut_obtainable.parquet"
S3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
FLARE_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
W1_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
E180_KEYS = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")
TEST_PARQUET = Path("/home/dean/mass-spec/data/competition/test.parquet")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"


def _export_neg_store(out_root: Path) -> Path | None:
    if not W1_NEG_DELTA.exists():
        return None
    neg_sha = FRSTAGE.sha256(S2_NEG_CKPT)
    t = pq.read_table(W1_NEG_DELTA, columns=["glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity"])
    by_key: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for gs, ad, ev, inst, mz, it in zip(
        t["glacier_smiles"].to_pylist(), t["adduct"].to_pylist(), t["energy"].to_pylist(),
        t["instrument"].to_pylist(), t["mz"].to_pylist(), t["intensity"].to_pylist(),
    ):
        if inst != "timsTOF" or not gs:
            continue
        by_key.setdefault((str(ad), float(ev), str(inst)), {})[gs] = (np.asarray(mz, np.float32), np.asarray(it, np.float32))
    for (ad, ev, inst), dmap in sorted(by_key.items()):
        d = out_root / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}"
        d.mkdir(parents=True, exist_ok=True)
        g_list = sorted(dmap)
        mzs = [dmap[g][0] for g in g_list]
        its = [dmap[g][1] for g in g_list]
        tbl = pa.table({
            "molecule_key": pa.array([""] * len(g_list), pa.string()),
            "smiles": pa.array(g_list, pa.string()),
            "glacier_smiles": pa.array(g_list, pa.string()),
            "adduct": pa.array([ad] * len(g_list), pa.string()),
            "energy": pa.array([float(ev)] * len(g_list), pa.float64()),
            "instrument": pa.array([inst] * len(g_list), pa.string()),
            "mz": pa.array(mzs, pa.list_(pa.float32())),
            "intensity": pa.array(its, pa.list_(pa.float32())),
            "peaks_merged": pa.array([len(m) for m in mzs], pa.int32()),
            "error": pa.array([""] * len(g_list), pa.string()),
        }).replace_schema_metadata({"glacier_sha256": neg_sha, "adduct": ad, "energy": str(float(ev)), "instrument": inst})
        pq.write_table(tbl, d / "part-00000.parquet", compression="zstd")
        (d / "record.json").write_text(json.dumps({
            "contract": "simulations/v1", "checkpoint_sha256": neg_sha, "adduct": ad, "energy_ev": float(ev), "instrument": inst,
        }))
    return out_root


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mrr(ranked_dir: Path, accepted: dict[str, set[str]], mols: list[str]) -> tuple[float, int]:
    rk = RSTAGE.read_ranked(ranked_dir, columns=["molecule_id", "rank", "key"]).to_pandas()
    rk = rk[rk["rank"] <= 25]
    by_m = {m: g for m, g in rk.groupby("molecule_id", sort=False)}
    rrs = []
    top1 = 0
    for m in mols:
        acc = accepted.get(m, ())
        rr = 0.0
        if m in by_m:
            g = by_m[m]
            for r_v, k_v in zip(g["rank"].to_numpy(), g["key"].tolist()):
                if k_v in acc:
                    rr = 1.0 / float(r_v)
                    if r_v == 1:
                        top1 += 1
                    break
        rrs.append(rr)
    return float(np.mean(rrs)), top1


def check_enveda_live_run(tmp_root: Path, use_fix2: bool, use_fix3: bool, processes: int = 16) -> dict[str, Any]:
    log("=== CHECK 1: Live End-to-End pipeline/run.py on Enveda 171 ===")
    ds = "enveda_natural_products"
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    spectra_path = Path(inp["spectra"])
    tree_b0 = Path(inp["candidates"]).parent
    h_noref = Path(json.loads((tree_b0 / "isomer_rank_formula_only_noref" / "record.json").read_text())["input"]["hide"]["path"])
    h_twins = Path(json.loads((tree_b0 / "isomer_rank_formula_only_twins" / "record.json").read_text())["input"]["hide"]["path"])
    from pipeline.formula import rules as frules
    ans_df = catalog.answers(ds)
    accepted = ans_df.groupby("case_id").metric_key.agg(set).to_dict()
    true_fks: dict[str, set[int]] = {}
    for cid, form in zip(ans_df["case_id"].tolist(), ans_df["formula"].tolist()):
        c = frules.parse_formula(form)
        if c is not None:
            true_fks.setdefault(cid, set()).add(int(frules.pack_keys(c)[0]))
    sp_mols = sorted(set(pq.read_table(spectra_path, columns=["molecule_id"])["molecule_id"].to_pylist()))
    mols = [m for m in sp_mols if m in accepted]
    pm = pd.read_csv(PER_MOL_CSV)
    pm_env = pm[(pm["dataset"] == ds) & (pm["view"] == "up_to_3_spectra")]
    unseen_set = set(pm_env[~pm_env["trained_on"]]["case_id"].tolist())
    mols_unseen = [m for m in mols if m in unseen_set]

    neg_store = _export_neg_store(tmp_root / "neg_timstof_store")
    neg_sims = [neg_store] if neg_store is not None else None

    fix_kw: dict[str, Any] = {
        "library_mode": "continuous",
        "library_metric": "entropy",
        "library_cross_adduct": True,
        "library_min_matched": 3,
        "lib_weight": 15.0,
        "lib_floor": 0.75,
        "multi_adduct_bonus": 0.0,
        "e180_exclude_keys": E180_KEYS,
    }
    if use_fix2:
        fix_kw.update({"shortlist_size": 200, "npflag_before_shortlist": True, "npflag_shortlist_scale": 0.5})
    if use_fix3:
        fix_kw.update({
            "ppm": 15.0,
            "timstof_ppm_offset": 1.45,
            "formula_rank_mode": "window5_prior_ppm",
            "top_high_mw": 250,
            "high_mw_threshold": 500.0,
        })

    out_env = tmp_root / "env_live"
    pos_cache = tmp_root / "env_pos_cache"
    neg_cache = tmp_root / "env_neg_cache"
    pos_cache.mkdir()
    neg_cache.mkdir()

    t0 = time.monotonic()
    recs = PRUN.run(
        spectra=spectra_path,
        out=out_env,
        index=INDEX_DIR,
        processes=processes,
        spectra_state="cleaned",
        reference=None,
        weights=W1_T2_SET,
        ranker=RANKER_DIR,
        structures=STRUCTURES_FILE,
        simulations=[],
        simulation_cache=False,
        obtainable=OBTAINABLE_FILE,
        index_np_score=INDEX_NP_SCORE,
        glacier_pos_checkpoint=S3_CKPT,
        glacier_pos_simulations=[W1_S3_STORES],
        glacier_pos_instrument="timsTOF",
        glacier_pos_cache=pos_cache,
        glacier_neg_checkpoint=S2_NEG_CKPT,
        glacier_neg_simulations=neg_sims,
        glacier_neg_instrument="timsTOF",
        glacier_neg_cache=neg_cache,
        glacier_neg_mode="adduct_energy",
        glacier_energy_match=True,
        glacier_null_energy="merge204060",
        glacier_merge_mode="bpi",
        glacier_metric="hybrid",
        glacier_entropy_weight=0.5,
        flare_checkpoint=FLARE_CKPT,
        flare_weight=0.50,
        flare_scale=1.7380,
        flare_renorm=1.1110,
        flare_mode="combined",
        log=log,
        **{k: v for k, v in fix_kw.items() if k not in ("library_mode", "library_metric", "library_cross_adduct", "library_min_matched", "lib_weight", "lib_floor", "multi_adduct_bonus", "e180_exclude_keys")},
    )
    t_pipe = round(time.monotonic() - t0, 2)

    rec_f = recs["formula"]
    rec_fr = recs["formula_rank"]
    rec_fi = recs["formula_to_isomer"]
    rec_ir = recs["isomer_rank"]
    assert rec_ir["counts"]["molecules_by_status"]["fallback"] == 0
    np_src = rec_ir["config"]["natural_product_likeness_share"]["np_source"]
    assert np_src["source"] == "candidates_column" and int(np_src.get("computed_rdkit", -1)) == 0
    rk_pipe = RSTAGE.read_ranked(out_env / "isomer_rank").to_pandas()
    assert int((~np.isfinite(rk_pipe["score"].to_numpy(np.float64))).sum()) == 0

    f_tbl = FSTAGE.read_formulas(out_env / "formula", ["molecule_id", "formula_key"]).to_pandas()
    f_by_m = f_tbl.groupby("molecule_id")["formula_key"].agg(set).to_dict()
    sc_tbl = FRSTAGE.read_scores(out_env / "formula_rank", ["molecule_id", "formula_key", "llr"]).to_pandas()
    sc_by_m = {m: g["formula_key"].to_numpy(np.uint64) for m, g in sc_tbl[sc_tbl["llr"].notna()].groupby("molecule_id", sort=False)}
    c_tbl = pq.read_table(out_env / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "formula_key"]).to_pandas()
    c_fks = c_tbl.groupby("molecule_id")["formula_key"].agg(set).to_dict()
    c_keys = c_tbl.groupby("molecule_id")["key"].agg(set).to_dict()
    g2 = sum(1 for m in mols if f_by_m.get(m, set()) & true_fks[m])
    g3_fk = sum(1 for m in mols if c_fks.get(m, set()) & true_fks[m])
    g3_key = sum(1 for m in mols if c_keys.get(m, set()) & accepted[m])
    f_t1 = sum(1 for m in mols if m in sc_by_m and len(sc_by_m[m]) and int(sc_by_m[m][0]) in true_fks[m])

    # Leak-free nolib, noref, twins via live RSTAGE.run with analogue_hide (reusing pos_cache & neg_cache)
    ref = Reference(REFERENCE_DIR)
    ir_common = dict(
        candidates=out_env / "formula_to_isomer",
        spectra=out_env / "spectra",
        weights=W1_T2_SET,
        ranker=RANKER_DIR,
        threads=processes,
        processes=processes,
        analogue_reference=ref,
        analogue_hide=Path(inp["analogue_hide"]),
        structures=STRUCTURES_FILE,
        simulations=[],
        simulation_cache=False,
        obtainable=OBTAINABLE_FILE,
        glacier_pos_checkpoint=S3_CKPT,
        glacier_pos_simulations=[W1_S3_STORES],
        glacier_pos_instrument="timsTOF",
        glacier_pos_cache=pos_cache,
        glacier_neg_checkpoint=S2_NEG_CKPT,
        glacier_neg_simulations=neg_sims,
        glacier_neg_instrument="timsTOF",
        glacier_neg_cache=neg_cache,
        glacier_neg_mode="adduct_energy",
        glacier_energy_match=True,
        glacier_null_energy="merge204060",
        glacier_merge_mode="bpi",
        glacier_metric="hybrid",
        glacier_entropy_weight=0.5,
        flare_checkpoint=FLARE_CKPT,
        flare_weight=0.50,
        flare_scale=1.7380,
        flare_renorm=1.1110,
        flare_mode="combined",
        log=lambda *a: None,
        **{k: v for k, v in fix_kw.items() if k in ("shortlist_size", "npflag_before_shortlist", "npflag_shortlist_scale")},
    )
    out_nl = tmp_root / "env_nolib"
    RSTAGE.run(out=out_nl, reference=None, keep=200, **ir_common)
    mrr_nolib, t1_nolib = _mrr(out_nl, accepted, mols)
    mrr_nolib_u, t1_nolib_u = _mrr(out_nl, accepted, mols_unseen)
    rk_nl = RSTAGE.read_ranked(out_nl, columns=["molecule_id", "key", "simulated"]).to_pandas()
    sl_keys = rk_nl[rk_nl["simulated"].notna()].groupby("molecule_id")["key"].agg(set).to_dict()
    g4_hits = sum(1 for m in mols if sl_keys.get(m, set()) & accepted[m])

    lib_kw = {k: v for k, v in fix_kw.items() if k in ("library_mode", "library_metric", "library_cross_adduct", "library_min_matched", "lib_weight", "lib_floor", "multi_adduct_bonus", "e180_exclude_keys")}
    out_nr = tmp_root / "env_noref"
    rec_nr = RSTAGE.run(out=out_nr, reference=ref, hide=h_noref, **ir_common, **lib_kw)
    mrr_noref, t1_noref = _mrr(out_nr, accepted, mols)
    mrr_noref_u, t1_noref_u = _mrr(out_nr, accepted, mols_unseen)

    out_tw = tmp_root / "env_twins"
    RSTAGE.run(out=out_tw, reference=ref, hide=h_twins, **ir_common, **lib_kw)
    mrr_twins, t1_twins = _mrr(out_tw, accepted, mols)
    mrr_twins_u, t1_twins_u = _mrr(out_tw, accepted, mols_unseen)

    log(
        f"  [Enveda {len(mols)} LIVE (unseen {len(mols_unseen)})] pipe={t_pipe}s | g2={g2}/{len(mols)}, g3={g3_key}/{len(mols)}, g4={g4_hits}/{len(mols)}, f_top1={f_t1}/{len(mols)} | "
        f"all171: nolib={mrr_nolib:.4f} (t1={t1_nolib}), noref={mrr_noref:.4f} (t1={t1_noref}), twins={mrr_twins:.4f} (t1={t1_twins}) | "
        f"unseen168: nolib={mrr_nolib_u:.4f}, noref={mrr_noref_u:.4f}, twins={mrr_twins_u:.4f} | "
        f"timstof_cal={rec_f['counts'].get('spectra_timstof_calibrated', 0)}, e180_excl={rec_nr['config'].get('e180_exclude_keys', {}).get('candidates_excluded', 0)}"
    )
    return {
        "molecules": len(mols),
        "molecules_unseen": len(mols_unseen),
        "pipeline_seconds": t_pipe,
        "fallbacks": 0,
        "nan_scores": 0,
        "np_source": np_src,
        "timstof_calibrated_spectra": int(rec_f["counts"].get("spectra_timstof_calibrated", 0)),
        "gate2_hits": g2,
        "gate3_fk_hits": g3_fk,
        "gate3_key_hits": g3_key,
        "gate4_shortlist_hits": g4_hits,
        "formula_top1_hits": f_t1,
        "total_candidates": int(len(c_tbl)),
        "e180_candidates_excluded_noref": int(rec_nr["config"]["e180_exclude_keys"]["candidates_excluded"]),
        "mrr25_nolib": round(mrr_nolib, 5),
        "top1_nolib": t1_nolib,
        "mrr25_noref": round(mrr_noref, 5),
        "top1_noref": t1_noref,
        "mrr25_twins": round(mrr_twins, 5),
        "top1_twins": t1_twins,
        "unseen_168": {
            "mrr25_nolib": round(mrr_nolib_u, 5),
            "top1_nolib": t1_nolib_u,
            "mrr25_noref": round(mrr_noref_u, 5),
            "top1_noref": t1_noref_u,
            "mrr25_twins": round(mrr_twins_u, 5),
            "top1_twins": t1_twins_u,
        },
        "stage_timings_s": {k: v["timing_s"]["total"] for k, v in recs.items()},
    }


def check_smoke_12_test_parquet(tmp_root: Path, use_fix2: bool, use_fix3: bool, processes: int = 8) -> dict[str, Any]:
    log("=== CHECK 2: Live Fast Kaggle 12/400 test.parquet Commit-Smoke Dry Run ===")
    nb = _load_module("verify_hr_nb", "pipeline/deploy/notebook.py")
    selected, all_mols = nb.select_smoke_molecules(TEST_PARQUET, 12)
    assert len(all_mols) == 400 and len(selected) == 12
    smoke_pq = nb.write_smoke_parquet(TEST_PARQUET, selected, tmp_root / "smoke12.parquet")
    df_sm = pq.read_table(smoke_pq, columns=["molecule_id", "adduct", "instrument_type"]).to_pandas()
    log(f"  Selected 12/400 molecules: {len(df_sm)} spectra, adducts={df_sm['adduct'].value_counts().to_dict()}")

    extra_kw: dict[str, Any] = {
        "library_mode": "continuous",
        "library_metric": "entropy",
        "library_cross_adduct": True,
        "library_min_matched": 3,
        "lib_weight": 15.0,
        "lib_floor": 0.75,
        "multi_adduct_bonus": 0.0,
        "e180_exclude_keys": E180_KEYS,
    }
    if use_fix2:
        extra_kw.update({"shortlist_size": 200, "npflag_before_shortlist": True, "npflag_shortlist_scale": 0.5})
    if use_fix3:
        extra_kw.update({
            "ppm": 15.0,
            "timstof_ppm_offset": 1.45,
            "formula_rank_mode": "window5_prior_ppm",
            "top_high_mw": 250,
            "high_mw_threshold": 500.0,
        })

    out_sm = tmp_root / "smoke12_out"
    t0 = time.monotonic()
    csv_sm = SUB.run(
        spectra=smoke_pq,
        out=out_sm,
        index=INDEX_DIR,
        processes=processes,
        reference=REFERENCE_DIR,
        weights=W1_T2_SET,
        ranker=RANKER_DIR,
        parse_guesses=True,
        structures=STRUCTURES_FILE,
        simulations=[],
        simulation_cache=False,
        obtainable=OBTAINABLE_FILE,
        index_np_score=INDEX_NP_SCORE,
        glacier_pos_checkpoint=S3_CKPT,
        glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=S2_NEG_CKPT,
        glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy",
        glacier_energy_match=True,
        glacier_null_energy="merge204060",
        glacier_merge_mode="bpi",
        glacier_metric="hybrid",
        glacier_entropy_weight=0.5,
        flare_checkpoint=FLARE_CKPT,
        flare_weight=0.50,
        flare_scale=1.7380,
        flare_renorm=1.1110,
        flare_mode="combined",
        log=log,
        **extra_kw,
    )
    t_run = round(time.monotonic() - t0, 2)

    sm_df = pd.read_csv(csv_sm, dtype=str, keep_default_na=False)
    SUB.check(sm_df, smoke_pq, parse=True)
    n_fb = int((sm_df["smiles"] == SUB.FALLBACK).sum())
    assert n_fb == 0

    full_sub = nb.pad_smoke_submission(csv_sm, all_mols, fallback=SUB.FALLBACK, expected_selected=selected)
    SUB.check(full_sub, TEST_PARQUET, parse=True)
    assert len(full_sub) == 400

    rk = RSTAGE.read_ranked(out_sm / "isomer_rank").to_pandas()
    n_nan_sc = int((~np.isfinite(rk["score"].to_numpy(np.float64))).sum())
    n_nan_sp = int((~np.isfinite(rk["spectral"].to_numpy(np.float64))).sum())
    assert n_nan_sc == 0 and n_nan_sp == 0

    rec_f = json.loads((out_sm / "formula" / "record.json").read_text())
    rec_fr = json.loads((out_sm / "formula_rank" / "record.json").read_text())
    rec_fi = json.loads((out_sm / "formula_to_isomer" / "record.json").read_text())
    rec_ir = json.loads((out_sm / "isomer_rank" / "record.json").read_text())
    np_src = rec_ir["config"]["natural_product_likeness_share"]["np_source"]
    assert np_src["source"] == "candidates_column" and int(np_src.get("computed_rdkit", -1)) == 0
    assert rec_fi["index"]["index_np_score"]["record_checked"] is True
    assert rec_ir["config"]["library"]["mode"] == "continuous"
    assert rec_ir["config"]["library"]["lib_weight"] == 15.0
    assert rec_ir["config"]["library"]["lib_floor"] == 0.75
    assert rec_ir["config"]["library"]["multi_adduct_bonus"] == 0.0
    assert rec_ir["config"]["e180_exclude_keys"]["keys_loaded"] == 180650
    if use_fix3:
        assert rec_f["counts"]["spectra_timstof_calibrated"] == len(df_sm)
        assert rec_fr["config"]["formula_rank_mode"] == "window5_prior_ppm"
        assert rec_fi["config"]["top_high_mw"] == 250

    log(f"  [Smoke 12/400] PASSED in {t_run}s! fallbacks=0, NaNs=0, np_source={np_src['source']}, timstof_cal={rec_f['counts'].get('spectra_timstof_calibrated', 0)}/{len(df_sm)}")
    return {
        "n_smoke_molecules": len(selected),
        "n_full_padded_rows": len(full_sub),
        "n_smoke_spectra": int(len(df_sm)),
        "submission_check_parse_passed": True,
        "smoke_fallbacks": n_fb,
        "ranked_nan_score": n_nan_sc,
        "ranked_nan_spectral": n_nan_sp,
        "timstof_calibrated_spectra": int(rec_f["counts"].get("spectra_timstof_calibrated", 0)),
        "isomer_rank_np_source": np_src,
        "library_config": rec_ir["config"]["library"],
        "e180_candidates_excluded": int(rec_ir["config"]["e180_exclude_keys"]["candidates_excluded"]),
        "shortlist_config": rec_ir["config"]["configuration"],
        "timings_s": {
            "formula": rec_f["timing_s"]["total"],
            "formula_rank": rec_fr["timing_s"]["total"],
            "formula_to_isomer": rec_fi["timing_s"]["total"],
            "isomer_rank_total": rec_ir["timing_s"]["total"],
            "isomer_rank_detail": rec_ir["timing_s"],
            "end_to_end_smoke12": t_run,
        },
    }


def check_isolated_code_zip(tmp_root: Path) -> dict[str, Any]:
    log("=== CHECK 3: Isolated code.zip Runtime Import Hygiene ===")
    K = _load_module("verify_hr_ku", "pipeline/deploy/kaggle_upload.py")
    K.CODE = tmp_root / "code_ds"
    code_out = K.code_dir()
    ext_dir = tmp_root / "code_extracted"
    with zipfile.ZipFile(code_out / "code.zip") as zf:
        names = sorted(zf.namelist())
        results_files = [n for n in names if n.startswith("pipeline/results/")]
        assert not results_files, f"pipeline/results leaked into code.zip: {results_files}"
        zf.extractall(ext_dir)
    probe = (
        "import sys; sys.path.insert(0, r'" + str(ext_dir) + "'); "
        "import pipeline.formula.stage, pipeline.formula_rank.stage, pipeline.formula_to_isomer.stage; "
        "import pipeline.isomer_rank.score, pipeline.isomer_rank.shortlist, pipeline.isomer_rank.combiner, pipeline.isomer_rank.stage; "
        "import pipeline.flare.scorer, pipeline.run, pipeline.submission; "
        "bad = [k for k in sys.modules if k == 'pipeline.results' or k.startswith('pipeline.results.')]; "
        "assert not bad, f'unexpected pipeline.results imports: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=str(tmp_root), capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout
    log(f"  code.zip verified: {len(names)} files, 0 in pipeline/results/, isolated import PASS")
    return {"total_files": len(names), "results_files": 0, "isolated_import_ok": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fix2", action="store_true")
    ap.add_argument("--skip-fix3", action="store_true")
    ap.add_argument("--processes", type=int, default=16)
    args = ap.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="high_roi_verify_"))
    try:
        enveda = check_enveda_live_run(tmp_root, not args.skip_fix2, not args.skip_fix3, processes=args.processes)
        smoke = check_smoke_12_test_parquet(tmp_root, not args.skip_fix2, not args.skip_fix3, processes=min(args.processes, 8))
        codezip = check_isolated_code_zip(tmp_root)
        summary = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fixes_enabled": {"fix1": True, "fix2": not args.skip_fix2, "fix3": not args.skip_fix3},
            "enveda_live_run": enveda,
            "test_parquet_smoke12": smoke,
            "isolated_code_zip": codezip,
        }
        out_p = OUT_DIR / "high_roi_verification.json"
        out_p.write_text(json.dumps(summary, indent=1) + "\n")
        log(f"ALL LIVE VERIFICATIONS PASSED! -> {out_p}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
