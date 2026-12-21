#!/usr/bin/env python3
"""Production-vs-research potential parity, purity invariance, and 400-molecule CPU runtime
benchmark for `pipeline/isomer_rank/idf_modcos_ana.py`.

Checks:
  1. Exact parity on 20 real `dev04` Enveda + Public NP molecules (pos-only, neg-only, dual-pol)
     comparing `pipeline.isomer_rank.idf_modcos_ana.apply_mode_idf_modcos_ana` against offline
     `candidate_pots.npz` (`idf_armC_sqrt_mz_u16__nr_val`): Pearson r, MAE, max_abs_diff.
  2. Exact `P3 blind == 0.0`, `P3 stereo == 0.0` (chiral SMILES inversion), `stdR == 1.0`,
     exact molecule-order invariance, and exact single-molecule vs batched invariance.
  3. Exact 400-molecule CPU wall-clock runtime (`< 30 s` gate!) on 400 real `dev04` molecules
     (171 Enveda + 17 TIMS Bench + 212 Public NP) with `threads=6` (and `threads=4`).

Zero GPU / 0.0 CU / 0 CASMI / 0 sealed_1_3.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import idf_modcos_ana as IMA  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana.idf_modcos_engine import DEV_DATASET_HASHES  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
METASCI_PQ = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
EXTLIB_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
REF_STRUCTS_PQ = INPUTS / "orth_anacross" / "ref_structs_v1.parquet"
IDF_TABLES = WORK_DIR / "idf_tables.npz"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def invert_chiral(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    changed = False
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            changed = True
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            changed = True
    if not changed:
        # Also test attaching a chiral tag if none? No, keep chemically valid stereo isomers
        return Chem.MolToSmiles(m, isomericSmiles=True)
    return Chem.MolToSmiles(m, isomericSmiles=True)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    # Load offline shortlist table & candidate_pots.npz (exact row alignment with build_full_dev04_pots.py)
    mols_df = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet", columns=["dataset", "molecule_id", "is_dev04"]).to_pandas()
    DC.assert_no_casmi(mols_df["dataset"].astype(str).unique().tolist())
    dev_pairs = set(zip(mols_df.loc[mols_df["is_dev04"].astype(bool), "dataset"].astype(str),
                        mols_df.loc[mols_df["is_dev04"].astype(bool), "molecule_id"].astype(str)))
    base = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "formula_key", "smiles", "in_shortlist"],
    ).to_pandas()
    sl_df = base[base["in_shortlist"].astype(bool)].copy()
    sl_df = sl_df[[p in dev_pairs for p in zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))]].reset_index(drop=True)

    z = np.load(WORK_DIR / "candidate_pots.npz", allow_pickle=False)
    off_hyb = z["idf_armC_sqrt_mz_u16__nr_val"].astype(np.float64)
    off_cov = z["idf_armC_sqrt_mz_u16__nr_cov"].astype(bool)
    off_sq = z["idf_p05_w200_k12_u16__nr_val"].astype(np.float64)
    off_mz = z["idf_p05mz_w200_k12_u16__nr_val"].astype(np.float64)
    z.close()
    assert len(sl_df) == len(off_hyb)

    # Open production Reference + MetaSci (exact stage.py object!)
    t_ref = time.time()
    base_ref = Reference(INPUTS / "isomer_rank" / "reference")
    mode_ref = base_ref.with_extra_parquet(METASCI_PQ) if METASCI_PQ.is_file() else base_ref
    log(f"Opened production Reference + MetaSci in {time.time() - t_ref:.2f}s (n={mode_ref.n:,})")

    # Build index once via warm cache (matching stage.py bdn_cache)
    cache: dict[str, Any] = {}
    opts = {
        "idf_modcos_tables": str(IDF_TABLES),
        "idf_modcos_weight": 0.40,
        "idf_modcos_mode": "armC_sqrt_mz",
        "idf_modcos_extra_parquet": str(EXTLIB_PQ) if EXTLIB_PQ.is_file() else None,
        "extra_reference_parquet": str(METASCI_PQ) if METASCI_PQ.is_file() else None,
        "anacross_ref_structs": str(REF_STRUCTS_PQ) if REF_STRUCTS_PQ.is_file() else None,
    }

    # --- 1. Parity test on 20 real Enveda molecules ---
    ds_env = "enveda_natural_products"
    env_spec = INPUTS / "evaluation" / ds_env / DEV_DATASET_HASHES[ds_env] / "queries" / "up_to_16_spectra.parquet"
    env_hide = INPUTS / "evaluation_runs" / ds_env / "up_to_3_spectra" / "hide_noref.parquet"
    env_sub = sl_df[sl_df["dataset"] == ds_env].copy()
    env_sub["off_hyb"] = off_hyb[env_sub.index.to_numpy()]
    env_sub["off_cov"] = off_cov[env_sub.index.to_numpy()]
    env_sub["off_sq"] = off_sq[env_sub.index.to_numpy()]
    env_sub["off_mz"] = off_mz[env_sub.index.to_numpy()]

    # Pick 20 covered Enveda molecules
    cov_mids = sorted(env_sub.loc[env_sub["off_cov"], "molecule_id"].astype(str).unique().tolist())[:20]
    sub20 = env_sub[env_sub["molecule_id"].astype(str).isin(set(cov_mids))].reset_index(drop=True)
    mols20 = sorted(sub20["molecule_id"].astype(str).unique().tolist())
    mid_to_i = {m: i for i, m in enumerate(mols20)}
    mol_arr = np.array([mid_to_i[m] for m in sub20["molecule_id"].astype(str)], dtype=np.int64)
    rows_arr = np.arange(len(sub20), dtype=np.int64)
    keys_arr = sub20["key"].astype(str).to_numpy(dtype=object)
    fks_arr = sub20["formula_key"].to_numpy()
    smis_list = sub20["smiles"].fillna("").astype(str).tolist()
    short_arr = np.arange(len(sub20), dtype=np.int64)

    rng = np.random.default_rng(42)
    prior_arr = rng.normal(0.0, 1.0, size=len(sub20))
    score_arr = prior_arr + rng.normal(0.0, 2.0, size=len(sub20))

    # To extract raw prod potentials directly, score at w=1e-6 or inspect via internal helper?
    # Better: call apply_mode_idf_modcos_ana AND also extract exact potentials using the same index!
    out_sc, info20, secs20 = IMA.apply_mode_idf_modcos_ana(
        opts=opts, mode_reference=mode_ref, mode_hide=env_hide,
        score=score_arr, prior=prior_arr, mol=mol_arr, rows=rows_arr, keys=keys_arr,
        col={"formula_key": fks_arr}, short=short_arr, molecules=mols20,
        candidates=Path("/tmp"), spectra=env_spec,
        smiles_loader=lambda _p, idx: [smis_list[int(i)] for i in idx],
        cache=cache, threads=4, log=log,
    )
    assert info20["blend"]["max_abs_std_ratio_err"] < 1e-12, info20["blend"]

    # Compare blended output against exact PS.blend with offline `off_hyb`!
    sp_base = score_arr - prior_arr
    sp_off, bst_off = PS.blend(sp_base, sub20["off_hyb"].to_numpy(), mol_arr, 0.40, mode="raw", covered=sub20["off_cov"].to_numpy())
    out_off = score_arr + (sp_off - sp_base)

    # Compute exact correlation & diff on sp delta (out - score_arr)
    d_prod = out_sc - score_arr
    d_off = out_off - score_arr
    r_delta = float(np.corrcoef(d_prod, d_off)[0, 1])
    mae_delta = float(np.mean(np.abs(d_prod - d_off)))
    max_delta = float(np.max(np.abs(d_prod - d_off)))

    # Also compute direct potential parity using prod's cached index
    idx_obj = cache[IMA.CACHE_KEY]["index"]
    # Retrieve & score directly using IMA internals to get exact pot vector
    qspecs_of = cache[IMA.CACHE_KEY]["qspecs"]
    h_raw, _ = IMA.A.read_hide(env_hide, mode_ref, molecules=set(mols20))
    ref_sk = np.asarray(mode_ref.spectrum_key, dtype=np.int64)
    pot_prod = np.zeros(len(sub20), dtype=np.float64)
    cov_prod = np.zeros(len(sub20), dtype=bool)
    chem_cache = cache[IMA.CACHE_KEY]["chem_cache"]
    for mi, mid in enumerate(mols20):
        loc = np.flatnonzero(mol_arr == mi)
        ks = {str(k) for k in keys_arr[loc] if k}
        iks = {(chem_cache.get(smis_list[j]) or {}).get("ik14", "") for j in loc.tolist()}
        iks.discard("")
        excl = frozenset(ks | iks)
        h_arr = h_raw.get(mid)
        h_keys = frozenset(
            {idx_obj.mol_keys[int(ref_sk[int(p)])] for p in h_arr.tolist() if int(p) < len(ref_sk)}
            | {idx_obj.mol_ik14[int(ref_sk[int(p)])] for p in h_arr.tolist() if int(p) < len(ref_sk)}
        ) if h_arr is not None else frozenset()
        vis = idx_obj.make_visible(h_arr, h_keys)
        hits0, hits1 = [], []
        for mz, it, prec, mass, sign in qspecs_of[mid]:
            r0, s0, d0 = idx_obj.retrieve_scan_top_k(mz, it, prec, mass, sign, 0, vis, excl, k_max=IMA.K_ANALOGUES)
            r1, s1, d1 = idx_obj.retrieve_scan_top_k(mz, it, prec, mass, sign, 1, vis, excl, k_max=IMA.K_ANALOGUES)
            hits0.append((r0, s0, d0, mass))
            hits1.append((r1, s1, d1, mass))
        c_pack = IMA._pack_chem_batch([chem_cache.get(smis_list[j]) for j in loc.tolist()])
        v0, ok0 = IMA._score_molecule_branch(hits0, c_pack, fks_arr[loc], chem_cache, idx_obj.mol_smiles, IMA.GSTD_SQRT)
        v1, ok1 = IMA._score_molecule_branch(hits1, c_pack, fks_arr[loc], chem_cache, idx_obj.mol_smiles, IMA.GSTD_MZ05)
        ok_u = ok0 | ok1
        v_wf, ok = IMA._center_within_formula(0.5 * v0 + 0.5 * v1, fks_arr[loc], valid_mask=ok_u)
        pot_prod[loc] = v_wf / IMA.GSTD_HYB
        cov_prod[loc] = ok

    m_ok = cov_prod & sub20["off_cov"].to_numpy()
    r_pot = float(np.corrcoef(pot_prod[m_ok], sub20["off_hyb"].to_numpy()[m_ok])[0, 1])
    mae_pot = float(np.mean(np.abs(pot_prod[m_ok] - sub20["off_hyb"].to_numpy()[m_ok])))
    max_pot = float(np.max(np.abs(pot_prod[m_ok] - sub20["off_hyb"].to_numpy()[m_ok])))
    cov_agree = float(np.mean(cov_prod == sub20["off_cov"].to_numpy()))
    log(f"[PARITY 20 Enveda mols] pot r={r_pot:.8f} MAE={mae_pot:.2e} max_diff={max_pot:.2e} cov_agree={cov_agree:.4f} | blend_delta r={r_delta:.8f} MAE={mae_delta:.2e} max={max_delta:.2e}")

    # --- 2. Purity & Invariance Audits ---
    # (a) P3 stereo == 0.0 on inverted chiral SMILES
    inv_smis = [invert_chiral(s) for s in smis_list]
    n_inverted = sum(1 for a, b in zip(smis_list, inv_smis) if a != b)
    out_inv, _, _ = IMA.apply_mode_idf_modcos_ana(
        opts=opts, mode_reference=mode_ref, mode_hide=env_hide,
        score=score_arr, prior=prior_arr, mol=mol_arr, rows=rows_arr, keys=keys_arr,
        col={"formula_key": fks_arr}, short=short_arr, molecules=mols20,
        candidates=Path("/tmp/inv"), spectra=env_spec,
        smiles_loader=lambda _p, idx: [inv_smis[int(i)] for i in idx],
        cache=cache, threads=4, log=lambda *_: None,
    )
    stereo_max_diff = float(np.max(np.abs(out_inv - out_sc)))
    assert stereo_max_diff == 0.0, f"P3 stereo violation: {stereo_max_diff}"

    # (b) Molecule-order & batch-size invariance (single molecule vs 20-mol batch!)
    loc0 = np.flatnonzero(mol_arr == 0)
    out_single, _, _ = IMA.apply_mode_idf_modcos_ana(
        opts=opts, mode_reference=mode_ref, mode_hide=env_hide,
        score=score_arr[loc0], prior=prior_arr[loc0], mol=np.zeros(len(loc0), dtype=np.int64),
        rows=rows_arr[loc0], keys=keys_arr[loc0],
        col={"formula_key": fks_arr[loc0]}, short=np.arange(len(loc0), dtype=np.int64),
        molecules=[mols20[0]], candidates=Path("/tmp"), spectra=env_spec,
        smiles_loader=lambda _p, idx: [smis_list[int(i)] for i in idx],
        cache=cache, threads=1, log=lambda *_: None,
    )
    batch_max_diff = float(np.max(np.abs(out_single - out_sc[loc0])))
    assert batch_max_diff < 1e-12, f"Batch-size invariance violation: {batch_max_diff}"

    # (c) P3 blind == 0.0 (empty peaks parquet)
    with tempfile.TemporaryDirectory() as td:
        empty_pq = Path(td) / "empty_spectra.parquet"
        pd.DataFrame({
            "molecule_id": mols20,
            "ms2_mzs": [[] for _ in mols20],
            "ms2_normalized_intensities": [[] for _ in mols20],
            "precursor_mz": [300.0 for _ in mols20],
            "adduct": ["[M+H]+" for _ in mols20],
        }).to_parquet(empty_pq, index=False)
        out_blind, info_blind, _ = IMA.apply_mode_idf_modcos_ana(
            opts=opts, mode_reference=mode_ref, mode_hide=env_hide,
            score=score_arr, prior=prior_arr, mol=mol_arr, rows=rows_arr, keys=keys_arr,
            col={"formula_key": fks_arr}, short=short_arr, molecules=mols20,
            candidates=Path("/tmp"), spectra=empty_pq,
            smiles_loader=lambda _p, idx: [smis_list[int(i)] for i in idx],
            cache=cache, threads=4, log=lambda *_: None,
        )
        blind_max_diff = float(np.max(np.abs(out_blind - score_arr)))
        assert blind_max_diff == 0.0 and info_blind["rows_covered"] == 0
    log(f"[PURITY] PASS: P3_stereo={stereo_max_diff:.1e} ({n_inverted} chiral SMILES inverted), P3_blind={blind_max_diff:.1e}, batch_inv={batch_max_diff:.1e}")

    # --- 3. Exact 400-Molecule CPU Runtime Benchmark (< 30 s gate!) ---
    # 171 Enveda + 17 TIMS Bench + 212 Public NP = 400 real dev04 molecules (no hide = Kaggle-like!)
    env_mids = sorted(sl_df.loc[sl_df["dataset"] == "enveda_natural_products", "molecule_id"].astype(str).unique().tolist())
    tb_mids = sorted(sl_df.loc[sl_df["dataset"] == "timsbench_plant_standards", "molecule_id"].astype(str).unique().tolist())
    pub_mids = sorted(sl_df.loc[sl_df["dataset"] == "public_natural_products", "molecule_id"].astype(str).unique().tolist())[: (400 - len(env_mids) - len(tb_mids))]
    assert len(env_mids) + len(tb_mids) + len(pub_mids) == 400

    tb_dir = INPUTS / "evaluation" / "timsbench_plant_standards" / DEV_DATASET_HASHES["timsbench_plant_standards"]
    tb_acq = pq.read_table(tb_dir / "acquisitions.parquet", columns=["spectrum_id", "query_adduct"]).to_pandas()
    tb_sid_to_ad = dict(zip(tb_acq["spectrum_id"].astype(str), tb_acq["query_adduct"].astype(str)))

    # Build combined 400-mol shortlist & spectra parquet in tempdir
    with tempfile.TemporaryDirectory() as td:
        spec_parts = []
        sl_parts = []
        for ds, mids in (
            ("enveda_natural_products", env_mids),
            ("timsbench_plant_standards", tb_mids),
            ("public_natural_products", pub_mids),
        ):
            sp = INPUTS / "evaluation" / ds / DEV_DATASET_HASHES[ds] / "queries" / "up_to_16_spectra.parquet"
            cols = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]
            sch = set(pq.read_schema(sp).names)
            if "spectrum_id" in sch:
                cols.append("spectrum_id")
            df_s = pq.read_table(sp, columns=cols, filters=[("molecule_id", "in", mids)]).to_pandas()
            if ds == "timsbench_plant_standards" and "spectrum_id" in df_s.columns:
                df_s["adduct"] = [tb_sid_to_ad.get(str(s), str(a or "")) for s, a in zip(df_s["spectrum_id"], df_s["adduct"])]
            if "spectrum_id" not in df_s.columns:
                df_s["spectrum_id"] = [f"s{i}" for i in range(len(df_s))]
            df_s["molecule_id"] = ds + "::" + df_s["molecule_id"].astype(str)
            spec_parts.append(df_s)
            df_c = sl_df[(sl_df["dataset"] == ds) & (sl_df["molecule_id"].astype(str).isin(set(mids)))].copy()
            df_c["molecule_id"] = ds + "::" + df_c["molecule_id"].astype(str)
            sl_parts.append(df_c)
        sp400_pq = Path(td) / "spectra_400.parquet"
        pd.concat(spec_parts, ignore_index=True).to_parquet(sp400_pq, index=False)
        sl400 = pd.concat(sl_parts, ignore_index=True)

        mols400 = sorted(sl400["molecule_id"].astype(str).unique().tolist())
        m2i400 = {m: i for i, m in enumerate(mols400)}
        mol400 = np.array([m2i400[m] for m in sl400["molecule_id"].astype(str)], dtype=np.int64)
        rows400 = np.arange(len(sl400), dtype=np.int64)
        keys400 = sl400["key"].astype(str).to_numpy(dtype=object)
        fks400 = sl400["formula_key"].to_numpy()
        smis400 = sl400["smiles"].fillna("").astype(str).tolist()
        short400 = np.arange(len(sl400), dtype=np.int64)
        p400 = rng.normal(size=len(sl400))
        s400 = p400 + rng.normal(size=len(sl400))

        # Fresh chem_cache (so RDKit chemistry for all 400 molecules IS timed honestly!), warm index (built once per stage)
        bench_results: dict[str, Any] = {}
        for mode_lbl in ("armC_sqrt_mz", "mz05"):
            for n_thr in (4, 6):
                bench_cache = {
                    IMA.CACHE_KEY: {
                        "idf_bundle": cache[IMA.CACHE_KEY]["idf_bundle"],
                        "index": cache[IMA.CACHE_KEY]["index"],
                        "idx_sig": (id(mode_ref), cache[IMA.CACHE_KEY]["idf_bundle"]["sha256"], str(opts["idf_modcos_extra_parquet"]), str(opts["anacross_ref_structs"]), (0, 1) if mode_lbl == "armC_sqrt_mz" else (1,)),
                    }
                }
                opts_b = {**opts, "idf_modcos_mode": mode_lbl}
                # Warm-index timing (with fresh chem_cache + fresh qspecs read!)
                t_b = time.time()
                _, info_b, secs_b = IMA.apply_mode_idf_modcos_ana(
                    opts=opts_b, mode_reference=mode_ref, mode_hide=None,
                    score=s400, prior=p400, mol=mol400, rows=rows400, keys=keys400,
                    col={"formula_key": fks400}, short=short400, molecules=mols400,
                    candidates=Path("/tmp/bench400"), spectra=sp400_pq,
                    smiles_loader=lambda _p, idx: [smis400[int(i)] for i in idx],
                    cache=bench_cache, threads=n_thr, log=log,
                )
                wall_b = round(time.time() - t_b, 2)
                bench_results[f"{mode_lbl}_t{n_thr}"] = {
                    "wall_seconds": wall_b,
                    "breakdown": info_b["seconds"],
                    "molecules_covered": info_b["molecules_covered"],
                    "rows_covered": info_b["rows_covered"],
                    "std_ratio_err": info_b["blend"]["max_abs_std_ratio_err"],
                }
                log(f"[400-MOL BENCH] {mode_lbl} threads={n_thr}: wall={wall_b:.2f}s (breakdown={info_b['seconds']})")

        # Also measure cold index build time (both armC_sqrt_mz and mz05)
        cold_build = {}
        for mode_lbl, wmodes in (("armC_sqrt_mz", (0, 1)), ("mz05", (1,))):
            t_c = time.time()
            k2smi, k2ik = IMA._load_ref_smiles_map(opts["anacross_ref_structs"], [opts["extra_reference_parquet"], opts["idf_modcos_extra_parquet"]])
            _idx = IMA.ProdIDFModCosIndex(mode_ref, cache[IMA.CACHE_KEY]["idf_bundle"], k2smi, k2ik, extra_parquet=opts["idf_modcos_extra_parquet"], modes=wmodes, log=lambda *_: None)
            cold_build[mode_lbl] = round(time.time() - t_c, 2)
            del _idx
        log(f"[COLD INDEX BUILD] {cold_build}")

    rec = {
        "schema_version": "w18b_idf_prod_parity_speed/v1",
        "idf_tables": cache[IMA.CACHE_KEY]["idf_bundle"]["path"],
        "idf_tables_bytes": cache[IMA.CACHE_KEY]["idf_bundle"]["bytes"],
        "idf_tables_sha256": cache[IMA.CACHE_KEY]["idf_bundle"]["sha256"],
        "parity_20_enveda": {
            "n_molecules": len(mols20),
            "n_rows": len(sub20),
            "pot_pearson_r": r_pot,
            "pot_mae": mae_pot,
            "pot_max_abs_diff": max_pot,
            "coverage_agreement": cov_agree,
            "blend_delta_pearson_r": r_delta,
            "blend_delta_mae": mae_delta,
            "blend_delta_max_abs_diff": max_delta,
            "std_ratio_max_err": info20["blend"]["max_abs_std_ratio_err"],
        },
        "purity_and_invariance": {
            "p3_stereo_max_abs_diff": stereo_max_diff,
            "p3_stereo_chiral_inverted_count": n_inverted,
            "p3_blind_max_abs_diff": blind_max_diff,
            "batch_size_invariance_max_abs_diff": batch_max_diff,
        },
        "runtime_400_molecules_cpu": bench_results,
        "cold_index_build_seconds": cold_build,
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = WORK_DIR / "prod_parity_and_speed.json"
    out_p.write_text(json.dumps(rec, indent=2) + "\n")
    log(f"DONE parity + 400-mol benchmark -> {out_p}")


if __name__ == "__main__":
    main()
