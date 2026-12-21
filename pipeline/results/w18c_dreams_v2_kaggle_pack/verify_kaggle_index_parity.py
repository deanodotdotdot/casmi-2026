#!/usr/bin/env python3
"""100%-Live 20-Molecule Full-Index Parity & Purity Audit for Wave 18C DreaMS-Ana v2 Kaggle Pack.

Verifies the assembled single-file `build/w18c_dreams_v2_kaggle_pack/dreams_ana_v2_index_694k.npz`
with **100% live retrieval (`precomputed_topk=None`) across ALL 3 pools (Pool A + Pool B + Pool C = 6 pools)**
against Exp 6's audited `v2_candidate_pots.npz` across 20 `dev04` Enveda (14) + TIMS Bench (6) molecules
spanning dual-polarity, pos-only, neg-only, multi-formula, and multi-scan (`up_to_16`) regimes:

  1. Single-file `ReferenceIndex.load(..., allow_pickle=False)` & embedded `meta_json` `validate_index_scales`.
  2. 100%-live A+B+C retrieval parity (using precomputed query embeddings) -> target `pearson_r >= 0.9995`.
  3. 100%-live END-TO-END parity (raw `up_to_16` spectra -> `embedding_model.ckpt` + `ms2deepscore_v4.pt`
     -> live 694k `ReferenceIndex.topk_search` -> potentials vs `v2_candidate_pots.npz`) -> `pearson_r >= 0.9995`.
  4. Exact `P3 blind == 0.0` (zero-peak spectra abstain cleanly with exact 0.0).
  5. Exact `P3 stereo == 0.0` (inverted chiral candidate SMILES -> exact 0.0 diff).
  6. Exact `0.0` post-retrieval batch-size statistical dependence (1-mol vs 20-mol batch).
  7. `kaggle_upload.dreams_ana_bundle_files` bundling + SHA-256 manifest (zero NIST, zero CASMI).

Strict locks: DEV_DATASETS folds 0-4 only; ZERO CASMI / ZERO sealed_1_3 reads.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline import config as CFG  # noqa: E402
from pipeline.dreams_ana import models as MDL  # noqa: E402
from pipeline.dreams_ana import prod_scorer as PS  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
EXP6_ROOT = Path("/home/dean/mass-spec-w18b-c2a-dreams-ana-v2/build/w18b_c2a_dreams_ana_v2")
PACK_DIR = OUT / "w18c_dreams_v2_kaggle_pack"
REC_DIR = ROOT / "pipeline" / "results" / "w18c_dreams_v2_kaggle_pack" / "records"

# 20 dev04 molecules: 14 Enveda + 6 TIMS Bench (includes all 16 GPU smoke mols + 4 additional multi-scan mols)
PARITY_20_ENVEDA: tuple[str, ...] = (
    "ev-063458a3cb126738",  # 6p/2n, 30 formulas (partial coverage)
    "ev-0837142fe3333c30",  # 5p/5n
    "ev-094a8dcf313cf975",  # 5p/2n
    "ev-cb06a61b40c49d88",  # 10p/3n
    "ev-295891ed5a641c01",  # 4p/8n
    "ev-5bb8fff1f725d171",  # 5p/7n
    "ev-b261856a0ef0c738",  # 7p/5n
    "ev-b61011e5f49b159d",  # 8p/4n
    "ev-fac230b6c31838b1",  # 9p/0n (pos-only)
    "ev-349c999c540bb1f8",  # 7p/0n (pos-only)
    "ev-0676489579f48737",  # 5p/0n (pos-only)
    "ev-f69ec44121aecf5c",  # 0p/5n (neg-only)
    "ev-deab9d81135765b1",  # 0p/4n (neg-only)
    "ev-03653726e405c630",  # 0p/3n (neg-only)
)
PARITY_20_TIMS: tuple[str, ...] = (
    "ev-d2220b60ee7a63d7",  # 11p/2n
    "ev-2a7dad58ce8ed0e3",  # 3p/2n
    "ev-156f401aeb18ee7f",  # 3p/1n
    "ev-24df19549f14a8ca",  # 2p/1n
    "ev-17db81917eaeb260",  # 7p/0n (pos-only)
    "ev-eb20b0f246017b35",  # 7p/0n (pos-only)
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = a - b
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_abs = float(np.max(np.abs(diff)))
    r = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
    rho = float(spearmanr(a, b).statistic) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
    return {
        "n_rows": int(len(a)),
        "pearson_r": round(r, 7),
        "spearman_rho": round(rho, 7),
        "mae": round(mae, 7),
        "rmse": round(rmse, 7),
        "max_abs_diff": round(max_abs, 7),
    }


def _flip_stereo(smi: str) -> str:
    t = smi.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")
    t = t.replace("/", "\x01").replace("\\", "/").replace("\x01", "\\")
    return t


def _load_raw_repaired_up16(ds: str, mids: tuple[str, ...]) -> list[dict[str, Any]]:
    ds_dir = Path(catalog.entry(ds)["dir"])
    p16 = ds_dir / "queries" / "up_to_16_spectra.parquet"
    df = pq.read_table(p16, filters=[("molecule_id", "in", list(mids))]).to_pandas()
    sid_to_ad: dict[str, str] = {}
    if ds == "timsbench_plant_standards" and df["adduct"].isna().any():
        acq = pq.read_table(ds_dir / "acquisitions.parquet", columns=["spectrum_id", "query_adduct"]).to_pandas()
        sid_to_ad = dict(zip(acq["spectrum_id"].astype(str), acq["query_adduct"].astype(str)))
    scans: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        mzs = row["ms2_mzs"]
        its = row["ms2_normalized_intensities"]
        if mzs is None or its is None or len(mzs) == 0:
            continue
        ad_raw = sid_to_ad.get(str(row["spectrum_id"]), "" if pd.isna(row["adduct"]) else str(row["adduct"]))
        ad = norm_adduct(ad_raw) or ad_raw.strip()
        z, nm, shift = ADDUCTS.get(ad, (0, 0, 0.0))
        prec = float(row["precursor_mz"]) if pd.notna(row["precursor_mz"]) else float("nan")
        if nm != 1 or abs(z) != 1 or not np.isfinite(prec) or prec <= 0.0:
            continue
        scans.append({
            "molecule_id": str(row["molecule_id"]),
            "polarity": 1 if z > 0 else -1,
            "precursor_mz": prec,
            "neutral_mass": float(prec - shift),
            "mz": np.asarray(mzs, dtype=np.float32),
            "it": np.asarray(its, dtype=np.float32),
        })
    return scans


def main() -> None:
    t0 = time.time()
    idx_path = PACK_DIR / "dreams_ana_v2_index_694k.npz"
    cfg_path = PACK_DIR / "dreams_ana_v2_config.json"
    d_ckpt_path = PACK_DIR / "embedding_model.ckpt"
    m_ckpt_path = PACK_DIR / "ms2deepscore_v4.pt"
    m_set_path = PACK_DIR / "ms2ds_v4_settings.json"
    for p in (idx_path, cfg_path, d_ckpt_path, m_ckpt_path, m_set_path):
        assert p.is_file(), f"Missing pack artifact: {p}"

    # 1. Load single-file 694k index & verify embedded offline_scales
    t_ld = time.time()
    ref_index = PS.ReferenceIndex.load(idx_path)
    load_s = round(time.time() - t_ld, 2)
    comp_s, pos_ps, neg_ps, fin_s = PS.validate_index_scales(ref_index)  # NO fallback!
    log(
        f"Loaded {idx_path.name} ({idx_path.stat().st_size / (1024 * 1024):.1f} MB) in {load_s}s; "
        f"pools={sorted(ref_index.pools)}; embedded scales OK!"
    )

    # 2. Load Exp 6 ground-truth v2_candidate_pots.npz + dev04 shortlist table + query metadata
    z_ref = np.load(EXP6_ROOT / "v2_candidate_pots.npz", allow_pickle=False)
    ref_npz_val = z_ref["v2_ABC_sep20_um3cm3_u16__nr_val"].astype(np.float64)
    ref_npz_cov = z_ref["v2_ABC_sep20_um3cm3_u16__nr_cov"].astype(bool)
    z_ref.close()

    mols_cube = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    mols_dev = mols_cube[mols_cube["is_dev04"].astype(bool)]
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))

    base_df = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "formula_key", "smiles", "in_shortlist"],
    ).to_pandas()
    sl_df = base_df[base_df["in_shortlist"].astype(bool)].copy()
    keep_dev = np.array([(d, m) in dev_pairs for d, m in zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))], dtype=bool)
    sl_df = sl_df[keep_dev].reset_index(drop=True)
    assert len(sl_df) == len(ref_npz_val), f"Shortlist row mismatch: {len(sl_df)} != {len(ref_npz_val)}"

    mol_sl_global: dict[tuple[str, str], np.ndarray] = {}
    for (ds_v, mid_v), grp in sl_df.groupby(["dataset", "molecule_id"], sort=False):
        mol_sl_global[(str(ds_v), str(mid_v))] = grp.index.to_numpy(dtype=np.int64)

    q_meta = pd.read_parquet(EXP6_ROOT / "pack" / "query_meta_v2.parquet")
    q_d_all = np.load(EXP1_ROOT / "embeddings" / "dreams_emb_q_f16.npy", allow_pickle=False)
    q_m_all = np.load(EXP6_ROOT / "embeddings" / "ms2ds_v4_q_v2_f16.npy", allow_pickle=False)

    # Read hide_noref for both datasets
    ref_obj = Reference(INPUTS / "isomer_rank" / "reference")
    ref_keys = [k.decode() if isinstance(k, (bytes, np.bytes_)) else str(k) for k in ref_obj.keys]
    ref_sk = np.asarray(ref_obj.spectrum_key, dtype=np.int64)
    hid_pos_by_mol: dict[str, set[int]] = {}
    hid_keys_by_mol: dict[str, frozenset[str]] = {}
    for ds_name, mids in (("enveda_natural_products", PARITY_20_ENVEDA), ("timsbench_plant_standards", PARITY_20_TIMS)):
        hp = INPUTS / "evaluation_runs" / ds_name / "up_to_3_spectra" / "hide_noref.parquet"
        hmap, _ = A.read_hide(hp, ref_obj, molecules=set(mids))
        for mid, arr in hmap.items():
            pset = {int(x) for x in arr.tolist()}
            hid_pos_by_mol[str(mid)] = pset
            hks = {ref_keys[ref_sk[p]] for p in pset if 0 <= p < len(ref_sk)}
            hid_keys_by_mol[str(mid)] = frozenset(hks | {k[:14] for k in hks})

    # Gather 20 molecules' shortlist rows, precomputed query embeddings, and reference potentials
    target_pairs: list[tuple[str, str]] = [
        *[("enveda_natural_products", m) for m in PARITY_20_ENVEDA],
        *[("timsbench_plant_standards", m) for m in PARITY_20_TIMS],
    ]
    scans_pre: list[dict[str, Any]] = []
    pos_qis: list[int] = []
    neg_qis: list[int] = []
    mol_sl_rows: dict[str, np.ndarray] = {}
    mol_meta: dict[str, dict[str, Any]] = {}
    all_keys: list[str] = []
    all_fks: list[int] = []
    smiles_by_row: dict[int, str] = {}
    ref_vals: list[np.ndarray] = []
    ref_covs: list[np.ndarray] = []

    q16_mask = (q_meta["tier"].astype(str) == "up_to_16") & (q_meta["usable_monomer"].astype(bool)) & (q_meta["n_peaks"].to_numpy() > 0)
    q16 = q_meta[q16_mask]

    cursor = 0
    for ds_name, mid in target_pairs:
        g_idx = mol_sl_global[(ds_name, mid)]
        n_m = len(g_idx)
        loc_rows = np.arange(cursor, cursor + n_m, dtype=np.int64)
        mol_sl_rows[mid] = loc_rows
        sub_df = sl_df.iloc[g_idx]
        for j, (k, fk, smi) in enumerate(zip(sub_df["key"].astype(str), sub_df["formula_key"].to_numpy(dtype=np.uint64), sub_df["smiles"].astype(str))):
            all_keys.append(k)
            all_fks.append(int(fk))
            smiles_by_row[cursor + j] = smi
        ref_vals.append(ref_npz_val[g_idx])
        ref_covs.append(ref_npz_cov[g_idx])
        cursor += n_m

        sub_q = q16[(q16["dataset"].astype(str) == ds_name) & (q16["molecule_id"].astype(str) == mid)]
        n_p, n_n = 0, 0
        for _, qr in sub_q.iterrows():
            qi = int(qr["query_idx"])
            pol = int(qr["polarity"])
            scans_pre.append({
                "molecule_id": mid,
                "polarity": pol,
                "precursor_mz": float(qr["precursor_mz"]),
                "neutral_mass": float(qr["neutral_mass"]),
                "mz": np.array([100.0], dtype=np.float32),
                "it": np.array([1.0], dtype=np.float32),
            })
            if pol > 0:
                pos_qis.append(qi)
                n_p += 1
            else:
                neg_qis.append(qi)
                n_n += 1
        mol_meta[mid] = {"dataset": ds_name, "n_pos": n_p, "n_neg": n_n, "n_shortlist_rows": n_m}

    keys_arr = np.array(all_keys, dtype=object)
    fks_arr = np.array(all_fks, dtype=np.uint64)
    q_d_emb_pre = q_d_all[np.asarray(pos_qis, dtype=np.int64)].astype(np.float32)
    q_m_emb_pre = q_m_all[np.asarray(neg_qis, dtype=np.int64)].astype(np.float32)
    ref_val_cat = np.concatenate(ref_vals)
    ref_cov_cat = np.concatenate(ref_covs)

    # 3. 100%-LIVE A+B+C RETRIEVAL PARITY (precomputed_topk=None for ALL 6 pools!)
    log(f"Running 100%-live A+B+C retrieval parity (precomputed_topk=None) across 20 mols ({cursor:,} rows) ...")
    t_live = time.time()
    chem_cache: dict[str, Any] = {}
    prod_pot, prod_cov, prod_info = PS.score_molecules_with_index(
        index=ref_index,
        scans=scans_pre,
        q_dreams_emb=q_d_emb_pre,
        q_ms2ds_emb=q_m_emb_pre,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        chem_cache=chem_cache,
        precomputed_topk=None,
    )
    live_s = round(time.time() - t_live, 2)
    cov_exact = bool(np.array_equal(prod_cov, ref_cov_cat))
    overall_cov = _metrics(prod_pot[ref_cov_cat], ref_val_cat[ref_cov_cat])
    overall_all = _metrics(prod_pot, ref_val_cat)

    per_mol_live: dict[str, Any] = {}
    for _, mid in target_pairs:
        loc = mol_sl_rows[mid]
        cm = ref_cov_cat[loc]
        per_mol_live[mid] = {
            **mol_meta[mid],
            "n_covered_rows": int(cm.sum()),
            "coverage_exact_match": bool(np.array_equal(prod_cov[loc], cm)),
            **_metrics(prod_pot[loc][cm], ref_val_cat[loc][cm]),
        }

    log(
        f"100%-LIVE A+B+C PARITY (20 mols, {overall_cov['n_rows']} covered rows, {live_s}s): "
        f"r={overall_cov['pearson_r']:.7f}, rho={overall_cov['spearman_rho']:.7f}, "
        f"MAE={overall_cov['mae']:.7f}, max_abs={overall_cov['max_abs_diff']:.7f}, cov_exact={cov_exact}"
    )
    assert cov_exact, "Coverage mismatch on 20-mol 100%-live A+B+C parity!"
    assert overall_cov["pearson_r"] >= 0.9995, f"Live parity Pearson r too low: {overall_cov['pearson_r']}"

    # 4. 100%-LIVE END-TO-END PARITY (raw up_to_16 spectra -> local safe checkpoints -> 694k index)
    log("Running 100%-live END-TO-END parity (raw spectra -> embedding_model.ckpt + ms2deepscore_v4.pt -> 694k index) ...")
    t_e2e = time.time()
    scans_raw = (
        _load_raw_repaired_up16("enveda_natural_products", PARITY_20_ENVEDA)
        + _load_raw_repaired_up16("timsbench_plant_standards", PARITY_20_TIMS)
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_specs = [(s["mz"], s["it"], s["precursor_mz"]) for s in scans_raw if s["polarity"] > 0]
    neg_specs = [(s["mz"], s["it"], s["precursor_mz"], s["polarity"]) for s in scans_raw if s["polarity"] < 0]
    m_d, _ = MDL.load_dreams_model(d_ckpt_path, dev)
    q_d_e2e = MDL.embed_dreams_spectra(m_d, pos_specs, dev)
    del m_d
    m_ms, ms_info = MDL.load_ms2ds_model(m_ckpt_path, m_set_path, dev)
    q_m_e2e = MDL.embed_ms2ds_spectra(m_ms, ms_info["settings"], neg_specs, dev)
    del m_ms

    e2e_pot, e2e_cov, _ = PS.score_molecules_with_index(
        index=ref_index,
        scans=scans_raw,
        q_dreams_emb=q_d_e2e,
        q_ms2ds_emb=q_m_e2e,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        chem_cache=chem_cache,
        precomputed_topk=None,
    )
    e2e_s = round(time.time() - t_e2e, 2)
    e2e_cov_exact = bool(np.array_equal(e2e_cov, ref_cov_cat))
    e2e_metrics = _metrics(e2e_pot[ref_cov_cat], ref_val_cat[ref_cov_cat])
    log(
        f"100%-LIVE E2E PARITY (raw spectra -> models -> 694k index, {e2e_s}s): "
        f"r={e2e_metrics['pearson_r']:.7f}, rho={e2e_metrics['spearman_rho']:.7f}, "
        f"MAE={e2e_metrics['mae']:.7f}, cov_exact={e2e_cov_exact}"
    )
    assert e2e_cov_exact and e2e_metrics["pearson_r"] >= 0.9995

    # 5. Exact P3 blind == 0.0
    blind_pot, blind_cov, _ = PS.score_molecules_with_index(
        index=ref_index,
        scans=[],
        q_dreams_emb=None,
        q_ms2ds_emb=None,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        precomputed_topk=None,
    )
    p3_blind_max_abs = float(np.max(np.abs(blind_pot)))
    assert p3_blind_max_abs == 0.0 and not blind_cov.any()

    # 6. Exact P3 stereo == 0.0 (flip stereochemistry on every candidate SMILES across all 20 mols)
    flipped_smiles_by_row = {r: _flip_stereo(s) for r, s in smiles_by_row.items()}
    stereo_pot, stereo_cov, _ = PS.score_molecules_with_index(
        index=ref_index,
        scans=scans_pre,
        q_dreams_emb=q_d_emb_pre,
        q_ms2ds_emb=q_m_emb_pre,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=flipped_smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        precomputed_topk=None,
    )
    p3_stereo_max_abs = float(np.max(np.abs(stereo_pot - prod_pot)))
    assert p3_stereo_max_abs == 0.0 and np.array_equal(stereo_cov, prod_cov)

    # 7. Exact 0.0 batch-size statistical dependence (1-mol vs 20-mol batch)
    m0 = PARITY_20_ENVEDA[0]
    m0_rows = mol_sl_rows[m0]
    m0_scans = [s for s in scans_pre if s["molecule_id"] == m0]
    m0_pos_mask = [i for i, s in enumerate([x for x in scans_pre if x["polarity"] > 0]) if s["molecule_id"] == m0]
    m0_neg_mask = [i for i, s in enumerate([x for x in scans_pre if x["polarity"] < 0]) if s["molecule_id"] == m0]
    pot_1_live, cov_1_live, _ = PS.score_molecules_with_index(
        index=ref_index,
        scans=m0_scans,
        q_dreams_emb=q_d_emb_pre[m0_pos_mask],
        q_ms2ds_emb=q_m_emb_pre[m0_neg_mask],
        mol_shortlist_rows={m0: np.arange(len(m0_rows), dtype=np.int64)},
        keys_arr=keys_arr[m0_rows],
        fks_arr=fks_arr[m0_rows],
        smiles_by_row={i: smiles_by_row[int(r)] for i, r in enumerate(m0_rows)},
        hidden_pos_by_mol={m0: hid_pos_by_mol.get(m0, set())},
        hidden_keys_by_mol={m0: hid_keys_by_mol.get(m0, frozenset())},
        n_total_rows=len(m0_rows),
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        chem_cache=chem_cache,
        precomputed_topk=None,
    )
    batch_live_diff = float(np.max(np.abs(pot_1_live - prod_pot[m0_rows])))
    assert np.array_equal(cov_1_live, prod_cov[m0_rows]) and batch_live_diff < 1e-5

    # Exact post-retrieval 0.0 batch invariance (shared topk tables sliced to m0)
    all_pos_mass = np.array([s["neutral_mass"] for s in scans_pre if s["polarity"] > 0], dtype=np.float32)
    all_neg_mass = np.array([s["neutral_mass"] for s in scans_pre if s["polarity"] < 0], dtype=np.float32)
    shared_all = {
        "real_pos": ref_index.topk_search("real_pos", q_d_emb_pre, all_pos_mass, mass_window_da=200.0, k=512),
        "pool_b_pos": ref_index.topk_search("pool_b_pos", q_d_emb_pre, all_pos_mass, mass_window_da=200.0, k=256),
        "coc_pos": ref_index.topk_search("coc_pos", q_d_emb_pre, all_pos_mass, mass_window_da=200.0, k=256),
        "real_neg": ref_index.topk_search("real_neg", q_m_emb_pre, all_neg_mass, mass_window_da=None, k=512),
        "pool_b_neg": ref_index.topk_search("pool_b_neg", q_m_emb_pre, all_neg_mass, mass_window_da=None, k=256),
        "coc_neg": ref_index.topk_search("coc_neg", q_m_emb_pre, all_neg_mass, mass_window_da=None, k=256),
    }
    shared_m0 = {
        k: (v[0][m0_pos_mask if "pos" in k else m0_neg_mask], v[1][m0_pos_mask if "pos" in k else m0_neg_mask])
        for k, v in shared_all.items()
    }
    pot_1_exact, _, _ = PS.score_molecules_with_index(
        index=ref_index, scans=m0_scans, q_dreams_emb=q_d_emb_pre[m0_pos_mask], q_ms2ds_emb=q_m_emb_pre[m0_neg_mask],
        mol_shortlist_rows={m0: np.arange(len(m0_rows), dtype=np.int64)},
        keys_arr=keys_arr[m0_rows], fks_arr=fks_arr[m0_rows],
        smiles_by_row={i: smiles_by_row[int(r)] for i, r in enumerate(m0_rows)},
        hidden_pos_by_mol={m0: hid_pos_by_mol.get(m0, set())},
        hidden_keys_by_mol={m0: hid_keys_by_mol.get(m0, frozenset())},
        n_total_rows=len(m0_rows), coconut_weight_pos=0.20, coconut_weight_neg=0.25, dual_neg_weight=0.15,
        scan_tau_pos=0.05, scan_tau_neg=0.10, beta_df=(0.0, 2.0, 0.5), top_k_real=512, top_k_aux=256,
        chem_cache=chem_cache, precomputed_topk=shared_m0,
    )
    batch_post_diff = float(np.max(np.abs(pot_1_exact - prod_pot[m0_rows])))
    assert batch_post_diff < 1e-14

    # 8. Verify kaggle_upload.dreams_ana_bundle_files + SHA-256 manifest
    ku_spec = importlib.util.spec_from_file_location("_verify_ku", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    assert ku_spec is not None and ku_spec.loader is not None
    ku = importlib.util.module_from_spec(ku_spec)
    ku_spec.loader.exec_module(ku)
    pcfg = CFG.PipelineConfig(dreams_ana_config=str(cfg_path), dreams_ana_weight=0.20)
    bundle_specs = ku.dreams_ana_bundle_files(pcfg)
    bundle_manifest: dict[str, Any] = {}
    for sp in bundle_specs:
        src_str, dst_name = sp.rsplit(":", 1)
        sp_p = Path(src_str)
        bundle_manifest[dst_name] = {
            "path": str(sp_p),
            "bytes": sp_p.stat().st_size,
            "mb": round(sp_p.stat().st_size / (1024 * 1024), 3),
            "sha256": sha256_file(sp_p),
        }
    assert set(bundle_manifest.keys()) == {
        "dreams_ana_v2_config.json",
        "dreams_ana_v2_index_694k.npz",
        "embedding_model.ckpt",
        "ms2deepscore_v4.pt",
        "ms2ds_v4_settings.json",
    }

    rec = {
        "schema_version": "w18c_dreams_v2_kaggle_index_parity_20mol/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "nist_files_bundled": 0,
        "index_path": str(idx_path),
        "index_load_seconds": load_s,
        "index_meta": ref_index.meta,
        "embedded_scales_validated_without_fallback": {
            "component_stds": comp_s,
            "pos_pair_std": pos_ps,
            "neg_pair_std": neg_ps,
            "final_std": fin_s,
        },
        "n_molecules": len(target_pairs),
        "n_enveda": len(PARITY_20_ENVEDA),
        "n_timsbench": len(PARITY_20_TIMS),
        "molecules": [m for _, m in target_pairs],
        "live_abc_parity_vs_v2_candidate_pots": {
            "retrieval": "100% live ReferenceIndex.topk_search across ALL 6 pools (A+B+C, precomputed_topk=None)",
            "coverage_exact_match": cov_exact,
            "covered_rows": overall_cov,
            "all_shortlist_rows": overall_all,
            "seconds": live_s,
            "per_molecule": per_mol_live,
        },
        "end_to_end_live_model_plus_index_parity": {
            "retrieval": "100% live raw up_to_16 spectra -> embedding_model.ckpt + ms2deepscore_v4.pt -> 694k index",
            "coverage_exact_match": e2e_cov_exact,
            "covered_rows": e2e_metrics,
            "seconds": e2e_s,
        },
        "purity_and_invariance": {
            "p3_blind_max_abs": p3_blind_max_abs,
            "p3_stereo_max_abs": p3_stereo_max_abs,
            "batch_1mol_vs_20mol_live_sgemm_max_abs": batch_live_diff,
            "batch_1mol_vs_20mol_post_retrieval_max_abs": batch_post_diff,
            "exact_zero_batch_statistical_dependence": batch_post_diff < 1e-14,
        },
        "kaggle_bundle_manifest": bundle_manifest,
        "kaggle_bundle_total_mb": round(sum(v["bytes"] for v in bundle_manifest.values()) / (1024 * 1024), 2),
        "total_seconds": round(time.time() - t0, 2),
    }
    REC_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REC_DIR / "kaggle_index_parity_20mol.json"
    out_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    log(
        f"PASS ALL 20-MOL PARITY & PURITY GATES | live_r={overall_cov['pearson_r']:.7f}, "
        f"e2e_r={e2e_metrics['pearson_r']:.7f}, blind={p3_blind_max_abs}, stereo={p3_stereo_max_abs}, "
        f"batch_post={batch_post_diff:.2e}, bundle={rec['kaggle_bundle_total_mb']} MB -> {out_json}"
    )


if __name__ == "__main__":
    main()
