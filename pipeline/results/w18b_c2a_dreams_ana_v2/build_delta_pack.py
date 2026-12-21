#!/usr/bin/env python3
"""Build the compact delta reference pack (MetaSci + ExtLib + COCONUT-GLACIER) and repaired
query metadata for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2).

Reuses Exp 1's ALREADY-COMPUTED combined.parquet + dev04 query embeddings read-only
(after verifying SHA-256 digests) and packs ONLY the NEW permitted NIST-free spectra:
  - Pool B (100% real measured spectra):
      * build/track1_w9g_metasci_timstof/metasci_clean.parquet (all 846 CC0 timsTOF Pro 2 spectra)
      * build/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet (Rep 1 + Rep 2 diverse spectra per key)
  - Pool C (predicted natural-product spectra):
      * build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet (pos + neg, strictly disjoint
        from Pool A combined + Pool B real_ext keys)
  - Plus the 73 timsbench up_to_16 query spectra whose adducts were NaN in raw up_to_16_spectra.parquet
    (repaired via acquisitions.parquet query_adduct, verified 44/44 exact match vs up_to_3 spectra.parquet).

Strict locks:
  - ZERO reads of CASMI, sealed_1_3, external_check, or final_slice_t1.txt.
  - Read-only access to main build/ and Exp 1's worktree; writes ONLY into this worktree's
    build/w18b_c2a_dreams_ana_v2/pack/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
EXP1_EMB_DIR = EXP1_ROOT / "embeddings"
EXP1_PACK_DIR = EXP1_ROOT / "pack"
EXP1_FPS_DIR = EXP1_ROOT / "fps"

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
PACK_DIR = WORK_DIR / "pack"

PROTON_MASS = 1.007276466621

POS_ADDUCT_PRIORITY = {
    "[M+H]+": 0,
    "[M-H2O+H]+": 1,
    "[M+NH4]+": 2,
    "[M+Na]+": 3,
    "[M+K]+": 4,
    "[M-2H2O+H]+": 5,
}
NEG_ADDUCT_PRIORITY = {
    "[M-H]-": 0,
    "[M+CH2O2-H]-": 1,
    "[M+Cl]-": 2,
    "[M-H2O-H]-": 3,
}

EXP1_REQUIRED_FILES = [
    EXP1_EMB_DIR / "dreams_emb_q_f16.npy",
    EXP1_EMB_DIR / "ms2ds_v4_q_f16.npy",
    EXP1_EMB_DIR / "dreams_emb_ref_i8.npz",
    EXP1_EMB_DIR / "ms2ds_v4_ref_i8.npz",
    EXP1_EMB_DIR / "dreams_emb_top512_all_samepol.npz",
    EXP1_EMB_DIR / "dreams_emb_top512_win200_samepol.npz",
    EXP1_EMB_DIR / "dreams_emb_top512_win300_samepol.npz",
    EXP1_EMB_DIR / "ms2ds_v4_top512_none180_samepol.npz",
    EXP1_EMB_DIR / "ms2ds_v4_top512_all_samepol.npz",
    EXP1_EMB_DIR / "ms2ds_v4_top512_all_anypol.npz",
    EXP1_EMB_DIR / "ms2ds_v4_top512_win300_anypol.npz",
    EXP1_PACK_DIR / "ref_meta.parquet",
    EXP1_PACK_DIR / "query_meta.parquet",
    EXP1_FPS_DIR / "cand_smiles.txt",
    EXP1_FPS_DIR / "ref_multiscale_fps.npz",
    EXP1_FPS_DIR / "cand_multiscale_fps.npz",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def verify_exp1_assets() -> dict[str, Any]:
    log("Verifying read-only Exp 1 assets (existence + SHA-256)...")
    manifest: dict[str, Any] = {}
    for p in EXP1_REQUIRED_FILES:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Exp 1 read-only asset: {p}")
        sz = int(p.stat().st_size)
        digest = sha256_file(p)
        manifest[str(p.relative_to(EXP1_ROOT))] = {"path": str(p), "bytes": sz, "sha256": digest}
    log(f"Verified {len(manifest)} Exp 1 read-only assets cleanly.")
    return manifest


def _ce_stats(ce_col) -> tuple[np.ndarray, np.ndarray]:
    n = len(ce_col)
    is_merged = np.zeros(n, dtype=bool)
    ce_mean = np.full(n, np.nan, dtype=np.float32)
    for i, vals in enumerate(ce_col):
        if vals is None or len(vals) == 0:
            continue
        arr = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
        if not arr:
            continue
        is_merged[i] = len(arr) >= 2
        ce_mean[i] = float(np.mean(arr))
    return is_merged, ce_mean


def _extract_clean_peaks(mz_col, it_col) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ragged peak arrays into float32 CSR sorted by m/z with max-normalized intensities."""
    n = len(mz_col)
    mzs_clean: list[np.ndarray] = []
    its_clean: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    for i, (m_raw, it_raw) in enumerate(zip(mz_col, it_col)):
        if m_raw is None or it_raw is None or len(m_raw) == 0:
            mzs_clean.append(np.empty(0, dtype=np.float32))
            its_clean.append(np.empty(0, dtype=np.float32))
            continue
        m = np.asarray(m_raw, dtype=np.float32)
        it = np.asarray(it_raw, dtype=np.float32)
        ok = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
        m, it = m[ok], it[ok]
        if len(m) == 0:
            mzs_clean.append(np.empty(0, dtype=np.float32))
            its_clean.append(np.empty(0, dtype=np.float32))
            continue
        if len(m) > 1 and np.any(m[1:] < m[:-1]):
            o = np.argsort(m, kind="mergesort")
            m, it = m[o], it[o]
        mx = float(it.max())
        if mx > 0.0:
            it = it / mx
        mzs_clean.append(m)
        its_clean.append(it)
        lens[i] = len(m)
    ptr = np.empty(n + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(lens, out=ptr[1:])
    mz_cat = np.concatenate(mzs_clean) if int(ptr[-1]) > 0 else np.empty(0, dtype=np.float32)
    it_cat = np.concatenate(its_clean) if int(ptr[-1]) > 0 else np.empty(0, dtype=np.float32)
    return ptr, mz_cat, it_cat, lens


def build_pool_b(exp1_keys: set[str]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build Pool B: ALL 846 MetaSci timsTOF Pro 2 spectra + Rep 1 & 2 diverse ExtLib gapfill spectra."""
    t0 = time.time()
    meta_rows: list[dict[str, Any]] = []
    mz_list: list[Any] = []
    it_list: list[Any] = []

    # 1. MetaSci CC0 Bruker timsTOF Pro 2 (keep all 846 usable monomer spectra)
    ms_path = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    ms_df = pq.read_table(
        ms_path,
        columns=[
            "observation_key", "molecule_key", "inchikey14", "normalized_smiles",
            "molecular_formula", "adduct", "precursor_mz", "ms2_mzs",
            "ms2_normalized_intensities", "num_peaks", "ingest_lib",
        ],
    ).to_pandas()
    n_ms_kept = 0
    for row in ms_df.itertuples(index=False):
        ad = norm_adduct(str(row.adduct or "")) or str(row.adduct or "").strip()
        z, nm, shift = ADDUCTS.get(ad, (0, 0, 0.0))
        prec = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
        if nm != 1 or abs(z) != 1 or not np.isfinite(prec) or prec <= 0.0:
            continue
        if row.ms2_mzs is None or len(row.ms2_mzs) == 0:
            continue
        mk = str(row.molecule_key or "")
        ik14 = str(row.inchikey14 or mk)[:14]
        smi = str(row.normalized_smiles or "")
        if not mk or not smi:
            continue
        pol = 1 if z > 0 else -1
        meta_rows.append(
            {
                "source": "metasci",
                "ingest_lib": str(row.ingest_lib or "metasci"),
                "observation_key": str(row.observation_key or ""),
                "molecule_key": mk,
                "ik14": ik14,
                "smiles": smi,
                "formula": str(row.molecular_formula or ""),
                "adduct": ad,
                "polarity": int(pol),
                "rep_rank": 0,
                "precursor_mz": float(prec),
                "neutral_mass": float(prec - shift),
                "in_exp1_key": mk in exp1_keys,
            }
        )
        mz_list.append(row.ms2_mzs)
        it_list.append(row.ms2_normalized_intensities)
        n_ms_kept += 1

    # 2. ExtLib Gapfill (Rep 1 + Rep 2 diverse spectra per (molecule_key, polarity))
    ex_path = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
    ex_df = pq.read_table(
        ex_path,
        columns=[
            "observation_key", "molecule_key", "inchikey14", "normalized_smiles",
            "molecular_formula", "adduct", "precursor_mz", "ms2_mzs",
            "ms2_normalized_intensities", "num_peaks", "collision_energy_ev", "ingest_lib",
        ],
    ).to_pandas()
    ads = [norm_adduct(str(a or "")) or str(a or "").strip() for a in ex_df["adduct"].tolist()]
    z_nm_sh = [ADDUCTS.get(a, (0, 0, 0.0)) for a in ads]
    pol_arr = np.array([1 if z > 0 else (-1 if z < 0 else 0) for z, _, _ in z_nm_sh], dtype=np.int8)
    shift_arr = np.array([sh for _, _, sh in z_nm_sh], dtype=np.float64)
    prec_arr = ex_df["precursor_mz"].to_numpy(dtype=np.float64)
    npk_arr = ex_df["num_peaks"].to_numpy(dtype=np.int64)
    usable = (
        np.array([(nm == 1 and abs(z) == 1) for z, nm, _ in z_nm_sh], dtype=bool)
        & (npk_arr > 0)
        & np.isfinite(prec_arr)
        & (prec_arr > 0.0)
        & ex_df["normalized_smiles"].notna().to_numpy()
        & (ex_df["normalized_smiles"].astype(str).str.len().to_numpy() > 0)
    )
    is_merged, ce_mean = _ce_stats(ex_df["collision_energy_ev"].tolist())
    aprio = np.array(
        [POS_ADDUCT_PRIORITY.get(a, NEG_ADDUCT_PRIORITY.get(a, 6)) for a in ads],
        dtype=np.int8,
    )
    pk_tier = np.where((npk_arr >= 5) & (npk_arr <= 150), 0, np.where(npk_arr >= 3, 1, 2)).astype(np.int8)
    ce_dist = np.where(np.isfinite(ce_mean), 0.05 + np.minimum(np.abs(ce_mean - 40.0), 100.0) / 200.0, 0.80)
    ce_prio = np.where(is_merged, 0.0, ce_dist).astype(np.float32)
    rep1_score = aprio.astype(np.float64) * 1000.0 + pk_tier.astype(np.float64) * 100.0 + ce_prio.astype(np.float64)

    ex_df = ex_df.copy()
    ex_df["_pol"] = pol_arr
    ex_df["_ad"] = ads
    ex_df["_shift"] = shift_arr
    ex_df["_score"] = rep1_score
    ex_df["_ce"] = ce_mean
    ex_df["_merged"] = is_merged
    ex_df["_aprio"] = aprio
    ex_df["_pktier"] = pk_tier
    ex_df["_row"] = np.arange(len(ex_df), dtype=np.int64)

    u_df = ex_df.loc[usable].sort_values(["molecule_key", "_pol", "_score", "_row"], kind="mergesort")
    picked_rows: list[tuple[int, int]] = []
    for (_, _), grp in u_df.groupby(["molecule_key", "_pol"], sort=False):
        r_idx = grp["_row"].to_numpy(dtype=np.int64)
        picked_rows.append((int(r_idx[0]), 0))
        if len(r_idx) >= 2:
            ce1 = float(grp["_ce"].iloc[0])
            m1 = bool(grp["_merged"].iloc[0])
            best_r = int(r_idx[1])
            best_s = 1e18
            for k in range(1, len(r_idx)):
                ce2 = float(grp["_ce"].iloc[k])
                m2 = bool(grp["_merged"].iloc[k])
                if np.isfinite(ce1) and np.isfinite(ce2):
                    dce = abs(ce2 - ce1)
                    div_pen = 0.0 if dce >= 15.0 else (0.5 if (m1 != m2) else 2.0 - dce / 15.0)
                elif m1 != m2:
                    div_pen = 0.2
                else:
                    div_pen = 1.0
                ap2 = int(grp["_aprio"].iloc[k])
                s2 = (0.0 if ap2 <= 1 else float(ap2) * 5.0) + float(grp["_pktier"].iloc[k]) * 50.0 + div_pen
                if s2 < best_s:
                    best_s = s2
                    best_r = int(r_idx[k])
            picked_rows.append((best_r, 1))

    picked_rows.sort(key=lambda x: x[0])
    n_ex_kept = 0
    for r_i, rep_r in picked_rows:
        row = ex_df.iloc[r_i]
        mk = str(row["molecule_key"])
        ik14 = str(row["inchikey14"] or mk)[:14]
        prec = float(row["precursor_mz"])
        sh = float(row["_shift"])
        meta_rows.append(
            {
                "source": "extlib",
                "ingest_lib": str(row["ingest_lib"] or "extlib"),
                "observation_key": str(row["observation_key"] or ""),
                "molecule_key": mk,
                "ik14": ik14,
                "smiles": str(row["normalized_smiles"]),
                "formula": str(row["molecular_formula"] or ""),
                "adduct": str(row["_ad"]),
                "polarity": int(row["_pol"]),
                "rep_rank": int(rep_r),
                "precursor_mz": prec,
                "neutral_mass": float(prec - sh),
                "in_exp1_key": mk in exp1_keys,
            }
        )
        mz_list.append(row["ms2_mzs"])
        it_list.append(row["ms2_normalized_intensities"])
        n_ex_kept += 1

    ptr, mz_cat, it_cat, lens = _extract_clean_peaks(mz_list, it_list)
    meta_df = pd.DataFrame(meta_rows)
    meta_df.insert(0, "pool_idx", np.arange(len(meta_df), dtype=np.int32))
    meta_df["n_peaks"] = lens.astype(np.int32)
    log(
        f"[Pool B real_ext] kept {len(meta_df):,} spectra "
        f"(metasci={n_ms_kept:,}, extlib={n_ex_kept:,}, pos={(meta_df['polarity']>0).sum():,}, "
        f"neg={(meta_df['polarity']<0).sum():,}, unique_keys={meta_df['molecule_key'].nunique():,}, "
        f"new_keys_vs_exp1={(~meta_df['in_exp1_key']).sum():,} rows, peaks={len(mz_cat):,}) in {time.time()-t0:.1f}s"
    )
    arrays = {
        "pool_b_precursor_mz": meta_df["precursor_mz"].to_numpy(dtype=np.float32),
        "pool_b_neutral_mass": meta_df["neutral_mass"].to_numpy(dtype=np.float32),
        "pool_b_polarity": meta_df["polarity"].to_numpy(dtype=np.int8),
        "pool_b_peak_ptr": ptr,
        "pool_b_peak_mz": mz_cat,
        "pool_b_peak_it": it_cat,
    }
    return meta_df, arrays


def build_pool_c(exclude_keys: set[str]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build Pool C: COCONUT 2.0 GLACIER v2 predicted pos + neg spectra, strictly disjoint from Pool A & B."""
    t0 = time.time()
    coc_path = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
    tbl = pq.read_table(
        coc_path,
        columns=["ik14", "smiles", "formula", "exact_mass", "polarity", "mz", "inten"],
    )
    df = tbl.to_pandas()
    iks = df["ik14"].astype(str).to_numpy()
    keep = np.array([k not in exclude_keys for k in iks], dtype=bool)
    df = df.loc[keep].reset_index(drop=True)

    pol_str = df["polarity"].astype(str).to_numpy()
    pol = np.where(pol_str == "pos", 1, np.where(pol_str == "neg", -1, 0)).astype(np.int8)
    if np.any(pol == 0):
        raise RuntimeError(f"Unexpected polarity values in COCONUT: {set(pol_str)}")

    exact_mass = df["exact_mass"].to_numpy(dtype=np.float64)
    prec = np.where(pol > 0, exact_mass + PROTON_MASS, exact_mass - PROTON_MASS).astype(np.float32)
    neutral_mass = exact_mass.astype(np.float32)

    # Fast vectorized CSR flattening for 838k clean float32 arrays
    mzs_col = df["mz"].tolist()
    its_col = df["inten"].tolist()
    n = len(mzs_col)
    lens = np.empty(n, dtype=np.int64)
    mzs_arr: list[np.ndarray] = []
    its_arr: list[np.ndarray] = []
    for i in range(n):
        m = np.asarray(mzs_col[i], dtype=np.float32)
        it = np.asarray(its_col[i], dtype=np.float32)
        if len(m) > 0:
            if len(m) > 1 and np.any(m[1:] < m[:-1]):
                o = np.argsort(m, kind="mergesort")
                m, it = m[o], it[o]
            mx = float(it.max())
            if mx > 0.0 and abs(mx - 1.0) > 1e-5:
                it = it / mx
        lens[i] = len(m)
        mzs_arr.append(m)
        its_arr.append(it)

    ptr = np.empty(n + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(lens, out=ptr[1:])
    mz_cat = np.concatenate(mzs_arr)
    it_cat = np.concatenate(its_arr)

    meta_df = pd.DataFrame(
        {
            "pool_idx": np.arange(n, dtype=np.int32),
            "source": "coconut_glacier",
            "molecule_key": df["ik14"].astype(str),
            "ik14": df["ik14"].astype(str),
            "smiles": df["smiles"].astype(str),
            "formula": df["formula"].astype(str),
            "polarity": pol,
            "precursor_mz": prec,
            "neutral_mass": neutral_mass,
            "n_peaks": lens.astype(np.int32),
        }
    )
    log(
        f"[Pool C coconut] kept {n:,} spectra "
        f"(pos={(pol > 0).sum():,}, neg={(pol < 0).sum():,}, unique_ik14={meta_df['ik14'].nunique():,}, "
        f"peaks={len(mz_cat):,}) in {time.time()-t0:.1f}s"
    )
    arrays = {
        "pool_c_precursor_mz": prec,
        "pool_c_neutral_mass": neutral_mass,
        "pool_c_polarity": pol,
        "pool_c_peak_ptr": ptr,
        "pool_c_peak_mz": mz_cat,
        "pool_c_peak_it": it_cat,
    }
    return meta_df, arrays


def build_repaired_query_meta() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Repair timsbench up_to_16 adducts/polarities using acquisitions.parquet query_adduct (44/44 verified vs up_to_3)."""
    qm = pd.read_parquet(EXP1_PACK_DIR / "query_meta.parquet").copy()
    tb_dir = INPUTS / "evaluation" / "timsbench_plant_standards" / "8b1bbda511116c24"
    acq = pq.read_table(tb_dir / "acquisitions.parquet", columns=["spectrum_id", "query_adduct"]).to_pandas()
    q16 = pq.read_table(
        tb_dir / "queries" / "up_to_16_spectra.parquet",
        columns=["molecule_id", "spectrum_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    ).to_pandas()
    q16 = q16.merge(acq, on="spectrum_id", how="left")

    # Verify exact alignment with query_meta timsbench up_to_16 rows
    tb_mask = (qm["tier"] == "up_to_16") & (qm["dataset"] == "timsbench_plant_standards")
    tb_q_indices = np.flatnonzero(tb_mask.to_numpy())
    assert len(tb_q_indices) == len(q16), f"Length mismatch: {len(tb_q_indices)} vs {len(q16)}"

    # Confirm molecule_id + row_in_file alignment
    for loc_i, qi in enumerate(tb_q_indices):
        row_in_f = int(qm["row_in_file"].iloc[qi])
        assert str(qm["molecule_id"].iloc[qi]) == str(q16["molecule_id"].iloc[row_in_f])
        ad_raw = str(q16["query_adduct"].iloc[row_in_f] or "")
        ad = norm_adduct(ad_raw) or ad_raw.strip()
        z, nm, shift = ADDUCTS.get(ad, (0, 0, 0.0))
        pol = 1 if z > 0 else (-1 if z < 0 else 0)
        prec = float(q16["precursor_mz"].iloc[row_in_f])
        qm.at[qi, "adduct"] = ad
        qm.at[qi, "polarity"] = np.int8(pol)
        qm.at[qi, "neutral_mass"] = np.float32(prec - shift) if (nm == 1 and abs(z) == 1) else np.float32(np.nan)
        qm.at[qi, "usable_monomer"] = bool((nm == 1) and (abs(z) == 1))

    # Extract CSR peaks for these 73 rows so Colab L4 can re-embed ms2ds_v4 with true polarity
    tb_rows_in_f = qm["row_in_file"].iloc[tb_q_indices].to_numpy(dtype=np.int64)
    ptr, mz_cat, it_cat, _ = _extract_clean_peaks(
        [q16["ms2_mzs"].iloc[r] for r in tb_rows_in_f],
        [q16["ms2_normalized_intensities"].iloc[r] for r in tb_rows_in_f],
    )
    tb_pol = qm["polarity"].iloc[tb_q_indices].to_numpy(dtype=np.int8)
    tb_prec = qm["precursor_mz"].iloc[tb_q_indices].to_numpy(dtype=np.float32)
    log(
        f"[queries] repaired {len(tb_q_indices)} timsbench up_to_16 scans "
        f"(pos={(tb_pol > 0).sum()}, neg={(tb_pol < 0).sum()})"
    )
    arrays = {
        "tb_q_idx": tb_q_indices.astype(np.int32),
        "tb_precursor_mz": tb_prec,
        "tb_polarity": tb_pol,
        "tb_peak_ptr": ptr,
        "tb_peak_mz": mz_cat,
        "tb_peak_it": it_cat,
    }
    return qm, arrays


def main() -> None:
    t0 = time.time()
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    DC.assert_no_casmi(list(DC.DEV_DATASETS))

    exp1_manifest = verify_exp1_assets()
    (PACK_DIR / "exp1_asset_manifest.json").write_text(json.dumps(exp1_manifest, indent=2) + "\n")

    exp1_ref = pd.read_parquet(EXP1_PACK_DIR / "ref_meta.parquet", columns=["molecule_key"])
    exp1_keys = set(exp1_ref["molecule_key"].astype(str).tolist())
    log(f"Exp 1 Pool A combined unique keys: {len(exp1_keys):,}")

    pool_b_meta, pool_b_arr = build_pool_b(exp1_keys)
    excl_for_c = exp1_keys | set(pool_b_meta["molecule_key"].astype(str).tolist()) | set(pool_b_meta["ik14"].astype(str).tolist())
    pool_c_meta, pool_c_arr = build_pool_c(excl_for_c)
    q_meta_v2, tb_arr = build_repaired_query_meta()

    pool_b_meta.to_parquet(PACK_DIR / "pool_b_meta.parquet", index=False)
    pool_c_meta.to_parquet(PACK_DIR / "pool_c_meta.parquet", index=False)
    q_meta_v2.to_parquet(PACK_DIR / "query_meta_v2.parquet", index=False)

    pack_npz = PACK_DIR / "delta_spectra_pack.npz"
    np.savez(pack_npz, **pool_b_arr, **pool_c_arr, **tb_arr)
    sz_mb = pack_npz.stat().st_size / (1024 * 1024)

    info = {
        "schema_version": "w18b_c2a_delta_pack/v1",
        "pool_a_ref_rows": int(len(exp1_ref)),
        "pool_a_unique_keys": int(len(exp1_keys)),
        "pool_b_rows": int(len(pool_b_meta)),
        "pool_b_unique_keys": int(pool_b_meta["molecule_key"].nunique()),
        "pool_b_metasci_rows": int((pool_b_meta["source"] == "metasci").sum()),
        "pool_b_extlib_rows": int((pool_b_meta["source"] == "extlib").sum()),
        "pool_c_rows": int(len(pool_c_meta)),
        "pool_c_unique_keys": int(pool_c_meta["ik14"].nunique()),
        "pool_c_pos_rows": int((pool_c_meta["polarity"] > 0).sum()),
        "pool_c_neg_rows": int((pool_c_meta["polarity"] < 0).sum()),
        "total_unique_keys_union": int(len(excl_for_c) + pool_c_meta["ik14"].nunique()),
        "n_queries": int(len(q_meta_v2)),
        "tb_repaired_u16_scans": int(len(tb_arr["tb_q_idx"])),
        "delta_pack_mb": round(sz_mb, 2),
        "delta_pack_sha256": sha256_file(pack_npz),
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "seconds": round(time.time() - t0, 1),
    }
    (PACK_DIR / "delta_pack_info.json").write_text(json.dumps(info, indent=2) + "\n")
    log(f"DONE building delta pack ({sz_mb:.1f} MB) in {info['seconds']}s:\n{json.dumps(info, indent=2)}")


if __name__ == "__main__":
    main()
