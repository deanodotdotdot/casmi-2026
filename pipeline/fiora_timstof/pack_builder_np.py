"""Stage-1 leak-free timsTOF-NP REAL-spectra pack builder for Wave 25A (`w25a-timstof-np-fwd-finetune`).

Scientific discovery addressed:
  `w18b` (`FIORA-timsTOF v2`) banned ALL 4 `dev04` datasets (including `gnps_timstof_stress` and
  `public_natural_products`), leaving `0` real non-`e180` `gnps timsTOF` molecules and `0` `dev04`
  Public Natural Products in training (`instrument_emb['timsTOF']` learned ~100% from synthetic
  `enveda-180` screening compounds).

Stage-1 anti-leakage design (0 CU, 0 CASMI reads, 0 `sealed_1_3` reads, 0 NIST, 0 simulated):
  UNLOCKS:
    - Real non-`e180` `gnps timsTOF` spectra (`~5,700` unique `IK14` / `~15,300` real timsTOF spectra)
    - `dev04` Public Natural Products (`~3,070` newly unlocked NP `IK14` / `~180k` real QTOF/Orbitrap spectra)
    - Newly unlocked `extlib_gapfill_0iso.parquet` real spectra (`~32k` vs `12.5k` in `w18b`)
  STRICTLY EXCLUDES (`0` `IK14` overlap, verified on BOTH table columns AND fresh RDKit stereo-free `IK14`!):
    1. ALL `250` `enveda-np-examples` (`168` `dev04` Enveda NP + `~82` held-out Enveda NP) +
       `enveda_natural_products/3a087f5cd97bb869/answers.parquet`
    2. ALL `TIMS Bench` plant standards (`tims_bench:plant_spikein_lib` +
       `timsbench_plant_standards/8b1bbda511116c24/answers.parquet`)
    3. ALL `final_slice_t1.txt` protected keys (resolved via `tier1.json` + `alias_keys_t1.json`)
    4. ALL `exclude_keys.txt` & `exclude_alias_keys.txt` (guarantees `0` CASMI 2022 / CASMI 2017 overlap
       WITHOUT ever reading a single CASMI file!)
    5. Zero-shot MetaSci holdout (`metasci_clean.parquet` is NOT ingested into Stage-1 training, AND the
       `~109` MetaSci `IK14` molecules unseen by `w18b` & outside bans 1–4 are explicitly banned from
       `combined.parquet`/`extlib_gapfill` and saved to `metasci_zs.npz` for 100% zero-shot Bruker
       timsTOF Pro 2 evaluation of BOTH `w18b` and Stage 1!)

Leak-free stratified validation split (guaranteed `0` overlap with `w18b` train AND `0` train/val overlap):
  - Any molecule whose `IK14` was in `w18b` train stays strictly in Stage-1 train (`is_val=False`).
  - Any molecule whose `IK14` was in `w18b` val stays in Stage-1 val (`is_val=True`).
  - Newly unlocked molecules (`IK14` absent from `w18b`) use a `10%` `IK14`-disjoint val split,
    yielding `~570` real `gnps timsTOF` val molecules (`~1,500` spectra) + `~300+` newly unlocked
    `Public NP` val molecules, 100% unseen by BOTH `w18b` and Stage 1!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import identity as ID  # noqa: E402
from pipeline.fiora_timstof.chemistry import (  # noqa: E402
    ADDUCTS,
    COMPETITION_ADDUCTS,
    INSTRUMENTS,
    adduct_id,
    ce_features,
    instrument_id,
    strip_stereo,
)
from pipeline.fiora_timstof.pack_builder import (  # noqa: E402
    MAX_PEAKS_PER_SPEC,
    _filter_top_peaks,
    _guard_path,
    _hash01,
    _log,
    _mol_worker,
    _sha256_file,
)
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HOLDOUT_EVAL_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
}
UNLOCKED_TAG_DATASETS: dict[str, str] = {
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
NEW_UNLOCKED_VAL_FRACTION = 0.10


def _rdkit_ik14_set(smiles_iter: Any) -> set[str]:
    """Compute fresh stereo-free RDKit InChIKey[:14] set from an iterable of SMILES strings."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    for raw in set(str(s) for s in smiles_iter if s is not None and str(s).strip()):
        canon = strip_stereo(raw)
        if not canon:
            continue
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            continue
        try:
            ik = (Chem.MolToInchiKey(mol) or "")[:14]
        except Exception:
            ik = ""
        if len(ik) == 14:
            out.add(ik)
    return out


def _collect_keys_14(values: Any) -> set[str]:
    out: set[str] = set()
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if len(s) >= 14:
            out.add(s[:14])
    return out


def build_stage1_ban_sets(
    opened: list[dict[str, Any]],
    *,
    holdout_metasci_unseen: bool = True,
) -> dict[str, Any]:
    """Build Stage-1 ban sets (0 CASMI reads) + w18b split maps + MetaSci zero-shot holdout."""
    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    for fname in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "exclude_keys.txt", "exclude_alias_keys.txt"):
        p = _guard_path(frozen / fname)
        opened.append({"path": str(p), "role": "ban_source", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})

    banned_base, st_base = collect_banned_keys(ROOT, include_dev04=False)
    prot = ID.load_protected(frozen)
    prot14 = _collect_keys_14(prot["keys"])
    assert set(prot["keys"]) <= banned_base, "protected final_slice_t1 keys missing from banned_base"
    base14 = _collect_keys_14(banned_base)

    # 1. Holdout evaluation answers: Enveda NP + TIMS Bench (column keys + fresh RDKit IK14)
    eval_holdout_ik14: dict[str, set[str]] = {}
    for ds, h in HOLDOUT_EVAL_DATASETS.items():
        p = _guard_path(INPUTS / "evaluation" / ds / h / "answers.parquet")
        opened.append({"path": str(p), "role": f"stage1_ban:{ds}", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        a = pq.read_table(p, columns=["metric_key", "plain_ik14", "answer_smiles"]).to_pandas()
        ks = (
            _collect_keys_14(a["metric_key"].dropna())
            | _collect_keys_14(a["plain_ik14"].dropna())
            | _rdkit_ik14_set(a["answer_smiles"].dropna())
        )
        eval_holdout_ik14[ds] = ks

    # 2. ALL enveda-np-examples (250 mols incl. ~80 held-out) & ALL tims_bench:plant_spikein_lib in combined.parquet
    comb_path = _guard_path(INPUTS / "clean" / "combined.parquet")
    pf_c = pq.ParquetFile(comb_path)
    env_comb_ik: set[str] = set()
    env_comb_smi: list[str] = []
    tims_comb_ik: set[str] = set()
    tims_comb_smi: list[str] = []
    for rg in range(pf_c.metadata.num_row_groups):
        df = pf_c.read_row_group(rg, columns=["ingest_lib", "inchikey14", "molecule_key", "normalized_smiles"]).to_pandas()
        m_env = df["ingest_lib"].astype(str) == "enveda-np-examples"
        if m_env.any():
            sub = df.loc[m_env]
            env_comb_ik |= _collect_keys_14(sub["inchikey14"].dropna()) | _collect_keys_14(sub["molecule_key"].dropna())
            env_comb_smi.extend(sub["normalized_smiles"].dropna().astype(str).tolist())
        m_tims = df["ingest_lib"].astype(str) == "tims_bench:plant_spikein_lib"
        if m_tims.any():
            sub = df.loc[m_tims]
            tims_comb_ik |= _collect_keys_14(sub["inchikey14"].dropna()) | _collect_keys_14(sub["molecule_key"].dropna())
            tims_comb_smi.extend(sub["normalized_smiles"].dropna().astype(str).tolist())

    enveda_all14 = eval_holdout_ik14["enveda_natural_products"] | env_comb_ik | _rdkit_ik14_set(env_comb_smi)
    timsbench_all14 = eval_holdout_ik14["timsbench_plant_standards"] | tims_comb_ik | _rdkit_ik14_set(tims_comb_smi)

    # 3. Read-only w18b pack molecule split (so ZERO w18b-trained molecules ever enter Stage-1 val!)
    w18b_mols_path = _guard_path(INPUTS / "w18b_c2a_fiora_ik14_v2" / "pack" / "molecules.parquet")
    if not w18b_mols_path.is_file():
        raise FileNotFoundError(f"Missing w18b pack molecules.parquet for leak-free split lock: {w18b_mols_path}")
    opened.append({
        "path": str(w18b_mols_path),
        "role": "w18b_split_reference",
        "bytes": w18b_mols_path.stat().st_size,
        "sha256": _sha256_file(w18b_mols_path),
    })
    w18b_mols = pq.read_table(w18b_mols_path, columns=["ik14", "is_val"]).to_pandas()
    w18b_train14 = _collect_keys_14(w18b_mols.loc[~w18b_mols["is_val"].astype(bool), "ik14"])
    w18b_val14 = _collect_keys_14(w18b_mols.loc[w18b_mols["is_val"].astype(bool), "ik14"])
    assert len(w18b_train14 & w18b_val14) == 0, "w18b reference pack has train/val overlap!"
    w18b_all14 = w18b_train14 | w18b_val14

    # 4. Read-only stratification tags for unlocked dev04 Public NP & GNPS timsTOF (NOT banned in Stage 1!)
    unlocked_tag14: dict[str, set[str]] = {}
    for ds, h in UNLOCKED_TAG_DATASETS.items():
        p = _guard_path(INPUTS / "evaluation" / ds / h / "answers.parquet")
        opened.append({"path": str(p), "role": f"unlocked_tag_only:{ds}", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        a = pq.read_table(p, columns=["metric_key", "plain_ik14"]).to_pandas()
        unlocked_tag14[ds] = _collect_keys_14(a["metric_key"].dropna()) | _collect_keys_14(a["plain_ik14"].dropna())

    core_ban14 = base14 | enveda_all14 | timsbench_all14

    # 5. Zero-shot MetaSci Bruker timsTOF Pro 2 holdout (unseen by w18b AND not in core_ban14)
    ms_path = _guard_path(INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet")
    opened.append({
        "path": str(ms_path),
        "role": "metasci_zero_shot_holdout",
        "bytes": ms_path.stat().st_size,
        "sha256": _sha256_file(ms_path),
    })
    ms_df = pq.read_table(
        ms_path,
        columns=[
            "ingest_lib", "normalized_smiles", "inchikey14", "molecule_key",
            "instrument_class", "instrument_type", "adduct", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ],
    ).to_pandas()
    ms_df["ik14_col"] = ms_df["inchikey14"].fillna("").astype(str).str[:14]
    ms_df["mk14_col"] = ms_df["molecule_key"].fillna("").astype(str).str[:14]
    # Fresh RDKit IK14 per MetaSci SMILES
    ms_canon_map: dict[str, tuple[str | None, str, float]] = {}
    for raw in sorted(ms_df["normalized_smiles"].dropna().astype(str).unique()):
        _r, canon, ik14, _m, mass, _na = _mol_worker([raw])[0]
        ms_canon_map[raw] = (canon, ik14, mass)
    ms_df["canon_smiles"] = ms_df["normalized_smiles"].map(lambda s: ms_canon_map.get(str(s), (None, "", 0.0))[0])
    ms_df["rdkit_ik14"] = ms_df["normalized_smiles"].map(lambda s: ms_canon_map.get(str(s), (None, "", 0.0))[1])
    ms_df["mol_mass"] = ms_df["normalized_smiles"].map(lambda s: ms_canon_map.get(str(s), (None, "", 0.0))[2])
    ms_valid = (
        ms_df["canon_smiles"].notna()
        & (ms_df["rdkit_ik14"].str.len() == 14)
        & ms_df["adduct"].isin(set(COMPETITION_ADDUCTS))
        & (ms_df["num_peaks"] >= 1)
    )
    ms_unseen_mask = (
        ms_valid
        & (~ms_df["rdkit_ik14"].isin(w18b_all14))
        & (~ms_df["ik14_col"].isin(w18b_all14))
        & (~ms_df["mk14_col"].isin(w18b_all14))
        & (~ms_df["rdkit_ik14"].isin(core_ban14))
        & (~ms_df["ik14_col"].isin(core_ban14))
        & (~ms_df["mk14_col"].isin(core_ban14))
    )
    ms_zs_df = ms_df.loc[ms_unseen_mask].copy().reset_index(drop=True)
    metasci_zs14 = (
        _collect_keys_14(ms_zs_df["rdkit_ik14"])
        | _collect_keys_14(ms_zs_df["ik14_col"])
        | _collect_keys_14(ms_zs_df["mk14_col"])
    )

    full_ban14 = core_ban14 | (metasci_zs14 if holdout_metasci_unseen else set())

    return {
        "full_ban14": full_ban14,
        "base14": base14,
        "prot14": prot14,
        "enveda_all14": enveda_all14,
        "timsbench_all14": timsbench_all14,
        "metasci_zs14": metasci_zs14,
        "metasci_zs_df": ms_zs_df,
        "w18b_train14": w18b_train14,
        "w18b_val14": w18b_val14,
        "w18b_all14": w18b_all14,
        "pub_np_tag14": unlocked_tag14["public_natural_products"],
        "gnps_tag14": unlocked_tag14["gnps_timstof_stress"],
        "ban_stats": {
            **st_base,
            "protected_final_slice_t1_keys": len(prot14),
            "enveda_eval_ik14": len(eval_holdout_ik14["enveda_natural_products"]),
            "enveda_np_examples_all_ik14": len(enveda_all14),
            "timsbench_eval_ik14": len(eval_holdout_ik14["timsbench_plant_standards"]),
            "timsbench_all_ik14": len(timsbench_all14),
            "metasci_zs_holdout_ik14": len(metasci_zs14),
            "metasci_zs_holdout_spectra": int(len(ms_zs_df)),
            "stage1_full_ban_ik14": len(full_ban14),
            "holdout_metasci_unseen": bool(holdout_metasci_unseen),
            "casmi_files_read": 0,
        },
    }


def _pack_metasci_zs(ms_zs_df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Pack the 100% zero-shot MetaSci Bruker timsTOF Pro 2 holdout into CSR `.npz` + `.parquet`."""
    canon_to_idx: dict[str, tuple[int, str, float]] = {}
    for csmi, ik14, mass in zip(ms_zs_df["canon_smiles"], ms_zs_df["rdkit_ik14"], ms_zs_df["mol_mass"]):
        if csmi not in canon_to_idx:
            canon_to_idx[str(csmi)] = (len(canon_to_idx), str(ik14), float(mass))

    mols_rows = sorted(
        [(idx, csmi, ik14, mass) for csmi, (idx, ik14, mass) in canon_to_idx.items()],
        key=lambda r: r[0],
    )
    ms_mols_df = pd.DataFrame(mols_rows, columns=["mol_idx", "canonical_smiles", "ik14", "mol_mass"])

    mol_idx_arr = np.array([canon_to_idx[str(s)][0] for s in ms_zs_df["canon_smiles"]], dtype=np.int32)
    add_arr = np.array([adduct_id(a) for a in ms_zs_df["adduct"]], dtype=np.int8)
    inst_arr = np.full(len(ms_zs_df), 1, dtype=np.int8)  # Bruker timsTOF Pro 2
    ce_k = np.zeros(len(ms_zs_df), dtype=np.int8)
    ce_min = np.zeros(len(ms_zs_df), dtype=np.float32)
    ce_ev = np.zeros(len(ms_zs_df), dtype=np.float32)
    ce_max = np.zeros(len(ms_zs_df), dtype=np.float32)
    ce_kn = np.zeros(len(ms_zs_df), dtype=np.bool_)
    for i, ce in enumerate(ms_zs_df["collision_energy_ev"]):
        ck, cmin, cmean, cmax, ckn = ce_features(ce)
        ce_k[i], ce_min[i], ce_ev[i], ce_max[i], ce_kn[i] = ck, cmin, cmean, cmax, ckn
    prec_arr = ms_zs_df["precursor_mz"].fillna(0.0).to_numpy(dtype=np.float32)

    m_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    keep: list[int] = []
    for idx, (mzs, ints) in enumerate(zip(ms_zs_df["ms2_mzs"], ms_zs_df["ms2_normalized_intensities"])):
        pm, pi = _filter_top_peaks(mzs, ints, MAX_PEAKS_PER_SPEC)
        if len(pm) == 0:
            continue
        m_list.append(pm)
        i_list.append(pi)
        keep.append(idx)

    kidx = np.asarray(keep, dtype=np.int64)
    ptr = np.zeros(len(kidx) + 1, dtype=np.int64)
    for k, pm in enumerate(m_list):
        ptr[k + 1] = ptr[k] + len(pm)
    peak_mz = np.concatenate(m_list).astype(np.float32) if m_list else np.zeros(0, dtype=np.float32)
    peak_int = np.concatenate(i_list).astype(np.float16) if i_list else np.zeros(0, dtype=np.float16)

    mp = out_dir / "metasci_zs_molecules.parquet"
    sp = out_dir / "metasci_zs.npz"
    pq.write_table(pa.Table.from_pandas(ms_mols_df, preserve_index=False), mp, compression="zstd")
    np.savez_compressed(
        sp,
        peak_ptr=ptr,
        peak_mz=peak_mz,
        peak_int=peak_int,
        mol_idx=mol_idx_arr[kidx],
        adduct=add_arr[kidx],
        instrument=inst_arr[kidx],
        ce_kind=ce_k[kidx],
        ce_min=ce_min[kidx],
        ce_ev=ce_ev[kidx],
        ce_max=ce_max[kidx],
        ce_known=ce_kn[kidx],
        prec_mz=prec_arr[kidx],
    )
    return {
        "n_molecules": int(len(ms_mols_df)),
        "n_spectra": int(len(kidx)),
        "by_adduct": {ADDUCTS[i]: int((add_arr[kidx] == i).sum()) for i in range(len(ADDUCTS)) if (add_arr[kidx] == i).any()},
        "files": {
            "metasci_zs_molecules.parquet": {"bytes": mp.stat().st_size, "sha256": _sha256_file(mp)},
            "metasci_zs.npz": {"bytes": sp.stat().st_size, "sha256": _sha256_file(sp)},
        },
    }


def build_stage1_pack(
    out_dir: Path,
    *,
    n_proc: int = 8,
    max_spectra_per_mol_adduct: int = 12,
    max_e180_per_mol_adduct: int = 4,
    holdout_metasci_unseen: bool = True,
    new_unlocked_val_frac: float = NEW_UNLOCKED_VAL_FRACTION,
) -> dict[str, Any]:
    """Build Stage-1 timsTOF-NP leak-free real-spectra pack (0 CU, 0 CASMI reads)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opened: list[dict[str, Any]] = []

    _log("Building Stage-1 leak-free ban sets (0 CASMI reads, 0 sealed_1_3 reads)...")
    bans = build_stage1_ban_sets(opened, holdout_metasci_unseen=holdout_metasci_unseen)
    full_ban14: set[str] = bans["full_ban14"]
    enveda_all14: set[str] = bans["enveda_all14"]
    timsbench_all14: set[str] = bans["timsbench_all14"]
    prot14: set[str] = bans["prot14"]
    base14: set[str] = bans["base14"]
    metasci_zs14: set[str] = bans["metasci_zs14"]
    w18b_train14: set[str] = bans["w18b_train14"]
    w18b_val14: set[str] = bans["w18b_val14"]
    w18b_all14: set[str] = bans["w18b_all14"]
    pub_np_tag14: set[str] = bans["pub_np_tag14"]
    gnps_tag14: set[str] = bans["gnps_tag14"]

    _log(
        f"  Stage-1 ban={len(full_ban14):,} IK14s (base={len(base14):,}, enveda_all={len(enveda_all14):,}, "
        f"timsbench_all={len(timsbench_all14):,}, final_slice_t1={len(prot14):,}, metasci_zs={len(metasci_zs14):,})"
    )

    # Save zero-shot MetaSci holdout pack first
    ms_zs_info = _pack_metasci_zs(bans["metasci_zs_df"], out_dir)
    _log(f"  Saved MetaSci zero-shot holdout: {ms_zs_info['n_molecules']} mols, {ms_zs_info['n_spectra']} Bruker timsTOF spectra")

    allowed_adducts = set(COMPETITION_ADDUCTS)
    dfs: list[pd.DataFrame] = []

    def _load_real_table(path: Path, source_tag: str) -> None:
        p = _guard_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing required real-spectra source: {p}")
        opened.append({"path": str(p), "role": f"real_spectra:{source_tag}", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        cols = [
            "ingest_lib", "normalized_smiles", "inchikey14", "molecule_key",
            "instrument_class", "instrument_type", "adduct", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ]
        pf = pq.ParquetFile(p)
        kept_chunks = []
        n_read = 0
        n_kept = 0
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            n_read += len(df)
            lib_str = df["ingest_lib"].fillna("").astype(str)
            lib_lower = lib_str.str.lower()
            assert not lib_lower.str.contains("nist").any(), f"NIST spectrum detected in {p}!"
            # Belt-and-suspenders library filter: drop enveda-np-examples and tims_bench directly by ingest_lib too
            m_ok = (
                df["adduct"].isin(allowed_adducts)
                & (lib_str != "enveda-np-examples")
                & (lib_str != "tims_bench:plant_spikein_lib")
                & df["normalized_smiles"].notna()
                & (df["num_peaks"] >= 1)
            )
            df = df.loc[m_ok]
            if df.empty:
                continue
            mk14 = df["molecule_key"].fillna("").astype(str).str[:14]
            ik14 = df["inchikey14"].fillna("").astype(str).str[:14]
            not_banned = ~(mk14.isin(full_ban14) | ik14.isin(full_ban14))
            df = df.loc[not_banned]
            if df.empty:
                continue
            df = df.copy()
            df["source_tag"] = source_tag
            kept_chunks.append(df)
            n_kept += len(df)
        if kept_chunks:
            dfs.append(pd.concat(kept_chunks, ignore_index=True))
        _log(f"  {source_tag}: read={n_read:,}, pre-filtered kept={n_kept:,}")

    _load_real_table(INPUTS / "clean" / "combined.parquet", "combined")
    _load_real_table(INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet", "extlib_gapfill")

    raw_df = pd.concat(dfs, ignore_index=True)
    _log(f"Total pre-filtered real spectra: {len(raw_df):,}, unique raw SMILES: {raw_df['normalized_smiles'].nunique():,}")

    # Stereo-free canonicalization + fresh RDKit IK14 audit in parallel
    uniq_smiles = sorted(raw_df["normalized_smiles"].astype(str).unique())
    chunk_sz = max(1, (len(uniq_smiles) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [uniq_smiles[i : i + chunk_sz] for i in range(0, len(uniq_smiles), chunk_sz)]
    _log(f"Canonicalizing & auditing {len(uniq_smiles):,} unique structures on {n_proc} workers...")
    mol_info: dict[str, tuple[str, str, str, float]] = {}
    n_invalid = 0
    n_ik_drop = 0
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for res in ex.map(_mol_worker, chunks):
            for raw, canon, ik14, murcko, mass, _na in res:
                if canon is None or len(ik14) != 14:
                    n_invalid += 1
                    continue
                if ik14 in full_ban14:
                    n_ik_drop += 1
                    continue
                mol_info[raw] = (canon, ik14, murcko, mass)

    _log(f"Structure audit done: kept_raw={len(mol_info):,}, dropped_invalid={n_invalid:,}, dropped_rdkit_ik14={n_ik_drop:,}")

    # Deduplicate by stereo-free canonical SMILES and assign leak-free IK14-disjoint split!
    # Rule:
    #   - If ik14 in w18b_train14 -> is_val = False (ZERO w18b-trained mols ever enter val!)
    #   - Else if ik14 in w18b_val14 -> is_val = True
    #   - Else (newly unlocked mol!) -> is_val = _hash01("w25a_stage1_val|ik14|" + ik14) < new_unlocked_val_frac
    canon_to_mol: dict[str, tuple[int, str, str, float, bool, bool, bool, bool]] = {}
    raw_to_mol_idx: dict[str, int] = {}
    for raw, (canon, ik14, murcko, mass) in mol_info.items():
        if canon not in canon_to_mol:
            is_new = ik14 not in w18b_all14
            if ik14 in w18b_train14:
                is_val = False
            elif ik14 in w18b_val14:
                is_val = True
            else:
                is_val = _hash01(f"w25a_stage1_val|ik14|{ik14}") < new_unlocked_val_frac
            in_pub_np = ik14 in pub_np_tag14
            in_gnps = ik14 in gnps_tag14
            canon_to_mol[canon] = (len(canon_to_mol), ik14, murcko, mass, is_val, is_new, in_pub_np, in_gnps)
        raw_to_mol_idx[raw] = canon_to_mol[canon][0]

    raw_df["mol_idx"] = raw_df["normalized_smiles"].map(raw_to_mol_idx)
    raw_df = raw_df.dropna(subset=["mol_idx"]).copy()
    raw_df["mol_idx"] = raw_df["mol_idx"].astype(np.int32)
    raw_df["is_e180"] = (raw_df["ingest_lib"].astype(str) == "enveda-180").to_numpy(dtype=np.bool_)

    # Cap redundant spectra per (mol_idx, adduct, is_e180)
    if max_spectra_per_mol_adduct > 0:
        rng = np.random.default_rng(20261213)
        perm = rng.permutation(len(raw_df))
        raw_df = raw_df.iloc[perm].reset_index(drop=True)
        grp_rank = raw_df.groupby(["mol_idx", "adduct", "is_e180"]).cumcount().to_numpy()
        cap_per_row = np.where(
            raw_df["is_e180"].to_numpy(),
            min(max_e180_per_mol_adduct, max_spectra_per_mol_adduct),
            max_spectra_per_mol_adduct,
        )
        raw_df = raw_df.loc[grp_rank < cap_per_row].reset_index(drop=True)

    mol_rows = [
        (idx, canon, ik14, murcko, mass, is_val, is_new, in_pub_np, in_gnps)
        for canon, (idx, ik14, murcko, mass, is_val, is_new, in_pub_np, in_gnps) in canon_to_mol.items()
    ]
    mol_rows.sort(key=lambda r: r[0])
    mols_df = pd.DataFrame(
        mol_rows,
        columns=[
            "mol_idx", "canonical_smiles", "ik14", "murcko", "mol_mass",
            "is_val", "is_unlocked_new", "in_pub_np_dev04", "in_gnps_dev04",
        ],
    )

    # HARD ANTI-LEAKAGE ASSERTIONS!
    all_ik = set(mols_df["ik14"])
    train_ik = set(mols_df.loc[~mols_df["is_val"], "ik14"])
    val_ik = set(mols_df.loc[mols_df["is_val"], "ik14"])
    ov_full_ban = len(all_ik & full_ban14)
    ov_enveda = len(all_ik & enveda_all14)
    ov_tims = len(all_ik & timsbench_all14)
    ov_final_t1 = len(all_ik & prot14)
    ov_base_excl = len(all_ik & base14)
    ov_metasci_zs = len(all_ik & metasci_zs14)
    ov_train_val = len(train_ik & val_ik)
    ov_val_w18b_tr = len(val_ik & w18b_train14)

    assert ov_full_ban == 0, f"LEAKAGE: full_ban overlap={ov_full_ban}"
    assert ov_enveda == 0, f"LEAKAGE: enveda overlap={ov_enveda}"
    assert ov_tims == 0, f"LEAKAGE: timsbench overlap={ov_tims}"
    assert ov_final_t1 == 0, f"LEAKAGE: final_slice_t1 overlap={ov_final_t1}"
    assert ov_base_excl == 0, f"LEAKAGE: exclude_keys/alias overlap={ov_base_excl}"
    if holdout_metasci_unseen:
        assert ov_metasci_zs == 0, f"LEAKAGE: metasci_zs overlap={ov_metasci_zs}"
    assert ov_train_val == 0, f"LEAKAGE: train_val overlap={ov_train_val}"
    assert ov_val_w18b_tr == 0, f"LEAKAGE: val vs w18b_train overlap={ov_val_w18b_tr}"

    _log(
        f"ANTI-LEAKAGE VERIFIED: unique_mols={len(mols_df):,} (val={int(mols_df['is_val'].sum()):,}, "
        f"newly_unlocked={int(mols_df['is_unlocked_new'].sum()):,}), "
        f"ov_enveda=0, ov_timsbench=0, ov_final_slice_t1=0, ov_exclude_keys=0, ov_metasci_zs={ov_metasci_zs}, "
        f"ov_train_val=0, ov_val_w18b_train=0"
    )

    mol_is_val = mols_df["is_val"].to_numpy(dtype=np.bool_)
    mol_is_new = mols_df["is_unlocked_new"].to_numpy(dtype=np.bool_)
    mol_in_pub_np = mols_df["in_pub_np_dev04"].to_numpy(dtype=np.bool_)

    n_spec = len(raw_df)
    mol_idx_arr = raw_df["mol_idx"].to_numpy(dtype=np.int32)
    add_arr = np.array([adduct_id(a) for a in raw_df["adduct"]], dtype=np.int8)
    inst_arr = np.array(
        [instrument_id(ic, it) for ic, it in zip(raw_df["instrument_class"], raw_df["instrument_type"])],
        dtype=np.int8,
    )
    ce_k_arr = np.zeros(n_spec, dtype=np.int8)
    ce_min_arr = np.zeros(n_spec, dtype=np.float32)
    ce_v_arr = np.zeros(n_spec, dtype=np.float32)
    ce_max_arr = np.zeros(n_spec, dtype=np.float32)
    ce_kn_arr = np.zeros(n_spec, dtype=np.bool_)
    for idx, ce in enumerate(raw_df["collision_energy_ev"]):
        ck, cmin, cmean, cmax, ckn = ce_features(ce)
        ce_k_arr[idx], ce_min_arr[idx], ce_v_arr[idx], ce_max_arr[idx], ce_kn_arr[idx] = ck, cmin, cmean, cmax, ckn

    prec_arr = raw_df["precursor_mz"].fillna(0.0).to_numpy(dtype=np.float32)
    is_e180_arr = raw_df["is_e180"].to_numpy(dtype=np.bool_)
    is_val_arr = mol_is_val[mol_idx_arr]
    is_new_arr = mol_is_new[mol_idx_arr]
    is_timstof_np_arr = (inst_arr == 1) & (~is_e180_arr)
    is_pub_np_unlocked_arr = mol_in_pub_np[mol_idx_arr] & is_new_arr & (~is_e180_arr)

    _log(f"Packing {n_spec:,} cleaned real spectra into CSR arrays...")
    m_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    keep_rows: list[int] = []
    mzs_col = raw_df["ms2_mzs"].tolist()
    its_col = raw_df["ms2_normalized_intensities"].tolist()
    for idx in range(n_spec):
        pm, pi = _filter_top_peaks(mzs_col[idx], its_col[idx], MAX_PEAKS_PER_SPEC)
        if len(pm) == 0:
            continue
        m_list.append(pm)
        i_list.append(pi)
        keep_rows.append(idx)

    keep_idx = np.asarray(keep_rows, dtype=np.int64)
    n_final = len(keep_idx)
    peak_ptr = np.zeros(n_final + 1, dtype=np.int64)
    for k, pm in enumerate(m_list):
        peak_ptr[k + 1] = peak_ptr[k] + len(pm)
    peak_mz = np.concatenate(m_list).astype(np.float32) if m_list else np.zeros(0, dtype=np.float32)
    peak_int = np.concatenate(i_list).astype(np.float16) if i_list else np.zeros(0, dtype=np.float16)

    kept_mols = mol_idx_arr[keep_idx]
    kept_e180 = is_e180_arr[keep_idx]
    kept_tims_np = is_timstof_np_arr[keep_idx]
    kept_new = is_new_arr[keep_idx]
    kept_pub_np = is_pub_np_unlocked_arr[keep_idx]
    kept_val = is_val_arr[keep_idx]
    kept_add = add_arr[keep_idx]
    kept_inst = inst_arr[keep_idx]
    kept_ce_k = ce_k_arr[keep_idx]

    has_non_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_timstof_np = np.zeros(len(mols_df), dtype=np.bool_)
    has_non_e180[kept_mols[~kept_e180]] = True
    has_e180[kept_mols[kept_e180]] = True
    has_timstof_np[kept_mols[kept_tims_np]] = True
    mols_df["has_non_e180"] = has_non_e180
    mols_df["has_e180"] = has_e180
    mols_df["has_timstof_np"] = has_timstof_np

    mols_path = out_dir / "molecules.parquet"
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), mols_path, compression="zstd")

    spec_path = out_dir / "spectra.npz"
    np.savez_compressed(
        spec_path,
        peak_ptr=peak_ptr,
        peak_mz=peak_mz,
        peak_int=peak_int,
        mol_idx=kept_mols,
        adduct=kept_add,
        instrument=kept_inst,
        ce_kind=kept_ce_k,
        ce_min=ce_min_arr[keep_idx],
        ce_ev=ce_v_arr[keep_idx],
        ce_max=ce_max_arr[keep_idx],
        ce_known=ce_kn_arr[keep_idx],
        prec_mz=prec_arr[keep_idx],
        is_e180=kept_e180,
        is_timstof_np=kept_tims_np,
        is_unlocked_new=kept_new,
        is_pub_np_unlocked=kept_pub_np,
        is_val=kept_val,
    )

    src_counts = raw_df.iloc[keep_idx]["source_tag"].value_counts().to_dict()
    manifest = {
        "schema_version": "w25a_fiora_timstof_np_pack/v1",
        "stage": "stage1_leak_free_proof",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 2),
        "real_spectra_only": True,
        "zero_simulated_spectra": True,
        "zero_nist": True,
        "casmi_files_read": 0,
        "val_split_mode": f"w18b_locked_plus_new_unlocked_ik14_disjoint_{int(round(new_unlocked_val_frac * 100))}pct",
        "anti_leakage": {
            **bans["ban_stats"],
            "dropped_invalid_rdkit": n_invalid,
            "dropped_rdkit_ik14_recheck": n_ik_drop,
            "final_ik14_overlap_with_full_ban": ov_full_ban,
            "final_ik14_overlap_with_enveda_all": ov_enveda,
            "final_ik14_overlap_with_timsbench_all": ov_tims,
            "final_ik14_overlap_with_final_slice_t1": ov_final_t1,
            "final_ik14_overlap_with_exclude_keys": ov_base_excl,
            "final_ik14_overlap_with_metasci_zs": ov_metasci_zs,
            "train_val_ik14_overlap": ov_train_val,
            "val_vs_w18b_train_ik14_overlap": ov_val_w18b_tr,
        },
        "counts": {
            "unique_molecules": int(len(mols_df)),
            "train_molecules": int((~mols_df["is_val"]).sum()),
            "val_molecules": int(mols_df["is_val"].sum()),
            "train_non_e180_molecules": int((~mols_df["is_val"] & mols_df["has_non_e180"]).sum()),
            "train_timstof_np_molecules": int((~mols_df["is_val"] & mols_df["has_timstof_np"]).sum()),
            "val_timstof_np_molecules": int((mols_df["is_val"] & mols_df["has_timstof_np"]).sum()),
            "unlocked_new_molecules_total": int(mols_df["is_unlocked_new"].sum()),
            "unlocked_new_train_molecules": int((~mols_df["is_val"] & mols_df["is_unlocked_new"]).sum()),
            "unlocked_new_val_molecules": int((mols_df["is_val"] & mols_df["is_unlocked_new"]).sum()),
            "unlocked_pub_np_train_molecules": int((~mols_df["is_val"] & mols_df["is_unlocked_new"] & mols_df["in_pub_np_dev04"]).sum()),
            "unlocked_pub_np_val_molecules": int((mols_df["is_val"] & mols_df["is_unlocked_new"] & mols_df["in_pub_np_dev04"]).sum()),
            "total_spectra": int(n_final),
            "train_spectra": int((~kept_val).sum()),
            "val_spectra": int(kept_val.sum()),
            "e180_spectra": int(kept_e180.sum()),
            "non_e180_spectra": int((~kept_e180).sum()),
            "timstof_non_e180_spectra_total": int(kept_tims_np.sum()),
            "timstof_non_e180_train_spectra": int((kept_tims_np & (~kept_val)).sum()),
            "timstof_non_e180_val_spectra": int((kept_tims_np & kept_val).sum()),
            "unlocked_new_non_e180_train_spectra": int((kept_new & (~kept_e180) & (~kept_val)).sum()),
            "unlocked_new_non_e180_val_spectra": int((kept_new & (~kept_e180) & kept_val).sum()),
            "unlocked_pub_np_train_spectra": int((kept_pub_np & (~kept_val)).sum()),
            "unlocked_pub_np_val_spectra": int((kept_pub_np & kept_val).sum()),
            "stepped_ce_spectra": int((kept_ce_k == 2).sum()),
            "single_ce_spectra": int((kept_ce_k == 1).sum()),
            "missing_ce_spectra": int((kept_ce_k == 0).sum()),
            "total_peaks": int(len(peak_mz)),
            "mean_peaks_per_spectrum": round(float(len(peak_mz) / max(n_final, 1)), 2),
        },
        "metasci_zero_shot_holdout": ms_zs_info,
        "by_source": {str(k): int(v) for k, v in src_counts.items()},
        "by_adduct": {ADDUCTS[i]: int((kept_add == i).sum()) for i in range(len(ADDUCTS))},
        "by_instrument": {INSTRUMENTS[i]: int((kept_inst == i).sum()) for i in range(len(INSTRUMENTS))},
        "by_instrument_non_e180": {
            INSTRUMENTS[i]: int(((kept_inst == i) & (~kept_e180)).sum()) for i in range(len(INSTRUMENTS))
        },
        "files": {
            "molecules.parquet": {"bytes": mols_path.stat().st_size, "sha256": _sha256_file(mols_path)},
            "spectra.npz": {"bytes": spec_path.stat().st_size, "sha256": _sha256_file(spec_path)},
            **ms_zs_info["files"],
        },
        "opened_paths": opened,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _log(
        f"Stage-1 pack written to {out_dir} in {time.time() - t0:.1f}s: "
        f"{len(mols_df):,} mols (train_timstof_np={manifest['counts']['train_timstof_np_molecules']:,}, "
        f"val_timstof_np={manifest['counts']['val_timstof_np_molecules']:,}, "
        f"unlocked_new={manifest['counts']['unlocked_new_molecules_total']:,}), "
        f"{n_final:,} real spectra (timstof_non_e180={manifest['counts']['timstof_non_e180_spectra_total']:,})"
    )
    return manifest


def build_stage2_pack(
    out_dir: Path,
    *,
    n_proc: int = 8,
    max_spectra_per_mol_adduct: int = 12,
    max_e180_per_mol_adduct: int = 4,
    sanity_val_frac: float = 0.006,
) -> dict[str, Any]:
    """Build Stage-2 FULL-DATA final fine-tune REAL-spectra pack (0 CU, 0 CASMI reads).

    Unlocks into training:
      - `enveda-np-examples` NOT in `final_slice_t1.txt` or `TIMS Bench` (~176 mols / ~813 spectra,
        native `instrument='timsTOF'`, tagged `is_enveda_np=True`)
      - `metasci_clean.parquet` NOT in Stage-2 bans (~404 mols / ~627 spectra, explicitly mapped to
        native `instrument='timsTOF'`, tagged `is_metasci_timstof=True`)
      - All `13,827` Stage-1 val molecules (`Public NP`, `gnps timsTOF`, general non-`e180`),
        keeping ONLY a tiny `0.6%` (~500 general non-NP/non-Enveda/non-MetaSci) `IK14`-disjoint
        internal sanity-check val split while evaluating 100% zero-shot on `TIMS Bench (17)`!

    STRICTLY EXCLUDES (`0` IK14 overlap verified by raw keys + fresh RDKit stereo-free IK14):
      - ALL `final_slice_t1.txt` (`579` keys, resolved via `tier1.json` + `alias_keys_t1.json`)
      - ALL `TIMS Bench` (`40` keys: `tims_bench:plant_spikein_lib` + eval answers + RDKit IK14)
      - ALL non-Enveda `exclude_keys.txt` + `exclude_alias_keys.txt` (`6,271` total banned IK14s)
      - `0` CASMI files read, `0` NIST, `0` simulated spectra!
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opened: list[dict[str, Any]] = []

    _log("Building Stage-2 full-data ban sets (0 CASMI reads, 0 sealed_1_3 reads)...")
    bans = build_stage1_ban_sets(opened, holdout_metasci_unseen=False)
    base14: set[str] = bans["base14"]
    prot14: set[str] = bans["prot14"]
    timsbench_all14: set[str] = bans["timsbench_all14"]
    w18b_all14: set[str] = bans["w18b_all14"]
    pub_np_tag14: set[str] = bans["pub_np_tag14"]
    gnps_tag14: set[str] = bans["gnps_tag14"]

    # Identify exact non-final_slice_t1 enveda-np-examples keys to unlock from `base14`
    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    t1_mols = json.loads((frozen / "tier1.json").read_text())["molecules"]
    fs_ids = {ln.strip() for ln in (frozen / "final_slice_t1.txt").read_text().splitlines() if ln.strip()}
    al_t1 = json.loads((frozen / "alias_keys_t1.json").read_text())
    enveda_unlock14: set[str] = set()
    for mid, info in t1_mols.items():
        if info.get("query_lib") == "enveda-np-examples" and mid not in fs_ids:
            enveda_unlock14.add(str(info["molecule_key"])[:14])
            if isinstance(al_t1, dict):
                for ak in al_t1.get(mid, []):
                    if len(str(ak)) >= 14:
                        enveda_unlock14.add(str(ak)[:14])
    env_ans = pq.read_table(
        _guard_path(INPUTS / "evaluation/enveda_natural_products/3a087f5cd97bb869/answers.parquet"),
        columns=["metric_key", "plain_ik14", "answer_smiles"],
    ).to_pandas()
    enveda_unlock14 |= (
        _collect_keys_14(env_ans["metric_key"].dropna())
        | _collect_keys_14(env_ans["plain_ik14"].dropna())
        | _rdkit_ik14_set(env_ans["answer_smiles"].dropna())
    )
    enveda_unlock14 -= (prot14 | timsbench_all14)

    # Set-algebra safety: `| prot14 | timsbench_all14` is applied LAST so final_slice_t1 & TIMS Bench are ALWAYS banned!
    non_enveda_excl14 = (base14 - enveda_unlock14) | prot14
    stage2_ban14 = non_enveda_excl14 | timsbench_all14
    assert prot14 <= stage2_ban14, "final_slice_t1 must be a strict subset of stage2_ban14"
    assert timsbench_all14 <= stage2_ban14, "TIMS Bench must be a strict subset of stage2_ban14"

    _log(
        f"  Stage-2 ban={len(stage2_ban14):,} IK14s (final_slice_t1={len(prot14):,}, "
        f"timsbench_all={len(timsbench_all14):,}, non_enveda_excl={len(non_enveda_excl14):,}, "
        f"enveda_unlock_candidates={len(enveda_unlock14):,})"
    )

    allowed_adducts = set(COMPETITION_ADDUCTS)
    dfs: list[pd.DataFrame] = []

    def _load_real_table_s2(path: Path, source_tag: str) -> None:
        p = _guard_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing required real-spectra source: {p}")
        opened.append({"path": str(p), "role": f"real_spectra:{source_tag}", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        cols = [
            "ingest_lib", "normalized_smiles", "inchikey14", "molecule_key",
            "instrument_class", "instrument_type", "adduct", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ]
        pf = pq.ParquetFile(p)
        kept_chunks = []
        n_read = 0
        n_kept = 0
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            n_read += len(df)
            lib_str = df["ingest_lib"].fillna("").astype(str)
            lib_lower = lib_str.str.lower()
            assert not lib_lower.str.contains("nist").any(), f"NIST spectrum detected in {p}!"
            # Belt-and-suspenders: ALWAYS drop tims_bench directly by ingest_lib (keep enveda-np-examples subject to stage2_ban14!)
            m_ok = (
                df["adduct"].isin(allowed_adducts)
                & (lib_str != "tims_bench:plant_spikein_lib")
                & df["normalized_smiles"].notna()
                & (df["num_peaks"] >= 1)
            )
            df = df.loc[m_ok]
            if df.empty:
                continue
            mk14 = df["molecule_key"].fillna("").astype(str).str[:14]
            ik14 = df["inchikey14"].fillna("").astype(str).str[:14]
            not_banned = ~(mk14.isin(stage2_ban14) | ik14.isin(stage2_ban14))
            df = df.loc[not_banned]
            if df.empty:
                continue
            df = df.copy()
            df["source_tag"] = source_tag
            kept_chunks.append(df)
            n_kept += len(df)
        if kept_chunks:
            dfs.append(pd.concat(kept_chunks, ignore_index=True))
        _log(f"  {source_tag}: read={n_read:,}, pre-filtered kept={n_kept:,}")

    _load_real_table_s2(INPUTS / "clean" / "combined.parquet", "combined")
    _load_real_table_s2(INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet", "extlib_gapfill")
    _load_real_table_s2(INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet", "metasci")

    raw_df = pd.concat(dfs, ignore_index=True)
    _log(f"Stage-2 pre-filtered real spectra: {len(raw_df):,}, unique raw SMILES: {raw_df['normalized_smiles'].nunique():,}")

    # Fresh RDKit stereo-free canonicalization + IK14 audit
    uniq_smiles = sorted(raw_df["normalized_smiles"].astype(str).unique())
    chunk_sz = max(1, (len(uniq_smiles) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [uniq_smiles[i : i + chunk_sz] for i in range(0, len(uniq_smiles), chunk_sz)]
    _log(f"Canonicalizing & auditing {len(uniq_smiles):,} unique structures on {n_proc} workers...")
    mol_info: dict[str, tuple[str, str, str, float]] = {}
    n_invalid = 0
    n_ik_drop = 0
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for res in ex.map(_mol_worker, chunks):
            for raw, canon, ik14, murcko, mass, _na in res:
                if canon is None or len(ik14) != 14:
                    n_invalid += 1
                    continue
                if ik14 in stage2_ban14:
                    n_ik_drop += 1
                    continue
                mol_info[raw] = (canon, ik14, murcko, mass)
    _log(f"Structure audit done: kept_raw={len(mol_info):,}, dropped_invalid={n_invalid:,}, dropped_rdkit_ik14={n_ik_drop:,}")

    # Pre-scan which IK14s belong to enveda-np-examples or metasci so 100% of them stay in Stage-2 TRAIN!
    raw_df["rdkit_ik14"] = raw_df["normalized_smiles"].map(lambda s: mol_info.get(str(s), ("", "", "", 0.0))[1])
    raw_df = raw_df[raw_df["rdkit_ik14"].str.len() == 14].copy().reset_index(drop=True)
    env_mol_ik14 = set(raw_df.loc[raw_df["ingest_lib"].astype(str) == "enveda-np-examples", "rdkit_ik14"])
    ms_mol_ik14 = set(raw_df.loc[raw_df["source_tag"].astype(str) == "metasci", "rdkit_ik14"])

    # Assign Stage-2 split:
    #   - 100% of enveda-np-examples, MetaSci, Public NP, GNPS timsTOF, and newly unlocked mols -> TRAIN!
    #   - Tiny `sanity_val_frac` (~0.6%) of general non-Enveda/non-MetaSci/non-NP/non-GNPS replay -> internal sanity val!
    canon_to_mol: dict[str, tuple[int, str, str, float, bool, bool, bool, bool, bool, bool]] = {}
    raw_to_mol_idx: dict[str, int] = {}
    for raw, (canon, ik14, murcko, mass) in mol_info.items():
        if canon not in canon_to_mol:
            is_new = ik14 not in w18b_all14
            in_pub_np = ik14 in pub_np_tag14
            in_gnps = ik14 in gnps_tag14
            in_enveda = ik14 in env_mol_ik14
            in_metasci = ik14 in ms_mol_ik14
            protect_train = in_enveda or in_metasci or in_pub_np or in_gnps or is_new
            is_val = (not protect_train) and (_hash01(f"w25a_stage2_sanity_val|ik14|{ik14}") < sanity_val_frac)
            canon_to_mol[canon] = (
                len(canon_to_mol), ik14, murcko, mass, is_val, is_new, in_pub_np, in_gnps, in_enveda, in_metasci
            )
        raw_to_mol_idx[raw] = canon_to_mol[canon][0]

    raw_df["mol_idx"] = raw_df["normalized_smiles"].map(raw_to_mol_idx)
    raw_df = raw_df.dropna(subset=["mol_idx"]).copy()
    raw_df["mol_idx"] = raw_df["mol_idx"].astype(np.int32)
    raw_df["is_e180"] = (raw_df["ingest_lib"].astype(str) == "enveda-180").to_numpy(dtype=np.bool_)
    raw_df["is_enveda_np"] = (raw_df["ingest_lib"].astype(str) == "enveda-np-examples").to_numpy(dtype=np.bool_)
    raw_df["is_metasci"] = (raw_df["source_tag"].astype(str) == "metasci").to_numpy(dtype=np.bool_)

    # Cap redundant spectra per (mol_idx, adduct, is_e180), NEVER dropping real enveda-np-examples or metasci spectra!
    if max_spectra_per_mol_adduct > 0:
        rng = np.random.default_rng(20261213)
        perm = rng.permutation(len(raw_df))
        raw_df = raw_df.iloc[perm].reset_index(drop=True)
        grp_rank = raw_df.groupby(["mol_idx", "adduct", "is_e180"]).cumcount().to_numpy()
        cap_per_row = np.where(
            raw_df["is_e180"].to_numpy(),
            min(max_e180_per_mol_adduct, max_spectra_per_mol_adduct),
            max_spectra_per_mol_adduct,
        )
        keep_cap = (grp_rank < cap_per_row) | raw_df["is_enveda_np"].to_numpy() | raw_df["is_metasci"].to_numpy()
        raw_df = raw_df.loc[keep_cap].reset_index(drop=True)

    mol_rows = sorted(
        [(r[0], canon, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]) for canon, r in canon_to_mol.items()],
        key=lambda x: x[0],
    )
    mols_df = pd.DataFrame(
        mol_rows,
        columns=[
            "mol_idx", "canonical_smiles", "ik14", "murcko", "mol_mass",
            "is_val", "is_unlocked_new", "in_pub_np_dev04", "in_gnps_dev04", "in_enveda_np", "in_metasci",
        ],
    )

    # HARD STAGE-2 ANTI-LEAKAGE ASSERTIONS!
    all_ik = set(mols_df["ik14"])
    train_ik = set(mols_df.loc[~mols_df["is_val"], "ik14"])
    val_ik = set(mols_df.loc[mols_df["is_val"], "ik14"])
    ov_stage2_ban = len(all_ik & stage2_ban14)
    ov_tims = len(all_ik & timsbench_all14)
    ov_final_t1 = len(all_ik & prot14)
    ov_non_enveda_excl = len(all_ik & non_enveda_excl14)
    ov_train_val = len(train_ik & val_ik)

    assert ov_stage2_ban == 0, f"LEAKAGE: stage2_ban overlap={ov_stage2_ban}"
    assert ov_tims == 0, f"LEAKAGE: timsbench overlap={ov_tims}"
    assert ov_final_t1 == 0, f"LEAKAGE: final_slice_t1 overlap={ov_final_t1}"
    assert ov_non_enveda_excl == 0, f"LEAKAGE: non_enveda_exclude_keys overlap={ov_non_enveda_excl}"
    assert ov_train_val == 0, f"LEAKAGE: train_val overlap={ov_train_val}"

    _log(
        f"STAGE-2 ANTI-LEAKAGE VERIFIED: unique_mols={len(mols_df):,} (train={int((~mols_df['is_val']).sum()):,}, "
        f"sanity_val={int(mols_df['is_val'].sum()):,}, enveda_np={int(mols_df['in_enveda_np'].sum()):,}, "
        f"metasci={int(mols_df['in_metasci'].sum()):,}), "
        f"ov_final_slice_t1=0, ov_timsbench=0, ov_non_enveda_exclude_keys=0, ov_train_val=0"
    )

    mol_is_val = mols_df["is_val"].to_numpy(dtype=np.bool_)
    mol_is_new = mols_df["is_unlocked_new"].to_numpy(dtype=np.bool_)
    mol_in_pub_np = mols_df["in_pub_np_dev04"].to_numpy(dtype=np.bool_)

    n_spec = len(raw_df)
    mol_idx_arr = raw_df["mol_idx"].to_numpy(dtype=np.int32)
    add_arr = np.array([adduct_id(a) for a in raw_df["adduct"]], dtype=np.int8)
    is_e180_arr = raw_df["is_e180"].to_numpy(dtype=np.bool_)
    is_enveda_np_arr = raw_df["is_enveda_np"].to_numpy(dtype=np.bool_)
    is_metasci_arr = raw_df["is_metasci"].to_numpy(dtype=np.bool_)

    inst_arr = np.array(
        [instrument_id(ic, it) for ic, it in zip(raw_df["instrument_class"], raw_df["instrument_type"])],
        dtype=np.int8,
    )
    # Explicitly tag Bruker timsTOF Pro 2 MetaSci spectra as native `timsTOF` (id=1),
    # because metasci_clean.parquet stores instrument_class='Q-TOF' & instrument_type='timsTOF'!
    inst_arr[is_metasci_arr] = 1
    assert bool((inst_arr[is_enveda_np_arr] == 1).all()), "Expected all enveda-np-examples to be native timsTOF (id=1)"

    ce_k_arr = np.zeros(n_spec, dtype=np.int8)
    ce_min_arr = np.zeros(n_spec, dtype=np.float32)
    ce_v_arr = np.zeros(n_spec, dtype=np.float32)
    ce_max_arr = np.zeros(n_spec, dtype=np.float32)
    ce_kn_arr = np.zeros(n_spec, dtype=np.bool_)
    for idx, ce in enumerate(raw_df["collision_energy_ev"]):
        ck, cmin, cmean, cmax, ckn = ce_features(ce)
        ce_k_arr[idx], ce_min_arr[idx], ce_v_arr[idx], ce_max_arr[idx], ce_kn_arr[idx] = ck, cmin, cmean, cmax, ckn

    prec_arr = raw_df["precursor_mz"].fillna(0.0).to_numpy(dtype=np.float32)
    is_val_arr = mol_is_val[mol_idx_arr]
    is_new_arr = mol_is_new[mol_idx_arr]
    # `is_timstof_np` strictly marks missing-CE pos-only `gnps timsTOF` ONLY (NOT enveda-np-examples or MetaSci!),
    # so `--timstof-np-inst-remap QTOF` leaves Enveda NP + MetaSci + e180 100% native `timsTOF`!
    is_timstof_np_arr = (inst_arr == 1) & (~is_e180_arr) & (~is_enveda_np_arr) & (~is_metasci_arr)
    is_pub_np_unlocked_arr = mol_in_pub_np[mol_idx_arr] & (~is_e180_arr) & (~is_enveda_np_arr) & (~is_metasci_arr)

    _log(f"Packing {n_spec:,} Stage-2 cleaned real spectra into CSR arrays...")
    m_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    keep_rows: list[int] = []
    mzs_col = raw_df["ms2_mzs"].tolist()
    its_col = raw_df["ms2_normalized_intensities"].tolist()
    for idx in range(n_spec):
        pm, pi = _filter_top_peaks(mzs_col[idx], its_col[idx], MAX_PEAKS_PER_SPEC)
        if len(pm) == 0:
            continue
        m_list.append(pm)
        i_list.append(pi)
        keep_rows.append(idx)

    keep_idx = np.asarray(keep_rows, dtype=np.int64)
    n_final = len(keep_idx)
    peak_ptr = np.zeros(n_final + 1, dtype=np.int64)
    for k, pm in enumerate(m_list):
        peak_ptr[k + 1] = peak_ptr[k] + len(pm)
    peak_mz = np.concatenate(m_list).astype(np.float32) if m_list else np.zeros(0, dtype=np.float32)
    peak_int = np.concatenate(i_list).astype(np.float16) if i_list else np.zeros(0, dtype=np.float16)

    kept_mols = mol_idx_arr[keep_idx]
    kept_e180 = is_e180_arr[keep_idx]
    kept_enveda = is_enveda_np_arr[keep_idx]
    kept_metasci = is_metasci_arr[keep_idx]
    kept_tims_np = is_timstof_np_arr[keep_idx]
    kept_new = is_new_arr[keep_idx]
    kept_pub_np = is_pub_np_unlocked_arr[keep_idx]
    kept_val = is_val_arr[keep_idx]
    kept_add = add_arr[keep_idx]
    kept_inst = inst_arr[keep_idx]
    kept_ce_k = ce_k_arr[keep_idx]

    has_non_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_timstof_np = np.zeros(len(mols_df), dtype=np.bool_)
    has_non_e180[kept_mols[~kept_e180]] = True
    has_e180[kept_mols[kept_e180]] = True
    has_timstof_np[kept_mols[kept_tims_np]] = True
    mols_df["has_non_e180"] = has_non_e180
    mols_df["has_e180"] = has_e180
    mols_df["has_timstof_np"] = has_timstof_np

    mols_path = out_dir / "molecules.parquet"
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), mols_path, compression="zstd")

    spec_path = out_dir / "spectra.npz"
    np.savez_compressed(
        spec_path,
        peak_ptr=peak_ptr,
        peak_mz=peak_mz,
        peak_int=peak_int,
        mol_idx=kept_mols,
        adduct=kept_add,
        instrument=kept_inst,
        ce_kind=kept_ce_k,
        ce_min=ce_min_arr[keep_idx],
        ce_ev=ce_v_arr[keep_idx],
        ce_max=ce_max_arr[keep_idx],
        ce_known=ce_kn_arr[keep_idx],
        prec_mz=prec_arr[keep_idx],
        is_e180=kept_e180,
        is_enveda_np=kept_enveda,
        is_metasci_timstof=kept_metasci,
        is_timstof_np=kept_tims_np,
        is_unlocked_new=kept_new,
        is_pub_np_unlocked=kept_pub_np,
        is_val=kept_val,
    )

    src_counts = raw_df.iloc[keep_idx]["source_tag"].value_counts().to_dict()
    manifest = {
        "schema_version": "w25a_fiora_timstof_np_pack/v2_stage2_full_data",
        "stage": "stage2_full_data_final_finetune",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 2),
        "real_spectra_only": True,
        "zero_simulated_spectra": True,
        "zero_nist": True,
        "casmi_files_read": 0,
        "val_split_mode": f"full_data_train_plus_{sanity_val_frac:.3%}_general_sanity_val",
        "anti_leakage": {
            "casmi_files_read": 0,
            "protected_final_slice_t1_keys": len(prot14),
            "timsbench_all_ik14": len(timsbench_all14),
            "non_enveda_exclude_keys_ik14": len(non_enveda_excl14),
            "stage2_ban_ik14": len(stage2_ban14),
            "dropped_invalid_rdkit": n_invalid,
            "dropped_rdkit_ik14_recheck": n_ik_drop,
            "final_ik14_overlap_with_stage2_ban": ov_stage2_ban,
            "final_ik14_overlap_with_final_slice_t1": ov_final_t1,
            "final_ik14_overlap_with_timsbench_all": ov_tims,
            "final_ik14_overlap_with_non_enveda_exclude_keys": ov_non_enveda_excl,
            "train_val_ik14_overlap": ov_train_val,
        },
        "counts": {
            "unique_molecules": int(len(mols_df)),
            "train_molecules": int((~mols_df["is_val"]).sum()),
            "val_molecules": int(mols_df["is_val"].sum()),
            "unlocked_enveda_np_train_molecules": int((~mols_df["is_val"] & mols_df["in_enveda_np"]).sum()),
            "unlocked_enveda_np_train_spectra": int((kept_enveda & (~kept_val)).sum()),
            "unlocked_metasci_train_molecules": int((~mols_df["is_val"] & mols_df["in_metasci"]).sum()),
            "unlocked_metasci_train_spectra": int((kept_metasci & (~kept_val)).sum()),
            "train_timstof_np_molecules": int((~mols_df["is_val"] & mols_df["has_timstof_np"]).sum()),
            "timstof_non_e180_gnps_train_spectra": int((kept_tims_np & (~kept_val)).sum()),
            "unlocked_pub_np_train_molecules": int((~mols_df["is_val"] & mols_df["in_pub_np_dev04"]).sum()),
            "unlocked_pub_np_train_spectra": int((kept_pub_np & (~kept_val)).sum()),
            "total_spectra": int(n_final),
            "train_spectra": int((~kept_val).sum()),
            "val_spectra": int(kept_val.sum()),
            "e180_spectra": int(kept_e180.sum()),
            "non_e180_spectra": int((~kept_e180).sum()),
            "stepped_ce_spectra": int((kept_ce_k == 2).sum()),
            "single_ce_spectra": int((kept_ce_k == 1).sum()),
            "missing_ce_spectra": int((kept_ce_k == 0).sum()),
            "total_peaks": int(len(peak_mz)),
            "mean_peaks_per_spectrum": round(float(len(peak_mz) / max(n_final, 1)), 2),
        },
        "by_source": {str(k): int(v) for k, v in src_counts.items()},
        "by_adduct": {ADDUCTS[i]: int((kept_add == i).sum()) for i in range(len(ADDUCTS))},
        "by_instrument": {INSTRUMENTS[i]: int((kept_inst == i).sum()) for i in range(len(INSTRUMENTS))},
        "by_instrument_non_e180": {
            INSTRUMENTS[i]: int(((kept_inst == i) & (~kept_e180)).sum()) for i in range(len(INSTRUMENTS))
        },
        "files": {
            "molecules.parquet": {"bytes": mols_path.stat().st_size, "sha256": _sha256_file(mols_path)},
            "spectra.npz": {"bytes": spec_path.stat().st_size, "sha256": _sha256_file(spec_path)},
        },
        "opened_paths": opened,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _log(
        f"Stage-2 FULL-DATA pack written to {out_dir} in {time.time() - t0:.1f}s: "
        f"{len(mols_df):,} mols (enveda_np={manifest['counts']['unlocked_enveda_np_train_molecules']:,} mols/"
        f"{manifest['counts']['unlocked_enveda_np_train_spectra']:,} spec, "
        f"metasci={manifest['counts']['unlocked_metasci_train_molecules']:,} mols/"
        f"{manifest['counts']['unlocked_metasci_train_spectra']:,} spec, "
        f"gnps_timstof={manifest['counts']['train_timstof_np_molecules']:,} mols/"
        f"{manifest['counts']['timstof_non_e180_gnps_train_spectra']:,} spec), "
        f"{n_final:,} real spectra"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Stage-1 or Stage-2 timsTOF-NP REAL-spectra pack for Wave 25A.")
    ap.add_argument("--stage2", action="store_true", help="Build Stage-2 full-data pack (unlocks non-final_slice_t1 Enveda NP + MetaSci + Stage-1 val; strictly bans final_slice_t1 + TIMS Bench + non-Enveda exclude_keys).")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--max-per-mol-adduct", type=int, default=12)
    ap.add_argument("--max-e180-per-mol-adduct", type=int, default=4)
    ap.add_argument("--no-holdout-metasci-unseen", action="store_true")
    ap.add_argument("--new-unlocked-val-frac", type=float, default=NEW_UNLOCKED_VAL_FRACTION)
    ap.add_argument("--sanity-val-frac", type=float, default=0.006)
    args = ap.parse_args(argv)
    if args.stage2:
        out = args.out or (OUT / "w25a_timstof_np_fwd_finetune" / "pack_stage2")
        build_stage2_pack(
            out,
            n_proc=args.n_proc,
            max_spectra_per_mol_adduct=args.max_per_mol_adduct,
            max_e180_per_mol_adduct=args.max_e180_per_mol_adduct,
            sanity_val_frac=args.sanity_val_frac,
        )
        return 0
    out = args.out or (OUT / "w25a_timstof_np_fwd_finetune" / "pack")
    build_stage1_pack(
        out,
        n_proc=args.n_proc,
        max_spectra_per_mol_adduct=args.max_per_mol_adduct,
        max_e180_per_mol_adduct=args.max_e180_per_mol_adduct,
        holdout_metasci_unseen=(not args.no_holdout_metasci_unseen),
        new_unlocked_val_frac=args.new_unlocked_val_frac,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
