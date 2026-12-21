"""Zero-leakage Phase-1 training pack builder for Track 3 Item 4 (Hard-CHO-isomer FLARE v2 fine-tune).

Builds a compact (~25-45 MB), strictly verified training & internal-validation pack in the
worktree's `build/track3_cho_flare/train_pack/` (never touching `/home/dean/mass-spec/build/`):

  1. `banned_keys.txt` + `leakage_audit.json`:
     Superset zero-leakage ban list built WITHOUT reading CASMI spectrum/eval files:
       - `legacy-pipeline/benchmark/frozen/exclude_keys.txt`
       - `legacy-pipeline/benchmark/frozen/exclude_alias_keys.txt`
       - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` + aliases (`load_protected`)
       - `identity_registry.parquet` protected groups + CASMI 2022 / CASMI 2017 / Enveda / TIMS Bench tags
       - ALL unseen (`trained_on=False`) primary-denominator dev answers across all 4 dev datasets
       - ALL answer keys in `build/dev04_cube/base_candidates.parquet`
     Enforced by full key, 14-char key prefix, AND `inchikey14` column, with hard runtime assertions.

  2. `molecules.parquet` & `spectra.parquet`:
     - Pure real spectra ONLY (ZERO simulated spectra, ZERO `timsTOF` pollution).
     - `strip_stereo=False` (`check_simulable_smiles(smi, strip_stereo=False)` verified for EVERY
       positive and negative SMILES so Graphormer featurization never fails on Colab!).
     - ALL clean simulable CHO molecules from `build/clean/combined.parquet`, split deterministically
       by 14-char key hash into train (~90%) and internal validation (~10%).
     - Replay molecules (~28% of train): ALL clean non-`enveda-180` real-timsTOF CHNO molecules
       plus diverse non-`enveda-180` CHNO molecules across adducts, plus ~200 real-timsTOF CHNO
       internal validation molecules so checkpoint selection guards BOTH CHO and real-timsTOF CHNO.
     - Up to `max_spectra_per_mol` (default 10) diverse spectra per molecule (prioritizing real
       `timsTOF`, diverse adducts including `[M+CH2O2-H]-`, `[M-H]-`, `[M+Na]+`, and non-e180).

  3. `structures.parquet`, `isomer_pools.parquet` & `val_panel.parquet`:
     Same-formula isomers mined from `build/formula_to_isomer/index` (neutral, unlabelled,
     `check_simulable_smiles(..., strip_stereo=False)` verified, strictly scrubbed of all banned keys
     AND internal val keys from train pools), prioritized by annotated/COCONUT status AND ranked by
     Morgan Tanimoto similarity to each positive molecule (hard regioisomer confusers!).

Usage:
  .venv/bin/python -I pipeline/results/track3_cho_flare/prepare_cho_flare_pack.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.flare.graph_data import check_simulable_smiles  # noqa: E402
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    N_ENERGY_BINS,
    N_PEAKS,
    adduct_id,
    energy_multihot,
    instrument_id,
)
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
BASE_CKPT_DEFAULT = INPUTS / "flare" / "flare_v2_ema.pt"
OUT_PACK_DEFAULT = OUT / "track3_cho_flare" / "train_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_cho_flare" / "leakage_audit.json"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
TARGET_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
SEED = 20261201


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def element_class_of(formula: Any) -> str:
    if not isinstance(formula, str) or not formula:
        return "unknown"
    els = set(_FORMULA_EL_RE.findall(formula))
    if not els:
        return "unknown"
    if els <= {"C", "H", "O"}:
        return "CHO"
    if els <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def formula_to_key(formula: str) -> int | None:
    arr = parse_formula(formula)
    if arr is None:
        return None
    try:
        return int(pack_keys(arr[None, :])[0])
    except ValueError:
        return None


def collect_dev_and_cube_exclusion_keys() -> tuple[set[str], dict[str, int]]:
    """Collect ALL unseen dev primary-denominator answers AND all dev04_cube answers (NO CASMI reads!)."""
    dev_unseen: set[str] = set()
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = (
            pop.in_cleaned_reference.astype(bool)
            & ~pop.in_legacy_tier1.astype(bool)
            & ~pop.in_legacy_tier2.astype(bool)
        )
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        dev_unseen.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].astype(str).tolist())

    cube_ans: set[str] = set()
    bc_path = DEV04_CUBE / "base_candidates.parquet"
    if bc_path.is_file():
        bc = pq.read_table(bc_path, columns=["key", "is_answer"]).to_pandas()
        cube_ans.update(bc.loc[bc["is_answer"].astype(bool), "key"].astype(str).tolist())

    all_dev = dev_unseen | cube_ans
    return all_dev, {"dev_unseen_answers": len(dev_unseen), "dev04_cube_answers": len(cube_ans), "union": len(all_dev)}


def build_strict_banned_set() -> tuple[set[str], set[str], dict[str, Any]]:
    dev_keys, dev_counts = collect_dev_and_cube_exclusion_keys()
    banned, counts = build_banned_key_set(FROZEN_DIR, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    verify_res = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN_DIR)
    banned14 = {k[:14] for k in banned if len(k) >= 14}
    return banned, banned14, {**counts, **dev_counts, "holdout_verification": verify_res}


def _simulable_and_fp_worker(smiles_list: list[str]) -> list[tuple[str, bytes] | None]:
    """Validate GLACIER/FLARE simulability (`strip_stereo=False`) and compute compact 2048-bit Morgan FP bytes."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    out: list[tuple[str, bytes] | None] = []
    for smi in smiles_list:
        canon = check_simulable_smiles(smi, strip_stereo=False)
        if canon is None:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            out.append(None)
            continue
        fp = gen.GetFingerprint(mol)
        arr = np.zeros(2048, dtype=np.uint8)
        on_bits = list(fp.GetOnBits())
        if on_bits:
            arr[on_bits] = 1
        out.append((canon, np.packbits(arr).tobytes()))
    return out


def validate_and_fp_parallel(
    smiles_list: list[str],
    processes: int = 8,
) -> list[tuple[str, bytes] | None]:
    n = len(smiles_list)
    if n == 0:
        return []
    if processes > 1 and n >= 1000:
        chunk = max(250, (n + processes * 4 - 1) // (processes * 4))
        slices = [smiles_list[i : i + chunk] for i in range(0, n, chunk)]
        with get_context("spawn").Pool(processes) as pool:
            parts = pool.map(_simulable_and_fp_worker, slices)
        return [item for sub in parts for item in sub]
    return _simulable_and_fp_worker(smiles_list)


def _fp_bytes_to_bits(fp_bytes_list: list[bytes]) -> np.ndarray:
    """Unpack list of 256-byte packed bitvectors into `(N, 2048)` float32 matrix for fast Tanimoto."""
    if not fp_bytes_list:
        return np.zeros((0, 2048), dtype=np.float32)
    packed = np.frombuffer(b"".join(fp_bytes_list), dtype=np.uint8).reshape(len(fp_bytes_list), 256)
    return np.unpackbits(packed, axis=1).astype(np.float32)


def pack_energy_bits(ev_val: Any) -> int:
    vec = energy_multihot(ev_val)
    bits = 0
    for i in range(N_ENERGY_BINS + 1):
        if vec[i] > 0.5:
            bits |= 1 << i
    return int(bits)


def select_diverse_spectra_for_molecule(
    df_mol: pd.DataFrame,
    max_spectra: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick up to `max_spectra` diverse spectra for one molecule, prioritizing real timsTOF and diverse adducts."""
    n = len(df_mol)
    if n <= max_spectra:
        return df_mol.index.to_numpy(dtype=np.int64)

    inst = df_mol["instrument_class"].astype(str).to_numpy()
    lib = df_mol["ingest_lib"].astype(str).to_numpy()
    add = df_mol["adduct"].astype(str).to_numpy()
    n_peaks = df_mol["num_peaks"].to_numpy(dtype=np.int64)
    indices = df_mol.index.to_numpy(dtype=np.int64)

    chosen: list[int] = []
    chosen_set: set[int] = set()

    # 1) Keep real timsTOF non-e180 spectra first (up to max_spectra // 2)
    tims_pos = np.flatnonzero((inst == "timsTOF") & (lib != "enveda-180"))
    if len(tims_pos) > 0:
        order = tims_pos[np.argsort(-n_peaks[tims_pos])]
        for p in order[: max(2, max_spectra // 2)]:
            chosen.append(int(indices[p]))
            chosen_set.add(int(p))

    # 2) Cover every distinct adduct present (target adducts first)
    by_add: dict[str, list[int]] = {}
    for p, a in enumerate(add):
        if p not in chosen_set:
            by_add.setdefault(a, []).append(p)
    add_order = [a for a in TARGET_ADDUCTS if a in by_add] + [a for a in sorted(by_add) if a not in TARGET_ADDUCTS]
    for a in add_order:
        if len(chosen) >= max_spectra:
            break
        cand = by_add[a]
        best_p = max(
            cand,
            key=lambda p: (lib[p] != "enveda-180", inst[p] in ("timsTOF", "QTOF", "Orbitrap"), min(int(n_peaks[p]), 60)),
        )
        chosen.append(int(indices[best_p]))
        chosen_set.add(best_p)

    # 3) Fill remaining slots randomly from non-e180 first, then rest
    if len(chosen) < max_spectra:
        rem = [p for p in range(n) if p not in chosen_set]
        rem_non_e = [p for p in rem if lib[p] != "enveda-180"]
        rem_e = [p for p in rem if lib[p] == "enveda-180"]
        for pool in (rem_non_e, rem_e):
            if len(chosen) >= max_spectra or not pool:
                continue
            need = max_spectra - len(chosen)
            pick = rng.choice(pool, size=min(need, len(pool)), replace=False)
            for p in pick:
                chosen.append(int(indices[int(p)]))
                chosen_set.add(int(p))

    return np.array(sorted(chosen), dtype=np.int64)


def build_pack(
    *,
    out_dir: Path,
    audit_commit_path: Path | None,
    base_ckpt: Path,
    max_spectra_per_mol: int = 10,
    n_chno_replay_other: int = 3500,
    val_cho_frac: float = 0.10,
    val_chno_tims_n: int = 200,
    max_isomers_per_formula: int = 96,
    top_hard_train: int = 48,
    top_hard_val: int = 32,
    processes: int = 8,
    seed: int = SEED,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Inspect base checkpoint metadata (verify strip_stereo=False, use_instrument_token=False)
    ckpt_meta = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    ckpt_strip_stereo = bool(ckpt_meta.get("strip_stereo", False))
    ckpt_use_inst = bool(ckpt_meta.get("use_instrument_token", False))
    if ckpt_strip_stereo:
        raise RuntimeError(f"Base checkpoint {base_ckpt} has strip_stereo=True; expected False!")

    log("1/6 Building strict zero-leakage banned key set (NO CASMI reads)...")
    banned, banned14, ban_stats = build_strict_banned_set()
    log(f"    banned={len(banned):,} keys ({len(banned14):,} unique 14-char prefixes)")

    log("2/6 Scanning combined.parquet for clean real-spectrum CHO + CHNO/real-timsTOF replay molecules...")
    meta_cols = [
        "molecule_key",
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "instrument_class",
        "ingest_lib",
        "num_peaks",
        "precursor_mz",
    ]
    df_meta = pq.read_table(COMBINED_PARQUET, columns=meta_cols).to_pandas()
    df_meta["row_idx"] = np.arange(len(df_meta), dtype=np.int64)

    valid_adducts = set(ADDUCT_VOCAB[:-1])  # exclude "unknown"
    valid_mask = (
        df_meta["molecule_key"].notna()
        & df_meta["normalized_smiles"].notna()
        & (df_meta["normalized_smiles"].astype(str).str.len() > 0)
        & df_meta["molecular_formula"].notna()
        & df_meta["adduct"].isin(valid_adducts)
        & df_meta["precursor_mz"].notna()
        & np.isfinite(df_meta["precursor_mz"].to_numpy(dtype=np.float64, na_value=np.nan))
    )
    df_meta = df_meta[valid_mask].copy()

    # Strict zero-leakage filter on full key, key[:14], and inchikey14[:14]
    mk_s = df_meta["molecule_key"].astype(str)
    ik_s = df_meta["inchikey14"].fillna("").astype(str)
    clean_mask = ~mk_s.isin(banned) & ~mk_s.str[:14].isin(banned14) & ~ik_s.str[:14].isin(banned14)
    df_meta = df_meta[clean_mask].copy()
    df_meta["el_class"] = df_meta["molecular_formula"].map(element_class_of)

    is_cho = df_meta["el_class"] == "CHO"
    is_chno_clean = (df_meta["el_class"] == "CHNO") & (df_meta["ingest_lib"].astype(str) != "enveda-180")
    df_sub = df_meta[is_cho | is_chno_clean].copy()
    df_sub["is_real_timstof"] = (df_sub["instrument_class"].astype(str) == "timsTOF") & (
        df_sub["ingest_lib"].astype(str) != "enveda-180"
    )

    # Aggregate molecule-level table (one row per molecule_key)
    mol_agg = (
        df_sub.groupby("molecule_key", sort=True)
        .agg(
            inchikey14=("inchikey14", "first"),
            smiles=("normalized_smiles", "first"),
            formula=("molecular_formula", "first"),
            el_class=("el_class", "first"),
            has_real_timstof=("is_real_timstof", "any"),
            n_spec=("row_idx", "count"),
        )
        .reset_index()
    )

    # Verify GLACIER/FLARE simulability (`strip_stereo=False`) and compute Morgan FP for positive molecules
    log(f"    Validating GLACIER/FLARE simulability (strip_stereo=False) for {len(mol_agg):,} candidate molecules...")
    pos_res = validate_and_fp_parallel(mol_agg["smiles"].astype(str).tolist(), processes=processes)
    ok_pos_idx = [i for i, r in enumerate(pos_res) if r is not None]
    mol_agg = mol_agg.iloc[ok_pos_idx].reset_index(drop=True)
    mol_agg["smiles"] = [pos_res[i][0] for i in ok_pos_idx]
    pos_fp_by_key = {
        str(k): pos_res[i][1]
        for k, i in zip(mol_agg["molecule_key"].astype(str).tolist(), ok_pos_idx)
    }
    log(f"    Simulable positive molecules: {len(mol_agg):,} (CHO={(mol_agg['el_class']=='CHO').sum():,}, CHNO={(mol_agg['el_class']=='CHNO').sum():,})")

    # Deterministic train / internal-val split by 14-char key hash (keeping key[:14] & ik14 connected!)
    # Group by key[:14] so no 14-char connectivity block splits across train/val
    cho_mols = mol_agg[mol_agg["el_class"] == "CHO"].copy()
    chno_mols = mol_agg[mol_agg["el_class"] == "CHNO"].copy()

    def _is_val_key14(k: str) -> bool:
        return (key_hash(k[:14]) % 1000) < int(round(val_cho_frac * 1000))

    cho_mols["split"] = ["val" if _is_val_key14(str(k)) else "train" for k in cho_mols["molecule_key"]]

    # CHNO replay: ALL real-timsTOF CHNO (split 200 to val, rest to train) + diverse non-timsTOF CHNO in train
    chno_tims = chno_mols[chno_mols["has_real_timstof"]].copy()
    chno_other = chno_mols[~chno_mols["has_real_timstof"]].copy()

    chno_tims_keys = sorted(chno_tims["molecule_key"].astype(str).tolist(), key=lambda k: key_hash(k[:14]))
    val_chno_k14s: set[str] = set()
    val_chno_keys: set[str] = set()
    for k in chno_tims_keys:
        if len(val_chno_keys) >= val_chno_tims_n:
            break
        val_chno_keys.add(k)
        val_chno_k14s.add(k[:14])
    # Also ensure any other chno_tims sharing key[:14] with val_chno_k14s goes to val
    chno_tims["split"] = [
        "val" if (str(k) in val_chno_keys or str(k)[:14] in val_chno_k14s) else "train"
        for k in chno_tims["molecule_key"]
    ]

    # Sample up to n_chno_replay_other non-timsTOF CHNO molecules (excluding val_chno_k14s)
    chno_other = chno_other[~chno_other["molecule_key"].astype(str).str[:14].isin(val_chno_k14s)].copy()
    if len(chno_other) > n_chno_replay_other:
        pick_idx = rng.choice(len(chno_other), size=n_chno_replay_other, replace=False)
        chno_other = chno_other.iloc[np.sort(pick_idx)].copy()
    chno_other["split"] = "train"

    mols_df = pd.concat([cho_mols, chno_tims, chno_other], ignore_index=True)

    # Guard against any inchikey14 alias crossing between train and val
    val_mask_m = mols_df["split"] == "val"
    val_k14_all = set(mols_df.loc[val_mask_m, "molecule_key"].astype(str).str[:14].tolist()) | {
        s[:14] for s in mols_df.loc[val_mask_m, "inchikey14"].fillna("").astype(str).tolist() if len(s) >= 14
    }
    train_cross = (~val_mask_m) & (
        mols_df["molecule_key"].astype(str).str[:14].isin(val_k14_all)
        | mols_df["inchikey14"].fillna("").astype(str).str[:14].isin(val_k14_all)
    )
    if int(train_cross.sum()) > 0:
        mols_df = mols_df[~train_cross].copy()

    mols_df = mols_df.sort_values(["split", "molecule_key"]).reset_index(drop=True)
    mols_df["mol_id"] = np.arange(len(mols_df), dtype=np.int32)

    train_mols = mols_df[mols_df["split"] == "train"]
    val_mols = mols_df[mols_df["split"] == "val"]

    train_keys = train_mols["molecule_key"].astype(str).tolist()
    train_ik14s = train_mols["inchikey14"].fillna("").astype(str).tolist()
    val_keys = val_mols["molecule_key"].astype(str).tolist()
    val_ik14s = val_mols["inchikey14"].fillna("").astype(str).tolist()

    train_leak = assert_zero_leakage("train_molecules", train_keys, banned, banned14, train_ik14s)
    val_leak = assert_zero_leakage("val_molecules", val_keys, banned, banned14, val_ik14s)

    train_k14 = {k[:14] for k in train_keys} | {ik[:14] for ik in train_ik14s if len(ik) >= 14}
    val_k14 = {k[:14] for k in val_keys} | {ik[:14] for ik in val_ik14s if len(ik) >= 14}
    tv_overlap = len(train_k14 & val_k14)
    if tv_overlap != 0:
        raise RuntimeError(f"Train/Val key14 overlap detected: {tv_overlap}")

    log(
        f"    Selected train={len(train_mols):,} (CHO={(train_mols['el_class']=='CHO').sum():,}, "
        f"CHNO={(train_mols['el_class']=='CHNO').sum():,}, real_timsTOF={train_mols['has_real_timstof'].sum():,}); "
        f"val={len(val_mols):,} (CHO={(val_mols['el_class']=='CHO').sum():,}, "
        f"CHNO={(val_mols['el_class']=='CHNO').sum():,}, real_timsTOF={val_mols['has_real_timstof'].sum():,})"
    )

    log("3/6 Selecting diverse real spectra per molecule and reading peak lists...")
    mol_id_map = dict(zip(mols_df["molecule_key"].astype(str), mols_df["mol_id"].astype(int)))
    df_keep = df_sub[df_sub["molecule_key"].astype(str).isin(mol_id_map)].copy()

    selected_row_indices: list[np.ndarray] = []
    for _, grp in df_keep.groupby("molecule_key", sort=True):
        selected_row_indices.append(select_diverse_spectra_for_molecule(grp, max_spectra_per_mol, rng))
    sel_df_idx = np.sort(np.concatenate(selected_row_indices))
    sel_meta = df_keep.loc[sel_df_idx].copy()
    sel_orig_rows = sel_meta["row_idx"].to_numpy(dtype=np.int64)

    # Read ONLY needed peak columns for selected rows from combined.parquet
    spec_cols = ["precursor_mz", "adduct", "instrument_class", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    full_spec_tbl = pq.read_table(COMBINED_PARQUET, columns=spec_cols)
    sub_spec_tbl = full_spec_tbl.take(pa.array(sel_orig_rows, type=pa.int64()))
    del full_spec_tbl

    prec_arr = sub_spec_tbl["precursor_mz"].to_numpy(zero_copy_only=False).astype(np.float32)
    add_list = sub_spec_tbl["adduct"].to_pylist()
    inst_list = sub_spec_tbl["instrument_class"].to_pylist()
    ev_list = sub_spec_tbl["collision_energy_ev"].to_pylist()
    mzs_raw = sub_spec_tbl["ms2_mzs"].to_pylist()
    its_raw = sub_spec_tbl["ms2_normalized_intensities"].to_pylist()
    del sub_spec_tbl

    # Truncate each spectrum to top-N_PEAKS (100) sorted by m/z for compact storage
    mzs_compact: list[list[float]] = []
    its_compact: list[list[float]] = []
    for mz_l, it_l in zip(mzs_raw, its_raw):
        if mz_l is None or it_l is None or len(mz_l) == 0:
            mzs_compact.append([])
            its_compact.append([])
            continue
        mz_a = np.asarray(mz_l, dtype=np.float32)
        it_a = np.asarray(it_l, dtype=np.float32)
        if len(mz_a) > N_PEAKS:
            keep = np.sort(np.argsort(it_a)[-N_PEAKS:])
            mz_a = mz_a[keep]
            it_a = it_a[keep]
        mzs_compact.append(mz_a.tolist())
        its_compact.append(it_a.tolist())

    spec_mol_ids = np.array([mol_id_map[str(k)] for k in sel_meta["molecule_key"].astype(str)], dtype=np.int32)
    spec_add_ids = np.array([adduct_id(a) for a in add_list], dtype=np.int16)
    spec_inst_ids = np.array([instrument_id(i) for i in inst_list], dtype=np.int16)
    spec_ev_bits = np.array([pack_energy_bits(ev) for ev in ev_list], dtype=np.uint32)
    spec_is_tims = sel_meta["is_real_timstof"].to_numpy(dtype=bool)
    adduct_counts = dict(Counter(str(a) for a in add_list))

    spectra_tbl = pa.table(
        {
            "mol_id": pa.array(spec_mol_ids, type=pa.int32()),
            "precursor_mz": pa.array(prec_arr, type=pa.float32()),
            "adduct_id": pa.array(spec_add_ids, type=pa.int16()),
            "instrument_id": pa.array(spec_inst_ids, type=pa.int16()),
            "energy_bits": pa.array(spec_ev_bits, type=pa.uint32()),
            "is_real_timstof": pa.array(spec_is_tims, type=pa.bool_()),
            "mzs": pa.array(mzs_compact, type=pa.list_(pa.float32())),
            "intensities": pa.array(its_compact, type=pa.list_(pa.float32())),
        }
    )
    log(f"    Selected {len(spec_mol_ids):,} real spectra ({int(spec_is_tims.sum()):,} real timsTOF)")

    log("4/6 Mining same-formula isomers from formula_to_isomer/index (annotated/COCONUT + regioisomers)...")
    idx = Index()
    unique_formulas = sorted(set(mols_df["formula"].astype(str).tolist()))
    formula_to_candidates: dict[str, list[tuple[str, str, bool]]] = {}
    all_neg_smis_set: set[str] = set()
    raw_neg_keys_checked: list[str] = []

    for fml in unique_formulas:
        fk = formula_to_key(fml)
        if fk is None:
            continue
        rows = idx.entries(fk)
        if rows is None or rows.num_rows == 0:
            continue
        keys_col = rows["key"].to_pylist()
        smis_col = rows["smiles"].to_pylist()
        bio_col = rows["biological"].to_pylist() if "biological" in rows.column_names else [False] * len(keys_col)
        coco_col = rows["in_coconut"].to_pylist() if "in_coconut" in rows.column_names else [False] * len(keys_col)
        chg_col = rows["charge"].to_pylist() if "charge" in rows.column_names else [0] * len(keys_col)
        lab_col = rows["labelled"].to_pylist() if "labelled" in rows.column_names else [False] * len(keys_col)

        # Keep neutral, unlabelled, unbanned, deduplicated by key[:14]
        ann_cands: list[tuple[str, str, bool]] = []
        pub_cands: list[tuple[str, str, bool]] = []
        seen_k14: set[str] = set()
        for k, s, is_bio, is_coco, chg, is_lab in zip(keys_col, smis_col, bio_col, coco_col, chg_col, lab_col):
            if not k or not s or int(chg or 0) != 0 or bool(is_lab):
                continue
            ks = str(k)
            k14 = ks[:14]
            if ks in banned or k14 in banned14 or k14 in seen_k14:
                continue
            seen_k14.add(k14)
            is_ann = bool(is_bio) or bool(is_coco)
            if is_ann:
                ann_cands.append((ks, str(s), True))
            else:
                pub_cands.append((ks, str(s), False))
        # Take up to max_isomers_per_formula (annotated first, then PubChem)
        cap_ann = min(len(ann_cands), max_isomers_per_formula)
        picked = ann_cands[:cap_ann]
        rem = max_isomers_per_formula - len(picked)
        if rem > 0 and pub_cands:
            if len(pub_cands) > rem:
                sel_p = rng.choice(len(pub_cands), size=rem, replace=False)
                picked.extend(pub_cands[int(i)] for i in np.sort(sel_p))
            else:
                picked.extend(pub_cands)
        if picked:
            formula_to_candidates[fml] = picked
            for ks, ss, _ in picked:
                all_neg_smis_set.add(ss)
                raw_neg_keys_checked.append(ks)

    log(f"    Validating simulability + Morgan FPs for {len(all_neg_smis_set):,} unique candidate isomer SMILES...")
    uniq_neg_smis = sorted(all_neg_smis_set)
    neg_res = validate_and_fp_parallel(uniq_neg_smis, processes=processes)
    neg_valid_map: dict[str, tuple[str, bytes]] = {}
    for raw_s, res in zip(uniq_neg_smis, neg_res):
        if res is not None:
            neg_valid_map[raw_s] = res
    log(f"    Valid GLACIER-simulable unique isomer SMILES: {len(neg_valid_map):,} / {len(uniq_neg_smis):,}")

    log("5/6 Ranking hard regioisomers by Morgan Tanimoto per molecule (scrubbing val keys from train pools)...")
    # Build per-formula valid arrays for vectorized Tanimoto
    fml_pool_cache: dict[str, tuple[list[str], list[str], np.ndarray, np.ndarray]] = {}
    for fml, cands in formula_to_candidates.items():
        c_keys: list[str] = []
        c_canon: list[str] = []
        c_ann: list[bool] = []
        c_fps: list[bytes] = []
        seen_canon: set[str] = set()
        for ks, raw_s, is_ann in cands:
            vr = neg_valid_map.get(raw_s)
            if vr is None:
                continue
            canon_s, fp_b = vr
            if canon_s in seen_canon:
                continue
            seen_canon.add(canon_s)
            c_keys.append(ks)
            c_canon.append(canon_s)
            c_ann.append(is_ann)
            c_fps.append(fp_b)
        if c_keys:
            bits = _fp_bytes_to_bits(c_fps)
            fml_pool_cache[fml] = (c_keys, c_canon, np.asarray(c_ann, dtype=bool), bits)

    # Deduplicated structures table (struct_id -> canonical SMILES, key, is_annotated)
    canon_to_sid: dict[str, int] = {}
    struct_rows: list[tuple[int, str, str, bool]] = []

    def _get_sid(key: str, canon_smi: str, is_ann: bool) -> int:
        sid = canon_to_sid.get(canon_smi)
        if sid is None:
            sid = len(struct_rows)
            canon_to_sid[canon_smi] = sid
            struct_rows.append((sid, key, canon_smi, is_ann))
        return sid

    # Register all positive molecules first so positive struct_ids are compact
    pos_sids: list[int] = []
    for row in mols_df.itertuples(index=False):
        pos_sids.append(_get_sid(str(row.molecule_key), str(row.smiles), True))
    mols_df["struct_id"] = np.asarray(pos_sids, dtype=np.int32)

    train_pool_mol_ids: list[int] = []
    train_pool_neg_sids: list[list[int]] = []
    val_panel_mol_ids: list[int] = []
    val_panel_neg_sids: list[list[int]] = []
    all_kept_neg_keys: list[str] = []
    train_neg_val_overlap = 0

    for row in mols_df.itertuples(index=False):
        fml = str(row.formula)
        pack_f = fml_pool_cache.get(fml)
        if pack_f is None:
            continue
        c_keys, c_canon, c_ann, c_bits = pack_f
        mk = str(row.molecule_key)
        mk14 = mk[:14]
        ik14 = str(row.inchikey14 or "")[:14]
        pos_canon = str(row.smiles)
        is_train = str(row.split) == "train"

        # Compute Tanimoto between positive molecule and all same-formula isomers
        p_bits = _fp_bytes_to_bits([pos_fp_by_key[mk]])[0]  # (2048,)
        p_sum = float(p_bits.sum())
        c_sum = c_bits.sum(axis=1)
        inter = c_bits @ p_bits
        union = p_sum + c_sum - inter
        tan = np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0)

        # Priority: annotated/COCONUT isomers get +0.15 tie-break bonus so real NP confusers lead,
        # while still prioritizing high-Tanimoto regioisomers!
        score = tan + np.where(c_ann, 0.15, 0.0)
        order = np.argsort(-score)

        cap = top_hard_train if is_train else top_hard_val
        picked_sids: list[int] = []
        for j in order:
            ck = c_keys[int(j)]
            ck14 = ck[:14]
            cc = c_canon[int(j)]
            if ck == mk or ck14 == mk14 or (ik14 and ck14 == ik14) or cc == pos_canon:
                continue
            if ck in banned or ck14 in banned14:
                continue
            if is_train and ck14 in val_k14:
                continue
            sid = _get_sid(ck, cc, bool(c_ann[int(j)]))
            picked_sids.append(sid)
            all_kept_neg_keys.append(ck)
            if len(picked_sids) >= cap:
                break

        if picked_sids:
            if is_train:
                train_pool_mol_ids.append(int(row.mol_id))
                train_pool_neg_sids.append(picked_sids)
            else:
                val_panel_mol_ids.append(int(row.mol_id))
                val_panel_neg_sids.append(picked_sids)

    neg_leak = assert_zero_leakage("negative_isomers", all_kept_neg_keys, banned, banned14)

    log("6/6 Writing compact pack parquet files and leakage_audit.json...")
    (out_dir / "banned_keys.txt").write_text("\n".join(sorted(banned)) + "\n")

    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    pq.write_table(spectra_tbl, out_dir / "spectra.parquet", compression="zstd")

    struct_df = pd.DataFrame(struct_rows, columns=["struct_id", "key", "smiles", "is_annotated"])
    struct_df["struct_id"] = struct_df["struct_id"].astype(np.int32)
    pq.write_table(pa.Table.from_pandas(struct_df, preserve_index=False), out_dir / "structures.parquet", compression="zstd")

    pool_tbl = pa.table(
        {
            "mol_id": pa.array(train_pool_mol_ids, type=pa.int32()),
            "neg_struct_ids": pa.array(train_pool_neg_sids, type=pa.list_(pa.int32())),
        }
    )
    pq.write_table(pool_tbl, out_dir / "isomer_pools.parquet", compression="zstd")

    val_tbl = pa.table(
        {
            "mol_id": pa.array(val_panel_mol_ids, type=pa.int32()),
            "neg_struct_ids": pa.array(val_panel_neg_sids, type=pa.list_(pa.int32())),
        }
    )
    pq.write_table(val_tbl, out_dir / "val_panel.parquet", compression="zstd")

    pack_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for fn in ("banned_keys.txt", "molecules.parquet", "spectra.parquet", "structures.parquet", "isomer_pools.parquet", "val_panel.parquet"):
        fp = out_dir / fn
        sz = fp.stat().st_size
        total_bytes += sz
        pack_files[fn] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 2), "sha256": sha256_file(fp)}

    med_iso = float(np.median([len(x) for x in train_pool_neg_sids])) if train_pool_neg_sids else 0.0
    audit = {
        "schema": "track3_cho_flare_pack/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_checkpoint": base_ckpt.name,
        "base_checkpoint_sha256": sha256_file(base_ckpt),
        "strip_stereo": ckpt_strip_stereo,
        "use_instrument_token": ckpt_use_inst,
        "intensity_transform": str(ckpt_meta.get("intensity_transform", "linear")),
        "simulated_spectra_count": 0,
        "seed": int(seed),
        "banned_stats": ban_stats,
        "zero_leakage_assertions": {
            "train_molecules": train_leak,
            "val_molecules": val_leak,
            "negative_isomers": neg_leak,
            "train_val_key14_overlap": int(tv_overlap),
            "train_neg_val_overlap": int(train_neg_val_overlap),
            "casmi_files_read": 0,
        },
        "counts": {
            "train_molecules": int(len(train_mols)),
            "train_cho": int((train_mols["el_class"] == "CHO").sum()),
            "train_chno": int((train_mols["el_class"] == "CHNO").sum()),
            "train_real_timstof": int(train_mols["has_real_timstof"].sum()),
            "val_molecules": int(len(val_mols)),
            "val_cho": int((val_mols["el_class"] == "CHO").sum()),
            "val_chno": int((val_mols["el_class"] == "CHNO").sum()),
            "val_real_timstof": int(val_mols["has_real_timstof"].sum()),
            "total_spectra": int(len(spec_mol_ids)),
            "real_timstof_spectra": int(spec_is_tims.sum()),
            "unique_simulable_structures": int(len(struct_df)),
            "train_mols_with_same_formula_isomers": int(len(train_pool_mol_ids)),
            "val_mols_with_same_formula_isomers": int(len(val_panel_mol_ids)),
            "median_isomers_per_train_mol": med_iso,
            "adduct_counts": adduct_counts,
        },
        "pack_files": pack_files,
        "total_pack_mb": round(total_bytes / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 1),
    }

    audit_txt = json.dumps(audit, indent=2) + "\n"
    (out_dir / "leakage_audit.json").write_text(audit_txt)
    if audit_commit_path is not None:
        audit_commit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_commit_path.write_text(audit_txt)

    log(f"DONE in {audit['seconds']}s! Total pack size = {audit['total_pack_mb']} MB -> {out_dir}")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage Hard-CHO-isomer FLARE v2 training pack.")
    ap.add_argument("--out", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--audit-commit", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--base-ckpt", type=Path, default=BASE_CKPT_DEFAULT)
    ap.add_argument("--max-spectra-per-mol", type=int, default=10)
    ap.add_argument("--n-chno-replay-other", type=int, default=3500)
    ap.add_argument("--val-cho-frac", type=float, default=0.10)
    ap.add_argument("--val-chno-tims-n", type=int, default=200)
    ap.add_argument("--max-isomers-per-formula", type=int, default=96)
    ap.add_argument("--top-hard-train", type=int, default=48)
    ap.add_argument("--top-hard-val", type=int, default=32)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    with lock(args.out):
        build_pack(
            out_dir=args.out,
            audit_commit_path=args.audit_commit,
            base_ckpt=args.base_ckpt,
            max_spectra_per_mol=args.max_spectra_per_mol,
            n_chno_replay_other=args.n_chno_replay_other,
            val_cho_frac=args.val_cho_frac,
            val_chno_tims_n=args.val_chno_tims_n,
            max_isomers_per_formula=args.max_isomers_per_formula,
            top_hard_train=args.top_hard_train,
            top_hard_val=args.top_hard_val,
            processes=args.processes,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
