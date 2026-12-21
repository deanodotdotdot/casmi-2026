"""Zero-leakage training & internal-validation pack builder for Wave 3-C (`exp-w3-multispec-setformer`).

Builds a strictly verified, compact training pack in the worktree's
`build/track3_multispec_setformer/train_pack/` (never touching `/home/dean/mass-spec/build/`):

  1. `banned_keys.txt` + `leakage_audit.json`:
     Superset zero-leakage ban list built WITHOUT reading any CASMI spectrum/eval file
     (`casmi_files_read = 0`):
       - `legacy-pipeline/benchmark/frozen/exclude_keys.txt`
       - `legacy-pipeline/benchmark/frozen/exclude_alias_keys.txt`
       - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` + aliases (`load_protected`)
       - `identity_registry.parquet` protected groups + CASMI 2022 / CASMI 2017 / Enveda / TIMS Bench tags
       - ALL unseen (`trained_on=False`) primary-denominator dev answers across all 4 dev datasets
       - ALL answer keys in `build/dev04_cube/base_candidates.parquet`
     Enforced by full key, 14-char key prefix, AND `inchikey14` column, with hard runtime assertions.

  2. `molecules.parquet` & `spectra.parquet`:
     - Real spectra from `build/clean/combined.parquet` (all non-banned dual-polarity, multi-spectrum
       CHO, real-timsTOF, plus diverse single-spectrum and CHNO/other molecules for full coverage).
     - Multi-CE simulated COCONUT spectra `[20, 35, 60 eV]` from `build/glacier/simulations/`
       (strictly disjoint from banned/banned14 and internal val by 14-char key) to preserve
       large-scale COCONUT structural diversity (avoiding `hard-cho-real-only-finetune-01dec`).
     - 100% online/offline feature parity: stores `ms2_mzs`, `ms2_normalized_intensities`,
       `precursor_mz`, `adduct`, `energy_bits`, `num_peaks` (NO `base_peak_intensity`).

  3. `structures.parquet`, `isomer_pools.parquet` & `val_panel.parquet`:
     Same-formula hard regioisomers mined from `build/formula_to_isomer/index`, prioritized by
     annotated/COCONUT status and strictly scrubbed of all banned keys AND val keys from train pools.

Usage:
  .venv/bin/python -I pipeline/results/track3_multispec_setformer/prepare_pack.py
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank.featurise import N_ENERGY_BINS, energy_multihot  # noqa: E402
from pipeline.isomer_rank.multispec_setformer import (  # noqa: E402
    POLARITY_NEG,
    POLARITY_POS,
    polarity_id_from_adduct,
)
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
GLACIER_SIM_DIR = INPUTS / "glacier" / "simulations"
OUT_PACK_DEFAULT = OUT / "track3_multispec_setformer" / "train_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_multispec_setformer" / "leakage_audit.json"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
SEED = 20261202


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


def pack_energy_bits(ev_val: Any) -> int:
    vec = energy_multihot(ev_val)
    bits = 0
    for i in range(N_ENERGY_BINS + 1):
        if vec[i] > 0.5:
            bits |= 1 << i
    return int(bits)


def select_diverse_spectra_indices(
    adducts: np.ndarray,
    insts: np.ndarray,
    energy_bits: np.ndarray,
    num_peaks: np.ndarray,
    max_spectra: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick up to `max_spectra` diverse spectra for one molecule, covering both polarities, adducts, and CEs."""
    n = len(adducts)
    if n <= max_spectra:
        return np.arange(n, dtype=np.int64)

    # Priority score: prefer real timsTOF, rich peaks, and distinct (polarity, adduct, energy_bits)
    is_tims = (insts == "timsTOF").astype(np.float64)
    peak_bonus = np.minimum(np.log1p(np.maximum(num_peaks, 0)) / 5.0, 1.0)
    jitter = rng.uniform(0.0, 0.05, size=n)
    base_score = 2.0 * is_tims + peak_bonus + jitter

    order = np.argsort(-base_score)
    chosen: list[int] = []
    seen_pol: set[int] = set()
    seen_add: set[str] = set()
    seen_ce: set[tuple[str, int]] = set()

    # Pass 1: guarantee both polarities if present
    for idx in order:
        pol = polarity_id_from_adduct(str(adducts[idx]))
        if pol not in seen_pol:
            chosen.append(int(idx))
            seen_pol.add(pol)
            seen_add.add(str(adducts[idx]))
            seen_ce.add((str(adducts[idx]), int(energy_bits[idx])))
            if len(chosen) >= max_spectra:
                return np.asarray(chosen, dtype=np.int64)

    # Pass 2: maximize adduct diversity
    for idx in order:
        if int(idx) in chosen:
            continue
        a = str(adducts[idx])
        if a not in seen_add:
            chosen.append(int(idx))
            seen_add.add(a)
            seen_ce.add((a, int(energy_bits[idx])))
            if len(chosen) >= max_spectra:
                return np.asarray(chosen, dtype=np.int64)

    # Pass 3: maximize (adduct, collision_energy) diversity
    for idx in order:
        if int(idx) in chosen:
            continue
        pair = (str(adducts[idx]), int(energy_bits[idx]))
        if pair not in seen_ce:
            chosen.append(int(idx))
            seen_ce.add(pair)
            if len(chosen) >= max_spectra:
                return np.asarray(chosen, dtype=np.int64)

    # Pass 4: fill remaining by base_score
    for idx in order:
        if int(idx) in chosen:
            continue
        chosen.append(int(idx))
        if len(chosen) >= max_spectra:
            break
    return np.asarray(chosen, dtype=np.int64)


def load_real_molecules_and_spectra(
    banned: set[str],
    banned14: set[str],
    *,
    max_real_mols: int = 55000,
    max_spectra_per_mol: int = 8,
    val_frac: float = 0.06,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load clean, zero-leakage real spectra from `build/clean/combined.parquet`."""
    log("Reading build/clean/combined.parquet metadata columns...")
    cols = [
        "molecule_key",
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "precursor_mz",
        "instrument_class",
        "collision_energy_ev",
        "num_peaks",
        "ingest_lib",
    ]
    tbl = pq.read_table(COMBINED_PARQUET, columns=cols)
    df = tbl.to_pandas()
    df["orig_row"] = np.arange(len(df), dtype=np.int64)
    log(f"  Raw combined rows: {len(df):,}")

    # Filter valid keys, adducts, precursors, peaks, SMILES
    mk = df["molecule_key"].astype(str)
    ik14 = df["inchikey14"].fillna("").astype(str)
    mk14 = mk.str.slice(0, 14)

    keep = (
        ~mk.isin(banned)
        & ~mk14.isin(banned14)
        & ~ik14.isin(banned14)
        & df["normalized_smiles"].notna()
        & (df["normalized_smiles"].astype(str).str.len() > 0)
        & df["molecular_formula"].notna()
        & df["precursor_mz"].notna()
        & np.isfinite(df["precursor_mz"].astype(float))
        & (df["precursor_mz"].astype(float) > 0.0)
        & (df["num_peaks"].fillna(0).astype(int) > 0)
    )
    df = df.loc[keep].copy()
    df["adduct_norm"] = [norm_adduct(a) for a in df["adduct"].tolist()]
    df = df.loc[df["adduct_norm"].isin(ADDUCTS)].copy()
    df["pol"] = [polarity_id_from_adduct(a) for a in df["adduct_norm"].tolist()]
    df["is_tims"] = (df["instrument_class"].astype(str) == "timsTOF") & (df["ingest_lib"].astype(str) != "enveda-180")
    log(f"  After zero-leakage + validity filter: {len(df):,} spectra across {df['molecule_key'].nunique():,} molecules")

    # Summarize per molecule
    mol_grp = df.groupby("molecule_key", sort=False).agg(
        inchikey14=("inchikey14", "first"),
        smiles=("normalized_smiles", "first"),
        formula=("molecular_formula", "first"),
        n_spec=("orig_row", "size"),
        has_pos=("pol", lambda s: bool((s == POLARITY_POS).any())),
        has_neg=("pol", lambda s: bool((s == POLARITY_NEG).any())),
        is_tims=("is_tims", "any"),
        n_adducts=("adduct_norm", "nunique"),
    ).reset_index()
    mol_grp["element_class"] = [element_class_of(f) for f in mol_grp["formula"].tolist()]
    mol_grp["has_both_pol"] = mol_grp["has_pos"] & mol_grp["has_neg"]
    mol_grp["key14"] = mol_grp["molecule_key"].astype(str).str.slice(0, 14)

    # Deduplicate by key14 (keep richest molecule per 14-char connectivity block)
    mol_grp["_sort_prio"] = (
        mol_grp["has_both_pol"].astype(int) * 100
        + mol_grp["is_tims"].astype(int) * 50
        + (mol_grp["element_class"] == "CHO").astype(int) * 20
        + np.minimum(mol_grp["n_spec"].to_numpy(), 10)
    )
    mol_grp = mol_grp.sort_values("_sort_prio", ascending=False).drop_duplicates("key14", keep="first").reset_index(drop=True)

    # Select up to max_real_mols:
    # 1) Prioritize dual-polarity CHO & real-timsTOF multi-spectrum molecules
    # 2) Fill remaining multi-spec slots with dual-polarity + CHO multi-spec molecules
    # 3) Reserve ~1,000 slots for single-spectrum molecules (calibrated S=1 fallback)
    if len(mol_grp) > max_real_mols:
        single_all = mol_grp.loc[mol_grp["n_spec"] == 1].copy()
        multi_all = mol_grp.loc[mol_grp["n_spec"] >= 2].copy()
        n_single_want = min(len(single_all), 1000)
        n_multi_want = max_real_mols - n_single_want

        must_multi = (
            (multi_all["has_both_pol"] & (multi_all["element_class"] == "CHO"))
            | multi_all["is_tims"]
        )
        kept_multi = multi_all.loc[must_multi].copy()
        rem_multi = multi_all.loc[~must_multi].copy()

        parts = []
        if len(kept_multi) >= n_multi_want:
            parts.append(kept_multi.iloc[:n_multi_want])
        else:
            parts.append(kept_multi)
            slots = n_multi_want - len(kept_multi)
            if slots > 0 and len(rem_multi) > 0:
                w = (
                    1.0
                    + 4.0 * rem_multi["has_both_pol"].to_numpy(dtype=np.float64)
                    + 3.0 * (rem_multi["element_class"].to_numpy() == "CHO").astype(np.float64)
                )
                p = w / w.sum()
                idx_m = rng.choice(len(rem_multi), size=min(slots, len(rem_multi)), replace=False, p=p)
                parts.append(rem_multi.iloc[idx_m])

        if n_single_want > 0:
            w_s = 1.0 + 2.0 * (single_all["element_class"].to_numpy() == "CHO").astype(np.float64)
            p_s = w_s / w_s.sum()
            idx_s = rng.choice(len(single_all), size=n_single_want, replace=False, p=p_s)
            parts.append(single_all.iloc[idx_s])

        mol_grp = pd.concat(parts, ignore_index=True)

    # Deterministic train/val split by key14 hash
    hashes = np.array([key_hash(k) for k in mol_grp["key14"].tolist()], dtype=np.float64)
    val_thresh = int(val_frac * 10000)
    mol_grp["split"] = np.where((hashes % 10000) < val_thresh, "val", "train")
    mol_grp["source"] = "real"
    log(
        f"  Selected {len(mol_grp):,} real molecules: "
        f"train={int((mol_grp['split'] == 'train').sum()):,}, val={int((mol_grp['split'] == 'val').sum()):,}, "
        f"both_pol={int(mol_grp['has_both_pol'].sum()):,}, CHO={int((mol_grp['element_class'] == 'CHO').sum()):,}, "
        f"single_spec={int((mol_grp['n_spec'] == 1).sum()):,}"
    )

    # Select up to max_spectra_per_mol diverse spectra per selected molecule
    selected_keys = set(mol_grp["molecule_key"].tolist())
    df_sel = df.loc[df["molecule_key"].isin(selected_keys)].copy()
    df_sel["energy_bits"] = [pack_energy_bits(e) for e in df_sel["collision_energy_ev"].tolist()]

    chosen_orig_rows: list[int] = []
    chosen_energy_bits: list[int] = []
    chosen_adducts: list[str] = []
    chosen_mkeys: list[str] = []
    chosen_precs: list[float] = []
    chosen_npeaks: list[int] = []
    chosen_inst: list[str] = []

    for mkey, sub in df_sel.groupby("molecule_key", sort=False):
        ad_arr = sub["adduct_norm"].to_numpy()
        in_arr = sub["instrument_class"].astype(str).to_numpy()
        eb_arr = sub["energy_bits"].to_numpy(dtype=np.int64)
        np_arr = sub["num_peaks"].to_numpy(dtype=np.int64)
        pick = select_diverse_spectra_indices(ad_arr, in_arr, eb_arr, np_arr, max_spectra_per_mol, rng)
        sub_pick = sub.iloc[pick]
        chosen_orig_rows.extend(sub_pick["orig_row"].tolist())
        chosen_energy_bits.extend(sub_pick["energy_bits"].tolist())
        chosen_adducts.extend(sub_pick["adduct_norm"].tolist())
        chosen_mkeys.extend([str(mkey)] * len(pick))
        chosen_precs.extend(sub_pick["precursor_mz"].astype(float).tolist())
        chosen_npeaks.extend(sub_pick["num_peaks"].astype(int).tolist())
        chosen_inst.extend(sub_pick["instrument_class"].astype(str).tolist())

    # Read MS2 arrays ONLY for chosen rows
    log(f"  Loading MS2 peak arrays for {len(chosen_orig_rows):,} chosen real spectra...")
    row_order = np.argsort(chosen_orig_rows)
    sorted_rows = np.asarray(chosen_orig_rows, dtype=np.int64)[row_order]
    pf = pq.ParquetFile(COMBINED_PARQUET)
    mzs_out: list[Any] = [None] * len(sorted_rows)
    its_out: list[Any] = [None] * len(sorted_rows)
    cursor = 0
    row_offset = 0
    for rg in range(pf.num_row_groups):
        rg_n = pf.metadata.row_group(rg).num_rows
        end = row_offset + rg_n
        lo = cursor
        while cursor < len(sorted_rows) and sorted_rows[cursor] < end:
            cursor += 1
        if cursor > lo:
            local_idx = sorted_rows[lo:cursor] - row_offset
            rg_tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
            taken = rg_tbl.take(pa.array(local_idx))
            mz_list = taken.column("ms2_mzs").to_pylist()
            it_list = taken.column("ms2_normalized_intensities").to_pylist()
            for j, (mz_v, it_v) in enumerate(zip(mz_list, it_list)):
                mzs_out[lo + j] = np.asarray(mz_v, dtype=np.float32).tolist()
                its_out[lo + j] = np.asarray(it_v, dtype=np.float32).tolist()
        row_offset = end

    # Restore original order
    inv_order = np.empty_like(row_order)
    inv_order[row_order] = np.arange(len(row_order))
    spec_df = pd.DataFrame(
        {
            "molecule_key": chosen_mkeys,
            "adduct": chosen_adducts,
            "precursor_mz": np.asarray(chosen_precs, dtype=np.float64),
            "energy_bits": np.asarray(chosen_energy_bits, dtype=np.int64),
            "num_peaks": np.asarray(chosen_npeaks, dtype=np.int32),
            "instrument_class": chosen_inst,
            "is_simulated": np.zeros(len(chosen_mkeys), dtype=bool),
            "ms2_mzs": [mzs_out[i] for i in inv_order],
            "ms2_normalized_intensities": [its_out[i] for i in inv_order],
        }
    )

    mol_out = mol_grp[
        ["molecule_key", "key14", "inchikey14", "smiles", "formula", "element_class", "has_both_pol", "is_tims", "split", "source"]
    ].copy()
    return mol_out, spec_df


def load_simulated_coconut_multi_ce(
    banned: set[str],
    banned14: set[str],
    existing_key14: set[str],
    *,
    max_sim_mols: int = 25000,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load multi-CE `[20, 35, 60 eV]` simulated COCONUT spectra for structural diversity (train only!)."""
    if max_sim_mols <= 0 or not GLACIER_SIM_DIR.is_dir():
        return pd.DataFrame(), pd.DataFrame()

    e20_dir = GLACIER_SIM_DIR / "MH_20eV"
    e35_dir = GLACIER_SIM_DIR / "MH_35eV"
    e60_dir = GLACIER_SIM_DIR / "MH_60eV"
    if not (e20_dir.is_dir() and e35_dir.is_dir() and e60_dir.is_dir()):
        log("  Skipping simulated COCONUT: MH_{20,35,60}eV dirs not all present")
        return pd.DataFrame(), pd.DataFrame()

    parts20 = sorted(e20_dir.glob("part-*.parquet"))
    if not parts20:
        return pd.DataFrame(), pd.DataFrame()

    # Sample shard indices uniformly across the 167 shards so we get diverse formulas/masses
    n_shards = len(parts20)
    per_shard = max(50, int(np.ceil(max_sim_mols / max(n_shards, 1) * 1.4)))
    log(f"Scanning {n_shards} multi-CE simulated COCONUT shards (~{per_shard}/shard -> target {max_sim_mols:,} mols)...")

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    proton_mass = 1.007276466812
    eb_map = {20: pack_energy_bits([20.0]), 35: pack_energy_bits([35.0]), 60: pack_energy_bits([60.0])}

    mol_rows: list[dict[str, Any]] = []
    spec_rows: list[dict[str, Any]] = []
    seen_k14 = set(existing_key14)

    shard_order = rng.permutation(n_shards)
    for si in shard_order:
        if len(mol_rows) >= max_sim_mols:
            break
        name = parts20[si].name
        p20, p35, p60 = e20_dir / name, e35_dir / name, e60_dir / name
        if not (p20.is_file() and p35.is_file() and p60.is_file()):
            continue

        d20 = pq.read_table(p20, columns=["molecule_key", "smiles", "mz", "intensity", "error"]).to_pandas()
        d35 = pq.read_table(p35, columns=["molecule_key", "mz", "intensity", "error"]).to_pandas()
        d60 = pq.read_table(p60, columns=["molecule_key", "mz", "intensity", "error"]).to_pandas()

        d20 = d20[d20["error"].fillna("").astype(str) == ""].set_index("molecule_key")
        d35 = d35[d35["error"].fillna("").astype(str) == ""].set_index("molecule_key")
        d60 = d60[d60["error"].fillna("").astype(str) == ""].set_index("molecule_key")
        common = d20.index.intersection(d35.index).intersection(d60.index)
        if len(common) == 0:
            continue

        cand_keys = [
            str(k)
            for k in common
            if str(k) not in banned and str(k)[:14] not in banned14 and str(k)[:14] not in seen_k14
        ]
        if not cand_keys:
            continue
        if len(cand_keys) > per_shard:
            pick_idx = rng.choice(len(cand_keys), size=per_shard, replace=False)
            cand_keys = [cand_keys[i] for i in pick_idx]

        for mk in cand_keys:
            if len(mol_rows) >= max_sim_mols:
                break
            k14 = mk[:14]
            if k14 in seen_k14 or mk in banned or k14 in banned14:
                continue
            r20 = d20.loc[mk]
            r35 = d35.loc[mk]
            r60 = d60.loc[mk]
            if isinstance(r20, pd.DataFrame):
                r20 = r20.iloc[0]
            if isinstance(r35, pd.DataFrame):
                r35 = r35.iloc[0]
            if isinstance(r60, pd.DataFrame):
                r60 = r60.iloc[0]

            smi = str(r20["smiles"])
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            formula = rdMolDescriptors.CalcMolFormula(mol)
            el_cls = element_class_of(formula)
            prec_mz = float(Descriptors.ExactMolWt(mol) + proton_mass)
            if not np.isfinite(prec_mz) or prec_mz <= 0.0:
                continue

            tri_specs = []
            ok_all = True
            for ev, row in ((20, r20), (35, r35), (60, r60)):
                mz_a = np.asarray(row["mz"], dtype=np.float32)
                it_a = np.asarray(row["intensity"], dtype=np.float32)
                if len(mz_a) == 0 or len(mz_a) != len(it_a):
                    ok_all = False
                    break
                tri_specs.append((ev, mz_a.tolist(), it_a.tolist(), len(mz_a)))
            if not ok_all:
                continue

            seen_k14.add(k14)
            mol_rows.append(
                {
                    "molecule_key": mk,
                    "key14": k14,
                    "inchikey14": k14,
                    "smiles": smi,
                    "formula": formula,
                    "element_class": el_cls,
                    "has_both_pol": False,
                    "is_tims": False,
                    "split": "train",
                    "source": "sim_coconut_ce",
                }
            )
            for ev, mz_l, it_l, n_pk in tri_specs:
                spec_rows.append(
                    {
                        "molecule_key": mk,
                        "adduct": "[M+H]+",
                        "precursor_mz": prec_mz,
                        "energy_bits": eb_map[ev],
                        "num_peaks": int(n_pk),
                        "instrument_class": "unknown",
                        "is_simulated": True,
                        "ms2_mzs": mz_l,
                        "ms2_normalized_intensities": it_l,
                    }
                )

    log(f"  Loaded {len(mol_rows):,} multi-CE simulated COCONUT molecules ({len(spec_rows):,} spectra)")
    return pd.DataFrame(mol_rows), pd.DataFrame(spec_rows)


def mine_isomer_pools(
    mol_df: pd.DataFrame,
    banned: set[str],
    banned14: set[str],
    *,
    max_train_isomers: int = 32,
    max_val_isomers: int = 64,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mine same-formula regioisomer negatives from `build/formula_to_isomer/index` with zero leakage."""
    log("Mining same-formula isomer pools from build/formula_to_isomer/index...")
    idx = Index()

    val_key14 = set(mol_df.loc[mol_df["split"] == "val", "key14"].astype(str).tolist())
    # Unique structures registry: key -> smiles
    struct_map: dict[str, str] = {}
    for mk, smi in zip(mol_df["molecule_key"].tolist(), mol_df["smiles"].tolist()):
        struct_map[str(mk)] = str(smi)

    # Group molecules by uint64 formula_key (avoid float64 precision loss / int64 overflow!)
    fks_list = [formula_to_key(str(f)) for f in mol_df["formula"].tolist()]
    valid_fk = sorted({int(fk) for fk in fks_list if fk is not None and int(fk) >= 0})
    formula_cache: dict[int, tuple[list[str], list[str], np.ndarray]] = {}
    for fk in valid_fk:
        tbl = idx.entries(np.uint64(fk))
        if tbl.num_rows == 0:
            continue
        keys_l = tbl.column("key").to_pylist()
        smis_l = tbl.column("smiles").to_pylist()
        bio_l = tbl.column("biological").to_numpy(zero_copy_only=False).astype(bool)
        coc_l = tbl.column("in_coconut").to_numpy(zero_copy_only=False).astype(bool)
        chg_l = tbl.column("charge").to_numpy(zero_copy_only=False)
        lbl_l = tbl.column("labelled").to_numpy(zero_copy_only=False).astype(bool)
        ann_l = bio_l | coc_l
        clean_k, clean_s, clean_a = [], [], []
        for k, s, a, chg, lbl in zip(keys_l, smis_l, ann_l, chg_l, lbl_l):
            if chg != 0 or lbl:
                continue
            ks = str(k)
            k14 = ks[:14]
            if ks in banned or k14 in banned14 or not s:
                continue
            clean_k.append(ks)
            clean_s.append(str(s))
            clean_a.append(bool(a))
        if clean_k:
            # Cap per-formula pool to <= 15 (prioritizing annotated/COCONUT) so unique structures stay <= 200k
            ann_arr = np.asarray(clean_a, dtype=bool)
            if len(clean_k) > 15:
                ann_idx = np.flatnonzero(ann_arr)
                unann_idx = np.flatnonzero(~ann_arr)
                picked: list[int] = []
                if len(ann_idx) > 0:
                    take_a = min(len(ann_idx), 12)
                    picked.extend(rng.choice(ann_idx, size=take_a, replace=False).tolist())
                rem = 15 - len(picked)
                if rem > 0 and len(unann_idx) > 0:
                    take_u = min(len(unann_idx), rem)
                    picked.extend(rng.choice(unann_idx, size=take_u, replace=False).tolist())
                clean_k = [clean_k[j] for j in picked]
                clean_s = [clean_s[j] for j in picked]
                ann_arr = ann_arr[picked]
            formula_cache[int(fk)] = (clean_k, clean_s, ann_arr)

    pool_rows: list[dict[str, Any]] = []
    val_panel_rows: list[dict[str, Any]] = []

    for row, fk in zip(mol_df.itertuples(index=False), fks_list):
        if fk is None:
            continue
        fk_int = int(fk)
        entry = formula_cache.get(fk_int)
        if entry is None:
            continue
        cand_k, cand_s, cand_a = entry
        is_val = row.split == "val"
        cap = max_val_isomers if is_val else max_train_isomers
        pos_k14 = str(row.key14)

        # Exclude self (same 14-char key) and for train exclude any val key14!
        valid_idx_ann = []
        valid_idx_unann = []
        for j, ks in enumerate(cand_k):
            k14 = ks[:14]
            if k14 == pos_k14:
                continue
            if (not is_val) and (k14 in val_key14):
                continue
            if cand_a[j]:
                valid_idx_ann.append(j)
            else:
                valid_idx_unann.append(j)

        # Prioritize annotated/COCONUT isomers (hard NP confusers), then PubChem isomers
        chosen_idx: list[int] = []
        if valid_idx_ann:
            if len(valid_idx_ann) > cap:
                chosen_idx.extend(rng.choice(valid_idx_ann, size=cap, replace=False).tolist())
            else:
                chosen_idx.extend(valid_idx_ann)
        rem_cap = cap - len(chosen_idx)
        if rem_cap > 0 and valid_idx_unann:
            if len(valid_idx_unann) > rem_cap:
                chosen_idx.extend(rng.choice(valid_idx_unann, size=rem_cap, replace=False).tolist())
            else:
                chosen_idx.extend(valid_idx_unann)

        neg_keys = [cand_k[j] for j in chosen_idx]
        for j in chosen_idx:
            if cand_k[j] not in struct_map:
                struct_map[cand_k[j]] = cand_s[j]

        if is_val:
            val_panel_rows.append({"molecule_key": str(row.molecule_key), "neg_keys": neg_keys})
        else:
            pool_rows.append({"molecule_key": str(row.molecule_key), "neg_keys": neg_keys})

    struct_df = pd.DataFrame({"key": list(struct_map.keys()), "smiles": list(struct_map.values())})
    pool_df = pd.DataFrame(pool_rows)
    val_panel_df = pd.DataFrame(val_panel_rows)
    log(
        f"  Mined isomer pools: train_pools={len(pool_df):,}, val_panels={len(val_panel_df):,}, "
        f"total_unique_structures={len(struct_df):,}"
    )
    return struct_df, pool_df, val_panel_df


def verify_zero_leakage_strict(
    mol_df: pd.DataFrame,
    struct_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    banned: set[str],
    banned14: set[str],
) -> dict[str, Any]:
    """Run hard zero-leakage assertions on train, val, negative isomers, and cross-split overlaps."""
    train_df = mol_df.loc[mol_df["split"] == "train"]
    val_df = mol_df.loc[mol_df["split"] == "val"]

    train_chk = assert_zero_leakage(
        "train_molecules",
        train_df["molecule_key"].astype(str).tolist(),
        banned,
        banned14,
        ik14s=train_df["inchikey14"].astype(str).tolist(),
    )
    val_chk = assert_zero_leakage(
        "val_molecules",
        val_df["molecule_key"].astype(str).tolist(),
        banned,
        banned14,
        ik14s=val_df["inchikey14"].astype(str).tolist(),
    )
    struct_chk = assert_zero_leakage(
        "all_structures",
        struct_df["key"].astype(str).tolist(),
        banned,
        banned14,
    )

    train_k14 = set(train_df["key14"].astype(str).tolist())
    val_k14 = set(val_df["key14"].astype(str).tolist())
    tv_overlap = len(train_k14 & val_k14)
    if tv_overlap != 0:
        raise RuntimeError(f"train/val key14 overlap = {tv_overlap} (must be 0)")

    neg_val_overlap = 0
    for nk_list in pool_df["neg_keys"].tolist():
        for nk in nk_list:
            if str(nk)[:14] in val_k14:
                neg_val_overlap += 1
    if neg_val_overlap != 0:
        raise RuntimeError(f"train negative isomer / val key14 overlap = {neg_val_overlap} (must be 0)")

    return {
        "train_molecules": train_chk,
        "val_molecules": val_chk,
        "all_structures": struct_chk,
        "train_val_key14_overlap": tv_overlap,
        "train_neg_val_overlap": neg_val_overlap,
        "casmi_files_read": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage training pack for MultiSpecSetFormer.")
    ap.add_argument("--out", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--audit-json", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--max-real-mols", type=int, default=13500)
    ap.add_argument("--max-sim-mols", type=int, default=5000)
    ap.add_argument("--max-spectra-per-mol", type=int, default=4)
    ap.add_argument("--max-train-isomers", type=int, default=15)
    ap.add_argument("--max-val-isomers", type=int, default=15)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    with lock(args.out):
        banned, banned14, banned_stats = build_strict_banned_set()
        log(f"Built strict banned set: {len(banned):,} full keys / {len(banned14):,} 14-char prefixes (casmi_files_read=0)")

        real_mols, real_specs = load_real_molecules_and_spectra(
            banned,
            banned14,
            max_real_mols=args.max_real_mols,
            max_spectra_per_mol=args.max_spectra_per_mol,
            val_frac=args.val_frac,
            rng=rng,
        )
        existing_k14 = set(real_mols["key14"].astype(str).tolist())
        sim_mols, sim_specs = load_simulated_coconut_multi_ce(
            banned,
            banned14,
            existing_k14,
            max_sim_mols=args.max_sim_mols,
            rng=rng,
        )

        mol_df = pd.concat([real_mols, sim_mols], ignore_index=True) if len(sim_mols) else real_mols
        spec_df = pd.concat([real_specs, sim_specs], ignore_index=True) if len(sim_specs) else real_specs

        struct_df, pool_df, val_panel_df = mine_isomer_pools(
            mol_df,
            banned,
            banned14,
            max_train_isomers=args.max_train_isomers,
            max_val_isomers=args.max_val_isomers,
            rng=rng,
        )

        leak_res = verify_zero_leakage_strict(mol_df, struct_df, pool_df, banned, banned14)
        log("ZERO-LEAKAGE ASSERTIONS PASSED (0 leaks, casmi_files_read=0)")

        # Write pack files
        banned_txt = args.out / "banned_keys.txt"
        banned_txt.write_text("\n".join(sorted(banned)) + "\n", encoding="utf-8")

        pq.write_table(pa.Table.from_pandas(mol_df, preserve_index=False), args.out / "molecules.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), args.out / "spectra.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(struct_df, preserve_index=False), args.out / "structures.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), args.out / "isomer_pools.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(val_panel_df, preserve_index=False), args.out / "val_panel.parquet", compression="zstd")

        pack_files = {}
        for fname in ("banned_keys.txt", "molecules.parquet", "spectra.parquet", "structures.parquet", "isomer_pools.parquet", "val_panel.parquet"):
            p = args.out / fname
            sz = p.stat().st_size
            pack_files[fname] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 2), "sha256": sha256_file(p)}

        tr_m = mol_df[mol_df["split"] == "train"]
        va_m = mol_df[mol_df["split"] == "val"]
        audit = {
            "schema": "track3_multispec_setformer_pack/v1",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": args.seed,
            "banned_stats": banned_stats,
            "zero_leakage_assertions": leak_res,
            "counts": {
                "train_molecules_total": int(len(tr_m)),
                "train_real_molecules": int((tr_m["source"] == "real").sum()),
                "train_sim_coconut_molecules": int((tr_m["source"] == "sim_coconut_ce").sum()),
                "train_cho": int((tr_m["element_class"] == "CHO").sum()),
                "train_chno": int((tr_m["element_class"] == "CHNO").sum()),
                "train_both_polarities": int(tr_m["has_both_pol"].sum()),
                "train_real_timstof": int(tr_m["is_tims"].sum()),
                "val_molecules": int(len(va_m)),
                "val_cho": int((va_m["element_class"] == "CHO").sum()),
                "val_both_polarities": int(va_m["has_both_pol"].sum()),
                "val_real_timstof": int(va_m["is_tims"].sum()),
                "total_spectra": int(len(spec_df)),
                "real_spectra": int((~spec_df["is_simulated"]).sum()),
                "simulated_spectra": int(spec_df["is_simulated"].sum()),
                "unique_structures": int(len(struct_df)),
                "train_isomer_pools": int(len(pool_df)),
                "val_panels": int(len(val_panel_df)),
                "adduct_counts": dict(Counter(spec_df["adduct"].tolist()).most_common(20)),
            },
            "pack_files": pack_files,
            "elapsed_seconds": round(time.time() - t0, 1),
        }

        (args.out / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

        total_mb = sum(v["mb"] for v in pack_files.values())
        log(f"Pack complete in {audit['elapsed_seconds']}s ({total_mb:.1f} MB total) -> {args.out}")
        log(f"Audit written -> {args.audit_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
