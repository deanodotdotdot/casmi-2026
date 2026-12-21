"""Build deterministic, zero-leakage 50,000-molecule COCONUT 2.0 pilot manifest + real-spectrum replay manifest.

Track 3 Idea #39 Stage-2 Pilot (W9-A):
  1. Strict superset banned-key set (ZERO CASMI spectrum/eval files read):
     - `collect_banned_keys()` (`pipeline/formula_to_isomer/mmp_edit_gen.py`)
     - `build_banned_key_set(FROZEN_DIR, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)`
       (covers `exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` + aliases,
       `identity_registry.parquet` protected groups + CASMI 2022/2017/Enveda/TIMS Bench tags,
       ALL unseen dev primary-denominator answers, and ALL `dev04_cube` answers)
     - Enforced on BOTH full `molecule_key` AND 14-char InChIKey prefix (`key[:14]`) AND `inchikey14`.
  2. 50,000 leak-free non-reference COCONUT 2.0 structures from `build/pool/pool.parquet`:
     - Strictly excludes `banned_all | reference/keys.npy` (both full key and 14-char prefix).
     - `35,000` hard CHO structures + `15,000` CHNO/other structural diversity structures.
     - Stratified across mass bands (`100-348`, `348-500`, `500-850` Da) emphasizing hard `348-850` Da NP CHO.
     - `strip_stereo = False` LOCKED: original stereochemical SMILES (`@`, `@@`, `/`, `\\`) preserved verbatim.
     - Deterministic hash-based `train` / `val` split (`95%` / `5%` by 14-char prefix).
  3. Leak-free real-spectrum replay manifest from `build/clean/combined.parquet`:
     - Strictly excludes ALL banned keys (full key, 14-char prefix, AND `inchikey14`).
     - Preserves CHO + CHNO + other + multi-adduct + real `timsTOF` / `Orbitrap` / `QTOF` / `FT-ICR` /
       `ion trap` / `QQQ` / `unknown` diversity so warm-start fine-tuning NEVER drifts on real `timsTOF`.
  4. Same-formula hard negative isomer pools from `build/formula_to_isomer/index`:
     - Strictly scrubbed of all banned keys AND internal validation keys from training pools.

Usage:
  nice -n 10 OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/track3_w9a_g2pack_pilot/build_pilot_manifest.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.glacier.timstof import simulable_smiles  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    INSTRUMENT_VOCAB,
    adduct_id,
    instrument_id,
)
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
POOL_PARQUET = INPUTS / "pool" / "pool.parquet"
REF_KEYS_NPY = INPUTS / "isomer_rank" / "reference" / "keys.npy"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"

OUT_MANIFEST_DEFAULT = OUT / "track3_w9a_g2pack_pilot" / "manifest"
STATS_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_w9a_g2pack_pilot" / "manifest_stats.json"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
SIM_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-")
REAL_TARGET_ADDUCTS: frozenset[str] = frozenset({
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
})

_NON_CHO_RE = re.compile(
    r"[NnSsPpFfIiBb]|Cl|Br|Si|Se|As|Na|K|Ca|Mg|Fe|Zn|Cu|Mn|Co|Ni|Al|Li|Hg|Pb|Sn|Te|Ge|Sb|Bi|Ti|Cr|Mo|Ag|Au|Pt|Pd|Ru|Rh"
)
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
_STEREO_RE = re.compile(r"[@/\\]")
SEED = 20261203


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def is_cho_smiles(smi: str) -> bool:
    if not isinstance(smi, str) or not smi or "." in smi:
        return False
    return _NON_CHO_RE.search(smi) is None and ("C" in smi or "c" in smi)


def element_class_of_formula(formula: Any) -> str:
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
    """Collect ALL unseen dev primary-denominator answers AND all dev04_cube answers (STRICT ZERO CASMI READS!)."""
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
    """Build superset banned key set combining `collect_banned_keys()` and `build_banned_key_set()`."""
    dev_keys, dev_counts = collect_dev_and_cube_exclusion_keys()
    banned_fl, counts_fl = build_banned_key_set(
        FROZEN_DIR,
        dev_unseen_answer_keys=dev_keys,
        require_identity_registry=True,
    )
    mmp_raw = collect_banned_keys()
    mmp_keys = set(mmp_raw[0]) if isinstance(mmp_raw, tuple) else set(mmp_raw)

    t1_path = FROZEN_DIR / "final_slice_t1.txt"
    t1_keys = {
        line.strip()
        for line in t1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    banned = set(banned_fl) | mmp_keys | t1_keys
    verify_res = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN_DIR)
    banned14 = {k[:14] for k in banned if len(k) >= 14}
    meta = {
        **counts_fl,
        **dev_counts,
        "mmp_collect_banned_keys": len(mmp_keys),
        "final_slice_t1_keys": len(t1_keys),
        "total_banned_full": len(banned),
        "total_banned_prefix14": len(banned14),
        "holdout_verification": verify_res,
        "casmi_files_read": 0,
    }
    return banned, banned14, meta


def _mass_band(m: float) -> str:
    if m < 100.0:
        return "lt100"
    if m <= 348.0:
        return "100_348"
    if m <= 500.0:
        return "348_500"
    if m <= 850.0:
        return "500_850"
    return "gt850"


def _deterministic_stratified_sample(
    df: pd.DataFrame,
    target_n: int,
    band_weights: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Deterministically sample `target_n` rows stratified by mass band, preserving stereochemical SMILES."""
    if len(df) <= target_n:
        return df.copy()
    rng = np.random.default_rng(seed)
    work = df.copy()
    work["mass_band"] = [ _mass_band(float(x)) for x in work["exact_mass"].to_numpy(np.float64) ]
    # Sort deterministically by molecule_key before sampling
    work = work.sort_values("molecule_key", kind="mergesort").reset_index(drop=True)

    # Compute target counts per band proportional to band_weights, capped by availability
    avail = work["mass_band"].value_counts().to_dict()
    bands = [b for b in ("100_348", "348_500", "500_850") if avail.get(b, 0) > 0]
    w_sum = sum(band_weights.get(b, 0.0) for b in bands)
    alloc: dict[str, int] = {}
    for b in bands:
        alloc[b] = min(avail[b], int(round(target_n * band_weights.get(b, 0.0) / max(w_sum, 1e-12))))

    # Rebalance any remainder across bands with spare capacity
    rem = target_n - sum(alloc.values())
    if rem > 0:
        for b in ("348_500", "500_850", "100_348"):
            if rem <= 0:
                break
            spare = avail.get(b, 0) - alloc.get(b, 0)
            if spare > 0:
                add = min(spare, rem)
                alloc[b] = alloc.get(b, 0) + add
                rem -= add
    elif rem < 0:
        for b in ("100_348", "500_850", "348_500"):
            if rem >= 0:
                break
            take = min(alloc.get(b, 0), -rem)
            alloc[b] -= take
            rem += take

    parts: list[pd.DataFrame] = []
    for b in bands:
        n_b = alloc.get(b, 0)
        if n_b <= 0:
            continue
        sub = work.loc[work["mass_band"] == b]
        idx = rng.choice(len(sub), size=n_b, replace=False)
        idx.sort()
        parts.append(sub.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def _compute_formula_and_validate_smiles(df: pd.DataFrame, max_valid: int) -> pd.DataFrame:
    """Validate RDKit parse + GLACIER v2 simulability + compute canonical formula & formula_key.

    `strip_stereo=False` LOCKED: original `smiles` column is NEVER stripped of stereochemistry.
    """
    from rdkit.Chem import rdMolDescriptors

    rows: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        smi = str(row.smiles)
        if not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if simulable_smiles(smi, adduct="[M+H]+") is None:
            continue
        formula = rdMolDescriptors.CalcMolFormula(mol)
        fkey = formula_to_key(formula)
        if fkey is None:
            continue
        exact_m = float(rdMolDescriptors.CalcExactMolWt(mol))
        el_cls = element_class_of_formula(formula)
        k = str(row.molecule_key)
        k14 = k[:14]
        split = "val" if (key_hash(k14) % 20 == 0) else "train"
        rows.append({
            "molecule_key": k,
            "key14": k14,
            "smiles": smi,  # verbatim stereo-preserving SMILES (strip_stereo=False)
            "has_stereo": bool(_STEREO_RE.search(smi)),
            "molecular_formula": formula,
            "formula_key": np.uint64(fkey),
            "exact_mass": exact_m,
            "element_class": el_cls,
            "mass_band": _mass_band(exact_m),
            "split": split,
        })
        if len(rows) >= max_valid:
            break
    return pd.DataFrame(rows)


def build_coconut_pilot_manifest(
    banned: set[str],
    banned14: set[str],
    *,
    n_cho: int = 35_000,
    n_other: int = 15_000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select deterministic 50,000 leak-free non-reference COCONUT 2.0 molecules (`35k CHO + 15k CHNO/other`)."""
    t0 = time.time()
    ref_keys = set(np.load(REF_KEYS_NPY, allow_pickle=True).astype(str))
    ref_keys14 = {k[:14] for k in ref_keys if len(k) >= 14}

    pool = pq.read_table(
        POOL_PARQUET,
        columns=["molecule_key", "smiles", "exact_mass", "in_coconut"],
    ).to_pandas()
    coco = pool.loc[pool["in_coconut"].fillna(False).to_numpy(bool)].copy()
    n_coco_total = int(len(coco))

    # Keep mass in [100, 850] Da (GLACIER v2 & timsTOF NP range) and non-salt
    m = coco["exact_mass"].to_numpy(np.float64)
    coco = coco.loc[(m >= 100.0) & (m <= 850.0)].copy()

    keys = coco["molecule_key"].astype(str)
    keys14 = keys.str.slice(0, 14)
    mask_banned = keys.isin(banned) | keys14.isin(banned14)
    mask_ref = keys.isin(ref_keys) | keys14.isin(ref_keys14)
    clean = coco.loc[~mask_banned & ~mask_ref].copy()

    # Deduplicate by 14-char InChIKey connectivity (keep first deterministically)
    clean["key14"] = clean["molecule_key"].astype(str).str.slice(0, 14)
    clean = clean.sort_values("molecule_key", kind="mergesort").drop_duplicates("key14", keep="first").reset_index(drop=True)

    is_cho = np.array([is_cho_smiles(s) for s in clean["smiles"].astype(str).tolist()], dtype=bool)
    cho_pool = clean.loc[is_cho].copy()
    other_pool = clean.loc[~is_cho].copy()

    # Oversample by 12% before RDKit/GLACIER simulable_smiles validation so we hit exact target counts
    oversample_factor = 1.15
    cho_cand = _deterministic_stratified_sample(
        cho_pool,
        min(len(cho_pool), int(round(n_cho * oversample_factor))),
        {"100_348": 0.25, "348_500": 0.45, "500_850": 0.30},
        seed=seed + 1,
    )
    other_cand = _deterministic_stratified_sample(
        other_pool,
        min(len(other_pool), int(round(n_other * oversample_factor))),
        {"100_348": 0.30, "348_500": 0.45, "500_850": 0.25},
        seed=seed + 2,
    )

    log(f"Validating {len(cho_cand):,} CHO and {len(other_cand):,} CHNO/other COCONUT candidates (strip_stereo=False)...")
    cho_df = _compute_formula_and_validate_smiles(cho_cand, max_valid=n_cho)
    other_df = _compute_formula_and_validate_smiles(other_cand, max_valid=n_other)
    # Keep strictly CHO in cho_df and non-CHO in other_df
    cho_df = cho_df.loc[cho_df["element_class"] == "CHO"].reset_index(drop=True)
    other_df = other_df.loc[other_df["element_class"] != "CHO"].reset_index(drop=True)

    manifest = pd.concat([cho_df, other_df], ignore_index=True)
    manifest = manifest.sort_values("molecule_key", kind="mergesort").reset_index(drop=True)

    # Hard zero-leakage assertions
    m_keys = set(manifest["molecule_key"].astype(str))
    m_keys14 = set(manifest["key14"].astype(str))
    assert_zero_leakage("coconut_50k", m_keys, banned, banned14)
    if m_keys14 & banned14:
        raise AssertionError(f"LEAKAGE: {len(m_keys14 & banned14)} 14-char prefix overlaps with banned!")
    if (m_keys & ref_keys) or (m_keys14 & ref_keys14):
        raise AssertionError("LEAKAGE: COCONUT pilot overlaps reference/keys.npy!")

    stats = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_coconut_total": n_coco_total,
        "n_reference_keys": len(ref_keys),
        "n_selected_total": int(len(manifest)),
        "n_selected_cho": int((manifest["element_class"] == "CHO").sum()),
        "n_selected_chno": int((manifest["element_class"] == "CHNO").sum()),
        "n_selected_other": int((manifest["element_class"] == "other").sum()),
        "n_has_stereo_smiles": int(manifest["has_stereo"].sum()),
        "frac_has_stereo_smiles": round(float(manifest["has_stereo"].mean()), 4) if len(manifest) else 0.0,
        "strip_stereo": False,
        "split_counts": {str(k): int(v) for k, v in manifest["split"].value_counts().items()},
        "mass_band_counts": {str(k): int(v) for k, v in manifest["mass_band"].value_counts().items()},
        "banned_full_overlaps": 0,
        "banned_prefix14_overlaps": 0,
        "reference_overlaps": 0,
    }
    return manifest, stats


def build_real_replay_manifest(
    banned: set[str],
    banned14: set[str],
    *,
    max_spectra_per_mol: int = 8,
    max_total_spectra: int = 200_000,
    max_e180_fraction: float = 0.25,
    seed: int = SEED + 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build leak-free real-spectrum replay manifest from `build/clean/combined.parquet`.

    Stratified quotas prevent synthetic `enveda-180` (`e180`) from dominating replay:
      1. `e180` (`ingest_lib` contains `enveda`) strictly capped at `<= max_e180_fraction` (default `25%`, <= `30%`).
      2. ALL leak-free non-e180 real `timsTOF` spectra kept first.
      3. Non-e180 CHO spectra (up to `75,000`) across diverse adducts & instruments.
      4. Remaining slots filled with non-e180 CHNO & other spectra (GNPS/MoNA/MassBank/etc.).
    Strictly excludes ALL banned keys on `molecule_key`, `molecule_key[:14]`, AND `inchikey14`.
    """
    t0 = time.time()
    cols = [
        "molecule_key",
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "precursor_mz",
        "instrument_class",
        "instrument_type",
        "collision_energy_ev",
        "num_peaks",
        "ingest_lib",
        "observation_key",
    ]
    tbl = pq.read_table(COMBINED_PARQUET, columns=cols)
    df = tbl.to_pandas()
    n_raw = int(len(df))

    # Drop invalid / missing SMILES or spectra
    df = df.loc[
        df["molecule_key"].notna()
        & df["normalized_smiles"].notna()
        & df["molecular_formula"].notna()
        & (df["num_peaks"].fillna(0).to_numpy(np.int64) >= 3)
        & df["precursor_mz"].notna()
    ].copy()

    # Strict triple-check leakage filter: molecule_key, molecule_key[:14], inchikey14
    mk = df["molecule_key"].astype(str)
    mk14 = mk.str.slice(0, 14)
    ik14 = df["inchikey14"].fillna("").astype(str).str.slice(0, 14)
    is_banned = mk.isin(banned) | mk14.isin(banned14) | ik14.isin(banned14)
    n_banned_dropped = int(is_banned.sum())
    df = df.loc[~is_banned].copy()

    # Normalize adducts and filter to target adducts
    df["adduct_norm"] = [norm_adduct(a) for a in df["adduct"].tolist()]
    df = df.loc[df["adduct_norm"].isin(REAL_TARGET_ADDUCTS)].copy()

    # Element class & instrument
    df["element_class"] = [element_class_of_formula(f) for f in df["molecular_formula"].tolist()]
    inst_src = [
        ic if (isinstance(ic, str) and ic in INSTRUMENT_VOCAB) else it
        for ic, it in zip(df["instrument_class"].tolist(), df["instrument_type"].tolist())
    ]
    df["inst_id"] = [instrument_id(x, allow_simulated=False) for x in inst_src]
    df["inst_label"] = [INSTRUMENT_VOCAB[i] for i in df["inst_id"].tolist()]
    df["adduct_id"] = [adduct_id(a) for a in df["adduct_norm"].tolist()]
    df["is_real_timstof"] = df["inst_label"] == "timsTOF"
    df["is_e180"] = df["ingest_lib"].astype(str).str.contains("enveda", case=False, na=False)
    df["key14"] = df["molecule_key"].astype(str).str.slice(0, 14)
    df["split"] = ["val" if (key_hash(k) % 20 == 0) else "train" for k in df["key14"].tolist()]

    # Priority per molecule: non-e180 real timsTOF first, then diverse adducts, then CHO
    prio = (
        (~df["is_e180"]).astype(np.int64) * 200
        + df["is_real_timstof"].astype(np.int64) * 100
        + df["adduct_norm"].isin({"[M+CH2O2-H]-", "[M-H]-", "[M-H2O+H]+"}).astype(np.int64) * 10
        + (df["element_class"] == "CHO").astype(np.int64) * 5
    )
    df["_prio"] = prio
    df = df.sort_values(["molecule_key", "_prio", "observation_key"], ascending=[True, False, True], kind="mergesort")
    df = df.groupby("molecule_key", sort=False).head(int(max_spectra_per_mol)).reset_index(drop=True)

    # Stratified quotas: e180 strictly <= max_e180_fraction (default 25%, hard guard <= 30%)
    rng = np.random.default_rng(seed)

    def _sample_cap(sub: pd.DataFrame, cap: int) -> pd.DataFrame:
        if len(sub) <= cap:
            return sub
        idx = rng.choice(len(sub), size=int(cap), replace=False)
        idx.sort()
        return sub.iloc[idx]

    e180_cap = int(round(max_total_spectra * float(max_e180_fraction)))
    non_e180_budget = max(0, int(max_total_spectra) - e180_cap)

    df_e180 = df.loc[df["is_e180"]].reset_index(drop=True)
    df_non = df.loc[~df["is_e180"]].reset_index(drop=True)

    # Non-e180 buckets (disjoint):
    # 1) ALL non-e180 real timsTOF
    b_tims = df_non.loc[df_non["is_real_timstof"]].reset_index(drop=True)
    rem_non = df_non.loc[~df_non["is_real_timstof"]].reset_index(drop=True)
    # 2) Non-e180 CHO (up to 75k)
    b_cho_all = rem_non.loc[rem_non["element_class"] == "CHO"].reset_index(drop=True)
    b_chno_other_all = rem_non.loc[rem_non["element_class"] != "CHO"].reset_index(drop=True)

    sel_tims = _sample_cap(b_tims, non_e180_budget)
    rem_budget = max(0, non_e180_budget - len(sel_tims))
    cho_target = min(len(b_cho_all), min(75_000, rem_budget))
    sel_cho = _sample_cap(b_cho_all, cho_target)
    rem_budget = max(0, rem_budget - len(sel_cho))
    sel_chno_other = _sample_cap(b_chno_other_all, rem_budget)
    sel_e180 = _sample_cap(df_e180, e180_cap)

    df = pd.concat([sel_tims, sel_cho, sel_chno_other, sel_e180], ignore_index=True)

    # Compute formula_key for same-formula negative pooling
    uniq_f = df["molecular_formula"].astype(str).unique().tolist()
    f_map = {f: formula_to_key(f) for f in uniq_f}
    df["formula_key"] = df["molecular_formula"].astype(str).map(f_map)
    df = df.loc[df["formula_key"].notna()].copy()
    df["formula_key"] = df["formula_key"].astype(np.uint64)
    df["has_stereo"] = [bool(_STEREO_RE.search(s)) for s in df["normalized_smiles"].astype(str).tolist()]

    e180_frac = float(df["is_e180"].mean()) if len(df) else 0.0
    if e180_frac > 0.30:
        raise AssertionError(f"e180 share {e180_frac:.4f} exceeds 0.30 cap!")

    # Hard zero-leakage assertions
    r_keys = set(df["molecule_key"].astype(str))
    r_keys14 = set(df["key14"].astype(str))
    r_ik14 = set(df["inchikey14"].fillna("").astype(str).str.slice(0, 14)) - {""}
    assert_zero_leakage("real_replay", r_keys, banned, banned14, ik14s=list(r_ik14))
    if (r_keys14 & banned14) or (r_ik14 & banned14):
        raise AssertionError("LEAKAGE: real replay manifest overlaps banned 14-char keys!")

    keep_cols = [
        "observation_key",
        "molecule_key",
        "key14",
        "normalized_smiles",
        "has_stereo",
        "molecular_formula",
        "formula_key",
        "element_class",
        "adduct_norm",
        "adduct_id",
        "precursor_mz",
        "inst_label",
        "inst_id",
        "is_real_timstof",
        "is_e180",
        "ingest_lib",
        "num_peaks",
        "split",
    ]
    out_df = df[keep_cols].rename(columns={"normalized_smiles": "smiles", "adduct_norm": "adduct"}).reset_index(drop=True)

    stats = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_combined_raw": n_raw,
        "n_banned_rows_dropped": n_banned_dropped,
        "n_replay_spectra": int(len(out_df)),
        "n_replay_unique_mols": int(out_df["molecule_key"].nunique()),
        "n_e180_spectra": int(out_df["is_e180"].sum()),
        "e180_fraction": round(e180_frac, 4),
        "n_non_e180_timstof_spectra": int((out_df["is_real_timstof"] & ~out_df["is_e180"]).sum()),
        "n_has_stereo_smiles": int(out_df["has_stereo"].sum()),
        "strip_stereo": False,
        "ingest_lib_counts": {str(k): int(v) for k, v in out_df["ingest_lib"].astype(str).value_counts().items()},
        "element_class_counts": {str(k): int(v) for k, v in out_df["element_class"].value_counts().items()},
        "instrument_counts": {str(k): int(v) for k, v in out_df["inst_label"].value_counts().items()},
        "adduct_counts": {str(k): int(v) for k, v in out_df["adduct"].value_counts().items()},
        "split_counts": {str(k): int(v) for k, v in out_df["split"].value_counts().items()},
        "banned_full_overlaps": 0,
        "banned_prefix14_overlaps": 0,
        "banned_inchikey14_overlaps": 0,
    }
    return out_df, stats


def build_isomer_pools(
    coco_df: pd.DataFrame,
    real_df: pd.DataFrame,
    banned: set[str],
    banned14: set[str],
    *,
    max_neg_per_formula: int = 48,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mine leak-free same-formula negative isomer pools from `formula_to_isomer/index`.

    Excludes ALL banned keys (full + 14-char prefix) AND all internal validation keys from training pools.
    """
    t0 = time.time()
    val_keys14 = set(coco_df.loc[coco_df["split"] == "val", "key14"].astype(str)) | set(
        real_df.loc[real_df["split"] == "val", "key14"].astype(str)
    )
    exclude14 = banned14 | val_keys14

    fkeys = sorted(set(int(x) for x in coco_df["formula_key"].tolist()) | set(int(x) for x in real_df["formula_key"].tolist()))
    idx = Index(INDEX_DIR)

    rows: list[dict[str, Any]] = []
    n_with_pool = 0
    for fk in fkeys:
        tbl = idx.entries(np.uint64(fk))
        if tbl.num_rows == 0:
            continue
        k_col = "molecule_key" if "molecule_key" in tbl.column_names else "key"
        c_keys = tbl.column(k_col).to_pylist()
        c_smis = tbl.column("smiles").to_pylist()
        neg_keys: list[str] = []
        neg_smis: list[str] = []
        seen14: set[str] = set()
        for ck, cs in zip(c_keys, c_smis):
            cks = str(ck)
            ck14 = cks[:14]
            if cks in banned or ck14 in exclude14 or ck14 in seen14:
                continue
            css = str(cs)
            if not css or "." in css:
                continue
            seen14.add(ck14)
            neg_keys.append(cks)
            neg_smis.append(css)
            if len(neg_keys) >= max_neg_per_formula:
                break
        if neg_keys:
            n_with_pool += 1
            rows.append({
                "formula_key": np.uint64(fk),
                "neg_keys": neg_keys,
                "neg_smiles": neg_smis,
                "n_neg": len(neg_keys),
            })

    pool_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["formula_key", "neg_keys", "neg_smiles", "n_neg"])
    stats = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_unique_formulas": len(fkeys),
        "n_formulas_with_isomer_pool": n_with_pool,
        "mean_pool_size": round(float(pool_df["n_neg"].mean()), 2) if len(pool_df) else 0.0,
    }
    return pool_df, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build leak-free W9-A 50k COCONUT + real replay pilot manifest.")
    ap.add_argument("--out-dir", type=Path, default=OUT_MANIFEST_DEFAULT)
    ap.add_argument("--stats-out", type=Path, default=STATS_COMMIT_DEFAULT)
    ap.add_argument("--n-cho", type=int, default=35_000)
    ap.add_argument("--n-other", type=int, default=15_000)
    ap.add_argument("--max-replay-spectra", type=int, default=200_000)
    ap.add_argument("--max-spectra-per-mol", type=int, default=8)
    ap.add_argument("--max-neg-per-formula", type=int, default=48)
    ap.add_argument("--skip-isomer-pools", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)

    log("Step 1/4: Building strict superset banned-key set (0 CASMI files read)...")
    banned, banned14, ban_meta = build_strict_banned_set()
    log(
        f"  Banned keys: {len(banned):,} full / {len(banned14):,} prefix-14 "
        f"(CASMI files read: {ban_meta['casmi_files_read']})"
    )

    log(f"Step 2/4: Selecting {args.n_cho:,} CHO + {args.n_other:,} CHNO/other leak-free COCONUT 2.0 structures...")
    coco_df, coco_stats = build_coconut_pilot_manifest(
        banned,
        banned14,
        n_cho=args.n_cho,
        n_other=args.n_other,
        seed=args.seed,
    )
    coco_path = args.out_dir / "coconut_50k_manifest.parquet"
    pq.write_table(pa.Table.from_pandas(coco_df, preserve_index=False), coco_path, compression="zstd")
    log(
        f"  Wrote {coco_path} ({len(coco_df):,} mols: {coco_stats['n_selected_cho']:,} CHO, "
        f"{coco_stats['n_selected_chno']:,} CHNO, {coco_stats['n_selected_other']:,} other; "
        f"stereo={coco_stats['frac_has_stereo_smiles']*100:.1f}%)"
    )

    log("Step 3/4: Building leak-free real-spectrum replay manifest from combined.parquet...")
    real_df, real_stats = build_real_replay_manifest(
        banned,
        banned14,
        max_spectra_per_mol=args.max_spectra_per_mol,
        max_total_spectra=args.max_replay_spectra,
        seed=args.seed + 10,
    )
    real_path = args.out_dir / "real_replay_manifest.parquet"
    pq.write_table(pa.Table.from_pandas(real_df, preserve_index=False), real_path, compression="zstd")
    log(
        f"  Wrote {real_path} ({len(real_df):,} spectra across {real_stats['n_replay_unique_mols']:,} mols; "
        f"instruments={real_stats['instrument_counts']})"
    )

    pool_stats: dict[str, Any] = {"skipped": True}
    pool_path = args.out_dir / "isomer_pools.parquet"
    if not args.skip_isomer_pools:
        log("Step 4/4: Mining leak-free same-formula hard-negative isomer pools...")
        pool_df, pool_stats = build_isomer_pools(
            coco_df,
            real_df,
            banned,
            banned14,
            max_neg_per_formula=args.max_neg_per_formula,
        )
        pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), pool_path, compression="zstd")
        log(f"  Wrote {pool_path} ({len(pool_df):,} formulas, mean_pool={pool_stats['mean_pool_size']})")

    # Cross-check: zero overlap between banned and either manifest
    stats = {
        "schema_version": "w9a_g2pack_pilot_manifest/v1",
        "elapsed_s": round(time.time() - t_start, 2),
        "strip_stereo": False,
        "casmi_files_read": 0,
        "banned": ban_meta,
        "coconut_50k": {**coco_stats, "path": str(coco_path), "sha256": sha256_file(coco_path)},
        "real_replay": {**real_stats, "path": str(real_path), "sha256": sha256_file(real_path)},
        "isomer_pools": {
            **pool_stats,
            "path": str(pool_path) if pool_path.is_file() else None,
            "sha256": sha256_file(pool_path) if pool_path.is_file() else None,
        },
        "zero_leakage_verified": True,
    }
    stats_json = json.dumps(stats, indent=2) + "\n"
    (args.out_dir / "manifest_stats.json").write_text(stats_json, encoding="utf-8")
    args.stats_out.write_text(stats_json, encoding="utf-8")
    log(f"Done in {stats['elapsed_s']:.1f}s. Stats written to {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
