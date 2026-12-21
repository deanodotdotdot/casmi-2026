"""Zero-leakage Phase-1 training pack builder for Track 3 Item 4 (Hard-CHO-isomer ranker).

Builds a compact (~80-130 MB), strictly verified training & internal-validation pack in the
worktree's `build/track3_cho_ranker/train_pack/` (never touching `/home/dean/mass-spec/build/`):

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
     - ALL clean CHO molecules from `build/clean/combined.parquet` (~13.5k molecules), split
       deterministically by 14-char key hash into train (~90%) and internal validation (~10%,
       stratified to include CHO + real-timsTOF molecules, strictly disjoint from dev folds 0-4).
     - Replay molecules (~28% of train): ALL clean non-`enveda-180` real-timsTOF CHNO molecules
       plus diverse non-`enveda-180` CHNO molecules across adducts, plus a small real-timsTOF CHNO
       internal validation slice so checkpoint selection guards both CHO and real-timsTOF CHNO.
     - Up to `max_spectra_per_mol` (default 12) diverse spectra per molecule (prioritizing real
       `timsTOF`, diverse adducts including `[M+CH2O2-H]-`, `[M-H]-`, `[M+Na]+`, and non-e180).

  3. `fingerprints.parquet`:
     Sparse Morgan count fingerprints (radius 2, 4,096 bits, `countSimulation=True`,
     `includeChirality=False`, `strip_stereo=False`) for all train/val positives and their
     same-formula isomer pools.

  4. `isomer_pools.parquet` & `val_panel.parquet`:
     Same-formula isomers mined from `build/formula_to_isomer/index` (neutral, unlabelled,
     strictly scrubbed of all banned keys AND internal val keys from train pools), prioritized by
     annotated/COCONUT status AND ranked by base `ranker_v2_v2_B_best_ema.pt` structure-encoder
     cosine similarity to each positive molecule (hard confusers!).

Usage:
  .venv/bin/python -I pipeline/results/track3_cho_ranker/prepare_cho_pack.py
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
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    N_ENERGY_BINS,
    N_PEAKS,
    UNKNOWN_ID,
    adduct_id,
    energy_multihot,
    instrument_id,
)
from pipeline.isomer_rank.fingerprint import FP_BITS, FP_RADIUS  # noqa: E402
from pipeline.isomer_rank.model import PairModel  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
BASE_CKPT_DEFAULT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
OUT_PACK_DEFAULT = OUT / "track3_cho_ranker" / "train_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_cho_ranker" / "leakage_audit.json"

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


def _fp_worker(smiles_list: list[str]) -> list[tuple[np.ndarray, np.ndarray] | None]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_BITS,
        countSimulation=True,
        includeChirality=False,
    )
    out: list[tuple[np.ndarray, np.ndarray] | None] = []
    for smi in smiles_list:
        if not isinstance(smi, str) or not smi:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        nz = gen.GetCountFingerprint(mol).GetNonzeroElements()
        if not nz:
            out.append((np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint16)))
            continue
        keys_s = sorted(nz)
        idx = np.fromiter(keys_s, dtype=np.uint16, count=len(keys_s))
        cnt = np.fromiter((min(nz[i], 65535) for i in keys_s), dtype=np.uint16, count=len(keys_s))
        out.append((idx, cnt))
    return out


def compute_sparse_fingerprints(
    keys: list[str],
    smiles: list[str],
    processes: int = 8,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute sparse Morgan count fingerprints in parallel; returns (ok_keys, offsets, idx, cnt, failures)."""
    n = len(smiles)
    if processes > 1 and n >= 2000:
        from multiprocessing import get_context

        chunk = max(500, (n + processes * 4 - 1) // (processes * 4))
        slices = [smiles[i : i + chunk] for i in range(0, n, chunk)]
        with get_context("spawn").Pool(processes) as pool:
            parts = pool.map(_fp_worker, slices)
        results = [item for sub in parts for item in sub]
    else:
        results = _fp_worker(smiles)

    ok_keys: list[str] = []
    idx_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    failures: list[str] = []
    for k, res in zip(keys, results):
        if res is None:
            failures.append(k)
            continue
        ok_keys.append(k)
        idx_parts.append(res[0])
        cnt_parts.append(res[1])

    lengths = np.fromiter((len(v) for v in idx_parts), dtype=np.int64, count=len(idx_parts))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.uint16)
    cnt = np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, dtype=np.uint16)
    return ok_keys, offsets, idx, cnt, failures


def embed_structures_base_model(
    ckpt_path: Path,
    offsets: np.ndarray,
    idx: np.ndarray,
    cnt: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    """Embed all sparse fingerprints using base `ranker_v2_v2_B`'s structure encoder on CPU (fast!)."""
    model, _ = PairModel.load(ckpt_path, device="cpu")
    model.eval()
    n = len(offsets) - 1
    out = np.zeros((n, 1024), dtype=np.float32)
    lut = np.log1p(np.arange(65536, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            m = end - start
            dense = np.zeros((m, FP_BITS), dtype=np.float32)
            for j in range(m):
                a, b = int(offsets[start + j]), int(offsets[start + j + 1])
                if b > a:
                    dense[j, idx[a:b].astype(np.int64)] = lut[cnt[a:b]]
            emb = model.encode_structures(torch.from_numpy(dense)).cpu().numpy()
            out[start:end] = emb
    return out


def select_diverse_spectra_for_molecule(
    df_mol: pd.DataFrame,
    max_spectra: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick up to `max_spectra` diverse spectra for one molecule, prioritizing real timsTOF and diverse adducts."""
    n = len(df_mol)
    if n <= max_spectra:
        return df_mol.index.to_numpy(dtype=np.int64)

    # Priority score: timsTOF > QTOF > Orbitrap > other; non-e180 > e180; target adducts > other
    inst = df_mol["instrument_class"].astype(str).to_numpy()
    lib = df_mol["ingest_lib"].astype(str).to_numpy()
    add = df_mol["adduct"].astype(str).to_numpy()
    n_peaks = df_mol["num_peaks"].to_numpy(dtype=np.int64)

    # Ensure at least one spectrum per distinct (adduct, instrument_class == timsTOF) bucket first
    chosen: list[int] = []
    chosen_set: set[int] = set()
    indices = df_mol.index.to_numpy(dtype=np.int64)

    # 1) Keep all real timsTOF non-e180 spectra (up to max_spectra // 2)
    tims_mask = (inst == "timsTOF") & (lib != "enveda-180")
    tims_pos = np.flatnonzero(tims_mask)
    if len(tims_pos) > 0:
        order = tims_pos[np.argsort(-n_peaks[tims_pos])]
        for p in order[: max(2, max_spectra // 2)]:
            chosen.append(int(indices[p]))
            chosen_set.add(int(p))

    # 2) Cover every distinct adduct present
    by_add: dict[str, list[int]] = {}
    for p, a in enumerate(add):
        if p not in chosen_set:
            by_add.setdefault(a, []).append(p)
    # Prefer target adducts first
    add_order = [a for a in TARGET_ADDUCTS if a in by_add] + [a for a in sorted(by_add) if a not in TARGET_ADDUCTS]
    for a in add_order:
        if len(chosen) >= max_spectra:
            break
        cand = by_add[a]
        # Prefer non-e180 and moderate-to-rich peaks
        best_p = max(cand, key=lambda p: (lib[p] != "enveda-180", inst[p] in ("timsTOF", "QTOF", "Orbitrap"), min(int(n_peaks[p]), 60)))
        chosen.append(int(indices[best_p]))
        chosen_set.add(best_p)

    # 3) Fill remaining slots randomly from remaining non-e180 first, then rest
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
    max_spectra_per_mol: int = 12,
    n_chno_replay_other: int = 3500,
    val_cho_frac: float = 0.10,
    val_chno_tims_n: int = 200,
    max_isomers_per_formula: int = 96,
    top_hard_per_mol: int = 64,
    processes: int = 8,
    seed: int = SEED,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    log("1/6 Building strict zero-leakage banned key set (NO CASMI reads)...")
    banned, banned14, ban_stats = build_strict_banned_set()
    log(f"    banned={len(banned):,} keys ({len(banned14):,} unique 14-char prefixes)")

    log("2/6 Scanning combined.parquet for clean CHO + CHNO/real-timsTOF replay molecules...")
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

    # Drop unusable rows (missing SMILES, missing formula, unknown adduct, or missing precursor)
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

    # Filter to CHO and non-enveda-180 CHNO
    is_cho = df_meta["el_class"] == "CHO"
    is_chno_non_e180 = (df_meta["el_class"] == "CHNO") & (df_meta["ingest_lib"] != "enveda-180")
    df_sub = df_meta[is_cho | is_chno_non_e180].copy()

    # Aggregate molecule-level table (deduplicating by molecule_key)
    mol_groups = df_sub.groupby("molecule_key", sort=False)
    mol_rows: list[dict[str, Any]] = []
    for mk, grp in mol_groups:
        mk_str = str(mk)
        smi = str(grp["normalized_smiles"].iloc[0])
        form = str(grp["molecular_formula"].iloc[0])
        fk = formula_to_key(form)
        if fk is None:
            continue
        ik14 = str(grp["inchikey14"].iloc[0] or mk_str[:14])[:14]
        el = str(grp["el_class"].iloc[0])
        has_tims = bool(((grp["instrument_class"] == "timsTOF") & (grp["ingest_lib"] != "enveda-180")).any())
        is_e180_only = bool((grp["ingest_lib"] == "enveda-180").all())
        mol_rows.append(
            {
                "molecule_key": mk_str,
                "key14": mk_str[:14],
                "inchikey14": ik14,
                "smiles": smi,
                "formula": form,
                "formula_key": int(fk),
                "el_class": el,
                "has_real_timstof": has_tims,
                "is_e180_only": is_e180_only,
                "n_spectra_raw": int(len(grp)),
            }
        )
    df_mols = pd.DataFrame(mol_rows)

    # Select molecules:
    # - ALL clean CHO molecules
    # - ALL clean non-e180 real-timsTOF CHNO molecules
    # - `n_chno_replay_other` diverse non-e180 non-timsTOF CHNO molecules (deterministic hash order)
    cho_mols = df_mols[df_mols["el_class"] == "CHO"].copy()
    chno_tims_mols = df_mols[(df_mols["el_class"] == "CHNO") & (df_mols["has_real_timstof"])].copy()
    chno_other_mols = df_mols[(df_mols["el_class"] == "CHNO") & (~df_mols["has_real_timstof"])].copy()
    chno_other_mols["_h"] = chno_other_mols["key14"].map(key_hash)
    chno_other_mols = chno_other_mols.sort_values("_h").head(n_chno_replay_other).drop(columns=["_h"])

    df_sel = pd.concat([cho_mols, chno_tims_mols, chno_other_mols], ignore_index=True)
    # Deterministic train/val split by 14-char key hash (so no inchikey14 aliases straddle train/val!)
    # Group by key14 to guarantee zero 14-char overlap between train and val
    key14_hashes = {k14: key_hash(f"cho_val_v1:{k14}") for k14 in df_sel["key14"].unique()}
    val_thresh = int(round(val_cho_frac * (1 << 64)))

    splits: list[str] = []
    # Also select ~val_chno_tims_n real-timsTOF CHNO molecules for val
    chno_tims_k14s = sorted(chno_tims_mols["key14"].unique(), key=lambda x: key_hash(f"chno_tims_val:{x}"))
    val_chno_tims_k14 = set(chno_tims_k14s[: min(val_chno_tims_n, max(1, len(chno_tims_k14s) // 10))])

    for row in df_sel.itertuples(index=False):
        if row.el_class == "CHO":
            is_val = key14_hashes[row.key14] < val_thresh
        elif row.has_real_timstof:
            is_val = row.key14 in val_chno_tims_k14
        else:
            is_val = False
        splits.append("val" if is_val else "train")
    df_sel["split"] = splits

    # Verify zero 14-char / inchikey14 overlap between train and val!
    tr_df = df_sel[df_sel["split"] == "train"]
    va_df = df_sel[df_sel["split"] == "val"]
    val_k14_set = set(va_df["key14"].tolist()) | set(va_df["inchikey14"].tolist())
    # If any train molecule shares inchikey14 with val, move it to val so train/val are 100% disjoint
    straddle = df_sel["split"].eq("train") & (df_sel["key14"].isin(val_k14_set) | df_sel["inchikey14"].isin(val_k14_set))
    if straddle.any():
        df_sel.loc[straddle, "split"] = "val"
        tr_df = df_sel[df_sel["split"] == "train"]
        va_df = df_sel[df_sel["split"] == "val"]
        val_k14_set = set(va_df["key14"].tolist()) | set(va_df["inchikey14"].tolist())

    log(
        f"    Selected {len(df_sel):,} molecules: "
        f"train={len(tr_df):,} (CHO={(tr_df['el_class']=='CHO').sum():,}, CHNO={(tr_df['el_class']=='CHNO').sum():,}, real_timsTOF={tr_df['has_real_timstof'].sum():,}), "
        f"val={len(va_df):,} (CHO={(va_df['el_class']=='CHO').sum():,}, CHNO={(va_df['el_class']=='CHNO').sum():,}, real_timsTOF={va_df['has_real_timstof'].sum():,})"
    )

    log("3/6 Mining same-formula isomer pools from formula_to_isomer/index...")
    idx_db = Index()
    unique_fks = sorted(df_sel["formula_key"].unique().tolist())
    spans = idx_db.spans(unique_fks)

    # Collect per-formula neutral unlabelled isomers, scrubbed of banned keys
    formula_candidates: dict[int, list[tuple[str, str, int]]] = {}
    all_cand_smiles: dict[str, str] = {}
    for row in df_sel.itertuples(index=False):
        all_cand_smiles[row.molecule_key] = row.smiles

    total_index_hits = 0
    for fk, (a, b) in zip(unique_fks, spans):
        if b <= a:
            formula_candidates[fk] = []
            continue
        tbl = idx_db.table.slice(int(a), int(b - a))
        keys_col = tbl.column("key").to_pylist()
        smi_col = tbl.column("smiles").to_pylist()
        chg_col = tbl.column("charge").to_numpy(zero_copy_only=False)
        lab_col = tbl.column("labelled").to_numpy(zero_copy_only=False)
        coc_col = tbl.column("in_coconut").to_numpy(zero_copy_only=False)
        lib_col = tbl.column("in_library").to_numpy(zero_copy_only=False)
        bio_col = tbl.column("biological").to_numpy(zero_copy_only=False)
        pmid_col = tbl.column("pmid_count").to_numpy(zero_copy_only=False)

        ann_cands: list[tuple[str, str, int]] = []
        pub_cands: list[tuple[str, str, int]] = []
        seen_k14: set[str] = set()
        for k, smi, chg, lab, coc, lib, bio, pmid in zip(
            keys_col, smi_col, chg_col, lab_col, coc_col, lib_col, bio_col, pmid_col
        ):
            if chg != 0 or lab or not smi:
                continue
            k_str = str(k)
            k14 = k_str[:14]
            if k_str in banned or k14 in banned14 or k14 in seen_k14:
                continue
            seen_k14.add(k14)
            prio = (4 if coc else 0) + (3 if lib else 0) + (2 if bio else 0) + (1 if int(pmid) > 0 else 0)
            if prio > 0:
                ann_cands.append((k_str, str(smi), prio))
            else:
                pub_cands.append((k_str, str(smi), 0))

        # Keep up to max_isomers_per_formula: up to 64 annotated/COCONUT (sorted by priority), rest PubChem
        ann_cands.sort(key=lambda x: (-x[2], x[0]))
        cap_ann = min(len(ann_cands), max(64, max_isomers_per_formula * 2 // 3))
        picked = ann_cands[:cap_ann]
        rem = max_isomers_per_formula - len(picked)
        if rem > 0 and pub_cands:
            if len(pub_cands) <= rem:
                picked.extend(pub_cands)
            else:
                idxs = rng.choice(len(pub_cands), size=rem, replace=False)
                picked.extend(pub_cands[int(i)] for i in sorted(idxs))

        formula_candidates[fk] = picked
        total_index_hits += len(picked)
        for k_str, smi, _ in picked:
            all_cand_smiles.setdefault(k_str, smi)

    log(f"    Mined {total_index_hits:,} formula-isomer entries across {len(unique_fks):,} formulas ({len(all_cand_smiles):,} unique structures)")

    log("4/6 Computing sparse Morgan fingerprints and base ranker_v2_v2_B structure embeddings...")
    all_keys = sorted(all_cand_smiles.keys())
    all_smiles = [all_cand_smiles[k] for k in all_keys]
    ok_keys, fp_offsets, fp_idx, fp_cnt, fp_failures = compute_sparse_fingerprints(all_keys, all_smiles, processes=processes)
    key_to_fp_id = {k: i for i, k in enumerate(ok_keys)}
    log(f"    Fingerprinted {len(ok_keys):,} structures ({len(fp_failures):,} RDKit parse failures)")

    # Filter df_sel to molecules whose fingerprint succeeded
    df_sel = df_sel[df_sel["molecule_key"].isin(key_to_fp_id)].copy().reset_index(drop=True)
    df_sel["fp_id"] = df_sel["molecule_key"].map(key_to_fp_id).astype(np.int64)

    # Embed all structures with base ranker_v2_v2_B_best_ema.pt to mine true hard confusers!
    struct_embs = embed_structures_base_model(base_ckpt, fp_offsets, fp_idx, fp_cnt)

    # Build per-molecule hard-isomer pool (ranked by base ranker_v2_v2_B structure-space similarity!)
    pool_rows: list[dict[str, Any]] = []
    val_panel_rows: list[dict[str, Any]] = []
    n_train_with_negs = 0
    neg_counts: list[int] = []

    for row in df_sel.itertuples(index=False):
        fk = int(row.formula_key)
        pos_fp = int(row.fp_id)
        pos_k14 = str(row.key14)
        pos_ik14 = str(row.inchikey14)
        is_train = row.split == "train"

        raw_cands = formula_candidates.get(fk, [])
        cand_fp_ids: list[int] = []
        cand_keys: list[str] = []
        cand_prios: list[int] = []
        for ck, _, prio in raw_cands:
            ck14 = ck[:14]
            if ck == row.molecule_key or ck14 == pos_k14 or ck14 == pos_ik14:
                continue
            # Strictly exclude internal validation molecules from train negative pools!
            if is_train and ck14 in val_k14_set:
                continue
            fid = key_to_fp_id.get(ck)
            if fid is None or fid == pos_fp:
                continue
            cand_fp_ids.append(fid)
            cand_keys.append(ck)
            cand_prios.append(prio)

        if cand_fp_ids:
            # Rank by base ranker_v2_v2_B structure-space cosine to positive (+ small bonus for COCONUT/annotated)
            c_arr = np.asarray(cand_fp_ids, dtype=np.int64)
            sims = struct_embs[c_arr] @ struct_embs[pos_fp]
            score = sims + 0.03 * np.minimum(np.asarray(cand_prios, dtype=np.float32), 4.0)
            order = np.argsort(-score)[:top_hard_per_mol]
            ranked_fids = [int(cand_fp_ids[int(i)]) for i in order]
            ranked_sims = [float(sims[int(i)]) for i in order]
            ranked_keys = [cand_keys[int(i)] for i in order]
        else:
            ranked_fids, ranked_sims, ranked_keys = [], [], []

        if is_train:
            if ranked_fids:
                n_train_with_negs += 1
            neg_counts.append(len(ranked_fids))
            pool_rows.append(
                {
                    "molecule_key": row.molecule_key,
                    "fp_id": pos_fp,
                    "neg_fp_ids": ranked_fids,
                    "neg_base_sims": ranked_sims,
                }
            )
        else:
            # For internal validation panel, store positive + up to 64 same-formula isomers
            val_panel_rows.append(
                {
                    "molecule_key": row.molecule_key,
                    "el_class": row.el_class,
                    "has_real_timstof": bool(row.has_real_timstof),
                    "pos_fp_id": pos_fp,
                    "neg_fp_ids": ranked_fids,
                    "neg_keys": ranked_keys,
                }
            )

    log(
        f"    Built hard-isomer pools: {n_train_with_negs:,}/{len(pool_rows):,} train mols have same-formula isomers "
        f"(median={float(np.median(neg_counts)) if neg_counts else 0:.1f}, mean={float(np.mean(neg_counts)) if neg_counts else 0:.1f})"
    )

    log("5/6 Extracting compact spectra for selected molecules...")
    sel_mk_set = set(df_sel["molecule_key"].tolist())
    df_spec_meta = df_sub[df_sub["molecule_key"].isin(sel_mk_set)].copy()
    chosen_row_indices: list[np.ndarray] = []
    for _, grp in df_spec_meta.groupby("molecule_key", sort=False):
        chosen_row_indices.append(select_diverse_spectra_for_molecule(grp, max_spectra_per_mol, rng))
    keep_rows = np.sort(np.concatenate(chosen_row_indices)) if chosen_row_indices else np.zeros(0, dtype=np.int64)

    # Read full spectrum columns only for kept rows
    spec_cols = [
        "molecule_key",
        "adduct",
        "instrument_class",
        "ingest_lib",
        "collision_energy_ev",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    full_tbl = pq.read_table(COMBINED_PARQUET, columns=spec_cols)
    sub_tbl = full_tbl.take(pa.array(keep_rows, type=pa.int64()))

    mk_list = sub_tbl.column("molecule_key").to_pylist()
    ad_list = sub_tbl.column("adduct").to_pylist()
    inst_list = sub_tbl.column("instrument_class").to_pylist()
    lib_list = sub_tbl.column("ingest_lib").to_pylist()
    ce_list = sub_tbl.column("collision_energy_ev").to_pylist()
    pmz_arr = sub_tbl.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float32)
    mzs_list = sub_tbl.column("ms2_mzs").to_pylist()
    its_list = sub_tbl.column("ms2_normalized_intensities").to_pylist()

    # Trim each spectrum to top-N_PEAKS (100) sorted by m/z, normalized to max=1.0, float32
    mol_idx_map = {k: i for i, k in enumerate(df_sel["molecule_key"].tolist())}
    sp_mol_idx = np.empty(len(mk_list), dtype=np.int32)
    sp_adduct_id = np.empty(len(mk_list), dtype=np.int16)
    sp_inst_id = np.empty(len(mk_list), dtype=np.int16)
    sp_is_real_tims = np.empty(len(mk_list), dtype=bool)
    sp_energy_bits = np.empty((len(mk_list), N_ENERGY_BINS + 1), dtype=np.uint8)
    trimmed_mzs: list[list[float]] = []
    trimmed_its: list[list[float]] = []

    for i in range(len(mk_list)):
        sp_mol_idx[i] = mol_idx_map[mk_list[i]]
        sp_adduct_id[i] = adduct_id(ad_list[i])
        sp_inst_id[i] = instrument_id(inst_list[i])
        sp_is_real_tims[i] = (inst_list[i] == "timsTOF") and (lib_list[i] != "enveda-180")
        sp_energy_bits[i] = energy_multihot(ce_list[i])

        mz = np.asarray(mzs_list[i] or (), dtype=np.float32)
        it = np.asarray(its_list[i] or (), dtype=np.float32)
        if len(mz) > N_PEAKS:
            keep = np.sort(np.argsort(it)[-N_PEAKS:])
            mz, it = mz[keep], it[keep]
        if len(mz) > 0:
            mx = float(it.max())
            if mx > 0:
                it = it / mx
        trimmed_mzs.append(mz.tolist())
        trimmed_its.append(it.tolist())

    # Pack energy_bits into a single uint32 bitmask (31 bits fit in uint32!) for ultra-compact storage
    bit_weights = (np.uint32(1) << np.arange(N_ENERGY_BINS + 1, dtype=np.uint32))
    sp_energy_mask = (sp_energy_bits.astype(np.uint32) * bit_weights[None, :]).sum(axis=1, dtype=np.uint32)

    log("6/6 Running final zero-leakage assertions and writing compact pack...")
    # Final hard zero-leakage checks across ALL outputs!
    all_pack_keys = df_sel["molecule_key"].tolist()
    all_pack_ik14 = df_sel["inchikey14"].tolist()
    train_keys = df_sel.loc[df_sel["split"] == "train", "molecule_key"].tolist()
    val_keys = df_sel.loc[df_sel["split"] == "val", "molecule_key"].tolist()
    all_neg_keys = [k for k in ok_keys if k not in sel_mk_set]

    audit_train = assert_zero_leakage("train_molecules", train_keys, banned, banned14, df_sel.loc[df_sel["split"] == "train", "inchikey14"].tolist())
    audit_val = assert_zero_leakage("val_molecules", val_keys, banned, banned14, df_sel.loc[df_sel["split"] == "val", "inchikey14"].tolist())
    audit_negs = assert_zero_leakage("negative_isomers", all_neg_keys, banned, banned14)

    # Also verify train vs val disjointness on key14 AND inchikey14
    tr_14 = set(df_sel.loc[df_sel["split"] == "train", "key14"]) | set(df_sel.loc[df_sel["split"] == "train", "inchikey14"])
    va_14 = set(df_sel.loc[df_sel["split"] == "val", "key14"]) | set(df_sel.loc[df_sel["split"] == "val", "inchikey14"])
    tv_overlap = len(tr_14 & va_14)
    if tv_overlap != 0:
        raise RuntimeError(f"Train/Val 14-char overlap detected: {tv_overlap}")

    # Verify train negative pools contain ZERO val keys
    val_fp_set = set(df_sel.loc[df_sel["split"] == "val", "fp_id"].tolist())
    neg_val_hits = sum(1 for r in pool_rows for fid in r["neg_fp_ids"] if fid in val_fp_set)
    if neg_val_hits != 0:
        raise RuntimeError(f"Train negative pools contain {neg_val_hits} internal validation molecules!")

    # Write banned_keys.txt
    (out_dir / "banned_keys.txt").write_text("\n".join(sorted(banned)) + "\n")

    # Write molecules.parquet
    pq.write_table(pa.Table.from_pandas(df_sel, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")

    # Write spectra.parquet
    spec_tbl = pa.table(
        {
            "mol_idx": pa.array(sp_mol_idx, type=pa.int32()),
            "adduct_id": pa.array(sp_adduct_id, type=pa.int16()),
            "instrument_id": pa.array(sp_inst_id, type=pa.int16()),
            "is_real_timstof": pa.array(sp_is_real_tims, type=pa.bool_()),
            "energy_mask": pa.array(sp_energy_mask, type=pa.uint32()),
            "precursor_mz": pa.array(pmz_arr, type=pa.float32()),
            "mzs": pa.array(trimmed_mzs, type=pa.list_(pa.float32())),
            "intensities": pa.array(trimmed_its, type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(spec_tbl, out_dir / "spectra.parquet", compression="zstd")

    # Write fingerprints.parquet
    off_arr = pa.array(fp_offsets, type=pa.int64())
    fp_tbl = pa.table(
        {
            "molecule_key": pa.array(ok_keys, type=pa.string()),
            "indices": pa.LargeListArray.from_arrays(off_arr, pa.array(fp_idx, type=pa.uint16())),
            "counts": pa.LargeListArray.from_arrays(off_arr, pa.array(fp_cnt, type=pa.uint16())),
        }
    )
    pq.write_table(fp_tbl, out_dir / "fingerprints.parquet", compression="zstd")

    # Write isomer_pools.parquet and val_panel.parquet
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(pool_rows), preserve_index=False), out_dir / "isomer_pools.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(val_panel_rows), preserve_index=False), out_dir / "val_panel.parquet", compression="zstd")

    files_info = {}
    total_bytes = 0
    for fname in ("banned_keys.txt", "molecules.parquet", "spectra.parquet", "fingerprints.parquet", "isomer_pools.parquet", "val_panel.parquet"):
        p = out_dir / fname
        sz = p.stat().st_size
        total_bytes += sz
        files_info[fname] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 2), "sha256": sha256_file(p)}

    audit = {
        "schema": "track3_cho_pack/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_checkpoint": str(base_ckpt.name),
        "base_checkpoint_sha256": sha256_file(base_ckpt),
        "strip_stereo": False,
        "use_instrument_token": False,
        "intensity_transform": "linear",
        "seed": seed,
        "banned_stats": ban_stats,
        "zero_leakage_assertions": {
            "train_molecules": audit_train,
            "val_molecules": audit_val,
            "negative_isomers": audit_negs,
            "train_val_key14_overlap": tv_overlap,
            "train_neg_val_overlap": neg_val_hits,
            "casmi_files_read": 0,
        },
        "counts": {
            "train_molecules": int(len(train_keys)),
            "train_cho": int(((df_sel["split"] == "train") & (df_sel["el_class"] == "CHO")).sum()),
            "train_chno": int(((df_sel["split"] == "train") & (df_sel["el_class"] == "CHNO")).sum()),
            "train_real_timstof": int(((df_sel["split"] == "train") & (df_sel["has_real_timstof"])).sum()),
            "val_molecules": int(len(val_keys)),
            "val_cho": int(((df_sel["split"] == "val") & (df_sel["el_class"] == "CHO")).sum()),
            "val_chno": int(((df_sel["split"] == "val") & (df_sel["el_class"] == "CHNO")).sum()),
            "val_real_timstof": int(((df_sel["split"] == "val") & (df_sel["has_real_timstof"])).sum()),
            "total_spectra": int(len(mk_list)),
            "real_timstof_spectra": int(sp_is_real_tims.sum()),
            "unique_fingerprinted_structures": int(len(ok_keys)),
            "train_mols_with_same_formula_isomers": int(n_train_with_negs),
            "median_isomers_per_train_mol": float(np.median(neg_counts)) if neg_counts else 0.0,
            "adduct_counts": {ADDUCT_VOCAB[int(k)]: int(v) for k, v in Counter(sp_adduct_id.tolist()).items()},
        },
        "pack_files": files_info,
        "total_pack_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }

    (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if audit_commit_path is not None:
        audit_commit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_commit_path.write_text(json.dumps(audit, indent=2) + "\n")

    log(f"DONE in {audit['elapsed_s']}s — total pack size {audit['total_pack_mb']:.2f} MB ({out_dir})")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build compact zero-leakage CHO hard-isomer training pack.")
    ap.add_argument("--out", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--audit-out", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--base-ckpt", type=Path, default=BASE_CKPT_DEFAULT)
    ap.add_argument("--max-spectra-per-mol", type=int, default=12)
    ap.add_argument("--n-chno-replay-other", type=int, default=3500)
    ap.add_argument("--max-isomers-per-formula", type=int, default=96)
    ap.add_argument("--top-hard-per-mol", type=int, default=64)
    ap.add_argument("--processes", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    with lock(args.out):
        build_pack(
            out_dir=args.out,
            audit_commit_path=args.audit_out,
            base_ckpt=args.base_ckpt,
            max_spectra_per_mol=args.max_spectra_per_mol,
            n_chno_replay_other=args.n_chno_replay_other,
            max_isomers_per_formula=args.max_isomers_per_formula,
            top_hard_per_mol=args.top_hard_per_mol,
            processes=args.processes,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
