"""Mine property-matched hard & diverse same-formula constitutional isomers for Stage 3 contrastive training.

Reads:
  - Stage 2 training table (`spectra.parquet`, `holdout_molecules.parquet`, `exclusions.json`)
  - Locked Stage 0-2 Gate (`molecules.parquet`)
  - Shared read-only isomer index (`build/formula_to_isomer/index`)
  - Shared mandatory exclusions (`final_slice_t1.txt`, `exclude_keys.txt`, CASMI 2022/2017 answer keys,
    dev never-seen answers, placeholder answers — never reads CASMI spectra!)

Writes to worktree `build/glacier_stage3/rivals/` under `paths.lock()`:
  - `rival_pool.parquet`   (deduplicated rival structures with `rival_id`, `glacier_smiles`, `key`, `inchikey14`, `annotated`)
  - `train_rivals.parquet` (up to 16 same-formula rivals/mol: 8 hard + 8 diverse, prioritizing same annotation class)
  - `val_rivals.parquet`   (up to 30 hard highest-Tanimoto same-formula rivals/mol for real-time val MRR@25)
  - `mine_record.json`     (full provenance, zero-leakage audit assertions, coverage stats incl. C,H,O & glycosides)

Usage:
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/mine_rivals.py --processes 24
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import build_table as BT  # noqa: E402
import common as C  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402


def _default_sim_path(*parts: str) -> Path:
    shared = INPUTS.joinpath("simulator_timstof", *parts)
    if shared.exists():
        return shared
    sibling = ROOT.parent.joinpath("mass-spec-exp-simulator-timstof", "build", "simulator_timstof", *parts)
    if sibling.exists():
        return sibling
    return shared


DEFAULT_TABLE = _default_sim_path("table")
DEFAULT_GATE = _default_sim_path("gate")
STAGE3_BUILD = OUT / "glacier_stage3"
DEFAULT_OUT = STAGE3_BUILD / "rivals"

TRAIN_HARD_K = 8
TRAIN_DIVERSE_K = 8
VAL_HARD_K = 30
MINE_SEED = 20261124

# Globals inherited via fork in worker pool (read-only)
_G_EXCLUDED: frozenset[str] = frozenset()
_G_INDEX_DIR: Path | None = None
_G_TRAIN_HARD_K: int = TRAIN_HARD_K
_G_TRAIN_DIVERSE_K: int = TRAIN_DIVERSE_K
_G_VAL_HARD_K: int = VAL_HARD_K


def collect_strict_exclusions(table_dir: Path, gate_dir: Path) -> tuple[set[str], set[str], dict]:
    """Collect the complete union of forbidden 14-char blocks (key + plain InChIKey14) and holdout formulas."""
    excluded, base_meta = BT.load_all_exclusions()

    # Explicitly add ALL Gate molecules (Groups A, A-CHO, B, C, D_np, D_gnps)
    gate_mols = pd.read_parquet(gate_dir / "molecules.parquet", columns=["molecule_key", "inchikey14", "group"])
    gate_keys: set[str] = set()
    for col in ("molecule_key", "inchikey14"):
        for v in gate_mols[col].dropna():
            s = str(v).strip()
            if s:
                gate_keys.add(s[:14])
    excluded |= gate_keys

    # Explicitly add ALL holdout_molecules.parquet (Group A + Group A-CHO)
    hm = pd.read_parquet(table_dir / "holdout_molecules.parquet", columns=["molecule_key", "inchikey14", "glacier_formula"])
    hm_keys: set[str] = set()
    for col in ("molecule_key", "inchikey14"):
        for v in hm[col].dropna():
            s = str(v).strip()
            if s:
                hm_keys.add(s[:14])
    excluded |= hm_keys

    # Holdout formulas (Group A + Group A-CHO) from exclusions.json & holdout_molecules.parquet
    holdout_formulas: set[str] = set(hm["glacier_formula"].dropna().astype(str).tolist())
    excl_json_path = table_dir / "exclusions.json"
    if excl_json_path.exists():
        ex_doc = json.loads(excl_json_path.read_text())
        for k in ("group_a_formulas", "group_a_cho_formulas"):
            if isinstance(ex_doc.get(k), list):
                holdout_formulas.update(str(f) for f in ex_doc[k])

    meta = {
        "total_excluded_blocks": len(excluded),
        "base_exclusions": base_meta,
        "gate_molecules_keys": len(gate_keys),
        "holdout_molecules_keys": len(hm_keys),
        "holdout_formulas": len(holdout_formulas),
    }
    return excluded, holdout_formulas, meta


def _stable_seed(tag: str) -> int:
    digest = hashlib.blake2b(f"{MINE_SEED}:{tag}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)


def select_rivals_for_formula(
    formula: str,
    mols: list[tuple[str, str, str, str, bool]],
    cand_keys: list[str],
    cand_smis: list[str],
    cand_ann: np.ndarray,
    cand_chg: list[int],
    excluded: frozenset[str],
    train_hard_k: int = TRAIN_HARD_K,
    train_diverse_k: int = TRAIN_DIVERSE_K,
    val_hard_k: int = VAL_HARD_K,
) -> tuple[list[dict], list[dict]]:
    """Select property-matched hard + diverse rivals for all positives sharing `formula`.

    `mols` entries: `(molecule_key, inchikey14, glacier_smiles, split, default_ann)`.
    Returns `(train_rows, val_rows)`.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from pipeline.glacier._chem import MAX_HEAVY_ATOMS, MODEL_ATOMIC_NUMBERS, normalize_smiles

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Map key[:14] -> annotated status across ALL entries in this formula (before filtering) so positives get exact class
    key_to_ann = {str(k)[:14]: bool(an) for k, an in zip(cand_keys, cand_ann)}

    # Fast filter candidates: neutral, not in excluded_blocks, valid RDKit neutral structure <=100 heavy atoms & valid elements
    f_keys: list[str] = []
    f_smis: list[str] = []
    f_ann: list[bool] = []
    f_heavy: list[int] = []
    f_fps = []
    seen_keys: set[str] = set()

    for k, s, an, chg in zip(cand_keys, cand_smis, cand_ann, cand_chg):
        if chg != 0:
            continue
        k14 = str(k)[:14]
        if k14 in excluded or k14 in seen_keys:
            continue
        if not isinstance(s, str) or not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None or Chem.GetFormalCharge(mol) != 0:
            continue
        if any(a.GetAtomicNum() not in MODEL_ATOMIC_NUMBERS for a in mol.GetAtoms()):
            continue
        # Remove explicit Hs for heavy-atom check (only if explicit Hs exist, avoiding extra work)
        has_exp_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
        if has_exp_h:
            mol = Chem.RemoveHs(mol)
        n_heavy = mol.GetNumAtoms()
        if n_heavy == 0 or n_heavy > MAX_HEAVY_ATOMS:
            continue
        seen_keys.add(k14)
        f_keys.append(k14)
        f_smis.append(s)
        f_ann.append(bool(an))
        f_heavy.append(int(n_heavy))
        f_fps.append(gen.GetFingerprint(mol))

    if not f_fps:
        return [], []

    n_cand = len(f_fps)
    f_ann_arr = np.asarray(f_ann, dtype=bool)
    f_keys_arr = np.asarray(f_keys, dtype=object)

    # Lazy per-candidate canonicalization & canonical RDKit InChIKey14 (only called for selected/high-Tanimoto candidates!)
    norm_cache: list[str | None] = [None] * n_cand
    norm_done: list[bool] = [False] * n_cand
    ik14_cache: list[str | None] = [None] * n_cand

    def get_norm_and_ik14(idx: int) -> tuple[str | None, str]:
        if not norm_done[idx]:
            gs = normalize_smiles(f_smis[idx])
            if gs is not None:
                m2 = Chem.MolFromSmiles(gs)
                if m2 is None or Chem.GetFormalCharge(m2) != 0:
                    gs = None
                else:
                    ik = Chem.MolToInchiKey(m2)[:14]
                    if ik in excluded:
                        gs = None
                    else:
                        ik14_cache[idx] = ik
            norm_cache[idx] = gs
            norm_done[idx] = True
        return norm_cache[idx], (ik14_cache[idx] or "")

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    for pos_mk, pos_ik14, pos_gs, split, default_ann in mols:
        pos_mol = Chem.MolFromSmiles(pos_gs) if pos_gs else None
        if pos_mol is None:
            continue
        pos_mk14 = pos_mk[:14]
        pos_ik = pos_ik14[:14]
        pos_rdkit_ik = Chem.MolToInchiKey(pos_mol)[:14]
        self_blocks = {pos_mk14, pos_ik, pos_rdkit_ik}
        pos_is_ann = key_to_ann.get(pos_mk14, key_to_ann.get(pos_ik, default_ann))

        pos_fp = gen.GetFingerprint(pos_mol)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(pos_fp, f_fps), dtype=np.float64)

        picked_gs: set[str] = {pos_gs}
        picked_idx: set[int] = set()

        def try_accept(idx: int) -> tuple[str, str] | None:
            if idx in picked_idx:
                return None
            if f_keys[idx] in self_blocks:
                return None
            rgs, rik = get_norm_and_ik14(idx)
            if rgs is None or rgs in picked_gs or not rik or rik in self_blocks or rik in excluded:
                return None
            picked_idx.add(idx)
            picked_gs.add(rgs)
            return rgs, rik

        if split == "val":
            # Val: up to val_hard_k highest-Tanimoto same-formula isomers (matches Gate's hard top-K protocol)
            order = np.lexsort((f_keys_arr, -sims))
            rank_i = 0
            for idx_raw in order:
                idx = int(idx_raw)
                acc = try_accept(idx)
                if acc is None:
                    continue
                rgs, rik = acc
                rank_i += 1
                val_rows.append({
                    "molecule_key": pos_mk,
                    "rival_key": f_keys[idx],
                    "rival_inchikey14": rik,
                    "rival_glacier_smiles": rgs,
                    "rival_formula": formula,
                    "rival_heavy_atoms": f_heavy[idx],
                    "rival_annotated": f_ann[idx],
                    "same_class": bool(f_ann[idx] == pos_is_ann),
                    "rank": rank_i,
                    "tanimoto": float(sims[idx]),
                })
                if rank_i >= val_hard_k:
                    break
        else:
            # Train: property-matched anti-shortcut sampling (same annotation class prioritized!)
            same_cls = f_ann_arr == pos_is_ann
            # 1) Hard slots (up to train_hard_k): same_class highest Tanimoto first, backfill opposite class highest Tanimoto
            hard_order = np.lexsort((f_keys_arr, -sims, (~same_cls).astype(np.int8)))
            hard_picked: list[tuple[int, str, str]] = []
            for idx_raw in hard_order:
                idx = int(idx_raw)
                acc = try_accept(idx)
                if acc is None:
                    continue
                hard_picked.append((idx, acc[0], acc[1]))
                if len(hard_picked) >= train_hard_k:
                    break

            # 2) Diverse/moderate slots (up to train_diverse_k): same_class remaining shuffled first, backfill opposite class
            rng = np.random.default_rng(_stable_seed(pos_mk))
            rem_same = [i for i in range(n_cand) if same_cls[i] and i not in picked_idx]
            rem_diff = [i for i in range(n_cand) if (not same_cls[i]) and i not in picked_idx]
            if len(rem_same) > 1:
                rem_same = [rem_same[int(j)] for j in rng.permutation(len(rem_same))]
            if len(rem_diff) > 1:
                rem_diff = [rem_diff[int(j)] for j in rng.permutation(len(rem_diff))]

            div_picked: list[tuple[int, str, str]] = []
            for idx in rem_same + rem_diff:
                acc = try_accept(idx)
                if acc is None:
                    continue
                div_picked.append((idx, acc[0], acc[1]))
                if len(div_picked) >= train_diverse_k:
                    break

            rank_i = 0
            for slot_type, grp in (("hard", hard_picked), ("diverse", div_picked)):
                for idx, rgs, rik in grp:
                    rank_i += 1
                    train_rows.append({
                        "molecule_key": pos_mk,
                        "rival_key": f_keys[idx],
                        "rival_inchikey14": rik,
                        "rival_glacier_smiles": rgs,
                        "rival_formula": formula,
                        "rival_heavy_atoms": f_heavy[idx],
                        "rival_annotated": f_ann[idx],
                        "same_class": bool(f_ann[idx] == pos_is_ann),
                        "slot_type": slot_type,
                        "rank": rank_i,
                        "tanimoto": float(sims[idx]),
                    })

    return train_rows, val_rows


_WORKER_IX = None


def _mine_chunk_worker(tasks: list[tuple[str, int, list[tuple[str, str, str, str, bool]]]]) -> tuple[list[dict], list[dict]]:
    """Worker process: opens memory-mapped Index once per worker and mines a batch of formulas."""
    global _WORKER_IX
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank.score import ANNOTATION_FLAGS, annotated

    if _WORKER_IX is None:
        _WORKER_IX = Index(_G_INDEX_DIR)

    tr_all: list[dict] = []
    va_all: list[dict] = []
    for formula, fk, mols in tasks:
        tbl = _WORKER_IX.entries(fk)
        if tbl.num_rows == 0:
            continue
        keys_col = tbl.column("key").to_pylist()
        smis_col = tbl.column("smiles").to_pylist()
        chg_col = tbl.column("charge").to_pylist()
        ann_arr = annotated({col: tbl.column(col).to_numpy(zero_copy_only=False) for col in ANNOTATION_FLAGS})
        tr_r, va_r = select_rivals_for_formula(
            formula,
            mols,
            keys_col,
            smis_col,
            ann_arr,
            chg_col,
            _G_EXCLUDED,
            train_hard_k=_G_TRAIN_HARD_K,
            train_diverse_k=_G_TRAIN_DIVERSE_K,
            val_hard_k=_G_VAL_HARD_K,
        )
        tr_all.extend(tr_r)
        va_all.extend(va_r)
    return tr_all, va_all


def pack_and_save(
    train_rows: list[dict],
    val_rows: list[dict],
    mols_df: pd.DataFrame,
    excluded: set[str],
    holdout_formulas: set[str],
    excl_meta: dict,
    out_dir: Path,
    args_dict: dict,
    elapsed_s: float,
) -> dict:
    """Deduplicate rival pool, verify strict zero-leakage assertions, write compact parquets + mine_record.json."""
    tr_df = pd.DataFrame(train_rows) if train_rows else pd.DataFrame(columns=[
        "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
        "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "slot_type", "rank", "tanimoto",
    ])
    va_df = pd.DataFrame(val_rows) if val_rows else pd.DataFrame(columns=[
        "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
        "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "rank", "tanimoto",
    ])

    # ---- HARD ZERO-LEAKAGE AUDIT ----
    pos_keys = set(mols_df["molecule_key"].str[:14]) | set(mols_df["inchikey14"].str[:14])
    tr_forms = set(mols_df.loc[mols_df["split"] == "train", "glacier_formula"].dropna().astype(str))
    va_forms = set(mols_df.loc[mols_df["split"] == "val", "glacier_formula"].dropna().astype(str))
    tr_rival_keys = set(tr_df["rival_key"].str[:14]) | set(tr_df["rival_inchikey14"].str[:14]) if len(tr_df) else set()
    va_rival_keys = set(va_df["rival_key"].str[:14]) | set(va_df["rival_inchikey14"].str[:14]) if len(va_df) else set()

    ov_pos_excl = len(pos_keys & excluded)
    ov_tr_riv_excl = len(tr_rival_keys & excluded)
    ov_va_riv_excl = len(va_rival_keys & excluded)
    ov_tr_va_forms = len(tr_forms & va_forms)
    ov_tr_hold_forms = len(tr_forms & holdout_formulas)
    ov_va_hold_forms = len(va_forms & holdout_formulas)

    # Check zero self-matches
    pos_gs_map = dict(zip(mols_df["molecule_key"], mols_df["glacier_smiles"]))
    pos_ik_map = dict(zip(mols_df["molecule_key"], mols_df["inchikey14"].str[:14]))
    self_tr = 0
    if len(tr_df):
        self_tr = int((
            (tr_df["rival_key"].str[:14] == tr_df["molecule_key"].str[:14])
            | (tr_df["rival_inchikey14"].str[:14] == tr_df["molecule_key"].map(pos_ik_map))
            | (tr_df["rival_glacier_smiles"] == tr_df["molecule_key"].map(pos_gs_map))
        ).sum())
    self_va = 0
    if len(va_df):
        self_va = int((
            (va_df["rival_key"].str[:14] == va_df["molecule_key"].str[:14])
            | (va_df["rival_inchikey14"].str[:14] == va_df["molecule_key"].map(pos_ik_map))
            | (va_df["rival_glacier_smiles"] == va_df["molecule_key"].map(pos_gs_map))
        ).sum())

    audit = {
        "positives_vs_excluded_overlap": ov_pos_excl,
        "train_rivals_vs_excluded_overlap": ov_tr_riv_excl,
        "val_rivals_vs_excluded_overlap": ov_va_riv_excl,
        "train_vs_val_formula_overlap": ov_tr_va_forms,
        "train_vs_holdout_formula_overlap": ov_tr_hold_forms,
        "val_vs_holdout_formula_overlap": ov_va_hold_forms,
        "train_self_matches": self_tr,
        "val_self_matches": self_va,
    }
    if any(v != 0 for v in audit.values()):
        raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: {audit}")

    # Build deduplicated compact rival pool keyed by glacier_smiles
    pool_parts = []
    for sub in (tr_df, va_df):
        if len(sub):
            pool_parts.append(sub[[
                "rival_glacier_smiles", "rival_key", "rival_inchikey14", "rival_formula", "rival_heavy_atoms", "rival_annotated"
            ]])
    if pool_parts:
        pool = pd.concat(pool_parts, ignore_index=True).drop_duplicates("rival_glacier_smiles").reset_index(drop=True)
    else:
        pool = pd.DataFrame(columns=[
            "rival_glacier_smiles", "rival_key", "rival_inchikey14", "rival_formula", "rival_heavy_atoms", "rival_annotated"
        ])
    pool = pool.rename(columns={
        "rival_glacier_smiles": "glacier_smiles",
        "rival_key": "key",
        "rival_inchikey14": "inchikey14",
        "rival_formula": "glacier_formula",
        "rival_heavy_atoms": "heavy_atoms",
        "rival_annotated": "annotated",
    })
    pool.insert(0, "rival_id", np.arange(len(pool), dtype=np.int32))
    pool["heavy_atoms"] = pool["heavy_atoms"].astype(np.int16)
    smi_to_id = dict(zip(pool["glacier_smiles"], pool["rival_id"]))

    tr_compact = pd.DataFrame({
        "molecule_key": tr_df["molecule_key"].astype(str),
        "rival_id": tr_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
        "rank": tr_df["rank"].astype(np.int16),
        "tanimoto": tr_df["tanimoto"].astype(np.float32),
        "same_class": tr_df["same_class"].astype(bool),
        "is_hard": (tr_df["slot_type"] == "hard").astype(bool),
    }) if len(tr_df) else pd.DataFrame(columns=["molecule_key", "rival_id", "rank", "tanimoto", "same_class", "is_hard"])

    va_compact = pd.DataFrame({
        "molecule_key": va_df["molecule_key"].astype(str),
        "rival_id": va_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
        "rank": va_df["rank"].astype(np.int16),
        "tanimoto": va_df["tanimoto"].astype(np.float32),
        "same_class": va_df["same_class"].astype(bool),
    }) if len(va_df) else pd.DataFrame(columns=["molecule_key", "rival_id", "rank", "tanimoto", "same_class"])

    pq.write_table(pa.Table.from_pandas(pool, preserve_index=False), out_dir / "rival_pool.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(tr_compact, preserve_index=False), out_dir / "train_rivals.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(va_compact, preserve_index=False), out_dir / "val_rivals.parquet", compression="zstd")

    # Coverage stats overall, C,H,O, and glycosides
    def _cov(split_name: str, rdf: pd.DataFrame) -> dict:
        sm = mols_df[mols_df["split"] == split_name]
        cnts = rdf.groupby("molecule_key").size().reindex(sm["molecule_key"], fill_value=0).to_numpy()
        cho = sm["cho_only"].to_numpy(dtype=bool)
        gly = sm["is_glycoside"].to_numpy(dtype=bool)
        res = {
            "total_molecules": int(len(sm)),
            "total_rival_pairs": int(len(rdf)),
            "ge_1": int((cnts >= 1).sum()),
            "ge_5": int((cnts >= 5).sum()),
            "ge_10": int((cnts >= 10).sum()),
            "ge_16": int((cnts >= 16).sum()),
            "mean_rivals": round(float(cnts.mean()), 2) if len(cnts) else 0.0,
            "cho_total": int(cho.sum()),
            "cho_ge_1": int((cnts[cho] >= 1).sum()) if cho.any() else 0,
            "cho_ge_5": int((cnts[cho] >= 5).sum()) if cho.any() else 0,
            "cho_ge_10": int((cnts[cho] >= 10).sum()) if cho.any() else 0,
            "cho_mean_rivals": round(float(cnts[cho].mean()), 2) if cho.any() else 0.0,
            "glycoside_total": int(gly.sum()),
            "glycoside_ge_5": int((cnts[gly] >= 5).sum()) if gly.any() else 0,
            "glycoside_ge_10": int((cnts[gly] >= 10).sum()) if gly.any() else 0,
        }
        if len(rdf):
            res["same_class_share"] = round(float(rdf["same_class"].mean()), 4)
            res["mean_tanimoto"] = round(float(rdf["tanimoto"].mean()), 4)
            if "is_hard" in rdf.columns:
                hd = rdf[rdf["is_hard"]]
                dv = rdf[~rdf["is_hard"]]
                res["hard_mean_tanimoto"] = round(float(hd["tanimoto"].mean()), 4) if len(hd) else None
                res["hard_same_class_share"] = round(float(hd["same_class"].mean()), 4) if len(hd) else None
                res["diverse_mean_tanimoto"] = round(float(dv["tanimoto"].mean()), 4) if len(dv) else None
                res["diverse_same_class_share"] = round(float(dv["same_class"].mean()), 4) if len(dv) else None
        return res

    record = {
        "what": "Stage 3 property-matched hard same-formula isomer rival mining",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": C.git_commit(),
        "seconds": round(elapsed_s, 2),
        "args": args_dict,
        "zero_leakage_audit": audit,
        "exclusions": excl_meta,
        "rival_pool_unique_smiles": int(len(pool)),
        "rival_pool_annotated": int(pool["annotated"].sum()) if len(pool) else 0,
        "train_coverage": _cov("train", tr_compact),
        "val_coverage": _cov("val", va_compact),
        "files_mb": {
            fn: round((out_dir / fn).stat().st_size / (1024 * 1024), 2)
            for fn in ("rival_pool.parquet", "train_rivals.parquet", "val_rivals.parquet")
        },
    }
    C.write_json(record, out_dir / "mine_record.json")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(DEFAULT_TABLE))
    ap.add_argument("--gate", default=str(DEFAULT_GATE))
    ap.add_argument("--index", default=str(C.ISOMER_INDEX))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--train-hard-k", type=int, default=TRAIN_HARD_K)
    ap.add_argument("--train-diverse-k", type=int, default=TRAIN_DIVERSE_K)
    ap.add_argument("--val-hard-k", type=int, default=VAL_HARD_K)
    ap.add_argument("--processes", type=int, default=24)
    args = ap.parse_args()

    from pipeline.formula.rules import pack_keys, parse_formula
    from pipeline.formula_to_isomer.lookup import Index

    t0 = time.time()
    table_dir = Path(args.table)
    gate_dir = Path(args.gate)
    index_dir = Path(args.index)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        C.log("Step 1/4: Loading strict exclusion union (CASMI, final_slice_t1, Gate, holdouts, placeholder)...")
        excluded, holdout_formulas, excl_meta = collect_strict_exclusions(table_dir, gate_dir)
        C.log(f"  total excluded 14-char blocks: {len(excluded):,} | holdout formulas: {len(holdout_formulas):,}")

        C.log("Step 2/4: Loading unique train + val molecules from spectra.parquet...")
        sp = pd.read_parquet(
            table_dir / "spectra.parquet",
            columns=["split", "molecule_key", "inchikey14", "glacier_smiles", "glacier_formula", "cho_only", "is_glycoside", "ingest_lib"],
        )
        mols_df = sp.groupby(["split", "molecule_key"], as_index=False).agg(
            inchikey14=("inchikey14", "first"),
            glacier_smiles=("glacier_smiles", "first"),
            glacier_formula=("glacier_formula", "first"),
            cho_only=("cho_only", "first"),
            is_glycoside=("is_glycoside", "first"),
            default_ann=("ingest_lib", lambda s: bool((s != "enveda-180").any())),
        )
        C.log(
            f"  loaded {len(mols_df):,} unique molecules: "
            f"train={(mols_df['split'] == 'train').sum():,}, val={(mols_df['split'] == 'val').sum():,}"
        )

        # Group molecules by formula & compute formula_key + index work weight for balanced scheduling
        C.log("Step 3/4: Planning formula tasks across isomer index...")
        ix = Index(index_dir)
        by_form: dict[str, list[tuple[str, str, str, str, bool]]] = {}
        for row in mols_df.itertuples(index=False):
            f = row.glacier_formula
            if not isinstance(f, str) or not f:
                continue
            by_form.setdefault(f, []).append((
                str(row.molecule_key),
                str(row.inchikey14),
                str(row.glacier_smiles),
                str(row.split),
                bool(row.default_ann),
            ))

        weighted_tasks: list[tuple[int, str, int, list]] = []
        for f, mlist in by_form.items():
            counts = parse_formula(f)
            if counts is None:
                continue
            fk = int(pack_keys(counts)[0])
            a, b = ix.span(fk)
            n_idx = b - a
            if n_idx <= 1:
                continue
            # Estimated work: parsing n_idx molecules + n_mols * n_idx Tanimoto comparisons
            work = n_idx * (10 + len(mlist))
            weighted_tasks.append((work, f, fk, mlist))
        del ix

        # Sort descending by estimated work and pack into small balanced chunks (LPT scheduling)
        weighted_tasks.sort(key=lambda x: -x[0])
        n_procs = max(1, int(args.processes))
        n_chunks = min(len(weighted_tasks), n_procs * 16)
        chunks: list[list[tuple[str, int, list]]] = [[] for _ in range(max(1, n_chunks))]
        chunk_loads = [0] * len(chunks)
        for w, f, fk, mlist in weighted_tasks:
            ci = int(np.argmin(chunk_loads))
            chunks[ci].append((f, fk, mlist))
            chunk_loads[ci] += w
        chunks = [ch for ch in chunks if ch]

        C.log(f"  mining {len(weighted_tasks):,} formulas across {n_procs} processes ({len(chunks)} balanced chunks)...")
        global _G_EXCLUDED, _G_INDEX_DIR, _G_TRAIN_HARD_K, _G_TRAIN_DIVERSE_K, _G_VAL_HARD_K
        _G_EXCLUDED = frozenset(excluded)
        _G_INDEX_DIR = index_dir
        _G_TRAIN_HARD_K = int(args.train_hard_k)
        _G_TRAIN_DIVERSE_K = int(args.train_diverse_k)
        _G_VAL_HARD_K = int(args.val_hard_k)

        train_rows: list[dict] = []
        val_rows: list[dict] = []
        t_mine = time.time()
        done_chunks = 0
        if n_procs <= 1 or len(chunks) == 1:
            for ch in chunks:
                tr_r, va_r = _mine_chunk_worker(ch)
                train_rows.extend(tr_r)
                val_rows.extend(va_r)
                done_chunks += 1
        else:
            with get_context("fork").Pool(n_procs) as pool:
                for tr_r, va_r in pool.imap_unordered(_mine_chunk_worker, chunks, chunksize=1):
                    train_rows.extend(tr_r)
                    val_rows.extend(va_r)
                    done_chunks += 1
                    if done_chunks % 32 == 0 or done_chunks == len(chunks):
                        C.log(
                            f"  chunks {done_chunks}/{len(chunks)} | train_pairs={len(train_rows):,} "
                            f"val_pairs={len(val_rows):,} ({time.time() - t_mine:.1f}s)"
                        )

        C.log("Step 4/4: Running strict zero-leakage audit & saving compact rival store...")
        rec = pack_and_save(
            train_rows,
            val_rows,
            mols_df,
            excluded,
            holdout_formulas,
            excl_meta,
            out_dir,
            vars(args),
            time.time() - t0,
        )
        C.log(f"Mining complete in {rec['seconds']}s! Record:\n{json.dumps(rec, indent=2)}")


if __name__ == "__main__":
    main()
