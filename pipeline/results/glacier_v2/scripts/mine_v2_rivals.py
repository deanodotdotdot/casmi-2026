"""Mine property-matched hard & diverse exact-formula rivals for GLACIER v2 Stage 3 (positive AND negative).

Upgrades over `glacier_stage3/scripts/mine_rivals.py`:
  - Supports BOTH `--polarity positive` (`build/glacier_v2/pos_rivals/`) AND `--polarity negative` (`build/glacier_v2/neg_rivals/`)!
  - Tighter hard-rival ratio by default (`train_hard_k=10, train_diverse_k=6`, `val_hard_k=30`), matching hardest
    steroid/terpenoid, lipid, flavonoid, and high-MW constitutional isomer families.
  - Enforces strict `simulable_smiles` (neutral, 3..100 heavy atoms, heavy degree < 8, kekulizable) on EVERY rival.
  - Optional `--reuse-rivals <dir>` accelerates incremental mining for molecules already mined in v1 while strictly
    re-auditing EVERY reused rival against v2's `simulable_smiles`, self-exclusion, and FULL v2 zero-leakage rules!
  - Runs `audit_glacier_v2_leakage(..., recompute_rdkit_ik14=True)` before writing `mine_record.json`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/mine_v2_rivals.py --polarity positive --processes 24
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/mine_v2_rivals.py --polarity negative --processes 24
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_common as V2  # noqa: E402
from pipeline.paths import lock  # noqa: E402

MINE_SEED = 20261127

_G_EXCLUDED: frozenset[str] = frozenset()
_G_INDEX_DIR: Path | None = None
_G_TRAIN_HARD_K: int = 10
_G_TRAIN_DIVERSE_K: int = 6
_G_VAL_HARD_K: int = 30
_WORKER_IX = None


def _stable_seed(tag: str) -> int:
    digest = hashlib.blake2b(f"{MINE_SEED}:{tag}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)


def select_rivals_for_formula_v2(
    formula: str,
    mols: list[tuple[str, str, str, str, bool]],
    cand_keys: list[str],
    cand_smis: list[str],
    cand_ann: np.ndarray,
    cand_chg: list[int],
    excluded: frozenset[str],
    train_hard_k: int = 10,
    train_diverse_k: int = 6,
    val_hard_k: int = 30,
    existing_by_mk: dict[str, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Select strict-simulable property-matched hard + diverse rivals for all positives sharing `formula`.

    When `existing_by_mk` is provided, molecules present in it keep their already-accepted rivals and are
    topped up with ONLY the missing hard/diverse/val slots without duplicating any already-held rival.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from pipeline.glacier._chem import MAX_HEAVY_ATOMS, MODEL_ATOMIC_NUMBERS
    from pipeline.glacier.timstof import MAX_DEGREE, MIN_HEAVY_ATOMS, simulable_smiles

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    key_to_ann = {str(k)[:14]: bool(an) for k, an in zip(cand_keys, cand_ann)}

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
        if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            mol = Chem.RemoveHs(mol)
        n_heavy = mol.GetNumAtoms()
        if n_heavy < MIN_HEAVY_ATOMS or n_heavy > MAX_HEAVY_ATOMS or mol.GetNumBonds() == 0:
            continue
        if any((a.GetTotalDegree() - a.GetTotalNumHs()) >= MAX_DEGREE for a in mol.GetAtoms()):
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

    norm_cache: list[str | None] = [None] * n_cand
    norm_done: list[bool] = [False] * n_cand
    ik14_cache: list[str | None] = [None] * n_cand

    def get_norm_and_ik14(idx: int) -> tuple[str | None, str]:
        if not norm_done[idx]:
            gs = simulable_smiles(f_smis[idx], adduct="[M+H]+")
            if gs is not None:
                m2 = Chem.MolFromSmiles(gs)
                if m2 is None or Chem.GetFormalCharge(m2) != 0:
                    gs = None
                else:
                    ik = Chem.MolToInchiKey(m2)[:14]
                    if not ik or ik in excluded:
                        gs = None
                    else:
                        ik14_cache[idx] = ik
            norm_cache[idx] = gs
            norm_done[idx] = True
        return norm_cache[idx], (ik14_cache[idx] or "")

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    for pos_mk, pos_ik14, pos_gs, split, default_ann in mols:
        ex = existing_by_mk.get(pos_mk) if existing_by_mk else None
        if split == "val":
            have_val = int(ex.get("have_val", 0)) if ex else 0
            need_val = max(0, val_hard_k - have_val)
            if need_val <= 0:
                continue
        else:
            have_hard = int(ex.get("have_hard", 0)) if ex else 0
            have_div = int(ex.get("have_div", 0)) if ex else 0
            need_hard = max(0, train_hard_k - have_hard)
            need_div = max(0, train_diverse_k - have_div)
            if need_hard <= 0 and need_div <= 0:
                continue

        pos_mol = Chem.MolFromSmiles(pos_gs) if pos_gs else None
        if pos_mol is None:
            continue
        pos_mk14 = pos_mk[:14]
        pos_ik = pos_ik14[:14]
        pos_rdkit_ik = Chem.MolToInchiKey(pos_mol)[:14]
        self_blocks = {pos_mk14, pos_ik, pos_rdkit_ik}
        held_keys = set(ex.get("held_keys", ())) if ex else set()
        blocked_keys = self_blocks | held_keys
        pos_is_ann = key_to_ann.get(pos_mk14, key_to_ann.get(pos_ik, default_ann))

        pos_fp = gen.GetFingerprint(pos_mol)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(pos_fp, f_fps), dtype=np.float64)

        picked_gs: set[str] = {pos_gs} | (set(ex.get("held_gs", ())) if ex else set())
        picked_idx: set[int] = set()

        def try_accept(idx: int) -> tuple[str, str] | None:
            if idx in picked_idx or f_keys[idx] in blocked_keys:
                return None
            rgs, rik = get_norm_and_ik14(idx)
            if rgs is None or rgs in picked_gs or not rik or rik in blocked_keys or rik in excluded:
                return None
            picked_idx.add(idx)
            picked_gs.add(rgs)
            return rgs, rik

        if split == "val":
            order = np.lexsort((f_keys_arr, -sims))
            added_v = 0
            for idx_raw in order:
                idx = int(idx_raw)
                acc = try_accept(idx)
                if acc is None:
                    continue
                rgs, rik = acc
                added_v += 1
                val_rows.append({
                    "molecule_key": pos_mk,
                    "rival_key": f_keys[idx],
                    "rival_inchikey14": rik,
                    "rival_glacier_smiles": rgs,
                    "rival_formula": formula,
                    "rival_heavy_atoms": f_heavy[idx],
                    "rival_annotated": f_ann[idx],
                    "same_class": bool(f_ann[idx] == pos_is_ann),
                    "rank": have_val + added_v,
                    "tanimoto": float(sims[idx]),
                })
                if added_v >= need_val:
                    break
        else:
            same_cls = f_ann_arr == pos_is_ann
            hard_picked: list[tuple[int, str, str]] = []
            if need_hard > 0:
                hard_order = np.lexsort((f_keys_arr, -sims, (~same_cls).astype(np.int8)))
                for idx_raw in hard_order:
                    idx = int(idx_raw)
                    acc = try_accept(idx)
                    if acc is None:
                        continue
                    hard_picked.append((idx, acc[0], acc[1]))
                    if len(hard_picked) >= need_hard:
                        break

            div_picked: list[tuple[int, str, str]] = []
            if need_div > 0:
                rng = np.random.default_rng(_stable_seed(pos_mk))
                rem_same = [i for i in range(n_cand) if same_cls[i] and i not in picked_idx]
                rem_diff = [i for i in range(n_cand) if (not same_cls[i]) and i not in picked_idx]
                if len(rem_same) > 1:
                    rem_same = [rem_same[int(j)] for j in rng.permutation(len(rem_same))]
                if len(rem_diff) > 1:
                    rem_diff = [rem_diff[int(j)] for j in rng.permutation(len(rem_diff))]

                for idx in rem_same + rem_diff:
                    acc = try_accept(idx)
                    if acc is None:
                        continue
                    div_picked.append((idx, acc[0], acc[1]))
                    if len(div_picked) >= need_div:
                        break

            rank_i = have_hard + have_div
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


def _mine_chunk_worker(
    tasks: list[tuple[str, int, list[tuple[str, str, str, str, bool]], dict[str, dict]]],
) -> tuple[list[dict], list[dict]]:
    global _WORKER_IX
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank.score import ANNOTATION_FLAGS, annotated

    if _WORKER_IX is None:
        _WORKER_IX = Index(_G_INDEX_DIR)

    tr_all: list[dict] = []
    va_all: list[dict] = []
    for formula, fk, mols, ex_sub in tasks:
        tbl = _WORKER_IX.entries(fk)
        if tbl.num_rows == 0:
            continue
        keys_col = tbl.column("key").to_pylist()
        smis_col = tbl.column("smiles").to_pylist()
        chg_col = tbl.column("charge").to_pylist()
        ann_arr = annotated({col: tbl.column(col).to_numpy(zero_copy_only=False) for col in ANNOTATION_FLAGS})
        tr_r, va_r = select_rivals_for_formula_v2(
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
            existing_by_mk=ex_sub if ex_sub else None,
        )
        tr_all.extend(tr_r)
        va_all.extend(va_r)
    return tr_all, va_all


def _filter_simulable_chunk(smiles_chunk: list[str]) -> list[tuple[str, bool]]:
    from rdkit import Chem, RDLogger

    from pipeline.glacier.timstof import simulable_smiles

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_chunk:
        gs = simulable_smiles(s, adduct="[M+H]+")
        if gs is None:
            out.append((s, False))
            continue
        m = Chem.MolFromSmiles(gs)
        if m is None or Chem.GetFormalCharge(m) != 0:
            out.append((s, False))
            continue
        out.append((s, True))
    return out


def _load_reusable_rivals(
    reuse_dir: Path,
    mols_df: pd.DataFrame,
    excluded: set[str],
    processes: int,
    train_hard_k: int = 10,
    train_diverse_k: int = 6,
    val_hard_k: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str], dict[str, dict]]:
    """Safely reuse already-mined rivals while strictly re-checking simulable_smiles, self-match, and ALL v2 exclusions.

    Trims diverse rivals to `train_diverse_k` (keeping up to `train_hard_k` hard rivals) and separates
    molecules into `fully_covered_mks` vs `topup_by_mk` (molecules needing additional hard/diverse/val slots).
    """
    pool = pd.read_parquet(reuse_dir / "rival_pool.parquet")
    tr_old = pd.read_parquet(reuse_dir / "train_rivals.parquet")
    va_old = pd.read_parquet(reuse_dir / "val_rivals.parquet")

    # Keep only rows whose molecule_key is in mols_df with matching split
    tr_mks = set(mols_df.loc[mols_df["split"] == "train", "molecule_key"].astype(str))
    va_mks = set(mols_df.loc[mols_df["split"] == "val", "molecule_key"].astype(str))
    tr_old = tr_old[tr_old["molecule_key"].astype(str).isin(tr_mks)].copy()
    va_old = va_old[va_old["molecule_key"].astype(str).isin(va_mks)].copy()

    used_rids = set(tr_old["rival_id"].to_numpy().tolist()) | set(va_old["rival_id"].to_numpy().tolist())
    pool = pool[pool["rival_id"].isin(used_rids)].copy()

    # Check pool keys & stored inchikey14 against v2 exclusions first (RDKit InChIKey14 re-audited on full final pool!)
    p_k14 = pool["key"].astype(str).str.slice(0, 14)
    p_ik14 = pool["inchikey14"].astype(str).str.slice(0, 14)
    pool = pool[(~p_k14.isin(excluded)) & (~p_ik14.isin(excluded))].reset_index(drop=True)

    # Strictly verify simulable_smiles on every reused rival structure
    uniq_smis = pool["glacier_smiles"].astype(str).unique().tolist()
    chunk = max(1, (len(uniq_smis) + processes * 8 - 1) // (processes * 8))
    chunks = [uniq_smis[i : i + chunk] for i in range(0, len(uniq_smis), chunk)]
    ok_map: dict[str, bool] = {}
    if processes <= 1 or len(chunks) <= 1:
        for ch in chunks:
            for s, ok in _filter_simulable_chunk(ch):
                ok_map[s] = ok
    else:
        with get_context("spawn").Pool(processes) as mp_pool:
            for res in mp_pool.imap(_filter_simulable_chunk, chunks, chunksize=1):
                for s, ok in res:
                    ok_map[s] = ok

    pool_ok = np.asarray([ok_map.get(s, False) for s in pool["glacier_smiles"].astype(str).tolist()], dtype=bool)
    pool = pool[pool_ok].reset_index(drop=True)
    valid_rids = set(pool["rival_id"].to_numpy().tolist())

    # Expand reused pairs to canonical row schema
    pool_idx = pool.set_index("rival_id")
    pos_ik_map = dict(zip(mols_df["molecule_key"].astype(str), mols_df["inchikey14"].astype(str).str.slice(0, 14)))
    pos_gs_map = dict(zip(mols_df["molecule_key"].astype(str), mols_df["glacier_smiles"].astype(str)))

    tr_cols = [
        "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
        "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "slot_type", "rank", "tanimoto",
    ]
    va_cols = [
        "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
        "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "rank", "tanimoto",
    ]

    def _expand(sub: pd.DataFrame, is_train: bool) -> pd.DataFrame:
        sub = sub[sub["rival_id"].isin(valid_rids)].copy()
        if sub.empty:
            return pd.DataFrame(columns=tr_cols if is_train else va_cols)
        sub["molecule_key"] = sub["molecule_key"].astype(str)
        sub["rival_key"] = sub["rival_id"].map(pool_idx["key"]).astype(str).str.slice(0, 14)
        sub["rival_inchikey14"] = sub["rival_id"].map(pool_idx["inchikey14"]).astype(str).str.slice(0, 14)
        sub["rival_glacier_smiles"] = sub["rival_id"].map(pool_idx["glacier_smiles"]).astype(str)
        sub["rival_formula"] = sub["rival_id"].map(pool_idx["glacier_formula"]).astype(str)
        sub["rival_heavy_atoms"] = sub["rival_id"].map(pool_idx["heavy_atoms"]).astype(np.int16)
        sub["rival_annotated"] = sub["rival_id"].map(pool_idx["annotated"]).astype(bool)
        # Drop any self-matches
        mk14 = sub["molecule_key"].str.slice(0, 14)
        mik = sub["molecule_key"].map(pos_ik_map)
        mgs = sub["molecule_key"].map(pos_gs_map)
        not_self = (sub["rival_key"] != mk14) & (sub["rival_inchikey14"] != mik) & (sub["rival_glacier_smiles"] != mgs)
        sub = sub[not_self].copy()
        if is_train:
            if "slot_type" not in sub.columns:
                sub["slot_type"] = np.where(sub["is_hard"].to_numpy(dtype=bool), "hard", "diverse")
            return sub[tr_cols].reset_index(drop=True)
        return sub[va_cols].reset_index(drop=True)

    tr_reused = _expand(tr_old, is_train=True)
    va_reused = _expand(va_old, is_train=False)

    # Trim reused train rivals: keep up to train_hard_k hard + at most train_diverse_k diverse per molecule
    if len(tr_reused):
        tr_reused["_slot_ord"] = np.where(tr_reused["slot_type"] == "hard", 0, 1)
        tr_reused = tr_reused.sort_values(
            ["molecule_key", "_slot_ord", "rank", "tanimoto", "rival_key"],
            ascending=[True, True, True, False, True],
            kind="mergesort",
        ).drop_duplicates(subset=["molecule_key", "rival_glacier_smiles"], keep="first")
        tr_hard = tr_reused[tr_reused["slot_type"] == "hard"].groupby("molecule_key", sort=False).head(train_hard_k)
        tr_div = tr_reused[tr_reused["slot_type"] != "hard"].groupby("molecule_key", sort=False).head(train_diverse_k)
        tr_reused = pd.concat([tr_hard, tr_div], ignore_index=True)[tr_cols]

    if len(va_reused):
        va_reused = va_reused.sort_values(
            ["molecule_key", "tanimoto", "rival_key"],
            ascending=[True, False, True],
            kind="mergesort",
        ).drop_duplicates(subset=["molecule_key", "rival_glacier_smiles"], keep="first")
        va_reused = va_reused.groupby("molecule_key", sort=False).head(val_hard_k).reset_index(drop=True)[va_cols]

    fully_covered_mks: set[str] = set()
    topup_by_mk: dict[str, dict] = {}

    if len(tr_reused):
        for mk, g in tr_reused.groupby("molecule_key", sort=False):
            n_hard = int((g["slot_type"] == "hard").sum())
            n_div = int((g["slot_type"] != "hard").sum())
            if n_hard >= train_hard_k and n_div >= train_diverse_k:
                fully_covered_mks.add(str(mk))
            else:
                topup_by_mk[str(mk)] = {
                    "have_hard": n_hard,
                    "have_div": n_div,
                    "have_val": 0,
                    "held_gs": set(g["rival_glacier_smiles"].astype(str).tolist()),
                    "held_keys": set(g["rival_key"].astype(str).tolist()) | set(g["rival_inchikey14"].astype(str).tolist()),
                }

    if len(va_reused):
        for mk, g in va_reused.groupby("molecule_key", sort=False):
            n_val = int(len(g))
            if n_val >= val_hard_k:
                fully_covered_mks.add(str(mk))
            else:
                topup_by_mk[str(mk)] = {
                    "have_hard": 0,
                    "have_div": 0,
                    "have_val": n_val,
                    "held_gs": set(g["rival_glacier_smiles"].astype(str).tolist()),
                    "held_keys": set(g["rival_key"].astype(str).tolist()) | set(g["rival_inchikey14"].astype(str).tolist()),
                }

    return tr_reused, va_reused, fully_covered_mks, topup_by_mk


def mine_polarity(
    polarity: str,
    table_dir: Path,
    out_dir: Path,
    index_dir: Path,
    reuse_rivals_dir: Path | None = None,
    train_hard_k: int = 10,
    train_diverse_k: int = 6,
    val_hard_k: int = 30,
    processes: int = 24,
) -> dict:
    from pipeline.formula_to_isomer.lookup import Index

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        V2.log(f"[{polarity}_rivals] Loading exclusions and molecule table from {table_dir}...")
        excluded, holdout_formulas, excl_meta = V2.collect_all_v2_exclusions(polarity)
        df = pd.read_parquet(
            table_dir / "spectra.parquet",
            columns=[
                "molecule_key", "inchikey14", "glacier_smiles", "glacier_formula",
                "heavy_atoms", "cho_only", "is_glycoside", "is_steroid_terpene", "is_lipid", "is_high_mw",
                "ingest_lib", "split", "n_peaks_frag",
            ],
        )
        assert set(df["split"].unique()) <= {"train", "val"}, "Unexpected split in spectra.parquet"

        mols_df = (
            df.groupby("molecule_key", as_index=False)
            .agg(
                inchikey14=("inchikey14", "first"),
                glacier_smiles=("glacier_smiles", "first"),
                glacier_formula=("glacier_formula", "first"),
                heavy_atoms=("heavy_atoms", "first"),
                cho_only=("cho_only", "first"),
                is_glycoside=("is_glycoside", "first"),
                is_steroid_terpene=("is_steroid_terpene", "first"),
                is_lipid=("is_lipid", "first"),
                is_high_mw=("is_high_mw", "first"),
                split=("split", "first"),
                has_frag=("n_peaks_frag", lambda x: bool((x > 0).any())),
                is_np=("ingest_lib", lambda x: bool(set(x) & V2.NP_LIBS)),
            )
            .reset_index(drop=True)
        )

        reused_tr_df = pd.DataFrame()
        reused_va_df = pd.DataFrame()
        fully_covered_mks: set[str] = set()
        topup_by_mk: dict[str, dict] = {}
        if reuse_rivals_dir is not None and (Path(reuse_rivals_dir) / "rival_pool.parquet").exists():
            V2.log(f"[{polarity}_rivals] Re-auditing & reusing compatible rivals from {reuse_rivals_dir}...")
            reused_tr_df, reused_va_df, fully_covered_mks, topup_by_mk = _load_reusable_rivals(
                Path(reuse_rivals_dir),
                mols_df,
                excluded,
                processes=processes,
                train_hard_k=train_hard_k,
                train_diverse_k=train_diverse_k,
                val_hard_k=val_hard_k,
            )
            V2.log(
                f"[{polarity}_rivals]   reused: fully_covered={len(fully_covered_mks):,}, "
                f"need_topup={len(topup_by_mk):,}, "
                f"kept_train_pairs={len(reused_tr_df):,}, kept_val_pairs={len(reused_va_df):,}"
            )

        need_mols_df = mols_df[~mols_df["molecule_key"].astype(str).isin(fully_covered_mks)].reset_index(drop=True)
        n_fresh_only = int((~need_mols_df["molecule_key"].astype(str).isin(topup_by_mk)).sum())
        V2.log(
            f"[{polarity}_rivals] Mining rivals for {len(need_mols_df):,} molecules "
            f"(topup={len(topup_by_mk):,}, fresh_only={n_fresh_only:,}) across "
            f"{need_mols_df['glacier_formula'].nunique():,} formulas..."
        )

        from pipeline.formula.rules import pack_keys, parse_formula

        ix = Index(index_dir)
        by_formula: dict[str, list[tuple[str, str, str, str, bool]]] = {}
        for row in need_mols_df.itertuples(index=False):
            by_formula.setdefault(str(row.glacier_formula), []).append((
                str(row.molecule_key),
                str(row.inchikey14),
                str(row.glacier_smiles),
                str(row.split),
                bool(row.is_np),
            ))

        weighted_tasks: list[tuple[int, str, int, list[tuple[str, str, str, str, bool]], dict[str, dict]]] = []
        missing_in_index = 0
        for formula, mlist in sorted(by_formula.items()):
            f_counts = parse_formula(formula)
            if f_counts is None:
                missing_in_index += len(mlist)
                continue
            fk = int(pack_keys(f_counts)[0])
            a, b = ix.span(fk)
            n_idx = b - a
            if n_idx <= 1:
                missing_in_index += len(mlist)
                continue
            ex_sub = {m[0]: topup_by_mk[m[0]] for m in mlist if m[0] in topup_by_mk}
            weighted_tasks.append((n_idx * (10 + len(mlist)), formula, fk, mlist, ex_sub))
        del ix

        train_rows: list[dict] = []
        val_rows: list[dict] = []
        if weighted_tasks:
            global _G_EXCLUDED, _G_INDEX_DIR, _G_TRAIN_HARD_K, _G_TRAIN_DIVERSE_K, _G_VAL_HARD_K
            _G_EXCLUDED = frozenset(excluded)
            _G_INDEX_DIR = Path(index_dir)
            _G_TRAIN_HARD_K = int(train_hard_k)
            _G_TRAIN_DIVERSE_K = int(train_diverse_k)
            _G_VAL_HARD_K = int(val_hard_k)

            # LPT work-balanced chunk packing across workers
            weighted_tasks.sort(key=lambda x: -x[0])
            n_workers = max(1, min(processes, os.cpu_count() or 1))
            n_chunks = min(len(weighted_tasks), n_workers * 16)
            chunks: list[list[tuple[str, int, list, dict]]] = [[] for _ in range(max(1, n_chunks))]
            chunk_loads = [0] * len(chunks)
            for w_est, formula, fk, mlist, ex_sub in weighted_tasks:
                ci = int(np.argmin(chunk_loads))
                chunks[ci].append((formula, fk, mlist, ex_sub))
                chunk_loads[ci] += w_est
            chunks = [ch for ch in chunks if ch]

            done_ch = 0
            t_last = time.time()
            if n_workers <= 1 or len(chunks) <= 1:
                for ch in chunks:
                    tr_r, va_r = _mine_chunk_worker(ch)
                    train_rows.extend(tr_r)
                    val_rows.extend(va_r)
            else:
                with get_context("fork").Pool(n_workers) as pool_mp:
                    for tr_r, va_r in pool_mp.imap_unordered(_mine_chunk_worker, chunks, chunksize=1):
                        train_rows.extend(tr_r)
                        val_rows.extend(va_r)
                        done_ch += 1
                        if time.time() - t_last >= 15.0 or done_ch == len(chunks):
                            V2.log(
                                f"[{polarity}_rivals]   progress: {done_ch}/{len(chunks)} chunks "
                                f"(added_train={len(train_rows):,}, added_val={len(val_rows):,}, {time.time() - t0:.1f}s)"
                            )
                            t_last = time.time()

        tr_cols = [
            "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
            "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "slot_type", "rank", "tanimoto",
        ]
        va_cols = [
            "molecule_key", "rival_key", "rival_inchikey14", "rival_glacier_smiles",
            "rival_formula", "rival_heavy_atoms", "rival_annotated", "same_class", "rank", "tanimoto",
        ]
        fresh_tr_df = pd.DataFrame(train_rows, columns=tr_cols) if train_rows else pd.DataFrame(columns=tr_cols)
        fresh_va_df = pd.DataFrame(val_rows, columns=va_cols) if val_rows else pd.DataFrame(columns=va_cols)
        tr_parts = [x for x in (reused_tr_df, fresh_tr_df) if len(x)]
        va_parts = [x for x in (reused_va_df, fresh_va_df) if len(x)]
        tr_df = pd.concat(tr_parts, ignore_index=True) if tr_parts else pd.DataFrame(columns=tr_cols)
        va_df = pd.concat(va_parts, ignore_index=True) if va_parts else pd.DataFrame(columns=va_cols)

        # Normalize ordering, deduplicate any duplicate (molecule_key, rival_glacier_smiles), and assign contiguous ranks 1..N
        if len(tr_df):
            tr_df["_slot_ord"] = np.where(tr_df["slot_type"] == "hard", 0, 1)
            tr_df = tr_df.sort_values(
                ["molecule_key", "_slot_ord", "tanimoto", "rank", "rival_key"],
                ascending=[True, True, False, True, True],
                kind="mergesort",
            ).drop_duplicates(subset=["molecule_key", "rival_glacier_smiles"], keep="first").reset_index(drop=True)
            tr_df["rank"] = tr_df.groupby("molecule_key", sort=False).cumcount() + 1
            tr_df = tr_df[tr_cols]

        if len(va_df):
            va_df = va_df.sort_values(
                ["molecule_key", "tanimoto", "rival_key"],
                ascending=[True, False, True],
                kind="mergesort",
            ).drop_duplicates(subset=["molecule_key", "rival_glacier_smiles"], keep="first").reset_index(drop=True)
            va_df["rank"] = va_df.groupby("molecule_key", sort=False).cumcount() + 1
            va_df = va_df[va_cols]

        # Deduplicate rival pool keyed by glacier_smiles
        pool_parts = [
            sub[["rival_glacier_smiles", "rival_key", "rival_inchikey14", "rival_formula", "rival_heavy_atoms", "rival_annotated"]]
            for sub in (tr_df, va_df) if len(sub)
        ]
        if pool_parts:
            pool_df = pd.concat(pool_parts, ignore_index=True).drop_duplicates("rival_glacier_smiles").reset_index(drop=True)
        else:
            pool_df = pd.DataFrame(columns=[
                "rival_glacier_smiles", "rival_key", "rival_inchikey14", "rival_formula", "rival_heavy_atoms", "rival_annotated"
            ])
        pool_df = pool_df.rename(columns={
            "rival_glacier_smiles": "glacier_smiles",
            "rival_key": "key",
            "rival_inchikey14": "inchikey14",
            "rival_formula": "glacier_formula",
            "rival_heavy_atoms": "heavy_atoms",
            "rival_annotated": "annotated",
        })
        pool_df.insert(0, "rival_id", np.arange(len(pool_df), dtype=np.int32))
        pool_df["heavy_atoms"] = pool_df["heavy_atoms"].astype(np.int16)
        smi_to_id = dict(zip(pool_df["glacier_smiles"], pool_df["rival_id"]))

        if len(tr_df):
            tr_out = pd.DataFrame({
                "molecule_key": tr_df["molecule_key"].astype(str),
                "rival_id": tr_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
                "is_hard": (tr_df["slot_type"] == "hard").astype(bool),
                "same_class": tr_df["same_class"].astype(bool),
                "rank": tr_df["rank"].astype(np.int16),
                "tanimoto": tr_df["tanimoto"].astype(np.float32),
            }).sort_values(["molecule_key", "rank"]).reset_index(drop=True)
            assert not tr_out.duplicated(subset=["molecule_key", "rival_id"]).any(), "Duplicate (molecule_key, rival_id) in train_rivals!"
        else:
            tr_out = pd.DataFrame(columns=["molecule_key", "rival_id", "is_hard", "same_class", "rank", "tanimoto"])

        if len(va_df):
            va_out = pd.DataFrame({
                "molecule_key": va_df["molecule_key"].astype(str),
                "rival_id": va_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
                "same_class": va_df["same_class"].astype(bool),
                "rank": va_df["rank"].astype(np.int16),
                "tanimoto": va_df["tanimoto"].astype(np.float32),
            }).sort_values(["molecule_key", "rank"]).reset_index(drop=True)
            assert not va_out.duplicated(subset=["molecule_key", "rival_id"]).any(), "Duplicate (molecule_key, rival_id) in val_rivals!"
        else:
            va_out = pd.DataFrame(columns=["molecule_key", "rival_id", "same_class", "rank", "tanimoto"])

        pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), out_dir / "rival_pool.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(tr_out, preserve_index=False), out_dir / "train_rivals.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(va_out, preserve_index=False), out_dir / "val_rivals.parquet", compression="zstd")

        V2.log(f"[{polarity}_rivals] Running standalone zero-leakage audit (keys + InChIKey14 + RDKit InChIKey14)...")
        audit = V2.audit_glacier_v2_leakage(table_dir, out_dir, polarity, recompute_rdkit_ik14=True)
        V2.log(f"[{polarity}_rivals]   ZERO-LEAKAGE AUDIT PASSED: {audit}")

        tr_mols_all = mols_df[mols_df["split"] == "train"]
        va_mols_all = mols_df[mols_df["split"] == "val"]
        tr_has = set(tr_out["molecule_key"].unique()) if len(tr_out) else set()
        va_has = set(va_out["molecule_key"].unique()) if len(va_out) else set()

        n_tr_hard_pairs = int(tr_out["is_hard"].sum()) if len(tr_out) else 0
        n_tr_div_pairs = int((~tr_out["is_hard"]).sum()) if len(tr_out) else 0
        if len(tr_out):
            hard_per_mol = tr_out.groupby("molecule_key")["is_hard"].sum()
            div_per_mol = tr_out.groupby("molecule_key")["is_hard"].apply(lambda s: int((~s).sum()))
            realized_hard_mean = round(float(hard_per_mol.mean()), 4)
            realized_div_mean = round(float(div_per_mol.mean()), 4)
            mols_ge_target_hard = int((hard_per_mol >= train_hard_k).sum())
            mols_ge_target_div = int((div_per_mol >= train_diverse_k).sum())
        else:
            realized_hard_mean = realized_div_mean = 0.0
            mols_ge_target_hard = mols_ge_target_div = 0
        val_realized_mean = round(float(len(va_out) / max(1, len(va_has))), 4) if len(va_out) else 0.0

        rec = {
            "what": f"GLACIER v2 {polarity} Stage 3 hard+diverse exact-formula rivals",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": V2.git_commit(),
            "polarity": polarity,
            "train_hard_k": int(train_hard_k),
            "train_diverse_k": int(train_diverse_k),
            "val_hard_k": int(val_hard_k),
            "reused_from": str(reuse_rivals_dir) if reuse_rivals_dir else None,
            "reused_fully_covered_molecules": int(len(fully_covered_mks)),
            "topup_molecules": int(len(topup_by_mk)),
            "fresh_only_molecules": int(n_fresh_only),
            "missing_in_index": int(missing_in_index),
            "rival_pool_unique": int(len(pool_df)),
            "train_pairs": int(len(tr_out)),
            "train_hard_pairs": n_tr_hard_pairs,
            "train_diverse_pairs": n_tr_div_pairs,
            "train_realized_hard_mean": realized_hard_mean,
            "train_realized_diverse_mean": realized_div_mean,
            "train_mols_with_target_hard": mols_ge_target_hard,
            "train_mols_with_target_diverse": mols_ge_target_div,
            "train_mols_covered": int(len(tr_has)),
            "train_mols_total": int(len(tr_mols_all)),
            "val_pairs": int(len(va_out)),
            "val_realized_mean": val_realized_mean,
            "val_mols_covered": int(len(va_has)),
            "val_mols_total": int(len(va_mols_all)),
            "train_mean_tanimoto_hard": round(float(tr_out.loc[tr_out["is_hard"], "tanimoto"].mean()), 4) if len(tr_out) and tr_out["is_hard"].any() else None,
            "val_mean_tanimoto": round(float(va_out["tanimoto"].mean()), 4) if len(va_out) else None,
            "zero_leakage_audit": audit,
            "exclusions_summary": {
                "total_excluded_blocks": excl_meta["total_excluded_blocks"],
                "holdout_formulas": excl_meta["holdout_formulas"],
            },
            "seconds": round(time.time() - t0, 1),
        }
        V2.write_json(rec, out_dir / "mine_record.json")
        V2.log(
            f"[{polarity}_rivals] Done in {rec['seconds']}s -> {V2.shown(out_dir)} | "
            f"pool={len(pool_df):,}, train={len(tr_out):,} (hard={n_tr_hard_pairs:,} [{realized_hard_mean:.2f}/mol], "
            f"div={n_tr_div_pairs:,} [{realized_div_mean:.2f}/mol], {len(tr_has):,}/{len(tr_mols_all):,} mols), "
            f"val={len(va_out):,} ({val_realized_mean:.2f}/mol, {len(va_has):,}/{len(va_mols_all):,} mols)"
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="both")
    ap.add_argument("--pos-table", default=str(V2.POS_TABLE_DIR))
    ap.add_argument("--pos-out", default=str(V2.POS_RIVALS_DIR))
    ap.add_argument("--neg-table", default=str(V2.NEG_TABLE_DIR))
    ap.add_argument("--neg-out", default=str(V2.NEG_RIVALS_DIR))
    ap.add_argument("--index", default=str(V2.ISOMER_INDEX))
    ap.add_argument("--reuse-pos-rivals", default=None, help="optional v1 positive rivals dir for fast re-audited incremental mining")
    ap.add_argument("--reuse-neg-rivals", default=None)
    ap.add_argument("--train-hard-k", type=int, default=10)
    ap.add_argument("--train-diverse-k", type=int, default=6)
    ap.add_argument("--val-hard-k", type=int, default=30)
    ap.add_argument("--processes", type=int, default=min(24, max(1, os.cpu_count() or 4)))
    args = ap.parse_args()

    if args.polarity in ("positive", "both"):
        mine_polarity(
            "positive",
            Path(args.pos_table),
            Path(args.pos_out),
            Path(args.index),
            reuse_rivals_dir=Path(args.reuse_pos_rivals) if args.reuse_pos_rivals else None,
            train_hard_k=args.train_hard_k,
            train_diverse_k=args.train_diverse_k,
            val_hard_k=args.val_hard_k,
            processes=args.processes,
        )
    if args.polarity in ("negative", "both"):
        mine_polarity(
            "negative",
            Path(args.neg_table),
            Path(args.neg_out),
            Path(args.index),
            reuse_rivals_dir=Path(args.reuse_neg_rivals) if args.reuse_neg_rivals else None,
            train_hard_k=args.train_hard_k,
            train_diverse_k=args.train_diverse_k,
            val_hard_k=args.val_hard_k,
            processes=args.processes,
        )


if __name__ == "__main__":
    main()
