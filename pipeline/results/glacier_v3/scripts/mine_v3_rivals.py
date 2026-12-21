"""Mine zero-leakage hard + diverse exact-formula rivals for GLACIER v3 (positive & negative).

Hardens rival selection over v2 with:
  - Full GLACIER v3 exclusion union (`v3_common.collect_all_v3_exclusions()`): bans `final_slice_t1.txt`, all 6 eval
    datasets, `identity_registry.parquet`, `placeholder_answers.parquet`, and BOTH Gates.
  - Rejects isotope-labeled rivals (`has_isotope_label`) and checks BOTH plain RDKit IK14 and tautomer-canonicalized
    IK14 (`tautomer_canonical_ik14`) against both the banned exclusion set and the positive molecule itself!
  - Runs `audit_glacier_v3_leakage(..., recompute_rdkit_ik14=True)` before writing `mine_record.json`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v3/scripts/mine_v3_rivals.py --polarity positive --processes 24
  .venv/bin/python -I pipeline/results/glacier_v3/scripts/mine_v3_rivals.py --polarity negative --processes 24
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

import v3_common as V3  # noqa: E402
from pipeline.paths import lock  # noqa: E402

MINE_SEED = 20261161

_G_EXCLUDED: frozenset[str] = frozenset()
_G_INDEX_DIR: Path | None = None
_G_TRAIN_HARD_K: int = 10
_G_TRAIN_DIVERSE_K: int = 6
_G_VAL_HARD_K: int = 30
_WORKER_IX = None


def _stable_seed(tag: str) -> int:
    digest = hashlib.blake2b(f"{MINE_SEED}:{tag}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)


def select_rivals_for_formula_v3(
    formula: str,
    mols: list[tuple[str, str, str, str, str, bool]],
    cand_keys: list[str],
    cand_smis: list[str],
    cand_ann: np.ndarray,
    cand_chg: list[int],
    excluded: frozenset[str],
    train_hard_k: int = 10,
    train_diverse_k: int = 6,
    val_hard_k: int = 30,
) -> tuple[list[dict], list[dict]]:
    """Select strict-simulable, isotope-free, tautomer-clean hard + diverse rivals for all positives sharing `formula`."""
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
        if mol is None or Chem.GetFormalCharge(mol) != 0 or V3.has_isotope_label(mol):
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

    norm_cache: list[tuple[str | None, str, str]] = [(None, "", "")] * n_cand
    norm_done: list[bool] = [False] * n_cand

    def get_norm_and_iks(idx: int) -> tuple[str | None, str, str]:
        if not norm_done[idx]:
            gs = simulable_smiles(f_smis[idx], adduct="[M+H]+")
            rik = tik = ""
            if gs is not None:
                m2 = Chem.MolFromSmiles(gs)
                if m2 is None or Chem.GetFormalCharge(m2) != 0 or V3.has_isotope_label(m2):
                    gs = None
                else:
                    rik = Chem.MolToInchiKey(m2)[:14]
                    tik = V3.tautomer_canonical_ik14(m2)
                    if not rik or rik in excluded or (tik and tik in excluded):
                        gs = None
            norm_cache[idx] = (gs, rik, tik)
            norm_done[idx] = True
        return norm_cache[idx]

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    for pos_mk, pos_ik14, pos_tik14, pos_gs, split, default_ann in mols:
        pos_mol = Chem.MolFromSmiles(pos_gs) if pos_gs else None
        if pos_mol is None:
            continue
        pos_rdkit_ik = Chem.MolToInchiKey(pos_mol)[:14]
        self_blocks = {pos_mk[:14], pos_ik14[:14], pos_tik14[:14], pos_rdkit_ik} - {""}
        pos_is_ann = key_to_ann.get(pos_mk[:14], key_to_ann.get(pos_ik14[:14], default_ann))

        pos_fp = gen.GetFingerprint(pos_mol)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(pos_fp, f_fps), dtype=np.float64)

        picked_gs: set[str] = {pos_gs}
        picked_idx: set[int] = set()

        def try_accept(idx: int) -> tuple[str, str, str] | None:
            if idx in picked_idx or f_keys[idx] in self_blocks:
                return None
            rgs, rik, tik = get_norm_and_iks(idx)
            if (
                rgs is None
                or rgs in picked_gs
                or not rik
                or rik in self_blocks
                or rik in excluded
                or (tik and (tik in self_blocks or tik in excluded))
            ):
                return None
            picked_idx.add(idx)
            picked_gs.add(rgs)
            return rgs, rik, tik

        if split == "val":
            order = np.lexsort((f_keys_arr, -sims))
            added_v = 0
            for idx_raw in order:
                idx = int(idx_raw)
                acc = try_accept(idx)
                if acc is None:
                    continue
                rgs, rik, tik = acc
                added_v += 1
                val_rows.append({
                    "molecule_key": pos_mk,
                    "rival_key": f_keys[idx],
                    "rival_inchikey14": rik,
                    "rival_tautomer_ik14": tik,
                    "rival_glacier_smiles": rgs,
                    "rival_formula": formula,
                    "rival_heavy_atoms": f_heavy[idx],
                    "rival_annotated": f_ann[idx],
                    "same_class": bool(f_ann[idx] == pos_is_ann),
                    "rank": added_v,
                    "tanimoto": float(sims[idx]),
                })
                if added_v >= val_hard_k:
                    break
        else:
            same_cls = f_ann_arr == pos_is_ann
            hard_picked: list[tuple[int, str, str, str]] = []
            hard_order = np.lexsort((f_keys_arr, -sims, (~same_cls).astype(np.int8)))
            for idx_raw in hard_order:
                idx = int(idx_raw)
                acc = try_accept(idx)
                if acc is None:
                    continue
                hard_picked.append((idx, acc[0], acc[1], acc[2]))
                if len(hard_picked) >= train_hard_k:
                    break

            div_picked: list[tuple[int, str, str, str]] = []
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
                div_picked.append((idx, acc[0], acc[1], acc[2]))
                if len(div_picked) >= train_diverse_k:
                    break

            rank_i = 0
            for slot_type, grp in (("hard", hard_picked), ("diverse", div_picked)):
                for idx, rgs, rik, tik in grp:
                    rank_i += 1
                    train_rows.append({
                        "molecule_key": pos_mk,
                        "rival_key": f_keys[idx],
                        "rival_inchikey14": rik,
                        "rival_tautomer_ik14": tik,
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


def _init_worker(index_dir: str, excluded_list: list[str], train_hard_k: int, train_diverse_k: int, val_hard_k: int) -> None:
    global _G_EXCLUDED, _G_INDEX_DIR, _G_TRAIN_HARD_K, _G_TRAIN_DIVERSE_K, _G_VAL_HARD_K, _WORKER_IX
    from pipeline.formula_to_isomer.lookup import Index

    _G_INDEX_DIR = Path(index_dir)
    _G_EXCLUDED = frozenset(excluded_list)
    _G_TRAIN_HARD_K = int(train_hard_k)
    _G_TRAIN_DIVERSE_K = int(train_diverse_k)
    _G_VAL_HARD_K = int(val_hard_k)
    _WORKER_IX = Index(_G_INDEX_DIR)


def _worker_chunk(tasks: list[tuple[str, int, list[tuple[str, str, str, str, str, bool]]]]) -> tuple[list[dict], list[dict]]:
    from pipeline.isomer_rank.score import ANNOTATION_FLAGS, annotated

    tr_all: list[dict] = []
    va_all: list[dict] = []
    for formula, fkey, mols in tasks:
        tbl = _WORKER_IX.entries(fkey)
        if tbl.num_rows == 0:
            continue
        cand_keys = tbl.column("key").to_pylist()
        cand_smis = tbl.column("smiles").to_pylist()
        cand_chg = tbl.column("charge").to_pylist() if "charge" in tbl.schema.names else [0] * tbl.num_rows
        ann = annotated({col: tbl.column(col).to_numpy(zero_copy_only=False) for col in ANNOTATION_FLAGS})
        tr_r, va_r = select_rivals_for_formula_v3(
            formula,
            mols,
            cand_keys,
            cand_smis,
            ann,
            cand_chg,
            _G_EXCLUDED,
            train_hard_k=_G_TRAIN_HARD_K,
            train_diverse_k=_G_TRAIN_DIVERSE_K,
            val_hard_k=_G_VAL_HARD_K,
        )
        tr_all.extend(tr_r)
        va_all.extend(va_r)
    return tr_all, va_all


def mine_polarity_rivals_v3(
    polarity: str,
    table_dir: Path,
    out_dir: Path,
    *,
    index_dir: Path = V3.ISOMER_INDEX,
    processes: int = 24,
    train_hard_k: int = 10,
    train_diverse_k: int = 6,
    val_hard_k: int = 30,
) -> dict:
    from pipeline.formula.rules import pack_keys, parse_formula

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        excluded, _, _ = V3.collect_all_v3_exclusions(polarity)
        cols = ["molecule_key", "inchikey14", "glacier_smiles", "glacier_formula", "split", "ingest_lib"]
        avail = set(pq.read_schema(table_dir / "spectra.parquet").names)
        if "tautomer_inchikey14" in avail:
            cols.append("tautomer_inchikey14")
        df = pd.read_parquet(table_dir / "spectra.parquet", columns=cols)
        if "tautomer_inchikey14" not in df.columns:
            df["tautomer_inchikey14"] = df["inchikey14"]

        mols_df = df.groupby("molecule_key", as_index=False).agg(
            inchikey14=("inchikey14", "first"),
            tautomer_inchikey14=("tautomer_inchikey14", "first"),
            glacier_smiles=("glacier_smiles", "first"),
            glacier_formula=("glacier_formula", "first"),
            split=("split", "first"),
            is_np=("ingest_lib", lambda s: bool(s.isin(V3.NP_LIBS).any())),
        )
        by_form: dict[str, list[tuple[str, str, str, str, str, bool]]] = {}
        for r in mols_df.itertuples(index=False):
            by_form.setdefault(str(r.glacier_formula), []).append((
                str(r.molecule_key),
                str(r.inchikey14),
                str(r.tautomer_inchikey14),
                str(r.glacier_smiles),
                str(r.split),
                bool(r.is_np),
            ))

        tasks = []
        for f, mlist in sorted(by_form.items()):
            f_counts = parse_formula(f)
            if f_counts is not None:
                try:
                    fk = int(pack_keys(f_counts)[0])
                except ValueError:
                    continue
                tasks.append((f, fk, mlist))
        V3.log(f"[v3 {polarity}] Mining rivals for {len(mols_df):,} molecules across {len(tasks):,} formulas...")

        tr_rows: list[dict] = []
        va_rows: list[dict] = []
        chunk = max(1, (len(tasks) + processes * 8 - 1) // (processes * 8))
        chunks = [tasks[i : i + chunk] for i in range(0, len(tasks), chunk)]
        if processes <= 1 or len(chunks) == 1:
            _init_worker(str(index_dir), sorted(excluded), train_hard_k, train_diverse_k, val_hard_k)
            for ch in chunks:
                t_p, v_p = _worker_chunk(ch)
                tr_rows.extend(t_p)
                va_rows.extend(v_p)
        else:
            with get_context("spawn").Pool(
                processes,
                initializer=_init_worker,
                initargs=(str(index_dir), sorted(excluded), train_hard_k, train_diverse_k, val_hard_k),
            ) as pool:
                for t_p, v_p in pool.imap_unordered(_worker_chunk, chunks, chunksize=1):
                    tr_rows.extend(t_p)
                    va_rows.extend(v_p)

        tr_df = pd.DataFrame(tr_rows)
        va_df = pd.DataFrame(va_rows)

        # Build deduplicated rival_pool.parquet keyed by rival_id
        pool_parts = []
        for rdf in (tr_df, va_df):
            if len(rdf):
                pool_parts.append(
                    rdf[["rival_key", "rival_inchikey14", "rival_tautomer_ik14", "rival_glacier_smiles", "rival_formula", "rival_heavy_atoms", "rival_annotated"]]
                    .rename(
                        columns={
                            "rival_key": "key",
                            "rival_inchikey14": "inchikey14",
                            "rival_tautomer_ik14": "tautomer_inchikey14",
                            "rival_glacier_smiles": "glacier_smiles",
                            "rival_formula": "formula",
                            "rival_heavy_atoms": "heavy_atoms",
                            "rival_annotated": "annotated",
                        }
                    )
                )
        if pool_parts:
            pool_df = pd.concat(pool_parts, ignore_index=True).drop_duplicates("glacier_smiles").reset_index(drop=True)
            pool_df.insert(0, "rival_id", np.arange(len(pool_df), dtype=np.int32))
            smi_to_id = dict(zip(pool_df["glacier_smiles"], pool_df["rival_id"]))
        else:
            pool_df = pd.DataFrame(columns=["rival_id", "key", "inchikey14", "tautomer_inchikey14", "glacier_smiles", "formula", "heavy_atoms", "annotated"])
            smi_to_id = {}

        if len(tr_df):
            tr_out = pd.DataFrame({
                "molecule_key": tr_df["molecule_key"].astype(str),
                "rival_id": tr_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
                "is_hard": (tr_df["slot_type"] == "hard").astype(bool),
                "slot_type": tr_df["slot_type"].astype(str),
                "same_class": tr_df["same_class"].astype(bool),
                "rank": tr_df["rank"].astype(np.int16),
                "tanimoto": tr_df["tanimoto"].astype(np.float32),
            })
        else:
            tr_out = pd.DataFrame(columns=["molecule_key", "rival_id", "is_hard", "slot_type", "same_class", "rank", "tanimoto"])

        if len(va_df):
            va_out = pd.DataFrame({
                "molecule_key": va_df["molecule_key"].astype(str),
                "rival_id": va_df["rival_glacier_smiles"].map(smi_to_id).astype(np.int32),
                "same_class": va_df["same_class"].astype(bool),
                "rank": va_df["rank"].astype(np.int16),
                "tanimoto": va_df["tanimoto"].astype(np.float32),
            })
        else:
            va_out = pd.DataFrame(columns=["molecule_key", "rival_id", "same_class", "rank", "tanimoto"])

        pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), out_dir / "rival_pool.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(tr_out, preserve_index=False), out_dir / "train_rivals.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(va_out, preserve_index=False), out_dir / "val_rivals.parquet", compression="zstd")

        audit = V3.audit_glacier_v3_leakage(table_dir, out_dir, polarity, recompute_rdkit_ik14=True)
        rec = {
            "polarity": polarity,
            "git_commit": V3.git_commit(),
            "train_hard_k": int(train_hard_k),
            "train_diverse_k": int(train_diverse_k),
            "val_hard_k": int(val_hard_k),
            "rival_pool_size": int(len(pool_df)),
            "train_rival_pairs": int(len(tr_out)),
            "train_mols_with_rivals": int(tr_out["molecule_key"].nunique()) if len(tr_out) else 0,
            "val_rival_pairs": int(len(va_out)),
            "val_mols_with_rivals": int(va_out["molecule_key"].nunique()) if len(va_out) else 0,
            "zero_leakage_audit": audit,
            "seconds": round(time.time() - t0, 1),
        }
        V3.write_json(rec, out_dir / "mine_record.json")
        V3.log(
            f"[v3 {polarity}] Rival mining DONE in {rec['seconds']}s: pool={rec['rival_pool_size']:,}, "
            f"train_mols={rec['train_mols_with_rivals']:,}, audit={audit}"
        )
        return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Mine zero-leakage rivals for GLACIER v3.")
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="both")
    ap.add_argument("--pos-table", default=str(V3.POS_TABLE_DIR))
    ap.add_argument("--neg-table", default=str(V3.NEG_TABLE_DIR))
    ap.add_argument("--pos-out", default=str(V3.POS_RIVALS_DIR))
    ap.add_argument("--neg-out", default=str(V3.NEG_RIVALS_DIR))
    ap.add_argument("--index", default=str(V3.ISOMER_INDEX))
    ap.add_argument("--processes", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--train-hard-k", type=int, default=10)
    ap.add_argument("--train-diverse-k", type=int, default=6)
    ap.add_argument("--val-hard-k", type=int, default=30)
    args = ap.parse_args(argv)

    if args.polarity in ("positive", "both"):
        mine_polarity_rivals_v3(
            "positive",
            Path(args.pos_table),
            Path(args.pos_out),
            index_dir=Path(args.index),
            processes=args.processes,
            train_hard_k=args.train_hard_k,
            train_diverse_k=args.train_diverse_k,
            val_hard_k=args.val_hard_k,
        )
    if args.polarity in ("negative", "both"):
        mine_polarity_rivals_v3(
            "negative",
            Path(args.neg_table),
            Path(args.neg_out),
            index_dir=Path(args.index),
            processes=args.processes,
            train_hard_k=args.train_hard_k,
            train_diverse_k=args.train_diverse_k,
            val_hard_k=args.val_hard_k,
        )


if __name__ == "__main__":
    main()
