"""Anti-leakage sets for the Track Y2 derivative corpus.

A corpus molecule (parent or child) is excluded when any of these holds:
  1. its IK14 (plain RDKit InChIKey[:14] or the competition key) is in the standard ban list
     (`mmp_edit_gen.collect_banned_keys()`: final_slice_t1 + frozen excludes + every dev fold 0-4 answer, 15,330 keys),
  2. its IK14 is a protected key (`identity.load_protected`, the 579 final_slice_t1 keys; also inside 1),
  3. its IK14 is one of the MA-0B identity exclusions (`w13_ma0b_excluded_mol_idx.json`, 1,311 W13-pack rows, mapped
     to IK14 through the W13 unified pack's molecule table),
  4. its Morgan-2048 Tanimoto to ANY evaluation molecule is >= 0.72. The evaluation molecules are every dev04 answer
     of the four dev datasets (folds 0-4) plus the boardsim_ac dev_2_3 / Enveda / TIMS Bench query set: the
     11,225 fingerprints of the Neural Editor pair pack (`eval_fp2048.npy`, read-only), rebuilt here independently,
     5. or to any molecule of that pair pack's validation split (its validation clusters), so a model trained on this
     corpus together with the pair pack keeps the pack's validation split clean.

Reads: the dev04 cube's truth keys (inside collect_banned_keys), the combined population with a read-time fold 0-4
predicate, the four dev datasets' answer tables with read-time case-ID predicates, and the peer's board manifest with
the predicates `is_dev04 AND fold in 0-4 AND (board_split == dev_2_3 OR dataset in {Enveda, TIMS Bench})`. No
external-check dataset is named or opened; no sealed_1_3 row is selected.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C

ROOT = Path(__file__).resolve().parents[2]
MA0B_JSON = ROOT / "pipeline" / "subformula_ranker" / "w13_ma0b_excluded_mol_idx.json"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

DEV_FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")
ENVEDA = "enveda_natural_products"
TIMSBENCH = "timsbench_plant_standards"
DEV_DATASETS: tuple[str, ...] = (ENVEDA, TIMSBENCH, "public_natural_products", "gnps_timstof_stress")
BOARD_COLUMNS = ("dataset", "molecule_id", "fold", "is_dev04", "board_split", "primary_smiles", "in_primary_pool")


def assert_dev_dataset(ds: str) -> None:
    """Refuse every dataset outside the four dev datasets (this refuses every external-check name)."""
    from pipeline.evaluation import boardsim_ac_data as BAD

    BAD.assert_no_casmi([ds])
    if ds not in DEV_DATASETS:
        raise ValueError(f"dataset {ds!r} is not one of the four dev datasets")


def ma0b_ik14() -> tuple[frozenset[str], dict[str, int]]:
    """IK14s of the 1,311 MA-0B W13-pack rows (read with a read-time mol_idx predicate)."""
    ma0b = json.loads(MA0B_JSON.read_text())
    if ma0b.get("schema_version") != "w13_ma0b_excluded_mol_idx/v1":
        raise ValueError("unexpected MA-0B exclusion schema")
    idx = sorted({int(x) for x in ma0b["mol_idx"]} | {int(x) for x in ma0b.get("banned_group_mol_idx", [])})
    t = pq.read_table(C.W13_PACK_MOLS_PQ, columns=["mol_idx", "ik14"], filters=[("mol_idx", "in", idx)]).to_pandas()
    keys = frozenset(C.ik14(k) for k in t["ik14"].astype(str) if k)
    return keys, {"ma0b_mol_idx": len(idx), "ma0b_rows_found": int(len(t)), "ma0b_ik14": len(keys)}


def ban_sets() -> dict[str, Any]:
    """The standard ban list (15,330 keys), the protected keys and the MA-0B IK14s, all as IK14 sets."""
    from pipeline.evaluation import identity as ID
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    banned, stats = MEG.collect_banned_keys()
    prot = ID.load_protected(FROZEN_DIR)
    ma0b, ma0b_stats = ma0b_ik14()
    banned_ik14 = frozenset(C.ik14(k) for k in banned)
    protected_ik14 = frozenset(C.ik14(k) for k in prot["keys"])
    all_ik14 = banned_ik14 | protected_ik14 | ma0b
    return {
        "banned_ik14": banned_ik14,
        "protected_ik14": protected_ik14,
        "ma0b_ik14": ma0b,
        "all_ik14": all_ik14,
        "stats": {**stats, "protected_keys": int(prot["n_keys"]), **ma0b_stats,
                  "banned_ik14": len(banned_ik14), "all_excluded_ik14": len(all_ik14)},
    }


# ----------------------------------------------------------------------------------------------- evaluation molecules


def read_board_queries(path: Path = C.PEER_BOARD_MANIFEST) -> pd.DataFrame:
    """The boardsim_ac dev_2_3 rows of folds 0-4, selected by a read-time predicate (`board_split == dev_2_3`), so no
    sealed_1_3 row is ever read. Kept: the primary pool plus every Enveda / TIMS Bench row. (Enveda and TIMS Bench
    molecules in other splits are still covered: they are dev04 answers, read from the answer tables.)"""
    t = pq.read_table(path, columns=list(BOARD_COLUMNS), filters=[
        ("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("board_split", "==", "dev_2_3"),
    ]).to_pandas()
    assert t["is_dev04"].astype(bool).all() and t["fold"].astype(str).isin(DEV_FOLDS).all()
    assert (t["board_split"] == "dev_2_3").all()
    for ds in t["dataset"].astype(str).unique().tolist():
        assert_dev_dataset(ds)
    keep = t["in_primary_pool"].astype(bool) | t["dataset"].isin([ENVEDA, TIMSBENCH])
    return t[keep].reset_index(drop=True)


def eval_molecules() -> pd.DataFrame:
    """Every evaluation molecule whose congeners must stay out of the corpus (same definition as the pair pack's
    `leakage.eval_molecules`): dev04 answers of the four dev datasets, plus the board query set; unique SMILES."""
    from pipeline.evaluation import catalog as CAT

    comb = pq.read_table(CAT.combined_path(), columns=["case_ids", "fold"],
                         filters=[("fold", "in", list(DEV_FOLDS))]).to_pandas()
    assert comb["fold"].astype(str).isin(DEV_FOLDS).all()
    case_ids: set[str] = set()
    for cids in comb["case_ids"].tolist():
        if isinstance(cids, str):
            case_ids.update(x for x in cids.replace(";", ",").split(",") if x)
        else:
            case_ids.update(str(x) for x in list(cids))
    rows = []
    for ds in DEV_DATASETS:
        assert_dev_dataset(ds)
        a = pq.read_table(Path(CAT.entry(ds)["answers"]), columns=["case_id", "answer_smiles", "plain_ik14", "metric_key"],
                          filters=[("case_id", "in", sorted(case_ids))]).to_pandas()
        a["dataset"] = ds
        rows.append(a)
    ans = pd.concat(rows, ignore_index=True)
    out = pd.DataFrame({
        "source": "dev04_answer", "dataset": ans["dataset"], "molecule_id": ans["case_id"].astype(str),
        "smiles": ans["answer_smiles"].fillna("").astype(str),
    })
    q = read_board_queries()
    qd = pd.DataFrame({"source": "query_set", "dataset": q["dataset"].astype(str), "molecule_id": q["molecule_id"].astype(str),
                       "smiles": q["primary_smiles"].fillna("").astype(str)})
    out = pd.concat([out, qd], ignore_index=True)
    out = out[out["smiles"].str.len() > 0].drop_duplicates(["smiles"]).reset_index(drop=True)
    return out


def _row_multiset(fp: np.ndarray) -> dict[bytes, int]:
    out: dict[bytes, int] = {}
    for r in np.ascontiguousarray(fp, dtype=np.uint8):
        b = r.tobytes()
        out[b] = out.get(b, 0) + 1
    return out


def eval_fingerprints(n_workers: int = 4) -> tuple[np.ndarray, dict[str, Any]]:
    """The evaluation fingerprint set used for the T >= 0.72 filter: the union of the peer's 11,225-row
    `eval_fp2048.npy` (SHA-256 checked) and this module's independent rebuild, with the comparison recorded."""
    peer_path = C.PEER_PAIR_PACK / "eval_fp2048.npy"
    peer_sha = C.sha256_file(peer_path)
    if peer_sha != C.PEER_EVAL_FP_SHA256:
        raise ValueError(f"peer eval_fp2048.npy SHA-256 {peer_sha} != pinned {C.PEER_EVAL_FP_SHA256}")
    peer = np.load(peer_path, allow_pickle=False)
    if peer.shape != (C.PEER_EVAL_FP_ROWS, C.FP_BYTES) or peer.dtype != np.uint8:
        raise ValueError(f"peer eval_fp2048.npy has shape {peer.shape} / {peer.dtype}")
    ev = eval_molecules()
    mine = C.morgan2048_packed(ev["smiles"].tolist(), n_workers=n_workers)
    mine = mine[C.popcount_rows(mine) > 0]
    pm, mm = _row_multiset(peer), _row_multiset(mine)
    inter = sum(min(v, mm.get(k, 0)) for k, v in pm.items())
    union_rows = np.vstack([peer, mine]) if len(mine) else peer
    union = np.unique(union_rows, axis=0)
    info = {
        "peer_eval_fp_path": str(peer_path),
        "peer_eval_fp_sha256": peer_sha,
        "peer_rows": int(len(peer)),
        "rebuilt_molecules": int(len(ev)),
        "rebuilt_rows_nonempty": int(len(mine)),
        "rebuilt_by_source": {str(k): int(v) for k, v in ev["source"].value_counts().items()},
        "multiset_intersection_rows": int(inter),
        "exact_multiset_match": bool(pm == mm),
        "peer_unique_rows": int(len(pm)),
        "rebuilt_unique_rows": int(len(mm)),
        "union_unique_rows": int(len(union)),
    }
    return union, info


def pair_pack_validation_fingerprints() -> tuple[np.ndarray, dict[str, Any]]:
    """Fingerprints of every molecule (child or parent) of the pair pack's validation split (read-only)."""
    pairs = pq.read_table(C.PEER_PAIR_PACK / "pairs.parquet", columns=["child", "parent", "split"],
                          filters=[("split", "==", "val")]).to_pandas()
    mols = np.unique(np.r_[pairs["child"].to_numpy(np.int64), pairs["parent"].to_numpy(np.int64)])
    fp = np.load(C.PEER_PAIR_PACK / "fp2048.npy", mmap_mode="r", allow_pickle=False)
    out = np.ascontiguousarray(fp[mols])
    out = np.unique(out[C.popcount_rows(out) > 0], axis=0)
    return out, {"val_pairs": int(len(pairs)), "val_molecules": int(len(mols)), "val_unique_fp_rows": int(len(out))}
