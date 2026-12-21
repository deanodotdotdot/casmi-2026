"""PG-03 Part 3: Same-Formula Close-Isomer Bit-Collision Audit (4,262 vs 6,144 bits).

Strictly dev04-only (fold in {'0','1','2','3','4'}, ZERO CASMI reads).
Deduplicates same-formula isomers by stereo-stripped canonical SMILES so every
evaluated pair consists of two distinct constitutional isomers sharing the same formula.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer
from pipeline.results.pregate_pg03_fp_ceiling import fp_features as FF

ALLOWED_DEV04_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
ALLOWED_FOLDS = frozenset({"0", "1", "2", "3", "4"})


def _featurize_chunk(smiles_chunk: list[str]) -> list[tuple[str, str | None, np.ndarray | None]]:
    out: list[tuple[str, str | None, np.ndarray | None]] = []
    for smi in smiles_chunk:
        mol = FF.mol_from_smiles_stereo_free(smi)
        if mol is None:
            out.append((smi, None, None))
            continue
        canon = FF.Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        fp = FF.compute_augmented_6144(mol)
        # Pack into 768 bytes (6144 / 8) for tiny IPC footprint
        packed = np.packbits(fp, bitorder="big")
        out.append((smi, canon, packed))
    return out


def _summarize_hamming(h: np.ndarray) -> dict[str, Any]:
    n = int(h.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "exact_collision_count": 0,
            "exact_collision_rate": 0.0,
            "hamming_le_2_count": 0,
            "hamming_le_2_rate": 0.0,
            "hamming_le_4_count": 0,
            "hamming_le_4_rate": 0.0,
            "mean_hamming": 0.0,
            "median_hamming": 0.0,
            "p10_hamming": 0.0,
        }
    c0 = int((h == 0).sum())
    c2 = int((h <= 2).sum())
    c4 = int((h <= 4).sum())
    return {
        "n_pairs": n,
        "exact_collision_count": c0,
        "exact_collision_rate": round(c0 / n, 6),
        "hamming_le_2_count": c2,
        "hamming_le_2_rate": round(c2 / n, 6),
        "hamming_le_4_count": c4,
        "hamming_le_4_rate": round(c4 / n, 6),
        "mean_hamming": round(float(h.mean()), 3),
        "median_hamming": round(float(np.median(h)), 3),
        "p10_hamming": round(float(np.percentile(h, 10)), 3),
    }


def _evaluate_pairs(
    pairs_a: np.ndarray,
    pairs_b: np.ndarray,
    fp_u64: np.ndarray,
    popcount_lut: np.ndarray,
) -> dict[str, Any]:
    """Compute Tanimoto_r2 and Hamming distances for 4262, 5286, 5798, and 6144 bit slices."""
    if len(pairs_a) == 0:
        return {}

    # Packed bytes view: (N_unique, 768) uint8 -> exact bit boundaries:
    # 0..4096 (bytes 0..512): Morgan-4096 r=2
    # 0..4262 (bytes 0..532 + top 6 bits of byte 532): Standard 4262
    # 4262..5286: Morgan-1024 r=3
    # 5286..5798: Torsion-512
    # 5798..6144: Explicit 346
    # Use unpacked uint8? No, bit-exact masked byte popcount is 10x faster and uses tiny RAM!
    # Even simpler: process in chunks of 50,000 pairs on unpacked or packed uint8!
    n = len(pairs_a)
    tani_r2 = np.empty(n, dtype=np.float32)
    h_4262 = np.empty(n, dtype=np.int32)
    h_r3 = np.empty(n, dtype=np.int32)
    h_tors = np.empty(n, dtype=np.int32)
    h_exp = np.empty(n, dtype=np.int32)

    # Pre-unpack per-slice? fp_u64 is actually (N_unique, 768) uint8 packed!
    # Wait: bit boundaries:
    # Morgan r2: bits [0, 4096) -> bytes [0, 512)
    # MACCS 166: bits [4096, 4262) -> 166 bits
    # Morgan r3: bits [4262, 5286) -> 1024 bits
    # Torsion 512: bits [5286, 5798) -> 512 bits
    # Explicit 346: bits [5798, 6144) -> 346 bits
    # Notice 4262 % 8 == 6, so unpacking in chunks of 4,096 pairs is super fast and 100% exact!
    chunk = 4096
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        ia = pairs_a[s:e]
        ib = pairs_b[s:e]
        ba = fp_u64[ia]  # (C, 768) uint8
        bb = fp_u64[ib]

        # Morgan-4096 r=2 Tanimoto directly from first 512 packed bytes
        inter = popcount_lut[ba[:, :512] & bb[:, :512]].sum(axis=1, dtype=np.int32)
        union = popcount_lut[ba[:, :512] | bb[:, :512]].sum(axis=1, dtype=np.int32)
        tani_r2[s:e] = np.where(union > 0, inter / np.maximum(union, 1), 1.0)

        # XOR packed bytes -> unpack bits for exact arbitrary-boundary slicing
        xor_bytes = ba ^ bb
        # First 512 bytes = Morgan r2 Hamming
        h_m2 = popcount_lut[xor_bytes[:, :512]].sum(axis=1, dtype=np.int32)
        # Remaining 256 bytes (bits 4096..6144) unpacked -> (C, 2048)
        tail = np.unpackbits(xor_bytes[:, 512:], axis=1, bitorder="big")
        h_maccs = tail[:, :166].sum(axis=1, dtype=np.int32)
        h_4262[s:e] = h_m2 + h_maccs
        h_r3[s:e] = tail[:, 166 : 166 + 1024].sum(axis=1, dtype=np.int32)
        h_tors[s:e] = tail[:, 166 + 1024 : 166 + 1024 + 512].sum(axis=1, dtype=np.int32)
        h_exp[s:e] = tail[:, 166 + 1024 + 512 :].sum(axis=1, dtype=np.int32)

    h_5286 = h_4262 + h_r3
    h_5798 = h_5286 + h_tors
    h_6144 = h_5798 + h_exp
    h_4262_exp = h_4262 + h_exp

    res: dict[str, Any] = {}
    for label, thr in (("all_same_formula", 0.0), ("tanimoto_ge_0.50", 0.50), ("tanimoto_ge_0.70", 0.70), ("tanimoto_ge_0.85", 0.85)):
        mask = tani_r2 >= thr
        res[label] = {
            "n_pairs": int(mask.sum()),
            "bits_4262_standard": _summarize_hamming(h_4262[mask]),
            "bits_5286_plus_r3": _summarize_hamming(h_5286[mask]),
            "bits_5798_plus_r3_tors": _summarize_hamming(h_5798[mask]),
            "bits_4608_plus_explicit": _summarize_hamming(h_4262_exp[mask]),
            "bits_6144_augmented": _summarize_hamming(h_6144[mask]),
        }
    return res


def run_bit_collision_audit(processes: int = 5) -> dict[str, Any]:
    t0 = time.perf_counter()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    # Strict dev04 filter (ZERO CASMI, ZERO external_check)
    mols_df = mols_df[
        mols_df["is_dev04"]
        & mols_df["dataset"].isin(ALLOWED_DEV04_DATASETS)
        & mols_df["fold"].astype(str).isin(ALLOWED_FOLDS)
    ].copy()
    assert not any("casmi" in str(d).lower() for d in mols_df["dataset"].unique())

    base = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "in_shortlist", "is_answer"],
    ).to_pandas()
    valid_mols = set(zip(mols_df["dataset"], mols_df["molecule_id"]))
    base = base[base.set_index(["dataset", "molecule_id"]).index.isin(valid_mols)].copy()

    # Keep only same-formula candidates matching the molecule's answer formula
    ans_rows = base[base["is_answer"]].drop_duplicates(["dataset", "molecule_id"])
    ans_fmap = dict(zip(zip(ans_rows["dataset"], ans_rows["molecule_id"]), ans_rows["formula_key"]))
    base["ans_fkey"] = [ans_fmap.get(k, 0) for k in zip(base["dataset"], base["molecule_id"])]
    same_f = base[(base["ans_fkey"] > 0) & (base["formula_key"] == base["ans_fkey"])].copy()

    # Check CHO flag on answers
    # A molecule is CHO if its answer SMILES contains only C, H, O
    ans_cho_map: dict[tuple[str, str], bool] = {}
    for row in ans_rows.itertuples(index=False):
        mol = FF.mol_from_smiles_stereo_free(row.smiles)
        is_cho = bool(mol is not None and all(a.GetAtomicNum() in (1, 6, 8) for a in mol.GetAtoms()))
        ans_cho_map[(row.dataset, row.molecule_id)] = is_cho

    uniq_smiles = sorted(same_f["smiles"].dropna().unique().tolist())
    print(f"[bit_collision] dev04 molecules={len(mols_df)}, same-formula rows={len(same_f)}, unique SMILES={len(uniq_smiles)}", flush=True)

    chunk_size = max(256, (len(uniq_smiles) + processes * 4 - 1) // (processes * 4))
    chunks = [uniq_smiles[i : i + chunk_size] for i in range(0, len(uniq_smiles), chunk_size)]
    smi_to_canon: dict[str, str] = {}
    canon_to_idx: dict[str, int] = {}
    packed_list: list[np.ndarray] = []

    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=get_context("spawn"),
        initializer=mp_worker_initializer,
    ) as ex:
        for res_chunk in ex.map(_featurize_chunk, chunks):
            for smi, canon, packed in res_chunk:
                if canon is None or packed is None:
                    continue
                smi_to_canon[smi] = canon
                if canon not in canon_to_idx:
                    canon_to_idx[canon] = len(packed_list)
                    packed_list.append(packed)

    fp_packed = np.stack(packed_list, axis=0)  # (N_canon, 768) uint8
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    print(f"[bit_collision] featurized {len(packed_list)} unique stereo-free constitutional structures in {time.perf_counter() - t0:.1f}s", flush=True)

    # Map rows to canonical stereo-free idx
    same_f["canon"] = same_f["smiles"].map(smi_to_canon)
    same_f = same_f[same_f["canon"].notna()].copy()
    same_f["cidx"] = same_f["canon"].map(canon_to_idx).astype(np.int32)

    mol_meta = mols_df.set_index(["dataset", "molecule_id"])
    pubchem_only_map = mol_meta["pubchem_only"].to_dict()

    # Build Answer vs Same-Formula Competitor pairs (deduplicated by cidx per molecule)
    slice_pairs_ans: dict[str, tuple[list[int], list[int]]] = {
        "all_dev04": ([], []),
        "enveda_0_4": ([], []),
        "timsbench": ([], []),
        "np_0_4": ([], []),
        "np_cho": ([], []),
        "gnps_0_4": ([], []),
    }
    sl_pairs_a: list[int] = []
    sl_pairs_b: list[int] = []

    for (ds, mid), grp in same_f.groupby(["dataset", "molecule_id"], sort=False):
        ans_sub = grp[grp["is_answer"]]
        if len(ans_sub) == 0:
            continue
        ans_cidx = int(ans_sub["cidx"].iloc[0])
        comp_cidxs = [int(c) for c in grp["cidx"].unique() if int(c) != ans_cidx]
        if not comp_cidxs:
            continue

        is_np = (ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")) and (not bool(pubchem_only_map.get((ds, mid), False)))
        is_cho = bool(ans_cho_map.get((ds, mid), False))

        targets = ["all_dev04"]
        if ds == "enveda_natural_products":
            targets.append("enveda_0_4")
        elif ds == "timsbench_plant_standards":
            targets.append("timsbench")
        elif ds == "gnps_timstof_stress":
            targets.append("gnps_0_4")
        if is_np:
            targets.append("np_0_4")
            if is_cho:
                targets.append("np_cho")

        for t in targets:
            pa, pb = slice_pairs_ans[t]
            pa.extend([ans_cidx] * len(comp_cidxs))
            pb.extend(comp_cidxs)

        # Shortlist top-25 all-pairs (distinct constitutional isomers)
        sl_cidxs = grp[grp["in_shortlist"]]["cidx"].drop_duplicates().to_numpy(dtype=np.int32)[:25]
        m_sl = len(sl_cidxs)
        if m_sl >= 2:
            ii, jj = np.triu_indices(m_sl, k=1)
            sl_pairs_a.extend(sl_cidxs[ii].tolist())
            sl_pairs_b.extend(sl_cidxs[jj].tolist())

    ans_results: dict[str, Any] = {}
    for sl_name, (pa, pb) in slice_pairs_ans.items():
        ans_results[sl_name] = _evaluate_pairs(
            np.asarray(pa, dtype=np.int32),
            np.asarray(pb, dtype=np.int32),
            fp_packed,
            popcount_lut,
        )

    shortlist_results = _evaluate_pairs(
        np.asarray(sl_pairs_a, dtype=np.int32),
        np.asarray(sl_pairs_b, dtype=np.int32),
        fp_packed,
        popcount_lut,
    )

    report = {
        "schema_version": "pg03_bit_collision_audit/v1",
        "casmi_files_read": 0,
        "dev04_datasets": list(ALLOWED_DEV04_DATASETS),
        "unique_stereo_free_structures": int(len(packed_list)),
        "bit_layout": {
            "standard_4262": "Morgan-4096 (r=2, no stereo) + MACCS-166 (bits 1..166)",
            "augmented_6144": "standard_4262 + Morgan-1024 (r=3) + TopologicalTorsion-512 + 346 explicit ring/FG/het-dist count bits",
        },
        "answer_vs_same_formula_competitors": ans_results,
        "shortlist_top25_all_pairs": shortlist_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = ROOT / "pipeline/results/pregate_pg03_fp_ceiling/bit_collision_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[bit_collision] wrote {out_path} in {report['elapsed_seconds']}s", flush=True)
    return report


if __name__ == "__main__":
    run_bit_collision_audit(processes=5)
