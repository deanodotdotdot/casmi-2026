"""Build the Bioactive-898k parent structure store (`bioactive_898k_parents.parquet`).

Reads ONLY the permitted public pool (`/home/dean/mass-spec/build/pool/pool.parquet`,
ZERO NIST / CASMI / held-out reads) and selects all rows where any bioactive/natural-product
flag is true:
    in_coconut | in_pubchemlite | in_chebi | in_pathway | in_taxonomy
    | drugbank | hmdb | kegg | lipidmaps

Deduplicates by 14-char `ik14 = molecule_key[:14]`, computes `formula_key` (`uint64`, using
`pipeline.formula.rules.pack_keys` on neutral 10-element counts matching
`coconut_glacier_parents.parquet` bit-for-bit) and `exact_mass` (`float64`) across parallel
CPU workers, writes zstd-compressed `build/w17_bioactive_898k/bioactive_898k_parents.parquet`
plus `build/w17_bioactive_898k/bioactive_898k_parents.meta.json`, and verifies 0 mismatches
on 1,000 overlapping `ik14` rows against `coconut_glacier_parents.parquet`.

Usage:
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
        pipeline/results/w17_coconut_enz_r0/build_bioactive_898k_parents.py --workers 16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula import rules  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

POOL_PARQUET = Path("/home/dean/mass-spec/build/pool/pool.parquet")
COCONUT_PARQUET = INPUTS / "w12_coconut_glacier_parents/coconut_glacier_parents.parquet"
OUT_DIR = OUT / "w17_bioactive_898k"
OUT_PARQUET = OUT_DIR / "bioactive_898k_parents.parquet"
OUT_META = OUT_DIR / "bioactive_898k_parents.meta.json"

BIOACTIVE_FLAGS: tuple[str, ...] = (
    "in_coconut",
    "in_pubchemlite",
    "in_chebi",
    "in_pathway",
    "in_taxonomy",
    "drugbank",
    "hmdb",
    "kegg",
    "lipidmaps",
)

_Z_TO_IDX: dict[int, int] = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}
_KEY_MAX = rules.KEY_MAX
_KEY_SHIFTS = rules.KEY_SHIFTS
_MASSES = rules.MASSES


def _compute_chunk(
    chunk: tuple[list[str], list[str]],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, dict[str, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    iks, smis = chunk
    out_ik: list[str] = []
    out_smi: list[str] = []
    out_fk: list[int] = []
    out_em: list[float] = []
    stats = {
        "n_in": len(iks),
        "n_multi_or_empty": 0,
        "n_bad_mol": 0,
        "n_bad_elements_or_overflow": 0,
        "n_invalid_formula": 0,
    }

    z_to_idx = _Z_TO_IDX
    key_max = _KEY_MAX
    masses = _MASSES
    counts = np.zeros(10, dtype=np.int64)

    for ik, smi in zip(iks, smis):
        if not smi or "." in smi:
            stats["n_multi_or_empty"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            stats["n_bad_mol"] += 1
            continue
        counts.fill(0)
        q = 0
        ok = True
        for atom in mol.GetAtoms():
            idx = z_to_idx.get(atom.GetAtomicNum())
            if idx is None:
                ok = False
                break
            counts[idx] += 1
            counts[1] += atom.GetTotalNumHs()
            q += atom.GetFormalCharge()
        if not ok:
            stats["n_bad_elements_or_overflow"] += 1
            continue
        counts[1] -= q
        if counts[1] < 0 or bool((counts > key_max).any()):
            stats["n_bad_elements_or_overflow"] += 1
            continue
        c2 = counts.reshape(1, 10)
        if not bool(rules.valid(c2)[0]):
            stats["n_invalid_formula"] += 1
            continue
        fk = int(rules.pack_keys(c2)[0])
        em = float(counts.astype(np.float64) @ masses)
        out_ik.append(ik)
        out_smi.append(smi)
        out_fk.append(fk)
        out_em.append(em)

    return (
        out_ik,
        out_smi,
        np.asarray(out_fk, dtype=np.uint64),
        np.asarray(out_em, dtype=np.float64),
        stats,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _verify_against_coconut(
    ik14_col: list[str],
    fk_col: np.ndarray,
    em_col: np.ndarray,
    *,
    coconut_path: Path,
    sample_n: int = 1000,
) -> dict[str, Any]:
    if not coconut_path.is_file():
        raise FileNotFoundError(f"Missing COCONUT reference store for verification: {coconut_path}")

    bio_map = {ik: (int(fk), float(em)) for ik, fk, em in zip(ik14_col, fk_col.tolist(), em_col.tolist())}
    coco_tbl = pq.read_table(coconut_path, columns=["ik14", "formula_key", "exact_mass"])
    c_iks = coco_tbl.column("ik14").to_pylist()
    c_fks = coco_tbl.column("formula_key").to_numpy(zero_copy_only=False)
    c_ems = coco_tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    coco_unique: dict[str, tuple[int, float]] = {}
    for ik, fk, em in zip(c_iks, c_fks.tolist(), c_ems.tolist()):
        if ik not in coco_unique:
            coco_unique[ik] = (int(fk), float(em))

    overlap_iks = sorted(ik for ik in coco_unique if ik in bio_map)
    if len(overlap_iks) < sample_n:
        raise RuntimeError(f"Expected >= {sample_n} overlapping ik14 rows with COCONUT, got {len(overlap_iks)}")

    # Deterministic strided sample across sorted overlapping ik14s (plus full-overlap check!).
    stride = max(1, len(overlap_iks) // sample_n)
    sampled = overlap_iks[::stride][:sample_n]
    sample_mismatches = 0
    sample_max_em_diff = 0.0
    for ik in sampled:
        bfk, bem = bio_map[ik]
        cfk, cem = coco_unique[ik]
        if bfk != cfk:
            sample_mismatches += 1
        sample_max_em_diff = max(sample_max_em_diff, abs(bem - cem))

    full_mismatches = 0
    for ik in overlap_iks:
        if bio_map[ik][0] != coco_unique[ik][0]:
            full_mismatches += 1

    if sample_mismatches != 0:
        raise AssertionError(
            f"formula_key mismatch against coconut_glacier_parents.parquet: "
            f"{sample_mismatches}/{len(sampled)} sampled mismatches!"
        )
    if full_mismatches != 0:
        raise AssertionError(
            f"formula_key mismatch against coconut_glacier_parents.parquet: "
            f"{full_mismatches}/{len(overlap_iks)} total overlap mismatches!"
        )

    return {
        "n_coconut_unique_ik14": len(coco_unique),
        "n_overlap_ik14": len(overlap_iks),
        "n_extra_non_coconut_ik14": len(bio_map) - len(overlap_iks),
        "sample_checked": len(sampled),
        "sample_formula_key_mismatches": sample_mismatches,
        "full_overlap_formula_key_mismatches": full_mismatches,
        "sample_max_exact_mass_abs_diff": round(sample_max_em_diff, 9),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build bioactive_898k_parents.parquet from public pool.parquet.")
    ap.add_argument("--pool", type=Path, default=POOL_PARQUET)
    ap.add_argument("--coconut", type=Path, default=COCONUT_PARQUET)
    ap.add_argument("--out", type=Path, default=OUT_PARQUET)
    ap.add_argument("--meta", type=Path, default=OUT_META)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=20000)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if not args.pool.is_file():
        raise FileNotFoundError(f"Missing public pool parquet: {args.pool}")

    # 1. Stream-filter pool.parquet on the 9 permitted public bioactive flags and deduplicate by ik14.
    pf = pq.ParquetFile(str(args.pool))
    read_cols = ["molecule_key", "smiles", *BIOACTIVE_FLAGS]
    seen_ik14: set[str] = set()
    raw_iks: list[str] = []
    raw_smis: list[str] = []
    n_pool_rows = int(pf.metadata.num_rows)
    n_flag_matched = 0
    n_dup_ik14 = 0

    for batch in pf.iter_batches(batch_size=1_000_000, columns=read_cols):
        mask = pc.fill_null(batch.column(2), False)
        for j in range(3, len(read_cols)):
            mask = pc.or_(mask, pc.fill_null(batch.column(j), False))
        sub_k = batch.column(0).filter(mask)
        if len(sub_k) == 0:
            continue
        sub_s = batch.column(1).filter(mask)
        n_flag_matched += len(sub_k)
        for k, s in zip(sub_k.to_pylist(), sub_s.to_pylist()):
            if not k or not s:
                continue
            ik = str(k).strip()[:14]
            if len(ik) < 14:
                continue
            if ik in seen_ik14:
                n_dup_ik14 += 1
                continue
            seen_ik14.add(ik)
            raw_iks.append(ik)
            raw_smis.append(str(s))

    t_scan = time.perf_counter() - t0
    print(
        f"[1/4] Scanned {n_pool_rows:,} pool rows in {t_scan:.2f}s -> "
        f"matched={n_flag_matched:,}, unique_ik14={len(raw_iks):,} (dups={n_dup_ik14:,})",
        flush=True,
    )

    # 2. Compute neutral formula_key (uint64) and exact_mass (float64) across parallel workers.
    t1 = time.perf_counter()
    cs = max(1000, int(args.chunk_size))
    chunks = [(raw_iks[i : i + cs], raw_smis[i : i + cs]) for i in range(0, len(raw_iks), cs)]
    del raw_iks, raw_smis, seen_ik14

    all_ik: list[str] = []
    all_smi: list[str] = []
    all_fk: list[np.ndarray] = []
    all_em: list[np.ndarray] = []
    agg_stats: dict[str, int] = {
        "n_in": 0,
        "n_multi_or_empty": 0,
        "n_bad_mol": 0,
        "n_bad_elements_or_overflow": 0,
        "n_invalid_formula": 0,
    }

    n_workers = max(1, int(args.workers))
    if n_workers == 1:
        results = [_compute_chunk(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
            results = list(ex.map(_compute_chunk, chunks))

    for ik_c, smi_c, fk_c, em_c, st in results:
        all_ik.extend(ik_c)
        all_smi.extend(smi_c)
        all_fk.append(fk_c)
        all_em.append(em_c)
        for k, v in st.items():
            agg_stats[k] += int(v)

    fk_arr = np.concatenate(all_fk) if all_fk else np.zeros(0, dtype=np.uint64)
    em_arr = np.concatenate(all_em) if all_em else np.zeros(0, dtype=np.float64)

    # Deterministic sort by ik14
    order = np.argsort(np.asarray(all_ik, dtype=object), kind="mergesort")
    sorted_ik = [all_ik[int(i)] for i in order]
    sorted_smi = [all_smi[int(i)] for i in order]
    sorted_fk = np.ascontiguousarray(fk_arr[order], dtype=np.uint64)
    sorted_em = np.ascontiguousarray(em_arr[order], dtype=np.float64)
    t_rdkit = time.perf_counter() - t1
    print(
        f"[2/4] Computed formula_key + exact_mass for {len(sorted_ik):,} valid rows in {t_rdkit:.2f}s "
        f"(workers={n_workers}, stats={agg_stats})",
        flush=True,
    )

    # 3. Verify bit-exact formula_key agreement against coconut_glacier_parents.parquet.
    t2 = time.perf_counter()
    verify = _verify_against_coconut(sorted_ik, sorted_fk, sorted_em, coconut_path=args.coconut, sample_n=1000)
    t_ver = time.perf_counter() - t2
    print(
        f"[3/4] Verified against COCONUT in {t_ver:.2f}s: "
        f"overlap={verify['n_overlap_ik14']:,}, extra_non_coconut={verify['n_extra_non_coconut_ik14']:,}, "
        f"sample_mismatches={verify['sample_formula_key_mismatches']}/{verify['sample_checked']}, "
        f"full_mismatches={verify['full_overlap_formula_key_mismatches']}/{verify['n_overlap_ik14']}, "
        f"max_mass_diff={verify['sample_max_exact_mass_abs_diff']}",
        flush=True,
    )

    # 4. Write zstd-compressed parquet + metadata JSON.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("ik14", pa.string()),
            ("smiles", pa.string()),
            ("formula_key", pa.uint64()),
            ("exact_mass", pa.float64()),
        ]
    )
    tbl = pa.table(
        {
            "ik14": pa.array(sorted_ik, type=pa.string()),
            "smiles": pa.array(sorted_smi, type=pa.string()),
            "formula_key": pa.array(sorted_fk, type=pa.uint64()),
            "exact_mass": pa.array(sorted_em, type=pa.float64()),
        },
        schema=schema,
    )
    pq.write_table(tbl, args.out, compression="zstd", compression_level=9)
    size_bytes = args.out.stat().st_size
    size_mb = round(size_bytes / (1024.0 * 1024.0), 3)
    digest = _sha256_file(args.out)
    n_unique_fk = int(len(np.unique(sorted_fk)))
    total_s = round(time.perf_counter() - t0, 2)

    meta: dict[str, Any] = {
        "schema": "w17_bioactive_898k_parents/v1",
        "source_pool": str(args.pool),
        "flags": list(BIOACTIVE_FLAGS),
        "output_path": str(args.out),
        "n_rows": len(sorted_ik),
        "n_unique_formulas": n_unique_fk,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "sha256": digest,
        "compression": "zstd-9",
        "columns": ["ik14", "smiles", "formula_key", "exact_mass"],
        "formula_key_layout": rules.KEY_LAYOUT,
        "scan_stats": {
            "n_pool_rows": n_pool_rows,
            "n_flag_matched": n_flag_matched,
            "n_dup_ik14": n_dup_ik14,
        },
        "rdkit_stats": agg_stats,
        "coconut_verification": verify,
        "timing_s": {
            "scan": round(t_scan, 2),
            "rdkit": round(t_rdkit, 2),
            "verify": round(t_ver, 2),
            "total": total_s,
        },
    }
    args.meta.write_text(json.dumps(meta, indent=1) + "\n")
    print(
        f"[4/4] Wrote {args.out}\n"
        f"      rows={len(sorted_ik):,} | unique_formulas={n_unique_fk:,} | "
        f"size={size_mb:.3f} MB ({size_bytes:,} bytes) | sha256={digest} | total={total_s:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
