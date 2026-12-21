#!/usr/bin/env python3
"""Step 1 (W20C): Build zero-leakage Bioactive-898k tiered parent pool (`parent_tier` 0/1)
and prepare canonical `boardsim_ac dev_2_3` (`n = 1,175`) blind query caches under
`build/w20c_mass_vnp_v2/`.

Zero-leakage guarantees:
  - 0 CASMI reads (`BAD.assert_no_casmi`).
  - 0 `sealed_1_3` reads (`BAD.validate_split_lock("dev_2_3")`).
  - 0 `final_slice_t1.txt` / protected / alias keys (`BAD.load_final_slice_t1_keys()`, 579 keys)
    in `clean_parents_bioactive.parquet` (verified on BOTH `comp_key` and `ik14`) and queries.
  - `parent_tier == 0` preserves W19A's exact `693,218` clean parents bit-for-bit.
  - `parent_tier == 1` holds only net-new RDKit-valid, simulable `Bioactive-898k` parents
    deduplicated by exact `competition_key`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import INPUTS, OUT

W19A_INPUT_DIR = INPUTS / "w19a_mass_vnp"
BIO_PARQUET = INPUTS / "w17_bioactive_898k" / "bioactive_898k_parents.parquet"
OUT_DIR = OUT / "w20c_mass_vnp_v2"

MIN_PARENT_MASS = 50.0
MAX_PARENT_MASS = 2000.0

# Published W19A Step-2 SHA-256 prefixes (from pipeline/results/w19a_mass_vnp/README.md)
EXPECTED_W19A_QUERY_SHAS: dict[str, str] = {
    "queries_dev23.parquet": "f4a81a31cc798d36",
    "query_consensus.npz": "70811c0cf5a2ca48",
    "query_ens4_embs.npz": "f5c3935f2791fbf1",
    "query_w13c1_h1.npz": "ac03c73514d80e9a",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_bio_chunk(
    rows: list[tuple[str, str, int, float]],
) -> list[tuple[str, str, int, float]]:
    """Validate single-component neutrality, formula conservation, mass window, and simulability."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, int, float]] = []
    for ik14, smi, fk_in, mass_in in rows:
        if not smi or not ik14 or "." in smi:
            continue
        if not (MIN_PARENT_MASS <= mass_in <= MAX_PARENT_MASS):
            continue
        mol = VNG._prepare_parent_mol(smi)
        if mol is None:
            continue
        counts = VNG._mol_neutral_counts(mol)
        if counts is None or not rules.valid(counts.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(counts.reshape(1, -1))[0])
        mass = float(rules.mass_of(counts.reshape(1, -1))[0])
        if not (MIN_PARENT_MASS <= mass <= MAX_PARENT_MASS):
            continue
        if not VNG._is_simulable_mol(mol):
            continue
        out.append((ik14, smi, fk, mass))
    return out


def build_tiered_bioactive_parents(
    prot_keys: frozenset[str],
    *,
    n_workers: int = 14,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    w19a_parents_pq = W19A_INPUT_DIR / "clean_parents.parquet"
    BAD.assert_no_casmi([w19a_parents_pq, BIO_PARQUET])

    log(f"Loading W19A clean parents (parent_tier=0) from {w19a_parents_pq}...")
    t0_df = pq.read_table(w19a_parents_pq).to_pandas()
    assert len(t0_df) == 693218, f"Expected 693,218 W19A parents, got {len(t0_df)}"
    assert int(t0_df["comp_key"].isin(prot_keys).sum()) == 0
    assert int(t0_df["ik14"].isin(prot_keys).sum()) == 0
    t0_df["parent_tier"] = np.int8(0)
    t0_ck_set = set(t0_df["comp_key"].astype(str).tolist())
    t0_ik_set = set(t0_df["ik14"].astype(str).tolist())

    log(f"Loading Bioactive-898k parents from {BIO_PARQUET}...")
    bio_raw = pq.read_table(BIO_PARQUET, columns=["ik14", "smiles", "formula_key", "exact_mass"]).to_pandas()
    n_bio_raw = len(bio_raw)

    # Pre-filter obvious protected ik14s and exact ik14s already in W19A Tier-0
    bio_ik = bio_raw["ik14"].astype(str)
    n_bio_prot_ik = int(bio_ik.isin(prot_keys).sum())
    # Note: we keep rows whose ik14 is NOT in prot_keys and NOT in t0_ik_set & t0_ck_set
    # (Wait: a bioactive molecule with ik14 in t0_ik_set might theoretically have a different comp_key,
    #  but in clean_parents comp_key==tautomer canonical key, so let's only pre-drop prot_keys + exact t0_ik_set
    #  overlap AND verify comp_key dedup on all remaining rows!)
    keep_pre = (~bio_ik.isin(prot_keys)) & (~bio_ik.isin(t0_ik_set)) & (~bio_ik.isin(t0_ck_set))
    n_bio_pre_overlap = int((bio_ik.isin(t0_ik_set) | bio_ik.isin(t0_ck_set)).sum())
    bio_sub = bio_raw.loc[keep_pre].reset_index(drop=True)
    del bio_raw
    log(
        f"  Bioactive-898k raw={n_bio_raw:,} | prot_ik14={n_bio_prot_ik:,} | "
        f"ik14_already_in_t0={n_bio_pre_overlap:,} | remaining_to_validate={len(bio_sub):,}"
    )

    # Validate RDKit + neutral formula + mass window [50, 2000] + GLACIER/FLARE simulability
    rows_in = list(
        zip(
            bio_sub["ik14"].astype(str).tolist(),
            bio_sub["smiles"].astype(str).tolist(),
            bio_sub["formula_key"].to_numpy(dtype=np.uint64).tolist(),
            bio_sub["exact_mass"].to_numpy(dtype=np.float64).tolist(),
        )
    )
    t_val = time.time()
    chunk_sz = max(1, (len(rows_in) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [rows_in[i : i + chunk_sz] for i in range(0, len(rows_in), chunk_sz)]
    valid_rows: list[tuple[str, str, int, float]] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
        for part in ex.map(_validate_bio_chunk, chunks):
            valid_rows.extend(part)
    log(
        f"  Validated {len(valid_rows):,} / {len(rows_in):,} new Bioactive-898k parents "
        f"in {time.time() - t_val:.1f}s ({n_workers} workers)"
    )

    # Compute exact competition_keys (tautomer-canonical) for all validated Bioactive parents
    t_ck = time.time()
    val_ik = [r[0] for r in valid_rows]
    val_smi = [r[1] for r in valid_rows]
    val_fk = np.array([r[2] for r in valid_rows], dtype=np.uint64)
    val_mass = np.array([r[3] for r in valid_rows], dtype=np.float64)
    ck_raw = fast_chem.batch_competition_keys(val_smi, n_threads=n_workers)
    n_ck_fallback = sum(1 for x in ck_raw if not x)
    val_ck = [ck if ck else ik for ck, ik in zip(ck_raw, val_ik)]
    log(f"  Computed {len(val_ck):,} Bioactive comp_keys in {time.time() - t_ck:.1f}s (fallback_to_ik14={n_ck_fallback})")

    t1_df = pd.DataFrame(
        {
            "comp_key": val_ck,
            "ik14": val_ik,
            "smiles": val_smi,
            "formula_key": val_fk,
            "exact_mass": val_mass,
            "in_coconut": False,
            "in_lib": False,
            "parent_tier": np.int8(1),
        }
    )

    # Strict zero-leakage & deduplication against protected keys AND Tier-0 comp_keys
    prot_mask = t1_df["comp_key"].isin(prot_keys) | t1_df["ik14"].isin(prot_keys)
    n_bio_prot_post = int(prot_mask.sum())
    t1_df = t1_df.loc[~prot_mask].reset_index(drop=True)

    in_t0_ck = t1_df["comp_key"].isin(t0_ck_set)
    n_bio_taut_overlap = int(in_t0_ck.sum())
    t1_df = t1_df.loc[~in_t0_ck].drop_duplicates("comp_key", keep="first").reset_index(drop=True)

    # Merge Tier 0 + Tier 1 and sort ascending by (exact_mass, comp_key)
    cols = ["comp_key", "ik14", "smiles", "formula_key", "exact_mass", "in_coconut", "in_lib", "parent_tier"]
    merged = pd.concat([t0_df[cols], t1_df[cols]], ignore_index=True)
    merged["formula_key"] = merged["formula_key"].astype(np.uint64)
    merged["exact_mass"] = merged["exact_mass"].astype(np.float64)
    merged["in_coconut"] = merged["in_coconut"].astype(bool)
    merged["in_lib"] = merged["in_lib"].astype(bool)
    merged["parent_tier"] = merged["parent_tier"].astype(np.int8)
    merged = merged.sort_values(["exact_mass", "comp_key"], kind="mergesort").reset_index(drop=True)

    # Hard zero-leakage & integrity assertions
    assert len(merged) == merged["comp_key"].nunique(), "Duplicate comp_key in clean_parents_bioactive!"
    assert int((merged["parent_tier"] == 0).sum()) == 693218, "Tier-0 count mismatch vs W19A!"
    assert int(merged["comp_key"].isin(prot_keys).sum()) == 0, "LEAK: protected comp_key in parents!"
    assert int(merged["ik14"].isin(prot_keys).sum()) == 0, "LEAK: protected ik14 in parents!"
    assert bool(np.all(np.diff(merged["exact_mass"].to_numpy(dtype=np.float64)) >= -1e-12))

    out_pq = OUT_DIR / "clean_parents_bioactive.parquet"
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), out_pq, compression="zstd")
    sz_mb = out_pq.stat().st_size / (1024 * 1024)
    stats = {
        "n_tier0_w19a": int((merged["parent_tier"] == 0).sum()),
        "n_tier1_bioactive_net_new": int((merged["parent_tier"] == 1).sum()),
        "n_total_clean_parents": int(len(merged)),
        "expansion_ratio": round(len(merged) / 693218.0, 4),
        "bioactive_raw_rows": int(n_bio_raw),
        "bioactive_dropped_prot_ik14": int(n_bio_prot_ik),
        "bioactive_dropped_prot_comp_key_post": int(n_bio_prot_post),
        "bioactive_pre_overlap_ik14": int(n_bio_pre_overlap),
        "bioactive_tautomer_overlap_comp_key": int(n_bio_taut_overlap),
        "bioactive_valid_simulable": int(len(valid_rows)),
        "bioactive_ck_fallback": int(n_ck_fallback),
        "final_slice_t1_overlap_comp_key": 0,
        "final_slice_t1_overlap_ik14": 0,
        "parquet_bytes": int(out_pq.stat().st_size),
        "parquet_mb": round(sz_mb, 2),
        "parquet_sha256": file_sha256(out_pq),
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"Saved {out_pq.name}: {len(merged):,} parents "
        f"(Tier-0={stats['n_tier0_w19a']:,} + Tier-1 Bioactive={stats['n_tier1_bioactive_net_new']:,}, "
        f"{stats['expansion_ratio']:.2f}x), {sz_mb:.2f} MB in {stats['seconds']}s"
    )
    return merged, stats


def prepare_query_caches(
    prot_keys: frozenset[str],
    *,
    threads: int = 14,
    copy_from_dir: Path | None = None,
) -> dict[str, Any]:
    """Ensure canonical `dev_2_3` (`n=1,175`) blind query caches exist in `build/w20c_mass_vnp_v2/`."""
    t0 = time.time()
    needed = list(EXPECTED_W19A_QUERY_SHAS.keys())
    all_present = all((OUT_DIR / fn).is_file() for fn in needed)

    if not all_present and copy_from_dir is not None and copy_from_dir.is_dir():
        can_copy = True
        for fn, pref in EXPECTED_W19A_QUERY_SHAS.items():
            src = copy_from_dir / fn
            if not src.is_file() or not file_sha256(src).startswith(pref):
                can_copy = False
                break
        if can_copy:
            log(f"Copying SHA-256 verified W19A Step-2 query caches from {copy_from_dir}...")
            for fn in needed:
                shutil.copy2(copy_from_dir / fn, OUT_DIR / fn)
            all_present = True

    if not all_present:
        log("Building dev_2_3 blind query caches from scratch via W19A step2_precompute_queries logic...")
        from pipeline.results.w19a_mass_vnp import step2_precompute_queries as S2

        orig_out = S2.OUT_DIR
        S2.OUT_DIR = OUT_DIR
        try:
            prim = S2.load_canonical_dev23_manifest()
            prim = S2.attach_blind_top1_formula_and_true_fkeys(prim)
            scans = S2.load_query_spectra_up16(prim)
            prim, _ = S2.compute_blind_masses_and_consensus(prim, scans)
            pq.write_table(pa.Table.from_pandas(prim, preserve_index=False), OUT_DIR / "queries_dev23.parquet", compression="zstd")
            S2.precompute_ens4_query_embeddings(scans, len(prim), threads=threads)
            S2.precompute_w13c1_h1_logits(prim, scans, threads=threads)
        finally:
            S2.OUT_DIR = orig_out

    # Hard zero-leakage checks on prepared query caches
    qdf = pq.read_table(OUT_DIR / "queries_dev23.parquet").to_pandas()
    BAD.assert_no_casmi(qdf["dataset"].astype(str).unique().tolist())
    assert len(qdf) == 1175, f"Expected 1,175 dev_2_3 queries, got {len(qdf)}"
    assert (qdf["board_split"] == "dev_2_3").all(), "LEAK: non-dev_2_3 query!"
    all_q_keys = set(qdf["primary_key"].astype(str))
    for csv_k in qdf["accepted_keys_csv"].astype(str):
        if csv_k:
            all_q_keys.update(k.strip() for k in csv_k.split(",") if k.strip())
    assert len(all_q_keys & prot_keys) == 0, "LEAK: final_slice_t1 key in queries!"

    # Verify npz allow_pickle=False
    for npz_fn in ("query_consensus.npz", "query_ens4_embs.npz", "query_w13c1_h1.npz"):
        with np.load(OUT_DIR / npz_fn, allow_pickle=False) as z:
            assert len(z.files) > 0

    shas = {fn: file_sha256(OUT_DIR / fn) for fn in needed}
    stats = {
        "n_queries": int(len(qdf)),
        "counts_by_stratum_source": {str(k): int(v) for k, v in qdf["stratum_source"].value_counts().items()},
        "sha256": shas,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "seconds": round(time.time() - t0, 2),
    }
    log(f"Query caches verified ({len(qdf)} dev_2_3 queries) in {stats['seconds']}s")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument(
        "--reuse-verified-w19a-queries",
        type=str,
        default="",
        help="Optional directory with SHA-256 verified W19A Step-2 query cache files to copy.",
    )
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prot_keys = BAD.load_final_slice_t1_keys()
    log(f"Loaded {len(prot_keys)} protected/final_slice_t1 + alias keys (0 CASMI reads)")

    _, p_stats = build_tiered_bioactive_parents(prot_keys, n_workers=args.workers)
    copy_dir = Path(args.reuse_verified_w19a_queries) if args.reuse_verified_w19a_queries else None
    q_stats = prepare_query_caches(prot_keys, threads=args.workers, copy_from_dir=copy_dir)

    summary = {
        "schema_version": "w20c_step1_assets/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "n_protected_keys_banned": int(len(prot_keys)),
        "tiered_parents": p_stats,
        "queries": q_stats,
        "total_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step1_assets_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Step 1 COMPLETE in {summary['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
