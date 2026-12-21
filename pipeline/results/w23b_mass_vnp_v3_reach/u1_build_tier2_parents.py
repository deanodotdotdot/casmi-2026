#!/usr/bin/env python3
"""Upgrade 1 — Step 1 (Wave 23B): Build Clean, Zero-Leakage Tier-2 Parent Superset from
`build/formula_to_isomer/index/index.arrow` + `index_np_score.npy` (0.0 CU, CPU only).

Zero-leakage guarantees:
  - 0 CASMI reads (`BAD.assert_no_casmi`).
  - 0 `sealed_1_3` reads.
  - 0 overlap on BOTH `comp_key` and `ik14` with:
      1. `BAD.load_final_slice_t1_keys()` (579 protected + alias keys)
      2. `build/isomer_rank/e180_only_keys.npy` (180,650 synthetic E180 keys)
      3. Existing `build/w20c_mass_vnp_v2/clean_parents.parquet` (`1,113,305` Tier-0 + Tier-1 rows)
  - Every Tier-2 row passes `VNG._prepare_parent_mol` + `VNG._mol_neutral_counts` + `rules.valid`
    + `80.0 <= exact_mass <= 1200.0` + `VNG._is_simulable_mol` + exact `fast_chem.batch_competition_keys`
    (with pure-RDKit fallback under `MASS_SPEC_DISABLE_FAST_CHEM=1`).

Stores a compact `t2_flags: uint8` bitmask on every net-new Tier-2 row so downstream scripts can
ablate ALL clean Tier-2 pool definitions in a single pass:
  - `BIT_BIO_META`  (1<<0): `biological | patent>=1 | in_norman | metabolomics_workbench | metabolights`
  - `BIT_PMID1_NP0` (1<<1): `pmid_count >= 1 & np_score >= 0.0`
  - `BIT_PMID2`     (1<<2): `pmid_count >= 2`
  - `BIT_PMID1`     (1<<3): `pmid_count >= 1`
  - `BIT_NP15`      (1<<4): `np_score >= 1.5`
  - `BIT_NP20`      (1<<5): `np_score >= 2.0`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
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
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import INPUTS, OUT

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
V2_PARENTS_PQ = INPUTS / "w20c_mass_vnp_v2" / "clean_parents.parquet"
INDEX_ARROW = INPUTS / "formula_to_isomer" / "index" / "index.arrow"
INDEX_NP_NPY = INPUTS / "formula_to_isomer" / "index" / "index_np_score.npy"
E180_NPY = INPUTS / "isomer_rank" / "e180_only_keys.npy"

MIN_MASS = 80.0
MAX_MASS = 1200.0

BIT_BIO_META = 1 << 0
BIT_PMID1_NP0 = 1 << 1
BIT_PMID2 = 1 << 2
BIT_PMID1 = 1 << 3
BIT_NP15 = 1 << 4
BIT_NP20 = 1 << 5

TIER2_POOL_DEFS: dict[str, int] = {
    "P_v3_lean": BIT_BIO_META | BIT_PMID1_NP0,
    "P_v3_nphi20": BIT_BIO_META | BIT_PMID1_NP0 | BIT_NP20,
    "P_v3_nphi15": BIT_BIO_META | BIT_PMID1_NP0 | BIT_NP15,
    "P_v3a": BIT_BIO_META | BIT_PMID1_NP0 | BIT_PMID2,
    "P_v3a_np20": BIT_BIO_META | BIT_PMID1_NP0 | BIT_PMID2 | BIT_NP20,
    "P_v3b": BIT_BIO_META | BIT_PMID1,
    "P_v3c": BIT_BIO_META | BIT_PMID1 | BIT_NP15,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_chunk(
    rows: list[tuple[str, str, int, int, float, int]],
) -> list[tuple[str, str, str, int, float, int, float, int]]:
    """Validate RDKit parsing, neutrality, formula conservation, mass [80, 1200], simulability, and plain IK14."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str, int, float, int, float, int]] = []
    for key_in, smi, fk_in, flags, nps, pmid in rows:
        if not smi or not key_in or "." in smi:
            continue
        mol = VNG._prepare_parent_mol(smi)
        if mol is None:
            continue
        counts = VNG._mol_neutral_counts(mol)
        if counts is None or not rules.valid(counts.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(counts.reshape(1, -1))[0])
        mass = float(rules.mass_of(counts.reshape(1, -1))[0])
        if not (MIN_MASS <= mass <= MAX_MASS):
            continue
        if not VNG._is_simulable_mol(mol):
            continue
        try:
            ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:
            continue
        if len(ik14) != 14:
            continue
        out.append((key_in, ik14, smi, fk, mass, flags, nps, pmid))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAD.assert_no_casmi([V2_PARENTS_PQ, INDEX_ARROW, INDEX_NP_NPY, E180_NPY])

    prot_keys = BAD.load_final_slice_t1_keys()
    e180_keys = frozenset(x.decode("ascii") for x in np.load(E180_NPY, allow_pickle=False))
    v2_df = pq.read_table(V2_PARENTS_PQ, columns=["comp_key", "ik14", "parent_tier"]).to_pandas()
    assert len(v2_df) == 1113305
    v2_ck_set = frozenset(v2_df["comp_key"].astype(str).tolist())
    v2_ik_set = frozenset(v2_df["ik14"].astype(str).tolist())
    ban_pre = v2_ck_set | v2_ik_set | prot_keys | e180_keys
    log(
        f"Loaded exclusion sets: v2={len(v2_df):,} (ck={len(v2_ck_set):,}, ik={len(v2_ik_set):,}), "
        f"prot={len(prot_keys):,}, e180={len(e180_keys):,}"
    )

    # Stream index.arrow + index_np_score.npy to extract superset candidates
    t_scan = time.time()
    np_sc = np.load(INDEX_NP_NPY, mmap_mode="r")
    cand_rows: list[tuple[str, str, int, int, float, int]] = []
    seen_key: set[str] = set()
    n_scanned = 0
    n_raw_hit = 0
    with pa.memory_map(str(INDEX_ARROW), "r") as mm:
        reader = ipc.open_file(mm)
        off = 0
        for bi in range(reader.num_record_batches):
            b = reader.get_batch(bi)
            nb = b.num_rows
            n_scanned += nb
            np_b = np_sc[off : off + nb]
            off += nb

            bio = b.column("biological").to_numpy(zero_copy_only=False)
            pmid = b.column("pmid_count").to_numpy(zero_copy_only=False)
            pat = b.column("patent_count").to_numpy(zero_copy_only=False)
            norm = b.column("in_norman").to_numpy(zero_copy_only=False)
            mw = b.column("metabolomics_workbench").to_numpy(zero_copy_only=False)
            ml = b.column("metabolights").to_numpy(zero_copy_only=False)

            m_bio = bio | (pat >= 1) | norm | mw | ml
            m_pmid1 = pmid >= 1
            m_np15 = np_b >= 1.5
            m_any = m_bio | m_pmid1 | m_np15
            idx_c = np.flatnonzero(m_any)
            if len(idx_c) == 0:
                continue

            fks_c = b.column("formula_key").to_numpy(zero_copy_only=False)[idx_c]
            masses_c = rules.mass_of(rules.unpack_keys(fks_c))
            m_mass = (masses_c >= MIN_MASS) & (masses_c <= MAX_MASS)
            idx_c = idx_c[m_mass]
            if len(idx_c) == 0:
                continue

            n_raw_hit += len(idx_c)
            keys_col = b.column("key")
            smis_col = b.column("smiles")
            fks_col = b.column("formula_key").to_numpy(zero_copy_only=False)

            for i in idx_c.tolist():
                k = keys_col[i].as_py()
                if not k or k in ban_pre or k in seen_key:
                    continue
                seen_key.add(k)
                fl = 0
                if m_bio[i]:
                    fl |= BIT_BIO_META
                pm_v = int(pmid[i])
                np_v = float(np_b[i])
                if pm_v >= 1:
                    fl |= BIT_PMID1
                    if np_v >= 0.0:
                        fl |= BIT_PMID1_NP0
                if pm_v >= 2:
                    fl |= BIT_PMID2
                if np_v >= 1.5:
                    fl |= BIT_NP15
                if np_v >= 2.0:
                    fl |= BIT_NP20
                cand_rows.append((k, smis_col[i].as_py(), int(fks_col[i]), fl, np_v, pm_v))

    log(
        f"Scanned {n_scanned:,} index.arrow rows in {time.time() - t_scan:.1f}s -> "
        f"{len(cand_rows):,} net-new superset candidates (raw mass-ok={n_raw_hit:,})"
    )

    # RDKit validation + simulability + plain IK14 across workers
    t_val = time.time()
    n_w = min(int(args.workers), 16)
    chunk_sz = max(1, (len(cand_rows) + n_w * 16 - 1) // (n_w * 16))
    chunks = [cand_rows[i : i + chunk_sz] for i in range(0, len(cand_rows), chunk_sz)]
    del cand_rows
    valid: list[tuple[str, str, str, int, float, int, float, int]] = []
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("spawn")) as ex:
        for part in ex.map(_validate_chunk, chunks):
            valid.extend(part)
    log(f"Validated {len(valid):,} simulable Tier-2 parents in {time.time() - t_val:.1f}s ({n_w} workers)")

    # Verify exact competition_key via fast_chem (handles tautomer canonicalization identically to prod!)
    t_ck = time.time()
    smis_v = [r[2] for r in valid]
    ck_raw = fast_chem.batch_competition_keys(smis_v, n_threads=n_w)
    ck_final = [ck if ck else r[0] for ck, r in zip(ck_raw, valid)]
    n_ck_diff = sum(1 for ck, r in zip(ck_final, valid) if ck != r[0])
    log(f"Verified {len(ck_final):,} competition_keys in {time.time() - t_ck:.1f}s (diff_vs_index_key={n_ck_diff:,})")

    t2_df = pd.DataFrame(
        {
            "comp_key": ck_final,
            "ik14": [r[1] for r in valid],
            "smiles": smis_v,
            "formula_key": np.array([r[3] for r in valid], dtype=np.uint64),
            "exact_mass": np.array([r[4] for r in valid], dtype=np.float64),
            "in_coconut": False,
            "in_lib": False,
            "parent_tier": np.int8(2),
            "t2_flags": np.array([r[5] for r in valid], dtype=np.uint8),
            "np_score": np.array([r[6] for r in valid], dtype=np.float32),
            "pmid_count": np.array([r[7] for r in valid], dtype=np.int32),
        }
    )
    del valid, smis_v, ck_raw, ck_final

    # Strict post-validation zero-leakage & deduplication on BOTH comp_key and ik14
    bad_mask = (
        t2_df["comp_key"].isin(prot_keys)
        | t2_df["ik14"].isin(prot_keys)
        | t2_df["comp_key"].isin(e180_keys)
        | t2_df["ik14"].isin(e180_keys)
        | t2_df["comp_key"].isin(v2_ck_set)
        | t2_df["ik14"].isin(v2_ik_set)
    )
    n_post_drop = int(bad_mask.sum())
    t2_df = t2_df.loc[~bad_mask].copy()
    # If duplicate comp_keys collapsed, OR their flags & take max pmid/np_score
    if len(t2_df) != t2_df["comp_key"].nunique():
        t2_df = t2_df.sort_values(["pmid_count", "np_score", "comp_key"], ascending=[False, False, True], kind="mergesort")
        t2_df = t2_df.drop_duplicates("comp_key", keep="first")
    t2_df = t2_df.sort_values(["exact_mass", "comp_key"], kind="mergesort").reset_index(drop=True)

    # Hard zero-leakage & sorting assertions
    assert len(t2_df) == t2_df["comp_key"].nunique()
    assert int(t2_df["comp_key"].isin(prot_keys).sum()) == 0
    assert int(t2_df["ik14"].isin(prot_keys).sum()) == 0
    assert int(t2_df["comp_key"].isin(e180_keys).sum()) == 0
    assert int(t2_df["ik14"].isin(e180_keys).sum()) == 0
    assert int(t2_df["comp_key"].isin(v2_ck_set).sum()) == 0
    assert bool(np.all(np.diff(t2_df["exact_mass"].to_numpy(dtype=np.float64)) >= -1e-12))

    out_pq = OUT_DIR / "tier2_parents_superset.parquet"
    pq.write_table(pa.Table.from_pandas(t2_df, preserve_index=False), out_pq, compression="zstd")
    sz_mb = out_pq.stat().st_size / (1024 * 1024)

    fl_arr = t2_df["t2_flags"].to_numpy(dtype=np.uint8)
    pool_counts = {}
    for pname, mask_bits in TIER2_POOL_DEFS.items():
        n_t2 = int(((fl_arr & mask_bits) != 0).sum())
        est_mb = round(38.33 + sz_mb * (n_t2 / max(1, len(t2_df))), 2)
        pool_counts[pname] = {
            "n_tier2_net_new": n_t2,
            "n_total_with_v2": int(1113305 + n_t2),
            "ratio_vs_v2": round((1113305 + n_t2) / 1113305.0, 3),
            "est_clean_parents_mb": est_mb,
            "est_total_asset_dir_mb": round(110.79 + 0.15 + est_mb, 2),
        }

    stats = {
        "schema_version": "w23b_tier2_superset/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap_comp_key": 0,
        "final_slice_t1_overlap_ik14": 0,
        "e180_only_overlap_comp_key": 0,
        "e180_only_overlap_ik14": 0,
        "v2_overlap_comp_key": 0,
        "n_tier2_superset": int(len(t2_df)),
        "n_post_dropped": n_post_drop,
        "flag_counts": {
            "bio_meta": int(((fl_arr & BIT_BIO_META) != 0).sum()),
            "pmid1_np0": int(((fl_arr & BIT_PMID1_NP0) != 0).sum()),
            "pmid2": int(((fl_arr & BIT_PMID2) != 0).sum()),
            "pmid1": int(((fl_arr & BIT_PMID1) != 0).sum()),
            "np15": int(((fl_arr & BIT_NP15) != 0).sum()),
            "np20": int(((fl_arr & BIT_NP20) != 0).sum()),
        },
        "pool_counts": pool_counts,
        "parquet_bytes": int(out_pq.stat().st_size),
        "parquet_mb": round(sz_mb, 2),
        "parquet_sha256": file_sha256(out_pq),
        "seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "tier2_superset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "u1_tier2_superset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {out_pq.name}: {len(t2_df):,} net-new Tier-2 parents ({sz_mb:.2f} MB) in {stats['seconds']}s")
    for pname, info in pool_counts.items():
        log(
            f"  {pname:14s}: +{info['n_tier2_net_new']:>9,} -> {info['n_total_with_v2']:>9,} "
            f"({info['ratio_vs_v2']:.2f}x v2, est asset dir {info['est_total_asset_dir_mb']:.1f} MB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
