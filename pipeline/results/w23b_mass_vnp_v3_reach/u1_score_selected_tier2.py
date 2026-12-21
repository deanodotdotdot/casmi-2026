#!/usr/bin/env python3
"""Upgrade 1 — Step 3 (Wave 23B): Score Selected Pareto Tier-2 Candidate Rows with Exact
`ens4` + `W13-C1 H1` (reusing W20C cached scores wherever `(q, smi)` overlaps, 0.0 CU).

Reads `build/w23b_mass_vnp_v3_reach/u1_tier2_enum_pool.npz`, selects rows matching the union
of specified `(pool, poslo_only)` specs (so we never waste CPU scoring bloated over-budget pools),
scores net-new unique SMILES via `C.score_candidates_ens4_h1`, and saves compact
`build/w23b_mass_vnp_v3_reach/u1_tier2_scored_pool.npz` + `u1_tier2_scored_smiles.parquet`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import TIER2_POOL_DEFS

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--specs",
        type=str,
        default="P_v3a:all,P_v3_nphi20:all,P_v3b:poslo,P_v3c:poslo",
        help="Comma-separated pool:mode pairs (mode in {all, poslo}) whose union rows will be scored.",
    )
    ap.add_argument("--torch-threads", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)

    C.log("Loading Tier-2 Stage-0 enumerated superset pool...")
    t2_smis_df = pq.read_table(OUT_DIR / "u1_tier2_unique_smiles.parquet").to_pandas()
    t2_smis = t2_smis_df["smiles"].astype(str).tolist()
    t2_cks = t2_smis_df["comp_key"].astype(str).tolist()

    with np.load(OUT_DIR / "u1_tier2_enum_pool.npz", allow_pickle=False) as z:
        row_q = z["row_q"]
        row_uid = z["row_uid"]
        row_fk = z["row_fk"]
        row_ppm = z["row_ppm"]
        fl_3a = z["fl_3a"]
        fl_3b = z["fl_3b"]
        fl_pos_3a = z["fl_pos_3a"]
        fl_pos_3b = z["fl_pos_3b"]
        lo_3a = z["lo_3a"]
        lo_3b = z["lo_3b"]
        np_3a = z["np_3a"]
        np_3b = z["np_3b"]
        npar_v3a_3a = z["npar_v3a_3a"]
        npar_v3a_3b = z["npar_v3a_3b"]
        npar_all_3a = z["npar_all_3a"]
        npar_all_3b = z["npar_all_3b"]
        npar_lean_3a = z["npar_lean_3a"]
        npar_lean_3b = z["npar_lean_3b"]
        npar_np20_3a = z["npar_np20_3a"]
        npar_np20_3b = z["npar_np20_3b"]
        npar_np15_3a = z["npar_np15_3a"]
        npar_np15_3b = z["npar_np15_3b"]
        in_w2 = z["in_w2"]
        is_ans_all = z["is_ans_all"]

    keep = np.zeros(len(row_q), dtype=bool)
    for tok in args.specs.split(","):
        tok = tok.strip()
        if not tok:
            continue
        pname, mode = tok.split(":", 1)
        mb = int(TIER2_POOL_DEFS[pname])
        if mode == "all":
            keep |= (fl_3a & mb) != 0
        elif mode == "poslo":
            keep |= (fl_pos_3a & mb) != 0
        else:
            raise ValueError(f"Unknown mode {mode!r}")

    idx = np.flatnonzero(keep)
    C.log(f"Selected {len(idx):,} / {len(row_q):,} Tier-2 rows matching [{args.specs}]")

    # Compact selected rows & unique SMILES
    s_q = row_q[idx]
    s_uid_old = row_uid[idx]
    uniq_old, s_uid = np.unique(s_uid_old, return_inverse=True)
    s_uid = s_uid.astype(np.int32)
    s_smis = [t2_smis[u] for u in uniq_old.tolist()]
    s_cks = [t2_cks[u] for u in uniq_old.tolist()]
    s_smi_to_u = {s: i for i, s in enumerate(s_smis)}

    # Reuse exact W20C exp2 ens4/h1 scores on overlapping (q, smi) pairs
    p2_smis = pq.read_table(W20C_CACHE_DIR / "exp2_unique_smiles.parquet").column("smiles").to_pylist()
    with np.load(W20C_CACHE_DIR / "exp2_scored_pool.npz", allow_pickle=False) as z2:
        w2_q = z2["row_q"]
        w2_uid = z2["row_uid"]
        w2_e4 = z2["raw_ens4_ckpt"]
        w2_h1 = z2["raw_h1"]
        mapped = np.array([s_smi_to_u.get(s, -1) for s in p2_smis], dtype=np.int32)
        u_from_w2 = mapped[w2_uid]
        ov = np.flatnonzero(u_from_w2 >= 0)
        w2_lut = {
            int(w2_q[r]) * 100_000_000 + int(u_from_w2[r]): r
            for r in ov.tolist()
        }
        raw_e4 = np.full((4, len(idx)), np.nan, dtype=np.float32)
        raw_h1 = np.full(len(idx), np.nan, dtype=np.float32)
        need = []
        n_reused = 0
        for j in range(len(idx)):
            k64 = int(s_q[j]) * 100_000_000 + int(s_uid[j])
            iw = w2_lut.get(k64)
            if iw is not None:
                raw_e4[:, j] = w2_e4[:, iw]
                raw_h1[j] = w2_h1[iw]
                n_reused += 1
            else:
                need.append(j)

    need_arr = np.asarray(need, dtype=np.int64)
    C.log(f"Reused {n_reused:,} / {len(idx):,} W20C scores; scoring {len(need_arr):,} net-new Tier-2 pairs...")
    if len(need_arr) > 0:
        n_uids, inv = np.unique(s_uid[need_arr], return_inverse=True)
        n_smis = [s_smis[u] for u in n_uids.tolist()]
        C.log(f"  Unique net-new Tier-2 SMILES to score: {len(n_smis):,}")
        e4_n, h1_n, st = C.score_candidates_ens4_h1(
            n_smis, s_q[need_arr], inv.astype(np.int32),
            bundle["ens4"], bundle["q_h1_logits"], torch_threads=int(args.torch_threads),
        )
        raw_e4[:, need_arr] = e4_n
        raw_h1[need_arr] = h1_n
        C.log(f"  Scored {len(n_smis):,} unique SMILES in {st['score_wall_s']:.1f}s")

    np.savez_compressed(
        OUT_DIR / "u1_tier2_scored_pool.npz",
        row_q=s_q,
        row_uid=s_uid,
        row_fk=row_fk[idx],
        row_ppm=row_ppm[idx],
        fl_3a=fl_3a[idx],
        fl_3b=fl_3b[idx],
        fl_pos_3a=fl_pos_3a[idx],
        fl_pos_3b=fl_pos_3b[idx],
        lo_3a=lo_3a[idx],
        lo_3b=lo_3b[idx],
        np_3a=np_3a[idx],
        np_3b=np_3b[idx],
        npar_v3a_3a=npar_v3a_3a[idx],
        npar_v3a_3b=npar_v3a_3b[idx],
        npar_all_3a=npar_all_3a[idx],
        npar_all_3b=npar_all_3b[idx],
        npar_lean_3a=npar_lean_3a[idx],
        npar_lean_3b=npar_lean_3b[idx],
        npar_np20_3a=npar_np20_3a[idx],
        npar_np20_3b=npar_np20_3b[idx],
        npar_np15_3a=npar_np15_3a[idx],
        npar_np15_3b=npar_np15_3b[idx],
        in_w2=in_w2[idx],
        is_ans_all=is_ans_all[idx],
        raw_ens4_ckpt=raw_e4,
        raw_h1=raw_h1,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"uid": np.arange(len(s_smis), dtype=np.int32), "smiles": s_smis, "comp_key": s_cks}), preserve_index=False),
        OUT_DIR / "u1_tier2_scored_smiles.parquet",
        compression="zstd",
    )
    C.log(f"Saved u1_tier2_scored_pool.npz ({len(idx):,} rows, {len(s_smis):,} unique SMILES) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
