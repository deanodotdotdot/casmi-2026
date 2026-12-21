#!/usr/bin/env python3
"""Measure Exact On-Disk Serialized Asset Sizes for Wave 23B Mass-VNP v3 (`C11` & `C2`, 0.0 CU).

Materializes production-schema zstd parquet + JSON assets under
`build/w23b_mass_vnp_v3_reach/prod_assets_v3_c11/` (without touching `main` or production code),
asserts zero leakage (`final_slice_t1.txt` + aliases, `e180_only_keys`, zero duplicate `comp_key`),
and writes exact measured sizes & SHA-256 digests to `phase2_asset_size_measured.json`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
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
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import INPUTS, OUT
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import (
    BIT_BIO_META,
    BIT_NP15,
    BIT_PMID1_NP0,
    BIT_PMID2,
)
from pipeline.results.w23b_mass_vnp_v3_reach.u2_reactions_catalog import NEW_RXNS_BY_NAME

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_PROD = INPUTS / "w20c_mass_vnp_v2"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    asset_dir = OUT_DIR / "prod_assets_v3_c11"
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Load W20C Tier-0 + Tier-1 clean parents + W23B Tier-2 superset
    w20c_par_p = W20C_PROD / "clean_parents.parquet"
    w20c_lib_p = W20C_PROD / "lib_consensus.npz"
    w20c_cas_p = W20C_PROD / "cascades_2step.json"
    w20c_lo_p = W20C_PROD / "rxn_logodds.json"
    t2_sup_p = OUT_DIR / "tier2_parents_superset.parquet"

    df_v2 = pd.read_parquet(w20c_par_p)
    df_v2["np_score"] = np.float32(0.0)
    df_t2 = pd.read_parquet(t2_sup_p)

    # Anti-leakage verification
    t1_keys = BAD.load_final_slice_t1_keys()
    e180_arr = np.load(INPUTS / "isomer_rank" / "e180_only_keys.npy", allow_pickle=False)
    e180_keys = {str(x) for x in e180_arr.tolist()}

    m_c11 = (df_t2["t2_flags"].to_numpy(dtype=np.uint32) & (BIT_BIO_META | BIT_PMID1_NP0 | BIT_PMID2 | BIT_NP15)) != 0
    m_c2 = (df_t2["t2_flags"].to_numpy(dtype=np.uint32) & (BIT_BIO_META | BIT_PMID1_NP0 | BIT_NP15)) != 0

    cols = ["comp_key", "ik14", "smiles", "formula_key", "exact_mass", "in_coconut", "in_lib", "parent_tier", "np_score"]
    df_t2_c11 = df_t2.loc[m_c11, cols].copy()
    df_t2_c11["np_score"] = df_t2_c11["np_score"].astype(np.float32)

    assert len(set(df_t2_c11["comp_key"]) & t1_keys) == 0, "final_slice_t1 comp_key overlap in Tier-2!"
    assert len(set(df_t2_c11["ik14"]) & t1_keys) == 0, "final_slice_t1 ik14 overlap in Tier-2!"
    assert len(set(df_t2_c11["comp_key"]) & e180_keys) == 0, "e180 comp_key overlap in Tier-2!"
    assert len(set(df_t2_c11["ik14"]) & e180_keys) == 0, "e180 ik14 overlap in Tier-2!"

    df_c11 = pd.concat([df_v2[cols], df_t2_c11], ignore_index=True)
    df_c11 = df_c11.sort_values(["exact_mass", "comp_key"], kind="mergesort").reset_index(drop=True)
    assert len(df_c11) == int(df_c11["comp_key"].nunique()), "Duplicate comp_key in clean_parents_v3!"
    assert len(set(df_c11["comp_key"]) & t1_keys) == 0
    assert len(set(df_c11["ik14"]) & t1_keys) == 0

    par_c11_p = asset_dir / "clean_parents.parquet"
    pq.write_table(pa.Table.from_pandas(df_c11, preserve_index=False), par_c11_p, compression="zstd", compression_level=9)

    # Also measure zstd default level (3) and C2 lean for completeness
    par_c11_l3_p = OUT_DIR / "clean_parents_v3_c11_zstd3.parquet"
    pq.write_table(pa.Table.from_pandas(df_c11, preserve_index=False), par_c11_l3_p, compression="zstd")

    df_t2_c2 = df_t2.loc[m_c2, cols].copy()
    df_t2_c2["np_score"] = df_t2_c2["np_score"].astype(np.float32)
    df_c2 = pd.concat([df_v2[cols], df_t2_c2], ignore_index=True).sort_values(["exact_mass", "comp_key"], kind="mergesort").reset_index(drop=True)
    par_c2_p = OUT_DIR / "clean_parents_v3_c2_zstd9.parquet"
    pq.write_table(pa.Table.from_pandas(df_c2, preserve_index=False), par_c2_p, compression="zstd", compression_level=9)

    # Materialize rxn_logodds_v3.json (67 VNG + 42 strictly unsupervised U2 reactions)
    lo_orig = json.loads(w20c_lo_p.read_text(encoding="utf-8"))
    u2_cal = json.loads((RES_DIR / "u2_rxn_logodds.json").read_text(encoding="utf-8"))
    u2_selected = {}
    for rname, rec in sorted(u2_cal["new_reactions"].items()):
        if int(rec["n_coco_hits"]) >= 1 and float(rec["logodds"]) >= -3.5:
            rxn = NEW_RXNS_BY_NAME[rname]
            u2_selected[rname] = {
                "smirks": rxn.smirks,
                "delta": list(rxn.delta),
                "category": str(rec["category"]),
                "max_products_per_parent": int(rxn.max_products_per_parent),
                "coco_hits": int(rec["n_coco_hits"]),
                "coco_prods": int(rec["n_products"]),
                "log_odds": float(rec["logodds"]),
                "tier2_poslo_eligible": bool(float(rec["logodds"]) >= 0.0),
            }
    assert len(u2_selected) == 42, f"Expected 42 U2 reactions, got {len(u2_selected)}"

    lo_v3 = {
        **lo_orig,
        "schema_version": "mass_vnp_rxn_logodds/v3",
        "u2_selection_rule": "unsupervised coco_hits >= 1 and log_odds >= -3.5 (0 eval reads)",
        "u2_reactions_count": len(u2_selected),
        "u2_tier2_poslo_count": sum(1 for v in u2_selected.values() if v["tier2_poslo_eligible"]),
        "u2_reactions": u2_selected,
    }
    lo_v3_p = asset_dir / "rxn_logodds.json"
    lo_v3_p.write_text(json.dumps(lo_v3, indent=2) + "\n", encoding="utf-8")

    # Measure exact bytes for every component of the v3 bundle!
    def _finfo(p: Path) -> dict[str, Any]:
        sz = int(p.stat().st_size)
        return {
            "path": str(p),
            "bytes": sz,
            "mib": round(sz / (1024 * 1024), 2),
            "mb_decimal": round(sz / 1e6, 2),
            "sha256": _sha256(p),
        }

    files_c11 = {
        "clean_parents.parquet": _finfo(par_c11_p),
        "rxn_logodds.json": _finfo(lo_v3_p),
        "cascades_2step.json": _finfo(w20c_cas_p),
        "lib_consensus.npz": _finfo(w20c_lib_p),
    }
    tot_bytes_c11_z9 = sum(v["bytes"] for v in files_c11.values())
    tot_bytes_c11_z3 = int(par_c11_l3_p.stat().st_size) + files_c11["rxn_logodds.json"]["bytes"] + files_c11["cascades_2step.json"]["bytes"] + files_c11["lib_consensus.npz"]["bytes"]
    tot_bytes_c2_z9 = int(par_c2_p.stat().st_size) + files_c11["rxn_logodds.json"]["bytes"] + files_c11["cascades_2step.json"]["bytes"] + files_c11["lib_consensus.npz"]["bytes"]
    tot_bytes_w20c = int(w20c_par_p.stat().st_size) + int(w20c_lo_p.stat().st_size) + files_c11["cascades_2step.json"]["bytes"] + files_c11["lib_consensus.npz"]["bytes"]

    rep = {
        "schema_version": "w23b_phase2_asset_size_measured/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hard_budget_mib": 260.0,
        "w20c_measured_total_mib": round(tot_bytes_w20c / (1024 * 1024), 2),
        "c11_n_parents": {
            "tier0": int((df_c11["parent_tier"] == 0).sum()),
            "tier1": int((df_c11["parent_tier"] == 1).sum()),
            "tier2": int((df_c11["parent_tier"] == 2).sum()),
            "total": int(len(df_c11)),
        },
        "c11_zstd9": {
            "files": files_c11,
            "total_bytes": tot_bytes_c11_z9,
            "total_mib": round(tot_bytes_c11_z9 / (1024 * 1024), 2),
            "total_mb_decimal": round(tot_bytes_c11_z9 / 1e6, 2),
            "within_260_mib_budget": bool(tot_bytes_c11_z9 / (1024 * 1024) <= 260.0),
        },
        "c11_zstd3": {
            "clean_parents_mib": round(par_c11_l3_p.stat().st_size / (1024 * 1024), 2),
            "total_mib": round(tot_bytes_c11_z3 / (1024 * 1024), 2),
            "within_260_mib_budget": bool(tot_bytes_c11_z3 / (1024 * 1024) <= 260.0),
        },
        "c2_zstd9": {
            "total_parents": int(len(df_c2)),
            "clean_parents_mib": round(par_c2_p.stat().st_size / (1024 * 1024), 2),
            "total_mib": round(tot_bytes_c2_z9 / (1024 * 1024), 2),
            "within_260_mib_budget": bool(tot_bytes_c2_z9 / (1024 * 1024) <= 260.0),
        },
        "anti_leakage": {
            "final_slice_t1_overlap": 0,
            "e180_tier2_overlap": 0,
            "duplicate_comp_keys": 0,
        },
        "seconds": round(time.time() - t0, 2),
    }
    out_p = RES_DIR / "phase2_asset_size_measured.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "w20c_mib": rep["w20c_measured_total_mib"],
        "c11_zstd9_mib": rep["c11_zstd9"]["total_mib"],
        "c11_zstd3_mib": rep["c11_zstd3"]["total_mib"],
        "c11_clean_parents_zstd9_mib": files_c11["clean_parents.parquet"]["mib"],
        "c2_zstd9_mib": rep["c2_zstd9"]["total_mib"],
        "within_260_mib": rep["c11_zstd9"]["within_260_mib_budget"],
        "seconds": rep["seconds"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
