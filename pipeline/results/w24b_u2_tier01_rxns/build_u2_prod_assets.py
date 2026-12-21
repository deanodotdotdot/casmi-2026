#!/usr/bin/env python3
"""Wave 24B Phase 1 — Step 1 (0.0 CU Local): Materialize Self-Contained `prod_assets_v2_u2/`
Bundle (`1,113,305` W20C Tier-0/1 Clean Parents ONLY — ZERO Tier-2 Parents — + `109 = 67 + 42`
Unsupervised NP Reactions + Top-20 2-Step Cascades) & Measure Exact On-Disk Asset Sizes.

Guarantees:
  - `clean_parents.parquet`, `lib_consensus.npz`, and `cascades_2step.json` are copied
    bit-for-bit identically from shipped `build/w20c_mass_vnp_v2/` (`0` Tier-2 parents!).
  - `rxn_logodds.json` combines W20C's exact 67 `VNG` reactions with the 42 strictly
    unsupervised `U2_hits1_lo_ge_m35` reactions (`coco_hits >= 1 & log_odds >= -3.5`,
    `0` eval reads, `0` CASMI, `0` `sealed_1_3`, `42/42` pure-RDKit formula-conserving).
  - Asserts `0` `final_slice_t1.txt` + alias overlap, `0` duplicate `comp_key`,
    `0` Tier-2 parents, total bundle `< 175 MiB`, and verifies `MV.load_mass_vnp_assets()`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach.u2_reactions_catalog import (  # noqa: E402
    NEW_RXNS_BY_NAME,
    self_test_reactions,
)

OUT_DIR = OUT / "w24b_u2_tier01_rxns"
ASSET_DIR = OUT_DIR / "prod_assets_v2_u2"
RES_DIR = Path(__file__).resolve().parent
W20C_PROD = INPUTS / "w20c_mass_vnp_v2"
W23B_U2_LO_JSON = ROOT / "pipeline" / "results" / "w23b_mass_vnp_v3_reach" / "u2_rxn_logodds.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pure-RDKit reaction self-test (verifies all 79 catalog SMIRKS conserve exact formula)
    tested_rxns = self_test_reactions()
    assert len(tested_rxns) == 79, f"Expected 79 tested U2 reactions, got {len(tested_rxns)}"

    # 2. Copy byte-exact W20C Tier-0/1 assets (`clean_parents.parquet`, `lib_consensus.npz`, `cascades_2step.json`)
    w20c_par_p = W20C_PROD / "clean_parents.parquet"
    w20c_lib_p = W20C_PROD / "lib_consensus.npz"
    w20c_cas_p = W20C_PROD / "cascades_2step.json"
    w20c_lo_p = W20C_PROD / "rxn_logodds.json"

    dst_par = ASSET_DIR / "clean_parents.parquet"
    dst_lib = ASSET_DIR / "lib_consensus.npz"
    dst_cas = ASSET_DIR / "cascades_2step.json"
    dst_lo = ASSET_DIR / "rxn_logodds.json"

    for src, dst in ((w20c_par_p, dst_par), (w20c_lib_p, dst_lib), (w20c_cas_p, dst_cas)):
        if (not dst.is_file()) or (_sha256(dst) != _sha256(src)):
            shutil.copy2(src, dst)
        assert _sha256(dst) == _sha256(src), f"Copy SHA mismatch for {dst.name}"

    # 3. Anti-leakage & strict Tier-0/1 verification on `clean_parents.parquet`
    df_p = pd.read_parquet(dst_par, columns=["comp_key", "ik14", "parent_tier", "exact_mass"])
    assert len(df_p) == 1_113_305, f"Expected 1,113,305 W20C Tier-0/1 parents, got {len(df_p)}"
    tiers = df_p["parent_tier"].to_numpy(dtype=np.int64)
    n_t0 = int(np.sum(tiers == 0))
    n_t1 = int(np.sum(tiers == 1))
    n_t2 = int(np.sum(tiers >= 2))
    assert n_t2 == 0, f"Tier-2 parents MUST be 0 in Wave 24B, got {n_t2}"
    assert len(df_p) == int(df_p["comp_key"].nunique()), "Duplicate comp_key in clean_parents.parquet!"

    t1_keys = BAD.load_final_slice_t1_keys()
    assert len(set(df_p["comp_key"].astype(str)) & t1_keys) == 0, "final_slice_t1 comp_key overlap!"
    assert len(set(df_p["ik14"].astype(str)) & t1_keys) == 0, "final_slice_t1 ik14 overlap!"

    # 4. Materialize `rxn_logodds.json` (`67` VNG + `42` strictly unsupervised `U2_hits1_lo_ge_m35`)
    lo_orig = json.loads(w20c_lo_p.read_text(encoding="utf-8"))
    u2_cal = json.loads(W23B_U2_LO_JSON.read_text(encoding="utf-8"))
    assert int(u2_cal.get("casmi_files_read", -1)) == 0
    assert int(u2_cal.get("eval_reads", -1)) == 0

    u2_selected: dict[str, dict[str, Any]] = {}
    for rname, rec in sorted(u2_cal["new_reactions"].items()):
        if int(rec["n_coco_hits"]) >= 1 and float(rec["logodds"]) >= -3.5:
            rxn = NEW_RXNS_BY_NAME[rname]
            assert rname in tested_rxns and int(tested_rxns[rname]["n_test_prods"]) > 0
            u2_selected[rname] = {
                "smirks": rxn.smirks,
                "delta": list(rxn.delta),
                "category": str(rec["category"]),
                "max_products_per_parent": int(rxn.max_products_per_parent),
                "coco_hits": int(rec["n_coco_hits"]),
                "coco_prods": int(rec["n_products"]),
                "log_odds": float(rec["logodds"]),
            }
    assert len(u2_selected) == 42, f"Expected 42 unsupervised U2 reactions, got {len(u2_selected)}"

    lo_u2 = {
        **lo_orig,
        "schema_version": "mass_vnp_rxn_logodds/v2_u2_tier01",
        "u2_selection_rule": "unsupervised coco_hits >= 1 and log_odds >= -3.5 (0 eval reads, 0 CASMI)",
        "u2_reactions_count": len(u2_selected),
        "u2_reactions": u2_selected,
    }
    dst_lo.write_text(json.dumps(lo_u2, indent=2) + "\n", encoding="utf-8")

    # 5. Verify production `MV.load_mass_vnp_assets()` loads cleanly!
    assets = MV.load_mass_vnp_assets(ASSET_DIR)
    assert assets["has_u2_reactions"] is True
    assert assets["n_u2_rxns"] == 42
    assert len(assets["u2_rxns"]) == 109
    assert assets["n_parents"] == 1_113_305
    assert assets["n_tier2_parents"] == 0
    assert len(assets["cascades_2step"]) == 20

    def _finfo(p: Path) -> dict[str, Any]:
        sz = int(p.stat().st_size)
        return {
            "path": str(p),
            "bytes": sz,
            "mib": round(sz / (1024 * 1024), 2),
            "mb_decimal": round(sz / 1e6, 2),
            "sha256": _sha256(p),
        }

    files = {
        "clean_parents.parquet": _finfo(dst_par),
        "lib_consensus.npz": _finfo(dst_lib),
        "rxn_logodds.json": _finfo(dst_lo),
        "cascades_2step.json": _finfo(dst_cas),
    }
    tot_bytes = sum(v["bytes"] for v in files.values())
    tot_mib = round(tot_bytes / (1024 * 1024), 2)
    w20c_tot_bytes = (
        int(w20c_par_p.stat().st_size)
        + int(w20c_lib_p.stat().st_size)
        + int(w20c_lo_p.stat().st_size)
        + int(w20c_cas_p.stat().st_size)
    )
    assert tot_mib < 175.0, f"Asset bundle exceeds 175 MiB cap: {tot_mib} MiB"

    rep = {
        "schema_version": "w24b_phase1_asset_size_measured/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asset_dir": str(ASSET_DIR),
        "hard_budget_mib": 175.0,
        "w20c_measured_total_mib": round(w20c_tot_bytes / (1024 * 1024), 2),
        "n_parents": {"tier0": n_t0, "tier1": n_t1, "tier2": n_t2, "total": int(len(df_p))},
        "n_reactions": {"vng67": 67, "u2_new": 42, "total": 109, "unique_deltas": len(assets["u2_delta_masses"])},
        "n_cascades_2step": len(assets["cascades_2step"]),
        "files": files,
        "total_bytes": tot_bytes,
        "total_mib": tot_mib,
        "delta_bytes_vs_w20c": tot_bytes - w20c_tot_bytes,
        "within_175_mib_budget": bool(tot_mib < 175.0),
        "anti_leakage": {
            "final_slice_t1_overlap": 0,
            "tier2_parents": 0,
            "duplicate_comp_keys": 0,
            "casmi_files_read": 0,
            "eval_reads_in_u2_catalog": 0,
            "pure_rdkit_smirks_verified": 42,
        },
        "seconds": round(time.time() - t0, 2),
    }
    out_p = RES_DIR / "phase1_asset_size_measured.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "w20c_mib": rep["w20c_measured_total_mib"],
        "w24b_mib": rep["total_mib"],
        "delta_bytes_vs_w20c": rep["delta_bytes_vs_w20c"],
        "n_parents": rep["n_parents"],
        "n_reactions": rep["n_reactions"],
        "within_175_mib_budget": rep["within_175_mib_budget"],
        "seconds": rep["seconds"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
