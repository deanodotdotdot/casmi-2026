#!/usr/bin/env python3
"""Wave 26B Phase 1 — Step 1 (0.0 CU Local): Materialize Self-Contained `prod_assets_v2_mitm/`
Bundle (`1,113,305` Clean Tier-0/1 Bioactive Parents ONLY — ZERO Tier-2 Parents — + `109` U2 NP
Reactions + Unsupervised Deduplicated `mitm_v2_catalog.json`) & Measure Exact On-Disk Asset Sizes.

Guarantees:
  - `clean_parents.parquet`, `lib_consensus.npz`, `rxn_logodds.json`, and `cascades_2step.json`
    are copied byte-exact from shipped `build/w24b_u2_tier01_rxns/` (`0` Tier-2 parents!).
  - `mitm_v2_catalog.json` (`1,592` deduplicated 2-step deltas = `244` unsupervised `step1c`
    COCONUT-vs-COCONUT deltas + `1,348` ALL-`109x109` high-logodds extra deltas) is strictly
    unsupervised (`eval_reads == 0`, `casmi_files_read == 0`, `final_slice_t1_overlap == 0`).
  - Asserts `0` `final_slice_t1.txt` + alias overlap, `0` duplicate `comp_key`, `0` Tier-2 parents,
    total bundle `<= 180 MiB` (`~149.6 MiB`), and verifies pure-RDKit `MV.load_mass_vnp_assets()`.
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

OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
ASSET_DIR = OUT_DIR / "prod_assets_v2_mitm"
RES_DIR = Path(__file__).resolve().parent
W24B_PROD = INPUTS / "w24b_u2_tier01_rxns"
SRC_MITM_CAT = OUT_DIR / "mitm_v2_catalog.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if not SRC_MITM_CAT.is_file():
        raise FileNotFoundError(f"Run step2b_v2_highreach_mitm.py first; missing {SRC_MITM_CAT}")

    # 1. Copy byte-exact W24B Tier-0/1 assets (`clean_parents`, `lib_consensus`, `rxn_logodds`, `cascades_2step`)
    #    and strictly unsupervised `mitm_v2_catalog.json`
    copy_pairs = [
        (W24B_PROD / "clean_parents.parquet", ASSET_DIR / "clean_parents.parquet"),
        (W24B_PROD / "lib_consensus.npz", ASSET_DIR / "lib_consensus.npz"),
        (W24B_PROD / "rxn_logodds.json", ASSET_DIR / "rxn_logodds.json"),
        (W24B_PROD / "cascades_2step.json", ASSET_DIR / "cascades_2step.json"),
        (SRC_MITM_CAT, ASSET_DIR / "mitm_v2_catalog.json"),
    ]
    for src, dst in copy_pairs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required source asset: {src}")
        if (not dst.is_file()) or (_sha256(dst) != _sha256(src)):
            shutil.copy2(src, dst)
        assert _sha256(dst) == _sha256(src), f"Copy SHA mismatch for {dst.name}"

    # 2. Anti-leakage & strict Tier-0/1 verification on `clean_parents.parquet`
    dst_par = ASSET_DIR / "clean_parents.parquet"
    df_p = pd.read_parquet(dst_par, columns=["comp_key", "ik14", "parent_tier", "exact_mass"])
    assert len(df_p) == 1_113_305, f"Expected 1,113,305 Tier-0/1 parents, got {len(df_p)}"
    tiers = df_p["parent_tier"].to_numpy(dtype=np.int64)
    n_t0 = int(np.sum(tiers == 0))
    n_t1 = int(np.sum(tiers == 1))
    n_t2 = int(np.sum(tiers >= 2))
    assert n_t2 == 0, f"Tier-2 parents MUST be 0 in Wave 26B, got {n_t2}"
    assert len(df_p) == int(df_p["comp_key"].nunique()), "Duplicate comp_key in clean_parents.parquet!"

    t1_keys = BAD.load_final_slice_t1_keys()
    assert len(set(df_p["comp_key"].astype(str)) & t1_keys) == 0, "final_slice_t1 comp_key overlap!"
    assert len(set(df_p["ik14"].astype(str)) & t1_keys) == 0, "final_slice_t1 ik14 overlap!"

    # 3. Verify strictly unsupervised provenance of `mitm_v2_catalog.json`
    cat = json.loads((ASSET_DIR / "mitm_v2_catalog.json").read_text(encoding="utf-8"))
    assert cat.get("schema_version") == "w26b_mitm_v2_catalog/v1"
    assert int(cat.get("eval_reads", -1)) == 0
    assert int(cat.get("casmi_files_read", -1)) == 0
    assert int(cat.get("final_slice_t1_overlap", -1)) == 0

    # 4. Verify production `MV.load_mass_vnp_assets()` loads cleanly!
    assets = MV.load_mass_vnp_assets(ASSET_DIR)
    assert assets["has_u2_reactions"] is True
    assert assets["n_u2_rxns"] == 42
    assert len(assets["u2_rxns"]) == 109
    assert assets["n_parents"] == 1_113_305
    assert assets["n_tier2_parents"] == 0
    assert assets["has_mitm_v2"] is True
    n_specs = len(assets["mitm_v2_specs"])
    n_neu_active = sum(1 for s in assets["mitm_v2_specs"] if s["is_neural_active"])
    n_extra = sum(1 for s in assets["mitm_v2_specs"] if s["is_allpairs_extra"])
    assert n_specs == len(cat["step1c_deltas"]) + len(cat["extra_lib_deltas"])
    assert n_neu_active == 200, f"Expected 200 neural-active step1c deltas, got {n_neu_active}"

    def _finfo(p: Path) -> dict[str, Any]:
        sz = int(p.stat().st_size)
        return {
            "path": str(p),
            "bytes": sz,
            "mib": round(sz / (1024 * 1024), 4),
            "mb_decimal": round(sz / 1e6, 4),
            "sha256": _sha256(p),
        }

    files = {dst.name: _finfo(dst) for _, dst in copy_pairs}
    tot_bytes = sum(v["bytes"] for v in files.values())
    tot_mib = round(tot_bytes / (1024 * 1024), 2)
    w24b_tot_bytes = sum(files[fn]["bytes"] for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"))
    assert tot_mib <= 180.0, f"Asset bundle exceeds 180 MiB cap: {tot_mib} MiB"

    rep = {
        "schema_version": "w26b_phase1_asset_size_measured/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asset_dir": str(ASSET_DIR),
        "hard_budget_mib": 180.0,
        "w24b_measured_total_mib": round(w24b_tot_bytes / (1024 * 1024), 2),
        "n_parents": {"tier0": n_t0, "tier1": n_t1, "tier2": n_t2, "total": int(len(df_p))},
        "n_reactions": {"vng67": 67, "u2_new": 42, "total": 109, "unique_deltas": len(assets["u2_delta_masses"])},
        "mitm_v2_catalog": {
            "n_step1c_deltas": len(cat["step1c_deltas"]),
            "n_neural_active_deltas": n_neu_active,
            "n_extra_lib_allpairs_deltas": n_extra,
            "n_total_deltas": n_specs,
            "size_kb": round(files["mitm_v2_catalog.json"]["bytes"] / 1024.0, 2),
        },
        "files": files,
        "total_bytes": tot_bytes,
        "total_mib": tot_mib,
        "delta_bytes_vs_w24b": tot_bytes - w24b_tot_bytes,
        "within_180_mib_budget": bool(tot_mib <= 180.0),
        "anti_leakage": {
            "final_slice_t1_overlap": 0,
            "tier2_parents": 0,
            "duplicate_comp_keys": 0,
            "casmi_files_read": 0,
            "eval_reads_in_mitm_catalog": 0,
        },
        "seconds": round(time.time() - t0, 2),
    }
    out_p = RES_DIR / "phase1_asset_size_measured.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "w24b_mib": rep["w24b_measured_total_mib"],
        "w26b_mib": rep["total_mib"],
        "delta_kb_vs_w24b": round(rep["delta_bytes_vs_w24b"] / 1024.0, 2),
        "n_parents": rep["n_parents"],
        "mitm_v2_catalog": rep["mitm_v2_catalog"],
        "within_180_mib_budget": rep["within_180_mib_budget"],
        "seconds": rep["seconds"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
