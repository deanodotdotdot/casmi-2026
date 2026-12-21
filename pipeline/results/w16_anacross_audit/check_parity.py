#!/usr/bin/env python3
"""0-CU CPU parity, tamper-detection, and dry-run verification for Wave 16 Exp 4A.

Checks:
  1. Packs 3 molecules across full_all, full_real, full_fallback, sconf_real.
  2. Verifies full_real and sconf_real have ZERO e180 relative entries in the packed store.
  3. Verifies full_fallback has n_rel_e180 == 0 whenever n_rel_real == 8.
  4. Runs colab_score_bundles.py --local-only on the 3-mol bundles and verifies:
     - finite potentials, exact P3 blind_max_abs == 0.0
     - fail-closed recon_digest + bundle_digest binding (verified normal + raises ValueError on row swap!)
  5. Runs colab_score_bundles.py --dry-run (0 CU) and verifies cumulative_cu_check PASS <= 2.50 CU
     for every configured GPU tier.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import slates as SL
from pipeline.paths import OUT
from pipeline.results.w16_anacross_audit.pack_bundles import compute_recon_digest

PARITY_DIR = OUT / "w16_anacross_audit" / "parity_smoke"
BUNDLES_DIR = PARITY_DIR / "bundles"
SCORED_DIR = PARITY_DIR / "scored"
SCRIPT_DIR = Path(__file__).resolve().parent


def verify_and_reconstruct(bundle_path: Path, z_path: Path, layout_path: Path, meta_df: pd.DataFrame) -> np.ndarray:
    """Fail-closed reconstruction verifying bundle_digest and recon_digest across bundle, z shard, and sidecars."""
    layout_str = layout_path.read_text()
    got_recon = compute_recon_digest(meta_df, layout_str)
    ident = SC.bundle_identity(bundle_path)
    if ident["recon_digest"] != got_recon:
        raise ValueError(f"recon_digest mismatch: bundle={ident['recon_digest'][:12]} != sidecars={got_recon[:12]}")
    with open(z_path, "rb") as fh:
        zf = np.load(fh, allow_pickle=False)
        z_ens = zf["z_ens"]
        z_dig = str(zf["bundle_digest"][0])
        z_rec = str(zf["recon_digest"][0])
    if z_dig != ident["bundle_digest"]:
        raise ValueError(f"bundle_digest mismatch: z={z_dig[:12]} != bundle={ident['bundle_digest'][:12]}")
    if z_rec != got_recon:
        raise ValueError(f"z recon_digest mismatch: z={z_rec[:12]} != sidecars={got_recon[:12]}")

    layout = json.loads(layout_str)
    refs = layout["refs"]
    contexts = layout["contexts"]
    zs: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs.setdefault((ci, si), {})[m] = z_ens[j, :k].astype(np.float64)
    ctx_pots: dict[int, np.ndarray] = {}
    for cx in contexts:
        ci = cx["ci"]
        n = len(cx["nodes"])
        n_specs = cx["n_specs"]
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        if n < 2 or n_specs == 0:
            ctx_pots[ci] = np.zeros(n, np.float64)
            continue
        phis = [SL.ls_potential(n, slates, [zs[(ci, si)][m] for m in range(len(slates))]) for si in range(n_specs)]
        ctx_pots[ci] = np.mean(phis, axis=0)
    out = np.zeros(len(meta_df), np.float64)
    for i, (ci, pos) in enumerate(zip(meta_df["ctx_id"].to_numpy(), meta_df["node_pos"].to_numpy())):
        out[i] = float(ctx_pots[int(ci)][int(pos)])
    return out


def main() -> None:
    PARITY_DIR.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    bundles = ["full_all", "full_real", "full_fallback", "sconf_real"]

    # 1. Pack 3 molecules (strict read-time dev filtering + full-shortlist S_conf exclusion + recon_digest)
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "pack_bundles.py"),
         "--out-dir", str(BUNDLES_DIR), "--bundles", *bundles, "--max-molecules", "3", "--n-proc", "4"],
        check=True,
    )
    pm = json.loads((BUNDLES_DIR / "pack_manifest.json").read_text())
    assert pm["casmi_files_read"] == 0 and pm["sealed_1_3_read"] == 0 and pm["external_check_read"] == 0
    assert pm["bundles"]["full_real"]["n_e180_relative_entries_in_store"] == 0, "full_real leaked e180!"
    assert pm["bundles"]["sconf_real"]["n_e180_relative_entries_in_store"] == 0, "sconf_real leaked e180!"

    fb_meta = pd.read_parquet(BUNDLES_DIR / "full_fallback_meta.parquet")
    full_real_slots = fb_meta[fb_meta["n_rel_real"] == 8]
    assert (full_real_slots["n_rel_e180"] == 0).all(), "fallback included e180 when 8 real existed!"
    fr_meta = pd.read_parquet(BUNDLES_DIR / "full_real_meta.parquet")
    assert (fr_meta["n_rel_e180"] == 0).all(), "full_real metadata has e180 > 0!"

    # 2. Local CPU score (0 CU)
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "colab_score_bundles.py"),
         "--local-only", "--bundles-dir", str(BUNDLES_DIR), "--out-dir", str(SCORED_DIR),
         "--bundles", *bundles, "--batch-units", "256"],
        check=True,
    )
    sm = json.loads((SCORED_DIR / "score_meta.json").read_text())
    pot_stats = {}
    for b in bundles:
        assert sm["bundles"][b]["blind_max_abs"] == 0.0, f"P3 blind non-zero for {b}!"
        mdf = pd.read_parquet(BUNDLES_DIR / f"{b}_meta.parquet")
        pots = verify_and_reconstruct(
            BUNDLES_DIR / f"{b}.npz", SCORED_DIR / f"{b}_z.npz", BUNDLES_DIR / f"{b}_layout.json", mdf
        )
        assert np.all(np.isfinite(pots)), f"non-finite potentials in {b}"
        pot_stats[b] = {
            "n_rows": int(len(pots)),
            "std": round(float(np.std(pots)), 6),
            "max_abs": round(float(np.max(np.abs(pots))), 6),
            "blind_max_abs": float(sm["bundles"][b]["blind_max_abs"]),
        }

    # 3. Fail-closed tamper test: swap two rows of full_all_meta and assert ValueError
    mdf_tamper = pd.read_parquet(BUNDLES_DIR / "full_all_meta.parquet").copy()
    if len(mdf_tamper) >= 2:
        r0 = mdf_tamper.iloc[0].copy()
        mdf_tamper.iloc[0] = mdf_tamper.iloc[1]
        mdf_tamper.iloc[1] = r0
        tamper_rejected = False
        try:
            verify_and_reconstruct(
                BUNDLES_DIR / "full_all.npz", SCORED_DIR / "full_all_z.npz",
                BUNDLES_DIR / "full_all_layout.json", mdf_tamper,
            )
        except ValueError:
            tamper_rejected = True
        assert tamper_rejected, "Tampered metadata was NOT rejected!"

    # 4. Launcher --dry-run (0 CU) with cumulative_cu_check verification
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "colab_score_bundles.py"),
         "--dry-run", "--bundles-dir", str(BUNDLES_DIR), "--out-dir", str(SCORED_DIR),
         "--bundles", *bundles],
        check=True,
    )
    dr = json.loads((SCORED_DIR / "dry_run_plan.json").read_text())
    assert dr["dry_run"] is True and dr["max_cu_budget"] <= 2.5
    cum_checks = {}
    for g, gres in dr["gpu_checks"].items():
        cc = gres.get("cumulative_cu_check")
        assert cc is not None and "projected_cumulative_cu" in cc, f"cumulative_cu_check missing for {g}: {cc}"
        assert float(cc["projected_cumulative_cu"]) <= float(cc["hard_cap_cu"]) + 1e-6, f"exceeds cap for {g}: {cc}"
        assert float(cc["hard_cap_cu"]) <= 2.50 + 1e-6, f"hard_cap_cu > 2.50 for {g}: {cc}"
        cum_checks[g] = {
            "prior_cu": float(cc["prior_cu"]),
            "segment_worst_cu": float(cc["segment_worst_cu"]),
            "startup_buffer_cu": float(cc["startup_buffer_cu"]),
            "projected_cumulative_cu": round(float(cc["projected_cumulative_cu"]), 4),
            "hard_cap_cu": float(cc["hard_cap_cu"]),
            "timeout_s": int(dr["launcher_plan"]["gpu_timeouts_s"][g]),
        }

    receipt = {
        "schema": "w16_anacross_parity_check/v2",
        "status": "PASS",
        "casmi_files_read": 0,
        "full_real_e180_entries": pm["bundles"]["full_real"]["n_e180_relative_entries_in_store"],
        "sconf_real_e180_entries": pm["bundles"]["sconf_real"]["n_e180_relative_entries_in_store"],
        "recon_digest_bound_and_tamper_tested": True,
        "pot_stats": pot_stats,
        "dry_run_cumulative_cu_checks": cum_checks,
    }
    out_p = SCRIPT_DIR / "parity_check.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"ALL PARITY + TAMPER + CUMULATIVE-CU CHECKS PASSED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
