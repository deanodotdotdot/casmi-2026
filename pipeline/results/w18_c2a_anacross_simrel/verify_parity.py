#!/usr/bin/env python3
"""0-CU pre-GPU parity, delta-reconstruction bit-exactness, tamper-rejection, and Colab dry-run check."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import slates as SL
from pipeline.paths import OUT
from pipeline.results.w18_c2a_anacross_simrel.pack_w18_bundles import FULL_ARMS, compute_recon_digest

SCRIPT_DIR = Path(__file__).resolve().parent
PARITY_ROOT = OUT / "w18_c2a_anacross_simrel" / "parity_smoke"


def reconstruct_ctx_pots(bundles_dir: Path, scored_dir: Path, name: str) -> tuple[dict[int, np.ndarray], dict[int, bool], pd.DataFrame]:
    """Fail-closed reconstruction of per-context potentials for bundle `name`."""
    bpath = bundles_dir / f"{name}.npz"
    zpath = scored_dir / f"{name}_z.npz"
    lpath = bundles_dir / f"{name}_layout.json"
    mpath = bundles_dir / f"{name}_meta.parquet"
    layout_str = lpath.read_text()
    meta_df = pd.read_parquet(mpath)
    got_recon = compute_recon_digest(meta_df, layout_str)
    ident = SC.bundle_identity(bpath)
    if ident["recon_digest"] != got_recon:
        raise ValueError(f"{name}: recon_digest mismatch")
    with open(zpath, "rb") as fh:
        zf = np.load(fh, allow_pickle=False)
        z_ens = zf["z_ens"]
        if str(zf["bundle_digest"][0]) != ident["bundle_digest"]:
            raise ValueError(f"{name}: bundle_digest mismatch")
        if str(zf["recon_digest"][0]) != got_recon:
            raise ValueError(f"{name}: z recon_digest mismatch")
    layout = json.loads(layout_str)
    refs = layout["refs"]
    contexts = layout["contexts"]
    zs: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for j, (ci, _qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs.setdefault((ci, si), {})[m] = z_ens[j, :k].astype(np.float64)

    ctx_pots: dict[int, np.ndarray] = {}
    ctx_valid: dict[int, bool] = {}
    for cx in contexts:
        ci = int(cx["ci"])
        n = len(cx["nodes"])
        n_specs = int(cx["n_specs_per_q"][0]) if cx["n_specs_per_q"] else 0
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        if n < 2 or n_specs == 0:
            ctx_pots[ci] = np.zeros(n, np.float64)
            ctx_valid[ci] = False
            continue
        phis = [SL.ls_potential(n, slates, [zs[(ci, si)][m] for m in range(len(slates))]) for si in range(n_specs)]
        ph = np.mean(phis, axis=0)
        ok = bool(np.all(np.isfinite(ph)) and float(np.std(ph)) > PS.STD_EPS)
        ctx_pots[ci] = ph if ok else np.zeros(n, np.float64)
        ctx_valid[ci] = ok
    return ctx_pots, ctx_valid, meta_df


def reconstruct_full_arm_df(
    bundles_dir: Path,
    scored_dir: Path,
    arm: str,
    cache: dict[str, tuple[dict[int, np.ndarray], dict[int, bool], pd.DataFrame]],
) -> pd.DataFrame:
    """Reconstruct complete per-row potentials for `arm`, resolving delta-reused contexts from source bundles."""
    if arm not in cache:
        cache[arm] = reconstruct_ctx_pots(bundles_dir, scored_dir, arm)
    _, _, meta_df = cache[arm]
    needed_sources = sorted(set(meta_df["source_bundle"].astype(str)))
    for sb in needed_sources:
        if sb not in cache:
            cache[sb] = reconstruct_ctx_pots(bundles_dir, scored_dir, sb)

    pots = np.zeros(len(meta_df), np.float64)
    cov = np.zeros(len(meta_df), bool)
    for i, r in enumerate(meta_df.itertuples(index=False)):
        sb = str(r.source_bundle)
        ci = int(r.ctx_id) if int(r.ctx_id) >= 0 else int(r.parent_ctx_id)
        pos = int(r.node_pos) if int(r.node_pos) >= 0 else int(r.parent_node_pos)
        cp, cv, _ = cache[sb]
        if cv[ci]:
            pots[i] = float(cp[ci][pos])
            cov[i] = True
    out = meta_df.copy()
    out["pot"] = pots
    out["covered"] = cov
    return out


def main() -> None:
    PARITY_ROOT.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    delta_b = PARITY_ROOT / "delta_bundles"
    delta_s = PARITY_ROOT / "delta_scored"
    full_b = PARITY_ROOT / "full_bundles"
    full_s = PARITY_ROOT / "full_scored"
    arm_b_dir = PARITY_ROOT / "arm_b"

    # 1. Pack 3 molecules with delta=True and delta=False
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "pack_w18_bundles.py"),
         "--out-dir", str(delta_b), "--arm-b-dir", str(arm_b_dir),
         "--skip-p1p2", "--max-molecules", "3", "--n-proc", "4"],
        check=True,
    )
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "pack_w18_bundles.py"),
         "--out-dir", str(full_b), "--arm-b-dir", str(arm_b_dir),
         "--no-delta", "--skip-p1p2", "--skip-arm-b-export", "--max-molecules", "3", "--n-proc", "4"],
        check=True,
    )

    pm = json.loads((delta_b / "pack_manifest.json").read_text())
    assert pm["casmi_files_read"] == 0 and pm["sealed_1_3_read"] == 0 and pm["external_check_read"] == 0
    assert pm["locked_paths_opened"] == 0

    # 2. Score both locally on CPU (0 CU)
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "colab_run_w18.py"),
         "--local-only", "--bundles-dir", str(delta_b), "--out-dir", str(delta_s),
         "--bundles", *FULL_ARMS, "--batch-units", "256"],
        check=True,
    )
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "colab_run_w18.py"),
         "--local-only", "--bundles-dir", str(full_b), "--out-dir", str(full_s),
         "--bundles", *FULL_ARMS, "--batch-units", "256"],
        check=True,
    )

    sm_d = json.loads((delta_s / "score_meta.json").read_text())
    cache_d: dict[str, Any] = {}
    cache_f: dict[str, Any] = {}
    diffs: dict[str, Any] = {}
    for arm in FULL_ARMS:
        assert sm_d["bundles"][arm]["blind_max_abs"] == 0.0, f"P3 blind non-zero for {arm}!"
        df_d = reconstruct_full_arm_df(delta_b, delta_s, arm, cache_d)
        df_f = reconstruct_full_arm_df(full_b, full_s, arm, cache_f)
        assert len(df_d) == len(df_f)
        assert (df_d["orig_row"].to_numpy() == df_f["orig_row"].to_numpy()).all()
        assert (df_d["covered"].to_numpy() == df_f["covered"].to_numpy()).all()
        max_diff = float(np.max(np.abs(df_d["pot"].to_numpy() - df_f["pot"].to_numpy())))
        assert max_diff < 1e-6, f"Delta vs full mismatch for {arm}: {max_diff}"
        diffs[arm] = {
            "n_rows": int(len(df_d)),
            "delta_ctx_packed": int(pm["bundles"][arm]["n_contexts_packed"]),
            "max_abs_diff_delta_vs_full": max_diff,
            "blind_max_abs": float(sm_d["bundles"][arm]["blind_max_abs"]),
        }

    # 3. Fail-closed tamper test: swap 2 rows of base_full_all_meta.parquet -> must raise ValueError
    m_orig = pd.read_parquet(delta_b / "base_full_all_meta.parquet")
    m_bad = m_orig.copy()
    if len(m_bad) >= 2:
        r0 = m_bad.iloc[0].copy()
        m_bad.iloc[0] = m_bad.iloc[1]
        m_bad.iloc[1] = r0
        m_bad.to_parquet(delta_b / "base_full_all_meta.parquet", index=False)
        tamper_rejected = False
        try:
            reconstruct_ctx_pots(delta_b, delta_s, "base_full_all")
        except ValueError:
            tamper_rejected = True
        finally:
            m_orig.to_parquet(delta_b / "base_full_all_meta.parquet", index=False)
        assert tamper_rejected, "Tampered metadata was NOT rejected!"

    # 4. Dry-run Colab check (0 CU) + verify code tarball includes orth_anacross, subformula_ranker, glacier
    subprocess.run(
        [py, "-I", str(SCRIPT_DIR / "colab_run_w18.py"),
         "--dry-run", "--bundles-dir", str(delta_b), "--arm-b-dir", str(arm_b_dir),
         "--out-dir", str(delta_s), "--bundles", *FULL_ARMS, "--run-arm-b"],
        check=True,
    )
    dr = json.loads((delta_s / "dry_run_plan.json").read_text())
    assert dr["dry_run"] is True and dr["max_cu_budget"] <= 6.0
    tar_p = Path(dr["gpu_checks"]["L4"]["tarball_path"])
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
    has_ac = any("pipeline/orth_anacross/scoring.py" in n for n in names)
    has_sr = any("pipeline/subformula_ranker/" in n for n in names)
    has_g2 = any("pipeline/glacier/simulate_coconut_parents.py" in n for n in names)
    assert has_ac and has_sr and has_g2, f"Missing dirs in code tarball: ac={has_ac} sr={has_sr} g2={has_g2}"

    cum_checks = {}
    for g, gres in dr["gpu_checks"].items():
        cc = gres["cumulative_cu_check"]
        assert float(cc["projected_cumulative_cu"]) <= 6.0 + 1e-6
        cum_checks[g] = cc

    receipt = {
        "schema": "w18_c2a_parity_check/v1",
        "status": "PASS",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "external_check_read": 0,
        "delta_vs_full_parity": diffs,
        "tamper_rejected": True,
        "code_tarball_has_orth_anacross": has_ac,
        "code_tarball_has_subformula_ranker": has_sr,
        "code_tarball_has_glacier": has_g2,
        "dry_run_cumulative_cu_checks": cum_checks,
    }
    out_p = SCRIPT_DIR / "parity_check.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PARITY CHECK PASS -> {out_p}", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
