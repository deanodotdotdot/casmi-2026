"""Run official `judge.py cube --tier dev04` for Part A, Part B, and Combined A+B.

Materializes a temporary writable copy of `dev04_cube` strictly under
`OUT/track1_bpi_snr/eval_cube/` (never touching main's `build/`), registers the
strict 5-fold OOF Part A re-pooled channels and Part B `bpi_ratio_score` channel,
sweeps Part B OOF weight `w >= 0` (`0%` shrinkage), and invokes `pipeline/evaluation/judge.py cube`
to emit tamper-proof official judge JSON records:
  - `pipeline/results/track1_bpi_snr/judge_part_a_dev04.json`
  - `pipeline/results/track1_bpi_snr/judge_part_b_dev04.json`
  - `pipeline/results/track1_bpi_snr/judge_part_ab_dev04.json`
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import bpi_snr as B
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1_bpi_snr.eval_part_a import load_per_spec_caches, repool_channels


def _prepare_writable_cube(dst: Path) -> None:
    import os
    src = INPUTS / "dev04_cube"
    if dst.exists():
        for root_p, dirs, files in os.walk(dst):
            os.chmod(root_p, 0o755)
            for fn in files:
                os.chmod(Path(root_p) / fn, 0o644)
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("manifest.json", "molecules.parquet", "base_candidates.parquet"):
        shutil.copyfile(src / fn, dst / fn)
    for sub in ("baselines", "combiners"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for p in (src / sub).iterdir():
            if p.is_file():
                shutil.copyfile(p, dst / sub / p.name)
    (dst / "channels").mkdir(parents=True, exist_ok=True)
    for ch in ("ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"):
        shutil.copyfile(src / "channels" / f"{ch}.parquet", dst / "channels" / f"{ch}.parquet")


def _run_judge(cube_dir: Path, spec_dict: dict, out_json: Path, work_dir: Path) -> dict:
    spec_path = work_dir / f"{spec_dict['name']}_spec.json"
    spec_path.write_text(json.dumps(spec_dict, indent=2) + "\n")
    cmd = [
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "cube",
        "--cube", str(cube_dir),
        "--tier", "dev04",
        "--baseline", "wave_d_s4_t1a",
        "--spec", str(spec_path),
        "--branch", "exp-w1-bpi-snr",
        "--track", "track1",
        "--out-json", str(out_json),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return json.loads(out_json.read_text())


def main() -> None:
    res_dir = ROOT / "pipeline" / "results" / "track1_bpi_snr"
    work_dir = OUT / "track1_bpi_snr"
    eval_cube = work_dir / "eval_cube"

    print("[Judge] Preparing writable worktree cube copy...")
    _prepare_writable_cube(eval_cube)

    manifest, mols_df, base_df, base_chans = DC.load_cube(
        eval_cube, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    base_pm = J._load_frozen_baseline(eval_cube, manifest, "wave_d_s4_t1a")
    assert base_pm is not None
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=eval_cube)
    slices = J.build_slice_masks(mols_df, tier="dev04")

    # 1. Build Part A OOF-selected channels from part_a_all4_sweep.json
    sweep_a = json.loads((res_dir / "part_a_all4_sweep.json").read_text())
    oof_choices = sweep_a["oof_choices"]
    cfg_by_name = {r["name"]: B.BpiSnrConfig(**r["cfg"]) for r in sweep_a["all_configs"]}
    caches = load_per_spec_caches(work_dir / "per_spec", list(DC.NP_DATASETS))

    # Map each base_df row to its molecule's fold
    mol_fold = dict(zip(
        zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)),
        mols_df["fold"].astype(str),
    ))
    row_folds = np.array(
        [mol_fold.get((d, m), "external_check") for d, m in zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str))]
    )

    rk_oof = base_chans["ranker_ens4"].copy()
    fl_oof = base_chans["flare_v1_v2"].copy()
    g2_oof = base_chans["glacier_v2"].copy()

    for f, cname in oof_choices.items():
        ch_f = repool_channels(base_chans, caches, cfg_by_name[cname], apply_to=("ranker", "flare", "glacier"))
        fmask = row_folds == f
        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
            rk_oof.loc[fmask, col] = ch_f["ranker_ens4"].loc[fmask, col].to_numpy()
        for col in ("flare_v1_score_legacy", "flare_v2_score_fe"):
            fl_oof.loc[fmask, col] = ch_f["flare_v1_v2"].loc[fmask, col].to_numpy()
        g2_oof.loc[fmask, "g2_hybrid"] = ch_f["glacier_v2"].loc[fmask, "g2_hybrid"].to_numpy()

    # Register Part A channels
    rk_p = work_dir / "chan_bpi_ranker_oof.parquet"
    fl_p = work_dir / "chan_bpi_flare_oof.parquet"
    g2_p = work_dir / "chan_bpi_glacier_oof.parquet"
    rk_oof.to_parquet(rk_p, index=False)
    fl_oof.to_parquet(fl_p, index=False)
    g2_oof.to_parquet(g2_p, index=False)
    DC.register_channel(eval_cube, "bpi_ranker_oof", rk_p)
    DC.register_channel(eval_cube, "bpi_flare_oof", fl_p)
    DC.register_channel(eval_cube, "bpi_glacier_oof", g2_p)

    # 2. Register Part B channel & select OOF w >= 0 on np_0_4 noref
    pb_p = work_dir / "part_b_channel.parquet"
    DC.register_channel(eval_cube, "bpi_ratio", pb_p)

    # Reload with bpi_ratio to do strict 5-fold OOF w selection on np_0_4 noref
    _, _, _, chans_b = DC.load_cube(
        eval_cube, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a", "bpi_ratio"]
    )
    w_grid = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
    pms_b: dict[float, pd.DataFrame] = {}
    for w in w_grid:
        sp_w = dict(spec)
        sp_w["aprior_col"] = ["bpi_ratio", "bpi_ratio_score"]
        sp_w["aprior_weight"] = float(w)
        sp_w["aprior_keep1"] = False
        pms_b[w] = J.score_arrangement_on_cube(mols_df, base_df, chans_b, sp_w, tier="dev04", modes=("noref",), cube_dir=eval_cube)

    np_mask = slices["np_0_4"]
    folds = mols_df["fold"].astype(str).to_numpy()
    base_rr = base_pm["rr_noref"].to_numpy(dtype=np.float64)
    oof_w_b: dict[str, float] = {}
    for f in ("0", "1", "2", "3", "4"):
        tr = np_mask & (folds != f) & np.isfinite(base_rr)
        best_w, best_v = 0.0, -1e9
        for w in w_grid:
            rr = pms_b[w]["rr_noref"].to_numpy(dtype=np.float64)
            ok = tr & np.isfinite(rr)
            v = float(np.mean(rr[ok] - base_rr[ok]))
            if v > best_v + 1e-12:
                best_v, best_w = v, w
        oof_w_b[f] = best_w
    print(f"[Part B] 5-fold OOF weights (np_0_4 noref): {oof_w_b}")
    # Also compute a scaled OOF column so judge.py applies exact fold-specific w_f (with aprior_weight=1.0)
    pb_df = pq.read_table(pb_p).to_pandas()
    w_per_row = np.array([oof_w_b.get(f, 0.0) for f in row_folds], dtype=np.float64)
    pb_df["bpi_ratio_oof"] = pb_df["bpi_ratio_score"].to_numpy(dtype=np.float64) * w_per_row
    pb_oof_p = work_dir / "part_b_oof_channel.parquet"
    pb_df.to_parquet(pb_oof_p, index=False)
    DC.register_channel(eval_cube, "bpi_ratio_oof", pb_oof_p)

    # Save Part B OOF summary
    diag_b = json.loads((res_dir / "part_b_diagnostics.json").read_text())
    diag_b["oof_weights_np04_noref"] = oof_w_b
    diag_b["in_sample_np04_noref_by_w"] = {
        str(w): round(float(np.mean((pms_b[w]["rr_noref"].to_numpy() - base_rr)[np_mask & np.isfinite(base_rr)])), 6)
        for w in w_grid
    }
    (res_dir / "part_b_diagnostics.json").write_text(json.dumps(diag_b, indent=2) + "\n")

    # 3. Official judge.py cube runs!
    spec_a = dict(spec)
    spec_a["name"] = "exp-w1-bpi-snr-partA-oof"
    spec_a["ranker_cols"] = [
        ["bpi_ranker_oof", "cos_A_ema"],
        ["bpi_ranker_oof", "cos_B_ema"],
        ["bpi_ranker_oof", "cos_sim67"],
        ["bpi_ranker_oof", "cos_final30B"],
    ]
    spec_a["glacier_col"] = ["bpi_glacier_oof", "g2_hybrid"]
    spec_a["flare_v1_col"] = ["bpi_flare_oof", "flare_v1_score_legacy"]
    spec_a["flare_v2_col"] = ["bpi_flare_oof", "flare_v2_score_fe"]

    spec_b = dict(spec)
    spec_b["name"] = "exp-w1-bpi-snr-partB-oof"
    spec_b["aprior_col"] = ["bpi_ratio_oof", "bpi_ratio_oof"]
    spec_b["aprior_weight"] = 1.0
    spec_b["aprior_keep1"] = False

    spec_ab = dict(spec_a)
    spec_ab["name"] = "exp-w1-bpi-snr-partAB-oof"
    spec_ab["aprior_col"] = ["bpi_ratio_oof", "bpi_ratio_oof"]
    spec_ab["aprior_weight"] = 1.0
    spec_ab["aprior_keep1"] = False

    print("\n=== Running Official judge.py: Part A (BPI SNR Pooling OOF) ===")
    _run_judge(eval_cube, spec_a, res_dir / "judge_part_a_dev04.json", work_dir)

    print("\n=== Running Official judge.py: Part B (Cross-Adduct BPI Ratio OOF) ===")
    _run_judge(eval_cube, spec_b, res_dir / "judge_part_b_dev04.json", work_dir)

    print("\n=== Running Official judge.py: Combined Part A + Part B (OOF) ===")
    _run_judge(eval_cube, spec_ab, res_dir / "judge_part_ab_dev04.json", work_dir)


if __name__ == "__main__":
    main()
