#!/usr/bin/env python3
"""Evaluate zero-parameter canonical monotonic calibrations of FIORA-timsTOF v2 (`u16_entropy`, `u16_hybrid`):
  - `rank_normal`: within-molecule Blom Gaussian rank score (0 free params, exact P3 blind=0 & stereo=0)
  - `sqrt`: pointwise sqrt(clip(s, 0, 1)) (0 free params, candidate-set independent)
  - `logit`: pointwise logit(clip(s, 1e-3, 1-1e-3)) (0 free params, candidate-set independent)

Tests S_sel `orth_s0_scorecard` (including unit-matched P1 nulls), nested 5-fold OOF `dev04_cube`
(0.492 & 0.494, additive & combined forward-physics slot), and `boardsim_ac dev_2_3` (`m7_probes.json`).
ZERO CASMI / ZERO `sealed_1_3` / ZERO `S_conf` reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import norm, rankdata  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_fiora_ik14_v2 import eval_all as EA  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _blom_rank_normal_1d(vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    fin = np.isfinite(vals)
    n = int(fin.sum())
    if n == 0:
        return out
    if n == 1 or float(np.nanstd(vals[fin])) <= 1e-12:
        out[fin] = 0.0
        return out
    rk = rankdata(vals[fin], method="average")
    p = (rk - 0.375) / (n + 0.25)
    out[fin] = norm.ppf(np.clip(p, 1e-6, 1.0 - 1e-6))
    return out


def apply_transform(df: pd.DataFrame, col: str, mode: str, group_cols: list[str]) -> np.ndarray:
    v = df[col].to_numpy(dtype=np.float64)
    if mode == "raw":
        return v
    if mode == "sqrt":
        return np.where(np.isfinite(v), np.sqrt(np.clip(v, 0.0, 1.0)), np.nan)
    if mode == "logit":
        c = np.clip(v, 1e-3, 1.0 - 1e-3)
        return np.where(np.isfinite(v), np.log(c / (1.0 - c)), np.nan)
    if mode == "rank_normal":
        out = np.full(len(v), np.nan, dtype=np.float64)
        for _, idx in df.groupby(group_cols, sort=False).groups.items():
            ii = np.asarray(idx, dtype=np.int64)
            out[ii] = _blom_rank_normal_1d(v[ii])
        return out
    raise ValueError(f"Unknown transform mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--p1-nulls", type=Path, required=True)
    ap.add_argument("--pack-mols", type=Path, default=OUT / "w18b_c2a_fiora_ik14_v2" / "pack" / "molecules.parquet")
    ap.add_argument("--base-col", type=str, default="fiora_u16_entropy")
    ap.add_argument("--transform", type=str, choices=["rank_normal", "sqrt", "logit"], required=True)
    ap.add_argument("--run-scorecard", action="store_true")
    ap.add_argument("--run-dev04", action="store_true")
    ap.add_argument("--run-boardsim", action="store_true")
    args = ap.parse_args()

    sig_name = f"{args.base_col}_{args.transform}"
    scores_df = pq.read_table(args.scores).to_pandas()
    bad_ds = set(scores_df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    assert not bad_ds, f"STRICT CASMI LOCK: {bad_ds}"

    scores_df[sig_name] = apply_transform(scores_df, args.base_col, args.transform, ["dataset", "molecule_id"])

    # Unit-matched P1 nulls written to a temporary parquet inside build/ (never in repo)
    p1_tmp = OUT / "w18b_c2a_fiora_ik14_v2" / "colab_out" / "full" / f"p1_nulls_{sig_name}.parquet"
    if args.run_scorecard:
        p1_df = pq.read_table(args.p1_nulls).to_pandas()
        src_p1 = "score_entropy" if "entropy" in args.base_col else "score"
        p1_df["score"] = apply_transform(p1_df, src_p1, args.transform, ["dataset", "molecule_id", "donor_molecule_id"])
        p1_df["score_entropy"] = p1_df["score"]
        p1_df.to_parquet(p1_tmp, index=False)

    ac_dev_lut, ac_bs_lut = EA._load_anacross_dev_luts()

    if args.run_scorecard:
        sc_res = EA.run_s_sel_scorecard(scores_df, p1_tmp, args.pack_mols, sig_name)
        out_p = OUT_DIR / f"s_sel_scorecard_{sig_name}.json"
        out_p.write_text(json.dumps(sc_res, indent=2, default=str) + "\n")
        EA.log(f"Saved {out_p.name} | gate_stage0.go={sc_res['gate_stage0']['go']}")

    dev_res = None
    if args.run_dev04:
        dev_res = EA.run_dev04_oof_eval(scores_df, sig_name, ac_dev_lut)
        out_p = OUT_DIR / f"dev04_oof_{sig_name}.json"
        out_p.write_text(json.dumps(dev_res, indent=2) + "\n")
        EA.log(f"Saved {out_p.name}")

    if args.run_boardsim:
        if dev_res is None:
            cand_p = OUT_DIR / f"dev04_oof_{sig_name}.json"
            if cand_p.is_file():
                dev_res = json.loads(cand_p.read_text())
        w492 = float(dev_res["stacks"]["base_0492"]["oof_mean_weight_for_timsbench"]) if dev_res else 0.0
        w494 = float(dev_res["stacks"]["base_0494_anacross"]["oof_mean_weight_for_timsbench"]) if dev_res else 0.0
        fa492 = float(dev_res["forward_slot_stacks"]["base_0492"]["oof_mean_alpha_for_timsbench"]) if dev_res else 0.0
        fa494 = float(dev_res["forward_slot_stacks"]["base_0494_anacross"]["oof_mean_alpha_for_timsbench"]) if dev_res else 0.0
        bs_res = EA.run_boardsim_eval(scores_df, sig_name, ac_bs_lut, w492, w494, fa492, fa494)
        out_p = OUT_DIR / f"boardsim_dev23_{sig_name}.json"
        out_p.write_text(json.dumps(bs_res, indent=2) + "\n")
        EA.log(f"Saved {out_p.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
