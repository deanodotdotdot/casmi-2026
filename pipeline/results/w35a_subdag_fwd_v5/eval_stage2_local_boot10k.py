"""Local `0.0 CU` `n_boot=10,000` paired-bootstrap & FP32 bundle-parity verification for Wave 35A Stage-2.

Reproduces `pipeline/results/w35a_subdag_fwd_v5/eval_stage2_local_boot10k.json` from the saved
`s2a_dev04_scores.parquet`, `s2b_unseen_dev04_scores.parquet`, and `dev04_bundle/molecules.parquet`
metadata, and independently verifies bit-exact (`0.0`) CPU FP32 parity of `subdag_v5_s1_s2_ens50.pt`
against `0.5 * (subdag_best.pt + subdag_v5_s2b_fulldata_best.pt)` via `pipeline.subdag_fwd`.

Zero CASMI reads, zero `sealed_1_3` reads, `weights_only=True`, `MASS_SPEC_DISABLE_FAST_CHEM=1` safe.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

import pipeline.subdag_fwd as SF
from pipeline.results.w35a_subdag_fwd_v5.colab_run_w35a_s2 import DEFAULT_DEV04_BUNDLE
from pipeline.results.w35a_subdag_fwd_v5.eval_stage2 import _summarize_dev04_slices

DEFAULT_S1_CKPT = Path("build/w35a_subdag_fwd_v5/colab_out/full/subdag_best.pt")
DEFAULT_S2B_CKPT = Path("build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/subdag_v5_s2b_fulldata_best.pt")
DEFAULT_ENS_CKPT = Path("build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/subdag_v5_s1_s2_ens50.pt")
DEFAULT_S2A_SCORES = Path("build/w35a_subdag_fwd_v5/stage2/colab_out/s2a/s2a_dev04_scores.parquet")
DEFAULT_S2B_SCORES = Path("build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/s2b_unseen_dev04_scores.parquet")
DEFAULT_OUT = Path("pipeline/results/w35a_subdag_fwd_v5/eval_stage2_local_boot10k.json")


def _guard_no_casmi(path: Path) -> Path:
    s = str(path.resolve()).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def run_verification(
    *,
    dev04_bundle: Path = Path(DEFAULT_DEV04_BUNDLE),
    s1_ckpt: Path = DEFAULT_S1_CKPT,
    s2b_ckpt: Path = DEFAULT_S2B_CKPT,
    ens_ckpt: Path = DEFAULT_ENS_CKPT,
    s2a_scores: Path = DEFAULT_S2A_SCORES,
    s2b_scores: Path = DEFAULT_S2B_SCORES,
    out_json: Path = DEFAULT_OUT,
    n_boot: int = 10000,
) -> dict[str, Any]:
    for p in (dev04_bundle, s1_ckpt, s2b_ckpt, ens_ckpt, s2a_scores, s2b_scores, out_json):
        _guard_no_casmi(p)

    mols_path = dev04_bundle / "molecules.parquet"
    s2b_df = pd.read_parquet(s2b_scores)
    tb = s2b_df[s2b_df["dataset"] == "timsbench_plant_standards"].copy()
    tb_bundle_diag: dict[str, Any] = {}
    for m in ("hybrid", "entropy", "cosine"):
        a = tb[f"ens50_bundle_{m}"].to_numpy(dtype=np.float64)
        b = tb[f"ens50_{m}"].to_numpy(dtype=np.float64)
        diff = np.abs(a - b)
        r = float(np.corrcoef(a, b)[0, 1])
        tb_bundle_diag[m] = {
            "n_rows": int(len(tb)),
            "pearson_r": round(r, 7),
            "mean_abs_diff": round(float(diff.mean()), 7),
            "p99_abs_diff": round(float(np.quantile(diff, 0.99)), 7),
            "max_abs_diff": round(float(diff.max()), 7),
        }

    mols = ["M1", "M1", "M2", "M2"]
    smis = [
        "C[C@@H](O)C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    ]
    q = {
        "M1": [
            {
                "mz": [73.0284, 91.0390, 121.0284, 139.0390],
                "inten": [0.4, 0.9, 1.0, 0.5],
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": 181.0495,
                "ce_ev": 30.0,
            }
        ],
        "M2": [
            {
                "mz": [153.0182, 229.0495, 257.0444, 285.0393],
                "inten": [0.5, 0.7, 1.0, 0.8],
                "adduct": "[M+Na]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": 325.0319,
                "ce_ev": None,
            }
        ],
    }
    v_s1, _, _ = SF.score_queries_subdag(s1_ckpt, mols, smis, q, metric="entropy", batch_size=4, n_proc=1, devices=["cpu"])
    v_s2b, _, _ = SF.score_queries_subdag(s2b_ckpt, mols, smis, q, metric="entropy", batch_size=4, n_proc=1, devices=["cpu"])
    v_ens, _, info_ens = SF.score_queries_subdag(ens_ckpt, mols, smis, q, batch_size=4, n_proc=1, devices=["cpu"])
    fp32_bundle_diff = float(np.max(np.abs(v_ens - 0.5 * (v_s1 + v_s2b))))
    if fp32_bundle_diff != 0.0:
        raise AssertionError(f"Expected exact 0.0 FP32 bundle parity, got {fp32_bundle_diff}")

    mols_meta = pd.read_parquet(mols_path)
    m_cols = [c for c in ("dataset", "molecule_id", "has_na_k", "adducts_csv", "polarity", "neutral_mass") if c in mols_meta.columns]
    s2a_df = pd.read_parquet(s2a_scores)
    s2a_eval = s2a_df.merge(mols_meta[m_cols], on=["dataset", "molecule_id"], how="left")
    s2b_eval = s2b_df.merge(mols_meta[m_cols], on=["dataset", "molecule_id"], how="left")

    boot10k: dict[str, Any] = {
        "schema_version": "w35a_stage2_local_boot10k/v1",
        "n_boot": int(n_boot),
        "remote_bf16_timsbench_bundle_vs_avg": tb_bundle_diag,
        "real_24_9m_pipeline_subdag_fwd_fp32_bundle_max_abs_diff": fp32_bundle_diff,
        "real_24_9m_pipeline_subdag_fwd_ens_info": info_ens,
        "s2a_leakfree_vs_s1": {
            "s2a_solo": _summarize_dev04_slices(s2a_eval, "s2a", "s1", n_boot=n_boot),
            "ens50_s1_s2a": _summarize_dev04_slices(s2a_eval, "ens50", "s1", n_boot=n_boot),
        },
        "s2b_unseen_vs_s1": {
            "s2b_solo": _summarize_dev04_slices(s2b_eval, "s2b", "s1", n_boot=n_boot),
            "ens50_s1_s2b": _summarize_dev04_slices(s2b_eval, "ens50", "s1", n_boot=n_boot),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(boot10k, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return boot10k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local 0.0 CU n_boot=10,000 + FP32 bundle parity verification for Wave 35A Stage-2.")
    ap.add_argument("--dev04-bundle", type=Path, default=Path(DEFAULT_DEV04_BUNDLE))
    ap.add_argument("--s1-ckpt", type=Path, default=DEFAULT_S1_CKPT)
    ap.add_argument("--s2b-ckpt", type=Path, default=DEFAULT_S2B_CKPT)
    ap.add_argument("--ens-ckpt", type=Path, default=DEFAULT_ENS_CKPT)
    ap.add_argument("--s2a-scores", type=Path, default=DEFAULT_S2A_SCORES)
    ap.add_argument("--s2b-scores", type=Path, default=DEFAULT_S2B_SCORES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    res = run_verification(
        dev04_bundle=args.dev04_bundle,
        s1_ckpt=args.s1_ckpt,
        s2b_ckpt=args.s2b_ckpt,
        ens_ckpt=args.ens_ckpt,
        s2a_scores=args.s2a_scores,
        s2b_scores=args.s2b_scores,
        out_json=args.out,
        n_boot=args.n_boot,
    )
    print(
        f"Wrote {args.out} | n_boot={res['n_boot']} | "
        f"fp32_bundle_diff={res['real_24_9m_pipeline_subdag_fwd_fp32_bundle_max_abs_diff']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
