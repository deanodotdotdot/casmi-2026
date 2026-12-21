"""Evaluate T29 DPO-post-trained W13-C1 checkpoint on `dev04_cube` (`0 CU`, `0` CASMI reads).

Strictly uses `cand["in_shortlist"]` (NEVER `ctx["short"]`), `fold in {"0", "1", "2", "3", "4"}`,
`assert_no_casmi(...)`, `per_candidate_formula=True`, and `infer_missing_adduct=True`, comparing
directly molecule-by-molecule against shipped `w13c1_v2_dev04_scores_t07.parquet`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation.dev04_cube import (  # noqa: E402
    DEFAULT_SHARED_CUBE,
    DEV_DATASETS,
    assert_no_casmi,
    load_cube,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    SubformulaRankerScorer,
    _zscore_1d,
    apply_variance_locked_blend,
)

BASE_T07_SCORES = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
DEFAULT_OUT_DIR = OUT / "w14_t29_w13c1_dpo_cho"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _mrr_from_scores(
    scores: np.ndarray,
    is_ans: np.ndarray,
    mol_idx: np.ndarray,
    n_mol: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-molecule `(top1, mrr)` arrays (NaN where molecule has no answer in shortlist)."""
    top1 = np.full(n_mol, np.nan, dtype=np.float64)
    mrr = np.full(n_mol, np.nan, dtype=np.float64)
    order = np.argsort(mol_idx, kind="mergesort")
    m_sorted = mol_idx[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if a >= b:
            continue
        idx = order[a:b]
        ans_m = is_ans[idx]
        if not np.any(ans_m):
            continue
        sc = np.nan_to_num(scores[idx], nan=-1e12)
        ans_best = float(np.max(sc[ans_m]))
        strictly_better = int(np.sum(sc > ans_best))
        ties = int(np.sum(sc == ans_best))
        # Mid-rank for ties
        rank = strictly_better + 0.5 * (ties + 1)
        top1[mi] = 1.0 if (strictly_better == 0 and ties == 1) else (1.0 / ties if strictly_better == 0 else 0.0)
        mrr[mi] = 1.0 / rank
    return top1, mrr


def _paired_boot(base_arr: np.ndarray, post_arr: np.ndarray, *, n_boot: int = 2000, seed: int = 20261206) -> dict[str, Any]:
    ok = np.isfinite(base_arr) & np.isfinite(post_arr)
    b = base_arr[ok]
    p = post_arr[ok]
    if b.size == 0:
        return {"n": 0, "base": 0.0, "post": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    d = p - b
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, b.size, size=(int(n_boot), b.size))
    bd = d[idx].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n": int(b.size),
        "base": round(float(b.mean()), 5),
        "post": round(float(p.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "wins": int(np.sum(d > 1e-9)),
        "losses": int(np.sum(d < -1e-9)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument(
        "--datasets",
        type=str,
        default="enveda_natural_products,timsbench_plant_standards",
        help="Comma-separated dev04 datasets to evaluate",
    )
    ap.add_argument("--blend-weight", type=float, default=0.08)
    ap.add_argument("--h1-frac", type=float, default=0.25)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-parquet", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cpu", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    assert_no_casmi(datasets)
    for d in datasets:
        if d not in DEV_DATASETS:
            raise ValueError(f"Dataset {d!r} not in DEV_DATASETS={DEV_DATASETS}")

    mols_df = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    if "fold" in mols_df.columns:
        mols_df = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    mols_df = mols_df[mols_df["dataset"].isin(datasets)].reset_index(drop=True)
    assert_no_casmi(mols_df["dataset"].unique().tolist())

    cands_df = pq.read_table(
        DEFAULT_SHARED_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "is_answer"],
    ).to_pandas()
    allowed_pairs = set(zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)))
    # STRICTLY use cand["in_shortlist"] (NEVER ctx["short"])!
    in_allowed = np.asarray(
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))
        ],
        dtype=bool,
    )
    sl_df = cands_df[cands_df["in_shortlist"].astype(bool).to_numpy() & in_allowed].reset_index(drop=True)

    # Load baseline shipped T07 scores
    base_df = pq.read_table(BASE_T07_SCORES).to_pandas()
    base_df = base_df[base_df["dataset"].isin(datasets)].copy()
    base_map: dict[tuple[str, str, str, int], tuple[float, float]] = {}
    for d, m, k, r, h2v, h1v in zip(
        base_df["dataset"].astype(str),
        base_df["molecule_id"].astype(str),
        base_df["key"].astype(str),
        base_df["orig_row"].astype(int),
        base_df["h2"].astype(float),
        base_df["h1_bce"].astype(float),
    ):
        base_map[(d, m, k, r)] = (h2v, h1v)

    # Load dev04 spectra (0 CASMI reads)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        ).to_pandas()
        ds_ids = set(mols_df[mols_df["dataset"] == ds]["molecule_id"].astype(str))
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(ds_ids)]
        for _, r in sdf.iterrows():
            pair = (ds, str(r["molecule_id"]))
            spec_by_pair.setdefault(pair, []).append(
                {
                    "mzs": np.asarray(r["ms2_mzs"], dtype=np.float64),
                    "intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                    "precursor_mz": float(r["precursor_mz"]),
                    "adduct": str(r["adduct"]),
                    "collision_energy_ev": r["collision_energy_ev"],
                }
            )

    pairs = sorted(set(zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))))
    pair_to_mi = {p: i for i, p in enumerate(pairs)}
    mol_short = np.array(
        [pair_to_mi[(str(d), str(m))] for d, m in zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))],
        dtype=np.int64,
    )
    smiles_short = sl_df["smiles"].astype(str).tolist()
    mol_spectra = {pair_to_mi[p]: spec_by_pair[p] for p in pairs if p in spec_by_pair}

    _log(f"Scoring {len(sl_df):,} shortlist rows across {len(pairs):,} molecules ({datasets}) with {args.ckpt}")
    scorer = SubformulaRankerScorer(args.ckpt, device=args.device, use_amp=(args.device == "cuda"))
    raw = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=len(pairs),
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    post_h2 = raw["h2"]
    post_h1 = raw["h1_bce"]
    post_zh2 = raw["z_h2"]
    post_zh1 = raw["z_h1_bce"]
    post_h12 = (1.0 - float(args.h1_frac)) * post_zh2 + float(args.h1_frac) * post_zh1

    # Align baseline T07 scores & compute per-mol z-scores over the exact same shortlist
    base_h2 = np.full(len(sl_df), np.nan, dtype=np.float64)
    base_h1 = np.full(len(sl_df), np.nan, dtype=np.float64)
    for i, (d, m, k, r) in enumerate(
        zip(
            sl_df["dataset"].astype(str),
            sl_df["molecule_id"].astype(str),
            sl_df["key"].astype(str),
            sl_df["orig_row"].astype(int),
        )
    ):
        bv = base_map.get((d, m, k, r))
        if bv is not None:
            base_h2[i], base_h1[i] = bv

    base_zh2 = np.zeros(len(sl_df), dtype=np.float64)
    base_zh1 = np.zeros(len(sl_df), dtype=np.float64)
    order = np.argsort(mol_short, kind="mergesort")
    m_sorted = mol_short[order]
    starts = np.searchsorted(m_sorted, np.arange(len(pairs)))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(len(pairs)):
        idx = order[int(starts[mi]) : int(ends[mi])]
        base_zh2[idx] = _zscore_1d(base_h2[idx])
        base_zh1[idx] = _zscore_1d(base_h1[idx])
    base_h12 = (1.0 - float(args.h1_frac)) * base_zh2 + float(args.h1_frac) * base_zh1

    if args.out_parquet is not None:
        args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
        out_df = sl_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
        out_df["h2"] = post_h2
        out_df["h1_bce"] = post_h1
        out_df["z_h2"] = post_zh2
        out_df["z_h1_bce"] = post_zh1
        pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), args.out_parquet, compression="zstd")

    # Standalone W13-C1 metrics per dataset
    is_ans = sl_df["is_answer"].astype(bool).to_numpy()
    pair_ds = np.array([p[0] for p in pairs])

    standalone_results: dict[str, Any] = {}
    for ch_name, b_sc, p_sc in (
        ("h2", base_h2, post_h2),
        ("h1", base_h1, post_h1),
        ("h12_75_25", base_h12, post_h12),
    ):
        b_t1, b_mrr = _mrr_from_scores(b_sc, is_ans, mol_short, len(pairs))
        p_t1, p_mrr = _mrr_from_scores(p_sc, is_ans, mol_short, len(pairs))
        ch_res: dict[str, Any] = {}
        for ds in datasets:
            dm = pair_ds == ds
            ch_res[ds] = {
                "top1": _paired_boot(b_t1[dm], p_t1[dm]),
                "mrr": _paired_boot(b_mrr[dm], p_mrr[dm]),
            }
        standalone_results[ch_name] = ch_res

    report = {
        "schema_version": "w14_t29_dev04_eval/v1",
        "ckpt": str(args.ckpt),
        "base_scores": str(BASE_T07_SCORES),
        "datasets": datasets,
        "h1_frac": float(args.h1_frac),
        "casmi_files_read": 0,
        "standalone": standalone_results,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Saved {args.out_json} in {report['wall_seconds']}s")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
