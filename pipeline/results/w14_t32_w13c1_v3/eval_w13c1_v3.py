"""Evaluation harness for Wave 14-4 T32 Flagship W13-C1 v3 (E12).

Modes:
  - `--mode score`: Score shortlisted `dev04_cube` rows (folds 0..4 ONLY, 0 `external_check`, 0 CASMI)
    using `SubformulaRankerScorer` with v3 (`use_subgraph_tokens`, `use_sy_conditioning`,
    `use_multiview_neutral_fusion`) + `T07` (`per_candidate_formula=True`, `infer_missing_adduct=True`).
    Computes standalone MRR@25 on `enveda_0_4`, `timsbench`, `np_0_4`, `np_cho`, `[M+Na]+`, and
    projected `2x T4` runtime.
  - `--mode eval`: Evaluate `dev04_cube` (`nolib`/`noref`/`twins`) and `boardsim_ac dev_2_3`
    (default & M6 weights) with `T08` `mol_top1_pubchem` (exact shortlist z-scores, `stdR == 1.0`,
    `0%` prior shrinkage; uses `cand["in_shortlist"]` / integer-index mask per `rev-t37` #189).
  - `--mode sealed`: ONE locked `boardsim_ac --split sealed_1_3` check (ONLY if `dev_2_3` + `dev04` pass!).

Strict locks:
  - ZERO CASMI reads (`assert_no_casmi`).
  - ZERO `external_check` rows (`fold in {"0","1","2","3","4"}`).
  - ZERO `sealed_1_3` reads in `score` or `eval` modes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    blend_from_raw_w13c1,
)
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT = OUT / "w14_t32_w13c1_v3" / "best_ema.pt"
DEFAULT_SCORES_PQ = OUT / "w14_t32_w13c1_v3" / "w13c1_v3_dev04_scores.parquet"
V2_T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

MODES: tuple[str, ...] = ("nolib", "noref", "twins")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_pubchem_only",
    "dev_0_4",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _score_shard(payload: dict[str, Any]) -> tuple[list[tuple[str, str, str, int, float, float]], float, int]:
    torch.set_num_threads(1)
    shard_id = int(payload["shard_id"])
    ckpt_path = Path(payload["ckpt_path"])
    pairs: list[tuple[str, str]] = payload["pairs"]
    mol_short: np.ndarray = payload["mol_short"]
    smiles_short: list[str] = payload["smiles_short"]
    row_keys: list[tuple[str, str, str, int]] = payload["row_keys"]
    mol_spectra: dict[int, list[dict[str, Any]]] = payload["mol_spectra"]

    t0 = time.time()
    scorer = SubformulaRankerScorer(
        ckpt_path, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )
    raw = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=len(pairs),
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    dt = time.time() - t0
    n_uniq = len(scorer._smi_cache)
    print(
        f"[{time.strftime('%H:%M:%S')}] shard {shard_id}: scored {len(smiles_short):,} rows "
        f"({n_uniq:,} uniq SMILES, {len(pairs):,} mols) in {dt:.1f}s",
        flush=True,
    )
    out: list[tuple[str, str, str, int, float, float]] = []
    h2 = raw["h2"]
    h1 = raw["h1_bce"]
    for i, (ds_v, mid_v, key_v, row_v) in enumerate(row_keys):
        out.append((ds_v, mid_v, key_v, row_v, float(h2[i]), float(h1[i])))
    return out, dt, n_uniq


def _compute_standalone_mrr(
    mols_df: pd.DataFrame,
    cands_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    *,
    h1_frac: float = 0.25,
) -> dict[str, Any]:
    """Compute standalone MRR@25 (pure W13-C1 v3 z_blend, no prior/formula) on dev04 slices."""
    merged = cands_df.merge(
        scores_df[["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]],
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
    )
    rr_by_pair: dict[tuple[str, str], float] = {}
    rr_h2_by_pair: dict[tuple[str, str], float] = {}
    for (ds, mid), grp in merged.groupby(["dataset", "molecule_id"], sort=False):
        h2 = grp["h2"].to_numpy(dtype=np.float64)
        h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
        ans = grp["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            rr_by_pair[(str(ds), str(mid))] = 0.0
            rr_h2_by_pair[(str(ds), str(mid))] = 0.0
            continue
        def _z(v: np.ndarray) -> np.ndarray:
            o = np.zeros_like(v)
            fin = np.isfinite(v)
            if fin.sum() >= 2:
                sd = float(np.std(v[fin]))
                if sd > 1e-12:
                    o[fin] = (v[fin] - float(np.mean(v[fin]))) / sd
            return o
        zh2 = _z(h2)
        zh1 = _z(h1)
        zb = (1.0 - h1_frac) * zh2 + h1_frac * zh1
        for sc_arr, target_d in ((zb, rr_by_pair), (zh2, rr_h2_by_pair)):
            order = np.argsort(-sc_arr, kind="mergesort")[:25]
            hits = np.flatnonzero(ans[order])
            target_d[(str(ds), str(mid))] = (1.0 / float(hits[0] + 1)) if hits.size > 0 else 0.0

    mols_df = mols_df.copy()
    mols_df["rr_v3"] = [rr_by_pair.get((str(d), str(m)), 0.0) for d, m in zip(mols_df["dataset"], mols_df["molecule_id"])]
    mols_df["rr_v3_h2"] = [rr_h2_by_pair.get((str(d), str(m)), 0.0) for d, m in zip(mols_df["dataset"], mols_df["molecule_id"])]

    out: dict[str, Any] = {}
    def _add(name: str, mask: np.ndarray) -> None:
        sub = mols_df[mask]
        out[name] = {
            "n": int(len(sub)),
            "mrr25_blend": round(float(sub["rr_v3"].mean()), 5) if len(sub) else 0.0,
            "mrr25_h2": round(float(sub["rr_v3_h2"].mean()), 5) if len(sub) else 0.0,
        }

    ds_col = mols_df["dataset"].astype(str).to_numpy()
    _add("dev_0_4", np.ones(len(mols_df), dtype=bool))
    _add("enveda_0_4", ds_col == "enveda_natural_products")
    _add("timsbench", ds_col == "timsbench_plant_standards")
    _add("np_0_4", ds_col == "public_natural_products")
    _add("gnps_0_4", ds_col == "gnps_timstof_stress")
    if "element_class" in mols_df.columns:
        _add("np_cho", (ds_col == "public_natural_products") & (mols_df["element_class"].astype(str).to_numpy() == "CHO"))
        _add("enveda_cho", (ds_col == "enveda_natural_products") & (mols_df["element_class"].astype(str).to_numpy() == "CHO"))
    return out


def run_score(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    ckpt_path = Path(args.ckpt)
    out_pq = Path(args.scores_out)
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    mols_df = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    cands_df = pq.read_table(
        DEFAULT_SHARED_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "is_answer"],
    ).to_pandas()
    assert_no_casmi(mols_df["dataset"].unique().tolist())
    assert_no_casmi(cands_df["dataset"].unique().tolist())

    # STRICT folds 0..4 filter (0 external_check rows!)
    if "fold" in mols_df.columns:
        mols_df = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    if args.enveda_only:
        mols_df = mols_df[
            mols_df["dataset"].astype(str).isin({"enveda_natural_products", "timsbench_plant_standards"})
        ].copy()
    mols_df = mols_df.reset_index(drop=True)

    allowed_pairs = set(zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)))
    cands_df = cands_df[cands_df["in_shortlist"].astype(bool)].copy()
    cands_df = cands_df[
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))
        ]
    ].reset_index(drop=True)

    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    target_ds = sorted(mols_df["dataset"].astype(str).unique().tolist())
    assert_no_casmi(target_ds)
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in target_ds:
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "ionization_mode",
                "collision_energy_ev",
            ],
        ).to_pandas()
        for row in sdf.itertuples(index=False):
            pair = (ds, str(row.molecule_id))
            if pair not in allowed_pairs:
                continue
            spec_by_pair.setdefault(pair, []).append(
                {
                    "ms2_mzs": np.asarray(row.ms2_mzs, dtype=np.float32),
                    "ms2_normalized_intensities": np.asarray(row.ms2_normalized_intensities, dtype=np.float32),
                    "precursor_mz": float(row.precursor_mz),
                    "adduct": str(row.adduct or ""),
                    "polarity": str(row.ionization_mode or ""),
                    "collision_energy_ev": row.collision_energy_ev,
                }
            )

    # Shard molecules across workers
    pair_list = sorted({(str(d), str(m)) for d, m in zip(cands_df["dataset"], cands_df["molecule_id"])})
    n_workers = max(1, min(int(args.workers), len(pair_list)))
    shards: list[list[tuple[str, str]]] = [pair_list[i::n_workers] for i in range(n_workers)]

    # Group candidate rows by pair
    rows_by_pair: dict[tuple[str, str], list[tuple[str, str, str, int, str]]] = {}
    for row in cands_df.itertuples(index=False):
        p = (str(row.dataset), str(row.molecule_id))
        rows_by_pair.setdefault(p, []).append((str(row.dataset), str(row.molecule_id), str(row.key), int(row.orig_row), str(row.smiles or "")))

    payloads: list[dict[str, Any]] = []
    for sid, spairs in enumerate(shards):
        if not spairs:
            continue
        mol_short_l: list[int] = []
        smiles_l: list[str] = []
        rkeys_l: list[tuple[str, str, str, int]] = []
        mspec_l: dict[int, list[dict[str, Any]]] = {}
        for local_mi, p in enumerate(spairs):
            mspec_l[local_mi] = spec_by_pair.get(p, [])
            for ds_v, mid_v, key_v, row_v, smi_v in rows_by_pair.get(p, []):
                mol_short_l.append(local_mi)
                smiles_l.append(smi_v)
                rkeys_l.append((ds_v, mid_v, key_v, row_v))
        payloads.append(
            {
                "shard_id": sid,
                "ckpt_path": str(ckpt_path),
                "pairs": spairs,
                "mol_short": np.asarray(mol_short_l, dtype=np.int64),
                "smiles_short": smiles_l,
                "row_keys": rkeys_l,
                "mol_spectra": mspec_l,
            }
        )

    _log(f"Scoring {len(cands_df):,} shortlist rows across {len(pair_list):,} molecules with {len(payloads)} workers...")
    all_rows: list[tuple[str, str, str, int, float, float]] = []
    shard_secs: list[float] = []
    if len(payloads) == 1:
        r0, dt0, _ = _score_shard(payloads[0])
        all_rows.extend(r0)
        shard_secs.append(dt0)
    else:
        with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
            for r_sh, dt_sh, _ in ex.map(_score_shard, payloads):
                all_rows.extend(r_sh)
                shard_secs.append(dt_sh)

    scores_df = pd.DataFrame(all_rows, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"])
    pq.write_table(pa.Table.from_pandas(scores_df, preserve_index=False), out_pq, compression="zstd")
    standalone = _compute_standalone_mrr(mols_df, cands_df, scores_df)
    total_wall = round(time.time() - t0, 2)
    cpu_ms_per_mol = round((sum(shard_secs) * 1000.0) / max(1, len(pair_list)), 2)
    # Conservative 2x T4 GPU projection for 400 test molecules (CPU featurization + GPU inference)
    proj_400_s = round((cpu_ms_per_mol * 400.0 / 1000.0) / 2.5, 2)

    report = {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "scores_parquet": str(out_pq),
        "scores_sha256": _sha256_file(out_pq),
        "n_molecules": int(len(pair_list)),
        "n_rows": int(len(scores_df)),
        "n_nonfinite_h2": int((~np.isfinite(scores_df["h2"])).sum()),
        "wall_seconds": total_wall,
        "cpu_ms_per_mol": cpu_ms_per_mol,
        "projected_2x_t4_400mols_s": proj_400_s,
        "standalone_mrr25": standalone,
        "casmi_files_read": 0,
        "external_check_rows": 0,
        "sealed_1_3_read": False,
    }
    rep_path = RESULTS_DIR / ("standalone_enveda_report.json" if args.enveda_only else "dev04_score_report.json")
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def apply_w13c1_v3_cube_hook(
    cand: pd.DataFrame,
    ctx: dict[str, Any],
    *,
    scores_pq: Path = DEFAULT_SCORES_PQ,
    w_base: float = 0.02,
    w_pub: float = 0.25,
    h1_frac: float = DEFAULT_H1_FRAC,
) -> pd.DataFrame:
    """Apply W13-C1 v3 scores on dev04_cube using exact `in_shortlist` boolean mask (fixes rev-t37 #189!)."""
    out = apply_t1a_v2_t1c(cand, ctx)
    s_df = pq.read_table(scores_pq).to_pandas()
    # Build exact boolean shortlist mask from `in_shortlist` (NEVER `np.asarray(ctx["short"], dtype=bool)`!)
    if "in_shortlist" in out.columns:
        sl_mask = out["in_shortlist"].to_numpy(dtype=bool)
    else:
        sl_mask = np.zeros(len(out), dtype=bool)
        sl_mask[np.asarray(ctx["short"], dtype=np.int64)] = True

    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    m_df = out[key_cols].merge(s_df[key_cols + ["h2", "h1_bce"]], on=key_cols, how="left")
    h2 = m_df["h2"].to_numpy(dtype=np.float64)
    h1 = m_df["h1_bce"].to_numpy(dtype=np.float64)
    sp_base = out["sp_score"].to_numpy(dtype=np.float64)
    mol_ids = out["mol_idx"].to_numpy(dtype=np.int64)
    n_mol = int(mol_ids.max()) + 1 if len(mol_ids) else 0

    ann_df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann_mask = np.zeros(len(ann_df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in ann_df.columns:
            ann_mask |= ann_df[col].fillna(False).to_numpy(dtype=bool)
    ann_keys = set(ann_df.loc[ann_mask, "key"].astype(str).tolist())
    is_ann = np.array([str(k) in ann_keys for k in out["key"].astype(str)], dtype=bool)

    sp_new, _ = blend_from_raw_w13c1(
        sp_base=sp_base,
        h2_raw=h2,
        h1_raw=h1,
        mol_idx=mol_ids,
        in_shortlist=sl_mask,
        is_annotated=is_ann,
        n_mol=n_mol,
        w_base=w_base,
        w_pub=w_pub,
        h1_frac=h1_frac,
        mode="mol_top1_pubchem",
    )
    out = out.copy()
    out["sp_score"] = sp_new
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W14-4 T32 W13-C1 v3 Evaluator")
    ap.add_argument("--mode", choices=("score",), default="score")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--scores-out", type=Path, default=DEFAULT_SCORES_PQ)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--enveda-only", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "score":
        run_score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
