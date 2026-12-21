"""Wave 14-4 T28: Post-Train Evaluation Harness & `judge.py cube` Hook for 3-Seed `W13-C1` Ensemble.

Evaluates the 3-seed `W13-C1` ensemble (`seedA` shipped `w13c1_subformula_v2_last.pt` +
`seedB` `seed=102` + `seedC` `seed=103`) through `EnsembleSubformulaRankerScorer` with:
  - Strict `is_dev04` (`fold in {"0","1","2","3","4"}`) filter excluding the 32 `external_check` rows.
  - Per-query shortlist z-score calibration per checkpoint BEFORE averaging
    (`AGENTS.md` Model Health spread-ratio audit & `> 1.25x` enforcement).
  - T07 fixes (`use_per_candidate_formula=True`, `infer_missing_adduct=True`).
  - T08 conditional weighting (`uniform` and `mol_top1_pubchem` with `0%` prior shrinkage,
    exact `stdR == 1.0`, `weight >= 0`).
  - Official `judge.py cube --tier dev04` hook (`apply_w13c1_3seed_cube_hook`) calling
    `apply_t1a_v2_t1c(ds, ctx)` with exact 4-tuple `DC.load_cube` unpacking.
  - Round 6 `#75` kill check on `timsbench` molecule `ev-70f7877841ae4d90` at uniform
    `w >= 0.020` (`w in {0.015, 0.020, 0.025, 0.030}`).
  - `boardsim_ac --split dev_2_3` evaluation via `BAC.compare_profiles(cand, base)`,
    and an explicitly locked `--sealed-confirm-locked` path for single-read `sealed_1_3`.

STRICT LOCKS:
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read == 0`).
  - ZERO `sealed_1_3` reads unless `--sealed-confirm-locked` is explicitly passed after
    `dev_2_3` selection is locked.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    DEFAULT_W_BASE,
    apply_conditional_variance_locked_blend,
    blend_from_raw_w13c1,
)
from pipeline.subformula_ranker.ensemble_scorer import (  # noqa: E402
    DEFAULT_W_PUB,
    EnsembleSubformulaRankerScorer,
    estimate_kaggle_2xt4_runtime,
)

SHIPPED_SEEDA_CKPT: Path = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
DEFAULT_SEEDB_CKPT: Path = OUT / "w14_t28_w13c1_3seed" / "w13c1_v2_seedB" / "last.pt"
DEFAULT_SEEDC_CKPT: Path = OUT / "w14_t28_w13c1_3seed" / "w13c1_v2_seedC" / "last.pt"
CAND_FLAGS_PQ: Path = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
DEFAULT_SCORES_PQ: Path = Path(__file__).resolve().parent / "w13c1_3seed_dev04_scores.parquet"

DEV04_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})
CUBE_CHANNELS: tuple[str, ...] = (
    "ranker_ens4",
    "glacier_v2",
    "iceberg_backfill",
    "flare_v1_v2",
    "lib_t1a",
)
KILL_CHECK_MOLECULE_ID: str = "ev-70f7877841ae4d90"
KILL_CHECK_WEIGHTS: tuple[float, ...] = (0.015, 0.020, 0.025, 0.030)
MODES: tuple[str, ...] = ("nolib", "noref", "twins")

_HOOK_SCORES_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_HOOK_SCORES_PATH: Path | None = None
_ANN_KEYS_CACHE: set[str] | None = None


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def filter_strict_dev04(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly filter cube tables to `is_dev04` (`fold in 0..4`), excluding `external_check`."""
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())
    fold_ok = molecules["fold"].astype(str).isin(DEV04_FOLDS)
    if "is_dev04" in molecules.columns:
        dev_mask = fold_ok & molecules["is_dev04"].astype(bool)
    else:
        dev_mask = fold_ok
    mols_dev = molecules.loc[dev_mask].reset_index(drop=True)
    allowed_keys = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_mask = np.array(
        [(d, m) in allowed_keys for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=bool,
    )
    base_dev = base.loc[base_mask].reset_index(drop=True)
    return mols_dev, base_dev


def load_annotated_key_set(flags_pq: Path = CAND_FLAGS_PQ) -> set[str]:
    """Load exact set of annotated keys (`any(ANNOTATION_FLAGS)`) from cached index flags."""
    global _ANN_KEYS_CACHE
    if _ANN_KEYS_CACHE is None or flags_pq != CAND_FLAGS_PQ:
        df = pq.read_table(flags_pq).to_pandas()
        ann = np.zeros(len(df), dtype=bool)
        for col in rank_score.ANNOTATION_FLAGS:
            if col in df.columns:
                ann |= df[col].fillna(False).to_numpy(dtype=bool)
        keys = set(df.loc[ann, "key"].astype(str).tolist())
        if flags_pq == CAND_FLAGS_PQ:
            _ANN_KEYS_CACHE = keys
        return keys
    return _ANN_KEYS_CACHE


def load_dev04_spectra(mols_dev: pd.DataFrame) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load `up_to_16_spectra.parquet` for strict `is_dev04` molecules only (0 CASMI reads)."""
    DC.assert_no_casmi(DC.DEV_DATASETS)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        dev_ids = set(mols_dev.loc[mols_dev["dataset"] == ds, "molecule_id"].astype(str))
        if not dev_ids:
            continue
        tbl = pq.read_table(
            sp_path,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        tbl = tbl[tbl["molecule_id"].astype(str).isin(dev_ids)]
        for row in tbl.itertuples(index=False):
            key = (ds, str(row.molecule_id))
            out.setdefault(key, []).append({
                "mzs": row.ms2_mzs,
                "intensities": row.ms2_normalized_intensities,
                "precursor_mz": float(row.precursor_mz),
                "adduct": str(row.adduct),
                "collision_energy_ev": row.collision_energy_ev,
            })
    return out


def compute_standalone_metrics(
    cands_df: pd.DataFrame,
    scores: np.ndarray,
    *,
    cut: int = 25,
) -> dict[str, dict[str, float]]:
    """Compute standalone Top-1 and MRR@25 per dataset slice over dev04 candidates."""
    df = cands_df[["dataset", "molecule_id", "is_answer"]].copy()
    df["_sc"] = np.where(np.isfinite(scores), scores, -1e9)

    def _agg(sub: pd.DataFrame) -> dict[str, float]:
        top1: list[float] = []
        rr: list[float] = []
        for _, grp in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = grp["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                continue
            sc = grp["_sc"].to_numpy(dtype=np.float64)
            order = np.argsort(-sc, kind="mergesort")
            ranks = np.nonzero(ans[order])[0]
            r = int(ranks[0]) + 1
            top1.append(1.0 if r == 1 else 0.0)
            rr.append(1.0 / float(r) if r <= cut else 0.0)
        n = len(top1)
        return {
            "n_molecules": n,
            "top1": round(float(np.mean(top1)) if n else 0.0, 5),
            f"mrr@{cut}": round(float(np.mean(rr)) if n else 0.0, 5),
        }

    return {
        "enveda_0_4": _agg(df[df["dataset"] == "enveda_natural_products"]),
        "timsbench": _agg(df[df["dataset"] == "timsbench_plant_standards"]),
        "np_0_4": _agg(df[df["dataset"] == "public_natural_products"]),
        "gnps_0_4": _agg(df[df["dataset"] == "gnps_timstof_stress"]),
        "all_dev04": _agg(df),
    }


def build_scores_lookup(
    scores_df: pd.DataFrame,
) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    """Index `(h2, h1_bce)` by `dataset -> (molecule_id, key, orig_row)` with strict CASMI lock."""
    out: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
    for ds, grp in scores_df.groupby("dataset", sort=False):
        DC.assert_no_casmi([str(ds)])
        mids = grp["molecule_id"].astype(str).to_numpy()
        keys = grp["key"].astype(str).to_numpy()
        rows = grp["orig_row"].to_numpy(dtype=np.int64)
        h2 = grp["h2"].to_numpy(dtype=np.float64)
        h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
        out[str(ds)] = {
            (mids[i], keys[i], int(rows[i])): (float(h2[i]), float(h1[i]))
            for i in range(len(grp))
        }
    return out


def make_dev04_cube_hook(
    scores_lookup: Mapping[str, Mapping[tuple[str, str, int], tuple[float, float]]],
    *,
    ann_keys: set[str],
    mode: str = "mol_top1_pubchem",
    w_base: float = DEFAULT_W_BASE,
    w_pub: float = DEFAULT_W_PUB,
    h1_frac: float = DEFAULT_H1_FRAC,
    stats_out: dict[str, Any] | None = None,
) -> Callable[[str, dict[str, Any]], tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]:
    """Build a `judge.py cube --tier dev04` compatible hook wrapping `apply_t1a_v2_t1c(ds, ctx)`."""
    if stats_out is not None:
        stats_out.setdefault("max_abs_std_ratio_err", 0.0)
        stats_out.setdefault("molecules_blended", 0)

    def _hook(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
        DC.assert_no_casmi([ds])
        tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if (mode == "uniform" and w_base == 0.0) or (w_base == 0.0 and w_pub == 0.0):
            return tot_base, lib_v, cut_v

        ds_map = scores_lookup.get(str(ds), {})
        if not ds_map:
            return tot_base, lib_v, cut_v

        cand = ctx["candidates"]
        if "in_shortlist" in cand.columns:
            sl_idx = np.flatnonzero(cand["in_shortlist"].to_numpy(dtype=bool))
        else:
            raw_short = np.asarray(ctx["short"])
            sl_idx = np.flatnonzero(raw_short) if raw_short.dtype == np.bool_ else raw_short.astype(np.int64)
        if len(sl_idx) == 0:
            return tot_base, lib_v, cut_v

        mids = cand["molecule_id"].astype(str).to_numpy()
        keys = cand["key"].astype(str).to_numpy()
        rows = cand["orig_row"].to_numpy(dtype=np.int64)
        h2_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
        h1_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
        for j, r in enumerate(sl_idx):
            pair = ds_map.get((mids[r], keys[r], int(rows[r])))
            if pair is not None:
                h2_sl[j], h1_sl[j] = pair

        is_pub_sl = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)
        prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
        sp_spec = ctx.get("spec") or {}
        a_w = (
            float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0))
            if sp_spec.get("weight_set")
            else 0.0
        )
        fllr = (
            np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
            if "formula_llr" in cand.columns
            else np.zeros(len(cand), dtype=np.float64)
        )
        tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
        sp_base_sl = tot_base_sl - prior[sl_idx] - a_w * fllr[sl_idx]
        mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
        n_mol = len(ctx["mols"])

        sp_new_sl, binfo = blend_from_raw_w13c1(
            sp_base_sl,
            h2_sl,
            h1_sl,
            mol_sl,
            n_mol,
            base_score=tot_base_sl,
            is_pubchem_only=is_pub_sl,
            mode=mode,
            w_base=w_base,
            w_pub=w_pub,
            h1_frac=h1_frac,
        )
        if stats_out is not None:
            stats_out["max_abs_std_ratio_err"] = max(
                float(stats_out["max_abs_std_ratio_err"]),
                float(binfo["max_abs_std_ratio_err"]),
            )
            stats_out["molecules_blended"] = int(stats_out["molecules_blended"]) + int(
                binfo["molecules_blended"]
            )
        tot_new = np.asarray(tot_base, dtype=np.float64).copy()
        tot_new[sl_idx] = tot_base_sl + (sp_new_sl - sp_base_sl)
        return tot_new, lib_v, cut_v

    return _hook


def apply_w13c1_3seed_cube_hook(
    ds: str,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Top-level `judge.py cube --tier dev04 --hook` entry point for 3-seed W13-C1 ensemble."""
    global _HOOK_SCORES_CACHE, _HOOK_SCORES_PATH
    DC.assert_no_casmi([ds])
    pq_path = Path(os.environ.get("W13C1_3SEED_SCORES_PARQUET", str(DEFAULT_SCORES_PQ)))
    if _HOOK_SCORES_CACHE is None or _HOOK_SCORES_PATH != pq_path:
        df = pd.read_parquet(
            pq_path,
            columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
        )
        _HOOK_SCORES_CACHE = build_scores_lookup(df)
        _HOOK_SCORES_PATH = pq_path

    mode = os.environ.get("W13C1_3SEED_MODE", "mol_top1_pubchem").strip()
    w_base = float(os.environ.get("W13C1_3SEED_W_BASE", str(DEFAULT_W_BASE)))
    w_pub = float(os.environ.get("W13C1_3SEED_W_PUB", str(DEFAULT_W_PUB)))
    h1_frac = float(os.environ.get("W13C1_3SEED_H1_FRAC", str(DEFAULT_H1_FRAC)))
    hook_fn = make_dev04_cube_hook(
        _HOOK_SCORES_CACHE,
        ann_keys=load_annotated_key_set(),
        mode=mode,
        w_base=w_base,
        w_pub=w_pub,
        h1_frac=h1_frac,
    )
    return hook_fn(ds, ctx)


def run_kill_check_ev_70f7877841ae4d90(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: Mapping[str, Any],
    spec: Mapping[str, Any],
    scores_lookup: Mapping[str, Mapping[tuple[str, str, int], tuple[float, float]]],
    *,
    ann_keys: set[str],
    cube_dir: Path,
    h1_frac: float = DEFAULT_H1_FRAC,
    weights: Sequence[float] = KILL_CHECK_WEIGHTS,
) -> dict[str, Any]:
    """Round 6 `#75` kill check: inspect `ev-70f7877841ae4d90` via `score_arrangement_on_cube` at uniform `w >= 0.020`."""
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )
    row_base = base_pm[base_pm["molecule_id"].astype(str) == KILL_CHECK_MOLECULE_ID]
    if row_base.empty:
        return {"molecule_id": KILL_CHECK_MOLECULE_ID, "found": False}

    def _rr_to_rank(rr: float) -> int:
        return int(round(1.0 / rr)) if (np.isfinite(rr) and rr > 0.0) else -1

    by_mode: dict[str, dict[str, Any]] = {
        m: {"base_rr": round(float(row_base[f"rr_{m}"].iloc[0]), 6), "base_rank": _rr_to_rank(float(row_base[f"rr_{m}"].iloc[0]))}
        for m in MODES
    }
    for w in weights:
        stats: dict[str, Any] = {}
        hook = make_dev04_cube_hook(
            scores_lookup,
            ann_keys=ann_keys,
            mode="uniform",
            w_base=float(w),
            w_pub=float(w),
            h1_frac=h1_frac,
            stats_out=stats,
        )
        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec, tier="dev04", modes=MODES, hook=hook, cube_dir=cube_dir
        )
        row_w = pm[pm["molecule_id"].astype(str) == KILL_CHECK_MOLECULE_ID]
        for m in MODES:
            rr_val = float(row_w[f"rr_{m}"].iloc[0])
            r_val = _rr_to_rank(rr_val)
            b_rr = by_mode[m]["base_rr"]
            by_mode[m][f"w={w:.3f}"] = {
                "rr": round(rr_val, 6),
                "rank": r_val,
                "regressed": bool(rr_val < b_rr - 1e-9),
                "max_abs_std_ratio_err": stats.get("max_abs_std_ratio_err", 0.0),
            }

    any_reg_ge_020 = any(
        by_mode[m][f"w={w:.3f}"]["regressed"]
        for m in MODES
        for w in weights
        if w >= 0.020 - 1e-9
    )
    return {
        "molecule_id": KILL_CHECK_MOLECULE_ID,
        "found": True,
        "by_mode": by_mode,
        "passed_no_regression_at_w_ge_020": not any_reg_ge_020,
    }


def score_dev04_ensemble(
    ckpt_paths: Sequence[Path],
    *,
    device: str | None = None,
    use_per_candidate_formula: bool = True,
    infer_missing_adduct: bool = True,
    out_parquet: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score strict `is_dev04` cube candidates with `1..K` W13-C1 checkpoints (0 CASMI / 0 external_check)."""
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(cube_dir, channels=list(CUBE_CHANNELS))
    mols_dev, base_dev = filter_strict_dev04(molecules, base)

    mol_keys = list(
        dict.fromkeys(zip(base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str)))
    )
    key_to_mi = {k: i for i, k in enumerate(mol_keys)}
    mol_short = np.array(
        [key_to_mi[(d, m)] for d, m in zip(base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str))],
        dtype=np.int64,
    )
    smiles_short = base_dev["smiles"].fillna("").astype(str).tolist()
    n_mol = len(mol_keys)

    spectra_by_key = load_dev04_spectra(mols_dev)
    mol_spectra: dict[int, list[dict[str, Any]]] = {
        mi: spectra_by_key.get(mk, []) for mk, mi in key_to_mi.items()
    }

    scorer = EnsembleSubformulaRankerScorer(ckpt_paths, device=device)
    t0 = time.monotonic()
    res = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=n_mol,
        use_per_candidate_formula=use_per_candidate_formula,
        infer_missing_adduct=infer_missing_adduct,
        calibrate_per_query_zscore=True,
        renormalize_ensemble_z=True,
        return_per_checkpoint=True,
    )
    elapsed_s = round(time.monotonic() - t0, 2)

    out_df = base_dev[["dataset", "molecule_id", "key", "orig_row", "smiles", "is_answer"]].copy()
    out_df["h2"] = res["h2"]
    out_df["h1_bce"] = res["h1_bce"]
    out_df["z_h2"] = res["z_h2"]
    out_df["z_h1_bce"] = res["z_h1_bce"]
    for k, per_k in enumerate(res["per_checkpoint"]):
        out_df[f"seed{k}_h2"] = per_k["h2"]
        out_df[f"seed{k}_h1_bce"] = per_k["h1_bce"]
        out_df[f"seed{k}_z_h2"] = per_k["z_h2"]
        out_df[f"seed{k}_z_h1_bce"] = per_k["z_h1_bce"]

    if out_parquet is not None:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_parquet)

    z_h12 = 0.75 * res["z_h2"] + 0.25 * res["z_h1_bce"]
    per_seed_standalone = {
        f"seed{k}": compute_standalone_metrics(base_dev, 0.75 * per_k["z_h2"] + 0.25 * per_k["z_h1_bce"])
        for k, per_k in enumerate(res["per_checkpoint"])
    }
    scores_lookup = build_scores_lookup(out_df)
    ann_keys = load_annotated_key_set()
    kill_check = run_kill_check_ev_70f7877841ae4d90(
        molecules,
        base,
        chans,
        spec,
        scores_lookup,
        ann_keys=ann_keys,
        cube_dir=cube_dir,
        h1_frac=DEFAULT_H1_FRAC,
    )
    report = {
        "schema": "w14_t28_dev04_eval/v1",
        "casmi_files_read": 0,
        "n_dev04_molecules": int(len(mols_dev)),
        "ckpts": [str(p) for p in ckpt_paths],
        "n_checkpoints": len(ckpt_paths),
        "scoring_seconds": elapsed_s,
        "calibration": res["calibration"],
        "standalone_ensemble_h12": compute_standalone_metrics(base_dev, z_h12),
        "standalone_ensemble_h2": compute_standalone_metrics(base_dev, res["z_h2"]),
        "standalone_per_seed_h12": per_seed_standalone,
        "kill_check_ev_70f7877841ae4d90": kill_check,
        "judge_cube_hook": "pipeline.results.w14_t28_w13c1_3seed.eval_w13c1_3seed:apply_w13c1_3seed_cube_hook",
    }
    return out_df, report


def run_boardsim_eval(
    scores_df: pd.DataFrame,
    *,
    split: str = "dev_2_3",
    sealed_confirm_locked: bool = False,
    mode: str = "mol_top1_pubchem",
    w_base: float = DEFAULT_W_BASE,
    w_pub: float = DEFAULT_W_PUB,
    h1_frac: float = DEFAULT_H1_FRAC,
) -> dict[str, Any]:
    """Evaluate 3-seed W13-C1 ensemble scores on `boardsim_ac` (`dev_2_3` or locked `sealed_1_3`)."""
    BAD.validate_split_lock(split, sealed_confirm_locked=bool(sealed_confirm_locked))
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=bool(sealed_confirm_locked)
    )
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}

    spec_w015 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_w000 = replace(
        spec_w015,
        name="base_no_w13c1",
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )
    res_w000 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w000, precomputed_bdn_pairs=bdn_pairs)
    res_w015 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w015, precomputed_bdn_pairs=bdn_pairs)

    # Index calibrated ensemble (h2, h1_bce) by (dataset, molecule_id, key) for exact shortlist recomputation
    lookup: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for row in scores_df.itertuples(index=False):
        mk = (str(row.dataset), str(row.molecule_id))
        lookup.setdefault(mk, {})[str(row.key)] = (float(row.h2), float(row.h1_bce))

    max_err = 0.0
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
        nonlocal max_err
        df, excl = orig_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs)
        mol_map = lookup.get((str(ds), str(mid)))
        if df.empty or not mol_map:
            return df, excl
        sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
        sl_idx = np.flatnonzero(sl_mask)
        if len(sl_idx) < 2:
            return df, excl

        keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
        h2_sl = np.array([mol_map.get(k, (np.nan, np.nan))[0] for k in keys_sl], dtype=np.float64)
        h1_sl = np.array([mol_map.get(k, (np.nan, np.nan))[1] for k in keys_sl], dtype=np.float64)
        if not (np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any()):
            return df, excl

        masked = c_ctx.mol_info[(ds, mid)]["truth_keys"] if stratum == "Class2B_unannot" else None
        is_pub_sl = np.array(
            [not BAC._is_key_annotated(k, c_ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
            dtype=bool,
        )
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot_b = df["tot_base"].to_numpy(dtype=np.float64).copy()
        sp_old_sl = sp_all[sl_idx].copy()
        mol_z = np.zeros(len(sl_idx), dtype=np.int64)

        sp_new_sl, binfo = blend_from_raw_w13c1(
            sp_old_sl,
            h2_sl,
            h1_sl,
            mol_z,
            1,
            base_score=tot_b[sl_idx],
            is_pubchem_only=is_pub_sl,
            mode=mode,
            w_base=w_base,
            w_pub=w_pub,
            h1_frac=h1_frac,
        )
        max_err = max(max_err, float(binfo["max_abs_std_ratio_err"]))
        delta_sl = sp_new_sl - sp_old_sl
        sp_all[sl_idx] = sp_new_sl
        tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
        df["sp_all"] = sp_all
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = _wrapped_prepare
    try:
        res_ens = BAC.evaluate_profile_across_boards(
            bctx,
            boards,
            replace(spec_w000, name=f"w13c1_3seed_{mode}"),
            precomputed_bdn_pairs=bdn_pairs,
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prepare

    cmp_vs_base = BAC.compare_profiles(res_ens, res_w000)
    cmp_vs_1seed = BAC.compare_profiles(res_ens, res_w015)
    return {
        "split": split,
        "mode": mode,
        "w_base": w_base,
        "w_pub": w_pub,
        "h1_frac": h1_frac,
        "max_abs_std_ratio_err": max_err,
        "vs_base_no_w13c1": cmp_vs_base,
        "vs_shipped_1seed_w015": cmp_vs_1seed,
        "casmi_files_read": 0,
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 14-4 T28: Post-train 3-seed W13-C1 evaluator")
    ap.add_argument(
        "--ckpts",
        nargs="+",
        type=Path,
        default=[SHIPPED_SEEDA_CKPT, DEFAULT_SEEDB_CKPT, DEFAULT_SEEDC_CKPT],
        help="List of 1..K W13-C1 checkpoint paths",
    )
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--mode", type=str, default="mol_top1_pubchem")
    ap.add_argument("--w-base", type=float, default=DEFAULT_W_BASE)
    ap.add_argument("--w-pub", type=float, default=DEFAULT_W_PUB)
    ap.add_argument("--h1-frac", type=float, default=DEFAULT_H1_FRAC)
    ap.add_argument("--boardsim-split", type=str, default="dev_2_3", choices=("dev_2_3", "sealed_1_3"))
    ap.add_argument("--sealed-confirm-locked", action="store_true", default=False)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--dry-run", "--plan", dest="dry_run", action="store_true", help="Print eval plan & runtime projection (0 CU)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    BAD.validate_split_lock(args.boardsim_split, sealed_confirm_locked=bool(args.sealed_confirm_locked))

    runtime_proj = estimate_kaggle_2xt4_runtime(n_seeds=len(args.ckpts))
    if args.dry_run:
        plan = {
            "schema": "w14_t28_eval_plan/v1",
            "dry_run": True,
            "casmi_files_read": 0,
            "ckpts": [str(p) for p in args.ckpts],
            "ckpts_present": {str(p): p.is_file() for p in args.ckpts},
            "boardsim_split": args.boardsim_split,
            "kill_check_molecule_id": KILL_CHECK_MOLECULE_ID,
            "kill_check_weights": list(KILL_CHECK_WEIGHTS),
            "judge_cube_hook": "pipeline.results.w14_t28_w13c1_3seed.eval_w13c1_3seed:apply_w13c1_3seed_cube_hook",
            "kaggle_2xt4_runtime_projection": runtime_proj,
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_pq = out_dir / "w13c1_3seed_dev04_scores.parquet"
    scores_df, dev04_rep = score_dev04_ensemble(
        args.ckpts,
        device=args.device,
        use_per_candidate_formula=True,
        infer_missing_adduct=True,
        out_parquet=scores_pq,
    )
    bs_rep = run_boardsim_eval(
        scores_df,
        split=args.boardsim_split,
        sealed_confirm_locked=bool(args.sealed_confirm_locked),
        mode=args.mode,
        w_base=float(args.w_base),
        w_pub=float(args.w_pub),
        h1_frac=float(args.h1_frac),
    )
    full_rep = {
        "dev04": dev04_rep,
        "boardsim": bs_rep,
        "kaggle_2xt4_runtime_projection": runtime_proj,
        "casmi_files_read": 0,
    }
    out_json = out_dir / f"eval_3seed_{args.boardsim_split}.json"
    out_json.write_text(json.dumps(full_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
