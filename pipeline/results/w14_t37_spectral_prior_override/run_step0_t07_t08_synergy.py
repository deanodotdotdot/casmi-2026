"""Step 0 (Section 6.2.1): T07 x T08 Bugfixed Synergy Sweep on dev04_cube + boardsim_ac dev_2_3.

Strict rules:
  - 0 CU local CPU only, OMP_NUM_THREADS=1.
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read == 0`).
  - ZERO reads of `sealed_1_3` (only `dev_2_3`).
  - Uses bugfixed T07 dev04 parquet (`build/w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet`).
  - Recomputes W13-C1 shortlist z-scores (`0.75*z_h2 + 0.25*z_h1_bce`) strictly over `in_shortlist`
    from raw `h2` and `h1_bce`, with exact `stdR == 1.0`, `h1_frac = 0.25`, and shortlist-only `argmax`
    via `pipeline.subformula_ranker.conditional_blend.blend_from_raw_w13c1`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    blend_from_raw_w13c1,
)

T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
OLD_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "t07_t08_synergy_dev.json"

W_BASE_GRID: tuple[float, ...] = (0.015, 0.02, 0.03, 0.05, 0.08, 0.12)
W_PUB_GRID: tuple[float, ...] = (0.0, 0.25, 0.35)
MODES: tuple[str, ...] = ("nolib", "noref", "twins")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "dev_pubchem_only",
    "dev_0_4",
)

DEFAULT_STRATUM_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_JOINT_RAW: dict[str, float] = {
    "Class1_twins": 0.340,
    "Class2A_coconut": 0.181,
    "Class2B_unannot": 0.115,
    "Class3A_1hop": 0.221,
    "Class3B_cluster": 0.144,
}
_M6_SUM = sum(M6_JOINT_RAW.values())
M6_JOINT_WEIGHTS: dict[str, float] = {k: v / _M6_SUM for k, v in M6_JOINT_RAW.items()}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_annotated_key_set() -> set[str]:
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def weighted_cluster_paired_bootstrap(
    scores_cand: np.ndarray,
    scores_base: np.ndarray,
    clusters: Sequence[str],
    strata: Sequence[str],
    target_weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = BAC.BASE_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI clustered by `cluster_id` with stratum reweighting."""
    a = np.asarray(scores_cand, dtype=np.float64)
    b = np.asarray(scores_base, dtype=np.float64)
    st_arr = np.asarray(strata, dtype=object)
    # Importance weight per obs: target_weight[s] / empirical_share[s]
    obs_w = np.ones(len(a), dtype=np.float64)
    for st in BAC.STRATA:
        mask = st_arr == st
        cnt = int(mask.sum())
        if cnt > 0:
            emp_share = cnt / float(len(a))
            obs_w[mask] = float(target_weights[st]) / emp_share

    diff = a - b
    cluster_map: dict[str, int] = {}
    c_idx = np.empty(len(a), dtype=np.int64)
    for i, ck in enumerate(clusters):
        idx = cluster_map.get(ck)
        if idx is None:
            idx = len(cluster_map)
            cluster_map[ck] = idx
        c_idx[i] = idx

    n_c = len(cluster_map)
    w_c = np.bincount(c_idx, weights=obs_w, minlength=n_c).astype(np.float64)
    d_c = np.bincount(c_idx, weights=obs_w * diff, minlength=n_c).astype(np.float64)
    a_c = np.bincount(c_idx, weights=obs_w * a, minlength=n_c).astype(np.float64)
    b_c = np.bincount(c_idx, weights=obs_w * b, minlength=n_c).astype(np.float64)

    w_tot = float(np.sum(w_c))
    point = float(np.sum(d_c) / w_tot)
    mean_cand = float(np.sum(a_c) / w_tot)
    mean_base = float(np.sum(b_c) / w_tot)

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        boot[bi] = float(np.sum(d_c[draw]) / np.sum(w_c[draw]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_cand": round(mean_cand, 6),
        "mean_base": round(mean_base, 6),
        "delta": round(point, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_obs": int(len(a)),
        "n_clusters": int(n_c),
    }


def _format_dev04_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
    return {
        m: {
            s: {
                "base": round(float(cmp[m][s]["base"]), 6),
                "variant": round(float(cmp[m][s]["variant"]), 6),
                "diff": round(float(cmp[m][s]["diff"]), 6),
                "ci95": [round(float(cmp[m][s]["ci95"][0]), 6), round(float(cmp[m][s]["ci95"][1]), 6)],
                "n": int(cmp[m][s]["n"]),
            }
            for s in SLICES
            if s in cmp[m]
        }
        for m in MODES
    }


def _load_raw_w13c1_aligned(pq_path: Path, base: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    w_df = pd.read_parquet(
        pq_path,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    )
    DC.assert_no_casmi(w_df["dataset"].unique().tolist())
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_row_idx")
    h2_all = merged["h2"].to_numpy(dtype=np.float64)
    h1_all = merged["h1_bce"].to_numpy(dtype=np.float64)
    ds_arr = base["dataset"].astype(str).to_numpy()
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        m = ds_arr == ds
        out[ds] = (h2_all[m], h1_all[m])
    return out


def _build_pre_w13c1_cache(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    base_spec: BAC.ProfileSpec,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Precompute exact Stage 1 + pre-W13-C1 Stage 2 data once per unique `(ds, mid, stratum)`."""
    sp_zero = replace(
        base_spec,
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )
    uniq_keys: set[tuple[str, str, str]] = set()
    for bdf in boards:
        for d, m, s in zip(bdf["dataset"], bdf["molecule_id"], bdf["stratum"]):
            uniq_keys.add((str(d), str(m), str(s)))

    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ds, mid, stratum in sorted(uniq_keys):
        df, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, sp_zero)
        entry: dict[str, Any] = {"df": df, "excl": excl, "can_blend": False}
        if not df.empty and "w13c1_h2" in df.columns and "w13c1_h1_bce" in df.columns:
            sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
            if int(sl_mask.sum()) >= 2:
                h2_sl = df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_mask]
                h1_sl = df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
                if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
                    tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
                    masked = tkeys if stratum == "Class2B_unannot" else None
                    keys_sl = df["key"].astype(str).to_numpy()[sl_mask]
                    is_pub_sl = np.array(
                        [not BAC._is_key_annotated(k, ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
                        dtype=bool,
                    )
                    entry.update({
                        "can_blend": True,
                        "sl_mask": sl_mask,
                        "is_pub_sl": is_pub_sl,
                        "h2_sl": h2_sl,
                        "h1_sl": h1_sl,
                        "sp_all": df["sp_all"].to_numpy(dtype=np.float64).copy(),
                        "tot_base": df["tot_base"].to_numpy(dtype=np.float64).copy(),
                        "formula": df["formula"].to_numpy(dtype=np.float64).copy(),
                    })
        cache[(ds, mid, stratum)] = entry
    return cache


def _eval_boardsim_with_shortlist_argmax(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    base_spec: BAC.ProfileSpec,
    pre_cache: Mapping[tuple[str, str, str], dict[str, Any]],
    *,
    name: str,
    mode: str,
    w_base: float,
    w_pub: float,
    bdn_pairs: dict[str, Any],
) -> dict[str, Any]:
    """Run `boardsim_ac` using cached Stage 1/2 + exact shortlist-only `argmax` via `blend_from_raw_w13c1`."""
    # Pre-blend once per unique `(ds, mid, stratum)` instead of 8,000 times
    blended_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str], float]] = {}
    for k, ent in pre_cache.items():
        if not ent["can_blend"] or (w_base == 0.0 and w_pub == 0.0):
            blended_cache[k] = (ent["df"], ent["excl"], 0.0)
            continue
        sl_mask = ent["sl_mask"]
        sp_all = ent["sp_all"].copy()
        tot_arr = ent["tot_base"].copy()
        mol_z = np.zeros(int(sl_mask.sum()), dtype=np.int64)
        sp_old_sl = sp_all[sl_mask]
        sp_new_sl, binfo = blend_from_raw_w13c1(
            sp_old_sl,
            ent["h2_sl"],
            ent["h1_sl"],
            mol_z,
            1,
            base_score=tot_arr[sl_mask],
            is_pubchem_only=ent["is_pub_sl"],
            mode=mode,
            w_base=w_base,
            w_pub=w_pub,
            h1_frac=DEFAULT_H1_FRAC,
        )
        sp_delta = sp_new_sl - sp_old_sl
        sp_all[sl_mask] = sp_new_sl
        tot_arr[sl_mask] = tot_arr[sl_mask] + sp_delta
        df_new = ent["df"].copy(deep=False)
        df_new["sp_all"] = sp_all
        df_new["sp_plus_f"] = sp_all + ent["formula"]
        df_new["tot_base"] = tot_arr
        blended_cache[k] = (df_new, ent["excl"], float(binfo.get("max_abs_std_ratio_err", 0.0)))

    orig_fn = BAC._prepare_molecule_stage1_stage2

    def _fast_prepare(
        c_ctx: BAC.BoardSimContext,
        ds: str,
        mid: str,
        stratum: str,
        spec: BAC.ProfileSpec,
        *,
        tau_cluster: float | None = None,
        same_murcko_dmw_da: float | None = None,
        diag_out: dict[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, set[str]]:
        df_m, excl, err = blended_cache[(ds, mid, stratum)]
        if diag_out is not None and err > 0.0:
            diag_out["w13c1_max_abs_std_ratio_err"] = max(
                float(diag_out.get("w13c1_max_abs_std_ratio_err", 0.0)), err
            )
        return df_m, excl

    sp = replace(base_spec, name=name)
    BAC._prepare_molecule_stage1_stage2 = _fast_prepare
    try:
        return BAC.evaluate_profile_across_boards(ctx, boards, sp, precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_fn


def main() -> int:
    t0 = time.monotonic()
    _log("=== Step 0: Section 6.2.1 T07 x T08 Bugfixed Synergy Sweep ===")
    assert T07_SCORES_PQ.is_file(), f"Missing T07 parquet: {T07_SCORES_PQ}"
    assert OLD_SCORES_PQ.is_file(), f"Missing old parquet: {OLD_SCORES_PQ}"

    # Verify T07 parquet has 0 external_check / CASMI rows
    t07_meta = pq.read_table(T07_SCORES_PQ, columns=["dataset"])
    t07_ds = sorted(set(t07_meta["dataset"].to_pylist()))
    DC.assert_no_casmi(t07_ds)
    _log(f"Verified T07 parquet ({len(t07_meta):,} rows, datasets={t07_ds}, 0 CASMI)")

    # 1. Load dev04_cube
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec_cube = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    t07_by_ds = _load_raw_w13c1_aligned(T07_SCORES_PQ, base)
    old_by_ds = _load_raw_w13c1_aligned(OLD_SCORES_PQ, base)
    ann_keys = load_annotated_key_set()
    is_pub_all = np.array([str(k) not in ann_keys for k in base["key"].astype(str).tolist()], dtype=bool)
    ds_arr = base["dataset"].astype(str).to_numpy()
    pub_by_ds = {ds: is_pub_all[ds_arr == ds] for ds in DC.DEV_DATASETS}

    # Evaluate baselines on dev04_cube
    _log("Evaluating dev04_cube baselines (no_w13c1 and shipped_old_w015)...")
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec_cube, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    def _run_dev04_cfg(scores_by_ds: dict[str, tuple[np.ndarray, np.ndarray]], mode: str, w_base: float, w_pub: float) -> tuple[pd.DataFrame, float]:
        max_err = 0.0

        def _hook(ds: str, ctx: dict[str, Any]):
            nonlocal max_err
            DC.assert_no_casmi([ds])
            tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            short_bool = cand["in_shortlist"].to_numpy(dtype=bool)
            sl_idx = np.flatnonzero(short_bool)
            if len(sl_idx) == 0:
                return tot_base, lib_v, cut_v
            h2_ds, h1_ds = scores_by_ds[str(ds)]
            pub_ds = pub_by_ds[str(ds)]
            prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
            sp_spec = ctx.get("spec") or {}
            a_w = float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0)) if sp_spec.get("weight_set") else 0.0
            fllr = np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0) if "formula_llr" in cand.columns else np.zeros(len(cand), dtype=np.float64)
            tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
            sp_base_sl = tot_base_sl - prior[sl_idx] - a_w * fllr[sl_idx]
            mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
            n_mol = len(ctx["mols"])
            sp_new_sl, binfo = blend_from_raw_w13c1(
                sp_base_sl,
                h2_ds[sl_idx],
                h1_ds[sl_idx],
                mol_sl,
                n_mol,
                base_score=tot_base_sl,
                is_pubchem_only=pub_ds[sl_idx],
                mode=mode,
                w_base=w_base,
                w_pub=w_pub,
                h1_frac=DEFAULT_H1_FRAC,
            )
            max_err = max(max_err, float(binfo["max_abs_std_ratio_err"]))
            tot_new = tot_base.copy()
            tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
            return tot_new, lib_v, cut_v

        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec_cube, tier="dev04", modes=MODES, hook=_hook, cube_dir=cube_dir
        )
        return pm, max_err

    shipped_old_pm, shipped_old_err = _run_dev04_cfg(old_by_ds, "uniform", 0.015, 0.015)

    # Build 6 x 3 = 18 grid configs
    grid_cfgs: list[dict[str, Any]] = []
    for wb in W_BASE_GRID:
        for wp in W_PUB_GRID:
            mode = "uniform" if wp == 0.0 else "mol_top1_pubchem"
            wp_eff = wb if wp == 0.0 else wp
            cname = f"wb{int(round(wb * 1000)):03d}_wpub{int(round(wp * 1000)):03d}"
            grid_cfgs.append({
                "name": cname,
                "mode": mode,
                "w_base": wb,
                "w_pub_label": wp,
                "w_pub_eff": wp_eff,
                "h1_frac": DEFAULT_H1_FRAC,
            })

    dev04_results: dict[str, dict[str, Any]] = {}
    _log(f"Running {len(grid_cfgs)} T07 x T08 grid configs on dev04_cube...")
    for cfg in grid_cfgs:
        pm, merr = _run_dev04_cfg(t07_by_ds, cfg["mode"], cfg["w_base"], cfg["w_pub_eff"])
        cmp_base = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=MODES, n_boot=2000)
        cmp_ship = J.compare_per_molecule(molecules, shipped_old_pm, pm, tier="dev04", modes=MODES, n_boot=2000)
        dev04_results[cfg["name"]] = {
            "max_abs_std_ratio_err": merr,
            "vs_no_w13c1": _format_dev04_cmp(cmp_base),
            "vs_shipped_old_w015": _format_dev04_cmp(cmp_ship),
        }
        nr_s = cmp_ship["noref"]
        _log(
            f"  [dev04] {cfg['name']:18s} ({cfg['mode']:16s}) err={merr:.1e} | vs_shipped noref: "
            f"env={nr_s['enveda_0_4']['diff']:+.4f} tb={nr_s['timsbench']['diff']:+.4f} "
            f"np04={nr_s['np_0_4']['diff']:+.4f} pub={nr_s['dev_pubchem_only']['diff']:+.4f} "
            f"dev04={nr_s['dev_0_4']['diff']:+.4f}"
        )

    # 2. boardsim_ac dev_2_3 (ZERO reads of sealed_1_3!)
    if "--reuse-boardsim" in sys.argv and OUT_JSON.is_file():
        _log("Reusing exact boardsim_ac dev_2_3 results from existing t07_t08_synergy_dev.json...")
        prev_doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        boardsim_results = prev_doc["boardsim_dev23_details"]
    else:
        _log("=== Running T07 x T08 grid on boardsim_ac --split dev_2_3 (20 x 400) ===")
        BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
        manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
        manifest_dev23 = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
        boards_dev23 = BAC.sample_virtual_boards(manifest_dev23, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
        base_spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
        bdn_pairs: dict[str, Any] = {}

        # Load old context for shipped_old_w015 baseline (and no_w13c1)
        orig_w13_path = BAC.W13C1_SCORES_PATH
        try:
            BAC.W13C1_SCORES_PATH = OLD_SCORES_PQ
            ctx_old = BAC.BoardSimContext(manifest_dev23, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=_log)
        finally:
            BAC.W13C1_SCORES_PATH = orig_w13_path

        pre_cache_old = _build_pre_w13c1_cache(ctx_old, boards_dev23, base_spec)
        bs_no_w13 = _eval_boardsim_with_shortlist_argmax(
            ctx_old, boards_dev23, base_spec, pre_cache_old, name="no_w13c1", mode="uniform", w_base=0.0, w_pub=0.0, bdn_pairs=bdn_pairs
        )
        bs_shipped_old = _eval_boardsim_with_shortlist_argmax(
            ctx_old, boards_dev23, base_spec, pre_cache_old, name="shipped_old_w015", mode="uniform", w_base=0.015, w_pub=0.015, bdn_pairs=bdn_pairs
        )
        del pre_cache_old, ctx_old

        # Load bugfixed T07 context
        try:
            BAC.W13C1_SCORES_PATH = T07_SCORES_PQ
            ctx_t07 = BAC.BoardSimContext(manifest_dev23, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=_log)
        finally:
            BAC.W13C1_SCORES_PATH = orig_w13_path

        pre_cache_t07 = _build_pre_w13c1_cache(ctx_t07, boards_dev23, base_spec)
        _log(f"Built T07 pre-W13-C1 cache ({len(pre_cache_t07):,} unique (ds, mid, stratum) entries)")
        boardsim_results: dict[str, dict[str, Any]] = {}
        for cfg in grid_cfgs:
            res = _eval_boardsim_with_shortlist_argmax(
                ctx_t07,
                boards_dev23,
                base_spec,
                pre_cache_t07,
                name=cfg["name"],
                mode=cfg["mode"],
                w_base=cfg["w_base"],
                w_pub=cfg["w_pub_eff"],
                bdn_pairs=bdn_pairs,
            )
            m_c = res["_mrr_flat"]
            clusters = res["_clusters_flat"]
            strata = res["_strata_flat"]

            def _pack_vs(base_res: dict[str, Any]) -> dict[str, Any]:
                m_b = base_res["_mrr_flat"]
                def_ov = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, DEFAULT_STRATUM_WEIGHTS)
                m6_ov = weighted_cluster_paired_bootstrap(m_c, m_b, clusters, strata, M6_JOINT_WEIGHTS)
                cmp_std = BAC.compare_profiles(res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
                by_st = {
                    s: {
                        "mean_cand": round(float(cmp_std["by_stratum"][s]["mean_cand"]), 6),
                        "mean_base": round(float(cmp_std["by_stratum"][s]["mean_base"]), 6),
                        "delta": round(float(cmp_std["by_stratum"][s]["delta"]), 6),
                        "ci95": [round(float(cmp_std["by_stratum"][s]["ci_lo"]), 6), round(float(cmp_std["by_stratum"][s]["ci_hi"]), 6)],
                    }
                    for s in BAC.STRATA
                }
                return {
                    "default_weights": def_ov,
                    "m6_joint_weights": m6_ov,
                    "by_stratum": by_st,
                }

            vs_no = _pack_vs(bs_no_w13)
            vs_ship = _pack_vs(bs_shipped_old)
            boardsim_results[cfg["name"]] = {
                "max_abs_std_ratio_err": float(res["w13c1_max_abs_std_ratio_err"]),
                "mean_mrr_default": round(float(res["mean_mrr"]), 6),
                "per_stratum": {s: round(float(res["per_stratum"][s]), 6) for s in BAC.STRATA},
                "vs_no_w13c1": vs_no,
                "vs_shipped_old_w015": vs_ship,
            }
            _log(
                f"  [dev_2_3] {cfg['name']:18s} | vs_shipped: def={vs_ship['default_weights']['delta']:+.5f} "
                f"[{vs_ship['default_weights']['ci95'][0]:+.5f},{vs_ship['default_weights']['ci95'][1]:+.5f}] "
                f"M6={vs_ship['m6_joint_weights']['delta']:+.5f} "
                f"[{vs_ship['m6_joint_weights']['ci95'][0]:+.5f},{vs_ship['m6_joint_weights']['ci95'][1]:+.5f}] | "
                f"C1={vs_ship['by_stratum']['Class1_twins']['delta']:+.5f} "
                f"C2A={vs_ship['by_stratum']['Class2A_coconut']['delta']:+.5f} "
                f"C2B={vs_ship['by_stratum']['Class2B_unannot']['delta']:+.5f}"
            )

    # Assemble clean Pareto table
    pareto_rows = []
    for cfg in grid_cfgs:
        cn = cfg["name"]
        d4 = dev04_results[cn]
        bs = boardsim_results[cn]
        nr_s = d4["vs_shipped_old_w015"]["noref"]
        bs_s = bs["vs_shipped_old_w015"]
        pareto_rows.append({
            **cfg,
            "dev04_max_std_err": d4["max_abs_std_ratio_err"],
            "boardsim_max_std_err": bs["max_abs_std_ratio_err"],
            "dev04_noref_vs_shipped": {s: nr_s[s]["diff"] for s in SLICES},
            "dev04_noref_vs_no_w13c1": {s: d4["vs_no_w13c1"]["noref"][s]["diff"] for s in SLICES},
            "boardsim_dev23_vs_shipped_default": bs_s["default_weights"]["delta"],
            "boardsim_dev23_vs_shipped_default_ci95": bs_s["default_weights"]["ci95"],
            "boardsim_dev23_vs_shipped_m6": bs_s["m6_joint_weights"]["delta"],
            "boardsim_dev23_vs_shipped_m6_ci95": bs_s["m6_joint_weights"]["ci95"],
            "boardsim_dev23_vs_shipped_c2a": bs_s["by_stratum"]["Class2A_coconut"]["delta"],
            "boardsim_dev23_vs_shipped_c2b": bs_s["by_stratum"]["Class2B_unannot"]["delta"],
            "boardsim_dev23_vs_no_w13c1_default": bs["vs_no_w13c1"]["default_weights"]["delta"],
            "boardsim_dev23_vs_no_w13c1_m6": bs["vs_no_w13c1"]["m6_joint_weights"]["delta"],
        })

    out_doc = {
        "schema_version": "w14_t37_step0_t07_t08_synergy/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "t07_scores_parquet": str(T07_SCORES_PQ),
        "t07_scores_rows": int(len(t07_meta)),
        "h1_frac": DEFAULT_H1_FRAC,
        "w_base_grid": list(W_BASE_GRID),
        "w_pub_grid": list(W_PUB_GRID),
        "note_w_pub_zero": "w_pub_label=0.0 denotes T08 conditional boost OFF (mode='uniform', w_eff=w_base).",
        "default_stratum_weights": DEFAULT_STRATUM_WEIGHTS,
        "m6_joint_stratum_weights_raw": M6_JOINT_RAW,
        "m6_joint_stratum_weights_norm": {k: round(v, 6) for k, v in M6_JOINT_WEIGHTS.items()},
        "shipped_old_w015_dev04_std_err": shipped_old_err,
        "pareto_table": pareto_rows,
        "dev04_details": dev04_results,
        "boardsim_dev23_details": boardsim_results,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {OUT_JSON} in {out_doc['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
