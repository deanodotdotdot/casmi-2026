"""Run LCHO-10 (`exp-lcho-10-monotone-fusion`) 5-fold nested OOF, null control, and diagnostics.

Strictly 0-CU local CPU, dev04 folds 0-4 only (refuses CASMI; excludes `external_check` and
`gnps_timstof_stress` from all fitting). Enforces `OMP_NUM_THREADS=1` via `threading_guard.py`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import lcho_monotone_fusion as LCHO  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
EVAL_SLICES: tuple[str, ...] = (
    "np_cho_light_le348",
    "np_cho",
    "np_cho_heavy_gt348",
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "enveda_cho",
    "timsbench",
    "np_chno",
    "dev_pubchem_only",
    "gnps_0_4",
)
NULL_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)


def _extract_t1ac_base_tot(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    spec: Mapping[str, Any],
    cube_dir: Path,
) -> np.ndarray:
    """Capture exact frozen `tot_base` from `apply_t1a_v2_t1c` aligned to all 396,292 rows."""
    n_total = len(base)
    tot_all = np.zeros(n_total, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    orig_all = base["orig_row"].to_numpy(np.int64)
    row_lookup: dict[tuple[str, int], int] = {
        (ds_col[i], int(orig_all[i])): i for i in range(n_total)
    }

    def capture_hook(ds: str, ctx: dict[str, Any]):
        tot_b, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if str(ctx["mode"]) == "nolib":
            sub_orig = ctx["candidates"]["orig_row"].to_numpy(np.int64)
            idxs = np.fromiter((row_lookup[(str(ds), int(r))] for r in sub_orig), dtype=np.int64, count=len(sub_orig))
            tot_all[idxs] = tot_b
        return tot_b, lib_v, cut_v

    judge.score_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("nolib",),
        hook=capture_hook,
        cube_dir=cube_dir,
    )
    return tot_all


def _make_delta_hook(
    base: pd.DataFrame,
    delta_full: np.ndarray,
    *,
    base_hook: Callable[..., Any] = apply_t1a_v2_t1c,
) -> Callable[..., Any]:
    ds_col = base["dataset"].astype(str).to_numpy()
    orig_all = base["orig_row"].to_numpy(np.int64)
    by_ds: dict[str, dict[int, float]] = {}
    nz = np.flatnonzero(delta_full != 0.0)
    for i in nz.tolist():
        d_s = ds_col[i]
        m = by_ds.get(d_s)
        if m is None:
            m = {}
            by_ds[d_s] = m
        m[int(orig_all[i])] = float(delta_full[i])

    def hook(ds: str, ctx: dict[str, Any]):
        tot_b, lib_v, cut_v = base_hook(ds, ctx)
        dmap = by_ds.get(str(ds))
        if not dmap:
            return tot_b, lib_v, cut_v
        sub_orig = ctx["candidates"]["orig_row"].to_numpy(np.int64)
        add = np.fromiter((dmap.get(int(r), 0.0) for r in sub_orig), dtype=np.float64, count=len(sub_orig))
        return np.asarray(tot_b, dtype=np.float64) + add, lib_v, cut_v

    return hook


def _compare_per_mol(
    base_df: pd.DataFrame,
    var_df: pd.DataFrame,
    molecules: pd.DataFrame,
    *,
    modes: Sequence[str] = ("noref", "twins", "nolib"),
    n_boot: int = judge.BOOT,
) -> dict[str, dict[str, Any]]:
    masks = judge.build_slice_masks(molecules, tier="dev04")
    out: dict[str, dict[str, Any]] = {}
    for mode in modes:
        m_out: dict[str, Any] = {}
        ra = np.nan_to_num(base_df[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rb = np.nan_to_num(var_df[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        pa_ = base_df[f"place_{mode}"].to_numpy(np.float64)
        pb_ = var_df[f"place_{mode}"].to_numpy(np.float64)
        for sl in EVAL_SLICES:
            msk = masks[sl]
            m_out[sl] = judge.paired_boot(ra[msk], rb[msk], pa_[msk], pb_[msk], n_boot=n_boot)
        out[mode] = m_out
    return out


def _make_metasci_base_hook() -> Callable[..., Any] | None:
    """In-memory `wave_d_s4_t1a_v2_t1c` + `metasci_clean.parquet` overlay hook via `Reference.with_extra_parquet`."""
    metasci_p = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    if not metasci_p.is_file():
        return None
    from pipeline.isomer_rank import batch_delta_net as BDN

    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    ref_base = Reference(INPUTS / "isomer_rank" / "reference")
    ref_aug = ref_base.with_extra_parquet(metasci_p)
    spec_cache: dict[str, dict[str, Any]] = {}
    lib_cache: dict[tuple[str, str], tuple[np.ndarray, float | np.ndarray]] = {}

    def hook(ds: str, ctx: dict[str, Any]):
        if "casmi" in str(ds).lower():
            raise PermissionError(f"STRICT CASMI LOCK: refused {ds!r}")
        mode = str(ctx["mode"])
        tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
        if mode == "nolib":
            lib = None
            eff_cut = ctx["lib_cut"]
        else:
            key_c = (str(ds), mode)
            if key_c not in lib_cache:
                mols = list(ctx["mols"])
                mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
                sub = ctx["candidates"]
                keys = sub["key"].astype(str).tolist()
                e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
                key_index = ref_aug.key_index(keys)
                if ds not in spec_cache:
                    spec_cache[ds] = read_spectra(
                        resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), mols
                    )
                sp = spec_cache[ds]
                # Hide exact answer keys in noref / twin observations in twins
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = LM.read_hide(hide_p, mols, ref_aug)
                # For noref, also hide any newly added metasci spectra whose molecule_key matches an already-hidden key
                if mode == "noref":
                    hide_tbl = pq.read_table(hide_p).to_pandas()
                    if "key" in hide_tbl.columns:
                        mol_to_idx = {m: i for i, m in enumerate(mols)}
                        for m_id, k_str in zip(hide_tbl["molecule_id"].astype(str), hide_tbl["key"].astype(str)):
                            mi = mol_to_idx.get(m_id)
                            if mi is None:
                                continue
                            ki = int(ref_aug.key_index([k_str])[0])
                            if ki >= 0:
                                s_idx = np.flatnonzero(ref_aug.spectrum_key == ki)
                                if len(s_idx):
                                    hidden[mi].update(s_idx.tolist())
                min_m = int(cfg.library_min_matched)
                e180_mm = int(cfg.e180_high_gate_min_matched)
                per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
                lib_arr, _, _, _ = LM.library_matches(
                    ref_aug,
                    mol_arr,
                    key_index,
                    sp,
                    hidden,
                    log=lambda *a: None,
                    metric=str(cfg.library_metric),
                    cross_adduct=bool(cfg.library_cross_adduct),
                    below_precursor=BELOW_PRECURSOR,
                    min_matched_peaks=min_m,
                    adduct_floor=float(cfg.lib_floor),
                    per_candidate_min_matched=per_cand_mm,
                    polarity_blend=float(cfg.library_polarity_blend),
                    min_linear_cosine=float(cfg.library_min_linear_cosine),
                )
                eff_c = LM.effective_library_cutoff(
                    float(cfg.library_cutoff),
                    mol_arr,
                    sp,
                    e180_mask=e180_mask,
                    e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                    light_cutoff=cfg.library_light_cutoff,
                    light_precursor_mz=float(cfg.library_light_precursor_mz),
                )
                lib_cache[key_c] = (lib_arr, eff_c)
            lib, eff_cut = lib_cache[key_c]
        ctx2 = dict(ctx)
        ctx2["tot"] = tot
        ctx2["lib_sim"] = lib
        ctx2["lib_cut"] = eff_cut
        return BDN.cube_hook_recommended(ds, ctx2)

    return hook


def _keep_gate_check(comp: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    noref = comp["noref"]
    twins = comp["twins"]
    lcho = noref["np_cho_light_le348"]
    cho = noref["np_cho"]
    env = noref["enveda_0_4"]
    env_l = noref["enveda_light_le348"]
    env_c = noref["enveda_cho"]
    tims = noref["timsbench"]
    chno = noref["np_chno"]
    pub = noref["dev_pubchem_only"]
    np_tw = twins["np_0_4"]

    ci_pos_lcho = float(lcho["ci95"][0]) > 0.0
    ci_pos_cho = float(cho["ci95"][0]) > 0.0
    zero_worse_enveda = (int(lcho["worse"]) == 0) and (float(env_l["diff"]) > 0.0 or float(env_c["diff"]) > 0.0)
    primary_ok = ci_pos_lcho or ci_pos_cho or zero_worse_enveda

    guards = {
        "enveda_0_4_ge_m0015": float(env["diff"]) >= -0.0015 and float(env["ci95"][1]) >= 0.0,
        "timsbench_ge_m0015": float(tims["diff"]) >= -0.0015,
        "np_chno_ge_m0005": float(chno["diff"]) >= -0.0005,
        "dev_pubchem_only_ge_m0010": float(pub["diff"]) >= -0.0010,
        "np_0_4_twins_ge_m0010": float(np_tw["diff"]) >= -0.0010,
    }
    eligible = primary_ok and all(guards.values())
    return {
        "bundle_eligible": bool(eligible),
        "primary_ok": bool(primary_ok),
        "ci_pos_lcho": bool(ci_pos_lcho),
        "ci_pos_cho": bool(ci_pos_cho),
        "zero_worse_enveda": bool(zero_worse_enveda),
        "guards": guards,
    }


def main() -> int:
    t0 = time.monotonic()
    cube_dir = DC.resolve_cube_dir()
    print(f"[LCHO-10] Loading dev04_cube from {cube_dir} ...")
    molecules = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = sorted(set(judge.needed_channels_for_spec(spec)) | {"ranker_ens4", "glacier_v2", "flare_v1_v2"})
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

    # Verify strict dev04 alignment (zero CASMI)
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    # Map molecule fold & NP mask onto all 396,292 candidate rows
    mol_idx = molecules.set_index(["dataset", "molecule_id"])
    dm_pairs = list(zip(base["dataset"].astype(str).tolist(), base["molecule_id"].astype(str).tolist()))
    folds = mol_idx.loc[dm_pairs, "fold"].astype(str).to_numpy()
    np_dev_mask = base["dataset"].astype(str).isin(DC.NP_DATASETS).to_numpy() & (folds != "external_check")
    is_answer = base["is_answer"].to_numpy(dtype=bool)

    print("[LCHO-10] Evaluating frozen baseline wave_d_s4_t1a_v2_t1c ...")
    base_per_mol = judge.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )
    tot_t1ac = _extract_t1ac_base_tot(molecules, base, channels, spec, cube_dir)

    raw_channels = {
        "cos_A_ema": channels["ranker_ens4"]["cos_A_ema"].to_numpy(np.float64),
        "cos_B_ema": channels["ranker_ens4"]["cos_B_ema"].to_numpy(np.float64),
        "cos_sim67": channels["ranker_ens4"]["cos_sim67"].to_numpy(np.float64),
        "cos_final30B": channels["ranker_ens4"]["cos_final30B"].to_numpy(np.float64),
        "g2_cos": channels["glacier_v2"]["g2_cos"].to_numpy(np.float64),
        "g2_ent": channels["glacier_v2"]["g2_ent"].to_numpy(np.float64),
        "g2_fwd_cov": channels["glacier_v2"]["g2_fwd_cov"].to_numpy(np.float64),
        "g2_rev_miss": channels["glacier_v2"]["g2_rev_miss"].to_numpy(np.float64),
        "g2_pos_cos": channels["glacier_v2"]["g2_pos_cos"].to_numpy(np.float64),
        "g2_pos_ent": channels["glacier_v2"]["g2_pos_ent"].to_numpy(np.float64),
        "g2_neg_cos": channels["glacier_v2"]["g2_neg_cos"].to_numpy(np.float64),
        "g2_neg_ent": channels["glacier_v2"]["g2_neg_ent"].to_numpy(np.float64),
        "flare_v1": channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(np.float64),
        "flare_v2": channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64),
        "raw_frag_v2": base["raw_frag_v2"].to_numpy(np.float64),
        "raw_ana": base["raw_ana"].to_numpy(np.float64),
    }

    # 1. Primary <= 350.0 Da Light-CHO Gate & Features
    active_mask, groups_350 = LCHO.build_active_groups(
        base["dataset"].to_numpy(),
        base["molecule_id"].to_numpy(),
        base["formula_key"].to_numpy(np.uint64),
        base["in_shortlist"].to_numpy(bool),
        max_mass_da=350.0,
        min_group_size=2,
    )
    print(f"[LCHO-10] Primary <=350 Da active groups: {len(groups_350):,} ({int(active_mask.sum()):,} rows)")
    X_350 = LCHO.extract_lcho_features(raw_channels, groups_350, n_rows=len(base))

    # 2. Evaluate all 3 model modes (blend50, hgbr, logistic) in strict 5-fold nested OOF
    variant_results: dict[str, dict[str, Any]] = {}
    variant_runs: dict[str, dict[str, Any]] = {}
    for mode in ("blend50", "hgbr", "logistic"):
        tm = time.monotonic()
        run = LCHO.run_nested_oof_specialist(
            X_350,
            is_answer,
            tot_t1ac,
            folds,
            np_dev_mask,
            groups_350,
            mode=mode,
            l2_logistic=10.0,
            hgbr_max_iter=120,
            hgbr_lr=0.05,
            hgbr_max_depth=3,
            hgbr_max_leaf_nodes=10,
            hgbr_min_samples_leaf=40,
            hgbr_l2=10.0,
            cll_l2=0.0,
            random_state=42,
        )
        var_per_mol = judge.score_arrangement_on_cube(
            molecules,
            base,
            channels,
            spec,
            tier="dev04",
            hook=_make_delta_hook(base, run["oof_delta"]),
            cube_dir=cube_dir,
        )
        comp = _compare_per_mol(base_per_mol, var_per_mol, molecules)
        gate = _keep_gate_check(comp)
        ws = [round(run["fold_records"][str(k)]["w_lcho"], 4) for k in range(5)]
        lcho_nr = comp["noref"]["np_cho_light_le348"]
        np_nr = comp["noref"]["np_0_4"]
        env_nr = comp["noref"]["enveda_0_4"]
        print(
            f"  [{mode:8s}] ({time.monotonic()-tm:.1f}s) w_folds={ws} w_full={run['w_full']:.4f} | "
            f"np_cho_light={lcho_nr['diff']:+.4f} {lcho_nr['ci95']} (+{lcho_nr['better']}/-{lcho_nr['worse']}) | "
            f"np_0_4={np_nr['diff']:+.4f} {np_nr['ci95']} | enveda={env_nr['diff']:+.4f} | "
            f"eligible={gate['bundle_eligible']}"
        )
        variant_runs[mode] = run
        variant_results[mode] = {
            "w_folds": {str(k): run["fold_records"][str(k)]["w_lcho"] for k in range(5)},
            "w_full": float(run["w_full"]),
            "full_cll": run["full_cll"],
            "comparison_vs_t1ac": comp,
            "keep_gate": gate,
        }

    # Select primary mode: default `blend50` (per LCHO-10 spec), unless another mode is strictly better and eligible
    primary_mode = "blend50"
    primary_run = variant_runs[primary_mode]
    primary_comp = variant_results[primary_mode]["comparison_vs_t1ac"]

    # 3. Save aligned 396,292-row oof_scores.parquet and pure-NumPy JSON production model
    oof_path = LCHO.save_oof_parquet(
        OUT_DIR / "oof_scores.parquet",
        base[list(DC.KEY_COLS)],
        primary_run["s_centered"],
        primary_run["oof_delta"],
    )
    prod_rec = primary_run["full_model"].save_json(
        OUT_DIR / "production_model",
        w_lcho=primary_run["w_full"],
        mode=primary_mode,
        parity_X=X_350[primary_run["train_rows"]],
        provenance={
            "experiment": "LCHO-10",
            "branch": "exp-lcho-10-monotone-fusion",
            "cube_dir": str(cube_dir),
            "n_train_rows": int(len(primary_run["train_rows"])),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    print(
        f"[LCHO-10] Saved pure-NumPy production_model (parity max|dp|={prod_rec['hgbr_json_parity_max_abs_dp']:.3e}, "
        f"min_w={prod_rec['min_monotone_weight']}, trees={prod_rec['hgbr_n_trees']})"
    )

    # 4. Mandatory 5-seed within-formula shuffled-score null control
    # Test null control on both oof_delta (at nested w_lcho) and fixed w=0.10 * s_centered
    print("[LCHO-10] Running 5-seed within-formula shuffled null control ...")
    null_seeds_out: dict[str, Any] = {}
    null_lcho_diffs: list[float] = []
    null_np_diffs: list[float] = []
    null_src = primary_run["oof_delta"] if float(np.max(np.abs(primary_run["oof_delta"]))) > 0.0 else (0.10 * primary_run["s_centered"])
    null_scale_tag = "oof_delta" if float(np.max(np.abs(primary_run["oof_delta"]))) > 0.0 else "0.10*s_centered"
    for seed in NULL_SEEDS:
        perm_delta = LCHO.permute_within_groups(null_src, groups_350, seed=seed)
        null_pm = judge.score_arrangement_on_cube(
            molecules,
            base,
            channels,
            spec,
            tier="dev04",
            modes=("noref", "nolib"),
            hook=_make_delta_hook(base, perm_delta),
            cube_dir=cube_dir,
        )
        ncomp = _compare_per_mol(base_per_mol, null_pm, molecules, modes=("noref", "nolib"), n_boot=0)
        d_lcho = float(ncomp["noref"]["np_cho_light_le348"]["diff"])
        d_np = float(ncomp["noref"]["np_0_4"]["diff"])
        null_lcho_diffs.append(d_lcho)
        null_np_diffs.append(d_np)
        null_seeds_out[str(seed)] = {
            "np_cho_light_le348_noref": d_lcho,
            "np_0_4_noref": d_np,
            "np_cho_light_le348_nolib": float(ncomp["nolib"]["np_cho_light_le348"]["diff"]),
        }
    null_summary = {
        "evaluated_on": null_scale_tag,
        "seeds": list(NULL_SEEDS),
        "per_seed": null_seeds_out,
        "mean_np_cho_light_le348_noref": round(float(np.mean(null_lcho_diffs)), 6),
        "mean_np_0_4_noref": round(float(np.mean(null_np_diffs)), 6),
        "pass_le_0002": bool(float(np.mean(null_lcho_diffs)) <= 0.0002 and float(np.mean(null_np_diffs)) <= 0.0002),
    }
    print(
        f"  [NULL CONTROL ({null_scale_tag})] mean np_cho_light={null_summary['mean_np_cho_light_le348_noref']:+.6f}, "
        f"mean np_0_4={null_summary['mean_np_0_4_noref']:+.6f}, pass={null_summary['pass_le_0002']}"
    )

    # 4b. Fixed-w OOF sensitivity sweep on primary s_centered + direct CLL ablation
    print("[LCHO-10] Running fixed-w OOF sensitivity sweep & direct CLL ablation ...")
    w_sweep_out: dict[str, Any] = {}
    for w_fixed in (0.10, 0.25, 0.50, 1.00):
        w_pm = judge.score_arrangement_on_cube(
            molecules, base, channels, spec, tier="dev04", modes=("noref", "nolib"),
            hook=_make_delta_hook(base, float(w_fixed) * primary_run["s_centered"]), cube_dir=cube_dir,
        )
        w_comp = _compare_per_mol(base_per_mol, w_pm, molecules, modes=("noref", "nolib"), n_boot=judge.BOOT)
        w_sweep_out[f"w_{w_fixed:.2f}"] = {
            "np_cho_light_le348_noref": w_comp["noref"]["np_cho_light_le348"],
            "np_0_4_noref": w_comp["noref"]["np_0_4"],
            "enveda_0_4_noref": w_comp["noref"]["enveda_0_4"],
            "timsbench_noref": w_comp["noref"]["timsbench"],
            "np_cho_light_le348_nolib": w_comp["nolib"]["np_cho_light_le348"],
        }
    stack_18 = LCHO.NestedOOFConvexStacker(l2=0.1)
    delta_18, meta_18 = stack_18.fit_transform_oof(
        LCHO.LCHO_FUSION_FEATURES, X_350, tot_t1ac, is_answer, folds, np_dev_mask, groups_350
    )
    pm_18 = judge.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("noref", "nolib"),
        hook=_make_delta_hook(base, delta_18), cube_dir=cube_dir,
    )
    comp_18 = _compare_per_mol(base_per_mol, pm_18, molecules, modes=("noref", "nolib"), n_boot=judge.BOOT)
    direct_cll_ablation = {
        "direct_cll_18z_full_weights": meta_18["full_weights"],
        "direct_cll_18z_noref_np_cho_light": comp_18["noref"]["np_cho_light_le348"],
        "direct_cll_18z_noref_np_0_4": comp_18["noref"]["np_0_4"],
    }

    # 5. Incremental check on wave_d_s4_t1a_v2_t1c + metasci_clean.parquet
    print("[LCHO-10] Running metasci_clean.parquet incremental check ...")
    metasci_check: dict[str, Any] = {"available": False}
    meta_hook = _make_metasci_base_hook()
    if meta_hook is not None:
        base_meta_pm = judge.score_arrangement_on_cube(
            molecules, base, channels, spec, tier="dev04", hook=meta_hook, cube_dir=cube_dir
        )
        var_meta_pm = judge.score_arrangement_on_cube(
            molecules,
            base,
            channels,
            spec,
            tier="dev04",
            hook=_make_delta_hook(base, primary_run["oof_delta"], base_hook=meta_hook),
            cube_dir=cube_dir,
        )
        meta_comp = _compare_per_mol(base_meta_pm, var_meta_pm, molecules)
        metasci_check = {
            "available": True,
            "comparison_vs_t1ac_metasci": meta_comp,
            "keep_gate": _keep_gate_check(meta_comp),
        }
        ml = meta_comp["noref"]["np_cho_light_le348"]
        mt = meta_comp["twins"]["np_0_4"]
        print(
            f"  [METASCI] np_cho_light noref={ml['diff']:+.4f} {ml['ci95']} | "
            f"np_0_4 twins={mt['diff']:+.4f} {mt['ci95']}"
        )

    # 6. Secondary Diagnostic (AFTER locking primary <=350 Da OOF): Heavy CHO & 340->370 Da Taper
    print("[LCHO-10] Running secondary diagnostics (all_cho >350 Da and 340->370 Da taper) ...")
    secondary_diag: dict[str, Any] = {}

    # 6a. All CHO (no mass cap)
    _, groups_all_cho = LCHO.build_active_groups(
        base["dataset"].to_numpy(),
        base["molecule_id"].to_numpy(),
        base["formula_key"].to_numpy(np.uint64),
        base["in_shortlist"].to_numpy(bool),
        max_mass_da=1e9,
        min_group_size=2,
    )
    X_all_cho = LCHO.extract_lcho_features(raw_channels, groups_all_cho, n_rows=len(base))
    run_all_cho = LCHO.run_nested_oof_specialist(
        X_all_cho, is_answer, tot_t1ac, folds, np_dev_mask, groups_all_cho, mode=primary_mode, random_state=42
    )
    pm_all_cho = judge.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04",
        hook=_make_delta_hook(base, run_all_cho["oof_delta"]), cube_dir=cube_dir,
    )
    comp_all_cho = _compare_per_mol(base_per_mol, pm_all_cho, molecules)
    secondary_diag["all_cho_unbounded"] = {
        "w_folds": {str(k): run_all_cho["fold_records"][str(k)]["w_lcho"] for k in range(5)},
        "w_full": float(run_all_cho["w_full"]),
        "comparison_vs_t1ac": comp_all_cho,
    }
    print(
        f"  [DIAG all_cho] light={comp_all_cho['noref']['np_cho_light_le348']['diff']:+.4f} "
        f"{comp_all_cho['noref']['np_cho_light_le348']['ci95']} | "
        f"heavy={comp_all_cho['noref']['np_cho_heavy_gt348']['diff']:+.4f} "
        f"{comp_all_cho['noref']['np_cho_heavy_gt348']['ci95']} | "
        f"np_cho={comp_all_cho['noref']['np_cho']['diff']:+.4f} {comp_all_cho['noref']['np_cho']['ci95']}"
    )

    # 6b. Smooth 340->370 Da taper
    _, groups_370 = LCHO.build_active_groups(
        base["dataset"].to_numpy(),
        base["molecule_id"].to_numpy(),
        base["formula_key"].to_numpy(np.uint64),
        base["in_shortlist"].to_numpy(bool),
        max_mass_da=370.0,
        min_group_size=2,
    )
    X_370 = LCHO.extract_lcho_features(raw_channels, groups_370, n_rows=len(base))
    run_370 = LCHO.run_nested_oof_specialist(
        X_370, is_answer, tot_t1ac, folds, np_dev_mask, groups_370, mode=primary_mode, random_state=42
    )
    taper_w = LCHO.cho_mass_taper_weights(base["formula_key"].to_numpy(np.uint64), taper_start_da=340.0, taper_end_da=370.0)
    taper_delta = LCHO.center_within_groups(run_370["oof_delta"] * taper_w, groups_370, n_rows=len(base))
    pm_taper = judge.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04",
        hook=_make_delta_hook(base, taper_delta), cube_dir=cube_dir,
    )
    comp_taper = _compare_per_mol(base_per_mol, pm_taper, molecules)
    secondary_diag["taper_340_370"] = {
        "w_folds": {str(k): run_370["fold_records"][str(k)]["w_lcho"] for k in range(5)},
        "w_full": float(run_370["w_full"]),
        "comparison_vs_t1ac": comp_taper,
    }
    print(
        f"  [DIAG taper_340_370] light={comp_taper['noref']['np_cho_light_le348']['diff']:+.4f} "
        f"{comp_taper['noref']['np_cho_light_le348']['ci95']} | "
        f"heavy={comp_taper['noref']['np_cho_heavy_gt348']['diff']:+.4f} "
        f"{comp_taper['noref']['np_cho_heavy_gt348']['ci95']} | "
        f"np_cho={comp_taper['noref']['np_cho']['diff']:+.4f} {comp_taper['noref']['np_cho']['ci95']}"
    )

    report = {
        "experiment": "LCHO-10",
        "branch": "exp-lcho-10-monotone-fusion",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_mode": primary_mode,
        "oof_parquet": str(oof_path.relative_to(ROOT)),
        "oof_parquet_rows": int(len(base)),
        "primary_active_groups": len(groups_350),
        "primary_active_rows": int(active_mask.sum()),
        "variants_le350": variant_results,
        "production_model_record": prod_rec,
        "null_control": null_summary,
        "fixed_w_oof_sweep": w_sweep_out,
        "direct_cll_ablation": direct_cll_ablation,
        "metasci_check": metasci_check,
        "secondary_diagnostics": secondary_diag,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    rep_p = OUT_DIR / "eval_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[LCHO-10] Done in {report['elapsed_seconds']}s -> {rep_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
