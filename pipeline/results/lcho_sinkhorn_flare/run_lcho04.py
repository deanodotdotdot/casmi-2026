"""End-to-end 0-CU CPU experiment runner for LCHO-04 (`exp-lcho-04-sinkhorn-flare`).

Runs:
  1. Captures exact frozen `wave_d_s4_t1a_v2_t1c` base scores on `dev04_cube` (0% prior shrinkage).
  2. Selects Top-25 candidates per active shortlisted light-CHO (`<= 350.0 Da`, `size >= 2`)
     `(molecule_id, formula_key)` group across all 4 dev04 datasets.
  3. Runs zero-training CPU inference (`strip_stereo = False`, float32, autocast off) over shipped
     `flare_v1_last.pt` (`adduct_weights="legacy"`) and `flare_v2_ema.pt` (`adduct_weights="formate_equal"`),
     verifying exact `FLARE` `MaxSim` parity against `dev04_cube/channels/flare_v1_v2.parquet`, and
     computing 12-iter log-domain Sinkhorn (`tau in {0.05, 0.10}`) + mass-matched connected-subgraph
     pooling (`mean`, `top3`).
  4. Fits strict 5-fold nested OOF non-negative CLL weights (`w_sinkhorn >= 0`, `w_subgraph >= 0`)
     on `np_0_4` (`fold in {'0'..'4'}`), testing `tau in {0.05, 0.10}`, `v2` vs `v1+v2`, and `mean` vs `top3`
     strictly inside inner folds.
  5. Exports pure-NumPy/JSON `lcho04_model.json` (with `< 1e-12` parity check) and aligned 396,292-row
     zstd `oof_scores.parquet`.
  6. Runs 5-seed within-(molecule_id, formula_key) shuffled-score null control.
  7. Runs 10,000-rep paired bootstrap evaluation vs `wave_d_s4_t1a_v2_t1c` across all 11 required slices
     and modes (`noref`, `twins`, `nolib`) plus fixed-weight sensitivity ablations.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import lcho_sinkhorn_flare as LCHO
from pipeline.isomer_rank import stage as rank_stage
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
RAW_CACHE_PATH = OUT / "lcho04_raw_feats.parquet"
THREADS = 5

REQUIRED_SLICES: tuple[str, ...] = (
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


def capture_t1a_v2_t1c_base(
    cube_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, Any]], pd.DataFrame]:
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = J.needed_channels_for_spec(spec)
    _, molecules, base, channels = DC.load_cube(cube_dir, channels=needed)

    captured: dict[str, dict[str, Any]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        captured.setdefault(ds, {})[mode] = {
            "tot": tot.copy(),
            "lib_sim": None if lib_v is None else lib_v.copy(),
            "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        }
        return tot, lib_v, cut_v

    base_metrics = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", hook=_capture_hook, cube_dir=cube_dir
    )
    return molecules, base, channels, captured, base_metrics


def evaluate_delta_vs_base(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    base_metrics: pd.DataFrame,
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    ds_col = base["dataset"].astype(str).to_numpy()
    results: dict[str, dict[str, float]] = {f"{k}_{m}": {} for m in modes for k in ("place", "rr")}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        d_ds = delta_full[ds_idx]

        for mode in modes:
            cap = captured[ds][mode]
            tot_new = cap["tot"] + d_ds
            pl, rr = J._eval_mrr_fast(mol_arr, n_mol, tot_new, frank, is_ans, cap["lib_sim"], cap["lib_cut"])
            for i, m in enumerate(mols):
                results[f"place_{mode}"][m] = float(pl[i])
                results[f"rr_{mode}"][m] = float(rr[i])

    cand_df = molecules.copy()
    mids = cand_df["molecule_id"].astype(str).tolist()
    for col, mp_col in results.items():
        cand_df[col] = [mp_col.get(m, 0.0 if col.startswith("rr_") else np.nan) for m in mids]

    summary = J.compare_per_molecule(molecules, base_metrics, cand_df, tier="dev04", modes=modes, n_boot=J.BOOT)
    return summary, cand_df


def run_null_control(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    base_metrics: pd.DataFrame,
    delta_to_shuffle: np.ndarray,
    active_mask: np.ndarray,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
) -> dict[str, Any]:
    """5-seed within-(molecule_id, formula_key) shuffled-score null control."""
    mids = base["molecule_id"].astype(str).to_numpy()
    fks = base["formula_key"].to_numpy(np.uint64)
    idx_act = np.flatnonzero(active_mask)

    groups: list[np.ndarray] = []
    gmap: dict[tuple[str, int], list[int]] = {}
    for i in idx_act:
        ii = int(i)
        gmap.setdefault((str(mids[ii]), int(fks[ii])), []).append(ii)
    for grp in gmap.values():
        if len(grp) >= 2:
            groups.append(np.asarray(grp, dtype=np.int64))

    per_seed: list[dict[str, float]] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        shuf = np.zeros_like(delta_to_shuffle)
        for g_idx in groups:
            shuf[g_idx] = rng.permutation(delta_to_shuffle[g_idx])
        summ, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, shuf, modes=("noref", "nolib"))
        per_seed.append({
            "seed": int(sd),
            "np_cho_light_le348_noref": float(summ["noref"]["np_cho_light_le348"]["diff"]),
            "np_cho_light_le348_nolib": float(summ["nolib"]["np_cho_light_le348"]["diff"]),
            "np_cho_noref": float(summ["noref"]["np_cho"]["diff"]),
            "np_0_4_noref": float(summ["noref"]["np_0_4"]["diff"]),
        })

    mean_light_noref = float(np.mean([x["np_cho_light_le348_noref"] for x in per_seed]))
    mean_light_nolib = float(np.mean([x["np_cho_light_le348_nolib"] for x in per_seed]))
    mean_cho_noref = float(np.mean([x["np_cho_noref"] for x in per_seed]))
    mean_np_noref = float(np.mean([x["np_0_4_noref"] for x in per_seed]))
    return {
        "n_seeds": len(seeds),
        "per_seed": per_seed,
        "mean_np_cho_light_le348_noref": mean_light_noref,
        "mean_np_cho_light_le348_nolib": mean_light_nolib,
        "mean_np_cho_noref": mean_cho_noref,
        "mean_np_0_4_noref": mean_np_noref,
        "pass_le_0_0002": bool(mean_light_noref <= 0.0002 and mean_np_noref <= 0.0002),
    }


def _extract_slice_table(summary: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mode, smap in summary.items():
        out[mode] = {}
        for sl in REQUIRED_SLICES:
            if sl in smap:
                r = smap[sl]
                ci = r.get("ci95") or [0.0, 0.0]
                out[mode][sl] = {
                    "n": int(r["n"]),
                    "base": round(float(r["base"]), 6),
                    "cand": round(float(r["variant"]), 6),
                    "diff": round(float(r["diff"]), 6),
                    "ci_lo": round(float(ci[0]), 6),
                    "ci_hi": round(float(ci[1]), 6),
                    "better": int(r["better"]),
                    "worse": int(r["worse"]),
                }
    return out


def _within_group_corr(
    feat: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> float:
    m = mask & np.isfinite(feat) & np.isfinite(ref)
    if int(m.sum()) < 10:
        return float("nan")
    r, _ = spearmanr(feat[m], ref[m])
    return float(r)


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cube_dir = DC.resolve_cube_dir()

    print("[CUBE] Capturing frozen wave_d_s4_t1a_v2_t1c base scores on dev04_cube...")
    molecules, base, channels, captured, base_metrics = capture_t1a_v2_t1c_base(cube_dir)
    n_rows = len(base)
    assert n_rows == 396292, f"Expected 396,292 rows, got {n_rows}"

    tot_base_full = np.zeros(n_rows, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        tot_base_full[ds_idx] = captured[ds]["nolib"]["tot"]

    mol_fold_map = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    mids_all = base["molecule_id"].astype(str).tolist()
    fks_all = base["formula_key"].to_numpy(np.uint64)
    sl_all = base["in_shortlist"].to_numpy(dtype=bool)
    row_folds = [mol_fold_map[m] for m in mids_all]
    is_np_fit_row = np.isin(ds_col, list(DC.NP_DATASETS)) & (np.asarray(row_folds, dtype=object) != "external_check")

    active_group_mask, top25_mask = LCHO.select_active_top_k_rows(
        mids_all, fks_all, sl_all, tot_base_full, max_mass_da=LCHO.DEFAULT_MAX_MASS_DA, top_k=LCHO.DEFAULT_TOP_K
    )
    print(
        f"[GATE] Active light-CHO (<=350 Da, grp>=2) rows={int(active_group_mask.sum()):,}, "
        f"Top-25 target rows={int(top25_mask.sum()):,}"
    )

    # 3. CPU inference on shipped FLARE v1 and v2 checkpoints (strip_stereo=False bit-exact)
    raw_feats: dict[str, np.ndarray] = {k: np.full(n_rows, np.nan, dtype=np.float64) for k in LCHO.FEATURE_NAMES}
    flare_check_v1 = np.full(n_rows, np.nan, dtype=np.float64)
    flare_check_v2 = np.full(n_rows, np.nan, dtype=np.float64)
    subgraph_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    t_inf = time.monotonic()
    if RAW_CACHE_PATH.is_file():
        print(f"[CACHE] Loading cached raw features from {RAW_CACHE_PATH}...")
        cdf = pq.read_table(RAW_CACHE_PATH).to_pandas()
        assert len(cdf) == n_rows
        for k in LCHO.FEATURE_NAMES:
            raw_feats[k] = cdf[k].to_numpy(np.float64)
        flare_check_v1 = cdf["flare_check_v1"].to_numpy(np.float64)
        flare_check_v2 = cdf["flare_check_v2"].to_numpy(np.float64)
    else:
        ckpt_v1 = INPUTS / "flare" / "flare_v1_last.pt"
        ckpt_v2 = INPUTS / "flare" / "flare_v2_ema.pt"
        assert ckpt_v1.is_file() and ckpt_v2.is_file(), "Shipped FLARE v1/v2 checkpoints missing!"

        for ds in DC.DEV_DATASETS:
            ds_idx = np.flatnonzero(ds_col == ds)
            sub = base.iloc[ds_idx]
            t25_local = np.flatnonzero(top25_mask[ds_idx])
            if len(t25_local) == 0:
                continue

            mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
            mol_map = {m: i for i, m in enumerate(mols_ds)}
            mol_codes = sub["molecule_id"].astype(str).map(mol_map).to_numpy(np.int64)
            smis_t25 = sub["smiles"].astype(str).to_numpy()[t25_local].tolist()

            sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            spectra = rank_stage.read_spectra(sp_path, mol_map, ranker_columns=True)

            t_ds = time.monotonic()
            res_v1 = LCHO.score_top_k_with_flare_checkpoint(
                ckpt_path=ckpt_v1,
                mol_indices=mol_codes,
                target_rows=t25_local,
                smiles_for_targets=smis_t25,
                spectra=spectra,
                n_molecules=len(mols_ds),
                adduct_weights_table="legacy",
                threads=THREADS,
                subgraph_cache=subgraph_cache,
                return_maxsim_check=True,
            )
            res_v2 = LCHO.score_top_k_with_flare_checkpoint(
                ckpt_path=ckpt_v2,
                mol_indices=mol_codes,
                target_rows=t25_local,
                smiles_for_targets=smis_t25,
                spectra=spectra,
                n_molecules=len(mols_ds),
                adduct_weights_table="formate_equal",
                threads=THREADS,
                subgraph_cache=subgraph_cache,
                return_maxsim_check=True,
            )
            global_rows = ds_idx[t25_local]
            raw_feats["sinkhorn_t005_v1"][global_rows] = res_v1["sinkhorn_t005"]
            raw_feats["sinkhorn_t010_v1"][global_rows] = res_v1["sinkhorn_t010"]
            raw_feats["subgraph_mean_v1"][global_rows] = res_v1["subgraph_mean"]
            raw_feats["subgraph_top3_v1"][global_rows] = res_v1["subgraph_top3"]
            flare_check_v1[global_rows] = res_v1["flare_score"]

            raw_feats["sinkhorn_t005_v2"][global_rows] = res_v2["sinkhorn_t005"]
            raw_feats["sinkhorn_t010_v2"][global_rows] = res_v2["sinkhorn_t010"]
            raw_feats["subgraph_mean_v2"][global_rows] = res_v2["subgraph_mean"]
            raw_feats["subgraph_top3_v2"][global_rows] = res_v2["subgraph_top3"]
            flare_check_v2[global_rows] = res_v2["flare_score"]

            print(
                f"  [FLARE] {ds:28s}: {len(t25_local):5d} Top-25 rows scored (v1+v2) in {time.monotonic() - t_ds:.1f}s "
                f"(finite v2={int(np.isfinite(res_v2['sinkhorn_t005']).sum())}/{len(t25_local)})"
            )

        RAW_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cache_df = pd.DataFrame({
            **raw_feats,
            "flare_check_v1": flare_check_v1,
            "flare_check_v2": flare_check_v2,
        })
        pq.write_table(pa.Table.from_pandas(cache_df, preserve_index=False), RAW_CACHE_PATH, compression="zstd")
        print(f"[CACHE] Saved raw features to {RAW_CACHE_PATH}")

    inf_elapsed = time.monotonic() - t_inf
    print(f"[FLARE] All 4 dev04 datasets scored in {inf_elapsed:.1f}s (subgraph_cache={len(subgraph_cache):,} SMILES)")

    # Verify FLARE MaxSim parity against dev04_cube shipped flare_v1_v2 channel!
    fl_ch = channels["flare_v1_v2"]
    fv1_cube = fl_ch["flare_v1_score_legacy"].to_numpy(np.float64)
    fv2_cube = fl_ch["flare_v2_score_fe"].to_numpy(np.float64)
    m_v1 = top25_mask & np.isfinite(flare_check_v1) & np.isfinite(fv1_cube)
    m_v2 = top25_mask & np.isfinite(flare_check_v2) & np.isfinite(fv2_cube)
    v1_max_diff = float(np.max(np.abs(flare_check_v1[m_v1] - fv1_cube[m_v1])))
    v2_max_diff = float(np.max(np.abs(flare_check_v2[m_v2] - fv2_cube[m_v2])))
    print(f"[PARITY] FLARE v1 vs dev04_cube max_abs_diff = {v1_max_diff:.3e} (n={int(m_v1.sum()):,})")
    print(f"[PARITY] FLARE v2 vs dev04_cube max_abs_diff = {v2_max_diff:.3e} (n={int(m_v2.sum()):,})")

    # 4. Within-(molecule_id, formula_key) mean centering (non-Top-25 and inactive rows exact 0.0)
    centered_feats = {
        k: LCHO.center_within_formula_groups(v, mids_all, fks_all, active_group_mask, scored_mask=top25_mask)
        for k, v in raw_feats.items()
    }
    for k, arr in centered_feats.items():
        assert float(np.abs(arr[~active_group_mask]).max()) == 0.0, f"Non-zero {k} on inactive rows!"
        assert float(np.abs(arr[active_group_mask & ~top25_mask]).max()) == 0.0, f"Non-zero {k} on non-Top-25 rows!"

    # Correlation diagnostics on NP Top-25 light-CHO rows
    np_t25 = top25_mask & is_np_fit_row
    corr_diag: dict[str, dict[str, float]] = {}
    for k in LCHO.FEATURE_NAMES:
        corr_diag[k] = {
            "spearman_vs_flare_v1": round(_within_group_corr(raw_feats[k], fv1_cube, np_t25), 4),
            "spearman_vs_flare_v2": round(_within_group_corr(raw_feats[k], fv2_cube, np_t25), 4),
            "spearman_vs_tot_base": round(_within_group_corr(raw_feats[k], tot_base_full, np_t25), 4),
            "std_centered": round(float(np.std(centered_feats[k][np_t25])), 6),
        }
    print("[DIAG] Feature correlations on NP Top-25 light-CHO:")
    for k, d in corr_diag.items():
        print(
            f"  {k:20s}: r(fl_v1)={d['spearman_vs_flare_v1']:.4f} "
            f"r(fl_v2)={d['spearman_vs_flare_v2']:.4f} "
            f"r(tot_base)={d['spearman_vs_tot_base']:.4f} std={d['std_centered']:.5f}"
        )

    # 5. Strict 5-fold nested OOF CLL fit on np_0_4
    print("[FIT] Running strict 5-fold nested OOF L-BFGS-B CLL (w >= 0) on np_0_4...")
    oof_fit = LCHO.fit_nested_oof_sinkhorn_flare(
        centered_feats=centered_feats,
        tot_base=tot_base_full,
        is_answer=base["is_answer"].to_numpy(dtype=bool),
        molecule_ids=mids_all,
        formula_keys=fks_all,
        active_group_mask=active_group_mask,
        folds=row_folds,
        is_np_fit_row=is_np_fit_row,
    )
    oof_delta = oof_fit["oof_delta"]
    s_centered = oof_fit["s_centered"]
    prod_rec = oof_fit["prod_record"]
    print(f"[FIT] Production fit: {prod_rec}")
    for f_id, rec in oof_fit["fold_records"].items():
        print(
            f"  fold {f_id}: sel={rec['selected']} src={rec['source']} tau={rec['tau_tag']} "
            f"sg={rec['subgraph_kind']} l2={rec['l2']} w={[round(x, 4) for x in rec['weights']]} "
            f"cll={rec['base_inner_cll']:.5f}->{rec['best_inner_cll']:.5f}"
        )

    assert float(np.abs(oof_delta[~active_group_mask]).max()) == 0.0, "Non-zero oof_delta on inactive rows!"
    assert float(np.abs(oof_delta[active_group_mask & ~top25_mask]).max()) == 0.0, "Non-zero oof_delta on non-Top-25!"

    # 6. Export pure-NumPy/JSON model & verify <1e-12 parity
    tau_val = 0.05 if prod_rec["tau_tag"] == "t005" else 0.10
    model_path = OUT_DIR / "lcho04_model.json"
    LCHO.save_model_json(
        model_path,
        source=prod_rec["source"],
        tau=tau_val,
        tau_tag=prod_rec["tau_tag"],
        subgraph_kind=prod_rec["subgraph_kind"],
        weights=prod_rec["weights"],
        metadata={
            "experiment": "LCHO-04",
            "branch": "exp-lcho-04-sinkhorn-flare",
            "prod_record": prod_rec,
            "flare_v1_cube_max_abs_diff": v1_max_diff,
            "flare_v2_cube_max_abs_diff": v2_max_diff,
        },
    )
    loaded_cfg = LCHO.load_model_json(model_path)
    pred_json = LCHO.predict_from_model_json(loaded_cfg, centered_feats, active_group_mask)
    X_prod = LCHO.build_candidate_feature_pair(
        centered_feats,
        source=prod_rec["source"],
        tau_tag=prod_rec["tau_tag"],
        subgraph_kind=prod_rec["subgraph_kind"],
    )
    pred_ref = np.zeros(n_rows, dtype=np.float64)
    pred_ref[active_group_mask] = X_prod[active_group_mask] @ np.asarray(prod_rec["weights"], dtype=np.float64)
    json_parity_diff = float(np.max(np.abs(pred_json - pred_ref)))
    assert json_parity_diff < 1e-12, f"JSON parity failed: {json_parity_diff}"
    print(f"[JSON] Exported {model_path.name}; parity max_abs_diff = {json_parity_diff:.3e}")

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    oof_path = OUT_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")
    print(f"[OUT] Wrote {oof_path.name} ({len(oof_df):,} rows)")

    # 7. Primary 10,000-rep paired bootstrap evaluation vs wave_d_s4_t1a_v2_t1c
    print("[EVAL] Running 10,000-rep paired bootstrap vs wave_d_s4_t1a_v2_t1c...")
    oof_summary, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, oof_delta)
    oof_slices = _extract_slice_table(oof_summary)
    for sl in REQUIRED_SLICES:
        r = oof_slices["noref"][sl]
        print(
            f"  [OOF noref] {sl:20s} (n={r['n']:4d}): base={r['base']:.4f} cand={r['cand']:.4f} "
            f"diff={r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] (+{r['better']}/-{r['worse']})"
        )

    # 8. 5-seed within-(molecule_id, formula_key) shuffled-score null control
    print("[NULL] Running 5-seed within-(molecule_id, formula_key) shuffled null control...")
    null_oof = run_null_control(molecules, base, captured, base_metrics, oof_delta, active_group_mask)
    print(
        f"  [NULL oof] mean_light_noref={null_oof['mean_np_cho_light_le348_noref']:+.6f} "
        f"mean_np_noref={null_oof['mean_np_0_4_noref']:+.6f} pass={null_oof['pass_le_0_0002']}"
    )

    # Also run null control on a non-zero fixed-weight perturbation if OOF was mostly zero
    null_fixed = None
    if float(np.abs(oof_delta).max()) == 0.0:
        d_probe = 2.0 * (0.5 * centered_feats["sinkhorn_t005_v2"] + 0.5 * centered_feats["subgraph_mean_v2"])
        null_fixed = run_null_control(molecules, base, captured, base_metrics, d_probe, active_group_mask)
        print(
            f"  [NULL fixed_probe] mean_light_noref={null_fixed['mean_np_cho_light_le348_noref']:+.6f} "
            f"mean_np_noref={null_fixed['mean_np_0_4_noref']:+.6f} pass={null_fixed['pass_le_0_0002']}"
        )

    # 9. Fixed-weight sensitivity ablations across single channels and combined v1+v2
    print("[ABL] Running fixed-weight sensitivity ablations...")
    ablation_specs: list[tuple[str, np.ndarray]] = [
        ("sinkhorn_t005_v2_w1", 1.0 * centered_feats["sinkhorn_t005_v2"]),
        ("sinkhorn_t005_v2_w3", 3.0 * centered_feats["sinkhorn_t005_v2"]),
        ("sinkhorn_t005_v2_w6", 6.0 * centered_feats["sinkhorn_t005_v2"]),
        ("sinkhorn_t010_v2_w3", 3.0 * centered_feats["sinkhorn_t010_v2"]),
        ("subgraph_mean_v2_w1", 1.0 * centered_feats["subgraph_mean_v2"]),
        ("subgraph_mean_v2_w3", 3.0 * centered_feats["subgraph_mean_v2"]),
        ("subgraph_top3_v2_w3", 3.0 * centered_feats["subgraph_top3_v2"]),
        ("sinkhorn_t005_v1v2_w3", 1.5 * (centered_feats["sinkhorn_t005_v1"] + centered_feats["sinkhorn_t005_v2"])),
        ("subgraph_mean_v1v2_w3", 1.5 * (centered_feats["subgraph_mean_v1"] + centered_feats["subgraph_mean_v2"])),
        (
            "comb_t005_mean_v1v2_w3",
            0.75
            * (
                centered_feats["sinkhorn_t005_v1"]
                + centered_feats["sinkhorn_t005_v2"]
                + centered_feats["subgraph_mean_v1"]
                + centered_feats["subgraph_mean_v2"]
            ),
        ),
    ]
    ablations: dict[str, Any] = {}
    for name, d_vec in ablation_specs:
        summ, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, d_vec, modes=("noref", "nolib"))
        sl_t = _extract_slice_table(summ)
        ablations[name] = {
            "np_cho_light_le348_noref": sl_t["noref"]["np_cho_light_le348"],
            "np_cho_noref": sl_t["noref"]["np_cho"],
            "enveda_0_4_noref": sl_t["noref"]["enveda_0_4"],
            "timsbench_noref": sl_t["noref"]["timsbench"],
            "np_cho_light_le348_nolib": sl_t["nolib"]["np_cho_light_le348"],
        }
        r = sl_t["noref"]["np_cho_light_le348"]
        re = sl_t["noref"]["enveda_0_4"]
        print(
            f"  [ABL {name:24s}] light_CHO={r['diff']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
            f"(+{r['better']}/-{r['worse']}) | enveda={re['diff']:+.4f}"
        )

    # Save full report
    report = {
        "experiment": "LCHO-04",
        "branch": "exp-lcho-04-sinkhorn-flare",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "inference_elapsed_s": round(inf_elapsed, 2),
        "counts": {
            "total_rows": n_rows,
            "active_light_cho_rows": int(active_group_mask.sum()),
            "top25_target_rows": int(top25_mask.sum()),
            "unique_subgraphs_cached": int(len(subgraph_cache)),
        },
        "parity": {
            "flare_v1_cube_max_abs_diff": v1_max_diff,
            "flare_v2_cube_max_abs_diff": v2_max_diff,
            "json_predict_max_abs_diff": json_parity_diff,
            "strip_stereo": False,
        },
        "feature_correlations_np_top25": corr_diag,
        "oof_fit": {
            "fold_records": oof_fit["fold_records"],
            "prod_record": prod_rec,
        },
        "oof_eval_vs_t1a_v2_t1c": oof_slices,
        "null_control_oof": null_oof,
        "null_control_fixed_probe": null_fixed,
        "fixed_weight_ablations": ablations,
    }
    rep_path = OUT_DIR / "lcho04_report.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {rep_path.name} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
