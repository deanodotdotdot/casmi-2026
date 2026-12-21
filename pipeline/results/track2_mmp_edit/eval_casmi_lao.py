"""Locked external CASMI LAO runner for `mmp_edit_gen` stacked on `deep_reach` (Wave 4-C).

Run ONCE on CASMI 2022 transfer & CASMI 2017 ONLY after an explicit independent reviewer
`VERDICT: PASS` record is supplied via `--casmi-locked --reviewer-pass-record <path>`.
ZERO tuning on CASMI: uses the exact locked dev04 `MMPAdmissionPolicy` (`kmax=2,
min_place=4, protect_top_m=2, H_top1=0.0000, prior=0.0`) and `coconut_mmp_lib.json`
(SHA-256 `d2c63ebb121ab66a727a7350aaef22b78e6e66d2d852f881ce3d8ef1e2199fda`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import catalog as eval_catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import combiner, contrastive, scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

from pipeline.results.track2_mmp_edit.run_dev04_eval import (
    CUT,
    LOCAL_SCORE_CAP,
    MMPAdmissionPolicy,
    _allocate_one,
    _filter_seeds_with_ens4,
    _merge_dr_and_mmp,
    _write_ranked_dir,
)

DEFAULT_CASMI_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_MODES = ("noref", "twins")
EXPECTED_MMP_LIB_SHA256 = "d2c63ebb121ab66a727a7350aaef22b78e6e66d2d852f881ce3d8ef1e2199fda"


def enforce_strict_casmi_lock(
    datasets: Sequence[str],
    *,
    casmi_locked: bool,
    reviewer_pass_record: Path | None,
) -> None:
    judge.enforce_casmi_guard(
        list(datasets),
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        CBS.enforce_casmi_lock(
            dataset=ds,
            spectra_path=ev_dir / "spectra" / "spectra.parquet",
            casmi_locked=casmi_locked,
            reviewer_pass_record=reviewer_pass_record,
        )


def _raw_linear_combiner_sp(
    rk: np.ndarray,
    gl: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ic: np.ndarray,
    cv2_cfg: dict[str, Any],
) -> np.ndarray:
    ch_scales = cv2_cfg["channel_scales"]
    gw = cv2_cfg["global_weights"]
    grenorm = float(cv2_cfg["global_renorm"])
    ib_scale = float(cv2_cfg.get("iceberg_backfill_scale", 1.0))

    gl_eff = np.where(np.isfinite(gl), gl, np.where(np.isfinite(ic), ic * ib_scale, np.nan))
    raw_lin = np.zeros(len(rk), np.float64)
    w_tot = np.zeros(len(rk), np.float64)
    for cname, vals in (("ranker", rk), ("glacier", gl_eff), ("flare_v1", f1), ("flare_v2", f2)):
        w_c = float(gw[cname])
        s_c = float(ch_scales[cname])
        ok = np.isfinite(vals)
        raw_lin += np.where(ok, w_c * (vals / s_c), 0.0)
        w_tot += np.where(ok, w_c, 0.0)
    return np.where(w_tot > 0, (raw_lin / np.maximum(w_tot, 1e-12)) * grenorm, np.nan)


def _hidden_key_map(hidden: np.ndarray | None, mols: Sequence[str], ref: Reference) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if hidden is None or len(hidden) == 0:
        return out
    hm = hidden // ref.n
    hr = hidden % ref.n
    h_kidx = ref.spectrum_key[hr]
    for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
        mid_h = str(mols[mi_h])
        k_val = ref.keys[ki_h]
        k_str = k_val.decode("ascii") if isinstance(k_val, (bytes, np.bytes_)) else str(k_val)
        out.setdefault(mid_h, set()).add(k_str)
    return out


def _casmi_strata_masks(ds: str, mids: list[str]) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {"all": np.ones(len(mids), dtype=bool)}
    pop = eval_catalog.population(ds)
    id_col = "case_id" if "case_id" in pop.columns else "molecule_id"
    pop_u = pop.assign(_id_str=pop[id_col].astype(str)).drop_duplicates(subset=["_id_str"])
    p_idx = pop_u.set_index("_id_str").reindex(mids)
    in_pop = p_idx[id_col].notna().to_numpy()
    has_pub = "pubchem_only" in p_idx.columns
    has_tr = all(c in p_idx.columns for c in ("in_cleaned_reference", "in_legacy_tier1", "in_legacy_tier2"))
    has_nr = "n_target_references_surviving" in p_idx.columns
    pub = p_idx["pubchem_only"].fillna(False).astype(bool).to_numpy() if has_pub else np.zeros(len(mids), dtype=bool)
    if has_pub:
        masks["annotated"] = in_pop & (~pub)
        masks["pubchem_only"] = in_pop & pub
    if has_tr and has_nr:
        trained = (
            p_idx["in_cleaned_reference"].fillna(False).astype(bool).to_numpy()
            & (~p_idx["in_legacy_tier1"].fillna(False).astype(bool).to_numpy())
            & (~p_idx["in_legacy_tier2"].fillna(False).astype(bool).to_numpy())
        )
        reachable = (
            p_idx["structure_availability"].eq("independently_available").to_numpy()
            if "structure_availability" in p_idx.columns
            else np.ones(len(mids), dtype=bool)
        )
        no_ref = p_idx["n_target_references_surviving"].fillna(0).to_numpy(np.float64) == 0.0
        unseen_nr = in_pop & (~trained) & reachable & no_ref
        masks["unseen_noref"] = unseen_nr
        if has_pub:
            masks["unseen_noref_annotated"] = unseen_nr & (~pub)
            masks["unseen_noref_pubchem_only"] = unseen_nr & pub
    return masks


def _summarize_lao_casmi(
    ds: str,
    base_df: pd.DataFrame,
    var_a_df: pd.DataFrame,
    var_b_df: pd.DataFrame,
    dr_a_df: pd.DataFrame | None = None,
    dr_b_df: pd.DataFrame | None = None,
    *,
    n_boot: int = judge.BOOT,
) -> dict[str, Any]:
    mids = base_df["molecule_id"].astype(str).tolist()
    bA = base_df.set_index(base_df["molecule_id"].astype(str)).reindex(mids)
    vA = var_a_df.set_index(var_a_df["molecule_id"].astype(str)).reindex(mids)
    vB = var_b_df.set_index(var_b_df["molecule_id"].astype(str)).reindex(mids)
    dA = dr_a_df.set_index(dr_a_df["molecule_id"].astype(str)).reindex(mids) if dr_a_df is not None else None
    dB = dr_b_df.set_index(dr_b_df["molecule_id"].astype(str)).reindex(mids) if dr_b_df is not None else None

    rr_bA = np.nan_to_num(bA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vA = np.nan_to_num(vA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vB = np.nan_to_num(vB["rr"].to_numpy(np.float64), nan=0.0)
    pl_bA = bA["place"].to_numpy(np.float64)
    pl_vA = vA["place"].to_numpy(np.float64)
    pl_vB = vB["place"].to_numpy(np.float64)
    n_gen_A = vA["n_gen_in_top25"].to_numpy(np.float64) if "n_gen_in_top25" in vA.columns else np.zeros(len(mids))

    rr_dA = np.nan_to_num(dA["rr"].to_numpy(np.float64), nan=0.0) if dA is not None else None
    rr_dB = np.nan_to_num(dB["rr"].to_numpy(np.float64), nan=0.0) if dB is not None else None

    masks = _casmi_strata_masks(ds, mids)
    strata_out: dict[str, Any] = {}
    for sname, m in masks.items():
        n = int(m.sum())
        if n == 0:
            strata_out[sname] = {"n": 0}
            continue
        h_vec = rr_vA[m] - rr_bA[m]
        g_vec = rr_vB[m]
        h_top1 = float(((pl_vA[m] == 1).mean()) - ((pl_bA[m] == 1).mean()))
        hit25_B = float((np.isfinite(pl_vB[m]) & (pl_vB[m] <= CUT)).mean())
        rec: dict[str, Any] = {
            "n": n,
            "base_mrr25": round(float(rr_bA[m].mean()), 4),
            "condA_mrr25": round(float(rr_vA[m].mean()), 4),
            "H_mrr25": round(float(h_vec.mean()), 4),
            "H_top1": round(h_top1, 4),
            "harmed_count": int((h_vec < -1e-12).sum()),
            "G_mrr25": round(float(g_vec.mean()), 4),
            "G_hit25": round(hit25_B, 4),
            "mean_gen_in_top25": round(float(np.nanmean(n_gen_A[m])), 3),
        }
        for p_lbl, p_val in (("net_p25", 0.25), ("net_p35", 0.35)):
            net_vec = (1.0 - p_val) * h_vec + p_val * g_vec
            if np.all(np.abs(net_vec) <= 1e-15) or n_boot <= 0:
                ci = [0.0, 0.0]
            else:
                rng = np.random.default_rng(judge.BOOT_SEED)
                means = np.empty(n_boot, dtype=np.float64)
                for s in range(0, n_boot, 1000):
                    k = min(1000, n_boot - s)
                    means[s : s + k] = net_vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
                ci = [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]
            rec[p_lbl] = round(float(net_vec.mean()), 4)
            rec[f"{p_lbl}_ci95"] = ci

        if rr_dA is not None and rr_dB is not None:
            dr_h = rr_dA[m] - rr_bA[m]
            dr_g = rr_dB[m]
            d_net25 = (0.75 * h_vec + 0.25 * g_vec) - (0.75 * dr_h + 0.25 * dr_g)
            if np.all(np.abs(d_net25) <= 1e-15) or n_boot <= 0:
                d_ci = [0.0, 0.0]
            else:
                rng = np.random.default_rng(judge.BOOT_SEED)
                means = np.empty(n_boot, dtype=np.float64)
                for s in range(0, n_boot, 1000):
                    k = min(1000, n_boot - s)
                    means[s : s + k] = d_net25[rng.integers(0, n, size=(k, n))].mean(axis=1)
                d_ci = [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]
            rec["delta_net_p25_vs_deep_reach"] = round(float(d_net25.mean()), 4)
            rec["delta_net_p25_vs_deep_reach_ci95"] = d_ci
        strata_out[sname] = rec
    return strata_out


def _batch_score_ens4_arith(
    ds: str,
    mols: Sequence[str],
    row_groups: Sequence[Mapping[str, list[dict[str, Any]]]],
    spectra_path: Path,
    *,
    processes: int = 8,
) -> dict[tuple[str, str], float]:
    from pipeline.isomer_rank.stage import read_spectra
    import torch

    t0 = time.time()
    uniq_pairs: dict[tuple[str, str], tuple[str, str]] = {}
    for grp in row_groups:
        for mid, clist in grp.items():
            m = str(mid)
            for r in clist:
                pk = (m, str(r["smiles"]))
                if pk not in uniq_pairs:
                    uniq_pairs[pk] = pk
    if not uniq_pairs:
        return {}

    mol_to_full_idx = {str(m): i for i, m in enumerate(mols)}
    active_mols = sorted({m for m, _ in uniq_pairs}, key=lambda x: mol_to_full_idx[x])
    active_to_idx = {m: i for i, m in enumerate(active_mols)}
    pair_list = list(uniq_pairs.values())
    vmol_act = np.array([active_to_idx[m] for m, _ in pair_list], dtype=np.int64)
    vsmis = [s for _, s in pair_list]
    uniq_smis, inv_codes = np.unique(np.asarray(vsmis, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()

    torch.set_num_threads(min(8, max(1, processes)))
    w_ship = combiner.resolve(VNS.ENS4_WEIGHT_SET)
    rk_paths = [scorers.resolve_ranker_checkpoint(fn) for fn in w_ship["ranker_files"]]
    rk_models = [contrastive.Ranker(p, threads=min(8, max(1, processes))) for p in rk_paths]
    spec_rk = read_spectra(spectra_path, active_mols, ranker_columns=True)
    rk_res = contrastive.cosines_of_several(
        rk_models,
        vmol_act,
        inv_codes.astype(np.int64),
        lambda codes: [uniq_list[int(c)] for c in codes],
        spec_rk,
        len(active_mols),
        weights="formate_equal",
        processes=processes,
        pooling="weighted-mean",
        log=lambda *_: None,
    )
    cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
    del rk_models
    rk_arith = np.nanmean(np.stack(cos_parts, axis=0), axis=0)
    cache = {pk: float(v) for pk, v in zip(pair_list, rk_arith)}
    print(
        f"  [{ds}] batched ens4 seed-MMP scoring: {len(pair_list):,} pairs across "
        f"{len(active_mols):,}/{len(mols):,} active mols in {time.time()-t0:.1f}s",
        flush=True,
    )
    return cache


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=",".join(DEFAULT_CASMI_DATASETS))
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument(
        "--deep-reach-casmi-dir",
        type=Path,
        default=Path("/home/dean/mass-spec-exp-w1-deep-reach-wire/build/track3_deep_reach_casmi_external"),
    )
    p.add_argument("--mmp-lib", type=Path, default=OUT / "track2_mmp_edit/coconut_mmp_lib.json")
    p.add_argument("--out", type=Path, default=OUT / "track2_mmp_edit_casmi_external")
    p.add_argument("--out-json", type=Path, default=ROOT / "pipeline/results/track2_mmp_edit/casmi_external_lao.json")
    p.add_argument("--casmi-locked", action="store_true")
    p.add_argument("--reviewer-pass-record", type=Path, default=None)
    p.add_argument("--processes", type=int, default=8)
    args = p.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    enforce_strict_casmi_lock(
        datasets,
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )

    # Verify exact frozen MMP library SHA-256
    lib_bytes = args.mmp_lib.read_bytes()
    lib_sha = hashlib.sha256(lib_bytes).hexdigest()
    assert lib_sha == EXPECTED_MMP_LIB_SHA256, f"MMP lib SHA mismatch: {lib_sha} != {EXPECTED_MMP_LIB_SHA256}"
    mmp_lib = MEG.MMPLibrary(json.loads(lib_bytes.decode("utf-8")))

    t0 = time.time()
    dr_casmi_dir = args.deep_reach_casmi_dir.expanduser().resolve()
    dr_cache_dir = dr_casmi_dir / "score_cache"
    out_root = args.out.expanduser().resolve()
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Exact frozen dev04 stacked policy (ZERO re-tuning on CASMI!)
    policy = MMPAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4,
        enable_vnp1=True, enable_vnp2=True, enable_regio=True,
        enable_mmp_parent=True, enable_mmp_seed=True,
    )
    policy.validate()
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    truth = judge._load_truth_keys(datasets, base=None)
    print(f"Loaded Reference ({ref.n:,}), RefParentIndex ({pidx.n_parents:,}), MMP lib (SHA {lib_sha[:12]}...)", flush=True)

    ds_payloads: dict[str, dict[str, Any]] = {}
    total_uncached = 0

    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = ev_dir / "spectra" / "spectra.parquet"
        hide_noref = ev_dir / "hide_noref.parquet"
        hide_twins = ev_dir / "hide_twins.parquet"

        stage_base_dir = dr_casmi_dir / "stage_base" / ds
        rk_dfs: dict[str, pd.DataFrame] = {}
        mols_dfs: dict[str, pd.DataFrame] = {}
        for mode in modes:
            rdir = stage_base_dir / mode
            mols_dfs[mode] = pq.read_table(rdir / "molecules.parquet").to_pandas()
            df = pq.read_table(rdir / "ranked.parquet").to_pandas()
            df["molecule_id"] = df["molecule_id"].astype(str)
            df["key"] = df["key"].astype(str)
            df["sp_known"] = (
                df["spectral"].fillna(0.0).to_numpy(np.float64)
                - df["fragment"].fillna(0.0).to_numpy(np.float64)
                - df["analogue"].fillna(0.0).to_numpy(np.float64)
            )
            rk_dfs[mode] = df

        mols = mols_dfs["noref"]["molecule_id"].astype(str).tolist()
        flat_spec = VNS.load_flat_spectra(spec_path, mols)

        top_formulas: dict[str, list[int]] = {}
        anchor_sp_known: dict[str, tuple[str, float]] = {}
        for mid, grp in rk_dfs["noref"].groupby("molecule_id", sort=False):
            g_fr = grp.sort_values("formula_rank", kind="mergesort")
            top_formulas[str(mid)] = [int(x) for x in g_fr["formula_key"].drop_duplicates().tolist()[:2]]
            g_rk = grp.sort_values("rank", kind="mergesort")
            r0 = g_rk.iloc[0]
            if isinstance(r0["smiles"], str) and r0["smiles"]:
                anchor_sp_known[str(mid)] = (str(r0["key"]), float(r0["sp_known"]))

        dr_sc_df = pq.read_table(dr_cache_dir / f"{ds}_stage2_scores.parquet").to_pandas()
        dr_cached_keys = set(zip(dr_sc_df["molecule_id"].astype(str), dr_sc_df["key"].astype(str)))

        max_known_rk: dict[str, float] = {m: -1e9 for m in mols}
        dr_rk_arith = np.nanmean(
            np.stack(
                [
                    dr_sc_df["cos_A_ema"].to_numpy(np.float64),
                    dr_sc_df["cos_B_ema"].to_numpy(np.float64),
                    dr_sc_df["cos_sim67"].to_numpy(np.float64),
                    dr_sc_df["cos_final30B"].to_numpy(np.float64),
                ],
                axis=0,
            ),
            axis=0,
        )
        dr_rk_map = {
            (str(m), str(k)): float(v)
            for m, k, v in zip(dr_sc_df["molecule_id"].astype(str), dr_sc_df["key"].astype(str), dr_rk_arith)
        }
        for mid, (ak, _) in anchor_sp_known.items():
            v = dr_rk_map.get((mid, ak), float("nan"))
            if np.isfinite(v):
                max_known_rk[mid] = float(v)

        merged_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        merged_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        dr_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        dr_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        pending_modes: dict[str, tuple[Any, Any, Any, Any]] = {}

        for mode in modes:
            dr_gdata = json.loads((dr_cache_dir / f"{ds}_{mode}_gen_v1.json").read_text(encoding="utf-8"))
            dr_A_by_mode[mode], dr_B_by_mode[mode] = dr_gdata["mA"], dr_gdata["mB"]

            gen_cache_p = cache_dir / f"{ds}_{mode}_mmp_gen_v1.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                merged_A_by_mode[mode], merged_B_by_mode[mode] = gdata["mA"], gdata["mB"]
            else:
                hide_p = hide_noref if mode == "noref" else hide_twins
                hidden, _ = read_hide(hide_p, mols, ref)
                hide_ex = _hidden_key_map(hidden, mols, ref)
                del_map = {m: set(truth.get(m, set())) for m in mols}
                excl_B = {m: (hide_ex.get(m, set()) | del_map[m]) for m in mols}

                by_mid = {
                    str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                    for mid, grp in rk_dfs[mode].groupby("molecule_id", sort=False)
                }
                seeds_A: dict[str, list[dict[str, Any]]] = {}
                seeds_B: dict[str, list[dict[str, Any]]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        seeds_A[mid], seeds_B[mid] = [], []
                        continue
                    seeds_A[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    seeds_B[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                gpA, _ = MEG.find_mmp_grounded_parents(
                    mols, top_formulas, flat_spec, ref, pidx, mmp_lib,
                    hidden=hidden, excluded_parent_keys_by_mol=hide_ex or None,
                    top_n_deltas=120, max_parents_per_mol=6, min_modcos=0.60,
                )
                vpA, _ = MEG.generate_mmp_parent_edits(
                    gpA, idx, mmp_lib, deleted_keys_by_mol=None,
                    max_candidates_per_mol=3, max_products_per_parent=8,
                )
                gpB, _ = MEG.find_mmp_grounded_parents(
                    mols, top_formulas, flat_spec, ref, pidx, mmp_lib,
                    hidden=hidden, excluded_parent_keys_by_mol=excl_B,
                    top_n_deltas=120, max_parents_per_mol=6, min_modcos=0.60,
                )
                vpB, _ = MEG.generate_mmp_parent_edits(
                    gpB, idx, mmp_lib, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=3, max_products_per_parent=8,
                )
                vcA_raw, _ = MEG.generate_mmp_seed_edits(
                    seeds_A, idx, mmp_lib, deleted_keys_by_mol=None,
                    max_candidates_per_mol=24, max_products_per_seed=12,
                )
                vcB_raw, _ = MEG.generate_mmp_seed_edits(
                    seeds_B, idx, mmp_lib, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=24, max_products_per_seed=12,
                )
                pending_modes[mode] = (vpA, vpB, vcA_raw, vcB_raw)

        if pending_modes:
            all_raw = []
            for vpA, vpB, vcA_raw, vcB_raw in pending_modes.values():
                all_raw.extend((vcA_raw, vcB_raw))
            ds_ens4_cache = _batch_score_ens4_arith(ds, mols, all_raw, spec_path, processes=args.processes)
            for mode, (vpA, vpB, vcA_raw, vcB_raw) in pending_modes.items():
                vcA = _filter_seeds_with_ens4(mols, vcA_raw, ds_ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                vcB = _filter_seeds_with_ens4(mols, vcB_raw, ds_ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                mA = MEG.merge_mmp_sources(mols, vpA, vcA)
                mB = MEG.merge_mmp_sources(mols, vpB, vcB)
                DC._atomic_write_json(cache_dir / f"{ds}_{mode}_mmp_gen_v1.json", {"mA": mA, "mB": mB})
                merged_A_by_mode[mode], merged_B_by_mode[mode] = mA, mB

        ds_unique: dict[tuple[str, str], dict[str, Any]] = {}
        for mode in modes:
            for md in (merged_A_by_mode[mode], merged_B_by_mode[mode]):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}
        uncached = [v for pk, v in ds_unique.items() if pk not in dr_cached_keys]
        total_uncached += len(uncached)
        print(f"[{ds}] mmp unique={len(ds_unique):,} | uncached vs deep_reach={len(uncached):,}", flush=True)

        ds_payloads[ds] = {
            "mols": mols,
            "mols_dfs": mols_dfs,
            "rk_dfs": rk_dfs,
            "spec_path": spec_path,
            "anchor_sp_known": anchor_sp_known,
            "merged_A_by_mode": merged_A_by_mode,
            "merged_B_by_mode": merged_B_by_mode,
            "dr_A_by_mode": dr_A_by_mode,
            "dr_B_by_mode": dr_B_by_mode,
            "dr_sc_df": dr_sc_df,
            "uncached": uncached,
        }

    print(f"TOTAL uncached CASMI mmp pairs={total_uncached:,} (cap={LOCAL_SCORE_CAP:,})", flush=True)
    if total_uncached > LOCAL_SCORE_CAP:
        raise RuntimeError(f"Exceeded local scoring cap ({total_uncached} > {LOCAL_SCORE_CAP}); stopping.")

    lao_payload: dict[str, Any] = {
        "profile": "wave_d_s4_t1a",
        "mmp_lib_sha256": lib_sha,
        "policy": asdict(policy),
        "total_uncached_mmp_pairs": total_uncached,
        "datasets": {},
    }

    for ds, pl in ds_payloads.items():
        mols = pl["mols"]
        parts = [pl["dr_sc_df"]]
        if pl["uncached"]:
            sc_new = VNS.score_virtual_candidates_live(
                ds, mols, pl["uncached"], pl["spec_path"],
                cache_path=cache_dir / f"{ds}_mmp_stage2_scores.parquet",
                processes=args.processes,
            )
            parts.append(sc_new)
        score_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="first")

        rk_arith = np.nanmean(
            np.stack(
                [
                    score_df["cos_A_ema"].to_numpy(np.float64),
                    score_df["cos_B_ema"].to_numpy(np.float64),
                    score_df["cos_sim67"].to_numpy(np.float64),
                    score_df["cos_final30B"].to_numpy(np.float64),
                ],
                axis=0,
            ),
            axis=0,
        )
        raw_lin = _raw_linear_combiner_sp(
            rk_arith,
            score_df["glacier_v2"].to_numpy(np.float64),
            score_df["flare_v1"].to_numpy(np.float64),
            score_df["flare_v2"].to_numpy(np.float64),
            score_df["iceberg_bf"].to_numpy(np.float64),
            cv2_cfg,
        )
        raw_lin_map = {
            (str(m), str(k)): float(rl)
            for m, k, rl in zip(score_df["molecule_id"].astype(str), score_df["key"].astype(str), raw_lin)
        }
        gl_map = {
            (str(m), str(k)): float(gv)
            for m, k, gv in zip(score_df["molecule_id"].astype(str), score_df["key"].astype(str), score_df["glacier_v2"].to_numpy(np.float64))
        }

        comb_offset_by_mol: dict[str, float] = {}
        valid_offsets: list[float] = []
        for mid, (ak, asp) in pl["anchor_sp_known"].items():
            arl = raw_lin_map.get((mid, ak), np.nan)
            if np.isfinite(arl) and np.isfinite(asp):
                off = float(asp - arl)
                comb_offset_by_mol[mid] = off
                valid_offsets.append(off)
        med_offset = float(np.median(valid_offsets)) if valid_offsets else -30.0

        ds_lao: dict[str, Any] = {}
        for mode in modes:
            df = pl["rk_dfs"][mode]
            mols_df = pl["mols_dfs"][mode]
            grp_map = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in df.groupby("molecule_id", sort=False)}

            gen_A = _merge_dr_and_mmp(mols, pl["dr_A_by_mode"][mode], pl["merged_A_by_mode"][mode])
            gen_B = _merge_dr_and_mmp(mols, pl["dr_B_by_mode"][mode], pl["merged_B_by_mode"][mode])

            rows_base_A, rows_cond_A, rows_cond_B = [], [], []
            for mid in mols:
                g = grp_map.get(mid)
                if g is None or g.empty:
                    continue
                off_m = comb_offset_by_mol.get(mid, med_offset)
                fk_to_f: dict[int, float] = {}
                for _, kr in g.iterrows():
                    fki = int(kr["formula_key"])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = float(kr.get("formula", 0.0) or 0.0)

                for rnk, (_, kr) in enumerate(g.head(CUT).iterrows(), 1):
                    rows_base_A.append({
                        "molecule_id": mid,
                        "key": str(kr["key"]),
                        "rank": rnk,
                        "source": "index",
                        "is_generated": False,
                        "prior": float(kr["prior"]) if "prior" in kr and pd.notna(kr["prior"]) else 0.0,
                    })

                smap_m = {}
                for nr in list(gen_A.get(mid, ())) + list(gen_B.get(mid, ())):
                    ck = str(nr["key"])
                    rl = raw_lin_map.get((mid, ck), float("nan"))
                    if np.isfinite(rl):
                        smap_m[(mid, ck)] = {
                            "sp_neural": float(rl + off_m),
                            "glacier_v2": gl_map.get((mid, ck), float("nan")),
                        }

                rows_cond_A.extend(_allocate_one(mid, g, gen_A.get(mid, ()), smap_m, fk_to_f, policy, top_k=CUT))
                ans_set = truth.get(mid, set())
                g_b = g[~g["key"].astype(str).isin(ans_set)].reset_index(drop=True)
                rows_cond_B.extend(_allocate_one(mid, g_b, gen_B.get(mid, ()), smap_m, fk_to_f, policy, top_k=CUT))

            d_base = out_root / "base_a" / mode / ds
            d_cA = out_root / "cond_a" / mode / ds
            d_cB = out_root / "cond_b" / mode / ds
            _write_ranked_dir(d_base, mols_df, rows_base_A)
            _write_ranked_dir(d_cA, mols_df, rows_cond_A)
            _write_ranked_dir(d_cB, mols_df, rows_cond_B)

            df_bA = judge.score_ranked_dir(d_base, truth)
            df_vA = judge.score_ranked_dir(d_cA, truth)
            df_vB = judge.score_ranked_dir(d_cB, truth)
            dr_dA = judge.score_ranked_dir(dr_casmi_dir / "cond_a" / mode / ds, truth)
            dr_dB = judge.score_ranked_dir(dr_casmi_dir / "cond_b" / mode / ds, truth)
            ds_lao[mode] = _summarize_lao_casmi(ds, df_bA, df_vA, df_vB, dr_dA, dr_dB)

        lao_payload["datasets"][ds] = ds_lao

    # Also run locked Condition A judge.py dirs on CASMI
    res_dir = args.out_json.expanduser().resolve().parent
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline/evaluation/judge.py"), "dirs",
        "--datasets", ",".join(datasets),
        "--casmi-locked", "--reviewer-pass-record", str(args.reviewer_pass_record),
        "--branch", "exp-w4-mmp-edit", "--track", "track2",
        "--base-noref-dir", str(out_root / "base_a/noref"),
        "--base-twins-dir", str(out_root / "base_a/twins"),
        "--noref-dir", str(out_root / "cond_a/noref"),
        "--twins-dir", str(out_root / "cond_a/twins"),
        "--out-json", str(res_dir / "judge_casmi_condA_external.json"),
    ], check=True)

    lao_payload["elapsed_s"] = round(time.time() - t0, 2)
    out_json = args.out_json.expanduser().resolve()
    DC._atomic_write_json(out_json, lao_payload)
    print(json.dumps(lao_payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
