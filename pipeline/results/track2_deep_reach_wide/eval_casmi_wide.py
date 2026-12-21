"""Single locked external CASMI LAO evaluation for `exp-w3-deep-reach-wide` (`flare_10_6_10` + frozen `dev04` specialist).

Enforces `--casmi-locked --reviewer-pass-record <path>` BEFORE touching any CASMI file.
ZERO tuning on CASMI: loads the frozen `dev04` production specialist and `WIDE_SPECIALIST_POLICY`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import catalog as eval_catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

DEFAULT_CASMI_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_MODES = ("noref", "twins")
STAGE2_COLS = [
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
]


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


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


def _boot_ci(vec: np.ndarray, n_boot: int = judge.BOOT, seed: int = judge.BOOT_SEED) -> list[float]:
    n = len(vec)
    if n == 0 or np.all(np.abs(vec) <= 1e-15) or n_boot <= 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _summarize_casmi(
    ds: str,
    base_df: pd.DataFrame,
    var_a_df: pd.DataFrame,
    var_b_df: pd.DataFrame,
    dr_a_df: pd.DataFrame | None = None,
    dr_b_df: pd.DataFrame | None = None,
    lir_a_df: pd.DataFrame | None = None,
    lir_b_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    mids = base_df["molecule_id"].astype(str).tolist()
    bA = base_df.set_index(base_df["molecule_id"].astype(str)).reindex(mids)
    vA = var_a_df.set_index(var_a_df["molecule_id"].astype(str)).reindex(mids)
    vB = var_b_df.set_index(var_b_df["molecule_id"].astype(str)).reindex(mids)

    rr_bA = np.nan_to_num(bA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vA = np.nan_to_num(vA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vB = np.nan_to_num(vB["rr"].to_numpy(np.float64), nan=0.0)
    pl_bA = bA["place"].to_numpy(np.float64)
    pl_vA = vA["place"].to_numpy(np.float64)
    pl_vB = vB["place"].to_numpy(np.float64)
    n_gen_A = vA["n_gen_in_top25"].to_numpy(np.float64) if "n_gen_in_top25" in vA.columns else np.zeros(len(mids))

    def _prep_ref(a_df: pd.DataFrame | None, b_df: pd.DataFrame | None):
        if a_df is None or b_df is None:
            return None
        rA = a_df.set_index(a_df["molecule_id"].astype(str)).reindex(mids)
        rB = b_df.set_index(b_df["molecule_id"].astype(str)).reindex(mids)
        rrA = np.nan_to_num(rA["rr"].to_numpy(np.float64), nan=0.0)
        rrB = np.nan_to_num(rB["rr"].to_numpy(np.float64), nan=0.0)
        plB = rB["place"].to_numpy(np.float64)
        return rrA - rr_bA, rrB, (np.isfinite(plB) & (plB <= LIR.CUT)).astype(np.float64)

    ref_dr = _prep_ref(dr_a_df, dr_b_df)
    ref_lir = _prep_ref(lir_a_df, lir_b_df)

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
        hit_vec = (np.isfinite(pl_vB[m]) & (pl_vB[m] <= LIR.CUT)).astype(np.float64)
        net25_vec = 0.75 * h_vec + 0.25 * g_vec
        net35_vec = 0.65 * h_vec + 0.35 * g_vec
        rec: dict[str, Any] = {
            "n": n,
            "base_mrr25": round(float(rr_bA[m].mean()), 4),
            "condA_mrr25": round(float(rr_vA[m].mean()), 4),
            "H_mrr25": round(float(h_vec.mean()), 4),
            "H_mrr25_ci95": _boot_ci(h_vec),
            "H_top1": round(h_top1, 4),
            "harmed_count": int((h_vec < -1e-12).sum()),
            "G_mrr25": round(float(g_vec.mean()), 4),
            "G_hit25": round(float(hit_vec.mean()), 4),
            "mean_gen_in_top25": round(float(np.nanmean(n_gen_A[m])), 3),
            "net_p25": round(float(net25_vec.mean()), 4),
            "net_p25_ci95": _boot_ci(net25_vec),
            "net_p35": round(float(net35_vec.mean()), 4),
            "net_p35_ci95": _boot_ci(net35_vec),
        }
        for tag, ref_t in (("vs_deep_reach", ref_dr), ("vs_local_isomer_reranker", ref_lir)):
            if ref_t is None:
                continue
            rh, rg, rhit = ref_t
            d_net25 = net25_vec - (0.75 * rh[m] + 0.25 * rg[m])
            d_net35 = net35_vec - (0.65 * rh[m] + 0.35 * rg[m])
            d_hit = hit_vec - rhit[m]
            d_h = h_vec - rh[m]
            rec[tag] = {
                "delta_net25": round(float(d_net25.mean()), 4),
                "delta_net25_ci95": _boot_ci(d_net25),
                "delta_net35": round(float(d_net35.mean()), 4),
                "delta_net35_ci95": _boot_ci(d_net35),
                "delta_G_hit25": round(float(d_hit.mean()), 4),
                "delta_H_mrr25": round(float(d_h.mean()), 4),
            }
        strata_out[sname] = rec
    return strata_out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Locked external CASMI LAO runner for deep_reach_wide.")
    ap.add_argument("--datasets", default=",".join(DEFAULT_CASMI_DATASETS))
    ap.add_argument("--modes", default=",".join(DEFAULT_MODES))
    ap.add_argument("--model-dir", type=Path, default=OUT / "track2_deep_reach_wide" / "production_specialist")
    ap.add_argument("--narrow-model-dir", type=Path, default=INPUTS / "track2_local_isomer_reranker" / "production_specialist")
    ap.add_argument("--casmi-cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT / "track2_deep_reach_wide" / "casmi_external")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline/results/track2_deep_reach_wide/casmi_external_lao.json")
    ap.add_argument("--colab-scores-parquet", type=Path, default=None)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--casmi-locked", action="store_true")
    ap.add_argument("--reviewer-pass-record", type=Path, default=None)
    args = ap.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # STRICT CASMI LOCK — enforced BEFORE touching any CASMI file!
    judge.enforce_casmi_guard(
        datasets,
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )
    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        CBS.enforce_casmi_lock(
            dataset=ds,
            spectra_path=ev_dir / "spectra" / "spectra.parquet",
            casmi_locked=bool(args.casmi_locked),
            reviewer_pass_record=args.reviewer_pass_record,
        )

    t0 = time.time()
    cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True)
    cfg.validate()
    spec, policy, prod_rec = LIR.load_production_specialist(args.model_dir)
    policy.validate()

    has_narrow_spec = (args.narrow_model_dir / "monotone_logistic.json").is_file()
    narrow_spec, narrow_pol = (LIR.load_production_specialist(args.narrow_model_dir)[:2]) if has_narrow_spec else (None, None)

    cache_root = args.casmi_cache_dir.expanduser().resolve()
    out_root = args.out.expanduser().resolve()
    wide_cache = out_root / "score_cache"
    wide_cache.mkdir(parents=True, exist_ok=True)
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)
    truth = judge._load_truth_keys(datasets, base=None)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,})", flush=True)

    # Phase 1: Generate flare_10_6_10 Stage-1 pools on CASMI 2022 & CASMI 2017 and deduplicate vs cache_root
    ds_stage1: dict[str, dict[str, Any]] = {}
    tot_net_new = 0
    for ds in datasets:
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        noref_sdir = cache_root / "stage_base" / ds / "noref"
        mols_df_nr = pq.read_table(noref_sdir / "molecules.parquet").to_pandas()
        mols = mols_df_nr["molecule_id"].astype(str).tolist()
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        spec_rk = read_spectra(spectra_path, mols, ranker_columns=True)

        # Per-molecule identity rk_stats (returns exact arithmetic mean of ens4 cosines for Stage-1 within-mol z-scoring)
        rk_stats = [{"b_std": 0.0, "z_std": 0.0} for _ in mols]
        max_known_rk = {m: -1e9 for m in mols}
        ds_ens4_cache: dict[tuple[str, str], float] = {}
        ds_fl2_cache: dict[tuple[str, str], float] = {}
        ds_key_cache: dict[tuple[str, int], str | None] = {}
        ds_unique: dict[tuple[str, str], dict[str, Any]] = {}

        for mode in modes:
            gen_p = wide_cache / f"{ds}_{mode}_wide_gen_v1.json"
            if gen_p.is_file():
                gd = json.loads(gen_p.read_text(encoding="utf-8"))
                mA, mB = gd["mA"], gd["mB"]
            else:
                sdir = cache_root / "stage_base" / ds / mode
                rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
                by_mid = {str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True) for mid, grp in rk_df.groupby("molecule_id", sort=False)}
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)
                del_map = {m: set(truth.get(m, set())) for m in mols}

                top_f_A: dict[str, list[int]] = {}
                top_f_B: dict[str, list[int]] = {}
                seeds_A: dict[str, list[dict[str, Any]]] = {}
                seeds_B: dict[str, list[dict[str, Any]]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        top_f_A[mid], top_f_B[mid], seeds_A[mid], seeds_B[mid] = [], [], [], []
                        continue
                    def _top2f(df_x: pd.DataFrame) -> list[int]:
                        sf: list[int] = []
                        for fk in df_x.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                            fki = int(fk)
                            if fki not in sf:
                                sf.append(fki)
                                if len(sf) >= 2:
                                    break
                        return sf
                    top_f_A[mid] = _top2f(df_m)
                    seeds_A[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    top_f_B[mid] = _top2f(df_b)
                    seeds_B[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                # Cond A
                p1A, _ = VNG.find_grounded_parents(mols, top_f_A, flat_spec, ref, pidx, hidden=hidden, max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos)
                v1A, _ = VNG.generate_grounded_virtual_candidates(p1A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=args.processes)
                p2A, _ = DRW.find_grounded_2step_parents(mols, top_f_A, flat_spec, ref, pidx, hidden=hidden, max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos)
                v2A, _ = DRW.generate_raw_2step_candidates(p2A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=args.processes)
                vrA, _ = DRW.generate_raw_regio_swap_candidates(seeds_A, idx, deleted_keys_by_mol=None, max_candidates_per_mol=cfg.max_raw_regio_per_mol, paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=args.processes)
                mA, _ = DRW.prefilter_wide_stage1(f"{ds}/{mode}/A", mols, v1A, v2A, vrA, spectra_path, rk_stats, max_known_rk, idx, cfg, deleted_keys_by_mol=None, ens4_cache=ds_ens4_cache, flare2_cache=ds_fl2_cache, exact_key_cache=ds_key_cache, spec_rk=spec_rk, processes=args.processes)

                # Cond B
                p1B, _ = VNG.find_grounded_parents(mols, top_f_B, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos)
                v1B, _ = VNG.generate_grounded_virtual_candidates(p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=args.processes)
                p2B, _ = DRW.find_grounded_2step_parents(mols, top_f_B, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos)
                v2B, _ = DRW.generate_raw_2step_candidates(p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=args.processes)
                vrB, _ = DRW.generate_raw_regio_swap_candidates(seeds_B, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=cfg.max_raw_regio_per_mol, paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=args.processes)
                mB, _ = DRW.prefilter_wide_stage1(f"{ds}/{mode}/B", mols, v1B, v2B, vrB, spectra_path, rk_stats, max_known_rk, idx, cfg, deleted_keys_by_mol=del_map, ens4_cache=ds_ens4_cache, flare2_cache=ds_fl2_cache, exact_key_cache=ds_key_cache, spec_rk=spec_rk, processes=args.processes)

                DC._atomic_write_json(gen_p, {"mA": mA, "mB": mB})

            for md in (mA, mB):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        ex_keys = DRW.load_existing_score_cache_keys(cache_root / "score_cache", ds)
        net_new, n_reused = DRW.deduplicate_against_score_cache(list(ds_unique.values()), ex_keys)
        tot_net_new += len(net_new)
        print(f"[{ds}] CASMI Phase 1: total_unique={len(ds_unique):,} | reused={n_reused:,} | net_new={len(net_new):,}", flush=True)
        ds_stage1[ds] = {"mols": mols, "spectra_path": spectra_path, "net_new": net_new, "n_reused": n_reused, "total_unique": len(ds_unique)}

    print(f"TOTAL CASMI net-new pairs: {tot_net_new:,} (local cap={DRW.LOCAL_SCORE_CAP:,})", flush=True)
    if args.colab_scores_parquet is not None:
        cb_all = pq.read_table(args.colab_scores_parquet).to_pandas().rename(columns={
            "glacier_v2_hybrid": "glacier_v2",
            "flare_v1_score": "flare_v1",
            "flare_v2_score": "flare_v2",
            "iceberg_hybrid": "iceberg_bf",
        })[STAGE2_COLS].copy()
        cb_all["molecule_id"] = cb_all["molecule_id"].astype(str)
        cb_all["key"] = cb_all["key"].astype(str)
        for ds in datasets:
            pl = ds_stage1[ds]
            ex_df = pq.read_table(cache_root / "score_cache" / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
            ex_df["molecule_id"] = ex_df["molecule_id"].astype(str)
            ex_df["key"] = ex_df["key"].astype(str)
            mset = set(pl["mols"])
            cb_ds = cb_all[cb_all["molecule_id"].isin(mset)].copy()
            merged = pd.concat([ex_df, cb_ds], ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
            DC._atomic_write_parquet(wide_cache / f"{ds}_stage2_scores.parquet", merged)
            print(f"[{ds}] Merged CASMI scores: {len(merged):,} total rows (ex={len(ex_df):,}, colab={len(cb_ds):,})", flush=True)
    elif tot_net_new > DRW.LOCAL_SCORE_CAP:
        plan_dir = out_root / "colab_plan"
        plan_dir.mkdir(parents=True, exist_ok=True)
        cand_dfs, spec_dfs = [], []
        for ds in datasets:
            pl = ds_stage1[ds]
            cdf = pd.DataFrame(pl["net_new"], columns=["molecule_id", "key", "smiles"])
            cand_dfs.append(cdf)
            mset = set(cdf["molecule_id"].astype(str))
            sdf = pq.read_table(pl["spectra_path"]).to_pandas()
            spec_dfs.append(sdf[sdf["molecule_id"].astype(str).isin(mset)])
        comb_dir = plan_dir / "combined"
        comb_dir.mkdir(parents=True, exist_ok=True)
        DC._atomic_write_parquet(comb_dir / "candidates.parquet", pd.concat(cand_dfs, ignore_index=True))
        DC._atomic_write_parquet(comb_dir / "spectra.parquet", pd.concat(spec_dfs, ignore_index=True))
        cplan = CBS.build_plan(
            comb_dir / "candidates.parquet",
            comb_dir,
            spectra_path=comb_dir / "spectra.parquet",
            profile="wave_d_s4_t1a",
            gpu="L4",
            fallback_gpu="T4",
            timeout_seconds=1800,
            max_cu_budget=4.0,
            session="deep-reach-wide-casmi",
            casmi_locked=True,
            reviewer_pass_record=args.reviewer_pass_record,
        )
        DC._atomic_write_json(out_root / "casmi_colab_plan.json", {"status": "PRE_RUN_COLAB_NEEDED", "total_net_new": tot_net_new, "plan": cplan})
        print(f"Exceeded {DRW.LOCAL_SCORE_CAP:,} cap -> wrote {out_root / 'casmi_colab_plan.json'}. Stopping for Colab dispatch!", flush=True)
        return 0
    else:
        # Phase 2: Local CPU scoring of net-new CASMI pairs + merge with cached scores
        for ds in datasets:
            pl = ds_stage1[ds]
            ex_df = pq.read_table(cache_root / "score_cache" / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS]
            frames = [ex_df]
            if pl["net_new"]:
                new_df = VNS.score_virtual_candidates_live(
                    ds, pl["mols"], pl["net_new"], pl["spectra_path"],
                    cache_path=wide_cache / f"{ds}_net_new_scores.parquet",
                    processes=args.processes,
                )
                frames.append(new_df[STAGE2_COLS])
            merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
            DC._atomic_write_parquet(wide_cache / f"{ds}_stage2_scores.parquet", merged)

    # Phase 3: Apply frozen dev04 production specialist (ZERO re-tuning!) & evaluate
    payload: dict[str, Any] = {
        "model_dir": str(args.model_dir.expanduser().resolve()),
        "policy": asdict(policy),
        "production_artifacts": prod_rec.get("artifacts", {}),
        "casmi_net_new_pairs": {ds: len(ds_stage1[ds]["net_new"]) for ds in datasets},
        "datasets": {},
    }

    for ds in datasets:
        score_df = pq.read_table(wide_cache / f"{ds}_stage2_scores.parquet").to_pandas()
        rk_arith = np.nanmean(np.stack([score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], axis=0), axis=0)
        raw_lin = _raw_linear_combiner_sp(rk_arith, score_df["glacier_v2"].to_numpy(np.float64), score_df["flare_v1"].to_numpy(np.float64), score_df["flare_v2"].to_numpy(np.float64), score_df["iceberg_bf"].to_numpy(np.float64), cv2_cfg)
        score_df["rk_v"] = rk_arith
        score_df["raw_lin"] = raw_lin
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "raw_lin": float(r.raw_lin), "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
            }
            for r in score_df.itertuples(index=False)
        }

        noref_stage_df = pq.read_table(cache_root / "stage_base" / ds / "noref" / "ranked.parquet").to_pandas()
        anchor_map: dict[str, tuple[str, float]] = {}
        for mid_s, grp in noref_stage_df.groupby("molecule_id", sort=False):
            r0 = grp.sort_values("rank", kind="mergesort").iloc[0]
            sp0 = float(r0.get("spectral", 0.0) or 0.0) - float(r0.get("fragment", 0.0) or 0.0) - float(r0.get("analogue", 0.0) or 0.0)
            anchor_map[str(mid_s)] = (str(r0["key"]), sp0)

        comb_offset_by_mol: dict[str, float] = {}
        valid_offsets: list[float] = []
        for mid_s, (ak, asp) in anchor_map.items():
            sc_a = smap.get((mid_s, ak))
            if sc_a is not None and math.isfinite(sc_a["raw_lin"]) and math.isfinite(asp):
                off = float(asp - sc_a["raw_lin"])
                comb_offset_by_mol[mid_s] = off
                valid_offsets.append(off)
        med_offset = float(np.median(valid_offsets)) if valid_offsets else -30.0

        ds_out: dict[str, Any] = {}
        for mode in modes:
            gd = json.loads((wide_cache / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            mA_map, mB_map = gd["mA"], gd["mB"]
            ngd = json.loads((cache_root / "score_cache" / f"{ds}_{mode}_gen_v1.json").read_text(encoding="utf-8")) if has_narrow_spec else None

            sdir = cache_root / "stage_base" / ds / mode
            mols_df = pq.read_table(sdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
            by_mid = {str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True) for mid, grp in rk_df.groupby("molecule_id", sort=False)}

            rows_cA, rows_cB = [], []
            rows_nA, rows_nB = [], []
            for mid in mols_df["molecule_id"].astype(str).tolist():
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                off_m = comb_offset_by_mol.get(mid, med_offset)
                tkeys = truth.get(mid, set())
                rows_A = df_m.to_dict(orient="records")
                rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                anc_sc = smap.get((mid, anchor_map.get(mid, ("", 0.0))[0]))

                def _run_cond(krows, glist, model_obj, pol_obj):
                    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                    fin_all = [x for x in ksp if math.isfinite(x)]
                    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                    k_gl = [float(r["simulated"]) for r in krows if r.get("simulated") is not None and math.isfinite(float(r["simulated"]))]
                    ctx = {
                        "max_known_sp": max(fin_all) if fin_all else 0.0,
                        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                        "top1_known_sp": fin_all[0] if fin_all else 0.0,
                        "max_known_glacier_v2": max(k_gl) if k_gl else (anc_sc["glacier_v2"] if anc_sc else 0.0),
                        "max_known_rk_v": anc_sc["rk_v"] if anc_sc else 0.0,
                        "max_known_flare_v1": anc_sc["flare_v1"] if anc_sc else 0.0,
                        "max_known_flare_v2": anc_sc["flare_v2"] if anc_sc else 0.0,
                    }
                    fk_to_f = {}
                    for kr in krows:
                        fki = int(kr["formula_key"])
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                    novels = []
                    for g in glist:
                        sc = smap.get((mid, str(g["key"])))
                        if sc is None or not math.isfinite(sc["raw_lin"]):
                            continue
                        sp_n = float(sc["raw_lin"] + off_m)
                        f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                        gc = dict(g)
                        gc.update(sc)
                        gc["sp_neural"] = sp_n
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = sp_n + f_val
                        novels.append(gc)
                    X = LIR.extract_pool_features(novels, ctx)
                    probs = model_obj.predict_proba(X) if len(novels) > 0 else np.zeros(0, dtype=np.float64)
                    return LIR.admit_specialist_candidates(krows, novels, probs, pol_obj, top_k=LIR.CUT)

                rows_cA.extend(_run_cond(rows_A, mA_map.get(mid, []), spec, policy))
                rows_cB.extend(_run_cond(rows_B, mB_map.get(mid, []), spec, policy))
                if has_narrow_spec and ngd is not None:
                    rows_nA.extend(_run_cond(rows_A, ngd["mA"].get(mid, []), narrow_spec, narrow_pol))
                    rows_nB.extend(_run_cond(rows_B, ngd["mB"].get(mid, []), narrow_spec, narrow_pol))

            d_cA = out_root / "cond_a" / mode / ds
            d_cB = out_root / "cond_b" / mode / ds
            _write_ranked_dir(d_cA, mols_df, rows_cA)
            _write_ranked_dir(d_cB, mols_df, rows_cB)
            df_nA = df_nB = None
            if has_narrow_spec:
                d_nA = out_root / "ref_narrow_cond_a" / mode / ds
                d_nB = out_root / "ref_narrow_cond_b" / mode / ds
                _write_ranked_dir(d_nA, mols_df, rows_nA)
                _write_ranked_dir(d_nB, mols_df, rows_nB)
                df_nA = judge.score_ranked_dir(d_nA, truth)
                df_nB = judge.score_ranked_dir(d_nB, truth)

            df_bA = judge.score_ranked_dir(cache_root / "base_a" / mode / ds, truth)
            df_vA = judge.score_ranked_dir(d_cA, truth)
            df_vB = judge.score_ranked_dir(d_cB, truth)
            d_drA = cache_root / "cond_a" / mode / ds
            d_drB = cache_root / "cond_b" / mode / ds
            df_drA = judge.score_ranked_dir(d_drA, truth) if (d_drA / "ranked.parquet").is_file() else None
            df_drB = judge.score_ranked_dir(d_drB, truth) if (d_drB / "ranked.parquet").is_file() else None
            ds_out[mode] = _summarize_casmi(ds, df_bA, df_vA, df_vB, df_drA, df_drB, df_nA, df_nB)

        payload["datasets"][ds] = ds_out

    payload["elapsed_s"] = round(time.time() - t0, 2)
    DC._atomic_write_json(args.out_json.expanduser().resolve(), payload)
    print(f"Wrote {args.out_json} in {payload['elapsed_s']}s", flush=True)
    for ds in datasets:
        for mode in modes:
            print(f"\n=== {ds} ({mode}) ===", flush=True)
            for sname, r in payload["datasets"][ds][mode].items():
                if r.get("n", 0) == 0:
                    continue
                vdr = r.get("vs_deep_reach", {})
                vlir = r.get("vs_local_isomer_reranker", {})
                s_dr = f" | vsDR={vdr.get('delta_net25',0):+.4f}{vdr.get('delta_net25_ci95')}" if vdr else ""
                s_lir = f" | vsLIR={vlir.get('delta_net25',0):+.4f}{vlir.get('delta_net25_ci95')}" if vlir else ""
                print(
                    f"  {sname:26s} (n={r['n']:3d}) | H={r['H_mrr25']:+.4f} H_t1={r['H_top1']:+.4f} | "
                    f"G={r['G_mrr25']:.4f} Hit25={r['G_hit25']*100:5.2f}% gen={r['mean_gen_in_top25']:.3f} | "
                    f"Net25={r['net_p25']:+.4f}{r['net_p25_ci95']}{s_dr}{s_lir}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
