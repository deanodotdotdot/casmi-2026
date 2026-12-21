"""Locked external CASMI LAO runner for Track 3 Item 5 (`deep_reach`: vnp1 + vnp2 + regio_swap).

Run ONCE on CASMI 2022 transfer & CASMI 2017 ONLY after an explicit independent reviewer
`VERDICT: PASS` record is supplied via `--casmi-locked --reviewer-pass-record <path>`.
ZERO tuning on CASMI: uses the exact locked dev04 `UnifiedAdmissionPolicy()` (`kmax=2,
min_place=4, protect_top_m=2, H_top1=0.0000, prior=0.0`).

Modes:
  - `--mode plan`  : Run Phase-1 generation + ens4 regio pre-filter, count exact unique
                     `(molecule_id, key, smiles)` pairs, and write `colab_batch_score.py`
                     plans under `<out>/colab_plan/` without running Stage-2 scoring.
  - `--mode local` : Run full Phase-1 + local Stage-2 neural scoring (guarded by 10,000-pair
                     cap unless `--force-local`), emit Cond A / Cond B ranked dirs, and write
                     LAO summary JSON.
  - `--mode score` : Read precomputed Stage-2 score parquets from `--scores-dir` (e.g., Colab
                     GPU outputs), calibrate via rank-1 anchors, admit with locked policy, and
                     emit Cond A / Cond B ranked dirs + LAO summary JSON.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.config import PipelineConfig
from pipeline.evaluation import catalog as eval_catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

DEFAULT_CASMI_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_MODES = ("noref", "twins")
MIN_GEN_VNP1_MODCOS = 0.58
MAX_VNP1_PER_MOL = 4
MIN_GEN_VNP2_MODCOS = 0.62
MAX_VNP2_PER_MOL = 2
MAX_REGIO_KEEP_PER_MOL = 2
MIN_REGIO_RK_VS_TOP = -0.015


def enforce_strict_casmi_lock(
    datasets: Sequence[str],
    *,
    casmi_locked: bool,
    reviewer_pass_record: Path | None,
) -> None:
    """Refuse ANY CASMI dataset read unless BOTH `--casmi-locked` and a valid PASS record are provided."""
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
    *,
    n_boot: int = judge.BOOT,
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
        hit25_B = float((np.isfinite(pl_vB[m]) & (pl_vB[m] <= DRS.CUT)).mean())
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
        strata_out[sname] = rec
    return strata_out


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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Locked external CASMI LAO runner for Track 3 Item 5 (deep_reach).")
    p.add_argument("--datasets", default=",".join(DEFAULT_CASMI_DATASETS), help="comma-separated evaluation datasets")
    p.add_argument("--modes", default=",".join(DEFAULT_MODES), help="comma-separated hide modes (default noref,twins)")
    p.add_argument("--profile", default="wave_d_s4_t1a", help="base profile for live stage.run() baseline")
    p.add_argument("--mode", choices=("plan", "local", "score"), default="plan", help="execution mode")
    p.add_argument("--out", type=Path, default=OUT / "track3_deep_reach_casmi_external", help="working output directory")
    p.add_argument("--scores-dir", type=Path, default=None, help="for --mode score: dir with <ds>_stage2_scores.parquet")
    p.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_deep_reach" / "casmi_external_lao.json")
    p.add_argument("--casmi-locked", action="store_true", help="explicitly unlock external CASMI read (requires --reviewer-pass-record)")
    p.add_argument("--reviewer-pass-record", type=Path, default=None, help="path to fresh independent reviewer PASS record")
    p.add_argument("--processes", type=int, default=7)
    p.add_argument("--force-local", action="store_true", help="allow local scoring even when unique pairs exceed 10,000")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not datasets:
        raise ValueError("at least one dataset is required")

    # 1. STRICT CASMI LOCK — enforced BEFORE touching any CASMI file or directory!
    enforce_strict_casmi_lock(
        datasets,
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )

    t0 = time.time()
    out_root = Path(args.out).expanduser().resolve()
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    policy = DRS.UnifiedAdmissionPolicy()
    policy.validate()
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)
    stage_kw = PipelineConfig.from_profile(args.profile).to_stage_kwargs()

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    truth = judge._load_truth_keys(datasets, base=None)
    print(f"Loaded Reference ({ref.n:,} spectra) & RefParentIndex ({pidx.n_parents:,} parents)")

    ds_payloads: dict[str, dict[str, Any]] = {}
    total_unique_pairs = 0

    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        cand_dir = ev_dir / "formula_to_isomer"
        spec_path = ev_dir / "spectra" / "spectra.parquet"
        hide_noref = ev_dir / "hide_noref.parquet"
        hide_twins = ev_dir / "hide_twins.parquet"

        base_noref_out = out_root / "stage_base" / ds / "noref"
        base_twins_out = out_root / "stage_base" / ds / "twins"
        if not (base_noref_out / "ranked.parquet").is_file() or ("twins" in modes and not (base_twins_out / "ranked.parquet").is_file()):
            print(f"\n[{ds}] Running live {args.profile} stage.run() (keep=100)...")
            extra = {"twins": (hide_twins, base_twins_out)} if "twins" in modes else None
            rank_stage.run(
                candidates=cand_dir,
                spectra=spec_path,
                out=base_noref_out,
                hide=hide_noref,
                extra_hides=extra,
                keep=100,
                processes=args.processes,
                **stage_kw,
            )
        else:
            print(f"\n[{ds}] Reusing existing stage_base outputs")

        mols_df_ref = pq.read_table(base_noref_out / "molecules.parquet").to_pandas()
        mols = mols_df_ref["molecule_id"].astype(str).tolist()
        flat_spec = VNS.load_flat_spectra(spec_path, mols)

        rk_dfs: dict[str, pd.DataFrame] = {}
        mols_dfs: dict[str, pd.DataFrame] = {}
        for mode in modes:
            rdir = base_noref_out if mode == "noref" else base_twins_out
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

        # Top-2 formulas & rank-1 anchor per molecule from noref ranked table
        top_formulas: dict[str, list[int]] = {}
        anchor_rows: list[dict[str, Any]] = []
        anchor_sp_known: dict[str, tuple[str, float]] = {}
        for mid, grp in rk_dfs["noref"].groupby("molecule_id", sort=False):
            g_fr = grp.sort_values("formula_rank", kind="mergesort")
            top_formulas[str(mid)] = [int(x) for x in g_fr["formula_key"].drop_duplicates().tolist()[:2]]
            g_rk = grp.sort_values("rank", kind="mergesort")
            r0 = g_rk.iloc[0]
            if isinstance(r0["smiles"], str) and r0["smiles"]:
                anchor_rows.append({"molecule_id": str(mid), "key": str(r0["key"]), "smiles": str(r0["smiles"])})
                anchor_sp_known[str(mid)] = (str(r0["key"]), float(r0["sp_known"]))

        # Score rank-1 anchors with ens4 once for max_known_rk baseline in regio prefilter
        ds_ens4_cache: dict[tuple[str, str], float] = {}
        ds_exact_key_cache: dict[tuple[str, int], str | None] = {}
        max_known_rk: dict[str, float] = {m: -1e9 for m in mols}
        if anchor_rows:
            _ = DRS.prefilter_regio_with_ens4(
                f"{ds}:anchors",
                mols,
                {r["molecule_id"]: [{**r, "formula_key": 0, "n_routes": 1}] for r in anchor_rows},
                spec_path,
                None,
                max_known_rk,
                idx,
                max_keep_per_mol=0,
                ens4_cache=ds_ens4_cache,
                exact_key_cache=ds_exact_key_cache,
                processes=args.processes,
                log=lambda *_: None,
            )
            for r in anchor_rows:
                val = ds_ens4_cache.get((r["molecule_id"], r["smiles"]), float("nan"))
                if np.isfinite(val):
                    max_known_rk[r["molecule_id"]] = float(val)

        merged_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        merged_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        ds_unique: dict[tuple[str, str], dict[str, Any]] = {
            (r["molecule_id"], r["key"]): dict(r) for r in anchor_rows
        }

        for mode in modes:
            gen_cache_p = cache_dir / f"{ds}_{mode}_gen_v1.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                mA, mB = gdata["mA"], gdata["mB"]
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
                        {
                            "smiles": str(r["smiles"]),
                            "formula_key": int(r["formula_key"]),
                            "rank": i,
                            "score": float(r["score"]),
                            "key": str(r["key"]),
                        }
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    seeds_B[mid] = [
                        {
                            "smiles": str(r["smiles"]),
                            "formula_key": int(r["formula_key"]),
                            "rank": i,
                            "score": float(r["score"]),
                            "key": str(r["key"]),
                        }
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                # Source 1: Track 2A 1-step (Cond A & Cond B)
                p1A, _ = VNG.find_grounded_parents(
                    mols, top_formulas, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=hide_ex or None,
                    max_parents_per_mol=12, min_modcos=MIN_GEN_VNP1_MODCOS,
                )
                v1A, _ = VNG.generate_grounded_virtual_candidates(
                    p1A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=MAX_VNP1_PER_MOL, processes=args.processes,
                )
                p1B, _ = VNG.find_grounded_parents(
                    mols, top_formulas, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=excl_B,
                    max_parents_per_mol=12, min_modcos=MIN_GEN_VNP1_MODCOS,
                )
                v1B, _ = VNG.generate_grounded_virtual_candidates(
                    p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=MAX_VNP1_PER_MOL, processes=args.processes,
                )

                # Source 2: 2-step biosynthetic chains (Cond A & Cond B)
                p2A, _ = DRG.find_grounded_2step_parents(
                    mols, top_formulas, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=hide_ex or None,
                    max_parents_per_mol=6, min_modcos=MIN_GEN_VNP2_MODCOS,
                )
                v2A, _ = DRG.generate_grounded_2step_candidates(
                    p2A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=MAX_VNP2_PER_MOL, processes=args.processes,
                )
                p2B, _ = DRG.find_grounded_2step_parents(
                    mols, top_formulas, flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=excl_B,
                    max_parents_per_mol=6, min_modcos=MIN_GEN_VNP2_MODCOS,
                )
                v2B, _ = DRG.generate_grounded_2step_candidates(
                    p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=MAX_VNP2_PER_MOL, processes=args.processes,
                )

                # Source 3: Scaffold-preserving regio + paired swap -> ens4 pre-filter
                vrA_raw, _ = DRG.generate_regio_swap_candidates(
                    seeds_A, idx, deleted_keys_by_mol=None,
                    max_candidates_per_mol=120, paired_cap_per_seed=16, include_paired=True,
                    key_mode="plain_ik14", processes=args.processes,
                )
                vrA = DRS.prefilter_regio_with_ens4(
                    f"{ds}/{mode}/A", mols, vrA_raw, spec_path, None, max_known_rk, idx,
                    deleted_keys_by_mol=None, max_keep_per_mol=MAX_REGIO_KEEP_PER_MOL,
                    min_rk_vs_known_top=MIN_REGIO_RK_VS_TOP,
                    ens4_cache=ds_ens4_cache, exact_key_cache=ds_exact_key_cache,
                    processes=args.processes,
                )
                vrB_raw, _ = DRG.generate_regio_swap_candidates(
                    seeds_B, idx, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=120, paired_cap_per_seed=16, include_paired=True,
                    key_mode="plain_ik14", processes=args.processes,
                )
                vrB = DRS.prefilter_regio_with_ens4(
                    f"{ds}/{mode}/B", mols, vrB_raw, spec_path, None, max_known_rk, idx,
                    deleted_keys_by_mol=del_map, max_keep_per_mol=MAX_REGIO_KEEP_PER_MOL,
                    min_rk_vs_known_top=MIN_REGIO_RK_VS_TOP,
                    ens4_cache=ds_ens4_cache, exact_key_cache=ds_exact_key_cache,
                    processes=args.processes,
                )

                mA = DRG.merge_three_sources(mols, v1A, v2A, vrA)
                mB = DRG.merge_three_sources(mols, v1B, v2B, vrB)
                DC._atomic_write_json(gen_cache_p, {"mA": mA, "mB": mB})

            merged_A_by_mode[mode] = mA
            merged_B_by_mode[mode] = mB
            for md in (mA, mB):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        total_unique_pairs += len(ds_unique)
        print(f"[{ds}] Phase 1 complete: {len(ds_unique):,} unique (mol, key) pairs (incl. {len(anchor_rows)} anchors)")
        ds_payloads[ds] = {
            "mols": mols,
            "mols_dfs": mols_dfs,
            "rk_dfs": rk_dfs,
            "spec_path": spec_path,
            "anchor_sp_known": anchor_sp_known,
            "merged_A_by_mode": merged_A_by_mode,
            "merged_B_by_mode": merged_B_by_mode,
            "unique_to_score": list(ds_unique.values()),
        }

    print(f"\nTOTAL unique (mol, key) pairs across {datasets}: {total_unique_pairs:,}")

    # Mode = plan: emit Colab batch scoring plan and exit cleanly
    if args.mode == "plan" or (args.mode == "local" and total_unique_pairs > DRS.LOCAL_SCORE_CAP and not args.force_local):
        plan_dir = out_root / "colab_plan"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plans: dict[str, Any] = {}
        for ds, pl in ds_payloads.items():
            ds_pdir = plan_dir / ds
            ds_pdir.mkdir(parents=True, exist_ok=True)
            cand_p = ds_pdir / "candidates.parquet"
            DC._atomic_write_parquet(cand_p, pd.DataFrame(pl["unique_to_score"]))
            plans[ds] = CBS.build_plan(
                cand_p,
                ds_pdir,
                dataset=ds,
                profile=args.profile,
                casmi_locked=bool(args.casmi_locked),
                reviewer_pass_record=args.reviewer_pass_record,
            )
        summary = {
            "status": "PLAN_READY",
            "datasets": datasets,
            "modes": modes,
            "profile": args.profile,
            "total_unique_pairs": total_unique_pairs,
            "plan_dir": str(plan_dir),
            "plans": plans,
            "elapsed_s": round(time.time() - t0, 2),
        }
        DC._atomic_write_json(out_root / "casmi_plan_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0

    # Mode = local or score: load/compute Stage-2 scores, calibrate via anchors, emit Cond A & Cond B + LAO JSON
    lao_payload: dict[str, Any] = {
        "profile": args.profile,
        "policy": asdict(policy),
        "datasets": {},
    }
    for ds, pl in ds_payloads.items():
        mols = pl["mols"]
        if args.mode == "score":
            if args.scores_dir is None:
                raise ValueError("--scores-dir is required for --mode score")
            sp_file = Path(args.scores_dir) / f"{ds}_stage2_scores.parquet"
            if not sp_file.is_file():
                raise FileNotFoundError(f"missing precomputed Stage-2 scores: {sp_file}")
            score_df = pq.read_table(sp_file).to_pandas()
        else:
            score_df = VNS.score_virtual_candidates_live(
                ds,
                mols,
                pl["unique_to_score"],
                pl["spec_path"],
                cache_path=cache_dir / f"{ds}_stage2_scores.parquet",
                processes=args.processes,
            )

        raw_lin_map: dict[tuple[str, str], float] = {}
        gl_map: dict[tuple[str, str], float] = {}
        if len(score_df) > 0:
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
            for mid_s, k_s, rl, gv in zip(
                score_df["molecule_id"].astype(str),
                score_df["key"].astype(str),
                raw_lin,
                score_df["glacier_v2"].to_numpy(np.float64),
            ):
                raw_lin_map[(mid_s, k_s)] = float(rl)
                gl_map[(mid_s, k_s)] = float(gv)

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
            rows_base_A, rows_cond_A, rows_cond_B = [], [], []
            for mid in mols:
                g = grp_map.get(mid)
                if g is None or g.empty:
                    continue
                off_m = comb_offset_by_mol.get(mid, med_offset)
                known_A = g.to_dict(orient="records")
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in known_A:
                    fki = int(kr["formula_key"])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                default_f = fk_to_f[int(known_A[0]["formula_key"])] if known_A else (0.0, 1)

                for rnk, kr in enumerate(known_A[: DRS.CUT], 1):
                    rows_base_A.append({**kr, "rank": rnk, "source": kr.get("source", "index"), "is_generated": False})

                def _prep_novels(raw_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
                    out_n: list[dict[str, Any]] = []
                    for nr in raw_list:
                        rl = raw_lin_map.get((mid, str(nr["key"])), float("nan"))
                        if not np.isfinite(rl):
                            continue
                        sp_n = float(rl + off_m)
                        f_val, f_rnk = fk_to_f.get(int(nr["formula_key"]), default_f)
                        out_n.append(
                            {
                                **nr,
                                "sp_neural": sp_n,
                                "formula": f_val,
                                "formula_rank": f_rnk,
                                "sp_plus_f": sp_n + f_val,
                                "glacier_v2": gl_map.get((mid, str(nr["key"])), float("nan")),
                            }
                        )
                    return out_n

                rows_cond_A.extend(
                    DRS.admit_unified_candidates(known_A, _prep_novels(pl["merged_A_by_mode"][mode].get(mid, ())), policy, top_k=DRS.CUT)
                )
                ans_set = truth.get(mid, set())
                known_B = [kr for kr in known_A if str(kr["key"]) not in ans_set]
                rows_cond_B.extend(
                    DRS.admit_unified_candidates(known_B, _prep_novels(pl["merged_B_by_mode"][mode].get(mid, ())), policy, top_k=DRS.CUT)
                )

            d_base = out_root / "base_a" / mode / ds
            d_cA = out_root / "cond_a" / mode / ds
            d_cB = out_root / "cond_b" / mode / ds
            DRS._write_ranked_dir(d_base, mols_df, rows_base_A)
            DRS._write_ranked_dir(d_cA, mols_df, rows_cond_A)
            DRS._write_ranked_dir(d_cB, mols_df, rows_cond_B)

            df_bA = judge.score_ranked_dir(d_base, truth)
            df_vA = judge.score_ranked_dir(d_cA, truth)
            df_vB = judge.score_ranked_dir(d_cB, truth)
            ds_lao[mode] = _summarize_lao_casmi(ds, df_bA, df_vA, df_vB)

        lao_payload["datasets"][ds] = ds_lao

    lao_payload["elapsed_s"] = round(time.time() - t0, 2)
    out_json = Path(args.out_json).expanduser().resolve()
    DC._atomic_write_json(out_json, lao_payload)
    print(f"\nWrote {out_json} ({lao_payload['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
