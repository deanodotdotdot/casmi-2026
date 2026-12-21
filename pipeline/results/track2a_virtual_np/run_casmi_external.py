"""Single locked external check for Track 2A Grounded Virtual NPs on CASMI 2022 transfer & CASMI 2017.

Run ONCE after explicit independent reviewer `VERDICT: PASS` (`reviewer_pass_record.md`).
ZERO tuning on CASMI: uses the exact locked dev04 `AdmissionPolicy()` (`kmax=1, min_place=4,
min_admit_modcos=0.65, sp_slot_margin=1.0, min_gen_modcos=0.58, max_score_per_mol=4`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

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
from pipeline.formula_to_isomer.lookup import Index
from pipeline.formula_to_isomer.virtual_np_grounded import (
    DEFAULT_MAX_PARENTS_PER_MOL,
    DEFAULT_MIN_MATCHED_PEAKS,
    RefParentIndex,
    find_grounded_parents,
    generate_grounded_virtual_candidates,
)
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.virtual_np_stage import (
    CUT,
    DEFAULT_COMBINER_V2,
    AdmissionPolicy,
    _write_ranked_dir,
    admit_virtual_candidates,
    load_flat_spectra,
    score_virtual_candidates_live,
)
from pipeline.paths import INPUTS, OUT

CASMI_DATASETS = ("casmi2022_transfer", "casmi2017")
MODES = ("noref", "twins")
MIN_GEN_MODCOS = 0.58
MAX_SCORE_PER_MOL = 4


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
        strata_out[sname] = rec
    return strata_out


def main() -> int:
    t0 = time.time()
    out_root = OUT / "track2a_casmi_external"
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    policy = AdmissionPolicy()
    policy.validate()
    cv2_cfg, _ = scv2.load_config(DEFAULT_COMBINER_V2)
    stage_kw = PipelineConfig.from_profile("wave_d_s4").to_stage_kwargs()

    ref = Reference()
    idx = Index()
    pidx = RefParentIndex(idx, ref, np_only=False)
    truth = judge._load_truth_keys(CASMI_DATASETS, base=None)
    print(f"Loaded Reference ({ref.n:,} spectra) & RefParentIndex ({pidx.n_parents:,} parents)")

    lao_payload: dict[str, Any] = {
        "policy": policy.__dict__,
        "min_gen_modcos": MIN_GEN_MODCOS,
        "max_score_per_mol": MAX_SCORE_PER_MOL,
        "datasets": {},
    }

    for ds in CASMI_DATASETS:
        t_ds = time.time()
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        cand_dir = ev_dir / "formula_to_isomer"
        spec_path = ev_dir / "spectra" / "spectra.parquet"
        hide_noref = ev_dir / "hide_noref.parquet"
        hide_twins = ev_dir / "hide_twins.parquet"

        base_noref_out = out_root / "stage_base" / ds / "noref"
        base_twins_out = out_root / "stage_base" / ds / "twins"
        if not (base_noref_out / "ranked.parquet").is_file() or not (base_twins_out / "ranked.parquet").is_file():
            print(f"\n[{ds}] Running live wave_d_s4 stage.run() (noref + twins in 1 pass, keep=100)...")
            rank_stage.run(
                candidates=cand_dir,
                spectra=spec_path,
                out=base_noref_out,
                hide=hide_noref,
                extra_hides={"twins": (hide_twins, base_twins_out)},
                keep=100,
                processes=8,
                **stage_kw,
            )
        else:
            print(f"\n[{ds}] Reusing existing stage_base outputs")

        mols = pq.read_table(base_noref_out / "molecules.parquet", columns=["molecule_id"]).to_pandas()["molecule_id"].astype(str).tolist()
        flat_spec = load_flat_spectra(spec_path, mols)

        # Read ranked tables and extract top-2 formulas + 1 anchor known candidate per molecule
        rk_dfs: dict[str, pd.DataFrame] = {}
        top_formulas: dict[str, list[int]] = {}
        anchor_rows: list[dict[str, Any]] = []
        anchor_sp_known: dict[str, tuple[str, float]] = {}

        for mode in MODES:
            rdir = base_noref_out if mode == "noref" else base_twins_out
            df = pq.read_table(rdir / "ranked.parquet").to_pandas()
            df["molecule_id"] = df["molecule_id"].astype(str)
            df["key"] = df["key"].astype(str)
            df["sp_known"] = (
                df["score"].fillna(0.0).to_numpy(np.float64)
                - df["prior"].fillna(0.0).to_numpy(np.float64)
                - df["formula"].fillna(0.0).to_numpy(np.float64)
                - df["fragment"].fillna(0.0).to_numpy(np.float64)
                - df["analogue"].fillna(0.0).to_numpy(np.float64)
            )
            rk_dfs[mode] = df

        # Top-2 formulas and rank-1 known anchor from noref ranked table
        for mid, grp in rk_dfs["noref"].groupby("molecule_id", sort=False):
            g_fr = grp.sort_values("formula_rank", kind="mergesort")
            fks = [int(x) for x in g_fr["formula_key"].drop_duplicates().tolist()[:2]]
            top_formulas[str(mid)] = fks
            g_rk = grp.sort_values("rank", kind="mergesort")
            r0 = g_rk.iloc[0]
            if isinstance(r0["smiles"], str) and r0["smiles"]:
                anchor_rows.append({"molecule_id": str(mid), "key": str(r0["key"]), "smiles": str(r0["smiles"])})
                anchor_sp_known[str(mid)] = (str(r0["key"]), float(r0["sp_known"]))

        # Generate grounded virtual candidates for noref & twins (Condition A + Condition B)
        vA_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        vB_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        all_to_score: list[dict[str, Any]] = list(anchor_rows)

        for mode in MODES:
            hide_p = hide_noref if mode == "noref" else hide_twins
            hidden, _ = read_hide(hide_p, mols, ref)
            parents_A, pstats = find_grounded_parents(
                mols, top_formulas, flat_spec, ref, pidx,
                hidden=hidden,
                max_parents_per_mol=DEFAULT_MAX_PARENTS_PER_MOL,
                min_modcos=MIN_GEN_MODCOS,
                min_matched_peaks=DEFAULT_MIN_MATCHED_PEAKS,
            )
            vA, vstatsA = generate_grounded_virtual_candidates(
                parents_A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=MAX_SCORE_PER_MOL, processes=8
            )
            del_map = {m: truth.get(m, set()) for m in mols}
            parents_B, _ = find_grounded_parents(
                mols, top_formulas, flat_spec, ref, pidx,
                hidden=hidden,
                excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=DEFAULT_MAX_PARENTS_PER_MOL,
                min_modcos=MIN_GEN_MODCOS,
                min_matched_peaks=DEFAULT_MIN_MATCHED_PEAKS,
            )
            vB, vstatsB = generate_grounded_virtual_candidates(
                parents_B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=MAX_SCORE_PER_MOL, processes=8
            )
            vA_by_mode[mode] = vA
            vB_by_mode[mode] = vB
            for vd in (vA, vB):
                for vl in vd.values():
                    all_to_score.extend(vl)
            print(f"  [{ds}/{mode}] parents={pstats['molecules_with_grounded_parent']}/{len(mols)} vA={vstatsA['total_virtual_candidates']} vB={vstatsB['total_virtual_candidates']}")

        # Live-score union of anchors + novel virtual candidates
        score_df = score_virtual_candidates_live(
            ds, mols, all_to_score, spec_path, cache_path=cache_dir / f"{ds}_virt_scores.parquet", processes=8
        )

        # Compute raw linear combiner score for all scored rows, then exact per-molecule comb_offset from anchor
        raw_lin_map: dict[tuple[str, str], float] = {}
        if len(score_df) > 0:
            rk_arith = np.nanmean(
                np.stack([
                    score_df["cos_A_ema"].to_numpy(np.float64),
                    score_df["cos_B_ema"].to_numpy(np.float64),
                    score_df["cos_sim67"].to_numpy(np.float64),
                    score_df["cos_final30B"].to_numpy(np.float64),
                ], axis=0),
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
            for mid_s, k_s, rl in zip(score_df["molecule_id"].astype(str), score_df["key"].astype(str), raw_lin):
                raw_lin_map[(mid_s, k_s)] = float(rl)

        comb_offset_by_mol: dict[str, float] = {}
        valid_offsets: list[float] = []
        for mid, (ak, asp) in anchor_sp_known.items():
            arl = raw_lin_map.get((mid, ak), np.nan)
            if np.isfinite(arl) and np.isfinite(asp):
                off = float(asp - arl)
                comb_offset_by_mol[mid] = off
                valid_offsets.append(off)
        med_offset = float(np.median(valid_offsets)) if valid_offsets else -30.0

        ds_lao: dict[str, Any] = {}
        for mode in MODES:
            df = rk_dfs[mode]
            grp_map = {str(m): g.sort_values("rank", kind="mergesort") for m, g in df.groupby("molecule_id", sort=False)}
            rows_base_A, rows_cond_A, rows_cond_B = [], [], []
            for mid in mols:
                g = grp_map.get(mid)
                if g is None or len(g) == 0:
                    continue
                k_all = g["key"].astype(str).to_numpy()
                sp_all = g["sp_known"].to_numpy(np.float64)
                lib_all = g["promoted"].fillna(False).astype(bool).to_numpy()
                off_m = comb_offset_by_mol.get(mid, med_offset)

                k_top = k_all[:CUT]
                sp_top = sp_all[:CUT]
                lib_top = lib_all[:CUT]
                for rnk, ks in enumerate(k_top, 1):
                    rows_base_A.append({"molecule_id": mid, "key": str(ks), "rank": rnk, "source": "index", "is_generated": False})

                vA_rows = [{**r, "sp_v": raw_lin_map.get((mid, str(r["key"])), np.nan) + off_m} for r in vA_by_mode[mode].get(mid, ())]
                for item in admit_virtual_candidates(k_top, sp_top, lib_top, vA_rows, policy, top_k=CUT):
                    rows_cond_A.append({"molecule_id": mid, "key": item["key"], "rank": item["rank"], "source": item["source"], "is_generated": item["is_generated"]})

                ans_set = truth.get(mid, set())
                keep_B = [i for i, ks in enumerate(k_all) if str(ks) not in ans_set][:CUT]
                k_top_B = k_all[keep_B]
                sp_top_B = sp_all[keep_B]
                lib_top_B = lib_all[keep_B]
                vB_rows = [{**r, "sp_v": raw_lin_map.get((mid, str(r["key"])), np.nan) + off_m} for r in vB_by_mode[mode].get(mid, ())]
                for item in admit_virtual_candidates(k_top_B, sp_top_B, lib_top_B, vB_rows, policy, top_k=CUT):
                    rows_cond_B.append({"molecule_id": mid, "key": item["key"], "rank": item["rank"], "source": item["source"], "is_generated": item["is_generated"]})

            d_base = out_root / f"base_a_{mode}" / ds
            d_cA = out_root / f"cond_a_{mode}" / ds
            d_cB = out_root / f"cond_b_{mode}" / ds
            _write_ranked_dir(d_base, mols, rows_base_A)
            _write_ranked_dir(d_cA, mols, rows_cond_A)
            _write_ranked_dir(d_cB, mols, rows_cond_B)

            df_bA = judge.score_ranked_dir(d_base, truth)
            df_vA = judge.score_ranked_dir(d_cA, truth)
            df_vB = judge.score_ranked_dir(d_cB, truth)
            ds_lao[mode] = _summarize_lao_casmi(ds, df_bA, df_vA, df_vB)

        lao_payload["datasets"][ds] = ds_lao
        print(f"[{ds}] finished in {time.time() - t_ds:.1f}s")

    lao_payload["elapsed_s"] = round(time.time() - t0, 2)
    out_json = ROOT / "pipeline" / "results" / "track2a_virtual_np" / "casmi_external_lao.json"
    DC._atomic_write_json(out_json, lao_payload)
    print(f"\nWrote {out_json} ({lao_payload['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
