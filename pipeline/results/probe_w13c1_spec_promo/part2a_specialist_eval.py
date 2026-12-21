"""W13-C1 Probe 2 — Part 2A: Adding W13-C1 (`H1` + `H2`) into `LocalIsomerSpecialist`.

Evaluates strict 5-fold OOF (`folds 0..4`, monotone `+1` on all positive W13-C1 features, 0 leakage):
  - Baseline shipped `0.50 * p_v1 + 0.50 * p_v1_shift` under `reach_v4_shift` and `reach_v4_tier_cal` policies
  - `v1_w13c1`, `v1_shift_w13c1`, and ensemble blends (`0.50*v1 + 0.50*v1_shift_w13c1`,
    `0.33*v1 + 0.33*v1_shift + 0.34*v1_shift_w13c1`, `0.50*v1_w13c1 + 0.50*v1_shift_w13c1`)
  - Reports OOF AP / AUROC, Tier-1/2/3 precision & recall (Place 1-3 precision, Condition A false
    admissions), dev04 LAO Net@25% paired deltas with 95% CIs (`np_annotated`, `enveda_0_4`,
    `timsbench`, `dev_0_4`, `H_top1`, Condition A harm), AND coupled `boardsim_ac` (20 x 400)
    with strict OOF specialist probabilities across all 5 strata (incl. Class 2B & Class 3A/3B).

Strict rules:
- 0-CU local CPU only (`nice -n 10`, `OMP_NUM_THREADS=1`, max 7 workers).
- ZERO CASMI reads (`casmi_files_read = 0`).
- ZERO `final_slice_t1.txt` overlap.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B01

RES_DIR = Path(__file__).resolve().parent
STAGE2_W13C1_PQ = OUT / "probe_w13c1_spec_promo" / "stage2_w13c1_v2_scores.parquet"
INDB_W13C1_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25

W13C1_EXTRA_FEATURES: tuple[str, ...] = (
    "w13c1_h2",
    "w13c1_h1_bce",
    "w13c1_h1_binT35",
    "w13c1_h75_25_knownz",
    "w13c1_h2_minus_maxk",
    "w13c1_h1_minus_maxk_z",
    "w13c1_h75_25_minus_maxk",
    "w13c1_h2_vs_pool_max",
    "w13c1_h2_vs_pool_second",
    "w13c1_h75_25_vs_pool_max",
    "w13c1_h75_25_vs_pool_second",
    "w13c1_inv_rank_pool",
)
SCHEMA_V1_W13C1 = "v1_w13c1"
SCHEMA_V1_SHIFT_W13C1 = "v1_shift_w13c1"

# Exact shipped policies
REACH_V4_SHIFT_POLICY = B01.REACH_V4_POLICY
REACH_V4_TIER_CAL_POLICY = replace(
    REACH_V4_SHIFT_POLICY,
    tier3_prob=0.60,
    tier2_prob=0.70,
    tier2_margin=1.0,
    tier1_prob=0.82,
    tier1_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _register_w13c1_schemas() -> None:
    P36._register_shift_schema()
    if SCHEMA_V1_W13C1 not in LIR.FEATURES_BY_SCHEMA:
        LIR.FEATURES_BY_SCHEMA[SCHEMA_V1_W13C1] = LIR.SPECIALIST_FEATURES + W13C1_EXTRA_FEATURES
        LIR.MONOTONE_BY_SCHEMA[SCHEMA_V1_W13C1] = LIR.MONOTONE_POS_FEATURES | frozenset(W13C1_EXTRA_FEATURES)
    if SCHEMA_V1_SHIFT_W13C1 not in LIR.FEATURES_BY_SCHEMA:
        LIR.FEATURES_BY_SCHEMA[SCHEMA_V1_SHIFT_W13C1] = (
            LIR.FEATURES_BY_SCHEMA[P36.SHIFT_SCHEMA_NAME] + W13C1_EXTRA_FEATURES
        )
        LIR.MONOTONE_BY_SCHEMA[SCHEMA_V1_SHIFT_W13C1] = (
            LIR.MONOTONE_BY_SCHEMA[P36.SHIFT_SCHEMA_NAME] | frozenset(W13C1_EXTRA_FEATURES)
        )


def load_indb_w13c1() -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    df = pq.read_table(INDB_W13C1_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    DC.assert_no_casmi(df["dataset"].unique().tolist())
    out: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        d: dict[str, tuple[float, float]] = {}
        for k, h2, h1 in zip(
            grp["key"].astype(str),
            grp["h2"].to_numpy(dtype=np.float64),
            grp["h1_bce"].to_numpy(dtype=np.float64),
        ):
            if k not in d or (math.isfinite(h2) and (not math.isfinite(d[k][0]) or h2 > d[k][0])):
                d[k] = (float(h2), float(h1))
        out[(str(ds), str(mid))] = d
    return out


def load_stage2_w13c1() -> dict[tuple[str, str, str], tuple[float, float, float]]:
    df = pq.read_table(
        STAGE2_W13C1_PQ,
        columns=["dataset", "molecule_id", "smiles", "h2_maxsim", "h1_bce", "h1_binT35"],
    ).to_pandas()
    DC.assert_no_casmi(df["dataset"].unique().tolist())
    out: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for r in df.itertuples(index=False):
        out[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = (
            float(r.h2_maxsim),
            float(r.h1_bce),
            float(r.h1_binT35),
        )
    return out


def _vs_second(v: np.ndarray) -> np.ndarray:
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    idx = np.argsort(-v, kind="mergesort")
    top1, top2 = v[idx[0]], v[idx[1]]
    out = v - top1
    out[idx[0]] = top1 - top2
    return out


def _inv_ranks(v: np.ndarray) -> np.ndarray:
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    # 1-based rank (number strictly greater + 1)
    ranks = np.array([float(np.sum(v > x) + 1) for x in v], dtype=np.float64)
    return 1.0 / np.maximum(ranks, 1.0)


def build_w13c1_matrix_for_pool(
    ds: str,
    mid: str,
    known_rows: Sequence[Mapping[str, Any]],
    novels: Sequence[Mapping[str, Any]],
    indb_map: Mapping[str, tuple[float, float]] | None,
    stage2_lookup: Mapping[tuple[str, str, str], tuple[float, float, float]],
) -> np.ndarray:
    """Build `(len(novels), 12)` W13-C1 feature matrix using ONLY `known_rows` (strict Condition A/B isolation)."""
    n = len(novels)
    nf = len(W13C1_EXTRA_FEATURES)
    if n == 0:
        return np.zeros((0, nf), dtype=np.float64)

    # Known in-DB W13-C1 stats from EXACT known_rows (excludes truth in Condition B!)
    k_h2: list[float] = []
    k_h1: list[float] = []
    if indb_map:
        for kr in known_rows:
            v = indb_map.get(str(kr["key"]))
            if v is not None and math.isfinite(v[0]) and math.isfinite(v[1]):
                k_h2.append(v[0])
                k_h1.append(v[1])
    if len(k_h2) >= 2:
        kh2_arr = np.asarray(k_h2, dtype=np.float64)
        kh1_arr = np.asarray(k_h1, dtype=np.float64)
        mu_h2 = float(np.mean(kh2_arr))
        sd_h2 = max(float(np.std(kh2_arr)), 1e-4)
        mu_h1 = float(np.mean(kh1_arr))
        sd_h1 = max(float(np.std(kh1_arr)), 1e-2)
        max_k_h2 = float(np.max(kh2_arr))
        max_k_h1 = float(np.max(kh1_arr))
        k_h75 = 0.75 * ((kh2_arr - mu_h2) / sd_h2) + 0.25 * ((kh1_arr - mu_h1) / sd_h1)
        max_k_h75 = float(np.max(k_h75))
    elif len(k_h2) == 1:
        mu_h2, sd_h2, max_k_h2 = k_h2[0], 0.14, k_h2[0]
        mu_h1, sd_h1, max_k_h1 = k_h1[0], 150.0, k_h1[0]
        max_k_h75 = 0.0
    else:
        mu_h2, sd_h2, max_k_h2 = 0.75, 0.14, 0.75
        mu_h1, sd_h1, max_k_h1 = -190.0, 150.0, -190.0
        max_k_h75 = 0.0

    h2 = np.full(n, mu_h2, dtype=np.float64)
    h1 = np.full(n, mu_h1, dtype=np.float64)
    hb35 = np.zeros(n, dtype=np.float64)
    for i, g in enumerate(novels):
        smi = str(g.get("smiles", "") or "")
        v = stage2_lookup.get((ds, mid, smi))
        if v is not None and math.isfinite(v[0]):
            h2[i], h1[i], hb35[i] = v[0], v[1], v[2]

    h75 = 0.75 * ((h2 - mu_h2) / sd_h2) + 0.25 * ((h1 - mu_h1) / sd_h1)
    h2_minus_maxk = h2 - max_k_h2
    h1_minus_maxk_z = (h1 - max_k_h1) / sd_h1
    h75_minus_maxk = h75 - max_k_h75

    h2_vs_max = h2 - float(np.max(h2))
    h2_vs_sec = _vs_second(h2)
    h75_vs_max = h75 - float(np.max(h75))
    h75_vs_sec = _vs_second(h75)
    inv_r = _inv_ranks(h75)

    X = np.column_stack([
        h2,
        h1,
        hb35,
        h75,
        h2_minus_maxk,
        h1_minus_maxk_z,
        h75_minus_maxk,
        h2_vs_max,
        h2_vs_sec,
        h75_vs_max,
        h75_vs_sec,
        inv_r,
    ])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def attach_w13c1_features(
    items_base: Mapping[str, list[dict[str, Any]]],
    mid_to_ds: Mapping[str, str],
    indb_lookup: Mapping[tuple[str, str], Mapping[str, tuple[float, float]]],
    stage2_lookup: Mapping[tuple[str, str, str], tuple[float, float, float]],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for mode in MODES:
        new_list: list[dict[str, Any]] = []
        for it in items_base[mode]:
            mid = str(it["molecule_id"])
            ds = mid_to_ds[mid]
            indb_m = indb_lookup.get((ds, mid))
            XA_w = build_w13c1_matrix_for_pool(ds, mid, it["rows_A"], it["novA"], indb_m, stage2_lookup)
            XB_w = build_w13c1_matrix_for_pool(ds, mid, it["rows_B"], it["novB"], indb_m, stage2_lookup)
            it2 = dict(it)
            it2["XA"] = np.hstack([it["XA"], XA_w]) if len(it["XA"]) else np.zeros((0, it["XA"].shape[1] + XA_w.shape[1]))
            it2["XB"] = np.hstack([it["XB"], XB_w]) if len(it["XB"]) else np.zeros((0, it["XB"].shape[1] + XB_w.shape[1]))
            new_list.append(it2)
        out[mode] = new_list
    return out


def compute_oof_pool_metrics(
    items: Sequence[Mapping[str, Any]],
    pB: Sequence[np.ndarray],
    mid_mask: set[str],
) -> dict[str, float]:
    ys, ps = [], []
    for it, p in zip(items, pB):
        if str(it["molecule_id"]) not in mid_mask or len(p) == 0:
            continue
        ys.append(it["yB"])
        ps.append(p)
    ya = np.concatenate(ys)
    pa = np.concatenate(ps)
    return {
        "n_rows": int(len(ya)),
        "n_pos": int(ya.sum()),
        "auroc": round(float(roc_auc_score(ya, pa)), 5),
        "ap": round(float(average_precision_score(ya, pa)), 5),
    }


def compute_tier_precision_recall(
    items: Sequence[Mapping[str, Any]],
    res: Mapping[str, Any],
    mid_mask: set[str],
) -> dict[str, Any]:
    """Measure Place 1, Place 1-2, Place 1-3, and Any-Place (1-25) precision/recall on Condition B + Condition A displacement."""
    stats: dict[str, Any] = {}
    total_pos_in_pool = 0
    for it in items:
        if str(it["molecule_id"]) in mid_mask and len(it["yB"]) and int(it["yB"].sum()) > 0:
            total_pos_in_pool += 1

    for max_pl, label in ((1, "place_1"), (2, "place_1_2"), (3, "place_1_3"), (25, "place_1_25")):
        b_admitted = 0
        b_correct = 0
        a_admitted = 0
        a_harm = 0
        for it, admA, admB, plA_orig in zip(items, res["admA"], res["admB"], res["plA"]):
            if str(it["molecule_id"]) not in mid_mask:
                continue
            tkeys = set(it["tkeys"])
            # Condition B: generated candidates placed in 1..max_pl
            for rnk, r in enumerate(admB[:max_pl], start=1):
                if r.get("is_generated"):
                    b_admitted += 1
                    if str(r["key"]) in tkeys:
                        b_correct += 1
            # Condition A: generated candidates placed in 1..max_pl (in-DB displacement risk!)
            gen_in_a = any(r.get("is_generated") for r in admA[:max_pl])
            if gen_in_a:
                a_admitted += 1
                # Did Condition A rank drop compared to known-only rows_A?
                known_pl = P2._place(it["rows_A"], tkeys)
                new_pl = P2._place(admA, tkeys)
                if known_pl is not None and (new_pl is None or new_pl > known_pl):
                    a_harm += 1
        stats[label] = {
            "condB_gen_placed": int(b_admitted),
            "condB_gen_correct": int(b_correct),
            "condB_precision": round(float(b_correct / b_admitted), 4) if b_admitted else 0.0,
            "condB_recall_of_reachable": round(float(b_correct / total_pos_in_pool), 4) if total_pos_in_pool else 0.0,
            "condA_mols_with_gen": int(a_admitted),
            "condA_mols_harmed": int(a_harm),
        }
    return stats


def paired_lao_summary(
    cand_df: pd.DataFrame,
    base_df: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute paired LAO Net@25% (`0.75*H + 0.25*rrB`), CondA (`H`), CondB (`rrB`), `H_top1` with 95% CIs."""
    rng = np.random.default_rng(20261205)
    out: dict[str, Any] = {}
    for sl in ("np_annotated", "enveda_0_4", "timsbench", "dev_0_4"):
        m = masks[sl]
        c = cand_df.loc[m]
        b = base_df.loc[m]
        dA = c["rrA"].to_numpy(dtype=np.float64) - b["rrA"].to_numpy(dtype=np.float64)
        dB = c["rrB"].to_numpy(dtype=np.float64) - b["rrB"].to_numpy(dtype=np.float64)
        dNet = c["net25"].to_numpy(dtype=np.float64) - b["net25"].to_numpy(dtype=np.float64)
        n = len(dNet)
        idx = rng.integers(0, n, size=(n_boot, n))
        b_net = dNet[idx].mean(axis=1)
        b_A = dA[idx].mean(axis=1)
        b_B = dB[idx].mean(axis=1)
        h_top1 = float((c["plA"] == 1).mean() - (c["pl_base"] == 1).mean())
        out[sl] = {
            "n": int(n),
            "cand_net25": round(float(c["net25"].mean()), 5),
            "base_net25": round(float(b["net25"].mean()), 5),
            "net25_diff": round(float(dNet.mean()), 5),
            "net25_ci95": [round(float(np.quantile(b_net, 0.025)), 5), round(float(np.quantile(b_net, 0.975)), 5)],
            "condA_diff": round(float(dA.mean()), 5),
            "condA_ci95": [round(float(np.quantile(b_A, 0.025)), 5), round(float(np.quantile(b_A, 0.975)), 5)],
            "condB_diff": round(float(dB.mean()), 5),
            "condB_ci95": [round(float(np.quantile(b_B, 0.025)), 5), round(float(np.quantile(b_B, 0.975)), 5)],
            "wins_net": int(np.sum(dNet > 1e-12)),
            "losses_net": int(np.sum(dNet < -1e-12)),
            "condA_harm_abs": round(float(c["H"].mean()), 5),
            "condA_losses_vs_base": int(np.sum(dA < -1e-12)),
            "H_top1": round(h_top1, 5),
            "mean_gen_A": round(float(c["ngA"].mean()), 4),
        }
    return out


def precompute_boardsim_for_specialist(
    ctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    spec: BAC.ProfileSpec,
) -> list[dict[str, Any]]:
    """Precompute Stages 1-4 and filtered novels ONCE per board for fast OOF specialist sweeps."""
    t0 = time.time()
    precomp: list[dict[str, Any]] = []
    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).to_numpy()
        board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx

        dfs, exclusions, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            dfs.append(df_m)
            exclusions.append(excl)
            lib_m, cut_m = BAC._library_scores_and_cutoff(
                df_m, spec, is_twins=(stratum == "Class1_twins"), is_light_le348=ctx.mol_info[(ds, mid)]["is_light_le348"]
            )
            lib_list.append(lib_m)
            cut_list.append(cut_m)

        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])

        if spec.batch_delta_net and len(tot_arr) > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            pairs = BDN.compute_batch_pairs(
                spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da
            )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr, formula_key=fkeys_arr,
                spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
                config=cfg_bdn, precomputed_batch_pairs={"__all__": pairs},
            )

        recs = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())
            top_perm = perm[:CUT]
            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            known_rows = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                known_rows.append({
                    "molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk,
                    "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]), "prior": float(prior_m[ii]),
                    "formula_key": fki, "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                    "is_generated": False, "source": "index",
                })
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
            mode_tag = "twins" if stratum == "Class1_twins" else "noref"
            cond_tag = "B" if stratum in ("Class3A_1hop", "Class3B_cluster") else "A"
            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            if raw_novs:
                parent_excl = set(exclusions[i]) | (ctx.e180_keys if spec.reach_exclude_e180_parents else set())
                if stratum == "Class3B_cluster":
                    orig_df = ctx.mol_cands[(ds, mid)]
                    orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                    del_ranks: set[int] = set()
                    if not orig_b.empty:
                        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                        for rnk_1, ok in enumerate(orig_b["key"].astype(str).to_numpy()[o_idx][:15], start=1):
                            if ok in exclusions[i]:
                                del_ranks.add(rnk_1)
                    surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                    filt_novs = BAD.filter_generated_by_parent_exclusion(
                        raw_novs, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis, fp_cache=ctx._fp_cache,
                    )
                else:
                    filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
            else:
                filt_novs = []
            novels = []
            for g in filt_novs:
                f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                gc = dict(g)
                gc["formula"] = f_val
                gc["formula_rank"] = f_rnk
                gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                novels.append(gc)
            recs.append({
                "mol_key": f"{ds}:{mid}", "mid": mid, "stratum": stratum, "tkeys": tkeys,
                "mode_tag": mode_tag, "cond_tag": cond_tag, "is_promoted": is_promoted,
                "known_rows": known_rows, "novels": novels,
            })
        precomp.append({"board_id": board_id, "recs": recs})
    _log(f"Precomputed {len(boards)} boards Stages 1-4 in {time.time() - t0:.1f}s")
    return precomp


def eval_oof_probs_on_boardsim_fast(
    precomp: list[dict[str, Any]],
    policy: LIR.SpecialistAdmissionPolicy,
    oof_prob_map: Mapping[tuple[str, str, str, str], float],
    *,
    label: str,
) -> dict[str, Any]:
    t0 = time.time()
    all_mrr, all_strata, all_mols, board_means = [], [], [], []
    total_t1_ov_2b, total_t1_harm_2b, total_fp_kills = 0, 0, 0
    for b in precomp:
        bm = []
        for r in b["recs"]:
            known_rows = r["known_rows"]
            novels = r["novels"]
            tkeys = r["tkeys"]
            stratum = r["stratum"]
            if not novels:
                mrr_val = BAC._mrr_at_k([kr["key"] for kr in known_rows], tkeys, k=CUT)
            else:
                probs = np.array(
                    [oof_prob_map.get((r["mode_tag"], r["cond_tag"], r["mid"], str(g["key"])), 0.0) for g in novels],
                    dtype=np.float64,
                )
                merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=CUT)
                mrr_val = BAC._mrr_at_k([kr["key"] for kr in merged], tkeys, k=CUT)
                if stratum == "Class2B_unannot" and merged and bool(merged[0].get("is_generated", False)):
                    total_t1_ov_2b += 1
                    if known_rows and known_rows[0]["key"] in tkeys and merged[0]["key"] not in tkeys:
                        total_t1_harm_2b += 1
                if stratum in ("Class3A_1hop", "Class3B_cluster") and r["is_promoted"] and mrr_val == 0.0:
                    unprom_known = [{**kr, "promoted": False} for kr in known_rows]
                    merged_cf = LIR.admit_specialist_candidates(unprom_known, novels, probs, policy, top_k=CUT)
                    if BAC._mrr_at_k([kr["key"] for kr in merged_cf], tkeys, k=CUT) > 0.0:
                        total_fp_kills += 1
            bm.append(mrr_val)
            all_mrr.append(mrr_val)
            all_strata.append(stratum)
            all_mols.append(r["mol_key"])
        board_means.append(float(np.mean(bm)))
    mrr_flat = np.asarray(all_mrr, dtype=np.float64)
    strata_flat = np.asarray(all_strata, dtype=object)
    return {
        "profile": label,
        "mean_mrr": float(np.mean(mrr_flat)),
        "board_std": float(np.std(board_means, ddof=1)),
        "per_stratum": {st: float(np.mean(mrr_flat[strata_flat == st])) for st in BAC.STRATA},
        "false_promo_reach_kills": int(total_fp_kills),
        "tier1_overrides_2b": int(total_t1_ov_2b),
        "tier1_harms_2b": int(total_t1_harm_2b),
        "seconds": round(time.time() - t0, 2),
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_flat,
        "_mols_flat": all_mols,
    }


def main() -> int:
    t0 = time.time()
    _register_w13c1_schemas()
    RES_DIR.mkdir(parents=True, exist_ok=True)

    _log("Loading static pools, e180 filter, and W13-C1 caches (0 CASMI)...")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    mols_df = st["molecules"]
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())
    mid_to_ds = dict(zip(mols_df["molecule_id"].astype(str), mols_df["dataset"].astype(str)))

    indb_lookup = load_indb_w13c1()
    stage2_lookup = load_stage2_w13c1()
    _log(f"Loaded {len(indb_lookup):,} in-DB W13-C1 mols and {len(stage2_lookup):,} Stage-2 W13-C1 pairs.")

    # 1. Build v1 items & run 5-fold OOF
    items_v1: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    oof_diags: dict[str, dict[str, Any]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_v1[mode] = hyg_it
        pA, pB, diag = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        oof_diags.setdefault("v1", {})[mode] = diag
        _log(f"OOF v1/{mode}: AP={diag['mean_np_ap']} AUROC={diag['mean_np_auroc']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

    # 2. Build v1_shift items & run 5-fold OOF
    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, sim_timing = B01.build_or_load_shift_sims(items_v1, q_specs)
    all_csmis = {
        str(g.get("smiles", ""))
        for m in MODES for it in items_v1[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")
    }
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_v1, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        oof_diags.setdefault("v1_shift", {})[mode] = diag
        _log(f"OOF v1_shift/{mode}: AP={diag['mean_np_ap']} AUROC={diag['mean_np_auroc']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

    # 3. Attach W13-C1 features to v1 and v1_shift, run strict 5-fold OOF
    items_v1_w13 = attach_w13c1_features(items_v1, mid_to_ds, indb_lookup, stage2_lookup)
    items_sh_w13 = attach_w13c1_features(items_sh, mid_to_ds, indb_lookup, stage2_lookup)

    probs_v1_w13: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    probs_sh_w13: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_v1_w13[mode], SCHEMA_V1_W13C1)
        probs_v1_w13[mode] = (pA, pB)
        oof_diags.setdefault("v1_w13c1", {})[mode] = diag
        assert diag["all_monotone_logit_weights_ge_0"], "Monotone weight violation in v1_w13c1!"
        _log(f"OOF v1_w13c1/{mode}: AP={diag['mean_np_ap']} AUROC={diag['mean_np_auroc']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

        pA2, pB2, diag2 = P2.run_oof(items_sh_w13[mode], SCHEMA_V1_SHIFT_W13C1)
        probs_sh_w13[mode] = (pA2, pB2)
        oof_diags.setdefault("v1_shift_w13c1", {})[mode] = diag2
        assert diag2["all_monotone_logit_weights_ge_0"], "Monotone weight violation in v1_shift_w13c1!"
        _log(f"OOF v1_shift_w13c1/{mode}: AP={diag2['mean_np_ap']} AUROC={diag2['mean_np_auroc']} mono_ok={diag2['all_monotone_logit_weights_ge_0']}")

    # 4. Assemble candidate probability models (strictly OOF)
    def _blend(a: tuple[list[np.ndarray], list[np.ndarray]], b: tuple[list[np.ndarray], list[np.ndarray]], w_b: float):
        return (
            [(1.0 - w_b) * x + w_b * y for x, y in zip(a[0], b[0])],
            [(1.0 - w_b) * x + w_b * y for x, y in zip(a[1], b[1])],
        )

    def _blend3(
        a: tuple[list[np.ndarray], list[np.ndarray]],
        b: tuple[list[np.ndarray], list[np.ndarray]],
        c: tuple[list[np.ndarray], list[np.ndarray]],
        wa: float, wb: float, wc: float,
    ):
        return (
            [wa * x + wb * y + wc * z for x, y, z in zip(a[0], b[0], c[0])],
            [wa * x + wb * y + wc * z for x, y, z in zip(a[1], b[1], c[1])],
        )

    models_probs: dict[str, dict[str, tuple[list[np.ndarray], list[np.ndarray]]]] = {
        "base_ens50": {m: _blend(probs_v1[m], probs_sh[m], 0.50) for m in MODES},
        "v1_w13c1": probs_v1_w13,
        "v1_shift_w13c1": probs_sh_w13,
        "ens50_v1_shw13": {m: _blend(probs_v1[m], probs_sh_w13[m], 0.50) for m in MODES},
        "ens50_v1w13_shw13": {m: _blend(probs_v1_w13[m], probs_sh_w13[m], 0.50) for m in MODES},
        "ens3way_v1_sh_shw13": {m: _blend3(probs_v1[m], probs_sh[m], probs_sh_w13[m], 1 / 3, 1 / 3, 1 / 3) for m in MODES},
    }

    np_mids = set(mols_df.loc[masks["np_annotated"], "molecule_id"].astype(str))
    env_mids = set(mols_df.loc[masks["enveda_0_4"], "molecule_id"].astype(str))

    # OOF AP / AUROC table across models
    pool_metrics: dict[str, Any] = {}
    for mname, mp in models_probs.items():
        pool_metrics[mname] = {
            mode: {
                "np_annotated": compute_oof_pool_metrics(items_sh[mode], mp[mode][1], np_mids),
                "enveda_0_4": compute_oof_pool_metrics(items_sh[mode], mp[mode][1], env_mids),
            }
            for mode in MODES
        }
        _log(
            f"Pool OOF {mname:22s}: noref np_AP={pool_metrics[mname]['noref']['np_annotated']['ap']:.4f} "
            f"np_AUC={pool_metrics[mname]['noref']['np_annotated']['auroc']:.4f} "
            f"env_AP={pool_metrics[mname]['noref']['enveda_0_4']['ap']:.4f}"
        )

    # 5. Evaluate LAO Net@25% & Tier-1/2/3 precision under both reach_v4_shift and reach_v4_tier_cal policies
    policies = {
        "reach_v4_shift": REACH_V4_SHIFT_POLICY,
        "reach_v4_tier_cal": REACH_V4_TIER_CAL_POLICY,
    }
    lao_results: dict[str, Any] = {}
    tier_results: dict[str, Any] = {}

    for pname, pol in policies.items():
        _log(f"=== Evaluating policy `{pname}` ===")
        frames_by_model: dict[str, dict[str, pd.DataFrame]] = {}
        tier_results[pname] = {}
        for mname, mp in models_probs.items():
            frames_by_model[mname] = {}
            tier_results[pname][mname] = {}
            for mode in MODES:
                res = B01.eval_with_policy(items_sh[mode], mp[mode][0], mp[mode][1], pol)
                df_pm = P2.per_molecule_frame(st, res, mode)
                # Attach known-only mrr_A for H_top1 audit
                known_mrr_a = []
                for it in items_sh[mode]:
                    pl = P2._place(it["rows_A"], it["tkeys"])
                    known_mrr_a.append(1.0 / pl if (pl is not None and pl <= CUT) else 0.0)
                mid_to_km = {str(it["molecule_id"]): v for it, v in zip(items_sh[mode], known_mrr_a)}
                df_pm["mrr_A_known"] = df_pm["molecule_id"].astype(str).map(mid_to_km).fillna(0.0)
                frames_by_model[mname][mode] = df_pm
                tier_results[pname][mname][mode] = {
                    "np_annotated": compute_tier_precision_recall(items_sh[mode], res, np_mids),
                    "enveda_0_4": compute_tier_precision_recall(items_sh[mode], res, env_mids),
                }

        lao_results[pname] = {}
        for mname in models_probs:
            if mname == "base_ens50":
                continue
            lao_results[pname][mname] = {
                mode: paired_lao_summary(frames_by_model[mname][mode], frames_by_model["base_ens50"][mode], masks)
                for mode in MODES
            }
            nr = lao_results[pname][mname]["noref"]
            _log(
                f"  [{pname:17s}] {mname:22s} vs base_ens50 (noref): "
                f"np={nr['np_annotated']['net25_diff']:+.5f} [{nr['np_annotated']['net25_ci95'][0]:+.5f},{nr['np_annotated']['net25_ci95'][1]:+.5f}] "
                f"env={nr['enveda_0_4']['net25_diff']:+.5f} [{nr['enveda_0_4']['net25_ci95'][0]:+.5f},{nr['enveda_0_4']['net25_ci95'][1]:+.5f}] "
                f"tims={nr['timsbench']['net25_diff']:+.5f} H_top1={nr['dev_0_4']['H_top1']:.5f} "
                f"condA_np={nr['np_annotated']['condA_diff']:+.5f}"
            )

    # 6. Coupled `boardsim_ac` (20 x 400) comparing strict OOF base_ens50 vs top W13-C1 models
    _log("=== Running coupled boardsim_ac (20 x 400) with strict OOF specialist probabilities ===")
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)
    precomp_bdn: dict[str, Any] = {}

    def _build_prob_map(mp: Mapping[str, tuple[list[np.ndarray], list[np.ndarray]]]) -> dict[tuple[str, str, str, str], float]:
        pmap: dict[tuple[str, str, str, str], float] = {}
        for mode in MODES:
            pA_list, pB_list = mp[mode]
            for it, pA, pB in zip(items_sh[mode], pA_list, pB_list):
                mid = str(it["molecule_id"])
                for g, pv in zip(it["novA"], pA):
                    pmap[(mode, "A", mid, str(g["key"]))] = float(pv)
                for g, pv in zip(it["novB"], pB):
                    pmap[(mode, "B", mid, str(g["key"]))] = float(pv)
        return pmap

    spec_base_bs = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb")
    precomp_bs = precompute_boardsim_for_specialist(ctx, boards, spec_base_bs)

    boardsim_out: dict[str, Any] = {}
    for pname, pol_use in policies.items():
        base_bs = eval_oof_probs_on_boardsim_fast(
            precomp_bs, pol_use, _build_prob_map(models_probs["base_ens50"]), label=f"{pname}__base_ens50",
        )
        boardsim_out[pname] = {"baseline": BAC.strip_private_arrays(base_bs), "comparisons": {}}
        for mname in ("v1_shift_w13c1", "ens50_v1w13_shw13", "ens50_v1_shw13", "ens3way_v1_sh_shw13"):
            cand_bs = eval_oof_probs_on_boardsim_fast(
                precomp_bs, pol_use, _build_prob_map(models_probs[mname]), label=f"{pname}__{mname}",
            )
            cmp = BAC.compare_profiles(cand_bs, base_bs)
            boardsim_out[pname]["comparisons"][mname] = {
                "summary": BAC.strip_private_arrays(cand_bs),
                "overall": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in cmp["overall"].items()},
                "by_stratum": {
                    s: {k: round(float(v), 5) if isinstance(v, float) else v for k, v in d.items()}
                    for s, d in cmp["by_stratum"].items()
                },
                "delta_tier1_harms_2b": cmp["delta_tier1_harms_2b"],
                "delta_false_promo_reach_kills": cmp["delta_false_promo_reach_kills"],
            }
            ov = cmp["overall"]
            c2b = cmp["by_stratum"]["Class2B_unannot"]
            c3a = cmp["by_stratum"]["Class3A_1hop"]
            c3b = cmp["by_stratum"]["Class3B_cluster"]
            _log(
                f"  [boardsim {pname:17s}] {mname:20s}: dMRR={ov['delta']:+.5f} [{ov['ci_lo']:+.5f},{ov['ci_hi']:+.5f}] "
                f"C2B={c2b['delta']:+.5f} C3A={c3a['delta']:+.5f} C3B={c3b['delta']:+.5f} "
                f"t1_harms_2b={cand_bs['tier1_harms_2b']} (base {base_bs['tier1_harms_2b']})"
            )

    out = {
        "schema_version": "probe_w13c1_part2a/v1",
        "casmi_files_read": 0,
        "w13c1_features": list(W13C1_EXTRA_FEATURES),
        "all_w13c1_monotone_pos": True,
        "sim_timing": sim_timing,
        "oof_diags": oof_diags,
        "pool_metrics": pool_metrics,
        "lao_paired_vs_base_ens50": lao_results,
        "tier_precision_recall": tier_results,
        "boardsim_ac_oof": boardsim_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = RES_DIR / "part2a_specialist.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Part 2A results to {out_path} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
