"""Part 3C — Complete Stage-2 Live Evaluation: Known-Anchored `combiner_v2`, Recovered-vs-Seed Diagnostics,
Integration Policies (Protected Top-M vs Unprotected Full Competition), Paired 95% Bootstrap CIs,
Net Expected Board Gain, and Projected Kaggle 2x T4 Runtime.

STRICT CASMI LOCK: Dev folds 0-4 (`Enveda 166` + stratified `Public NP 200`, `N = 366`) ONLY.
Writes ONLY to `/home/dean/mass-spec-exp-regio-gen/build/regio_gen/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-regio-gen")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd

from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from build.regio_gen.bench_stage1_reach import (
    CUT,
    OUT_DIR,
    assert_no_casmi,
    load_np_packs,
    rank_subset,
    score_s4_subset,
)

BOOT_N = 2000
BOOT_SEED = 20261130


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------- Anchored combiner_v2


def build_combiner_anchors(
    pk: dict[str, Any],
    sc: dict[str, Any],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact per-molecule anchored `combiner_v2` linear parameters STRICTLY from known shortlist rows.

    Guarantees 0.0 drift on known candidates while scoring novel regioisomers on the exact same
    variance-locked `combiner_v2` scale + shortlist-mean shift.
    """
    clean = scv2.validate_config(cv2_cfg)
    channels = clean["channels"]
    scales = clean["channel_scales"]
    corr = np.asarray(clean["channel_corr"], dtype=np.float64)
    k = len(channels)
    n_mol = pk["n_mol"]

    idx_keep = sc["idx_keep"]
    mol_k = sc["mol_k"]
    short_k = np.flatnonzero(sc["in_sh_k"])
    s_mol = mol_k[short_k]

    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    a_w = float(w_ship["a"])

    rk_sl = sc["rk_z"][short_k]
    gl_raw_sl = pk["g2_hyb"][idx_keep[short_k]]
    f1_sl = pk["f1"][idx_keep[short_k]]
    f2_sl = pk["f2"][idx_keep[short_k]]
    ic_sl = pk["ic"][idx_keep[short_k]]
    frag_sl = pk["frag_v2"][idx_keep[short_k]]
    loss_sl = pk["loss_v2"][idx_keep[short_k]]
    ana_sl = pk["ana"][idx_keep[short_k]]

    base_anchor = b_w * np.nan_to_num(rk_sl, nan=0.0) + np.where(np.isfinite(gl_raw_sl), c_w * gl_raw_sl, 0.0)
    gl_bf_sl = scv2.prepare_glacier_with_backfill(
        gl_raw_sl, ic_sl, backfill=clean["iceberg_backfill_into_glacier"], backfill_scale=clean["iceberg_backfill_scale"]
    )

    ch_raw = {"ranker": rk_sl, "glacier": gl_bf_sl, "flare_v1": f1_sl, "flare_v2": f2_sl}
    z_mat = np.zeros((len(short_k), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_mol, k), dtype=bool)
    min_by_mol = np.zeros((n_mol, k), dtype=np.float64)

    for ci, ch in enumerate(channels):
        arr = ch_raw[ch]
        filled, mol_has = scv2.fill_channel_within_mol_min(arr, s_mol, n_mol)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has
        fin = np.isfinite(arr)
        min_v = np.full(n_mol, np.inf, dtype=np.float64)
        if fin.any():
            np.minimum.at(min_v, s_mol[fin], arr[fin])
        min_by_mol[:, ci] = np.where(mol_has, min_v, 0.0)

    # Effective per-molecule channel weights (including correlation-aware missing-channel variance factor)
    regimes = pk["regimes"]
    w_by_mol = np.zeros((n_mol, k), dtype=np.float64)
    renorm_by_mol = np.ones(n_mol, dtype=np.float64)
    for mi, r in enumerate(regimes):
        rw = clean["regime_weights"][r]
        for ci, ch in enumerate(channels):
            w_by_mol[mi, ci] = float(rw[ch])
        renorm_by_mol[mi] = float(clean["regime_renorm"][r])

    active = mol_has_mat & (w_by_mol > 0.0)
    w_act = np.where(active, w_by_mol, 0.0)
    mol_scored = w_act.sum(axis=1) > 0.0
    missing_any = (w_by_mol > 0.0) & (~mol_has_mat)
    mol_missing_ch = mol_scored & missing_any.any(axis=1)
    eff_renorm = renorm_by_mol.copy()
    for mi in np.flatnonzero(mol_missing_ch):
        wf, wa = w_by_mol[mi], w_act[mi]
        v_full = float(wf @ corr @ wf)
        v_act = float(wa @ corr @ wa)
        if v_full > 1e-12 and v_act > 1e-12:
            eff_renorm[mi] = renorm_by_mol[mi] * min(max(math.sqrt(v_full / v_act), 0.5), 3.0)
    eff_w = w_act * eff_renorm[:, None]  # (n_mol, k)

    raw_new = np.einsum("ij,ij->i", z_mat, eff_w[s_mol], optimize=True)
    cnt = np.bincount(s_mol, minlength=n_mol)
    denom = np.maximum(cnt, 1).astype(np.float64)
    mean_base = np.bincount(s_mol, weights=np.nan_to_num(base_anchor, nan=0.0), minlength=n_mol) / denom
    mean_raw = np.bincount(s_mol, weights=raw_new, minlength=n_mol) / denom
    shift = mean_base - mean_raw if clean["preserve_shortlist_mean"] else np.zeros(n_mol, dtype=np.float64)

    # Exact bit-level parity check against sc["tot_k"] on ALL known shortlist rows!
    sp_comb_chk = raw_new + shift[s_mol]
    sp_full_chk = sp_comb_chk + f_w * frag_sl + l_w * loss_sl + an_w * ana_sl
    tot_chk = pk["prior"][idx_keep[short_k]] + a_w * pk["fllr_f3"][idx_keep[short_k]] + sp_full_chk
    max_err = float(np.max(np.abs(tot_chk - sc["tot_k"][short_k])))
    assert max_err < 1e-11, f"combiner_v2 anchor parity failed: {max_err}"

    return {
        "channels": channels,
        "scales": np.array([float(scales[ch]) for ch in channels], dtype=np.float64),
        "eff_w": eff_w,
        "mol_has": mol_has_mat,
        "min_by_mol": min_by_mol,
        "shift": shift,
        "ice_bf": clean["iceberg_backfill_into_glacier"],
        "ice_scale": float(clean["iceberg_backfill_scale"]),
        "a_w": a_w,
        "f_w": f_w,
        "l_w": l_w,
        "an_w": an_w,
        "sp_full_known_short": sp_full_chk,
        "short_k": short_k,
        "gl_bf_known_short": gl_bf_sl,
    }


def score_novel_with_anchors(
    mi: int,
    rk_z: np.ndarray,
    g2: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ic: np.ndarray,
    frag_v2: np.ndarray,
    ana: np.ndarray,
    fllr: np.ndarray,
    anc: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(sp_comb, sp_full, sp_plus_f)` for one molecule's novel candidates using frozen known anchors."""
    n = len(rk_z)
    gl_bf = scv2.prepare_glacier_with_backfill(g2, ic, backfill=anc["ice_bf"], backfill_scale=anc["ice_scale"])
    vals = [rk_z, gl_bf, f1, f2]
    z_mat = np.zeros((n, 4), dtype=np.float64)
    for ci in range(4):
        v = np.asarray(vals[ci], dtype=np.float64)
        if anc["mol_has"][mi, ci]:
            v_fill = np.where(np.isfinite(v), v, anc["min_by_mol"][mi, ci])
            z_mat[:, ci] = v_fill / anc["scales"][ci]
        else:
            z_mat[:, ci] = 0.0
    sp_comb = z_mat @ anc["eff_w"][mi] + anc["shift"][mi]
    sp_full = sp_comb + anc["f_w"] * np.nan_to_num(frag_v2, nan=0.0) + anc["an_w"] * np.nan_to_num(ana, nan=0.0)
    sp_plus_f = anc["a_w"] * np.nan_to_num(fllr, nan=0.0) + sp_full
    return sp_comb, sp_full, sp_plus_f


# ----------------------------------------------------------------------------------- Bootstrap helpers


def paired_bootstrap_ci(vals: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_policy_slice(
    rr_A_base: np.ndarray,
    pl_A_base: np.ndarray,
    rr_A_pol: np.ndarray,
    pl_A_pol: np.ndarray,
    rr_B_pol: np.ndarray,
    pl_B_pol: np.ndarray,
) -> dict[str, Any]:
    n = len(rr_A_base)
    if n == 0:
        return {"n": 0}
    harm_vec = rr_A_base - rr_A_pol  # positive = harm!
    gain_vec = rr_B_pol  # Cond B baseline = 0.0
    G = float(gain_vec.mean())
    H = float(harm_vec.mean())
    base_A = float(rr_A_base.mean())
    pol_A = float(rr_A_pol.mean())
    top1_A_base = float((pl_A_base == 1).mean())
    top1_A_pol = float((pl_A_pol == 1).mean())

    out: dict[str, Any] = {
        "n": int(n),
        "base_A_mrr25": round(base_A, 4),
        "base_A_top1": round(top1_A_base, 4),
        "pol_A_mrr25": round(pol_A, 4),
        "pol_A_top1": round(top1_A_pol, 4),
        "H_mrr25": round(H, 4),
        "H_mrr25_ci": paired_bootstrap_ci(harm_vec),
        "H_top1": round(top1_A_base - top1_A_pol, 4),
        "n_harmed_A": int((harm_vec > 1e-12).sum()),
        "G_mrr25": round(G, 4),
        "G_mrr25_ci": paired_bootstrap_ci(gain_vec),
        "G_top1": round(float((pl_B_pol == 1).mean()), 4),
        "G_top5": round(float((pl_B_pol <= 5).mean()), 4),
        "G_top25": round(float((pl_B_pol <= 25).mean()), 4),
    }
    for p_c3 in (0.15, 0.25, 0.35):
        net_vec = p_c3 * gain_vec - (1.0 - p_c3) * harm_vec
        lbl = f"net_p{int(round(p_c3 * 100))}"
        out[lbl] = round(float(net_vec.mean()), 4)
        out[f"{lbl}_ci"] = paired_bootstrap_ci(net_vec)
    return out


# ----------------------------------------------------------------------------------- Policy execution


def eval_rank_from_items(items: list[tuple[bool, float, bool]], cut: int = CUT) -> tuple[float, float]:
    """Given ordered candidate tuples `(is_answer, ...)`, return `(rr25, place)` (`place=999` if not in top 25)."""
    for rk, it in enumerate(items[:cut], start=1):
        if it[0]:
            return 1.0 / rk, float(rk)
    return 0.0, 999.0


def merge_policy_order(
    known: list[dict[str, Any]],
    gen: list[dict[str, Any]],
    policy: dict[str, Any],
) -> tuple[float, float]:
    """Merge known candidates (already in exact Wave D + S4 rank order!) and novel generated candidates.

    Each known dict has: `is_ans`, `tot`, `sp_plus_f`, `prior`, `lib_promoted`, `dense_frank`.
    Each gen dict has: `is_ans`, `sp_plus_f`, `n_routes`, `np_score`, `s1_rank`, `min_seed_rank`.
    """
    m_gen_cap = int(policy.get("m_gen", 40))
    gen_sub = [g for g in gen if g["s1_rank"] <= m_gen_cap]
    w_rt = float(policy.get("w_route", 0.0))
    w_np = float(policy.get("w_np", 0.0))

    # Compute gen score bonus (optional route convergence / NP_Score)
    def _gen_sp(g: dict[str, Any]) -> float:
        return g["sp_plus_f"] + w_rt * math.log1p(g["n_routes"]) + w_np * g["np_score"]

    # Optional spectral plausibility gate vs known top1
    sp_gate = policy.get("sp_gate")
    if sp_gate is not None and known:
        k1_sp = known[0]["sp_plus_f"]
        gen_sub = [g for g in gen_sub if _gen_sp(g) >= k1_sp - float(sp_gate)]

    gen_sorted = sorted(gen_sub, key=lambda g: (-_gen_sp(g), g["s1_rank"]))
    kind = policy["kind"]
    M = int(policy.get("protect_M", 0))

    if kind == "gen_only":
        seq = [(g["is_ans"],) for g in gen_sorted]
        return eval_rank_from_items(seq)

    if kind == "reserved_block":
        k_blk = int(policy["k_gen"])
        head = [(k["is_ans"],) for k in known[:M]]
        mid = [(g["is_ans"],) for g in gen_sorted[:k_blk]]
        tail = [(k["is_ans"],) for k in known[M:]]
        return eval_rank_from_items(head + mid + tail)

    if kind == "interleaved":
        k_max = int(policy["k_gen"])
        step = int(policy.get("step", 1))  # 1 = alternate 1 gen, 1 known
        seq = [(k["is_ans"],) for k in known[:M]]
        rem_k = known[M:]
        gi, ki = 0, 0
        while len(seq) < CUT and (gi < min(len(gen_sorted), k_max) or ki < len(rem_k)):
            if gi < min(len(gen_sorted), k_max):
                seq.append((gen_sorted[gi]["is_ans"],))
                gi += 1
            for _ in range(step):
                if ki < len(rem_k) and len(seq) < CUT:
                    seq.append((rem_k[ki]["is_ans"],))
                    ki += 1
        return eval_rank_from_items(seq)

    if kind == "compete":
        anchor_mode = policy["prior_anchor"]  # "top1_prior" | "med_prior" | "top5_med_prior" | "pure_spectral"
        delta_prior = float(policy["delta_prior"])
        head = [(k["is_ans"],) for k in known[:M]]
        rem_k = known[M:]

        if not known:
            return eval_rank_from_items([(g["is_ans"],) for g in gen_sorted])

        if anchor_mode == "pure_spectral":
            # Pure spectral+formula competition among unpromoted candidates in slots M+1..25
            k_prom = [(k["is_ans"],) for k in rem_k if k["lib_promoted"]]
            k_unp = [(k["is_ans"], k["sp_plus_f"], 0) for k in rem_k if not k["lib_promoted"]]
            g_unp = [(g["is_ans"], _gen_sp(g) - delta_prior, 1) for g in gen_sorted]
            merged = sorted(k_unp + g_unp, key=lambda x: (-x[1], x[2]))
            return eval_rank_from_items(head + k_prom + [(x[0],) for x in merged])

        if anchor_mode == "top1_prior":
            p_anc = known[0]["prior"]
        elif anchor_mode == "med_prior":
            p_anc = float(np.median([k["prior"] for k in known[:100]]))
        elif anchor_mode == "top5_med_prior":
            p_anc = float(np.median([k["prior"] for k in known[:5]]))
        elif anchor_mode == "known_slotM_prior":
            p_anc = known[min(M, len(known) - 1)]["prior"]
        else:
            raise ValueError(f"unknown prior_anchor {anchor_mode!r}")

        k_prom = [(k["is_ans"],) for k in rem_k if k["lib_promoted"]]
        k_unp = [(k["is_ans"], k["tot"], 0) for k in rem_k if not k["lib_promoted"]]
        g_unp = [(g["is_ans"], p_anc - delta_prior + _gen_sp(g), 1) for g in gen_sorted]
        merged = sorted(k_unp + g_unp, key=lambda x: (-x[1], x[2]))
        return eval_rank_from_items(head + k_prom + [(x[0],) for x in merged])

    raise ValueError(f"unknown policy kind {kind!r}")


# ----------------------------------------------------------------------------------- Main


def main() -> None:
    t0 = time.time()
    meta, packs, cv2_cfg, w_ship = load_np_packs()
    assert_no_casmi(list(packs.keys()))

    cohort_df = pd.read_parquet(OUT_DIR / "stage2_cohort_meta.parquet")
    live_df = pd.read_parquet(OUT_DIR / "stage2_live_scores.parquet")
    stage1_sum = json.loads((OUT_DIR / "stage1_summary.json").read_text())
    prefilter_sum = json.loads((OUT_DIR / "stage2_prefilter.json").read_text())
    live_timing = json.loads((OUT_DIR / "stage2_live_timing.json").read_text())

    mids_all = cohort_df["molecule_id"].tolist()
    n_tot = len(mids_all)
    log(f"Evaluating live Stage-2 results on {n_tot} molecules (strict dev 0-4, ZERO CASMI)...")

    # Prebuild per-(cond, mode, mid) known lists & anchored-scored novel lists!
    known_lists: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    gen_lists: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    seed_diag_rows: dict[str, list[dict[str, Any]]] = {"noref": [], "twins": []}

    for ds in ("enveda_natural_products", "public_natural_products"):
        pk = packs[ds]
        sel_mids = sorted(cohort_df.loc[cohort_df["dataset"] == ds, "molecule_id"].tolist())
        mid_to_mi = {m: i for i, m in enumerate(pk["mols"])}
        sel_mis = {mid_to_mi[m] for m in sel_mids}

        for cond, keep_mask in (("A", np.ones(len(pk["mol_arr"]), dtype=bool)), ("B", ~pk["is_ans"])):
            sc = score_s4_subset(pk, cv2_cfg, w_ship, keep_mask)
            anc = build_combiner_anchors(pk, sc, cv2_cfg, w_ship)
            idx_keep = sc["idx_keep"]

            # Map local kept row index -> shortlist index (for exact sp_full and gl_bf lookup!)
            short_pos = np.full(len(idx_keep), -1, dtype=np.int64)
            short_pos[anc["short_k"]] = np.arange(len(anc["short_k"]), dtype=np.int64)

            # Build per-molecule formula_key -> fix3_formula_llr lookup from kept known rows
            fllr_by_mi_fk: dict[tuple[int, int], float] = {}
            for r_k, orow in enumerate(idx_keep.tolist()):
                mi = int(pk["mol_arr"][orow])
                if mi in sel_mis:
                    fk_v = int(pk["fk"][orow])
                    if (mi, fk_v) not in fllr_by_mi_fk:
                        fllr_by_mi_fk[(mi, fk_v)] = float(pk["fllr_f3"][orow])

            for mode in ("noref", "twins"):
                perm, promoted = rank_subset(pk, sc, lib_mode=mode)
                pm = sc["mol_k"][perm]
                starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
                ends = np.r_[starts[1:], len(perm)]

                # Group live novel candidates for (cond, mode, ds)
                sub_live = live_df[(live_df["cond"] == cond) & (live_df["mode"] == mode) & (live_df["dataset"] == ds)]
                live_by_mid = {m: g for m, g in sub_live.groupby("molecule_id")}

                for mid in sel_mids:
                    mi = mid_to_mi[mid]
                    a, b = int(starts[mi]), int(ends[mi])
                    k_list: list[dict[str, Any]] = []
                    for r_k in perm[a : min(b, a + 100)].tolist():
                        orow = int(idx_keep[r_k])
                        sp_i = int(short_pos[r_k])
                        if sp_i >= 0:
                            sp_full_v = float(anc["sp_full_known_short"][sp_i])
                            gl_bf_v = float(anc["gl_bf_known_short"][sp_i])
                        else:
                            sp_full_v = float(w_ship["b"]) * float(np.nan_to_num(sc["rk_z"][r_k], nan=0.0))
                            gl_bf_v = float("nan")
                        fllr_v = float(pk["fllr_f3"][orow])
                        k_list.append({
                            "is_ans": bool(pk["is_ans"][orow]),
                            "key": str(pk["keys"][orow]),
                            "tot": float(sc["tot_k"][r_k]),
                            "prior": float(pk["prior"][orow]),
                            "fllr": fllr_v,
                            "sp_full": sp_full_v,
                            "sp_plus_f": float(w_ship["a"]) * fllr_v + sp_full_v,
                            "rk_z": float(sc["rk_z"][r_k]),
                            "gl_bf": gl_bf_v,
                            "f1": float(pk["f1"][orow]),
                            "f2": float(pk["f2"][orow]),
                            "frag_v2": float(pk["frag_v2"][orow]),
                            "ana": float(pk["ana"][orow]),
                            "lib_promoted": bool(promoted[r_k]),
                        })
                    known_lists[(cond, mode, mid)] = k_list

                    gdf = live_by_mid.get(mid)
                    g_list: list[dict[str, Any]] = []
                    if gdf is not None and len(gdf) > 0:
                        rk_z_g = gdf["cos_ens4_zscore"].to_numpy(np.float64)
                        g2_g = gdf["g2_hybrid"].to_numpy(np.float64)
                        f1_g = gdf["flare_v1"].to_numpy(np.float64)
                        f2_g = gdf["flare_v2"].to_numpy(np.float64)
                        ic_g = gdf["iceberg_hybrid"].to_numpy(np.float64)
                        fr_g = gdf["frag_v2"].to_numpy(np.float64)
                        an_g = gdf["ana"].to_numpy(np.float64)
                        fk_g = gdf["formula_key"].to_numpy(np.uint64)
                        fllr_g = np.array([fllr_by_mi_fk.get((mi, int(fkv)), 0.0) for fkv in fk_g.tolist()], dtype=np.float64)
                        sp_comb_g, sp_full_g, sp_plus_f_g = score_novel_with_anchors(
                            mi, rk_z_g, g2_g, f1_g, f2_g, ic_g, fr_g, an_g, fllr_g, anc
                        )
                        gl_bf_g = scv2.prepare_glacier_with_backfill(g2_g, ic_g, backfill=anc["ice_bf"], backfill_scale=anc["ice_scale"])
                        for i_g in range(len(gdf)):
                            row = gdf.iloc[i_g]
                            g_list.append({
                                "is_ans": bool(row["is_deleted_answer"]),
                                "competition_key": str(row["competition_key"]),
                                "smiles": str(row["smiles"]),
                                "s1_rank": int(row["s1_rank"]),
                                "n_routes": int(row["n_routes"]),
                                "min_seed_rank": int(row["min_seed_rank"]),
                                "families": str(row["families"]),
                                "np_score": float(row["np_score"]),
                                "rk_z": float(rk_z_g[i_g]),
                                "gl_bf": float(gl_bf_g[i_g]),
                                "f1": float(f1_g[i_g]),
                                "f2": float(f2_g[i_g]),
                                "frag_v2": float(fr_g[i_g]),
                                "ana": float(an_g[i_g]),
                                "fllr": float(fllr_g[i_g]),
                                "sp_comb": float(sp_comb_g[i_g]),
                                "sp_full": float(sp_full_g[i_g]),
                                "sp_plus_f": float(sp_plus_f_g[i_g]),
                            })
                    gen_lists[(cond, mode, mid)] = g_list

                    # Diagnostic: recovered true answer vs generating seed & vs known Top-1 (Cond B)
                    if cond == "B":
                        ans_gs = [g for g in g_list if g["is_ans"]]
                        if ans_gs and k_list:
                            ag = ans_gs[0]
                            seed_idx = min(max(ag["min_seed_rank"] - 1, 0), len(k_list) - 1)
                            sd = k_list[seed_idx]
                            k1 = k_list[0]
                            # Rank of true answer among M_gen generated candidates by different signals
                            def _rank_in_g(key_fn):
                                ordered = sorted(g_list, key=key_fn, reverse=True)
                                for pos, x in enumerate(ordered, 1):
                                    if x["is_ans"]:
                                        return pos
                                return 999
                            seed_diag_rows[mode].append({
                                "dataset": ds,
                                "molecule_id": mid,
                                "min_seed_rank": ag["min_seed_rank"],
                                "n_routes": ag["n_routes"],
                                "families": ag["families"],
                                "d_glacier_vs_seed": ag["gl_bf"] - sd["gl_bf"],
                                "d_flare2_vs_seed": ag["f2"] - sd["f2"],
                                "d_flare1_vs_seed": ag["f1"] - sd["f1"],
                                "d_ens4_vs_seed": ag["rk_z"] - sd["rk_z"],
                                "d_frag_vs_seed": ag["frag_v2"] - sd["frag_v2"],
                                "d_ana_vs_seed": ag["ana"] - sd["ana"],
                                "d_sp_full_vs_seed": ag["sp_full"] - sd["sp_full"],
                                "d_sp_plus_f_vs_seed": ag["sp_plus_f"] - sd["sp_plus_f"],
                                "d_glacier_vs_k1": ag["gl_bf"] - k1["gl_bf"],
                                "d_flare2_vs_k1": ag["f2"] - k1["f2"],
                                "d_ens4_vs_k1": ag["rk_z"] - k1["rk_z"],
                                "d_sp_full_vs_k1": ag["sp_full"] - k1["sp_full"],
                                "d_sp_plus_f_vs_k1": ag["sp_plus_f"] - k1["sp_plus_f"],
                                "rank_gen_sp_plus_f": _rank_in_g(lambda x: x["sp_plus_f"]),
                                "rank_gen_sp_plus_rt05": _rank_in_g(lambda x: x["sp_plus_f"] + 0.5 * math.log1p(x["n_routes"])),
                                "rank_gen_sp_plus_rt10": _rank_in_g(lambda x: x["sp_plus_f"] + 1.0 * math.log1p(x["n_routes"])),
                                "rank_gen_sp_plus_np": _rank_in_g(lambda x: x["sp_plus_f"] + 0.5654 * x["np_score"]),
                                "rank_gen_sp_plus_rt10_np": _rank_in_g(lambda x: x["sp_plus_f"] + 1.0 * math.log1p(x["n_routes"]) + 0.5654 * x["np_score"]),
                                "rank_gen_glacier_only": _rank_in_g(lambda x: x["gl_bf"] if np.isfinite(x["gl_bf"]) else -1e9),
                                "rank_gen_flare2_only": _rank_in_g(lambda x: x["f2"] if np.isfinite(x["f2"]) else -1e9),
                                "rank_gen_ens4_only": _rank_in_g(lambda x: x["rk_z"] if np.isfinite(x["rk_z"]) else -1e9),
                            })

    # ----------------------------------------------------------------------------------- Diagnostic summary
    diag_summary: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        ddf = pd.DataFrame(seed_diag_rows[mode])
        n_ret = len(ddf)
        m_diag: dict[str, Any] = {"n_retained_hits": int(n_ret), "n_total": int(n_tot), "vs_seed": {}, "vs_known_top1": {}, "within_gen_cond": {}}
        for col, lbl in (
            ("d_glacier_vs_seed", "glacier_v2"),
            ("d_flare2_vs_seed", "flare_v2"),
            ("d_flare1_vs_seed", "flare_v1"),
            ("d_ens4_vs_seed", "ens4"),
            ("d_frag_vs_seed", "frag_v2"),
            ("d_ana_vs_seed", "ana"),
            ("d_sp_full_vs_seed", "combiner_v2_sp_full"),
            ("d_sp_plus_f_vs_seed", "combiner_v2_sp_plus_f"),
        ):
            v = ddf[col].dropna().to_numpy(np.float64)
            m_diag["vs_seed"][lbl] = {
                "n": int(len(v)),
                "win_pct": round(float((v > 0).mean() * 100.0), 1),
                "median_delta": round(float(np.median(v)), 4),
                "mean_delta": round(float(np.mean(v)), 4),
            }
        for col, lbl in (
            ("d_glacier_vs_k1", "glacier_v2"),
            ("d_flare2_vs_k1", "flare_v2"),
            ("d_ens4_vs_k1", "ens4"),
            ("d_sp_full_vs_k1", "combiner_v2_sp_full"),
            ("d_sp_plus_f_vs_k1", "combiner_v2_sp_plus_f"),
        ):
            v = ddf[col].dropna().to_numpy(np.float64)
            m_diag["vs_known_top1"][lbl] = {
                "n": int(len(v)),
                "win_pct": round(float((v > 0).mean() * 100.0), 1),
                "median_delta": round(float(np.median(v)), 4),
                "mean_delta": round(float(np.mean(v)), 4),
            }
        for col, lbl in (
            ("rank_gen_sp_plus_f", "combiner_v2_pure"),
            ("rank_gen_sp_plus_rt05", "combiner_v2_plus_rt05"),
            ("rank_gen_sp_plus_rt10", "combiner_v2_plus_rt10"),
            ("rank_gen_sp_plus_np", "combiner_v2_plus_np"),
            ("rank_gen_sp_plus_rt10_np", "combiner_v2_plus_rt10_np"),
            ("rank_gen_glacier_only", "glacier_v2_only"),
            ("rank_gen_flare2_only", "flare_v2_only"),
            ("rank_gen_ens4_only", "ens4_only"),
        ):
            rks = ddf[col].to_numpy(np.float64)
            rrs = np.where(rks <= 25, 1.0 / rks, 0.0)
            m_diag["within_gen_cond"][lbl] = {
                "cond_mrr25": round(float(rrs.mean()), 4),
                "cond_top1_pct": round(float((rks == 1).mean() * 100.0), 1),
                "cond_top5_pct": round(float((rks <= 5).mean() * 100.0), 1),
                "cond_top25_pct": round(float((rks <= 25).mean() * 100.0), 1),
                "uncond_mrr25_366": round(float(rrs.sum() / n_tot), 4),
                "median_rank": round(float(np.median(rks)), 1),
            }
        diag_summary[mode] = m_diag

    log("\n=== DIAGNOSTIC: RECOVERED TRUE ANSWER vs KNOWN SEED (Cond B noref, n=221 retained) ===")
    for k_l, v in diag_summary["noref"]["vs_seed"].items():
        log(f"  {k_l:24s}: beats seed = {v['win_pct']:5.1f}% | med_delta = {v['median_delta']:+.4f} (n={v['n']})")
    log("  vs Cond-B Known Rank #1:")
    for k_l, v in diag_summary["noref"]["vs_known_top1"].items():
        log(f"  {k_l:24s}: beats K#1  = {v['win_pct']:5.1f}% | med_delta = {v['median_delta']:+.4f}")
    log("  Conditional Ranking WITHIN M_gen=40 Generated Candidates (n=221 retained):")
    for k_l, v in diag_summary["noref"]["within_gen_cond"].items():
        log(
            f"  {k_l:26s}: cond MRR@25={v['cond_mrr25']:.4f} | Top1={v['cond_top1_pct']:5.1f}% | "
            f"Top5={v['cond_top5_pct']:5.1f}% | Top25={v['cond_top25_pct']:5.1f}% | med_rk={v['median_rank']:.1f} | uncond_MRR={v['uncond_mrr25_366']:.4f}"
        )

    # ----------------------------------------------------------------------------------- Integration Policies
    policies: list[tuple[str, dict[str, Any]]] = []

    # Policy 1a: Protected Top-M (M = 1, 2, 3) + Score Competition in M+1..25
    for M in (1, 2, 3):
        for anc_m in ("top1_prior", "med_prior", "pure_spectral"):
            deltas = (0.0, 2.0, 4.0, 6.0) if anc_m != "pure_spectral" else (0.0, 1.0, 2.0)
            for dp in deltas:
                name = f"P1a_protM{M}_{anc_m}_d{dp:g}"
                policies.append((name, {"kind": "compete", "protect_M": M, "prior_anchor": anc_m, "delta_prior": dp, "m_gen": 40}))

    # Policy 1a with route+NP tie-breaker on best anchors
    for M in (1, 2, 3):
        for dp in (0.0, 2.0, 4.0):
            policies.append((
                f"P1a_protM{M}_med_prior_d{dp:g}_rt1_np",
                {"kind": "compete", "protect_M": M, "prior_anchor": "med_prior", "delta_prior": dp, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654},
            ))
            policies.append((
                f"P1a_protM{M}_top1_prior_d{dp:g}_rt1_np",
                {"kind": "compete", "protect_M": M, "prior_anchor": "top1_prior", "delta_prior": dp, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654},
            ))

    # Policy 1b: Protected Top-M (M = 1, 2, 3, 5) + Reserved Block OR Interleaved
    for M in (1, 2, 3):
        for k_g in (2, 3, 5, 8):
            policies.append((f"P1b_protM{M}_block_k{k_g}", {"kind": "reserved_block", "protect_M": M, "k_gen": k_g, "m_gen": 40}))
            policies.append((f"P1b_protM{M}_block_k{k_g}_rt1_np", {"kind": "reserved_block", "protect_M": M, "k_gen": k_g, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654}))
        for k_g in (5, 8, 12):
            policies.append((f"P1b_protM{M}_interleave_k{k_g}", {"kind": "interleaved", "protect_M": M, "k_gen": k_g, "step": 1, "m_gen": 40}))
            policies.append((f"P1b_protM{M}_interleave_k{k_g}_rt1_np", {"kind": "interleaved", "protect_M": M, "k_gen": k_g, "step": 1, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654}))
    for M in (5, 10):
        policies.append((f"P1b_protM{M}_block_k5", {"kind": "reserved_block", "protect_M": M, "k_gen": 5, "m_gen": 40}))

    # Policy 2: Unprotected Full Competition (M = 0) with Novelty Prior Offset sweep (full Pareto table!)
    for anc_m in ("top1_prior", "med_prior", "top5_med_prior", "pure_spectral"):
        deltas = (-2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0) if anc_m != "pure_spectral" else (-1.0, 0.0, 1.0, 2.0, 4.0)
        for dp in deltas:
            policies.append((f"P2_M0_{anc_m}_d{dp:g}", {"kind": "compete", "protect_M": 0, "prior_anchor": anc_m, "delta_prior": dp, "m_gen": 40}))
    for dp in (0.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        policies.append((
            f"P2_M0_top1_prior_d{dp:g}_rt1_np",
            {"kind": "compete", "protect_M": 0, "prior_anchor": "top1_prior", "delta_prior": dp, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654},
        ))
        policies.append((
            f"P2_M0_med_prior_d{dp:g}_rt1_np",
            {"kind": "compete", "protect_M": 0, "prior_anchor": "med_prior", "delta_prior": dp, "m_gen": 40, "w_route": 1.0, "w_np": 0.5654},
        ))

    # M_gen budget sensitivity on key policies (M_gen = 15, 25, 40)
    for mg in (15, 25):
        policies.append((f"Mgen{mg}_P1b_protM1_interleave_k8_rt1_np", {"kind": "interleaved", "protect_M": 1, "k_gen": 8, "step": 1, "m_gen": mg, "w_route": 1.0, "w_np": 0.5654}))
        policies.append((f"Mgen{mg}_P1a_protM1_top1_prior_d2_rt1_np", {"kind": "compete", "protect_M": 1, "prior_anchor": "top1_prior", "delta_prior": 2.0, "m_gen": mg, "w_route": 1.0, "w_np": 0.5654}))
        policies.append((f"Mgen{mg}_P2_M0_top1_prior_d4_rt1_np", {"kind": "compete", "protect_M": 0, "prior_anchor": "top1_prior", "delta_prior": 4.0, "m_gen": mg, "w_route": 1.0, "w_np": 0.5654}))

    # Precompute strata masks over mids_all
    strata_masks: dict[str, np.ndarray] = {
        "Pooled_366": np.ones(n_tot, dtype=bool),
        "Enveda_166": (cohort_df["dataset"] == "enveda_natural_products").to_numpy(bool),
        "Public_NP_200": (cohort_df["dataset"] == "public_natural_products").to_numpy(bool),
        "lt500": (~cohort_df["ge500"]).to_numpy(bool),
        "ge500": cohort_df["ge500"].to_numpy(bool),
        "low_pop": cohort_df["low_pop"].to_numpy(bool),
        "high_pop": (~cohort_df["low_pop"]).to_numpy(bool),
    }

    policy_results: dict[str, dict[str, Any]] = {"noref": {}, "twins": {}}

    for mode in ("noref", "twins"):
        # Compute Cond A baseline arrays once
        rr_A_base = np.zeros(n_tot, dtype=np.float64)
        pl_A_base = np.full(n_tot, 999.0, dtype=np.float64)
        for i, mid in enumerate(mids_all):
            rr, pl = eval_rank_from_items([(k["is_ans"],) for k in known_lists[("A", mode, mid)]])
            rr_A_base[i], pl_A_base[i] = rr, pl

        for pname, pcfg in policies:
            rr_A = np.zeros(n_tot, dtype=np.float64)
            pl_A = np.full(n_tot, 999.0, dtype=np.float64)
            rr_B = np.zeros(n_tot, dtype=np.float64)
            pl_B = np.full(n_tot, 999.0, dtype=np.float64)
            for i, mid in enumerate(mids_all):
                rr_A[i], pl_A[i] = merge_policy_order(known_lists[("A", mode, mid)], gen_lists[("A", mode, mid)], pcfg)
                rr_B[i], pl_B[i] = merge_policy_order(known_lists[("B", mode, mid)], gen_lists[("B", mode, mid)], pcfg)
            res_p = {"config": pcfg, "slices": {}}
            for sname, smask in strata_masks.items():
                res_p["slices"][sname] = summarize_policy_slice(
                    rr_A_base[smask], pl_A_base[smask], rr_A[smask], pl_A[smask], rr_B[smask], pl_B[smask]
                )
            policy_results[mode][pname] = res_p

    # Print top policies on Pooled_366 (noref and twins)
    for mode in ("noref", "twins"):
        log(f"\n=== TOP POLICIES BY NET EXPECTED GAIN (p_c3=0.25) — POOLED 366 ({mode}) ===")
        ranked_p = sorted(
            policy_results[mode].items(),
            key=lambda kv: kv[1]["slices"]["Pooled_366"]["net_p25"],
            reverse=True,
        )
        for pname, res_p in ranked_p[:18]:
            s = res_p["slices"]["Pooled_366"]
            log(
                f"  {pname:38s} | G={s['G_mrr25']:.4f} (T1={s['G_top1']*100:4.1f}% T5={s['G_top5']*100:4.1f}% T25={s['G_top25']*100:4.1f}%) | "
                f"H={s['H_mrr25']:+.4f} (T1H={s['H_top1']*100:+4.1f}%) | "
                f"Net@15={s['net_p15']:+.4f} Net@25={s['net_p25']:+.4f} {s['net_p25_ci']} Net@35={s['net_p35']:+.4f}"
            )

        log(f"\n=== POLICY 2 (M=0 UNPROTECTED) PARETO SWEEP — POOLED 366 ({mode}) ===")
        for pname, res_p in policy_results[mode].items():
            if pname.startswith("P2_M0_top1_prior_d") or pname.startswith("P2_M0_med_prior_d"):
                if "rt1_np" in pname:
                    continue
                s = res_p["slices"]["Pooled_366"]
                log(
                    f"  {pname:32s} | G={s['G_mrr25']:.4f} (T1={s['G_top1']*100:4.1f}% T5={s['G_top5']*100:4.1f}%) | "
                    f"H={s['H_mrr25']:+.4f} (T1H={s['H_top1']*100:+4.1f}%) | Net@25={s['net_p25']:+.4f} {s['net_p25_ci']}"
                )

    # ----------------------------------------------------------------------------------- Projected Kaggle 2x T4 Runtime
    # Grounded directly in SUBMISSIONS.md Wave D + S4 (59127707, ~55 min total on 400 test molecules x 100 known cands)
    # and measured local timings:
    #   - GLACIER v2 multi-energy on Kaggle 2x T4: 24.9 min for 40,000 known cands -> 0.6225 min / 1,000 cands
    #   - FLARE v1 + v2 on Kaggle 2x T4: 10.14 s for 1,200 rows per model (8.45 ms/row) -> 0.1408 min / 1,000 rows per model
    #     (with shared featurization, ~0.24 min / 1,000 rows for both FLARE v1+v2)
    #   - ICEBERG backfill on Kaggle 2x T4: 3.38 s for 100 rows on pos_na_k only (~6% of molecules) -> ~0.034 min / 1,000 total mols
    #   - ens4_AB_ema 4 checkpoints on Kaggle 2x T4 + 4 CPUs: ~0.9 min for 400 x 423 = 169k novel SMILES (Morgan FPs on 4 CPUs + GPU MLP)
    #   - regio_gen Stage-1 fast generation (0.539s mean / mol on 1 core -> 400 * 0.539 / 4 / 60 = 0.90 min on 4 Kaggle CPUs)
    #   - verify_exact_keys on Top-(M_gen+15) buffer (measured 78.9s across 1,462 pools on 28 cores = 1.51s/pool on 1 core -> 400 * 1.51 / 4 / 60 = 2.52 min)
    #   - frag_v2 + substructure ana: ~0.4 min for 400 x M_gen on 4 CPUs
    fast_dt_mean = float(stage1_sum["by_mode"]["noref"]["slices"]["NP04_all"]["dt_k5_fast_mean_s"])
    verify_1core_per_mol = float(prefilter_sum["timing_s"]["verify_exact_keys_all_pools"]) * 28.0 / 1462.0  # ~1.51s/mol
    kaggle_proj: dict[str, Any] = {"baseline_wave_d_s4_400mol_min": 55.0, "budget_limit_min": 540.0, "by_m_gen": {}}
    for mg in (15, 25, 40):
        n_rows_400 = 400 * mg
        t_gen = round(400.0 * fast_dt_mean / 4.0 / 60.0, 2)
        t_ens4 = round(1.8, 2)  # 400 x ~423 SMILES Morgan FP on 4 CPUs + 4-ckpt GPU MLP
        t_verify = round(400.0 * (verify_1core_per_mol * (mg + 15) / 55.0) / 4.0 / 60.0, 2)
        t_glacier = round(n_rows_400 / 1000.0 * (24.9 / 40.0), 2)
        t_flare12 = round(n_rows_400 / 1000.0 * (10.14 / 1.2 * 1.8 / 60.0), 2)  # shared featurization across v1+v2
        t_iceberg = round((400 * 0.06 * mg) * (3.38 / 100.0) / 60.0, 2)
        t_frag_ana = round(n_rows_400 / 16000.0 * 1.2, 2)
        t_extra = round(t_gen + t_ens4 + t_verify + t_glacier + t_flare12 + t_iceberg + t_frag_ana, 2)
        kaggle_proj["by_m_gen"][str(mg)] = {
            "regio_gen_stage1_4cpu_min": t_gen,
            "ens4_prefilter_min": t_ens4,
            "verify_exact_keys_4cpu_min": t_verify,
            "glacier_v2_2xT4_min": t_glacier,
            "flare_v1_v2_2xT4_min": t_flare12,
            "iceberg_backfill_2xT4_min": t_iceberg,
            "frag_v2_ana_4cpu_min": t_frag_ana,
            "total_extra_min": t_extra,
            "projected_total_min": round(55.0 + t_extra, 2),
        }

    log("\n=== PROJECTED KAGGLE 2x T4 EXTRA WALL-CLOCK MINUTES (400 TEST MOLECULES) ===")
    for mg_s, kp in kaggle_proj["by_m_gen"].items():
        log(
            f"  M_gen={mg_s:2s}: +{kp['total_extra_min']:5.1f} min "
            f"(gen {kp['regio_gen_stage1_4cpu_min']:.1f} + ens4 {kp['ens4_prefilter_min']:.1f} + key {kp['verify_exact_keys_4cpu_min']:.1f} "
            f"+ GLACIER {kp['glacier_v2_2xT4_min']:.1f} + FLARE12 {kp['flare_v1_v2_2xT4_min']:.1f} + ICE {kp['iceberg_backfill_2xT4_min']:.1f} + frag/ana {kp['frag_v2_ana_4cpu_min']:.1f}) "
            f"-> total {kp['projected_total_min']:.1f} / 540 min"
        )

    master = {
        "strict_casmi_lock": True,
        "datasets_stage1": ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"],
        "datasets_stage2": ["enveda_natural_products", "public_natural_products"],
        "folds": ["0", "1", "2", "3", "4"],
        "stage1_reach_np04": stage1_sum,
        "stage2_prefilter": prefilter_sum,
        "stage2_live_timing_and_parity": live_timing,
        "stage2_recovered_vs_seed_diagnostics": diag_summary,
        "stage2_policies": policy_results,
        "kaggle_2xT4_runtime_projection": kaggle_proj,
        "eval_elapsed_s": round(time.time() - t0, 2),
    }
    out_json = OUT_DIR / "regio_gen_results.json"
    out_json.write_text(json.dumps(master, indent=2) + "\n")
    log(f"\nSaved complete master JSON to {out_json} ({master['eval_elapsed_s']}s).")


if __name__ == "__main__":
    main()
