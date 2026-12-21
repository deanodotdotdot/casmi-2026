#!/usr/bin/env python3
"""Formal 0-CU `dev04_cube` Evaluation + Strict 5-Fold Nested OOF (`TIMS Bench` 100% Zero-Shot)
+ 5-Seed Shuffled-Spectrum Null Controls (`P3`) for Wave 22B (`w22b-lib-promotion-guard`).

Evaluates Arms 1, 2, 3, 4A, and 4B JOINTLY on BOTH `twins` (Class 1 safety) and `noref` (Class 2A/2B gain)
on exact `0.501` (`w18_0500_lse_fiora_v2`, verified `<= 1e-12` parity).

Zero GPU compute (0.0 CU). Zero CASMI / sealed_1_3 / final_slice_t1 reads.
Writes: `pipeline/results/w22b_lib_promotion_guard/eval_dev04_oof.json`
"""
from __future__ import annotations

from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from diag_lib_promotions import compute_or_load_lib_aux
from lib_guard import GuardConfig, build_arm_catalog, order_molecule_guarded
from pipeline.evaluation import dev04_cube as DC
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import load_dev04_bundle, paired_ci

OUT_DIR = Path(__file__).resolve().parent
CUT = 25
NULL_SEEDS = (20261221, 20261222, 20261223, 20261224, 20261225)
_G: dict[str, Any] = {}


def _prepare_promoted_mols(B: dict[str, Any], lib_aux: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Pre-extract compact per-molecule arrays ONLY for molecules with >= 1 baseline promoted candidate.

    Non-promoted molecules are mathematically guaranteed to have identical rankings under all
    Arms 1-4 (0% change outside baseline promoted molecules).
    """
    mols = B["mols"]
    is_light_global = mols["is_light_le348"].to_numpy(dtype=bool)
    ds_tables = B["ds_tables"]

    prom_mols: dict[str, list[dict[str, Any]]] = {"noref": [], "twins": []}
    for mode in ("noref", "twins"):
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            aux = lib_aux[ds][mode]
            tot = md["tot_0501"]
            prior = d["prior"]
            sp_pf = np.nan_to_num(tot, nan=-1e9) - np.nan_to_num(prior, nan=0.0)
            frank = d["frank"]
            is_ans = d["is_ans"]
            lib_m = md["lib_m"]
            cut_m = md["cut_m"]
            in_sl = np.zeros(len(tot), dtype=bool)
            in_sl[d["short"]] = True

            for mi in range(d["n_mol"]):
                a, b = int(d["cuts_all"][mi]), int(d["cuts_all"][mi + 1])
                rows = d["ord_all"][a:b]
                if len(rows) == 0:
                    continue
                lv = lib_m[rows]
                cv = cut_m[rows] if np.ndim(cut_m) > 0 else np.full(len(rows), float(cut_m))
                if not (np.isfinite(lv) & (lv >= cv)).any():
                    continue
                gidx = int(d["gidx"][mi])
                aux_cols = {
                    k: aux[k][rows]
                    for k in ("lib_v2_exact", "lib_v2_lcos60", "lib_v2_lcos65", "lib_v2_lcos70", "lib_v2_lcos75", "lib_v2_mm5", "lib_v2_mm6")
                }
                prom_mols[mode].append({
                    "gidx": gidx,
                    "tot": tot[rows],
                    "sp_pf": sp_pf[rows],
                    "frank": frank[rows],
                    "is_ans": is_ans[rows],
                    "lib": lv,
                    "cut": cv,
                    "in_sl": in_sl[rows],
                    "is_light": bool(is_light_global[gidx]),
                    "aux": aux_cols,
                })
    return prom_mols


def _mrr_from_perm(perm: np.ndarray, is_ans: np.ndarray) -> float:
    top = perm[:CUT]
    for rnk, idx in enumerate(top, start=1):
        if is_ans[idx]:
            return 1.0 / float(rnk)
    return 0.0


def eval_config_dev04(
    cfg: GuardConfig,
    prom_mols: dict[str, list[dict[str, Any]]],
    rr_base: dict[str, np.ndarray],
    *,
    null_seed: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """Evaluate one `GuardConfig` on `dev04_cube` (`noref` & `twins`) and track veto/reorder counts."""
    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    rr_out = {m: rr_base[m].copy() for m in ("noref", "twins")}
    stats: dict[str, dict[str, int]] = {}
    for mode in ("noref", "twins"):
        n_prom_in = 0
        n_prom_out = 0
        n_r1_changed = 0
        n_vetoed_or_hedged = 0
        for rec in prom_mols[mode]:
            n_prom_in += 1
            lib_use = rec["aux"][cfg.aux_lib_col] if cfg.aux_lib_col is not None else rec["lib"]
            perm, prom = order_molecule_guarded(
                rec["tot"], rec["frank"], lib_use, rec["cut"], cfg,
                sp_pf=rec["sp_pf"], in_sl=rec["in_sl"], is_light=rec["is_light"],
                lib_exact=rec["aux"]["lib_v2_exact"], rng_null=rng,
            )
            rr_val = _mrr_from_perm(perm, rec["is_ans"])
            gidx = rec["gidx"]
            rr_out[mode][gidx] = rr_val
            if prom.any():
                n_prom_out += 1
            if not (len(perm) > 0 and prom[perm[0]]):
                n_vetoed_or_hedged += 1
            if abs(rr_val - rr_base[mode][gidx]) > 1e-12:
                n_r1_changed += 1
        stats[mode] = {
            "n_base_prom": n_prom_in,
            "n_still_prom_any": n_prom_out,
            "n_r1_not_prom": n_vetoed_or_hedged,
            "n_mrr_changed": n_r1_changed,
        }
    return rr_out, stats


def _worker_eval_chunk(cfgs: list[GuardConfig]) -> list[tuple[str, dict[str, np.ndarray], dict[str, dict[str, int]]]]:
    prom_mols = _G["prom_mols"]
    rr_base = _G["rr_base"]
    out = []
    for cfg in cfgs:
        rr_c, st = eval_config_dev04(cfg, prom_mols, rr_base)
        out.append((cfg.name, rr_c, st))
    return out


def eval_rate_matched_random_veto(
    prom_mols: dict[str, list[dict[str, Any]]],
    rr_base: dict[str, np.ndarray],
    rr_nolib: np.ndarray,
    veto_rate_by_mode: dict[str, float],
    seeds: tuple[int, ...],
) -> dict[str, list[np.ndarray]]:
    """P3 Null Control B: randomly demote the EXACT same fraction of promoted molecules (5 seeds)."""
    out: dict[str, list[np.ndarray]] = {"noref": [], "twins": []}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        for mode in ("noref", "twins"):
            rr = rr_base[mode].copy()
            p_v = float(veto_rate_by_mode[mode])
            recs = prom_mols[mode]
            if recs and p_v > 0.0:
                flags = rng.random(len(recs)) < p_v
                for rec, fl in zip(recs, flags):
                    if fl:
                        rr[rec["gidx"]] = rr_nolib[rec["gidx"]]
            out[mode].append(rr)
    return out


def nested_oof_dev04(
    B: dict[str, Any],
    grid_rr: dict[str, dict[str, np.ndarray]],
    cfg_names: list[str],
    *,
    w_twins: float = 0.20,
    twins_dev_floor: float = -0.0020,
    twins_env_floor: float = -0.0050,
    env_noref_floor: float = 0.0,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF on `dev04_cube` (`TIMS Bench` 100% zero-shot).

    Inner fold maximizes `(1 - w_twins) * delta_noref + w_twins * delta_twins` over training folds
    subject to Class-1 `twins` safety constraints (`dev04 twins >= twins_dev_floor` AND
    `Enveda twins >= twins_env_floor`) and `Enveda noref >= env_noref_floor`.
    """
    mols = B["mols"]
    masks = B["masks"]
    rr_base = B["rr_0501"]
    folds = mols["fold"].astype(str).to_numpy()
    is_tb = masks["timsbench"]
    is_env = masks["enveda_0_4"]
    is_fit = ~is_tb

    def _pick(tr_mask: np.ndarray) -> str:
        env_tr = tr_mask & is_env
        best_name = "__BASE__"
        best_obj = 0.0
        for cname in cfg_names:
            rr_nr = grid_rr[cname]["noref"]
            rr_tw = grid_rr[cname]["twins"]
            d_tw_all = float((rr_tw[tr_mask] - rr_base["twins"][tr_mask]).mean())
            if d_tw_all < twins_dev_floor - 1e-12:
                continue
            d_tw_env = float((rr_tw[env_tr] - rr_base["twins"][env_tr]).mean())
            if d_tw_env < twins_env_floor - 1e-12:
                continue
            d_nr_env = float((rr_nr[env_tr] - rr_base["noref"][env_tr]).mean())
            if d_nr_env < env_noref_floor - 1e-12:
                continue
            d_nr_all = float((rr_nr[tr_mask] - rr_base["noref"][tr_mask]).mean())
            obj = (1.0 - w_twins) * d_nr_all + w_twins * d_tw_all
            if obj > best_obj + 1e-12:
                best_obj = obj
                best_name = cname
        return best_name

    oof_rr = {md: rr_base[md].copy() for md in ("noref", "twins")}
    chosen: dict[str, str] = {}
    for fid in ("0", "1", "2", "3", "4"):
        tr_m = is_fit & (folds != fid)
        va_m = is_fit & (folds == fid)
        ck = _pick(tr_m)
        chosen[fid] = ck
        if ck != "__BASE__":
            for md in ("noref", "twins"):
                oof_rr[md][va_m] = grid_rr[ck][md][va_m]
    tb_ck = _pick(is_fit)
    if tb_ck != "__BASE__":
        for md in ("noref", "twins"):
            oof_rr[md][is_tb] = grid_rr[tb_ck][md][is_tb]

    counts = Counter(chosen.values())
    paired = {
        md: {sl: paired_ci(oof_rr[md], rr_base[md], msk) for sl, msk in masks.items()}
        for md in ("noref", "twins")
    }
    return {
        "chosen_by_fold": chosen,
        "consensus": counts.most_common(1)[0][0],
        "consensus_count": int(counts.most_common(1)[0][1]),
        "timsbench_zeroshot_cfg": tb_ck,
        "paired": paired,
    }


def _summarize_fixed_cfg(
    rr_c: dict[str, np.ndarray],
    rr_base: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    st: dict[str, dict[str, int]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"stats": st}
    for md in ("noref", "twins"):
        out[md] = {sl: paired_ci(rr_c[md], rr_base[md], msk) for sl, msk in masks.items()}
    return out


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    lib_aux = compute_or_load_lib_aux(B)
    prom_mols = _prepare_promoted_mols(B, lib_aux)
    rr_base = B["rr_0501"]
    masks = B["masks"]

    catalog = build_arm_catalog()
    cfg_by_name = {c.name: c for c in catalog}

    # Verify exact 0.000e+00 parity on baseline_0501
    rr_b_check, _ = eval_config_dev04(cfg_by_name["baseline_0501"], prom_mols, rr_base)
    max_par = max(
        float(np.max(np.abs(rr_b_check["noref"] - rr_base["noref"]))),
        float(np.max(np.abs(rr_b_check["twins"] - rr_base["twins"]))),
    )
    print(f"[eval_dev04] Guard baseline parity max_abs_diff = {max_par:.3e} | Evaluating {len(catalog)} configs...", flush=True)
    assert max_par <= 1e-12, f"Guard baseline parity failed: {max_par}"

    _G["prom_mols"] = prom_mols
    _G["rr_base"] = rr_base

    # Parallel evaluation across 16 workers
    n_workers = min(16, max(1, (os.cpu_count() or 4) - 4))
    cand_cfgs = [c for c in catalog if c.arm != "baseline"]
    chunks = [cand_cfgs[i::n_workers] for i in range(n_workers)]
    chunks = [ch for ch in chunks if ch]

    grid_rr: dict[str, dict[str, np.ndarray]] = {}
    grid_stats: dict[str, dict[str, dict[str, int]]] = {}
    with mp.get_context("fork").Pool(processes=len(chunks)) as pool:
        for chunk_res in pool.map(_worker_eval_chunk, chunks):
            for name, rr_c, st in chunk_res:
                grid_rr[name] = rr_c
                grid_stats[name] = st
    print(f"[eval_dev04] Evaluated {len(grid_rr)} configs in {time.monotonic() - t0:.1f}s", flush=True)

    # Group configs by arm family
    by_arm: dict[str, list[str]] = {}
    for c in cand_cfgs:
        by_arm.setdefault(c.arm, []).append(c.name)
    by_arm["all_arms"] = [c.name for c in cand_cfgs]

    # Strict 5-fold nested OOF under TWO Class-1 safety regimes:
    # (1) standard: dev04 twins >= -0.002, Enveda twins >= -0.005, w_twins=0.20
    # (2) strict_zero_harm: dev04 twins >= 0.000, Enveda twins >= -0.002, w_twins=0.20
    oof_standard: dict[str, Any] = {}
    oof_strict: dict[str, Any] = {}
    for arm_tag, names in by_arm.items():
        oof_standard[arm_tag] = nested_oof_dev04(
            B, grid_rr, names, w_twins=0.20, twins_dev_floor=-0.0020, twins_env_floor=-0.0050, env_noref_floor=0.0,
        )
        oof_strict[arm_tag] = nested_oof_dev04(
            B, grid_rr, names, w_twins=0.20, twins_dev_floor=0.0000, twins_env_floor=-0.0020, env_noref_floor=0.0,
        )

    print("\n=== DEV04 STRICT 5-FOLD NESTED OOF (Standard Gate: dev04 twins >= -0.002, Env twins >= -0.005) ===")
    for arm_tag in ("arm1", "arm2", "arm3", "arm4a", "arm4b", "all_arms"):
        r = oof_standard[arm_tag]
        p_nr = r["paired"]["noref"]
        p_tw = r["paired"]["twins"]
        print(
            f"  {arm_tag:8s} ({r['consensus']:30s} {r['consensus_count']}/5) | "
            f"NR: Env={p_nr['enveda_0_4']['delta']:+.4f} TB={p_nr['timsbench']['delta']:+.4f} "
            f"PNP={p_nr['public_np_0_4']['delta']:+.4f} GNPS={p_nr['gnps_0_4']['delta']:+.4f} "
            f"dev04={p_nr['dev_0_4']['delta']:+.4f}[{p_nr['dev_0_4']['ci_lo']:+.4f},{p_nr['dev_0_4']['ci_hi']:+.4f}] | "
            f"TW: Env={p_tw['enveda_0_4']['delta']:+.4f} TB={p_tw['timsbench']['delta']:+.4f} "
            f"dev04={p_tw['dev_0_4']['delta']:+.4f}[{p_tw['dev_0_4']['ci_lo']:+.4f},{p_tw['dev_0_4']['ci_hi']:+.4f}]"
        )

    print("\n=== DEV04 STRICT 5-FOLD NESTED OOF (Strict Zero-Harm Gate: dev04 twins >= 0.000, Env twins >= -0.002) ===")
    for arm_tag in ("arm1", "arm2", "arm3", "arm4a", "arm4b", "all_arms"):
        r = oof_strict[arm_tag]
        p_nr = r["paired"]["noref"]
        p_tw = r["paired"]["twins"]
        print(
            f"  {arm_tag:8s} ({r['consensus']:30s} {r['consensus_count']}/5) | "
            f"NR: Env={p_nr['enveda_0_4']['delta']:+.4f} TB={p_nr['timsbench']['delta']:+.4f} "
            f"PNP={p_nr['public_np_0_4']['delta']:+.4f} GNPS={p_nr['gnps_0_4']['delta']:+.4f} "
            f"dev04={p_nr['dev_0_4']['delta']:+.4f}[{p_nr['dev_0_4']['ci_lo']:+.4f},{p_nr['dev_0_4']['ci_hi']:+.4f}] | "
            f"TW: Env={p_tw['enveda_0_4']['delta']:+.4f} TB={p_tw['timsbench']['delta']:+.4f} "
            f"dev04={p_tw['dev_0_4']['delta']:+.4f}[{p_tw['dev_0_4']['ci_lo']:+.4f},{p_tw['dev_0_4']['ci_hi']:+.4f}]"
        )

    # Top-5 fixed candidates per arm family (satisfying Env twins >= -0.005 & dev04 twins >= -0.003)
    top_fixed_by_arm: dict[str, list[dict[str, Any]]] = {}
    shortlist_for_boardsim: list[str] = []
    print("\n=== TOP FIXED CANDIDATES PER ARM FAMILY (ranked by 0.8*NR + 0.2*TW s.t. Env TW >= -0.005, dev04 TW >= -0.003) ===")
    for arm_tag in ("arm1", "arm2", "arm3", "arm4a", "arm4b"):
        scored_rows = []
        for cname in by_arm[arm_tag]:
            rr_nr = grid_rr[cname]["noref"]
            rr_tw = grid_rr[cname]["twins"]
            d_nr_all = float((rr_nr - rr_base["noref"]).mean())
            d_tw_all = float((rr_tw - rr_base["twins"]).mean())
            d_nr_env = float((rr_nr[masks["enveda_0_4"]] - rr_base["noref"][masks["enveda_0_4"]]).mean())
            d_tw_env = float((rr_tw[masks["enveda_0_4"]] - rr_base["twins"][masks["enveda_0_4"]]).mean())
            d_nr_tb = float((rr_nr[masks["timsbench"]] - rr_base["noref"][masks["timsbench"]]).mean())
            d_tw_tb = float((rr_tw[masks["timsbench"]] - rr_base["twins"][masks["timsbench"]]).mean())
            d_nr_pnp = float((rr_nr[masks["public_np_0_4"]] - rr_base["noref"][masks["public_np_0_4"]]).mean())
            d_tw_pnp = float((rr_tw[masks["public_np_0_4"]] - rr_base["twins"][masks["public_np_0_4"]]).mean())
            d_nr_gnps = float((rr_nr[masks["gnps_0_4"]] - rr_base["noref"][masks["gnps_0_4"]]).mean())
            d_tw_gnps = float((rr_tw[masks["gnps_0_4"]] - rr_base["twins"][masks["gnps_0_4"]]).mean())
            ok = (d_tw_env >= -0.005 - 1e-12) and (d_tw_all >= -0.003 - 1e-12) and (d_tw_tb >= -1e-12)
            obj = 0.80 * d_nr_all + 0.20 * d_tw_all
            scored_rows.append((ok, obj, cname, d_nr_env, d_tw_env, d_nr_tb, d_tw_tb, d_nr_pnp, d_tw_pnp, d_nr_gnps, d_tw_gnps, d_nr_all, d_tw_all))
        scored_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
        print(f"  --- {arm_tag} ---")
        top_list = []
        for row in scored_rows[:6]:
            ok, obj, cname, dne, dte, dnt, dtt, dnp, dtp, dng, dtg, dna, dta = row
            print(
                f"    {cname:34s} ok={str(ok):5s} | NR: Env={dne:+.4f} TB={dnt:+.4f} PNP={dnp:+.4f} GNPS={dng:+.4f} dev04={dna:+.4f} | "
                f"TW: Env={dte:+.4f} TB={dtt:+.4f} PNP={dtp:+.4f} dev04={dta:+.4f}"
            )
            top_list.append({
                "name": cname,
                "passes_safety": ok,
                "obj_80_20": obj,
                "detail": _summarize_fixed_cfg(grid_rr[cname], rr_base, masks, grid_stats[cname]),
            })
            if cname not in shortlist_for_boardsim:
                shortlist_for_boardsim.append(cname)
        top_fixed_by_arm[arm_tag] = top_list

    # Also ensure every OOF consensus config is in shortlist_for_boardsim
    for tbl in (oof_standard, oof_strict):
        for r in tbl.values():
            for cname in list(r["chosen_by_fold"].values()) + [r["timsbench_zeroshot_cfg"]]:
                if cname != "__BASE__" and cname not in shortlist_for_boardsim:
                    shortlist_for_boardsim.append(cname)

    # Run 5-seed P3 Shuffled-Spectrum Null Controls on the top consensus config of each neural arm
    null_targets = []
    for arm_tag in ("arm2", "arm3", "arm4a", "arm4b", "all_arms"):
        for cname in (oof_standard[arm_tag]["consensus"], oof_strict[arm_tag]["consensus"]):
            if cname != "__BASE__" and cname not in null_targets:
                null_targets.append(cname)

    # Ensure top recommended candidates are always audited with full CIs and 5-seed P3 null controls
    for extra_cn in (
        "A4B_dem_b2.0_s25_t95",
        "A4B_hr2_b2.0_s25_t95",
        "A4B_hr2_b2.0_s15_t95",
        "A4B_hr2_b2.0_s15_amb5_t95",
        "A4A_bs01_hr2_dsc2.0_sp0_t90",
        "A1_cut0.80",
    ):
        if extra_cn in cfg_by_name and extra_cn not in null_targets:
            null_targets.append(extra_cn)

    print("\n=== 5-SEED P3 SHUFFLED-SPECTRUM NULL CONTROLS (dev04_cube) ===")
    p3_null_results: dict[str, Any] = {}
    for cname in null_targets:
        cfg = cfg_by_name[cname]
        real_nr = float((grid_rr[cname]["noref"] - rr_base["noref"]).mean())
        real_tw = float((grid_rr[cname]["twins"] - rr_base["twins"]).mean())
        real_env_tw = float((grid_rr[cname]["twins"][masks["enveda_0_4"]] - rr_base["twins"][masks["enveda_0_4"]]).mean())

        shuf_nr_list, shuf_tw_list, shuf_env_tw_list = [], [], []
        for s in NULL_SEEDS:
            rr_s, _ = eval_config_dev04(cfg, prom_mols, rr_base, null_seed=s)
            shuf_nr_list.append(float((rr_s["noref"] - rr_base["noref"]).mean()))
            shuf_tw_list.append(float((rr_s["twins"] - rr_base["twins"]).mean()))
            shuf_env_tw_list.append(float((rr_s["twins"][masks["enveda_0_4"]] - rr_base["twins"][masks["enveda_0_4"]]).mean()))

        # Rate-matched random veto (pooled overall veto rate applied uniformly to both noref & twins!)
        st = grid_stats[cname]
        v_rates = {
            md: float(st[md]["n_r1_not_prom"]) / max(1, int(st[md]["n_base_prom"]))
            for md in ("noref", "twins")
        }
        sel_ratio = v_rates["noref"] / max(v_rates["twins"], 1e-9)
        pooled_rate = float(st["noref"]["n_r1_not_prom"] + st["twins"]["n_r1_not_prom"]) / max(
            1, int(st["noref"]["n_base_prom"] + st["twins"]["n_base_prom"])
        )
        rm_res = eval_rate_matched_random_veto(
            prom_mols, rr_base, rr_base["nolib"],
            {"noref": pooled_rate, "twins": pooled_rate}, NULL_SEEDS,
        )
        rm_nr = [float((arr - rr_base["noref"]).mean()) for arr in rm_res["noref"]]
        rm_tw = [float((arr - rr_base["twins"]).mean()) for arr in rm_res["twins"]]

        # Shuffled-spectrum P3 replacement: when veto fires, promote a random shortlist candidate as R1
        shuf_r1_nr_list, shuf_r1_tw_list = [], []
        for s in NULL_SEEDS:
            rng_s = np.random.default_rng(int(s) + 999)
            for md, acc_list in (("noref", shuf_r1_nr_list), ("twins", shuf_r1_tw_list)):
                rr_sr = rr_base[md].copy()
                for rec in prom_mols[md]:
                    lib_use = rec["aux"][cfg.aux_lib_col] if cfg.aux_lib_col is not None else rec["lib"]
                    perm_s, prom_s = order_molecule_guarded(
                        rec["tot"], rec["frank"], lib_use, rec["cut"], cfg,
                        sp_pf=rec["sp_pf"], in_sl=rec["in_sl"], is_light=rec["is_light"],
                        lib_exact=rec["aux"]["lib_v2_exact"], rng_null=rng_s,
                    )
                    # If vetoed/hedged (Rank 1 is not promoted), simulate shuffled-spectrum neural R1
                    if len(perm_s) > 0 and not prom_s[perm_s[0]]:
                        sl_i = np.flatnonzero(rec["in_sl"])
                        if len(sl_i) > 1:
                            p_sl = rng_s.permutation(sl_i)
                            tot_shuf = rec["tot"].copy()
                            tot_shuf[sl_i] = rec["tot"][p_sl]
                            ord_sh = np.lexsort((np.arange(len(tot_shuf)), rec["frank"], -np.nan_to_num(tot_shuf, nan=-1e9)))
                            rr_sr[rec["gidx"]] = _mrr_from_perm(ord_sh, rec["is_ans"])
                acc_list.append(float((rr_sr - rr_base[md]).mean()))

        rec_null = {
            "real_dev04_noref": real_nr,
            "real_dev04_twins": real_tw,
            "real_enveda_twins": real_env_tw,
            "real_80_20": 0.80 * real_nr + 0.20 * real_tw,
            "veto_rates": v_rates,
            "selectivity_noref_over_twins": float(sel_ratio),
            "shuffled_neural_dev04_noref_mean": float(np.mean(shuf_nr_list)),
            "shuffled_neural_dev04_noref_std": float(np.std(shuf_nr_list)),
            "shuffled_neural_dev04_twins_mean": float(np.mean(shuf_tw_list)),
            "shuffled_neural_dev04_twins_std": float(np.std(shuf_tw_list)),
            "shuffled_neural_enveda_twins_mean": float(np.mean(shuf_env_tw_list)),
            "shuffled_r1_dev04_noref_mean": float(np.mean(shuf_r1_nr_list)),
            "shuffled_r1_dev04_twins_mean": float(np.mean(shuf_r1_tw_list)),
            "pooled_rand_veto_rate": float(pooled_rate),
            "rate_matched_rand_dev04_noref_mean": float(np.mean(rm_nr)),
            "rate_matched_rand_dev04_twins_mean": float(np.mean(rm_tw)),
            "rate_matched_rand_80_20_mean": float(0.80 * np.mean(rm_nr) + 0.20 * np.mean(rm_tw)),
            "real_minus_randveto_noref": float(real_nr - np.mean(rm_nr)),
            "real_minus_randveto_twins": float(real_tw - np.mean(rm_tw)),
            "real_minus_randveto_80_20": float((0.80 * real_nr + 0.20 * real_tw) - (0.80 * np.mean(rm_nr) + 0.20 * np.mean(rm_tw))),
        }
        p3_null_results[cname] = rec_null
        print(
            f"  {cname:36s} | real(NR={real_nr:+.4f}, TW={real_tw:+.4f}, 80/20={rec_null['real_80_20']:+.4f}, sel={sel_ratio:.2f}x) "
            f"| rand_veto(NR={rec_null['rate_matched_rand_dev04_noref_mean']:+.4f}, TW={rec_null['rate_matched_rand_dev04_twins_mean']:+.4f}, 80/20={rec_null['rate_matched_rand_80_20_mean']:+.4f}) "
            f"| shuf_r1(NR={rec_null['shuffled_r1_dev04_noref_mean']:+.4f}, TW={rec_null['shuffled_r1_dev04_twins_mean']:+.4f})"
        )

    top_candidates_audit = {}
    for extra_cn in (
        "A4B_dem_b2.0_s25_t95",
        "A4B_hr2_b2.0_s25_t95",
        "A4B_hr2_b2.0_s15_t95",
        "A4B_hr2_b2.0_s15_amb5_t95",
        "A4A_bs01_hr2_dsc2.0_sp0_t90",
        "A1_cut0.80",
    ):
        if extra_cn in grid_rr:
            det = _summarize_fixed_cfg(grid_rr[extra_cn], rr_base, masks, grid_stats[extra_cn])
            if extra_cn in p3_null_results:
                p3 = p3_null_results[extra_cn]
                det["p3_null"] = {
                    "veto_rate_noref": p3["veto_rates"]["noref"],
                    "veto_rate_twins": p3["veto_rates"]["twins"],
                    "selectivity": p3["selectivity_noref_over_twins"],
                    "rand_veto_noref": p3["rate_matched_rand_dev04_noref_mean"],
                    "rand_veto_twins": p3["rate_matched_rand_dev04_twins_mean"],
                    "shuf_r1_noref": p3["shuffled_r1_dev04_noref_mean"],
                    "shuf_r1_twins": p3["shuffled_r1_dev04_twins_mean"],
                }
            top_candidates_audit[extra_cn] = det

    report = {
        "schema_version": "w22b_eval_dev04_oof/v1",
        "baseline": "w18_0500_lse_fiora_v2",
        "baseline_parity_max_abs_diff": max_par,
        "casmi_files_read": 0,
        "n_configs_evaluated": len(grid_rr),
        "oof_standard": oof_standard,
        "oof_strict_zero_harm": oof_strict,
        "top_fixed_by_arm": top_fixed_by_arm,
        "top_candidates_audit": top_candidates_audit,
        "p3_null_controls": p3_null_results,
        "shortlist_for_boardsim": shortlist_for_boardsim,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "eval_dev04_oof.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} ({len(shortlist_for_boardsim)} shortlisted configs for boardsim_ac) in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
