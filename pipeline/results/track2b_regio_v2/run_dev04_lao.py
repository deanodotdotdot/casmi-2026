"""Standalone Wave 1 dev04 LAO Stage-1 + Live Stage-2 scoring harness for Track 2B (Regioisomer v2).

STRICT CASMI LOCK:
  - Evaluates ONLY dev folds 0-4 (`enveda_natural_products`, `timsbench_plant_standards`,
    `public_natural_products`, `gnps_timstof_stress`; `fold != "external_check"`, N=3,370).
  - Never reads `CASMI 2022 transfer` or `CASMI 2017`.
  - Writes intermediate caches ONLY to this worktree's `build/track2b_regio_v2/`.

Pipeline:
  1. Reconstructs exact `wave_d_s4` known-candidate rankings and frozen per-molecule anchors
     (`zscore_mean`, `combiner_v2`) from `build/dev04_cube` for Condition A (answer present) and
     Condition B (answer deleted BEFORE seeding/anchoring), for both `noref` and `twins` modes.
  2. Runs Stage-1 `regio_gen.generate_batch` (`K_seed=5`, `plain_ik14`, `max_candidates=1000`)
     with zero-leakage index exclusion:
       - Cond A: excludes ALL index keys for seed formulas + ALL known keys (including answer).
       - Cond B: excludes ALL index keys for seed formulas + remaining known keys MINUS deleted answer key(s).
  3. Runs Stage-1 `ens4_AB_ema` pre-filter (4 checkpoints, deduplicated across conditions/modes),
     applies frozen known `zscore_mean` anchors, buffers top `M_gen + 20`, runs LPT `resolve_exact_keys`,
     and retains up to `M_gen` strictly novel verified candidates per `(cond, mode, molecule_id)`.
  4. Runs LIVE Stage-2 `wave_d_s4` scoring on all unique `(dataset, molecule_id, smiles)` retained
     novel candidates (plus known-answer parity probes):
       - Routed timsTOF `GLACIER v2` (`s3_arm3_v2.pt` pos + `s3_neg_v2.pt` neg, `hybrid 0.5`)
       - Dual `FLARE` (`flare_v1_last.pt` `legacy` + `flare_v2_ema.pt` `formate_equal`)
       - `ICEBERG 2.1 timsTOF` backfill (`iceberg_timstof_inten_best.pt`, only where GLACIER is NaN)
       - Known-anchored `frag_v2` (`rules_v2=True, water=2, eps=0.2`)
       - Known-anchored `substructure ana` (`substructure=5, pool=top3, modes=pooled, eps=0.05`)
  5. Computes known-anchored `combiner_v2` pure zero-prior spectral score (`sp_plus_f`) for every
     retained novel candidate and saves `build/track2b_regio_v2/stage2_live_scores.parquet`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.flare import scorer as fl_scorer
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.iceberg import scorer as ice_scorer
from pipeline.isomer_rank import (
    analogue as A,
    analogue_term,
    combiner,
    contrastive,
    fragment_term,
    fragments as F,
    regio_stage as RS,
    score as rank_score,
    scorers,
    simulated,
    spectral_combiner_v2 as scv2,
    stage,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

EVAL_RUNS = INPUTS / "evaluation_runs"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
GLACIER_POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
GLACIER_NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"
FLARE_V1_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
ICEBERG_CKPT = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

RANKER_FILES: tuple[str, ...] = (
    "ranker_v2_v2_A_best_ema.pt",
    "ranker_v2_v2_B_best_ema.pt",
    "sim67.pt",
    "final30B.pt",
)
RANKER_COLS: tuple[str, ...] = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")

ANA_FORM = {"substructure": 5, "pool": "top3", "modes": "pooled"}
FRAG_EPS = 0.2
FRAG_WATER = 2
ANA_EPS = 0.05


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _adduct_tag(adduct: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in adduct).strip("_")


def build_known_state(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    *,
    cond: str,
) -> dict[str, dict[str, Any]]:
    """Build exact `wave_d_s4` known-candidate state per dataset for Condition A or B.

    For Condition B, rows with `is_answer == True` are removed BEFORE computing `zscore_mean`,
    `combiner_v2` anchors, and known rankings (zero leakage).
    """
    w_ship = combiner.resolve(judge.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    clean_cv2 = scv2.validate_config(cv2_cfg)

    dev_mids = set(molecules.loc[molecules["fold"].astype(str) != "external_check", "molecule_id"].astype(str))
    mol_meta = molecules.set_index(molecules["molecule_id"].astype(str))

    rk_full_parts = [channels["ranker_ens4"][col].to_numpy(np.float64) for col in RANKER_COLS]
    gl_full = channels["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)
    f1_full = channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(np.float64)
    f2_full = channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64)
    ic_full = channels["iceberg_backfill"]["iceberg_hybrid"].to_numpy(np.float64)

    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    is_ans_full = base["is_answer"].to_numpy(dtype=bool)

    state: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        mask = (ds_col == ds) & np.isin(mid_col, list(dev_mids))
        if cond == "B":
            mask = mask & (~is_ans_full)
        idx = np.flatnonzero(mask)
        sub = base.iloc[idx].reset_index(drop=True)
        mols = sorted(molecules.loc[(molecules["dataset"] == ds) & (molecules["fold"].astype(str) != "external_check"), "molecule_id"].astype(str).tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        frank = sub["formula_rank"].to_numpy(np.int64)
        fks = sub["formula_key"].to_numpy(np.uint64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        keys = sub["key"].astype(str).to_numpy()
        smis = sub["smiles"].astype(str).to_numpy()

        ds_parts = [p[idx] for p in rk_full_parts]
        rk = scorers.combine_checkpoint_cosines(ds_parts, mol_arr, mode="zscore_mean")
        rk_anc = RS.compute_known_zscore_anchors(ds_parts, mol_arr, n_mol)
        gl = gl_full[idx]
        f1 = f1_full[idx]
        f2 = f2_full[idx]
        ic = ic_full[idx]

        regimes = [str(mol_meta.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in clean_cv2["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk[short], nan=0.0)
            + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
            + (fla[short] if has_fla_ch else 0.0)
        )
        chan_dict: dict[str, np.ndarray] = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[short]
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
        sp_sl = new_sp if has_fla_ch else (fla[short] + new_sp)

        sp_plus_f = a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        sp_plus_f[short] = a_w * fllr[short] + sp_sl
        tot_base = prior + sp_plus_f

        # Build frozen combiner_v2 anchors for novel candidates (exact parity with regio_stage.build_combiner_v2_anchors)
        ch_names = list(clean_cv2["channels"])
        scales = clean_cv2["channel_scales"]
        corr = np.asarray(clean_cv2["channel_corr"], dtype=np.float64)
        k_ch = len(ch_names)
        s_mol = mol_arr[short]
        gl_bf_sl = scv2.prepare_glacier_with_backfill(
            gl[short], ic[short],
            backfill=clean_cv2["iceberg_backfill_into_glacier"],
            backfill_scale=clean_cv2["iceberg_backfill_scale"],
        )
        ch_raw = {
            "ranker": rk[short],
            "glacier": gl_bf_sl,
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
            "frag_loss_ana": fla[short],
        }
        z_mat = np.zeros((len(short), k_ch), dtype=np.float64)
        mol_has_mat = np.zeros((n_mol, k_ch), dtype=bool)
        min_by_mol = np.zeros((n_mol, k_ch), dtype=np.float64)
        for ci, ch in enumerate(ch_names):
            arr = ch_raw[ch]
            filled, mol_has = scv2.fill_channel_within_mol_min(arr, s_mol, n_mol)
            z_mat[:, ci] = filled / float(scales[ch])
            mol_has_mat[:, ci] = mol_has
            fin = np.isfinite(arr)
            min_v = np.full(n_mol, np.inf, dtype=np.float64)
            if fin.any():
                np.minimum.at(min_v, s_mol[fin], arr[fin])
            min_by_mol[:, ci] = np.where(mol_has, min_v, 0.0)
        w_by_mol = np.zeros((n_mol, k_ch), dtype=np.float64)
        renorm_by_mol = np.ones(n_mol, dtype=np.float64)
        for mi, r in enumerate(regimes):
            rw = clean_cv2["regime_weights"][r]
            for ci, ch in enumerate(ch_names):
                w_by_mol[mi, ci] = float(rw[ch])
            renorm_by_mol[mi] = float(clean_cv2["regime_renorm"][r])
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
        eff_w = w_act * eff_renorm[:, None]
        raw_new = np.einsum("ij,ij->i", z_mat, eff_w[s_mol], optimize=True)
        cnt = np.bincount(s_mol, minlength=n_mol)
        denom = np.maximum(cnt, 1).astype(np.float64)
        mean_base = np.bincount(s_mol, weights=np.nan_to_num(base_anchor, nan=0.0), minlength=n_mol) / denom
        mean_raw = np.bincount(s_mol, weights=raw_new, minlength=n_mol) / denom
        shift = mean_base - mean_raw if clean_cv2["preserve_shortlist_mean"] else np.zeros(n_mol, dtype=np.float64)

        cv2_anc = {
            "channels": ch_names,
            "scales": np.array([float(scales[ch]) for ch in ch_names], dtype=np.float64),
            "eff_w": eff_w,
            "mol_has": mol_has_mat,
            "min_by_mol": min_by_mol,
            "shift": shift,
            "has_fla_ch": has_fla_ch,
            "ice_bf": bool(clean_cv2["iceberg_backfill_into_glacier"]),
            "ice_scale": float(clean_cv2["iceberg_backfill_scale"]),
        }

        # Precompute exact wave_d_s4 ordering for noref and twins
        orders: dict[str, dict[str, Any]] = {}
        cut_v = np.where(e180_mask, 0.90, 0.70).astype(np.float64)
        for mode in ("noref", "twins"):
            lib_v = sub[f"lib_{mode}_hg"].to_numpy(np.float64)
            perm, prom = rank_score.order(mol_arr, np.nan_to_num(tot_base, nan=-1e9), frank, lib_v, cut_v)
            pm = mol_arr[perm]
            starts = np.searchsorted(pm, np.arange(n_mol))
            ends = np.r_[starts[1:], len(perm)]
            orders[mode] = {"perm": perm, "prom": prom, "starts": starts, "ends": ends, "lib": lib_v}

        # Per-molecule formula_llr / formula_rank lookup + known key sets
        fllr_by_mi_fk: dict[tuple[int, int], float] = {}
        frank_by_mi_fk: dict[tuple[int, int], int] = {}
        known_keys_by_mi: dict[int, set[str]] = {}
        for r_i in range(len(mol_arr)):
            mi = int(mol_arr[r_i])
            known_keys_by_mi.setdefault(mi, set()).add(keys[r_i])
            fk_v = int(fks[r_i])
            if (mi, fk_v) not in fllr_by_mi_fk:
                fllr_by_mi_fk[(mi, fk_v)] = float(fllr[r_i])
                frank_by_mi_fk[(mi, fk_v)] = int(frank[r_i])

        state[ds] = {
            "mols": mols,
            "mp": mp,
            "mol_arr": mol_arr,
            "n_mol": n_mol,
            "short": short,
            "in_shortlist": sub["in_shortlist"].to_numpy(dtype=bool),
            "prior": prior,
            "fllr": fllr,
            "frag_v2": frag,
            "loss_v2": loss,
            "ana": ana,
            "frank": frank,
            "fk": fks,
            "is_ans": is_ans,
            "keys": keys,
            "smiles": smis,
            "rk": rk,
            "gl": gl,
            "f1": f1,
            "f2": f2,
            "ic": ic,
            "sp_plus_f": sp_plus_f,
            "tot_base": tot_base,
            "rk_anc": rk_anc,
            "cv2_anc": cv2_anc,
            "orders": orders,
            "fllr_by_mi_fk": fllr_by_mi_fk,
            "frank_by_mi_fk": frank_by_mi_fk,
            "known_keys_by_mi": known_keys_by_mi,
            "weights": {"a": a_w, "b": b_w, "c": c_w, "f": f_w, "l": l_w, "an": an_w},
        }
    return state


def run_glacier_v2_dataset(
    ds: str,
    mols: list[str],
    mol_arr: np.ndarray,
    smiles_list: list[str],
    cache_root: Path,
    *,
    n_workers: int = 16,
    n_threads: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.time()
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    # Match dev04_cube glacier_v2 channel exactly (GNPS null-CE used 35ev; NP datasets used merge204060)
    eff_null_policy = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
    spectra, _ = simulated.query_spectra_routed(
        spec_p,
        mols,
        null_policy=eff_null_policy,
        merge_mode="bpi",
        energy_match=True,
        neg_mode="adduct_energy",
        neg_instrument="timsTOF",
        pos_mode="mh",
        neg_null_policy="35ev",
        ion_loss_mode="legacy",
    )
    has = np.zeros(len(mols), dtype=bool)
    has[list(spectra)] = True
    sel = np.flatnonzero(has[mol_arr])
    sel_mol = mol_arr[sel]
    sel_sm = np.array([smiles_list[i] for i in sel.tolist()], dtype=object)

    pos_need_by_e: dict[float, set[str]] = {}
    neg_need_by_key: dict[tuple[str, float, str], set[str]] = {}
    for m_code, s_val in zip(sel_mol.tolist(), sel_sm.tolist()):
        for entry in spectra[m_code]:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                neg_ad, neg_inst = entry[6], entry[7]
                for ev, _ in plan:
                    neg_need_by_key.setdefault((neg_ad, float(ev), neg_inst), set()).add(s_val)
            else:
                for ev, _ in plan:
                    pos_need_by_e.setdefault(float(ev), set()).add(s_val)

    # Read-only main stores + worktree cache
    pos_ro_root = INPUTS / "glacier_v2" / "simulations_pos"
    neg_ro_root = INPUTS / "glacier_v2" / "simulations_neg"

    pos_sims_by_energy: dict[float, dict] = {}
    if pos_need_by_e:
        pos_caches = {("[M+H]+", ev, "timsTOF"): cache_root / "pos" / f"e{int(round(ev))}" for ev in sorted(pos_need_by_e)}
        held_pos: dict[float, dict] = {}
        miss_pos_jobs: dict[tuple[str, float, str], list[str]] = {}
        for ev, ws in sorted(pos_need_by_e.items()):
            cdir = pos_caches[("[M+H]+", ev, "timsTOF")]
            rdirs = [d for d in (cdir, pos_ro_root / "timsTOF" / f"e{int(round(ev))}", pos_ro_root / f"e{int(round(ev))}") if d.is_dir()]
            held = simulated.store_lookup(rdirs, ws, adduct="[M+H]+", energy=ev, instrument="timsTOF", log=lambda *a: None) if rdirs else {}
            held_pos[ev] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_pos_jobs[("[M+H]+", ev, "timsTOF")] = miss
        made_pos: dict[tuple[str, float, str], dict] = {}
        if miss_pos_jobs:
            made_pos, _ = simulated.simulate_missing_multi(
                miss_pos_jobs, GLACIER_POS_CKPT, None,
                processes=n_workers, threads=n_threads,
                caches={k: pos_caches[k] for k in miss_pos_jobs},
                device="cpu", log=log,
            )
        for ev in sorted(pos_need_by_e):
            pos_sims_by_energy[ev] = {**held_pos[ev], **made_pos.get(("[M+H]+", ev, "timsTOF"), {})}

    neg_sims_by_key: dict[tuple[str, float, str], dict] = {}
    if neg_need_by_key:
        neg_caches = {(ad, ev, inst): cache_root / "neg" / _adduct_tag(ad) / f"e{int(round(ev))}" for (ad, ev, inst) in sorted(neg_need_by_key)}
        held_neg: dict[tuple[str, float, str], dict] = {}
        miss_neg_jobs: dict[tuple[str, float, str], list[str]] = {}
        for k, ws in sorted(neg_need_by_key.items()):
            ad, ev, inst = k
            cdir = neg_caches[k]
            rdirs = [d for d in (cdir, neg_ro_root / _adduct_tag(ad) / inst / f"e{int(round(ev))}") if d.is_dir()]
            held = simulated.store_lookup(rdirs, ws, adduct=ad, energy=ev, instrument=inst, log=lambda *a: None) if rdirs else {}
            held_neg[k] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_neg_jobs[k] = miss
        made_neg: dict[tuple[str, float, str], dict] = {}
        if miss_neg_jobs:
            made_neg, _ = simulated.simulate_missing_multi(
                miss_neg_jobs, GLACIER_NEG_CKPT, None,
                processes=n_workers, threads=n_threads,
                caches={k: neg_caches[k] for k in miss_neg_jobs},
                device="cpu", log=log,
            )
        for k in sorted(neg_need_by_key):
            neg_sims_by_key[k] = {**held_neg[k], **made_neg.get(k, {})}

    out = np.full(len(smiles_list), np.nan, dtype=np.float64)
    if len(sel) > 0:
        out[sel] = simulated.routed_cosines(
            sel_mol, sel_sm, spectra, pos_sims_by_energy, {},
            processes=min(28, os.cpu_count() or 1),
            metric="hybrid", metric_scope="all", entropy_weight=0.5,
            neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=None,
        )
    dt = round(time.time() - t0, 2)
    log(f"  GLACIER v2 ({ds}): scored {int(np.isfinite(out).sum()):,}/{len(out):,} rows in {dt}s")
    return out, {"seconds": dt, "n_scored": int(np.isfinite(out).sum())}


def score_anchored_frag_v2(
    ds: str,
    pk: dict[str, Any],
    gen_rows_by_mol: dict[str, list[tuple[str, int]]],
    *,
    check_parity: bool,
    processes: int = 28,
) -> tuple[dict[tuple[str, str], float], float]:
    t0 = time.time()
    sel_mols = sorted(gen_rows_by_mol.keys())
    if not sel_mols:
        return {}, 0.0
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    fspec = stage.read_spectra(spec_p, sel_mols, ranker_columns=True)
    f_off = fspec["off"]
    of_mol: dict[int, list[int]] = {}
    for i, m in enumerate(fspec["mol"]):
        of_mol.setdefault(int(m), []).append(i)

    sel_pk_mis = {pk["mp"][m]: m for m in sel_mols}
    known_rows_by_mid: dict[str, list[int]] = {}
    all_smis: set[str] = set()
    for r in np.flatnonzero(pk["in_shortlist"]):
        mi = int(pk["mol_arr"][r])
        if mi in sel_pk_mis:
            mid = sel_pk_mis[mi]
            known_rows_by_mid.setdefault(mid, []).append(int(r))
            all_smis.add(str(pk["smiles"][r]))
    for lst in gen_rows_by_mol.values():
        for smi, _ in lst:
            all_smis.add(smi)

    distinct = sorted(all_smis)
    structs_of = dict(zip(distinct, F.structures(distinct, processes=processes, rules_v2=True)))

    out_map: dict[tuple[str, str], float] = {}
    max_par_diff = 0.0
    for idx_m, mid in enumerate(sel_mols):
        raw_sp = [
            (fspec["mz"][f_off[i] : f_off[i + 1]], fspec["it"][f_off[i] : f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i])
            for i in of_mol.get(idx_m, [])
        ]
        sp_prep = fragment_term.prepared(raw_sp, rules_v2=True)
        k_rows = np.array(known_rows_by_mid.get(mid, []), dtype=np.int64)
        g_list = gen_rows_by_mol.get(mid, [])
        if not sp_prep or len(k_rows) == 0:
            for smi, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        k_smis = [str(pk["smiles"][r]) for r in k_rows.tolist()]
        k_fks = pk["fk"][k_rows]
        k_structs = [structs_of[s] for s in k_smis]
        k_valid = np.array([s is not None for s in k_structs], dtype=bool)
        if not k_valid.any():
            for smi, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        g_smis = [s for s, _ in g_list]
        g_fks = np.array([fk for _, fk in g_list], dtype=np.uint64)
        g_structs = [structs_of[s] for s in g_smis]
        g_valid = np.array([s is not None for s in g_structs], dtype=bool)

        n_k = len(k_structs)
        comb_structs = k_structs + g_structs
        k_frag = np.zeros(n_k, dtype=np.float64)
        g_frag = np.zeros(len(g_structs), dtype=np.float64)

        k_groups: dict[int, np.ndarray] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & k_valid)
            if len(v):
                k_groups[int(fk_u)] = v

        tables: dict = {}
        for sp, _ in sp_prep:
            E = F.explain(comb_structs, sp, tables, FRAG_WATER)
            E_k, E_g = E[:n_k], E[n_k:]
            logE_k = np.log(FRAG_EPS + E_k)
            logE_g = np.log(FRAG_EPS + E_g)
            log_ebar_by_fk: dict[int, np.ndarray] = {}
            for fk_u, v in k_groups.items():
                leb = np.log(FRAG_EPS + E_k[v].mean(axis=0))
                log_ebar_by_fk[fk_u] = leb
                if check_parity:
                    k_frag[v] += (logE_k[v] - leb) @ sp.w
            for gi in range(len(g_structs)):
                if not g_valid[gi]:
                    continue
                leb = log_ebar_by_fk.get(int(g_fks[gi]))
                if leb is not None:
                    g_frag[gi] += (logE_g[gi] - leb) @ sp.w

        g_frag /= len(sp_prep)
        if check_parity:
            k_frag /= len(sp_prep)
            max_par_diff = max(max_par_diff, float(np.max(np.abs(k_frag - pk["frag_v2"][k_rows]))))
        for gi, smi in enumerate(g_smis):
            out_map[(mid, smi)] = float(g_frag[gi])

    log(f"  frag_v2 ({ds}): {len(out_map):,} novel rows in {time.time() - t0:.1f}s (parity={max_par_diff:.2e})")
    return out_map, max_par_diff


def score_anchored_ana(
    ds: str,
    pk: dict[str, Any],
    gen_rows_by_mol: dict[str, list[tuple[str, str, int]]],
    *,
    ref: Reference,
    ref_index: A.AnalogueIndex,
    ana_structs: A.Structures,
    check_parity: bool,
    processes: int = 28,
) -> tuple[dict[tuple[str, str], float], float]:
    t0 = time.time()
    sel_mols = sorted(gen_rows_by_mol.keys())
    if not sel_mols:
        return {}, 0.0
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
    fspec = stage.read_spectra(spec_p, sel_mols, ranker_columns=True)
    f_off = fspec["off"]
    of_mol: dict[int, list[int]] = {}
    for i, m in enumerate(fspec["mol"]):
        of_mol.setdefault(int(m), []).append(i)

    a_hidden, _ = A.read_hide(hide_p, ref, molecules=set(sel_mols))

    def _q_of(idx_m: int):
        idx = of_mol.get(idx_m, [])
        return A.query_spectra({
            "ms2_mzs": [fspec["mz"][f_off[i] : f_off[i + 1]] for i in idx],
            "ms2_normalized_intensities": [fspec["it"][f_off[i] : f_off[i + 1]] for i in idx],
            "precursor_mz": [fspec["precursor"][i] for i in idx],
            "adduct": [fspec["adduct"][i] for i in idx],
        })

    found = ref_index.find({sel_mols[i]: _q_of(i) for i in range(len(sel_mols))}, a_hidden, processes=processes, by_polarity=False)

    sel_pk_mis = {pk["mp"][m]: m for m in sel_mols}
    known_rows_by_mid: dict[str, list[int]] = {}
    all_smis: set[str] = set()
    for r in np.flatnonzero(pk["in_shortlist"]):
        mi = int(pk["mol_arr"][r])
        if mi in sel_pk_mis:
            mid = sel_pk_mis[mi]
            known_rows_by_mid.setdefault(mid, []).append(int(r))
            all_smis.add(str(pk["smiles"][r]))
    for lst in gen_rows_by_mol.values():
        for smi, _, _ in lst:
            all_smis.add(smi)

    fp_of = {s: A.fingerprint(s) for s in all_smis}
    form = analogue_term.check_form(ANA_FORM)
    assert form is not None

    out_map: dict[tuple[str, str], float] = {}
    max_par_diff = 0.0
    for mid in sel_mols:
        an = found.get(mid, A.Analogues.empty())
        k_rows = np.array(known_rows_by_mid.get(mid, []), dtype=np.int64)
        g_list = gen_rows_by_mol.get(mid, [])
        if len(an) == 0 or len(k_rows) == 0:
            for smi, _, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        afp = ana_structs.of(an.key)[0]
        k_sub = min(form["substructure"], len(an))
        an_smiles = ana_structs.smiles_of(an.key[:k_sub]) if k_sub else []
        k_smis = [str(pk["smiles"][r]) for r in k_rows.tolist()]
        k_keys = np.array([str(pk["keys"][r]) for r in k_rows.tolist()], dtype=object)
        k_fks = pk["fk"][k_rows]
        g_smis = [s for s, _, _ in g_list]
        g_keys = np.array([ck for _, ck, _ in g_list], dtype=object)
        g_fks = np.array([fk for _, _, fk in g_list], dtype=np.uint64)

        n_k = len(k_smis)
        comb_smis = k_smis + g_smis
        comb_keys = np.concatenate([k_keys, g_keys]) if len(g_keys) else k_keys
        comb_fps = [fp_of[s] for s in comb_smis]
        comb_valid = np.array([f is not None for f in comb_fps], dtype=bool)
        if not comb_valid[:n_k].any():
            for smi in g_smis:
                out_map[(mid, smi)] = 0.0
            continue

        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in comb_fps])
        cand_mols = [analogue_term._mol(x) if v else None for x, v in zip(comb_smis, comb_valid)] if k_sub else [None] * len(comb_smis)
        sub = (
            analogue_term.substructure_relation(cand_mols, [analogue_term._mol(x) for x in list(an_smiles)[:k_sub]], an.shift[:k_sub])
            if k_sub
            else np.zeros((len(comb_smis), 0), dtype=bool)
        )
        K_all = analogue_term.form_K(form, cf, comb_keys, [(an, afp)], list(an.key[:k_sub]), sub)
        K_all[~comb_valid] = 0.0
        K_k, K_g = K_all[:n_k], K_all[n_k:]

        k_ana = np.zeros(n_k, dtype=np.float64)
        log_kbar_by_fk: dict[int, float] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & comb_valid[:n_k])
            if len(v):
                lkb = float(np.log(ANA_EPS + K_k[v].mean()))
                log_kbar_by_fk[int(fk_u)] = lkb
                if check_parity:
                    k_ana[v] = np.log(ANA_EPS + K_k[v]) - lkb
        if check_parity:
            max_par_diff = max(max_par_diff, float(np.max(np.abs(k_ana - pk["ana"][k_rows]))))
        for gi, smi in enumerate(g_smis):
            if not comb_valid[n_k + gi]:
                out_map[(mid, smi)] = 0.0
                continue
            lkb = log_kbar_by_fk.get(int(g_fks[gi]))
            out_map[(mid, smi)] = float(np.log(ANA_EPS + K_g[gi]) - lkb) if lkb is not None else 0.0

    log(f"  substructure ana ({ds}): {len(out_map):,} novel rows in {time.time() - t0:.1f}s (parity={max_par_diff:.2e})")
    return out_map, max_par_diff


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone dev04 LAO Stage-1 + Live Stage-2 scoring for Track 2B v2.")
    ap.add_argument("--k-seeds", type=int, default=5)
    ap.add_argument("--m-gen", type=int, default=15)
    ap.add_argument("--cap-per-mol", type=int, default=1000)
    ap.add_argument("--pf-route-weight", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--out-dir", type=Path, default=OUT / "track2b_regio_v2")
    ap.add_argument("--skip-stage1-if-cached", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ret_path = out_dir / "stage1_retained_pool.parquet"

    log("Loading dev04_cube (strictly dev folds 0-4, zero CASMI)...")
    cdir = DC.resolve_cube_dir(None)
    _, molecules, base, channels = DC.load_cube(cdir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill"])
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())
    truth = judge._load_truth_keys(DC.DEV_DATASETS, base=base)

    state_A = build_known_state(molecules, base, channels, cond="A")
    state_B = build_known_state(molecules, base, channels, cond="B")
    states = {"A": state_A, "B": state_B}

    # Verify Condition A bit-parity against frozen wave_d_s4 baseline in dev04_cube!
    manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    frozen_base = judge._load_frozen_baseline(cdir, manifest_raw, "wave_d_s4")
    assert frozen_base is not None
    fb_idx = frozen_base.set_index(frozen_base["molecule_id"].astype(str))
    for mode in ("noref", "twins"):
        max_rr_diff = 0.0
        for ds in DC.DEV_DATASETS:
            pk = state_A[ds]
            ord_m = pk["orders"][mode]
            perm, starts, ends = ord_m["perm"], ord_m["starts"], ord_m["ends"]
            for mi, mid in enumerate(pk["mols"]):
                a, b = int(starts[mi]), int(ends[mi])
                ans_k = truth.get(mid, set())
                rr_got = 0.0
                for k_i, r in enumerate(perm[a : min(b, a + 25)], start=1):
                    if pk["keys"][r] in ans_k:
                        rr_got = 1.0 / k_i
                        break
                rr_exp = float(fb_idx.at[mid, f"rr_{mode}"])
                if not math.isfinite(rr_exp):
                    rr_exp = 0.0
                max_rr_diff = max(max_rr_diff, abs(rr_got - rr_exp))
        log(f"  Parity check vs frozen wave_d_s4 ({mode}): max_rr_diff={max_rr_diff:.2e}")
        assert max_rr_diff < 1e-12, f"Condition A parity mismatch in {mode}: {max_rr_diff}"

    # ------------------------------------------------------------------ Stage-1 generation + ens4 prefilter + exact key verify
    if args.skip_stage1_if_cached and ret_path.is_file():
        log(f"Loading cached Stage-1 retained pool from {ret_path}...")
        ret_df = pd.read_parquet(ret_path)
    else:
        log(f"Stage-1: collecting Top-{args.k_seeds} seeds across all 3,370 dev04 molecules (Cond A/B x noref/twins)...")
        # Deduplicate identical seed lists + exclude sets per molecule!
        seed_fks_needed: set[int] = set()
        # task_key -> (ds, mid, seeds, excl_type)
        # excl_type: "A" excludes all index keys + known keys; "B" excludes all index keys + remaining known keys MINUS truth[mid]
        unique_jobs: dict[tuple[str, str, str, tuple[tuple[str, int], ...]], tuple[list[RG.SeedCandidate], set[str]]] = {}
        # Map (cond, mode, ds, mid) -> job_key
        cm_to_job: dict[tuple[str, str, str, str], tuple[str, str, str, tuple[tuple[str, int], ...]]] = {}

        for cond in ("A", "B"):
            for mode in ("noref", "twins"):
                for ds in DC.DEV_DATASETS:
                    pk = states[cond][ds]
                    ord_m = pk["orders"][mode]
                    perm, starts, ends = ord_m["perm"], ord_m["starts"], ord_m["ends"]
                    for mi, mid in enumerate(pk["mols"]):
                        a, b = int(starts[mi]), int(ends[mi])
                        if b <= a:
                            continue
                        top_rows = perm[a : min(b, a + args.k_seeds)]
                        sd_list = [
                            RG.SeedCandidate(
                                smiles=str(pk["smiles"][r]),
                                formula_key=int(pk["fk"][r]),
                                rank=j + 1,
                                score=float(pk["tot_base"][r]),
                                key=str(pk["keys"][r]),
                            )
                            for j, r in enumerate(top_rows.tolist())
                        ]
                        sig = tuple((s.smiles, int(s.formula_key)) for s in sd_list)
                        jkey = (cond, ds, mid, sig)
                        cm_to_job[(cond, mode, ds, mid)] = jkey
                        if jkey not in unique_jobs:
                            excl_base = set(pk["known_keys_by_mi"].get(mi, set()))
                            unique_jobs[jkey] = (sd_list, excl_base)
                            for s in sd_list:
                                seed_fks_needed.add(int(s.formula_key))

        log(f"  Deduplicated {len(cm_to_job):,} (cond,mode,mol) slots into {len(unique_jobs):,} unique Stage-1 generation jobs.")
        t_idx = time.time()
        idx_obj = Index(INDEX_DIR)
        idx_keys_by_fk: dict[int, frozenset[str]] = {}
        for fk in sorted(seed_fks_needed):
            a, b = idx_obj.span(fk)
            idx_keys_by_fk[fk] = frozenset(idx_obj.table.slice(a, b - a).column("key").to_pylist()) if b > a else frozenset()
        log(f"  Loaded index exclusion keys for {len(idx_keys_by_fk):,} unique seed formulas in {time.time() - t_idx:.1f}s.")

        job_keys_list = sorted(unique_jobs.keys())
        excl_by_jkey: dict[Any, frozenset[str]] = {}
        batch_items: list[tuple[str, list[RG.SeedCandidate], frozenset[str]]] = []
        jid_to_jkey: dict[str, Any] = {}
        for idx_j, jkey in enumerate(job_keys_list):
            cond, ds, mid, _ = jkey
            sd_list, excl_base = unique_jobs[jkey]
            excl_s = set(excl_base)
            for s in sd_list:
                excl_s.update(idx_keys_by_fk.get(int(s.formula_key), frozenset()))
            if cond == "B":
                # Zero-leakage Condition B: allow the deleted true answer key(s) to be generated
                excl_s.difference_update(truth.get(mid, set()))
            excl_f = frozenset(excl_s)
            excl_by_jkey[jkey] = excl_f
            jid = f"j{idx_j:06d}"
            jid_to_jkey[jid] = jkey
            batch_items.append((jid, sd_list, excl_f))

        t_gen = time.time()
        raw_pools_by_jid = RG.generate_batch(
            batch_items,
            key_mode="plain_ik14",
            max_candidates=args.cap_per_mol,
            processes=args.workers,
        )
        raw_pools = {jid_to_jkey[jid]: cands for jid, cands in raw_pools_by_jid.items()}
        n_s1 = sum(len(v) for v in raw_pools.values())
        log(f"  Stage-1 generation complete: {n_s1:,} raw candidates across {len(raw_pools):,} jobs in {time.time() - t_gen:.1f}s.")

        # Score all unique (ds, mid, smiles) from Stage-1 with the 4 ens4_AB_ema checkpoints once per dataset!
        t_rk = time.time()
        rankers = [contrastive.Ranker(RANKER_DIR / fn, threads=args.workers, log=lambda *a: None) for fn in RANKER_FILES]
        s1_parts_map: dict[tuple[str, str, str], tuple[float, float, float, float]] = {}
        for ds in DC.DEV_DATASETS:
            pairs_ds: set[tuple[str, str]] = set()
            for jkey, cands in raw_pools.items():
                if jkey[1] != ds:
                    continue
                mid = jkey[2]
                for c in cands:
                    pairs_ds.add((mid, c.smiles))
            if not pairs_ds:
                continue
            pairs_sorted = sorted(pairs_ds)
            mols_ds = sorted({m for m, _ in pairs_sorted})
            mp_ds = {m: i for i, m in enumerate(mols_ds)}
            uniq_smis = sorted({s for _, s in pairs_sorted})
            sm_to_ki = {s: i for i, s in enumerate(uniq_smis)}
            g_mol = np.array([mp_ds[m] for m, _ in pairs_sorted], dtype=np.int64)
            g_ki = np.array([sm_to_ki[s] for _, s in pairs_sorted], dtype=np.int64)
            spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            r_spec = stage.read_spectra(spec_p, mols_ds, ranker_columns=True)
            res_list = contrastive.cosines_of_several(
                rankers, g_mol, g_ki, lambda codes: [uniq_smis[int(c)] for c in codes],
                r_spec, len(mols_ds), None, processes=args.workers, log=lambda *a: None, pooling=scorers.POOLING_BEFORE,
            )
            p0, p1, p2, p3 = [np.asarray(x["cosine"], dtype=np.float64) for x in res_list]
            for idx_p, (mid, smi) in enumerate(pairs_sorted):
                s1_parts_map[(ds, mid, smi)] = (float(p0[idx_p]), float(p1[idx_p]), float(p2[idx_p]), float(p3[idx_p]))
            log(f"  ens4 pre-filter ({ds}): scored {len(pairs_sorted):,} unique (mol,smiles) pairs.")
        del rankers
        log(f"  Stage-1 ens4 pre-filter finished in {time.time() - t_rk:.1f}s.")

        # Apply frozen known zscore_mean anchor per job, buffer top (M_gen + 20), and verify exact keys in ONE LPT pass
        t_vk = time.time()
        buf_limit = args.m_gen + RS.VERIFY_BUFFER_EXTRA
        buf_by_jkey: dict[Any, list[tuple[RG.RegioCandidate, float]]] = {}
        all_verify_pairs: list[tuple[str, int]] = []
        for jkey, cands in raw_pools.items():
            if not cands:
                continue
            cond, ds, mid, _ = jkey
            pk = states[cond][ds]
            mi = pk["mp"][mid]
            n_c = len(cands)
            parts_arr = [np.empty(n_c, dtype=np.float64) for _ in range(4)]
            for ci, c in enumerate(cands):
                v0, v1, v2, v3 = s1_parts_map[(ds, mid, c.smiles)]
                parts_arr[0][ci], parts_arr[1][ci], parts_arr[2][ci], parts_arr[3][ci] = v0, v1, v2, v3
            rk_z = RS.apply_anchored_zscore(parts_arr, np.full(n_c, mi, dtype=np.int64), pk["rk_anc"])
            scored_items = [
                (float(rk_z[ci]) + args.pf_route_weight * math.log1p(int(c.n_routes)), int(c.n_routes), -int(c.min_seed_rank), c.smiles, c, float(rk_z[ci]))
                for ci, c in enumerate(cands)
            ]
            scored_items.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
            top_buf = [(x[4], x[5]) for x in scored_items[:buf_limit]]
            buf_by_jkey[jkey] = top_buf
            for c, _ in top_buf:
                all_verify_pairs.append((c.smiles, int(c.formula_key)))

        key_map = RG.resolve_exact_keys(all_verify_pairs, workers=args.workers)
        log(f"  LPT exact key verification: {len(set(all_verify_pairs)):,} unique (smiles,fk) verified in {time.time() - t_vk:.1f}s.")

        # Retain top M_gen strictly novel candidates per job, then expand back to (cond, mode, ds, mid)
        ret_by_jkey: dict[Any, list[dict[str, Any]]] = {}
        for jkey, buf in buf_by_jkey.items():
            excl_f = excl_by_jkey[jkey]
            seen_ck: set[str] = set()
            seen_sm: set[str] = set()
            out_j: list[dict[str, Any]] = []
            for c, rk_v in buf:
                ck = key_map.get((c.smiles, int(c.formula_key)))
                if ck is None or ck in excl_f or ck in seen_ck or c.smiles in seen_sm:
                    continue
                seen_ck.add(ck)
                seen_sm.add(c.smiles)
                out_j.append({
                    "s1_rank": len(out_j) + 1,
                    "smiles": c.smiles,
                    "key": ck,
                    "formula_key": int(c.formula_key),
                    "n_routes": int(c.n_routes),
                    "min_seed_rank": int(c.min_seed_rank),
                    "families": "|".join(c.families),
                    "rk_z": float(rk_v),
                })
                if len(out_j) >= args.m_gen:
                    break
            ret_by_jkey[jkey] = out_j

        ret_rows: list[dict[str, Any]] = []
        for (cond, mode, ds, mid), jkey in cm_to_job.items():
            for rec in ret_by_jkey.get(jkey, []):
                ret_rows.append({"cond": cond, "mode": mode, "dataset": ds, "molecule_id": mid, **rec})
        ret_df = pd.DataFrame(ret_rows)
        ret_df.to_parquet(ret_path, index=False)
        log(f"  Saved Stage-1 retained pool: {len(ret_df):,} rows to {ret_path}.")

        # Print quick Cond B Stage-1 retention recall summary
        b_nr = ret_df[(ret_df["cond"] == "B") & (ret_df["mode"] == "noref")]
        hit_mids = {mid for mid, k in zip(b_nr["molecule_id"], b_nr["key"]) if k in truth.get(mid, set())}
        for ds in DC.DEV_DATASETS:
            ds_mids = state_B[ds]["mols"]
            nh = sum(1 for m in ds_mids if m in hit_mids)
            log(f"  Cond B Stage-1 retained Hit@{args.m_gen} ({ds}): {nh}/{len(ds_mids)} ({100.0 * nh / max(1, len(ds_mids)):.1f}%)")

    # ------------------------------------------------------------------ Stage-2 Live Neural + Evidence Scoring
    uniq_df = ret_df[["dataset", "molecule_id", "smiles"]].drop_duplicates().sort_values(["dataset", "molecule_id", "smiles"]).reset_index(drop=True)
    log(f"\nStage-2: unique (dataset, molecule_id, smiles) pairs for live neural scoring: {len(uniq_df):,} ({uniq_df['smiles'].nunique():,} unique SMILES)")

    # Known-answer parity probes (up to 15 per dataset including pos_na_k)
    probe_rows = []
    for ds in DC.DEV_DATASETS:
        pk = state_A[ds]
        mol_meta_ds = molecules.set_index(molecules["molecule_id"].astype(str))
        added_reg, added_nak = 0, 0
        for r in np.flatnonzero(pk["is_ans"] & pk["in_shortlist"]):
            mi = int(pk["mol_arr"][r])
            mid = pk["mols"][mi]
            reg = str(mol_meta_ds.at[mid, "regime"])
            if reg == "pos_na_k" and added_nak < 5:
                probe_rows.append((ds, mid, str(pk["smiles"][r]), float(pk["gl"][r]), float(pk["f1"][r]), float(pk["f2"][r]), float(pk["ic"][r])))
                added_nak += 1
            elif added_reg < 10:
                probe_rows.append((ds, mid, str(pk["smiles"][r]), float(pk["gl"][r]), float(pk["f1"][r]), float(pk["f2"][r]), float(pk["ic"][r])))
                added_reg += 1
    probe_df = pd.DataFrame(probe_rows, columns=["dataset", "molecule_id", "smiles", "c_g2", "c_f1", "c_f2", "c_ic"])

    all_score_df = pd.concat([uniq_df, probe_df[["dataset", "molecule_id", "smiles"]]], ignore_index=True).drop_duplicates().sort_values(["dataset", "molecule_id", "smiles"]).reset_index(drop=True)

    cache_root = out_dir / "live_sim_cache"
    neural_parts: list[pd.DataFrame] = []
    timing: dict[str, Any] = {}

    for ds in DC.DEV_DATASETS:
        sub = all_score_df[all_score_df["dataset"] == ds].copy().reset_index(drop=True)
        if len(sub) == 0:
            continue
        ds_neural_cache = out_dir / f"neural_{ds}.parquet"
        if ds_neural_cache.is_file():
            cached_sub = pd.read_parquet(ds_neural_cache)
            if len(cached_sub) == len(sub):
                log(f"Loaded cached neural scores for {ds}: {len(cached_sub):,} pairs from {ds_neural_cache}")
                neural_parts.append(cached_sub)
                continue
        mols = sorted(sub["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].map(mp).to_numpy(np.int64)
        smis = sub["smiles"].tolist()
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols, ranker_columns=True)

        log(f"\n=== Live Neural Scoring for {ds}: {len(sub):,} pairs across {len(mols):,} molecules ===")
        g2_vals, g2_info = run_glacier_v2_dataset(ds, mols, mol_arr, smis, cache_root / "glacier_v2", n_workers=16, n_threads=2)

        t_fl = time.time()
        fl_multi = fl_scorer.score_shortlist_multi(
            [FLARE_V1_CKPT, FLARE_V2_CKPT],
            mol_arr,
            np.arange(len(sub), dtype=np.int64),
            smis,
            spec,
            len(mols),
            adduct_weights_tables=["legacy", "formate_equal"],
            pooling="weighted-mean",
            device="cpu",
            threads=16,
            processes=args.workers,
            log=log,
        )
        f1_vals = fl_multi[0]["flare_score"]
        f2_vals = fl_multi[1]["flare_score"]
        dt_fl = round(time.time() - t_fl, 2)
        log(f"  FLARE v1+v2 ({ds}): scored {len(sub):,} pairs in {dt_fl}s")

        t_ic = time.time()
        ic_vals, ic_info = ice_scorer.score_shortlist(
            ICEBERG_CKPT, spec_p, mols, mol_arr, np.arange(len(sub), dtype=np.int64), smis,
            mode="backfill", glacier_scores=g2_vals,
            instrument="timsTOF", metric="hybrid", entropy_weight=0.5,
            energy_match=True, null_energy="merge204060", max_nodes=100,
            simulations=[INPUTS / "iceberg_timstof" / "simulations"],
            cache=cache_root / "iceberg",
            device="cpu", processes=args.workers, log=log,
        )
        dt_ic = round(time.time() - t_ic, 2)
        log(f"  ICEBERG backfill ({ds}): scored {ic_info.get('rows_scored', 0):,} rows in {dt_ic}s")

        sub["g2_hybrid"] = g2_vals
        sub["flare_v1"] = f1_vals
        sub["flare_v2"] = f2_vals
        sub["iceberg_hybrid"] = ic_vals
        sub.to_parquet(ds_neural_cache, index=False)
        neural_parts.append(sub)
        timing[ds] = {"glacier_v2": g2_info, "flare_v1_v2_s": dt_fl, "iceberg_s": dt_ic, "iceberg_rows": ic_info.get("rows_scored", 0)}

    neural_df = pd.concat(neural_parts, ignore_index=True)

    # Verify live neural parity on known-answer probes
    merged_p = probe_df.merge(neural_df, on=["dataset", "molecule_id", "smiles"], how="left")
    parity_neural: dict[str, Any] = {}
    for col_live, col_cache, name in (
        ("g2_hybrid", "c_g2", "glacier_v2"),
        ("flare_v1", "c_f1", "flare_v1"),
        ("flare_v2", "c_f2", "flare_v2"),
        ("iceberg_hybrid", "c_ic", "iceberg_backfill"),
    ):
        ok = np.isfinite(merged_p[col_live]) & np.isfinite(merged_p[col_cache])
        n_ok = int(ok.sum())
        max_d = float(np.max(np.abs(merged_p.loc[ok, col_live] - merged_p.loc[ok, col_cache]))) if n_ok > 0 else 0.0
        parity_neural[name] = {"n_compared": n_ok, "max_abs_diff": round(max_d, 6)}
        log(f"  Live parity [{name:16s}]: n={n_ok:2d}, max_abs_diff={max_d:.6f}")
        if name != "iceberg_backfill":
            assert max_d < 5e-3, f"Live parity mismatch for {name}: {max_d}"

    # Known-anchored frag_v2 & substructure ana (separately for Cond A and Cond B!)
    log("\n=== Computing Known-Anchored frag_v2 & substructure ana (Cond A & Cond B) ===")
    ref = Reference(REFERENCE_DIR)
    ref_index = A.AnalogueIndex(ref, log=log)
    ana_structs = A.Structures()

    frag_maps: dict[str, dict[tuple[str, str], float]] = {"A": {}, "B": {}}
    ana_maps: dict[str, dict[tuple[str, str], float]] = {"A": {}, "B": {}}
    parity_ev: dict[str, float] = {}

    for cond in ("A", "B"):
        sub_c = ret_df[ret_df["cond"] == cond]
        for ds in DC.DEV_DATASETS:
            sub_cd = sub_c[sub_c["dataset"] == ds].drop_duplicates(["molecule_id", "smiles"])
            if len(sub_cd) == 0:
                continue
            gen_frag_by_mol: dict[str, list[tuple[str, int]]] = {}
            gen_ana_by_mol: dict[str, list[tuple[str, str, int]]] = {}
            for mid, smi, ck, fk in zip(
                sub_cd["molecule_id"].tolist(),
                sub_cd["smiles"].tolist(),
                sub_cd["key"].tolist(),
                sub_cd["formula_key"].tolist(),
            ):
                gen_frag_by_mol.setdefault(mid, []).append((smi, int(fk)))
                gen_ana_by_mol.setdefault(mid, []).append((smi, str(ck), int(fk)))

            fm, f_diff = score_anchored_frag_v2(ds, states[cond][ds], gen_frag_by_mol, check_parity=(cond == "A"), processes=args.workers)
            frag_maps[cond].update(fm)
            am, a_diff = score_anchored_ana(
                ds, states[cond][ds], gen_ana_by_mol,
                ref=ref, ref_index=ref_index, ana_structs=ana_structs,
                check_parity=(cond == "A"), processes=args.workers,
            )
            ana_maps[cond].update(am)
            if cond == "A":
                parity_ev[f"frag_v2_{ds}"] = round(f_diff, 7)
                parity_ev[f"ana_{ds}"] = round(a_diff, 7)
                assert f_diff < 1e-4, f"frag_v2 parity mismatch on {ds}: {f_diff}"
                assert a_diff < 1e-4, f"ana parity mismatch on {ds}: {a_diff}"

    # Merge live scores onto ret_df and compute known-anchored combiner_v2 pure zero-prior spectral score (sp_plus_f)
    scored_df = ret_df.merge(neural_df, on=["dataset", "molecule_id", "smiles"], how="left")
    scored_df["frag_v2"] = [
        frag_maps[c].get((m, s), 0.0)
        for c, m, s in zip(scored_df["cond"].tolist(), scored_df["molecule_id"].tolist(), scored_df["smiles"].tolist())
    ]
    scored_df["ana"] = [
        ana_maps[c].get((m, s), 0.0)
        for c, m, s in zip(scored_df["cond"].tolist(), scored_df["molecule_id"].tolist(), scored_df["smiles"].tolist())
    ]

    sp_plus_f_col = np.zeros(len(scored_df), dtype=np.float64)
    formula_col = np.zeros(len(scored_df), dtype=np.float64)
    frank_col = np.ones(len(scored_df), dtype=np.int32)
    for (cond, ds), grp in scored_df.groupby(["cond", "dataset"], sort=False):
        pk = states[str(cond)][str(ds)]
        w = pk["weights"]
        g_idx = grp.index.to_numpy(np.int64)
        g_mol = np.array([pk["mp"][m] for m in grp["molecule_id"].tolist()], dtype=np.int64)
        g_fk = grp["formula_key"].to_numpy(np.uint64)
        fllr_g = np.array([pk["fllr_by_mi_fk"].get((int(mi), int(fk)), 0.0) for mi, fk in zip(g_mol.tolist(), g_fk.tolist())], dtype=np.float64)
        frank_g = np.array([pk["frank_by_mi_fk"].get((int(mi), int(fk)), 1) for mi, fk in zip(g_mol.tolist(), g_fk.tolist())], dtype=np.int32)
        fla_g = w["f"] * grp["frag_v2"].to_numpy(np.float64) + w["an"] * grp["ana"].to_numpy(np.float64)
        sp_comb = RS.score_novel_combiner_v2(
            gen_mol=g_mol,
            rk_z=grp["rk_z"].to_numpy(np.float64),
            gl_raw=grp["g2_hybrid"].to_numpy(np.float64),
            fl1=grp["flare_v1"].to_numpy(np.float64),
            fl2=grp["flare_v2"].to_numpy(np.float64),
            ice=grp["iceberg_hybrid"].to_numpy(np.float64),
            frag_loss_ana=fla_g,
            anc=pk["cv2_anc"],
        )
        sp_full = sp_comb + (0.0 if pk["cv2_anc"]["has_fla_ch"] else fla_g)
        f_term = w["a"] * fllr_g
        sp_plus_f_col[g_idx] = f_term + sp_full
        formula_col[g_idx] = f_term
        frank_col[g_idx] = frank_g

    scored_df["formula"] = formula_col
    scored_df["formula_rank"] = frank_col
    scored_df["sp_plus_f"] = sp_plus_f_col

    out_pq = out_dir / "stage2_live_scores.parquet"
    scored_df.to_parquet(out_pq, index=False)
    meta_out = {
        "strict_casmi_lock": True,
        "k_seeds": args.k_seeds,
        "m_gen": args.m_gen,
        "n_scored_rows": int(len(scored_df)),
        "n_unique_pairs": int(len(uniq_df)),
        "parity_neural": parity_neural,
        "parity_evidence_condA": parity_ev,
        "timing": timing,
        "elapsed_total_s": round(time.time() - t_start, 2),
    }
    (out_dir / "stage2_live_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    log(f"\nALL LIVE DEV04 STAGE-1 & STAGE-2 SCORING COMPLETE in {meta_out['elapsed_total_s']}s -> {out_pq}")


if __name__ == "__main__":
    main()
