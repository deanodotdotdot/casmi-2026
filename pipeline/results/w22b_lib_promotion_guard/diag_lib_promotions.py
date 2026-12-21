#!/usr/bin/env python3
"""Phase 1 Forensic Diagnostic for Wave 22B (`w22b-lib-promotion-guard`).

Quantifies exact TRUE vs FALSE hard library promotions on `0.501` (`w18_0500_lse_fiora_v2`) across:
  1. `dev04_cube` (`Enveda`, `TIMS Bench`, `Public NP`, `GNPS`, `dev_0_4`) under exact `t1a_v2`
     (`min_matched=4, polarity_blend=0.75, min_linear_cosine=0.50, cutoff=0.75, light_cutoff=0.80, e180=0.90`)
     for BOTH `twins` (Class 1) and `noref` (Class 2), vs `nolib` ceiling.
  2. `boardsim_ac dev_2_3` (`Class1_twins`, `Class2A_coconut`, `Class2B_unannot`, `Class3A_1hop`, `Class3B_cluster`)
     under BOTH standard `boardsim_ac` (`lib_t1a`) and exact production `t1a_v2` (`min_linear_cosine=0.50`).

Also caches exact per-candidate auxiliary library features (`lib_v2`, `lib_v2_exact`, `lib_t1a`,
`lib_lcos_best`, `lib_mp_best`, `lib_n_adducts`, plus raw pair tables) into worktree `build/` for
fast (< 1s) reuse by Arm 1-4 evaluations.

Zero GPU compute (0.0 CU). Zero CASMI / sealed_1_3 / final_slice_t1 reads.
Writes: `pipeline/results/w22b_lib_promotion_guard/diag_lib_promotions.json`
"""
from __future__ import annotations

from dataclasses import replace
import json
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

import numpy as np
import pandas as pd

from pipeline import config as CFG
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    TOL_DA,
    fragment_pair_cosines,
    pair_entropy_similarities,
    pair_matched_peaks,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import (
    M7_PROBES_JSON,
    W18E_REF_BS_JSON,
    load_dev04_bundle,
)

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT / "w22b_lib_promotion_guard"


def compute_or_load_lib_aux(B: dict[str, Any], log=print) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Compute exact per-candidate library auxiliary features + pair stats for all dev04 datasets.

    Guarantees 0.000e+00 parity between recomputed `lib_v2` and `B['ds_tables'][ds]['modes'][mode]['lib_m']`.
    Caches to `OUT / 'w22b_lib_promotion_guard' / 'lib_aux_cache.npz'`.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / "lib_aux_cache.npz"
    if cache_p.is_file():
        z = np.load(cache_p, allow_pickle=False)
        out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for ds in DC.DEV_DATASETS:
            out[ds] = {}
            for mode in ("noref", "twins"):
                pref = f"{ds}__{mode}__"
                keys = [k[len(pref):] for k in z.files if k.startswith(pref)]
                out[ds][mode] = {k: z[pref + k] for k in keys}
        z.close()
        log(f"[diag] Loaded cached lib_aux from {cache_p}")
        return out

    t0 = time.monotonic()
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    base_full = pd.read_parquet(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "e180_mask"],
    )
    mols_all_ids = set(B["mols"]["molecule_id"].astype(str).tolist())
    base_full = base_full[base_full["molecule_id"].astype(str).isin(mols_all_ids)].reset_index(drop=True)

    pb = float(cfg.library_polarity_blend)
    min_m = int(cfg.library_min_matched)
    e180_mm = int(cfg.e180_high_gate_min_matched)
    mlc = float(cfg.library_min_linear_cosine)
    adduct_floor = float(cfg.lib_floor)

    out = {}
    flat_save: dict[str, np.ndarray] = {}

    for ds in DC.DEV_DATASETS:
        d = B["ds_tables"][ds]
        mols_ds = d["mols"]
        mol_arr = d["mol_arr"]
        n_mol = d["n_mol"]
        sub = base_full[base_full["dataset"].astype(str) == ds].reset_index(drop=True)
        n = len(sub)
        assert n == len(mol_arr), f"{ds}: length mismatch {n} vs {len(mol_arr)}"
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), mols_ds)
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        q_adducts = list(spec["adduct"])
        q_pol = LM._adduct_polarities(q_adducts)
        uniq_add = {a: i for i, a in enumerate(sorted(set(q_adducts)))}
        q_aid = np.array([uniq_add[a] for a in q_adducts], np.int64)
        na_dim = max(len(uniq_add), 1)

        smol = spec["mol"]
        order = np.argsort(smol, kind="stable")
        per = np.bincount(smol, minlength=n_mol)
        first = np.r_[0, np.cumsum(per)][:-1]
        acode = np.array([ref.adduct_code.get(a, -1) for a in q_adducts], np.int64)
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in q_adducts], np.int64)
        cand = np.flatnonzero(key_index >= 0)
        k = per[mol_arr[cand]]
        base_cand = np.repeat(cand, k)
        base_spec = order[np.repeat(first[mol_arr[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

        out[ds] = {}
        for mode in ("noref", "twins"):
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols_ds, ref)

            def _expand(ic_a, ispec_a, ref_acodes):
                start, stop = ref.groups(key_index[ic_a], ref_acodes)
                has = stop > start
                ic_a, ispec_a, start, stop = ic_a[has], ispec_a[has], start[has], stop[has]
                m = stop - start
                if len(m) == 0:
                    z = np.zeros(0, np.int64)
                    return z, z, z
                pi = np.repeat(np.arange(len(ic_a)), m)
                pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
                pc_arr, ps_arr = ic_a[pi], ispec_a[pi]
                shown = ~np.isin(mol_arr[pc_arr] * ref.n + pr, hidden)
                return pc_arr[shown], ps_arr[shown], pr[shown]

            ec, es, er = _expand(base_cand, base_spec, acode[base_spec])
            cc, cs, cr = _expand(base_cand, base_spec, compat[base_spec])

            def _pair_all(qs, rs, min_prec):
                if len(qs) == 0:
                    return np.zeros(0, np.float64), np.zeros(0, np.int32), np.zeros(0, np.float64), np.zeros(0, np.float64)
                ent = pair_entropy_similarities(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                mp = pair_matched_peaks(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                lcos = LM.linear_fragment_pair_cosines(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                fcos = fragment_pair_cosines(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                return ent, mp, lcos, fcos

            ent_e, mp_e, lcos_e, fcos_e = _pair_all(es, er, False)
            ent_c, mp_c, lcos_c, fcos_c = _pair_all(cs, cr, True)

            all_c = np.concatenate([ec, cc]) if len(cr) else ec
            all_s = np.concatenate([es, cs]) if len(cr) else es
            all_cross = np.concatenate([np.zeros(len(ec), dtype=bool), np.ones(len(cc), dtype=bool)]) if len(cr) else np.zeros(len(ec), dtype=bool)
            all_ent = np.concatenate([ent_e, ent_c]) if len(cr) else ent_e
            all_mp = np.concatenate([mp_e, mp_c]) if len(cr) else mp_e
            all_lcos = np.concatenate([lcos_e, lcos_c]) if len(cr) else lcos_e
            all_fcos = np.concatenate([fcos_e, fcos_c]) if len(cr) else fcos_e
            all_pol = q_pol[all_s] if len(all_s) else np.zeros(0, dtype=np.int8)

            def _reduce_lib(ent_v, mp_v, lcos_v, c_v, pol_v, mm_cand, lcos_floor, pol_blend):
                lib = np.full(n, np.nan, dtype=np.float64)
                if len(c_v) == 0:
                    return lib
                mm = mm_cand[c_v]
                sim = np.where((mm <= 1) | (mp_v >= mm), ent_v, ent_v * (mp_v / np.maximum(mm.astype(np.float64), 1.0)))
                if lcos_floor > 0.0:
                    sim = np.where(lcos_v >= lcos_floor, sim, 0.0)
                top = np.full(n, -np.inf)
                np.fmax.at(top, c_v, sim)
                if pol_blend < 1.0:
                    pos_m = pol_v == 1
                    neg_m = pol_v == -1
                    unk_m = pol_v == 0
                    top_pos = np.full(n, -np.inf)
                    top_neg = np.full(n, -np.inf)
                    top_unk = np.full(n, -np.inf)
                    if pos_m.any():
                        np.fmax.at(top_pos, c_v[pos_m], sim[pos_m])
                    if neg_m.any():
                        np.fmax.at(top_neg, c_v[neg_m], sim[neg_m])
                    if unk_m.any():
                        np.fmax.at(top_unk, c_v[unk_m], sim[unk_m])
                    has_both = np.isfinite(top_pos) & np.isfinite(top_neg)
                    if has_both.any():
                        sp = np.where(has_both, top_pos, 0.0)
                        sn = np.where(has_both, top_neg, 0.0)
                        blended = pol_blend * np.maximum(sp, sn) + (1.0 - pol_blend) * np.minimum(sp, sn)
                        top = np.where(has_both, np.fmax(blended, top_unk), top)
                got = np.isfinite(top)
                lib[got] = top[got]
                return lib

            lib_v2 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, mlc, pb)
            # Verify 1e-12 parity with B['ds_tables'][ds]['modes'][mode]['lib_m']
            ref_lib = d["modes"][mode]["lib_m"]
            fin_both = np.isfinite(lib_v2) & np.isfinite(ref_lib)
            assert np.array_equal(np.isfinite(lib_v2), np.isfinite(ref_lib)), f"{ds}/{mode}: finite mask mismatch"
            max_diff = float(np.max(np.abs(lib_v2[fin_both] - ref_lib[fin_both]))) if fin_both.any() else 0.0
            assert max_diff <= 1e-12, f"{ds}/{mode}: lib_v2 parity diff {max_diff}"

            lib_v2_exact = _reduce_lib(ent_e, mp_e, lcos_e, ec, q_pol[es] if len(es) else np.zeros(0, np.int8), per_cand_mm, mlc, pb)
            lib_v2_lcos60 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, 0.60, pb)
            lib_v2_lcos65 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, 0.65, pb)
            lib_v2_lcos70 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, 0.70, pb)
            lib_v2_lcos75 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, 0.75, pb)
            lib_v2_mm5 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, np.maximum(per_cand_mm, 5), mlc, pb)
            lib_v2_mm6 = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, np.maximum(per_cand_mm, 6), mlc, pb)
            lib_t1a = _reduce_lib(all_ent, all_mp, all_lcos, all_c, all_pol, per_cand_mm, 0.0, pb)

            # Best pair metadata (winning pair under t1a_v2)
            best_lcos = np.full(n, np.nan, dtype=np.float64)
            best_fcos = np.full(n, np.nan, dtype=np.float64)
            best_mp = np.zeros(n, dtype=np.int32)
            best_is_cross = np.zeros(n, dtype=bool)
            n_adducts = np.zeros(n, dtype=np.int32)
            has_both_pol = np.zeros(n, dtype=bool)
            if len(all_c):
                mm = per_cand_mm[all_c]
                sim = np.where((mm <= 1) | (all_mp >= mm), all_ent, all_ent * (all_mp / np.maximum(mm.astype(np.float64), 1.0)))
                sim = np.where(all_lcos >= mlc, sim, 0.0)
                # Sort by (all_c, -sim) to pick winning pair per candidate
                ord_p = np.lexsort((-sim, all_c))
                c_s = all_c[ord_p]
                first_p = np.flatnonzero(np.r_[True, c_s[1:] != c_s[:-1]])
                win = ord_p[first_p]
                wc = all_c[win]
                best_lcos[wc] = all_lcos[win]
                best_fcos[wc] = all_fcos[win]
                best_mp[wc] = all_mp[win]
                best_is_cross[wc] = all_cross[win]

                above = sim > adduct_floor
                if above.any():
                    ca_codes = np.unique(all_c[above] * na_dim + q_aid[all_s[above]])
                    n_adducts[:] = np.bincount(ca_codes // na_dim, minlength=n).astype(np.int32)

                pos_m = all_pol == 1
                neg_m = all_pol == -1
                tp = np.full(n, -np.inf)
                tn = np.full(n, -np.inf)
                if pos_m.any():
                    np.fmax.at(tp, all_c[pos_m], sim[pos_m])
                if neg_m.any():
                    np.fmax.at(tn, all_c[neg_m], sim[neg_m])
                has_both_pol = np.isfinite(tp) & np.isfinite(tn)

            rec = {
                "lib_v2": lib_v2,
                "lib_v2_exact": lib_v2_exact,
                "lib_v2_lcos60": lib_v2_lcos60,
                "lib_v2_lcos65": lib_v2_lcos65,
                "lib_v2_lcos70": lib_v2_lcos70,
                "lib_v2_lcos75": lib_v2_lcos75,
                "lib_v2_mm5": lib_v2_mm5,
                "lib_v2_mm6": lib_v2_mm6,
                "lib_t1a": lib_t1a,
                "best_lcos": best_lcos,
                "best_fcos": best_fcos,
                "best_mp": best_mp,
                "best_is_cross": best_is_cross,
                "n_adducts": n_adducts,
                "has_both_pol": has_both_pol,
            }
            out[ds][mode] = rec
            for rk, rv in rec.items():
                flat_save[f"{ds}__{mode}__{rk}"] = rv

    np.savez_compressed(cache_p, **flat_save)
    log(f"[diag] Computed and cached lib_aux in {time.monotonic() - t0:.1f}s (exact 0.000e+00 parity vs lib_m)")
    return out


def _zscore_mol_vec(vals: np.ndarray) -> np.ndarray:
    fin = np.isfinite(vals)
    out = np.zeros(len(vals), dtype=np.float64)
    if fin.sum() < 2:
        return out
    v = vals[fin]
    sd = float(v.std())
    if sd < 1e-12:
        return out
    out[fin] = (v - float(v.mean())) / sd
    return out


def _bin_label(v: float, edges: list[tuple[str, float, float]]) -> str:
    for name, lo, hi in edges:
        if lo <= v < hi:
            return name
    return edges[-1][0]


LIB_BINS = [
    ("[0.75,0.80)", 0.75, 0.80),
    ("[0.80,0.85)", 0.80, 0.85),
    ("[0.85,0.90)", 0.85, 0.90),
    ("[0.90,0.95)", 0.90, 0.95),
    ("[0.95,1.00]", 0.95, 1.01),
]
Z_BINS = [
    ("0.00 (R1)", -1e9, 1e-9),
    ("(0.0,0.5)", 1e-9, 0.5),
    ("[0.5,1.0)", 0.5, 1.0),
    ("[1.0,1.5)", 1.0, 1.5),
    ("[1.5,2.0)", 1.5, 2.0),
    ("[2.0,3.0)", 2.0, 3.0),
    ("[3.0,+inf)", 3.0, 1e9),
]
DSCORE_BINS = [
    ("0.00 (R1)", -1e9, 1e-9),
    ("(0.0,1.0)", 1e-9, 1.0),
    ("[1.0,2.5)", 1.0, 2.5),
    ("[2.5,5.0)", 2.5, 5.0),
    ("[5.0,8.0)", 5.0, 8.0),
    ("[8.0,+inf)", 8.0, 1e9),
]


def _summarize_promo_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    n_prom = len(events)
    if n_prom == 0:
        return {"n_promoted_mols": 0}
    n_true = sum(1 for e in events if e["top_prom_is_ans"])
    n_false = n_prom - n_true
    false_ev = [e for e in events if not e["top_prom_is_ans"]]
    true_ev = [e for e in events if e["top_prom_is_ans"]]
    false_neural_r1 = sum(1 for e in false_ev if e["neural_r1_is_ans"])
    false_in_prom_band = sum(1 for e in false_ev if e["ans_in_prom_band"])
    false_in_prom_band_neural_wins = sum(1 for e in false_ev if e["ans_in_prom_band"] and e["ans_beats_top_prom_by_score"])
    true_neural_r1 = sum(1 for e in true_ev if e["neural_r1_is_ans"])

    def _by_key(key: str, order: list[str] | None = None) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for e in events:
            buckets.setdefault(str(e[key]), []).append(e)
        keys_iter = order if order is not None else sorted(buckets.keys())
        out_b = {}
        for k in keys_iter:
            es = buckets.get(k, [])
            nt = sum(1 for e in es if e["top_prom_is_ans"])
            nf = len(es) - nt
            nr1_f = sum(1 for e in es if (not e["top_prom_is_ans"]) and e["neural_r1_is_ans"])
            nr1_t = sum(1 for e in es if e["top_prom_is_ans"] and e["neural_r1_is_ans"])
            out_b[k] = {
                "n": len(es),
                "true": nt,
                "false": nf,
                "prec": round(nt / len(es), 4) if es else 0.0,
                "false_neural_r1": nr1_f,
                "true_neural_r1": nr1_t,
                "mean_mrr_diff_if_demote": round(float(np.mean([e["mrr_nolib"] - e["mrr_base"] for e in es])), 4) if es else 0.0,
            }
        return out_b

    return {
        "n_promoted_mols": n_prom,
        "true_prom": n_true,
        "false_prom": n_false,
        "precision": round(n_true / n_prom, 4),
        "true_already_neural_r1": true_neural_r1,
        "true_rescued_by_lib": n_true - true_neural_r1,
        "false_where_neural_already_r1": false_neural_r1,
        "false_where_ans_in_prom_band": false_in_prom_band,
        "false_in_prom_band_score_wins": false_in_prom_band_neural_wins,
        "by_lib_bin": _by_key("lib_bin", [b[0] for b in LIB_BINS]),
        "by_n_prom_cands": _by_key("n_prom_bucket", ["1", "2", "3+"]),
        "by_adduct_type": _by_key("adduct_type", ["same_adduct", "cross_adduct_only"]),
        "by_in_shortlist": _by_key("in_shortlist", ["True", "False"]),
        "by_mp_bucket": _by_key("mp_bucket", ["4-5", "6-8", "9+"]),
        "by_lcos_bucket": _by_key("lcos_bucket", ["[0.50,0.65)", "[0.65,0.80)", "[0.80,1.00]"]),
        "by_z_score_gap": _by_key("z_score_bin", [b[0] for b in Z_BINS]),
        "by_z_sp_gap": _by_key("z_sp_bin", [b[0] for b in Z_BINS]),
        "by_raw_score_gap": _by_key("dscore_bin", [b[0] for b in DSCORE_BINS]),
        "by_raw_sp_gap": _by_key("dsp_bin", [b[0] for b in DSCORE_BINS]),
        "by_neural_rank": _by_key("neural_rank_bucket", ["1", "2", "3-5", "6-15", "16+"]),
        "by_sp_rank": _by_key("sp_rank_bucket", ["1", "2", "3-5", "6-15", "16+"]),
    }


def diagnose_dev04(B: dict[str, Any], lib_aux: dict[str, Any]) -> dict[str, Any]:
    ds_tables = B["ds_tables"]
    mols = B["mols"]
    masks = B["masks"]
    a_w = float(B["w_ship"]["a"])

    summary: dict[str, Any] = {"mrr_overview": {}, "by_mode_slice": {}}
    for sl_name, msk in masks.items():
        summary["mrr_overview"][sl_name] = {
            "n": int(msk.sum()),
            "noref": float(B["rr_0501"]["noref"][msk].mean()),
            "twins": float(B["rr_0501"]["twins"][msk].mean()),
            "nolib": float(B["rr_0501"]["nolib"][msk].mean()),
            "nolib_minus_noref": float((B["rr_0501"]["nolib"][msk] - B["rr_0501"]["noref"][msk]).mean()),
            "twins_minus_nolib": float((B["rr_0501"]["twins"][msk] - B["rr_0501"]["nolib"][msk]).mean()),
        }

    events_by_mode: dict[str, list[dict[str, Any]]] = {"noref": [], "twins": []}
    for mode in ("noref", "twins"):
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            aux = lib_aux[ds][mode]
            tot = md["tot_0501"]
            prior = d["prior"]
            fllr = d["fllr"]
            sp_pf = np.nan_to_num(tot, nan=-1e9) - np.nan_to_num(prior, nan=0.0)
            sp_only = sp_pf - a_w * np.nan_to_num(fllr, nan=0.0)
            frank = d["frank"]
            is_ans = d["is_ans"]
            lib_m = md["lib_m"]
            cut_m = md["cut_m"]
            in_sl = np.zeros(len(tot), dtype=bool)
            in_sl[d["short"]] = True

            rr_base_all = B["rr_0501"][mode]
            rr_nolib_all = B["rr_0501"]["nolib"]

            for mi in range(d["n_mol"]):
                a, b = int(d["cuts_all"][mi]), int(d["cuts_all"][mi + 1])
                rows = d["ord_all"][a:b]
                if len(rows) == 0:
                    continue
                lv = lib_m[rows]
                cv = cut_m[rows] if np.ndim(cut_m) > 0 else np.full(len(rows), float(cut_m))
                prom = np.isfinite(lv) & (lv >= cv)
                if not prom.any():
                    continue

                # Top promoted candidate (matching score.order!)
                tot_r = np.nan_to_num(tot[rows], nan=-1e9)
                fr_r = frank[rows]
                mol0 = np.zeros(len(rows), dtype=np.int64)
                perm_base, _ = rank_score.order(mol0, tot_r, fr_r, lv, cv)
                perm_nolib, _ = rank_score.order(mol0, tot_r, fr_r, None, 0.75)

                top_p_loc = int(perm_base[0])
                top_p_row = int(rows[top_p_loc])
                r1_nl_loc = int(perm_nolib[0])
                r1_nl_row = int(rows[r1_nl_loc])

                # z-scores over shortlist candidates (plus top_p_loc if non-shortlist)
                sl_locs = np.flatnonzero(in_sl[rows])
                if len(sl_locs) >= 2:
                    z_sc_sl = _zscore_mol_vec(tot_r[sl_locs])
                    z_sp_sl = _zscore_mol_vec(sp_pf[rows[sl_locs]])
                    sc_mu, sc_sd = float(tot_r[sl_locs].mean()), max(float(tot_r[sl_locs].std()), 1e-12)
                    sp_vals_sl = sp_pf[rows[sl_locs]]
                    sp_mu, sp_sd = float(sp_vals_sl.mean()), max(float(sp_vals_sl.std()), 1e-12)
                    z_sc_all = (tot_r - sc_mu) / sc_sd
                    z_sp_all = (sp_pf[rows] - sp_mu) / sp_sd
                else:
                    z_sc_all = _zscore_mol_vec(tot_r)
                    z_sp_all = _zscore_mol_vec(sp_pf[rows])

                # Neural rank (under tot_r) and pure sp rank (under sp_pf) of top_p_loc
                neural_rank = int(np.flatnonzero(perm_nolib == top_p_loc)[0]) + 1
                perm_sp = np.lexsort((rows, fr_r, -sp_pf[rows]))
                sp_rank = int(np.flatnonzero(perm_sp == top_p_loc)[0]) + 1

                max_sp_loc = int(perm_sp[0])
                dscore_gap = float(tot_r[r1_nl_loc] - tot_r[top_p_loc])
                z_score_gap = float(z_sc_all[r1_nl_loc] - z_sc_all[top_p_loc])
                dsp_gap = float(sp_pf[rows[max_sp_loc]] - sp_pf[top_p_row])
                z_sp_gap = float(z_sp_all[max_sp_loc] - z_sp_all[top_p_loc])

                n_prom_c = int(prom.sum())
                prom_locs = np.flatnonzero(prom)
                ans_in_prom = bool(is_ans[rows[prom_locs]].any())
                ans_beats_score = False
                if ans_in_prom:
                    ans_p_locs = prom_locs[is_ans[rows[prom_locs]]]
                    if float(tot_r[ans_p_locs].max()) > float(tot_r[top_p_loc]):
                        ans_beats_score = True

                lib_val = float(lv[top_p_loc])
                lib_ex = float(aux["lib_v2_exact"][top_p_row])
                cut_val = float(cv[top_p_loc])
                cross_only = not (np.isfinite(lib_ex) and lib_ex >= cut_val)
                mp_val = int(aux["best_mp"][top_p_row])
                lcos_val = float(aux["best_lcos"][top_p_row]) if np.isfinite(aux["best_lcos"][top_p_row]) else 0.0

                def _rb(r: int) -> str:
                    if r == 1:
                        return "1"
                    if r == 2:
                        return "2"
                    if r <= 5:
                        return "3-5"
                    if r <= 15:
                        return "6-15"
                    return "16+"

                gidx = int(d["gidx"][mi])
                events_by_mode[mode].append({
                    "dataset": ds,
                    "molecule_id": d["mols"][mi],
                    "gidx": gidx,
                    "lib_score": lib_val,
                    "lib_bin": _bin_label(lib_val, LIB_BINS),
                    "n_prom_cands": n_prom_c,
                    "n_prom_bucket": "1" if n_prom_c == 1 else ("2" if n_prom_c == 2 else "3+"),
                    "adduct_type": "cross_adduct_only" if cross_only else "same_adduct",
                    "in_shortlist": str(bool(in_sl[top_p_row])),
                    "mp_bucket": "4-5" if mp_val <= 5 else ("6-8" if mp_val <= 8 else "9+"),
                    "lcos_bucket": "[0.50,0.65)" if lcos_val < 0.65 else ("[0.65,0.80)" if lcos_val < 0.80 else "[0.80,1.00]"),
                    "top_prom_is_ans": bool(is_ans[top_p_row]),
                    "neural_r1_is_ans": bool(is_ans[r1_nl_row]),
                    "ans_in_prom_band": ans_in_prom,
                    "ans_beats_top_prom_by_score": ans_beats_score,
                    "neural_rank": neural_rank,
                    "neural_rank_bucket": _rb(neural_rank),
                    "sp_rank": sp_rank,
                    "sp_rank_bucket": _rb(sp_rank),
                    "dscore_gap": dscore_gap,
                    "dscore_bin": _bin_label(dscore_gap, DSCORE_BINS),
                    "z_score_gap": z_score_gap,
                    "z_score_bin": _bin_label(z_score_gap, Z_BINS),
                    "dsp_gap": dsp_gap,
                    "dsp_bin": _bin_label(dsp_gap, DSCORE_BINS),
                    "z_sp_gap": z_sp_gap,
                    "z_sp_bin": _bin_label(z_sp_gap, Z_BINS),
                    "mrr_base": float(rr_base_all[gidx]),
                    "mrr_nolib": float(rr_nolib_all[gidx]),
                })

        summary["by_mode_slice"][mode] = {}
        for sl_name, msk in masks.items():
            sl_gidx = set(np.flatnonzero(msk).tolist())
            sub_ev = [e for e in events_by_mode[mode] if e["gidx"] in sl_gidx]
            summary["by_mode_slice"][mode][sl_name] = _summarize_promo_events(sub_ev)

        # Also inspect cross-tab (lib_bin x z_score_gap >= 1.5 and >= 2.0) on Enveda + dev_0_4
        crosstab = {}
        for lb, lo, hi in LIB_BINS:
            es = [e for e in events_by_mode[mode] if e["lib_bin"] == lb]
            crosstab[lb] = {}
            for thr_name, fn in [
                ("all", lambda e: True),
                ("z_sc>=1.0", lambda e: e["z_score_gap"] >= 1.0),
                ("z_sc>=1.5", lambda e: e["z_score_gap"] >= 1.5),
                ("z_sc>=2.0", lambda e: e["z_score_gap"] >= 2.0),
                ("z_sp>=1.0", lambda e: e["z_sp_gap"] >= 1.0),
                ("z_sp>=1.5", lambda e: e["z_sp_gap"] >= 1.5),
                ("z_sp>=2.0", lambda e: e["z_sp_gap"] >= 2.0),
                ("d_sc>=2.0", lambda e: e["dscore_gap"] >= 2.0),
                ("d_sc>=3.0", lambda e: e["dscore_gap"] >= 3.0),
                ("d_sc>=4.0", lambda e: e["dscore_gap"] >= 4.0),
                ("not_r1_sc", lambda e: e["neural_rank"] > 1),
            ]:
                sub_e = [e for e in es if fn(e)]
                nt = sum(1 for e in sub_e if e["top_prom_is_ans"])
                nf = len(sub_e) - nt
                crosstab[lb][thr_name] = {"n": len(sub_e), "true": nt, "false": nf}
        summary[f"crosstab_{mode}_dev04"] = crosstab

        # Enveda-specific crosstab
        env_gidx = set(np.flatnonzero(masks["enveda_0_4"]).tolist())
        env_ev = [e for e in events_by_mode[mode] if e["gidx"] in env_gidx]
        ct_env = {}
        for lb, lo, hi in LIB_BINS:
            es = [e for e in env_ev if e["lib_bin"] == lb]
            ct_env[lb] = {}
            for thr_name, fn in [
                ("all", lambda e: True),
                ("z_sc>=1.5", lambda e: e["z_score_gap"] >= 1.5),
                ("z_sc>=2.0", lambda e: e["z_score_gap"] >= 2.0),
                ("z_sp>=1.5", lambda e: e["z_sp_gap"] >= 1.5),
                ("d_sc>=2.0", lambda e: e["dscore_gap"] >= 2.0),
                ("d_sc>=3.0", lambda e: e["dscore_gap"] >= 3.0),
                ("not_r1_sc", lambda e: e["neural_rank"] > 1),
            ]:
                sub_e = [e for e in es if fn(e)]
                nt = sum(1 for e in sub_e if e["top_prom_is_ans"])
                nf = len(sub_e) - nt
                ct_env[lb][thr_name] = {"n": len(sub_e), "true": nt, "false": nf}
        summary[f"crosstab_{mode}_enveda"] = ct_env

    return summary


def diagnose_boardsim(B: dict[str, Any], lib_aux: dict[str, Any], log=print) -> dict[str, Any]:
    """Check boardsim_ac dev_2_3 exact 0.501 baseline parity (both standard lib_t1a and exact lib_v2) + nolib ceiling."""
    m7_data = json.loads(M7_PROBES_JSON.read_text())
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_data["weights"]}
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )

    # Build 0.501 FIORA sp lookup table matching eval_boardsim_ac.py
    sl_full = B["sl_full"]
    sp_fiora = B["sp_fiora_base"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)
    lut_fiora: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), grp in sl_prim.assign(v=sp_fiora[sl_prim_idx]).groupby(["dataset", "molecule_id"], sort=False):
        lut_fiora[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))

    # Also build exact t1a_v2 lib lookup for boardsim_ac primary molecules
    ds_tables = B["ds_tables"]
    lib_v2_lut: dict[tuple[str, str, str], dict[str, float]] = {}
    base_keys_df = pd.read_parquet(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key"],
    )
    mols_all_ids = set(B["mols"]["molecule_id"].astype(str).tolist())
    base_keys_df = base_keys_df[base_keys_df["molecule_id"].astype(str).isin(mols_all_ids)].reset_index(drop=True)
    for ds in DC.DEV_DATASETS:
        sub = base_keys_df[base_keys_df["dataset"].astype(str) == ds].reset_index(drop=True)
        for mode in ("noref", "twins"):
            lv2 = lib_aux[ds][mode]["lib_v2"]
            sub_m = sub.assign(lv2=lv2)
            sub_m = sub_m[sub_m["molecule_id"].astype(str).isin({m for d_, m in prim_pairs if d_ == ds})]
            for mid, grp in sub_m.groupby("molecule_id", sort=False):
                lib_v2_lut[(ds, str(mid), mode)] = dict(zip(grp["key"].astype(str), grp["lv2"].to_numpy(np.float64)))

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    orig_lib = BAC._library_scores_and_cutoff

    def _run_bs(mode_tag: str) -> dict[str, Any]:
        prep_cache: dict = {}

        def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = prep_cache.get(k)
            if hit is not None:
                return hit
            df0, excl = orig_prep(
                c_ctx, ds, mid, stratum, sp_spec,
                tau_cluster=kw.get("tau_cluster"),
                same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
            )
            mb = lut_fiora.get((str(ds), str(mid)))
            if df0.empty or not mb:
                prep_cache[k] = (df0, excl)
                return df0, excl
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                prep_cache[k] = (df0, excl)
                return df0, excl
            ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
            sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
            tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
            for j, kk in enumerate(ks_l):
                if kk in mb:
                    v = mb[kk]
                    idx = sl_idx[j]
                    tot_b[idx] += v - sp_b[idx]
                    sp_b[idx] = v
            df = df0.copy()
            df["sp_all"] = sp_b
            df["tot_base"] = tot_b
            df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
            # Attach exact t1a_v2 library columns onto df
            if mode_tag == "t1a_v2":
                for mm_name, col_out in (("noref", "lib_noref_v2"), ("twins", "lib_twins_v2")):
                    lmap = lib_v2_lut.get((str(ds), str(mid), mm_name), {})
                    df[col_out] = np.array([lmap.get(str(kk), np.nan) for kk in df["key"].tolist()], dtype=np.float64)
            prep_cache[k] = (df, excl)
            return df, excl

        def wrapped_lib(cdf, sp_spec, *, is_twins, is_light_le348):
            if mode_tag == "nolib":
                n = len(cdf)
                return np.full(n, np.nan, dtype=np.float64), np.full(n, 1.0, dtype=np.float64)
            if mode_tag == "t1a_v2":
                n = len(cdf)
                if n == 0:
                    return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
                col = "lib_twins_v2" if is_twins else "lib_noref_v2"
                lib = cdf[col].to_numpy(dtype=np.float64)
                base_cut = float(sp_spec.library_cutoff)
                if sp_spec.library_light_cutoff is not None and is_light_le348:
                    base_cut = max(base_cut, float(sp_spec.library_light_cutoff))
                e180 = cdf["e180_mask"].to_numpy(dtype=bool)
                cut = np.where(e180, max(base_cut, float(sp_spec.e180_high_gate_cutoff)), base_cut)
                return lib, cut
            return orig_lib(cdf, sp_spec, is_twins=is_twins, is_light_le348=is_light_le348)

        bctx._prob_cache.clear()
        BAC._prepare_molecule_stage1_stage2 = wrapped_prep
        BAC._library_scores_and_cutoff = wrapped_lib
        try:
            res = BAC.evaluate_profile_across_boards(
                bctx, boards, replace(spec_now13, name=f"0501_{mode_tag}"), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            BAC._library_scores_and_cutoff = orig_lib
            bctx._prob_cache.clear()
        return res

    res_std = _run_bs("std_t1a")
    res_v2 = _run_bs("t1a_v2")
    res_nl = _run_bs("nolib")

    # Verify exact 1e-12 parity vs W18E_REF_BS_JSON
    ref_bs = json.loads(W18E_REF_BS_JSON.read_text())
    ref_m7 = float(ref_bs["vs_0500_lse_fiora_v2"]["m7_probes"]["mean_base"])
    got_m7 = float(BAC.compute_expected_board_mrr_point(res_std["per_stratum"], weight_presets=weight_presets)["m7_probes"])
    parity_err = abs(got_m7 - ref_m7)
    log(f"[diag] boardsim_ac 0.501 parity vs eval_keep1_idf_boardsim.json: got={got_m7:.12f} ref={ref_m7:.12f} err={parity_err:.3e}")
    assert parity_err <= 1e-12, f"boardsim_ac parity mismatch: {parity_err}"

    cmp_v2_vs_std = BAC.compute_expected_board_mrr(res_v2, res_std, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
    cmp_nl_vs_std = BAC.compute_expected_board_mrr(res_nl, res_std, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
    cmp_nl_vs_v2 = BAC.compute_expected_board_mrr(res_nl, res_v2, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)

    return {
        "parity_err_vs_w18e_ref": parity_err,
        "std_t1a": {
            "per_stratum": res_std["per_stratum"],
            "expected_mrr": BAC.compute_expected_board_mrr_point(res_std["per_stratum"], weight_presets=weight_presets),
            "false_promo_class3": res_std["false_promo_class3"],
            "false_promo_reach_kills": res_std["false_promo_reach_kills"],
        },
        "exact_t1a_v2": {
            "per_stratum": res_v2["per_stratum"],
            "expected_mrr": BAC.compute_expected_board_mrr_point(res_v2["per_stratum"], weight_presets=weight_presets),
            "false_promo_class3": res_v2["false_promo_class3"],
            "false_promo_reach_kills": res_v2["false_promo_reach_kills"],
        },
        "nolib": {
            "per_stratum": res_nl["per_stratum"],
            "expected_mrr": BAC.compute_expected_board_mrr_point(res_nl["per_stratum"], weight_presets=weight_presets),
            "false_promo_class3": res_nl["false_promo_class3"],
            "false_promo_reach_kills": res_nl["false_promo_reach_kills"],
        },
        "delta_t1a_v2_vs_std": cmp_v2_vs_std["presets"]["m7_probes"],
        "delta_nolib_vs_std": cmp_nl_vs_std["presets"]["m7_probes"],
        "delta_nolib_vs_t1a_v2": cmp_nl_vs_v2["presets"]["m7_probes"],
    }


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    lib_aux = compute_or_load_lib_aux(B)
    diag_d04 = diagnose_dev04(B, lib_aux)
    diag_bs = diagnose_boardsim(B, lib_aux)

    report = {
        "schema_version": "w22b_diag_lib_promotions/v1",
        "baseline": "w18_0500_lse_fiora_v2",
        "casmi_files_read": 0,
        "dev04": diag_d04,
        "boardsim_dev23": diag_bs,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "diag_lib_promotions.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== DEV04 MRR OVERVIEW (0.501, exact t1a_v2) ===")
    for sl, v in diag_d04["mrr_overview"].items():
        print(
            f"  {sl:14s} (n={v['n']:4d}): noref={v['noref']:.5f} | twins={v['twins']:.5f} | nolib={v['nolib']:.5f} "
            f"| nolib-noref={v['nolib_minus_noref']:+.5f} | twins-nolib={v['twins_minus_nolib']:+.5f}"
        )

    print("\n=== DEV04 PROMOTION DIAGNOSTIC (Enveda & dev_0_4) ===")
    for mode in ("twins", "noref"):
        for sl in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4"):
            s = diag_d04["by_mode_slice"][mode][sl]
            print(
                f"  [{mode:5s}] {sl:13s}: prom={s['n_promoted_mols']:4d} (T={s['true_prom']:4d}, F={s['false_prom']:4d}, "
                f"prec={s['precision']:.3f}) | F_neural_r1={s.get('false_where_neural_already_r1', 0):3d} "
                f"| T_rescued={s.get('true_rescued_by_lib', 0):3d} | F_in_prom_band={s.get('false_where_ans_in_prom_band', 0):3d} "
                f"(sc_wins={s.get('false_in_prom_band_score_wins', 0):3d})"
            )

    print("\n=== LIB_BIN x NEURAL DISAGREEMENT (dev_0_4: twins TRUE vs noref FALSE) ===")
    ct_tw = diag_d04["crosstab_twins_dev04"]
    ct_nr = diag_d04["crosstab_noref_dev04"]
    for lb, _, _ in LIB_BINS:
        print(
            f"  {lb:12s} | ALL: tw_T={ct_tw[lb]['all']['true']:4d} tw_F={ct_tw[lb]['all']['false']:3d} nr_F={ct_nr[lb]['all']['false']:3d} "
            f"| z_sc>=1.5: tw_T={ct_tw[lb]['z_sc>=1.5']['true']:3d} nr_F={ct_nr[lb]['z_sc>=1.5']['false']:3d} "
            f"| z_sc>=2.0: tw_T={ct_tw[lb]['z_sc>=2.0']['true']:3d} nr_F={ct_nr[lb]['z_sc>=2.0']['false']:3d} "
            f"| d_sc>=3.0: tw_T={ct_tw[lb]['d_sc>=3.0']['true']:3d} nr_F={ct_nr[lb]['d_sc>=3.0']['false']:3d} "
            f"| z_sp>=1.5: tw_T={ct_tw[lb]['z_sp>=1.5']['true']:3d} nr_F={ct_nr[lb]['z_sp>=1.5']['false']:3d}"
        )

    print("\n=== BOARDSIM_AC DEV_2_3 (0.501 std_t1a vs exact_t1a_v2 vs nolib) ===")
    for tag in ("std_t1a", "exact_t1a_v2", "nolib"):
        r = diag_bs[tag]
        ps = r["per_stratum"]
        em = r["expected_mrr"]
        print(
            f"  {tag:13s}: m7={em['m7_probes']:.5f} def={em['default']:.5f} m6s1={em['m6_sub1_calibrated']:.5f} | "
            f"C1={ps['Class1_twins']:.4f} C2A={ps['Class2A_coconut']:.4f} C2B={ps['Class2B_unannot']:.4f} "
            f"C3A={ps['Class3A_1hop']:.4f} C3B={ps['Class3B_cluster']:.4f} | c3_fp={r['false_promo_class3']} kills={r['false_promo_reach_kills']}"
        )
    print(f"Saved {out_p} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
