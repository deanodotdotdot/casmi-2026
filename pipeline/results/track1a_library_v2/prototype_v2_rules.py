"""Systematic ablation of physical match-quality mechanisms on top of `wave_d_s4_t1a`
(dev folds 0-4 only; zero CASMI files read; baseline = frozen `wave_d_s4_t1a`).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import combiner, library_match as LM, score, spectral_combiner_v2 as scv2
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    SLACK,
    TOL_DA,
    _effective_precursors,
    _prefix_below,
    fragment_pair_cosines,
    njit,
    pair_entropy_similarities,
    pair_matched_peaks,
    prange,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS


@njit(cache=True)
def _pair_extra_one(am, ai, ap, bm, bi, bp, tol, below_precursor):
    """Return (lin_cos, q_int_frac, r_int_frac, mp_1pct, mp_5pct)."""
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0.0, 0, 0
    am = am[:na]
    bm = bm[:nb]

    q_tot = 0.0
    q_max = 0.0
    q_sq = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            q_tot += v
            q_sq += v * v
            if v > q_max:
                q_max = v
    r_tot = 0.0
    r_max = 0.0
    r_sq = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            r_tot += v
            r_sq += v * v
            if v > r_max:
                r_max = v
    if q_tot <= 0.0 or r_tot <= 0.0:
        return 0.0, 0.0, 0.0, 0, 0

    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                n += 1
            j += 1
    if n == 0:
        return 0.0, 0.0, 0.0, 0, 0

    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                pi[k] = i
                pj[k] = j
                w[k] = ai[i] * bi[j]
                k += 1
            j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    dot = 0.0
    q_m = 0.0
    r_m = 0.0
    mp1 = 0
    mp5 = 0
    q_t1 = 0.01 * q_max
    r_t1 = 0.01 * r_max
    q_t5 = 0.05 * q_max
    r_t5 = 0.05 * r_max
    for t in range(n):
        p = order[t]
        ii = pi[p]
        jj = pj[p]
        if used_a[ii] or used_b[jj]:
            continue
        used_a[ii] = True
        used_b[jj] = True
        dot += ai[ii] * bi[jj]
        q_m += ai[ii]
        r_m += bi[jj]
        if ai[ii] >= q_t1 and bi[jj] >= r_t1:
            mp1 += 1
        if ai[ii] >= q_t5 and bi[jj] >= r_t5:
            mp5 += 1
    denom = np.sqrt(q_sq) * np.sqrt(r_sq)
    lcos = (dot / denom) if (np.isfinite(denom) and denom > 0.0) else 0.0
    return lcos, q_m / q_tot, r_m / r_tot, mp1, mp5


@njit(parallel=True, cache=True)
def _pair_extra_batch(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    n = q.shape[0]
    lcos = np.empty(n, np.float64)
    qf = np.empty(n, np.float64)
    rf = np.empty(n, np.float64)
    m1 = np.empty(n, np.int32)
    m5 = np.empty(n, np.int32)
    for p in prange(n):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        lc, qv, rv, v1, v5 = _pair_extra_one(
            qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
            rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp,
            tol, below_precursor,
        )
        lcos[p] = lc
        qf[p] = qv
        rf[p] = rv
        m1[p] = v1
        m5[p] = v5
    return lcos, qf, rf, m1, m5


def precompute_data():
    cube_dir = INPUTS / "dev04_cube"
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    spec_t1a = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec_t1a)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

    w_ship = combiner.resolve(spec_t1a["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(Path(spec_t1a["combiner_json"]))

    rk_parts = [judge._resolve_col(channels, base, ref) for ref in spec_t1a["ranker_cols"]]
    gl_full = judge._resolve_col(channels, base, spec_t1a["glacier_col"])
    f1_full = judge._resolve_col(channels, base, spec_t1a["flare_v1_col"])
    f2_full = judge._resolve_col(channels, base, spec_t1a["flare_v2_col"])
    ic_full = judge._resolve_col(channels, base, spec_t1a["iceberg_col"])

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    ds_col = base["dataset"].astype(str).to_numpy()
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))

    ds_data = {}
    has_ref_twins_mids = set()

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        ds_mids = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_map = {m: i for i, m in enumerate(ds_mids)}
        mol_arr = sub["molecule_id"].astype(str).map(mp_map).to_numpy(np.int64)
        n_mol = len(ds_mids)

        rk_cos = judge._combine_ranker_parts([p[ds_idx] for p in rk_parts], mol_arr, n_mol, "zscore_mean")
        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        f_llr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        in_short = sub["in_shortlist"].to_numpy(bool)
        short_idx = np.flatnonzero(in_short)

        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]

        mol_regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in ds_mids]
        mol_masses = np.array([float(mol_meta_by_id.at[m, "neutral_mass"]) for m in ds_mids], dtype=np.float64)

        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk_cos[short_idx], nan=0.0)
            + np.where(np.isfinite(gl[short_idx]), c_w * gl[short_idx], 0.0)
            + (fla[short_idx] if has_fla_ch else 0.0)
        )
        ch_short = {
            "ranker": rk_cos[short_idx],
            "glacier": gl[short_idx],
            "flare_v1": f1[short_idx],
            "flare_v2": f2[short_idx],
            "iceberg": ic[short_idx],
        }
        if has_fla_ch:
            ch_short["frag_loss_ana"] = fla[short_idx]
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short_idx, n_mol, ch_short, base_anchor, mol_regimes)
        sp_sl = new_sp if has_fla_ch else (fla[short_idx] + new_sp)
        total = prior + a_w * f_llr + b_w * np.nan_to_num(rk_cos, nan=0.0)
        total[short_idx] = prior[short_idx] + a_w * f_llr[short_idx] + sp_sl

        keys = sub["key"].astype(str).tolist()
        key_index = ref.key_index(keys)
        e180_mask = sub["e180_mask"].to_numpy(bool)
        is_ans = sub["is_answer"].to_numpy(bool)
        formula_rank = sub["formula_rank"].to_numpy(np.int64)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), ds_mids)
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        q_adducts = list(spec["adduct"])
        q_pol = LM._adduct_polarities(q_adducts)
        uniq_add_map = {a: i for i, a in enumerate(sorted(set(q_adducts)))}
        q_add_id = np.array([uniq_add_map[a] for a in q_adducts], dtype=np.int32)

        cand = np.flatnonzero(key_index >= 0)
        smol = spec["mol"]
        order = np.argsort(smol, kind="stable")
        per = np.bincount(smol, minlength=n_mol)
        first = np.r_[0, np.cumsum(per)][:-1]
        acode = np.array([ref.adduct_code.get(a, -1) for a in q_adducts], np.int64)
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in q_adducts], np.int64)
        k = per[mol_arr[cand]]
        base_cand = np.repeat(cand, k)
        base_spec = order[np.repeat(first[mol_arr[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

        mode_pairs = {}
        for mode in ("noref", "twins"):
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", ds_mids, ref)

            def expand(ic_a, ispec_a, ref_acodes):
                start, stop = ref.groups(key_index[ic_a], ref_acodes)
                has = stop > start
                ic_a, ispec_a, start, stop = ic_a[has], ispec_a[has], start[has], stop[has]
                m = stop - start
                if len(m) == 0:
                    return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
                pi = np.repeat(np.arange(len(ic_a)), m)
                pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
                pc_arr, ps_arr = ic_a[pi], ispec_a[pi]
                shown = ~np.isin(mol_arr[pc_arr] * ref.n + pr, hidden)
                return pc_arr[shown], ps_arr[shown], pr[shown]

            ec, es, er = expand(base_cand, base_spec, acode[base_spec])
            cc, cs, cr = expand(base_cand, base_spec, compat[base_spec])

            def pstats(qs, rs, min_prec):
                if len(qs) == 0:
                    z = np.zeros(0, np.float64)
                    zi = np.zeros(0, np.int32)
                    return z, z, zi, z, z, z, zi, zi
                ent = pair_entropy_similarities(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                cos = fragment_pair_cosines(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                mp_arr = pair_matched_peaks(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                lcos, qf, rf, m1, m5 = _pair_extra_batch(
                    np.asarray(qs, np.int64), np.asarray(rs, np.int64),
                    np.asarray(spec["mz"]), np.asarray(spec["it"]), np.asarray(spec["off"]), qprec,
                    np.asarray(ref.peak_mz), np.asarray(ref.peak_intensity), np.asarray(ref.spectrum_peak_starts),
                    np.asarray(ref.spectrum_precursor_mz, np.float64),
                    float(TOL_DA), float(BELOW_PRECURSOR), bool(min_prec),
                )
                return ent, cos, mp_arr, lcos, qf, rf, m1, m5

            se = pstats(es, er, False)
            sc = pstats(cs, cr, True)
            all_c = np.concatenate([ec, cc])
            all_s = np.concatenate([es, cs])
            all_cross = np.concatenate([np.zeros(len(ec), dtype=bool), np.ones(len(cc), dtype=bool)])
            all_ent = np.concatenate([se[0], sc[0]])
            all_cos = np.concatenate([se[1], sc[1]])
            all_mp = np.concatenate([se[2], sc[2]])
            all_lcos = np.concatenate([se[3], sc[3]])
            all_qf = np.concatenate([se[4], sc[4]])
            all_rf = np.concatenate([se[5], sc[5]])
            all_m1 = np.concatenate([se[6], sc[6]])
            all_m5 = np.concatenate([se[7], sc[7]])
            all_pol = q_pol[all_s]
            all_aid = q_add_id[all_s]

            if mode == "twins" and len(all_c):
                for ci in np.unique(all_c[is_ans[all_c]]):
                    has_ref_twins_mids.add(ds_mids[mol_arr[ci]])

            mode_pairs[mode] = {
                "c": all_c, "s": all_s, "cross": all_cross,
                "ent": all_ent, "cos": all_cos, "mp": all_mp,
                "lcos": all_lcos, "qf": all_qf, "rf": all_rf,
                "m1": all_m1, "m5": all_m5, "pol": all_pol, "aid": all_aid,
                "n_qspec": len(q_adducts), "n_add": len(uniq_add_map),
            }

        ds_data[ds] = {
            "mids": ds_mids,
            "n_mol": n_mol,
            "mol_arr": mol_arr,
            "total": total,
            "formula_rank": formula_rank,
            "is_ans": is_ans,
            "e180_mask": e180_mask,
            "mol_masses": mol_masses,
            "mode_pairs": mode_pairs,
        }

    return mols, ds_data, has_ref_twins_mids


def eval_rule(
    mols,
    ds_data,
    bl_df,
    masks,
    has_ref_mask,
    *,
    name: str,
    metric: str = "entropy",       # entropy, cosine, hybrid, min_ent_cos, ent_lcos_hybrid
    ent_weight: float = 0.5,       # for hybrid / ent_lcos_hybrid
    cos_floor: float = 0.0,        # dual-metric gate: require cos >= cos_floor (or lcos if use_lcos_floor)
    lcos_floor: float = 0.0,       # dual-metric gate on linear cosine
    cutoff: float = 0.75,
    light_cutoff: float | None = None,
    min_matched: int = 4,
    hard_min_matched: bool = False,
    min_mp1: int = 0,              # minimum matched peaks >= 1% base peak
    min_mp5: int = 0,              # minimum matched peaks >= 5% base peak
    min_int_frac: float = 0.0,     # minimum of min(q_int_frac, r_int_frac)
    cross_adduct: bool = True,
    cross_penalty: float = 0.0,    # subtract from cross-adduct sim
    cross_min_matched: int | None = None,
    pol_blend_w: float = 0.75,     # 1.0 = max, 0.5 = mean when both +/- have visible refs
    pol_min_floor: float = 0.0,    # reject if both pols and min(pos, neg) < floor
    spec_blend_w: float = 1.0,     # same-polarity multi-spectrum blend: w*max + (1-w)*min across spectra in same pol
    add_blend_w: float = 1.0,      # multi-adduct blend across all matched adducts
    all_spec_blend_w: float = 1.0, # blend across all matched query spectra
    tie_band: float = 0.0,
):
    mids_all = mols["molecule_id"].astype(str).tolist()
    res = {f"{k}_{m}": {} for m in ("noref", "twins") for k in ("place", "rr")}

    for ds, d in ds_data.items():
        n = len(d["mol_arr"])
        e180 = d["e180_mask"]
        row_light = d["mol_masses"][d["mol_arr"]] <= 348.0
        row_mm = np.full(n, int(min_matched), dtype=np.int64)
        row_mm = np.where(e180, np.maximum(4, row_mm), row_mm)

        row_cut = np.full(n, float(cutoff), dtype=np.float64)
        if light_cutoff is not None:
            row_cut = np.where(row_light, float(light_cutoff), row_cut)
        eff_cut = np.where(e180, np.maximum(0.90, row_cut), row_cut)

        for mode in ("noref", "twins"):
            p = d["mode_pairs"][mode]
            all_c = p["c"]
            all_s = p["s"]
            all_cross = p["cross"]
            all_ent = p["ent"]
            all_cos = p["cos"]
            all_mp = p["mp"]
            all_lcos = p["lcos"]
            all_qf = p["qf"]
            all_rf = p["rf"]
            all_m1 = p["m1"]
            all_m5 = p["m5"]
            all_pol = p["pol"]
            all_aid = p["aid"]

            if not cross_adduct:
                keep = ~all_cross
                all_c, all_s, all_cross = all_c[keep], all_s[keep], all_cross[keep]
                all_ent, all_cos, all_mp = all_ent[keep], all_cos[keep], all_mp[keep]
                all_lcos, all_qf, all_rf = all_lcos[keep], all_qf[keep], all_rf[keep]
                all_m1, all_m5, all_pol, all_aid = all_m1[keep], all_m5[keep], all_pol[keep], all_aid[keep]

            if metric == "entropy":
                raw = all_ent
            elif metric == "cosine":
                raw = all_cos
            elif metric == "lcos":
                raw = all_lcos
            elif metric == "hybrid":
                raw = ent_weight * all_ent + (1.0 - ent_weight) * all_cos
            elif metric == "ent_lcos_hybrid":
                raw = ent_weight * all_ent + (1.0 - ent_weight) * all_lcos
            elif metric == "min_ent_cos":
                raw = np.minimum(all_ent, all_cos)
            elif metric == "min_ent_lcos":
                raw = np.minimum(all_ent, all_lcos)
            else:
                raise ValueError(metric)

            mm = row_mm[all_c].copy()
            if cross_min_matched is not None:
                mm = np.where(all_cross, np.maximum(mm, int(cross_min_matched)), mm)

            if hard_min_matched:
                sim = np.where(all_mp >= mm, raw, 0.0)
            else:
                sim = np.where(all_mp >= mm, raw, raw * (all_mp / np.maximum(mm.astype(np.float64), 1.0)))

            if cross_penalty > 0.0:
                sim = np.where(all_cross, np.maximum(0.0, sim - cross_penalty), sim)
            if cos_floor > 0.0:
                sim = np.where(all_cos >= cos_floor, sim, 0.0)
            if lcos_floor > 0.0:
                sim = np.where(all_lcos >= lcos_floor, sim, 0.0)
            if min_mp1 > 0:
                sim = np.where(all_m1 >= min_mp1, sim, 0.0)
            if min_mp5 > 0:
                sim = np.where(all_m5 >= min_mp5, sim, 0.0)
            if min_int_frac > 0.0:
                sim = np.where(np.minimum(all_qf, all_rf) >= min_int_frac, sim, 0.0)

            lib = np.full(n, np.nan, dtype=np.float64)
            if len(sim):
                # Optional per-query-spectrum reduction first
                if spec_blend_w < 1.0 or all_spec_blend_w < 1.0 or add_blend_w < 1.0:
                    nq = max(p["n_qspec"], 1)
                    cs_code = all_c * nq + all_s
                    ord_cs = np.argsort(cs_code, kind="stable")
                    cs_s = cs_code[ord_cs]
                    sim_s = sim[ord_cs]
                    seg = np.flatnonzero(np.r_[True, cs_s[1:] != cs_s[:-1]])
                    cs_uniq = cs_s[seg]
                    spec_best = np.maximum.reduceat(sim_s, seg)
                    uc = cs_uniq // nq
                    us = cs_uniq % nq
                    upol = all_pol[ord_cs][seg]
                    uaid = all_aid[ord_cs][seg]

                    if all_spec_blend_w < 1.0:
                        top_hi = np.full(n, -np.inf)
                        top_lo = np.full(n, np.inf)
                        np.fmax.at(top_hi, uc, spec_best)
                        np.fmin.at(top_lo, uc, spec_best)
                        got = np.isfinite(top_hi)
                        lib[got] = all_spec_blend_w * top_hi[got] + (1.0 - all_spec_blend_w) * top_lo[got]
                    elif add_blend_w < 1.0:
                        na_dim = max(p["n_add"], 1)
                        ca_code = uc * na_dim + uaid
                        ord_ca = np.argsort(ca_code, kind="stable")
                        ca_s = ca_code[ord_ca]
                        ab_s = spec_best[ord_ca]
                        seg_a = np.flatnonzero(np.r_[True, ca_s[1:] != ca_s[:-1]])
                        ca_u = ca_s[seg_a]
                        add_best = np.maximum.reduceat(ab_s, seg_a)
                        ac_u = ca_u // na_dim
                        top_hi = np.full(n, -np.inf)
                        top_lo = np.full(n, np.inf)
                        np.fmax.at(top_hi, ac_u, add_best)
                        np.fmin.at(top_lo, ac_u, add_best)
                        got = np.isfinite(top_hi)
                        lib[got] = add_blend_w * top_hi[got] + (1.0 - add_blend_w) * top_lo[got]
                    else:
                        # Same-polarity multi-spectrum blend, then polarity blend
                        top_pos = np.full(n, -np.inf)
                        top_neg = np.full(n, -np.inf)
                        for pval, out_arr in ((1, top_pos), (-1, top_neg)):
                            pm = upol == pval
                            if pm.any():
                                hi = np.full(n, -np.inf)
                                lo = np.full(n, np.inf)
                                np.fmax.at(hi, uc[pm], spec_best[pm])
                                np.fmin.at(lo, uc[pm], spec_best[pm])
                                g = np.isfinite(hi)
                                out_arr[g] = spec_blend_w * hi[g] + (1.0 - spec_blend_w) * lo[g]
                        has_p = np.isfinite(top_pos)
                        has_n = np.isfinite(top_neg)
                        has_both = has_p & has_n
                        got = has_p | has_n
                        top_any = np.fmax(top_pos, top_neg)
                        if pol_blend_w < 1.0:
                            lo = np.minimum(top_pos, top_neg)
                            hi = np.maximum(top_pos, top_neg)
                            comb = pol_blend_w * hi + (1.0 - pol_blend_w) * lo
                            top_any = np.where(has_both, comb, top_any)
                        lib[got] = top_any[got]
                else:
                    pos_m = all_pol == 1
                    neg_m = all_pol == -1
                    unk_m = all_pol == 0
                    top_pos = np.full(n, -np.inf)
                    top_neg = np.full(n, -np.inf)
                    top_unk = np.full(n, -np.inf)
                    if pos_m.any():
                        np.fmax.at(top_pos, all_c[pos_m], sim[pos_m])
                    if neg_m.any():
                        np.fmax.at(top_neg, all_c[neg_m], sim[neg_m])
                    if unk_m.any():
                        np.fmax.at(top_unk, all_c[unk_m], sim[unk_m])
                    has_p = np.isfinite(top_pos)
                    has_n = np.isfinite(top_neg)
                    has_both = has_p & has_n
                    top_any = np.fmax(np.fmax(top_pos, top_neg), top_unk)
                    if pol_blend_w < 1.0 or pol_min_floor > 0.0:
                        lo = np.minimum(top_pos, top_neg)
                        hi = np.maximum(top_pos, top_neg)
                        comb = pol_blend_w * hi + (1.0 - pol_blend_w) * lo
                        if pol_min_floor > 0.0:
                            comb = np.where(lo < pol_min_floor, 0.0, comb)
                        top_any = np.where(has_both, np.fmax(comb, top_unk), top_any)
                    got = np.isfinite(top_any)
                    lib[got] = top_any[got]

            perm, _ = score.order(
                d["mol_arr"], np.nan_to_num(d["total"], nan=-1e9), d["formula_rank"],
                lib, eff_cut, library_tie_band=tie_band,
            )
            pm = d["mol_arr"][perm]
            starts = np.searchsorted(pm, np.arange(d["n_mol"]))
            ends = np.r_[starts[1:], len(perm)]
            is_ans = d["is_ans"]
            for mi, mid in enumerate(d["mids"]):
                a, b = int(starts[mi]), int(ends[mi])
                pl = np.nan
                for k_idx, r in enumerate(perm[a : min(b, a + 25)]):
                    if is_ans[r]:
                        pl = float(k_idx + 1)
                        break
                res[f"place_{mode}"][mid] = pl
                res[f"rr_{mode}"][mid] = (1.0 / pl) if (np.isfinite(pl) and pl <= 25) else 0.0

    out = {}
    for mode in ("noref", "twins"):
        b_rr = np.nan_to_num(bl_df[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        b_pl = bl_df[f"place_{mode}"].to_numpy(np.float64)
        v_rr = np.array([res[f"rr_{mode}"].get(m, 0.0) for m in mids_all], dtype=np.float64)
        v_pl = np.array([res[f"place_{mode}"].get(m, np.nan) for m in mids_all], dtype=np.float64)
        for sname in ("np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench", "np_cho", "np_chno", "np_both_polarities", "dev_pubchem_only", "gnps_0_4"):
            m = masks[sname]
            out[(mode, sname)] = judge.paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=2000)
        if mode == "twins":
            for sname in ("np_0_4", "enveda_0_4", "dev_0_4"):
                m = masks[sname] & has_ref_mask
                out[("hrt", sname)] = judge.paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=2000)

    g_el = out[("noref", "enveda_light_le348")]["diff"] >= 0.015
    g_np = out[("noref", "np_0_4")]["diff"] >= 0.005
    g_tw = out[("twins", "np_0_4")]["diff"] >= -0.003
    g_twe = out[("twins", "enveda_0_4")]["diff"] >= -0.003
    g_cho = out[("noref", "np_cho")]["ci95"][0] > 0.0
    g_bp = out[("noref", "np_both_polarities")]["ci95"][0] > 0.0
    g_chno = out[("noref", "np_chno")]["diff"] >= -0.003
    g_pub = out[("noref", "dev_pubchem_only")]["diff"] >= -0.005
    all_ok = g_el and g_np and g_tw and g_twe and g_cho and g_bp and g_chno and g_pub
    fails = "".join(k for k, v in [("EL", g_el), ("NP", g_np), ("TW", g_tw), ("TWE", g_twe), ("CHO", g_cho), ("BP", g_bp), ("CHNO", g_chno), ("PUB", g_pub)] if not v)
    tag = "PASS_ALL" if all_ok else f"FAIL({fails})"
    print(
        f"{name:30s} | {tag:16s} | NP={out[('noref','np_0_4')]['diff']:+.4f} "
        f"| EL={out[('noref','enveda_light_le348')]['diff']:+.4f} "
        f"| ENV={out[('noref','enveda_0_4')]['diff']:+.4f} "
        f"| CHO={out[('noref','np_cho')]['diff']:+.4f} "
        f"| BP={out[('noref','np_both_polarities')]['diff']:+.4f} "
        f"| TW_NP={out[('twins','np_0_4')]['diff']:+.4f} "
        f"| TW_ENV={out[('twins','enveda_0_4')]['diff']:+.4f} "
        f"| HRT_NP={out[('hrt','np_0_4')]['diff']:+.4f} "
        f"| HRT_DEV={out[('hrt','dev_0_4')]['diff']:+.4f}"
    )


def main():
    mols, ds_data, has_ref_mids = precompute_data()
    cube_dir = INPUTS / "dev04_cube"
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)

    print("=== 0. Baseline Parity Check (should be +0.0000 everywhere) ===")
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="0_t1a_parity")

    print("\n=== 1. Dual-Metric Agreement (cosine, hybrid, linear-cosine) ===")
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_cosine_c75", metric="cosine", cutoff=0.75)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_cosine_c80", metric="cosine", cutoff=0.80)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_cosine_c85", metric="cosine", cutoff=0.85)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_hybrid_c75", metric="hybrid", cutoff=0.75)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_hybrid_c80", metric="hybrid", cutoff=0.80)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_hybrid_c82", metric="hybrid", cutoff=0.82)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_hybrid_c85", metric="hybrid", cutoff=0.85)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_lcos_c75", metric="lcos", cutoff=0.75)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_lcos_c80", metric="lcos", cutoff=0.80)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_ent_lcos_hyb_c75", metric="ent_lcos_hybrid", cutoff=0.75)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_ent_lcos_hyb_c80", metric="ent_lcos_hybrid", cutoff=0.80)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_min_ent_lcos_c70", metric="min_ent_lcos", cutoff=0.70)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="metric_min_ent_lcos_c75", metric="min_ent_lcos", cutoff=0.75)
    for cf in (0.75, 0.80, 0.85):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"cos_floor_{cf:.2f}", cos_floor=cf)
    for lcf in (0.60, 0.70, 0.75, 0.80):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"lcos_floor_{lcf:.2f}", lcos_floor=lcf)

    print("\n=== 2. Polarity & Same-Polarity Multi-Spectrum / Multi-Adduct Consistency ===")
    for pb in (0.65, 0.60, 0.50, 0.40):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"pol_blend_{pb:.2f}", pol_blend_w=pb)
    for pf in (0.50, 0.60, 0.65, 0.70):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"pol_floor_{pf:.2f}", pol_min_floor=pf)
    for sb in (0.85, 0.75, 0.50):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"same_pol_spec_blend_{sb:.2f}", spec_blend_w=sb)
    for ab in (0.85, 0.75, 0.50):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"all_add_blend_{ab:.2f}", add_blend_w=ab)
    for asb in (0.85, 0.75):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"all_spec_blend_{asb:.2f}", all_spec_blend_w=asb)

    print("\n=== 3. Exact-Adduct vs Cross-Adduct Differentiation ===")
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="no_cross_adduct", cross_adduct=False)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="cross_pen_0.05", cross_penalty=0.05)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="cross_pen_0.10", cross_penalty=0.10)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="cross_mm_6", cross_min_matched=6)

    print("\n=== 4. Intensity Coverage & Hard/Significant Matched Peaks ===")
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="hard_mm_4", hard_min_matched=True, min_matched=4)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="mm_5_soft", min_matched=5)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="mm_5_hard", hard_min_matched=True, min_matched=5)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="mm_6_soft", min_matched=6)
    eval_rule(mols, ds_data, bl, masks, has_ref_mask, name="mm_6_hard", hard_min_matched=True, min_matched=6)
    for m1 in (3, 4, 5):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"min_mp1pct_{m1}", min_mp1=m1)
    for m5 in (2, 3, 4):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"min_mp5pct_{m5}", min_mp5=m5)
    for ifrac in (0.70, 0.80, 0.85, 0.90):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"min_int_frac_{ifrac:.2f}", min_int_frac=ifrac)

    print("\n=== 5. Higher Cutoff / Light Cutoff Sweeps ===")
    for c in (0.78, 0.80, 0.82, 0.85, 0.88):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"cutoff_{c:.2f}", cutoff=c)
    for lc in (0.80, 0.82, 0.85, 0.88):
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=f"light_cut_{lc:.2f}", light_cutoff=lc)

    print("\n=== 6. Promising Combinations ===")
    combos = [
        ("c78_pb65", dict(cutoff=0.78, pol_blend_w=0.65)),
        ("c78_pb60", dict(cutoff=0.78, pol_blend_w=0.60)),
        ("c78_pb50", dict(cutoff=0.78, pol_blend_w=0.50)),
        ("c80_pb65", dict(cutoff=0.80, pol_blend_w=0.65)),
        ("c80_pb60", dict(cutoff=0.80, pol_blend_w=0.60)),
        ("c80_pb50", dict(cutoff=0.80, pol_blend_w=0.50)),
        ("c82_pb65", dict(cutoff=0.82, pol_blend_w=0.65)),
        ("c82_pb50", dict(cutoff=0.82, pol_blend_w=0.50)),
        ("c78_pb65_lcos70", dict(cutoff=0.78, pol_blend_w=0.65, lcos_floor=0.70)),
        ("c78_pb65_lcos75", dict(cutoff=0.78, pol_blend_w=0.65, lcos_floor=0.75)),
        ("c80_pb65_lcos70", dict(cutoff=0.80, pol_blend_w=0.65, lcos_floor=0.70)),
        ("c75_pb60_lcos75", dict(cutoff=0.75, pol_blend_w=0.60, lcos_floor=0.75)),
        ("c75_pb50_lcos75", dict(cutoff=0.75, pol_blend_w=0.50, lcos_floor=0.75)),
        ("c78_pb60_mp1_4", dict(cutoff=0.78, pol_blend_w=0.60, min_mp1=4)),
        ("c80_pb65_mp1_4", dict(cutoff=0.80, pol_blend_w=0.65, min_mp1=4)),
        ("c78_lc85_pb65", dict(cutoff=0.78, light_cutoff=0.85, pol_blend_w=0.65)),
        ("c80_lc85_pb65", dict(cutoff=0.80, light_cutoff=0.85, pol_blend_w=0.65)),
        ("ent_lcos_c78_pb65", dict(metric="ent_lcos_hybrid", cutoff=0.78, pol_blend_w=0.65)),
        ("ent_lcos_c80_pb65", dict(metric="ent_lcos_hybrid", cutoff=0.80, pol_blend_w=0.65)),
        ("hyb_c80_pb65", dict(metric="hybrid", cutoff=0.80, pol_blend_w=0.65)),
        ("hyb_c82_pb60", dict(metric="hybrid", cutoff=0.82, pol_blend_w=0.60)),
    ]
    for cname, kw in combos:
        eval_rule(mols, ds_data, bl, masks, has_ref_mask, name=cname, **kw)


if __name__ == "__main__":
    main()
