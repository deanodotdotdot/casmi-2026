"""Diagnostic script: anatomy of RESIDUAL false promotions (noref) vs true hits (twins)
on `wave_d_s4_t1a` (dev folds 0-4 only; zero CASMI files read).
"""
from __future__ import annotations

import os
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
from pipeline.isomer_rank import library_match as LM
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
def _pair_coverage_one(am, ai, ap, bm, bi, bp, tol, below_precursor):
    """Return (q_int_frac, r_int_frac, q_bp_matched, r_bp_matched, mp_1pct, mp_5pct, n_q_peaks, n_r_peaks)."""
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0, 0, 0, 0, na, nb
    am = am[:na]
    bm = bm[:nb]

    q_tot = 0.0
    q_max = 0.0
    q_bp = -1
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            q_tot += v
            if v > q_max:
                q_max = v
                q_bp = i
    r_tot = 0.0
    r_max = 0.0
    r_bp = -1
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            r_tot += v
            if v > r_max:
                r_max = v
                r_bp = j
    if q_tot <= 0.0 or r_tot <= 0.0:
        return 0.0, 0.0, 0, 0, 0, 0, na, nb

    # Count candidate pairs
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
        return 0.0, 0.0, 0, 0, 0, 0, na, nb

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
                w[k] = np.sqrt(ai[i]) * np.sqrt(bi[j])
                k += 1
            j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    q_m = 0.0
    r_m = 0.0
    q_bp_m = 0
    r_bp_m = 0
    mp_1 = 0
    mp_5 = 0
    q_thr1 = 0.01 * q_max
    r_thr1 = 0.01 * r_max
    q_thr5 = 0.05 * q_max
    r_thr5 = 0.05 * r_max
    for t in range(n):
        p = order[t]
        ii = pi[p]
        jj = pj[p]
        if used_a[ii] or used_b[jj]:
            continue
        used_a[ii] = True
        used_b[jj] = True
        q_m += ai[ii]
        r_m += bi[jj]
        if ii == q_bp:
            q_bp_m = 1
        if jj == r_bp:
            r_bp_m = 1
        if ai[ii] >= q_thr1 and bi[jj] >= r_thr1:
            mp_1 += 1
        if ai[ii] >= q_thr5 and bi[jj] >= r_thr5:
            mp_5 += 1
    return q_m / q_tot, r_m / r_tot, q_bp_m, r_bp_m, mp_1, mp_5, na, nb


@njit(parallel=True, cache=True)
def _pair_coverage_batch(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    n = q.shape[0]
    q_frac = np.empty(n, np.float64)
    r_frac = np.empty(n, np.float64)
    q_bp = np.empty(n, np.int8)
    r_bp = np.empty(n, np.int8)
    mp1 = np.empty(n, np.int32)
    mp5 = np.empty(n, np.int32)
    nq = np.empty(n, np.int32)
    nr = np.empty(n, np.int32)
    for p in prange(n):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        qf, rf, qb, rb, m1, m5, na, nb = _pair_coverage_one(
            qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
            rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp,
            tol, below_precursor,
        )
        q_frac[p] = qf
        r_frac[p] = rf
        q_bp[p] = qb
        r_bp[p] = rb
        mp1[p] = m1
        mp5[p] = m5
        nq[p] = na
        nr[p] = nb
    return q_frac, r_frac, q_bp, r_bp, mp1, mp5, nq, nr


def analyze():
    cube_dir = INPUTS / "dev04_cube"
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    dev_mols = mols[mols["fold"].astype(str) != "external_check"].copy()
    masks = judge.build_slice_masks(mols, tier="dev04")

    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas().set_index("molecule_id")
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl_al = bl.reindex(mids_all)

    print("=== Baseline wave_d_s4_t1a MRR@25 (dev 0-4) ===")
    for sname in (
        "np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench",
        "np_cho", "np_chno", "np_both_polarities", "np_single_adduct",
        "dev_pubchem_only", "gnps_0_4", "dev_0_4",
    ):
        m = masks[sname]
        nr = np.nan_to_num(bl_al["rr_noref"].to_numpy(), nan=0.0)[m].mean()
        tw = np.nan_to_num(bl_al["rr_twins"].to_numpy(), nan=0.0)[m].mean()
        nl = np.nan_to_num(bl_al["rr_nolib"].to_numpy(), nan=0.0)[m].mean()
        n_harmed = int(((np.nan_to_num(bl_al["rr_noref"].to_numpy(), nan=0.0) < np.nan_to_num(bl_al["rr_nolib"].to_numpy(), nan=0.0) - 1e-12) & m).sum())
        print(
            f"  {sname:22s} (n={m.sum():4d}): noref={nr:.4f}  twins={tw:.4f}  nolib={nl:.4f}  "
            f"lib_cost={nr-nl:+.4f}  twins_gain={tw-nl:+.4f}  harmed_mols={n_harmed}"
        )

    rows_out = []
    has_ref_twins_mids = set()

    for ds in DC.DEV_DATASETS:
        sub_m = dev_mols[dev_mols["dataset"] == ds]
        ds_mids = sorted(sub_m["molecule_id"].astype(str).tolist())
        ds_mid_set = set(ds_mids)
        sub_c = base[(base["dataset"] == ds) & (base["molecule_id"].astype(str).isin(ds_mid_set))].copy().reset_index(drop=True)
        mol_map = {m: i for i, m in enumerate(ds_mids)}
        mol_arr = sub_c["molecule_id"].astype(str).map(mol_map).to_numpy(np.int64)
        keys = sub_c["key"].astype(str).tolist()
        key_index = ref.key_index(keys)
        e180_mask = sub_c["e180_mask"].to_numpy(bool)
        is_ans = sub_c["is_answer"].to_numpy(bool)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), ds_mids)
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        q_adducts = list(spec["adduct"])
        q_pol = LM._adduct_polarities(q_adducts)

        cand = np.flatnonzero(key_index >= 0)
        smol = spec["mol"]
        order = np.argsort(smol, kind="stable")
        n_mol = len(ds_mids)
        per = np.bincount(smol, minlength=n_mol)
        first = np.r_[0, np.cumsum(per)][:-1]
        acode = np.array([ref.adduct_code.get(a, -1) for a in q_adducts], np.int64)
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in q_adducts], np.int64)
        k = per[mol_arr[cand]]
        base_cand = np.repeat(cand, k)
        base_spec = order[np.repeat(first[mol_arr[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

        mol_meta = sub_m.set_index("molecule_id")

        for mode in ("noref", "twins"):
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", ds_mids, ref)

            def expand(ic, ispec, ref_acodes):
                start, stop = ref.groups(key_index[ic], ref_acodes)
                has = stop > start
                ic, ispec, start, stop = ic[has], ispec[has], start[has], stop[has]
                m = stop - start
                if len(m) == 0:
                    return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
                pi = np.repeat(np.arange(len(ic)), m)
                pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
                pc_arr, ps_arr = ic[pi], ispec[pi]
                shown = ~np.isin(mol_arr[pc_arr] * ref.n + pr, hidden)
                return pc_arr[shown], ps_arr[shown], pr[shown]

            ec, es, er = expand(base_cand, base_spec, acode[base_spec])
            cc, cs, cr = expand(base_cand, base_spec, compat[base_spec])

            def pstats(qs, rs, min_prec):
                if len(qs) == 0:
                    z = np.zeros(0, np.float64)
                    zi = np.zeros(0, np.int32)
                    z8 = np.zeros(0, np.int8)
                    return z, z, zi, z, z, z8, z8, zi, zi, zi, zi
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
                mp = pair_matched_peaks(
                    qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, min_prec,
                )
                qf, rf, qb, rb, m1, m5, nq, nr = _pair_coverage_batch(
                    np.asarray(qs, np.int64), np.asarray(rs, np.int64),
                    np.asarray(spec["mz"]), np.asarray(spec["it"]), np.asarray(spec["off"]), qprec,
                    np.asarray(ref.peak_mz), np.asarray(ref.peak_intensity), np.asarray(ref.spectrum_peak_starts),
                    np.asarray(ref.spectrum_precursor_mz, np.float64),
                    float(TOL_DA), float(BELOW_PRECURSOR), bool(min_prec),
                )
                return ent, cos, mp, qf, rf, qb, rb, m1, m5, nq, nr

            se = pstats(es, er, False)
            sc = pstats(cs, cr, True)

            all_c = np.concatenate([ec, cc])
            all_s = np.concatenate([es, cs])
            all_r = np.concatenate([er, cr])
            all_is_cross = np.concatenate([np.zeros(len(ec), dtype=bool), np.ones(len(cc), dtype=bool)])
            all_ent = np.concatenate([se[0], sc[0]])
            all_cos = np.concatenate([se[1], sc[1]])
            all_mp = np.concatenate([se[2], sc[2]])
            all_qf = np.concatenate([se[3], sc[3]])
            all_rf = np.concatenate([se[4], sc[4]])
            all_qb = np.concatenate([se[5], sc[5]])
            all_rb = np.concatenate([se[6], sc[6]])
            all_m1 = np.concatenate([se[7], sc[7]])
            all_m5 = np.concatenate([se[8], sc[8]])
            all_nq = np.concatenate([se[9], sc[9]])
            all_nr = np.concatenate([se[10], sc[10]])

            # Track has_ref_twins (answer has >=1 visible ref pair in twins)
            if mode == "twins" and len(all_c):
                ans_c = np.unique(all_c[is_ans[all_c]])
                for ci in ans_c:
                    has_ref_twins_mids.add(ds_mids[mol_arr[ci]])

            # wave_d_s4_t1a pair similarity: min_matched=4 (and 4 for e180)
            all_sim = np.where(all_mp >= 4, all_ent, all_ent * (all_mp / 4.0))
            cut_per_cand = np.where(e180_mask, 0.90, 0.75)

            if len(all_c) == 0:
                continue
            ord_c = np.argsort(all_c, kind="stable")
            all_c = all_c[ord_c]
            all_s = all_s[ord_c]
            all_r = all_r[ord_c]
            all_is_cross = all_is_cross[ord_c]
            all_ent = all_ent[ord_c]
            all_cos = all_cos[ord_c]
            all_mp = all_mp[ord_c]
            all_qf = all_qf[ord_c]
            all_rf = all_rf[ord_c]
            all_qb = all_qb[ord_c]
            all_rb = all_rb[ord_c]
            all_m1 = all_m1[ord_c]
            all_m5 = all_m5[ord_c]
            all_nq = all_nq[ord_c]
            all_nr = all_nr[ord_c]
            all_sim = all_sim[ord_c]

            seg = np.flatnonzero(np.r_[True, all_c[1:] != all_c[:-1]])
            ends = np.r_[seg[1:], len(all_c)]

            for i0, i1 in zip(seg, ends):
                ci = int(all_c[i0])
                sims = all_sim[i0:i1]
                s_idx = all_s[i0:i1]
                pols = q_pol[s_idx]
                pos_m = pols == 1
                neg_m = pols == -1
                best_pos = float(sims[pos_m].max()) if pos_m.any() else np.nan
                best_neg = float(sims[neg_m].max()) if neg_m.any() else np.nan
                has_both_pol = bool(pos_m.any() and neg_m.any())
                if has_both_pol:
                    t1a_lib = 0.75 * max(best_pos, best_neg) + 0.25 * min(best_pos, best_neg)
                    min_pol = min(best_pos, best_neg)
                else:
                    t1a_lib = float(sims.max())
                    min_pol = np.nan

                promoted_t1a = bool(t1a_lib >= cut_per_cand[ci])
                if not promoted_t1a:
                    continue

                bi = int(np.argmax(sims))
                ents = all_ent[i0:i1]
                coss = all_cos[i0:i1]
                mps = all_mp[i0:i1]
                crosses = all_is_cross[i0:i1]

                # Per-query-spectrum best similarity
                uniq_s = np.unique(s_idx)
                per_spec_best = np.array([float(sims[s_idx == us].max()) for us in uniq_s])
                per_spec_pol = q_pol[uniq_s]
                per_spec_add = [q_adducts[us] for us in uniq_s]

                # Same-polarity multi-spectrum & multi-adduct consistency
                same_pol_spec_min = np.nan
                same_pol_add_min = np.nan
                n_same_pol_specs = 0
                n_same_pol_adds = 0
                for pval in (1, -1):
                    pm = per_spec_pol == pval
                    if int(pm.sum()) >= 2:
                        n_same_pol_specs = max(n_same_pol_specs, int(pm.sum()))
                        v_min = float(per_spec_best[pm].min())
                        same_pol_spec_min = v_min if np.isnan(same_pol_spec_min) else min(same_pol_spec_min, v_min)
                    adds_p = sorted(set(a for a, pv in zip(per_spec_add, per_spec_pol) if pv == pval))
                    if len(adds_p) >= 2:
                        n_same_pol_adds = max(n_same_pol_adds, len(adds_p))
                        add_bests = [max(v for v, a, pv in zip(per_spec_best, per_spec_add, per_spec_pol) if pv == pval and a == ua) for ua in adds_p]
                        v_min = float(min(add_bests))
                        same_pol_add_min = v_min if np.isnan(same_pol_add_min) else min(same_pol_add_min, v_min)

                # Per-adduct best across all polarities
                uniq_ads = sorted(set(per_spec_add))
                per_ad_best = [max(v for v, a in zip(per_spec_best, per_spec_add) if a == ua) for ua in uniq_ads]

                # Exact vs cross
                exact_m = ~crosses
                best_exact_sim = float(sims[exact_m].max()) if exact_m.any() else np.nan
                best_cross_sim = float(sims[crosses].max()) if crosses.any() else np.nan

                # Multi-ref consistency for the winning query spectrum
                bs_mask = s_idx == s_idx[bi]
                n_refs_bs = int(bs_mask.sum())
                med_ref_bs = float(np.median(sims[bs_mask]))

                mid = ds_mids[mol_arr[ci]]
                mm_row = mol_meta.loc[mid]
                # How much MRR did this molecule lose in noref vs nolib?
                rr_nr = float(bl_al.at[mid, "rr_noref"]) if np.isfinite(bl_al.at[mid, "rr_noref"]) else 0.0
                rr_nl = float(bl_al.at[mid, "rr_nolib"]) if np.isfinite(bl_al.at[mid, "rr_nolib"]) else 0.0

                rows_out.append({
                    "dataset": ds,
                    "mode": mode,
                    "molecule_id": mid,
                    "is_answer": bool(is_ans[ci]),
                    "e180": bool(e180_mask[ci]),
                    "t1a_lib": t1a_lib,
                    "best_sim": float(sims[bi]),
                    "best_ent": float(ents[bi]),
                    "best_cos": float(coss[bi]),
                    "max_cos": float(coss.max()),
                    "best_hybrid": 0.5 * (float(ents[bi]) + float(coss[bi])),
                    "ent_minus_cos": float(ents[bi] - coss[bi]),
                    "best_mp": int(mps[bi]),
                    "best_mp_1pct": int(all_m1[i0:i1][bi]),
                    "best_mp_5pct": int(all_m5[i0:i1][bi]),
                    "best_q_int_frac": float(all_qf[i0:i1][bi]),
                    "best_r_int_frac": float(all_rf[i0:i1][bi]),
                    "best_min_int_frac": float(min(all_qf[i0:i1][bi], all_rf[i0:i1][bi])),
                    "best_q_bp": int(all_qb[i0:i1][bi]),
                    "best_r_bp": int(all_rb[i0:i1][bi]),
                    "best_both_bp": int(all_qb[i0:i1][bi] and all_rb[i0:i1][bi]),
                    "best_nq": int(all_nq[i0:i1][bi]),
                    "best_nr": int(all_nr[i0:i1][bi]),
                    "best_is_cross": bool(crosses[bi]),
                    "has_exact_ref": bool(exact_m.any()),
                    "best_exact_sim": best_exact_sim,
                    "best_cross_sim": best_cross_sim,
                    "has_both_pol_ref": has_both_pol,
                    "min_pol_sim": min_pol,
                    "n_q_specs_matched": len(uniq_s),
                    "min_spec_sim": float(per_spec_best.min()),
                    "mean_spec_sim": float(per_spec_best.mean()),
                    "n_adducts_matched": len(uniq_ads),
                    "min_adduct_sim": float(min(per_ad_best)),
                    "n_same_pol_specs": n_same_pol_specs,
                    "same_pol_spec_min": same_pol_spec_min,
                    "n_same_pol_adds": n_same_pol_adds,
                    "same_pol_add_min": same_pol_add_min,
                    "n_refs_best_spec": n_refs_bs,
                    "med_ref_best_spec": med_ref_bs,
                    "is_light": bool(mm_row["is_light_le348"]),
                    "elem_class": str(mm_row.get("element_class", "")),
                    "mol_mrr_loss": rr_nr - rr_nl,
                })

    df = pd.DataFrame(rows_out)
    out_dir = ROOT / "build" / "t1a_lib_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "residual_promoted_t1a.parquet", index=False)
    print(f"\nSaved {len(df):,} promoted rows under wave_d_s4_t1a to {out_dir / 'residual_promoted_t1a.parquet'}")

    # has_ref_twins stats
    has_ref_mask = np.array([m in has_ref_twins_mids for m in mids_all], dtype=bool)
    print("\n=== Baseline wave_d_s4_t1a has_ref_twins (molecules whose answer has >=1 visible ref in twins) ===")
    for sname in ("np_0_4", "enveda_0_4", "dev_0_4"):
        m = masks[sname] & has_ref_mask
        tw = np.nan_to_num(bl_al["rr_twins"].to_numpy(), nan=0.0)[m].mean()
        nl = np.nan_to_num(bl_al["rr_nolib"].to_numpy(), nan=0.0)[m].mean()
        print(f"  {sname:14s} has_ref_twins (n={m.sum():4d}): twins={tw:.4f}  nolib={nl:.4f}  twins_gain={tw-nl:+.4f}")

    # Compare FP (noref, ~is_answer) vs TP (twins, is_answer) on NP04
    np_df = df[df["dataset"].isin(DC.NP_DATASETS)]
    fp = np_df[(np_df["mode"] == "noref") & (~np_df["is_answer"])]
    tp = np_df[(np_df["mode"] == "twins") & (np_df["is_answer"])]

    print(f"\n=== NP04 RESIDUAL Promoted on wave_d_s4_t1a: FP (n={len(fp)}, {fp['molecule_id'].nunique()} mols) vs TP (n={len(tp)}, {tp['molecule_id'].nunique()} mols) ===")
    cols = [
        "t1a_lib", "best_ent", "best_cos", "best_hybrid", "ent_minus_cos",
        "best_mp", "best_mp_1pct", "best_mp_5pct",
        "best_q_int_frac", "best_r_int_frac", "best_min_int_frac",
        "min_pol_sim", "min_spec_sim", "min_adduct_sim",
        "same_pol_spec_min", "same_pol_add_min", "med_ref_best_spec",
    ]
    for c in cols:
        fv = fp[c].dropna()
        tv = tp[c].dropna()
        if len(fv) == 0 or len(tv) == 0:
            continue
        print(
            f"  {c:18s} | FP(n={len(fv):4d}): p10={fv.quantile(.1):.3f} p25={fv.quantile(.25):.3f} med={fv.median():.3f} p75={fv.quantile(.75):.3f} "
            f"| TP(n={len(tv):4d}): p10={tv.quantile(.1):.3f} p25={tv.quantile(.25):.3f} med={tv.median():.3f} p75={tv.quantile(.75):.3f}"
        )

    print("\n=== Mechanism Breakdown (NP04 FP vs TP) ===")
    print(f"  1. Dual-metric (best_cos):")
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.75):
        print(f"     best_cos < {thr:.2f}:      FP={(fp['best_cos']<thr).mean()*100:5.1f}% ({(fp['best_cos']<thr).sum():3d})  TP={(tp['best_cos']<thr).mean()*100:5.1f}% ({(tp['best_cos']<thr).sum():3d})")
    for thr in (0.65, 0.70, 0.75, 0.80):
        print(f"     best_hybrid < {thr:.2f}:   FP={(fp['best_hybrid']<thr).mean()*100:5.1f}% ({(fp['best_hybrid']<thr).sum():3d})  TP={(tp['best_hybrid']<thr).mean()*100:5.1f}% ({(tp['best_hybrid']<thr).sum():3d})")

    print(f"  2. Cross-adduct:")
    print(f"     best_is_cross:        FP={fp['best_is_cross'].mean()*100:5.1f}% ({fp['best_is_cross'].sum():3d})  TP={tp['best_is_cross'].mean()*100:5.1f}% ({tp['best_is_cross'].sum():3d})")
    print(f"     cross & !has_exact:   FP={(fp['best_is_cross'] & ~fp['has_exact_ref']).mean()*100:5.1f}% ({(fp['best_is_cross'] & ~fp['has_exact_ref']).sum():3d})  TP={(tp['best_is_cross'] & ~tp['has_exact_ref']).mean()*100:5.1f}% ({(tp['best_is_cross'] & ~tp['has_exact_ref']).sum():3d})")

    print(f"  3. Matched peaks & significant peaks:")
    for thr in (4, 5, 6, 7):
        print(f"     best_mp < {thr}:          FP={(fp['best_mp']<thr).mean()*100:5.1f}% ({(fp['best_mp']<thr).sum():3d})  TP={(tp['best_mp']<thr).mean()*100:5.1f}% ({(tp['best_mp']<thr).sum():3d})")
    for thr in (2, 3, 4, 5):
        print(f"     best_mp_1pct < {thr}:     FP={(fp['best_mp_1pct']<thr).mean()*100:5.1f}% ({(fp['best_mp_1pct']<thr).sum():3d})  TP={(tp['best_mp_1pct']<thr).mean()*100:5.1f}% ({(tp['best_mp_1pct']<thr).sum():3d})")
    for thr in (2, 3, 4):
        print(f"     best_mp_5pct < {thr}:     FP={(fp['best_mp_5pct']<thr).mean()*100:5.1f}% ({(fp['best_mp_5pct']<thr).sum():3d})  TP={(tp['best_mp_5pct']<thr).mean()*100:5.1f}% ({(tp['best_mp_5pct']<thr).sum():3d})")

    print(f"  4. Intensity coverage & base peak match:")
    print(f"     !q_bp matched:        FP={(fp['best_q_bp']==0).mean()*100:5.1f}% ({(fp['best_q_bp']==0).sum():3d})  TP={(tp['best_q_bp']==0).mean()*100:5.1f}% ({(tp['best_q_bp']==0).sum():3d})")
    print(f"     !r_bp matched:        FP={(fp['best_r_bp']==0).mean()*100:5.1f}% ({(fp['best_r_bp']==0).sum():3d})  TP={(tp['best_r_bp']==0).mean()*100:5.1f}% ({(tp['best_r_bp']==0).sum():3d})")
    print(f"     !both_bp matched:     FP={(fp['best_both_bp']==0).mean()*100:5.1f}% ({(fp['best_both_bp']==0).sum():3d})  TP={(tp['best_both_bp']==0).mean()*100:5.1f}% ({(tp['best_both_bp']==0).sum():3d})")
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
        print(f"     min_int_frac < {thr:.2f}:  FP={(fp['best_min_int_frac']<thr).mean()*100:5.1f}% ({(fp['best_min_int_frac']<thr).sum():3d})  TP={(tp['best_min_int_frac']<thr).mean()*100:5.1f}% ({(tp['best_min_int_frac']<thr).sum():3d})")

    print(f"  5. Multi-polarity / multi-adduct / multi-spectrum consistency:")
    fp_bp = fp[fp["has_both_pol_ref"]]
    tp_bp = tp[tp["has_both_pol_ref"]]
    print(f"     has_both_pol_ref:     FP={len(fp_bp)}/{len(fp)} ({len(fp_bp)/max(len(fp),1)*100:.1f}%)  TP={len(tp_bp)}/{len(tp)} ({len(tp_bp)/max(len(tp),1)*100:.1f}%)")
    for thr in (0.40, 0.50, 0.60, 0.65, 0.70):
        print(f"       min_pol < {thr:.2f}:     FP={(fp_bp['min_pol_sim']<thr).mean()*100:5.1f}% ({(fp_bp['min_pol_sim']<thr).sum():3d})  TP={(tp_bp['min_pol_sim']<thr).mean()*100:5.1f}% ({(tp_bp['min_pol_sim']<thr).sum():3d})")
    fp_sp = fp[fp["n_same_pol_specs"] >= 2]
    tp_sp = tp[tp["n_same_pol_specs"] >= 2]
    print(f"     n_same_pol_specs>=2:  FP={len(fp_sp)}/{len(fp)} ({len(fp_sp)/max(len(fp),1)*100:.1f}%)  TP={len(tp_sp)}/{len(tp)} ({len(tp_sp)/max(len(tp),1)*100:.1f}%)")
    for thr in (0.40, 0.50, 0.60, 0.70):
        print(f"       same_pol_spec<{thr:.2f}: FP={(fp_sp['same_pol_spec_min']<thr).mean()*100:5.1f}% ({(fp_sp['same_pol_spec_min']<thr).sum():3d})  TP={(tp_sp['same_pol_spec_min']<thr).mean()*100:5.1f}% ({(tp_sp['same_pol_spec_min']<thr).sum():3d})")
    fp_sa = fp[fp["n_same_pol_adds"] >= 2]
    tp_sa = tp[tp["n_same_pol_adds"] >= 2]
    print(f"     n_same_pol_adds>=2:   FP={len(fp_sa)}/{len(fp)} ({len(fp_sa)/max(len(fp),1)*100:.1f}%)  TP={len(tp_sa)}/{len(tp)} ({len(tp_sa)/max(len(tp),1)*100:.1f}%)")
    for thr in (0.40, 0.50, 0.60, 0.70):
        if len(fp_sa) and len(tp_sa):
            print(f"       same_pol_add<{thr:.2f}:  FP={(fp_sa['same_pol_add_min']<thr).mean()*100:5.1f}% ({(fp_sa['same_pol_add_min']<thr).sum():3d})  TP={(tp_sa['same_pol_add_min']<thr).mean()*100:5.1f}% ({(tp_sa['same_pol_add_min']<thr).sum():3d})")

    print(f"  6. Higher t1a_lib threshold:")
    for thr in (0.78, 0.80, 0.82, 0.85, 0.88):
        print(f"     t1a_lib < {thr:.2f}:       FP={(fp['t1a_lib']<thr).mean()*100:5.1f}% ({(fp['t1a_lib']<thr).sum():3d})  TP={(tp['t1a_lib']<thr).mean()*100:5.1f}% ({(tp['t1a_lib']<thr).sum():3d})")


if __name__ == "__main__":
    analyze()
