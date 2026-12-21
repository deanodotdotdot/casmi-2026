"""Diagnostic script: anatomy of false promotions (noref) vs true hits (twins) on dev folds 0-4."""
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
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    TOL_DA,
    fragment_pair_cosines,
    pair_entropy_similarities,
    pair_matched_peaks,
    _prefix_below,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS


def count_frag_peaks(mz, off, prec, below=BELOW_PRECURSOR):
    n = len(off) - 1
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        out[i] = _prefix_below(mz[off[i]:off[i + 1]], float(prec[i]), float(below))
    return out


def analyze():
    cube_dir = INPUTS / "dev04_cube"
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    # Strict dev 0-4 filter
    dev_mols = mols[mols["fold"].astype(str) != "external_check"].copy()
    dev_mids = set(dev_mols["molecule_id"].astype(str))
    masks = judge.build_slice_masks(mols, tier="dev04")

    # Baseline wave_d_s4 per-molecule scores
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_per_mol.parquet").to_pandas()
    bl = bl.set_index("molecule_id")

    print("=== Baseline wave_d_s4 MRR@25 (dev 0-4) ===")
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl_al = bl.reindex(mids_all)
    for sname in ("np_0_4", "enveda_0_4", "enveda_light_le348", "np_cho", "np_chno", "np_both_polarities", "np_single_adduct", "gnps_0_4"):
        m = masks[sname]
        nr = np.nan_to_num(bl_al["rr_noref"].to_numpy(), nan=0.0)[m].mean()
        tw = np.nan_to_num(bl_al["rr_twins"].to_numpy(), nan=0.0)[m].mean()
        nl = np.nan_to_num(bl_al["rr_nolib"].to_numpy(), nan=0.0)[m].mean()
        print(f"  {sname:22s} (n={m.sum():4d}): noref={nr:.4f}  twins={tw:.4f}  nolib={nl:.4f}  lib_cost={nr-nl:+.4f}  twins_gain={tw-nl:+.4f}")

    # Now collect detailed per-candidate pair features for all dev04 candidates with a reference key
    r_frag_peaks = count_frag_peaks(ref.peak_mz, ref.spectrum_peak_starts, ref.spectrum_precursor_mz)
    rows_out = []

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
        q_frag_peaks = count_frag_peaks(spec["mz"], spec["off"], qprec)
        q_adducts = list(spec["adduct"])
        q_pol = np.array([1 if a.endswith("+") else -1 for a in q_adducts], dtype=np.int8)

        for mode in ("noref", "twins"):
            hide_path = run_dir / f"hide_{mode}.parquet"
            hidden, _ = LM.read_hide(hide_path, ds_mids, ref)

            n = len(mol_arr)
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

            def pair_stats(qs, rs, min_prec):
                if len(qs) == 0:
                    z = np.zeros(0, np.float64)
                    return z, z, np.zeros(0, np.int32)
                ent = pair_entropy_similarities(qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                                                ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                                                TOL_DA, BELOW_PRECURSOR, min_prec)
                cos = fragment_pair_cosines(qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                                            ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                                            TOL_DA, BELOW_PRECURSOR, min_prec)
                mp = pair_matched_peaks(qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                                        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                                        TOL_DA, BELOW_PRECURSOR, min_prec)
                return ent, cos, mp

            ent_e, cos_e, mp_e = pair_stats(es, er, False)
            ent_c, cos_c, mp_c = pair_stats(cs, cr, True)

            all_c = np.concatenate([ec, cc])
            all_s = np.concatenate([es, cs])
            all_r = np.concatenate([er, cr])
            all_ent = np.concatenate([ent_e, ent_c])
            all_cos = np.concatenate([cos_e, cos_c])
            all_mp = np.concatenate([mp_e, mp_c])
            all_is_cross = np.concatenate([np.zeros(len(ec), dtype=bool), np.ones(len(cc), dtype=bool)])

            # Apply current wave_d_s4 shrinkage (min_matched=2, or 4 for e180)
            mm = np.where(e180_mask[all_c], 4, 2)
            all_sim = np.where(all_mp >= mm, all_ent, all_ent * (all_mp / mm.astype(np.float64)))
            cut_per_cand = np.where(e180_mask, 0.90, 0.70)

            # Group by candidate
            if len(all_c) == 0:
                continue
            ord_c = np.argsort(all_c, kind="stable")
            all_c, all_s, all_r = all_c[ord_c], all_s[ord_c], all_r[ord_c]
            all_ent, all_cos, all_mp = all_ent[ord_c], all_cos[ord_c], all_mp[ord_c]
            all_is_cross, all_sim = all_is_cross[ord_c], all_sim[ord_c]

            seg = np.flatnonzero(np.r_[True, all_c[1:] != all_c[:-1]])
            ends = np.r_[seg[1:], len(all_c)]
            mol_meta = sub_m.set_index("molecule_id")

            for i0, i1 in zip(seg, ends):
                ci = int(all_c[i0])
                sims = all_sim[i0:i1]
                bi = int(np.argmax(sims))
                best_sim = float(sims[bi])
                if best_sim < 0.55 and not is_ans[ci]:
                    continue
                if best_sim < 0.55 and mode == "noref":
                    continue
                s_idx = all_s[i0:i1]
                r_idx = all_r[i0:i1]
                ents = all_ent[i0:i1]
                coss = all_cos[i0:i1]
                mps = all_mp[i0:i1]
                crosses = all_is_cross[i0:i1]

                # Per-polarity best similarity (among visible refs in that polarity)
                pols = q_pol[s_idx]
                pos_m = pols == 1
                neg_m = pols == -1
                best_pos = float(sims[pos_m].max()) if pos_m.any() else np.nan
                best_neg = float(sims[neg_m].max()) if neg_m.any() else np.nan
                min_pol = min(best_pos, best_neg) if (pos_m.any() and neg_m.any()) else np.nan

                # Per-query-spectrum best similarity (among query spectra that have a visible ref for this candidate)
                uniq_s = np.unique(s_idx)
                per_spec_best = [float(sims[s_idx == us].max()) for us in uniq_s]
                min_spec = min(per_spec_best)
                mean_spec = float(np.mean(per_spec_best))

                # Per-adduct best similarity
                q_ads = [q_adducts[us] for us in uniq_s]
                uniq_ads = sorted(set(q_ads))
                per_ad_best = [max(v for v, a in zip(per_spec_best, q_ads) if a == ua) for ua in uniq_ads]
                min_adduct = min(per_ad_best)

                mid = ds_mids[mol_arr[ci]]
                mm_row = mol_meta.loc[mid]
                rows_out.append({
                    "dataset": ds,
                    "mode": mode,
                    "molecule_id": mid,
                    "is_answer": bool(is_ans[ci]),
                    "e180": bool(e180_mask[ci]),
                    "promoted_base": bool(best_sim >= cut_per_cand[ci]),
                    "best_sim": best_sim,
                    "best_ent": float(ents[bi]),
                    "best_cos": float(coss[bi]),
                    "best_mp": int(mps[bi]),
                    "best_is_cross": bool(crosses[bi]),
                    "best_q_peaks": int(q_frag_peaks[s_idx[bi]]),
                    "best_r_peaks": int(r_frag_peaks[r_idx[bi]]),
                    "n_q_specs_matched": len(uniq_s),
                    "n_adducts_matched": len(uniq_ads),
                    "has_both_pol_ref": bool(pos_m.any() and neg_m.any()),
                    "min_pol_sim": min_pol,
                    "min_adduct_sim": min_adduct,
                    "min_spec_sim": min_spec,
                    "mean_spec_sim": mean_spec,
                    "neutral_mass": float(mm_row["neutral_mass"]),
                    "is_light": bool(mm_row["is_light_le348"]),
                    "polarity": str(mm_row["polarity"]),
                    "n_mol_spectra": int(mm_row["n_spectra"]),
                })

    df = pd.DataFrame(rows_out)
    out_p = Path(__file__).parent / "diag_candidates.parquet"
    df.to_parquet(out_p, index=False)
    print(f"\nSaved {len(df):,} candidate rows to {out_p}")

    # Analyze NP04 false promotions (noref, promoted_base, ~is_answer) vs true promotions (twins, promoted_base, is_answer)
    np_df = df[df["dataset"].isin(DC.NP_DATASETS)]
    fp = np_df[(np_df["mode"] == "noref") & (np_df["promoted_base"]) & (~np_df["is_answer"])]
    tp = np_df[(np_df["mode"] == "twins") & (np_df["promoted_base"]) & (np_df["is_answer"])]

    print(f"\n=== NP04 Promoted Candidates: FP (noref, n={len(fp)}, {fp['molecule_id'].nunique()} mols) vs TP (twins, n={len(tp)}, {tp['molecule_id'].nunique()} mols) ===")
    for col_name in ("best_sim", "best_cos", "best_mp", "best_q_peaks", "best_r_peaks", "mean_spec_sim", "min_spec_sim", "min_adduct_sim", "min_pol_sim"):
        f_vals = fp[col_name].dropna()
        t_vals = tp[col_name].dropna()
        print(
            f"  {col_name:16s} | FP (n={len(f_vals):4d}): p10={f_vals.quantile(.1):.3f} p25={f_vals.quantile(.25):.3f} med={f_vals.median():.3f} p75={f_vals.quantile(.75):.3f} "
            f"| TP (n={len(t_vals):4d}): p10={t_vals.quantile(.1):.3f} p25={t_vals.quantile(.25):.3f} med={t_vals.median():.3f} p75={t_vals.quantile(.75):.3f}"
        )

    print("\n=== Breakdown by best_mp (matched peaks) ===")
    for mp_cut in (2, 3, 4, 5, 6):
        f_lt = (fp["best_mp"] < mp_cut).mean()
        t_lt = (tp["best_mp"] < mp_cut).mean()
        f_l_lt = (fp[fp["is_light"]]["best_mp"] < mp_cut).mean()
        t_l_lt = (tp[tp["is_light"]]["best_mp"] < mp_cut).mean()
        print(f"  best_mp < {mp_cut}: NP FP={f_lt*100:5.1f}% TP={t_lt*100:5.1f}% | Light<=348 FP={f_l_lt*100:5.1f}% TP={t_l_lt*100:5.1f}%")

    print("\n=== Breakdown by best_is_cross ===")
    print(f"  cross-adduct: FP={fp['best_is_cross'].mean()*100:.1f}% ({fp['best_is_cross'].sum()}/{len(fp)})  TP={tp['best_is_cross'].mean()*100:.1f}% ({tp['best_is_cross'].sum()}/{len(tp)})")

    print("\n=== Breakdown by cross-polarity contradiction (when candidate has visible refs in BOTH polarities) ===")
    fp_bp = fp[fp["has_both_pol_ref"]]
    tp_bp = tp[tp["has_both_pol_ref"]]
    print(f"  has_both_pol_ref: FP={len(fp_bp)}/{len(fp)} ({len(fp_bp)/max(len(fp),1)*100:.1f}%)  TP={len(tp_bp)}/{len(tp)} ({len(tp_bp)/max(len(tp),1)*100:.1f}%)")
    for thr in (0.10, 0.20, 0.30, 0.40, 0.50):
        print(f"    min_pol_sim < {thr:.2f}: FP={(fp_bp['min_pol_sim'] < thr).mean()*100:5.1f}% ({(fp_bp['min_pol_sim'] < thr).sum()})  TP={(tp_bp['min_pol_sim'] < thr).mean()*100:5.1f}% ({(tp_bp['min_pol_sim'] < thr).sum()})")

    print("\n=== Breakdown by multi-adduct contradiction (when candidate has visible refs in >=2 query adducts) ===")
    fp_ma = fp[fp["n_adducts_matched"] >= 2]
    tp_ma = tp[tp["n_adducts_matched"] >= 2]
    print(f"  n_adducts_matched>=2: FP={len(fp_ma)}/{len(fp)} ({len(fp_ma)/max(len(fp),1)*100:.1f}%)  TP={len(tp_ma)}/{len(tp)} ({len(tp_ma)/max(len(tp),1)*100:.1f}%)")
    for thr in (0.10, 0.20, 0.30, 0.40, 0.50):
        print(f"    min_adduct_sim < {thr:.2f}: FP={(fp_ma['min_adduct_sim'] < thr).mean()*100:5.1f}% ({(fp_ma['min_adduct_sim'] < thr).sum()})  TP={(tp_ma['min_adduct_sim'] < thr).mean()*100:5.1f}% ({(tp_ma['min_adduct_sim'] < thr).sum()})")

    print("\n=== Breakdown by best_cos (fragment cosine of best entropy pair) ===")
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
        print(f"    best_cos < {thr:.2f}: FP={(fp['best_cos'] < thr).mean()*100:5.1f}%  TP={(tp['best_cos'] < thr).mean()*100:5.1f}%")

    print("\n=== Breakdown by best_sim (entropy) ===")
    for thr in (0.75, 0.80, 0.85, 0.90):
        print(f"    best_sim < {thr:.2f}: FP={(fp['best_sim'] < thr).mean()*100:5.1f}%  TP={(tp['best_sim'] < thr).mean()*100:5.1f}% | Light FP={(fp[fp['is_light']]['best_sim'] < thr).mean()*100:5.1f}% TP={(tp[tp['is_light']]['best_sim'] < thr).mean()*100:5.1f}%")


if __name__ == "__main__":
    analyze()
