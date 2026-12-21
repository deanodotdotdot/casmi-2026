"""Fast exact prototype sweep of safer hard-promotion library rules on dev04_cube (folds 0-4 only)."""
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
    TOL_DA,
    pair_entropy_similarities,
    pair_matched_peaks,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS


def precompute_data():
    cube_dir = INPUTS / "dev04_cube"
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    spec_s4 = judge.preset_arrangement("wave_d_s4", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec_s4)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

    # Compute exact wave_d_s4 total scores for every row in base_candidates (matching judge.score_arrangement_on_cube)
    w_ship = combiner.resolve(spec_s4["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(Path(spec_s4["combiner_json"]))

    rk_parts = [judge._resolve_col(channels, base, ref) for ref in spec_s4["ranker_cols"]]
    gl_full = judge._resolve_col(channels, base, spec_s4["glacier_col"])
    f1_full = judge._resolve_col(channels, base, spec_s4["flare_v1_col"])
    f2_full = judge._resolve_col(channels, base, spec_s4["flare_v2_col"])
    ic_full = judge._resolve_col(channels, base, spec_s4["iceberg_col"])

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    ds_col = base["dataset"].astype(str).to_numpy()
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))

    ds_data = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        ds_mids = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(ds_mids)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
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

        # Match judge.score_arrangement_on_cube exact score calculation
        mol_regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in ds_mids]
        mol_masses = np.array([float(mol_meta_by_id.at[m, "neutral_mass"]) for m in ds_mids], dtype=np.float64)
        mol_is_light = np.array([bool(mol_meta_by_id.at[m, "is_light_le348"]) for m in ds_mids], dtype=bool)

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

        # Now precompute raw library pairs for noref and twins
        keys = sub["key"].astype(str).tolist()
        key_index = ref.key_index(keys)
        e180_mask = sub["e180_mask"].to_numpy(bool)
        is_ans = sub["is_answer"].to_numpy(bool)
        formula_rank = sub["formula_rank"].to_numpy(np.int64)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), ds_mids)
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        q_adducts = list(spec["adduct"])
        q_pol = np.array([1 if a.endswith("+") else -1 for a in q_adducts], dtype=np.int8)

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
                    return np.zeros(0, np.float64), np.zeros(0, np.int32)
                ent = pair_entropy_similarities(qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                                                ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                                                TOL_DA, BELOW_PRECURSOR, min_prec)
                mp_arr = pair_matched_peaks(qs, rs, spec["mz"], spec["it"], spec["off"], qprec,
                                            ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                                            TOL_DA, BELOW_PRECURSOR, min_prec)
                return ent, mp_arr

            ent_e, mp_e = pstats(es, er, False)
            ent_c, mp_c = pstats(cs, cr, True)
            all_c = np.concatenate([ec, cc])
            all_s = np.concatenate([es, cs])
            all_ent = np.concatenate([ent_e, ent_c])
            all_mp = np.concatenate([mp_e, mp_c])
            all_pol = q_pol[all_s]
            all_qprec = qprec[all_s]
            mode_pairs[mode] = (all_c, all_s, all_ent, all_mp, all_pol, all_qprec)

        ds_data[ds] = {
            "mids": ds_mids,
            "n_mol": n_mol,
            "mol_arr": mol_arr,
            "total": total,
            "formula_rank": formula_rank,
            "is_ans": is_ans,
            "e180_mask": e180_mask,
            "mol_is_light": mol_is_light,
            "mol_masses": mol_masses,
            "mode_pairs": mode_pairs,
        }

    return mols, ds_data


def eval_rule(
    mols,
    ds_data,
    bl_df,
    masks,
    *,
    name: str,
    cutoff: float = 0.70,
    light_cutoff: float | None = None,
    light_mass_da: float = 348.0,
    min_matched: int = 2,
    light_min_matched: int | None = None,
    hard_min_matched: bool = False,
    pol_blend_w: float = 1.0,  # 1.0 = pure max, 0.5 = mean(pos, neg) when both pols have visible refs
    pol_min_floor: float = 0.0,  # if both pols have visible refs and min(pos, neg) < floor, cap sim at 0
    tie_band: float = 0.0,
    both_pol_cutoff: float | None = None,
):
    mids_all = mols["molecule_id"].astype(str).tolist()
    res = {f"{k}_{m}": {} for m in ("noref", "twins") for k in ("place", "rr")}

    for ds, d in ds_data.items():
        n = len(d["mol_arr"])
        e180 = d["e180_mask"]
        row_light = d["mol_masses"][d["mol_arr"]] <= light_mass_da
        row_mm = np.full(n, int(min_matched), dtype=np.int64)
        if light_min_matched is not None:
            row_mm = np.where(row_light, int(light_min_matched), row_mm)
        row_mm = np.where(e180, np.maximum(4, row_mm), row_mm)

        row_cut = np.full(n, float(cutoff), dtype=np.float64)
        if light_cutoff is not None:
            row_cut = np.where(row_light, float(light_cutoff), row_cut)

        for mode in ("noref", "twins"):
            all_c, all_s, all_ent, all_mp, all_pol, all_qprec = d["mode_pairs"][mode]
            mm = row_mm[all_c]
            if hard_min_matched:
                sim = np.where(all_mp >= mm, all_ent, 0.0)
            else:
                sim = np.where(all_mp >= mm, all_ent, all_ent * (all_mp / np.maximum(mm.astype(np.float64), 1.0)))

            lib = np.full(n, np.nan, dtype=np.float64)
            has_both_pol = np.zeros(n, dtype=bool)
            if len(sim):
                pos_m = all_pol == 1
                neg_m = all_pol == -1
                top_pos = np.full(n, -np.inf)
                top_neg = np.full(n, -np.inf)
                if pos_m.any():
                    np.fmax.at(top_pos, all_c[pos_m], sim[pos_m])
                if neg_m.any():
                    np.fmax.at(top_neg, all_c[neg_m], sim[neg_m])
                has_p = np.isfinite(top_pos)
                has_n = np.isfinite(top_neg)
                has_both_pol = has_p & has_n
                got = has_p | has_n
                top_any = np.fmax(top_pos, top_neg)
                if pol_blend_w < 1.0 or pol_min_floor > 0.0:
                    lo = np.minimum(top_pos, top_neg)
                    hi = np.maximum(top_pos, top_neg)
                    comb = pol_blend_w * hi + (1.0 - pol_blend_w) * lo
                    if pol_min_floor > 0.0:
                        comb = np.where(lo < pol_min_floor, 0.0, comb)
                    top_any = np.where(has_both_pol, comb, top_any)
                lib[got] = top_any[got]

            eff_cut = row_cut.copy()
            if both_pol_cutoff is not None:
                eff_cut = np.where(has_both_pol, np.maximum(eff_cut, float(both_pol_cutoff)), eff_cut)
            eff_cut = np.where(e180, np.maximum(0.90, eff_cut), eff_cut)

            perm, _ = score.order(d["mol_arr"], np.nan_to_num(d["total"], nan=-1e9), d["formula_rank"], lib, eff_cut, library_tie_band=tie_band)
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

    # Compare against frozen wave_d_s4 baseline on key slices
    out_metrics = {}
    for mode in ("noref", "twins"):
        b_rr = np.nan_to_num(bl_df[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        b_pl = bl_df[f"place_{mode}"].to_numpy(np.float64)
        v_rr = np.array([res[f"rr_{mode}"].get(m, 0.0) for m in mids_all], dtype=np.float64)
        v_pl = np.array([res[f"place_{mode}"].get(m, np.nan) for m in mids_all], dtype=np.float64)
        for sname in ("np_0_4", "enveda_0_4", "enveda_light_le348", "np_cho", "np_chno", "np_both_polarities", "dev_pubchem_only", "gnps_0_4"):
            m = masks[sname]
            out_metrics[(mode, sname)] = judge.paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=2000)

    def fmt(mode, sname):
        r = out_metrics[(mode, sname)]
        return f"{r['diff']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]"

    # Check Roadmap 1A gates
    g_el = out_metrics[("noref", "enveda_light_le348")]["diff"] >= 0.015
    g_np = out_metrics[("noref", "np_0_4")]["diff"] >= 0.005
    g_tw = out_metrics[("twins", "np_0_4")]["diff"] >= -0.003
    g_cho = out_metrics[("noref", "np_cho")]["ci95"][0] > 0.0
    g_bp = out_metrics[("noref", "np_both_polarities")]["ci95"][0] > 0.0
    g_chno = out_metrics[("noref", "np_chno")]["diff"] >= -0.003
    g_pub = out_metrics[("noref", "dev_pubchem_only")]["diff"] >= -0.005
    all_ok = g_el and g_np and g_tw and g_cho and g_bp and g_chno and g_pub
    tag = "PASS_ALL" if all_ok else f"FAIL({''.join([k for k, v in [('EL',g_el),('NP',g_np),('TW',g_tw),('CHO',g_cho),('BP',g_bp),('CHNO',g_chno),('PUB',g_pub)] if not v])})"
    print(
        f"{name:34s} | {tag:14s} | NP={fmt('noref','np_0_4')} | EL={fmt('noref','enveda_light_le348')} "
        f"| TW_NP={fmt('twins','np_0_4')} | CHO={fmt('noref','np_cho')} | BP={fmt('noref','np_both_polarities')} "
        f"| CHNO={fmt('noref','np_chno')} | ENV={out_metrics[('noref','enveda_0_4')]['diff']:+.4f}"
    )


def main():
    mols, ds_data = precompute_data()
    cube_dir = INPUTS / "dev04_cube"
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")

    # Sanity check baseline parity
    eval_rule(mols, ds_data, bl, masks, name="0_baseline_parity")

    # 1. Pure cutoff sweep
    for c in (0.75, 0.78, 0.80, 0.82, 0.85, 0.88):
        eval_rule(mols, ds_data, bl, masks, name=f"cutoff_{c:.2f}", cutoff=c)

    # 2. Pure light_cutoff sweep
    for lc in (0.80, 0.85, 0.88, 0.90):
        eval_rule(mols, ds_data, bl, masks, name=f"light_cut_{lc:.2f}", light_cutoff=lc)

    # 3. Pure min_matched_peaks sweep
    for mm in (3, 4, 5, 6):
        eval_rule(mols, ds_data, bl, masks, name=f"min_mp_{mm}_shrink", min_matched=mm, hard_min_matched=False)
        eval_rule(mols, ds_data, bl, masks, name=f"min_mp_{mm}_hard", min_matched=mm, hard_min_matched=True)

    # 4. Pure tie_band sweep
    for tb in (0.03, 0.05, 0.08, 0.10, 0.15):
        eval_rule(mols, ds_data, bl, masks, name=f"tie_band_{tb:.2f}", tie_band=tb)

    # 5. Pure cross-polarity blend / floor sweep
    for w in (0.85, 0.80, 0.75, 0.70, 0.65, 0.50):
        eval_rule(mols, ds_data, bl, masks, name=f"pol_blend_{w:.2f}", pol_blend_w=w)
    for fl in (0.20, 0.30, 0.40, 0.50):
        eval_rule(mols, ds_data, bl, masks, name=f"pol_floor_{fl:.2f}", pol_min_floor=fl)
    for bc in (0.78, 0.80, 0.82, 0.85):
        eval_rule(mols, ds_data, bl, masks, name=f"both_pol_cut_{bc:.2f}", both_pol_cutoff=bc)

    # 6. Clean combinations
    combos = [
        ("cut80_mp3_tb05", dict(cutoff=0.80, min_matched=3, tie_band=0.05)),
        ("cut80_mp4_tb05", dict(cutoff=0.80, min_matched=4, tie_band=0.05)),
        ("cut80_mp3_pol80_tb05", dict(cutoff=0.80, min_matched=3, pol_blend_w=0.80, tie_band=0.05)),
        ("cut80_mp4_pol80_tb05", dict(cutoff=0.80, min_matched=4, pol_blend_w=0.80, tie_band=0.05)),
        ("cut78_mp4_pol75_tb05", dict(cutoff=0.78, min_matched=4, pol_blend_w=0.75, tie_band=0.05)),
        ("cut78_l85_mp4_tb05", dict(cutoff=0.78, light_cutoff=0.85, min_matched=4, tie_band=0.05)),
        ("cut80_l85_mp4_tb05", dict(cutoff=0.80, light_cutoff=0.85, min_matched=4, tie_band=0.05)),
        ("cut80_l85_mp4_pol80_tb08", dict(cutoff=0.80, light_cutoff=0.85, min_matched=4, pol_blend_w=0.80, tie_band=0.08)),
        ("cut82_mp4_pol80_tb08", dict(cutoff=0.82, min_matched=4, pol_blend_w=0.80, tie_band=0.08)),
        ("cut75_l85_mp4_pol75_tb08", dict(cutoff=0.75, light_cutoff=0.85, min_matched=4, pol_blend_w=0.75, tie_band=0.08)),
        ("cut78_l85_mp3_pol75_tb08", dict(cutoff=0.78, light_cutoff=0.85, min_matched=3, pol_blend_w=0.75, tie_band=0.08)),
        ("cut80_mp4_tb08", dict(cutoff=0.80, min_matched=4, tie_band=0.08)),
        ("cut80_mp4_tb10", dict(cutoff=0.80, min_matched=4, tie_band=0.10)),
        ("cut82_mp4_tb10", dict(cutoff=0.82, min_matched=4, tie_band=0.10)),
        ("cut85_mp4_tb10", dict(cutoff=0.85, min_matched=4, tie_band=0.10)),
        ("cut80_l88_mp4_pol80_tb10", dict(cutoff=0.80, light_cutoff=0.88, min_matched=4, pol_blend_w=0.80, tie_band=0.10)),
    ]
    print("\n--- Clean Combinations ---")
    for cname, kw in combos:
        eval_rule(mols, ds_data, bl, masks, name=cname, **kw)


if __name__ == "__main__":
    main()
