"""Compare top candidate rules: qprec-based light_cutoff vs neutral_mass, and lcos_floor sweep (dev04 only)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import score
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.prototype_v2_rules import precompute_data


def main():
    mols, ds_data, has_ref_mids = precompute_data()
    cube_dir = INPUTS / "dev04_cube"
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    folds = mols["fold"].astype(str).to_numpy()

    # Precompute min query precursor_mz per molecule and per-pair qprec
    for ds, d in ds_data.items():
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), d["mids"])
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        smol = spec["mol"]
        mol_min_prec = np.full(d["n_mol"], np.inf, dtype=np.float64)
        np.fmin.at(mol_min_prec, smol, qprec)
        d["mol_min_prec"] = mol_min_prec
        d["qprec"] = qprec

    # Sparse has_ref_twins
    sparse_mids = set()
    for ds, d in ds_data.items():
        p = d["mode_pairs"]["twins"]
        is_ans = d["is_ans"]
        ans_m = is_ans[p["c"]]
        if ans_m.any():
            ac = p["c"][ans_m]
            amp = p["mp"][ans_m]
            max_mp = np.zeros(len(is_ans), dtype=np.int32)
            np.maximum.at(max_mp, ac, amp)
            for ci in np.unique(ac):
                if max_mp[ci] <= 8:
                    sparse_mids.add(d["mids"][d["mol_arr"][ci]])
    sparse_hrt_mask = np.array([m in sparse_mids for m in mids_all], dtype=bool)

    def eval_one(name, *, lcos_floor=0.0, light_cut=None, light_mode="qprec", light_mz=350.0, light_delta=0.0):
        res = {f"{k}_{m}": {} for m in ("noref", "twins") for k in ("place", "rr")}
        for ds, d in ds_data.items():
            n = len(d["mol_arr"])
            e180 = d["e180_mask"]
            if light_mode == "neutral_mass":
                row_light = d["mol_masses"][d["mol_arr"]] <= light_mz
            else:
                row_light = d["mol_min_prec"][d["mol_arr"]] <= light_mz
            row_cut = np.full(n, 0.75, dtype=np.float64)
            if light_cut is not None and light_delta == 0.0:
                row_cut = np.where(row_light, float(light_cut), row_cut)
            eff_cut = np.where(e180, np.maximum(0.90, row_cut), row_cut)

            for mode in ("noref", "twins"):
                p = d["mode_pairs"][mode]
                all_c = p["c"]
                all_s = p["s"]
                all_ent = p["ent"]
                all_mp = p["mp"]
                all_lcos = p["lcos"]
                all_pol = p["pol"]

                sim = np.where(all_mp >= 4, all_ent, all_ent * (all_mp / 4.0))
                if lcos_floor > 0.0:
                    sim = np.where(all_lcos >= lcos_floor, sim, 0.0)

                lib = np.full(n, np.nan, dtype=np.float64)
                if len(sim):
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
                    lo = np.minimum(top_pos, top_neg)
                    hi = np.maximum(top_pos, top_neg)
                    comb = 0.75 * hi + 0.25 * lo
                    top_any = np.where(has_both, np.fmax(comb, top_unk), top_any)
                    got = np.isfinite(top_any)
                    lib[got] = top_any[got]
                    if light_delta > 0.0:
                        lib = np.where(got & row_light & (~e180), np.maximum(0.0, lib - light_delta), lib)

                perm, _ = score.order(
                    d["mol_arr"], np.nan_to_num(d["total"], nan=-1e9), d["formula_rank"],
                    lib, eff_cut, library_tie_band=0.0,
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
        vr = {}
        for mode in ("noref", "twins"):
            b_rr = np.nan_to_num(bl[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            b_pl = bl[f"place_{mode}"].to_numpy(np.float64)
            v_rr = np.array([res[f"rr_{mode}"].get(m, 0.0) for m in mids_all], dtype=np.float64)
            v_pl = np.array([res[f"place_{mode}"].get(m, np.nan) for m in mids_all], dtype=np.float64)
            vr[mode] = (b_rr, v_rr)
            for sname in ("np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench", "public_np_0_4", "np_cho", "np_chno", "np_both_polarities", "dev_pubchem_only", "gnps_0_4"):
                m = masks[sname]
                out[(mode, sname)] = judge.paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=3000)
            if mode == "twins":
                for sname in ("np_0_4", "enveda_0_4", "dev_0_4"):
                    m = masks[sname] & has_ref_mask
                    out[("hrt", sname)] = judge.paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=3000)
                m_sp = masks["dev_0_4"] & sparse_hrt_mask
                out[("hrt", "sparse")] = judge.paired_boot(b_rr[m_sp], v_rr[m_sp], b_pl[m_sp], v_pl[m_sp], n_boot=3000)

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
            f"{name:28s} | {tag:12s} | NP={out[('noref','np_0_4')]['diff']:+.4f} "
            f"| EL={out[('noref','enveda_light_le348')]['diff']:+.4f} "
            f"| CHO={out[('noref','np_cho')]['diff']:+.4f} "
            f"| BP={out[('noref','np_both_polarities')]['diff']:+.4f} "
            f"| CHNO={out[('noref','np_chno')]['diff']:+.4f} "
            f"| PUB={out[('noref','dev_pubchem_only')]['diff']:+.4f} "
            f"| TW_NP={out[('twins','np_0_4')]['diff']:+.4f} "
            f"| TW_ENV={out[('twins','enveda_0_4')]['diff']:+.4f} "
            f"| HRT_NP={out[('hrt','np_0_4')]['diff']:+.4f} "
            f"| HRT_DEV={out[('hrt','dev_0_4')]['diff']:+.4f} "
            f"| HRT_SP={out[('hrt','sparse')]['diff']:+.4f}"
        )
        b_rr, v_rr = vr["noref"]
        np_m = masks["np_0_4"]
        fd = " ".join(f"f{f}:{float((v_rr[np_m & (folds == f)] - b_rr[np_m & (folds == f)]).mean()):+.4f}" for f in ("0", "1", "2", "3", "4"))
        print(f"    noref NP folds: {fd}")

    for lf in (0.40, 0.45, 0.50, 0.55):
        eval_one(f"lcos_{lf:.2f}_only", lcos_floor=lf)
    eval_one("nm348_lc80", light_cut=0.80, light_mode="neutral_mass", light_mz=348.0)
    eval_one("qprec350_lc80", light_cut=0.80, light_mode="qprec", light_mz=350.0)
    eval_one("qprec350_delta05", light_delta=0.05, light_mode="qprec", light_mz=350.0)
    for lf in (0.40, 0.45, 0.50, 0.55):
        eval_one(f"qprec350_lc80_lcos{lf:.2f}", lcos_floor=lf, light_cut=0.80, light_mode="qprec", light_mz=350.0)
    eval_one("qprec350_d05_lcos0.50", lcos_floor=0.50, light_delta=0.05, light_mode="qprec", light_mz=350.0)


if __name__ == "__main__":
    main()
