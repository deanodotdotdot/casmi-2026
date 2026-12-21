"""Focused ablation & stability analysis for Track 1A Phase 2 (dev folds 0-4 only; zero CASMI read)."""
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
from pipeline.isomer_rank import score
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.prototype_v2_rules import precompute_data


def run_rule_full(
    mols,
    ds_data,
    bl_df,
    masks,
    has_ref_mask,
    sparse_hrt_mask,
    *,
    name: str,
    cutoff: float = 0.75,
    light_cutoff: float | None = None,
    light_mass_da: float = 348.0,
    use_qprec_for_light: bool = False,
    pol_blend_w: float = 0.75,
    lcos_floor: float = 0.0,
    cos_floor: float = 0.0,
    min_matched: int = 4,
    cross_penalty: float = 0.0,
    lcos_blend_w: float = 0.0,  # if >0: (1-w)*ent + w*lcos
    show_folds: bool = False,
):
    mids_all = mols["molecule_id"].astype(str).tolist()
    res = {f"{k}_{m}": {} for m in ("noref", "twins") for k in ("place", "rr")}

    for ds, d in ds_data.items():
        n = len(d["mol_arr"])
        e180 = d["e180_mask"]
        row_light = d["mol_masses"][d["mol_arr"]] <= light_mass_da
        row_mm = np.full(n, int(min_matched), dtype=np.int64)
        row_mm = np.where(e180, np.maximum(4, row_mm), row_mm)

        row_cut = np.full(n, float(cutoff), dtype=np.float64)
        if light_cutoff is not None and not use_qprec_for_light:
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
            all_pol = p["pol"]

            raw = (1.0 - lcos_blend_w) * all_ent + lcos_blend_w * all_lcos if lcos_blend_w > 0.0 else all_ent
            mm = row_mm[all_c]
            sim = np.where(all_mp >= mm, raw, raw * (all_mp / np.maximum(mm.astype(np.float64), 1.0)))

            if cross_penalty > 0.0:
                sim = np.where(all_cross, np.maximum(0.0, sim - cross_penalty), sim)
            if cos_floor > 0.0:
                sim = np.where(all_cos >= cos_floor, sim, 0.0)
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
                if pol_blend_w < 1.0:
                    lo = np.minimum(top_pos, top_neg)
                    hi = np.maximum(top_pos, top_neg)
                    comb = pol_blend_w * hi + (1.0 - pol_blend_w) * lo
                    top_any = np.where(has_both, np.fmax(comb, top_unk), top_any)
                got = np.isfinite(top_any)
                lib[got] = top_any[got]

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
    v_rr_by_mode = {}
    for mode in ("noref", "twins"):
        b_rr = np.nan_to_num(bl_df[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        b_pl = bl_df[f"place_{mode}"].to_numpy(np.float64)
        v_rr = np.array([res[f"rr_{mode}"].get(m, 0.0) for m in mids_all], dtype=np.float64)
        v_pl = np.array([res[f"place_{mode}"].get(m, np.nan) for m in mids_all], dtype=np.float64)
        v_rr_by_mode[mode] = (b_rr, v_rr)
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
        f"{name:32s} | {tag:14s} | NP={out[('noref','np_0_4')]['diff']:+.4f} "
        f"| EL={out[('noref','enveda_light_le348')]['diff']:+.4f} "
        f"| PUB_NP={out[('noref','public_np_0_4')]['diff']:+.4f} "
        f"| CHO={out[('noref','np_cho')]['diff']:+.4f} "
        f"| BP={out[('noref','np_both_polarities')]['diff']:+.4f} "
        f"| TW_NP={out[('twins','np_0_4')]['diff']:+.4f} "
        f"| TW_ENV={out[('twins','enveda_0_4')]['diff']:+.4f} "
        f"| HRT_NP={out[('hrt','np_0_4')]['diff']:+.4f} "
        f"| HRT_SP={out[('hrt','sparse')]['diff']:+.4f}"
    )
    if show_folds:
        b_rr, v_rr = v_rr_by_mode["noref"]
        folds = mols["fold"].astype(str).to_numpy()
        np_m = masks["np_0_4"]
        fd = []
        for f in ("0", "1", "2", "3", "4"):
            fm = np_m & (folds == f)
            fd.append(f"f{f}:{float((v_rr[fm] - b_rr[fm]).mean()):+.4f}")
        b_tw, v_tw = v_rr_by_mode["twins"]
        tw_fd = []
        for f in ("0", "1", "2", "3", "4"):
            fm = np_m & (folds == f)
            tw_fd.append(f"f{f}:{float((v_tw[fm] - b_tw[fm]).mean()):+.4f}")
        print(f"    noref NP folds: {' '.join(fd)} | twins NP folds: {' '.join(tw_fd)}")


def main():
    mols, ds_data, has_ref_mids = precompute_data()
    cube_dir = INPUTS / "dev04_cube"
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)

    # Identify sparse has_ref_twins (answer's best twins match has mp <= 8)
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
    print(f"sparse has_ref_twins (dev_0_4, max_mp<=8): n={int((masks['dev_0_4'] & sparse_hrt_mask).sum())}")

    print("\n=== A. Mass-threshold sensitivity for light_cutoff ===")
    for mda in (300.0, 325.0, 348.0, 375.0, 400.0):
        for lc in (0.78, 0.80, 0.81):
            run_rule_full(mols, ds_data, bl, masks, has_ref_mask, sparse_hrt_mask,
                          name=f"m{int(mda)}_lc{lc:.2f}", light_cutoff=lc, light_mass_da=mda,
                          show_folds=(mda == 348.0 and lc == 0.80))

    print("\n=== B. light_cut_0.80 + safe orthogonal mechanisms ===")
    combos = [
        ("lc80_only", dict(light_cutoff=0.80)),
        ("lc80_pb70", dict(light_cutoff=0.80, pol_blend_w=0.70)),
        ("lc80_pb65", dict(light_cutoff=0.80, pol_blend_w=0.65)),
        ("lc80_pb60", dict(light_cutoff=0.80, pol_blend_w=0.60)),
        ("lc80_lcos50", dict(light_cutoff=0.80, lcos_floor=0.50)),
        ("lc80_lcos60", dict(light_cutoff=0.80, lcos_floor=0.60)),
        ("lc80_lcos70", dict(light_cutoff=0.80, lcos_floor=0.70)),
        ("lc80_lcos75", dict(light_cutoff=0.80, lcos_floor=0.75)),
        ("lc80_cos75", dict(light_cutoff=0.80, cos_floor=0.75)),
        ("lc80_mm5", dict(light_cutoff=0.80, min_matched=5)),
        ("lc80_cross05", dict(light_cutoff=0.80, cross_penalty=0.05)),
        ("lc79_pb65", dict(light_cutoff=0.79, pol_blend_w=0.65)),
        ("lc80_pb70_cross05", dict(light_cutoff=0.80, pol_blend_w=0.70, cross_penalty=0.05)),
        ("lc80_pb70_mm5", dict(light_cutoff=0.80, pol_blend_w=0.70, min_matched=5)),
        ("c77_only", dict(cutoff=0.77)),
        ("c77_lc80", dict(cutoff=0.77, light_cutoff=0.80)),
        ("c76_lc80", dict(cutoff=0.76, light_cutoff=0.80)),
    ]
    for cname, kw in combos:
        run_rule_full(mols, ds_data, bl, masks, has_ref_mask, sparse_hrt_mask,
                      name=cname, show_folds=cname in ("lc80_only", "lc80_mm5", "lc80_cross05", "c76_lc80", "c77_lc80"), **kw)

    print("\n=== C. Inspecting Enveda twins drops under lcos_floor=0.60 and cutoff=0.78 ===")
    # Check which Enveda molecules drop in twins under lcos_floor=0.60 vs t1a
    d = ds_data["enveda_natural_products"]
    p = d["mode_pairs"]["twins"]
    is_ans = d["is_ans"]
    for i_m, mid in enumerate(d["mids"]):
        # Check answer's pairs
        c_idx = np.flatnonzero((d["mol_arr"] == i_m) & is_ans)
        if not len(c_idx):
            continue
        ci = c_idx[0]
        pm = p["c"] == ci
        if not pm.any():
            continue
        ents = p["ent"][pm]
        lcos = p["lcos"][pm]
        coss = p["cos"][pm]
        mps = p["mp"][pm]
        pols = p["pol"][pm]
        sims = np.where(mps >= 4, ents, ents * (mps / 4.0))
        pos_m = pols == 1
        neg_m = pols == -1
        if pos_m.any() and neg_m.any():
            hp, hn = float(sims[pos_m].max()), float(sims[neg_m].max())
            t1a = 0.75 * max(hp, hn) + 0.25 * min(hp, hn)
        else:
            t1a = float(sims.max())
        bi = int(np.argmax(sims))
        if 0.75 <= t1a < 0.80 or (t1a >= 0.75 and lcos[bi] < 0.75):
            print(
                f"  Enveda ans {mid} (mass={d['mol_masses'][i_m]:.1f}): t1a={t1a:.3f} best_ent={ents[bi]:.3f} "
                f"best_cos={coss[bi]:.3f} best_lcos={lcos[bi]:.3f} mp={mps[bi]} both_pol={bool(pos_m.any() and neg_m.any())}"
            )


if __name__ == "__main__":
    main()
