#!/usr/bin/env python3
"""0-CU Diagnostic: Integer organic mass-defect null lattice for Arm B1 (`G2-ResTransfer`)
+ exact P1_compat_null, exposure_did, and paired dev04_cube replay vs exact 0.494.

Tests whether replacing half-integer `.5` Da null shifts with integer organic mass-defect
null shifts (±2..±9 Da) and removing relative-count shrinkage (`lambda = 0`) eliminates
Arm B1's P1/exposure bias and rescues Enveda MRR@25.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import cube_hooks as CH
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w18_c2a_anacross_simrel import common_w18 as W
from pipeline.results.w18_c2a_anacross_simrel import run_arm_b_res_transfer as AB
from pipeline.results.w18_c2a_anacross_simrel.verify_parity import reconstruct_full_arm_df
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

OUT_DIR = Path(__file__).resolve().parent
ARM_B_DIR = OUT / "w18_c2a_anacross_simrel" / "arm_b"
SCORED_DIR = OUT / "w18_c2a_anacross_simrel" / "scored"
BUNDLES_DIR = OUT / "w18_c2a_anacross_simrel" / "bundles"
PACK_DIR = Path("/home/dean/mass-spec-2-544246-s1b-anacross/build/orth_anacross/pack_anacross")

# Integer organic mass-defect lattice shifts (16 offsets, k * 1.0005 Da to stay on organic CHNO mass-defect lattice!)
INT_NULL_SHIFTS = np.array(
    [k * 1.0005 for k in (-9, -8, -7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9)],
    dtype=np.float64,
)


def main() -> None:
    t0 = time.time()
    man = W.make_manifest()
    W.log("[IntNull Diag] Loading pools, dev04 queries, links, and GLACIER v2 relative spectra...")
    pools = W.load_real_and_extlib_pools(man, n_proc=4)
    rs_ext, rsp_ext = pools["rs_ext"], pools["rsp_ext"]
    mols, cands = W.load_dev04_molecules_and_shortlist(man)
    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)):
        mols_by_ds.setdefault(ds, set()).add(mid)
    qspecs_map = W.load_query_spectra_dev04(man, mols_by_ds)
    q_filtered: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]] = {}
    for k, slist in qspecs_map.items():
        q_filtered[k] = [
            (*AB._prep_filtered_peaks(s["mz"], s["int"], float(s["prec_mz"]), top_k=64), float(s["prec_mz"]), int(s["polarity"]))
            for s in slist
        ]

    g2_rel_pos = AB._load_g2_parquet(SCORED_DIR / "arm_b_rel_g2_pos.parquet")
    g2_rel_neg = AB._load_g2_parquet(SCORED_DIR / "arm_b_rel_g2_neg.parquet")
    links_df = pq.read_table(ARM_B_DIR / "dev04_rel_links.parquet").to_pandas()

    uniq_smi = sorted(set(cands["smiles"].dropna().astype(str)))
    recs = C.parallel_chem(uniq_smi, processes=4, include_smiles=False)
    smi_mass = {s: float(r["mass"]) for s, r in zip(uniq_smi, recs) if r is not None}
    row_mass_lut = {
        (str(d), str(m), str(k), int(r)): smi_mass.get(str(s), np.nan)
        for d, m, k, r, s in zip(cands["dataset"], cands["molecule_id"], cands["key"], cands["orig_row"], cands["smiles"])
    }

    uniq_rel_spec: set[tuple[int, int, int]] = set()
    for rrs, sps, sns in zip(links_df["rs_rows"], links_df["sp_pos"], links_df["sp_neg"]):
        for r_i, sp, sn in zip(rrs, sps, sns):
            if int(sp) >= 0:
                uniq_rel_spec.add((int(r_i), int(sp), 1))
            if int(sn) >= 0:
                uniq_rel_spec.add((int(r_i), int(sn), 2))

    rel_cache: dict[tuple[int, int, int], tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]] = {}
    for rs_row, sp_pos, pol in uniq_rel_spec:
        rec = rsp_ext.record(sp_pos, top_k=64)
        prec = float(rec["prec_mz"])
        rmz, rit, _ = AB._prep_filtered_peaks(rec["mz"], rec["int"], prec, top_k=64)
        g2_pair = (g2_rel_pos if pol == 1 else g2_rel_neg).get(rs_row)
        if g2_pair is not None:
            gprec = float(rs_ext.mass[rs_row]) + AB.PROTON if pol == 1 else max(0.0, float(rs_ext.mass[rs_row]) - AB.PROTON)
            gmz, git, _ = AB._prep_filtered_peaks(g2_pair[0], g2_pair[1], gprec, top_k=100)
            has_g2 = len(gmz) > 0
        else:
            gmz, git, has_g2 = np.zeros(0, np.float64), np.zeros(0, np.float64), False
        if has_g2:
            w_a10 = AB._compute_residual_weights(rmz, rit, gmz, git, 1.0, 0.0, False)
            w_sn = AB._compute_residual_weights(rmz, rit, gmz, git, 1.0, 0.0, True)
        else:
            w_a10 = np.zeros(len(rmz), np.float64)
            w_sn = np.zeros(len(rmz), np.float64)
        rel_cache[(rs_row, sp_pos, pol)] = (rmz, prec, w_a10, w_sn, has_g2)

    def score_one(q_list, c_mass, rrs, tts, sps, sns):
        if not q_list or not np.isfinite(c_mass) or len(rrs) == 0:
            return 0.0, 0.0, 0.0, 0.0
        o_a10_l0 = o_sn_l0 = o_a10_l05 = o_shf_l0 = 0.0
        n_q = 0
        for q_mz, _q_it, q_w, q_prec, q_pol in q_list:
            if len(q_mz) == 0:
                continue
            pol_use = 2 if q_pol == 2 else 1
            n_q += 1
            na = ns = nsh = den = 0.0
            for r_i, t_v, sp_p, sp_n in zip(rrs, tts, sps, sns):
                r_int = int(r_i)
                t = float(t_v)
                sp_use = int(sp_n) if pol_use == 2 else int(sp_p)
                if sp_use < 0:
                    continue
                ent = rel_cache.get((r_int, sp_use, pol_use))
                if ent is None or not ent[4] or len(ent[0]) == 0:
                    continue
                rmz, rprec, w_a10, w_sn, _ = ent
                dm = c_mass - float(rs_ext.mass[r_int])
                wt2 = t * t
                ex_a, _, ex_s, _ = AB._pair_excess_scores(q_mz, q_w, q_prec, rmz, w_a10, rprec, dm, INT_NULL_SHIFTS)
                ex_sn, _, _, _ = AB._pair_excess_scores(q_mz, q_w, q_prec, rmz, w_sn, rprec, dm, INT_NULL_SHIFTS)
                na += wt2 * ex_a
                ns += wt2 * ex_sn
                nsh += wt2 * ex_s
                den += wt2
            if den > 0.0:
                o_a10_l0 += na / den
                o_sn_l0 += ns / den
                o_a10_l05 += na / (den + 0.5)
                o_shf_l0 += nsh / den
        if n_q > 0:
            inv = 1.0 / n_q
            return o_a10_l0 * inv, o_sn_l0 * inv, o_a10_l05 * inv, o_shf_l0 * inv
        return 0.0, 0.0, 0.0, 0.0

    n_l = len(links_df)
    ds_c = links_df["dataset"].astype(str).to_numpy()
    mid_c = links_df["molecule_id"].astype(str).to_numpy()
    key_c = links_df["key"].astype(str).to_numpy()
    orig_c = links_df["orig_row"].to_numpy(np.int64)
    rr_c = links_df["rs_rows"].tolist()
    tt_c = links_df["tanimotos"].tolist()
    sp_c = links_df["sp_pos"].tolist()
    sn_c = links_df["sp_neg"].tolist()

    v_a10_l0 = np.zeros(n_l, np.float64)
    v_sn_l0 = np.zeros(n_l, np.float64)
    v_a10_l05 = np.zeros(n_l, np.float64)
    v_shf_l0 = np.zeros(n_l, np.float64)

    W.log(f"[IntNull Diag] Scoring {n_l:,} candidate rows with 16 integer organic-lattice null shifts...")
    t_s = time.time()
    for i in range(n_l):
        k4 = (ds_c[i], mid_c[i], key_c[i], int(orig_c[i]))
        a, b, c, d = score_one(q_filtered.get((ds_c[i], mid_c[i]), []), row_mass_lut.get(k4, np.nan), rr_c[i], tt_c[i], sp_c[i], sn_c[i])
        v_a10_l0[i], v_sn_l0[i], v_a10_l05[i], v_shf_l0[i] = a, b, c, d
    W.log(f"[IntNull Diag] Scored in {time.time() - t_s:.1f}s")

    # Quick P1_compat_null & exposure_did check on S_sel!
    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    u_rows = U_sel.rows
    u_ds = u_rows["dataset"].astype(str).to_numpy()
    u_mid = u_rows["molecule_id"].astype(str).to_numpy()
    u_key = u_rows["key"].astype(str).to_numpy()
    u_orig = u_rows["orig_row"].to_numpy(np.int64)
    k4_list = list(zip(ds_c.tolist(), mid_c.tolist(), key_c.tolist(), orig_c.tolist()))
    link_lut = dict(zip(k4_list, range(n_l)))
    luts = {
        "intnull_a10_l0": dict(zip(k4_list, v_a10_l0.tolist())),
        "intnull_sn_l0": dict(zip(k4_list, v_sn_l0.tolist())),
        "intnull_a10_l05": dict(zip(k4_list, v_a10_l05.tolist())),
        "intnull_shf_l0": dict(zip(k4_list, v_shf_l0.tolist())),
    }

    # P1 donor check + exposure_did
    donors_df = OS.build_compat_null_donors(U_sel)
    gidx_sel = {(str(d), str(m)): i for i, (d, m) in enumerate(zip(U_sel.mol_dataset, U_sel.molecules["molecule_id"].astype(str)))}
    p1_vals = {k: [] for k in luts}
    p1_ans = []
    for dr in donors_df.dropna(subset=["donor_molecule_id"]).itertuples(index=False):
        ds_s, mid_s, d_mid = str(dr.dataset), str(dr.molecule_id), str(dr.donor_molecule_id)
        g = gidx_sel[(ds_s, mid_s)]
        dql = q_filtered.get((ds_s, d_mid), [])
        if not dql:
            continue
        a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
        ai = int(U_sel.answer_idx[g])
        sc_g = {k: np.zeros(z - a, np.float64) for k in luts}
        for loc, idx_r in enumerate(range(a, z)):
            k4 = (u_ds[idx_r], u_mid[idx_r], u_key[idx_r], int(u_orig[idx_r]))
            li = link_lut.get(k4, -1)
            if li >= 0:
                sv = score_one(dql, row_mass_lut.get(k4, np.nan), rr_c[li], tt_c[li], sp_c[li], sn_c[li])
                sc_g["intnull_a10_l0"][loc], sc_g["intnull_sn_l0"][loc], sc_g["intnull_a10_l05"][loc], sc_g["intnull_shf_l0"][loc] = sv
        for k in luts:
            arr = sc_g[k]
            st = float(np.std(arr))
            if st > 1e-12:
                p1_vals[k].append(float((arr[ai - a] - np.mean(arr)) / st))
            else:
                p1_vals[k].append(0.0)
        p1_ans.append(1)

    exp_cat = SS.exposure_categories(PACK_DIR, u_key.tolist())
    u_smis = u_rows["smiles"].astype(str).to_numpy()
    u_recs = C.parallel_chem(sorted(set(u_smis)), processes=4, include_smiles=False)
    u_fp = {s: r["fp2"] for s, r in zip(sorted(set(u_smis)), u_recs) if r is not None}
    tan = np.full(len(u_rows), np.nan)
    for g in range(U_sel.n_molecules):
        a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
        fa = u_fp.get(u_smis[U_sel.answer_idx[g]])
        if fa is not None:
            for idx_r in range(a, z):
                fb = u_fp.get(u_smis[idx_r])
                if fb is not None:
                    tan[idx_r] = float(C.tanimoto_rows(fa[None, :], fb[None, :])[0])
    tbin = np.digitize(np.nan_to_num(tan, nan=-1.0), [0.2, 0.35, 0.5, 0.65, 0.8])
    base_did = pd.DataFrame({
        "dataset": u_ds,
        "molecule_id": u_rows["dataset"].astype(str) + "|" + u_rows["molecule_id"].astype(str),
        "is_answer": u_rows["is_answer"].to_numpy(bool),
        "scaffold_group_id": u_rows["scaffold_group_id"].astype(str) if "scaffold_group_id" in u_rows.columns else u_rows["molecule_id"].astype(str),
        "exposure": exp_cat,
        "tbin": tbin,
        "flare_v2": u_rows["flare_v2"].to_numpy(np.float64) if "flare_v2" in u_rows.columns else np.nan,
    })

    purity_diag: dict[str, Any] = {}
    for k, lk in luts.items():
        s_arr = np.array([lk.get((d, m, kk, int(r)), 0.0) for d, m, kk, r in zip(u_ds, u_mid, u_key, u_orig)], np.float64)
        df_d = base_did.copy()
        df_d["sig"] = s_arr
        did = SS.exposure_did(df_d, "sig", "flare_v2", n_boot=1000)
        p1_mean = float(np.mean(p1_vals[k])) if p1_vals[k] else 0.0
        did_m = did["train_pos"]["did_signal_minus_control"]["mean_dz"]
        did_ci = did["train_pos"]["did_signal_minus_control"]["ci95"]
        purity_diag[k] = {
            "p1_donor_ans_z_mean": round(p1_mean, 5),
            "exp_did_train_pos": round(float(did_m), 5),
            "exp_did_ci95": [round(float(did_ci[0]), 5), round(float(did_ci[1]), 5)],
            "exp_did_status": did["gate"]["status_strict"],
            "mean_nonzero_val": round(float(np.mean(s_arr[s_arr != 0.0])), 6) if (s_arr != 0.0).any() else 0.0,
        }
        W.log(f"[IntNull Purity] {k:18s} | P1_ans_z={p1_mean:+.4f} | exp_DiD={did_m:+.4f} [{did_ci[0]:+.4f},{did_ci[1]:+.4f}] ({did['gate']['status_strict']}) | mean_nz={purity_diag[k]['mean_nonzero_val']:+.5f}")

    # Replay on dev04_cube vs exact 0.494 (`base_full_all w=0.25`)
    cube = INPUTS / "dev04_cube"
    _, mols_c, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols_c.loc[mols_c["is_dev04"].astype(bool) & mols_c["dataset"].isin(ds_set)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_dev = base_df.loc[[p in dev_pairs for p in zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str))]].reset_index(drop=True)
    ch_dev = {k: (v.loc[[p in dev_pairs for p in zip(v["dataset"].astype(str), v["molecule_id"].astype(str))]].reset_index(drop=True) if "dataset" in v.columns and "molecule_id" in v.columns else v) for k, v in channels.items()}
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    w13 = pq.read_table(INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {str(ds): {(str(m), str(k), int(r)): (float(a), float(b)) for m, k, r, a, b in zip(g["molecule_id"], g["key"], g["orig_row"].to_numpy(np.int64), g["h2"], g["h1_bce"])} for ds, g in w13.groupby("dataset", sort=False)}
    base_ac_df = reconstruct_full_arm_df(BUNDLES_DIR, SCORED_DIR, "base_full_all", {})
    base_ac_lut = {str(ds): {(str(m), str(k), int(r)): float(v) for m, k, r, v in zip(g["molecule_id"], g["key"], g["orig_row"].to_numpy(np.int64), g["pot"]) if np.isfinite(v)} for ds, g in base_ac_df[base_ac_df["covered"].to_numpy(bool)].groupby("dataset", sort=False)}

    b_ds_luts: dict[str, dict[str, dict[tuple[str, str, int], float]]] = {}
    for name, arr in [("intnull_a10_l0", v_a10_l0), ("intnull_sn_l0", v_sn_l0), ("intnull_a10_l05", v_a10_l05), ("intnull_shf_l0", v_shf_l0)]:
        d: dict[str, dict[tuple[str, str, int], float]] = {}
        for ds, m, k, r, val in zip(ds_c, mid_c, key_c, orig_c, arr):
            d.setdefault(str(ds), {})[(str(m), str(k), int(r))] = float(val)
        b_ds_luts[name] = d

    def make_hook(bname: str | None, bw: float, blend_mode: str = "zscore"):
        bl = b_ds_luts[bname] if bname else None

        def _hook(ds: str, ctx: dict[str, Any]):
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_idx = np.flatnonzero(CH.shortlist_mask(len(tot), ctx))
            if len(sl_idx) == 0:
                return tot, lib_v, cut_v
            mids, keys, rows = cand["molecule_id"].astype(str).to_numpy(), cand["key"].astype(str).to_numpy(), cand["orig_row"].to_numpy(np.int64)
            mol_sl = np.asarray(ctx["mol_arr"], np.int64)[sl_idx]
            n_mol = len(ctx["mols"])
            tot = np.asarray(tot, np.float64).copy()
            ds_w13 = w13_lut.get(str(ds), {})
            if ds_w13:
                h2, h1 = np.full(len(sl_idx), np.nan), np.full(len(sl_idx), np.nan)
                for j, r in enumerate(sl_idx):
                    p = ds_w13.get((mids[r], keys[r], int(rows[r])))
                    if p is not None:
                        h2[j], h1[j] = p
                zh2, zh1 = np.zeros(len(sl_idx)), np.zeros(len(sl_idx))
                for m in range(n_mol):
                    sel = mol_sl == m
                    if sel.any():
                        zh2[sel], zh1[sel] = _zscore_1d(h2[sel]), _zscore_1d(h1[sel])
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = apply_variance_locked_blend(sp_base, zh2, zh1, mol_sl, n_mol, weight=0.015, h1_frac=0.25)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            if str(ctx.get("mode")) == "nolib":
                return tot, lib_v, cut_v
            # Base 0.494
            ds_ac = base_ac_lut.get(str(ds), {})
            pot, cov = np.zeros(len(sl_idx)), np.zeros(len(sl_idx), bool)
            for j, r in enumerate(sl_idx):
                v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                if v is not None and np.isfinite(v):
                    pot[j], cov[j] = v, True
            sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
            sp_new, _ = PS.blend(sp_base, pot, mol_sl, 0.25, mode="raw", covered=cov)
            tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            if bl is not None and bw > 0.0:
                ds_b = bl.get(str(ds), {})
                bv, bcov = np.zeros(len(sl_idx)), np.zeros(len(sl_idx), bool)
                for j, r in enumerate(sl_idx):
                    v = ds_b.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        bv[j], bcov[j] = v, True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = PS.blend(sp_base, bv, mol_sl, bw, mode=blend_mode, covered=bcov)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    ev_4, _ = J._evaluate_arrangement_on_cube(mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=("noref",), hook=make_hook(None, 0.0), cube_dir=cube)
    r4 = np.nan_to_num(ev_4["rr_noref"].to_numpy(np.float64), nan=0.0)

    replay_diag: dict[str, Any] = {}
    for bname in ("intnull_a10_l0", "intnull_sn_l0", "intnull_a10_l05", "intnull_shf_l0"):
        for bw in (0.03, 0.05, 0.08):
            lbl = f"0494+{bname}_w{bw:.2f}"
            ev, _ = J._evaluate_arrangement_on_cube(mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=("noref",), hook=make_hook(bname, bw), cube_dir=cube)
            r1 = np.nan_to_num(ev["rr_noref"].to_numpy(np.float64), nan=0.0)
            d = {s: round(float((r1 - r4)[slices[s]].mean()), 6) for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only")}
            replay_diag[lbl] = d
            W.log(f"[IntNull dev04] {lbl:32s} | env={d['enveda_0_4']:+.6f} tims={d['timsbench']:+.6f} pubnp={d['public_np_0_4']:+.6f} gnps={d['gnps_0_4']:+.6f} dev04={d['dev_0_4']:+.6f} pc={d['dev_pubchem_only']:+.6f}")

    out_obj = {
        "schema": "w18_c2a_arm_b_intnull_diag/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "null_shifts_da": INT_NULL_SHIFTS.tolist(),
        "purity_and_exposure": purity_diag,
        "dev04_noref_vs_0494": replay_diag,
        "seconds": round(time.time() - t0, 1),
    }
    op = OUT_DIR / "arm_b_intnull_diag.json"
    op.write_text(json.dumps(out_obj, indent=2) + "\n")
    W.log(f"[IntNull Diag] DONE in {out_obj['seconds']}s -> {op}")


if __name__ == "__main__":
    main()
