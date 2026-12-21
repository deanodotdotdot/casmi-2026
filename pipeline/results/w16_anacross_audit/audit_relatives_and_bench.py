#!/usr/bin/env python3
"""Part A.1 + CPU Benchmark: Audit top-8 relative e180 composition across dev04, S_conf,
and TIMS Bench slip molecule ev-054ce0e8ddfa13d8, plus measure 2-seed CPU scoring rate.

Strict locks:
  - is_dev04 == True (folds 0-4) only; ZERO CASMI, ZERO sealed_1_3, ZERO external_check.
  - <=6 CPU processes, OMP_NUM_THREADS=1, peak RAM <=16 GB.
"""
from __future__ import annotations

import json
import os
import resource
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
import torch

torch.set_num_threads(6)

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.isomer_rank import REFERENCE_DIR
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank.reference import Reference
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross.contexts import Builder
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
ASSET_DIR = INPUTS / "orth_anacross"
REF_STRUCTS = ASSET_DIR / "ref_structs_v1.parquet"
REF_META = ASSET_DIR / "ref_meta.npz"
CKPT1 = ASSET_DIR / "anacross_seed1.pt"
CKPT2 = ASSET_DIR / "anacross_seed2.pt"
N_PROC = 6


def log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[{time.strftime('%H:%M:%S')} | {rss_gb:.2f}GB] {msg}", flush=True)


def load_hides_dev04(ref: Reference, mols_by_ds: dict[str, set[str]]) -> dict[tuple[str, str], np.ndarray]:
    out: dict[tuple[str, str], np.ndarray] = {}
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        p = INPUTS / "evaluation_runs" / ds / OS.QUERY_TIER / "hide_noref.parquet"
        h, _ = A.read_hide(p, ref, molecules=ids)
        for m, v in h.items():
            out[(ds, str(m))] = np.asarray(v, np.int64)
    return out


def load_query_spectra_dev04(mols_by_ds: dict[str, set[str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        h = OS.DEV_DATASET_HASHES[ds]
        p = INPUTS / "evaluation" / ds / h / "queries" / f"{OS.QUERY_TIER}.parquet"
        q = pq.read_table(
            p,
            columns=[
                "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            ],
            filters=[("molecule_id", "in", sorted(ids))],
        ).to_pandas()
        q = q.sort_values(["molecule_id", "spectrum_id"])
        for r in q.itertuples(index=False):
            rec = C.spectrum_record(
                r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                r.adduct, r.ionization_mode, r.collision_energy_ev,
            )
            if len(rec["mz"]):
                out.setdefault((ds, str(r.molecule_id)), []).append(rec)
    return out


def main() -> None:
    t0 = time.time()
    log("Loading reference, RefStructs, RefSpectra (ref_meta.npz)...")
    ref = Reference(REFERENCE_DIR)
    rs = R.RefStructs.from_parquet(REF_STRUCTS)
    rsp = R.RefSpectra(ref, ref_meta_npz=REF_META, log=lambda *_: None)
    ref_kidx = np.array([rsp.key_index.get(str(k), -1) for k in rs.keys], np.int64)

    n_usable_all = np.diff(np.r_[0, np.cumsum(rsp.sign != 0)][rsp.key_start])
    n_usable_real = np.diff(np.r_[0, np.cumsum((rsp.sign != 0) & (~rsp.is_e180))][rsp.key_start])
    n_usable_e180 = np.diff(np.r_[0, np.cumsum((rsp.sign != 0) & rsp.is_e180)][rsp.key_start])

    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed_all = readable & (ref_kidx >= 0) & (n_usable_all[np.maximum(ref_kidx, 0)] > 0)
    allowed_real = readable & (ref_kidx >= 0) & (n_usable_real[np.maximum(ref_kidx, 0)] > 0)
    is_e180_only_rs = allowed_all & (~allowed_real)

    ref_pool_stats = {
        "n_ref_spectra_total": int(ref.n),
        "n_ref_spectra_usable": int((rsp.sign != 0).sum()),
        "n_ref_spectra_e180": int(rsp.is_e180.sum()),
        "n_ref_spectra_usable_e180": int(((rsp.sign != 0) & rsp.is_e180).sum()),
        "n_ref_spectra_usable_real": int(((rsp.sign != 0) & (~rsp.is_e180)).sum()),
        "n_ref_structs": int(len(rs)),
        "n_allowed_all": int(allowed_all.sum()),
        "n_allowed_real": int(allowed_real.sum()),
        "n_allowed_e180_only": int(is_e180_only_rs.sum()),
        "frac_allowed_e180_only": round(float(is_e180_only_rs.sum() / max(1, allowed_all.sum())), 6),
    }
    log(f"Ref pool: {ref_pool_stats['n_allowed_all']:,} allowed structs, "
        f"{ref_pool_stats['n_allowed_e180_only']:,} ({ref_pool_stats['frac_allowed_e180_only']*100:.1f}%) e180-only, "
        f"{ref_pool_stats['n_allowed_real']:,} have >=1 real spectrum")

    # Load dev04 cube (strictly is_dev04 == True, DEV_DATASETS only)
    cube = INPUTS / "dev04_cube"
    mols_all = pq.read_table(cube / "molecules.parquet").to_pandas()
    ds_set = set(DC.DEV_DATASETS)
    mols = mols_all[mols_all["is_dev04"].astype(bool) & mols_all["dataset"].isin(ds_set)].reset_index(drop=True)
    log(f"Loaded dev04 molecules (is_dev04==True): {len(mols)} across {sorted(mols['dataset'].unique())}")

    # Identify S_conf molecules via orthogonal_scorecard
    U_conf = OS.load_dev04_universe(population="all", exclude_inspected=True).restrict("conf")
    s_conf_keys = set(zip(U_conf.mol_dataset.tolist(), U_conf.molecules["molecule_id"].astype(str).tolist()))
    log(f"S_conf universe: {len(s_conf_keys)} molecules")

    # Load shortlisted candidates for dev04 molecules
    base_cands = pq.read_table(
        cube / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer"],
        filters=[("in_shortlist", "==", True)],
    ).to_pandas()
    dev_mol_pairs = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    mask_dev = [p in dev_mol_pairs for p in zip(base_cands["dataset"].astype(str), base_cands["molecule_id"].astype(str))]
    cands = base_cands.loc[mask_dev].reset_index(drop=True)
    del base_cands
    log(f"Shortlisted candidates in dev04: {len(cands):,} rows across {cands.groupby(['dataset','molecule_id']).ngroups} mols")

    # Compute stereo-free chemistry once for all unique SMILES in dev04 shortlist
    uniq_smi = sorted(set(cands["smiles"].dropna().astype(str)))
    log(f"Computing stereo-free chemistry for {len(uniq_smi):,} unique shortlist SMILES (n_proc={N_PROC})...")
    t_ch = time.time()
    recs = C.parallel_chem(uniq_smi, processes=N_PROC)
    smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
    rec_of: dict[str, dict] = {}
    for r in smi_to_rec.values():
        rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])
    log(f"Chemistry ready in {time.time() - t_ch:.1f}s: {len(node_smiles):,} unique stereo-free nodes")

    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in dev_mol_pairs:
        mols_by_ds.setdefault(ds, set()).add(mid)
    hides = load_hides_dev04(ref, mols_by_ds)
    qspecs_map = load_query_spectra_dev04(mols_by_ds)

    # ---------------- CPU Scoring Benchmark FIRST (15 molecules: 10 Enveda + 5 TIMS Bench) ----------------
    # Precompute node_id per candidate row
    cand_smi = cands["smiles"].astype(str).to_numpy()
    cand_node = np.array([node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cand_smi], np.int64)
    cands["node"] = cand_node
    empty = np.zeros(0, np.int64)

    log("Benchmarking 2-seed CPU scoring rate on 15 molecules (10 enveda_0_4 + 5 timsbench)...")
    env_mids = sorted(mols.loc[mols["dataset"] == "enveda_natural_products", "molecule_id"].astype(str).tolist())[:10]
    tims_mids = sorted(mols.loc[mols["dataset"] == "timsbench_plant_standards", "molecule_id"].astype(str).tolist())[:5]
    bench_pairs = [("enveda_natural_products", m) for m in env_mids] + [("timsbench_plant_standards", m) for m in tims_mids]

    cache: dict[str, Any] = {}
    ckpts = PS.load_checkpoints(cache, [str(CKPT1), str(CKPT2)], log=log)

    bench_results: dict[str, Any] = {}
    for scope in ("answer_formula", "full_shortlist"):
        t_b0 = time.time()
        B = Builder(rs, rsp, ref_kidx, allowed_all, nc, node_smiles, N_PROC)
        qspecs_b: list[dict[str, Any]] = []
        spec_ids_b: dict[tuple[str, str], list[int]] = {}
        n_ctx = 0
        for ds_s, mid_s in bench_pairs:
            specs = qspecs_map.get((ds_s, mid_s), [])
            if not specs:
                continue
            spec_ids_b[(ds_s, mid_s)] = list(range(len(qspecs_b), len(qspecs_b) + len(specs)))
            qspecs_b += specs
            g = cands[(cands["dataset"] == ds_s) & (cands["molecule_id"] == mid_s)]
            nn = g["node"].to_numpy(dtype=np.int64)
            valid_nodes = sorted(set(nn[nn >= 0].tolist()))
            excl = frozenset({str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]})
            hidden = hides.get((ds_s, mid_s), empty)
            if scope == "answer_formula":
                ans_r = g[g["is_answer"].astype(bool)]
                if not len(ans_r):
                    continue
                afk = str(ans_r["formula_key"].iloc[0])
                f_list = [afk]
            else:
                f_list = sorted(set(g["formula_key"].astype(str).tolist()))
            for fk in f_list:
                sub = g[g["formula_key"].astype(str) == fk]
                nodes = sorted(set(sub["node"].to_numpy(dtype=np.int64)[sub["node"].to_numpy(dtype=np.int64) >= 0].tolist()))
                if len(nodes) < 2:
                    continue
                B.add_context("bench", nodes, excl, hidden, [spec_ids_b[(ds_s, mid_s)]], {"ds": ds_s, "mid": mid_s, "fk": fk})
                n_ctx += 1
        st, sinfo = B.stores(qspecs_b)
        uq, uc, ju = B.unit_arrays()
        t_prep = time.time() - t_b0
        t_s0 = time.time()
        z, ens = PS.score_jobs(ckpts, st, uq, uc, ju, device="cpu", batch_units=256)
        t_score = time.time() - t_s0
        s_per_mol = (t_prep + t_score) / len(bench_pairs)
        score_s_per_mol = t_score / len(bench_pairs)
        bench_results[scope] = {
            "n_molecules": len(bench_pairs),
            "n_contexts": n_ctx,
            "n_units": int(len(uq)),
            "n_jobs": int(len(ju)),
            "prep_seconds": round(t_prep, 2),
            "score_seconds_2seed_cpu": round(t_score, 2),
            "total_seconds": round(t_prep + t_score, 2),
            "total_s_per_mol": round(s_per_mol, 3),
            "score_s_per_mol": round(score_s_per_mol, 3),
            "score_ms_per_unit": round(1000.0 * t_score / max(1, len(uq)), 2),
            "projected_min_enveda_tims_185": round(185 * s_per_mol / 60.0, 2),
            "projected_min_s_conf_881": round(881 * s_per_mol / 60.0, 2),
            "projected_min_public_np_844": round(844 * s_per_mol / 60.0, 2),
            "projected_min_boardsim_dev23_1930": round(1930 * s_per_mol / 60.0, 2),
        }
        log(f"Bench [{scope}]: {len(bench_pairs)} mols, {n_ctx} ctx, {len(uq)} units, {len(ju)} jobs -> "
            f"prep={t_prep:.1f}s, score={t_score:.1f}s ({s_per_mol:.2f} s/mol) | "
            f"proj: env+tims(185)={bench_results[scope]['projected_min_enveda_tims_185']:.1f}m, "
            f"S_conf(881)={bench_results[scope]['projected_min_s_conf_881']:.1f}m, "
            f"dev_2_3(1930)={bench_results[scope]['projected_min_boardsim_dev23_1930']:.1f}m")

    # Audit top-8 relatives for EVERY molecule in dev04 (both full-shortlist and answer-formula-only!)
    log("Auditing top-8 retrieved relatives (all-relatives pool vs real-only pool) across dev04...")
    t_au = time.time()
    rep_cache: dict[int, tuple[int, int, bool, bool]] = {}

    def get_rep_cached(kidx: int, hidden: np.ndarray, hid_k: set[int]) -> tuple[int, int, bool, bool]:
        if kidx in hid_k:
            sp = rsp.representative(kidx, 1, hidden)
            sn = rsp.representative(kidx, -1, hidden)
            e_only = rsp.e180_only(kidx, hidden)
            p_all = rsp.positions(kidx)
            p_real = p_all[~rsp.is_e180[p_all]]
            p_real = p_real[~np.isin(p_real, hidden)]
            has_real = len(p_real) > 0
            return sp, sn, e_only, has_real
        val = rep_cache.get(kidx)
        if val is None:
            sp = rsp.representative(kidx, 1)
            sn = rsp.representative(kidx, -1)
            e_only = rsp.e180_only(kidx)
            has_real = bool(n_usable_real[kidx] > 0)
            val = (sp, sn, e_only, has_real)
            rep_cache[kidx] = val
        return val

    mol_records: list[dict[str, Any]] = []
    tims_slip_detail: dict[str, Any] = {}

    for m_idx, ((ds, mid), g) in enumerate(cands.groupby(["dataset", "molecule_id"], sort=False), 1):
        if m_idx % 500 == 0:
            log(f"  audited {m_idx}/3358 mols ({time.time() - t_au:.1f}s)")
        ds_s, mid_s = str(ds), str(mid)
        in_s_conf = (ds_s, mid_s) in s_conf_keys
        specs = qspecs_map.get((ds_s, mid_s), [])
        pols = sorted({s["polarity"] for s in specs})
        pol_signs = [1 if p == 1 else (-1 if p == 2 else 0) for p in pols]

        nn = g["node"].to_numpy(dtype=np.int64)
        valid_nodes = sorted(set(nn[nn >= 0].tolist()))
        if not valid_nodes:
            continue

        # Answer formula group
        ans_rows = g[g["is_answer"].astype(bool)]
        ans_fk = str(ans_rows["formula_key"].iloc[0]) if len(ans_rows) else None
        ans_nodes = set(g.loc[g["formula_key"].astype(str) == ans_fk, "node"].to_numpy(dtype=np.int64).tolist()) if ans_fk else set()

        keys_m = g["key"].astype(str).to_numpy()
        excl = frozenset({k for k in keys_m if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]})
        hidden = hides.get((ds_s, mid_s), empty)
        hid_k = set(np.unique(rsp.spec_key[hidden]).tolist()) if len(hidden) else set()

        allowed_m = allowed_all.copy()
        excl_rows = rs.rows_of_names(excl)
        allowed_m[excl_rows] = False

        nodes_a = np.asarray(valid_nodes, np.int64)
        ids = np.array([rs.identity_codes(nc.ik14[n]) for n in nodes_a], np.int64).reshape(len(nodes_a), -1)
        mass = np.where(nc.ok[nodes_a], nc.mass[nodes_a], np.nan)
        rows_top, tt_top = R.struct_topm(rs, nc.fp["fp2"][nodes_a], mass, ids, allowed_m, m=12, threads=N_PROC)

        # Also check real-only pool (only 93k structs)
        allowed_m_real = allowed_real.copy()
        allowed_m_real[excl_rows] = False
        rows_real, tt_real = R.struct_topm(rs, nc.fp["fp2"][nodes_a], mass, ids, allowed_m_real, m=10, threads=N_PROC)

        # Evaluate top-8 visible relatives per node
        n_rel_tot = 0
        n_rel_e180_only = 0
        n_rel_real = 0
        n_rel_pol_e180 = 0
        n_rel_pol_matched = 0
        n_nodes_with_rel = 0
        n_nodes_with_real_rel = 0
        n_nodes_all_e180 = 0
        max_t_all_list = []
        max_t_real_list = []

        # Answer-formula subset stats
        af_rel_tot = 0
        af_rel_e180_only = 0
        af_rel_real = 0
        af_nodes_with_rel = 0
        af_nodes_with_real_rel = 0

        slip_cands = []
        is_slip = (mid_s == "ev-054ce0e8ddfa13d8")

        for i, n in enumerate(valid_nodes):
            # Visible top-8 from all-relatives pool
            vis_rels = []
            for r_idx, t_val in zip(rows_top[i], tt_top[i]):
                if r_idx < 0:
                    continue
                kidx = int(ref_kidx[r_idx])
                sp, sn, e180_only_flag, _ = get_rep_cached(kidx, hidden, hid_k)
                if sp < 0 and sn < 0:
                    continue
                # Check polarity-matched representative
                pol_e180 = None
                for ps in pol_signs:
                    rep = sp if ps == 1 else (sn if ps == -1 else -1)
                    if rep >= 0:
                        pol_e180 = bool(rsp.is_e180[rep])
                        break
                vis_rels.append((int(r_idx), float(t_val), bool(e180_only_flag), pol_e180, int(sp), int(sn)))
                if len(vis_rels) >= C.M_REL:
                    break

            # Visible top-8 from real-only pool
            vis_real_only = []
            for r_idx, t_val in zip(rows_real[i], tt_real[i]):
                if r_idx < 0:
                    continue
                kidx = int(ref_kidx[r_idx])
                _, _, _, has_real = get_rep_cached(kidx, hidden, hid_k)
                if not has_real:
                    continue
                vis_real_only.append((int(r_idx), float(t_val)))
                if len(vis_real_only) >= C.M_REL:
                    break

            nr = len(vis_rels)
            ne = sum(1 for x in vis_rels if x[2])
            nre = nr - ne
            n_rel_tot += nr
            n_rel_e180_only += ne
            n_rel_real += nre
            for x in vis_rels:
                if x[3] is not None:
                    n_rel_pol_matched += 1
                    if x[3]:
                        n_rel_pol_e180 += 1
            if nr > 0:
                n_nodes_with_rel += 1
                max_t_all_list.append(vis_rels[0][1])
                if ne == nr:
                    n_nodes_all_e180 += 1
            if len(vis_real_only) > 0:
                n_nodes_with_real_rel += 1
                max_t_real_list.append(vis_real_only[0][1])

            if n in ans_nodes:
                af_rel_tot += nr
                af_rel_e180_only += ne
                af_rel_real += nre
                if nr > 0:
                    af_nodes_with_rel += 1
                if len(vis_real_only) > 0:
                    af_nodes_with_real_rel += 1

            if is_slip:
                rows_for_n = g[g["node"] == n]
                is_ans_n = bool(rows_for_n["is_answer"].any())
                fk_n = str(rows_for_n["formula_key"].iloc[0])
                key_n = str(rows_for_n["key"].iloc[0])
                slip_cands.append({
                    "key": key_n,
                    "formula_key": fk_n,
                    "is_answer": is_ans_n,
                    "in_ans_formula": n in ans_nodes,
                    "n_top8_all": nr,
                    "n_top8_e180_only": ne,
                    "n_top8_real": nre,
                    "top8_all": [
                        {
                            "ref_key": str(rs.keys[x[0]]),
                            "tanimoto": round(x[1], 4),
                            "e180_only": x[2],
                            "pol_rep_is_e180": x[3],
                        }
                        for x in vis_rels
                    ],
                    "n_top8_real_pool": len(vis_real_only),
                    "top8_real_pool": [
                        {"ref_key": str(rs.keys[x[0]]), "tanimoto": round(x[1], 4)}
                        for x in vis_real_only
                    ],
                })

        if is_slip:
            tims_slip_detail = {
                "dataset": ds_s,
                "molecule_id": mid_s,
                "n_query_spectra": len(specs),
                "polarities": pols,
                "ans_formula": ans_fk,
                "n_shortlist_nodes": len(valid_nodes),
                "n_ans_formula_nodes": len(ans_nodes),
                "answer_formula_candidates": [c for c in slip_cands if c["in_ans_formula"]],
                "all_shortlist_summary": {
                    "n_rel_tot": n_rel_tot,
                    "n_rel_e180_only": n_rel_e180_only,
                    "n_rel_real": n_rel_real,
                    "frac_e180_only": round(n_rel_e180_only / max(1, n_rel_tot), 4),
                    "n_nodes_all_e180": n_nodes_all_e180,
                },
            }

        mol_records.append({
            "dataset": ds_s,
            "molecule_id": mid_s,
            "in_s_conf": in_s_conf,
            "n_nodes": len(valid_nodes),
            "n_rel_tot": n_rel_tot,
            "n_rel_e180_only": n_rel_e180_only,
            "n_rel_real": n_rel_real,
            "n_rel_pol_matched": n_rel_pol_matched,
            "n_rel_pol_e180": n_rel_pol_e180,
            "n_nodes_with_rel": n_nodes_with_rel,
            "n_nodes_with_real_rel": n_nodes_with_real_rel,
            "n_nodes_all_e180": n_nodes_all_e180,
            "mean_max_t_all": float(np.mean(max_t_all_list)) if max_t_all_list else np.nan,
            "mean_max_t_real": float(np.mean(max_t_real_list)) if max_t_real_list else np.nan,
            "n_af_nodes": len(ans_nodes),
            "af_rel_tot": af_rel_tot,
            "af_rel_e180_only": af_rel_e180_only,
            "af_rel_real": af_rel_real,
            "af_nodes_with_rel": af_nodes_with_rel,
            "af_nodes_with_real_rel": af_nodes_with_real_rel,
        })

    log(f"Finished relative audit for {len(mol_records)} molecules in {time.time() - t_au:.1f}s")
    df_au = pd.DataFrame(mol_records)

    def summarize(sub: pd.DataFrame) -> dict[str, Any]:
        nt = int(sub["n_rel_tot"].sum())
        ne = int(sub["n_rel_e180_only"].sum())
        nr = int(sub["n_rel_real"].sum())
        npm = int(sub["n_rel_pol_matched"].sum())
        npe = int(sub["n_rel_pol_e180"].sum())
        nn = int(sub["n_nodes"].sum())
        nwr = int(sub["n_nodes_with_rel"].sum())
        nwrr = int(sub["n_nodes_with_real_rel"].sum())
        nae = int(sub["n_nodes_all_e180"].sum())
        af_t = int(sub["af_rel_tot"].sum())
        af_e = int(sub["af_rel_e180_only"].sum())
        af_nn = int(sub["n_af_nodes"].sum())
        af_wr = int(sub["af_nodes_with_rel"].sum())
        af_wrr = int(sub["af_nodes_with_real_rel"].sum())
        return {
            "n_molecules": int(len(sub)),
            "n_shortlist_nodes": nn,
            "top8_total_relatives": nt,
            "top8_e180_only_relatives": ne,
            "top8_real_relatives": nr,
            "frac_top8_e180_only": round(ne / max(1, nt), 4),
            "frac_top8_pol_matched_is_e180": round(npe / max(1, npm), 4),
            "frac_nodes_with_ge1_rel_all": round(nwr / max(1, nn), 4),
            "frac_nodes_with_ge1_rel_real": round(nwrr / max(1, nn), 4),
            "frac_nodes_all_rels_e180_only": round(nae / max(1, nn), 4),
            "mean_max_t_all": round(float(sub["mean_max_t_all"].mean()), 4) if sub["mean_max_t_all"].notna().any() else None,
            "mean_max_t_real": round(float(sub["mean_max_t_real"].mean()), 4) if sub["mean_max_t_real"].notna().any() else None,
            "answer_formula_frac_top8_e180_only": round(af_e / max(1, af_t), 4),
            "answer_formula_frac_nodes_ge1_rel_all": round(af_wr / max(1, af_nn), 4),
            "answer_formula_frac_nodes_ge1_rel_real": round(af_wrr / max(1, af_nn), 4),
        }

    composition_summary = {
        "enveda_0_4": summarize(df_au[df_au["dataset"] == "enveda_natural_products"]),
        "timsbench": summarize(df_au[df_au["dataset"] == "timsbench_plant_standards"]),
        "public_np_0_4": summarize(df_au[df_au["dataset"] == "public_natural_products"]),
        "gnps_0_4": summarize(df_au[df_au["dataset"] == "gnps_timstof_stress"]),
        "dev_0_4_all": summarize(df_au),
        "s_conf_all": summarize(df_au[df_au["in_s_conf"]]),
        "s_conf_enveda": summarize(df_au[df_au["in_s_conf"] & (df_au["dataset"] == "enveda_natural_products")]),
        "s_conf_timsbench": summarize(df_au[df_au["in_s_conf"] & (df_au["dataset"] == "timsbench_plant_standards")]),
    }

    for k, v in composition_summary.items():
        log(f"  {k:16s} (n={v['n_molecules']:4d}): top8_e180={v['frac_top8_e180_only']*100:5.1f}% "
            f"(pol_e180={v['frac_top8_pol_matched_is_e180']*100:5.1f}%), "
            f"af_e180={v['answer_formula_frac_top8_e180_only']*100:5.1f}%, "
            f"cov_all={v['frac_nodes_with_ge1_rel_all']*100:5.1f}% -> cov_real={v['frac_nodes_with_ge1_rel_real']*100:5.1f}%, "
            f"all_e180_nodes={v['frac_nodes_all_rels_e180_only']*100:5.1f}%")

    out = {
        "schema": "w16_anacross_relatives_audit_and_bench/v1",
        "casmi_files_read": 0,
        "external_check_rows_scored": 0,
        "read_disclosure": "dev04_cube parquets were loaded and filtered in-memory to is_dev04==True (DEV_DATASETS) before any computation; 0 CASMI files read, 0 external_check rows scored.",
        "ref_pool_stats": ref_pool_stats,
        "composition_summary": composition_summary,
        "tims_slip_ev_054ce0e8ddfa13d8": tims_slip_detail,
        "cpu_benchmark": bench_results,
        "total_seconds": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "relatives_audit_and_bench.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    df_au.to_parquet(OUT_DIR / "dev04_relatives_composition.parquet", index=False)
    log(f"Wrote {out_path} and dev04_relatives_composition.parquet")


if __name__ == "__main__":
    main()
