"""Idea #40a Stage-1 Kill-Test: Stratified per-ΔFormula Parent Quota (top-K per ΔF, modcos >= 0.38)
on existing curated 1-step biosynthetic SMIRKS (`virtual_np_grounded.CURATED_REACTIONS`).

0-CU CPU-only Stage-1 kill-test (<= 5 cores, nice -n 10, OMP_NUM_THREADS=1, zero CASMI reads).
Strictly enforces `hide_noref` / `hide_twins` + Condition B `del_map` (`excluded_parent_keys_by_mol`
and `deleted_keys_by_mol`).

Measures on `enveda_0_4` (168 total, 18 not_generated), `timsbench` (17 total, 3 not_generated),
and `public_np_0_4` (844 total):
  1. Disjoint raw Stage-1 Condition B recall over shipped Reach v3 `live` (`wide + glyco + mmp`).
  2. Explicit check of the 3/4 cap-dropped Enveda answers from `oracle_18_diagnosis.json`:
       ev-95a99864c8e50194, ev-b72668f097fc8f4d, ev-d7c8273e4158e8ad (+ ev-bd5acfebb60c7c15).
  3. Candidate/decoy count per molecule (raw & net-new over `live` Stage-2 score cache).
  4. `FLARE v2 + ens4` Stage-1 survival at K = 4, 6, 8, 12 net-new candidates/mol and exact
     Stage-1 Net@25% ceiling on `np_0_4` and `enveda_0_4`.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "track2_w8b_grounded_fb" / "idea40a"
CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"
ORACLE_DIAG = ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "oracle_18_diagnosis.json"

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
MODES: tuple[str, ...] = ("noref", "twins")
MAX_WORKERS = 5

TARGET_ENVEDA_CAP_DROPPED = (
    "ev-95a99864c8e50194",
    "ev-b72668f097fc8f4d",
    "ev-d7c8273e4158e8ad",
    "ev-bd5acfebb60c7c15",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_grounded_parents_stratified(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = VNG.UNIQUE_DELTAS,
    max_parents_per_delta: int = 3,
    max_parents_total: int = 96,
    min_modcos: float = 0.38,
    min_matched_peaks: int = 2,
    cross_adduct: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stratified per-ΔFormula parent selection: keeps up to `max_parents_per_delta` parents
    per (target_fkey, delta) passing `min_modcos` & `min_matched_peaks`."""
    t0 = time.time()
    n_mol = len(mol_ids)
    smol = np.asarray(spectra["mol"], np.int64)
    n_qspec = len(smol)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    compat_acode = (
        np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        if cross_adduct
        else np.full(n_qspec, -1, np.int64)
    )
    spec_order = np.argsort(smol, kind="stable")
    spec_per = np.bincount(smol, minlength=n_mol) if n_qspec else np.zeros(n_mol, np.int64)
    spec_first = np.r_[0, np.cumsum(spec_per)][:-1]

    cand_mol: list[int] = []
    cand_tfk: list[int] = []
    cand_didx: list[int] = []
    cand_prow: list[int] = []
    delta_list = list(deltas)
    delta_arr_mass = np.array(
        [VNG.DELTA_MASSES.get(d, float(np.asarray(d, dtype=np.float64) @ frules.MASSES)) for d in delta_list],
        np.float64,
    )

    for mi, mid in enumerate(mol_ids):
        if spec_per[mi] == 0:
            continue
        fkeys = mol_top_formulas.get(str(mid), ())
        if not fkeys:
            continue
        seen_mol_pfk: set[tuple[int, int, int]] = set()
        excl_pkeys = excluded_parent_keys_by_mol.get(str(mid), ()) if excluded_parent_keys_by_mol else ()
        for tfk in fkeys:
            tfk_i = int(tfk)
            t_counts = frules.unpack_keys([tfk_i])[0]
            for di, d in enumerate(delta_list):
                pfk = VNG.parent_formula_key(t_counts, d)
                if pfk is None:
                    continue
                a, b = parent_index.span(pfk)
                for prow in range(a, b):
                    if excl_pkeys and parent_index.keys[prow] in excl_pkeys:
                        continue
                    key_id = (tfk_i, di, prow)
                    if key_id in seen_mol_pfk:
                        continue
                    seen_mol_pfk.add(key_id)
                    cand_mol.append(mi)
                    cand_tfk.append(tfk_i)
                    cand_didx.append(di)
                    cand_prow.append(prow)

    n_cands = len(cand_mol)
    if n_cands == 0:
        return {str(m): [] for m in mol_ids}, {"n_molecules": n_mol, "seconds": round(time.time() - t0, 2)}

    c_mol = np.asarray(cand_mol, np.int64)
    c_tfk = np.asarray(cand_tfk, np.uint64)
    c_didx = np.asarray(cand_didx, np.int64)
    c_prow = np.asarray(cand_prow, np.int64)
    c_rkidx = parent_index.ref_key_idx[c_prow]

    k = spec_per[c_mol]
    tot_cs = int(k.sum())
    base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
    base_qspec = spec_order[
        np.repeat(spec_first[c_mol], k)
        + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))
    ]

    def _expand(ic, iq, ref_acodes):
        start, stop = ref.groups(c_rkidx[ic], ref_acodes)
        has = stop > start
        ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            z = np.zeros(0, np.int64)
            return z, z, z
        pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
        pr = np.repeat(start, m) + (
            np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m)
        )
        pc_arr, pq_arr = ic[pi], iq[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        return pc_arr, pq_arr, pr

    ec, eq, er = _expand(base_cand, base_qspec, acode[base_qspec])
    if cross_adduct and len(base_qspec):
        cc, cq, cr = _expand(base_cand, base_qspec, compat_acode[base_qspec])
    else:
        z = np.zeros(0, np.int64)
        cc, cq, cr = z, z, z

    all_c = np.concatenate([ec, cc]) if (len(ec) or len(cc)) else np.zeros(0, np.int64)
    all_q = np.concatenate([eq, cq]) if (len(eq) or len(cq)) else np.zeros(0, np.int64)
    all_r = np.concatenate([er, cr]) if (len(er) or len(cr)) else np.zeros(0, np.int64)

    if len(all_r) == 0:
        return {str(m): [] for m in mol_ids}, {"n_molecules": n_mol, "seconds": round(time.time() - t0, 2)}

    dmz_pairs = delta_arr_mass[c_didx[all_c]]
    scores, matches = VNG.pair_modified_cosines(
        all_q, all_r, dmz_pairs,
        spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        min_matched_peaks=min_matched_peaks,
    )

    best_cand_score = np.zeros(n_cands, np.float64)
    best_cand_match = np.zeros(n_cands, np.int32)
    np.maximum.at(best_cand_score, all_c, scores)
    pass_idx = np.flatnonzero(best_cand_score >= min_modcos)
    if len(pass_idx) > 0:
        pass_mask = np.isin(all_c, pass_idx)
        pc_p, sc_p, mp_p = all_c[pass_mask], scores[pass_mask], matches[pass_mask]
        is_best = np.abs(sc_p - best_cand_score[pc_p]) <= 1e-12
        np.maximum.at(best_cand_match, pc_p[is_best], mp_p[is_best])

    by_mol: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mol_ids}
    grouped: dict[int, list[tuple[float, int, int, int, int]]] = defaultdict(list)
    for ci in pass_idx:
        grouped[int(c_mol[ci])].append(
            (float(best_cand_score[ci]), int(best_cand_match[ci]), int(c_tfk[ci]), int(c_didx[ci]), int(c_prow[ci]))
        )

    tot_parents = 0
    for mi, rows in grouped.items():
        rows.sort(key=lambda x: (-x[0], -x[1], parent_index.keys[x[4]]))
        mid = str(mol_ids[mi])
        out_list: list[dict[str, Any]] = []
        seen_sig: set[tuple[str, int, int]] = set()
        per_delta_cnt: dict[tuple[int, int], int] = defaultdict(int)
        for sc, mp, tfk, di, prow in rows:
            if per_delta_cnt[(tfk, di)] >= max_parents_per_delta:
                continue
            pk = parent_index.keys[prow]
            sig = (pk, tfk, di)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            per_delta_cnt[(tfk, di)] += 1
            out_list.append({
                "target_fkey": int(tfk),
                "delta": delta_list[di],
                "delta_mass": float(delta_arr_mass[di]),
                "parent_key": pk,
                "parent_smiles": parent_index.smiles[prow],
                "parent_is_np": bool(parent_index.is_np[prow]),
                "modcos": round(float(sc), 6),
                "n_matched": int(mp),
            })
            if len(out_list) >= max_parents_total:
                break
        by_mol[mid] = out_list
        tot_parents += len(out_list)

    return by_mol, {
        "n_molecules": n_mol,
        "molecules_with_parent": int(sum(1 for v in by_mol.values() if v)),
        "total_parents_selected": int(tot_parents),
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    oracle_diag = json.loads(ORACLE_DIAG.read_text(encoding="utf-8"))
    not_gen_by_ds = {
        ds: {m["molecule_id"] for m in info["molecules"]}
        for ds, info in oracle_diag["datasets"].items()
    }
    _log(f"Loaded oracle_18_diagnosis: enveda not_gen={len(not_gen_by_ds['enveda_natural_products'])}, timsbench not_gen={len(not_gen_by_ds['timsbench_plant_standards'])}")

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(NP_DATASETS, base=base)
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    _log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,})")

    # Test stratified per-ΔF configs: (name, max_per_delta, min_modcos, max_virtual_per_mol)
    configs = [
        ("strat_k3_mc38", 3, 0.38, 128),
        ("strat_k3_mc30", 3, 0.30, 128),
        ("strat_k5_mc38", 5, 0.38, 160),
    ]

    report: dict[str, Any] = {
        "idea": "#40a Stratified per-ΔFormula parent quota on existing 67 curated SMIRKS",
        "configs": {},
    }

    for cfg_name, k_per_d, min_mc, max_virt in configs:
        _log(f"=== Running config {cfg_name} (top-{k_per_d}/ΔF, modcos>={min_mc}, max_virt={max_virt}) ===")
        cfg_res: dict[str, Any] = {"params": {"k_per_delta": k_per_d, "min_modcos": min_mc, "max_virt": max_virt}, "datasets": {}}

        for ds in NP_DATASETS:
            CBS.enforce_casmi_lock(dataset=ds)
            known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
            mols = [m for m in known["mols"] if mol_fold.get(m, "") in {"0", "1", "2", "3", "4"}]
            spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            flat_spec = VNS.load_flat_spectra(spectra_path, mols)
            del_map = {m: truth.get(m, set()) for m in mols}

            # Load existing Stage-2 score cache pairs to measure exact net-new Stage-2 pair count
            live_sc_df = pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas()
            cached_pairs = set(zip(live_sc_df["molecule_id"].astype(str), live_sc_df["key"].astype(str)))

            ds_res: dict[str, Any] = {"n_dev04": len(mols), "modes": {}}
            for mode in MODES:
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)

                # Load live pool keys (Condition B)
                wide = json.loads((CACHE_LIVE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
                glyco = json.loads((CACHE_LIVE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
                mmp = json.loads((CACHE_LIVE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
                live_mB = DRS.merge_reach_v2_sources(mols, wide["mB"], glyco_by_mol=glyco["mB"], mmp_by_mol=mmp["mB"])
                live_keys_B = {m: {str(r["key"]) for r in live_mB.get(m, [])} for m in mols}
                live_hits_B = {m for m in mols if bool(live_keys_B[m] & del_map[m])}

                # Condition B stratified parent grounding + 1-step SMIRKS generation
                parents_B, pstats = find_grounded_parents_stratified(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_delta=k_per_d, min_modcos=min_mc,
                )
                vB_raw, vstats = VNG.generate_grounded_virtual_candidates(
                    parents_B, idx, deleted_keys_by_mol=del_map,
                    max_virtual_per_mol=max_virt, processes=MAX_WORKERS,
                )

                # Compute disjoint net-new candidates over live_mB
                net_new_B: dict[str, list[dict[str, Any]]] = {}
                disjoint_hits: list[dict[str, Any]] = []
                not_gen_rescued: list[str] = []
                cap_dropped_rescued: list[str] = []
                total_net_new = 0
                uncached_pairs = set()

                for m in mols:
                    lk = live_keys_B[m]
                    tkeys = del_map[m]
                    nn = [c for c in vB_raw.get(m, []) if str(c["key"]) not in lk]
                    net_new_B[m] = nn
                    total_net_new += len(nn)
                    for c in nn:
                        if (m, str(c["key"])) not in cached_pairs:
                            uncached_pairs.add((m, str(c["key"])))
                    if m not in live_hits_B:
                        hit_cands = [c for c in nn if str(c["key"]) in tkeys]
                        if hit_cands:
                            best_h = hit_cands[0]
                            disjoint_hits.append({
                                "molecule_id": m,
                                "key": best_h["key"],
                                "best_reaction": best_h.get("best_reaction"),
                                "max_parent_modcos": best_h.get("max_parent_modcos"),
                                "n_parents": best_h.get("n_parents"),
                                "n_net_new_for_mol": len(nn),
                                "in_not_generated_list": m in not_gen_by_ds.get(ds, set()),
                            })
                            if m in not_gen_by_ds.get(ds, set()):
                                not_gen_rescued.append(m)
                            if m in TARGET_ENVEDA_CAP_DROPPED:
                                cap_dropped_rescued.append(m)

                _log(
                    f"  [{cfg_name} | {ds} {mode}] live_hits={len(live_hits_B)} | "
                    f"+disjoint_raw={len(disjoint_hits)} (not_gen={len(not_gen_rescued)}, cap_drop={cap_dropped_rescued}) | "
                    f"net_new={total_net_new:,} ({total_net_new/len(mols):.1f}/mol, uncached={len(uncached_pairs):,})"
                )

                # Stage-1 FLARE v2 + ens4 prefilter survival on net-new candidates for strat_k3_mc38 (noref)
                s1_surv = None
                if cfg_name == "strat_k3_mc38" and mode == "noref":
                    import torch
                    torch.set_num_threads(MAX_WORKERS)
                    # Cap raw per-mol candidates to top-32 by max_parent_modcos before ens4+FLARE2 prefilter
                    pre_cap = {
                        m: sorted(net_new_B[m], key=lambda c: (-float(c.get("max_parent_modcos", 0.0)), str(c["key"])))[:32]
                        for m in mols
                    }
                    pairs_to_score = [(m, str(c["smiles"])) for m in mols for c in pre_cap[m]]
                    if pairs_to_score:
                        _log(f"  [{ds} {mode}] Running ens4 + FLARE v2 Stage-1 prefilter on {len(pairs_to_score):,} pairs (<=32/mol)...")
                        ens4_cache: dict[tuple[str, str], float] = {}
                        flare2_cache: dict[tuple[str, str], float] = {}
                        DRW.score_pairs_ens4(
                            known["mols"], pairs_to_score, spectra_path, known["rk_stats"], ens4_cache,
                            processes=MAX_WORKERS, threads=MAX_WORKERS,
                        )
                        DRW.score_pairs_flare2(
                            known["mols"], pairs_to_score, spectra_path, flare2_cache,
                            processes=MAX_WORKERS,
                        )
                        s1_surv = {}
                        for K in (4, 6, 8, 12):
                            k_hits = 0
                            k_ng_hits = 0
                            k_cap_hits = []
                            k_uncached = set()
                            for m in mols:
                                nn = pre_cap[m]
                                if not nn:
                                    continue
                                e_vals = np.array([ens4_cache.get((m, str(c["smiles"])), float("nan")) for c in nn], np.float64)
                                f_vals = np.array([flare2_cache.get((m, str(c["smiles"])), float("nan")) for c in nn], np.float64)
                                mc_vals = np.array([float(c.get("max_parent_modcos", 0.0)) for c in nn], np.float64)
                                def _z(a):
                                    fin = np.isfinite(a)
                                    if fin.sum() < 2:
                                        return np.zeros_like(a)
                                    sd = float(np.std(a[fin]))
                                    return np.where(fin, (a - float(np.mean(a[fin]))) / max(sd, 1e-6), -5.0)
                                sc_s1 = 0.55 * _z(f_vals) + 0.45 * _z(e_vals) + 0.35 * _z(mc_vals)
                                order = np.argsort(-sc_s1, kind="mergesort")[:K]
                                chosen = [nn[j] for j in order]
                                for c in chosen:
                                    if (m, str(c["key"])) not in cached_pairs:
                                        k_uncached.add((m, str(c["key"])))
                                if m not in live_hits_B:
                                    if any(str(c["key"]) in del_map[m] for c in chosen):
                                        k_hits += 1
                                        if m in not_gen_by_ds.get(ds, set()):
                                            k_ng_hits += 1
                                        if m in TARGET_ENVEDA_CAP_DROPPED:
                                            k_cap_hits.append(m)
                            s1_surv[f"K{K}"] = {
                                "disjoint_hits": int(k_hits),
                                "not_gen_rescued": int(k_ng_hits),
                                "cap_dropped_rescued": sorted(k_cap_hits),
                                "net_new_uncached_pairs": int(len(k_uncached)),
                                "net25_ceiling_rank4": round(0.25 * 0.25 * k_hits / len(mols), 6),
                                "net25_ceiling_rank2": round(0.25 * 0.50 * k_hits / len(mols), 6),
                            }

                ds_res["modes"][mode] = {
                    "live_hits_B": len(live_hits_B),
                    "disjoint_raw_hits": len(disjoint_hits),
                    "not_gen_rescued_count": len(not_gen_rescued),
                    "not_gen_rescued_ids": sorted(not_gen_rescued),
                    "cap_dropped_rescued_ids": sorted(cap_dropped_rescued),
                    "total_net_new_cands": int(total_net_new),
                    "mean_net_new_per_mol": round(total_net_new / max(len(mols), 1), 2),
                    "uncached_stage2_pairs_raw": int(len(uncached_pairs)),
                    "disjoint_hit_details": disjoint_hits[:25],
                    "stage1_prefilter_survival": s1_surv,
                    "parent_stats": pstats,
                }
                if s1_surv:
                    for ktag, kr in s1_surv.items():
                        _log(
                            f"    Stage-1 {ktag}: +hits={kr['disjoint_hits']} (not_gen={kr['not_gen_rescued']}, "
                            f"cap_drop={kr['cap_dropped_rescued']}) | uncached_pairs={kr['net_new_uncached_pairs']:,} | "
                            f"Net@25% ceil(r4)={kr['net25_ceiling_rank4']:+.5f}"
                        )
            cfg_res["datasets"][ds] = ds_res
        report["configs"][cfg_name] = cfg_res

    out_p = RES_DIR / "idea40a_stratified_quota_killtest.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
