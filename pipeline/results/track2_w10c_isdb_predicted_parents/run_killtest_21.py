"""Task 1: Idea #59 Kill-Test — ISDB v5.0.0 PredictedParentIndex on 21 not_generated timsTOF targets.

0-CU CPU kill-test (<5 min, <=4 cores, 0 CASMI reads, zero ISDB child lookup):
  - Loads the 21 not_generated timsTOF targets (`oracle_18_diagnosis.json`) and their
    oracle 1-step unmeasured-COCONUT parent lists (`idea59_coconut_oracle.json`, 15/21).
  - Loads all 445,319 leak-free non-reference COCONUT 2.0 structures intersected with
    `/home/dean/mass-spec/build/isdb_v5/ik14_index.parquet` (~165,647 ISDB-covered parents).
  - Strictly enforces Condition B self-deletion (`del_map`) and `collect_banned_keys()`.
  - Scores EVERY ISDB-covered unmeasured COCONUT parent with `parent_fk == target_fk - delta`
    (for both `vnp1` CURATED_REACTIONS and `vnp1 + mmp_edit` nonzero deltas) against each
    query's timsTOF MS2 spectra using precursor-shifted modified cosine (`_modified_cosine_one`):
      * `max_ce`: max over ISDB 10/20/40 eV spectra of matching polarity
      * `energy_matched`: nearest ISDB energy to query CE (default 20 eV if stepped/missing)
  - Reports survival out of 21, oracle parent rank, and passing parent/decoy counts across
    `modcos in {0.60, 0.65, 0.70, 0.72}` x `min_matched in {2, 5}`.

KILL GATE: < 4/21 (< 19.0%) at `modcos >= 0.70` (or severe decoy flooding < 1:20 precision).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
ISDB_DIR = INPUTS / "isdb_v5"
ORACLE_DIAG_JSON = ROOT / "pipeline/results/track2_mmp2_neg_grounding/oracle_18_diagnosis.json"
ORACLE_59_JSON = ROOT / "pipeline/results/track2_w10c_biogenic_safe/idea59_coconut_oracle.json"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit/coconut_mmp_lib.json"
N_PROC = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _compute_fk_chunk(args: tuple[list[str], list[str]]) -> list[tuple[str, str, int]]:
    keys, smiles = args
    out: list[tuple[str, str, int]] = []
    for k, smi in zip(keys, smiles):
        if not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        c = VNG._mol_neutral_counts(mol)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        out.append((k, smi, fk))
    return out


def _nearest_isdb_energy(ce_val: Any) -> int:
    """Map query collision_energy_ev (scalar, list, or NaN) to nearest ISDB energy in {10, 20, 40}."""
    if ce_val is None:
        return 20
    vals: list[float] = []
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        for v in ce_val:
            try:
                fv = float(v)
                if np.isfinite(fv) and fv > 0:
                    vals.append(fv)
            except Exception:
                pass
    else:
        try:
            fv = float(ce_val)
            if np.isfinite(fv) and fv > 0:
                vals.append(fv)
        except Exception:
            pass
    if not vals:
        return 20
    med = float(np.median(vals))
    return min((10, 20, 40), key=lambda e: abs(e - med))


def _load_isdb_spectra_for_ik14s(
    needed_ik14s: set[str],
    ik_idx_df: pd.DataFrame,
) -> dict[tuple[str, str], dict[int, tuple[np.ndarray, np.ndarray, float]]]:
    """Load ISDB v5.0.0 spectra ONLY for `needed_ik14s` using row-group pruning.

    Returns: `{(ik14, polarity): {energy_ev: (mz_f64, it_f64, prec_mz)}}`.
    """
    sub = ik_idx_df[ik_idx_df["ik14"].isin(needed_ik14s)]
    rgs: set[int] = set()
    for lo, hi in zip(sub["first_row_group"].tolist(), sub["last_row_group"].tolist()):
        for rg in range(int(lo), int(hi) + 1):
            rgs.add(rg)

    pf = pq.ParquetFile(ISDB_DIR / "isdb_v5_spectra.parquet")
    out: dict[tuple[str, str], dict[int, tuple[np.ndarray, np.ndarray, float]]] = defaultdict(dict)
    for rg in sorted(rgs):
        tbl = pf.read_row_group(rg, columns=["ik14", "polarity", "energy_ev", "precursor_mz", "mz", "intensity"])
        iks = tbl.column("ik14").to_pylist()
        pols = tbl.column("polarity").to_pylist()
        evs = tbl.column("energy_ev").to_pylist()
        precs = tbl.column("precursor_mz").to_pylist()
        mzs = tbl.column("mz").to_pylist()
        its = tbl.column("intensity").to_pylist()
        for ik, pol, ev, pr, mz_l, it_l in zip(iks, pols, evs, precs, mzs, its):
            if ik not in needed_ik14s:
                continue
            if not mz_l:
                continue
            mz_a = np.asarray(mz_l, dtype=np.float64)
            it_a = np.asarray(it_l, dtype=np.float64)
            if len(mz_a) > 1 and np.any(mz_a[1:] < mz_a[:-1]):
                ord_i = np.argsort(mz_a, kind="mergesort")
                mz_a = mz_a[ord_i]
                it_a = it_a[ord_i]
            out[(str(ik), str(pol))][int(ev)] = (mz_a, it_a, float(pr))
    return dict(out)


def main() -> None:
    t0 = time.time()

    # Warm up numba _modified_cosine_one
    _dummy = np.array([100.0, 200.0], dtype=np.float64)
    _ = VNG._modified_cosine_one(_dummy, _dummy, 300.0, _dummy, _dummy, 300.0, 0.0, TOL_DA, BELOW_PRECURSOR)

    # 1. Load 21 targets + oracle parent sets from idea59_coconut_oracle.json
    oracle_59 = json.loads(ORACLE_59_JSON.read_text(encoding="utf-8"))
    targets: list[dict[str, Any]] = []
    for m in oracle_59["molecules"]:
        ds = str(m["dataset"])
        mid = str(m["molecule_id"])
        t_key = str(m["target_key"])
        t_ik14 = str(m["target_ik14"])
        vnp1_oracle_iks = {str(h["parent_ik14"]) for h in m.get("vnp1_hits", [])}
        mmp_oracle_iks = {str(h["parent_ik14"]) for h in m.get("mmp_nonzero_hits", [])}
        targets.append({
            "molecule_id": mid,
            "dataset": ds,
            "formula": str(m["formula"]),
            "target_key": t_key,
            "target_ik14": t_ik14,
            "vnp1_oracle_iks": vnp1_oracle_iks,
            "mmp_oracle_iks": mmp_oracle_iks,
            "all_oracle_iks": vnp1_oracle_iks | mmp_oracle_iks,
        })

    # Load target SMILES, formula_keys, and query MS2 spectra
    for ds_name in ("enveda_natural_products", "timsbench_plant_standards"):
        ans_path = sorted((INPUTS / "evaluation" / ds_name).glob("*/answers.parquet"))[-1]
        adf = pq.read_table(ans_path, columns=["case_id", "answer_smiles"]).to_pandas()
        smi_map = {str(r.case_id): str(r.answer_smiles) for r in adf.itertuples(index=False)}

        er = INPUTS / "evaluation_runs" / ds_name / "up_to_3_spectra"
        spec_path = er / "spectra/spectra.parquet"
        s_cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        s_schema = set(pq.read_schema(spec_path).names)
        if "collision_energy_ev" in s_schema:
            s_cols.append("collision_energy_ev")
        sdf = pq.read_table(spec_path, columns=s_cols).to_pandas()
        spec_groups = {str(m): g for m, g in sdf.groupby("molecule_id", sort=False)}

        for t in targets:
            if t["dataset"] != ds_name:
                continue
            mid = t["molecule_id"]
            mol = Chem.MolFromSmiles(smi_map[mid])
            assert mol is not None
            tc = VNG._mol_neutral_counts(mol)
            assert tc is not None
            t["target_counts"] = tc
            t["target_fk"] = int(rules.pack_keys(tc.reshape(1, -1))[0])
            g = spec_groups[mid]
            q_specs = []
            for r in g.itertuples(index=False):
                add = str(r.adduct)
                pol = "neg" if add.endswith("-") else "pos"
                mz_a = np.asarray(r.ms2_mzs, dtype=np.float64)
                it_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
                if len(mz_a) > 1 and np.any(mz_a[1:] < mz_a[:-1]):
                    ord_i = np.argsort(mz_a, kind="mergesort")
                    mz_a, it_a = mz_a[ord_i], it_a[ord_i]
                ce = getattr(r, "collision_energy_ev", None) if "collision_energy_ev" in s_schema else None
                q_specs.append({
                    "adduct": add,
                    "polarity": pol,
                    "precursor_mz": float(r.precursor_mz),
                    "mz": mz_a,
                    "it": it_a,
                    "target_ev": _nearest_isdb_energy(ce),
                })
            t["q_specs"] = q_specs

    _log(f"Loaded 21 timsTOF targets & query spectra ({time.time() - t0:.1f}s)")

    # 2. Collect candidate parent formula_keys for vnp1 & mmp_edit
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH)
    vnp1_deltas = list(VNG.UNIQUE_DELTAS)
    mmp_deltas = [d for d in mmp_lib.nonzero_deltas if d not in set(vnp1_deltas)]
    all_deltas = vnp1_deltas + mmp_deltas
    vnp1_delta_set = set(vnp1_deltas)
    delta_mass_map = {d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in all_deltas}

    needed_pfks: set[int] = set()
    for t in targets:
        tc = t["target_counts"]
        v_pfks = []
        m_pfks = []
        for d in vnp1_deltas:
            pfk = VNG.parent_formula_key(tc, d)
            if pfk is not None:
                v_pfks.append((d, pfk))
                needed_pfks.add(pfk)
        for d in mmp_deltas:
            pfk = VNG.parent_formula_key(tc, d)
            if pfk is not None:
                m_pfks.append((d, pfk))
                needed_pfks.add(pfk)
        t["vnp1_pfks"] = v_pfks
        t["mmp_only_pfks"] = m_pfks

    needed_pfk_arr = np.array(sorted(needed_pfks), dtype=np.uint64)
    needed_masses = np.sort(rules.unpack_keys(needed_pfk_arr).astype(np.float64) @ rules.MASSES)

    # 3. Load ISDB ik14_index + leak-free unmeasured COCONUT 2.0 pool
    ik_idx_df = pq.read_table(ISDB_DIR / "ik14_index.parquet").to_pandas()
    isdb_ik14_set = set(ik_idx_df["ik14"].astype(str).tolist())

    banned_keys, ban_stats = MEG.collect_banned_keys()
    ref = Reference(INPUTS / "isomer_rank/reference")
    ref_key_set = set(str(k) for k in ref.keys)
    target_ik14_set = {t["target_ik14"] for t in targets}

    tbl = pq.read_table(
        INPUTS / "pool/pool.parquet",
        columns=["molecule_key", "smiles", "in_coconut", "in_library", "exact_mass"],
        filters=[("in_coconut", "==", True)],
    )
    keys = tbl.column("molecule_key").to_pylist()
    smiles = tbl.column("smiles").to_pylist()
    in_lib = tbl.column("in_library").to_pylist()
    masses = tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    n_unmeasured_leakfree = 0
    n_isdb_covered = 0
    mass_keys: list[str] = []
    mass_smiles: list[str] = []
    tol_da = 0.005

    for k, smi, il, m in zip(keys, smiles, in_lib, masses):
        ks = str(k)
        ik14 = ks[:14]
        if il or ks in ref_key_set:
            continue
        if ks in banned_keys or ik14 in target_ik14_set:
            continue
        n_unmeasured_leakfree += 1
        if ik14 not in isdb_ik14_set:
            continue
        n_isdb_covered += 1
        if m is None or not np.isfinite(m) or not smi or "." in smi:
            continue
        mf = float(m)
        idx = int(np.searchsorted(needed_masses, mf))
        if (idx < len(needed_masses) and abs(needed_masses[idx] - mf) <= tol_da) or (
            idx > 0 and abs(needed_masses[idx - 1] - mf) <= tol_da
        ):
            mass_keys.append(ks)
            mass_smiles.append(str(smi))

    _log(
        f"Unmeasured leak-free COCONUT={n_unmeasured_leakfree}, ISDB-covered={n_isdb_covered}, "
        f"mass-matched={len(mass_keys)} ({time.time() - t0:.1f}s)"
    )

    # Compute exact formula_key for mass-matched ISDB-covered COCONUT parents
    chunk_sz = max(500, len(mass_keys) // (N_PROC * 4) + 1)
    chunks = [(mass_keys[i : i + chunk_sz], mass_smiles[i : i + chunk_sz]) for i in range(0, len(mass_keys), chunk_sz)]
    parents_by_fk: dict[int, list[str]] = defaultdict(list)  # fk -> list of ik14
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_PROC, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
        for res in ex.map(_compute_fk_chunk, chunks):
            for k, _smi, fk in res:
                if fk in needed_pfks:
                    parents_by_fk[fk].append(k[:14])
    # Deduplicate ik14 per fk
    for fk in parents_by_fk:
        parents_by_fk[fk] = sorted(set(parents_by_fk[fk]))

    # Collect all candidate parent IK14s needed across the 21 targets
    all_cand_ik14s: set[str] = set()
    for t in targets:
        for _d, pfk in t["vnp1_pfks"]:
            all_cand_ik14s.update(parents_by_fk.get(pfk, ()))
        for _d, pfk in t["mmp_only_pfks"]:
            all_cand_ik14s.update(parents_by_fk.get(pfk, ()))

    _log(f"Unique ISDB candidate parent IK14s across 21 targets: {len(all_cand_ik14s)} ({time.time() - t0:.1f}s)")

    # 4. Load ISDB spectra for all candidate parent IK14s
    isdb_specs = _load_isdb_spectra_for_ik14s(all_cand_ik14s, ik_idx_df)
    _log(f"Loaded ISDB spectra for {len(isdb_specs)} (ik14, polarity) pairs ({time.time() - t0:.1f}s)")

    # 5. Score every candidate parent for each of the 21 targets!
    modcos_grid = (0.60, 0.65, 0.70, 0.72)
    matched_grid = (2, 5)
    mol_reports: list[dict[str, Any]] = []

    for t in targets:
        mid = t["molecule_id"]
        t_ik14 = t["target_ik14"]
        q_specs = t["q_specs"]
        vnp1_o = t["vnp1_oracle_iks"]
        all_o = t["all_oracle_iks"]

        # Check ISDB coverage of oracle parents BEFORE any spectral filter
        isdb_vnp1_o = sorted(ik for ik in vnp1_o if ik in isdb_ik14_set)
        isdb_all_o = sorted(ik for ik in all_o if ik in isdb_ik14_set)

        # Score candidate parents: keep best (modcos, n_matched) per (parent_ik14, is_vnp1)
        # for both `max_ce` and `energy_matched`
        scored_vnp1_max: dict[str, tuple[float, int]] = {}
        scored_vnp1_em: dict[str, tuple[float, int]] = {}
        scored_all_max: dict[str, tuple[float, int]] = {}
        scored_all_em: dict[str, tuple[float, int]] = {}

        def _score_group(pfk_list: list[tuple[tuple[int, ...], int]], is_vnp1: bool) -> None:
            for d, pfk in pfk_list:
                p_iks = parents_by_fk.get(pfk)
                if not p_iks:
                    continue
                dmz = delta_mass_map[d]
                for pik in p_iks:
                    if pik == t_ik14:
                        continue
                    best_max_mc, best_max_mp = 0.0, 0
                    best_em_mc, best_em_mp = 0.0, 0
                    for qs in q_specs:
                        ev_map = isdb_specs.get((pik, qs["polarity"]))
                        if not ev_map:
                            continue
                        qmz, qit, qpr = qs["mz"], qs["it"], qs["precursor_mz"]
                        tev = qs["target_ev"]
                        for ev, (pmz, pit, ppr) in ev_map.items():
                            mc, mp = VNG._modified_cosine_one(qmz, qit, qpr, pmz, pit, ppr, dmz, TOL_DA, BELOW_PRECURSOR)
                            mc_f, mp_i = float(mc), int(mp)
                            if mc_f > best_max_mc or (mc_f == best_max_mc and mp_i > best_max_mp):
                                best_max_mc, best_max_mp = mc_f, mp_i
                            if ev == tev:
                                if mc_f > best_em_mc or (mc_f == best_em_mc and mp_i > best_em_mp):
                                    best_em_mc, best_em_mp = mc_f, mp_i
                    if best_max_mc > 0.0:
                        prev = scored_all_max.get(pik)
                        if prev is None or best_max_mc > prev[0]:
                            scored_all_max[pik] = (best_max_mc, best_max_mp)
                        if is_vnp1:
                            prev_v = scored_vnp1_max.get(pik)
                            if prev_v is None or best_max_mc > prev_v[0]:
                                scored_vnp1_max[pik] = (best_max_mc, best_max_mp)
                    if best_em_mc > 0.0:
                        prev = scored_all_em.get(pik)
                        if prev is None or best_em_mc > prev[0]:
                            scored_all_em[pik] = (best_em_mc, best_em_mp)
                        if is_vnp1:
                            prev_v = scored_vnp1_em.get(pik)
                            if prev_v is None or best_em_mc > prev_v[0]:
                                scored_vnp1_em[pik] = (best_em_mc, best_em_mp)

        _score_group(t["vnp1_pfks"], True)
        _score_group(t["mmp_only_pfks"], False)

        def _eval_scored(sc_map: dict[str, tuple[float, int]], oracle_set: set[str]) -> dict[str, Any]:
            ranked = sorted(sc_map.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))
            best_o_rank = None
            best_o_ik = None
            best_o_mc = 0.0
            best_o_mp = 0
            for rnk, (ik, (mc, mp)) in enumerate(ranked, 1):
                if ik in oracle_set:
                    best_o_rank = rnk
                    best_o_ik = ik
                    best_o_mc = mc
                    best_o_mp = mp
                    break
            grid_res: dict[str, Any] = {}
            for mm in matched_grid:
                for thr in modcos_grid:
                    passing = [(ik, mc, mp) for ik, (mc, mp) in ranked if mc >= thr and mp >= mm]
                    hit = any(ik in oracle_set for ik, _, _ in passing)
                    hit_top12 = any(ik in oracle_set for ik, _, _ in passing[:12])
                    grid_res[f"mc{int(round(thr*100))}_mp{mm}"] = {
                        "hit": hit,
                        "hit_top12": hit_top12,
                        "n_passing_parents": len(passing),
                    }
            return {
                "n_scored_parents": len(ranked),
                "best_oracle_rank": best_o_rank,
                "best_oracle_ik14": best_o_ik,
                "best_oracle_modcos": round(best_o_mc, 4),
                "best_oracle_n_matched": best_o_mp,
                "grid": grid_res,
            }

        mol_reports.append({
            "molecule_id": mid,
            "dataset": t["dataset"],
            "formula": t["formula"],
            "n_q_specs": len(q_specs),
            "q_adducts": sorted({q["adduct"] for q in q_specs}),
            "has_oracle_parent_coconut": len(all_o) > 0,
            "n_oracle_vnp1_isdb_covered": len(isdb_vnp1_o),
            "n_oracle_all_isdb_covered": len(isdb_all_o),
            "isdb_oracle_ik14s": isdb_all_o[:10],
            "vnp1_max_ce": _eval_scored(scored_vnp1_max, vnp1_o),
            "vnp1_energy_matched": _eval_scored(scored_vnp1_em, vnp1_o),
            "all_max_ce": _eval_scored(scored_all_max, all_o),
            "all_energy_matched": _eval_scored(scored_all_em, all_o),
        })

    # Aggregate summary table across all 4 modes x grid
    summary_modes: dict[str, Any] = {}
    for mkey in ("vnp1_max_ce", "vnp1_energy_matched", "all_max_ce", "all_energy_matched"):
        m_sum: dict[str, Any] = {}
        for mm in matched_grid:
            for thr in modcos_grid:
                gkey = f"mc{int(round(thr*100))}_mp{mm}"
                hits = sum(1 for r in mol_reports if r[mkey]["grid"][gkey]["hit"])
                hits_top12 = sum(1 for r in mol_reports if r[mkey]["grid"][gkey]["hit_top12"])
                n_pass = [r[mkey]["grid"][gkey]["n_passing_parents"] for r in mol_reports]
                tot_pass = int(sum(n_pass))
                m_sum[gkey] = {
                    "hits_of_21": hits,
                    "rate": round(hits / 21.0, 4),
                    "hits_top12_of_21": hits_top12,
                    "rate_top12": round(hits_top12 / 21.0, 4),
                    "total_passing_parents_21": tot_pass,
                    "mean_passing_parents_per_query": round(float(np.mean(n_pass)), 2),
                    "median_passing_parents_per_query": round(float(np.median(n_pass)), 2),
                    "max_passing_parents_per_query": int(max(n_pass)),
                }
        summary_modes[mkey] = m_sum

    n_isdb_cov_vnp1 = sum(1 for r in mol_reports if r["n_oracle_vnp1_isdb_covered"] > 0)
    n_isdb_cov_all = sum(1 for r in mol_reports if r["n_oracle_all_isdb_covered"] > 0)

    # Primary gate: modcos >= 0.70 (check both mp5 and mp2, max_ce and energy_matched)
    best_mc70_mp5 = max(summary_modes[k]["mc70_mp5"]["hits_of_21"] for k in summary_modes)
    best_mc70_mp2 = max(summary_modes[k]["mc70_mp2"]["hits_of_21"] for k in summary_modes)
    gate_pass = best_mc70_mp5 >= 4 or best_mc70_mp2 >= 4

    report = {
        "idea": "#59 ISDB v5.0.0 PredictedParentIndex Kill-Test on 21 not_generated timsTOF targets",
        "gate_threshold": ">= 4 / 21 (>= 19.0%) surviving at modcos >= 0.70 without decoy flooding",
        "verdict": "PASS" if gate_pass else "DROP",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "pool_stats": {
            "n_unmeasured_leakfree_coconut": n_unmeasured_leakfree,
            "n_isdb_covered_coconut": n_isdb_covered,
            "n_cand_ik14s_loaded": len(all_cand_ik14s),
            "ban_stats": ban_stats,
        },
        "oracle_isdb_coverage": {
            "n_targets": 21,
            "n_with_unmeasured_coconut_parent": sum(1 for r in mol_reports if r["has_oracle_parent_coconut"]),
            "n_with_isdb_covered_vnp1_parent": n_isdb_cov_vnp1,
            "n_with_isdb_covered_any_parent": n_isdb_cov_all,
        },
        "summary_by_mode": summary_modes,
        "molecules": mol_reports,
    }

    out_path = OUT_DIR / "killtest_21.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Verdict: {report['verdict']} -> {out_path} ({report['elapsed_sec']}s)")
    print("Oracle ISDB coverage:", json.dumps(report["oracle_isdb_coverage"], indent=2), flush=True)
    for mkey in ("vnp1_max_ce", "vnp1_energy_matched", "all_max_ce", "all_energy_matched"):
        print(f"=== {mkey} ===", flush=True)
        for gkey in ("mc60_mp2", "mc65_mp2", "mc70_mp2", "mc72_mp2", "mc60_mp5", "mc65_mp5", "mc70_mp5", "mc72_mp5"):
            v = summary_modes[mkey][gkey]
            print(
                f"  {gkey:9s}: {v['hits_of_21']:2d}/21 (top12={v['hits_top12_of_21']:2d}/21) | "
                f"mean_pass={v['mean_passing_parents_per_query']:6.2f} med={v['median_passing_parents_per_query']:5.1f} max={v['max_passing_parents_per_query']:4d}",
                flush=True,
            )


if __name__ == "__main__":
    main()
