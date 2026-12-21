"""Phase-2 Step 1: Idea #59 Rank-TopK ISDB-COCONUT Stage-1 Generation across dev04 (0-CU CPU).

Uses strictly rank-based top-K unmeasured ISDB-COCONUT 2.0 parents (`top-2 vnp1` +
`top-1 mmp_edit` per eligible query with `modcos >= 0.30, mp >= 4`, ZERO ISDB child lookup,
strict Condition B `del_map` self-deletion, deduplicated against `index.arrow` and existing
`live` Stage-1/2 pools).

Eligible queries: `!promoted & n_admitted_live < 2` under `reach_v3_p12_hygiene` (also tags
`n_admitted_live == 0` sub-slice). Ranks raw children per query with FLARE v2 (`flare_v2_ema.pt`,
`strip_stereo=False`) and measures exact Stage-1 disjoint hits & pair counts at `K_child = 3`
and `K_child = 2` (and `vnp1`-only vs `vnp1 + mmp_edit`) across `enveda_0_4`, `timsbench`,
`public_natural_products`, `np_0_4`, and `gnps_timstof_stress`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import importlib.util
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
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.flare import scorer as flare_scorer
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w10c_isdb_predicted_parents"
ISDB_DIR = INPUTS / "isdb_v5"
SCORE_CACHE = INPUTS / "track2_reach_v2/score_cache"
E180_PATH = INPUTS / "isomer_rank/e180_only_keys.npy"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit/coconut_mmp_lib.json"
FLARE_V2_CKPT = INPUTS / "flare/flare_v2_ema.pt"

ALL_DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
N_PROC = 4

REACH_V3_P12_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _load_phase2_module():
    p = ROOT / "pipeline/results/track2_reach_v3_placement/run_phase2_eval.py"
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_e180_parent_only(row: dict[str, Any], e180: set[str]) -> bool:
    bpk = str(row.get("best_parent_key") or "")
    if bpk not in e180:
        return False
    if bool(row.get("has_regio")) or bool(row.get("has_glyco_core")) or bool(row.get("has_mmp_seed")):
        return False
    return True


def _filter_items_e180(items: list[dict[str, Any]], e180: set[str]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        keepA = [i for i, g in enumerate(it["novA"]) if not _is_e180_parent_only(g, e180)]
        keepB = [i for i, g in enumerate(it["novB"]) if not _is_e180_parent_only(g, e180)]
        novA = [it["novA"][i] for i in keepA]
        novB = [it["novB"][i] for i in keepB]
        XA = it["XA"][keepA] if len(keepA) else np.zeros((0, it["XA"].shape[1]), dtype=np.float64)
        XB = it["XB"][keepB] if len(keepB) else np.zeros((0, it["XB"].shape[1]), dtype=np.float64)
        yB = it["yB"][keepB] if len(keepB) else np.zeros(0, dtype=np.float64)
        it2 = dict(it)
        it2.update({"novA": novA, "novB": novB, "XA": XA, "XB": XB, "yB": yB})
        out.append(it2)
    return out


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


def _load_isdb_spectra_for_ik14s(
    needed_ik14s: set[str],
    ik_idx_df: pd.DataFrame,
) -> dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Load ISDB v5.0.0 10/20/40 eV spectra for `needed_ik14s` as compact float64 arrays."""
    sub = ik_idx_df[ik_idx_df["ik14"].isin(needed_ik14s)]
    rgs: set[int] = set()
    for lo, hi in zip(sub["first_row_group"].tolist(), sub["last_row_group"].tolist()):
        for rg in range(int(lo), int(hi) + 1):
            rgs.add(rg)

    pf = pq.ParquetFile(ISDB_DIR / "isdb_v5_spectra.parquet")
    out: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    for rg in sorted(rgs):
        tbl = pf.read_row_group(rg, columns=["ik14", "polarity", "precursor_mz", "mz", "intensity"])
        iks = tbl.column("ik14").to_pylist()
        pols = tbl.column("polarity").to_pylist()
        precs = tbl.column("precursor_mz").to_pylist()
        mzs = tbl.column("mz").to_pylist()
        its = tbl.column("intensity").to_pylist()
        for ik, pol, pr, mz_l, it_l in zip(iks, pols, precs, mzs, its):
            if ik not in needed_ik14s or not mz_l:
                continue
            mz_a = np.asarray(mz_l, dtype=np.float64)
            it_a = np.asarray(it_l, dtype=np.float64)
            if len(mz_a) > 1 and np.any(mz_a[1:] < mz_a[:-1]):
                ord_i = np.argsort(mz_a, kind="mergesort")
                mz_a, it_a = mz_a[ord_i], it_a[ord_i]
            out[(str(ik), str(pol))].append((mz_a, it_a, float(pr)))
    return dict(out)


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)

    # Warm up numba
    _d = np.array([100.0, 200.0], dtype=np.float64)
    _ = VNG._modified_cosine_one(_d, _d, 300.0, _d, _d, 300.0, 0.0, TOL_DA, BELOW_PRECURSOR)

    # 1. Determine exact eligible queries (`!promoted & n_admitted_live < 2`) under reach_v3_p12_hygiene
    _log("=== Step 1: Identifying eligible isolated-fallback queries (!promoted & n_live < 2) ===")
    e180 = _load_e180()
    R = _load_phase2_module()
    st = R.load_static(SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)

    # Use noref OOF to identify eligible queries and live pools
    items_nr = _filter_items_e180(R.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    pA_nr, pB_nr, _ = R.run_oof(items_nr, LIR.FEATURE_SCHEMA_V1)
    res_nr = R.apply_policy(items_nr, pA_nr, pB_nr, REACH_V3_P12_POLICY)
    admA_by_mid = {str(m): rows for m, rows in zip(res_nr["mid"], res_nr["admA"])}
    admB_by_mid = {str(m): rows for m, rows in zip(res_nr["mid"], res_nr["admB"])}

    eligible_meta: dict[str, dict[str, Any]] = {}
    live_keys_A: dict[str, set[str]] = {}
    live_keys_B: dict[str, set[str]] = {}
    for it in items_nr:
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        ds = str(it["dataset"])
        # Check promoted status on known rows (Condition A and Condition B)
        prom_A = any(bool(r.get("promoted", False)) for r in it["rows_A"])
        prom_B = any(bool(r.get("promoted", False)) for r in it["rows_B"])
        n_adm_A = sum(1 for r in admA_by_mid[mid] if bool(r.get("is_generated", False)))
        n_adm_B = sum(1 for r in admB_by_mid[mid] if bool(r.get("is_generated", False)))
        elig_A = (not prom_A) and (n_adm_A < 2)
        elig_B = (not prom_B) and (n_adm_B < 2)
        live_keys_A[mid] = {str(g["key"]) for g in it["novA"]}
        live_keys_B[mid] = {str(g["key"]) for g in it["novB"]}
        if elig_A or elig_B:
            eligible_meta[mid] = {
                "dataset": ds,
                "elig_A": elig_A,
                "elig_B": elig_B,
                "n_adm_A": n_adm_A,
                "n_adm_B": n_adm_B,
                "n_live_0_B": (not prom_B) and (n_adm_B == 0),
                "n_live_0_A": (not prom_A) and (n_adm_A == 0),
            }

    n_elig_np = sum(1 for v in eligible_meta.values() if v["dataset"] in NP_DATASETS and v["elig_B"])
    n_elig_gnps = sum(1 for v in eligible_meta.values() if v["dataset"] == "gnps_timstof_stress" and v["elig_B"])
    _log(f"Eligible queries (elig_A or elig_B): total={len(eligible_meta)}, np_0_4_B={n_elig_np}, gnps_B={n_elig_gnps} ({time.time() - t0:.1f}s)")

    # 2. Get Top-2 formulas (`formula_llr_fix3` / `window5_prior_ppm`) for every eligible query
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    cand_df = cand_df[cand_df["molecule_id"].isin(set(eligible_meta.keys()))]

    top2_fks_A: dict[str, list[int]] = {}
    top2_fks_B: dict[str, list[int]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        sA = g.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
        top2_fks_A[mid_s] = [int(x) for x in sA.index[:2]]
        gb = g[~g["is_answer"].astype(bool)]
        if not gb.empty:
            sB = gb.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
            top2_fks_B[mid_s] = [int(x) for x in sB.index[:2]]
        else:
            top2_fks_B[mid_s] = top2_fks_A[mid_s]

    # 3. Index all 165,756 ISDB-covered leak-free unmeasured COCONUT 2.0 structures by formula_key
    _log("=== Step 2: Indexing ISDB-covered unmeasured COCONUT 2.0 parents ===")
    ik_idx_df = pq.read_table(ISDB_DIR / "ik14_index.parquet").to_pandas()
    isdb_ik14_set = set(ik_idx_df["ik14"].astype(str).tolist())
    banned_keys, _ = MEG.collect_banned_keys()
    ref = Reference(INPUTS / "isomer_rank/reference")
    ref_key_set = set(str(k) for k in ref.keys)
    idx = Index(INPUTS / "formula_to_isomer/index")

    tbl = pq.read_table(
        INPUTS / "pool/pool.parquet",
        columns=["molecule_key", "smiles", "in_coconut", "in_library"],
        filters=[("in_coconut", "==", True)],
    )
    c_keys = tbl.column("molecule_key").to_pylist()
    c_smiles = tbl.column("smiles").to_pylist()
    c_in_lib = tbl.column("in_library").to_pylist()

    isdb_c_keys: list[str] = []
    isdb_c_smiles: list[str] = []
    for k, smi, il in zip(c_keys, c_smiles, c_in_lib):
        ks = str(k)
        if il or ks in ref_key_set or ks in banned_keys:
            continue
        if ks[:14] not in isdb_ik14_set:
            continue
        if not smi or "." in smi:
            continue
        isdb_c_keys.append(ks)
        isdb_c_smiles.append(str(smi))

    chunk_sz = max(1000, len(isdb_c_keys) // (N_PROC * 6) + 1)
    chunks = [(isdb_c_keys[i : i + chunk_sz], isdb_c_smiles[i : i + chunk_sz]) for i in range(0, len(isdb_c_keys), chunk_sz)]
    parents_by_fk: dict[int, list[tuple[str, str]]] = defaultdict(list)  # fk -> [(ik14, smiles)]
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_PROC, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
        for res in ex.map(_compute_fk_chunk, chunks):
            for k, smi, fk in res:
                parents_by_fk[fk].append((k[:14], smi))
    # Deduplicate by ik14 per fk
    for fk in list(parents_by_fk.keys()):
        seen_ik: dict[str, str] = {}
        for ik, smi in parents_by_fk[fk]:
            if ik not in seen_ik:
                seen_ik[ik] = smi
        parents_by_fk[fk] = list(seen_ik.items())

    _log(f"Indexed {sum(len(v) for v in parents_by_fk.values())} ISDB-covered unmeasured COCONUT parents across {len(parents_by_fk)} formulas ({time.time() - t0:.1f}s)")

    # 4. Prepare delta tables (vnp1 = 41 deltas; mmp_edit = top-200 nonzero deltas by count for speed)
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH)
    vnp1_deltas = list(VNG.UNIQUE_DELTAS)
    vnp1_dset = set(vnp1_deltas)
    mmp_deltas = [d for d in mmp_lib.nonzero_deltas[:250] if d not in vnp1_dset]
    delta_mass_map = {d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in (vnp1_deltas + mmp_deltas)}

    # Collect which parent IK14s are actually referenced by eligible queries
    needed_ik14s: set[str] = set()
    query_pfks: dict[str, tuple[list[tuple[int, tuple[int, ...], int]], list[tuple[int, tuple[int, ...], int]]]] = {}
    for mid in eligible_meta:
        fks_union = list(dict.fromkeys(top2_fks_A.get(mid, []) + top2_fks_B.get(mid, [])))
        v_list = []
        m_list = []
        for tfk in fks_union:
            tc = rules.unpack_keys([tfk])[0]
            for d in vnp1_deltas:
                pfk = VNG.parent_formula_key(tc, d)
                if pfk is not None and pfk in parents_by_fk:
                    v_list.append((tfk, d, pfk))
                    for ik, _ in parents_by_fk[pfk]:
                        needed_ik14s.add(ik)
            for d in mmp_deltas:
                pfk = VNG.parent_formula_key(tc, d)
                if pfk is not None and pfk in parents_by_fk:
                    m_list.append((tfk, d, pfk))
                    for ik, _ in parents_by_fk[pfk]:
                        needed_ik14s.add(ik)
        query_pfks[mid] = (v_list, m_list)

    _log(f"Loading ISDB spectra for {len(needed_ik14s)} referenced parent IK14s ({time.time() - t0:.1f}s)")
    isdb_specs = _load_isdb_spectra_for_ik14s(needed_ik14s, ik_idx_df)
    _log(f"Loaded {len(isdb_specs)} ISDB (ik14, polarity) entries ({time.time() - t0:.1f}s)")

    # 5. For each dataset, score parents -> pick top-2 vnp1 + top-1 mmp_edit (modcos>=0.30, mp>=4) -> generate children
    all_rows: list[dict[str, Any]] = []
    stats_by_ds: dict[str, Any] = {}

    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_mids = sorted(m for m, v in eligible_meta.items() if v["dataset"] == ds)
        if not ds_mids:
            continue
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = er / "spectra/spectra.parquet"
        sdf = pq.read_table(spec_path, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
        sdf = sdf[sdf["molecule_id"].astype(str).isin(set(ds_mids))]
        qspec_by_mid: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = defaultdict(list)
        for r in sdf.itertuples(index=False):
            pol = "neg" if str(r.adduct).endswith("-") else "pos"
            mz_a = np.asarray(r.ms2_mzs, dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if len(mz_a) > 1 and np.any(mz_a[1:] < mz_a[:-1]):
                ord_i = np.argsort(mz_a, kind="mergesort")
                mz_a, it_a = mz_a[ord_i], it_a[ord_i]
            qspec_by_mid[str(r.molecule_id)].append((pol, float(r.precursor_mz), mz_a, it_a))

        ds_raw_cands: list[dict[str, Any]] = []
        n_with_parent = 0
        known_fk_cache: dict[int, set[str]] = {}

        def _known_keys_for_fk(fk: int) -> set[str]:
            if fk not in known_fk_cache:
                lo, hi = idx.span(fk)
                known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
            return known_fk_cache[fk]

        for mid in ds_mids:
            qspecs = qspec_by_mid.get(mid)
            if not qspecs:
                continue
            tkeys = truth.get(mid, set())
            t_ik14s = {k[:14] for k in tkeys}
            v_list, m_list = query_pfks[mid]

            def _rank_parents(plist: list[tuple[int, tuple[int, ...], int]], top_k: int) -> list[tuple[float, int, str, str, int, tuple[int, ...]]]:
                best_by_p: dict[tuple[str, int, tuple[int, ...]], tuple[float, int, str]] = {}
                for tfk, d, pfk in plist:
                    dmz = delta_mass_map[d]
                    for pik, psmi in parents_by_fk[pfk]:
                        if pik in t_ik14s:
                            continue  # strict self-deletion
                        b_mc, b_mp = 0.0, 0
                        for pol, qpr, qmz, qit in qspecs:
                            plist_s = isdb_specs.get((pik, pol))
                            if not plist_s:
                                continue
                            for pmz, pit, ppr in plist_s:
                                mc, mp = VNG._modified_cosine_one(qmz, qit, qpr, pmz, pit, ppr, dmz, TOL_DA, BELOW_PRECURSOR)
                                if mc > b_mc or (mc == b_mc and mp > b_mp):
                                    b_mc, b_mp = float(mc), int(mp)
                        if b_mc >= 0.30 and b_mp >= 4:
                            key_p = (pik, tfk, d)
                            prev = best_by_p.get(key_p)
                            if prev is None or b_mc > prev[0]:
                                best_by_p[key_p] = (b_mc, b_mp, psmi)
                ranked = sorted(
                    ((mc, mp, pik, psmi, tfk, d) for (pik, tfk, d), (mc, mp, psmi) in best_by_p.items()),
                    key=lambda x: (-x[0], -x[1], x[2]),
                )
                # Deduplicate by parent ik14
                chosen = []
                seen_p: set[str] = set()
                for item in ranked:
                    if item[2] in seen_p:
                        continue
                    seen_p.add(item[2])
                    chosen.append(item)
                    if len(chosen) >= top_k:
                        break
                return chosen

            top_vnp1 = _rank_parents(v_list, top_k=2)
            top_mmp = _rank_parents(m_list, top_k=1)
            if not top_vnp1 and not top_mmp:
                continue
            n_with_parent += 1

            # Generate 1-step children from top-2 vnp1 + top-1 mmp_edit
            gen_by_key: dict[str, dict[str, Any]] = {}
            for mc, mp, pik, psmi, tfk, d in top_vnp1:
                tc = rules.unpack_keys([tfk])[0]
                pmol = VNG._prepare_parent_mol(psmi)
                if pmol is None:
                    continue
                for rxn in VNG.REACTIONS_BY_DELTA.get(d, ()):
                    for prod_smi in VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=12):
                        try:
                            ck = structures.competition_key(prod_smi)
                        except Exception:
                            continue
                        if not ck:
                            continue
                        prev = gen_by_key.get(ck)
                        if prev is None or mc > prev["parent_modcos"]:
                            gen_by_key[ck] = {
                                "molecule_id": mid,
                                "dataset": ds,
                                "key": ck,
                                "smiles": prod_smi,
                                "formula_key": tfk,
                                "source": "isdb_vnp1",
                                "parent_ik14": pik,
                                "parent_modcos": round(mc, 4),
                                "parent_n_matched": mp,
                                "reaction": rxn.name,
                            }
            for mc, mp, pik, psmi, tfk, d in top_mmp:
                for p in MEG.apply_mmp_transforms_to_mol(psmi, tfk, d, mmp_lib, max_products=12, max_cut_bonds=18, max_h_add_sites=6):
                    try:
                        ck = structures.competition_key(p["smiles"])
                    except Exception:
                        continue
                    if not ck:
                        continue
                    prev = gen_by_key.get(ck)
                    if prev is None or mc > prev["parent_modcos"]:
                        gen_by_key[ck] = {
                            "molecule_id": mid,
                            "dataset": ds,
                            "key": ck,
                            "smiles": p["smiles"],
                            "formula_key": tfk,
                            "source": "isdb_mmp",
                            "parent_ik14": pik,
                            "parent_modcos": round(mc, 4),
                            "parent_n_matched": mp,
                            "reaction": p["mmp_tx"],
                        }

            # Deduplicate against index.arrow and existing live pools (separately tagging Cond A vs Cond B eligibility!)
            lvA = live_keys_A.get(mid, set())
            lvB = live_keys_B.get(mid, set())
            meta = eligible_meta[mid]
            for ck, rec in gen_by_key.items():
                kset_fk = _known_keys_for_fk(rec["formula_key"])
                in_idx_A = ck in kset_fk
                in_idx_B = ck in (kset_fk - tkeys)
                keep_A = meta["elig_A"] and (not in_idx_A) and (ck not in lvA)
                keep_B = meta["elig_B"] and (not in_idx_B) and (ck not in lvB)
                if keep_A or keep_B:
                    rec["keep_A"] = keep_A
                    rec["keep_B"] = keep_B
                    rec["n_live_0_A"] = meta["n_live_0_A"]
                    rec["n_live_0_B"] = meta["n_live_0_B"]
                    rec["is_answer"] = ck in tkeys
                    ds_raw_cands.append(rec)

        # Score raw candidates for this dataset with FLARE v2 (`strip_stereo=False`)
        if ds_raw_cands:
            u_mids = sorted({r["molecule_id"] for r in ds_raw_cands})
            mid_to_i = {m: i for i, m in enumerate(u_mids)}
            vmol = np.array([mid_to_i[r["molecule_id"]] for r in ds_raw_cands], dtype=np.int64)
            vsmis = [r["smiles"] for r in ds_raw_cands]
            short_all = np.ones(len(vsmis), dtype=bool)
            spec_rk = read_spectra(resolve(er / "spectra"), u_mids, ranker_columns=True)
            fl_out = flare_scorer.score_shortlist(
                FLARE_V2_CKPT, vmol, short_all, vsmis, spec_rk, len(u_mids),
                adduct_weights_table="formate_equal", pooling="weighted-mean",
                flare_mode="combined", strip_stereo=False, processes=N_PROC, cache_dir=False,
                log=lambda *_: None,
            )
            fl_sc = np.asarray(fl_out["flare_score"], dtype=np.float64)
            for rec, sc in zip(ds_raw_cands, fl_sc.tolist()):
                rec["flare_v2"] = float(sc) if np.isfinite(sc) else -1e9

        all_rows.extend(ds_raw_cands)
        _log(
            f"  [{ds}] eligible={len(ds_mids)}, with_parent={n_with_parent}, raw_disjoint_cands={len(ds_raw_cands)}, "
            f"raw_disjoint_hits_B={len({r['molecule_id'] for r in ds_raw_cands if r['keep_B'] and r['is_answer']})} ({time.time() - t0:.1f}s)"
        )

    # Save full Stage-1 table to worktree build/
    df_all = pd.DataFrame(all_rows)
    out_pq = WORK_OUT / "stage1_isdb_rank_topk.parquet"
    if not df_all.empty:
        pq.write_table(pa.Table.from_pandas(df_all, preserve_index=False), out_pq)

    # Summarize Stage-1 disjoint hits & net-new Stage-2 pair counts across caps
    def _eval_cap(df: pd.DataFrame, *, vnp1_only: bool, n_live_0_only: bool, k_child: int) -> dict[str, Any]:
        if df.empty:
            return {"total_pairs_union_AB": 0}
        sub = df.copy()
        if vnp1_only:
            sub = sub[sub["source"] == "isdb_vnp1"]
        if n_live_0_only:
            sub = sub[(sub["keep_A"] & sub["n_live_0_A"]) | (sub["keep_B"] & sub["n_live_0_B"])]
        sub = sub.sort_values(["molecule_id", "flare_v2", "parent_modcos", "key"], ascending=[True, False, False, True])
        capped = sub.groupby("molecule_id", sort=False).head(k_child)

        out: dict[str, Any] = {
            "total_pairs_union_AB": int(len(capped)),
            "pairs_A": int(capped["keep_A"].sum()),
            "pairs_B": int(capped["keep_B"].sum()),
            "by_slice": {},
        }
        for sname, dset in (
            ("enveda_0_4", {"enveda_natural_products"}),
            ("timsbench", {"timsbench_plant_standards"}),
            ("public_natural_products", {"public_natural_products"}),
            ("np_0_4", set(NP_DATASETS)),
            ("gnps_timstof_stress", {"gnps_timstof_stress"}),
            ("dev_0_4", set(ALL_DEV_DATASETS)),
        ):
            s = capped[capped["dataset"].isin(dset)]
            sB = s[s["keep_B"]]
            hits_B = int(sB.loc[sB["is_answer"], "molecule_id"].nunique())
            out["by_slice"][sname] = {
                "pairs_AB": int(len(s)),
                "pairs_B": int(len(sB)),
                "mols_with_cand_B": int(sB["molecule_id"].nunique()),
                "disjoint_hits_B": hits_B,
                "decoy_to_hit_B": round((len(sB) - hits_B) / max(1, hits_B), 1) if hits_B > 0 else None,
            }
        return out

    configs = {
        "vnp1_plus_mmp_nlive_lt2_k3": _eval_cap(df_all, vnp1_only=False, n_live_0_only=False, k_child=3),
        "vnp1_plus_mmp_nlive_lt2_k2": _eval_cap(df_all, vnp1_only=False, n_live_0_only=False, k_child=2),
        "vnp1_only_nlive_lt2_k3": _eval_cap(df_all, vnp1_only=True, n_live_0_only=False, k_child=3),
        "vnp1_only_nlive_lt2_k2": _eval_cap(df_all, vnp1_only=True, n_live_0_only=False, k_child=2),
        "vnp1_only_nlive_0_k2": _eval_cap(df_all, vnp1_only=True, n_live_0_only=True, k_child=2),
        "raw_uncapped_all": _eval_cap(df_all, vnp1_only=False, n_live_0_only=False, k_child=9999),
    }

    report = {
        "title": "Idea #59 Phase-2 Stage-1 Rank-TopK ISDB-COCONUT Disjoint Recall & Pair Counts (dev04)",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "stage1_parquet": str(out_pq),
        "configs": configs,
    }
    out_json = OUT_DIR / "phase2_stage1_rank_topk.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for cname, cfg in configs.items():
        np_s = cfg["by_slice"]["np_0_4"]
        ev_s = cfg["by_slice"]["enveda_0_4"]
        dev_s = cfg["by_slice"]["dev_0_4"]
        print(
            f"{cname:28s} | dev_pairs={dev_s['pairs_AB']:5d} | np04_hits={np_s['disjoint_hits_B']:2d} (pairs_B={np_s['pairs_B']:4d}, d:h={np_s['decoy_to_hit_B']}) | "
            f"enveda_hits={ev_s['disjoint_hits_B']:2d} (pairs_B={ev_s['pairs_B']:3d})",
            flush=True,
        )


if __name__ == "__main__":
    main()
