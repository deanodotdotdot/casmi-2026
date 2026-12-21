"""Step 1 (0-CU): Upgrade #59 1-Hop COCONUT Parent Retrieval & Stage-1 FLARE v2 Recall Sweep.

Evaluates PG-06 #2 ROI on `dev04` (folds 0..4, 0 CASMI reads, strict Condition-B self-IK14
exclusion) stacked on `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json`:
  - Axis A: Lower parent similarity floor `{0.60 (shipped), 0.55, 0.50, 0.45, 0.40}`
  - Axis B: Parent similarity metrics directly on existing `839k` `coconut_glacier_parents.parquet`
            (`modcos`, `modcos_mp3`, `hybrid_50` = 0.5*modcos + 0.5*mod_entropy,
             `hybrid_60`, `modcos_mp_bonus`, `modcos_nl_bonus`, `hybrid_50_nl`)
  - Axis C: Trigger broadening (`fb_lt2` shipped, `fb_lt2_or_p30`, `fb_lt2_or_p50`, `unprom_all`),
            `max_parents_per_mol in {12, 20}`, `top_k_per_mol in {20, 40}`

Zero GPU allocations, zero CASMI reads, zero writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gc
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

from numba import njit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.flare import scorer as flare_scorer
from pipeline.formula import rules
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w13_p59_parent_retrieval"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
COCONUT_STORE = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"

ALL_DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
N_PROC = 5
LN4 = math.log(4.0)
SLACK = 1e-9

TIER_CAL_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.82,
    tier1_margin=1.5,
    tier2_prob=0.70,
    tier2_margin=1.0,
    tier3_prob=0.60,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast single-pass Numba Modified Cosine + Modified Spectral Entropy
# ---------------------------------------------------------------------------

@njit(cache=True)
def _prefix_below_prec(mz: np.ndarray, prec: float, below_precursor: float) -> int:
    limit = prec - below_precursor
    n = mz.shape[0]
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz[mid] < limit:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _entropy_weights_fast(it: np.ndarray):
    n = it.shape[0]
    p = np.empty(n, np.float64)
    total = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            total += v
    if not np.isfinite(total) or total <= 0.0:
        for i in range(n):
            p[i] = 0.0
        return p, False
    s = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            pi = v / total
            p[i] = pi
            if pi > 0.0:
                s -= pi * np.log(pi)
        else:
            p[i] = 0.0
    if not np.isfinite(s):
        return p, False
    if s < 3.0:
        w = 0.25 + 0.25 * s
        wtot = 0.0
        for i in range(n):
            if p[i] > 0.0:
                pw = p[i] ** w
                p[i] = pw
                wtot += pw
        if not np.isfinite(wtot) or wtot <= 0.0:
            return p, False
        for i in range(n):
            p[i] /= wtot
    return p, True


@njit(cache=True)
def _modified_cosine_and_entropy_one(
    am: np.ndarray,
    ai: np.ndarray,
    ap: float,
    bm: np.ndarray,
    bi: np.ndarray,
    bp: float,
    delta_mz: float,
    tol: float,
    below_precursor: float,
) -> tuple[float, float, int, int]:
    """Single-pass greedy 1-to-1 modified cosine AND Li et al. (2021) modified spectral entropy.

    Returns `(modcos, mod_entropy, n_matched, n_shifted_matched)`.
    `modcos` and `n_matched` match `VNG._modified_cosine_one` bit-for-bit.
    """
    na = _prefix_below_prec(am, ap, below_precursor)
    nb = _prefix_below_prec(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0, 0
    am = am[:na]
    ai = ai[:na]
    bm = bm[:nb]
    bi = bi[:nb]
    use_shift = abs(delta_mz) > 1e-6

    # Pass 1: count candidate edges (direct + shifted)
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n == 0:
        return 0.0, 0.0, 0, 0

    sa = np.empty(na, np.float64)
    norm_a = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            sa[i] = np.sqrt(v)
            norm_a += v
        else:
            sa[i] = 0.0
    sb = np.empty(nb, np.float64)
    norm_b = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            sb[j] = np.sqrt(v)
            norm_b += v
        else:
            sb[j] = 0.0
    denom = np.sqrt(norm_a) * np.sqrt(norm_b)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0.0, 0, 0

    pa, ok_a = _entropy_weights_fast(ai)
    pb, ok_b = _entropy_weights_fast(bi)
    do_ent = ok_a and ok_b

    # Pass 2: collect edges
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w_cos = np.empty(n, np.float64)
    w_ent = np.empty(n, np.float64)
    is_sh = np.zeros(n, np.int8)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w_cos[k] = sa[i] * sb[j]
                if do_ent:
                    av = pa[i]
                    bv = pb[j]
                    if av > 0.0 and bv > 0.0:
                        ab = av + bv
                        w_ent[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                    else:
                        w_ent[k] = 0.0
                else:
                    w_ent[k] = 0.0
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w_cos[k] = sa[i] * sb[j]
                    is_sh[k] = 1
                    if do_ent:
                        av = pa[i]
                        bv = pb[j]
                        if av > 0.0 and bv > 0.0:
                            ab = av + bv
                            w_ent[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                        else:
                            w_ent[k] = 0.0
                    else:
                        w_ent[k] = 0.0
                    k += 1
                j += 1

    # Greedy 1-to-1 for modified cosine
    order = np.argsort(-w_cos, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s_cos = 0.0
    matched = 0
    matched_sh = 0
    for t in range(k):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        if w_cos[p] <= 0.0:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s_cos += w_cos[p]
        matched += 1
        if is_sh[p] != 0:
            matched_sh += 1
    mc = s_cos / denom
    if mc > 1.0:
        mc = 1.0

    # Greedy 1-to-1 for modified spectral entropy
    me = 0.0
    if do_ent:
        order_e = np.argsort(-w_ent, kind="mergesort")
        used_ae = np.zeros(na, np.bool_)
        used_be = np.zeros(nb, np.bool_)
        s_ent = 0.0
        for t in range(k):
            p = order_e[t]
            if used_ae[pi[p]] or used_be[pj[p]]:
                continue
            if w_ent[p] <= 0.0:
                continue
            used_ae[pi[p]] = True
            used_be[pj[p]] = True
            s_ent += w_ent[p]
        me = s_ent / LN4
        if me < 0.0:
            me = 0.0
        elif me > 1.0:
            me = 1.0

    return mc, me, matched, matched_sh


def compute_metric_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute all candidate parent similarity metrics in [0, 1] directly on parent table."""
    mc = df["modcos"].to_numpy(np.float64)
    me = df["mod_entropy"].to_numpy(np.float64)
    mp = df["n_matched"].to_numpy(np.float64)
    ms = df["n_shifted_matched"].to_numpy(np.float64)
    mp_frac = np.minimum(mp, 12.0) / 12.0
    sh_frac = np.minimum(ms, 6.0) / 6.0
    return {
        "modcos": mc,
        "modcos_mp3": mc,
        "hybrid_50": 0.50 * mc + 0.50 * me,
        "hybrid_60": 0.60 * mc + 0.40 * me,
        "modcos_mp_bonus": 0.85 * mc + 0.15 * mp_frac,
        "modcos_nl_bonus": 0.85 * mc + 0.15 * sh_frac,
        "hybrid_50_nl": 0.45 * mc + 0.45 * me + 0.10 * sh_frac,
        "hybrid_60_mp": 0.50 * mc + 0.35 * me + 0.15 * mp_frac,
    }


# ---------------------------------------------------------------------------
# Step 1A: Exact `tier_cal` Baseline Trigger & Live-Pool Context on dev04
# ---------------------------------------------------------------------------

def build_tier_cal_mol_meta() -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], dict[str, set[str]], dict[str, list[int]], dict[str, set[str]]]:
    """Compute exact `tier_cal` (`0.50*p_v1 + 0.50*p_v1_shift`, `#51a` e180-filtered) state per dev04 mol."""
    _log("=== Phase 1: Rebuilding exact `tier_cal` OOF state on dev04 (noref) ===")
    e180 = R51A._load_e180()
    st = P2.load_static(SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)

    # Also collect plain_ik14 from answers.parquet for strict self-IK14 exclusion
    excl_ik14_by_mol: dict[str, set[str]] = {str(m): {str(k)[:14] for k in tks} for m, tks in truth.items()}
    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ap = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))[0]
        adf = pq.read_table(ap, columns=["case_id", "metric_key", "plain_ik14"]).to_pandas()
        for r in adf.itertuples(index=False):
            m = str(r.case_id)
            s = excl_ik14_by_mol.setdefault(m, set())
            if r.plain_ik14 and str(r.plain_ik14).strip():
                s.add(str(r.plain_ik14).strip()[:14])
            if r.metric_key and str(r.metric_key).strip():
                s.add(str(r.metric_key).strip()[:14])

    # Load or fit OOF 50/50 specialist predictions for `noref`
    oof_cache = WORK_DIR / "tier_cal_oof_noref.parquet"
    items_nr = R51A._filter_items_e180(P2.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    if oof_cache.is_file():
        _log(f"  Loading cached OOF specialist probs from {oof_cache.name}")
        odf = pq.read_table(oof_cache).to_pandas()
        pA_map = {str(r.molecule_id): np.asarray(r.pA, dtype=np.float64) for r in odf.itertuples(index=False)}
        pB_map = {str(r.molecule_id): np.asarray(r.pB, dtype=np.float64) for r in odf.itertuples(index=False)}
        pA_ens = [pA_map[str(it["molecule_id"])] for it in items_nr]
        pB_ens = [pB_map[str(it["molecule_id"])] for it in items_nr]
    else:
        _log("  Fitting strict 5-fold OOF v1 specialist (`noref`, e180-filtered)...")
        _, pA_ens, pB_ens = P4B.fit_oof_models(items_nr, LIR.FEATURE_SCHEMA_V1)
        odf = pd.DataFrame({
            "molecule_id": [str(it["molecule_id"]) for it in items_nr],
            "pA": [a.tolist() for a in pA_ens],
            "pB": [b.tolist() for b in pB_ens],
        })
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(odf, preserve_index=False), oof_cache, compression="zstd")
        gc.collect()

    mol_meta: dict[str, dict[str, Any]] = {}
    live_keys_A: dict[str, set[str]] = {}
    live_keys_B: dict[str, set[str]] = {}
    for it, a, b in zip(items_nr, pA_ens, pB_ens):
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, TIER_CAL_POLICY, top_k=25)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, TIER_CAL_POLICY, top_k=25)
        prom_A = any(bool(r.get("promoted", False)) for r in mA)
        prom_B = any(bool(r.get("promoted", False)) for r in mB)
        n_adm_A = sum(1 for r in mA if bool(r.get("is_generated", False)))
        n_adm_B = sum(1 for r in mB if bool(r.get("is_generated", False)))
        max_p_A = float(np.max(a)) if len(a) else 0.0
        max_p_B = float(np.max(b)) if len(b) else 0.0
        lkA = {str(g["key"]) for g in it["novA"]}
        lkB = {str(g["key"]) for g in it["novB"]}
        live_keys_A[mid] = lkA
        live_keys_B[mid] = lkB
        tkeys = truth.get(mid, set())
        mol_meta[mid] = {
            "dataset": str(it["dataset"]),
            "unprom_A": not prom_A,
            "unprom_B": not prom_B,
            "n_live_A": n_adm_A,
            "n_live_B": n_adm_B,
            "max_p_A": max_p_A,
            "max_p_B": max_p_B,
            "live_B_hit": bool(tkeys and (lkB & tkeys)),
        }

    # Top-2 formula keys (union of Cond A and Cond B)
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    cand_df = cand_df[cand_df["molecule_id"].isin(set(mol_meta.keys()))]
    top2_fks_union: dict[str, list[int]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        sA = g.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
        tA = [int(x) for x in sA.index[:2]]
        gb = g[~g["is_answer"].astype(bool)]
        tB = (
            [int(x) for x in gb.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False).index[:2]]
            if not gb.empty
            else tA
        )
        top2_fks_union[mid_s] = list(dict.fromkeys(tA + tB))

    n_unprom = sum(1 for v in mol_meta.values() if v["unprom_A"] or v["unprom_B"])
    n_fb = sum(1 for v in mol_meta.values() if (v["unprom_A"] and v["n_live_A"] < 2) or (v["unprom_B"] and v["n_live_B"] < 2))
    n_ev_miss = sum(1 for v in mol_meta.values() if v["dataset"] == "enveda_natural_products" and not v["live_B_hit"])
    n_np_miss = sum(1 for v in mol_meta.values() if v["dataset"] in NP_DATASETS and not v["live_B_hit"])
    _log(f"  dev04 mols={len(mol_meta):,}, unprom={n_unprom:,}, fb_lt2={n_fb:,}, live_B_misses: enveda={n_ev_miss}, np={n_np_miss}")
    return mol_meta, live_keys_A, live_keys_B, top2_fks_union, excl_ik14_by_mol, truth


# ---------------------------------------------------------------------------
# Step 1B: Single-Pass Loose Parent Scan on 839k `coconut_glacier_parents.parquet`
# ---------------------------------------------------------------------------

def scan_loose_parents(
    mol_meta: Mapping[str, Mapping[str, Any]],
    top2_fks_union: Mapping[str, list[int]],
    excl_ik14_by_mol: Mapping[str, set[str]],
) -> pd.DataFrame:
    out_pq = WORK_DIR / "dev04_loose_parents.parquet"
    if out_pq.is_file():
        _log(f"=== Phase 2: Loading cached loose parent scan from {out_pq.name} ===")
        return pq.read_table(out_pq).to_pandas()

    _log("=== Phase 2: Single-pass loose parent scan on 839k `coconut_glacier_parents.parquet` ===")
    t0 = time.time()
    pidx = PPI.PredictedParentIndex(COCONUT_STORE, polarities=("pos", "neg"))
    _log(f"  Loaded PredictedParentIndex: {pidx.n_entries:,} entries, {len(pidx.unique_fkeys):,} formulas ({pidx.seconds_to_build}s)")

    delta_list = list(VNG.UNIQUE_DELTAS)
    delta_masses = [float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in delta_list]
    delta_strs = [",".join(str(x) for x in d) for d in delta_list]

    rows: list[dict[str, Any]] = []
    n_pairs_scored = 0
    n_excluded = 0

    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        t_ds = time.time()
        ds_mids = sorted(m for m, v in mol_meta.items() if v["dataset"] == ds and (v["unprom_A"] or v["unprom_B"]))
        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spectra = VNS.load_flat_spectra(spec_path, ds_mids)

        smol = np.asarray(spectra["mol"], np.int64)
        qprec = np.asarray(spectra["precursor_mz"], np.float64)
        qoff = np.asarray(spectra["off"], np.int64)
        qmz_all = np.asarray(spectra["mz"], np.float64)
        qit_all = np.asarray(spectra["it"], np.float64)
        qpol = np.array([PPI.POL_NEG if str(a or "").strip().endswith("-") else PPI.POL_POS for a in spectra["adduct"]], dtype=np.int8)

        spec_by_mol: list[list[int]] = [[] for _ in range(len(ds_mids))]
        for si, mi in enumerate(smol.tolist()):
            if 0 <= mi < len(ds_mids):
                spec_by_mol[mi].append(si)

        ds_kept = 0
        for mi, mid in enumerate(ds_mids):
            q_sis = spec_by_mol[mi]
            fkeys = top2_fks_union.get(mid, ())
            if not q_sis or not fkeys:
                continue
            excl_ik = excl_ik14_by_mol.get(mid, set())
            q_slices = []
            for si in q_sis:
                lo, hi = int(qoff[si]), int(qoff[si + 1])
                if hi > lo:
                    q_slices.append((int(qpol[si]), float(qprec[si]), qmz_all[lo:hi], qit_all[lo:hi]))
            if not q_slices:
                continue
            q_pols_present = {x[0] for x in q_slices}

            best_by_parent: dict[tuple[str, int, int], dict[str, Any]] = {}
            for tfk in fkeys:
                tfk_i = int(tfk)
                tc = rules.unpack_keys([tfk_i])[0]
                for di, d in enumerate(delta_list):
                    pfk = VNG.parent_formula_key(tc, d)
                    if pfk is None:
                        continue
                    a, b = pidx.span(pfk)
                    if b <= a:
                        continue
                    dmz = delta_masses[di]
                    for prow in range(a, b):
                        ppol = int(pidx.polarity[prow])
                        if ppol not in q_pols_present:
                            continue
                        pik = pidx.ik14s[prow]
                        if excl_ik and pik in excl_ik:
                            n_excluded += 1
                            continue
                        s0, s1 = int(pidx.spec_starts[prow]), int(pidx.spec_ends[prow])
                        pmz = np.asarray(pidx.mz_flat[s0:s1], dtype=np.float64)
                        pit = np.asarray(pidx.it_flat[s0:s1], dtype=np.float64)
                        ppr = float(pidx.precursor_mz[prow])

                        b_mc, b_me, b_mp, b_ms = 0.0, 0.0, 0, 0
                        b_key_score = -1.0
                        for qp, qpr, qmz, qit in q_slices:
                            if qp != ppol:
                                continue
                            n_pairs_scored += 1
                            mc, me, mp, ms = _modified_cosine_and_entropy_one(
                                qmz, qit, qpr, pmz, pit, ppr, dmz, TOL_DA, BELOW_PRECURSOR
                            )
                            hyb = 0.5 * mc + 0.5 * me
                            ks = mc if mc >= hyb else hyb
                            if ks > b_key_score or (ks == b_key_score and mp > b_mp):
                                b_key_score = ks
                                b_mc, b_me, b_mp, b_ms = float(mc), float(me), int(mp), int(ms)

                        if b_mp >= 3 and (b_mc >= 0.35 or 0.5 * (b_mc + b_me) >= 0.35):
                            pk = (pik, tfk_i, di)
                            prev = best_by_parent.get(pk)
                            if prev is None or b_key_score > prev["_ks"]:
                                best_by_parent[pk] = {
                                    "molecule_id": mid,
                                    "dataset": ds,
                                    "target_fkey": tfk_i,
                                    "delta_idx": di,
                                    "delta_str": delta_strs[di],
                                    "parent_ik14": pik,
                                    "parent_smiles": pidx.smiles[prow],
                                    "parent_polarity": "pos" if ppol == PPI.POL_POS else "neg",
                                    "modcos": b_mc,
                                    "mod_entropy": b_me,
                                    "n_matched": b_mp,
                                    "n_shifted_matched": b_ms,
                                    "_ks": b_key_score,
                                }

            if not best_by_parent:
                continue
            vals = list(best_by_parent.values())
            # Keep union of top-25 unique parent_ik14s across each ranking metric
            keep_ids: set[tuple[str, int, int]] = set()
            rank_fns = (
                lambda r: (-r["modcos"], -r["n_matched"], r["parent_ik14"]),
                lambda r: (-(0.5 * r["modcos"] + 0.5 * r["mod_entropy"]), -r["n_matched"], r["parent_ik14"]),
                lambda r: (-(0.85 * r["modcos"] + 0.15 * min(r["n_matched"], 12) / 12.0), -r["modcos"], r["parent_ik14"]),
                lambda r: (-(0.85 * r["modcos"] + 0.15 * min(r["n_shifted_matched"], 6) / 6.0), -r["modcos"], r["parent_ik14"]),
            )
            for rfn in rank_fns:
                seen_ik: set[str] = set()
                for rec in sorted(vals, key=rfn):
                    ik = rec["parent_ik14"]
                    if ik in seen_ik:
                        continue
                    seen_ik.add(ik)
                    keep_ids.add((ik, rec["target_fkey"], rec["delta_idx"]))
                    if len(seen_ik) >= 25:
                        break
            for pk in keep_ids:
                rec = best_by_parent[pk]
                rec.pop("_ks", None)
                rows.append(rec)
                ds_kept += 1

        _log(f"  [{ds}] scanned {len(ds_mids):,} unprom mols -> {ds_kept:,} loose parent rows ({time.time() - t_ds:.1f}s)")

    del pidx
    pa.default_memory_pool().release_unused()
    gc.collect()

    df = pd.DataFrame(rows)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_pq, compression="zstd")
    _log(f"  Saved {len(df):,} loose parent rows (scored={n_pairs_scored:,}, excluded={n_excluded:,}) in {time.time() - t0:.1f}s")
    return df


# ---------------------------------------------------------------------------
# Step 1C: 1-Hop Candidate Generation + FLARE v2 Scoring (0 CU)
# ---------------------------------------------------------------------------

def _expand_parent_batch(
    batch: list[tuple[str, int, int]],
) -> list[tuple[str, int, int, list[tuple[str, str, str]]]]:
    """Expand a batch of unique `(parent_smiles, target_fkey, delta_idx)` triples into `(key, prod_smi, rxn_name)`."""
    delta_list = list(VNG.UNIQUE_DELTAS)
    out: list[tuple[str, int, int, list[tuple[str, str, str]]]] = []
    pmol_cache: dict[str, Any] = {}
    for psmi, tfk, di in batch:
        delta = delta_list[di]
        rxns = VNG.REACTIONS_BY_DELTA.get(delta, ())
        if not rxns:
            continue
        if psmi not in pmol_cache:
            if len(pmol_cache) > 10_000:
                pmol_cache.clear()
            pmol_cache[psmi] = VNG._prepare_parent_mol(psmi)
        pmol = pmol_cache[psmi]
        if pmol is None:
            continue
        tc = rules.unpack_keys([tfk])[0]
        seen_ck: set[str] = set()
        prods: list[tuple[str, str, str]] = []
        for rxn in rxns:
            for prod_smi in VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=12):
                if not prod_smi:
                    continue
                try:
                    ck = structures.competition_key(prod_smi)
                except Exception:
                    continue
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                prods.append((ck, prod_smi, rxn.name))
        if prods:
            out.append((psmi, tfk, di, prods))
    return out


def generate_and_score_candidates(
    parent_df: pd.DataFrame,
    mol_meta: Mapping[str, Mapping[str, Any]],
    live_keys_A: Mapping[str, set[str]],
    live_keys_B: Mapping[str, set[str]],
    truth: Mapping[str, set[str]],
) -> pd.DataFrame:
    out_pq = WORK_DIR / "dev04_loose_candidates_flare.parquet"
    if out_pq.is_file():
        _log(f"=== Phase 3: Loading cached FLARE-scored candidates from {out_pq.name} ===")
        return pq.read_table(out_pq).to_pandas()

    _log(f"=== Phase 3: Parallel 1-hop CURATED_REACTIONS expansion (procs={N_PROC}) & FLARE v2 scoring ===")
    t0 = time.time()
    idx = Index(INPUTS / "formula_to_isomer/index")

    known_fk_cache: dict[int, set[str]] = {}
    def _kkeys(fk: int) -> set[str]:
        if fk not in known_fk_cache:
            lo, hi = idx.span(fk)
            known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
        return known_fk_cache[fk]

    # Already-scored pairs in SCORE_CACHE
    already_scored: dict[str, set[tuple[str, str]]] = {}
    for ds in ALL_DEV_DATASETS:
        s_set: set[tuple[str, str]] = set()
        p = SCORE_CACHE / f"{ds}_stage2_scores.parquet"
        if p.is_file():
            sdf = pq.read_table(p, columns=["molecule_id", "key"]).to_pandas()
            s_set.update(zip(sdf["molecule_id"].astype(str), sdf["key"].astype(str)))
        already_scored[ds] = s_set

    # Deduplicate unique (parent_smiles, target_fkey, delta_idx) tasks and expand in parallel
    uniq_tasks = sorted({
        (str(r.parent_smiles), int(r.target_fkey), int(r.delta_idx))
        for r in parent_df.itertuples(index=False)
    })
    _log(f"  Expanding {len(uniq_tasks):,} unique (parent_smiles, target_fkey, delta_idx) tasks across {N_PROC} workers...")
    chunk_size = max(1, (len(uniq_tasks) + N_PROC * 8 - 1) // (N_PROC * 8))
    chunks = [uniq_tasks[i : i + chunk_size] for i in range(0, len(uniq_tasks), chunk_size)]
    prod_map: dict[tuple[str, int, int], list[tuple[str, str, str]]] = {}
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_PROC, mp_context=ctx, initializer=mp_worker_initializer, initargs=(1,)) as ex:
        for res_batch in ex.map(_expand_parent_batch, chunks):
            for psmi, tfk, di, prods in res_batch:
                prod_map[(psmi, tfk, di)] = prods
    _log(f"  RDKit 1-hop expansion done: {len(prod_map):,} productive parent tasks in {time.time() - t0:.1f}s")

    edges_rows: list[dict[str, Any]] = []
    uniq_mol_key_smiles: dict[tuple[str, str], tuple[str, str, int, bool, bool, bool]] = {}
    for r in parent_df.itertuples(index=False):
        mid = str(r.molecule_id)
        ds = str(r.dataset)
        tfk = int(r.target_fkey)
        di = int(r.delta_idx)
        psmi = str(r.parent_smiles)
        pik = str(r.parent_ik14)
        prods = prod_map.get((psmi, tfk, di))
        if not prods:
            continue
        kset = _kkeys(tfk)
        tkeys = truth.get(mid, set())
        meta = mol_meta[mid]
        lvA = live_keys_A[mid]
        lvB = live_keys_B[mid]
        for ck, prod_smi, rname in prods:
            keep_A = meta["unprom_A"] and (ck not in kset) and (ck not in lvA)
            keep_B = meta["unprom_B"] and (ck not in (kset - tkeys)) and (ck not in lvB)
            if not (keep_A or keep_B):
                continue
            edges_rows.append({
                "molecule_id": mid,
                "dataset": ds,
                "parent_ik14": pik,
                "target_fkey": tfk,
                "delta_idx": di,
                "key": ck,
                "best_reaction": rname,
            })
            mk = (mid, ck)
            if mk not in uniq_mol_key_smiles:
                uniq_mol_key_smiles[mk] = (ds, prod_smi, tfk, keep_A, keep_B, ck in tkeys)
    _log(f"  Built {len(edges_rows):,} edges & {len(uniq_mol_key_smiles):,} unique (mol, key) candidates ({time.time() - t0:.1f}s)")

    # Score unique (molecule_id, key) with FLARE v2 per dataset
    _log(f"  Scoring {len(uniq_mol_key_smiles):,} unique (mol, key) pairs with FLARE v2 (strip_stereo=False, procs={N_PROC})...")
    flare_map: dict[tuple[str, str], float] = {}
    for ds in ALL_DEV_DATASETS:
        ds_items = [(mid, ck, v[1]) for (mid, ck), v in uniq_mol_key_smiles.items() if v[0] == ds]
        if not ds_items:
            continue
        t_fl = time.time()
        u_mids = sorted({x[0] for x in ds_items})
        m2i = {m: i for i, m in enumerate(u_mids)}
        vmol = np.array([m2i[x[0]] for x in ds_items], dtype=np.int64)
        vsmis = [x[2] for x in ds_items]
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_rk = read_spectra(resolve(er / "spectra"), u_mids, ranker_columns=True)
        fl_out = flare_scorer.score_shortlist(
            FLARE_V2_CKPT,
            vmol,
            np.arange(len(vsmis), dtype=np.int64),
            vsmis,
            spec_rk,
            len(u_mids),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            flare_mode="combined",
            strip_stereo=False,
            processes=N_PROC,
            cache_dir=False,
            log=lambda *_: None,
        )
        for (mid, ck, _), sc in zip(ds_items, np.asarray(fl_out["flare_score"], dtype=np.float64).tolist()):
            flare_map[(mid, ck)] = float(sc) if math.isfinite(sc) else -1e9
        _log(f"    [{ds}] FLARE v2 scored {len(ds_items):,} pairs in {time.time() - t_fl:.1f}s")

    # Build compact candidate metadata + edges parquet
    cand_meta_rows = []
    for (mid, ck), (ds, smi, tfk, kA, kB, is_ans) in uniq_mol_key_smiles.items():
        cand_meta_rows.append({
            "molecule_id": mid,
            "dataset": ds,
            "key": ck,
            "smiles": smi,
            "formula_key": tfk,
            "keep_A": kA,
            "keep_B": kB,
            "is_answer": is_ans,
            "flare_v2": flare_map.get((mid, ck), -1e9),
            "in_score_cache": (mid, ck) in already_scored[ds],
        })
    cand_df = pd.DataFrame(cand_meta_rows)
    edges_df = pd.DataFrame(edges_rows)
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), out_pq, compression="zstd")
    pq.write_table(
        pa.Table.from_pandas(edges_df, preserve_index=False),
        WORK_DIR / "dev04_loose_edges.parquet",
        compression="zstd",
    )
    _log(f"  Saved {len(cand_df):,} unique candidates & {len(edges_df):,} edges in {time.time() - t0:.1f}s")
    return cand_df


# ---------------------------------------------------------------------------
# Step 1D: Fast Grid Evaluation Across Axes A, B, C
# ---------------------------------------------------------------------------

def evaluate_grid(
    parent_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    mol_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    _log("=== Phase 4: Sweeping Axes A (floor) x B (metric) x C (trigger & width) ===")
    metric_arrays = compute_metric_scores(parent_df)
    p_base = parent_df[["molecule_id", "dataset", "parent_ik14", "target_fkey", "delta_idx", "modcos", "mod_entropy", "n_matched", "n_shifted_matched"]].copy()

    # Precompute molecule trigger masks
    trig_defs = {
        "fb_lt2": lambda v, cond: v[f"unprom_{cond}"] and v[f"n_live_{cond}"] < 2,
        "fb_lt2_or_p30": lambda v, cond: v[f"unprom_{cond}"] and (v[f"n_live_{cond}"] < 2 or v[f"max_p_{cond}"] < 0.30),
        "fb_lt2_or_p50": lambda v, cond: v[f"unprom_{cond}"] and (v[f"n_live_{cond}"] < 2 or v[f"max_p_{cond}"] < 0.50),
        "unprom_all": lambda v, cond: v[f"unprom_{cond}"],
    }
    trig_mols: dict[str, tuple[set[str], set[str]]] = {}
    trig_counts: dict[str, dict[str, int]] = {}
    for tname, fn in trig_defs.items():
        sA = {m for m, v in mol_meta.items() if fn(v, "A")}
        sB = {m for m, v in mol_meta.items() if fn(v, "B")}
        trig_mols[tname] = (sA, sB)
        trig_counts[tname] = {
            "n_mols_A": len(sA),
            "n_mols_B": len(sB),
            "n_mols_union": len(sA | sB),
            "enveda_B": sum(1 for m in sB if mol_meta[m]["dataset"] == "enveda_natural_products"),
            "np_B": sum(1 for m in sB if mol_meta[m]["dataset"] in NP_DATASETS),
        }

    # Build fast edge lookup: (molecule_id, parent_ik14, target_fkey, delta_idx) -> list of keys
    edge_lookup: dict[tuple[str, str, int, int], list[str]] = {}
    for r in edges_df.itertuples(index=False):
        pk = (str(r.molecule_id), str(r.parent_ik14), int(r.target_fkey), int(r.delta_idx))
        edge_lookup.setdefault(pk, []).append(str(r.key))

    # Candidate lookup: (molecule_id, key) -> (ds, flare_v2, keep_A, keep_B, is_answer, in_score_cache)
    cand_lookup: dict[tuple[str, str], tuple[str, float, bool, bool, bool, bool]] = {}
    for r in cand_df.itertuples(index=False):
        cand_lookup[(str(r.molecule_id), str(r.key))] = (
            str(r.dataset),
            float(r.flare_v2),
            bool(r.keep_A),
            bool(r.keep_B),
            bool(r.is_answer),
            bool(r.in_score_cache),
        )

    # Pre-group parent indices by molecule_id
    mol_to_pidxs: dict[str, np.ndarray] = {}
    for mid, idxs in p_base.groupby("molecule_id", sort=False).groups.items():
        mol_to_pidxs[str(mid)] = np.asarray(idxs, dtype=np.int64)

    p_ik14 = p_base["parent_ik14"].to_numpy()
    p_tfk = p_base["target_fkey"].to_numpy(np.int64)
    p_didx = p_base["delta_idx"].to_numpy(np.int64)
    p_mp = p_base["n_matched"].to_numpy(np.int64)

    # Calibration constant for projected Kaggle 2x T4 runtime:
    # Shipped #59 (fb_lt2, modcos>=0.60, k=20): 7,183 dev04 pairs -> ~4.0 min Kaggle overhead => 0.557 min / 1,000 pairs
    KAGGLE_MIN_PER_1K_PAIRS = 4.0 / 7.183
    N_DEV04_MOLS = len(mol_meta)

    def _eval_one(
        metric_name: str,
        min_score: float,
        min_mp: int,
        max_parents: int,
        trigger_name: str,
        top_k: int,
        rank_by: str = "flare_v2",
    ) -> dict[str, Any]:
        scores = metric_arrays[metric_name]
        sA, sB = trig_mols[trigger_name]
        s_union = sA | sB

        slices_hits_B: dict[str, set[str]] = {k: set() for k in ("enveda_0_4", "timsbench", "public_np", "np_0_4", "gnps_0_4", "dev_0_4")}
        slices_pairs_AB: dict[str, int] = {k: 0 for k in slices_hits_B}
        slices_uncached_AB: dict[str, int] = {k: 0 for k in slices_hits_B}
        slices_oracle_miss_hits: dict[str, set[str]] = {"enveda_0_4": set(), "np_0_4": set()}
        n_mols_with_cand = 0

        for mid in s_union:
            pidxs = mol_to_pidxs.get(mid)
            if pidxs is None or len(pidxs) == 0:
                continue
            sc_m = scores[pidxs]
            mp_m = p_mp[pidxs]
            ok = (sc_m >= min_score) & (mp_m >= min_mp)
            if not np.any(ok):
                continue
            ok_idxs = pidxs[ok]
            ok_sc = sc_m[ok]
            ok_mp = mp_m[ok]
            # Sort descending by (score, n_matched)
            ord_i = np.lexsort((-ok_mp, -ok_sc))

            # Select top `max_parents` unique parent_ik14s and expand their 1-hop keys
            seen_ik: set[str] = set()
            cand_best_pscore: dict[str, float] = {}
            for oi in ord_i:
                gidx = int(ok_idxs[oi])
                ik = str(p_ik14[gidx])
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                psc = float(scores[gidx])
                keys = edge_lookup.get((mid, ik, int(p_tfk[gidx]), int(p_didx[gidx])))
                if keys:
                    for ck in keys:
                        prev = cand_best_pscore.get(ck)
                        if prev is None or psc > prev:
                            cand_best_pscore[ck] = psc
                if len(seen_ik) >= max_parents:
                    break

            if not cand_best_pscore:
                continue

            # Keep top-64 by parent_score (matching production `max_virtual_per_mol=64`), then top_k by FLARE v2
            in_A = mid in sA
            in_B = mid in sB
            pre64 = sorted(cand_best_pscore.items(), key=lambda x: (-x[1], x[0]))[:64]
            c_rows = []
            for ck, psc in pre64:
                info = cand_lookup.get((mid, ck))
                if info is None:
                    continue
                ds, fl_sc, kA, kB, is_ans, in_sc = info
                use_A = in_A and kA
                use_B = in_B and kB
                if not (use_A or use_B):
                    continue
                c_rows.append((fl_sc if rank_by == "flare_v2" else psc, psc, ck, ds, use_A, use_B, is_ans, in_sc))

            if not c_rows:
                continue
            n_mols_with_cand += 1
            c_rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
            kept = c_rows[:top_k]

            ds = kept[0][3]
            ds_key = (
                "enveda_0_4" if ds == "enveda_natural_products"
                else "timsbench" if ds == "timsbench_plant_standards"
                else "public_np" if ds == "public_natural_products"
                else "gnps_0_4"
            )
            n_k = len(kept)
            n_unc = sum(1 for x in kept if not x[7])
            slices_pairs_AB[ds_key] += n_k
            slices_pairs_AB["dev_0_4"] += n_k
            slices_uncached_AB[ds_key] += n_unc
            slices_uncached_AB["dev_0_4"] += n_unc
            if ds in NP_DATASETS:
                slices_pairs_AB["np_0_4"] += n_k
                slices_uncached_AB["np_0_4"] += n_unc

            hit_B = any(x[5] and x[6] for x in kept)
            if hit_B:
                slices_hits_B[ds_key].add(mid)
                slices_hits_B["dev_0_4"].add(mid)
                if ds in NP_DATASETS:
                    slices_hits_B["np_0_4"].add(mid)
                if not mol_meta[mid]["live_B_hit"]:
                    if ds == "enveda_natural_products":
                        slices_oracle_miss_hits["enveda_0_4"].add(mid)
                    if ds in NP_DATASETS:
                        slices_oracle_miss_hits["np_0_4"].add(mid)

        tot_pairs = slices_pairs_AB["dev_0_4"]
        tot_unc = slices_uncached_AB["dev_0_4"]
        return {
            "metric": metric_name,
            "min_score": min_score,
            "min_mp": min_mp,
            "max_parents": max_parents,
            "trigger": trigger_name,
            "top_k": top_k,
            "rank_by": rank_by,
            "n_mols_with_cand": n_mols_with_cand,
            "pairs_AB": slices_pairs_AB,
            "uncached_AB": slices_uncached_AB,
            "mean_cands_per_dev04_mol": round(tot_pairs / max(1, N_DEV04_MOLS), 3),
            "proj_kaggle_min": round((tot_pairs / 1000.0) * KAGGLE_MIN_PER_1K_PAIRS, 2),
            "est_colab_cu": round((tot_unc / 10000.0) * 0.12, 3),
            "hits_B": {k: len(v) for k, v in slices_hits_B.items()},
            "pg06_oracle_miss_hits": {k: len(v) for k, v in slices_oracle_miss_hits.items()},
        }

    results: list[dict[str, Any]] = []

    # 1. Axis A x B on shipped trigger (`fb_lt2`, `max_parents=12`, `top_k=20`)
    for metric_name in ("modcos", "modcos_mp3", "hybrid_50", "hybrid_60", "modcos_mp_bonus", "modcos_nl_bonus", "hybrid_50_nl", "hybrid_60_mp"):
        min_mp = 3 if metric_name == "modcos_mp3" else 4
        for thr in (0.60, 0.55, 0.50, 0.45, 0.40):
            results.append(_eval_one(metric_name, thr, min_mp, 12, "fb_lt2", 20))

    # 2. Axis C: Trigger broadening x top_k x max_parents on best metrics
    for metric_name in ("modcos", "hybrid_50", "hybrid_60", "hybrid_50_nl", "modcos_mp_bonus", "hybrid_60_mp"):
        for thr in (0.60, 0.50, 0.45, 0.40):
            for trig in ("fb_lt2", "fb_lt2_or_p30", "fb_lt2_or_p50", "unprom_all"):
                for top_k in (20, 40):
                    if trig == "fb_lt2" and top_k == 20:
                        continue  # already evaluated above
                    if metric_name in ("modcos_mp_bonus", "hybrid_60_mp") and (trig == "fb_lt2_or_p50" or top_k == 40):
                        continue
                    results.append(_eval_one(metric_name, thr, 4, 12, trig, top_k))
            # Check max_parents=20 on fb_lt2 and fb_lt2_or_p30
            for trig in ("fb_lt2", "fb_lt2_or_p30"):
                results.append(_eval_one(metric_name, thr, 4, 20, trig, 20))

    # 3. Ablation: FLARE v2 vs parent_score Stage-1 ranking on shipped & top configs
    for metric_name in ("modcos", "hybrid_50"):
        for thr in (0.60, 0.50, 0.45):
            results.append(_eval_one(metric_name, thr, 4, 12, "fb_lt2", 20, rank_by="parent_score"))

    # Find shipped baseline for delta computation
    shipped = next(
        r for r in results
        if r["metric"] == "modcos" and r["min_score"] == 0.60 and r["min_mp"] == 4
        and r["max_parents"] == 12 and r["trigger"] == "fb_lt2" and r["top_k"] == 20 and r["rank_by"] == "flare_v2"
    )
    for r in results:
        r["delta_vs_shipped_hits_B"] = {
            k: r["hits_B"][k] - shipped["hits_B"][k] for k in shipped["hits_B"]
        }
        r["delta_proj_kaggle_min"] = round(r["proj_kaggle_min"] - shipped["proj_kaggle_min"], 2)

    return {
        "shipped_baseline": shipped,
        "trigger_counts": trig_counts,
        "grid_results": results,
    }


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    mol_meta, live_keys_A, live_keys_B, top2_fks_union, excl_ik14_by_mol, truth = build_tier_cal_mol_meta()
    parent_df = scan_loose_parents(mol_meta, top2_fks_union, excl_ik14_by_mol)
    cand_df = generate_and_score_candidates(parent_df, mol_meta, live_keys_A, live_keys_B, truth)
    edges_df = pq.read_table(WORK_DIR / "dev04_loose_edges.parquet").to_pandas()

    sweep = evaluate_grid(parent_df, cand_df, edges_df, mol_meta)

    report = {
        "title": "W13 Track 2 #59 Parent Retrieval Upgrade — Step 1 Recall & Branching Sweep",
        "baseline_profile": "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal",
        "casmi_files_read": 0,
        "compute_cu": 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_dev04_mols": len(mol_meta),
        "n_loose_parent_rows": int(len(parent_df)),
        "n_unique_candidates_flare_scored": int(len(cand_df)),
        "n_parent_child_edges": int(len(edges_df)),
        **sweep,
    }
    out_json = RES_DIR / "step1_parent_retrieval_sweep.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print concise Pareto summary
    sh = sweep["shipped_baseline"]
    _log(
        f"\nSHIPPED #59 (fb_lt2, modcos>=0.60, k=20): "
        f"Ev={sh['hits_B']['enveda_0_4']}, TB={sh['hits_B']['timsbench']}, NP={sh['hits_B']['np_0_4']}, "
        f"Dev={sh['hits_B']['dev_0_4']} | pairs_AB={sh['pairs_AB']['dev_0_4']:,} (~{sh['proj_kaggle_min']:.1f} min)"
    )
    _log("\nTop Pareto configs (delta_proj_kaggle_min <= +8.0 min, sorted by NP hits_B desc, Ev desc):")
    pareto = [
        r for r in sweep["grid_results"]
        if r["rank_by"] == "flare_v2" and r["delta_proj_kaggle_min"] <= 8.0
    ]
    pareto.sort(key=lambda r: (-r["hits_B"]["np_0_4"], -r["hits_B"]["enveda_0_4"], r["pairs_AB"]["dev_0_4"]))
    for r in pareto[:20]:
        _log(
            f"  {r['metric']:15s} thr={r['min_score']:.2f} mp>={r['min_mp']} P={r['max_parents']:2d} "
            f"{r['trigger']:13s} k={r['top_k']:2d} | "
            f"Ev={r['hits_B']['enveda_0_4']:2d} (+{r['delta_vs_shipped_hits_B']['enveda_0_4']:2d}) "
            f"TB={r['hits_B']['timsbench']:2d} "
            f"NP={r['hits_B']['np_0_4']:2d} (+{r['delta_vs_shipped_hits_B']['np_0_4']:2d}) "
            f"Dev={r['hits_B']['dev_0_4']:3d} | "
            f"pairs={r['pairs_AB']['dev_0_4']:6,d} (unc={r['uncached_AB']['dev_0_4']:6,d}) "
            f"dKag=+{r['delta_proj_kaggle_min']:4.1f}m (~{r['est_colab_cu']:.2f} CU)"
        )
    _log(f"\nDone in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
