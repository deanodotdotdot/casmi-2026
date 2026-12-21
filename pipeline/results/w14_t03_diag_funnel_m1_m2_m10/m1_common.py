"""Shared loaders, strict Tier 3B cluster-out exclusion helpers, and Morgan-4096 utilities for W14 T03 M1.

Hard invariants:
  - ZERO CASMI file reads (`enforce_casmi_lock` + `BAD.assert_no_casmi` on every dataset).
  - Strict Tier 3B Leave-Congener-Cluster-Out (`tau_cluster=0.72` Morgan-2048 Tanimoto via
    `boardsim_ac_data.compute_congener_exclusions` + `filter_generated_by_parent_exclusion(..., strict_tier3b=True)`).
  - Never writes to `/home/dean/mass-spec/build/`; intermediate build files go to `OUT / "w14_t03_diag_funnel_m1_m2_m10"`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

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

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "w14_t03_diag_funnel_m1_m2_m10"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
COCONUT_PARENTS_PQ = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
PACK_DIR = INPUTS / "w13_unified_timstof_pack"
E180_KEYS_NPY = INPUTS / "isomer_rank" / "e180_only_keys.npy"
BOARDSIM_CACHE = INPUTS / "eval_boardsim_ac"
TAU_CLUSTER: float = BAD.DEFAULT_TAU_CLUSTER  # 0.72


def ensure_non_casmi(dataset: str) -> None:
    CBS.enforce_casmi_lock(dataset=dataset)
    BAD.assert_no_casmi([dataset])


def load_e180_keys() -> set[str]:
    if not E180_KEYS_NPY.is_file():
        return set()
    arr = np.load(E180_KEYS_NPY, allow_pickle=False)
    return {x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.tolist()}


def load_timstof_np_expanded_primary() -> pd.DataFrame:
    """Load the deterministic 1,701-molecule `timstof_np_expanded` primary pool manifest."""
    pq_path = BOARDSIM_CACHE / "timstof_np_expanded.parquet"
    if pq_path.is_file():
        df = pq.read_table(pq_path).to_pandas()
    else:
        df, _ = BAD.build_timstof_np_expanded_manifest(cache_dir=WORK_BUILD / "boardsim_cache")
    BAD.assert_no_casmi(df["dataset"].unique().tolist())
    prim = df[df["in_primary_pool"] == True].copy().reset_index(drop=True)  # noqa: E712
    prim["molecule_id"] = prim["molecule_id"].astype(str)
    prim["dataset"] = prim["dataset"].astype(str)
    return prim


def _find_eval_answers_parquet(dataset: str) -> Path:
    ensure_non_casmi(dataset)
    ds_dir = INPUTS / "evaluation" / dataset
    cands = sorted(ds_dir.glob("*/answers.parquet"))
    if not cands:
        raise FileNotFoundError(f"No answers.parquet found under {ds_dir}")
    return cands[0]


def formula_str_to_key(formula: str) -> int:
    counts = rules.parse_formula(formula)
    if counts is None:
        return 0
    return int(rules.pack_keys(np.asarray(counts, dtype=np.int64))[0])


def load_parent_smiles_map_readonly(extra_keys: Sequence[str] = ()) -> dict[str, str]:
    """Load `{key: smiles}` from read-only boardsim cache + optional index.arrow scan (never writes to INPUTS)."""
    out: dict[str, str] = {}
    p_cache = BOARDSIM_CACHE / "parent_smiles_map.parquet"
    if p_cache.is_file():
        df = pq.read_table(p_cache).to_pandas()
        out.update(dict(zip(df["key"].astype(str), df["smiles"].astype(str))))
    want = {str(k).strip() for k in extra_keys if k and str(k).strip() and str(k).strip() not in out}
    if want:
        extra = BAD.load_or_build_key_smiles_map(sorted(want), cache_dir=WORK_BUILD / "smiles_cache")
        out.update(extra)
    return out


def compute_strict_tier3b_live_filter(
    datasets: Sequence[str],
    targets_df: pd.DataFrame,
    base_df: pd.DataFrame,
    truth_keys: Mapping[str, set[str]],
    *,
    tau_cluster: float = TAU_CLUSTER,
) -> tuple[set[str], set[str], dict[str, set[str]]]:
    """Compute answer-out `live_B_hit` AND strict Tier 3B cluster-out `live_B_cluster_out_hit`
    plus per-molecule Tier 3B candidate+parent exclusion sets.

    Uses exact `boardsim_ac_data.compute_congener_exclusions` and
    `boardsim_ac_data.filter_generated_by_parent_exclusion(..., strict_tier3b=True, ...)`.
    """
    t_smiles = dict(zip(targets_df["molecule_id"].astype(str), targets_df["answer_smiles"].fillna("").astype(str)))
    t_ik_csv = dict(zip(targets_df["molecule_id"].astype(str), targets_df["truth_ik14_csv"].astype(str)))
    e180 = load_e180_keys()

    # Build canonical tot_base per dataset (matching boardsim_ac.py:1084-1094) for seed rank ordering
    cdir = DC.resolve_cube_dir()
    _, cube_mols, cube_base, cube_chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2"],
    )
    tot_base_col = np.full(len(base_df), np.nan, dtype=np.float64)
    for ds in datasets:
        ensure_non_casmi(ds)
        kn = VNS.compute_wave_d_s4_known_for_dataset(ds, cube_mols, cube_base, cube_chans, tier="dev04")
        ds_mask = base_df["dataset"].astype(str).to_numpy() == ds
        if int(ds_mask.sum()) == len(kn["tot_base"]):
            tot_base_col[ds_mask] = kn["tot_base"]

    base_sub = base_df.copy()
    base_sub["tot_base"] = tot_base_col
    base_sub = base_sub[base_sub["dataset"].astype(str).isin(set(datasets))].copy()
    base_sub["molecule_id"] = base_sub["molecule_id"].astype(str)
    base_sub["key"] = base_sub["key"].astype(str)
    base_sub["smiles"] = base_sub["smiles"].fillna("").astype(str)
    base_by_mol: dict[str, pd.DataFrame] = {
        str(m): g.reset_index(drop=True) for m, g in base_sub.groupby("molecule_id", sort=False)
    }

    # Collect all live_B rows and parent keys across datasets
    live_by_mol: dict[str, list[dict[str, Any]]] = {}
    all_parent_keys: set[str] = set()
    for ds in datasets:
        ensure_non_casmi(ds)
        lp = SCORE_CACHE / "pools" / f"{ds}_noref_live.parquet"
        if not lp.is_file():
            continue
        ldf = pq.read_table(lp).to_pandas()
        ldf = ldf[ldf["condition"] == "B"]
        for mid, g in ldf.groupby("molecule_id", sort=False):
            recs = g.to_dict(orient="records")
            live_by_mol[str(mid)] = recs
            for r in recs:
                pk = str(r.get("best_parent_key") or "").strip()
                if pk:
                    all_parent_keys.add(pk)

    # Build key -> smiles map from base_sub + boardsim parent_smiles_map + index.arrow
    key_to_smi: dict[str, str] = {}
    for k, smi in zip(base_sub["key"].tolist(), base_sub["smiles"].tolist()):
        if smi and k not in key_to_smi:
            key_to_smi[k] = smi
    key_to_smi.update(load_parent_smiles_map_readonly(sorted(all_parent_keys - set(key_to_smi.keys()))))

    fp_cache: dict[str, Any] = {}
    live_hit_ao: set[str] = set()
    live_hit_co: set[str] = set()
    excl_by_mol: dict[str, set[str]] = {}

    for mid in targets_df["molecule_id"].astype(str).tolist():
        tks = set(truth_keys.get(mid, set()))
        for ik in str(t_ik_csv.get(mid, "")).split(","):
            if ik:
                tks.add(ik)
        tsmi = t_smiles.get(mid, "")
        gen_rows = live_by_mol.get(mid, [])

        # Answer-out hit (excluding e180 parents to match shipped #51a live pool)
        if gen_rows and tks:
            ao_rows = [r for r in gen_rows if str(r.get("best_parent_key") or "") not in e180]
            if any(str(r.get("key", "")) in tks for r in ao_rows):
                live_hit_ao.add(mid)

        # Build k2s for Tier 3B congener exclusion: base candidates + live parent keys
        bdf = base_by_mol.get(mid)
        k2s: dict[str, str] = {}
        if bdf is not None and not bdf.empty:
            for k, smi in zip(bdf["key"].tolist(), bdf["smiles"].tolist()):
                if smi:
                    k2s[k] = smi
        for r in gen_rows:
            pk = str(r.get("best_parent_key") or "").strip()
            if pk and pk not in k2s and pk in key_to_smi:
                k2s[pk] = key_to_smi[pk]

        excl = BAD.compute_congener_exclusions(
            tks,
            tsmi,
            k2s,
            regime="tier3b",
            tau_cluster=tau_cluster,
            fp_cache=fp_cache,
        )
        excl_by_mol[mid] = excl

        if gen_rows and tks:
            # Compute deleted seed ranks & surviving top seed SMILES matching boardsim_ac.py
            del_ranks: set[int] = set()
            surv_smis: list[str] = []
            if bdf is not None and not bdf.empty:
                orig_b = bdf[~bdf["key"].isin(tks)]
                if not orig_b.empty:
                    # Canonical tot_base seed rank ordering matching boardsim_ac.py:1084-1094
                    sc_col = np.nan_to_num(orig_b["tot_base"].to_numpy(np.float64), nan=-1e9)
                    o_idx = np.argsort(-sc_col, kind="mergesort")
                    o_keys = orig_b["key"].to_numpy()[o_idx]
                    o_smis = orig_b["smiles"].to_numpy()[o_idx]
                    for rnk_1, ok in enumerate(o_keys[:15], start=1):
                        if ok in excl:
                            del_ranks.add(rnk_1)
                    for ok, osmi in zip(o_keys, o_smis):
                        if ok not in excl and osmi:
                            surv_smis.append(str(osmi))
                            if len(surv_smis) >= 10:
                                break
            parent_excl = excl | e180
            filt = BAD.filter_generated_by_parent_exclusion(
                gen_rows,
                parent_excl,
                strict_tier3b=True,
                deleted_seed_ranks=del_ranks,
                surviving_top_seed_smiles=surv_smis,
                fp_cache=fp_cache,
            )
            if any(str(r.get("key", "")) in tks for r in filt):
                live_hit_co.add(mid)

    return live_hit_ao, live_hit_co, excl_by_mol


def load_dev04_targets_cluster_out(
    datasets: Sequence[str] = ALL_DEV_DATASETS,
    *,
    tau_cluster: float = TAU_CLUSTER,
) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Load all dev04 (folds 0-4) non-CASMI target molecules with truth SMILES, IK14, formula, mass,
    `in_timstof_np_expanded`, `timstof_stratum_source`, `live_B_hit` (answer-out),
    and `live_B_cluster_out_hit` (strict Tier 3B cluster-out)."""
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    molecules = molecules.copy()
    molecules["molecule_id"] = molecules["molecule_id"].astype(str)
    molecules["dataset"] = molecules["dataset"].astype(str)
    molecules["fold"] = molecules["fold"].astype(str)
    molecules = molecules[molecules["fold"].isin({"0", "1", "2", "3", "4"})].copy()

    ds_list = [str(d) for d in datasets]
    for ds in ds_list:
        ensure_non_casmi(ds)
    molecules = molecules[molecules["dataset"].isin(ds_list)].copy()

    truth_keys = J._load_truth_keys(ds_list, base=base)

    ans_rows: list[pd.DataFrame] = []
    for ds in ds_list:
        ap = _find_eval_answers_parquet(ds)
        adf = pq.read_table(
            ap,
            columns=["case_id", "answer_smiles", "metric_key", "plain_ik14", "formula", "exact_mass"],
        ).to_pandas()
        adf["molecule_id"] = adf["case_id"].astype(str)
        adf["dataset"] = ds
        ans_rows.append(adf)

    ans_all = pd.concat(ans_rows, ignore_index=True)
    all_ik14_by_mol: dict[str, set[str]] = {}
    for r in ans_all.itertuples(index=False):
        m = str(r.molecule_id)
        s = all_ik14_by_mol.setdefault(m, set())
        if r.plain_ik14 and str(r.plain_ik14).strip():
            s.add(str(r.plain_ik14).strip()[:14])
        if r.metric_key and str(r.metric_key).strip():
            s.add(str(r.metric_key).strip()[:14])
    for m, tks in truth_keys.items():
        s = all_ik14_by_mol.setdefault(str(m), set())
        for k in tks:
            s.add(str(k)[:14])

    ans_primary = ans_all.drop_duplicates(subset=["molecule_id"], keep="first").copy()
    merged = molecules.merge(
        ans_primary[["molecule_id", "answer_smiles", "metric_key", "plain_ik14", "formula", "exact_mass"]],
        on="molecule_id",
        how="left",
    )
    merged["ik14"] = merged["plain_ik14"].fillna(merged["metric_key"]).astype(str).str[:14]
    merged["formula_key"] = [
        formula_str_to_key(str(f)) if pd.notna(f) and str(f).strip() else 0
        for f in merged["formula"].tolist()
    ]
    merged["truth_ik14_csv"] = [
        ",".join(sorted(all_ik14_by_mol.get(str(m), {str(ik)})))
        for m, ik in zip(merged["molecule_id"].tolist(), merged["ik14"].tolist())
    ]

    # Tag 1,701-molecule timstof_np_expanded primary pool
    prim = load_timstof_np_expanded_primary()
    prim_map = dict(zip(prim["molecule_id"].astype(str), prim["stratum_source"].astype(str)))
    merged["in_timstof_np_expanded"] = merged["molecule_id"].isin(prim_map)
    merged["timstof_stratum_source"] = merged["molecule_id"].map(prim_map).fillna("")

    live_ao, live_co, excl_by_mol = compute_strict_tier3b_live_filter(
        ds_list, merged, base, truth_keys, tau_cluster=tau_cluster
    )
    merged["live_B_hit"] = merged["molecule_id"].isin(live_ao)
    merged["live_B_cluster_out_hit"] = merged["molecule_id"].isin(live_co)
    return merged.reset_index(drop=True), excl_by_mol


def _morgan4096_chunk(smiles_list: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=4096, includeChirality=False, countSimulation=False
    )
    out = np.zeros((len(smiles_list), 512), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if not smi or not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        arr = gen.GetFingerprintAsNumPy(mol)
        out[i] = np.packbits(arr, bitorder="big")
    return out


def smiles_to_morgan4096_packed(smiles_list: Sequence[str], n_workers: int = 5) -> np.ndarray:
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, 512), dtype=np.uint8)
    if n_workers <= 1 or n < 512:
        return _morgan4096_chunk(list(smiles_list))
    chunks = []
    step = max(256, (n + n_workers * 4 - 1) // (n_workers * 4))
    for i in range(0, n, step):
        chunks.append(list(smiles_list[i : i + step]))
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=mp_worker_initializer) as ex:
        parts = list(ex.map(_morgan4096_chunk, chunks))
    return np.vstack(parts)


_POPCOUNT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint16)


def popcount_packed_rows(packed_u8: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(packed_u8, dtype=np.uint8).view(np.uint16)
    return _POPCOUNT16[u16].sum(axis=1, dtype=np.int32)


def tanimoto_vector_numpy(q_u8: np.ndarray, pool_u8: np.ndarray, pool_counts: np.ndarray | None = None) -> np.ndarray:
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(1, 512)
    p = np.ascontiguousarray(pool_u8, dtype=np.uint8)
    q_cnt = int(_POPCOUNT16[q.view(np.uint16)].sum())
    p_cnt = popcount_packed_rows(p) if pool_counts is None else pool_counts
    inter = _POPCOUNT16[np.bitwise_and(p, q).view(np.uint16)].sum(axis=1, dtype=np.int32)
    union = q_cnt + p_cnt - inter
    out = np.zeros(len(p), dtype=np.float32)
    nz = union > 0
    out[nz] = inter[nz] / union[nz].astype(np.float32)
    return out


try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @njit(parallel=True, cache=True)
    def _topk_tanimoto_numba(
        q_u16: np.ndarray,
        q_cnt: np.ndarray,
        p_u16: np.ndarray,
        p_cnt: np.ndarray,
        lut16: np.ndarray,
        excl_offsets: np.ndarray,
        excl_indices: np.ndarray,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        nq = q_u16.shape[0]
        npool = p_u16.shape[0]
        nwords = q_u16.shape[1]
        best_idx = np.full((nq, top_k), -1, dtype=np.int64)
        best_sim = np.full((nq, top_k), -1.0, dtype=np.float32)

        for qi in prange(nq):
            qc = q_cnt[qi]
            if qc <= 0:
                continue
            ex0 = excl_offsets[qi]
            ex1 = excl_offsets[qi + 1]
            loc_idx = np.full(top_k, -1, dtype=np.int64)
            loc_sim = np.full(top_k, -1.0, dtype=np.float32)
            min_sim = np.float32(-1.0)
            min_pos = 0

            for pi in range(npool):
                skip = False
                for e in range(ex0, ex1):
                    if excl_indices[e] == pi:
                        skip = True
                        break
                if skip:
                    continue
                pc = p_cnt[pi]
                if pc <= 0:
                    continue
                if min_sim > 0.0:
                    mn = qc if qc < pc else pc
                    mx = qc if qc > pc else pc
                    if np.float32(mn) / np.float32(mx) <= min_sim:
                        continue
                inter = 0
                for w in range(nwords):
                    inter += lut16[q_u16[qi, w] & p_u16[pi, w]]
                union = qc + pc - inter
                sim = np.float32(inter) / np.float32(union) if union > 0 else np.float32(0.0)
                if sim > min_sim:
                    loc_sim[min_pos] = sim
                    loc_idx[min_pos] = pi
                    ms = loc_sim[0]
                    mp = 0
                    for t in range(1, top_k):
                        if loc_sim[t] < ms:
                            ms = loc_sim[t]
                            mp = t
                    min_sim = ms
                    min_pos = mp

            for a in range(top_k):
                for b in range(a + 1, top_k):
                    if loc_sim[b] > loc_sim[a]:
                        ts = loc_sim[a]
                        loc_sim[a] = loc_sim[b]
                        loc_sim[b] = ts
                        ti = loc_idx[a]
                        loc_idx[a] = loc_idx[b]
                        loc_idx[b] = ti
            for t in range(top_k):
                best_idx[qi, t] = loc_idx[t]
                best_sim[qi, t] = loc_sim[t]
        return best_idx, best_sim


def topk_tanimoto_packed(
    query_u8: np.ndarray,
    pool_u8: np.ndarray,
    excl_pool_indices_per_query: Sequence[Sequence[int]],
    top_k: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    q_u8 = np.ascontiguousarray(query_u8, dtype=np.uint8)
    p_u8 = np.ascontiguousarray(pool_u8, dtype=np.uint8)
    q_cnt = popcount_packed_rows(q_u8)
    p_cnt = popcount_packed_rows(p_u8)

    if _HAS_NUMBA:
        offsets = np.zeros(len(q_u8) + 1, dtype=np.int64)
        flat_excl: list[int] = []
        for qi, ex in enumerate(excl_pool_indices_per_query):
            flat_excl.extend(int(x) for x in ex)
            offsets[qi + 1] = len(flat_excl)
        excl_arr = np.asarray(flat_excl, dtype=np.int64)
        return _topk_tanimoto_numba(
            q_u8.view(np.uint16),
            q_cnt,
            p_u8.view(np.uint16),
            p_cnt,
            _POPCOUNT16,
            offsets,
            excl_arr,
            int(top_k),
        )

    nq = len(q_u8)
    best_idx = np.full((nq, top_k), -1, dtype=np.int64)
    best_sim = np.full((nq, top_k), -1.0, dtype=np.float32)
    for qi in range(nq):
        sims = tanimoto_vector_numpy(q_u8[qi], p_u8, p_cnt)
        for ex in excl_pool_indices_per_query[qi]:
            sims[int(ex)] = -1.0
        k_eff = min(top_k, len(sims))
        top_i = np.argpartition(-sims, k_eff - 1)[:k_eff]
        top_i = top_i[np.argsort(-sims[top_i])]
        best_idx[qi, :k_eff] = top_i
        best_sim[qi, :k_eff] = sims[top_i]
    return best_idx, best_sim
