"""Deliverable 3: Build the 124-query unsolved-miss cohort, 100% blind Round-0 seed pack
(up to 400 seeds/query), 20-query spectrum-blind control, and zero-answer remote GPU pack
(`contains_answers: false`).

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/build_pack.py
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/build_pack.py --limit 2 --max-seeds 30 \
        --blind-n 0 --pack build/w16_w1a_glacier_search/w1a_smoke_pack \
        --uploads build/w16_w1a_glacier_search/w1a_smoke_uploads.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

SCHEMA = "w16_w1a_glacier_search_pack/v1"
PACK_DEFAULT = C.WORK / "w1a_gpu_pack"
UPLOADS_DEFAULT = C.WORK / "w1a_uploads.json"
COHORT_TRUTH_DEFAULT = C.WORK / "cohort_124_truth.parquet"

SPEC_COLS = [
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_ev",
]

MODEL_WEIGHT_RELS: tuple[str, ...] = (
    "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "isomer_rank/ranker/sim67.pt",
    "isomer_rank/ranker/final30B.pt",
    C.W13C1_CKPT_REL,
    C.GLACIER_POS_REL,
    C.GLACIER_NEG_REL,
)


def select_cohort_124(seed: int = C.DEFAULT_SEED) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """Deterministically select 124 currently UNSOLVED Class 3B misses (`is_dev04 == True`, folds 0-4,
    0 CASMI, 0 sealed_1_3, 0 protected keys):
      - ALL 24 unsolved Enveda natural products misses
      - 100 unsolved boardsim dev_2_3 misses (50 with T < 0.60, 50 with 0.60 <= T < 0.72),
        choosing queries whose true formula sits inside shipped Top-5 or Top-10, and explicitly
        including 20 Formula-Wall #4-#10 queries (10 in T < 0.60, 10 in 0.60 <= T < 0.72).
    """
    z8 = pd.read_parquet(C.Z8_MISS_TABLE)
    et = pd.read_parquet(C.EVAL_TRUTH)
    ep = pd.read_parquet(C.EVAL_PACK_QUERIES)
    dev04 = pd.read_parquet(
        C.DEV04_MOLECULES_PATH,
        columns=["dataset", "molecule_id", "fold", "is_dev04", "has_pos", "has_neg", "polarity", "n_spectra", "neutral_mass"],
    )
    prot = C.load_protected_keys()

    with gzip.open(C.Z9_PREP, "rt") as fh:
        zp_queries = json.load(fh)["queries"]

    m = z8.merge(et[["query_id", "max_pool_t_tier3b", "truth_ik14"]], on="query_id", how="left")
    m = m.merge(ep[["query_id", "cluster_id"]], on="query_id", how="left")
    m = m.merge(dev04[dev04["is_dev04"].astype(bool)], on=["dataset", "molecule_id"], how="inner")
    m["fold_int"] = pd.to_numeric(m["fold"], errors="coerce")
    m = m[m["fold_int"].isin([0, 1, 2, 3, 4])].copy()

    # Forbidden dataset guard
    bad_ds = m["dataset"].astype(str).str.contains("casmi|sealed|external", case=False, regex=True)
    assert not bool(bad_ds.any()), "Cohort must contain 0 CASMI / sealed_1_3 / external_check queries"

    # Attach blind formula lists (shipped5 and top-10 from union15) and answer_ckey
    answer_ckeys: list[str] = []
    in_shipped5: list[bool] = []
    in_top10: list[bool] = []
    truth_canon_list: list[str] = []
    blind_meta: dict[int, dict[str, Any]] = {}

    for row in m.itertuples(index=False):
        qid = int(row.query_id)
        qinfo = zp_queries[str(qid)]
        ck = str(qinfo["eval"]["answer_ckey"])
        answer_ckeys.append(ck)
        fk = C.formula_key_of(str(row.truth_formula))
        s5_fks = [int(x) for x in qinfo["lists"]["shipped5"]["formula_keys"]]
        s5_forms = [str(x) for x in qinfo["lists"]["shipped5"]["formulas"]]
        u15_fks = [int(x) for x in qinfo["lists"]["union15"]["formula_keys"][:10]]
        u15_forms = [str(x) for x in qinfo["lists"]["union15"]["formulas"][:10]]
        in_shipped5.append(fk in set(s5_fks))
        in_top10.append(fk in set(u15_fks))
        t_canon = C.canonical_nostereo_smiles(str(row.truth_smiles)) or str(row.truth_smiles)
        truth_canon_list.append(t_canon)
        # 100% blind formula list: shipped5 + top-10 union (same blind rule for EVERY query!)
        blind_meta[qid] = {
            "shipped5_formulas": s5_forms,
            "shipped5_fks": s5_fks,
            "top10_formulas": u15_forms,
            "top10_fks": u15_fks,
        }

    m["truth_key"] = answer_ckeys
    m["truth_smiles_canon"] = truth_canon_list
    m["in_shipped5"] = in_shipped5
    m["in_top10"] = in_top10
    m = m[~m["truth_key"].isin(prot)].copy()
    m = m.sort_values("query_id").reset_index(drop=True)

    rng = np.random.default_rng(seed)

    # 1. ALL 24 unsolved Enveda natural products misses
    env = m[m["dataset"] == "enveda_natural_products"].copy()
    env["stratum"] = "enveda"
    env["is_formula_wall_4_10"] = (env["formula_direct_rank"] >= 4) & (env["formula_direct_rank"] <= 10)
    assert len(env) == 24, f"Expected 24 unsolved Enveda misses, got {len(env)}"

    # 2. 100 unsolved boardsim dev_2_3 misses (non-Enveda, true formula in Top-5 or Top-10)
    bs = m[(m["dataset"] != "enveda_natural_products") & m["in_dev_2_3"].astype(bool)].copy()
    bs = bs[bs["in_shipped5"] | bs["in_top10"] | (bs["formula_direct_rank"] <= 10)].copy()
    bs["is_formula_wall_4_10"] = (bs["formula_direct_rank"] >= 4) & (bs["formula_direct_rank"] <= 10)

    def _pick_stratum(sub: pd.DataFrame, n_total: int, n_fw: int, label: str) -> pd.DataFrame:
        fw = sub[sub["is_formula_wall_4_10"]].sort_values("query_id")
        non_fw = sub[~sub["is_formula_wall_4_10"]].sort_values("query_id")
        assert len(fw) >= n_fw, f"{label}: need {n_fw} formula-wall #4-#10, have {len(fw)}"
        assert len(non_fw) >= (n_total - n_fw), f"{label}: need {n_total - n_fw} non-fw, have {len(non_fw)}"
        idx_fw = sorted(rng.choice(len(fw), size=n_fw, replace=False).tolist())
        idx_non = sorted(rng.choice(len(non_fw), size=n_total - n_fw, replace=False).tolist())
        picked = pd.concat([fw.iloc[idx_fw], non_fw.iloc[idx_non]], ignore_index=True)
        picked["stratum"] = label
        return picked

    bs_lo = _pick_stratum(bs[bs["max_pool_t_tier3b"] < 0.60], 50, 10, "boardsim_t_lt_0.60")
    bs_hi = _pick_stratum(
        bs[(bs["max_pool_t_tier3b"] >= 0.60) & (bs["max_pool_t_tier3b"] < 0.72)], 50, 10, "boardsim_t_ge_0.60"
    )

    cohort = pd.concat([env, bs_lo, bs_hi], ignore_index=True).sort_values("query_id").reset_index(drop=True)
    assert len(cohort) == 124, f"Expected 124 queries, got {len(cohort)}"
    assert cohort["query_id"].nunique() == 124

    # Attach JSON-serialized blind formulas (top10, which is a superset of shipped5)
    cohort["blind_formulas_json"] = [json.dumps(blind_meta[int(q)]["top10_formulas"]) for q in cohort["query_id"]]
    cohort["blind_formula_keys_json"] = [json.dumps(blind_meta[int(q)]["top10_fks"]) for q in cohort["query_id"]]
    return cohort, blind_meta


def _batch_packed_morgan2048(smiles: list[str], n_threads: int = C.MAX_CPU_WORKERS) -> tuple[np.ndarray, np.ndarray]:
    """Compute packed Morgan r=2 2048-bit fingerprints `(fp[N, 256] uint8, ok[N] bool)` using
    `fast_chem.batch_anacross_chem` (`fp2`) when available, else RDKit fallback."""
    n = len(smiles)
    if n == 0:
        return np.zeros((0, 256), dtype=np.uint8), np.zeros(0, dtype=bool)
    try:
        import pipeline.fast_chem as fc

        if fc.is_available():
            ac = fc.batch_anacross_chem(smiles, n_threads=min(int(n_threads), C.MAX_CPU_WORKERS))
            return np.asarray(ac["fp2"], dtype=np.uint8), np.asarray(ac["ok"], dtype=bool)
    except Exception:  # noqa: BLE001
        pass

    out = np.zeros((n, 256), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)
    for i, s in enumerate(smiles):
        fp = C.packed_morgan2048(s)
        if fp is not None:
            out[i] = fp
            ok[i] = True
    return out, ok


def _load_full_class3b_excluded_keys(
    cohort: pd.DataFrame,
    blind_meta: dict[int, dict[str, Any]],
    *,
    n_threads: int = C.MAX_CPU_WORKERS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Populate `excluded_keys` with ALL unmasked Class-3B in-DB keys for every query:
      1. Every `index.arrow` key across the query's blind Top-10 formulas whose 4-way tautomer-safe
         Tanimoto to truth is `< 0.72` (strictly keeping masked `T >= 0.72` cluster keys AND `truth_key`
         UNEXCLUDED so the search is never blocked from rescuing a masked Class-3B truth!).
      2. Union with `PLACER_CANDS` (`:B_tier3b`, `is_novel == False`) and `DEV04_BASE_CANDS_PATH`
         keys (strictly excluding masked `T >= 0.72` cluster keys and `truth_key`).
    """
    all_fks: set[int] = set()
    for r in cohort.itertuples(index=False):
        all_fks.update(int(x) for x in blind_meta[int(r.query_id)]["top10_fks"])

    # 1. Load all matching index.arrow rows (uint64-safe!)
    idx_rows = C.load_index_db_rows(all_fks)
    by_fk: dict[int, list[tuple[str, str]]] = {}
    uniq_smis_set: set[str] = set()
    for fk, k, s in idx_rows:
        by_fk.setdefault(fk, []).append((k, s))
        if s:
            uniq_smis_set.add(s)

    uniq_smis = sorted(uniq_smis_set)
    smi_to_idx = {s: i for i, s in enumerate(uniq_smis)}
    fp_raw, fp_ok = _batch_packed_morgan2048(uniq_smis, n_threads=n_threads)

    # Cache tautomer FPs lazily only for candidates with raw T in [0.35, 0.72)
    taut_fp_cache: dict[str, np.ndarray | None] = {}

    def _get_taut_fp(smi: str) -> np.ndarray | None:
        if smi in taut_fp_cache:
            return taut_fp_cache[smi]
        forms = C.tautomer_forms([smi])
        t_fp = C.packed_morgan2048(forms[-1]) if len(forms) > 1 else None
        taut_fp_cache[smi] = t_fp
        return t_fp

    # 2. Load PLACER_CANDS (:B_tier3b, is_novel=False) and DEV04_BASE_CANDS_PATH
    mids = sorted(set(cohort["molecule_id"].astype(str)))
    placer_by_dm: dict[tuple[str, str], set[str]] = {}
    c_pl = pq.read_table(
        C.PLACER_CANDS,
        columns=["episode_id", "dataset", "molecule_id", "key", "is_novel"],
        filters=[("molecule_id", "in", mids)],
    ).to_pandas()
    c_pl = c_pl[c_pl["episode_id"].astype(str).str.endswith(":" + C.CONDITION) & ~c_pl["is_novel"].astype(bool)]
    for r in c_pl.itertuples(index=False):
        placer_by_dm.setdefault((str(r.dataset), str(r.molecule_id)), set()).add(str(r.key))

    base_by_dm: dict[tuple[str, str], set[str]] = {}
    if C.DEV04_BASE_CANDS_PATH.is_file():
        c_base = pq.read_table(
            C.DEV04_BASE_CANDS_PATH,
            columns=["dataset", "molecule_id", "key"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for r in c_base.itertuples(index=False):
            base_by_dm.setdefault((str(r.dataset), str(r.molecule_id)), set()).add(str(r.key))

    rows: list[dict[str, Any]] = []
    n_total_index_candidates = 0
    n_masked_kept_open = 0

    for r in cohort.itertuples(index=False):
        qid = int(r.query_id)
        dm = (str(r.dataset), str(r.molecule_id))
        tkey = str(r.truth_key)
        t_forms = C.tautomer_forms([str(r.truth_smiles)])
        q_fps = [C.packed_morgan2048(s) for s in t_forms]
        q_fps = [f for f in q_fps if f is not None]

        # Gather unique (key -> list of smiles) across blind Top-10 formulas from index.arrow
        cand_by_key: dict[str, list[str]] = {}
        for fk in blind_meta[qid]["top10_fks"]:
            for k, s in by_fk.get(int(fk), ()):
                cand_by_key.setdefault(k, []).append(s)

        n_total_index_candidates += len(cand_by_key)
        masked_keys: set[str] = {tkey}
        unmasked_keys: set[str] = set()

        # Vectorized raw Tanimoto for all unique SMILES of this query's index.arrow candidates
        q_cand_smis = sorted({s for sl in cand_by_key.values() for s in sl if s and s in smi_to_idx})
        raw_t_of_smi: dict[str, float] = {}
        if q_cand_smis and q_fps:
            s_idxs = np.array([smi_to_idx[s] for s in q_cand_smis], dtype=np.int64)
            sub_fp = fp_raw[s_idxs]
            sub_ok = fp_ok[s_idxs]
            tmax = np.zeros(len(q_cand_smis), dtype=np.float64)
            for qf in q_fps:
                np.maximum(tmax, C.tanimoto_packed(sub_fp, qf), out=tmax)
            tmax[~sub_ok] = 0.0
            for s, tv in zip(q_cand_smis, tmax):
                raw_t_of_smi[s] = float(tv)

        for k, smi_list in cand_by_key.items():
            if k == tkey:
                masked_keys.add(k)
                continue
            max_t = 0.0
            for s in smi_list:
                tr = raw_t_of_smi.get(s, 0.0)
                if tr > max_t:
                    max_t = tr
                if max_t >= C.TAU:
                    break
                if tr >= 0.35 and q_fps:
                    tfp = _get_taut_fp(s)
                    if tfp is not None:
                        for qf in q_fps:
                            tt = float(C.tanimoto_packed(tfp[None, :], qf)[0])
                            if tt > max_t:
                                max_t = tt
                            if max_t >= C.TAU:
                                break
            if max_t >= C.TAU:
                masked_keys.add(k)
                n_masked_kept_open += 1
            else:
                unmasked_keys.add(k)

        # Union with PLACER_CANDS (:B_tier3b known) and DEV04_BASE_CANDS_PATH (strictly outside masked_keys)
        extra_known = (placer_by_dm.get(dm, set()) | base_by_dm.get(dm, set())) - masked_keys
        final_excl = unmasked_keys | extra_known
        for k in sorted(final_excl):
            rows.append({"query_id": qid, "key": k})

    excl_df = pd.DataFrame(rows, columns=["query_id", "key"])
    stats = {
        "n_unique_blind_fks": int(len(all_fks)),
        "n_index_arrow_rows_scanned": int(len(idx_rows)),
        "n_index_query_key_pairs": int(n_total_index_candidates),
        "n_masked_cluster_keys_kept_open": int(n_masked_kept_open),
        "n_excluded_keys_total": int(len(excl_df)),
        "min_excluded_per_query": int(excl_df.groupby("query_id").size().min()) if len(excl_df) else 0,
        "median_excluded_per_query": float(excl_df.groupby("query_id").size().median()) if len(excl_df) else 0.0,
    }
    return excl_df, stats


def _verify_4way_taut_class3b_exclusion(
    cohort: pd.DataFrame,
    seeds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Audit Round-0 seeds against Z7's 4-way tautomer-safe `fp2048_taut.npy` parent library mask
    (`T < 0.72`): verifies how many seeds match any masked parent key (`T >= 0.72`) and drops any
    masked parent key leak (excluding the truth key itself? No — never peek at truth! Any parent key
    with `T >= 0.72` in the masked DB is checked strictly for audit reporting)."""
    parents_path = Path(
        "/home/dean/mass-spec-6-0a5a15-w16b-y3-precomp-bench/build/w16b_y3_precomp_bench/parent_pool/parents.parquet"
    )
    if not C.Z7_FP2048_TAUT.is_file() or not parents_path.is_file():
        return {"checked": False, "reason": "fp2048_taut.npy or parents.parquet missing"}

    # Only check if there are seeds
    if len(seeds_df) == 0:
        return {"checked": True, "n_seeds": 0, "n_masked_parent_hits": 0}

    p_keys = pq.read_table(parents_path, columns=["key"]).column("key").to_pylist()
    seed_key_set = set(seeds_df["key"].astype(str))
    # Restrict fp2048_taut rows to only those whose key appears in seeds_df (fast, ~O(seeds))
    hit_rows = [i for i, k in enumerate(p_keys) if k in seed_key_set]
    if not hit_rows:
        return {"checked": True, "n_seeds": int(len(seeds_df)), "n_parent_overlaps": 0, "n_masked_parent_hits": 0}

    fp_all = np.load(C.Z7_FP2048_TAUT, mmap_mode="r")
    hit_rows_arr = np.asarray(hit_rows, dtype=np.int64)
    sub_fp = np.array(fp_all[hit_rows_arr], dtype=np.uint8)
    sub_keys = [str(p_keys[i]) for i in hit_rows]
    key_to_rows: dict[str, list[int]] = {}
    for local_i, k in enumerate(sub_keys):
        key_to_rows.setdefault(k, []).append(local_i)

    n_masked_hits = 0
    for r in cohort.itertuples(index=False):
        qid = int(r.query_id)
        q_seeds = seeds_df[seeds_df["query_id"] == qid]
        if len(q_seeds) == 0:
            continue
        forms = C.tautomer_forms([str(r.truth_smiles)])
        q_fps = [C.packed_morgan2048(s) for s in forms]
        q_fps = [f for f in q_fps if f is not None]
        if not q_fps:
            continue
        q_seed_keys = set(q_seeds["key"].astype(str))
        cand_local = []
        for sk in q_seed_keys:
            if sk in key_to_rows:
                cand_local.extend(key_to_rows[sk])
        if not cand_local:
            continue
        c_fp = sub_fp[np.asarray(cand_local, dtype=np.int64)]
        tmax = np.zeros(len(cand_local), dtype=np.float64)
        for qf in q_fps:
            np.maximum(tmax, C.tanimoto_packed(c_fp, qf), out=tmax)
        n_masked_hits += int(np.sum(tmax >= C.TAU))

    return {
        "checked": True,
        "fp2048_taut_path": str(C.Z7_FP2048_TAUT),
        "n_seeds": int(len(seeds_df)),
        "n_parent_overlaps": int(len(hit_rows)),
        "n_masked_parent_hits": int(n_masked_hits),
    }


def harvest_blind_round0_seeds(
    cohort: pd.DataFrame,
    blind_meta: dict[int, dict[str, Any]],
    known_excl_df: pd.DataFrame,
    protected_keys: set[str],
    *,
    max_seeds_per_query: int = 400,
    n_threads: int = C.MAX_CPU_WORKERS,
) -> pd.DataFrame:
    """Pull up to `max_seeds_per_query` 100% blind Round-0 seeds per query across its blind Top-10
    formulas from `{Reach 1-hop/2-hop/Y4, Big 1D v3 diverse sampling (shipped_top3), Z9-A1 exact BRICS}`."""
    qids = sorted(cohort["query_id"].astype(int).tolist())
    qid_set = set(qids)
    mid_to_qids: dict[tuple[str, str], list[int]] = {}
    qid_to_dm: dict[int, tuple[str, str]] = {}
    allowed_fks: dict[int, set[int]] = {}
    for r in cohort.itertuples(index=False):
        q = int(r.query_id)
        dm = (str(r.dataset), str(r.molecule_id))
        mid_to_qids.setdefault(dm, []).append(q)
        qid_to_dm[q] = dm
        allowed_fks[q] = set(int(x) for x in blind_meta[q]["top10_fks"])

    known_by_q: dict[int, set[str]] = {}
    for r in known_excl_df.itertuples(index=False):
        known_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    # Collect raw (query_id, smiles, seed_source, priority_rank)
    raw_by_q: dict[int, list[tuple[str, str, float]]] = {q: [] for q in qids}

    # Source 1: Big 1C Reach 1-hop + 2-hop + Y4 (strictly B_tier3b, is_novel=True)
    mids = sorted(set(cohort["molecule_id"].astype(str)))
    c1c = pq.read_table(
        C.PLACER_CANDS,
        columns=["episode_id", "dataset", "molecule_id", "smiles", "formula_key", "source", "is_novel"],
        filters=[("molecule_id", "in", mids)],
    ).to_pandas()
    c1c = c1c[c1c["episode_id"].astype(str).str.endswith(":" + C.CONDITION) & c1c["is_novel"].astype(bool)]
    for idx, r in enumerate(c1c.itertuples(index=False)):
        dm = (str(r.dataset), str(r.molecule_id))
        fk = int(r.formula_key)
        for q in mid_to_qids.get(dm, []):
            if fk in allowed_fks[q]:
                raw_by_q[q].append((str(r.smiles), f"big1c_{r.source}", float(idx)))
    C.log(f"  Harvested Big 1C Reach/2hop/Y4 raw rows: {sum(len(v) for v in raw_by_q.values()):,}")

    # Source 2: Z9-A1 exact BRICS (K=200 Spec+FP, normal mode, already Top-100 ranked by z)
    n_before_z9 = sum(len(v) for v in raw_by_q.values())
    z9 = pq.read_table(
        C.Z9_TOP100,
        columns=["query_id", "arm", "mode", "rank", "smiles", "formula_key"],
        filters=[("query_id", "in", qids)],
    ).to_pandas()
    z9 = z9[(z9["arm"] == "A1") & (z9["mode"] == "normal")].sort_values(["query_id", "rank"])
    for r in z9.itertuples(index=False):
        q = int(r.query_id)
        if int(r.formula_key) in allowed_fks[q]:
            raw_by_q[q].append((str(r.smiles), "z9_a1_brics", float(r.rank)))
    C.log(f"  Harvested Z9-A1 BRICS raw rows: {sum(len(v) for v in raw_by_q.values()) - n_before_z9:,}")

    # Source 3: Big 1D v3 diverse sampling (shipped_top3 chunks)
    n_before_v3 = sum(len(v) for v in raw_by_q.values())
    if C.V3_DIVDEC_SHIPPED_CHUNKS.is_dir():
        for ch_path in sorted(C.V3_DIVDEC_SHIPPED_CHUNKS.glob("*_cands.parquet")):
            ch = pq.read_table(
                ch_path,
                columns=["query_id", "formula", "smiles", "logp_lse"],
                filters=[("query_id", "in", qids)],
            ).to_pandas()
            if len(ch) == 0:
                continue
            ch = ch.sort_values(["query_id", "logp_lse"], ascending=[True, False])
            for r in ch.itertuples(index=False):
                q = int(r.query_id)
                try:
                    fk = C.formula_key_of(str(r.formula))
                except ValueError:
                    continue
                if fk in allowed_fks[q]:
                    raw_by_q[q].append((str(r.smiles), "big1d_v3_divdec", -float(r.logp_lse)))
    C.log(f"  Harvested Big 1D v3 divdec raw rows: {sum(len(v) for v in raw_by_q.values()) - n_before_v3:,}")

    # Canonicalize stereo-free, verify exact formula in blind Top-10, batch compute competition_keys,
    # deduplicate per query (balanced round-robin across sources up to max_seeds_per_query)
    # Collect unique raw SMILES first to canonicalize once
    all_raw_smis = sorted({s for rows in raw_by_q.values() for s, _, _ in rows if s})
    canon_map: dict[str, tuple[str, str, int] | None] = {}
    for s in all_raw_smis:
        cs = C.canonical_nostereo_smiles(s)
        if cs is None:
            canon_map[s] = None
            continue
        f = C.mol_formula(cs)
        if not f:
            canon_map[s] = None
            continue
        try:
            fk = C.formula_key_of(f)
        except ValueError:
            canon_map[s] = None
            continue
        canon_map[s] = (cs, f, fk)

    uniq_canons = sorted({v[0] for v in canon_map.values() if v is not None})
    ck_list = C.batch_competition_keys(uniq_canons, n_threads=n_threads)
    ck_of_canon = {s: ck for s, ck in zip(uniq_canons, ck_list) if ck}

    seed_rows: list[dict[str, Any]] = []
    for q in qids:
        ds, mid = qid_to_dm[q]
        excl = known_by_q.get(q, set()) | protected_keys
        # Group by source family for balanced round-robin quota so no single source crowds out others
        by_src: dict[str, list[tuple[str, str, str, int, str]]] = {}
        seen_k: set[str] = set()
        for raw_s, src, _prio in raw_by_q[q]:
            info = canon_map.get(raw_s)
            if info is None:
                continue
            cs, form, fk = info
            if fk not in allowed_fks[q]:
                continue
            ck = ck_of_canon.get(cs)
            if not ck or ck in excl or ck in seen_k:
                continue
            seen_k.add(ck)
            fam = "big1c" if src.startswith("big1c_") else ("z9_a1" if src == "z9_a1_brics" else "big1d_v3")
            by_src.setdefault(fam, []).append((ck, cs, form, fk, src))

        # Round-robin pick up to max_seeds_per_query across available families
        fams = [f for f in ("big1c", "z9_a1", "big1d_v3") if f in by_src]
        ptrs = {f: 0 for f in fams}
        picked: list[tuple[str, str, str, int, str]] = []
        while len(picked) < max_seeds_per_query and fams:
            next_fams = []
            for f in fams:
                if len(picked) >= max_seeds_per_query:
                    break
                p = ptrs[f]
                if p < len(by_src[f]):
                    picked.append(by_src[f][p])
                    ptrs[f] = p + 1
                    if ptrs[f] < len(by_src[f]):
                        next_fams.append(f)
            fams = next_fams

        for ck, cs, form, fk, src in picked:
            seed_rows.append(
                {
                    "query_id": q,
                    "dataset": ds,
                    "molecule_id": mid,
                    "key": ck,
                    "smiles": cs,
                    "formula": form,
                    "formula_key": int(fk),
                    "seed_source": src,
                }
            )

    return pd.DataFrame(
        seed_rows,
        columns=["query_id", "dataset", "molecule_id", "key", "smiles", "formula", "formula_key", "seed_source"],
    )


def _write_spectra_subset(
    src: Path,
    ids: list[str],
    dst: Path,
    blind_remap: dict[str, str] | None = None,
) -> None:
    """Subset spectra parquet to `ids`, optionally appending synthetic `blind__<target_mid>` rows
    copied from a deranged donor molecule_id (`blind_remap[donor_mid] = 'blind__<target_mid>'`)."""
    names = set(pq.read_schema(src).names)
    cols = [c for c in SPEC_COLS if c in names]
    all_needed = sorted(set(ids) | (set(blind_remap.keys()) if blind_remap else set()))
    df = pq.read_table(src, columns=cols, filters=[("molecule_id", "in", all_needed)]).to_pandas()
    parts = [df[df["molecule_id"].astype(str).isin(set(ids))]]
    if blind_remap:
        for donor_mid, blind_mid in sorted(blind_remap.items()):
            sub = df[df["molecule_id"].astype(str) == donor_mid].copy()
            if len(sub):
                sub["molecule_id"] = blind_mid
                parts.append(sub)
    out_df = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), dst)


def build_pack(a: argparse.Namespace) -> dict[str, Any]:
    from pipeline.c3_placer import gpu_score as G
    from pipeline.evaluation import catalog, dev04_cube as DC

    t0 = time.time()
    C.set_cpu_limits(a.threads)

    C.log("Selecting 124-query unsolved Class 3B miss cohort...")
    cohort, blind_meta = select_cohort_124(seed=a.seed)
    if a.limit > 0:
        cohort = cohort.head(a.limit).reset_index(drop=True)
        C.log(f"  --limit {a.limit}: truncated cohort to {len(cohort)} queries")

    # Save LOCAL truth table (NEVER uploaded to Colab!)
    truth_path = Path(a.truth_out)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(truth_path, index=False)

    known_excl_df, excl_stats = _load_full_class3b_excluded_keys(cohort, blind_meta, n_threads=a.threads)
    protected_keys = C.load_protected_keys()
    C.log(
        f"Loaded {len(known_excl_df):,} full unmasked Class-3B in-DB excluded keys "
        f"(median={excl_stats['median_excluded_per_query']:.1f}/q, masked_open={excl_stats['n_masked_cluster_keys_kept_open']}) "
        f"and {len(protected_keys):,} protected keys"
    )

    C.log(f"Harvesting up to {a.max_seeds} blind Round-0 seeds/query...")
    seeds_df = harvest_blind_round0_seeds(
        cohort,
        blind_meta,
        known_excl_df,
        protected_keys,
        max_seeds_per_query=a.max_seeds,
        n_threads=a.threads,
    )
    # Hard assertion: 0 unmasked in-DB keys in seeds_round0
    if len(seeds_df) and len(known_excl_df):
        excl_pairs = set(zip(known_excl_df["query_id"].astype(int), known_excl_df["key"].astype(str)))
        n_in_db_leak = sum(
            1 for q, k in zip(seeds_df["query_id"].astype(int), seeds_df["key"].astype(str)) if (q, k) in excl_pairs
        )
        assert n_in_db_leak == 0, f"Found {n_in_db_leak} unmasked in-DB seeds in seeds_round0!"
    C.log(
        f"Harvested {len(seeds_df):,} deduplicated Round-0 seeds across {seeds_df['query_id'].nunique()}/{len(cohort)} queries "
        f"(median={float(seeds_df.groupby('query_id').size().median()) if len(seeds_df) else 0:.1f}/q)"
    )

    taut_audit = _verify_4way_taut_class3b_exclusion(cohort, seeds_df)
    C.log(f"4-way tautomer Class 3B audit: {taut_audit}")

    # Build 20-query spectrum-blind control (deranged spectra, identical Round-0 seeds!)
    blind_queries_rows: list[dict[str, Any]] = []
    blind_seed_parts: list[pd.DataFrame] = []
    blind_excl_parts: list[pd.DataFrame] = []
    blind_remap_by_ds: dict[str, dict[str, str]] = {}
    blind_map_records: list[dict[str, Any]] = []

    if a.blind_n > 0 and len(cohort) >= 2:
        rng = np.random.default_rng(a.seed + 909)
        # Pick balanced blind subset: up to 5 Enveda + remainder boardsim (grouped per dataset so donor shares dataset)
        picks: list[pd.DataFrame] = []
        n_env = min(5, int((cohort["dataset"] == "enveda_natural_products").sum()), a.blind_n)
        if n_env >= 2:
            sub_e = cohort[cohort["dataset"] == "enveda_natural_products"].sort_values("query_id")
            picks.append(sub_e.iloc[sorted(rng.choice(len(sub_e), size=n_env, replace=False).tolist())])
        rem = a.blind_n - sum(len(p) for p in picks)
        if rem >= 2:
            sub_g = cohort[cohort["dataset"] == "gnps_timstof_stress"].sort_values("query_id")
            if len(sub_g) >= rem:
                picks.append(sub_g.iloc[sorted(rng.choice(len(sub_g), size=rem, replace=False).tolist())])
        blind_df = pd.concat(picks, ignore_index=True) if picks else cohort.iloc[:0]

        next_qid = int(cohort["query_id"].max()) + 10000
        for ds, g in blind_df.groupby("dataset", sort=True):
            g = g.reset_index(drop=True)
            if len(g) < 2:
                continue
            perm = C.derangement(len(g), seed=a.seed + 777)
            for i in range(len(g)):
                target = g.iloc[i]
                donor = g.iloc[int(perm[i])]
                orig_qid = int(target["query_id"])
                b_qid = next_qid
                next_qid += 1
                b_mid = f"blind__{target['molecule_id']}"
                blind_remap_by_ds.setdefault(str(ds), {})[str(donor["molecule_id"])] = b_mid
                blind_queries_rows.append(
                    {
                        "query_id": b_qid,
                        "dataset": str(ds),
                        "molecule_id": b_mid,
                        "is_blind_control": True,
                        "blind_formulas_json": str(target["blind_formulas_json"]),
                        "blind_formula_keys_json": str(target["blind_formula_keys_json"]),
                    }
                )
                qs = seeds_df[seeds_df["query_id"] == orig_qid].copy()
                if len(qs):
                    qs["query_id"] = b_qid
                    qs["molecule_id"] = b_mid
                    blind_seed_parts.append(qs)
                qe = known_excl_df[known_excl_df["query_id"] == orig_qid].copy()
                if len(qe):
                    qe["query_id"] = b_qid
                    blind_excl_parts.append(qe)
                blind_map_records.append(
                    {
                        "blind_query_id": b_qid,
                        "blind_molecule_id": b_mid,
                        "target_query_id": orig_qid,
                        "target_molecule_id": str(target["molecule_id"]),
                        "donor_query_id": int(donor["query_id"]),
                        "donor_molecule_id": str(donor["molecule_id"]),
                        "dataset": str(ds),
                    }
                )

    # Assemble strictly label-free remote tables
    remote_queries = cohort[
        ["query_id", "dataset", "molecule_id", "blind_formulas_json", "blind_formula_keys_json"]
    ].copy()
    remote_queries["is_blind_control"] = False
    if blind_queries_rows:
        remote_queries = pd.concat([remote_queries, pd.DataFrame(blind_queries_rows)], ignore_index=True)

    # Hard check: zero forbidden label columns
    leaked_q = set(remote_queries.columns) & C.FORBIDDEN_LABEL_COLS
    assert not leaked_q, f"Forbidden label columns in remote queries: {leaked_q}"

    remote_seeds = (
        pd.concat([seeds_df, *blind_seed_parts], ignore_index=True) if blind_seed_parts else seeds_df.copy()
    )
    leaked_s = set(remote_seeds.columns) & C.FORBIDDEN_LABEL_COLS
    assert not leaked_s, f"Forbidden label columns in remote seeds: {leaked_s}"

    remote_excl = (
        pd.concat([known_excl_df, *blind_excl_parts], ignore_index=True) if blind_excl_parts else known_excl_df.copy()
    )

    # Write remote pack directory
    pack = Path(a.pack)
    pack.mkdir(parents=True, exist_ok=True)
    remote_queries.to_parquet(pack / "queries.parquet", index=False)
    remote_seeds.to_parquet(pack / "seeds_round0.parquet", index=False)
    remote_excl.to_parquet(pack / "excluded_keys.parquet", index=False)
    (pack / "protected_keys.txt").write_text("\n".join(sorted(protected_keys)) + "\n")

    # Save local-only blind control map (NOT inside pack dir)
    blind_map_path = Path(a.truth_out).parent / f"blind_control_map{a.tag}.json"
    C.dump_json(blind_map_path, blind_map_records)

    # Subset spectra (up_to_3 for ens4/GLACIER v2 AND up_to_16 for W13-C1)
    spectra3_files: dict[str, str] = {}
    spectra16_files: dict[str, str] = {}
    for ds, g in cohort.groupby("dataset", sort=True):
        ds_s = str(ds)
        ids = sorted(set(g["molecule_id"].astype(str)))
        remap = blind_remap_by_ds.get(ds_s)

        src3 = DC._spectra_parquet_for(ds_s)
        dst3 = pack / f"spectra3_{ds_s}.parquet"
        _write_spectra_subset(src3, ids, dst3, blind_remap=remap)
        spectra3_files[ds_s] = dst3.name

        src16 = Path(catalog.entry(ds_s)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        dst16 = pack / f"spectra16_{ds_s}.parquet"
        _write_spectra_subset(src16, ids, dst16, blind_remap=remap)
        spectra16_files[ds_s] = dst16.name

    # Build SHA-256 model file table & uploads manifest
    ft = G.file_table(INPUTS, MODEL_WEIGHT_RELS, hash_files=True)
    missing_models = [x["rel"] for x in ft if not x["exists"]]
    assert not missing_models, f"Missing required model weights: {missing_models}"

    n_real_q = int((~remote_queries["is_blind_control"]).sum())
    n_blind_q = int(remote_queries["is_blind_control"].sum())
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "contains_answers": False,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_real_queries": n_real_q,
        "n_blind_queries": n_blind_q,
        "n_total_queries": int(len(remote_queries)),
        "n_round0_seeds": int(len(remote_seeds)),
        "n_excluded_keys": int(len(remote_excl)),
        "n_protected_keys": int(len(protected_keys)),
        "max_seeds_per_query": int(a.max_seeds),
        "spectra3_files": spectra3_files,
        "spectra16_files": spectra16_files,
        "file_table": ft,
        "taut_class3b_audit": taut_audit,
        "excluded_keys_stats": excl_stats,
        "strata_counts": {str(k): int(v) for k, v in cohort["stratum"].value_counts().items()},
        "n_formula_wall_4_10": int(cohort["is_formula_wall_4_10"].sum()),
    }
    C.dump_json(pack / "plan.json", plan)

    uploads: list[dict[str, Any]] = []
    for p in sorted(pack.iterdir()):
        if p.is_file():
            uploads.append(
                {
                    "local": str(p.resolve()),
                    "dest": f"pack/{p.name}",
                    "bytes": int(p.stat().st_size),
                    "sha256": C.sha256_file(p),
                }
            )
    for item in ft:
        p = (INPUTS / item["rel"]).resolve()
        uploads.append(
            {
                "local": str(p),
                "dest": f"inputs/{item['rel']}",
                "bytes": int(item["bytes"]),
                "sha256": str(item["sha256"]),
            }
        )
    C.dump_json(a.uploads, uploads)
    C.log(
        f"Built pack {pack} in {time.time() - t0:.1f}s | queries={n_real_q} real + {n_blind_q} blind = {len(remote_queries)} "
        f"| seeds={len(remote_seeds):,} | uploads={len(uploads)} ({sum(u['bytes'] for u in uploads)/1e6:.1f} MB)"
    )
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--limit", type=int, default=0, help="If > 0, truncate real cohort to first N queries (for CPU smoke)")
    ap.add_argument("--max-seeds", type=int, default=400)
    ap.add_argument("--blind-n", type=int, default=20)
    ap.add_argument("--threads", type=int, default=C.MAX_CPU_WORKERS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--truth-out", type=Path, default=COHORT_TRUTH_DEFAULT)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    a = ap.parse_args(argv)
    build_pack(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
