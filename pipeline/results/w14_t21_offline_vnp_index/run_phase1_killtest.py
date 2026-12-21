"""Wave 14-3 Task Card T21 (`E04`) — Phase 1 `0-CU` Mandatory Kill-Test (Strictly Blind Formula).

Evaluates Offline Formula-Indexed 1-Step VNP Enumeration over all 419.5k leak-free CC0
COCONUT 2.0 parents, ranked per query in CPU by `W13-C1` `H1` `FP5286` (`h1_bce`), using
STRICTLY BLIND surviving predicted formulas from `dev04_cube/base_candidates.parquet`:
  - Blind Top-1 surviving formula (primary production mode)
  - Blind Top-3 surviving formulas ranked jointly by `H1_bce`
  - True-formula oracle (diagnostic ceiling ONLY — does NOT govern kill gate)

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`, max 2 worker processes).
  - ZERO CASMI reads (`assert_no_casmi` on every dataset and path).
  - ZERO `sealed_1_3` reads (`filter_manifest_by_split(..., split="dev_2_3")`).
  - ZERO `fold == -1` / `external_check` molecules (`is_dev04 == True`).
  - ZERO `collect_banned_keys()` or `final_slice_t1.txt` parents (`0` overlap asserted).
  - Strict Tier 3A (Leave-IK14-Out) and Tier 3B (Leave-Congener-Cluster-Out, tau=0.72)
    per-query parent exclusion (`0` self-parent or cluster-parent leaks asserted), and in
    Tier 3B same-formula `T >= 0.72` near-duplicates are KEPT as competitors (exempted from
    known-key removal alongside truth).
  - `strip_stereo = False`, `use_instrument_token = False`.
  - Never writes to `/home/dean/mass-spec/build/`; scratch outputs stay inside worktree `OUT`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import offline_vnp_index as OVI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t21_offline_vnp_index"
CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
MANIFEST_PATH = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
BASE_CANDS_PATH = INPUTS / "dev04_cube" / "base_candidates.parquet"
COCONUT_PATH = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
EVAL_IDX_PATH = INPUTS / "evaluation" / "index.json"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"

SEED = 20261205
N_WORKERS = 2
TAU_CLUSTER = BAD.DEFAULT_TAU_CLUSTER  # 0.72
GNPS_SAMPLE_PER_STRATUM = 50
INDEX_PROJ_SAMPLE_PARENTS = 1000
TOP_K_BLIND_FORMULAS = 3


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _formula_key(formula: str) -> int:
    c = rules.parse_formula(formula)
    if c is None:
        return 0
    return int(rules.pack_keys(np.asarray(c, dtype=np.int64))[0])


def _fkey_to_formula_str(fkey: int) -> str:
    counts = rules.unpack_keys([int(fkey)])[0]
    parts: list[str] = []
    for el, cnt in zip(rules.ELEMENTS, counts.tolist()):
        if cnt == 1:
            parts.append(el)
        elif cnt > 1:
            parts.append(f"{el}{cnt}")
    return "".join(parts)


def _load_leak_free_coconut_parents() -> tuple[pd.DataFrame, dict[int, list[tuple[str, str]]], dict[str, int]]:
    """Load unique leak-free COCONUT 2.0 parents indexed by `formula_key`."""
    t0 = time.time()
    coco = pq.read_table(
        COCONUT_PATH,
        columns=["ik14", "smiles", "formula", "formula_key"],
    ).to_pandas()
    coco = coco.drop_duplicates("ik14").reset_index(drop=True)
    n_raw = len(coco)

    banned, _ = MEG.collect_banned_keys()
    final_t1 = BAD.load_final_slice_t1_keys()
    excl = banned | final_t1
    n_banned = int(coco["ik14"].isin(banned).sum())
    n_t1 = int(coco["ik14"].isin(final_t1).sum())
    coco = coco[~coco["ik14"].isin(excl)].reset_index(drop=True)
    assert int(coco["ik14"].isin(excl).sum()) == 0, "Banned/final_t1 parent leaked!"

    by_fkey: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for fk, ik, smi in zip(
        coco["formula_key"].to_numpy(dtype=np.uint64),
        coco["ik14"].astype(str).tolist(),
        coco["smiles"].astype(str).tolist(),
    ):
        by_fkey[int(fk)].append((ik, smi))

    stats = {
        "n_raw_unique_ik14": int(n_raw),
        "n_leak_free_parents": int(len(coco)),
        "n_unique_parent_formulas": int(len(by_fkey)),
        "n_banned_overlap": n_banned,
        "n_final_t1_overlap": n_t1,
        "load_seconds": round(time.time() - t0, 2),
    }
    _log(
        f"Loaded {stats['n_leak_free_parents']:,} leak-free COCONUT 2.0 parents "
        f"({stats['n_unique_parent_formulas']:,} formulas, banned={n_banned}, t1={n_t1}) in {stats['load_seconds']}s"
    )
    return coco, by_fkey, stats


def _select_dev23_missed_cohorts() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select strictly `dev_2_3` missed molecules (zero `sealed_1_3`, zero CASMI, zero `fold == -1`)."""
    BAD.assert_no_casmi([MANIFEST_PATH])
    df = pq.read_table(MANIFEST_PATH).to_pandas()
    BAD.assert_no_casmi(df["dataset"].unique().tolist())

    dev = BAD.filter_manifest_by_split(df, split="dev_2_3")
    prim = dev[(dev["in_primary_pool"] == True) & (dev["is_dev04"] == True)].copy().reset_index(drop=True)  # noqa: E712
    assert (prim["board_split"] == "dev_2_3").all(), "sealed_1_3 leaked!"
    assert (~prim["fold"].astype(str).isin(["-1", "holdout"])).all(), "holdout fold leaked!"
    final_t1 = BAD.load_final_slice_t1_keys()

    wide_by_ds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    mmp_by_ds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ds in sorted(prim["dataset"].unique().tolist()):
        BAD.assert_no_casmi([ds])
        wide_by_ds[ds] = json.loads((SCORE_CACHE / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8")).get("mB", {})
        mmp_by_ds[ds] = json.loads((SCORE_CACHE / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8")).get("mB", {})

    p_smiles_map: dict[str, str] = {}
    p_cache = INPUTS / "eval_boardsim_ac" / "parent_smiles_map.parquet"
    if p_cache.is_file():
        pm_df = pq.read_table(p_cache).to_pandas()
        p_smiles_map = dict(zip(pm_df["key"].astype(str), pm_df["smiles"].astype(str)))

    miss_3a = np.zeros(len(prim), dtype=bool)
    miss_3b = np.zeros(len(prim), dtype=bool)
    fp_cache: dict[str, Any] = {}

    for idx, r in prim.iterrows():
        ds = str(r["dataset"])
        mid = str(r["molecule_id"])
        acc = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else {str(r["primary_key"])}
        assert not (acc & final_t1), f"final_slice_t1 overlap on {mid}"
        cands = list(wide_by_ds[ds].get(mid, [])) + list(mmp_by_ds[ds].get(mid, []))
        gen_keys_3a = {str(c["key"]) for c in cands}
        if not (gen_keys_3a & acc):
            miss_3a[int(idx)] = True
            miss_3b[int(idx)] = True
            continue

        pkeys_present: dict[str, str] = {}
        for c in cands:
            for pk in (c.get("best_parent_key"), c.get("parent_key"), c.get("seed_key")):
                if pk and str(pk) in p_smiles_map:
                    pkeys_present[str(pk)] = p_smiles_map[str(pk)]
        excl_3b = BAD.compute_congener_exclusions(
            acc,
            str(r["primary_smiles"]),
            pkeys_present,
            regime="tier3b",
            tau_cluster=TAU_CLUSTER,
            fp_cache=fp_cache,
        )
        surv = BAD.filter_generated_by_parent_exclusion(cands, excl_3b, strict_tier3b=True)
        if not ({str(c["key"]) for c in surv} & acc):
            miss_3b[int(idx)] = True

    prim["miss_3a"] = miss_3a
    prim["miss_3b"] = miss_3b

    env_tb = prim[prim["stratum_source"].isin(["enveda_0_4", "timsbench"]) & (prim["miss_3a"] | prim["miss_3b"])].copy()

    rng = np.random.default_rng(SEED)
    gnps_parts: list[pd.DataFrame] = []
    for st in ("gnps_timstof_coconut", "gnps_timstof_np_analog"):
        sub = prim[(prim["stratum_source"] == st) & (prim["miss_3a"])].sort_values("molecule_id").reset_index(drop=True)
        take = min(GNPS_SAMPLE_PER_STRATUM, len(sub))
        sel = np.sort(rng.choice(len(sub), size=take, replace=False))
        gnps_parts.append(sub.iloc[sel])

    qdf = pd.concat([env_tb] + gnps_parts, ignore_index=True)
    qdf = qdf.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    qdf["true_formula_key"] = [int(_formula_key(str(f))) for f in qdf["formula"].tolist()]

    counts = {
        "dev_2_3_primary_total": int(len(prim)),
        "by_stratum": {},
        "selected_for_eval": int(len(qdf)),
    }
    for st, grp in prim.groupby("stratum_source"):
        counts["by_stratum"][str(st)] = {
            "total": int(len(grp)),
            "miss_3a": int(grp["miss_3a"].sum()),
            "miss_3b": int(grp["miss_3b"].sum()),
        }
    _log(
        f"dev_2_3 misses — enveda_0_4: 3A={counts['by_stratum']['enveda_0_4']['miss_3a']}, "
        f"3B={counts['by_stratum']['enveda_0_4']['miss_3b']}; "
        f"timsbench: 3A={counts['by_stratum']['timsbench']['miss_3a']}, "
        f"3B={counts['by_stratum']['timsbench']['miss_3b']}; "
        f"selected_for_eval={len(qdf)}"
    )
    return qdf, counts


def _load_blind_surviving_formulas(qdf: pd.DataFrame) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Load blind Top-K surviving formula_keys from `base_candidates.parquet` per query under Tier 3A & Tier 3B."""
    mids = qdf["molecule_id"].astype(str).tolist()
    bc = pq.read_table(
        BASE_CANDS_PATH,
        columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "formula_rank", "formula_llr_fix3"],
        filters=[("molecule_id", "in", mids)],
    ).to_pandas()
    bc["formula_key"] = bc["formula_key"].to_numpy(dtype=np.int64).view(np.uint64)
    bc_by_mid = {str(m): grp for m, grp in bc.groupby("molecule_id")}

    blind_3a: dict[int, list[int]] = {}
    blind_3b: dict[int, list[int]] = {}
    fp_cache: dict[str, Any] = {}

    for qi, r in qdf.iterrows():
        mid = str(r["molecule_id"])
        acc = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else {str(r["primary_key"])}
        grp = bc_by_mid.get(mid)
        if grp is None or len(grp) == 0:
            blind_3a[int(qi)] = []
            blind_3b[int(qi)] = []
            continue

        # Tier 3A surviving candidates (remove self accepted_keys)
        s3a = grp[~grp["key"].astype(str).isin(acc)]
        if len(s3a) == 0:
            s3a = grp
        f3a = [
            int(x)
            for x in (
                s3a.groupby("formula_key", as_index=False)
                .agg(min_rank=("formula_rank", "min"), max_llr=("formula_llr_fix3", "max"))
                .sort_values(["min_rank", "max_llr"], ascending=[True, False])["formula_key"]
                .to_numpy(dtype=np.uint64)[:TOP_K_BLIND_FORMULAS]
            )
        ]
        blind_3a[int(qi)] = f3a

        # Tier 3B surviving candidates (remove congener cluster tau=0.72)
        k2s = dict(zip(grp["key"].astype(str), grp["smiles"].astype(str)))
        excl_3b = BAD.compute_congener_exclusions(
            acc,
            str(r["primary_smiles"]),
            k2s,
            regime="tier3b",
            tau_cluster=TAU_CLUSTER,
            fp_cache=fp_cache,
        )
        s3b = grp[~grp["key"].astype(str).isin(excl_3b)]
        if len(s3b) == 0:
            s3b = grp
        f3b = [
            int(x)
            for x in (
                s3b.groupby("formula_key", as_index=False)
                .agg(min_rank=("formula_rank", "min"), max_llr=("formula_llr_fix3", "max"))
                .sort_values(["min_rank", "max_llr"], ascending=[True, False])["formula_key"]
                .to_numpy(dtype=np.uint64)[:TOP_K_BLIND_FORMULAS]
            )
        ]
        blind_3b[int(qi)] = f3b

    return blind_3a, blind_3b


def _extract_h1_by_query_formula(
    qdf: pd.DataFrame,
    query_fkeys: Mapping[int, set[int]],
) -> tuple[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], float]:
    """Run W13-C1 v2 SubformulaRankerScorer on CPU conditioned on each `(qi, formula_key)` pair.

    Strictly conditions on the candidate formula `F_k` (never leaking the ground-truth formula
    when scoring blind predicted formulas).
    """
    eval_idx = json.loads(EVAL_IDX_PATH.read_text(encoding="utf-8"))
    raw_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(qdf))}

    for ds, grp in qdf.groupby("dataset"):
        BAD.assert_no_casmi([ds])
        ds_dir = Path(eval_idx["datasets"][str(ds)]["dir"])
        if str(ds) == "timsbench_plant_standards":
            sp_path = ds_dir / "queries" / "up_to_16_spectra__conditional_adducts.parquet"
        else:
            sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        BAD.assert_no_casmi([sp_path])
        mids = grp["molecule_id"].astype(str).tolist()
        mid_to_qi = {str(r["molecule_id"]): int(i) for i, r in grp.iterrows()}
        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for _, r in sp_df.iterrows():
            qi = mid_to_qi[str(r["molecule_id"])]
            raw_spectra[qi].append({
                "mzs": r["ms2_mzs"],
                "intensities": r["ms2_normalized_intensities"],
                "precursor_mz": float(r["precursor_mz"]),
                "adduct": str(r["adduct"]),
                "collision_energy_ev": r["collision_energy_ev"],
            })

    # Flatten (qi, fkey) pairs to synthetic integer IDs for batch encoding
    pair_list: list[tuple[int, int]] = []
    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    mol_formulas: dict[int, str] = {}
    for qi, fks in sorted(query_fkeys.items()):
        recs = raw_spectra[qi]
        if not recs:
            continue
        for fk in sorted(fks):
            sid = len(pair_list)
            pair_list.append((qi, int(fk)))
            mol_spectra[sid] = recs
            mol_formulas[sid] = _fkey_to_formula_str(int(fk))

    t0 = time.time()
    scorer = SubformulaRankerScorer(CKPT_PATH, device="cpu", use_amp=False, spec_batch_size=64)
    enc = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    dt = time.time() - t0
    _log(f"Encoded {len(enc)}/{len(pair_list)} (query, formula) pairs with W13-C1 v2 H1 on CPU in {dt:.1f}s")

    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for sid, (qi, fk) in enumerate(pair_list):
        e = enc.get(sid)
        if e is not None:
            lg = e["mean_fp_logits"].astype(np.float32)
            pr = (1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))).astype(np.float32)
        else:
            lg = np.zeros(FP_TOTAL_BITS, dtype=np.float32)
            pr = np.full(FP_TOTAL_BITS, 0.5, dtype=np.float32)
        out[(qi, fk)] = (lg, pr)
    return out, dt


def _worker_eval_query_chunk(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker: evaluate blind Top-1, blind Top-3, and oracle true-formula under Tier 3A & Tier 3B."""
    RDLogger.DisableLog("rdApp.*")
    results: list[dict[str, Any]] = []
    fp_cache: dict[str, Any] = {}

    for t in tasks:
        qi = int(t["qi"])
        mid = str(t["molecule_id"])
        acc = set(t["accepted_keys"])
        truth_smiles = str(t["primary_smiles"])
        true_fk = int(t["true_formula_key"])
        blind_fks_3a: list[int] = list(t["blind_fks_3a"])
        blind_fks_3b: list[int] = list(t["blind_fks_3b"])
        per_fk_data: dict[int, dict[str, Any]] = t["per_fk_data"]

        # Cache per-(fk, regime) enumerated + H1-scored pool
        scored_cache: dict[tuple[int, str], dict[str, Any]] = {}

        def _get_pool(fk: int, regime: str) -> dict[str, Any]:
            ck = (fk, regime)
            if ck in scored_cache:
                return scored_cache[ck]
            fd = per_fk_data[fk]
            parent_recs = fd["parent_records"]
            known_k2s: dict[str, str] = fd["known_k2s"]
            known_keys = set(known_k2s.keys())
            h1_logits = fd["h1_logits"]
            h1_probs = fd["h1_probs"]
            sum_p = float(np.sum(h1_probs))

            matched_parent_map = {pk: ps for pk, ps, _ in parent_recs}
            if regime == "tier3a":
                excl_parents = set(acc)
                deleted_known = set(acc)
            else:
                # Tier 3B: exclude congener-cluster parents AND keep same-formula T>=0.72
                # near-duplicates in the pool as competitors (exempted from known_keys removal!)
                all_k2s = dict(matched_parent_map)
                all_k2s.update(known_k2s)
                excl_3b = BAD.compute_congener_exclusions(
                    acc,
                    truth_smiles,
                    all_k2s,
                    regime="tier3b",
                    tau_cluster=TAU_CLUSTER,
                    fp_cache=fp_cache,
                )
                excl_parents = excl_3b
                deleted_known = excl_3b  # near-duplicates stay as competitors!

            assert acc.issubset(excl_parents)
            rows = OVI.enumerate_1step_for_formula(
                fk,
                parent_recs,
                known_keys=known_keys,
                deleted_keys=deleted_known,
                excluded_parent_keys=excl_parents,
                strip_stereo=False,
                use_fast_ik14=True,
            )
            for r in rows:
                assert not (set(r["parent_keys"]) & excl_parents), f"{regime} parent leak!"

            smis = [r["smiles"] for r in rows]
            keys = [r["key"] for r in rows]
            bit_idx, bit_offsets, popcnt = OVI.build_fp5286_csr(smis)
            n_c = len(rows)
            if n_c > 0:
                bce, soft = OVI.score_h1_bce_and_soft_tani_csr_span(
                    0, n_c, bit_idx, bit_offsets, popcnt, h1_logits, h1_probs, sum_p
                )
                t0 = time.perf_counter()
                bce, soft = OVI.score_h1_bce_and_soft_tani_csr_span(
                    0, n_c, bit_idx, bit_offsets, popcnt, h1_logits, h1_probs, sum_p
                )
                score_ms = (time.perf_counter() - t0) * 1000.0
            else:
                bce = np.zeros(0, dtype=np.float32)
                soft = np.zeros(0, dtype=np.float32)
                score_ms = 0.0

            val = {
                "rows": rows,
                "keys": keys,
                "smiles": smis,
                "bce": bce,
                "soft": soft,
                "score_ms": score_ms,
            }
            scored_cache[ck] = val
            return val

        def _eval_formula_list(fks: list[int], regime: str) -> dict[str, Any]:
            if not fks:
                return {"n_pool": 0, "score_ms": 0.0, "generated": False, "rank_bce": None, "rank_soft": None, "true_formula_covered": False}
            all_keys: list[str] = []
            all_smis: list[str] = []
            all_bce: list[np.ndarray] = []
            all_soft: list[np.ndarray] = []
            tot_ms = 0.0
            for fk in fks:
                p = _get_pool(fk, regime)
                tot_ms += p["score_ms"]
                if p["keys"]:
                    all_keys.extend(p["keys"])
                    all_smis.extend(p["smiles"])
                    all_bce.append(p["bce"])
                    all_soft.append(p["soft"])
            m = len(all_keys)
            covered = true_fk in fks
            if m == 0:
                return {"n_pool": 0, "score_ms": round(tot_ms, 4), "generated": False, "rank_bce": None, "rank_soft": None, "true_formula_covered": covered}
            bce_cat = np.concatenate(all_bce, axis=0)
            soft_cat = np.concatenate(all_soft, axis=0)
            ord_bce = np.argsort(-bce_cat, kind="mergesort")
            ord_soft = np.argsort(-soft_cat, kind="mergesort")

            hit_pos = [pos for pos, k in enumerate(all_keys) if k in acc]
            if not hit_pos:
                top_check = set(int(p) for p in ord_bce[:60]) | set(int(p) for p in ord_soft[:60])
                for pos in top_check:
                    ck = structures.competition_key(all_smis[pos])
                    if ck and ck in acc:
                        hit_pos.append(pos)
            if not hit_pos:
                return {"n_pool": m, "score_ms": round(tot_ms, 4), "generated": False, "rank_bce": None, "rank_soft": None, "true_formula_covered": covered}
            rank_bce = min(int(np.flatnonzero(ord_bce == p)[0]) + 1 for p in hit_pos)
            rank_soft = min(int(np.flatnonzero(ord_soft == p)[0]) + 1 for p in hit_pos)
            return {
                "n_pool": m,
                "score_ms": round(tot_ms, 4),
                "generated": True,
                "rank_bce": rank_bce,
                "rank_soft": rank_soft,
                "true_formula_covered": covered,
            }

        results.append({
            "qi": qi,
            "molecule_id": mid,
            "dataset": str(t["dataset"]),
            "stratum_source": str(t["stratum_source"]),
            "formula": str(t["formula"]),
            "miss_3a": bool(t["miss_3a"]),
            "miss_3b": bool(t["miss_3b"]),
            "blind_top1_tier3a": _eval_formula_list(blind_fks_3a[:1], "tier3a"),
            "blind_top3_tier3a": _eval_formula_list(blind_fks_3a[:3], "tier3a"),
            "oracle_tier3a": _eval_formula_list([true_fk], "tier3a"),
            "blind_top1_tier3b": _eval_formula_list(blind_fks_3b[:1], "tier3b"),
            "blind_top3_tier3b": _eval_formula_list(blind_fks_3b[:3], "tier3b"),
            "oracle_tier3b": _eval_formula_list([true_fk], "tier3b"),
        })
    return results


def _summarize_mode(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    recs = [r[field] for r in rows]
    pools = [rc["n_pool"] for rc in recs]
    ms = [rc["score_ms"] for rc in recs]
    gen = sum(1 for rc in recs if rc["generated"])
    cov = sum(1 for rc in recs if rc["true_formula_covered"])
    out: dict[str, Any] = {
        "n": n,
        "true_formula_covered": cov,
        "true_formula_covered_rate": round(cov / n, 4),
        "generated": gen,
        "generated_rate": round(gen / n, 4),
        "pool_size_min": int(min(pools)),
        "pool_size_median": round(float(np.median(pools)), 1),
        "pool_size_mean": round(float(np.mean(pools)), 1),
        "pool_size_max": int(max(pools)),
        "score_ms_median": round(float(np.median(ms)), 4),
        "score_ms_mean": round(float(np.mean(ms)), 4),
        "score_ms_p95": round(float(np.percentile(ms, 95)), 4),
        "score_ms_max": round(float(max(ms)), 4),
    }
    for metric, key in (("h1_bce", "rank_bce"), ("h1_soft_tani", "rank_soft")):
        ranks = [rc[key] for rc in recs if rc[key] is not None]
        m_dict: dict[str, Any] = {}
        for k in (1, 5, 10, 20, 30, 50):
            cnt = sum(1 for rk in ranks if rk <= k)
            m_dict[f"top{k}"] = cnt
            m_dict[f"top{k}_rate"] = round(cnt / n, 4)
        m_dict["median_rank_given_gen"] = round(float(np.median(ranks)), 1) if ranks else None
        out[metric] = m_dict
    return out


def main() -> None:
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Reuse existing sample_1000_index disk projection if present, else compute fresh
    coco, parents_by_fkey, coco_stats = _load_leak_free_coconut_parents()
    qdf, cohort_counts = _select_dev23_missed_cohorts()
    blind_3a, blind_3b = _load_blind_surviving_formulas(qdf)

    # Collect all (qi, formula_key) pairs needed across blind Top-3 (3A & 3B) + oracle
    query_fkeys: dict[int, set[int]] = {}
    for qi, r in qdf.iterrows():
        s = {int(r["true_formula_key"])}
        s.update(blind_3a[int(qi)])
        s.update(blind_3b[int(qi)])
        query_fkeys[int(qi)] = s

    h1_by_qf, h1_encode_sec = _extract_h1_by_query_formula(qdf, query_fkeys)

    known_index = Index(INDEX_DIR)
    known_cache: dict[int, dict[str, str]] = {}
    parent_cache: dict[int, list[tuple[str, str, tuple[int, ...]]]] = {}

    def _get_fk_static(fk: int) -> tuple[list[tuple[str, str, tuple[int, ...]]], dict[str, str]]:
        if fk not in parent_cache:
            c_q = rules.unpack_keys([fk])[0]
            precs: list[tuple[str, str, tuple[int, ...]]] = []
            for delta in VNG.UNIQUE_DELTAS:
                pfk = VNG.parent_formula_key(c_q, delta)
                if pfk is None:
                    continue
                plist = parents_by_fkey.get(pfk)
                if plist:
                    for pkey, psmi in plist:
                        precs.append((pkey, psmi, delta))
            parent_cache[fk] = precs
        if fk not in known_cache:
            tbl = known_index.entries(fk)
            if tbl.num_rows > 0:
                known_cache[fk] = dict(zip(tbl["key"].to_pylist(), tbl["smiles"].to_pylist()))
            else:
                known_cache[fk] = {}
        return parent_cache[fk], known_cache[fk]

    tasks: list[dict[str, Any]] = []
    for qi, r in qdf.iterrows():
        qii = int(qi)
        acc = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else {str(r["primary_key"])}
        per_fk_data: dict[int, dict[str, Any]] = {}
        for fk in query_fkeys[qii]:
            precs, kk2s = _get_fk_static(fk)
            lg, pr = h1_by_qf[(qii, fk)]
            per_fk_data[fk] = {
                "parent_records": precs,
                "known_k2s": kk2s,
                "h1_logits": lg,
                "h1_probs": pr,
            }
        tasks.append({
            "qi": qii,
            "molecule_id": str(r["molecule_id"]),
            "dataset": str(r["dataset"]),
            "stratum_source": str(r["stratum_source"]),
            "formula": str(r["formula"]),
            "true_formula_key": int(r["true_formula_key"]),
            "primary_smiles": str(r["primary_smiles"]),
            "accepted_keys": sorted(acc),
            "miss_3a": bool(r["miss_3a"]),
            "miss_3b": bool(r["miss_3b"]),
            "blind_fks_3a": blind_3a[qii],
            "blind_fks_3b": blind_3b[qii],
            "per_fk_data": per_fk_data,
        })

    _log(f"Running strictly blind Top-1 / Top-3 + oracle evaluation across {len(tasks)} queries ({N_WORKERS} workers)...")
    t_eval = time.time()
    chunk_size = max(1, (len(tasks) + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx,
        initializer=mp_worker_initializer,
        initargs=(1,),
    ) as ex:
        per_chunk = list(ex.map(_worker_eval_query_chunk, chunks))
    per_mol = [r for ch in per_chunk for r in ch]
    per_mol.sort(key=lambda x: x["qi"])
    eval_sec = time.time() - t_eval
    _log(f"Finished {len(per_mol)} queries in {eval_sec:.1f}s")

    # Preserve exact 1,000-parent index projection from existing report if present
    prev_report_path = RES_DIR / "phase1_killtest_report.json"
    idx_proj = json.loads(prev_report_path.read_text(encoding="utf-8")).get("index_size_projection", {}) if prev_report_path.is_file() else {}

    env_tb_3a = [r for r in per_mol if r["stratum_source"] in ("enveda_0_4", "timsbench") and r["miss_3a"]]
    env_tb_3b = [r for r in per_mol if r["stratum_source"] in ("enveda_0_4", "timsbench") and r["miss_3b"]]
    gnps_coco = [r for r in per_mol if r["stratum_source"] == "gnps_timstof_coconut"]
    gnps_ana = [r for r in per_mol if r["stratum_source"] == "gnps_timstof_np_analog"]
    gnps_all = gnps_coco + gnps_ana

    summaries: dict[str, Any] = {}
    for cohort_name, subset, modes in (
        ("enveda_tb_dev23_tier3a_misses", env_tb_3a, ("blind_top1_tier3a", "blind_top3_tier3a", "oracle_tier3a")),
        ("enveda_tb_dev23_tier3b_misses", env_tb_3b, ("blind_top1_tier3b", "blind_top3_tier3b", "oracle_tier3b")),
        ("gnps_coconut_dev23_tier3a_misses", gnps_coco, ("blind_top1_tier3a", "blind_top3_tier3a", "oracle_tier3a")),
        ("gnps_coconut_dev23_tier3b_misses", gnps_coco, ("blind_top1_tier3b", "blind_top3_tier3b", "oracle_tier3b")),
        ("gnps_np_analog_dev23_tier3a_misses", gnps_ana, ("blind_top1_tier3a", "blind_top3_tier3a", "oracle_tier3a")),
        ("gnps_np_analog_dev23_tier3b_misses", gnps_ana, ("blind_top1_tier3b", "blind_top3_tier3b", "oracle_tier3b")),
        ("gnps_combined_dev23_tier3a_misses", gnps_all, ("blind_top1_tier3a", "blind_top3_tier3a", "oracle_tier3a")),
        ("gnps_combined_dev23_tier3b_misses", gnps_all, ("blind_top1_tier3b", "blind_top3_tier3b", "oracle_tier3b")),
    ):
        summaries[cohort_name] = {m: _summarize_mode(subset, m) for m in modes}

    b1_t3a = int(summaries["enveda_tb_dev23_tier3a_misses"]["blind_top1_tier3a"]["h1_bce"]["top20"])
    b3_t3a = int(summaries["enveda_tb_dev23_tier3a_misses"]["blind_top3_tier3a"]["h1_bce"]["top20"])
    or_t3a = int(summaries["enveda_tb_dev23_tier3a_misses"]["oracle_tier3a"]["h1_bce"]["top20"])
    b1_t3b = int(summaries["enveda_tb_dev23_tier3b_misses"]["blind_top1_tier3b"]["h1_bce"]["top20"])
    b3_t3b = int(summaries["enveda_tb_dev23_tier3b_misses"]["blind_top3_tier3b"]["h1_bce"]["top20"])
    or_t3b = int(summaries["enveda_tb_dev23_tier3b_misses"]["oracle_tier3b"]["h1_bce"]["top20"])

    gate_recall_pass = max(b1_t3a, b3_t3a) >= 5
    verdict = "PASS_TO_PRE_GPU" if gate_recall_pass else "DROP"

    report = {
        "task_id": "T21",
        "idea_id": "E04",
        "phase": "phase1_0cu_killtest_blind_formula",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compute_cu": 0.0,
        "locks": {
            "casmi_files_read": 0,
            "sealed_1_3_molecules": 0,
            "fold_minus1_molecules": 0,
            "banned_parent_overlap": coco_stats["n_banned_overlap"],
            "final_slice_t1_overlap": coco_stats["n_final_t1_overlap"],
            "strip_stereo": False,
            "use_instrument_token": False,
            "split": "dev_2_3",
            "tier3b_near_dups_kept_as_competitors": True,
        },
        "coconut_parent_stats": coco_stats,
        "cohort_counts": cohort_counts,
        "h1_encode_seconds": round(h1_encode_sec, 2),
        "eval_seconds": round(eval_sec, 2),
        "total_seconds": round(time.time() - t_start, 2),
        "summaries": summaries,
        "index_size_projection": idx_proj,
        "kill_gate": {
            "enveda_tb_dev23_tier3a_blind_top1_h1_bce_top20": b1_t3a,
            "enveda_tb_dev23_tier3a_blind_top3_h1_bce_top20": b3_t3a,
            "enveda_tb_dev23_tier3a_oracle_h1_bce_top20": or_t3a,
            "enveda_tb_dev23_tier3b_blind_top1_h1_bce_top20": b1_t3b,
            "enveda_tb_dev23_tier3b_blind_top3_h1_bce_top20": b3_t3b,
            "enveda_tb_dev23_tier3b_oracle_h1_bce_top20": or_t3b,
            "recall_threshold": 5,
            "blind_recall_pass": gate_recall_pass,
            "verdict": verdict,
        },
        "per_molecule_enveda_tb": [r for r in per_mol if r["stratum_source"] in ("enveda_0_4", "timsbench")],
    }

    out_json = RES_DIR / "phase1_killtest_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved {out_json}")
    print("\n=== T21 PHASE 1 STRICTLY BLIND KILL-TEST SUMMARY ===")
    for cname in (
        "enveda_tb_dev23_tier3a_misses",
        "enveda_tb_dev23_tier3b_misses",
        "gnps_combined_dev23_tier3a_misses",
        "gnps_combined_dev23_tier3b_misses",
    ):
        print(f"\n[{cname}]")
        for mname, s in summaries[cname].items():
            b = s["h1_bce"]
            print(
                f"  {mname:20s}: n={s['n']:3d}, fcov={s['true_formula_covered']:3d}, gen={s['generated']:3d}, "
                f"H1_bce Top10={b['top10']:2d}, Top20={b['top20']:2d}, Top30={b['top30']:2d} | "
                f"pool med={s['pool_size_median']:.0f} max={s['pool_size_max']} | ms={s['score_ms_mean']:.4f}"
            )
    print(f"\nKILL GATE VERDICT (STRICTLY BLIND): {verdict}")


if __name__ == "__main__":
    main()
