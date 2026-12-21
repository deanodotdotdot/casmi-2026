"""Part 3A — Stage-1 Contrastive Pre-Filter (`ens4_AB_ema` + `n_routes` + `NP_Score`) on 366-Molecule Dev Cohort.

STRICT RULES:
  - Strictly unseen dev folds 0-4 ONLY (`166` Enveda + `200` stratified Public NP, seed `20261130`, `N = 366`).
    ZERO reads of CASMI 2022 transfer or CASMI 2017.
  - Genuine Condition (B) Answer Deleted AND Condition (A) Answer Present, in BOTH `noref` and `twins` modes:
    * Cond (B): Top-5 remaining known seeds after deleting `is_ans == True`; `exclude_keys = index_keys - {true_key}`.
    * Cond (A): Top-5 un-deleted known seeds; `exclude_keys = index_keys` (STRICTLY including `true_key`!).
  - Known-anchored `zscore_mean`: per-checkpoint mean/std and arithmetic-mean baseline mean/std are taken
    STRICTLY from the molecule's known candidates so novel regioisomers NEVER shift known candidates' z-scores.
  - Verifies live `ens4_AB_ema` parity against cached `ranker_4ckpt_dev.parquet` before scoring novel candidates.
  - Calls exact `RG.verify_exact_keys` on the retained shortlist so every candidate entering Stage 2 has exact
    `structures.competition_key`, exact `neutral_form(smi).formula_key`, and zero index duplicates.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-regio-gen")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import contrastive, stage, structure_prior
from pipeline.paths import INPUTS

# Reuse exact verified loaders & S4 scorers from Stage 1
from build.regio_gen.bench_stage1_reach import (
    DEV_FOLDS,
    EVAL_RUNS,
    INDEX_DIR,
    OUT_DIR,
    assert_no_casmi,
    load_np_packs,
    rank_subset,
    score_s4_subset,
)

RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
RANKER_FILES: tuple[str, ...] = (
    "ranker_v2_v2_A_best_ema.pt",
    "ranker_v2_v2_B_best_ema.pt",
    "sim67.pt",
    "final30B.pt",
)
COHORT_SEED = 20261130
N_PUBLIC_SAMPLE = 200
STAGE2_M_GEN = 40  # top exact-key-verified novel regioisomers retained per molecule for live Stage-2 scoring


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------- Stratified cohort selection


def select_cohort(packs: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Select all 166 eligible unseen Enveda + 200 stratified unseen Public NP (by fold x ge500, seed 20261130)."""
    cohort: dict[str, list[str]] = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        pk = packs[ds]
        elig: list[tuple[str, str, bool]] = []
        for r in np.flatnonzero(pk["is_ans"]):
            if not pk["in_shortlist"][r]:
                continue
            mi = int(pk["mol_arr"][r])
            fold = str(pk["mol_folds"][mi])
            if fold not in DEV_FOLDS:
                continue
            mid = pk["mols"][mi]
            ge500 = bool(pk["fk_masses"][r] >= 500.0)
            elig.append((mid, fold, ge500))
        elig.sort(key=lambda x: x[0])
        if ds == "enveda_natural_products":
            assert len(elig) == 166, f"expected 166 Enveda, got {len(elig)}"
            cohort[ds] = [x[0] for x in elig]
        else:
            assert len(elig) == 797, f"expected 797 Public NP, got {len(elig)}"
            df_e = pd.DataFrame(elig, columns=["molecule_id", "fold", "ge500"])
            df_e["stratum"] = df_e["fold"].astype(str) + "_" + df_e["ge500"].astype(int).astype(str)
            counts = df_e["stratum"].value_counts().sort_index()
            raw_alloc = counts * (N_PUBLIC_SAMPLE / len(df_e))
            floor_alloc = np.floor(raw_alloc).astype(int)
            rem = N_PUBLIC_SAMPLE - int(floor_alloc.sum())
            frac = (raw_alloc - floor_alloc).sort_values(ascending=False)
            for st_name in frac.index[:rem]:
                floor_alloc[st_name] += 1
            assert int(floor_alloc.sum()) == N_PUBLIC_SAMPLE
            rng = np.random.default_rng(COHORT_SEED)
            chosen: list[str] = []
            for st_name, k_take in floor_alloc.items():
                pool = sorted(df_e.loc[df_e["stratum"] == st_name, "molecule_id"].tolist())
                pick = rng.choice(pool, size=int(k_take), replace=False).tolist()
                chosen.extend(pick)
            chosen.sort()
            assert len(chosen) == N_PUBLIC_SAMPLE
            cohort[ds] = chosen
    return cohort


# ----------------------------------------------------------------------------------- Parallel generation & NP_Score

_W_IDX: Index | None = None
_W_FK_CACHE: dict[int, frozenset[str]] = {}


def _init_gen_worker(index_path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _W_IDX, _W_FK_CACHE
    _W_IDX = Index(index_path)
    _W_FK_CACHE = {}


def _known_keys_fks(fks: set[int]) -> set[str]:
    assert _W_IDX is not None
    out: set[str] = set()
    for fk in fks:
        c = _W_FK_CACHE.get(fk)
        if c is None:
            a, b = _W_IDX.span(fk)
            c = frozenset(_W_IDX.table.slice(a, b - a).column("key").to_pylist()) if b > a else frozenset()
            if len(_W_FK_CACHE) > 256:
                _W_FK_CACHE.clear()
            _W_FK_CACHE[fk] = c
        out.update(c)
    return out


def _gen_task(task: dict[str, Any]) -> tuple[str, list[tuple], float]:
    tid = task["task_id"]
    seeds = [RG.SeedCandidate(s, int(fk), int(r), float(sc)) for s, fk, r, sc in task["seeds"]]
    discard_key = task["discard_key"]  # None for Cond A; true_key for Cond B
    excl = _known_keys_fks({s.formula_key for s in seeds})
    if discard_key is not None:
        excl.discard(discard_key)
    t0 = time.perf_counter()
    cands = RG.generate_from_seeds(seeds, exclude_keys=excl, max_candidates=None, key_mode="plain_ik14")
    dt = time.perf_counter() - t0
    rows = [
        (
            c.smiles,
            c.competition_key,  # plain_ik14 in fast mode
            int(c.formula_key),
            "|".join(c.families),
            int(c.n_routes),
            int(len(c.seed_ranks)),
            int(c.min_seed_rank),
            float(c.best_seed_score),
        )
        for c in cands
    ]
    return tid, rows, dt


def _init_np_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def _np_score_chunk(smis: list[str]) -> list[float]:
    from rdkit import Chem
    (npscorer, model), _ = structure_prior._models()
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            out.append(float("nan"))
        else:
            try:
                out.append(float(npscorer.scoreMol(m, model)))
            except Exception:
                out.append(float("nan"))
    return out


def _verify_keys_worker(task: dict[str, Any]) -> tuple[tuple[str, str, str], list[dict[str, Any]]]:
    """Exact structures.competition_key + exclude_keys verification on Stage-1 retained buffer."""
    key_id = task["key_id"]  # (cond, mode, mid)
    rows = task["rows"]  # pre-sorted buffer rows (up to M_gen + 20)
    discard_key = task["discard_key"]
    fks = {int(r["formula_key"]) for r in rows}
    excl = _known_keys_fks(fks)
    if discard_key is not None:
        excl.discard(discard_key)
    seen_ck: set[str] = set()
    kept: list[dict[str, Any]] = []
    for r in rows:
        nf = structures.neutral_form(r["smiles"])
        if nf.drop is not None or int(nf.formula_key) != int(r["formula_key"]) or nf.smiles is None:
            continue
        ck = structures.competition_key(nf.smiles)
        if ck is None or ck in excl or ck in seen_ck:
            continue
        seen_ck.add(ck)
        r_out = dict(r)
        r_out["competition_key"] = ck
        kept.append(r_out)
        if len(kept) >= STAGE2_M_GEN:
            break
    return key_id, kept


# ----------------------------------------------------------------------------------- Known-anchored zscore_mean


def compute_known_zscore_anchors(parts: list[np.ndarray], mol_arr: np.ndarray, n_mol: int) -> dict[str, np.ndarray]:
    """Compute exact per-molecule affine anchor stats from known candidates (`scorers.combine_checkpoint_cosines`)."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in parts], axis=0)  # (4, N)
    base = np.mean(stacked, axis=0)
    fin = np.isfinite(base)
    mf = mol_arr[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid_m = cnt >= 2.0

    bf = base[fin]
    b_mean = np.bincount(mf, weights=bf, minlength=n_mol) / np.maximum(cnt, 1.0)
    b_diff = bf - b_mean[mf]
    b_var = np.bincount(mf, weights=b_diff * b_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    b_std = np.sqrt(np.maximum(b_var, 0.0))

    n_ck = stacked.shape[0]
    k_means = np.zeros((n_ck, n_mol), dtype=np.float64)
    k_stds = np.zeros((n_ck, n_mol), dtype=np.float64)
    has_vars = np.zeros((n_ck, n_mol), dtype=bool)
    z_sum = np.zeros(mf.shape[0], dtype=np.float64)
    n_active = np.zeros(n_mol, dtype=np.float64)
    for k in range(n_ck):
        pf = stacked[k, fin]
        km = np.bincount(mf, weights=pf, minlength=n_mol) / np.maximum(cnt, 1.0)
        kd = pf - km[mf]
        kv = np.bincount(mf, weights=kd * kd, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
        ks = np.sqrt(np.maximum(kv, 0.0))
        hv = valid_m & (ks > 1e-12)
        k_means[k] = km
        k_stds[k] = ks
        has_vars[k] = hv
        n_active += hv.astype(np.float64)
        z_k = np.where(hv[mf], kd / np.where(hv[mf], ks[mf], 1.0), 0.0)
        z_sum += z_k

    z_avg = z_sum / np.maximum(n_active[mf], 1.0)
    z_mean = np.bincount(mf, weights=z_avg, minlength=n_mol) / np.maximum(cnt, 1.0)
    z_diff = z_avg - z_mean[mf]
    z_var = np.bincount(mf, weights=z_diff * z_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    z_std = np.sqrt(np.maximum(z_var, 0.0))

    ok_m = valid_m & (b_std > 1e-12) & (z_std > 1e-12)
    scale = np.where(ok_m, b_std / np.where(ok_m, z_std, 1.0), 1.0)
    return {
        "b_mean": b_mean,
        "b_std": b_std,
        "k_means": k_means,
        "k_stds": k_stds,
        "has_vars": has_vars,
        "n_active": n_active,
        "z_mean": z_mean,
        "z_std": z_std,
        "ok_m": ok_m,
        "scale": scale,
    }


def apply_anchored_zscore(parts_gen: list[np.ndarray], mol_gen: np.ndarray, anc: dict[str, np.ndarray]) -> np.ndarray:
    """Apply frozen known-candidate `zscore_mean` transform to novel candidates (zero shift to known scores!)."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in parts_gen], axis=0)
    base = np.mean(stacked, axis=0)
    m = np.asarray(mol_gen, dtype=np.int64)
    z_sum = np.zeros(len(m), dtype=np.float64)
    for k in range(stacked.shape[0]):
        hv = anc["has_vars"][k, m]
        ks = anc["k_stds"][k, m]
        km = anc["k_means"][k, m]
        z_k = np.where(hv, (stacked[k] - km) / np.where(hv, ks, 1.0), 0.0)
        z_sum += z_k
    z_avg = z_sum / np.maximum(anc["n_active"][m], 1.0)
    ok = anc["ok_m"][m] & np.isfinite(base)
    out = np.where(ok, anc["b_mean"][m] + (z_avg - anc["z_mean"][m]) * anc["scale"][m], base)
    return out


# ----------------------------------------------------------------------------------- Main


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, packs, cv2_cfg, w_ship = load_np_packs()
    assert_no_casmi(list(packs.keys()))

    cohort = select_cohort(packs)
    n_env = len(cohort["enveda_natural_products"])
    n_pub = len(cohort["public_natural_products"])
    log(f"Selected strict dev04 cohort: Enveda={n_env}, Public NP={n_pub}, Total={n_env + n_pub} (seed={COHORT_SEED}).")

    # 1. Extract Top-5 seeds for BOTH Cond (A) Answer Present and Cond (B) Answer Deleted in noref & twins
    log("=== Step 1: Generating Novel Pools for Cond (A) & Cond (B) in noref & twins ===")
    unique_gen_tasks: dict[tuple, dict[str, Any]] = {}
    pool_to_tid: dict[tuple[str, str, str], str] = {}  # (cond, mode, mid) -> task_id
    anchors_by: dict[tuple[str, str], dict[str, np.ndarray]] = {}  # (cond, ds) -> anchors
    cohort_meta_rows: list[dict[str, Any]] = []
    parity_probe_rows: list[tuple[str, str, str, list[float]]] = []  # (ds, mid, smiles, cached_4ckpts)

    from rdkit import Chem
    for ds in ("enveda_natural_products", "public_natural_products"):
        pk = packs[ds]
        sel_set = set(cohort[ds])
        mid_to_mi = {m: i for i, m in enumerate(pk["mols"])}
        sel_mis = [mid_to_mi[m] for m in cohort[ds]]

        # True answer metadata
        ans_info: dict[int, tuple[str, str, str, float, int]] = {}
        for r in np.flatnonzero(pk["is_ans"]):
            mi = int(pk["mol_arr"][r])
            if mi not in set(sel_mis):
                continue
            tsmi = str(pk["smiles"][r])
            tm = Chem.MolFromSmiles(tsmi)
            tpik = ""
            if tm is not None:
                Chem.RemoveStereochemistry(tm)
                try:
                    tpik = Chem.MolToInchiKey(tm)[:14]
                except Exception:
                    tpik = ""
            ans_info[mi] = (str(pk["keys"][r]), tpik, tsmi, float(pk["fk_masses"][r]), int(pk["fk"][r]))
            # Collect 25 known rows per dataset for live 4-checkpoint parity check!
            if len([x for x in parity_probe_rows if x[0] == ds]) < 25:
                parity_probe_rows.append((ds, pk["mols"][mi], tsmi, [float(p[r]) for p in pk["rk_parts"]]))

        for mi in sel_mis:
            mid = pk["mols"][mi]
            tkey, tpik, tsmi, tmass, tfk = ans_info[mi]
            pmid_c, pat_c = pk["ans_pop_map"][mid]
            cohort_meta_rows.append({
                "dataset": ds,
                "molecule_id": mid,
                "fold": str(pk["mol_folds"][mi]),
                "regime": pk["regimes"][mi],
                "true_key": tkey,
                "true_plain_ik14": tpik,
                "true_smiles": tsmi,
                "true_fk": tfk,
                "true_mass": tmass,
                "ge500": bool(tmass >= 500.0),
                "pmid_count": pmid_c,
                "patent_count": pat_c,
                "low_pop": bool(pmid_c + pat_c == 0),
            })

        for cond, keep_mask in (("A", np.ones(len(pk["mol_arr"]), dtype=bool)), ("B", ~pk["is_ans"])):
            sc = score_s4_subset(pk, cv2_cfg, w_ship, keep_mask)
            idx_keep = sc["idx_keep"]
            parts_k = [p[idx_keep] for p in pk["rk_parts"]]
            anchors_by[(cond, ds)] = compute_known_zscore_anchors(parts_k, sc["mol_k"], pk["n_mol"])
            # Sanity check: applying anchored zscore to known candidates reproduces sc["rk_z"] bit-for-bit!
            chk_z = apply_anchored_zscore(parts_k, sc["mol_k"], anchors_by[(cond, ds)])
            max_anc_err = float(np.nanmax(np.abs(chk_z - sc["rk_z"])))
            assert max_anc_err < 1e-12, f"anchor zscore mismatch ({cond}, {ds}): {max_anc_err}"

            for mode in ("noref", "twins"):
                perm, _ = rank_subset(pk, sc, lib_mode=mode)
                pm = sc["mol_k"][perm]
                starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
                ends = np.r_[starts[1:], len(perm)]

                for mi in sel_mis:
                    mid = pk["mols"][mi]
                    tkey = ans_info[mi][0]
                    a, b = int(starts[mi]), int(ends[mi])
                    top_k = perm[a : min(b, a + 5)]
                    orig_rows = idx_keep[top_k]
                    seeds_5 = []
                    for rk_i, (rk_row, orow) in enumerate(zip(top_k.tolist(), orig_rows.tolist()), start=1):
                        if cond == "B":
                            assert str(pk["keys"][orow]) != tkey, f"LEAKAGE in Cond B seeds for {mid}!"
                        seeds_5.append((
                            str(pk["smiles"][orow]),
                            int(pk["fk"][orow]),
                            rk_i,
                            float(sc["tot_k"][rk_row]),
                        ))
                    discard_key = tkey if cond == "B" else None
                    sig = (mid, discard_key, tuple((s, fk, r) for s, fk, r, _ in seeds_5))
                    if sig not in unique_gen_tasks:
                        tid = f"{mid}__{cond}__{len(unique_gen_tasks)}"
                        unique_gen_tasks[sig] = {
                            "task_id": tid,
                            "seeds": seeds_5,
                            "discard_key": discard_key,
                        }
                    pool_to_tid[(cond, mode, mid)] = unique_gen_tasks[sig]["task_id"]

    cohort_df = pd.DataFrame(cohort_meta_rows)
    cohort_df.to_parquet(OUT_DIR / "stage2_cohort_meta.parquet", index=False)
    meta_by_mid = cohort_df.set_index("molecule_id").to_dict(orient="index")

    n_workers = min(28, os.cpu_count() or 1)
    log(f"  Running {len(unique_gen_tasks)} unique (cond, mode, mol) fast generation tasks on {n_workers} workers...")
    t_g0 = time.time()
    gen_by_tid: dict[str, list[tuple]] = {}
    dts_B_noref: list[float] = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),
        initializer=_init_gen_worker,
        initargs=(str(INDEX_DIR),),
    ) as ex:
        futs = [ex.submit(_gen_task, t) for t in unique_gen_tasks.values()]
        for fut in as_completed(futs):
            tid, rows, dt = fut.result()
            gen_by_tid[tid] = rows
    log(f"  Generation complete in {time.time() - t_g0:.1f}s.")

    # 2. Collect UNION of all unique (dataset, molecule_id, smiles) across Cond A & B, noref & twins (+ parity probes)
    log("=== Step 2: Live 4-Checkpoint Contrastive Ranker (ens4_AB_ema) Scoring + Parity Check ===")
    pairs_by_ds: dict[str, set[tuple[str, str]]] = {
        "enveda_natural_products": set(),
        "public_natural_products": set(),
    }
    all_uniq_smis: set[str] = set()
    for (cond, mode, mid), tid in pool_to_tid.items():
        ds = meta_by_mid[mid]["dataset"]
        for row in gen_by_tid[tid]:
            smi = row[0]
            pairs_by_ds[ds].add((mid, smi))
            all_uniq_smis.add(smi)
    for ds, mid, smi, _ in parity_probe_rows:
        pairs_by_ds[ds].add((mid, smi))
        all_uniq_smis.add(smi)

    total_pairs = sum(len(v) for v in pairs_by_ds.values())
    log(f"  Total unique (mol, smiles) pairs to score with 4 rankers: {total_pairs:,} ({len(all_uniq_smis):,} unique SMILES)")

    # Load 4 rankers once (CPU, 28 threads)
    rankers = [contrastive.Ranker(RANKER_DIR / fn, threads=n_workers, log=log) for fn in RANKER_FILES]
    t_rk0 = time.time()
    pair_scores: dict[tuple[str, str], tuple[float, float, float, float]] = {}  # (mid, smi) -> (cA, cB, cS, cF)

    for ds in ("enveda_natural_products", "public_natural_products"):
        pairs = sorted(pairs_by_ds[ds])
        mols_ds = sorted({m for m, _ in pairs})
        m_to_i = {m: i for i, m in enumerate(mols_ds)}
        uniq_s_ds = sorted({s for _, s in pairs})
        s_to_k = {s: i for i, s in enumerate(uniq_s_ds)}
        mol_arr = np.array([m_to_i[m] for m, _ in pairs], dtype=np.int64)
        ki_arr = np.array([s_to_k[s] for _, s in pairs], dtype=np.int64)
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols_ds, ranker_columns=True)
        res_4 = contrastive.cosines_of_several(
            rankers,
            mol_arr,
            ki_arr,
            lambda codes, _u=uniq_s_ds: [_u[int(c)] for c in codes],
            spec,
            len(mols_ds),
            "formate_equal",
            processes=n_workers,
            log=log,
            pooling="weighted-mean",
        )
        c_mat = np.column_stack([r["cosine"] for r in res_4])  # (len(pairs), 4)
        for idx_p, (mid, smi) in enumerate(pairs):
            pair_scores[(mid, smi)] = (
                float(c_mat[idx_p, 0]),
                float(c_mat[idx_p, 1]),
                float(c_mat[idx_p, 2]),
                float(c_mat[idx_p, 3]),
            )
    dt_rk = time.time() - t_rk0
    log(f"  Live 4-checkpoint ens4_AB_ema scoring finished in {dt_rk:.1f}s.")

    # Verify live 4-checkpoint parity against cached ranker_4ckpt_dev.parquet!
    max_diffs = [0.0, 0.0, 0.0, 0.0]
    for ds, mid, smi, cached4 in parity_probe_rows:
        live4 = pair_scores[(mid, smi)]
        for k_i in range(4):
            max_diffs[k_i] = max(max_diffs[k_i], abs(live4[k_i] - cached4[k_i]))
    log(f"  Live 4-ckpt parity max_abs_diff on {len(parity_probe_rows)} known answers: {[round(x, 6) for x in max_diffs]}")
    assert max(max_diffs) < 1e-3, f"Live ranker parity FAILED: {max_diffs}"

    # 3. Compute Ertl NP_Score in parallel across all unique SMILES
    log(f"=== Step 3: Computing Ertl NP_Score on {len(all_uniq_smis):,} unique SMILES ===")
    t_np0 = time.time()
    smi_sorted = sorted(all_uniq_smis)
    ch_sz = max(200, (len(smi_sorted) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [smi_sorted[i : i + ch_sz] for i in range(0, len(smi_sorted), ch_sz)]
    np_vals: list[float] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn"), initializer=_init_np_worker) as ex:
        for part in ex.map(_np_score_chunk, chunks):
            np_vals.extend(part)
    np_map = dict(zip(smi_sorted, np_vals))
    log(f"  NP_Score computed in {time.time() - t_np0:.1f}s.")

    # 4. Compute anchored ens4_zscore & evaluate Stage-1 retention recall on Condition (B) at M_gen = 15, 25, 40, 60
    log("=== Step 4: Evaluating Stage-1 Retention Recall on Condition (B) (`M_gen = 15, 25, 40, 60`) ===")
    mid_to_mi_by_ds = {ds: {m: i for i, m in enumerate(packs[ds]["mols"])} for ds in ("enveda_natural_products", "public_natural_products")}

    # Pre-score every (cond, mode, mid) candidate list with anchored ens4_zscore, n_routes, np_score
    scored_pools: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for (cond, mode, mid), tid in pool_to_tid.items():
        rows = gen_by_tid[tid]
        if not rows:
            scored_pools[(cond, mode, mid)] = []
            continue
        ds = meta_by_mid[mid]["dataset"]
        mi = mid_to_mi_by_ds[ds][mid]
        anc = anchors_by[(cond, ds)]
        n_r = len(rows)
        p0 = np.empty(n_r, dtype=np.float64)
        p1 = np.empty(n_r, dtype=np.float64)
        p2 = np.empty(n_r, dtype=np.float64)
        p3 = np.empty(n_r, dtype=np.float64)
        for i_r, r in enumerate(rows):
            c0, c1, c2, c3 = pair_scores[(mid, r[0])]
            p0[i_r], p1[i_r], p2[i_r], p3[i_r] = c0, c1, c2, c3
        mol_vec = np.full(n_r, mi, dtype=np.int64)
        rk_z = apply_anchored_zscore([p0, p1, p2, p3], mol_vec, anc)
        rk_mean = 0.25 * (p0 + p1 + p2 + p3)

        tkey = meta_by_mid[mid]["true_key"]
        tpik = meta_by_mid[mid]["true_plain_ik14"]
        match_iks = {tkey} | ({tpik} if tpik else set())

        out_list = []
        for i_r, r in enumerate(rows):
            smi, pik, fk, fams_s, n_rt, n_sd, min_rk, best_sc = r
            nps = np_map.get(smi, 0.0)
            if not np.isfinite(nps):
                nps = 0.0
            is_match_fast = (cond == "B") and (pik in match_iks)
            out_list.append({
                "smiles": smi,
                "plain_ik14": pik,
                "formula_key": fk,
                "families": fams_s,
                "n_routes": n_rt,
                "n_seeds": n_sd,
                "min_seed_rank": min_rk,
                "best_seed_score": best_sc,
                "cos_A_ema": float(p0[i_r]),
                "cos_B_ema": float(p1[i_r]),
                "cos_sim67": float(p2[i_r]),
                "cos_final30B": float(p3[i_r]),
                "cos_ens4_mean": float(rk_mean[i_r]),
                "cos_ens4_zscore": float(rk_z[i_r]),
                "np_score": float(nps),
                "is_hit_fast": is_match_fast,
            })
        scored_pools[(cond, mode, mid)] = out_list

    # Evaluate pre-filter ranking rules on Cond B noref & twins
    prefilter_rules = {
        "routes_only": lambda r: (r["n_routes"], r["n_seeds"], -r["min_seed_rank"], r["best_seed_score"]),
        "ens4_only": lambda r: (r["cos_ens4_zscore"], r["n_routes"], -r["min_seed_rank"]),
        "ens4_plus_route_015": lambda r: (r["cos_ens4_zscore"] + 0.015 * np.log1p(r["n_routes"]), r["n_routes"]),
        "ens4_plus_route_030": lambda r: (r["cos_ens4_zscore"] + 0.030 * np.log1p(r["n_routes"]), r["n_routes"]),
        "ens4_plus_np_010": lambda r: (r["cos_ens4_zscore"] + 0.010 * r["np_score"], r["n_routes"]),
        "ens4_plus_route_020_np_008": lambda r: (
            r["cos_ens4_zscore"] + 0.020 * np.log1p(r["n_routes"]) + 0.008 * r["np_score"],
            r["n_routes"],
        ),
    }

    retention_results: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        retention_results[mode] = {}
        for slice_name, mids_sl in (
            ("Pooled_366", cohort_df["molecule_id"].tolist()),
            ("Enveda_166", cohort_df.loc[cohort_df["dataset"] == "enveda_natural_products", "molecule_id"].tolist()),
            ("Public_NP_200", cohort_df.loc[cohort_df["dataset"] == "public_natural_products", "molecule_id"].tolist()),
            ("lt500", cohort_df.loc[~cohort_df["ge500"], "molecule_id"].tolist()),
            ("ge500", cohort_df.loc[cohort_df["ge500"], "molecule_id"].tolist()),
        ):
            n_sl = len(mids_sl)
            reach_any = sum(1 for m in mids_sl if any(r["is_hit_fast"] for r in scored_pools[("B", mode, m)]))
            sl_res: dict[str, Any] = {"n": n_sl, "stage1_reach_all": round(reach_any / n_sl, 4), "stage1_hits_all": reach_any, "rules": {}}
            for rname, key_fn in prefilter_rules.items():
                by_m: dict[str, Any] = {}
                for M in (15, 25, 40, 60):
                    hits_M = 0
                    for m in mids_sl:
                        lst = scored_pools[("B", mode, m)]
                        if not lst:
                            continue
                        topM = sorted(lst, key=key_fn, reverse=True)[:M]
                        if any(x["is_hit_fast"] for x in topM):
                            hits_M += 1
                    by_m[str(M)] = {
                        "hits": hits_M,
                        "recall_all": round(hits_M / n_sl, 4),
                        "retention_of_reached": round(hits_M / max(reach_any, 1), 4),
                    }
                sl_res["rules"][rname] = by_m
            retention_results[mode][slice_name] = sl_res

    log("  Stage-1 Retention Summary (Cond B noref, Pooled 366):")
    p366 = retention_results["noref"]["Pooled_366"]
    log(f"    Total Stage-1 reach (all generated): {p366['stage1_hits_all']}/{p366['n']} ({p366['stage1_reach_all']*100:.1f}%)")
    for rname, by_m in p366["rules"].items():
        s_line = " | ".join(
            f"M={M}: {by_m[str(M)]['recall_all']*100:5.1f}% (ret {by_m[str(M)]['retention_of_reached']*100:5.1f}%)"
            for M in (15, 25, 40, 60)
        )
        log(f"    {rname:28s}: {s_line}")

    # Pick best Stage-1 pre-filter rule on Pooled_366 Cond B noref at M=STAGE2_M_GEN (deterministic!)
    best_rule_name = max(
        prefilter_rules.keys(),
        key=lambda rn: (
            retention_results["noref"]["Pooled_366"]["rules"][rn][str(STAGE2_M_GEN)]["hits"],
            retention_results["noref"]["Pooled_366"]["rules"][rn]["25"]["hits"],
            1 if rn == "ens4_plus_route_020_np_008" else 0,
        ),
    )
    log(f"  Selected Stage-1 pre-filter rule for Stage 2 (M_gen={STAGE2_M_GEN}): {best_rule_name}")
    best_key_fn = prefilter_rules[best_rule_name]

    # 5. Exact competition_key verification (`RG.verify_exact_keys` logic) on Top-(M_gen+20) buffer for ALL (cond, mode, mid)!
    log(f"=== Step 5: Exact competition_key Verification on Retained Top-{STAGE2_M_GEN} (Cond A & B, noref & twins) ===")
    t_v0 = time.time()
    verify_tasks = []
    for (cond, mode, mid), lst in scored_pools.items():
        if not lst:
            continue
        buf = sorted(lst, key=best_key_fn, reverse=True)[: STAGE2_M_GEN + 20]
        verify_tasks.append({
            "key_id": (cond, mode, mid),
            "rows": buf,
            "discard_key": meta_by_mid[mid]["true_key"] if cond == "B" else None,
        })

    verified_pools: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),
        initializer=_init_gen_worker,
        initargs=(str(INDEX_DIR),),
    ) as ex:
        futs = [ex.submit(_verify_keys_worker, t) for t in verify_tasks]
        for fut in as_completed(futs):
            kid, kept = fut.result()
            verified_pools[kid] = kept
    dt_verify = time.time() - t_v0
    log(f"  Exact competition_key verification finished in {dt_verify:.1f}s ({len(verified_pools)} pools).")

    # Assemble retained parquet for Stage 2 and compute exact verified M_gen retention
    out_rows = []
    for (cond, mode, mid), kept in sorted(verified_pools.items()):
        tkey = meta_by_mid[mid]["true_key"]
        ds = meta_by_mid[mid]["dataset"]
        for rk_s1, r in enumerate(kept, start=1):
            is_true_ck = (r["competition_key"] == tkey)
            if cond == "A":
                assert not is_true_ck, f"BUG: true_key {tkey} leaked into Condition A novel candidates for {mid}!"
            out_rows.append({
                "cond": cond,
                "mode": mode,
                "dataset": ds,
                "molecule_id": mid,
                "s1_rank": rk_s1,
                "smiles": r["smiles"],
                "competition_key": r["competition_key"],
                "formula_key": int(r["formula_key"]),
                "families": r["families"],
                "n_routes": int(r["n_routes"]),
                "n_seeds": int(r["n_seeds"]),
                "min_seed_rank": int(r["min_seed_rank"]),
                "best_seed_score": float(r["best_seed_score"]),
                "cos_A_ema": float(r["cos_A_ema"]),
                "cos_B_ema": float(r["cos_B_ema"]),
                "cos_sim67": float(r["cos_sim67"]),
                "cos_final30B": float(r["cos_final30B"]),
                "cos_ens4_mean": float(r["cos_ens4_mean"]),
                "cos_ens4_zscore": float(r["cos_ens4_zscore"]),
                "np_score": float(r["np_score"]),
                "is_deleted_answer": bool(is_true_ck),
            })

    ret_df = pd.DataFrame(out_rows)
    ret_df.to_parquet(OUT_DIR / "stage2_retained_pool.parquet", index=False)

    # Report exact verified retention at M_gen = STAGE2_M_GEN & unique Stage-2 rows
    uniq_s2 = ret_df[["dataset", "molecule_id", "smiles"]].drop_duplicates()
    uniq_s2_smis = ret_df["smiles"].nunique()
    exact_ret: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        sub_b = ret_df[(ret_df["cond"] == "B") & (ret_df["mode"] == mode)]
        hit_mids = set(sub_b.loc[sub_b["is_deleted_answer"], "molecule_id"].tolist())
        exact_ret[mode] = {}
        for sl_name, mids_sl in (
            ("Pooled_366", cohort_df["molecule_id"].tolist()),
            ("Enveda_166", cohort_df.loc[cohort_df["dataset"] == "enveda_natural_products", "molecule_id"].tolist()),
            ("Public_NP_200", cohort_df.loc[cohort_df["dataset"] == "public_natural_products", "molecule_id"].tolist()),
            ("lt500", cohort_df.loc[~cohort_df["ge500"], "molecule_id"].tolist()),
            ("ge500", cohort_df.loc[cohort_df["ge500"], "molecule_id"].tolist()),
        ):
            nh = sum(1 for m in mids_sl if m in hit_mids)
            exact_ret[mode][sl_name] = {"hits": nh, "n": len(mids_sl), "recall": round(nh / len(mids_sl), 4)}
            log(f"  Exact verified Stage-1 retained (Cond B {mode}, M_gen={STAGE2_M_GEN}) {sl_name:14s}: {nh}/{len(mids_sl)} ({nh/len(mids_sl)*100:.1f}%)")

    log(f"  Unique Stage-2 (mol, smiles) pairs across Cond A+B & noref+twins: {len(uniq_s2):,} ({uniq_s2_smis:,} unique SMILES)")

    prefilter_summary = {
        "strict_casmi_lock": True,
        "cohort_seed": COHORT_SEED,
        "cohort_counts": {"enveda_natural_products": n_env, "public_natural_products": n_pub, "pooled": n_env + n_pub},
        "m_gen_selected": STAGE2_M_GEN,
        "selected_prefilter_rule": best_rule_name,
        "live_ranker_parity_max_abs_diff": {fn: round(d, 7) for fn, d in zip(RANKER_FILES, max_diffs)},
        "timing_s": {
            "ranker_4ckpt_live": round(dt_rk, 2),
            "verify_exact_keys_all_pools": round(dt_verify, 2),
            "total": round(time.time() - t_start, 2),
        },
        "unique_stage2_pairs": int(len(uniq_s2)),
        "unique_stage2_smiles": int(uniq_s2_smis),
        "retention_curves": retention_results,
        "exact_verified_retention_m_gen": exact_ret,
    }
    (OUT_DIR / "stage2_prefilter.json").write_text(json.dumps(prefilter_summary, indent=2) + "\n")
    log(f"Saved Stage-2 prefilter artifacts to {OUT_DIR} in {prefilter_summary['timing_s']['total']}s.")


if __name__ == "__main__":
    main()
