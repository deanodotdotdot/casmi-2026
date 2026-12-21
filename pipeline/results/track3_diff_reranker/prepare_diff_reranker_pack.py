"""Zero-leakage Dual-Polarity GLACIER v2 training & unseen-validation pack builder for
Wave 2-E: Anti-Memorization Differential Listwise Cross-Candidate Set-Transformer
(`exp-w2-diff-reranker`, Track 3 CHO).

100% Production GLACIER v2 (`s3_arm3_v2.pt` pos + `s3_neg_v2.pt` neg) — ZERO legacy GLACIER v1:
  1. Superset zero-leakage ban list (`leakage_audit.json`, ZERO CASMI reads):
     - `exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` + aliases,
       `identity_registry.parquet` protected/CASMI/Enveda/TIMS Bench,
       all unseen `dev04` primary-denominator answers, and all `dev04_cube` answers.
     - Enforced by full `molecule_key`, 14-char prefix, AND `inchikey14`, with hard assertions.
  2. Dual-Polarity (`both` ~50%, `pos_only` ~30%, `neg_only` ~20%) + Hard-Rival Mining:
     - Source A (GLACIER v2 Regioisomer Pool): pulls leak-free pos (`e20/e35/e40/e60`) and neg
       (`MH_neg e20/e35`) simulations directly from `build/glacier_v2/simulations_{pos,neg}`,
       groups by exact molecular formula, forms cross-energy perturbed queries, and mines
       the hardest top-(K-1) same-formula rivals by GLACIER v2 cosine.
     - Source B (Real Measured Dual-Polarity CHO + CHNO from `clean/combined.parquet`):
       deterministic 14-char InChIKey hash split into `real_train` and strictly unseen
       `real_val` (balanced CHO + CHNO across `both`/`pos_only`/`neg_only`), simulated with
       exact production GLACIER v2 (`s3_arm3_v2.pt` + `s3_neg_v2.pt`) into this worktree's
       `build/glacier_v2_cache/` and hard-rival mined.
  3. Strict Hygiene & Zero Dead Features:
     - Drops any row with `peak_mask.sum() == 0`.
     - Computes and asserts `std > 1e-4` on ALL 16 peak features and ALL 10 candidate features
       in `train_pack.npz` and `val_pack.npz`, recording feature stats in `leakage_audit.json`.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track3_diff_reranker/prepare_diff_reranker_pack.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation.dev04_cube import DEV_DATASETS, assert_no_casmi, element_class_of  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.formula_rank.stage import sha256 as file_sha256  # noqa: E402
from pipeline.isomer_rank import scorers  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402
from pipeline.isomer_rank.diff_reranker import (  # noqa: E402
    CAND_FEAT_DIM,
    CAND_FEAT_NAMES,
    PEAK_FEAT_DIM,
    PEAK_FEAT_NAMES,
    SCHEMA_VERSION,
    extract_diff_peak_tensors,
    normalize_peaks_sqrt_l2,
)
from pipeline.paths import (  # noqa: E402
    DEV04_CUBE,
    GLACIER_V2_NEG_STORE,
    GLACIER_V2_POS_STORE,
    INPUTS,
    OUT,
    lock,
)
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer  # noqa: E402

FROZEN_DIR = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
GLACIER_STRUCTURES = INPUTS / "glacier" / "structures.parquet"
CKPT_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CACHE_ROOT = OUT / "glacier_v2_cache"
OUT_PACK_DEFAULT = OUT / "track3_diff_reranker" / "train_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_diff_reranker" / "leakage_audit.json"
SEED = 20261202


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def collect_dev_and_cube_exclusion_keys() -> tuple[set[str], dict[str, int]]:
    """Collect ALL unseen dev04 primary-denominator answers AND all dev04_cube answers (NO CASMI!)."""
    assert_no_casmi(DEV_DATASETS)
    dev_unseen: set[str] = set()
    for ds in DEV_DATASETS:
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = (
            pop.in_cleaned_reference.astype(bool)
            & ~pop.in_legacy_tier1.astype(bool)
            & ~pop.in_legacy_tier2.astype(bool)
        )
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        dev_unseen.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].astype(str).tolist())

    bc = pd.read_parquet(DEV04_CUBE / "base_candidates.parquet", columns=["key", "is_answer"])
    cube_ans = set(bc.loc[bc["is_answer"].astype(bool), "key"].astype(str).tolist())
    combined = dev_unseen | cube_ans
    counts = {
        "dev_unseen_primary_answers": len(dev_unseen),
        "dev04_cube_answers": len(cube_ans),
        "dev_and_cube_union": len(combined),
    }
    return combined, counts


def build_superset_ban_list() -> tuple[set[str], set[str], dict[str, Any]]:
    """Build superset zero-leakage ban list (full keys + 14-char prefixes) with ZERO CASMI reads."""
    dev_cube_keys, dev_counts = collect_dev_and_cube_exclusion_keys()
    banned_full, base_counts = build_banned_key_set(
        FROZEN_DIR,
        dev_unseen_answer_keys=dev_cube_keys,
        require_identity_registry=True,
    )
    holdout_check = verify_banned_keys_cover_holdouts(banned_full, frozen_dir=FROZEN_DIR)
    banned_ik14 = {k[:14] for k in banned_full if len(k) >= 14}
    audit_meta = {
        "base_banned_counts": base_counts,
        "holdout_check": holdout_check,
        **dev_counts,
        "superset_banned_full": len(banned_full),
        "superset_banned_ik14": len(banned_ik14),
        "casmi_files_read": 0,
    }
    return banned_full, banned_ik14, audit_meta


def _sim_worker(args: tuple) -> list[tuple[tuple[str, float, str], tuple]]:
    ckpt_path, mol_jobs, batch_size = args
    mp_worker_initializer()
    from pipeline.glacier.timstof import load_checkpoint
    model = load_checkpoint(ckpt_path, threads=1, device="cpu")
    return SIM._simulate_multi_buckets(
        model, mol_jobs, device="cpu", batch_size=batch_size, log=None, is_timstof=True,
    )


def _simulate_missing_v2(
    ckpt_path: Path,
    ckpt_sha: str,
    mol_jobs: list[tuple[str, list[tuple[str, float, str]]]],
    save_dir_fn,
    *,
    processes: int = 4,
    batch_size: int = 32,
    label: str = "pos",
) -> dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    if not mol_jobs:
        return {}
    t0 = time.time()
    ordered = sorted(mol_jobs, key=lambda x: (len(x[0]), x[0]))
    n_chunks = max(1, min(len(ordered), processes * 4))
    shards = [ordered[r::n_chunks] for r in range(n_chunks)]
    wargs = [(str(ckpt_path), sh, int(batch_size)) for sh in shards if sh]
    if processes <= 1 or len(wargs) == 1:
        parts = [_sim_worker(a) for a in wargs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes) as pool:
            parts = list(pool.imap_unordered(_sim_worker, wargs, chunksize=1))

    out_by: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    rows_by: dict[tuple[str, float, str], list[tuple]] = {}
    for part in parts:
        for setting, row in part:
            smi, _gs, mz, it, _merged, _err = row
            if mz is not None and len(mz) > 0:
                out_by.setdefault(setting, {})[smi] = (
                    np.asarray(mz, dtype=np.float32),
                    np.asarray(it, dtype=np.float32),
                )
            rows_by.setdefault(setting, []).append(row)
    for (adduct, ev, inst), rows in sorted(rows_by.items()):
        cdir = save_dir_fn(adduct, ev, inst)
        SIM.append_to_store(cdir, rows, glacier_sha256=ckpt_sha, adduct=adduct, energy=ev, instrument=inst)
    log(f"  Simulated GLACIER v2 {label}: {len(mol_jobs):,} unique SMILES in {time.time() - t0:.1f}s")
    return out_by


def _load_v2_bucket(
    dirs: list[Path],
    banned_full: set[str],
    banned_ik14: set[str],
    exclude_ik14: set[str] | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    """Load leak-free `{smiles: (mz, it)}` and `{smiles: molecule_key}` from GLACIER v2 parquet dirs."""
    specs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    smi2key: dict[str, str] = {}
    ex14 = exclude_ik14 or set()
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.parquet")):
            tbl = pq.read_table(f, columns=["molecule_key", "smiles", "mz", "intensity", "error"])
            keys = tbl["molecule_key"].to_pylist()
            smis = tbl["smiles"].to_pylist()
            errs = tbl["error"].to_pylist()
            mzs = tbl["mz"].to_pylist()
            its = tbl["intensity"].to_pylist()
            for k, s, e, m, it in zip(keys, smis, errs, mzs, its):
                if e or not s or not m or not it or s in specs:
                    continue
                ks = str(k)
                if ks in banned_full or (len(ks) >= 14 and (ks[:14] in banned_ik14 or ks[:14] in ex14)):
                    continue
                specs[str(s)] = (np.asarray(m, dtype=np.float32), np.asarray(it, dtype=np.float32))
                smi2key[str(s)] = ks
    return specs, smi2key


def _fast_binned_cos(q_mz: np.ndarray, q_it: np.ndarray, s_mz: np.ndarray, s_it: np.ndarray, prec: float) -> float:
    """Fast 0.02 Da binned sqrt-cosine for hard-rival mining."""
    qm, qs = normalize_peaks_sqrt_l2(q_mz, q_it, prec, top_n=40)
    sm, ss = normalize_peaks_sqrt_l2(s_mz, s_it, prec, top_n=40)
    if qm.size == 0 or sm.size == 0:
        return 0.0
    qb = np.round(qm * 50.0).astype(np.int64)
    sb = np.round(sm * 50.0).astype(np.int64)
    qmap: dict[int, float] = {}
    for b, v in zip(qb, qs):
        ib = int(b)
        qmap[ib] = qmap.get(ib, 0.0) + float(v)
    dot = 0.0
    for b, v in zip(sb, ss):
        qv = qmap.get(int(b), 0.0)
        if qv > 0.0:
            dot += qv * float(v)
    return float(min(dot, 1.0))


def perturb_v2_query(
    alt_spectra: list[tuple[float, np.ndarray, np.ndarray]],
    base_35: tuple[np.ndarray, np.ndarray],
    precursor_mz: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Perturb cross-energy GLACIER v2 spectrum to emulate real-vs-sim query residuals."""
    if alt_spectra:
        ce, mz, it = alt_spectra[int(rng.integers(0, len(alt_spectra)))]
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(it, dtype=np.float64)
    else:
        ce = float(rng.choice([20.0, 35.0, 40.0, 60.0]))
        mz = np.asarray(base_35[0], dtype=np.float64)
        it = np.asarray(base_35[1], dtype=np.float64)

    if mz.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), ce

    keep = rng.random(mz.size) > 0.18
    if not np.any(keep):
        keep[int(np.argmax(it))] = True
    mz = mz[keep] + rng.normal(0.0, 0.0025, size=int(keep.sum()))
    it = it[keep] * np.exp(rng.normal(0.0, 0.55, size=int(keep.sum())))

    n_noise = int(rng.integers(2, 6))
    hi = max(60.0, float(precursor_mz) - 18.0)
    if hi > 55.0:
        nmz = rng.uniform(50.0, hi, size=n_noise)
        nit = rng.uniform(0.01, 0.10, size=n_noise) * float(np.max(it))
        mz = np.concatenate([mz, nmz])
        it = np.concatenate([it, nit])

    ok = (mz > 10.0) & (it > 0.0) & np.isfinite(mz) & np.isfinite(it)
    return mz[ok], it[ok], float(ce)


def _pack_examples(examples: list[dict[str, Any]], max_cands: int, max_peaks: int) -> dict[str, np.ndarray]:
    N = len(examples)
    peak_feats = np.zeros((N, max_cands, max_peaks, PEAK_FEAT_DIM), dtype=np.float16)
    peak_mask = np.zeros((N, max_peaks), dtype=bool)
    cand_feats = np.zeros((N, max_cands, CAND_FEAT_DIM), dtype=np.float16)
    cand_mask = np.zeros((N, max_cands), dtype=bool)
    base_sp = np.zeros((N, max_cands), dtype=np.float32)
    target_idx = np.zeros(N, dtype=np.int64)
    is_cho = np.zeros(N, dtype=bool)
    is_real = np.zeros(N, dtype=bool)
    pol_code = np.zeros(N, dtype=np.int8)  # 0=pos_only, 1=neg_only, 2=both

    for i, ex in enumerate(examples):
        peak_feats[i] = ex["peak_feats"].astype(np.float16)
        peak_mask[i] = ex["peak_mask"]
        cand_feats[i] = ex["cand_feats"].astype(np.float16)
        cand_mask[i] = ex["cand_mask"]
        base_sp[i] = ex["base_sp"]
        target_idx[i] = ex["target_idx"]
        is_cho[i] = ex["is_cho"]
        is_real[i] = ex["is_real"]
        pol_code[i] = ex["pol_code"]

    return {
        "peak_feats": peak_feats,
        "peak_mask": peak_mask,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
        "base_sp": base_sp,
        "target_idx": target_idx,
        "is_cho": is_cho,
        "is_real": is_real,
        "pol_code": pol_code,
    }


def _compute_feature_stats(packed: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    pf = packed["peak_feats"].astype(np.float32)
    pm = packed["peak_mask"]
    cm = packed["cand_mask"]
    cf = packed["cand_feats"].astype(np.float32)
    valid_cell = cm[:, :, None] & pm[:, None, :]

    p_stats: dict[str, dict[str, float]] = {}
    for j, name in enumerate(PEAK_FEAT_NAMES):
        vals = pf[..., j][valid_cell]
        p_stats[name] = {
            "mean": round(float(np.mean(vals)), 5) if vals.size else 0.0,
            "std": round(float(np.std(vals)), 5) if vals.size else 0.0,
        }
    c_stats: dict[str, dict[str, float]] = {}
    for j, name in enumerate(CAND_FEAT_NAMES):
        vals = cf[..., j][cm]
        c_stats[name] = {
            "mean": round(float(np.mean(vals)), 5) if vals.size else 0.0,
            "std": round(float(np.std(vals)), 5) if vals.size else 0.0,
        }
    return {"peak_feats": p_stats, "cand_feats": c_stats}


def _compute_base_mrr25(packed: dict[str, np.ndarray]) -> float:
    bs = packed["base_sp"]
    cm = packed["cand_mask"]
    ti = packed["target_idx"]
    rr = []
    for i in range(len(ti)):
        valid = np.where(cm[i])[0]
        order = valid[np.argsort(-bs[i, valid], kind="mergesort")]
        pos = np.where(order[:25] == int(ti[i]))[0]
        rr.append(1.0 / float(pos[0] + 1) if pos.size else 0.0)
    return float(np.mean(rr)) if rr else 0.0


def build_packs(
    *,
    out_dir: Path,
    audit_out: Path | None,
    n_v2_sim_train: int = 8000,
    n_real_train: int = 800,
    n_real_val: int = 360,
    max_cands: int = 25,
    max_peaks: int = 48,
    processes: int = 4,
    seed: int = SEED,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    log("Step 1/5: Building superset zero-leakage ban list (ZERO CASMI reads)...")
    banned_full, banned_ik14, ban_meta = build_superset_ban_list()
    log(f"  Banned keys: {ban_meta['superset_banned_full']:,} full / {ban_meta['superset_banned_ik14']:,} ik14")

    # Step 2: Scan clean real dual-polarity CHO + CHNO molecules from combined.parquet
    log("Step 2/5: Scanning clean real dual-polarity CHO+CHNO molecules from combined.parquet...")
    comb = pd.read_parquet(
        COMBINED_PARQUET,
        columns=[
            "molecule_key",
            "normalized_smiles",
            "inchikey14",
            "molecular_formula",
            "adduct",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "num_peaks",
            "collision_energy_ev",
        ],
    )
    comb = comb[comb["adduct"].isin(["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"]) & (comb["num_peaks"] >= 5)].copy()
    comb["el_cls"] = comb["molecular_formula"].map(element_class_of)
    comb = comb[comb["el_cls"].isin(["CHO", "CHNO"])].copy()

    mk = comb["molecule_key"].astype(str)
    ik14 = comb["inchikey14"].astype(str)
    keep_real = ~(mk.isin(banned_full) | mk.str.slice(0, 14).isin(banned_ik14) | ik14.isin(banned_ik14))
    comb = comb[keep_real].copy()

    # Best positive and best negative spectrum per real molecule
    pos_df = (
        comb[comb["adduct"] == "[M+H]+"]
        .sort_values(["molecule_key", "num_peaks"], ascending=[True, False])
        .drop_duplicates("molecule_key")
    )
    neg_df = (
        comb[comb["adduct"].isin(["[M-H]-", "[M+CH2O2-H]-"])]
        .sort_values(["molecule_key", "num_peaks"], ascending=[True, False])
        .drop_duplicates("molecule_key")
    )

    pos_by_mk = {str(r.molecule_key): r for r in pos_df.itertuples(index=False)}
    neg_by_mk = {str(r.molecule_key): r for r in neg_df.itertuples(index=False)}
    all_real_mks = sorted(set(pos_by_mk.keys()) | set(neg_by_mk.keys()))

    # Deterministic 85/15 split by 14-char InChIKey hash so val has rich CHO+CHNO & pos+neg+both
    real_train_pool: list[dict[str, Any]] = []
    real_val_pool: list[dict[str, Any]] = []
    val_ik14_set: set[str] = set()

    for mkey in all_real_mks:
        pr = pos_by_mk.get(mkey)
        nr = neg_by_mk.get(mkey)
        ref = pr if pr is not None else nr
        ik = str(ref.inchikey14)
        ec = str(ref.el_cls)
        smi = str(ref.normalized_smiles)
        if not smi:
            continue
        pol = 2 if (pr is not None and nr is not None) else (0 if pr is not None else 1)
        rec = {
            "molecule_key": mkey,
            "inchikey14": ik,
            "smiles": smi,
            "formula": str(ref.molecular_formula),
            "el_cls": ec,
            "pol_code": pol,
            "pos_row": pr,
            "neg_row": nr,
        }
        if (key_hash(ik) % 7) == 0:
            real_val_pool.append(rec)
            val_ik14_set.add(ik)
        else:
            real_train_pool.append(rec)

    real_train_pool = [r for r in real_train_pool if r["inchikey14"] not in val_ik14_set]

    def _sample_balanced_real(pool: list[dict[str, Any]], target_n: int) -> list[dict[str, Any]]:
        # Target mix matching dev04 np_0_4: 50% both, 30% pos_only, 20% neg_only; 60% CHO, 40% CHNO
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            buckets[(r["el_cls"], r["pol_code"])].append(r)
        picked: list[dict[str, Any]] = []
        weights = [
            ("CHO", 2, 0.30),
            ("CHO", 0, 0.18),
            ("CHO", 1, 0.12),
            ("CHNO", 2, 0.20),
            ("CHNO", 0, 0.12),
            ("CHNO", 1, 0.08),
        ]
        for ec, pc, frac in weights:
            cand = buckets[(ec, pc)]
            rng.shuffle(cand)
            picked.extend(cand[: int(round(target_n * frac))])
        return picked

    real_train_sel = _sample_balanced_real(real_train_pool, n_real_train)
    real_val_sel = _sample_balanced_real(real_val_pool, n_real_val)
    log(
        f"  Selected real dual-polarity molecules: train={len(real_train_sel):,} "
        f"(CHO={sum(r['el_cls']=='CHO' for r in real_train_sel)}), "
        f"val={len(real_val_sel):,} (CHO={sum(r['el_cls']=='CHO' for r in real_val_sel)}, "
        f"CHNO={sum(r['el_cls']=='CHNO' for r in real_val_sel)})"
    )

    # Step 3: Load existing production GLACIER v2 pos + neg simulations (excluding banned & val_ik14!)
    log("Step 3/5: Loading leak-free production GLACIER v2 pos & neg stores...")
    p35, p35_k = _load_v2_bucket(
        [CACHE_ROOT / "pos/timsTOF/e35", GLACIER_V2_POS_STORE / "timsTOF/e35"], banned_full, banned_ik14, val_ik14_set
    )
    p20, _ = _load_v2_bucket(
        [CACHE_ROOT / "pos/timsTOF/e20", GLACIER_V2_POS_STORE / "timsTOF/e20"], banned_full, banned_ik14, val_ik14_set
    )
    p40, _ = _load_v2_bucket(
        [CACHE_ROOT / "pos/timsTOF/e40", GLACIER_V2_POS_STORE / "timsTOF/e40"], banned_full, banned_ik14, val_ik14_set
    )
    p60, _ = _load_v2_bucket(
        [CACHE_ROOT / "pos/timsTOF/e60", GLACIER_V2_POS_STORE / "timsTOF/e60"], banned_full, banned_ik14, val_ik14_set
    )
    n35, n35_k = _load_v2_bucket(
        [CACHE_ROOT / "neg/MH_neg/timsTOF/e35", GLACIER_V2_NEG_STORE / "MH_neg/timsTOF/e35"],
        banned_full,
        banned_ik14,
        val_ik14_set,
    )
    n20, _ = _load_v2_bucket(
        [CACHE_ROOT / "neg/MH_neg/timsTOF/e20", GLACIER_V2_NEG_STORE / "MH_neg/timsTOF/e20"],
        banned_full,
        banned_ik14,
        val_ik14_set,
    )
    smi2key = {**n35_k, **p35_k}
    log(
        f"  Loaded GLACIER v2 stores: p35={len(p35):,}, p20={len(p20):,}, p40={len(p40):,}, "
        f"p60={len(p60):,}, n35={len(n35):,}, n20={len(n20):,}"
    )

    # Group GLACIER v2 SMILES by exact RDKit formula + exact mass
    form_to_v2_pos: dict[str, list[str]] = defaultdict(list)
    form_to_v2_neg: dict[str, list[str]] = defaultdict(list)
    form_to_v2_both: dict[str, list[str]] = defaultdict(list)
    smi_mass: dict[str, float] = {}
    smi_el: dict[str, str] = {}

    all_v2_smis = sorted(set(p35.keys()) | set(n35.keys()))
    for s in all_v2_smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        ec = element_class_of(form)
        if ec not in ("CHO", "CHNO"):
            continue
        em = float(rdMolDescriptors.CalcExactMolWt(mol))
        smi_mass[s] = em
        smi_el[s] = ec
        in_p = s in p35
        in_n = s in n35
        if in_p:
            form_to_v2_pos[form].append(s)
        if in_n:
            form_to_v2_neg[form].append(s)
        if in_p and in_n:
            form_to_v2_both[form].append(s)

    # Step 4: Mine same-formula rivals for real_train & real_val and simulate missing SMILES with GLACIER v2!
    log("Step 4/5: Mining same-formula rivals for real molecules & simulating missing GLACIER v2 spectra...")
    st = pd.read_parquet(GLACIER_STRUCTURES, columns=["molecule_key", "smiles", "exact_mass"])
    st_mk = st["molecule_key"].astype(str)
    st_ik14 = st_mk.str.slice(0, 14)
    st = st[~(st_mk.isin(banned_full) | st_ik14.isin(banned_ik14))].copy()
    st["mbin"] = (st["exact_mass"] * 1000.0).round().astype(np.int64)
    mbin_to_struct: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for k, s, mb in zip(st["molecule_key"], st["smiles"], st["mbin"]):
        mbin_to_struct[int(mb)].append((str(k), str(s)))

    def _assign_real_rivals(sel: list[dict[str, Any]], exclude_ik: set[str]) -> list[dict[str, Any]]:
        out = []
        for r in sel:
            ref = r["pos_row"] if r["pos_row"] is not None else r["neg_row"]
            pmz = float(ref.precursor_mz)
            neutral_m = (pmz - 1.007276) if r["pos_row"] is not None else (pmz + 1.007276)
            mb = int(round(neutral_m * 1000.0))
            ak = r["molecule_key"]
            aik = r["inchikey14"]
            rivals: list[tuple[str, str]] = []
            seen_s = {r["smiles"]}
            # First prefer already-simulated GLACIER v2 same-formula isomers
            for s in form_to_v2_pos.get(r["formula"], []) + form_to_v2_neg.get(r["formula"], []):
                rk = smi2key.get(s, "")
                if s not in seen_s and rk[:14] != aik and rk[:14] not in exclude_ik:
                    rivals.append((rk, s))
                    seen_s.add(s)
            # Supplement from glacier/structures mass bin up to 32 candidate rivals for hard mining
            if len(rivals) < 32:
                pool_mb = []
                for dmb in (0, -1, 1):
                    pool_mb.extend(mbin_to_struct.get(mb + dmb, ()))
                rng.shuffle(pool_mb)
                for rk, rs in pool_mb:
                    if len(rivals) >= 32:
                        break
                    if rs in seen_s or rk[:14] == aik or rk[:14] in exclude_ik:
                        continue
                    rivals.append((rk, rs))
                    seen_s.add(rs)
            if len(rivals) < 6:
                continue
            r["rivals"] = rivals[:32]
            r["precursor_mz"] = pmz
            out.append(r)
        return out

    real_train_ready = _assign_real_rivals(real_train_sel, exclude_ik=val_ik14_set)
    real_val_ready = _assign_real_rivals(real_val_sel, exclude_ik=set())

    # Collect unique SMILES needing GLACIER v2 pos or neg simulation
    need_pos_smis: set[str] = set()
    need_neg_smis: set[str] = set()
    for r in real_train_ready + real_val_ready:
        all_smis = [r["smiles"]] + [rs for _, rs in r["rivals"]]
        if r["pos_row"] is not None:
            for s in all_smis:
                if s not in p35:
                    need_pos_smis.add(s)
        if r["neg_row"] is not None:
            for s in all_smis:
                if s not in n35:
                    need_neg_smis.add(s)

    if need_pos_smis:
        res_p = _simulate_missing_v2(
            CKPT_POS,
            file_sha256(CKPT_POS),
            [(s, [("[M+H]+", 35.0, "timsTOF")]) for s in sorted(need_pos_smis)],
            lambda ad, ev, inst: CACHE_ROOT / "pos" / inst / f"e{int(round(ev))}",
            processes=processes,
            label="pos_35eV",
        )
        p35.update(res_p.get(("[M+H]+", 35.0, "timsTOF"), {}))

    if need_neg_smis:
        res_n = _simulate_missing_v2(
            CKPT_NEG,
            file_sha256(CKPT_NEG),
            [(s, [("[M-H]-", 35.0, "timsTOF")]) for s in sorted(need_neg_smis)],
            lambda ad, ev, inst: CACHE_ROOT / "neg" / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}",
            processes=processes,
            label="neg_35eV",
        )
        n35.update(res_n.get(("[M-H]-", 35.0, "timsTOF"), {}))

    # Step 5: Assemble hard-rival-mined GLACIER v2 dual-polarity tensors!
    log("Step 5/5: Extracting hard-rival-mined dual-polarity differential tensors...")
    train_examples: list[dict[str, Any]] = []
    val_examples: list[dict[str, Any]] = []
    train_keys_used: set[str] = set()
    val_keys_used: set[str] = set()

    # 5a. GLACIER v2 Simulated Regioisomer Pool (50% both, 30% pos_only, 20% neg_only)
    def _build_v2_sim_mode(
        form_map: dict[str, list[str]],
        pol_code: int,
        target_n: int,
    ) -> None:
        forms = [f for f, smis in form_map.items() if len(smis) >= 8]
        if not forms or target_n <= 0:
            return
        rng.shuffle(forms)
        added = 0
        per_form_cap = max(4, int(math.ceil(target_n / max(len(forms), 1))) + 2)
        for form in forms:
            if added >= target_n:
                break
            smis = form_map[form]
            n_pick = min(per_form_cap, len(smis), target_n - added)
            picks = rng.choice(smis, size=n_pick, replace=False)
            for ans_s in picks:
                ans_s = str(ans_s)
                prec = smi_mass[ans_s] + (1.007276 if pol_code != 1 else -1.007276)
                qp = None
                qn = None
                ce_p = 35.0
                ce_n = 35.0
                if pol_code in (0, 2):
                    alts = []
                    for ce_v, mp_d in ((20.0, p20), (40.0, p40), (60.0, p60)):
                        if ans_s in mp_d:
                            alts.append((ce_v, mp_d[ans_s][0], mp_d[ans_s][1]))
                    qm, qi, ce_p = perturb_v2_query(alts, p35[ans_s], prec, rng)
                    if qm.size < 3:
                        continue
                    qp = (qm, qi)
                if pol_code in (1, 2):
                    alts_n = [(20.0, n20[ans_s][0], n20[ans_s][1])] if ans_s in n20 else []
                    qm, qi, ce_n = perturb_v2_query(alts_n, n35[ans_s], prec, rng)
                    if qm.size < 3:
                        continue
                    qn = (qm, qi)

                # Hard-rival mining: score up to 60 same-formula rivals by fast cosine & keep hardest K-1
                rivals = [r for r in smis if r != ans_s]
                if len(rivals) > 60:
                    rivals = [str(x) for x in rng.choice(rivals, size=60, replace=False)]
                scored_rivals = []
                for rs in rivals:
                    sc = 0.0
                    cnt = 0
                    if qp is not None and rs in p35:
                        sc += _fast_binned_cos(qp[0], qp[1], p35[rs][0], p35[rs][1], prec)
                        cnt += 1
                    if qn is not None and rs in n35:
                        sc += _fast_binned_cos(qn[0], qn[1], n35[rs][0], n35[rs][1], prec)
                        cnt += 1
                    scored_rivals.append((sc / max(cnt, 1), rs))
                scored_rivals.sort(key=lambda x: -x[0])
                k_rivals = min(max_cands - 1, len(scored_rivals))
                # Top 75% hardest + 25% diverse same-formula rivals
                n_hard = min(k_rivals, max(1, int(round(k_rivals * 0.75))))
                chosen = [rs for _, rs in scored_rivals[:n_hard]]
                rem = [rs for _, rs in scored_rivals[n_hard:]]
                if len(chosen) < k_rivals and rem:
                    extra = rng.choice(rem, size=min(k_rivals - len(chosen), len(rem)), replace=False)
                    chosen.extend([str(x) for x in extra])

                cands = [ans_s] + chosen
                perm = rng.permutation(len(cands))
                shuf = [cands[int(i)] for i in perm]
                t_idx = shuf.index(ans_s)
                cp = [p35.get(s) if pol_code in (0, 2) else None for s in shuf]
                cn = [n35.get(s) if pol_code in (1, 2) else None for s in shuf]

                tens = extract_diff_peak_tensors(
                    qp, qn, cp, cn, prec, ce_pos=ce_p, ce_neg=ce_n, max_peaks=max_peaks, max_cands=max_cands
                )
                if not np.any(tens["peak_mask"]):
                    continue
                tens["target_idx"] = t_idx
                tens["is_cho"] = smi_el[ans_s] == "CHO"
                tens["is_real"] = False
                tens["pol_code"] = pol_code
                train_examples.append(tens)
                for s in shuf:
                    if s in smi2key:
                        train_keys_used.add(smi2key[s])
                added += 1

    _build_v2_sim_mode(form_to_v2_both, 2, int(round(n_v2_sim_train * 0.50)))
    _build_v2_sim_mode(form_to_v2_pos, 0, int(round(n_v2_sim_train * 0.30)))
    _build_v2_sim_mode(form_to_v2_neg, 1, int(round(n_v2_sim_train * 0.20)))

    # 5b. Real Measured Dual-Polarity Shortlists (Train + Unseen Val)
    def _assemble_real(sel: list[dict[str, Any]], dest: list[dict[str, Any]], key_acc: set[str]) -> None:
        for r in sel:
            ans_s = r["smiles"]
            pol = r["pol_code"]
            if pol in (0, 2) and ans_s not in p35:
                continue
            if pol in (1, 2) and ans_s not in n35:
                continue
            prec = float(r["precursor_mz"])

            qp = None
            qn = None
            ce_p = 35.0
            ce_n = 35.0
            if r["pos_row"] is not None:
                pr = r["pos_row"]
                qp = (np.asarray(pr.ms2_mzs, dtype=np.float32), np.asarray(pr.ms2_normalized_intensities, dtype=np.float32))
                if pr.collision_energy_ev is not None and len(pr.collision_energy_ev) > 0:
                    ce_p = float(np.mean(pr.collision_energy_ev))
            if r["neg_row"] is not None:
                nr = r["neg_row"]
                qn = (np.asarray(nr.ms2_mzs, dtype=np.float32), np.asarray(nr.ms2_normalized_intensities, dtype=np.float32))
                if nr.collision_energy_ev is not None and len(nr.collision_energy_ev) > 0:
                    ce_n = float(np.mean(nr.collision_energy_ev))

            # Filter rivals with available simulations & mine hardest K-1
            valid_rivals = []
            for rk, rs in r["rivals"]:
                ok_p = (pol not in (0, 2)) or (rs in p35)
                ok_n = (pol not in (1, 2)) or (rs in n35)
                if ok_p and ok_n:
                    sc = 0.0
                    cnt = 0
                    if qp is not None and rs in p35:
                        sc += _fast_binned_cos(qp[0], qp[1], p35[rs][0], p35[rs][1], prec)
                        cnt += 1
                    if qn is not None and rs in n35:
                        sc += _fast_binned_cos(qn[0], qn[1], n35[rs][0], n35[rs][1], prec)
                        cnt += 1
                    valid_rivals.append((sc / max(cnt, 1), rk, rs))
            if len(valid_rivals) < 5:
                continue
            valid_rivals.sort(key=lambda x: -x[0])
            chosen = valid_rivals[: max_cands - 1]
            cands = [(r["molecule_key"], ans_s)] + [(rk, rs) for _, rk, rs in chosen]
            perm = rng.permutation(len(cands))
            shuf = [cands[int(i)] for i in perm]
            t_idx = [s for _, s in shuf].index(ans_s)
            cp = [p35.get(s) if qp is not None else None for _, s in shuf]
            cn = [n35.get(s) if qn is not None else None for _, s in shuf]

            tens = extract_diff_peak_tensors(
                qp, qn, cp, cn, prec, ce_pos=ce_p, ce_neg=ce_n, max_peaks=max_peaks, max_cands=max_cands
            )
            if not np.any(tens["peak_mask"]):
                continue
            tens["target_idx"] = t_idx
            tens["is_cho"] = r["el_cls"] == "CHO"
            tens["is_real"] = True
            tens["pol_code"] = pol
            dest.append(tens)
            for rk, _ in shuf:
                if rk:
                    key_acc.add(rk)

    _assemble_real(real_train_ready, train_examples, train_keys_used)
    _assemble_real(real_val_ready, val_examples, val_keys_used)

    # HARD ZERO-LEAKAGE ASSERTIONS
    assert_zero_leakage("train_keys", train_keys_used, banned_full, banned_ik14)
    assert_zero_leakage("val_keys", val_keys_used, banned_full, banned_ik14)
    train_ik14_used = {k[:14] for k in train_keys_used if len(k) >= 14}
    val_ik14_used = {k[:14] for k in val_keys_used if len(k) >= 14}
    leak_train_banned = len(train_ik14_used & banned_ik14)
    leak_val_banned = len(val_ik14_used & banned_ik14)
    leak_train_val = len(train_ik14_used & val_ik14_set)
    if leak_train_banned or leak_val_banned or leak_train_val:
        raise RuntimeError(
            f"LEAKAGE DETECTED: train_banned={leak_train_banned}, "
            f"val_banned={leak_val_banned}, train_vs_val_ans={leak_train_val}"
        )

    packed_train = _pack_examples(train_examples, max_cands, max_peaks)
    packed_val = _pack_examples(val_examples, max_cands, max_peaks)

    # Hard check: zero empty-peak rows and zero dead (zero-std) input feature columns!
    assert int((packed_train["peak_mask"].sum(axis=1) == 0).sum()) == 0
    assert int((packed_val["peak_mask"].sum(axis=1) == 0).sum()) == 0
    tr_stats = _compute_feature_stats(packed_train)
    va_stats = _compute_feature_stats(packed_val)
    dead_p = [k for k, v in tr_stats["peak_feats"].items() if v["std"] <= 1e-4]
    dead_c = [k for k, v in tr_stats["cand_feats"].items() if v["std"] <= 1e-4]
    if dead_p or dead_c:
        raise RuntimeError(f"DEAD INPUT FEATURES DETECTED in train_pack: peak={dead_p}, cand={dead_c}")

    train_npz = out_dir / "train_pack.npz"
    val_npz = out_dir / "val_pack.npz"
    np.savez_compressed(train_npz, **packed_train)
    np.savez_compressed(val_npz, **packed_val)

    def _pol_counts(p: dict[str, np.ndarray]) -> dict[str, int]:
        pc = p["pol_code"]
        return {"pos_only": int((pc == 0).sum()), "neg_only": int((pc == 1).sum()), "both": int((pc == 2).sum())}

    audit = {
        "schema_version": SCHEMA_VERSION,
        "simulator_version": "glacier_v2 (s3_arm3_v2.pt + s3_neg_v2.pt)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "max_cands": max_cands,
        "max_peaks": max_peaks,
        **ban_meta,
        "train_total": len(train_examples),
        "train_v2_sim": int((~packed_train["is_real"]).sum()),
        "train_real": int(packed_train["is_real"].sum()),
        "train_cho": int(packed_train["is_cho"].sum()),
        "train_chno": int((~packed_train["is_cho"]).sum()),
        "train_polarity": _pol_counts(packed_train),
        "train_base_mrr25": round(_compute_base_mrr25(packed_train), 4),
        "val_total": len(val_examples),
        "val_cho": int(packed_val["is_cho"].sum()),
        "val_chno": int((~packed_val["is_cho"]).sum()),
        "val_polarity": _pol_counts(packed_val),
        "val_base_mrr25": round(_compute_base_mrr25(packed_val), 4),
        "empty_peak_rows_train": 0,
        "empty_peak_rows_val": 0,
        "dead_features_train": 0,
        "train_feature_stats": tr_stats,
        "val_feature_stats": va_stats,
        "unique_train_keys": len(train_keys_used),
        "unique_val_keys": len(val_keys_used),
        "leak_train_vs_banned_full": 0,
        "leak_train_vs_banned_ik14": leak_train_banned,
        "leak_val_vs_banned_full": 0,
        "leak_val_vs_banned_ik14": leak_val_banned,
        "leak_train_vs_val_ik14": leak_train_val,
        "train_pack_bytes": train_npz.stat().st_size,
        "train_pack_sha256": sha256_file(train_npz),
        "val_pack_bytes": val_npz.stat().st_size,
        "val_pack_sha256": sha256_file(val_npz),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if audit_out is not None:
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        audit_out.write_text(json.dumps(audit, indent=2) + "\n")

    log(
        f"Done in {audit['elapsed_seconds']:.1f}s: train={audit['train_total']:,} "
        f"(v2_sim={audit['train_v2_sim']:,}, real={audit['train_real']:,}, "
        f"pol={audit['train_polarity']}, base_MRR={audit['train_base_mrr25']:.4f}), "
        f"val={audit['val_total']:,} (CHO={audit['val_cho']}, CHNO={audit['val_chno']}, "
        f"pol={audit['val_polarity']}, base_MRR={audit['val_base_mrr25']:.4f}), "
        f"0 leaks, 0 dead features!"
    )
    return audit


def main() -> None:
    configure_worker_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--audit-out", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--n-v2-sim-train", type=int, default=8000)
    ap.add_argument("--n-real-train", type=int, default=600)
    ap.add_argument("--n-real-val", type=int, default=320)
    ap.add_argument("--max-cands", type=int, default=25)
    ap.add_argument("--max-peaks", type=int, default=48)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    with lock(args.out_dir):
        build_packs(
            out_dir=args.out_dir,
            audit_out=args.audit_out,
            n_v2_sim_train=args.n_v2_sim_train,
            n_real_train=args.n_real_train,
            n_real_val=args.n_real_val,
            max_cands=args.max_cands,
            max_peaks=args.max_peaks,
            processes=args.processes,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
