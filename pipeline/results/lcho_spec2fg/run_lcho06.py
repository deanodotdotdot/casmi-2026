"""LCHO-06 end-to-end experiment runner (0-CU local CPU, zero CASMI reads).

Steps:
  1. Build leak-free CHO (<= 400 Da) corpus from `combined.parquet` + `metasci_clean.parquet`,
     excluding `collect_banned_keys()` (15,330 keys) with RDKit `IK14` double-check (`0` leaks,
     `casmi_files_read == 0`), capping `enveda-180` share at `<= 25%`, and balancing up to
     `max_per_ik14` diverse spectra per `IK14` so 100% of unique non-banned CHO `IK14`s are covered.
  2. Extract frozen `ranker_v2_v2_B_best_ema.pt` CPU bfloat16 spectrum embeddings (`1024-d`,
     cached in worktree `build/lcho_spec2fg/`) and 75 explicit MS2 features + 24 stereo-stripped
     CHO motif labels.
  3. Run 5-fold `IK14`-disjoint CV to obtain unbiased OOF logits for all 24 motifs (50/50 blend of
     L2-LogisticRegression on `B_ema` + shallow HGBC on 75 MS2 features), fit Platt calibration
     `(a_k, b_k)`, compare `mean_logit` vs `mean_prob` molecule-level pooling, and compute
     reliability weights `alpha_k = max(0, 2 * AUROC_k - 1)^2`.
  4. Refit all 24 production models on 100% of the leak-free corpus, export pure-NumPy JSON
     (`spec2fg_bank.json`), and verify `< 1e-12` parity against sklearn.
  5. Score `dev04` light-CHO (`<= 350.0 Da`) shortlisted candidate groups (`size >= 2`), mean-center
     within `(molecule_id, formula_key)`, and fit `w_lcho >= 0` strictly via 5-fold nested OOF CLL
     on `np_0_4` with `0.0%` prior shrinkage on top of `wave_d_s4_t1a_v2_t1c`.
  6. Save aligned 396,292-row zstd `oof_scores.parquet`, run 10,000-rep paired bootstrap across all
     11 slices (`noref`, `twins`, `nolib`), 5-seed null control, fixed-weight sensitivity ablation,
     pooling-mode check, and secondary `> 350 Da` heavy-CHO diagnostic.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula.rules import mass_of, parse_formula
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank import lcho_spec2fg as S2F
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.featurise import query_batch
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT / "lcho_spec2fg"
B_EMA_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"


# ---------------------------------------------------------------------------
# Parallel RDKit helpers (IK14 double-check & 24 stereo-stripped motifs)
# ---------------------------------------------------------------------------

def _rdkit_ik14_and_motifs_chunk(smiles_list: list[str]) -> list[tuple[str, np.ndarray | None]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, np.ndarray | None]] = []
    for s in smiles_list:
        if not isinstance(s, str) or not s.strip():
            out.append(("", None))
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(("", None))
            continue
        try:
            ik = MolToInchiKey(m)
            ik14 = ik[:14] if ik else ""
        except Exception:
            ik14 = ""
        vec = S2F.extract_motifs_from_smiles(s)
        out.append((ik14, vec))
    return out


def compute_ik14_and_motifs_map(
    smiles_list: list[str], n_workers: int = 4
) -> dict[str, tuple[str, np.ndarray | None]]:
    uniq = sorted({str(s) for s in smiles_list if isinstance(s, str) and s.strip()})
    if not uniq:
        return {}
    if n_workers <= 1 or len(uniq) < 256:
        return dict(zip(uniq, _rdkit_ik14_and_motifs_chunk(uniq)))
    chunk_size = max(128, (len(uniq) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)]
    out: dict[str, tuple[str, np.ndarray | None]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=mp_worker_initializer) as ex:
        for ch, res in zip(chunks, ex.map(_rdkit_ik14_and_motifs_chunk, chunks)):
            for s, val in zip(ch, res):
                out[s] = val
    return out


# ---------------------------------------------------------------------------
# 1. Leak-Free CHO <= 400 Da Corpus Builder
# ---------------------------------------------------------------------------

def load_leak_free_cho_corpus(
    banned_keys: set[str],
    *,
    max_mass: float = 400.0,
    max_per_ik14: int = 3,
    max_e180_share: float = 0.25,
    n_workers: int = 4,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Build leak-free CHO <= 400 Da spectrum table + `(N, 24)` motif labels."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecular_formula",
        "instrument_class",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    comb = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols).to_pandas()
    ms_p = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    ms = pq.read_table(ms_p, columns=cols).to_pandas()
    df = pd.concat([comb, ms], ignore_index=True)
    n_raw_total = len(df)

    # Filter CHO <= max_mass
    df["elem"] = df["molecular_formula"].map(DC.element_class_of)
    df = df.loc[df["elem"] == "CHO"].copy()
    uniq_f = df["molecular_formula"].dropna().unique()
    f_mass: dict[str, float] = {}
    for f in uniq_f:
        c = parse_formula(str(f))
        if c is not None:
            f_mass[f] = float(mass_of(c)[0])
    df["nmass"] = df["molecular_formula"].map(f_mass)
    df = df.loc[df["nmass"].notna() & (df["nmass"] <= max_mass)].copy()

    # Basic spectrum validity
    df = df.loc[
        df["normalized_smiles"].notna()
        & (df["normalized_smiles"].astype(str).str.len() > 0)
        & df["precursor_mz"].notna()
        & (df["precursor_mz"].astype(float) > 0.0)
    ].copy()
    has_peaks = np.array([len(x) > 0 if x is not None else False for x in df["ms2_mzs"]], dtype=bool)
    df = df.loc[has_peaks].copy()

    # Table-level banned key exclusion
    df = df.loc[~df["inchikey14"].astype(str).isin(banned_keys)].copy()

    # RDKit IK14 double-check + 24 stereo-stripped motifs
    sm_map = compute_ik14_and_motifs_map(df["normalized_smiles"].astype(str).tolist(), n_workers=n_workers)
    rd_ik14 = np.array([sm_map.get(str(s), ("", None))[0] for s in df["normalized_smiles"]], dtype=object)
    valid_motif = np.array([sm_map.get(str(s), ("", None))[1] is not None for s in df["normalized_smiles"]], dtype=bool)
    not_banned_rd = np.array([bool(ik) and (ik not in banned_keys) for ik in rd_ik14], dtype=bool)
    df["rdkit_ik14"] = rd_ik14
    df = df.loc[valid_motif & not_banned_rd].copy()

    # Normalize adduct string
    df["adduct_norm"] = [norm_adduct(a) or str(a or "") for a in df["adduct"]]
    df["is_neg"] = df["adduct_norm"].str.endswith("-")
    df["is_metasci"] = df["ingest_lib"].astype(str).str.contains("metasci", case=False, na=False)
    df["is_e180"] = df["ingest_lib"].astype(str) == "enveda-180"

    # Cap e180 share at <= max_e180_share before per-IK14 balancing
    n_non_e180 = int((~df["is_e180"]).sum())
    n_e180 = int(df["is_e180"].sum())
    max_e180_rows = int(math.floor(n_non_e180 * max_e180_share / max(1e-9, 1.0 - max_e180_share)))
    if n_e180 > max_e180_rows:
        e180_idx = df.index[df["is_e180"]].to_numpy()
        keep_e180 = set(rng.choice(e180_idx, size=max_e180_rows, replace=False).tolist())
        df = df.loc[(~df["is_e180"]) | df.index.isin(keep_e180)].copy()

    # Balance per IK14: keep up to max_per_ik14 diverse spectra per IK14 (prioritizing distinct polarity/CE + metasci)
    keep_indices: list[int] = []
    # Deterministic shuffle for tie-breaking
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)
    for _, grp in df.groupby("rdkit_ik14", sort=False):
        if len(grp) <= max_per_ik14:
            keep_indices.extend(grp.index.tolist())
            continue
        # Prioritize: metasci first, then one pos + one neg if available, then distinct CEs
        chosen: list[int] = []
        used_pol: set[bool] = set()
        # Pass 1: metasci
        for idx in grp.index[grp["is_metasci"]]:
            if len(chosen) < max_per_ik14:
                chosen.append(int(idx))
                used_pol.add(bool(grp.at[idx, "is_neg"]))
        # Pass 2: cover both polarities
        for idx in grp.index:
            if len(chosen) >= max_per_ik14:
                break
            if int(idx) in chosen:
                continue
            pol = bool(grp.at[idx, "is_neg"])
            if pol not in used_pol:
                chosen.append(int(idx))
                used_pol.add(pol)
        # Pass 3: fill remaining slots
        for idx in grp.index:
            if len(chosen) >= max_per_ik14:
                break
            if int(idx) not in chosen:
                chosen.append(int(idx))
        keep_indices.extend(chosen)

    df = df.iloc[sorted(keep_indices)].reset_index(drop=True)

    # Final leak check assertion (zero tolerance)
    leaks_table = int(df["inchikey14"].astype(str).isin(banned_keys).sum())
    leaks_rdkit = int(df["rdkit_ik14"].astype(str).isin(banned_keys).sum())
    assert leaks_table == 0 and leaks_rdkit == 0, f"LEAK DETECTED: table={leaks_table}, rdkit={leaks_rdkit}"

    e180_final_share = float(df["is_e180"].mean()) if len(df) else 0.0
    assert e180_final_share <= max_e180_share + 1e-9, f"e180 share {e180_final_share:.4f} > {max_e180_share}"

    Y = np.vstack([sm_map[str(s)][1] for s in df["normalized_smiles"]]).astype(np.float32)

    stats = {
        "n_raw_total": int(n_raw_total),
        "n_corpus_spectra": int(len(df)),
        "n_unique_ik14": int(df["rdkit_ik14"].nunique()),
        "n_e180_spectra": int(df["is_e180"].sum()),
        "e180_share": round(e180_final_share, 6),
        "n_metasci_spectra": int(df["is_metasci"].sum()),
        "n_pos_spectra": int((~df["is_neg"]).sum()),
        "n_neg_spectra": int(df["is_neg"].sum()),
        "leaks_table_ik14": leaks_table,
        "leaks_rdkit_ik14": leaks_rdkit,
        "load_sec": round(time.time() - t0, 2),
    }
    return df, Y, stats


# ---------------------------------------------------------------------------
# 2. Frozen B_ema CPU Bfloat16 Spectrum Embeddings
# ---------------------------------------------------------------------------

def embed_spectra_b_ema_cpu_bf16(
    mzs: list[Any],
    its: list[Any],
    precursors: np.ndarray,
    adducts: list[str],
    instruments: list[str],
    energies: list[Any],
    *,
    threads: int = 4,
    batch_size: int = 128,
) -> np.ndarray:
    """Embed query/corpus spectra with frozen `ranker_v2_v2_B_best_ema.pt` in CPU bfloat16."""
    n = len(mzs)
    if n == 0:
        return np.zeros((0, 1024), dtype=np.float32)
    ranker = contrastive.Ranker(B_EMA_CKPT, threads=threads, device="cpu")
    out: list[np.ndarray] = []
    t0 = time.time()
    with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        for i in range(0, n, batch_size):
            s = slice(i, min(i + batch_size, n))
            b = query_batch(
                mzs[s],
                its[s],
                precursors[s],
                adducts[s],
                instruments[s],
                energies[s],
                intensity_transform=ranker.intensity_transform,
            )
            vec = ranker.model.encode_spectra(b)
            out.append(vec.float().cpu().numpy())
            if (i // batch_size) % 20 == 0 and i > 0:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                print(f"  [B_ema bf16] {i:,}/{n:,} ({rate:.1f} spec/s, elapsed {elapsed:.1f}s)", flush=True)
    emb = np.concatenate(out, axis=0).astype(np.float32)
    # Guard any non-finite rows
    bad = ~np.isfinite(emb).all(axis=1)
    if np.any(bad):
        emb[bad] = 0.0
    print(f"  [B_ema bf16] embedded {n:,} spectra in {time.time() - t0:.1f}s", flush=True)
    return emb


# ---------------------------------------------------------------------------
# 3. 5-Fold IK14-Disjoint CV + Platt Calibration + Production Bank Export
# ---------------------------------------------------------------------------

def _ik14_fold(ik14: str, n_folds: int = 5) -> int:
    return hashlib.md5(ik14.encode("utf-8")).digest()[0] % n_folds


def _fit_one_motif_models(
    E_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    lr_C: float = 0.05,
    seed: int = 42,
) -> tuple[StandardScaler, LogisticRegression, HistGradientBoostingClassifier]:
    scaler = StandardScaler().fit(E_tr)
    lr = LogisticRegression(C=lr_C, max_iter=400, solver="lbfgs")
    lr.fit(scaler.transform(E_tr), y_tr)
    hgbc = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=10,
        min_samples_leaf=40,
        l2_regularization=10.0,
        learning_rate=0.05,
        max_iter=150,
        random_state=seed,
    )
    hgbc.fit(X_tr, y_tr)
    return scaler, lr, hgbc


def train_and_export_bank(
    df: pd.DataFrame,
    E: np.ndarray,
    X_ms2: np.ndarray,
    Y: np.ndarray,
    *,
    lr_C: float = 0.05,
    blend_lr_weight: float = 0.5,
    out_json: Path,
) -> tuple[S2F.Spec2FGBank, dict[str, Any]]:
    """5-fold IK14-disjoint CV for Platt & AUROC_k, then full-corpus refit & pure-NumPy JSON export."""
    t0 = time.time()
    E = np.asarray(E, dtype=np.float64)
    n = len(df)
    ik14s = df["rdkit_ik14"].astype(str).to_numpy()
    folds = np.array([_ik14_fold(ik, 5) for ik in ik14s], dtype=np.int64)

    z_lr_oof = np.zeros((n, S2F.N_MOTIFS), dtype=np.float64)
    z_hg_oof = np.zeros((n, S2F.N_MOTIFS), dtype=np.float64)

    print("[train] Running 5-fold IK14-disjoint CV across 24 motifs...", flush=True)
    for f in range(5):
        tf = time.time()
        tr = folds != f
        va = folds == f
        # Standardize E once per fold (faster than 24x StandardScaler fits)
        scaler_f = StandardScaler().fit(E[tr])
        E_tr_s = scaler_f.transform(E[tr])
        E_va_s = scaler_f.transform(E[va])
        X_tr = X_ms2[tr]
        X_va = X_ms2[va]
        for k in range(S2F.N_MOTIFS):
            yk_tr = Y[tr, k].astype(np.int64)
            if yk_tr.min() == yk_tr.max():
                continue
            lr = LogisticRegression(C=lr_C, max_iter=400, solver="lbfgs")
            lr.fit(E_tr_s, yk_tr)
            z_lr_oof[va, k] = lr.decision_function(E_va_s)

            hgbc = HistGradientBoostingClassifier(
                max_depth=3,
                max_leaf_nodes=10,
                min_samples_leaf=40,
                l2_regularization=10.0,
                learning_rate=0.05,
                max_iter=150,
                random_state=42 + k + 100 * f,
            )
            hgbc.fit(X_tr, yk_tr)
            z_hg_oof[va, k] = hgbc.decision_function(X_va)
        print(f"  [cv fold {f}] finished in {time.time() - tf:.1f}s (n_va={int(va.sum())})", flush=True)

    z_blend_oof = blend_lr_weight * z_lr_oof + (1.0 - blend_lr_weight) * z_hg_oof

    # Group rows by unique IK14 for molecule-level OOF evaluation & pooling comparison
    uniq_iks, inv_ik = np.unique(ik14s, return_inverse=True)
    n_mol = len(uniq_iks)
    ik_rows: list[np.ndarray] = [[] for _ in range(n_mol)]  # type: ignore[misc]
    for i, m in enumerate(inv_ik):
        ik_rows[int(m)].append(i)
    ik_rows_arr = [np.asarray(r, dtype=np.int64) for r in ik_rows]
    Y_mol = np.vstack([Y[r[0]] for r in ik_rows_arr]).astype(np.int64)

    # Fit Platt scaling on OOF blend logits & evaluate spectrum + molecule-level AUROC / log-loss
    platt_a = np.ones(S2F.N_MOTIFS, dtype=np.float64)
    platt_b = np.zeros(S2F.N_MOTIFS, dtype=np.float64)
    motif_stats: list[dict[str, Any]] = []
    mol_ll_logit_sum = 0.0
    mol_ll_prob_sum = 0.0
    mol_auc_logit_list: list[float] = []
    mol_auc_prob_list: list[float] = []

    for k, name in enumerate(S2F.MOTIF_NAMES):
        yk = Y[:, k].astype(np.int64)
        yk_mol = Y_mol[:, k]
        pos_spec = int(yk.sum())
        pos_mol = int(yk_mol.sum())
        a_k, b_k = S2F.fit_platt_scaling(z_blend_oof[:, k], yk)
        platt_a[k] = a_k
        platt_b[k] = b_k
        z_cal_k = a_k * z_blend_oof[:, k] + b_k
        p_cal_k = np.clip(expit(z_cal_k), S2F.PROB_CLIP, 1.0 - S2F.PROB_CLIP)

        # Molecule-level pooled predictions (mean_logit vs mean_prob)
        p_mol_logit = np.array(
            [float(expit(np.mean(z_cal_k[r]))) for r in ik_rows_arr], dtype=np.float64
        )
        p_mol_prob = np.array(
            [float(np.mean(p_cal_k[r])) for r in ik_rows_arr], dtype=np.float64
        )
        p_mol_logit = np.clip(p_mol_logit, S2F.PROB_CLIP, 1.0 - S2F.PROB_CLIP)
        p_mol_prob = np.clip(p_mol_prob, S2F.PROB_CLIP, 1.0 - S2F.PROB_CLIP)

        if 0 < pos_mol < n_mol:
            auc_spec_lr = float(roc_auc_score(yk, z_lr_oof[:, k]))
            auc_spec_hg = float(roc_auc_score(yk, z_hg_oof[:, k]))
            auc_spec_bl = float(roc_auc_score(yk, z_blend_oof[:, k]))
            auc_mol_logit = float(roc_auc_score(yk_mol, p_mol_logit))
            auc_mol_prob = float(roc_auc_score(yk_mol, p_mol_prob))
            ll_mol_logit = float(log_loss(yk_mol, p_mol_logit))
            ll_mol_prob = float(log_loss(yk_mol, p_mol_prob))
            brier_mol = float(brier_score_loss(yk_mol, p_mol_logit))
        else:
            auc_spec_lr = auc_spec_hg = auc_spec_bl = auc_mol_logit = auc_mol_prob = 0.5
            ll_mol_logit = ll_mol_prob = brier_mol = 0.0

        mol_ll_logit_sum += ll_mol_logit
        mol_ll_prob_sum += ll_mol_prob
        mol_auc_logit_list.append(auc_mol_logit)
        mol_auc_prob_list.append(auc_mol_prob)

        motif_stats.append({
            "name": name,
            "n_pos_spec": pos_spec,
            "n_pos_mol": pos_mol,
            "prevalence_mol": round(pos_mol / max(1, n_mol), 4),
            "auroc_spec_lr": round(auc_spec_lr, 4),
            "auroc_spec_hgbc": round(auc_spec_hg, 4),
            "auroc_spec_blend": round(auc_spec_bl, 4),
            "auroc_mol_mean_logit": round(auc_mol_logit, 4),
            "auroc_mol_mean_prob": round(auc_mol_prob, 4),
            "logloss_mol_mean_logit": round(ll_mol_logit, 4),
            "logloss_mol_mean_prob": round(ll_mol_prob, 4),
            "brier_mol": round(brier_mol, 4),
            "platt_a": round(a_k, 5),
            "platt_b": round(b_k, 5),
        })

    pooling_mode = "mean_logit" if mol_ll_logit_sum <= mol_ll_prob_sum else "mean_prob"
    print(
        f"[cv summary] mean mol AUROC: mean_logit={np.mean(mol_auc_logit_list):.4f} (sum_LL={mol_ll_logit_sum:.3f}) "
        f"vs mean_prob={np.mean(mol_auc_prob_list):.4f} (sum_LL={mol_ll_prob_sum:.3f}) -> selected={pooling_mode}",
        flush=True,
    )

    # Set reliability alpha_k from selected molecule-level OOF AUROC_k
    for st in motif_stats:
        auc_k = st["auroc_mol_mean_logit"] if pooling_mode == "mean_logit" else st["auroc_mol_mean_prob"]
        st["auroc_selected"] = auc_k
        st["alpha"] = round(S2F.reliability_alpha(auc_k), 6)

    # Full-corpus production refit + pure-NumPy JSON export + < 1e-12 parity check
    print("[train] Fitting production 24-motif bank on 100% of leak-free corpus...", flush=True)
    scaler_full = StandardScaler().fit(E)
    E_full_s = scaler_full.transform(E)
    scale = np.where(scaler_full.scale_ > 0.0, scaler_full.scale_, 1.0)
    mean_e = scaler_full.mean_

    par_n = min(200, n)
    E_par = E[:par_n]
    E_par_s = E_full_s[:par_n]
    X_par = X_ms2[:par_n]
    expected_z = np.zeros((par_n, S2F.N_MOTIFS), dtype=np.float64)

    per_motif_json: list[dict[str, Any]] = []
    for k, name in enumerate(S2F.MOTIF_NAMES):
        yk = Y[:, k].astype(np.int64)
        lr = LogisticRegression(C=lr_C, max_iter=400, solver="lbfgs")
        lr.fit(E_full_s, yk)
        w_raw = (lr.coef_[0] / scale).astype(np.float64)
        b_raw = float(lr.intercept_[0] - np.dot(lr.coef_[0], mean_e / scale))

        hgbc = HistGradientBoostingClassifier(
            max_depth=3,
            max_leaf_nodes=10,
            min_samples_leaf=40,
            l2_regularization=10.0,
            learning_rate=0.05,
            max_iter=150,
            random_state=42 + k,
        )
        hgbc.fit(X_ms2, yk)

        z_lr_p = lr.decision_function(E_par_s)
        z_hg_p = hgbc.decision_function(X_par)
        z_bl_p = blend_lr_weight * z_lr_p + (1.0 - blend_lr_weight) * z_hg_p
        expected_z[:, k] = platt_a[k] * z_bl_p + platt_b[k]

        per_motif_json.append({
            "name": name,
            "auroc_oof": float(motif_stats[k]["auroc_selected"]),
            "alpha": float(S2F.reliability_alpha(motif_stats[k]["auroc_selected"])),
            "lr_coef": w_raw.tolist(),
            "lr_intercept": b_raw,
            "hgbc": S2F.export_hgbc_to_dict(hgbc),
            "platt_a": float(platt_a[k]),
            "platt_b": float(platt_b[k]),
        })

    payload = {
        "schema_version": S2F.SCHEMA_VERSION,
        "motifs": list(S2F.MOTIF_NAMES),
        "ms2_feature_names": list(S2F.MS2_FEATURE_NAMES),
        "emb_dim": int(E.shape[1]),
        "blend_lr_weight": float(blend_lr_weight),
        "pooling_mode": pooling_mode,
        "w_lcho": 0.0,
        "per_motif": per_motif_json,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")

    bank = S2F.Spec2FGBank.load(out_json)
    z_np, _ = bank.predict_spectrum_logits_and_probs(E_par, X_par)
    max_abs_diff = float(np.max(np.abs(z_np - expected_z)))
    assert max_abs_diff < 1e-12, f"JSON parity check failed: max_abs_diff={max_abs_diff}"
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    print(
        f"[export] Wrote {out_json.name} ({out_json.stat().st_size:,} B, SHA={sha[:12]}...) "
        f"| JSON parity max_abs_diff={max_abs_diff:.3e} | elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    cv_summary = {
        "n_unique_ik14": int(n_mol),
        "n_spectra": int(n),
        "lr_C": lr_C,
        "blend_lr_weight": blend_lr_weight,
        "selected_pooling_mode": pooling_mode,
        "mean_mol_auroc_mean_logit": round(float(np.mean(mol_auc_logit_list)), 4),
        "mean_mol_auroc_mean_prob": round(float(np.mean(mol_auc_prob_list)), 4),
        "sum_mol_logloss_mean_logit": round(float(mol_ll_logit_sum), 4),
        "sum_mol_logloss_mean_prob": round(float(mol_ll_prob_sum), 4),
        "per_motif": motif_stats,
        "model_json_path": str(out_json),
        "model_json_bytes": int(out_json.stat().st_size),
        "model_json_sha256": sha,
        "parity_max_abs_diff": max_abs_diff,
    }
    return bank, cv_summary


# ---------------------------------------------------------------------------
# 4. Dev04 Query Prediction & Candidate Scoring
# ---------------------------------------------------------------------------

def load_and_predict_dev04_queries(
    bank: S2F.Spec2FGBank,
    active_mkeys: set[tuple[str, str]],
    *,
    threads: int = 4,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """Predict molecule-level 24-motif probs for dev04 queries (both `mean_logit` and `mean_prob`)."""
    rows_meta: list[tuple[str, str, str]] = []
    mzs: list[Any] = []
    its: list[Any] = []
    precs: list[float] = []
    adds: list[str] = []
    insts: list[str] = []
    enes: list[Any] = []

    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sdf = pd.read_parquet(p)
        for row in sdf.itertuples(index=False):
            mkey = (ds, str(row.molecule_id))
            if mkey not in active_mkeys:
                continue
            add = norm_adduct(row.adduct) or str(row.adduct or "")
            rows_meta.append((ds, str(row.molecule_id), add))
            mzs.append(row.ms2_mzs)
            its.append(row.ms2_normalized_intensities)
            precs.append(float(row.precursor_mz))
            adds.append(add)
            insts.append(str(row.instrument_type or "unknown"))
            enes.append(row.collision_energy_ev)

    print(f"[dev04] Embedding {len(rows_meta):,} dev04 CHO query spectra with frozen B_ema...", flush=True)
    emb_cache = CACHE_DIR / "dev04_cho_query_emb.npz"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    keys_sig = hashlib.sha256(
        "\n".join(f"{d}|{m}|{a}" for d, m, a in rows_meta).encode("utf-8")
    ).hexdigest()
    if emb_cache.exists():
        z = np.load(emb_cache, allow_pickle=False)
        if str(z["sig"]) == keys_sig and z["emb"].shape == (len(rows_meta), 1024):
            E_q = z["emb"].astype(np.float32)
            print(f"  [dev04] Loaded cached query embeddings ({E_q.shape})", flush=True)
        else:
            E_q = embed_spectra_b_ema_cpu_bf16(
                mzs, its, np.asarray(precs, dtype=np.float32), adds, insts, enes, threads=threads
            )
            np.savez_compressed(emb_cache, emb=E_q, sig=np.array(keys_sig))
    else:
        E_q = embed_spectra_b_ema_cpu_bf16(
            mzs, its, np.asarray(precs, dtype=np.float32), adds, insts, enes, threads=threads
        )
        np.savez_compressed(emb_cache, emb=E_q, sig=np.array(keys_sig))

    X_q = S2F.extract_ms2_features_batch(mzs, its, precs, adds, enes)
    z_cal, p_cal = bank.predict_spectrum_logits_and_probs(E_q, X_q)
    spec_weights = contrastive.adduct_weights(adds, table="formate_equal").astype(np.float64)

    by_mol: dict[tuple[str, str], list[int]] = {}
    for i, (ds, mid, _) in enumerate(rows_meta):
        by_mol.setdefault((ds, mid), []).append(i)

    probs_logit: dict[tuple[str, str], np.ndarray] = {}
    probs_prob: dict[tuple[str, str], np.ndarray] = {}
    for mkey, idxs in by_mol.items():
        arr = np.asarray(idxs, dtype=np.int64)
        w = spec_weights[arr]
        probs_logit[mkey] = bank.pool_molecule_probs(z_cal[arr], p_cal[arr], weights=w, pooling_mode="mean_logit")
        probs_prob[mkey] = bank.pool_molecule_probs(z_cal[arr], p_cal[arr], weights=w, pooling_mode="mean_prob")
    return probs_logit, probs_prob


def score_dev04_candidates(
    bank: S2F.Spec2FGBank,
    base: pd.DataFrame,
    mol_probs: dict[tuple[str, str], np.ndarray],
    cand_motif_map: dict[str, np.ndarray | None],
    *,
    max_neutral_mass: float = 350.0,
    min_neutral_mass: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute within-formula centered Bernoulli LL `s_centered` and `active` mask."""
    n = len(base)
    sl = base["in_shortlist"].to_numpy(dtype=bool)
    fk = base["formula_key"].to_numpy(dtype=np.uint64)
    elig = sl & S2F.light_cho_formula_mask(
        fk, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    elig_idx = np.flatnonzero(elig)
    raw = np.full(n, np.nan, dtype=np.float64)

    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    sm_arr = base["smiles"].astype(str).to_numpy()

    by_mol: dict[tuple[str, str], list[int]] = {}
    for idx in elig_idx:
        by_mol.setdefault((ds_arr[idx], mid_arr[idx]), []).append(int(idx))

    for mkey, idxs in by_mol.items():
        p_mol = mol_probs.get(mkey)
        if p_mol is None:
            continue
        valid_rows: list[int] = []
        vecs: list[np.ndarray] = []
        for i in idxs:
            v = cand_motif_map.get(sm_arr[i])
            if v is not None:
                valid_rows.append(i)
                vecs.append(v)
        if not valid_rows:
            continue
        Y_c = np.vstack(vecs)
        scores = bank.score_candidates_bernoulli_ll(p_mol, Y_c)
        raw[np.asarray(valid_rows, dtype=np.int64)] = scores

    m_comp = np.array([f"{d}::{m}" for d, m in zip(ds_arr, mid_arr)], dtype=object)
    s_c, active = S2F.center_within_formula_groups(
        raw, m_comp, fk, sl, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    return s_c, active


# ---------------------------------------------------------------------------
# 5. Base Stacked Scores, 5-Fold Nested OOF CLL, Bootstrap, and Null Control
# ---------------------------------------------------------------------------

def extract_base_stacked_scores(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    cube_dir: Path,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]]:
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        out.setdefault(ds, {})[mode] = (
            tot.copy(),
            None if lib_v is None else lib_v.copy(),
            cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        )
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("noref", "twins", "nolib"),
        hook=_capture, cube_dir=cube_dir,
    )
    return out


def compute_mrr_table(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> pd.DataFrame:
    ds_col = base["dataset"].astype(str).to_numpy()
    res: dict[str, dict[tuple[str, str], float]] = {m: {} for m in modes}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols_arr, mol_idx = np.unique(sub["molecule_id"].astype(str).to_numpy(), return_inverse=True)
        n_mol = len(mols_arr)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(bool)
        d_sub = delta_full[ds_idx]
        for mode in modes:
            tot_b, lib_v, cut_v = base_scores[ds][mode]
            tot_m = tot_b + d_sub
            perm, _ = rank_score.order(mol_idx, np.nan_to_num(tot_m, nan=-1e9), frank, lib_v, cut_v)
            pm_arr = mol_idx[perm]
            starts = np.searchsorted(pm_arr, np.arange(n_mol))
            ends = np.r_[starts[1:], len(perm)]
            for mi in range(n_mol):
                a, b = int(starts[mi]), int(ends[mi])
                ans_pos = np.flatnonzero(is_ans[perm[a:b]])
                rr = (1.0 / float(int(ans_pos[0]) + 1)) if (len(ans_pos) > 0 and int(ans_pos[0]) < 25) else 0.0
                res[mode][(ds, str(mols_arr[mi]))] = rr
    df = molecules.copy()
    keys = list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str)))
    for m in modes:
        df[f"rr_{m}"] = [res[m].get(k, 0.0) for k in keys]
    return df


def paired_bootstrap_slices(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
    n_boot: int = 10000,
    seed: int = 20261204,
) -> dict[str, dict[str, dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    dev = base_df["is_dev04"].to_numpy(bool)
    ds = base_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_df)
    light = base_df["is_light_le348"].to_numpy(bool)
    pub = base_df["pubchem_only"].to_numpy(bool)
    is_np = np.isin(ds, list(DC.NP_DATASETS))

    slices = {
        "np_cho_light_le348": dev & is_np & (elem == "CHO") & light,
        "np_cho": dev & is_np & (elem == "CHO"),
        "np_cho_heavy_gt348": dev & is_np & (elem == "CHO") & (~light),
        "np_0_4": dev & is_np,
        "enveda_0_4": dev & (ds == "enveda_natural_products"),
        "enveda_light_le348": dev & (ds == "enveda_natural_products") & light,
        "enveda_cho": dev & (ds == "enveda_natural_products") & (elem == "CHO"),
        "timsbench": dev & (ds == "timsbench_plant_standards"),
        "np_chno": dev & is_np & (elem == "CHNO"),
        "dev_pubchem_only": dev & pub,
        "gnps_0_4": dev & (ds == "gnps_timstof_stress"),
    }

    report: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        report[mode] = {}
        b_rr = base_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        c_rr = cand_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        diff = c_rr - b_rr
        for sname, mask in slices.items():
            idx = np.flatnonzero(mask)
            n = len(idx)
            if n == 0:
                report[mode][sname] = {"n": 0}
                continue
            d = diff[idx]
            boot_idx = rng.integers(0, n, size=(n_boot, n))
            boot_means = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boot_means, [2.5, 97.5])
            report[mode][sname] = {
                "n": int(n),
                "base": round(float(np.mean(b_rr[idx])), 6),
                "cand": round(float(np.mean(c_rr[idx])), 6),
                "diff": round(float(np.mean(d)), 6),
                "ci_lo": round(float(lo), 6),
                "ci_hi": round(float(hi), 6),
                "better": int(np.sum(d > 1e-12)),
                "worse": int(np.sum(d < -1e-12)),
            }
    return report


def run_oof_cll_fit(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    s_centered: np.ndarray,
    active: np.ndarray,
    *,
    l2: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strict 5-fold nested OOF CLL fit of single non-negative weight `w >= 0` on `np_0_4`."""
    n = len(base)
    tot_base_full = np.zeros(n, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx):
            tot_base_full[ds_idx] = base_scores[ds]["nolib"][0]

    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    row_folds = np.array(
        [mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_col, base["molecule_id"].astype(str))],
        dtype=object,
    )
    is_np = np.isin(ds_col, list(DC.NP_DATASETS))
    is_ans = base["is_answer"].to_numpy(bool)
    fk = base["formula_key"].to_numpy(np.uint64)
    gids = np.array([f"{d}::{m}::{f}" for d, m, f in zip(ds_col, base["molecule_id"].astype(str), fk)], dtype=object)

    oof_delta = np.zeros(n, dtype=np.float64)
    fold_w_std: dict[str, float] = {}
    fold_w_raw: dict[str, float] = {}
    fold_sd: dict[str, float] = {}
    fold_stats: dict[str, Any] = {}
    folds = ("0", "1", "2", "3", "4")

    for k in folds:
        tr = active & is_np & np.isin(row_folds, [f for f in folds if f != k])
        sd_k = float(np.std(s_centered[tr])) if np.any(tr) else 1.0
        if sd_k <= 1e-12:
            sd_k = 1.0
        w_std_k, st_k = S2F.fit_nonneg_cll_scale(
            tot_base_full[tr], s_centered[tr] / sd_k, is_ans[tr], gids[tr], l2=l2
        )
        w_raw_k = w_std_k / sd_k
        fold_w_std[k] = round(w_std_k, 6)
        fold_w_raw[k] = round(w_raw_k, 6)
        fold_sd[k] = round(sd_k, 6)
        fold_stats[k] = st_k
        va = active & is_np & (row_folds == k)
        oof_delta[va] = w_raw_k * s_centered[va]

    w_std_mean = float(np.mean(list(fold_w_std.values())))
    w_raw_mean = float(np.mean(list(fold_w_raw.values())))
    other = active & (~(is_np & np.isin(row_folds, list(folds))))
    oof_delta[other] = w_raw_mean * s_centered[other]
    oof_delta = np.where(active, oof_delta, 0.0)

    # Compute within-formula AUC and correlation with tot_base on active np_0_4 groups
    act_np = active & is_np & np.isin(row_folds, list(folds))
    r_base = float(np.corrcoef(s_centered[act_np], tot_base_full[act_np])[0, 1]) if np.sum(act_np) > 2 else 0.0
    wins, pairs = 0, 0
    g_map: dict[str, list[int]] = {}
    for i in np.flatnonzero(act_np):
        g_map.setdefault(str(gids[i]), []).append(int(i))
    for idxs in g_map.values():
        arr = np.asarray(idxs, dtype=np.int64)
        a_g = is_ans[arr]
        if np.any(a_g) and not np.all(a_g):
            s_a = s_centered[arr[a_g]]
            s_d = s_centered[arr[~a_g]]
            for sa in s_a:
                wins += int(np.sum(sa > s_d)) + 0.5 * int(np.sum(sa == s_d))
                pairs += len(s_d)
    wf_auc = float(wins / pairs) if pairs > 0 else 0.5

    info = {
        "l2": l2,
        "fold_w_std": fold_w_std,
        "fold_w_raw": fold_w_raw,
        "fold_sd": fold_sd,
        "mean_w_std": round(w_std_mean, 6),
        "mean_w_raw": round(w_raw_mean, 6),
        "fold_stats": fold_stats,
        "n_active_rows": int(np.sum(active)),
        "within_formula_auc_np04": round(wf_auc, 4),
        "corr_with_tot_base_np04": round(r_base, 4),
    }
    return oof_delta, info


def run_null_control(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    base_mrr_df: pd.DataFrame,
    oof_delta: np.ndarray,
    active: np.ndarray,
    *,
    n_seeds: int = 5,
) -> dict[str, Any]:
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    groups: dict[tuple[str, str, int], list[int]] = {}
    for idx in np.flatnonzero(active):
        groups.setdefault((ds_col[idx], mid_col[idx], int(fk_col[idx])), []).append(int(idx))

    dev = base_mrr_df["is_dev04"].to_numpy(bool)
    ds_m = base_mrr_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_mrr_df)
    light = base_mrr_df["is_light_le348"].to_numpy(bool)
    mask_lcho = dev & np.isin(ds_m, list(DC.NP_DATASETS)) & (elem == "CHO") & light
    b_noref = base_mrr_df["rr_noref"].to_numpy(dtype=np.float64)[mask_lcho]
    b_nolib = base_mrr_df["rr_nolib"].to_numpy(dtype=np.float64)[mask_lcho]

    diffs_noref: list[float] = []
    diffs_nolib: list[float] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(2000 + seed)
        shuf = np.zeros_like(oof_delta)
        for idxs in groups.values():
            arr = np.asarray(idxs, dtype=np.int64)
            vals = oof_delta[arr].copy()
            rng.shuffle(vals)
            shuf[arr] = vals
        df_s = compute_mrr_table(molecules, base, base_scores, shuf, modes=("noref", "nolib"))
        diffs_noref.append(float(np.mean(df_s["rr_noref"].to_numpy()[mask_lcho] - b_noref)))
        diffs_nolib.append(float(np.mean(df_s["rr_nolib"].to_numpy()[mask_lcho] - b_nolib)))

    return {
        "n_seeds": n_seeds,
        "np_cho_light_le348_noref_per_seed": [round(x, 6) for x in diffs_noref],
        "np_cho_light_le348_noref_mean": round(float(np.mean(diffs_noref)), 6),
        "np_cho_light_le348_nolib_per_seed": [round(x, 6) for x in diffs_nolib],
        "np_cho_light_le348_nolib_mean": round(float(np.mean(diffs_nolib)), 6),
        "pass_le_0p0002": bool(float(np.mean(diffs_noref)) <= 0.0002),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-per-ik14", type=int, default=3)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ban list (zero CASMI reads)
    banned_keys, ban_info = collect_banned_keys()
    print(f"[ban] {len(banned_keys)} banned keys | casmi_files_read={ban_info.get('casmi_files_read', 0)}", flush=True)

    # 2. Leak-free CHO <= 400 Da corpus
    df_corp, Y_corp, corp_stats = load_leak_free_cho_corpus(
        banned_keys, max_mass=400.0, max_per_ik14=args.max_per_ik14, n_workers=args.workers
    )
    print(f"[corpus] {corp_stats}", flush=True)

    # 3. Extract B_ema CPU bfloat16 embeddings (cached in worktree build/) & 75 MS2 features
    corp_sig = hashlib.sha256(
        f"{len(df_corp)}|{corp_stats['n_unique_ik14']}|{args.max_per_ik14}".encode("utf-8")
    ).hexdigest()
    emb_cache = CACHE_DIR / "corpus_b_ema_bf16.npz"
    if emb_cache.exists():
        z = np.load(emb_cache, allow_pickle=False)
        if str(z["sig"]) == corp_sig and z["emb"].shape == (len(df_corp), 1024):
            E_corp = z["emb"].astype(np.float32)
            print(f"[corpus] Loaded cached B_ema embeddings ({E_corp.shape})", flush=True)
        else:
            E_corp = embed_spectra_b_ema_cpu_bf16(
                df_corp["ms2_mzs"].tolist(),
                df_corp["ms2_normalized_intensities"].tolist(),
                df_corp["precursor_mz"].to_numpy(dtype=np.float32),
                df_corp["adduct_norm"].tolist(),
                df_corp["instrument_class"].astype(str).tolist(),
                df_corp["collision_energy_ev"].tolist(),
                threads=args.threads,
            )
            np.savez_compressed(emb_cache, emb=E_corp, sig=np.array(corp_sig))
    else:
        E_corp = embed_spectra_b_ema_cpu_bf16(
            df_corp["ms2_mzs"].tolist(),
            df_corp["ms2_normalized_intensities"].tolist(),
            df_corp["precursor_mz"].to_numpy(dtype=np.float32),
            df_corp["adduct_norm"].tolist(),
            df_corp["instrument_class"].astype(str).tolist(),
            df_corp["collision_energy_ev"].tolist(),
            threads=args.threads,
        )
        np.savez_compressed(emb_cache, emb=E_corp, sig=np.array(corp_sig))

    X_corp = S2F.extract_ms2_features_batch(
        df_corp["ms2_mzs"].tolist(),
        df_corp["ms2_normalized_intensities"].tolist(),
        df_corp["precursor_mz"].to_numpy(dtype=np.float64),
        df_corp["adduct_norm"].tolist(),
        df_corp["collision_energy_ev"].tolist(),
    )

    # 4. 5-fold IK14-disjoint CV + Platt + Production Bank JSON
    model_json = OUT_DIR / "spec2fg_bank.json"
    bank, cv_summary = train_and_export_bank(df_corp, E_corp, X_corp, Y_corp, out_json=model_json)
    del df_corp, E_corp, X_corp, Y_corp

    # 5. Load dev04_cube & base stacked scores
    cube_dir = DC.resolve_cube_dir()
    molecules = pd.read_parquet(cube_dir / "molecules.parquet")
    base = pd.read_parquet(cube_dir / "base_candidates.parquet")
    channels = {p.stem: pd.read_parquet(p) for p in sorted((cube_dir / "channels").glob("*.parquet"))}
    base_scores = extract_base_stacked_scores(molecules, base, channels, cube_dir)
    base_mrr_df = compute_mrr_table(molecules, base, base_scores, np.zeros(len(base), dtype=np.float64))

    # Identify all CHO shortlisted molecules (both <=350 and >350 for secondary diagnostic)
    sl = base["in_shortlist"].to_numpy(dtype=bool)
    fk = base["formula_key"].to_numpy(dtype=np.uint64)
    all_cho_elig = sl & S2F.light_cho_formula_mask(fk, max_neutral_mass=1200.0, min_neutral_mass=0.0)
    all_cho_idx = np.flatnonzero(all_cho_elig)
    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    active_mkeys = {(ds_arr[i], mid_arr[i]) for i in all_cho_idx}

    # Predict dev04 query motif probabilities
    probs_logit, probs_prob = load_and_predict_dev04_queries(bank, active_mkeys, threads=args.threads)

    # Extract 24 stereo-stripped motifs for all unique shortlisted CHO candidate SMILES
    uniq_sm = base["smiles"].iloc[all_cho_idx].astype(str).unique().tolist()
    print(f"[dev04] Extracting 24 stereo-stripped motifs for {len(uniq_sm):,} unique CHO candidate SMILES...", flush=True)
    sm_res = compute_ik14_and_motifs_map(uniq_sm, n_workers=args.workers)
    cand_motif_map = {s: val[1] for s, val in sm_res.items()}

    # 6. Primary (<= 350.0 Da) scoring using CV-selected pooling mode
    mol_probs_primary = probs_logit if bank.pooling_mode == "mean_logit" else probs_prob
    mol_probs_alt = probs_prob if bank.pooling_mode == "mean_logit" else probs_logit
    alt_mode_name = "mean_prob" if bank.pooling_mode == "mean_logit" else "mean_logit"

    s_centered, active = score_dev04_candidates(
        bank, base, mol_probs_primary, cand_motif_map, max_neutral_mass=350.0, min_neutral_mass=0.0
    )
    oof_delta, oof_info = run_oof_cll_fit(molecules, base, base_scores, s_centered, active, l2=1.0)
    print(f"[oof <=350Da ({bank.pooling_mode})] {oof_info}", flush=True)

    # Update production JSON with mean_w_raw
    raw_json = json.loads(model_json.read_text(encoding="utf-8"))
    raw_json["w_lcho"] = float(oof_info["mean_w_raw"])
    model_json.write_text(json.dumps(raw_json), encoding="utf-8")
    cv_summary["model_json_sha256"] = hashlib.sha256(model_json.read_bytes()).hexdigest()

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(dtype=np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    assert len(oof_df) == 396292, f"Expected 396292 rows, got {len(oof_df)}"
    pq.write_table(
        pa.Table.from_pandas(oof_df, preserve_index=False),
        OUT_DIR / "oof_scores.parquet",
        compression="zstd",
    )

    # 7. Primary 10,000-rep paired bootstrap vs wave_d_s4_t1a_v2_t1c
    cand_mrr_df = compute_mrr_table(molecules, base, base_scores, oof_delta)
    primary_boot = paired_bootstrap_slices(base_mrr_df, cand_mrr_df, n_boot=args.boot)
    print("\n=== PRIMARY (<= 350 Da) vs wave_d_s4_t1a_v2_t1c (noref) ===", flush=True)
    for sl_name, st in primary_boot["noref"].items():
        if st.get("n", 0) > 0:
            print(
                f"  {sl_name:20s} n={st['n']:4d} | base={st['base']:.4f} cand={st['cand']:.4f} "
                f"diff={st['diff']:+.5f} [{st['ci_lo']:+.5f}, {st['ci_hi']:+.5f}] (+{st['better']}/-{st['worse']})",
                flush=True,
            )

    # 8. Alternate pooling mode check
    s_alt, active_alt = score_dev04_candidates(
        bank, base, mol_probs_alt, cand_motif_map, max_neutral_mass=350.0, min_neutral_mass=0.0
    )
    oof_delta_alt, oof_info_alt = run_oof_cll_fit(molecules, base, base_scores, s_alt, active_alt, l2=1.0)
    cand_alt_df = compute_mrr_table(molecules, base, base_scores, oof_delta_alt, modes=("noref", "nolib"))
    alt_boot = paired_bootstrap_slices(base_mrr_df, cand_alt_df, modes=("noref", "nolib"), n_boot=args.boot)
    print(
        f"\n[alt pooling {alt_mode_name}] mean_w_std={oof_info_alt['mean_w_std']} | "
        f"np_cho_light_le348 noref={alt_boot['noref']['np_cho_light_le348']['diff']:+.5f} "
        f"[{alt_boot['noref']['np_cho_light_le348']['ci_lo']:+.5f}, {alt_boot['noref']['np_cho_light_le348']['ci_hi']:+.5f}]",
        flush=True,
    )

    # 9. Fixed-weight sensitivity ablation (useful if OOF selects small/zero w)
    sd_all = float(np.std(s_centered[active])) if np.any(active) else 1.0
    sd_all = sd_all if sd_all > 1e-12 else 1.0
    sensitivity: dict[str, Any] = {}
    for w_fixed in (0.05, 0.10, 0.20, 0.35, 0.50):
        d_fix = np.where(active, (w_fixed / sd_all) * s_centered, 0.0)
        df_fix = compute_mrr_table(molecules, base, base_scores, d_fix, modes=("noref", "nolib"))
        b_fix = paired_bootstrap_slices(base_mrr_df, df_fix, modes=("noref", "nolib"), n_boot=2000)
        sensitivity[f"w_std_{w_fixed:.2f}"] = {
            "np_cho_light_le348_noref": b_fix["noref"]["np_cho_light_le348"],
            "np_cho_light_le348_nolib": b_fix["nolib"]["np_cho_light_le348"],
            "enveda_0_4_noref": b_fix["noref"]["enveda_0_4"],
            "timsbench_noref": b_fix["noref"]["timsbench"],
        }

    # 10. Mandatory 5-seed null control
    null_ctrl = run_null_control(molecules, base, base_scores, base_mrr_df, oof_delta, active, n_seeds=5)
    print(
        f"\n[null control] noref_mean={null_ctrl['np_cho_light_le348_noref_mean']:+.6f} "
        f"(pass={null_ctrl['pass_le_0p0002']})",
        flush=True,
    )

    # 11. Secondary diagnostic: extend to heavy CHO (> 350 Da) AFTER locking primary reading
    s_h, active_h = score_dev04_candidates(
        bank, base, mol_probs_primary, cand_motif_map, max_neutral_mass=1200.0, min_neutral_mass=350.0
    )
    oof_delta_h, oof_info_h = run_oof_cll_fit(molecules, base, base_scores, s_h, active_h, l2=1.0)
    cand_h_df = compute_mrr_table(molecules, base, base_scores, oof_delta_h, modes=("noref", "nolib"))
    heavy_boot = paired_bootstrap_slices(base_mrr_df, cand_h_df, modes=("noref", "nolib"), n_boot=args.boot)
    st_h = heavy_boot["noref"]["np_cho_heavy_gt348"]
    print(
        f"\n[secondary >350Da] active_rows={oof_info_h['n_active_rows']} | mean_w_std={oof_info_h['mean_w_std']} | "
        f"np_cho_heavy_gt348 noref diff={st_h['diff']:+.5f} [{st_h['ci_lo']:+.5f}, {st_h['ci_hi']:+.5f}] "
        f"(+{st_h['better']}/-{st_h['worse']})",
        flush=True,
    )

    report = {
        "ban_info": ban_info,
        "corpus_stats": corp_stats,
        "cv_summary": cv_summary,
        "oof_primary_le350": oof_info,
        "primary_bootstrap_vs_t1a_v2_t1c": primary_boot,
        "alt_pooling_check": {
            "mode": alt_mode_name,
            "oof_info": oof_info_alt,
            "np_cho_light_le348_noref": alt_boot["noref"]["np_cho_light_le348"],
            "np_cho_light_le348_nolib": alt_boot["nolib"]["np_cho_light_le348"],
        },
        "fixed_weight_sensitivity": sensitivity,
        "null_control": null_ctrl,
        "secondary_heavy_gt350": {
            "oof_info": oof_info_h,
            "np_cho_heavy_gt348_noref": heavy_boot["noref"]["np_cho_heavy_gt348"],
            "np_cho_heavy_gt348_nolib": heavy_boot["nolib"]["np_cho_heavy_gt348"],
            "np_cho_noref": heavy_boot["noref"]["np_cho"],
        },
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "experiment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Wrote experiment_report.json and oof_scores.parquet in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
