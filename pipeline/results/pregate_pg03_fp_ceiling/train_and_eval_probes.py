"""PG-03 Part 2: 5-Fold OOF Frozen-Backbone Fingerprint Probes & Unseen dev04 Evaluation.

Trains leak-free (IK14 + Murcko-scaffold-disjoint) 5-fold OOF probes mapping frozen
`ens4 + FLARE v2` spectrum embeddings (4,352-d) -> stereo-stripped 4,262-bit targets
(`Morgan-4096 r=2 + MACCS-166`):
  1. Vectorized closed-form Ridge + OOF Platt calibration (ablated: ens4_only, flare_v2_only, ens4+flare_v2)
  2. Calibrated Logistic-BCE Linear Probe + OOF temperature scaling
  3. Calibrated Residual MLP Probe + OOF temperature scaling
  4. Calibrated Linear+MLP Logit Ensemble

Evaluates strictly unseen `dev04` (`enveda_0_4`, `enveda_0_4_condB_missed`, `enveda_0_4_top1_missed`,
`timsbench`, `np_cho`, `np_0_4`, `gnps_0_4`, `all_dev04`) with ZERO CASMI reads:
  - Continuous Soft Tanimoto & Thresholded Binary Tanimoto (tau=0.50 & OOF-selected tau*)
  - Bit-wise PR-AUC (micro & macro) & AUROC
  - Calibration ECE (15-bin), Brier score, BCE NLL
  - Same-formula candidate ranking Top-1 & MRR@25 (Platt-calibrated Bernoulli log-likelihood & soft Tanimoto)
    on `dev04_cube` alongside standalone `ens4` and `FLARE v2`.

Exports real `0-CU` `dev04` predicted FP posteriors (`dev04_fp_posteriors.npz`, float16) to
this worktree's `build/pregate_pg03_fp_ceiling/` with SHA-256 recorded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer
from pipeline.results.pregate_pg03_fp_ceiling import fp_features as FF

ALLOWED_DEV04_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
ALLOWED_FOLDS = frozenset({"0", "1", "2", "3", "4"})


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def soft_tanimoto(probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Continuous probabilistic Tanimoto per molecule: (p.y) / (sum(p) + sum(y) - p.y)."""
    p = probs.astype(np.float32, copy=False)
    y = targets.astype(np.float32, copy=False)
    inter = (p * y).sum(axis=1)
    denom = p.sum(axis=1) + y.sum(axis=1) - inter
    return np.where(denom > 1e-8, inter / np.maximum(denom, 1e-8), 1.0)


def binary_tanimoto(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    pred = (probs >= threshold).astype(np.float32)
    y = targets.astype(np.float32, copy=False)
    inter = (pred * y).sum(axis=1)
    denom = pred.sum(axis=1) + y.sum(axis=1) - inter
    return np.where(denom > 1e-8, inter / np.maximum(denom, 1e-8), 1.0)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error over flattened (molecule, bit) predictions."""
    p = probs.ravel().astype(np.float64)
    y = targets.ravel().astype(np.float64)
    # Fast histogram-based ECE
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
    sum_p = np.bincount(bin_idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(bin_idx, weights=y, minlength=n_bins)
    total = float(p.size)
    if total == 0:
        return 0.0
    nz = counts > 0
    ece = np.sum(np.abs(sum_p[nz] - sum_y[nz])) / total
    return float(ece)


def evaluate_fp_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    opt_threshold: float = 0.35,
    compute_macro_ap: bool = True,
) -> dict[str, Any]:
    """Compute full PG-03 fingerprint quality suite on a slice."""
    n = int(len(targets))
    if n == 0:
        return {"n_molecules": 0}
    p = np.clip(probs.astype(np.float32, copy=False), 1e-6, 1.0 - 1e-6)
    y = targets.astype(np.float32, copy=False)

    st = soft_tanimoto(p, y)
    bt50 = binary_tanimoto(p, y, threshold=0.50)
    bt_opt = binary_tanimoto(p, y, threshold=opt_threshold)

    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ece = compute_ece(p, y, n_bins=15)

    # Micro PR-AUC & AUROC (subsample if huge so CPU stays fast)
    p_flat = p.ravel()
    y_flat = (y.ravel() > 0.5).astype(np.int8)
    if p_flat.size > 4_000_000:
        rng = np.random.default_rng(20261204)
        idx = rng.choice(p_flat.size, size=4_000_000, replace=False)
        micro_ap = float(average_precision_score(y_flat[idx], p_flat[idx]))
        micro_auc = float(roc_auc_score(y_flat[idx], p_flat[idx]))
    else:
        micro_ap = float(average_precision_score(y_flat, p_flat))
        micro_auc = float(roc_auc_score(y_flat, p_flat))

    macro_ap: float | None = None
    macro_ap_n_bits = 0
    if compute_macro_ap and n >= 15:
        pos_cnt = y.sum(axis=0)
        valid_bits = np.where((pos_cnt >= 5) & (pos_cnt <= n - 5))[0]
        if len(valid_bits) > 0:
            aps = [float(average_precision_score(y[:, j] > 0.5, p[:, j])) for j in valid_bits]
            macro_ap = float(np.mean(aps))
            macro_ap_n_bits = int(len(valid_bits))

    return {
        "n_molecules": n,
        "soft_tanimoto_mean": round(float(st.mean()), 4),
        "soft_tanimoto_median": round(float(np.median(st)), 4),
        "soft_tanimoto_p25": round(float(np.percentile(st, 25)), 4),
        "soft_tanimoto_p75": round(float(np.percentile(st, 75)), 4),
        "soft_tanimoto_ge_050": round(float((st >= 0.50).mean()), 4),
        "soft_tanimoto_ge_060": round(float((st >= 0.60).mean()), 4),
        "soft_tanimoto_ge_070": round(float((st >= 0.70).mean()), 4),
        "binary_tanimoto_t050_mean": round(float(bt50.mean()), 4),
        "binary_tanimoto_t050_median": round(float(np.median(bt50)), 4),
        "binary_tanimoto_t050_ge_050": round(float((bt50 >= 0.50).mean()), 4),
        "binary_tanimoto_t050_ge_060": round(float((bt50 >= 0.60).mean()), 4),
        "binary_tanimoto_opt_threshold": round(float(opt_threshold), 3),
        "binary_tanimoto_opt_mean": round(float(bt_opt.mean()), 4),
        "binary_tanimoto_opt_median": round(float(np.median(bt_opt)), 4),
        "binary_tanimoto_opt_ge_050": round(float((bt_opt >= 0.50).mean()), 4),
        "binary_tanimoto_opt_ge_060": round(float((bt_opt >= 0.60).mean()), 4),
        "micro_pr_auc": round(micro_ap, 4),
        "micro_auroc": round(micro_auc, 4),
        "macro_pr_auc": round(macro_ap, 4) if macro_ap is not None else None,
        "macro_pr_auc_active_bits": macro_ap_n_bits,
        "ece_15bin": round(ece, 5),
        "brier_score": round(brier, 5),
        "bce_nll": round(bce, 5),
        "mean_pred_bits": round(float(p.sum(axis=1).mean()), 2),
        "mean_true_bits": round(float(y.sum(axis=1).mean()), 2),
    }


def fit_temperature_platt(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Fit global Platt/temperature scaling sigmoid(a * logit + b) minimizing BCE NLL on OOF."""
    rng = np.random.default_rng(20261204)
    n_tot = logits.size
    if n_tot > 3_000_000:
        idx = rng.choice(n_tot, size=3_000_000, replace=False)
        z = logits.ravel()[idx].astype(np.float64)
        y = targets.ravel()[idx].astype(np.float64)
    else:
        z = logits.ravel().astype(np.float64)
        y = targets.ravel().astype(np.float64)

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        s = np.clip(a * z + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        loss = float(np.mean(np.logaddexp(0.0, s) - y * s))
        diff = (p - y) / z.size
        ga = float(np.dot(diff, z))
        gb = float(np.sum(diff))
        return loss, np.array([ga, gb], dtype=np.float64)

    res = minimize(nll_and_grad, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.05, 20.0), (-5.0, 5.0)])
    return float(res.x[0]), float(res.x[1])


def select_oof_threshold(probs: np.ndarray, targets: np.ndarray) -> float:
    best_t, best_v = 0.50, -1.0
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        v = float(binary_tanimoto(probs, targets, threshold=t).mean())
        if v > best_v:
            best_v, best_t = v, t
    return best_t


def run_ridge_oof(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    folds: np.ndarray,
    X_dev: np.ndarray,
    lambdas: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast vectorized closed-form 5-fold OOF Ridge + global Platt calibration."""
    t0 = time.perf_counter()
    n, d = X_train.shape
    # Append bias column
    Xb = np.concatenate([X_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    Xb_dev = np.concatenate([X_dev, np.ones((len(X_dev), 1), dtype=np.float32)], axis=1)
    d1 = d + 1

    # Precompute full gram matrix and per-fold gram matrices so 5-fold CV is O(1) BLAS calls!
    xtx_all = Xb.T @ Xb  # (d1, d1)
    xty_all = Xb.T @ Y_train  # (d1, 4262)

    fold_xtx = []
    fold_xty = []
    for f in range(5):
        m = folds == f
        Xf = Xb[m]
        Yf = Y_train[m]
        fold_xtx.append(Xf.T @ Xf)
        fold_xty.append(Xf.T @ Yf)

    best_lam = lambdas[0]
    best_st = -1.0
    best_oof_raw = None
    lam_scores: dict[str, float] = {}

    reg_eye = np.eye(d1, dtype=np.float32)
    reg_eye[-1, -1] = 0.0  # Do not regularize bias

    for lam in lambdas:
        oof_raw = np.empty_like(Y_train, dtype=np.float32)
        for f in range(5):
            m = folds == f
            A = (xtx_all - fold_xtx[f]) + np.float32(lam) * reg_eye
            B = xty_all - fold_xty[f]
            W = np.linalg.solve(A, B)
            oof_raw[m] = Xb[m] @ W
        st = float(soft_tanimoto(np.clip(oof_raw, 0.0, 1.0), Y_train).mean())
        lam_scores[str(lam)] = round(st, 4)
        if st > best_st:
            best_st = st
            best_lam = lam
            best_oof_raw = oof_raw

    assert best_oof_raw is not None
    # Fit 5-fold ensemble on dev04 at best_lam (averaging the 5 fold models)
    dev_raw = np.zeros((len(X_dev), Y_train.shape[1]), dtype=np.float32)
    for f in range(5):
        A = (xtx_all - fold_xtx[f]) + np.float32(best_lam) * reg_eye
        B = xty_all - fold_xty[f]
        W = np.linalg.solve(A, B)
        dev_raw += (Xb_dev @ W) / 5.0

    # Fit global Platt calibration sigmoid(a * raw + b) strictly on OOF
    a, b = fit_temperature_platt(best_oof_raw, Y_train)
    oof_probs = _sigmoid_np(a * best_oof_raw + b).astype(np.float32)
    dev_probs = _sigmoid_np(a * dev_raw + b).astype(np.float32)
    info = {
        "best_lambda": float(best_lam),
        "lambda_oof_soft_tanimoto": lam_scores,
        "platt_a": round(a, 4),
        "platt_b": round(b, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return oof_probs, dev_probs, info


class ResidualFPMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 1024, dropout: float = 0.15):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.fc1(self.in_norm(x))))
        h = self.drop(h)
        h = h + self.drop(F.gelu(self.norm2(self.fc2(h))))
        return self.out(h)


def run_torch_bce_oof(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    folds: np.ndarray,
    X_dev: np.ndarray,
    *,
    kind: str = "linear",
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    threads: int = 5,
    seed: int = 20261204,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Train 5-fold OOF PyTorch BCE probe (linear or residual MLP) + OOF temperature calibration."""
    t0 = time.perf_counter()
    torch.set_num_threads(threads)
    n, d = X_train.shape
    out_dim = Y_train.shape[1]

    oof_logits = np.empty((n, out_dim), dtype=np.float32)
    dev_logits = np.zeros((len(X_dev), out_dim), dtype=np.float32)

    X_dev_t = torch.from_numpy(X_dev)
    # Initialize output bias to empirical log-odds for fast, well-calibrated convergence
    pos_rate = np.clip(Y_train.mean(axis=0), 1e-4, 1.0 - 1e-4)
    init_bias = np.log(pos_rate / (1.0 - pos_rate)).astype(np.float32)

    for f in range(5):
        torch.manual_seed(seed + f)
        rng = np.random.default_rng(seed + f)
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        if kind == "linear":
            model: nn.Module = nn.Linear(d, out_dim)
            with torch.no_grad():
                model.bias.copy_(torch.from_numpy(init_bias))
        elif kind == "mlp":
            model = ResidualFPMLP(d, out_dim, hidden_dim=1024, dropout=0.15)
            with torch.no_grad():
                model.out.bias.copy_(torch.from_numpy(init_bias))
        else:
            raise ValueError(kind)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        X_tr = torch.from_numpy(X_train[tr_idx])
        Y_tr = torch.from_numpy(Y_train[tr_idx])
        n_tr = len(tr_idx)

        model.train()
        for ep in range(epochs):
            perm = torch.from_numpy(rng.permutation(n_tr))
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb = X_tr[idx]
                yb = Y_tr[idx]
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.inference_mode():
            # Val OOF logits
            va_out = []
            X_va = torch.from_numpy(X_train[va_idx])
            for s in range(0, len(va_idx), 1024):
                va_out.append(model(X_va[s : s + 1024]).numpy())
            oof_logits[va_idx] = np.concatenate(va_out, axis=0)
            # Dev logits (average over 5 fold models)
            dv_out = []
            for s in range(0, len(X_dev), 1024):
                dv_out.append(model(X_dev_t[s : s + 1024]).numpy())
            dev_logits += np.concatenate(dv_out, axis=0) / 5.0

    a, b = fit_temperature_platt(oof_logits, Y_train)
    oof_probs = _sigmoid_np(a * oof_logits + b).astype(np.float32)
    dev_probs = _sigmoid_np(a * dev_logits + b).astype(np.float32)
    info = {
        "kind": kind,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "platt_a": round(a, 4),
        "platt_b": round(b, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return oof_probs, dev_probs, oof_logits, dev_logits, info


def _featurize_4262_chunk(smiles_list: list[str]) -> list[tuple[str, np.ndarray | None]]:
    out = []
    for smi in smiles_list:
        mol = FF.mol_from_smiles_stereo_free(smi)
        if mol is None:
            out.append((smi, None))
        else:
            out.append((smi, np.packbits(FF.compute_standard_4262(mol), bitorder="big")))
    return out


def _evaluate_candidate_ranking_dev04(
    dev_probs: np.ndarray,
    dev_mols: pd.DataFrame,
    processes: int = 5,
) -> dict[str, Any]:
    """Evaluate same-formula candidate ranking Top-1 & MRR@25 on dev04_cube using Platt-calibrated BCE dot-product."""
    t0 = time.perf_counter()
    cube_dir = INPUTS / "dev04_cube"
    base = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "orig_row", "smiles", "formula_key", "is_answer"],
    ).to_pandas()
    valid_keys = set(zip(dev_mols["dataset"], dev_mols["molecule_id"]))
    base = base[base.set_index(["dataset", "molecule_id"]).index.isin(valid_keys)].copy()

    # Load standalone ens4 and FLARE v2 channels from dev04_cube for side-by-side comparison
    ens4_ch = pq.read_table(cube_dir / "channels/ranker_ens4.parquet").to_pandas()
    flare_ch = pq.read_table(cube_dir / "channels/flare_v1_v2.parquet").to_pandas()
    base = base.merge(ens4_ch[["dataset", "molecule_id", "orig_row", "cos_ens4_zscore_mean"]], on=["dataset", "molecule_id", "orig_row"], how="left")
    base = base.merge(flare_ch[["dataset", "molecule_id", "orig_row", "flare_v2_score_fe"]], on=["dataset", "molecule_id", "orig_row"], how="left")

    # Filter to same-formula candidates matching the answer formula
    ans_rows = base[base["is_answer"]].drop_duplicates(["dataset", "molecule_id"])
    ans_fmap = dict(zip(zip(ans_rows["dataset"], ans_rows["molecule_id"]), ans_rows["formula_key"]))
    base["ans_fkey"] = [ans_fmap.get(k, 0) for k in zip(base["dataset"], base["molecule_id"])]
    sf = base[(base["ans_fkey"] > 0) & (base["formula_key"] == base["ans_fkey"])].copy()

    uniq_smiles = sorted(sf["smiles"].dropna().unique().tolist())
    chunk_size = max(512, (len(uniq_smiles) + processes * 4 - 1) // (processes * 4))
    chunks = [uniq_smiles[i : i + chunk_size] for i in range(0, len(uniq_smiles), chunk_size)]
    smi_to_idx: dict[str, int] = {}
    packed_fps: list[np.ndarray] = []

    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=get_context("spawn"),
        initializer=mp_worker_initializer,
    ) as ex:
        for res in ex.map(_featurize_4262_chunk, chunks):
            for smi, pk in res:
                if pk is not None:
                    smi_to_idx[smi] = len(packed_fps)
                    packed_fps.append(pk)

    fp_packed = np.stack(packed_fps, axis=0)  # (N_uniq, 533) uint8
    sf["fp_idx"] = sf["smiles"].map(smi_to_idx)
    sf = sf[sf["fp_idx"].notna()].copy()
    sf["fp_idx"] = sf["fp_idx"].astype(np.int32)

    mol_to_row = {(r.dataset, r.molecule_id): i for i, r in enumerate(dev_mols.itertuples(index=False))}
    p_clip = np.clip(dev_probs.astype(np.float32), 1e-5, 1.0 - 1e-5)
    log_p = np.log(p_clip)
    log_1mp = np.log(1.0 - p_clip)
    # Bernoulli log-likelihood of candidate y given predicted p:
    # sum_j [y_j * log(p_j) + (1 - y_j) * log(1 - p_j)] = const(p) + y . (log(p) - log(1-p))
    # Notice log(p) - log(1-p) is the EXACT calibrated logit!
    cal_logit = log_p - log_1mp

    mol_meta = dev_mols.set_index(["dataset", "molecule_id"])
    pubchem_only_map = mol_meta["pubchem_only"].to_dict()
    is_cho_map = mol_meta["is_cho"].to_dict()

    per_mol_records: list[dict[str, Any]] = []
    for (ds, mid), grp in sf.groupby(["dataset", "molecule_id"], sort=False):
        mi = mol_to_row[(ds, mid)]
        idxs = grp["fp_idx"].to_numpy(dtype=np.int32)
        is_ans = grp["is_answer"].to_numpy(dtype=bool)
        if not is_ans.any():
            continue
        Y_cand = np.unpackbits(fp_packed[idxs], axis=1, bitorder="big")[:, :FF.STANDARD_BITS].astype(np.float32)

        # 1. Calibrated BCE dot-product (exact Bernoulli log-likelihood up to query constant)
        bce_scores = Y_cand @ cal_logit[mi]
        # 2. Soft Tanimoto score
        pv = p_clip[mi]
        inter = Y_cand @ pv
        denom = Y_cand.sum(axis=1) + pv.sum() - inter
        st_scores = inter / np.maximum(denom, 1e-8)

        # 3. Standalone ens4 and FLARE v2
        e4_scores = grp["cos_ens4_zscore_mean"].fillna(-1e9).to_numpy(dtype=np.float64)
        fl_scores = grp["flare_v2_score_fe"].fillna(-1e9).to_numpy(dtype=np.float64)

        def _rank_metrics(sc: np.ndarray) -> tuple[float, float]:
            order = np.argsort(-sc, kind="mergesort")
            ranks = np.where(is_ans[order])[0]
            best_r = int(ranks[0]) + 1
            return (1.0 if best_r == 1 else 0.0), (1.0 / best_r if best_r <= 25 else 0.0)

        t1_bce, mrr_bce = _rank_metrics(bce_scores)
        t1_st, mrr_st = _rank_metrics(st_scores)
        t1_e4, mrr_e4 = _rank_metrics(e4_scores)
        t1_fl, mrr_fl = _rank_metrics(fl_scores)

        per_mol_records.append({
            "dataset": ds,
            "molecule_id": mid,
            "pubchem_only": bool(pubchem_only_map.get((ds, mid), False)),
            "is_cho": bool(is_cho_map.get((ds, mid), False)),
            "n_cands": int(len(idxs)),
            "t1_bce": t1_bce,
            "mrr25_bce": mrr_bce,
            "t1_st": t1_st,
            "mrr25_st": mrr_st,
            "t1_ens4": t1_e4,
            "mrr25_ens4": mrr_e4,
            "t1_flare_v2": t1_fl,
            "mrr25_flare_v2": mrr_fl,
        })

    df_r = pd.DataFrame(per_mol_records)
    slices = {
        "all_dev04": np.ones(len(df_r), dtype=bool),
        "enveda_0_4": df_r["dataset"] == "enveda_natural_products",
        "timsbench": df_r["dataset"] == "timsbench_plant_standards",
        "np_0_4": df_r["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]) & (~df_r["pubchem_only"]),
        "np_cho": df_r["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]) & (~df_r["pubchem_only"]) & df_r["is_cho"],
        "gnps_0_4": df_r["dataset"] == "gnps_timstof_stress",
    }
    summary: dict[str, Any] = {}
    for sname, mask in slices.items():
        sub = df_r[mask]
        if len(sub) == 0:
            continue
        summary[sname] = {
            "n_molecules": int(len(sub)),
            "fp_bce_dot_top1": round(float(sub["t1_bce"].mean()), 4),
            "fp_bce_dot_mrr25": round(float(sub["mrr25_bce"].mean()), 4),
            "fp_soft_tani_top1": round(float(sub["t1_st"].mean()), 4),
            "fp_soft_tani_mrr25": round(float(sub["mrr25_st"].mean()), 4),
            "standalone_ens4_top1": round(float(sub["t1_ens4"].mean()), 4),
            "standalone_ens4_mrr25": round(float(sub["mrr25_ens4"].mean()), 4),
            "standalone_flare_v2_top1": round(float(sub["t1_flare_v2"].mean()), 4),
            "standalone_flare_v2_mrr25": round(float(sub["mrr25_flare_v2"].mean()), 4),
        }
    print(f"[pg03_rank] evaluated same-formula candidate ranking in {time.perf_counter() - t0:.1f}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--processes", type=int, default=5)
    args = parser.parse_args()

    t_start = time.perf_counter()
    build_dir = OUT / "pregate_pg03_fp_ceiling"
    res_dir = ROOT / "pipeline/results/pregate_pg03_fp_ceiling"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load extracted frozen embeddings
    tr = np.load(build_dir / "train_embeddings.npz", allow_pickle=False)
    dv = np.load(build_dir / "dev04_embeddings.npz", allow_pickle=False)
    extract_manifest = json.loads((build_dir / "extract_manifest.json").read_text())

    X_tr_e4 = tr["ens4_emb"].astype(np.float32).reshape(len(tr["mol_idx"]), 4096)
    X_tr_fl = tr["flare_emb"].astype(np.float32)
    X_tr_full = np.concatenate([X_tr_e4, X_tr_fl], axis=1)
    folds = tr["fold"].astype(np.int32)
    mol_idx = tr["mol_idx"].astype(np.int64)

    X_dv_e4 = dv["ens4_emb"].astype(np.float32).reshape(len(dv["molecule_ids"]), 4096)
    X_dv_fl = dv["flare_emb"].astype(np.float32)
    X_dv_full = np.concatenate([X_dv_e4, X_dv_fl], axis=1)

    # Load ground-truth 4,262 bits for training molecules from pack
    pack_dir = INPUTS / "w13_unified_timstof_pack"
    m_pack = np.load(pack_dir / "morgan4096_packed.npy", mmap_mode="r")[mol_idx]
    mc_pack = np.load(pack_dir / "maccs166_packed.npy", mmap_mode="r")[mol_idx]
    Y_tr = FF.unpack_pack_4262(m_pack, mc_pack).astype(np.float32)
    print(f"[pg03_probe] loaded train X={X_tr_full.shape}, Y={Y_tr.shape}, dev04 X={X_dv_full.shape}", flush=True)

    # Load dev04 metadata & ground-truth answers (strictly non-CASMI)
    cube_dir = INPUTS / "dev04_cube"
    dev_mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    dev_mols = dev_mols[
        dev_mols["is_dev04"]
        & dev_mols["dataset"].isin(ALLOWED_DEV04_DATASETS)
        & dev_mols["fold"].astype(str).isin(ALLOWED_FOLDS)
    ].reset_index(drop=True)
    # Verify exact row alignment with dev04_embeddings.npz
    assert np.array_equal(dev_mols["dataset"].to_numpy(dtype=str), dv["datasets"])
    assert np.array_equal(dev_mols["molecule_id"].to_numpy(dtype=str), dv["molecule_ids"])

    # Get truth SMILES for ALL dev04 molecules from evaluation answers.parquet (covers 168/168 enveda!)
    with open(INPUTS / "evaluation/index.json") as f:
        eval_idx = json.load(f)
    ans_map: dict[tuple[str, str], tuple[str, str]] = {}
    for ds in ALLOWED_DEV04_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        ans_df = pq.read_table(ds_dir / "answers.parquet", columns=["case_id", "answer_smiles", "metric_key"]).to_pandas()
        for r in ans_df.itertuples(index=False):
            if (ds, r.case_id) not in ans_map:
                ans_map[(ds, r.case_id)] = (str(r.answer_smiles), str(r.metric_key))

    Y_dev = np.zeros((len(dev_mols), FF.STANDARD_BITS), dtype=np.float32)
    has_truth = np.zeros(len(dev_mols), dtype=bool)
    is_cho = np.zeros(len(dev_mols), dtype=bool)
    truth_keys: list[str] = []
    for i, r in enumerate(dev_mols.itertuples(index=False)):
        info = ans_map.get((r.dataset, r.molecule_id))
        if info is None:
            truth_keys.append("")
            continue
        smi, mkey = info
        truth_keys.append(mkey)
        mol = FF.mol_from_smiles_stereo_free(smi)
        if mol is not None:
            Y_dev[i] = FF.compute_standard_4262(mol).astype(np.float32)
            has_truth[i] = True
            is_cho[i] = all(a.GetAtomicNum() in (1, 6, 8) for a in mol.GetAtoms())
    dev_mols["is_cho"] = is_cho
    dev_mols["truth_key"] = truth_keys
    assert has_truth.all(), f"Missing truth SMILES for {(~has_truth).sum()} dev04 molecules"

    # Identify Enveda Condition-B live-missed subset & wave_d_s4_t1a top-1 missed subset
    live_env = pq.read_table(
        INPUTS / "track2_reach_v2/score_cache/pools/enveda_natural_products_noref_live.parquet",
        columns=["molecule_id", "condition", "key"],
    ).to_pandas()
    live_env_b = live_env[live_env["condition"] == "B"]
    env_truth_map = {
        r.molecule_id: r.truth_key
        for r in dev_mols[dev_mols["dataset"] == "enveda_natural_products"].itertuples(index=False)
    }
    env_condB_hit = set(
        live_env_b[live_env_b.apply(lambda row: env_truth_map.get(row["molecule_id"]) == row["key"], axis=1)]["molecule_id"]
    )
    is_env_condB_missed = (
        (dev_mols["dataset"] == "enveda_natural_products") & (~dev_mols["molecule_id"].isin(env_condB_hit))
    ).to_numpy()

    base_pm = pq.read_table(cube_dir / "baselines/wave_d_s4_t1a_per_mol.parquet").to_pandas()
    env_t1_hit = set(base_pm[base_pm["place_noref"] == 1]["molecule_id"])
    is_env_t1_missed = (
        (dev_mols["dataset"] == "enveda_natural_products") & (~dev_mols["molecule_id"].isin(env_t1_hit))
    ).to_numpy()
    print(
        f"[pg03_probe] enveda_0_4={int((dev_mols['dataset']=='enveda_natural_products').sum())}, "
        f"condB_missed={int(is_env_condB_missed.sum())}, top1_missed={int(is_env_t1_missed.sum())}",
        flush=True,
    )

    # 2. Fit Probes (5-fold IK14+Murcko-disjoint OOF)
    models_out: dict[str, dict[str, Any]] = {}

    # 2a. Ridge ablations
    for name, Xtr_m, Xdv_m in (
        ("ridge_ens4_only", X_tr_e4, X_dv_e4),
        ("ridge_flare_v2_only", X_tr_fl, X_dv_fl),
        ("ridge_ens4_plus_flare_v2", X_tr_full, X_dv_full),
    ):
        print(f"[pg03_probe] fitting {name}...", flush=True)
        oof_p, dev_p, info = run_ridge_oof(Xtr_m, Y_tr, folds, Xdv_m)
        opt_t = select_oof_threshold(oof_p, Y_tr)
        models_out[name] = {
            "oof_probs": oof_p,
            "dev_probs": dev_p,
            "opt_threshold": opt_t,
            "train_info": info,
        }
        print(
            f"  {name}: OOF soft_tani={soft_tanimoto(oof_p, Y_tr).mean():.4f}, "
            f"enveda_0_4 soft_tani={soft_tanimoto(dev_p[dev_mols['dataset']=='enveda_natural_products'], Y_dev[dev_mols['dataset']=='enveda_natural_products']).mean():.4f}",
            flush=True,
        )

    # 2b. Logistic-BCE Linear Probe
    print("[pg03_probe] fitting bce_linear (5-fold OOF)...", flush=True)
    oof_lin_p, dev_lin_p, oof_lin_z, dev_lin_z, info_lin = run_torch_bce_oof(
        X_tr_full, Y_tr, folds, X_dv_full, kind="linear", epochs=18, batch_size=512, lr=3e-3, weight_decay=1e-4, threads=args.threads
    )
    models_out["bce_linear_ens4_flare"] = {
        "oof_probs": oof_lin_p,
        "dev_probs": dev_lin_p,
        "opt_threshold": select_oof_threshold(oof_lin_p, Y_tr),
        "train_info": info_lin,
    }
    print(
        f"  bce_linear: OOF soft_tani={soft_tanimoto(oof_lin_p, Y_tr).mean():.4f}, "
        f"enveda_0_4 soft_tani={soft_tanimoto(dev_lin_p[dev_mols['dataset']=='enveda_natural_products'], Y_dev[dev_mols['dataset']=='enveda_natural_products']).mean():.4f}",
        flush=True,
    )

    # 2c. Residual MLP BCE Probe
    print("[pg03_probe] fitting bce_mlp (5-fold OOF)...", flush=True)
    oof_mlp_p, dev_mlp_p, oof_mlp_z, dev_mlp_z, info_mlp = run_torch_bce_oof(
        X_tr_full, Y_tr, folds, X_dv_full, kind="mlp", epochs=22, batch_size=512, lr=2e-3, weight_decay=1e-4, threads=args.threads
    )
    models_out["bce_mlp_ens4_flare"] = {
        "oof_probs": oof_mlp_p,
        "dev_probs": dev_mlp_p,
        "opt_threshold": select_oof_threshold(oof_mlp_p, Y_tr),
        "train_info": info_mlp,
    }
    print(
        f"  bce_mlp: OOF soft_tani={soft_tanimoto(oof_mlp_p, Y_tr).mean():.4f}, "
        f"enveda_0_4 soft_tani={soft_tanimoto(dev_mlp_p[dev_mols['dataset']=='enveda_natural_products'], Y_dev[dev_mols['dataset']=='enveda_natural_products']).mean():.4f}",
        flush=True,
    )

    # 2d. Calibrated Logit Blend (0.5 Linear + 0.5 MLP)
    oof_ens_z = 0.5 * oof_lin_z + 0.5 * oof_mlp_z
    dev_ens_z = 0.5 * dev_lin_z + 0.5 * dev_mlp_z
    a_e, b_e = fit_temperature_platt(oof_ens_z, Y_tr)
    oof_ens_p = _sigmoid_np(a_e * oof_ens_z + b_e).astype(np.float32)
    dev_ens_p = _sigmoid_np(a_e * dev_ens_z + b_e).astype(np.float32)
    models_out["bce_blend_linear_mlp"] = {
        "oof_probs": oof_ens_p,
        "dev_probs": dev_ens_p,
        "opt_threshold": select_oof_threshold(oof_ens_p, Y_tr),
        "train_info": {"platt_a": round(a_e, 4), "platt_b": round(b_e, 4)},
    }

    # Select best model strictly by 5-fold OOF soft Tanimoto (zero dev04 selection leakage!)
    best_model_name = max(
        models_out.keys(),
        key=lambda k: float(soft_tanimoto(models_out[k]["oof_probs"], Y_tr).mean()),
    )
    print(f"[pg03_probe] best model selected strictly by 5-fold OOF soft Tanimoto: {best_model_name}", flush=True)

    # 3. Full evaluation across OOF & all dev04 slices
    dev_slices = {
        "enveda_0_4": (dev_mols["dataset"] == "enveda_natural_products").to_numpy(),
        "enveda_0_4_condB_missed": is_env_condB_missed,
        "enveda_0_4_top1_missed": is_env_t1_missed,
        "timsbench": (dev_mols["dataset"] == "timsbench_plant_standards").to_numpy(),
        "np_0_4": (
            dev_mols["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])
            & (~dev_mols["pubchem_only"])
        ).to_numpy(),
        "np_cho": (
            dev_mols["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])
            & (~dev_mols["pubchem_only"])
            & dev_mols["is_cho"]
        ).to_numpy(),
        "gnps_0_4": (dev_mols["dataset"] == "gnps_timstof_stress").to_numpy(),
        "all_dev04": np.ones(len(dev_mols), dtype=bool),
    }

    eval_table: dict[str, Any] = {}
    for mname, mdict in models_out.items():
        opt_t = mdict["opt_threshold"]
        m_eval: dict[str, Any] = {
            "train_info": mdict["train_info"],
            "oof_train_5fold": evaluate_fp_predictions(
                mdict["oof_probs"], Y_tr, opt_threshold=opt_t, compute_macro_ap=(mname == best_model_name)
            ),
            "dev04": {},
        }
        for sname, smask in dev_slices.items():
            m_eval["dev04"][sname] = evaluate_fp_predictions(
                mdict["dev_probs"][smask],
                Y_dev[smask],
                opt_threshold=opt_t,
                compute_macro_ap=(mname == best_model_name),
            )
        eval_table[mname] = m_eval

    # 4. Same-formula candidate ranking on dev04_cube for best model
    best_dev_probs = models_out[best_model_name]["dev_probs"]
    ranking_summary = _evaluate_candidate_ranking_dev04(best_dev_probs, dev_mols, processes=args.processes)

    # 5. Export real 0-CU dev04 predicted fingerprint posteriors (float16) into worktree build/
    post_npz = build_dir / "dev04_fp_posteriors.npz"
    np.savez_compressed(
        post_npz,
        fp_probs=best_dev_probs.astype(np.float16),
        datasets=dev_mols["dataset"].to_numpy(dtype=str),
        molecule_ids=dev_mols["molecule_id"].to_numpy(dtype=str),
        folds=dev_mols["fold"].astype(str).to_numpy(dtype=str),
        model_name=np.array(best_model_name),
        opt_threshold=np.array(models_out[best_model_name]["opt_threshold"], dtype=np.float32),
    )
    post_sha = _file_sha256(post_npz)
    post_bytes = int(post_npz.stat().st_size)
    print(f"[pg03_probe] exported {post_npz} ({post_bytes / 1e6:.2f} MB, sha256={post_sha[:16]}...)", flush=True)

    # 6. Load bit-collision audit and assemble unified fp_ceiling_report.json
    bit_audit_path = res_dir / "bit_collision_audit.json"
    bit_audit = json.loads(bit_audit_path.read_text()) if bit_audit_path.exists() else {}

    report = {
        "schema_version": "pg03_fp_ceiling_report/v1",
        "casmi_files_read": 0,
        "anti_leakage": extract_manifest["anti_leakage_checks"],
        "encoders": extract_manifest["encoders"],
        "train_slice_summary": {
            k: v for k, v in extract_manifest["train"].items() if k not in ("file", "bytes", "sha256")
        },
        "best_model_by_oof_soft_tanimoto": best_model_name,
        "probe_evaluations": eval_table,
        "same_formula_candidate_ranking_dev04": ranking_summary,
        "exported_dev04_posteriors": {
            "path": str(post_npz),
            "shape": list(best_dev_probs.shape),
            "dtype": "float16",
            "bytes": post_bytes,
            "sha256": post_sha,
            "model_name": best_model_name,
        },
        "bit_collision_audit_summary": {
            "unique_stereo_free_structures": bit_audit.get("unique_stereo_free_structures"),
            "all_dev04_t070": bit_audit.get("answer_vs_same_formula_competitors", {}).get("all_dev04", {}).get("tanimoto_ge_0.70"),
            "enveda_0_4_t070": bit_audit.get("answer_vs_same_formula_competitors", {}).get("enveda_0_4", {}).get("tanimoto_ge_0.70"),
            "np_cho_t070": bit_audit.get("answer_vs_same_formula_competitors", {}).get("np_cho", {}).get("tanimoto_ge_0.70"),
            "shortlist_top25_t070": bit_audit.get("shortlist_top25_all_pairs", {}).get("tanimoto_ge_0.70"),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    report_path = res_dir / "fp_ceiling_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[pg03_probe] wrote {report_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
