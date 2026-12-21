"""Wave 8-A Part 2: Idea #36 Double-Differential Parent-to-Product Spectral Shift + SIMILE Laplacian Shift.

0 CU CPU kill-test; zero CASMI files read; <= 5 CPU cores under nice -n 10 with OMP_NUM_THREADS=1.
Writes only to this worktree's build/ and pipeline/results/track2_w8a_shift_slot/.

Leak-safety invariants:
  - In `noref` mode: hides every (molecule_id, observation_key) in `manifests/identity_exclusion.parquet`.
  - In `twins` mode: hides every (molecule_id, observation_key) in `manifests/acquisition_twins.parquet`.
  - In Condition B (`del_map`): additionally forbids any parent `best_parent_key` in `truth[molecule_id]`.
  - Every new shift feature added to `LocalIsomerSpecialist` is strictly monotone `+1` (`w >= 0`, Gate #5).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.threading_guard import mp_worker_initializer

RES_DIR = Path(__file__).resolve().parent
EVAL_DIR = OUT / "track2_w8a_shift_slot"
SIM_CACHE_PATH = EVAL_DIR / "glacier_v2_shift_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
EVAL_DATA_ROOT = INPUTS / "evaluation"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
TOP_K_SIM = 12  # Simulate parents + top-12 grounded candidates per molecule (~7,500 SMILES, <5 min on 5 cores)
N_WORKERS = 5

POS_ADDUCTS = frozenset({"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+H-H2O]+", "[M+H-2H2O]+", "[M+Na]+", "[M+K]+"})
NEG_ADDUCTS = frozenset({"[M-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-"})

SHIFT_EXTRA_FEATURES: tuple[str, ...] = (
    "dd_conserved_cos",
    "dd_gain_overlap",
    "dd_loss_overlap",
    "dd_rxn_shift_cos",
    "dd_simile_shift_cos",
    "dd_composite",
    "dd_composite_vs_pool_max",
    "dd_composite_vs_pool_second",
)
SHIFT_SCHEMA_NAME = "v1_shift"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _register_shift_schema() -> None:
    """Register temporary in-memory schema `v1_shift` with strict monotone `+1` on all 8 shift features."""
    if SHIFT_SCHEMA_NAME not in LIR.FEATURES_BY_SCHEMA:
        LIR.FEATURES_BY_SCHEMA[SHIFT_SCHEMA_NAME] = LIR.SPECIALIST_FEATURES + SHIFT_EXTRA_FEATURES
        LIR.MONOTONE_BY_SCHEMA[SHIFT_SCHEMA_NAME] = LIR.MONOTONE_POS_FEATURES | frozenset(SHIFT_EXTRA_FEATURES)


# ---------------------------------------------------------------------------
# 1. Spectrum preprocessing & Double-Differential + SIMILE Laplacian math
# ---------------------------------------------------------------------------

def _prep_spectrum(
    mzs: np.ndarray,
    ints: np.ndarray,
    precursor_mz: float | None = None,
    *,
    top_n: int = 60,
    floor: float = 0.005,
    below_prec: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter, sqrt-weight, and L2-normalize an MS2 spectrum (m/z ascending)."""
    m = np.asarray(mzs, dtype=np.float64).ravel()
    w = np.asarray(ints, dtype=np.float64).ravel()
    if len(m) == 0 or len(w) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(w) & (m > 0.0) & (w > 0.0)
    if precursor_mz is not None and math.isfinite(precursor_mz) and precursor_mz > 0.0:
        ok &= m < (precursor_mz - below_prec)
    m, w = m[ok], w[ok]
    if len(m) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mx = float(w.max())
    if mx <= 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    keep = w >= (floor * mx)
    m, w = m[keep], w[keep]
    if len(m) > top_n:
        idx = np.argpartition(w, -top_n)[-top_n:]
        m, w = m[idx], w[idx]
    order = np.argsort(m)
    m, w = m[order], np.sqrt(w[order])
    norm = float(np.linalg.norm(w))
    if norm > 0.0:
        w = w / norm
    return m, w


def _match_peaks_greedy(
    mz_a: np.ndarray,
    w_a: np.ndarray,
    mz_b: np.ndarray,
    w_b: np.ndarray,
    shift: float = 0.0,
    tol_da: float = 0.01,
    tol_ppm: float = 15.0,
) -> list[tuple[int, int]]:
    """1-to-1 greedy peak matching of mz_a against (mz_b + shift), strongest products first."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return []
    shifted_b = mz_b + shift
    pairs: list[tuple[float, int, int]] = []
    # Two-pointer scan (both sorted ascending)
    j0 = 0
    nb = len(shifted_b)
    for i, ma in enumerate(mz_a):
        tol = max(tol_da, tol_ppm * 1e-6 * ma)
        while j0 < nb and shifted_b[j0] < ma - tol:
            j0 += 1
        j = j0
        while j < nb and shifted_b[j] <= ma + tol:
            pairs.append((float(w_a[i] * w_b[j]), i, j))
            j += 1
    if not pairs:
        return []
    pairs.sort(key=lambda x: -x[0])
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matched.append((i, j))
    return matched


def _modcos(
    mz_a: np.ndarray,
    w_a: np.ndarray,
    prec_a: float,
    mz_b: np.ndarray,
    w_b: np.ndarray,
    prec_b: float,
) -> float:
    """Modified cosine similarity (direct + precursor-mass-shifted matches)."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    m0 = _match_peaks_greedy(mz_a, w_a, mz_b, w_b, shift=0.0)
    dm = prec_a - prec_b
    pairs: list[tuple[float, int, int]] = [(float(w_a[i] * w_b[j]), i, j) for i, j in m0]
    if abs(dm) > 0.02:
        ms = _match_peaks_greedy(mz_a, w_a, mz_b, w_b, shift=dm)
        pairs.extend((float(w_a[i] * w_b[j]), i, j) for i, j in ms)
    if not pairs:
        return 0.0
    pairs.sort(key=lambda x: -x[0])
    used_a: set[int] = set()
    used_b: set[int] = set()
    tot = 0.0
    for sc, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            tot += sc
    return float(min(1.0, max(0.0, tot)))


def _diff_spectrum(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed difference spectrum ΔS = S_prod - S_par on merged m/z axis."""
    matched = _match_peaks_greedy(mz_prod, w_prod, mz_par, w_par, shift=0.0)
    used_p = {i for i, _ in matched}
    used_r = {j for _, j in matched}
    out_m: list[float] = []
    out_d: list[float] = []
    for i, j in matched:
        out_m.append(0.5 * (float(mz_prod[i]) + float(mz_par[j])))
        out_d.append(float(w_prod[i]) - float(w_par[j]))
    for i in range(len(mz_prod)):
        if i not in used_p:
            out_m.append(float(mz_prod[i]))
            out_d.append(float(w_prod[i]))
    for j in range(len(mz_par)):
        if j not in used_r:
            out_m.append(float(mz_par[j]))
            out_d.append(-float(w_par[j]))
    if not out_m:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m_arr = np.asarray(out_m, dtype=np.float64)
    d_arr = np.asarray(out_d, dtype=np.float64)
    order = np.argsort(m_arr)
    return m_arr[order], d_arr[order]


def _signed_diff_cosine(
    mz_a: np.ndarray,
    d_a: np.ndarray,
    mz_b: np.ndarray,
    d_b: np.ndarray,
    *,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> tuple[float, float, float]:
    """Compute (conserved_cos, gain_overlap, loss_overlap) between two signed difference spectra."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0, 0.0, 0.0
    na = float(np.linalg.norm(d_a))
    nb = float(np.linalg.norm(d_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0, 0.0, 0.0
    # Match by |d_a * d_b| greedily
    matches = _match_peaks_greedy(mz_a, np.abs(d_a), mz_b, np.abs(d_b), shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
    dot_all = sum(float(d_a[i] * d_b[j]) for i, j in matches)
    cos_all = float(dot_all / (na * nb))

    # Positive-only (gained fragments) overlap
    pa_mask = d_a > 0.0
    pb_mask = d_b > 0.0
    gain_cos = 0.0
    if np.any(pa_mask) and np.any(pb_mask):
        ga, gb = d_a[pa_mask], d_b[pb_mask]
        nga, ngb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
        if nga > 1e-12 and ngb > 1e-12:
            gm = _match_peaks_greedy(mz_a[pa_mask], ga, mz_b[pb_mask], gb, shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
            gain_cos = float(sum(float(ga[i] * gb[j]) for i, j in gm) / (nga * ngb))

    # Negative-only (lost parent fragments) overlap
    la_mask = d_a < 0.0
    lb_mask = d_b < 0.0
    loss_cos = 0.0
    if np.any(la_mask) and np.any(lb_mask):
        la, lb = -d_a[la_mask], -d_b[lb_mask]
        nla, nlb = float(np.linalg.norm(la)), float(np.linalg.norm(lb))
        if nla > 1e-12 and nlb > 1e-12:
            lm = _match_peaks_greedy(mz_a[la_mask], la, mz_b[lb_mask], lb, shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
            loss_cos = float(sum(float(la[i] * lb[j]) for i, j in lm) / (nla * nlb))

    return float(np.clip(cos_all, -1.0, 1.0)), float(np.clip(gain_cos, 0.0, 1.0)), float(np.clip(loss_cos, 0.0, 1.0))


def _rxn_shifted_profile(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
    delta_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract parent peaks m_P that appear shifted to (m_P + delta_m) in the product spectrum."""
    if len(mz_prod) == 0 or len(mz_par) == 0 or abs(delta_m) < 0.02:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    # Match mz_prod against (mz_par + delta_m)
    matches = _match_peaks_greedy(mz_prod, w_prod, mz_par, w_par, shift=delta_m, tol_da=0.015, tol_ppm=20.0)
    if not matches:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m_out = np.array([float(mz_par[j]) for _, j in matches], dtype=np.float64)
    w_out = np.array([math.sqrt(float(w_prod[i] * w_par[j])) for i, j in matches], dtype=np.float64)
    order = np.argsort(m_out)
    m_out, w_out = m_out[order], w_out[order]
    nrm = float(np.linalg.norm(w_out))
    if nrm > 0.0:
        w_out = w_out / nrm
    return m_out, w_out


def _simile_laplacian_shift_profile(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
    *,
    max_peaks: int = 32,
    bin_da: float = 0.05,
    max_shift: float = 250.0,
) -> dict[int, float]:
    """Deterministic SIMILE-style Laplacian mass-delta alignment profile (pure NumPy, zero trained weights).

    Implements the core mass-difference graph alignment principle of SIMILE (Treen et al. 2022,
    biorack/simile, BSD-3-Clause):
      1. Keep top `max_peaks` peaks of each spectrum.
      2. Form pairwise mass-difference graphs `D_prod[i, i'] = mz_prod[i] - mz_prod[i']` and
         `D_par[j, j'] = mz_par[j] - mz_par[j']`.
      3. Two peak pairs (i->j) and (i'->j') reinforce each other when their internal neutral-loss
         transitions match (`|D_prod[i,i'] - D_par[j,j']| <= tol`, equivalently their mass shifts
         `mz_prod[i] - mz_par[j]` and `mz_prod[i'] - mz_par[j']` agree within `bin_da`).
      4. Build the normalized Laplacian affinity score over quantized shift bins `δ = round((mz_prod[i] - mz_par[j]) / bin_da)`,
         weighted by `w_prod[i] * w_par[j]` and smoothed by the number of coherent transition paths
         (degree-normalized Laplacian coherence `c(δ) = sum_pairs w_i w_j * sqrt(deg(δ))`).
    Returns a sparse normalized shift-profile dict `{shift_bin: weight}`.
    """
    if len(mz_prod) == 0 or len(mz_par) == 0:
        return {}
    if len(mz_prod) > max_peaks:
        idx = np.argpartition(w_prod, -max_peaks)[-max_peaks:]
        mz_p, w_p = mz_prod[idx], w_prod[idx]
    else:
        mz_p, w_p = mz_prod, w_prod
    if len(mz_par) > max_peaks:
        idx = np.argpartition(w_par, -max_peaks)[-max_peaks:]
        mz_r, w_r = mz_par[idx], w_par[idx]
    else:
        mz_r, w_r = mz_par, w_par

    # Pairwise shift matrix (n_p, n_r) and weight matrix
    shifts = mz_p[:, None] - mz_r[None, :]
    weights = w_p[:, None] * w_r[None, :]
    valid = np.abs(shifts) <= max_shift
    if not np.any(valid):
        return {}
    s_bins = np.rint(shifts[valid] / bin_da).astype(np.int64)
    w_vals = weights[valid]

    # Accumulate weight and count (coherence degree) per shift bin
    uniq_bins, inv = np.unique(s_bins, return_inverse=True)
    bin_w = np.bincount(inv, weights=w_vals)
    bin_cnt = np.bincount(inv).astype(np.float64)
    # Laplacian coherence boost: shifts supported by >= 2 coherent fragment transitions get sqrt(degree)
    # while isolated coincidences (degree == 1) are downweighted.
    coherence = bin_w * np.sqrt(np.maximum(bin_cnt - 0.5, 0.5))
    nrm = float(np.linalg.norm(coherence))
    if nrm <= 1e-12:
        return {}
    coherence = coherence / nrm
    # Keep top 40 shift bins
    if len(uniq_bins) > 40:
        top_i = np.argpartition(coherence, -40)[-40:]
        uniq_bins = uniq_bins[top_i]
        coherence = coherence[top_i]
    return {int(b): float(v) for b, v in zip(uniq_bins, coherence) if v > 1e-6}


def _sparse_cos(a: Mapping[int, float], b: Mapping[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for k, va in a.items():
        vb = b.get(k)
        if vb is not None:
            dot += va * vb
        else:
            # Allow +-1 bin (0.05 Da) jitter with 0.5 weight
            vb1 = b.get(k - 1, 0.0) + b.get(k + 1, 0.0)
            if vb1 > 0.0:
                dot += 0.5 * va * vb1
    return float(min(1.0, max(0.0, dot)))


def compute_double_diff_features(
    q_mz: np.ndarray,
    q_w: np.ndarray,
    ref_p_mz: np.ndarray,
    ref_p_w: np.ndarray,
    sim_c_mz: np.ndarray,
    sim_c_w: np.ndarray,
    sim_p_mz: np.ndarray,
    sim_p_w: np.ndarray,
    delta_m_rxn: float,
) -> tuple[float, float, float, float, float]:
    """Compute (dd_conserved_cos, dd_gain_overlap, dd_loss_overlap, dd_rxn_shift_cos, dd_simile_shift_cos)."""
    if len(q_mz) == 0 or len(ref_p_mz) == 0 or len(sim_c_mz) == 0 or len(sim_p_mz) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    # (a) Conserved-peak double-differential shift
    dm_obs_m, dm_obs_d = _diff_spectrum(q_mz, q_w, ref_p_mz, ref_p_w)
    dm_sim_m, dm_sim_d = _diff_spectrum(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w)
    c_cos, g_ov, l_ov = _signed_diff_cosine(dm_obs_m, dm_obs_d, dm_sim_m, dm_sim_d)

    # (b) Reaction-shifted peak double-differential alignment (+Δm_rxn)
    if abs(delta_m_rxn) > 0.02:
        rm_obs, rw_obs = _rxn_shifted_profile(q_mz, q_w, ref_p_mz, ref_p_w, delta_m_rxn)
        rm_sim, rw_sim = _rxn_shifted_profile(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w, delta_m_rxn)
        if len(rm_obs) > 0 and len(rm_sim) > 0:
            rm = _match_peaks_greedy(rm_obs, rw_obs, rm_sim, rw_sim, shift=0.0, tol_da=0.015, tol_ppm=20.0)
            rxn_cos = float(min(1.0, max(0.0, sum(float(rw_obs[i] * rw_sim[j]) for i, j in rm))))
        else:
            rxn_cos = 0.0
    else:
        # For regioisomers (Δm_rxn == 0), reaction-shifted alignment reduces to conserved gain overlap
        rxn_cos = g_ov

    # (c) SIMILE-style deterministic Laplacian mass-delta shift alignment
    prof_obs = _simile_laplacian_shift_profile(q_mz, q_w, ref_p_mz, ref_p_w)
    prof_sim = _simile_laplacian_shift_profile(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w)
    sim_cos = _sparse_cos(prof_obs, prof_sim)

    return c_cos, g_ov, l_ov, rxn_cos, sim_cos


# ---------------------------------------------------------------------------
# 2. CPU GLACIER v2 simulation worker (<= 5 cores, OMP_NUM_THREADS=1)
# ---------------------------------------------------------------------------

def _sim_worker(args: tuple[str, list[tuple[str, str]]]) -> list[tuple[str, str, list[float], list[float]]]:
    """Simulate a chunk of (molecule_key, smiles) for polarity ('pos' or 'neg') on 1 CPU thread."""
    polarity, items = args
    import torch
    torch.set_num_threads(1)
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / ("s3_arm3_v2.pt" if polarity == "pos" else "s3_neg_v2.pt")
    adduct = "[M+H]+" if polarity == "pos" else "[M-H]-"
    model = GT.load_checkpoint(ckpt, threads=1, device="cpu")
    out: list[tuple[str, str, list[float], list[float]]] = []
    batch_sz = 16
    for i in range(0, len(items), batch_sz):
        batch = items[i : i + batch_sz]
        smis = [s for _, s in batch]
        energies = [35.0] * len(batch)
        try:
            sims = GT.simulate_timstof(model, smis, energies, adduct=adduct, instrument="timsTOF", batch_size=len(batch), device="cpu")
        except Exception:
            sims = [None] * len(batch)
            for j, s in enumerate(smis):
                try:
                    sims[j] = GT.simulate_timstof(model, [s], [35.0], adduct=adduct, instrument="timsTOF", batch_size=1, device="cpu")[0]
                except Exception:
                    sims[j] = None
        for (key, _), sim in zip(batch, sims):
            if sim is None or len(sim.mz) == 0:
                out.append((key, polarity, [], []))
            else:
                mz_p, w_p = _prep_spectrum(sim.mz, sim.intensity, top_n=80, floor=0.002)
                # Store raw squared weights (so sqrt recovers w_p)
                out.append((key, polarity, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
    return out


def load_or_build_sim_cache(
    needed: dict[tuple[str, str], str],  # (molecule_key, polarity) -> smiles
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load existing GLACIER v2 simulations from read-only stores + local cache, simulate missing on CPU."""
    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if SIM_CACHE_PATH.is_file():
        df = pq.read_table(SIM_CACHE_PATH).to_pandas()
        for r in df.itertuples(index=False):
            m = np.asarray(r.mz, dtype=np.float64)
            w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
            nrm = float(np.linalg.norm(w))
            if nrm > 0.0:
                w = w / nrm
            sims[(str(r.molecule_key), str(r.polarity))] = (m, w)
        _log(f"Loaded {len(sims):,} cached simulations from {SIM_CACHE_PATH}")

    # Check read-only GLACIER v2 stores for any still-missing keys
    missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    if missing:
        pos_want = {k for k, pol in missing if pol == "pos"}
        neg_want = {k for k, pol in missing if pol == "neg"}
        new_rows: list[tuple[str, str, list[float], list[float]]] = []
        for pol, want, sdir in (
            ("pos", pos_want, GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("neg", neg_want, GLACIER_V2_NEG_STORE / "MH_neg"),
        ):
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol) not in sims]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol) in sims:
                        continue
                    mz_p, w_p = _prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    sims[(k, pol)] = (mz_p, w_p)
                    new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        _log(f"Found {len(new_rows):,} additional simulations in read-only GLACIER v2 stores")
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    else:
        new_rows = []

    if missing:
        by_pol: dict[str, list[tuple[str, str]]] = {"pos": [], "neg": []}
        for (k, pol), smi in sorted(missing.items()):
            by_pol[pol].append((k, smi))
        _log(f"Simulating {len(missing):,} missing SMILES on CPU ({len(by_pol['pos']):,} pos, {len(by_pol['neg']):,} neg, workers={N_WORKERS})")
        t0 = time.time()
        tasks: list[tuple[str, list[tuple[str, str]]]] = []
        for pol in ("pos", "neg"):
            arr = by_pol[pol]
            if not arr:
                continue
            chunk_sz = max(32, (len(arr) + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
            for i in range(0, len(arr), chunk_sz):
                tasks.append((pol, arr[i : i + chunk_sz]))
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            done_n = 0
            for part in ex.map(_sim_worker, tasks):
                new_rows.extend(part)
                for k, pol, m_list, i_list in part:
                    m = np.asarray(m_list, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(i_list, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, pol)] = (m, w)
                done_n += len(part)
                if done_n % 1000 < 200 or done_n == len(missing):
                    _log(f"  simulated {done_n:,}/{len(missing):,} ({time.time() - t0:.1f}s)")

    if new_rows:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        # Merge with existing cache if present
        all_rows = []
        seen_kp: set[tuple[str, str]] = set()
        for k, pol, m_list, i_list in new_rows:
            if (k, pol) not in seen_kp:
                seen_kp.add((k, pol))
                all_rows.append({"molecule_key": k, "polarity": pol, "mz": m_list, "intensity": i_list})
        if SIM_CACHE_PATH.is_file():
            old_df = pq.read_table(SIM_CACHE_PATH).to_pandas()
            for r in old_df.itertuples(index=False):
                kp = (str(r.molecule_key), str(r.polarity))
                if kp not in seen_kp:
                    seen_kp.add(kp)
                    all_rows.append({"molecule_key": kp[0], "polarity": kp[1], "mz": list(r.mz), "intensity": list(r.intensity)})
        out_df = pd.DataFrame(all_rows)
        DC._atomic_write_parquet(SIM_CACHE_PATH, out_df)
        _log(f"Saved {len(out_df):,} simulations to {SIM_CACHE_PATH}")

    return sims


# ---------------------------------------------------------------------------
# 3. Query spectra, leak-safe parent reference lookup, exact masses
# ---------------------------------------------------------------------------

def load_query_spectra_and_hides(ref: REF.Reference) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, str], set[int]]]:
    """Load dev04 query spectra and per-(dataset, mode) hidden (mol_idx, spec_idx) sets."""
    q_specs: dict[str, list[dict[str, Any]]] = {}
    hide_by_ds_mode: dict[tuple[str, str], tuple[dict[str, int], np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_root = EVAL_DATA_ROOT / ds
        subdirs = [p for p in ds_root.iterdir() if p.is_dir() and (p / "queries" / "up_to_3_spectra.parquet").is_file()]
        sub = sorted(subdirs)[0]
        sp_df = pq.read_table(
            sub / "queries" / "up_to_3_spectra.parquet",
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        ).to_pandas()
        mids_ds: list[str] = []
        for mid, grp in sp_df.groupby("molecule_id", sort=False):
            m = str(mid)
            mids_ds.append(m)
            lst = []
            for r in grp.itertuples(index=False):
                adduct = str(r.adduct)
                pol = "pos" if adduct in POS_ADDUCTS else ("neg" if adduct in NEG_ADDUCTS else None)
                if pol is None:
                    continue
                pmz = float(r.precursor_mz)
                mz_p, w_p = _prep_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, precursor_mz=pmz)
                if len(mz_p) > 0:
                    lst.append({"adduct": adduct, "polarity": pol, "precursor_mz": pmz, "mz": mz_p, "w": w_p})
            q_specs[m] = lst
        mol_pos = {m: i for i, m in enumerate(mids_ds)}
        for mode in MODES:
            hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
            if not hp.is_file():
                raise FileNotFoundError(f"Missing leak-safe hide file: {hp}")
            codes, _ = LM.read_hide(hp, mids_ds, ref)
            hide_by_ds_mode[(ds, mode)] = (mol_pos, codes)
    _log(f"Loaded query spectra for {len(q_specs):,} dev04 molecules + leak-safe hide tables")
    return q_specs, hide_by_ds_mode


def _is_hidden(codes: np.ndarray, mol_idx: int, spec_idx: int, ref_n: int) -> bool:
    if len(codes) == 0 or mol_idx < 0:
        return False
    code = mol_idx * ref_n + spec_idx
    pos = int(np.searchsorted(codes, code))
    return pos < len(codes) and int(codes[pos]) == code


def _exact_mass_map(smiles_set: Sequence[str]) -> dict[str, float]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    out: dict[str, float] = {}
    for s in smiles_set:
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[s] = float(Descriptors.ExactMolWt(m))
    return out


# ---------------------------------------------------------------------------
# 4. Attach double-differential features & evaluate
# ---------------------------------------------------------------------------

def attach_shift_features(
    items_by: Mapping[str, list[dict[str, Any]]],
    ref: REF.Reference,
    q_specs: Mapping[str, list[dict[str, Any]]],
    hide_by_ds_mode: Mapping[tuple[str, str], tuple[dict[str, int], np.ndarray]],
    parent_smiles: Mapping[str, str],
    sims: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    mass_map: Mapping[str, float],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Compute leak-safe double-differential shift features for all items in noref and twins."""
    out_by: dict[str, list[dict[str, Any]]] = {}
    # Cache preprocessed reference spectra by spec_idx
    ref_spec_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def _get_ref_spec(sidx: int) -> tuple[np.ndarray, np.ndarray, float]:
        got = ref_spec_cache.get(sidx)
        if got is not None:
            return got
        st_p = int(ref.spectrum_peak_starts[sidx])
        en_p = int(ref.spectrum_peak_starts[sidx + 1])
        pmz = float(ref.spectrum_precursor_mz[sidx])
        mz_p, w_p = _prep_spectrum(ref.peak_mz[st_p:en_p], ref.peak_intensity[st_p:en_p], precursor_mz=pmz)
        ref_spec_cache[sidx] = (mz_p, w_p, pmz)
        return mz_p, w_p, pmz

    # Pre-index reference key positions for all parent_keys
    all_pkeys = sorted(parent_smiles)
    pkey_idx_map = dict(zip(all_pkeys, ref.key_index(all_pkeys).tolist()))

    diag_regio_pairs = 0
    diag_regio_diff_nonzero = 0
    diag_regio_dd_wins = 0
    diag_regio_gl_wins = 0
    diag_regio_total_pos_vs_neg = 0

    for mode in MODES:
        new_items: list[dict[str, Any]] = []
        n_scored = 0
        n_total = 0
        for it in items_by[mode]:
            mid = str(it["molecule_id"])
            ds = str(it["dataset"])
            tkeys = it["tkeys"]
            q_list = q_specs.get(mid, [])
            mol_pos, hide_codes = hide_by_ds_mode[(ds, mode)]
            m_idx = mol_pos.get(mid, -1)

            def _score_pool(novs: list[dict[str, Any]], X_v1: np.ndarray, is_cond_b: bool) -> tuple[list[dict[str, Any]], np.ndarray]:
                nonlocal n_scored, n_total, diag_regio_pairs, diag_regio_diff_nonzero
                nonlocal diag_regio_dd_wins, diag_regio_gl_wins, diag_regio_total_pos_vs_neg
                n = len(novs)
                if n == 0:
                    return [], np.zeros((0, len(LIR.FEATURES_BY_SCHEMA[SHIFT_SCHEMA_NAME])), dtype=np.float64)
                n_total += n
                # Identify top-K by sp_plus_f (same subset we simulated)
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                top_set = set(np.argsort(-sp_arr, kind="mergesort")[:TOP_K_SIM].tolist())

                # Cache best leak-safe reference spectrum for (parent_key, query_spec_idx) within this molecule
                best_par_ref: dict[tuple[str, int], tuple[np.ndarray, np.ndarray] | None] = {}

                c_cos_arr = np.zeros(n, dtype=np.float64)
                g_ov_arr = np.zeros(n, dtype=np.float64)
                l_ov_arr = np.zeros(n, dtype=np.float64)
                rxn_arr = np.zeros(n, dtype=np.float64)
                sim_arr = np.zeros(n, dtype=np.float64)

                for idx, g in enumerate(novs):
                    if idx not in top_set or not q_list:
                        continue
                    pk = g.get("best_parent_key")
                    if not pk:
                        continue
                    pk = str(pk)
                    # Leak guard for Condition B: never use deleted truth key as parent reference!
                    if is_cond_b and pk in tkeys:
                        continue
                    p_ref_idx = pkey_idx_map.get(pk, -1)
                    if p_ref_idx < 0:
                        continue
                    ck = str(g["key"])
                    c_smi = str(g.get("smiles", ""))
                    p_smi = parent_smiles.get(pk, "")
                    m_c = mass_map.get(c_smi)
                    m_p = mass_map.get(p_smi)
                    dm_rxn = (m_c - m_p) if (m_c is not None and m_p is not None) else 0.0

                    # Aggregate across the molecule's query spectra (mean over valid query spectra)
                    vals = []
                    for qi, qs in enumerate(q_list):
                        pol = qs["polarity"]
                        sim_c = sims.get((ck, pol))
                        sim_p = sims.get((pk, pol))
                        if sim_c is None or sim_p is None or len(sim_c[0]) == 0 or len(sim_p[0]) == 0:
                            continue
                        cache_k = (pk, qi)
                        if cache_k not in best_par_ref:
                            acode = ref.adduct_code.get(qs["adduct"], -1)
                            if acode < 0:
                                best_par_ref[cache_k] = None
                            else:
                                st_g, en_g = ref.groups([p_ref_idx], [acode])
                                s0, s1 = int(st_g[0]), int(en_g[0])
                                best_sc = -1.0
                                best_sp = None
                                for sidx in range(s0, min(s1, s0 + 25)):
                                    if _is_hidden(hide_codes, m_idx, sidx, ref.n):
                                        continue
                                    rmz, rw, rpmz = _get_ref_spec(sidx)
                                    if len(rmz) == 0:
                                        continue
                                    mc = _modcos(qs["mz"], qs["w"], qs["precursor_mz"], rmz, rw, rpmz)
                                    if mc > best_sc:
                                        best_sc = mc
                                        best_sp = (rmz, rw)
                                best_par_ref[cache_k] = best_sp
                        par_ref = best_par_ref[cache_k]
                        if par_ref is None:
                            continue
                        vals.append(compute_double_diff_features(
                            qs["mz"], qs["w"], par_ref[0], par_ref[1],
                            sim_c[0], sim_c[1], sim_p[0], sim_p[1], dm_rxn,
                        ))
                    if vals:
                        n_scored += 1
                        arr_v = np.mean(vals, axis=0)
                        c_cos_arr[idx] = arr_v[0]
                        g_ov_arr[idx] = arr_v[1]
                        l_ov_arr[idx] = arr_v[2]
                        rxn_arr[idx] = arr_v[3]
                        sim_arr[idx] = arr_v[4]

                comp = 0.25 * (np.maximum(0.0, c_cos_arr) + g_ov_arr + rxn_arr + sim_arr)
                comp_vs_max = comp - float(comp.max()) if n > 0 else np.zeros(0)
                comp_vs_sec = LIR._vs_second(comp)

                # Same-parent regioisomer differentiation diagnostic (Condition B noref)
                if mode == "noref" and is_cond_b:
                    by_pk: dict[str, list[int]] = {}
                    for idx, g in enumerate(novs):
                        pk = g.get("best_parent_key")
                        if pk and comp[idx] > 0.0:
                            by_pk.setdefault(str(pk), []).append(idx)
                    for pk, idxs in by_pk.items():
                        if len(idxs) < 2:
                            continue
                        diag_regio_pairs += 1
                        vals_c = comp[idxs]
                        if float(vals_c.max() - vals_c.min()) > 1e-6:
                            diag_regio_diff_nonzero += 1
                        pos_i = [i for i in idxs if str(novs[i]["key"]) in tkeys]
                        neg_i = [i for i in idxs if str(novs[i]["key"]) not in tkeys]
                        for pi in pos_i:
                            for ni in neg_i:
                                diag_regio_total_pos_vs_neg += 1
                                if comp[pi] > comp[ni]:
                                    diag_regio_dd_wins += 1
                                if float(novs[pi].get("glacier_v2", 0.0)) > float(novs[ni].get("glacier_v2", 0.0)):
                                    diag_regio_gl_wins += 1

                extra = np.column_stack([
                    c_cos_arr, g_ov_arr, l_ov_arr, rxn_arr, sim_arr,
                    comp, comp_vs_max, comp_vs_sec,
                ])
                X_new = np.nan_to_num(np.hstack([X_v1, extra]), nan=0.0, posinf=0.0, neginf=0.0)
                return novs, X_new

            novA, XA = _score_pool(it["novA"], it["XA"], is_cond_b=False)
            novB, XB = _score_pool(it["novB"], it["XB"], is_cond_b=True)
            new_it = dict(it)
            new_it["novA"] = novA
            new_it["novB"] = novB
            new_it["XA"] = XA
            new_it["XB"] = XB
            new_items.append(new_it)
        out_by[mode] = new_items
        _log(f"[{mode}] Double-differential shift features computed: {n_scored:,}/{n_total:,} candidate rows non-zero")

    diag = {
        "same_parent_groups_ge2": diag_regio_pairs,
        "same_parent_groups_with_nonzero_variance": diag_regio_diff_nonzero,
        "same_parent_pos_vs_neg_pairs": diag_regio_total_pos_vs_neg,
        "dd_composite_pairwise_acc": round(diag_regio_dd_wins / max(diag_regio_total_pos_vs_neg, 1), 4),
        "glacier_v2_pairwise_acc": round(diag_regio_gl_wins / max(diag_regio_total_pos_vs_neg, 1), 4),
    }
    return out_by, diag


def main() -> int:
    t0 = time.time()
    _register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()

    items_v1: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        it = P2.build_items(st, "live", mode, "v1")
        pA, pB, diag = P2.run_oof(it, "v1")
        items_v1[mode] = it
        probs_v1[mode] = (pA, pB)
        _log(f"Baseline OOF live/v1/{mode}: AUROC={diag['mean_np_auroc']} AP={diag['mean_np_ap']}")

    # Load reference library and dev04 query spectra + leak-safe hide tables
    ref = REF.Reference()
    q_specs, hide_by_ds_mode = load_query_spectra_and_hides(ref)

    # Collect needed parent keys and top-K candidate keys + polarities
    all_parent_keys: set[str] = set()
    cand_smiles: dict[str, str] = {}
    needed_pairs: dict[tuple[str, str], str] = {}  # (key, polarity) -> smiles (filled after parent SMILES lookup)
    needed_pkeys_pol: set[tuple[str, str]] = set()
    needed_ckeys_pol: set[tuple[str, str]] = set()

    for mode in MODES:
        for it in items_v1[mode]:
            mid = str(it["molecule_id"])
            pols = {qs["polarity"] for qs in q_specs.get(mid, [])}
            if not pols:
                continue
            for novs in (it["novA"], it["novB"]):
                if not novs:
                    continue
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                for idx in np.argsort(-sp_arr, kind="mergesort")[:TOP_K_SIM]:
                    g = novs[int(idx)]
                    pk = g.get("best_parent_key")
                    if not pk:
                        continue
                    pk = str(pk)
                    ck = str(g["key"])
                    all_parent_keys.add(pk)
                    cand_smiles[ck] = str(g.get("smiles", ""))
                    for pol in pols:
                        needed_pkeys_pol.add((pk, pol))
                        needed_ckeys_pol.add((ck, pol))

    # Resolve parent SMILES from cleaned combined.parquet
    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_parent_keys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)
    _log(f"Resolved SMILES for {len(parent_smiles):,}/{len(all_parent_keys):,} unique parent keys")

    for pk, pol in needed_pkeys_pol:
        if pk in parent_smiles:
            needed_pairs[(pk, pol)] = parent_smiles[pk]
    for ck, pol in needed_ckeys_pol:
        if ck in cand_smiles and cand_smiles[ck]:
            needed_pairs[(ck, pol)] = cand_smiles[ck]

    sims = load_or_build_sim_cache(needed_pairs)

    all_smis = sorted(set(parent_smiles.values()) | set(cand_smiles.values()))
    mass_map = _exact_mass_map(all_smis)

    # Attach double-differential shift features
    items_sh, regio_diag = attach_shift_features(items_v1, ref, q_specs, hide_by_ds_mode, parent_smiles, sims, mass_map)
    _log(f"Regioisomer same-parent diagnostic: {regio_diag}")

    # 5-fold OOF on v1_shift (monotone +1 enforced)
    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    oof_sh: dict[str, Any] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_sh[mode], SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        oof_sh[mode] = diag
        _log(f"Shift OOF live/v1_shift/{mode}: AUROC={diag['mean_np_auroc']} AP={diag['mean_np_ap']} mono_ok={diag['all_monotone_logit_weights_ge_0']}")

    # Evaluate on reach_v3_fixed, reach_v3_p12, and best decoupled #37 policy (slot1_unp=0.09, slot1_pro=0.16, slot2=0.14)
    v3_picks = json.loads(
        (ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "placement_selection.json").read_text(encoding="utf-8")
    )["live_v1"]["picks"]

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    for mode in MODES:
        # Baselines (v1)
        _reg("live_v1_reachv2", mode, P2.apply_policy(items_v1[mode], probs_v1[mode][0], probs_v1[mode][1], P2.REACH_V2_POLICY))
        _reg("live_v1_nested_t3t2", mode, P2.compose_nested(st, items_v1[mode], probs_v1[mode][0], probs_v1[mode][1], v3_picks, "final"))
        _reg("reach_v3_fixed", mode, P2.apply_policy(items_v1[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_FIXED))
        _reg("reach_v3_p12", mode, P2.apply_policy(items_v1[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_P12))
        _reg("idea37_s09_p16_s214", mode, P1.apply_decoupled_policy(
            items_v1[mode], probs_v1[mode][0], probs_v1[mode][1],
            slot1_unpromoted=0.09, slot1_promoted=0.16, slot2=0.14,
        ))

        # Idea #36 (v1_shift) on same policies
        _reg("shift_on_reach_v3_fixed", mode, P2.apply_policy(items_sh[mode], probs_sh[mode][0], probs_sh[mode][1], P1.REACH_V3_FIXED))
        _reg("shift_on_reach_v3_p12", mode, P2.apply_policy(items_sh[mode], probs_sh[mode][0], probs_sh[mode][1], P1.REACH_V3_P12))
        _reg("shift_on_idea37_s09_p16_s214", mode, P1.apply_decoupled_policy(
            items_sh[mode], probs_sh[mode][0], probs_sh[mode][1],
            slot1_unpromoted=0.09, slot1_promoted=0.16, slot2=0.14,
        ))

    # Also test Idea #37 nested selection with harm guard matching reach_v3_p12 (-0.00048, within judge dirs -0.0005)
    # on BOTH v1 and v1_shift
    def _nested_decoupled(items_n, pA_n, pB_n, schema_name: str, harm_guard: float):
        inner = P2.run_inner_oof(items_n, schema_name)
        P2.assert_no_selection_leak(inner)
        grid = [
            {"slot1_unp": 0.16, "slot1_pro": 0.16, "slot2": 0.16},
            {"slot1_unp": 0.12, "slot1_pro": 0.12, "slot2": 0.12},
        ]
        for s1 in (0.08, 0.09, 0.10, 0.12):
            for s2 in (0.14, 0.16, 0.18, 0.20):
                grid.append({"slot1_unp": s1, "slot1_pro": 0.16, "slot2": s2})
        picks = {}
        for f in [*map(str, FOLDS), "all"]:
            it_s, pA_s, pB_s = P2.selection_inputs(f, items_n, pA_n, pB_n, inner)
            sel = np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f]) if f != "all" else np.isin(fold_arr, [str(x) for x in FOLDS])
            ref_s = P2.slice_summary(P2.per_molecule_frame(st, P2.apply_policy(it_s, pA_s, pB_s, P2.REACH_V2_POLICY), "noref"), masks, sel)
            best_c, best_v = {"slot1_unp": 0.12, "slot1_pro": 0.12, "slot2": 0.12}, -1e9
            for c in grid:
                fr = P2.per_molecule_frame(st, P1.apply_decoupled_policy(it_s, pA_s, pB_s, slot1_unpromoted=c["slot1_unp"], slot1_promoted=c["slot1_pro"], slot2=c["slot2"]), "noref")
                s = P2.slice_summary(fr, masks, sel)
                feas = (
                    s["dev_0_4"]["H_top1"] >= 0.0
                    and s["dev_0_4"]["gen_A"] <= 2.0
                    and s["np_0_4"]["H"] >= harm_guard
                    and s["dev_pubchem_only"]["H"] >= P2.SEL_MAX_PUBCHEM_HARM
                    and s["enveda_0_4"]["H"] >= P2.SEL_MAX_SUB_COND_A
                    and s["enveda_0_4"]["net25"] >= ref_s["enveda_0_4"]["net25"] - 1e-12
                )
                if feas and s["np_annotated"]["net25"] > best_v + 1e-12:
                    best_v = s["np_annotated"]["net25"]
                    best_c = c
            picks[f] = best_c
        return picks

    picks_37_h48 = _nested_decoupled(items_v1["noref"], probs_v1["noref"][0], probs_v1["noref"][1], "v1", -0.00048)
    _log(f"Nested #37 (harm_guard=-0.00048) picks: {picks_37_h48}")
    for mode in MODES:
        out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
        for row_it, a, b in zip(items_v1[mode], probs_v1[mode][0], probs_v1[mode][1]):
            cfg = picks_37_h48[str(row_it["fold"])] if row_it["fold"] in FOLDS else picks_37_h48["all"]
            r = P1.apply_decoupled_policy([row_it], [a], [b], slot1_unpromoted=cfg["slot1_unp"], slot1_promoted=cfg["slot1_pro"], slot2=cfg["slot2"])
            for k in out:
                out[k].extend(r[k])
        _reg("idea37_nested_h48", mode, out)

    # Judge official records for shift_on_reach_v3_p12, idea37_s09_p16_s214, and idea37_nested_h48
    judge_out: dict[str, Any] = {}
    for name, src_items in (
        ("shift_on_reach_v3_p12", items_sh),
        ("idea37_s09_p16_s214", items_v1),
        ("idea37_nested_h48", items_v1),
    ):
        judge_out[name] = {}
        for mode in MODES:
            root = P1.write_variant_dirs(st, name, mode, src_items[mode], results[name][mode])
            rec = P1.run_judge_lao(name, root, mode)
            judge_out[name][f"lao_{mode}"] = {
                "verdict": rec["verdict"],
                "np_annotated": rec["slices"]["np_annotated"],
                "enveda_0_4": rec["slices"]["enveda_0_4"],
                "dev_pubchem_only": rec["slices"]["dev_pubchem_only"],
                "dev_0_4": rec["slices"]["dev_0_4"],
            }
        rec_d = P1.run_judge_dirs(name, EVAL_DIR / "variants" / name)
        judge_out[name]["dirs_condA"] = {"verdict": rec_d.get("verdict"), "reasons": rec_d.get("reasons")}
        _log(f"judge {name}: " + ", ".join(f"{k}={v.get('verdict')}" for k, v in judge_out[name].items()))

    paired: dict[str, Any] = {}
    for cand in ("shift_on_reach_v3_fixed", "shift_on_reach_v3_p12", "shift_on_idea37_s09_p16_s214", "idea37_s09_p16_s214", "idea37_nested_h48"):
        for ref_n in ("live_v1_reachv2", "live_v1_nested_t3t2", "reach_v3_fixed", "reach_v3_p12"):
            paired[f"{cand}__vs__{ref_n}"] = {
                mode: P2.paired_table(frames[cand][mode], frames[ref_n][mode], masks)
                for mode in MODES
            }

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "top_k_sim": TOP_K_SIM,
        "n_unique_parents_resolved": len(parent_smiles),
        "n_unique_sim_pairs_cached": len(sims),
        "regioisomer_same_parent_diagnostic": regio_diag,
        "oof_v1_shift": oof_sh,
        "nested_37_h48_picks": picks_37_h48,
        "variants": {
            name: {mode: P2.slice_summary(frames[name][mode], masks) for mode in MODES}
            for name in frames
        },
        "paired": paired,
        "judge": judge_out,
    }
    out_p = RES_DIR / "part2_double_diff_shift_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
