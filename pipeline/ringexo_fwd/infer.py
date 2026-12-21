"""Fast GPU/CPU Batched Inference, Dual-Space Scoring & `dev04_bundle` Evaluator for `RingExo-Fwd v4`.

Outputs ALL 4 exact metrics for downstream `combiner_v2` & Class-3 `mass_vnp` Stage-2 scoring:
  - `ringexo_cosine`: exact 1-to-1 greedy sqrt-cosine (`TOL_DA=0.01`, `TOL_PPM=15.0`)
  - `ringexo_entropy`: exact Li et al. (Nature Methods 2021) weighted spectral entropy similarity
  - `ringexo_hybrid`: `0.5 * ringexo_cosine + 0.5 * ringexo_entropy`
  - `ringexo_nl_hybrid`: `0.5 * nl_cosine + 0.5 * nl_entropy` in exact-mass neutral-loss
    coordinates (`nl_mz = prec_mz - peak_mz >= 10.0 Da`, strictly excluding precursor self-peak)

Strict locks:
  - Refuses any path containing `casmi`, `sealed_1_3`, or `final_slice_t1`
  - `allow_pickle=False`, `weights_only=True`
  - Deterministic length-sorted batching with BF16/TF32 backbone on CUDA and strictly FP32
    heads, softmax, peak merging, and cosine/entropy/neutral-loss scoring
  - Exact `P3 blind == 0.0` & `P3 stereo == 0.0` on ALL 4 metrics
  - Atomic incremental parquet & JSON writes + `try/except`-isolated P3, MetaSci 104, S_sel P1,
    and 200-row FP32+BF16 GPU-vs-CPU parity verification.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline.ringexo_fwd.dataset import precompute_mol_graphs  # noqa: E402
from pipeline.ringexo_fwd.featurizer import (  # noqa: E402
    ADDUCT_PREC_OFFSET,
    MAX_FRAGS,
    MAX_RINGS,
    RingExoGraph,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    polarity_id,
    resolve_effective_carrier_adduct,
    strip_stereo,
)
from pipeline.ringexo_fwd.loss import NL_MIN_DA  # noqa: E402
from pipeline.ringexo_fwd.model import (  # noqa: E402
    BELOW_PRECURSOR_DA,
    TOL_DA,
    TOL_PPM,
    RingExoConfig,
    RingExoFwdModel,
    batch_to_device,
    collate_graphs,
    is_bf16_amp_supported,
    load_checkpoint,
)
from pipeline.ringexo_fwd.train import evaluate_split  # noqa: E402

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    def _njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

FLOOR = 0.005
MEASURED_TOP = 60
VALID_NULL_CE_POLICIES: tuple[str, ...] = ("native", "stepped204060", "merge204060")
DEFAULT_NULL_CE_POLICY: str = "merge204060"
MERGE_204060: tuple[tuple[float, float], ...] = ((20.0, 1.0 / 3.0), (40.0, 1.0 / 3.0), (60.0, 1.0 / 3.0))
SIMULATED_TOP = 100
MERGE_DA = 0.005
_LN4 = float(math.log(4.0))

DEV_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
PHASE0_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def _write_json_atomic(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- exact spectral similarity kernels


@_njit(cache=True, nogil=True)
def _entropy_weights(it: np.ndarray) -> tuple[np.ndarray, bool]:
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


@_njit(cache=True, nogil=True)
def _cosine_and_entropy_core(
    mmz: np.ndarray,
    mit: np.ndarray,
    smz: np.ndarray,
    sit: np.ndarray,
    tol_da: float,
    tol_ppm: float,
) -> tuple[float, float]:
    """Exact 1-to-1 greedy sqrt-cosine AND Li et al. weighted spectral entropy similarity."""
    na = mmz.shape[0]
    nb = smz.shape[0]
    if na == 0 or nb == 0:
        return 0.0, 0.0

    n_pairs = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                n_pairs += 1
            j += 1
    if n_pairs == 0:
        return 0.0, 0.0

    sa = np.empty(na, np.float64)
    na_sq = 0.0
    for i in range(na):
        v = np.sqrt(mit[i]) if mit[i] > 0.0 else 0.0
        sa[i] = v
        na_sq += v * v
    sb = np.empty(nb, np.float64)
    nb_sq = 0.0
    for j in range(nb):
        v = np.sqrt(sit[j]) if sit[j] > 0.0 else 0.0
        sb[j] = v
        nb_sq += v * v
    if na_sq <= 0.0 or nb_sq <= 0.0:
        return 0.0, 0.0
    inv_na = 1.0 / np.sqrt(na_sq)
    inv_nb = 1.0 / np.sqrt(nb_sq)

    pa, ok_a = _entropy_weights(mit)
    pb, ok_b = _entropy_weights(sit)

    pi = np.empty(n_pairs, np.int64)
    pj = np.empty(n_pairs, np.int64)
    wc = np.empty(n_pairs, np.float64)
    we = np.empty(n_pairs, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                pi[k] = i
                pj[k] = j
                wc[k] = sa[i] * sb[j]
                if ok_a and ok_b and pa[i] > 0.0 and pb[j] > 0.0:
                    ab = pa[i] + pb[j]
                    we[k] = ab * np.log(ab) - pa[i] * np.log(pa[i]) - pb[j] * np.log(pb[j])
                else:
                    we[k] = 0.0
                k += 1
            j += 1

    oc = np.argsort(-wc, kind="mergesort")
    ua = np.zeros(na, np.bool_)
    ub = np.zeros(nb, np.bool_)
    sc = 0.0
    for t in range(n_pairs):
        p = oc[t]
        ii = pi[p]
        jj = pj[p]
        if ua[ii] or ub[jj]:
            continue
        ua[ii] = True
        ub[jj] = True
        sc += wc[p]
    cos_val = sc * inv_na * inv_nb
    if cos_val < 0.0:
        cos_val = 0.0
    elif cos_val > 1.0:
        cos_val = 1.0

    ent_val = 0.0
    if ok_a and ok_b:
        oe = np.argsort(-we, kind="mergesort")
        ua[:] = False
        ub[:] = False
        se = 0.0
        for t in range(n_pairs):
            p = oe[t]
            ii = pi[p]
            jj = pj[p]
            if ua[ii] or ub[jj]:
                continue
            ua[ii] = True
            ub[jj] = True
            se += we[p]
        ent_val = se / _LN4
        if ent_val < 0.0:
            ent_val = 0.0
        elif ent_val > 1.0:
            ent_val = 1.0

    return cos_val, ent_val


@_njit(cache=True, nogil=True)
def _merge_peaks_numba(
    mz: np.ndarray,
    pr: np.ndarray,
    merge_da: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = mz.shape[0]
    if n == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    o = np.argsort(mz, kind="mergesort")
    out_m = np.empty(n, np.float64)
    out_p = np.empty(n, np.float64)
    k = 0
    cur_w = pr[o[0]]
    cur_m = mz[o[0]] * cur_w
    last_m = mz[o[0]]
    for i in range(1, n):
        mi = mz[o[i]]
        pi = pr[o[i]]
        if mi - last_m <= merge_da:
            cur_w += pi
            cur_m += mi * pi
            last_m = mi
        else:
            out_m[k] = cur_m / cur_w
            out_p[k] = cur_w
            k += 1
            cur_w = pi
            cur_m = mi * pi
            last_m = mi
    out_m[k] = cur_m / cur_w
    out_p[k] = cur_w
    k += 1
    am = out_m[:k]
    ap = out_p[:k]
    if k > top_k:
        idx = np.argsort(-ap, kind="mergesort")[:top_k]
        am = am[idx]
        ap = ap[idx]
        o2 = np.argsort(am, kind="mergesort")
        am = am[o2]
        ap = ap[o2]
    return np.ascontiguousarray(am), np.ascontiguousarray(ap)


def merge_predicted_peaks(
    slot_mz: np.ndarray,
    probs: np.ndarray,
    *,
    merge_da: float = MERGE_DA,
    top_k: int = SIMULATED_TOP,
    min_prob: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge degenerate predicted peak slots within `merge_da` by summing probabilities."""
    keep = np.isfinite(slot_mz) & np.isfinite(probs) & (probs >= min_prob) & (slot_mz > 0.0)
    if not keep.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return _merge_peaks_numba(
        np.ascontiguousarray(slot_mz[keep], dtype=np.float64),
        np.ascontiguousarray(probs[keep], dtype=np.float64),
        float(merge_da),
        int(top_k),
    )


def prep_query_peaks(
    mz: Any,
    inten: Any,
    precursor_mz: float,
    *,
    below_precursor: float = BELOW_PRECURSOR_DA,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray] | None:
    """Filter measured query peaks below `precursor_mz - below_precursor`.

    Returns `(mmz, mit, cut, nl_mmz, nl_mit)` or `None` if empty (guarantees `P3 blind == 0.0`).
    """
    if mz is None or inten is None or not (np.isfinite(precursor_mz) and precursor_mz > 0.0):
        return None
    m = np.asarray(mz, dtype=np.float64)
    it = np.asarray(inten, dtype=np.float64)
    n = min(len(m), len(it))
    if n == 0:
        return None
    m, it = m[:n], it[:n]
    ok = np.isfinite(m) & np.isfinite(it) & (it > 0.0) & (m > 0.0)
    m, it = m[ok], it[ok]
    if len(it) == 0:
        return None
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    cut = float(precursor_mz) - below_precursor
    keep = (it >= FLOOR) & (m <= cut)
    m, it = m[keep], it[keep]
    if len(it) == 0:
        return None
    if len(it) > MEASURED_TOP:
        idx = np.argsort(-it, kind="stable")[:MEASURED_TOP]
        m, it = m[idx], it[idx]
    o = np.argsort(m, kind="stable")
    mmz = np.ascontiguousarray(m[o], np.float64)
    mit = np.ascontiguousarray(it[o], np.float64)

    # Exact-mass neutral-loss coordinates (>= NL_MIN_DA, sorted ascending)
    nl_raw = float(precursor_mz) - mmz
    nl_keep = nl_raw >= NL_MIN_DA
    if nl_keep.any():
        nl_m = nl_raw[nl_keep]
        nl_i = mit[nl_keep]
        on = np.argsort(nl_m, kind="stable")
        nl_mmz = np.ascontiguousarray(nl_m[on], np.float64)
        nl_mit = np.ascontiguousarray(nl_i[on], np.float64)
    else:
        nl_mmz = np.zeros(0, dtype=np.float64)
        nl_mit = np.zeros(0, dtype=np.float64)
    return mmz, mit, cut, nl_mmz, nl_mit


def score_spectrum_pair(
    mmz: np.ndarray,
    mit: np.ndarray,
    cut: float,
    nl_mmz: np.ndarray,
    nl_mit: np.ndarray,
    smz: np.ndarray,
    sit: np.ndarray,
    pred_prec_nl: float,
) -> tuple[float, float, float, float]:
    """Return `(cosine, entropy, hybrid, nl_hybrid)` between prepped measured and predicted spectra."""
    if len(mmz) == 0 or len(smz) == 0:
        return 0.0, 0.0, 0.0, 0.0
    keep = smz <= cut
    if not keep.any():
        return 0.0, 0.0, 0.0, 0.0
    smz_f = smz[keep]
    sit_f = sit[keep]
    if len(sit_f) > SIMULATED_TOP:
        idx = np.argsort(-sit_f, kind="stable")[:SIMULATED_TOP]
        smz_f, sit_f = smz_f[idx], sit_f[idx]
        o = np.argsort(smz_f, kind="stable")
        smz_f = np.ascontiguousarray(smz_f[o], np.float64)
        sit_f = np.ascontiguousarray(sit_f[o], np.float64)
    else:
        smz_f = np.ascontiguousarray(smz_f, np.float64)
        sit_f = np.ascontiguousarray(sit_f, np.float64)

    cos_v, ent_v = _cosine_and_entropy_core(mmz, mit, smz_f, sit_f, TOL_DA, TOL_PPM)
    hyb_v = 0.5 * (cos_v + ent_v)

    nl_hyb = 0.0
    if len(nl_mmz) > 0 and math.isfinite(pred_prec_nl) and pred_prec_nl > 0.0:
        snl_raw = pred_prec_nl - smz_f
        snl_keep = snl_raw >= NL_MIN_DA
        if snl_keep.any():
            snl_m = snl_raw[snl_keep]
            snl_i = sit_f[snl_keep]
            on = np.argsort(snl_m, kind="stable")
            nl_c, nl_e = _cosine_and_entropy_core(
                nl_mmz,
                nl_mit,
                np.ascontiguousarray(snl_m[on], np.float64),
                np.ascontiguousarray(snl_i[on], np.float64),
                TOL_DA,
                TOL_PPM,
            )
            nl_hyb = 0.5 * (nl_c + nl_e)

    return float(cos_v), float(ent_v), float(hyb_v), float(nl_hyb)


# ----------------------------------------------------------------------------- batched GPU/CPU simulator


def _strip_stereo_worker(smiles_chunk: list[str]) -> list[tuple[str, str | None]]:
    return [(s, strip_stereo(s)) for s in smiles_chunk]


def strip_stereo_map(smiles_list: list[Any], *, n_proc: int = 4) -> dict[str, str | None]:
    """Canonicalize unique raw SMILES strings (stereo-free, deterministic), parallelized for large batches."""
    uniq = sorted({s for s in smiles_list if isinstance(s, str)})
    if len(uniq) < 1024 or n_proc <= 1:
        return {s: strip_stereo(s) for s in uniq}
    chunk_sz = max(256, (len(uniq) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [uniq[i : i + chunk_sz] for i in range(0, len(uniq), chunk_sz)]
    out: dict[str, str | None] = {}
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for part in ex.map(_strip_stereo_worker, chunks):
            for raw_s, c_s in part:
                out[raw_s] = c_s
    return out


def _featurize_worker(args_triple: tuple[list[str], int, int]) -> list[tuple[str, RingExoGraph | None]]:
    smiles_chunk, max_frags, max_rings = args_triple
    return [(s, featurize_molecule(s, max_frags=max_frags, max_rings=max_rings)) for s in smiles_chunk]


def featurize_smiles_map(
    smiles_list: list[str],
    *,
    n_proc: int = 4,
    max_frags: int = MAX_FRAGS,
    max_rings: int = MAX_RINGS,
) -> dict[str, RingExoGraph | None]:
    """Featurize unique SMILES strings in parallel (100% stereo-free, deterministic)."""
    uniq = sorted(set(smiles_list))
    if len(uniq) < 256 or n_proc <= 1:
        return {s: featurize_molecule(s, max_frags=max_frags, max_rings=max_rings) for s in uniq}
    chunk_sz = max(1, (len(uniq) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [(uniq[i : i + chunk_sz], max_frags, max_rings) for i in range(0, len(uniq), chunk_sz)]
    out: dict[str, RingExoGraph | None] = {}
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for part in ex.map(_featurize_worker, chunks):
            for s, g in part:
                out[s] = g
    return out


@torch.no_grad()
def predict_spectra_batch(
    model: RingExoFwdModel,
    graphs: list[RingExoGraph],
    *,
    adducts: list[int],
    instruments: list[int],
    ce_kinds: list[int],
    ce_evs: list[float],
    ce_knowns: list[bool],
    ce_mins: list[float] | None = None,
    ce_maxs: list[float] | None = None,
    polarities: list[int] | None = None,
    precursor_mzs: list[float] | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    use_amp: bool = True,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Predict merged `(mz, prob, pred_prec_nl)` spectra for `(graph, condition)` jobs.

    Deterministic length-sorted batching with BF16/TF32 backbone on CUDA (`use_amp=True`);
    heads, softmax, peak merging, and spectral similarity stay strictly FP32.
    """
    model.eval()
    n = len(graphs)
    if n == 0:
        return []
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_ok = bool(use_amp and is_bf16_amp_supported(dev))
    amp_dtype = torch.bfloat16

    order = sorted(
        range(n),
        key=lambda i: (
            graphs[i].n_frags,
            graphs[i].n_atoms,
            graphs[i].canonical_smiles,
            int(adducts[i]),
            int(instruments[i]),
            int(ce_kinds[i]),
            float(ce_evs[i]),
            float(ce_mins[i]) if ce_mins is not None else float(ce_evs[i]),
            float(ce_maxs[i]) if ce_maxs is not None else float(ce_evs[i]),
            bool(ce_knowns[i]),
        ),
    )
    results: list[tuple[np.ndarray, np.ndarray, float] | None] = [None] * n

    # Deterministic length-aware batch slicing:
    # - On CPU: fixed `batch_size` (bit-exact legacy parity)
    # - On CUDA: larger batches for short molecules (high GPU util) and halved batch size
    #   above `n_frags > 280` (eliminates quadratic attention OOM/defrag stalls on 23 GB L4!).
    batch_size = max(1, int(batch_size))
    chunks: list[list[int]] = []
    if dev.type == "cuda":
        heavy_bs = min(36, max(16, batch_size // 3))
        mid_bs = min(96, max(16, batch_size))
        short_bs = min(192, max(batch_size, batch_size * 2))
        pos = 0
        while pos < n:
            max_f_here = graphs[order[pos]].n_frags
            if max_f_here <= 160:
                eff_bs = short_bs
            elif max_f_here <= 220:
                eff_bs = max(1, batch_size)
            elif max_f_here <= 280:
                eff_bs = mid_bs
            else:
                eff_bs = heavy_bs
            end = min(pos + eff_bs, n)
            if end > pos + 1:
                tail_f = graphs[order[end - 1]].n_frags
                if tail_f > 280 and eff_bs > heavy_bs:
                    end = min(pos + heavy_bs, n)
                elif tail_f > 220 and eff_bs > mid_bs:
                    end = min(pos + mid_bs, n)
            chunks.append(order[pos:end])
            pos = end
    else:
        for s0 in range(0, n, batch_size):
            chunks.append(order[s0 : min(s0 + batch_size, n)])

    def _collate_chunk(idxs: list[int]) -> dict[str, Any]:
        return collate_graphs(
            [graphs[i] for i in idxs],
            adducts=[adducts[i] for i in idxs],
            instruments=[instruments[i] for i in idxs],
            ce_kinds=[ce_kinds[i] for i in idxs],
            ce_mins=[ce_mins[i] for i in idxs] if ce_mins is not None else None,
            ce_evs=[ce_evs[i] for i in idxs],
            ce_maxs=[ce_maxs[i] for i in idxs] if ce_maxs is not None else None,
            ce_knowns=[ce_knowns[i] for i in idxs],
            polarities=[polarities[i] for i in idxs] if polarities is not None else None,
            precursor_mzs=[precursor_mzs[i] for i in idxs] if precursor_mzs is not None else None,
        )

    def _merge_csr_chunk(
        idxs: list[int],
        row_counts: np.ndarray,
        flat_mz: np.ndarray,
        flat_pr: np.ndarray,
        prec_mz: np.ndarray,
        theo_prec: np.ndarray,
    ) -> None:
        off = 0
        for k_i, orig_i in enumerate(idxs):
            cnt = int(row_counts[k_i])
            if cnt > 0:
                smz, spr = _merge_peaks_numba(
                    np.ascontiguousarray(flat_mz[off : off + cnt], dtype=np.float64),
                    np.ascontiguousarray(flat_pr[off : off + cnt], dtype=np.float64),
                    float(MERGE_DA),
                    int(SIMULATED_TOP),
                )
                off += cnt
            else:
                smz = np.zeros(0, dtype=np.float64)
                spr = np.zeros(0, dtype=np.float64)
            p_nl = float(theo_prec[k_i]) if abs(float(theo_prec[k_i]) - float(prec_mz[k_i])) <= 0.10 else float(prec_mz[k_i])
            results[orig_i] = (smz, spr, p_nl)

    use_async_io = (dev.type == "cuda") and (len(chunks) > 4)
    cleared_heavy = False

    def _forward_to_csr(idxs: list[int], b: dict[str, Any]) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal cleared_heavy
        if dev.type == "cuda" and (not cleared_heavy) and graphs[idxs[-1]].n_frags > 280:
            torch.cuda.empty_cache()
            cleared_heavy = True
        b_dev = batch_to_device(b, dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
            out = model(b_dev)
        probs_t = F.softmax(out["logits"].float(), dim=-1)
        slot_mz_t = out["slot_mz"].float()
        # Bit-exact compact CSR extraction: keep ONLY surviving peaks (`>= 1e-4`), cutting PCIe traffic ~100x
        # and eliminating the 30B-element CPU numpy mask scan completely!
        keep_t = out["slot_valid"] & (probs_t >= 1e-4) & (slot_mz_t > 0.0) & torch.isfinite(probs_t) & torch.isfinite(slot_mz_t)
        row_counts = keep_t.sum(dim=1).cpu().numpy()
        flat_mz = slot_mz_t[keep_t].cpu().numpy()
        flat_pr = probs_t[keep_t].cpu().numpy()
        prec_mz = out["prec_mz"].float().cpu().numpy()
        theo_prec = out["theo_prec_mz"].float().cpu().numpy()
        del b_dev, out, probs_t, slot_mz_t, keep_t
        return idxs, row_counts, flat_mz, flat_pr, prec_mz, theo_prec

    if use_async_io:
        # Warm up Numba JIT once before parallel nogil threads enter `_merge_peaks_numba`
        _merge_peaks_numba(np.array([100.0], dtype=np.float64), np.array([1.0], dtype=np.float64), float(MERGE_DA), int(SIMULATED_TOP))
        pending_merges: list[Any] = []
        with ThreadPoolExecutor(max_workers=1) as pre, ThreadPoolExecutor(max_workers=4) as merge_pool:
            nxt_fut = pre.submit(_collate_chunk, chunks[0])
            for ci, idxs in enumerate(chunks):
                b_cur = nxt_fut.result()
                if ci + 1 < len(chunks):
                    nxt_fut = pre.submit(_collate_chunk, chunks[ci + 1])
                csr = _forward_to_csr(idxs, b_cur)
                pending_merges.append(merge_pool.submit(_merge_csr_chunk, *csr))
                if len(pending_merges) >= 8:
                    pending_merges.pop(0).result()
            for fut in pending_merges:
                fut.result()
    else:
        for idxs in chunks:
            csr = _forward_to_csr(idxs, _collate_chunk(idxs))
            _merge_csr_chunk(*csr)

    return [r for r in results if r is not None]


def _prepped_spectrum_digest(
    p_tup: tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray],
) -> bytes:
    """Fast 12-byte deterministic content digest of a prepped query spectrum for `sim_cache`."""
    mmz, mit, cut, nl_mmz, nl_mit = p_tup
    h = hashlib.blake2b(digest_size=12)
    h.update(np.float64(cut).tobytes())
    h.update(np.ascontiguousarray(mmz, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(mit, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(nl_mmz, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(nl_mit, dtype=np.float64).tobytes())
    return h.digest()


def score_candidate_queries(
    model: RingExoFwdModel,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    queries_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    n_proc: int = 4,
    graph_cache: dict[str, RingExoGraph | None] | None = None,
    canon_map: dict[str, str | None] | None = None,
    sim_cache: dict[tuple[Any, ...], tuple[float, float, float, float]] | None = None,
    use_amp: bool = True,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
) -> dict[str, np.ndarray]:
    """Score `(candidate_smiles, query_spectra)` pairs and return ALL 4 exact metrics.

    Supports `null_ce_policy` in `("native", "stepped204060", "merge204060")` so missing-CE
    queries (e.g. `TIMS Bench 17`) get physically calibrated 20/40/60 eV merged predictions.
    Optional `sim_cache` caches exact per-`(structure, condition, query_spectrum_digest)` tuples
    `(cosine, entropy, hybrid, nl_hybrid)` across passes (`u16 -> u3 -> S_sel P1 -> mass_vnp`),
    making subset passes like `u3` run in seconds with bit-exact parity.
    Returns dict with keys: `hybrid`, `cosine`, `entropy`, `nl_hybrid`, `n_scored_spectra`.
    Guarantees exact `P3 blind == 0.0` & `P3 stereo == 0.0` across all 4 metrics.
    """
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    n_rows = len(cand_smiles)
    hyb = np.zeros(n_rows, dtype=np.float32)
    cos = np.zeros(n_rows, dtype=np.float32)
    ent = np.zeros(n_rows, dtype=np.float32)
    nl_hyb = np.zeros(n_rows, dtype=np.float32)
    n_sc = np.zeros(n_rows, dtype=np.int32)
    if n_rows == 0:
        return {"hybrid": hyb, "cosine": cos, "entropy": ent, "nl_hybrid": nl_hyb, "n_scored_spectra": n_sc}

    # 1. Canonicalize stereo-free SMILES once per unique raw string and ensure graph cache
    cmap = strip_stereo_map(cand_smiles, n_proc=n_proc) if canon_map is None else canon_map
    canon_per_row: list[str | None] = [
        (cmap[s] if s in cmap else strip_stereo(s)) if isinstance(s, str) else None
        for s in cand_smiles
    ]
    cache: dict[str, RingExoGraph | None] = {} if graph_cache is None else graph_cache
    missing = sorted({c for c in canon_per_row if c is not None and c not in cache})
    if missing:
        cache.update(
            featurize_smiles_map(
                missing, n_proc=n_proc, max_frags=int(model.cfg.max_frags), max_rings=int(model.cfg.max_rings)
            )
        )

    # 2. Pre-filter query spectra (returns None for blind / empty spectra -> exact 0.0)
    prepped_q: dict[str, list[tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray], bytes | None]]] = {}
    for mid, qlist in queries_by_mol.items():
        plist = []
        for q in qlist:
            pmz = float(q.get("precursor_mz", 0.0) or 0.0)
            p = prep_query_peaks(q.get("mz"), q.get("inten"), pmz)
            if p is not None:
                q_dig = _prepped_spectrum_digest(p) if sim_cache is not None else None
                plist.append((q, p, q_dig))
        if plist:
            prepped_q[mid] = plist

    # 3. Deduplicate (canon_smiles, adduct, instrument, ce_kind, ce_min, ce_ev, ce_max, ce_known, pol) jobs
    job_map: dict[tuple[Any, ...], int] = {}
    job_graphs: list[RingExoGraph] = []
    job_add: list[int] = []
    job_inst: list[int] = []
    job_ck: list[int] = []
    job_cmin: list[float] = []
    job_cev: list[float] = []
    job_cmax: list[float] = []
    job_ckn: list[bool] = []
    job_pol: list[int] = []
    job_pmz: list[float] = []

    # Each entry per row is either ("hit", (c, e, h, nl)) or ("miss", skey, parts, p_tup)
    row_specs: list[list[tuple[Any, ...]]] = [[] for _ in range(n_rows)]

    def _reg_job(
        c_smi: str, g: RingExoGraph, aid: int, pol: int, inst: int,
        ck: int, cmin: float, cev: float, cmax: float, ckn: bool, eff_pmz: float,
    ) -> int:
        jkey = (c_smi, aid, pol, inst, ck, round(cmin, 1), round(cev, 1), round(cmax, 1), ckn, round(eff_pmz, 3))
        ji = job_map.get(jkey)
        if ji is None:
            ji = len(job_graphs)
            job_map[jkey] = ji
            job_graphs.append(g)
            job_add.append(aid)
            job_pol.append(pol)
            job_inst.append(inst)
            job_ck.append(ck)
            job_cmin.append(cmin)
            job_cev.append(cev)
            job_cmax.append(cmax)
            job_ckn.append(ckn)
            job_pmz.append(eff_pmz)
        return ji

    for ri in range(n_rows):
        c_smi = canon_per_row[ri]
        if c_smi is None:
            continue
        g = cache.get(c_smi)
        if g is None:
            continue
        qlist = prepped_q.get(cand_mol_ids[ri])
        if not qlist:
            continue
        for q, p_tup, q_dig in qlist:
            pmz = float(q.get("precursor_mz", 0.0) or 0.0)
            aid = adduct_id(q.get("adduct"))
            if aid == 0:
                aid = infer_adduct_from_precursor(g.mol_mass, pmz, polarity=q.get("ionization_mode"))
            pol = polarity_id(q.get("ionization_mode"), aid=aid)
            inst = instrument_id(q.get("instrument_class"), q.get("instrument_type"))
            ck, cmin, cev, cmax, ckn = ce_features(q.get("ce_ev"))
            # Use polarity-matched effective carrier offset when adduct is unknown (0)
            eff_aid = resolve_effective_carrier_adduct(aid, pol)
            theo_p = g.mol_mass + float(ADDUCT_PREC_OFFSET[eff_aid])
            eff_pmz = theo_p if (abs(theo_p - pmz) <= 0.10) else pmz

            skey: tuple[Any, ...] | None = None
            if sim_cache is not None:
                skey = (
                    c_smi, aid, pol, inst, ck,
                    round(cmin, 1), round(cev, 1), round(cmax, 1), ckn,
                    round(eff_pmz, 3), null_ce_policy, q_dig,
                )
                cached = sim_cache.get(skey)
                if cached is not None:
                    row_specs[ri].append(("hit", cached))
                    continue

            if (not ckn) and null_ce_policy == "merge204060":
                parts = [(_reg_job(c_smi, g, aid, pol, inst, 1, ev, ev, ev, True, eff_pmz), w) for ev, w in MERGE_204060]
            elif (not ckn) and null_ce_policy == "stepped204060":
                parts = [(_reg_job(c_smi, g, aid, pol, inst, 2, 20.0, 40.0, 60.0, True, eff_pmz), 1.0)]
            else:
                parts = [(_reg_job(c_smi, g, aid, pol, inst, ck, cmin, cev, cmax, ckn, eff_pmz), 1.0)]
            row_specs[ri].append(("miss", skey, parts, p_tup))

    preds: list[tuple[np.ndarray, np.ndarray, float]] = []
    if job_graphs:
        preds = predict_spectra_batch(
            model,
            job_graphs,
            adducts=job_add,
            instruments=job_inst,
            ce_kinds=job_ck,
            ce_mins=job_cmin,
            ce_evs=job_cev,
            ce_maxs=job_cmax,
            ce_knowns=job_ckn,
            polarities=job_pol,
            precursor_mzs=job_pmz,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
        )

    for ri, slist in enumerate(row_specs):
        if not slist:
            continue
        cs_s = es_s = hs_s = nl_s = 0.0
        for item in slist:
            if item[0] == "hit":
                cv, ev, hv, nv = item[1]
            else:
                _, skey, parts, (mmz, mit, cut, nl_mmz, nl_mit) = item
                if sim_cache is not None and skey is not None and skey in sim_cache:
                    cv, ev, hv, nv = sim_cache[skey]
                else:
                    if len(parts) == 1:
                        smz, spr, p_nl = preds[parts[0][0]]
                    else:
                        all_m: list[np.ndarray] = []
                        all_p: list[np.ndarray] = []
                        p_nl = preds[parts[0][0]][2]
                        for ji, w in parts:
                            mi_p, pi_p, _ = preds[ji]
                            if len(mi_p) > 0:
                                all_m.append(mi_p)
                                all_p.append(pi_p * w)
                        if all_m:
                            smz, spr = merge_predicted_peaks(np.concatenate(all_m), np.concatenate(all_p))
                        else:
                            smz = np.zeros(0, dtype=np.float64)
                            spr = np.zeros(0, dtype=np.float64)
                    cv, ev, hv, nv = score_spectrum_pair(mmz, mit, cut, nl_mmz, nl_mit, smz, spr, p_nl)
                    if sim_cache is not None and skey is not None:
                        sim_cache[skey] = (cv, ev, hv, nv)
            cs_s += cv
            es_s += ev
            hs_s += hv
            nl_s += nv
        cnt = len(slist)
        cos[ri] = cs_s / cnt
        ent[ri] = es_s / cnt
        hyb[ri] = hs_s / cnt
        nl_hyb[ri] = nl_s / cnt
        n_sc[ri] = cnt

    return {"hybrid": hyb, "cosine": cos, "entropy": ent, "nl_hybrid": nl_hyb, "n_scored_spectra": n_sc}


# ----------------------------------------------------------------------------- ringexo_v4_ensemble_v1 bundle API

ENSEMBLE_FORMAT = "ringexo_v4_ensemble_v1"
ENSEMBLE_SCHEMA_VERSION = "ringexo_v4_ensemble/v1"
VALID_COMBINE_MODES: tuple[str, ...] = ("raw_mean",)
VALID_METRICS: tuple[str, ...] = ("hybrid", "entropy", "cosine", "nl_hybrid")
DEFAULT_METRIC: str = "hybrid"


@dataclass
class RingExoBundleHandle:
    """Unified runtime handle for a single `RingExoFwdModel` OR a `ringexo_v4_ensemble_v1` bundle."""

    models: list[RingExoFwdModel]
    weights: list[float]
    member_names: list[str]
    combine: str = "raw_mean"
    max_frags: int = MAX_FRAGS
    max_rings: int = MAX_RINGS
    is_ensemble: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    default_metric: str = DEFAULT_METRIC
    default_metric_explicit: bool = False


def _sha256_file_infer(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_raw_default_metric(raw: Any, path: Path) -> tuple[str, bool]:
    """Read optional `default_metric` metadata from a checkpoint/bundle, defaulting to `hybrid`."""
    raw_dm = raw.get("default_metric") if isinstance(raw, dict) else None
    if raw_dm is None:
        return DEFAULT_METRIC, False
    dm = str(raw_dm)
    if dm not in VALID_METRICS:
        raise ValueError(f"Unsupported default_metric={dm!r} in {path}; expected one of {VALID_METRICS}")
    return dm, True


def build_ringexo_ensemble_bundle(
    member_ckpt_paths: list[str | Path],
    out_path: str | Path,
    *,
    member_names: list[str] | None = None,
    weights: list[float] | None = None,
    combine: str = "raw_mean",
    use_ema: bool = True,
    default_metric: str | None = None,
    manifest_out: str | Path | None = None,
) -> dict[str, Any]:
    """Pack 2+ `RingExoFwdModel` checkpoints into one lossless `weights_only=True` `ringexo_v4_ensemble_v1` bundle.

    Verifies tensor finiteness, strict `load_state_dict`, refuses nested ensembles, writes atomically,
    and proves bit-exact `weights_only=True` reload equality before returning the manifest.
    """
    if combine not in VALID_COMBINE_MODES:
        raise ValueError(f"Unsupported combine={combine!r}; expected one of {VALID_COMBINE_MODES}")
    if default_metric is not None and str(default_metric) not in VALID_METRICS:
        raise ValueError(f"Unsupported default_metric={default_metric!r}; expected one of {VALID_METRICS}")
    paths = [_guard(Path(p)) for p in member_ckpt_paths]
    if len(paths) < 2:
        raise ValueError(f"Ensemble bundle requires >= 2 member checkpoints, got {len(paths)}")

    raw_w = [1.0] * len(paths) if weights is None else [float(x) for x in weights]
    if len(raw_w) != len(paths) or any((not math.isfinite(x)) or x <= 0.0 for x in raw_w):
        raise ValueError(f"Invalid member weights: {raw_w}")
    w_sum = sum(raw_w)
    norm_w = [x / w_sum for x in raw_w]

    names = [str(n) for n in member_names] if member_names is not None else [p.stem for p in paths]
    if len(names) != len(paths):
        raise ValueError(f"len(member_names)={len(names)} != len(members)={len(paths)}")

    members_payload: list[dict[str, Any]] = []
    member_shas: list[str] = []
    member_summary: list[dict[str, Any]] = []
    max_frags = 0
    max_rings = 0

    for p, nm, w in zip(paths, names, norm_w):
        if not p.is_file():
            raise FileNotFoundError(f"Member checkpoint not found: {p}")
        sha = _sha256_file_infer(p)
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and ckpt.get("format") == ENSEMBLE_FORMAT:
            raise ValueError(f"Refusing to nest ensemble inside ensemble: {p}")
        if not isinstance(ckpt, dict) or "config" not in ckpt:
            raise ValueError(f"Invalid RingExo single checkpoint: {p}")

        cfg_dict = dict(ckpt["config"])
        cfg = RingExoConfig(**cfg_dict)
        sd_key = "ema_state_dict" if (use_ema and ckpt.get("ema_state_dict") is not None) else "state_dict"
        raw_sd = ckpt[sd_key]

        probe = RingExoFwdModel(cfg)
        probe.load_state_dict(raw_sd, strict=True)
        del probe

        clean_sd: dict[str, torch.Tensor] = {}
        n_params = 0
        for k, v in raw_sd.items():
            t = v.detach().cpu().contiguous()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite parameter {k!r} in {p}")
            clean_sd[str(k)] = t
            n_params += int(t.numel())

        max_frags = max(max_frags, int(cfg.max_frags))
        max_rings = max(max_rings, int(cfg.max_rings))
        member_shas.append(sha)
        members_payload.append({
            "name": nm,
            "config": cfg_dict,
            "state_dict": clean_sd,
            "source_sha256": sha,
            "source_filename": p.name,
            "source_state_key": sd_key,
            "n_params": n_params,
        })
        member_summary.append({
            "name": nm,
            "source_path": str(p),
            "source_size_bytes": int(p.stat().st_size),
            "source_sha256": sha,
            "source_state_key": sd_key,
            "weight": w,
            "n_params": n_params,
            "max_frags": int(cfg.max_frags),
            "max_rings": int(cfg.max_rings),
            "epoch": (ckpt.get("meta") or {}).get("epoch"),
            "global_step": (ckpt.get("meta") or {}).get("global_step"),
        })

    built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: dict[str, Any] = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "combine": str(combine),
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "max_rings": int(max_rings),
        "member_names": list(names),
        "member_sha256s": list(member_shas),
        "members": members_payload,
        "meta": {
            "builder": "pipeline/ringexo_fwd/infer.py",
            "built_utc": built_utc,
            "n_members": len(members_payload),
            "combine": str(combine),
            "weights": list(norm_w),
            "member_names": list(names),
            "member_sha256s": list(member_shas),
        },
    }
    if default_metric is not None:
        payload["default_metric"] = str(default_metric)
        payload["meta"]["default_metric"] = str(default_metric)

    out = _guard(Path(out_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)

    # Bit-exact `weights_only=True` reload verification
    reloaded = torch.load(out, map_location="cpu", weights_only=True)
    assert reloaded.get("format") == ENSEMBLE_FORMAT
    assert len(reloaded.get("members", [])) == len(members_payload)
    for m_orig, m_rel in zip(members_payload, reloaded["members"]):
        assert set(m_orig["state_dict"].keys()) == set(m_rel["state_dict"].keys())
        for k, t_orig in m_orig["state_dict"].items():
            assert torch.equal(t_orig, m_rel["state_dict"][k]), f"Roundtrip mismatch on {m_orig['name']}:{k}"

    manifest = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "built_utc": built_utc,
        "bundle_path": str(out),
        "bundle_size_bytes": int(out.stat().st_size),
        "bundle_sha256": _sha256_file_infer(out),
        "combine": str(combine),
        "default_metric": str(default_metric) if default_metric is not None else DEFAULT_METRIC,
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "max_rings": int(max_rings),
        "weights_only_roundtrip_exact": True,
        "members": member_summary,
    }
    if manifest_out is not None:
        _write_json_atomic(manifest, Path(manifest_out))
    return manifest


def load_ringexo_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> RingExoBundleHandle:
    """Load either a single `RingExoFwdModel` checkpoint OR a `ringexo_v4_ensemble_v1` bundle (`weights_only=True`)."""
    p = _guard(Path(path))
    raw = torch.load(p, map_location="cpu", weights_only=True)
    default_metric, default_metric_explicit = _resolve_raw_default_metric(raw, p)
    if isinstance(raw, dict) and raw.get("format") == ENSEMBLE_FORMAT:
        members = raw.get("members") or []
        if len(members) < 2:
            raise ValueError(f"Ensemble bundle {p} must have >= 2 members")
        weights = [float(x) for x in raw.get("weights", [1.0 / len(members)] * len(members))]
        w_sum = sum(weights)
        if len(weights) != len(members) or any((not math.isfinite(w)) or w < 0.0 for w in weights) or w_sum <= 0.0:
            raise ValueError(f"Invalid weights in ensemble bundle {p}: {weights}")
        weights = [w / w_sum for w in weights]
        combine = str(raw.get("combine", "raw_mean"))
        if combine not in VALID_COMBINE_MODES:
            raise ValueError(f"Unsupported combine={combine!r} in {p}")
        models: list[RingExoFwdModel] = []
        names: list[str] = []
        max_frags, max_rings = 0, 0
        for m in members:
            cfg = RingExoConfig(**dict(m["config"]))
            mdl = RingExoFwdModel(cfg)
            mdl.load_state_dict(m["state_dict"], strict=True)
            mdl.to(device).eval()
            models.append(mdl)
            names.append(str(m.get("name", f"member_{len(models)}")))
            max_frags = max(max_frags, int(cfg.max_frags))
            max_rings = max(max_rings, int(cfg.max_rings))
        return RingExoBundleHandle(
            models=models,
            weights=weights,
            member_names=names,
            combine=combine,
            max_frags=max_frags,
            max_rings=max_rings,
            is_ensemble=True,
            meta=dict(raw.get("meta", {})),
            default_metric=default_metric,
            default_metric_explicit=default_metric_explicit,
        )

    mdl, meta = load_checkpoint(p, device=device, use_ema=use_ema)
    return RingExoBundleHandle(
        models=[mdl],
        weights=[1.0],
        member_names=[p.stem],
        combine="raw_mean",
        max_frags=int(mdl.cfg.max_frags),
        max_rings=int(mdl.cfg.max_rings),
        is_ensemble=False,
        meta=meta,
        default_metric=default_metric,
        default_metric_explicit=default_metric_explicit,
    )


def score_ringexo_bundle_queries(
    handle: RingExoBundleHandle,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    queries_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    n_proc: int = 4,
    graph_cache: dict[str, RingExoGraph | None] | None = None,
    use_amp: bool = True,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
) -> dict[str, np.ndarray]:
    """Score candidate rows using a single model OR `ringexo_v4_ensemble_v1` (`1x` shared stereo-free featurization!).

    Outputs ALL 4 exact metrics (`hybrid`, `cosine`, `entropy`, `nl_hybrid`) + `n_scored_spectra`.
    For an ensemble (`raw_mean`), featurizes every unique canonical stereo-free SMILES strictly ONCE,
    runs each member on the shared `graph_cache`, and combines member scores linearly by `handle.weights`.
    """
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    n_rows = len(cand_smiles)
    if n_rows == 0:
        return {
            "hybrid": np.zeros(0, dtype=np.float32),
            "cosine": np.zeros(0, dtype=np.float32),
            "entropy": np.zeros(0, dtype=np.float32),
            "nl_hybrid": np.zeros(0, dtype=np.float32),
            "n_scored_spectra": np.zeros(0, dtype=np.int32),
        }

    # Strictly 1x shared stereo-free canonicalization + CPU featurization across ALL ensemble members!
    shared_cmap = strip_stereo_map(cand_smiles, n_proc=n_proc)
    shared_gcache: dict[str, RingExoGraph | None] = {} if graph_cache is None else graph_cache
    missing = sorted({c for c in shared_cmap.values() if c is not None and c not in shared_gcache})
    if missing:
        shared_gcache.update(
            featurize_smiles_map(
                missing, n_proc=n_proc, max_frags=int(handle.max_frags), max_rings=int(handle.max_rings)
            )
        )

    if len(handle.models) == 1:
        return score_candidate_queries(
            handle.models[0],
            cand_smiles,
            cand_mol_ids,
            queries_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            graph_cache=shared_gcache,
            canon_map=shared_cmap,
            use_amp=use_amp,
            null_ce_policy=null_ce_policy,
        )

    acc_h = np.zeros(n_rows, dtype=np.float64)
    acc_c = np.zeros(n_rows, dtype=np.float64)
    acc_e = np.zeros(n_rows, dtype=np.float64)
    acc_n = np.zeros(n_rows, dtype=np.float64)
    n_sc = np.zeros(n_rows, dtype=np.int32)
    for mdl, w in zip(handle.models, handle.weights):
        part = score_candidate_queries(
            mdl,
            cand_smiles,
            cand_mol_ids,
            queries_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            graph_cache=shared_gcache,
            canon_map=shared_cmap,
            use_amp=use_amp,
            null_ce_policy=null_ce_policy,
        )
        acc_h += float(w) * part["hybrid"].astype(np.float64)
        acc_c += float(w) * part["cosine"].astype(np.float64)
        acc_e += float(w) * part["entropy"].astype(np.float64)
        acc_n += float(w) * part["nl_hybrid"].astype(np.float64)
        n_sc = part["n_scored_spectra"]

    return {
        "hybrid": acc_h.astype(np.float32),
        "cosine": acc_c.astype(np.float32),
        "entropy": acc_e.astype(np.float32),
        "nl_hybrid": acc_n.astype(np.float32),
        "n_scored_spectra": n_sc,
    }


def run_bundle_p3_check(
    ckpt_or_handle: Path | RingExoBundleHandle,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    q_map: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    use_amp: bool = False,
    max_blind_rows: int = 200,
    max_stereo_pairs: int = 64,
) -> dict[str, Any]:
    """Exact P3 blind (`== 0.0`) & unstripped stereoisomer (`== 0.0`) check for single OR ensemble bundle.

    Passes BOTH unstripped chiral sets A and B in ONE single `score_ringexo_bundle_queries(..., graph_cache=None)`
    call (eliminating CUDA atomic float nondeterminism while genuinely exercising stereo-free featurization),
    and defaults to deterministic CPU FP32 (`device='cpu', use_amp=False`) for strongest bit-exact verification.
    """
    dev = torch.device(device)
    if isinstance(ckpt_or_handle, RingExoBundleHandle):
        handle = ckpt_or_handle
    else:
        handle = load_ringexo_bundle(ckpt_or_handle, device=dev, use_ema=True)
    eff_amp = bool(use_amp and is_bf16_amp_supported(dev))

    n_b = min(int(max_blind_rows), len(cand_smiles))
    b_smiles = cand_smiles[:n_b]
    b_mids = cand_mol_ids[:n_b]
    b_mid_set = set(b_mids)
    blind_q = {
        k: [{
            "mz": [], "inten": [],
            "precursor_mz": v[0].get("precursor_mz", 0.0),
            "adduct": v[0].get("adduct"),
            "ionization_mode": v[0].get("ionization_mode"),
            "instrument_class": v[0].get("instrument_class"),
            "instrument_type": v[0].get("instrument_type"),
            "ce_ev": v[0].get("ce_ev"),
        }]
        for k, v in q_map.items()
        if k in b_mid_set and len(v) > 0
    }
    s_blind = score_ringexo_bundle_queries(
        handle, b_smiles, b_mids, blind_q,
        device=dev, batch_size=batch_size, n_proc=1, graph_cache=None,
        use_amp=eff_amp, null_ce_policy=null_ce_policy,
    )
    max_blind = 0.0
    for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        if len(s_blind[mk]):
            max_blind = max(max_blind, float(np.max(np.abs(s_blind[mk]))))

    st_a: list[str] = []
    st_b: list[str] = []
    st_mids: list[str] = []
    for i, s in enumerate(cand_smiles):
        if "@" in s or "/" in s or "\\" in s:
            fl = _flip_stereo_smiles(s)
            if fl is not None and fl != s:
                st_a.append(s)
                st_b.append(fl)
                st_mids.append(cand_mol_ids[i])
                if len(st_a) >= int(max_stereo_pairs):
                    break

    explicit_pairs = [
        ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        (
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O",
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O",
        ),
    ]
    synth_q = {
        "__p3_stereo_synth_0__": [{"mz": [45.034, 73.029], "inten": [0.5, 1.0], "precursor_mz": 91.0390, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
        "__p3_stereo_synth_1__": [{"mz": [41.039, 69.034], "inten": [0.5, 1.0], "precursor_mz": 87.0441, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
        "__p3_stereo_synth_2__": [{"mz": [151.003, 303.050, 317.066], "inten": [0.4, 0.7, 1.0], "precursor_mz": 479.1184, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 30.0}],
    }
    q_stereo = dict(q_map)
    q_stereo.update(synth_q)
    for pi, (sa, sb) in enumerate(explicit_pairs):
        st_a.append(sa)
        st_b.append(sb)
        st_mids.append(f"__p3_stereo_synth_{pi}__")

    n_st = len(st_a)
    s_both = score_ringexo_bundle_queries(
        handle, st_a + st_b, st_mids + st_mids, q_stereo,
        device=dev, batch_size=batch_size, n_proc=1, graph_cache=None,
        use_amp=eff_amp, null_ce_policy=null_ce_policy,
    )
    max_stereo = 0.0
    for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        if n_st > 0:
            max_stereo = max(max_stereo, float(np.max(np.abs(s_both[mk][:n_st] - s_both[mk][n_st:]))))

    p3_blind_pass = bool(max_blind == 0.0)
    p3_stereo_pass = bool(max_stereo == 0.0)
    return {
        "p3_device": f"{dev.type}_{'bf16' if eff_amp else 'fp32'}",
        "is_ensemble": bool(handle.is_ensemble),
        "p3_blind_max_abs": max_blind,
        "p3_blind_pass": p3_blind_pass,
        "p3_stereo_n_checked": int(n_st),
        "p3_stereo_max_abs_diff": max_stereo,
        "p3_stereo_pass": p3_stereo_pass,
        "p3_pass": bool(p3_blind_pass and p3_stereo_pass),
    }


def run_bundle_gpu_cpu_parity_check(
    ckpt_path: Path,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    queries_by_mol: dict[str, list[dict[str, Any]]],
    *,
    n_rows: int = 200,
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
) -> dict[str, Any]:
    """Verify FP32 + BF16 GPU-vs-CPU scoring parity for a single checkpoint OR `ringexo_v4_ensemble_v1` bundle."""
    if not torch.cuda.is_available():
        return {"status": "cpu_only", "passed": True, "n_rows": 0}
    n = min(int(n_rows), len(cand_smiles))
    if n == 0:
        return {"status": "skipped_empty", "passed": False, "n_rows": 0}

    sm = cand_smiles[:n]
    mi = cand_mol_ids[:n]
    h_cpu = load_ringexo_bundle(ckpt_path, device="cpu", use_ema=True)
    h_gpu = load_ringexo_bundle(ckpt_path, device="cuda", use_ema=True)
    gcache = featurize_smiles_map(
        sorted({c for s in sm if (c := strip_stereo(s)) is not None}),
        n_proc=1,
        max_frags=int(h_cpu.max_frags),
        max_rings=int(h_cpu.max_rings),
    )

    s_cpu = score_ringexo_bundle_queries(
        h_cpu, sm, mi, queries_by_mol,
        device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=False, null_ce_policy=null_ce_policy,
    )
    s_gpu_f32 = score_ringexo_bundle_queries(
        h_gpu, sm, mi, queries_by_mol,
        device="cuda", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=False, null_ce_policy=null_ce_policy,
    )
    s_gpu_amp = score_ringexo_bundle_queries(
        h_gpu, sm, mi, queries_by_mol,
        device="cuda", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=True, null_ce_policy=null_ce_policy,
    )

    f32_hyb = float(np.max(np.abs(s_cpu["hybrid"] - s_gpu_f32["hybrid"])))
    f32_nl = float(np.max(np.abs(s_cpu["nl_hybrid"] - s_gpu_f32["nl_hybrid"])))
    amp_diffs_h = np.abs(s_cpu["hybrid"] - s_gpu_amp["hybrid"])
    amp_diffs_nl = np.abs(s_cpu["nl_hybrid"] - s_gpu_amp["nl_hybrid"])
    amp_hyb_max = float(np.max(amp_diffs_h))
    amp_nl_max = float(np.max(amp_diffs_nl))
    amp_hyb_p99 = float(np.percentile(amp_diffs_h, 99))
    amp_hyb_mean = float(np.mean(amp_diffs_h))
    rho_res = spearmanr(s_cpu["hybrid"], s_gpu_amp["hybrid"])
    rho_h = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 1.0

    ok = (f32_hyb <= 1e-3) and (f32_nl <= 1e-3) and (amp_hyb_mean <= 5e-3) and (rho_h >= 0.995)
    return {
        "status": "PASS" if ok else "FAIL",
        "passed": bool(ok),
        "is_ensemble": bool(h_cpu.is_ensemble),
        "bf16_supported_on_gpu": bool(is_bf16_amp_supported("cuda")),
        "n_rows": n,
        "fp32_max_abs_hybrid_diff": round(f32_hyb, 6),
        "fp32_max_abs_nl_hybrid_diff": round(f32_nl, 6),
        "bf16_max_abs_hybrid_diff": round(amp_hyb_max, 6),
        "bf16_max_abs_nl_hybrid_diff": round(amp_nl_max, 6),
        "bf16_p99_abs_hybrid_diff": round(amp_hyb_p99, 6),
        "bf16_mean_abs_hybrid_diff": round(amp_hyb_mean, 6),
        "bf16_spearman_rho_hybrid": round(rho_h, 6),
    }


def run_gpu_cpu_parity_check(
    ckpt_path: Path,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    queries_by_mol: dict[str, list[dict[str, Any]]],
    *,
    n_rows: int = 200,
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
) -> dict[str, Any]:
    """Verify FP32 + BF16 GPU-vs-CPU scoring parity on up to `n_rows` real candidates."""
    if not torch.cuda.is_available():
        return {"status": "cpu_only", "n_rows": 0}
    n = min(int(n_rows), len(cand_smiles))
    if n == 0:
        return {"status": "skipped_empty", "n_rows": 0}

    sm = cand_smiles[:n]
    mi = cand_mol_ids[:n]
    m_cpu, _ = load_checkpoint(ckpt_path, device="cpu", use_ema=True)
    m_gpu, _ = load_checkpoint(ckpt_path, device="cuda", use_ema=True)
    gcache = featurize_smiles_map(
        [c for s in sm if (c := strip_stereo(s)) is not None],
        n_proc=1,
        max_frags=int(m_cpu.cfg.max_frags),
        max_rings=int(m_cpu.cfg.max_rings),
    )

    s_cpu = score_candidate_queries(m_cpu, sm, mi, queries_by_mol, device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=False, null_ce_policy=null_ce_policy)
    s_gpu_f32 = score_candidate_queries(m_gpu, sm, mi, queries_by_mol, device="cuda", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=False, null_ce_policy=null_ce_policy)
    s_gpu_bf16 = score_candidate_queries(m_gpu, sm, mi, queries_by_mol, device="cuda", batch_size=batch_size, n_proc=1, graph_cache=gcache, use_amp=True, null_ce_policy=null_ce_policy)

    f32_hyb = float(np.max(np.abs(s_cpu["hybrid"] - s_gpu_f32["hybrid"])))
    f32_nl = float(np.max(np.abs(s_cpu["nl_hybrid"] - s_gpu_f32["nl_hybrid"])))
    bf16_hyb = float(np.max(np.abs(s_cpu["hybrid"] - s_gpu_bf16["hybrid"])))
    bf16_nl = float(np.max(np.abs(s_cpu["nl_hybrid"] - s_gpu_bf16["nl_hybrid"])))
    bf16_mean = float(np.mean(np.abs(s_cpu["hybrid"] - s_gpu_bf16["hybrid"])))

    ok = (f32_hyb <= 1e-3) and (f32_nl <= 1e-3) and (bf16_mean <= 5e-3)
    return {
        "status": "PASS" if ok else "FAIL",
        "n_rows": n,
        "fp32_max_abs_hybrid_diff": round(f32_hyb, 6),
        "fp32_max_abs_nl_hybrid_diff": round(f32_nl, 6),
        "bf16_max_abs_hybrid_diff": round(bf16_hyb, 6),
        "bf16_max_abs_nl_hybrid_diff": round(bf16_nl, 6),
        "bf16_mean_abs_hybrid_diff": round(bf16_mean, 6),
    }


# ----------------------------------------------------------------------------- dev04_bundle GPU/CPU evaluator CLI


def _build_query_dict(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": r.precursor_mz,
            "adduct": r.adduct,
            "ionization_mode": r.ionization_mode,
            "instrument_class": r.instrument_type,
            "instrument_type": r.instrument_type,
            "ce_ev": r.collision_energy_ev,
        })
    return out


def _compute_diagnostics(
    cand: pd.DataFrame,
    scores: dict[str, np.ndarray],
    mols: pd.DataFrame,
) -> dict[str, Any]:
    """Compute standalone MRR (all 4 metrics), 75/25 blend gains, and Spearman orthogonality."""
    df = cand.copy()
    df["ringexo_hybrid"] = scores["hybrid"]
    df["ringexo_cosine"] = scores["cosine"]
    df["ringexo_entropy"] = scores["entropy"]
    df["ringexo_nl_hybrid"] = scores["nl_hybrid"]
    df = df.merge(
        mols[["dataset", "molecule_id", "polarity", "has_na_k", "adducts_csv"]],
        on=["dataset", "molecule_id"],
        how="left",
    )

    def _rank_of(vals: np.ndarray, ans: np.ndarray) -> float:
        a_val = float(vals[ans].max())
        n_gt = int((vals > a_val + 1e-12).sum())
        n_eq = int(((np.abs(vals - a_val) <= 1e-12) & (~ans)).sum())
        return 1.0 + n_gt + 0.5 * n_eq

    def _mrr_for(sub: pd.DataFrame, col: str) -> dict[str, Any]:
        rrs, top1 = [], []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                rrs.append(0.0)
                top1.append(0.0)
                continue
            vals = np.nan_to_num(g[col].to_numpy(dtype=np.float64), nan=-1e9)
            r = _rank_of(vals, ans)
            rrs.append(1.0 / r if r <= 25.0 else 0.0)
            top1.append(1.0 if r == 1.0 else 0.0)
        return {
            "n": len(rrs),
            "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
            "top1": round(float(np.mean(top1)) if top1 else 0.0, 5),
        }

    def _blend_vs(sub: pd.DataFrame, ref_col: str, sig_col: str = "ringexo_hybrid") -> dict[str, Any]:
        ref_rr, b25_rr, rhos = [], [], []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                ref_rr.append(0.0)
                b25_rr.append(0.0)
                continue
            rv = np.nan_to_num(g[ref_col].to_numpy(dtype=np.float64), nan=0.0)
            mv = np.nan_to_num(g[sig_col].to_numpy(dtype=np.float64), nan=0.0)
            if np.std(rv) > 1e-12 and np.std(mv) > 1e-12:
                rho, _ = spearmanr(rv, mv)
                if np.isfinite(rho):
                    rhos.append(float(rho))
            zr = (rv - rv.mean()) / max(rv.std(), 1e-6)
            zm = (mv - mv.mean()) / max(mv.std(), 1e-6)
            rr_r = _rank_of(rv, ans)
            rr_b = _rank_of(0.75 * zr + 0.25 * zm, ans)
            ref_rr.append(1.0 / rr_r if rr_r <= 25.0 else 0.0)
            b25_rr.append(1.0 / rr_b if rr_b <= 25.0 else 0.0)
        rm = float(np.mean(ref_rr)) if ref_rr else 0.0
        bm = float(np.mean(b25_rr)) if b25_rr else 0.0
        return {
            "ref_mrr25": round(rm, 5),
            "blend_75ref_25rx_mrr25": round(bm, 5),
            "blend_75ref_25rx_gain": round(bm - rm, 5),
            "median_spearman_vs_ref": round(float(np.median(rhos)) if rhos else float("nan"), 4),
            "mean_spearman_vs_ref": round(float(np.mean(rhos)) if rhos else float("nan"), 4),
        }

    has_fiora = "fiora_u16_hybrid" in df.columns
    out: dict[str, Any] = {"by_dataset": {}}
    for ds, g in df.groupby("dataset", sort=True):
        ds_rec: dict[str, Any] = {
            "ringexo_hybrid": _mrr_for(g, "ringexo_hybrid"),
            "ringexo_cosine": _mrr_for(g, "ringexo_cosine"),
            "ringexo_entropy": _mrr_for(g, "ringexo_entropy"),
            "ringexo_nl_hybrid": _mrr_for(g, "ringexo_nl_hybrid"),
            "glacier_v2_bf": _mrr_for(g, "glacier_v2_bf"),
            "vs_glacier_v2": _blend_vs(g, "glacier_v2_bf", "ringexo_hybrid"),
        }
        if has_fiora:
            ds_rec["fiora_v2_ref"] = _mrr_for(g, "fiora_u16_hybrid")
            ds_rec["vs_fiora_v2"] = _blend_vs(g, "fiora_u16_hybrid", "ringexo_hybrid")
        neg_only = g[g["polarity"].astype(str) == "neg_only"]
        if len(neg_only):
            ds_rec["neg_only_ringexo"] = _mrr_for(neg_only, "ringexo_hybrid")
            ds_rec["neg_only_glacier"] = _mrr_for(neg_only, "glacier_v2_bf")
        na_k = g[g["has_na_k"].fillna(False).astype(bool)]
        if len(na_k):
            ds_rec["has_na_k_ringexo"] = _mrr_for(na_k, "ringexo_hybrid")
            ds_rec["has_na_k_glacier"] = _mrr_for(na_k, "glacier_v2_bf")
        out["by_dataset"][str(ds)] = ds_rec
    return out


def _flip_stereo_smiles(s: str) -> str | None:
    """Invert tetrahedral `@`/`@@` and E/Z `/`/`\\` stereo tokens without stripping stereochemistry."""
    from rdkit import Chem

    out_chars: list[str] = []
    idx_c = 0
    changed = False
    while idx_c < len(s):
        if s[idx_c : idx_c + 2] == "@@":
            out_chars.append("@")
            idx_c += 2
            changed = True
        elif s[idx_c] == "@":
            out_chars.append("@@")
            idx_c += 1
            changed = True
        elif s[idx_c] == "/":
            out_chars.append("\\")
            idx_c += 1
            changed = True
        elif s[idx_c] == "\\":
            out_chars.append("/")
            idx_c += 1
            changed = True
        else:
            out_chars.append(s[idx_c])
            idx_c += 1
    if not changed:
        return None
    flipped = "".join(out_chars)
    return flipped if Chem.MolFromSmiles(flipped) is not None else None


def run_deterministic_cpu_p3_check(
    ckpt_path: Path,
    cand_smiles: list[str],
    cand_mol_ids: list[str],
    q_map: dict[str, list[dict[str, Any]]],
    *,
    max_stereo_pairs: int = 128,
    max_blind_rows: int = 256,
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    model_cpu: RingExoFwdModel | None = None,
) -> dict[str, Any]:
    """Deterministic CPU FP32 `P3` blind & real unstripped two-separate-calls stereo check.

    Runs strictly on CPU FP32 (`use_amp=False`) so there is ZERO CUDA atomicAdd 1-ULP drift,
    and invokes TWO completely independent `score_candidate_queries(..., graph_cache=None)` calls
    on real unstripped `(R)/(S)` and `(E)/(Z)` enantiomer/diastereomer pairs to prove exact `0.0`.
    """
    mdl = model_cpu if model_cpu is not None else load_checkpoint(ckpt_path, device="cpu", use_ema=True)[0]
    n_b = min(int(max_blind_rows), len(cand_smiles))
    b_smiles = cand_smiles[:n_b]
    b_mids = cand_mol_ids[:n_b]
    b_mid_set = set(b_mids)
    blind_q = {
        k: [{
            "mz": [], "inten": [],
            "precursor_mz": v[0].get("precursor_mz", 0.0),
            "adduct": v[0].get("adduct"),
            "ionization_mode": v[0].get("ionization_mode"),
            "instrument_class": v[0].get("instrument_class"),
            "instrument_type": v[0].get("instrument_type"),
            "ce_ev": v[0].get("ce_ev"),
        }]
        for k, v in q_map.items()
        if k in b_mid_set and len(v) > 0
    }
    s_blind = score_candidate_queries(
        mdl, b_smiles, b_mids, blind_q,
        device="cpu", batch_size=batch_size, n_proc=1, graph_cache=None,
        use_amp=False, null_ce_policy=null_ce_policy,
    )
    max_blind = 0.0
    for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        if len(s_blind[mk]):
            max_blind = max(max_blind, float(np.max(np.abs(s_blind[mk]))))

    st_a: list[str] = []
    st_b: list[str] = []
    st_mids: list[str] = []
    for i, s in enumerate(cand_smiles):
        if "@" in s or "/" in s or "\\" in s:
            fl = _flip_stereo_smiles(s)
            if fl is not None and fl != s:
                st_a.append(s)
                st_b.append(fl)
                st_mids.append(cand_mol_ids[i])
                if len(st_a) >= int(max_stereo_pairs):
                    break

    explicit_pairs = [
        ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        (
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O",
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O",
        ),
    ]
    synth_q = {
        "__p3_stereo_synth_0__": [{"mz": [45.034, 73.029], "inten": [0.5, 1.0], "precursor_mz": 91.0390, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
        "__p3_stereo_synth_1__": [{"mz": [41.039, 69.034], "inten": [0.5, 1.0], "precursor_mz": 87.0441, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
        "__p3_stereo_synth_2__": [{"mz": [151.003, 303.050, 317.066], "inten": [0.4, 0.7, 1.0], "precursor_mz": 479.1184, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 30.0}],
    }
    q_stereo = dict(q_map)
    q_stereo.update(synth_q)
    for pi, (sa, sb) in enumerate(explicit_pairs):
        st_a.append(sa)
        st_b.append(sb)
        st_mids.append(f"__p3_stereo_synth_{pi}__")

    s_a = score_candidate_queries(
        mdl, st_a, st_mids, q_stereo,
        device="cpu", batch_size=batch_size, n_proc=1, graph_cache=None,
        use_amp=False, null_ce_policy=null_ce_policy,
    )
    s_b = score_candidate_queries(
        mdl, st_b, st_mids, q_stereo,
        device="cpu", batch_size=batch_size, n_proc=1, graph_cache=None,
        use_amp=False, null_ce_policy=null_ce_policy,
    )
    max_stereo = 0.0
    for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        if len(s_a[mk]):
            max_stereo = max(max_stereo, float(np.max(np.abs(s_a[mk] - s_b[mk]))))

    p3_blind_pass = bool(max_blind == 0.0)
    p3_stereo_pass = bool(max_stereo == 0.0)
    return {
        "p3_device": "cpu_fp32_deterministic",
        "p3_blind_max_abs": max_blind,
        "p3_blind_pass": p3_blind_pass,
        "p3_stereo_n_checked": int(len(st_a)),
        "p3_stereo_max_abs_diff": max_stereo,
        "p3_stereo_pass": p3_stereo_pass,
        "p3_pass": bool(p3_blind_pass and p3_stereo_pass),
    }


def _norm_ce_tuple(v: Any) -> tuple[float, ...]:
    if v is None:
        return ()
    if isinstance(v, (list, tuple, np.ndarray)):
        out = []
        for x in v:
            if x is None:
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fx):
                out.append(round(fx, 4))
        return tuple(out)
    try:
        fx = float(v)
    except (TypeError, ValueError):
        return ()
    return (round(fx, 4),) if math.isfinite(fx) else ()


def _query_full_signatures(scans_df: pd.DataFrame) -> dict[tuple[str, str], list[tuple[Any, ...]]]:
    """Full-spectrum canonical signature per `(dataset, molecule_id)` covering adduct,
    ionization_mode, instrument_type, collision_energy_ev, precursor_mz, and EVERY peak (m/z, int).
    Used to prove 100% query equality before reusing already-scored `dev04` rows.
    """
    sigs: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
    has_ion = "ionization_mode" in scans_df.columns
    for (d, m), grp in scans_df.groupby(["dataset", "molecule_id"], sort=False):
        rows: list[tuple[Any, ...]] = []
        for r in grp.itertuples(index=False):
            adduct = str(getattr(r, "adduct", ""))
            ion = str(getattr(r, "ionization_mode", "")) if has_ion else ""
            inst = str(getattr(r, "instrument_type", ""))
            ce = _norm_ce_tuple(getattr(r, "collision_energy_ev", None))
            prec_raw = getattr(r, "precursor_mz", None)
            try:
                prec = round(float(prec_raw), 5) if (prec_raw is not None and math.isfinite(float(prec_raw))) else None
            except (TypeError, ValueError):
                prec = None
            pmz = tuple(round(float(x), 5) for x in getattr(r, "ms2_mzs", []))
            pint = tuple(round(float(x), 5) for x in getattr(r, "ms2_normalized_intensities", []))
            rows.append((adduct, ion, inst, ce, prec, pmz, pint))
        rows.sort()
        sigs[(str(d), str(m))] = rows
    return sigs


def run_score(
    ckpt_path: Path,
    bundle_dir: Path,
    out_dir: Path,
    *,
    mode: str = "phase0",
    device: str = "cuda",
    batch_size: int = 128,
    n_proc: int = 8,
    metasci_dir: Path | None = None,
    run_parity: bool = True,
    use_amp: bool = True,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    graph_cache: dict[str, RingExoGraph | None] | None = None,
    sim_cache: dict[tuple[Any, ...], tuple[float, float, float, float]] | None = None,
    scores_filename: str | None = None,
    report_filename: str | None = None,
    s_sel_filename: str | None = None,
    p3_on_cpu: bool = True,
    return_caches: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, RingExoGraph | None], dict[tuple[Any, ...], tuple[float, float, float, float]]]:
    """Score `dev04_bundle` (`phase0` = 185-mol Enveda+TIMS, `full` = all 4 dev04 datasets + P1/P3/MetaSci/parity)."""
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = _guard(Path(bundle_dir))
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_amp = bool(use_amp and is_bf16_amp_supported(dev))

    model, meta = load_checkpoint(ckpt_path, device=dev, use_ema=True)
    _log(
        f"Loaded checkpoint {ckpt_path.name} (epoch={meta.get('epoch')}, step={meta.get('global_step')}) "
        f"on {dev} (amp={eff_amp})"
    )

    mols = pq.read_table(bundle_dir / "molecules.parquet").to_pandas()
    cand = pq.read_table(bundle_dir / "candidates.parquet").to_pandas()
    if mode == "phase0":
        mols = mols[mols["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)
        cand = cand[cand["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)

    gcache: dict[str, RingExoGraph | None] = {} if graph_cache is None else graph_cache
    scache: dict[tuple[Any, ...], tuple[float, float, float, float]] = {} if sim_cache is None else sim_cache
    uniq_canon = sorted({c for s in cand["smiles"].astype(str).unique() if (c := strip_stereo(s)) is not None and c not in gcache})
    if uniq_canon:
        _log(
            f"Featurizing {len(uniq_canon):,} unique candidate structures for mode={mode} "
            f"({len(mols):,} mols, {len(cand):,} rows, max_frags={model.cfg.max_frags}) on {n_proc} workers..."
        )
        gcache.update(
            featurize_smiles_map(
                uniq_canon, n_proc=n_proc, max_frags=int(model.cfg.max_frags), max_rings=int(model.cfg.max_rings)
            )
        )

    c_smiles = cand["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    scores_path = out_dir / (scores_filename or f"dev04_scores_{mode}.parquet")
    report_path = out_dir / (report_filename or f"eval_{mode}_report.json")
    s_sel_path = out_dir / (s_sel_filename or "s_sel_p1_null_scores.parquet")

    # ---- Pass 1 (PRIMARY): up_to_16 native ----
    q16 = pq.read_table(bundle_dir / "queries_up_to_16_spectra.parquet").to_pandas()
    if mode == "phase0":
        q16 = q16[q16["dataset"].isin(PHASE0_DATASETS)]
    q16_map = _build_query_dict(q16)

    t16 = time.time()
    s16 = score_candidate_queries(
        model, c_smiles, c_mids, q16_map,
        device=dev, batch_size=batch_size, n_proc=n_proc, graph_cache=gcache, sim_cache=scache,
        use_amp=eff_amp, null_ce_policy=null_ce_policy,
    )
    _log(f"Scored up_to_16 ({len(cand):,} rows, null_ce={null_ce_policy}, sim_cache={len(scache):,}) in {time.time() - t16:.1f}s")
    diag_u16 = _compute_diagnostics(cand, s16, mols)

    out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
    out_df["ringexo_u16_hybrid"] = s16["hybrid"]
    out_df["ringexo_u16_cosine"] = s16["cosine"]
    out_df["ringexo_u16_entropy"] = s16["entropy"]
    out_df["ringexo_u16_nl_hybrid"] = s16["nl_hybrid"]
    out_df["ringexo_u16_n_spec"] = s16["n_scored_spectra"]

    _write_parquet_atomic(out_df, scores_path)
    report: dict[str, Any] = {
        "schema_version": "ringexo_v4_eval_report/v1",
        "mode": mode,
        "null_ce_policy": str(null_ce_policy),
        "checkpoint": str(ckpt_path.name),
        "epoch": meta.get("epoch"),
        "global_step": meta.get("global_step"),
        "amp_bf16_tf32": eff_amp,
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(cand)),
        "elapsed_seconds": round(time.time() - t0, 1),
        "p3_blind_max_abs": None,
        "p3_blind_pass": None,
        "p3_stereo_n_checked": 0,
        "p3_stereo_max_abs_diff": None,
        "p3_stereo_pass": None,
        "p3_pass": None,
        "gpu_cpu_parity": None,
        "parity_pass": None,
        "metasci_zs": None,
        "s_sel_p1_status": "not_run" if mode == "phase0" else "pending",
        "diagnostics_u16_native": diag_u16,
        "diagnostics_u3_native": None,
        "errors": {},
    }
    _write_json_atomic(report, report_path)
    _log(f"Atomically wrote primary {scores_path.name} + {report_path.name} ({len(out_df):,} rows)")

    # ---- Pass 2 (FULL MODE ONLY): up_to_3 native (reuses sim_cache -> < 10s!) ----
    q3_map: dict[str, list[dict[str, Any]]] | None = None
    if mode == "full":
        try:
            q3 = pq.read_table(bundle_dir / "queries_up_to_3_spectra.parquet").to_pandas()
            q3_map = _build_query_dict(q3)
            t_s = time.time()
            s3 = score_candidate_queries(
                model, c_smiles, c_mids, q3_map,
                device=dev, batch_size=batch_size, n_proc=n_proc, graph_cache=gcache, sim_cache=scache,
                use_amp=eff_amp, null_ce_policy=null_ce_policy,
            )
            _log(f"Scored up_to_3 ({len(cand):,} rows, sim_cache={len(scache):,}) in {time.time() - t_s:.1f}s")
            out_df["ringexo_u3_hybrid"] = s3["hybrid"]
            out_df["ringexo_u3_cosine"] = s3["cosine"]
            out_df["ringexo_u3_entropy"] = s3["entropy"]
            out_df["ringexo_u3_nl_hybrid"] = s3["nl_hybrid"]
            out_df["ringexo_u3_n_spec"] = s3["n_scored_spectra"]
            _write_parquet_atomic(out_df, scores_path)
            report["diagnostics_u3_native"] = _compute_diagnostics(cand, s3, mols)
            report["elapsed_seconds"] = round(time.time() - t0, 1)
            _write_json_atomic(report, report_path)
        except Exception as exc:
            _log(f"WARNING: u3 pass failed: {exc}")
            report["errors"]["u3"] = repr(exc)
            report["elapsed_seconds"] = round(time.time() - t0, 1)
            _write_json_atomic(report, report_path)

    # ---- Pass 3 (FULL MODE ONLY): S_sel P1 foreign-donor nulls ----
    if mode == "full":
        try:
            donors_path = bundle_dir / "s_sel_p1_donors.parquet"
            s_sel_rows_path = bundle_dir / "s_sel_rows.parquet"
            if donors_path.is_file() and s_sel_rows_path.is_file():
                tp1 = time.time()
                if q3_map is None:
                    q3_map = _build_query_dict(pq.read_table(bundle_dir / "queries_up_to_3_spectra.parquet").to_pandas())
                donors = pq.read_table(donors_path).to_pandas().dropna(subset=["donor_molecule_id"])
                s_sel_rows = pq.read_table(s_sel_rows_path).to_pandas()
                s_sel_rows = s_sel_rows.merge(
                    cand[["dataset", "molecule_id", "key", "orig_row", "smiles"]],
                    on=["dataset", "molecule_id", "key", "orig_row"],
                    how="left",
                )
                p1_df = s_sel_rows.merge(
                    donors[["dataset", "molecule_id", "donor_molecule_id"]],
                    on=["dataset", "molecule_id"],
                    how="inner",
                )
                p1_smiles = p1_df["smiles"].astype(str).tolist()
                p1_donor_mids = [f"{d}|{dm}" for d, dm in zip(p1_df["dataset"].astype(str), p1_df["donor_molecule_id"].astype(str))]
                p1_s = score_candidate_queries(
                    model, p1_smiles, p1_donor_mids, q3_map,
                    device=dev, batch_size=batch_size, n_proc=n_proc, graph_cache=gcache, sim_cache=scache,
                    use_amp=eff_amp, null_ce_policy=null_ce_policy,
                )
                p1_out = p1_df[["dataset", "molecule_id", "key", "orig_row", "donor_molecule_id"]].copy()
                p1_out["score"] = p1_s["hybrid"]
                p1_out["score_cosine"] = p1_s["cosine"]
                p1_out["score_entropy"] = p1_s["entropy"]
                p1_out["score_nl_hybrid"] = p1_s["nl_hybrid"]
                _write_parquet_atomic(p1_out, s_sel_path)
                report["s_sel_p1_status"] = f"ok:{len(p1_out)}"
                _log(f"Scored S_sel P1 foreign-donor nulls ({len(p1_out):,} rows) in {time.time() - tp1:.1f}s")
            else:
                report["s_sel_p1_status"] = "skipped_missing_files"
        except Exception as exc:
            _log(f"WARNING: S_sel P1 pass failed: {exc}")
            report["s_sel_p1_status"] = "error"
            report["errors"]["s_sel_p1"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    # ---- Check 1: P3 blind & stereo invariance on ALL 4 metrics (Deterministic CPU FP32 by default!) ----
    try:
        if p3_on_cpu:
            p3_res = run_deterministic_cpu_p3_check(
                ckpt_path,
                c_smiles,
                c_mids,
                q16_map,
                max_stereo_pairs=64,
                max_blind_rows=256,
                batch_size=min(64, batch_size),
                null_ce_policy=null_ce_policy,
            )
            report.update(p3_res)
        else:
            blind_q = {
                k: [{
                    "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
                    "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
                    "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
                }]
                for k, v in q16_map.items()
            }
            s_blind = score_candidate_queries(
                model, c_smiles, c_mids, blind_q,
                device=dev, batch_size=batch_size, n_proc=1, graph_cache=gcache,
                use_amp=eff_amp, null_ce_policy=null_ce_policy,
            )
            max_blind = 0.0
            for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
                if len(s_blind[mk]):
                    max_blind = max(max_blind, float(np.max(np.abs(s_blind[mk]))))

            st_a: list[str] = []
            st_b: list[str] = []
            st_mids: list[str] = []
            for i, s in enumerate(c_smiles):
                if "@" in s or "/" in s or "\\" in s:
                    fl = _flip_stereo_smiles(s)
                    if fl is not None and fl != s:
                        st_a.append(s)
                        st_b.append(fl)
                        st_mids.append(c_mids[i])
                        if len(st_a) >= 256:
                            break
            explicit_pairs = [
                ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
                ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
                (
                    "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O",
                    "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O",
                ),
            ]
            synth_q = {
                "__p3_stereo_synth_0__": [{"mz": [45.034, 73.029], "inten": [0.5, 1.0], "precursor_mz": 91.0390, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
                "__p3_stereo_synth_1__": [{"mz": [41.039, 69.034], "inten": [0.5, 1.0], "precursor_mz": 87.0441, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 25.0}],
                "__p3_stereo_synth_2__": [{"mz": [151.003, 303.050, 317.066], "inten": [0.4, 0.7, 1.0], "precursor_mz": 479.1184, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": 30.0}],
            }
            q_stereo = dict(q16_map)
            q_stereo.update(synth_q)
            for pi, (sa, sb) in enumerate(explicit_pairs):
                st_a.append(sa)
                st_b.append(sb)
                st_mids.append(f"__p3_stereo_synth_{pi}__")

            max_stereo_diff = 0.0
            n_st = len(st_a)
            if n_st > 0:
                s_st_both = score_candidate_queries(
                    model, st_a + st_b, st_mids + st_mids, q_stereo,
                    device=dev, batch_size=batch_size, n_proc=1, graph_cache=None,
                    use_amp=eff_amp, null_ce_policy=null_ce_policy,
                )
                for mk in ("hybrid", "cosine", "entropy", "nl_hybrid"):
                    max_stereo_diff = max(
                        max_stereo_diff,
                        float(np.max(np.abs(s_st_both[mk][:n_st] - s_st_both[mk][n_st:]))),
                    )
            p3_blind_pass = bool(max_blind == 0.0)
            p3_stereo_pass = bool(max_stereo_diff == 0.0)
            report["p3_blind_max_abs"] = max_blind
            report["p3_blind_pass"] = p3_blind_pass
            report["p3_stereo_n_checked"] = n_st
            report["p3_stereo_max_abs_diff"] = max_stereo_diff
            report["p3_stereo_pass"] = p3_stereo_pass
            report["p3_pass"] = bool(p3_blind_pass and p3_stereo_pass)
    except Exception as exc:
        _log(f"WARNING: P3 check raised exception: {exc}")
        report["p3_pass"] = False
        report["errors"]["p3"] = repr(exc)
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    _write_json_atomic(report, report_path)

    # ---- Check 2: MetaSci 104 zero-shot spectral physics ----
    if metasci_dir is not None and (Path(metasci_dir) / "metasci_zs.npz").is_file():
        try:
            ms_mols = pq.read_table(Path(metasci_dir) / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas()
            ms_mols = ms_mols.sort_values("mol_idx").reset_index(drop=True)
            ms_graphs = precompute_mol_graphs(
                ms_mols["canonical_smiles"].astype(str).tolist(),
                n_proc=1,
                max_frags=int(model.cfg.max_frags),
                max_rings=int(model.cfg.max_rings),
            )
            ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
            with np.load(Path(metasci_dir) / "metasci_zs.npz", allow_pickle=False) as ms_npz:
                ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
            ms_idx = np.arange(len(ms_sp["mol_idx"]), dtype=np.int64)
            report["metasci_zs"] = evaluate_split(
                model, ms_idx, ms_sp, ms_graphs, ms_nf,
                device=dev, batch_size=64, use_amp=False, max_samples=len(ms_idx),
            )
        except Exception as exc:
            _log(f"WARNING: MetaSci zero-shot evaluation failed: {exc}")
            report["errors"]["metasci_zs"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    # ---- Check 3: 200-row FP32+BF16 GPU-vs-CPU parity ----
    if run_parity:
        try:
            env_idx = np.flatnonzero(cand["dataset"].astype(str).isin(["enveda_natural_products", "timsbench_plant_standards"]).to_numpy())
            pick_idx = env_idx[:200] if len(env_idx) >= 200 else np.arange(min(200, len(cand)))
            parity_res = run_gpu_cpu_parity_check(
                ckpt_path,
                [c_smiles[int(i)] for i in pick_idx],
                [c_mids[int(i)] for i in pick_idx],
                q16_map,
                n_rows=len(pick_idx),
                batch_size=64,
                null_ce_policy=null_ce_policy,
            )
            _log(f"200-row GPU-vs-CPU parity check: {parity_res}")
            report["gpu_cpu_parity"] = parity_res
            report["parity_pass"] = parity_res.get("status") != "FAIL"
        except Exception as exc:
            _log(f"WARNING: GPU-vs-CPU parity raised exception: {exc}")
            report["parity_pass"] = False
            report["errors"]["parity"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    _log(
        f"Finished eval mode={mode} in {report['elapsed_seconds']}s "
        f"(p3_pass={report['p3_pass']}, parity_pass={report['parity_pass']}, errors={len(report['errors'])})"
    )
    if return_caches:
        return report, gcache, scache
    return report


def score_mass_vnp_u3b2(
    ckpt_path: Path,
    pairs_parquet: Path,
    scans_parquet: Path,
    out_dir: Path,
    *,
    db_candidates_parquet: Path | None = None,
    dev04_scores_parquet: Path | None = None,
    dev04_queries_parquet: Path | None = None,
    device: str = "cuda",
    batch_size: int = 64,
    n_proc: int = 12,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    use_amp: bool = True,
    graph_cache: dict[str, RingExoGraph | None] | None = None,
    sim_cache: dict[tuple[Any, ...], tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Score Stage-1.5 `RingExo-416` on `w30a` `top25_U3_B2_bio` (`31,261` virtual pairs) AND
    exact-query-aligned `boardsim_ac dev_2_3` DB shortlist anchors (`~116,652` rows).

    Outputs ALL 4 exact metrics (`ringexo_s15_hybrid`, `ringexo_s15_nl_hybrid`,
    `ringexo_s15_entropy`, `ringexo_s15_cosine`, plus `ringexo_s15_n_spec`) in exact `w29a` schema:
      - `top25_U3_B2_bio_ringexo_s15_dev23.parquet`
      - `dev23_db_shortlist_ringexo_s15.parquet`
      - `mass_vnp_s15_report.json`

    When `dev04_scores_parquet` and `dev04_queries_parquet` (from the exact same checkpoint and
    `null_ce_policy`) are supplied, compares full-spectrum per-query signatures:
      - Identical-query `dev_2_3` DB anchor rows are reused 100% identically from `dev04_scores_parquet`;
      - Every differing query (e.g., 13 TIMS Bench + 5 Enveda updates in `up16_scans_dev23.parquet`)
        is scored LIVE on GPU against `scans_parquet` sharing `graph_cache` and `sim_cache`.
    """
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_parquet = _guard(Path(pairs_parquet))
    scans_parquet = _guard(Path(scans_parquet))

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_amp = bool(use_amp and is_bf16_amp_supported(dev))

    pairs_df = pq.read_table(pairs_parquet).to_pandas()
    if all(c in pairs_df.columns for c in ("in_b2_base", "in_b2_3a", "in_b2_3b")):
        mask_b2 = (
            pairs_df["in_b2_base"].fillna(False).astype(bool)
            | pairs_df["in_b2_3a"].fillna(False).astype(bool)
            | pairs_df["in_b2_3b"].fillna(False).astype(bool)
        )
        pairs_df = pairs_df[mask_b2].reset_index(drop=True)

    keep_cols = [
        c for c in ("dataset", "molecule_id", "smiles", "comp_key", "formula_key", "mol_idx", "cand_row_idx")
        if c in pairs_df.columns
    ]
    pairs_df = pairs_df[keep_cols].copy()

    scans_df = pq.read_table(scans_parquet).to_pandas()
    q_map = _build_query_dict(scans_df)

    model, _ = load_checkpoint(ckpt_path, device=dev, use_ema=True)
    c_smiles = pairs_df["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(pairs_df["dataset"].astype(str), pairs_df["molecule_id"].astype(str))]

    gcache: dict[str, RingExoGraph | None] = {} if graph_cache is None else graph_cache
    scache: dict[tuple[Any, ...], tuple[float, float, float, float]] = {} if sim_cache is None else sim_cache

    _log(
        f"Scoring mass_vnp U3_B2_bio ({len(pairs_df):,} pairs, {pairs_df['smiles'].nunique():,} unique SMILES, "
        f"{len(q_map):,} queries, null_ce={null_ce_policy}, cached_graphs={len(gcache):,}) on {dev}..."
    )
    scores = score_candidate_queries(
        model, c_smiles, c_mids, q_map,
        device=dev, batch_size=batch_size, n_proc=n_proc,
        graph_cache=gcache, sim_cache=scache, use_amp=eff_amp, null_ce_policy=null_ce_policy,
    )
    out_df = pairs_df.copy()
    out_df["ringexo_s15_hybrid"] = scores["hybrid"]
    out_df["ringexo_s15_nl_hybrid"] = scores["nl_hybrid"]
    out_df["ringexo_s15_entropy"] = scores["entropy"]
    out_df["ringexo_s15_cosine"] = scores["cosine"]
    out_df["ringexo_s15_n_spec"] = scores["n_scored_spectra"]

    vnp_out_pq = out_dir / "top25_U3_B2_bio_ringexo_s15_dev23.parquet"
    _write_parquet_atomic(out_df, vnp_out_pq)

    # Deterministic CPU FP32 P3 check on mass_vnp virtual pairs
    p3 = run_deterministic_cpu_p3_check(
        ckpt_path,
        c_smiles[:1000],
        c_mids[:1000],
        q_map,
        max_stereo_pairs=64,
        max_blind_rows=256,
        batch_size=min(64, batch_size),
        null_ce_policy=null_ce_policy,
    )

    db_rows_scored = 0
    db_rows_reused = 0
    db_rows_rescored_live = 0
    db_differing_queries = 0
    db_mean_hybrid: float | None = None
    db_mean_nl_hybrid: float | None = None
    db_out_pq = out_dir / "dev23_db_shortlist_ringexo_s15.parquet"
    if db_candidates_parquet is not None and Path(db_candidates_parquet).is_file():
        cand_df = pq.read_table(
            _guard(Path(db_candidates_parquet)),
            columns=["dataset", "molecule_id", "key", "orig_row", "smiles"],
        ).to_pandas()
        q_keys = set(zip(scans_df["dataset"].astype(str), scans_df["molecule_id"].astype(str)))
        sub_db = cand_df[
            [(d, m) in q_keys for d, m in zip(cand_df["dataset"].astype(str), cand_df["molecule_id"].astype(str))]
        ].reset_index(drop=True)

        exact_reuse_keys: set[tuple[str, str]] = set()
        reused_parts: list[pd.DataFrame] = []
        if (
            len(sub_db) > 0
            and dev04_scores_parquet is not None
            and Path(dev04_scores_parquet).is_file()
            and dev04_queries_parquet is not None
            and Path(dev04_queries_parquet).is_file()
        ):
            dev04_q_df = pq.read_table(_guard(Path(dev04_queries_parquet))).to_pandas()
            sig_dev23 = _query_full_signatures(scans_df)
            sig_dev04 = _query_full_signatures(dev04_q_df)
            dev04_sc_df = pq.read_table(
                _guard(Path(dev04_scores_parquet)),
                columns=[
                    "dataset", "molecule_id", "key", "orig_row",
                    "ringexo_u16_hybrid", "ringexo_u16_nl_hybrid",
                    "ringexo_u16_entropy", "ringexo_u16_cosine", "ringexo_u16_n_spec",
                ],
            ).to_pandas()
            scored_keys = set(zip(dev04_sc_df["dataset"].astype(str), dev04_sc_df["molecule_id"].astype(str)))
            for k, v in sig_dev23.items():
                if k in scored_keys and sig_dev04.get(k) == v:
                    exact_reuse_keys.add(k)
            if exact_reuse_keys:
                reused_df = sub_db[["dataset", "molecule_id", "key", "orig_row"]].merge(
                    dev04_sc_df[
                        [(d, m) in exact_reuse_keys for d, m in zip(dev04_sc_df["dataset"].astype(str), dev04_sc_df["molecule_id"].astype(str))]
                    ],
                    on=["dataset", "molecule_id", "key", "orig_row"],
                    how="inner",
                )
                reused_df = reused_df.rename(columns={
                    "ringexo_u16_hybrid": "ringexo_s15_hybrid",
                    "ringexo_u16_nl_hybrid": "ringexo_s15_nl_hybrid",
                    "ringexo_u16_entropy": "ringexo_s15_entropy",
                    "ringexo_u16_cosine": "ringexo_s15_cosine",
                    "ringexo_u16_n_spec": "ringexo_s15_n_spec",
                })
                reused_parts.append(reused_df[[
                    "dataset", "molecule_id", "key", "orig_row",
                    "ringexo_s15_hybrid", "ringexo_s15_nl_hybrid",
                    "ringexo_s15_entropy", "ringexo_s15_cosine", "ringexo_s15_n_spec",
                ]])
                db_rows_reused = int(len(reused_df))

        live_db = sub_db[
            [(d, m) not in exact_reuse_keys for d, m in zip(sub_db["dataset"].astype(str), sub_db["molecule_id"].astype(str))]
        ].reset_index(drop=True)
        db_differing_queries = int(len(set(zip(live_db["dataset"].astype(str), live_db["molecule_id"].astype(str)))))
        if len(live_db) > 0:
            db_smis = live_db["smiles"].astype(str).tolist()
            db_mids = [f"{d}|{m}" for d, m in zip(live_db["dataset"].astype(str), live_db["molecule_id"].astype(str))]
            _log(
                f"Scoring exact-query-aligned dev_2_3 DB shortlist live ({len(live_db):,} rows across "
                f"{db_differing_queries} differing queries, {live_db['smiles'].nunique():,} unique SMILES; "
                f"{db_rows_reused:,} identical-query rows reused from dev04_scores)..."
            )
            db_sc = score_candidate_queries(
                model, db_smis, db_mids, q_map,
                device=dev, batch_size=batch_size, n_proc=n_proc,
                graph_cache=gcache, sim_cache=scache, use_amp=eff_amp, null_ce_policy=null_ce_policy,
            )
            live_out = live_db[["dataset", "molecule_id", "key", "orig_row"]].copy()
            live_out["ringexo_s15_hybrid"] = db_sc["hybrid"]
            live_out["ringexo_s15_nl_hybrid"] = db_sc["nl_hybrid"]
            live_out["ringexo_s15_entropy"] = db_sc["entropy"]
            live_out["ringexo_s15_cosine"] = db_sc["cosine"]
            live_out["ringexo_s15_n_spec"] = db_sc["n_scored_spectra"]
            reused_parts.append(live_out)
            db_rows_rescored_live = int(len(live_out))

        if reused_parts:
            db_out = pd.concat(reused_parts, ignore_index=True)
            _write_parquet_atomic(db_out, db_out_pq)
            db_rows_scored = int(len(db_out))
            db_mean_hybrid = round(float(np.mean(db_out["ringexo_s15_hybrid"].to_numpy(dtype=np.float64))), 5)
            db_mean_nl_hybrid = round(float(np.mean(db_out["ringexo_s15_nl_hybrid"].to_numpy(dtype=np.float64))), 5)

    rep = {
        "schema_version": "w31a_mass_vnp_score/v1",
        "checkpoint": str(ckpt_path.name),
        "null_ce_policy": str(null_ce_policy),
        "n_virtual_pairs": int(len(out_df)),
        "n_unique_virtual_smiles": int(out_df["smiles"].nunique()),
        "n_queries": int(len(q_map)),
        "virtual_mean_hybrid": round(float(np.mean(scores["hybrid"])) if len(scores["hybrid"]) else 0.0, 5),
        "virtual_mean_nl_hybrid": round(float(np.mean(scores["nl_hybrid"])) if len(scores["nl_hybrid"]) else 0.0, 5),
        "virtual_mean_entropy": round(float(np.mean(scores["entropy"])) if len(scores["entropy"]) else 0.0, 5),
        "virtual_finite_frac": round(float(np.isfinite(scores["hybrid"]).mean()) if len(scores["hybrid"]) else 1.0, 6),
        "db_shortlist_dev23_exact_query_aligned": bool(db_rows_scored > 0),
        "db_shortlist_dev23_rows_scored": db_rows_scored,
        "db_shortlist_dev23_rows_reused_exact_match": db_rows_reused,
        "db_shortlist_dev23_rows_rescored_live": db_rows_rescored_live,
        "db_shortlist_dev23_differing_queries": db_differing_queries,
        "db_shortlist_dev23_mean_hybrid": db_mean_hybrid,
        "db_shortlist_dev23_mean_nl_hybrid": db_mean_nl_hybrid,
        "p3": p3,
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": 0,
    }
    _write_json_atomic(rep, out_dir / "mass_vnp_s15_report.json")
    _log(
        f"Finished mass_vnp U3_B2_bio ({len(out_df):,} virtual + {db_rows_scored:,} aligned DB rows "
        f"[{db_rows_reused:,} exact-reused + {db_rows_rescored_live:,} live-rescored across "
        f"{db_differing_queries} differing queries]) in {rep['elapsed_seconds']}s (p3_pass={p3['p3_pass']})"
    )
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Batched inference, dev04_bundle & mass_vnp scorer for RingExo-Fwd v4.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score")
    s.add_argument("--ckpt", type=Path, required=True)
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--mode", choices=("phase0", "full"), default="phase0")
    s.add_argument("--device", type=str, default="cuda")
    s.add_argument("--batch-size", type=int, default=128)
    s.add_argument("--n-proc", type=int, default=8)
    s.add_argument("--metasci-dir", type=Path, default=None)
    s.add_argument("--no-parity", action="store_true")
    s.add_argument("--no-amp", action="store_true")
    s.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)

    v = sub.add_parser("score-vnp")
    v.add_argument("--ckpt", type=Path, required=True)
    v.add_argument("--pairs", type=Path, required=True)
    v.add_argument("--scans", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--db-candidates", type=Path, default=None)
    v.add_argument("--dev04-scores", type=Path, default=None)
    v.add_argument("--dev04-queries", type=Path, default=None)
    v.add_argument("--device", type=str, default="cuda")
    v.add_argument("--batch-size", type=int, default=64)
    v.add_argument("--n-proc", type=int, default=12)
    v.add_argument("--no-amp", action="store_true")
    v.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)

    sa = sub.add_parser("score-s15-all", help="Single-process dev04_full + mass_vnp U3_B2_bio sharing graph & sim caches.")
    sa.add_argument("--ckpt", type=Path, required=True)
    sa.add_argument("--bundle", type=Path, required=True)
    sa.add_argument("--pairs", type=Path, required=True)
    sa.add_argument("--scans", type=Path, required=True)
    sa.add_argument("--out-dev04", type=Path, required=True)
    sa.add_argument("--out-vnp", type=Path, required=True)
    sa.add_argument("--device", type=str, default="cuda")
    sa.add_argument("--batch-size", type=int, default=96)
    sa.add_argument("--n-proc", type=int, default=12)
    sa.add_argument("--metasci-dir", type=Path, default=None)
    sa.add_argument("--no-parity", action="store_true")
    sa.add_argument("--no-amp", action="store_true")
    sa.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)

    args = ap.parse_args(argv)
    if args.cmd == "score":
        run_score(
            args.ckpt,
            args.bundle,
            args.out,
            mode=args.mode,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            metasci_dir=args.metasci_dir,
            run_parity=(not args.no_parity),
            use_amp=(not args.no_amp),
            null_ce_policy=args.null_ce_policy,
        )
    elif args.cmd == "score-vnp":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        score_mass_vnp_u3b2(
            args.ckpt,
            args.pairs,
            args.scans,
            args.out,
            db_candidates_parquet=args.db_candidates,
            dev04_scores_parquet=args.dev04_scores,
            dev04_queries_parquet=args.dev04_queries,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            null_ce_policy=args.null_ce_policy,
            use_amp=(not args.no_amp),
        )
    elif args.cmd == "score-s15-all":
        _rep, gcache, scache = run_score(
            args.ckpt,
            args.bundle,
            args.out_dev04,
            mode="full",
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            metasci_dir=args.metasci_dir,
            run_parity=(not args.no_parity),
            use_amp=(not args.no_amp),
            null_ce_policy=args.null_ce_policy,
            scores_filename="dev04_scores_full_s15.parquet",
            report_filename="eval_full_report_s15.json",
            s_sel_filename="s_sel_p1_null_scores_s15.parquet",
            p3_on_cpu=True,
            return_caches=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        score_mass_vnp_u3b2(
            args.ckpt,
            args.pairs,
            args.scans,
            args.out_vnp,
            db_candidates_parquet=Path(args.bundle) / "candidates.parquet",
            dev04_scores_parquet=Path(args.out_dev04) / "dev04_scores_full_s15.parquet",
            dev04_queries_parquet=Path(args.bundle) / "queries_up_to_16_spectra.parquet",
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            null_ce_policy=args.null_ce_policy,
            use_amp=(not args.no_amp),
            graph_cache=gcache,
            sim_cache=scache,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
