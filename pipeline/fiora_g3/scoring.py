"""Fast GPU/CPU batched simulation & exact spectral scoring for FIORA-Graphormer v3.

Implements:
  - Peak merging (`0.005 Da` tolerance) and top-100 simulated spectrum assembly
  - Exact `simulated.py`-parity 1-to-1 greedy sqrt-cosine (`cosine_sim`) and
    Li et al. (Nature Methods 2021) weighted spectral entropy similarity (`entropy_sim`),
    plus `hybrid = 0.5 * cosine_sim + 0.5 * entropy_sim`
  - Stepped collision energy `(ce_min, ce_mean, ce_max, ce_kind)` + polarity conditioning
  - Deterministic length-sorted fp32 GPU/CPU batching (exact `P3 blind == 0.0` & `P3 stereo == 0.0`)
  - 200-row GPU-vs-CPU parity verification (`run_gpu_cpu_parity_check`)
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.fiora_g3.chemistry import (
    ADDUCT_PREC_OFFSET,
    MAX_FRAGS,
    MAX_SPD,
    MolCleavageGraphV3,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    polarity_id,
    strip_stereo,
)
from pipeline.fiora_g3.model import (
    BELOW_PRECURSOR_DA,
    TOL_DA,
    TOL_PPM,
    FioraG3Model,
    batch_to_device,
    collate_graphs,
)

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    def _njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

FLOOR = 0.005
MEASURED_TOP = 60
SIMULATED_TOP = 100
MERGE_DA = 0.005
_LN4 = float(math.log(4.0))
MERGE_204060 = ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))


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


def prep_query_peaks(
    mz: Any,
    inten: Any,
    precursor_mz: float,
    *,
    below_precursor: float = BELOW_PRECURSOR_DA,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Filter measured query peaks below `precursor_mz - below_precursor`. Returns None if empty (`P3 blind == 0.0`)."""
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
    return np.ascontiguousarray(m[o], np.float64), np.ascontiguousarray(it[o], np.float64), cut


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


def score_spectrum_pair(
    mmz: np.ndarray,
    mit: np.ndarray,
    cut: float,
    smz: np.ndarray,
    sit: np.ndarray,
) -> tuple[float, float, float]:
    """Return `(cosine, entropy, hybrid)` between a prepped measured spectrum and a predicted spectrum."""
    if len(mmz) == 0 or len(smz) == 0:
        return 0.0, 0.0, 0.0
    keep = smz <= cut
    if not keep.any():
        return 0.0, 0.0, 0.0
    smz_f = smz[keep]
    sit_f = sit[keep]
    if len(sit_f) > SIMULATED_TOP:
        idx = np.argsort(-sit_f, kind="stable")[:SIMULATED_TOP]
        smz_f, sit_f = smz_f[idx], sit_f[idx]
        o = np.argsort(smz_f, kind="stable")
        smz_f, sit_f = np.ascontiguousarray(smz_f[o], np.float64), np.ascontiguousarray(sit_f[o], np.float64)
    else:
        smz_f = np.ascontiguousarray(smz_f, np.float64)
        sit_f = np.ascontiguousarray(sit_f, np.float64)
    cos_v, ent_v = _cosine_and_entropy_core(mmz, mit, smz_f, sit_f, TOL_DA, TOL_PPM)
    return float(cos_v), float(ent_v), float(0.5 * (cos_v + ent_v))


# ----------------------------------------------------------------------------- batched GPU/CPU simulator


def _featurize_worker(args_triple: tuple[list[str], int, int]) -> list[tuple[str, MolCleavageGraphV3 | None]]:
    smiles_chunk, max_frags, max_spd = args_triple
    return [(s, featurize_molecule(s, max_frags=max_frags, max_spd=max_spd)) for s in smiles_chunk]


def featurize_smiles_map(
    smiles_list: list[str],
    *,
    n_proc: int = 8,
    max_frags: int = MAX_FRAGS,
    max_spd: int = MAX_SPD,
) -> dict[str, MolCleavageGraphV3 | None]:
    """Featurize unique SMILES strings in parallel (stereo-free, deterministic)."""
    uniq = sorted(set(smiles_list))
    if len(uniq) < 256 or n_proc <= 1:
        return {s: featurize_molecule(s, max_frags=max_frags, max_spd=max_spd) for s in uniq}
    chunk_sz = max(1, (len(uniq) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [(uniq[i : i + chunk_sz], max_frags, max_spd) for i in range(0, len(uniq), chunk_sz)]
    out: dict[str, MolCleavageGraphV3 | None] = {}
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for part in ex.map(_featurize_worker, chunks):
            for s, g in part:
                out[s] = g
    return out


def cuda_bf16_native_supported(device: str | torch.device | int | None = None) -> bool:
    """Return True strictly on Ampere/Ada+ (`sm_80+`) CUDA GPUs with native hardware BF16.

    PyTorch 2.x `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, which
    returns True on Turing Tesla T4 (`sm_75`). Gating on `get_device_capability >= 8` guarantees
    Kaggle `2x T4` runs rock-solid native FP32 while L4/A100 (`sm_89`/`sm_80`) uses BF16.
    """
    if not torch.cuda.is_available():
        return False
    dev = 0 if device is None else (torch.device(device) if not isinstance(device, (int, torch.device)) else device)
    if isinstance(dev, torch.device) and dev.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(dev)
    return bool(int(major) >= 8 and torch.cuda.is_bf16_supported())


@torch.no_grad()
def predict_spectra_batch(
    model: FioraG3Model,
    graphs: list[MolCleavageGraphV3],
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
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict merged `(mz, prob)` spectra for a list of `(graph, condition)` jobs.

    Uses deterministic length-sorted batching with BF16/TF32 backbone acceleration on CUDA
    (`use_amp=True` default; heads, softmax, peak merging, and cosine/entropy stay strictly
    FP32) for 2-3x faster GPU scoring while preserving exact `P3 stereo == 0.0` invariance.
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
    amp_ok = bool(use_amp and cuda_bf16_native_supported(dev))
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
    results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n

    for s0 in range(0, n, batch_size):
        idxs = order[s0 : min(s0 + batch_size, n)]
        b = collate_graphs(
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
            max_spd=model.cfg.max_spd,
        )
        b = batch_to_device(b, dev)
        if amp_ok:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(b)
        else:
            out = model(b)
        probs = F.softmax(out["logits"].float(), dim=-1).cpu().numpy()
        slot_mz = out["slot_mz"].float().cpu().numpy()
        slot_valid = out["slot_valid"].cpu().numpy()
        for local_i, orig_i in enumerate(idxs):
            valid_i = slot_valid[local_i]
            results[orig_i] = merge_predicted_peaks(slot_mz[local_i][valid_i], probs[local_i][valid_i])
    return results  # type: ignore[return-value]


def score_candidate_queries(
    model: FioraG3Model,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    n_proc: int = 4,
    instrument_override: int | None = None,
    null_ce_policy: str = "native",
    graph_cache: dict[str, MolCleavageGraphV3 | None] | None = None,
    sim_cache: dict[tuple[str, int, int, int, int, int, int, int], tuple[np.ndarray, np.ndarray]] | None = None,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Score candidate rows against each molecule's query spectra.

    Returns dict of float64 arrays of length `len(candidate_smiles)`:
      `hybrid`, `cosine`, `entropy`, `n_scored_spectra`.
    Empty query spectra always yield exact `0.0` (`P3 blind == 0.0`).
    """
    n_rows = len(candidate_smiles)
    out_cos = np.zeros(n_rows, dtype=np.float64)
    out_ent = np.zeros(n_rows, dtype=np.float64)
    out_hyb = np.zeros(n_rows, dtype=np.float64)
    out_cnt = np.zeros(n_rows, dtype=np.int32)
    if n_rows == 0:
        return {"hybrid": out_hyb, "cosine": out_cos, "entropy": out_ent, "n_scored_spectra": out_cnt}

    max_frags = int(model.cfg.max_frags)
    max_spd = int(model.cfg.max_spd)

    # 1. Stereo-free canonicalization + graph featurization
    canon_smiles = [strip_stereo(s) for s in candidate_smiles]
    need = [c for c in set(canon_smiles) if c is not None and (graph_cache is None or c not in graph_cache)]
    gmap: dict[str, MolCleavageGraphV3 | None] = {} if graph_cache is None else graph_cache
    if need:
        gmap.update(featurize_smiles_map(need, n_proc=n_proc, max_frags=max_frags, max_spd=max_spd))

    # 2. Pre-process all query spectra per molecule once
    prepped_by_mol: dict[str, list[dict[str, Any]]] = {}
    for mid, specs in query_spectra_by_mol.items():
        plist = []
        for sp in specs:
            pmz = float(sp.get("precursor_mz") or 0.0)
            p = prep_query_peaks(sp.get("mz"), sp.get("inten"), pmz)
            if p is None:
                continue
            mmz, mit, cut = p
            aid = adduct_id(sp.get("adduct"))
            iid = (
                int(instrument_override)
                if instrument_override is not None
                else instrument_id(sp.get("instrument_class"), sp.get("instrument_type"))
            )
            ck, cmin, cmean, cmax, ckn = ce_features(sp.get("ce_ev"), sp.get("is_stepped"))
            plist.append({
                "mmz": mmz,
                "mit": mit,
                "cut": cut,
                "prec_mz": pmz,
                "adduct_id": aid,
                "polarity_raw": sp.get("ionization_mode"),
                "inst_id": iid,
                "ce_kind": ck,
                "ce_min": cmin,
                "ce_ev": cmean,
                "ce_max": cmax,
                "ce_known": ckn,
            })
        if plist:
            prepped_by_mol[mid] = plist

    # 3. Deduplicate unique simulation keys: (canon_smi, aid, pol, iid, ck, b_min, b_mean, b_max)
    #    When `sim_cache` is provided, already-simulated keys are reused (<= 1e-9 batch-padding
    #    parity) across passes (e.g. u16 -> u3 -> S_sel P1) without re-running the neural network.
    sim_keys: dict[tuple[str, int, int, int, int, int, int, int], int] = {}
    sim_key_list: list[tuple[str, int, int, int, int, int, int, int]] = []
    sim_graphs: list[MolCleavageGraphV3] = []
    sim_add: list[int] = []
    sim_pol: list[int] = []
    sim_inst: list[int] = []
    sim_ck: list[int] = []
    sim_cmin: list[float] = []
    sim_cv: list[float] = []
    sim_cmax: list[float] = []
    sim_ckn: list[bool] = []
    sim_pmz: list[float] = []

    row_jobs: list[tuple[int, dict[str, Any], list[tuple[tuple[str, int, int, int, int, int, int, int], float]]]] = []

    def _register_sim(
        csmi: str,
        g: MolCleavageGraphV3,
        aid: int,
        pol_i: int,
        iid: int,
        ck: int,
        cmin: float,
        cmean: float,
        cmax: float,
        ckn: bool,
    ) -> tuple[str, int, int, int, int, int, int, int]:
        if ckn:
            b_min, b_mean, b_max = int(round(cmin)), int(round(cmean)), int(round(cmax))
        else:
            b_min, b_mean, b_max = -1, -1, -1
        key = (csmi, aid, pol_i, iid, ck, b_min, b_mean, b_max)
        if (sim_cache is None or key not in sim_cache) and (key not in sim_keys):
            sim_keys[key] = len(sim_graphs)
            sim_key_list.append(key)
            sim_graphs.append(g)
            sim_add.append(aid)
            sim_pol.append(pol_i)
            sim_inst.append(iid)
            sim_ck.append(ck)
            sim_cmin.append(float(b_min) if ckn else 0.0)
            sim_cv.append(float(b_mean) if ckn else 0.0)
            sim_cmax.append(float(b_max) if ckn else 0.0)
            sim_ckn.append(ckn)
            sim_pmz.append(float(g.mol_mass + ADDUCT_PREC_OFFSET[aid]))
        return key

    for r_idx in range(n_rows):
        csmi = canon_smiles[r_idx]
        if csmi is None:
            continue
        g = gmap.get(csmi)
        if g is None:
            continue
        specs = prepped_by_mol.get(candidate_mol_ids[r_idx])
        if not specs:
            continue
        for sp in specs:
            aid = sp["adduct_id"]
            if aid == 0:
                aid = infer_adduct_from_precursor(g.mol_mass, sp["prec_mz"], sp["polarity_raw"])
            pol_i = polarity_id(sp["polarity_raw"], aid)
            if (not sp["ce_known"]) and null_ce_policy == "merge204060":
                parts = [
                    (_register_sim(csmi, g, aid, pol_i, sp["inst_id"], 1, ev, ev, ev, True), w)
                    for ev, w in MERGE_204060
                ]
            elif (not sp["ce_known"]) and null_ce_policy == "stepped204060":
                parts = [(_register_sim(csmi, g, aid, pol_i, sp["inst_id"], 2, 20.0, 40.0, 60.0, True), 1.0)]
            else:
                parts = [
                    (
                        _register_sim(
                            csmi, g, aid, pol_i, sp["inst_id"], sp["ce_kind"],
                            sp["ce_min"], sp["ce_ev"], sp["ce_max"], sp["ce_known"],
                        ),
                        1.0,
                    )
                ]
            row_jobs.append((r_idx, sp, parts))

    if not row_jobs:
        return {"hybrid": out_hyb, "cosine": out_cos, "entropy": out_ent, "n_scored_spectra": out_cnt}

    # 4. Run batched GPU/CPU simulation once per uncached unique (candidate, condition)
    local_preds: dict[tuple[str, int, int, int, int, int, int, int], tuple[np.ndarray, np.ndarray]] = (
        {} if sim_cache is None else sim_cache
    )
    if sim_graphs:
        new_preds = predict_spectra_batch(
            model,
            sim_graphs,
            adducts=sim_add,
            polarities=sim_pol,
            instruments=sim_inst,
            ce_kinds=sim_ck,
            ce_mins=sim_cmin,
            ce_evs=sim_cv,
            ce_maxs=sim_cmax,
            ce_knowns=sim_ckn,
            precursor_mzs=sim_pmz,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
        )
        for k, pred in zip(sim_key_list, new_preds):
            local_preds[k] = pred

    # 5. Exact 1-to-1 cosine & entropy scoring per (row, spectrum)
    for r_idx, sp, parts in row_jobs:
        if len(parts) == 1:
            smz, sit = local_preds[parts[0][0]]
        else:
            all_m = []
            all_p = []
            for skey, w in parts:
                m_i, p_i = local_preds[skey]
                if len(m_i) > 0:
                    all_m.append(m_i)
                    all_p.append(p_i * w)
            if all_m:
                smz, sit = merge_predicted_peaks(np.concatenate(all_m), np.concatenate(all_p))
            else:
                smz, sit = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        c_v, e_v, h_v = score_spectrum_pair(sp["mmz"], sp["mit"], sp["cut"], smz, sit)
        out_cos[r_idx] += c_v
        out_ent[r_idx] += e_v
        out_hyb[r_idx] += h_v
        out_cnt[r_idx] += 1

    nz = out_cnt > 0
    out_cos[nz] /= out_cnt[nz]
    out_ent[nz] /= out_cnt[nz]
    out_hyb[nz] /= out_cnt[nz]
    return {"hybrid": out_hyb, "cosine": out_cos, "entropy": out_ent, "n_scored_spectra": out_cnt}


def run_gpu_cpu_parity_check(
    ckpt_path: Any,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    n_rows: int = 200,
    batch_size: int = 64,
    null_ce_policy: str = "native",
    min_pearson_r: float = 0.9999,
    min_bf16_pearson_r: float = 0.999,
) -> dict[str, Any]:
    """Verify GPU-vs-CPU parity on `n_rows` candidate rows via `weights_only=True`.

    Checks BOTH exact FP32 GPU vs CPU (`r >= 0.9999`) AND production BF16/TF32 GPU vs CPU
    (`r >= 0.999`) so fast GPU scoring never introduces silent score drift.
    """
    from pipeline.fiora_g3.model import load_checkpoint

    k = min(int(n_rows), len(candidate_smiles))
    if k == 0:
        return {"status": "skipped_empty", "n_rows": 0}
    smis = candidate_smiles[:k]
    mids = candidate_mol_ids[:k]

    m_cpu, _ = load_checkpoint(ckpt_path, device="cpu", use_ema=True)
    gmap = featurize_smiles_map(
        [c for s in smis if (c := strip_stereo(s)) is not None],
        n_proc=1,
        max_frags=int(m_cpu.cfg.max_frags),
        max_spd=int(m_cpu.cfg.max_spd),
    )
    s_cpu = score_candidate_queries(
        m_cpu, smis, mids, query_spectra_by_mol, device="cpu", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=False,
    )

    if not torch.cuda.is_available():
        return {"status": "cpu_only", "n_rows": k, "cpu_mean_hybrid": float(np.mean(s_cpu["hybrid"]))}

    m_gpu, _ = load_checkpoint(ckpt_path, device="cuda", use_ema=True)
    s_gpu_fp32 = score_candidate_queries(
        m_gpu, smis, mids, query_spectra_by_mol, device="cuda", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=False,
    )
    s_gpu_amp = score_candidate_queries(
        m_gpu, smis, mids, query_spectra_by_mol, device="cuda", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=True,
    )

    def _cmp(sg: dict[str, np.ndarray], thresh: float) -> dict[str, Any]:
        a = s_cpu["hybrid"]
        b = sg["hybrid"]
        max_diff = float(np.max(np.abs(a - b)))
        r = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else (1.0 if max_diff < 1e-6 else 0.0)
        ok = bool(math.isfinite(r) and r >= thresh)
        return {
            "passed": ok,
            "pearson_r_hybrid": round(r, 8),
            "max_abs_diff_hybrid": round(max_diff, 8),
            "max_abs_diff_cosine": round(float(np.max(np.abs(s_cpu["cosine"] - sg["cosine"]))), 8),
            "max_abs_diff_entropy": round(float(np.max(np.abs(s_cpu["entropy"] - sg["entropy"]))), 8),
        }

    fp32_cmp = _cmp(s_gpu_fp32, min_pearson_r)
    amp_cmp = _cmp(s_gpu_amp, min_bf16_pearson_r)
    passed = bool(fp32_cmp["passed"] and amp_cmp["passed"])
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "n_rows": k,
        "pearson_r_hybrid": fp32_cmp["pearson_r_hybrid"],
        "max_abs_diff_hybrid": fp32_cmp["max_abs_diff_hybrid"],
        "fp32_gpu_vs_cpu": fp32_cmp,
        "prod_bf16_gpu_vs_cpu": amp_cmp,
    }
