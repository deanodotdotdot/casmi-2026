"""Idea #36: Double-Differential Parent-to-Product Spectral Shift + SIMILE Laplacian Shift.

Production module (zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline
Kaggle/Colab). Provides:
  1. Pure-NumPy double-differential + SIMILE Laplacian shift feature extraction (`compute_double_diff_features`).
  2. Batched live GLACIER v2 e35 simulation of unique parent + top-K novel candidate SMILES
     (`simulate_shift_spectra`), checking read-only GLACIER v2 stores first and simulating any
     missing SMILES once per run using the pipeline's existing `s3_arm3_v2.pt` / `s3_neg_v2.pt`.
  3. Live feature attachment (`attach_live_shift_features`) populating the 8 monotone `+1`
     `SHIFT_EXTRA_FEATURES` on each molecule's `novels_ready` candidate dicts.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS

TOP_K_SIM = 12
POS_ADDUCTS = frozenset({
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+H-H2O]+", "[M+H-2H2O]+", "[M+Na]+", "[M+K]+",
})
NEG_ADDUCTS = frozenset({
    "[M-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-",
})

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


def prep_spectrum(
    mzs: Any,
    ints: Any,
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


def match_peaks_greedy(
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


def modcos(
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
    m0 = match_peaks_greedy(mz_a, w_a, mz_b, w_b, shift=0.0)
    dm = prec_a - prec_b
    pairs: list[tuple[float, int, int]] = [(float(w_a[i] * w_b[j]), i, j) for i, j in m0]
    if abs(dm) > 0.02:
        ms = match_peaks_greedy(mz_a, w_a, mz_b, w_b, shift=dm)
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


def diff_spectrum(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed difference spectrum dS = S_prod - S_par on merged m/z axis."""
    matched = match_peaks_greedy(mz_prod, w_prod, mz_par, w_par, shift=0.0)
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


def signed_diff_cosine(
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
    matches = match_peaks_greedy(mz_a, np.abs(d_a), mz_b, np.abs(d_b), shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
    dot_all = sum(float(d_a[i] * d_b[j]) for i, j in matches)
    cos_all = float(dot_all / (na * nb))

    pa_mask = d_a > 0.0
    pb_mask = d_b > 0.0
    gain_cos = 0.0
    if np.any(pa_mask) and np.any(pb_mask):
        ga, gb = d_a[pa_mask], d_b[pb_mask]
        nga, ngb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
        if nga > 1e-12 and ngb > 1e-12:
            gm = match_peaks_greedy(mz_a[pa_mask], ga, mz_b[pb_mask], gb, shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
            gain_cos = float(sum(float(ga[i] * gb[j]) for i, j in gm) / (nga * ngb))

    la_mask = d_a < 0.0
    lb_mask = d_b < 0.0
    loss_cos = 0.0
    if np.any(la_mask) and np.any(lb_mask):
        la, lb = -d_a[la_mask], -d_b[lb_mask]
        nla, nlb = float(np.linalg.norm(la)), float(np.linalg.norm(lb))
        if nla > 1e-12 and nlb > 1e-12:
            lm = match_peaks_greedy(mz_a[la_mask], la, mz_b[lb_mask], lb, shift=0.0, tol_da=tol_da, tol_ppm=tol_ppm)
            loss_cos = float(sum(float(la[i] * lb[j]) for i, j in lm) / (nla * nlb))

    return float(np.clip(cos_all, -1.0, 1.0)), float(np.clip(gain_cos, 0.0, 1.0)), float(np.clip(loss_cos, 0.0, 1.0))


def rxn_shifted_profile(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
    delta_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract parent peaks m_P that appear shifted to (m_P + delta_m) in the product spectrum."""
    if len(mz_prod) == 0 or len(mz_par) == 0 or abs(delta_m) < 0.02:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    matches = match_peaks_greedy(mz_prod, w_prod, mz_par, w_par, shift=delta_m, tol_da=0.015, tol_ppm=20.0)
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


def simile_laplacian_shift_profile(
    mz_prod: np.ndarray,
    w_prod: np.ndarray,
    mz_par: np.ndarray,
    w_par: np.ndarray,
    *,
    max_peaks: int = 32,
    bin_da: float = 0.05,
    max_shift: float = 250.0,
) -> dict[int, float]:
    """Deterministic SIMILE-style Laplacian mass-delta alignment profile (pure NumPy)."""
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

    shifts = mz_p[:, None] - mz_r[None, :]
    weights = w_p[:, None] * w_r[None, :]
    valid = np.abs(shifts) <= max_shift
    if not np.any(valid):
        return {}
    s_bins = np.rint(shifts[valid] / bin_da).astype(np.int64)
    w_vals = weights[valid]

    uniq_bins, inv = np.unique(s_bins, return_inverse=True)
    bin_w = np.bincount(inv, weights=w_vals)
    bin_cnt = np.bincount(inv).astype(np.float64)
    coherence = bin_w * np.sqrt(np.maximum(bin_cnt - 0.5, 0.5))
    nrm = float(np.linalg.norm(coherence))
    if nrm <= 1e-12:
        return {}
    coherence = coherence / nrm
    if len(uniq_bins) > 40:
        top_i = np.argpartition(coherence, -40)[-40:]
        uniq_bins = uniq_bins[top_i]
        coherence = coherence[top_i]
    return {int(b): float(v) for b, v in zip(uniq_bins, coherence) if v > 1e-6}


def sparse_cos(a: Mapping[int, float], b: Mapping[int, float]) -> float:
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
    dm_obs_m, dm_obs_d = diff_spectrum(q_mz, q_w, ref_p_mz, ref_p_w)
    dm_sim_m, dm_sim_d = diff_spectrum(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w)
    c_cos, g_ov, l_ov = signed_diff_cosine(dm_obs_m, dm_obs_d, dm_sim_m, dm_sim_d)

    if abs(delta_m_rxn) > 0.02:
        rm_obs, rw_obs = rxn_shifted_profile(q_mz, q_w, ref_p_mz, ref_p_w, delta_m_rxn)
        rm_sim, rw_sim = rxn_shifted_profile(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w, delta_m_rxn)
        if len(rm_obs) > 0 and len(rm_sim) > 0:
            rm = match_peaks_greedy(rm_obs, rw_obs, rm_sim, rw_sim, shift=0.0, tol_da=0.015, tol_ppm=20.0)
            rxn_cos = float(min(1.0, max(0.0, sum(float(rw_obs[i] * rw_sim[j]) for i, j in rm))))
        else:
            rxn_cos = 0.0
    else:
        rxn_cos = g_ov

    prof_obs = simile_laplacian_shift_profile(q_mz, q_w, ref_p_mz, ref_p_w)
    prof_sim = simile_laplacian_shift_profile(sim_c_mz, sim_c_w, sim_p_mz, sim_p_w)
    sim_cos = sparse_cos(prof_obs, prof_sim)
    return c_cos, g_ov, l_ov, rxn_cos, sim_cos


def exact_mass_map(smiles_list: Sequence[str]) -> dict[str, float]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    out: dict[str, float] = {}
    for smi in smiles_list:
        if not smi or smi in out:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out[smi] = float(Descriptors.ExactMolWt(m))
    return out


def simulate_shift_spectra(
    needed: Mapping[tuple[str, str], str],
    *,
    pos_ckpt: Path | None = None,
    neg_ckpt: Path | None = None,
    batch_size: int = 64,
    device: str | None = None,
    use_stores: bool = True,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load e35 GLACIER v2 spectra from read-only stores (if present) and simulate missing SMILES once.

    `needed` maps `(molecule_key, polarity)` -> `smiles` where `polarity` in `{"pos", "neg"}`.
    Returns `(molecule_key, polarity)` -> `(mz_arr, sqrt_l2_weight_arr)`.
    """
    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if not needed:
        return sims

    missing = dict(needed)
    if use_stores:
        for pol, sdir in (
            ("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35"),
        ):
            want = {k for k, p in missing if p == pol}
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
                    sims[(k, pol)] = prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    if not missing:
        return sims

    import torch
    from pipeline.glacier import timstof as GT

    eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pos_p = Path(pos_ckpt) if pos_ckpt is not None else (INPUTS / "glacier" / "s3_arm3_v2.pt")
    neg_p = Path(neg_ckpt) if neg_ckpt is not None else (INPUTS / "glacier" / "s3_neg_v2.pt")

    for pol, ckpt_p, adduct in (("pos", pos_p, "[M+H]+"), ("neg", neg_p, "[M-H]-")):
        items = sorted((k, smi) for (k, p), smi in missing.items() if p == pol and smi)
        if not items or not ckpt_p.is_file():
            continue
        model = GT.load_checkpoint(ckpt_p, device=eff_dev)
        bs = max(1, int(batch_size))
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            smis = [s for _, s in chunk]
            energies = [35.0] * len(chunk)
            try:
                res = GT.simulate_timstof(model, smis, energies, adduct=adduct, instrument="timsTOF", batch_size=len(chunk), device=eff_dev)
            except Exception:
                res = []
                for s in smis:
                    try:
                        res.append(GT.simulate_timstof(model, [s], [35.0], adduct=adduct, instrument="timsTOF", batch_size=1, device=eff_dev)[0])
                    except Exception:
                        res.append(None)
            for (k, _), sim in zip(chunk, res):
                if sim is None or len(sim.mz) == 0:
                    sims[(k, pol)] = (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))
                else:
                    sims[(k, pol)] = prep_spectrum(sim.mz, sim.intensity, top_n=80, floor=0.002)
    return sims


def load_query_spectra_from_parquet(
    spectra_path: Path,
    molecule_ids: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load and preprocess query MS2 spectra from a `spectra.parquet` file for `#36` shift features."""
    schema_names = set(pq.read_schema(spectra_path).names)
    mz_col = "ms2_mzs" if "ms2_mzs" in schema_names else "mz"
    int_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in schema_names else "intensity"
    tbl = pq.read_table(
        spectra_path,
        columns=["molecule_id", "adduct", "precursor_mz", mz_col, int_col],
    )
    out: dict[str, list[dict[str, Any]]] = {}
    mids = tbl["molecule_id"].to_pylist()
    adducts = tbl["adduct"].to_pylist()
    pmzs = tbl["precursor_mz"].to_pylist()
    mzs = tbl[mz_col].to_pylist()
    ints = tbl[int_col].to_pylist()
    for mid, add, pmz, m, it in zip(mids, adducts, pmzs, mzs, ints):
        mid_s = str(mid)
        if molecule_ids is not None and mid_s not in molecule_ids:
            continue
        add_s = str(add or "")
        if add_s in POS_ADDUCTS:
            pol = "pos"
        elif add_s in NEG_ADDUCTS:
            pol = "neg"
        else:
            continue
        pmz_f = float(pmz) if pmz is not None else 0.0
        mz_p, w_p = prep_spectrum(m, it, precursor_mz=pmz_f if pmz_f > 0.0 else None)
        if len(mz_p) == 0:
            continue
        out.setdefault(mid_s, []).append({
            "adduct": add_s,
            "polarity": pol,
            "precursor_mz": pmz_f,
            "mz": mz_p,
            "w": w_p,
        })
    return out


def _is_hidden_code(hide_codes: np.ndarray | None, m_idx: int, sidx: int, n_ref: int) -> bool:
    if hide_codes is None or m_idx < 0 or len(hide_codes) == 0:
        return False
    code = int(m_idx) * int(n_ref) + int(sidx)
    pos = int(np.searchsorted(hide_codes, code))
    return pos < len(hide_codes) and int(hide_codes[pos]) == code


def attach_live_shift_features(
    novels_by_mid: Mapping[str, list[dict[str, Any]]],
    query_spectra_by_mid: Mapping[str, list[dict[str, Any]]],
    ref: Any,
    parent_smiles: Mapping[str, str],
    *,
    hide_mol_pos: Mapping[str, int] | None = None,
    hide_codes: np.ndarray | None = None,
    pos_ckpt: Path | None = None,
    neg_ckpt: Path | None = None,
    batch_size: int = 64,
    device: str | None = None,
    top_k_sim: int = TOP_K_SIM,
    precomputed_sims: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, int]:
    """Compute and attach the exact 8 `#36` `dd_*` features in-place on `novels_by_mid`
    (bit-exact parity with `run_part2_double_diff_shift.attach_shift_features`)."""
    from pipeline.isomer_rank import local_isomer_reranker as LIR

    needed: dict[tuple[str, str], str] = {}
    all_smis: set[str] = set()
    used_pkeys: set[str] = set()

    for mid, novs in novels_by_mid.items():
        if not novs:
            continue
        q_list = query_spectra_by_mid.get(mid, ())
        pols = {str(qs["polarity"]) for qs in q_list}
        if not pols:
            continue
        sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
        top_idx = np.argsort(-sp_arr, kind="mergesort")[: int(top_k_sim)]
        for idx in top_idx:
            g = novs[int(idx)]
            pk = g.get("best_parent_key")
            if not pk:
                continue
            pk_s = str(pk)
            psmi = parent_smiles.get(pk_s, "")
            csmi = str(g.get("smiles", "") or "")
            if not psmi or not csmi:
                continue
            ck_s = str(g["key"])
            used_pkeys.add(pk_s)
            all_smis.add(psmi)
            all_smis.add(csmi)
            for pol in pols:
                needed[(pk_s, pol)] = psmi
                needed[(ck_s, pol)] = csmi

    if precomputed_sims is not None:
        sims = dict(precomputed_sims)
        rem = {kp: s for kp, s in needed.items() if kp not in sims}
        if rem:
            sims.update(simulate_shift_spectra(rem, pos_ckpt=pos_ckpt, neg_ckpt=neg_ckpt, batch_size=batch_size, device=device))
    else:
        sims = simulate_shift_spectra(needed, pos_ckpt=pos_ckpt, neg_ckpt=neg_ckpt, batch_size=batch_size, device=device)

    mass_map = exact_mass_map(sorted(all_smis))
    sorted_pkeys = sorted(used_pkeys)
    pkey_idx_map = dict(zip(sorted_pkeys, ref.key_index(sorted_pkeys).tolist())) if sorted_pkeys else {}
    ref_spec_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def _get_ref_spec(sidx: int) -> tuple[np.ndarray, np.ndarray, float]:
        got = ref_spec_cache.get(sidx)
        if got is not None:
            return got
        st_p = int(ref.spectrum_peak_starts[sidx])
        en_p = int(ref.spectrum_peak_starts[sidx + 1])
        pmz = float(ref.spectrum_precursor_mz[sidx])
        mz_p, w_p = prep_spectrum(ref.peak_mz[st_p:en_p], ref.peak_intensity[st_p:en_p], precursor_mz=pmz)
        ref_spec_cache[sidx] = (mz_p, w_p, pmz)
        return mz_p, w_p, pmz

    n_nonzero = 0
    n_total = 0
    for mid, novs in novels_by_mid.items():
        n = len(novs)
        if n == 0:
            continue
        n_total += n
        q_list = query_spectra_by_mid.get(mid, ())
        m_idx = int(hide_mol_pos.get(mid, -1)) if hide_mol_pos is not None else -1
        sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
        top_set = set(np.argsort(-sp_arr, kind="mergesort")[: int(top_k_sim)].tolist())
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
            pk_s = str(pk)
            p_ref_idx = pkey_idx_map.get(pk_s, -1)
            if p_ref_idx < 0:
                continue
            ck_s = str(g["key"])
            csmi = str(g.get("smiles", "") or "")
            psmi = parent_smiles.get(pk_s, "")
            m_c = mass_map.get(csmi)
            m_p = mass_map.get(psmi)
            dm_rxn = (m_c - m_p) if (m_c is not None and m_p is not None) else 0.0

            vals = []
            for qi, qs in enumerate(q_list):
                pol = str(qs["polarity"])
                sim_c = sims.get((ck_s, pol))
                sim_p = sims.get((pk_s, pol))
                if sim_c is None or sim_p is None or len(sim_c[0]) == 0 or len(sim_p[0]) == 0:
                    continue
                cache_k = (pk_s, qi)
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
                            if _is_hidden_code(hide_codes, m_idx, sidx, ref.n):
                                continue
                            rmz, rw, rpmz = _get_ref_spec(sidx)
                            if len(rmz) == 0:
                                continue
                            mc = modcos(qs["mz"], qs["w"], float(qs["precursor_mz"]), rmz, rw, rpmz)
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
                n_nonzero += 1
                arr_v = np.mean(vals, axis=0)
                c_cos_arr[idx] = float(arr_v[0])
                g_ov_arr[idx] = float(arr_v[1])
                l_ov_arr[idx] = float(arr_v[2])
                rxn_arr[idx] = float(arr_v[3])
                sim_arr[idx] = float(arr_v[4])

        comp = 0.25 * (np.maximum(0.0, c_cos_arr) + g_ov_arr + rxn_arr + sim_arr)
        comp_vs_max = comp - float(comp.max()) if n > 0 else np.zeros(0)
        comp_vs_sec = LIR._vs_second(comp)
        for idx, g in enumerate(novs):
            g["dd_conserved_cos"] = float(c_cos_arr[idx])
            g["dd_gain_overlap"] = float(g_ov_arr[idx])
            g["dd_loss_overlap"] = float(l_ov_arr[idx])
            g["dd_rxn_shift_cos"] = float(rxn_arr[idx])
            g["dd_simile_shift_cos"] = float(sim_arr[idx])
            g["dd_composite"] = float(comp[idx])
            g["dd_composite_vs_pool_max"] = float(comp_vs_max[idx])
            g["dd_composite_vs_pool_second"] = float(comp_vs_sec[idx])

    return {"n_total": n_total, "n_nonzero": n_nonzero, "n_needed_sims": len(needed)}
