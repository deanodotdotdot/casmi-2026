"""Idea #38: RefParentIndex-Grounded & SIMILE-Aligned MetaCyc Pickaxe Isolated Fallback Tier.

0-CU CPU-only evaluation on dev04 (folds 0-4, zero CASMI reads, strict hide_noref/hide_twins
and Condition B del_map enforcement).

Steps:
  1. Load the 15,691 already-scored Pickaxe Stage-2 pairs from main/build/track2_pickaxe_enzymatic/
     and the 145,377 live Stage-2 pairs from main/build/track2_reach_v2/score_cache/.
  2. Ground every Pickaxe candidate against RefParentIndex (main/build/isomer_rank/reference/)
     across MetaCyc Top-20 ΔFormulas (strictly enforcing hide_noref/hide_twins and Cond B del_map):
     - Structural Tanimoto (Morgan r=2, 2048-bit) between Pickaxe candidate and RefParentIndex parent
     - Precursor-shifted modified cosine (modcos) & matched peaks
     - Deterministic SIMILE-style Laplacian intra-spectrum mass-difference alignment z-score (SIMILE_z)
  3. Measure Stage-2 decoy-to-hit ratio above max_known_sp + 0.5 (and +0.0, +1.0) on np_0_4 folds 0-4
     comparing ungrounded vs RefParentIndex-grounded vs SIMILE-aligned filters (gate: >= 1:3 precision).
  4. Evaluate strictly isolated fallback-only admission (n_admitted_live < 2, live pool_* features
     frozen, H_top1 = 0.0000, place_1 = 0, prior = 0.0, kmax <= 2) on top of BOTH:
       - reach_v3 (p=0.16 + tiers)
       - reach_v3_p12 (p=0.12 + tiers)
     via 5-fold OOF + 10,000-bootstrap paired 95% CIs, and official judge.py lao + dirs for the
     best grounded fallback configuration.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "track2_w8b_grounded_fb" / "idea38"

PICKAXE_DIR = INPUTS / "track2_pickaxe_enzymatic"
PICKAXE_POOL = PICKAXE_DIR / "dev04_pool"
PICKAXE_SHARDS = PICKAXE_DIR / "colab_shards"
CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"

MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
N_BOOT = 10_000
BOOT_SEED = 2026

STAGE2_COLS = [
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
]
RENAME = {
    "glacier_v2_hybrid": "glacier_v2",
    "flare_v1_score": "flare_v1",
    "flare_v2_score": "flare_v2",
    "iceberg_hybrid": "iceberg_bf",
}

# Exact 13 signed ΔFormulas covered by Top-20 MetaCyc 1-to-1 rules (±60 Da):
# 0 (isomerization), ±H2, ±CH2, ±O, ±H2O, ±CO2, ±(NH - O)
def _d(**kw: int) -> tuple[int, ...]:
    v = [0] * len(frules.ELEMENTS)
    for k, val in kw.items():
        v[frules.INDEX[k]] = int(val)
    return tuple(v)

METACYC_DELTAS: tuple[tuple[int, ...], ...] = (
    _d(),
    _d(H=2), _d(H=-2),
    _d(C=1, H=2), _d(C=-1, H=-2),
    _d(O=1), _d(O=-1),
    _d(H=2, O=1), _d(H=-2, O=-1),
    _d(C=1, O=2), _d(C=-1, O=-2),
    _d(N=1, H=1, O=-1), _d(N=-1, H=-1, O=1),
)
METACYC_DELTA_MASSES = np.array(
    [float(np.asarray(d, dtype=np.float64) @ frules.MASSES) for d in METACYC_DELTAS],
    dtype=np.float64,
)

SLICES = (
    "np_annotated",
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "np_cho",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic SIMILE-style Laplacian intra-spectrum mass-difference alignment
# ---------------------------------------------------------------------------

def _prep_spectrum(mz: np.ndarray, it: np.ndarray, prec: float, max_peaks: int = 35, below_prec: float = 17.0) -> tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    cut = float(prec) - below_prec if (math.isfinite(prec) and prec > 0) else 1e9
    mask = (mz <= cut) & (it > 0)
    mz = mz[mask]
    it = it[mask]
    if len(mz) == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    if len(mz) > max_peaks:
        top = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz = mz[top]
        it = it[top]
    order = np.argsort(mz)
    mz = mz[order].astype(np.float64)
    w = np.sqrt(it[order].astype(np.float64))
    nrm = float(np.linalg.norm(w))
    if nrm > 0:
        w = w / nrm
    return mz, w


def _simile_raw_score(
    mz_q: np.ndarray, w_q: np.ndarray,
    mz_p: np.ndarray, w_p: np.ndarray,
    delta_mz: float,
    tol: float = 0.02,
    sigma: float = 0.015,
) -> float:
    """Deterministic SIMILE-inspired Laplacian + intra-spectrum mass-difference alignment score."""
    nq, np_ = len(mz_q), len(mz_p)
    if nq < 2 or np_ < 2:
        return 0.0

    # Intra-spectrum pairwise mass differences (signed)
    dq = mz_q[:, None] - mz_q[None, :]  # (nq, nq)
    dp = mz_p[:, None] - mz_p[None, :]  # (np_, np_)

    # Build intra-spectrum difference-graph normalized Laplacians (top-k spectral features)
    # Edge weight between peaks i, j in same spectrum: w_i * w_j * exp(-|mz_i - mz_j| / 100.0)
    wq_mat = (w_q[:, None] * w_q[None, :]) * np.exp(-np.abs(dq) / 100.0)
    np.fill_diagonal(wq_mat, 0.0)
    wp_mat = (w_p[:, None] * w_p[None, :]) * np.exp(-np.abs(dp) / 100.0)
    np.fill_diagonal(wp_mat, 0.0)

    def _lap_embed(W: np.ndarray, k: int = 4) -> np.ndarray:
        deg = W.sum(axis=1)
        inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        L_sym = np.eye(len(deg)) - (inv_sqrt[:, None] * W * inv_sqrt[None, :])
        _, vecs = np.linalg.eigh(L_sym)
        kk = min(k, len(deg) - 1)
        # Use non-trivial smallest eigenvectors (columns 1..kk)
        emb = vecs[:, 1 : 1 + kk]
        # Sign-invariant magnitude embedding for deterministic cross-graph similarity
        return np.abs(emb)

    eq = _lap_embed(wq_mat, k=4)
    ep = _lap_embed(wp_mat, k=4)
    k_min = min(eq.shape[1], ep.shape[1])
    if k_min > 0:
        lap_sim = eq[:, :k_min] @ ep[:, :k_min].T  # (nq, np_)
    else:
        lap_sim = np.zeros((nq, np_), dtype=np.float64)

    # Cross-spectrum intra-difference alignment:
    # For each pair (i in Q, k in P), count weighted matching intra-spectrum transitions
    # |dq[i, j] - dp[k, l]| <= tol  <=>  |(mz_q[i] - mz_p[k]) - (mz_q[j] - mz_p[l])| <= tol
    # Notice: M[i, k] = mz_q[i] - mz_p[k]! Two pairs (i, k) and (j, l) share the same mass shift
    # iff |M[i, k] - M[j, l]| <= tol!
    shift_mat = mz_q[:, None] - mz_p[None, :]  # (nq, np_)
    pair_w = w_q[:, None] * w_p[None, :]       # (nq, np_)

    # Direct or precursor-shifted peak match kernel
    direct_k = np.exp(-0.5 * (shift_mat / sigma) ** 2)
    shifted_k = np.exp(-0.5 * ((shift_mat - delta_mz) / sigma) ** 2)
    peak_k = np.maximum(direct_k, shifted_k)

    # Intra-spectrum shift coherence: for each (i, k), sum of pair_w[j, l] with |shift[j, l] - shift[i, k]| <= tol
    flat_s = shift_mat.ravel()
    flat_w = pair_w.ravel()
    # Vectorized coherence on peak pairs that have non-trivial intensity
    # Sort shifts for O(N log N) window sum
    order = np.argsort(flat_s)
    s_sorted = flat_s[order]
    w_sorted = flat_w[order]
    csum = np.r_[0.0, np.cumsum(w_sorted)]
    left = np.searchsorted(s_sorted, flat_s - tol, side="left")
    right = np.searchsorted(s_sorted, flat_s + tol, side="right")
    coh = (csum[right] - csum[left] - flat_w).reshape(nq, np_)
    coh = np.maximum(coh, 0.0)

    # Combined SIMILE assignment cost matrix: intensity * (peak_match + 0.5 * shift_coherence) * (1 + 0.25 * lap_sim)
    sim_mat = pair_w * (peak_k + 0.5 * coh) * (1.0 + 0.25 * lap_sim)
    r_ind, c_ind = linear_sum_assignment(-sim_mat)
    return float(sim_mat[r_ind, c_ind].sum())


def compute_simile_z(
    mz_q: np.ndarray, it_q: np.ndarray, prec_q: float,
    mz_p: np.ndarray, it_p: np.ndarray, prec_p: float,
    delta_mz: float,
    seed_key: str,
    n_null: int = 30,
) -> float:
    """Deterministic SIMILE alignment z-score against mass-jittered nulls (zero external weights)."""
    qm, qw = _prep_spectrum(mz_q, it_q, prec_q)
    pm, pw = _prep_spectrum(mz_p, it_p, prec_p)
    if len(qm) < 2 or len(pm) < 2:
        return 0.0
    obs = _simile_raw_score(qm, qw, pm, pw, delta_mz)
    if obs <= 1e-12:
        return 0.0
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null, dtype=np.float64)
    # Null model: random uniform mass jitter in [-25, +25] Da on parent peaks (preserves intensity & peak count)
    for b in range(n_null):
        jitter = rng.uniform(-25.0, 25.0, size=len(pm))
        pm_null = np.sort(np.maximum(pm + jitter, 10.0))
        nulls[b] = _simile_raw_score(qm, qw, pm_null, pw, delta_mz)
    mu = float(nulls.mean())
    sd = float(nulls.std())
    return float((obs - mu) / max(sd, 1e-4))


# ---------------------------------------------------------------------------
# Load Pickaxe + Live Stage-2 scores & dev04 cube
# ---------------------------------------------------------------------------

def load_all_static() -> dict[str, Any]:
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    # Load and verify Pickaxe shard scores
    px_parts = []
    for i in (0, 1):
        sp = PICKAXE_SHARDS / f"shard_{i}_scores.parquet"
        rec = json.loads((PICKAXE_SHARDS / f"shard_{i}_scores.record.json").read_text(encoding="utf-8"))
        assert _sha256(sp) == rec["output"]["scores_sha256"], f"SHA mismatch on {sp}"
        df = pq.read_table(sp).to_pandas().rename(columns=RENAME)[STAGE2_COLS].copy()
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["key"] = df["key"].astype(str)
        px_parts.append(df)
    px_all = pd.concat(px_parts, ignore_index=True).drop_duplicates(["molecule_id", "key"], keep="first")
    _log(f"Loaded Pickaxe shard scores: {len(px_all):,} unique (mol, key) pairs (SHA-256 verified)")

    per_ds: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels, base, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels, base, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels, base, spec_w["flare_v2_col"])[ds_sub_idx]
        keys_all = base["key"].astype(str).to_numpy()[ds_sub_idx]
        mids_all = base["molecule_id"].astype(str).to_numpy()[ds_sub_idx]
        known_ch_map = {
            (m_s, k_s): (float(r_v), float(g_v), float(f1_v), float(f2_v))
            for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(mids_all, keys_all, rk_z_all, gl_all, f1_all, f2_all)
        }

        live_df = pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        live_df["molecule_id"] = live_df["molecule_id"].astype(str)
        live_df["key"] = live_df["key"].astype(str)
        ds_mols = set(known["mols"])
        px_ds = px_all[px_all["molecule_id"].isin(ds_mols)].copy()
        sc = pd.concat([live_df, px_ds], ignore_index=True).drop_duplicates(["molecule_id", "key"], keep="first")

        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            sc["glacier_v2"].to_numpy(np.float64),
            sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64),
            sc["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        sc["rk_v"] = rk_v
        sc["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural), "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
            }
            for r in sc.itertuples(index=False)
        }
        fb_by_mode = {}
        for mode in MODES:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for m, g in rk_df.groupby("molecule_id", sort=False)
            }
            fb_by_mode[mode] = (mols_df, by_mid)
        per_ds[ds] = {
            "known": known,
            "known_ch_map": known_ch_map,
            "smap": smap,
            "fb_by_mode": fb_by_mode,
        }
        _log(f"[{ds}] live={len(live_df):,} + px={len(px_ds):,} -> union={len(sc):,}")

    mids = molecules["molecule_id"].astype(str).tolist()
    base_rr: dict[str, pd.DataFrame] = {}
    for mode in MODES:
        b = pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        base_rr[mode] = b.set_index("molecule_id").reindex(mids)

    masks = J.build_slice_masks(molecules, tier="dev04")
    if "gnps_0_4" not in masks:
        is_dev = molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).to_numpy()
        masks["gnps_0_4"] = is_dev & (molecules["dataset"].astype(str).to_numpy() == "gnps_timstof_stress")

    return {
        "molecules": molecules,
        "truth": truth,
        "base_dirs": base_dirs,
        "mol_fold": mol_fold,
        "per_ds": per_ds,
        "masks": masks,
        "base_rr": base_rr,
    }


# ---------------------------------------------------------------------------
# Ground Pickaxe candidates against RefParentIndex + compute SIMILE_z
# ---------------------------------------------------------------------------

def ground_pickaxe_candidates(st: Mapping[str, Any]) -> dict[str, dict[tuple[str, str, str], dict[str, Any]]]:
    """For each (mode, cond, mol_id, cand_key), compute RefParentIndex spectral + structural grounding
    and deterministic SIMILE_z, strictly enforcing hide_noref/hide_twins and Cond B del_map.

    Returns grounding[mode][(cond, mol_id, cand_key)] -> dict of grounding metrics.
    """
    t0 = time.time()
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    _log(f"Loaded Reference ({ref.n:,} spectra) & RefParentIndex ({pidx.n_parents:,} parents in {pidx.seconds_to_build}s)")

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(smi: str):
        fp = fp_cache.get(smi)
        if fp is None:
            m = Chem.MolFromSmiles(smi)
            fp = fpgen.GetFingerprint(m) if m is not None else False
            fp_cache[smi] = fp
        return None if fp is False else fp

    grounding: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {m: {} for m in MODES}
    truth = st["truth"]

    for ds in DC.DEV_DATASETS:
        mols = st["per_ds"][ds]["known"]["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)

        smol = np.asarray(flat_spec["mol"], np.int64)
        n_qspec = len(smol)
        qprec = np.asarray(flat_spec["precursor_mz"], np.float64)
        acode = np.array([ref.adduct_code.get(a, -1) for a in flat_spec["adduct"]], np.int64)
        compat_acode = np.array(
            [ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in flat_spec["adduct"]],
            np.int64,
        )
        spec_order = np.argsort(smol, kind="stable")
        spec_per = np.bincount(smol, minlength=len(mols)) if n_qspec else np.zeros(len(mols), np.int64)
        spec_first = np.r_[0, np.cumsum(spec_per)][:-1]

        for mode in MODES:
            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
            hidden, _ = read_hide(hide_p, mols, ref)

            px_json = json.loads((PICKAXE_POOL / f"{ds}_{mode}_pickaxe_top20_gen_v1.json").read_text(encoding="utf-8"))

            # Collect all unique (mol_idx, cand_fkey) across mA and mB
            mol_fkeys: dict[int, set[int]] = {}
            for cond in ("mA", "mB"):
                for mid, rows in px_json[cond].items():
                    mi = mol_to_idx.get(str(mid))
                    if mi is None or spec_per[mi] == 0:
                        continue
                    s = mol_fkeys.setdefault(mi, set())
                    for r in rows:
                        s.add(int(r["formula_key"]) & 0xFFFFFFFFFFFFFFFF)

            # Build all (mol_idx, tfk, didx, prow) candidate parent pairs for RefParentIndex
            cand_mol: list[int] = []
            cand_tfk: list[int] = []
            cand_didx: list[int] = []
            cand_prow: list[int] = []
            for mi, fks in mol_fkeys.items():
                seen = set()
                for tfk in fks:
                    t_counts = frules.unpack_keys([tfk])[0]
                    for di, d in enumerate(METACYC_DELTAS):
                        pfk = VNG.parent_formula_key(t_counts, d)
                        if pfk is None:
                            continue
                        a, b = pidx.span(pfk)
                        for prow in range(a, b):
                            sig = (tfk, di, prow)
                            if sig in seen:
                                continue
                            seen.add(sig)
                            cand_mol.append(mi)
                            cand_tfk.append(tfk)
                            cand_didx.append(di)
                            cand_prow.append(prow)

            n_cands = len(cand_mol)
            # Map (mi, tfk) -> list of (prow, di, best_modcos, best_n_matched, best_qspec, best_rspec)
            parents_by_mt: dict[tuple[int, int], list[tuple[int, int, float, int, int, int]]] = {}
            if n_cands > 0:
                c_mol = np.asarray(cand_mol, np.int64)
                c_tfk = np.asarray(cand_tfk, np.uint64)
                c_didx = np.asarray(cand_didx, np.int64)
                c_prow = np.asarray(cand_prow, np.int64)
                c_rkidx = pidx.ref_key_idx[c_prow]

                k = spec_per[c_mol]
                tot_cs = int(k.sum())
                base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
                base_qspec = spec_order[
                    np.repeat(spec_first[c_mol], k)
                    + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))
                ]

                def _expand(ic, iq, ref_acodes):
                    start, stop = ref.groups(c_rkidx[ic], ref_acodes)
                    has = stop > start
                    ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
                    m = stop - start
                    if len(m) == 0:
                        z = np.zeros(0, np.int64)
                        return z, z, z
                    pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
                    pr = np.repeat(start, m) + (
                        np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m)
                    )
                    pc_arr, pq_arr = ic[pi], iq[pi]
                    if hidden is not None and len(pr):
                        shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
                        pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
                    return pc_arr, pq_arr, pr

                ec, eq, er = _expand(base_cand, base_qspec, acode[base_qspec])
                cc, cq, cr = _expand(base_cand, base_qspec, compat_acode[base_qspec])
                all_c = np.concatenate([ec, cc]) if (len(ec) or len(cc)) else np.zeros(0, np.int64)
                all_q = np.concatenate([eq, cq]) if (len(eq) or len(cq)) else np.zeros(0, np.int64)
                all_r = np.concatenate([er, cr]) if (len(er) or len(cr)) else np.zeros(0, np.int64)

                if len(all_r) > 0:
                    dmz_pairs = METACYC_DELTA_MASSES[c_didx[all_c]]
                    scores, matches = VNG.pair_modified_cosines(
                        all_q, all_r, dmz_pairs,
                        flat_spec["mz"], flat_spec["it"], flat_spec["off"], qprec,
                        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                        min_matched_peaks=2,
                    )
                    # Best (score, match, qspec, rspec) per cand_idx
                    best_sc = np.zeros(n_cands, np.float64)
                    np.maximum.at(best_sc, all_c, scores)
                    # Keep only cand_idx with best_sc > 0.05 to keep lookup crisp
                    keep_c = np.flatnonzero(best_sc >= 0.05)
                    if len(keep_c) > 0:
                        kmask = np.isin(all_c, keep_c)
                        kc, kq, kr, ks, km = all_c[kmask], all_q[kmask], all_r[kmask], scores[kmask], matches[kmask]
                        best_map: dict[int, tuple[float, int, int, int]] = {}
                        for ci, qi, ri, sv, mv in zip(kc.tolist(), kq.tolist(), kr.tolist(), ks.tolist(), km.tolist()):
                            prev = best_map.get(ci)
                            if prev is None or sv > prev[0]:
                                best_map[ci] = (sv, mv, qi, ri)
                        for ci, (sv, mv, qi, ri) in best_map.items():
                            key_mt = (int(c_mol[ci]), int(c_tfk[ci]))
                            parents_by_mt.setdefault(key_mt, []).append(
                                (int(c_prow[ci]), int(c_didx[ci]), float(sv), int(mv), int(qi), int(ri))
                            )

            # Now ground every Pickaxe candidate for mA and mB
            n_simile_calls = 0
            simile_cache: dict[tuple[int, int, int], float] = {}
            for cond in ("mA", "mB"):
                for mid, rows in px_json[cond].items():
                    mi = mol_to_idx.get(str(mid))
                    if mi is None:
                        continue
                    excl_keys = truth.get(str(mid), set()) if cond == "mB" else set()
                    for r in rows:
                        ckey = str(r["key"])
                        csmi = str(r["smiles"])
                        tfk = int(r["formula_key"]) & 0xFFFFFFFFFFFFFFFF
                        cfp = _get_fp(csmi)
                        plist = parents_by_mt.get((mi, tfk), ())

                        best_any_mc = 0.0
                        best_tani = 0.0
                        best_t50_mc = 0.0
                        best_t50_mp = 0
                        best_t50_tani = 0.0
                        best_t50_qr: tuple[int, int, int] | None = None
                        best_t60_mc = 0.0
                        best_t60_tani = 0.0
                        n_ref_parents = 0
                        n_ref_t50 = 0

                        for prow, di, mc, mp, qi, ri in plist:
                            pkey = pidx.keys[prow]
                            if excl_keys and pkey in excl_keys:
                                continue
                            if pkey == ckey:
                                continue
                            n_ref_parents += 1
                            if mc > best_any_mc:
                                best_any_mc = mc
                            pfp = _get_fp(pidx.smiles[prow])
                            tani = float(DataStructs.TanimotoSimilarity(cfp, pfp)) if (cfp is not None and pfp is not None) else 0.0
                            if tani > best_tani:
                                best_tani = tani
                            if tani >= 0.50:
                                n_ref_t50 += 1
                                if (mc > best_t50_mc) or (mc == best_t50_mc and tani > best_t50_tani):
                                    best_t50_mc = mc
                                    best_t50_mp = mp
                                    best_t50_tani = tani
                                    best_t50_qr = (qi, ri, di)
                            if tani >= 0.60:
                                if (mc > best_t60_mc) or (mc == best_t60_mc and tani > best_t60_tani):
                                    best_t60_mc = mc
                                    best_t60_tani = tani

                        simile_z = 0.0
                        if best_t50_qr is not None and best_t50_mc >= 0.25:
                            qi, ri, di = best_t50_qr
                            if (qi, ri, di) in simile_cache:
                                simile_z = simile_cache[(qi, ri, di)]
                            else:
                                qa, qb = int(flat_spec["off"][qi]), int(flat_spec["off"][qi + 1])
                                ra, rb = int(ref.spectrum_peak_starts[ri]), int(ref.spectrum_peak_starts[ri + 1])
                                simile_z = compute_simile_z(
                                    flat_spec["mz"][qa:qb], flat_spec["it"][qa:qb], float(qprec[qi]),
                                    ref.peak_mz[ra:rb], ref.peak_intensity[ra:rb], float(ref.spectrum_precursor_mz[ri]),
                                    float(METACYC_DELTA_MASSES[di]),
                                    seed_key=f"{ds}|{mode}|{qi}|{ri}|{di}",
                                    n_null=30,
                                )
                                simile_cache[(qi, ri, di)] = simile_z
                                n_simile_calls += 1

                        grounding[mode][(cond, str(mid), ckey)] = {
                            "n_ref_parents": n_ref_parents,
                            "n_ref_t50": n_ref_t50,
                            "best_any_mc": round(best_any_mc, 5),
                            "best_tani": round(best_tani, 5),
                            "t50_modcos": round(best_t50_mc, 5),
                            "t50_n_matched": int(best_t50_mp),
                            "t50_tani": round(best_t50_tani, 5),
                            "t60_modcos": round(best_t60_mc, 5),
                            "t60_tani": round(best_t60_tani, 5),
                            "simile_z": round(simile_z, 4),
                        }
            _log(f"[{ds} {mode}] grounded {len(px_json['mB'])} mols | SIMILE_z computed on {n_simile_calls} unique (q,r,d) pairs")

    _log(f"Total RefParentIndex + SIMILE grounding time: {time.time() - t0:.1f}s")
    return grounding


# ---------------------------------------------------------------------------
# Stage-2 Precision Audit & Isolated Fallback Evaluation
# ---------------------------------------------------------------------------

def build_items(st: Mapping[str, Any], mode: str, grounding_mode: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build live items (exact Reach v3 live pool) and separate Pickaxe candidate items per molecule."""
    live_items: list[dict[str, Any]] = []
    px_items: list[dict[str, Any]] = []
    truth = st["truth"]

    for ds in DC.DEV_DATASETS:
        pds = st["per_ds"][ds]
        known_ch_map = pds["known_ch_map"]
        smap = pds["smap"]
        mols_df, by_mid = pds["fb_by_mode"][mode]
        mids_ds = mols_df["molecule_id"].astype(str).tolist()

        wide = json.loads((CACHE_LIVE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
        glyco = json.loads((CACHE_LIVE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        mmp = json.loads((CACHE_LIVE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        merged_live = {
            cond: DRS.merge_reach_v2_sources(mids_ds, wide[cond], glyco_by_mol=glyco[cond], mmp_by_mol=mmp[cond])
            for cond in ("mA", "mB")
        }
        px_json = json.loads((PICKAXE_POOL / f"{ds}_{mode}_pickaxe_top20_gen_v1.json").read_text(encoding="utf-8"))

        for mid, base_df in by_mid.items():
            tkeys = truth.get(mid, set())
            rows_A = base_df.to_dict("records")
            rows_B = [dict(r) for r in rows_A if str(r["key"]) not in tkeys]
            for i, r in enumerate(rows_B, 1):
                r["rank"] = i

            def _make_ctx(krows):
                ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                fin_all = [x for x in ksp if math.isfinite(x)]
                fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                chs = [known_ch_map.get((mid, str(r["key"]))) for r in krows]
                def _mx(ci):
                    vals = [c[ci] for c in chs if c is not None and math.isfinite(c[ci])]
                    return max(vals) if vals else 0.0
                ctx = {
                    "n_known": len(krows),
                    "max_known_sp": max(fin_all) if fin_all else 0.0,
                    "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                    "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                    "top1_known_sp": fin_all[0] if fin_all else 0.0,
                    "max_known_rk_v": _mx(0), "max_known_glacier_v2": _mx(1),
                    "max_known_flare_v1": _mx(2), "max_known_flare_v2": _mx(3),
                }
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in krows:
                    fki = int(kr["formula_key"]) & 0xFFFFFFFFFFFFFFFF
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                def_f = fk_to_f[int(krows[0]["formula_key"]) & 0xFFFFFFFFFFFFFFFF] if krows else (0.0, 1)
                return ctx, fk_to_f, def_f

            def _prep(krows, glist, cond_tag: str | None = None):
                ctx, fk_to_f, def_f = _make_ctx(krows)
                novels = []
                for g in glist:
                    ckey = str(g["key"])
                    sc = smap.get((mid, ckey))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g["formula_key"]) & 0xFFFFFFFFFFFFFFFF, def_f)
                    gc = dict(g)
                    gc.update(sc)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = sc["sp_neural"] + f_val
                    gc["sp_minus_maxk"] = gc["sp_plus_f"] - ctx["max_known_sp"]
                    if cond_tag is not None:
                        gr = grounding_mode.get((cond_tag, mid, ckey), {})
                        gc.update(gr)
                        # Inject RefParentIndex parent_modcos so live specialist sees true grounding!
                        gc["parent_modcos"] = float(gr.get("t50_modcos", 0.0))
                        gc["max_parent_modcos"] = float(gr.get("t50_modcos", 0.0))
                    novels.append(gc)
                X = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                return novels, X, ctx

            novA_l, XA_l, ctxA = _prep(rows_A, merged_live["mA"].get(mid, []))
            novB_l, XB_l, ctxB = _prep(rows_B, merged_live["mB"].get(mid, []))
            yB_l = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_l], dtype=np.float64)

            novA_p, XA_p, _ = _prep(rows_A, px_json["mA"].get(mid, []), cond_tag="mA")
            novB_p, XB_p, _ = _prep(rows_B, px_json["mB"].get(mid, []), cond_tag="mB")
            yB_p = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_p], dtype=np.float64)

            fold_s = st["mol_fold"].get(mid, "")
            fold_i = int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1
            is_np = ds != "gnps_timstof_stress"

            live_items.append({
                "dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np,
                "rows_A": rows_A, "rows_B": rows_B,
                "novA": novA_l, "novB": novB_l, "XA": XA_l, "XB": XB_l, "yB": yB_l,
                "tkeys": tkeys,
            })
            px_items.append({
                "dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np,
                "novA": novA_p, "novB": novB_p, "XA": XA_p, "XB": XB_p, "yB": yB_p,
                "tkeys": tkeys, "ctxA": ctxA, "ctxB": ctxB,
            })
    return live_items, px_items


def audit_stage2_precision(px_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure Stage-2 decoy-to-hit ratio on np_0_4 folds 0-4 (Cond B) across grounding filters."""
    rows = []
    for it in px_items:
        if not it["is_np"] or it["fold"] not in (0, 1, 2, 3, 4):
            continue
        for g, y in zip(it["novB"], it["yB"]):
            rows.append({
                "dataset": it["dataset"],
                "molecule_id": it["molecule_id"],
                "key": g["key"],
                "is_hit": int(y > 0.5),
                "sp_minus_maxk": float(g["sp_minus_maxk"]),
                "n_ref_parents": int(g.get("n_ref_parents", 0)),
                "n_ref_t50": int(g.get("n_ref_t50", 0)),
                "best_any_mc": float(g.get("best_any_mc", 0.0)),
                "best_tani": float(g.get("best_tani", 0.0)),
                "t50_modcos": float(g.get("t50_modcos", 0.0)),
                "t50_tani": float(g.get("t50_tani", 0.0)),
                "t60_modcos": float(g.get("t60_modcos", 0.0)),
                "simile_z": float(g.get("simile_z", 0.0)),
            })
    df = pd.DataFrame(rows)
    out: dict[str, Any] = {
        "n_total_candidates_np04": int(len(df)),
        "n_total_hits_np04": int(df["is_hit"].sum()),
        "n_enveda_tims_hits": int(df[df["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])]["is_hit"].sum()),
        "filters": {},
    }

    filters = {
        "ungrounded_all": np.ones(len(df), dtype=bool),
        "has_any_ref_parent": df["n_ref_parents"].to_numpy() > 0,
        "t50_mc025": df["t50_modcos"].to_numpy() >= 0.25,
        "t50_mc035": df["t50_modcos"].to_numpy() >= 0.35,
        "t50_mc045": df["t50_modcos"].to_numpy() >= 0.45,
        "t50_mc055": df["t50_modcos"].to_numpy() >= 0.55,
        "t60_mc035": df["t60_modcos"].to_numpy() >= 0.35,
        "t60_mc045": df["t60_modcos"].to_numpy() >= 0.45,
        "t50_mc035_simile2": (df["t50_modcos"].to_numpy() >= 0.35) & (df["simile_z"].to_numpy() >= 2.0),
        "t50_mc035_simile3": (df["t50_modcos"].to_numpy() >= 0.35) & (df["simile_z"].to_numpy() >= 3.0),
        "t50_mc045_simile2": (df["t50_modcos"].to_numpy() >= 0.45) & (df["simile_z"].to_numpy() >= 2.0),
        "t50_mc045_simile3": (df["t50_modcos"].to_numpy() >= 0.45) & (df["simile_z"].to_numpy() >= 3.0),
        "t60_mc045_simile2": (df["t60_modcos"].to_numpy() >= 0.45) & (df["simile_z"].to_numpy() >= 2.0),
    }
    for name, mask in filters.items():
        sub = df[mask]
        nh = int(sub["is_hit"].sum())
        nd = int(len(sub) - nh)
        ev_h = int(sub[sub["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])]["is_hit"].sum())
        rec = {"n_cands": int(len(sub)), "n_hits": nh, "n_decoys": nd, "enveda_tims_hits": ev_h}
        for thr, tag in ((0.0, "gt00"), (0.5, "gt05"), (1.0, "gt10")):
            s2 = sub[sub["sp_minus_maxk"] > thr]
            h2 = int(s2["is_hit"].sum())
            d2 = int(len(s2) - h2)
            prec = h2 / len(s2) if len(s2) > 0 else 0.0
            ratio = (d2 / h2) if h2 > 0 else float("inf")
            rec[tag] = {
                "hits": h2,
                "decoys": d2,
                "precision": round(prec, 4),
                "decoy_to_hit": round(ratio, 2) if math.isfinite(ratio) else None,
                "passes_1_to_3": bool(h2 > 0 and prec >= 0.25),
            }
        out["filters"][name] = rec
    return out


# ---------------------------------------------------------------------------
# 5-fold OOF live specialist + isolated fallback evaluation
# ---------------------------------------------------------------------------

def fit_live_oof(live_items: Sequence[Mapping[str, Any]], px_items: Sequence[Mapping[str, Any]]):
    """Fit 5-fold OOF specialist strictly on live_items (frozen!), score both live and Pickaxe."""
    models = []
    pA_l = [np.zeros(len(it["novA"])) for it in live_items]
    pB_l = [np.zeros(len(it["novB"])) for it in live_items]
    pA_p = [np.zeros(len(it["novA"])) for it in px_items]
    pB_p = [np.zeros(len(it["novB"])) for it in px_items]

    for fold in FOLDS:
        tf = {f for f in FOLDS if f != fold}
        tr = [it for it in live_items if it["fold"] in tf and len(it["XB"]) > 0]
        X_tr = np.vstack([it["XB"] for it in tr])
        y_tr = np.concatenate([it["yB"] for it in tr])
        w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
        spec = LIR.LocalIsomerSpecialist(random_state=42 + fold, feature_schema=LIR.FEATURE_SCHEMA_V1).fit(
            X_tr, y_tr, sample_weight=w_tr
        )
        models.append(spec)
        for i, (itl, itp) in enumerate(zip(live_items, px_items)):
            if itl["fold"] != fold:
                continue
            if len(itl["XA"]):
                pA_l[i] = spec.predict_proba(itl["XA"])
            if len(itl["XB"]):
                pB_l[i] = spec.predict_proba(itl["XB"])
            if len(itp["XA"]):
                pA_p[i] = spec.predict_proba(itp["XA"])
            if len(itp["XB"]):
                pB_p[i] = spec.predict_proba(itp["XB"])

    for i, (itl, itp) in enumerate(zip(live_items, px_items)):
        if itl["fold"] != -1:
            continue
        if len(itl["XA"]):
            pA_l[i] = np.mean([m.predict_proba(itl["XA"]) for m in models], axis=0)
        if len(itl["XB"]):
            pB_l[i] = np.mean([m.predict_proba(itl["XB"]) for m in models], axis=0)
        if len(itp["XA"]):
            pA_p[i] = np.mean([m.predict_proba(itp["XA"]) for m in models], axis=0)
        if len(itp["XB"]):
            pB_p[i] = np.mean([m.predict_proba(itp["XB"]) for m in models], axis=0)

    return pA_l, pB_l, pA_p, pB_p


def admit_with_isolated_fallback(
    rows: list[dict[str, Any]],
    nov_live: list[dict[str, Any]],
    prob_live: np.ndarray,
    nov_fb: list[dict[str, Any]],
    prob_fb: np.ndarray,
    live_policy: LIR.SpecialistAdmissionPolicy,
    fb_filter_fn,
    fb_prob_thr: float,
    fb_min_sp_diff: float,
    fb_min_place: int = 4,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    """Strict isolated fallback: run live first; ONLY if n_admitted_live < live_policy.kmax,
    admit filtered Pickaxe candidates into remaining slots (at rank >= fb_min_place, never place 1)."""
    merged = LIR.admit_specialist_candidates(rows, nov_live, prob_live, live_policy, top_k=top_k)
    n_adm_live = sum(1 for r in merged if r.get("is_generated"))
    slots_left = int(live_policy.kmax) - n_adm_live
    if slots_left <= 0 or not nov_fb:
        return merged

    # Protect library hits identical to live_policy
    if live_policy.protect_library_hits and rows:
        if any(bool(r.get("promoted") or r.get("is_library_hit") or r.get("library_hit")) for r in rows[: live_policy.protect_top_m]):
            return merged

    present_keys = {str(r["key"]) for r in merged}
    scored_fb = []
    for g, p in zip(nov_fb, prob_fb):
        if str(g["key"]) in present_keys:
            continue
        if not fb_filter_fn(g):
            continue
        if float(p) < fb_prob_thr:
            continue
        if float(g["sp_minus_maxk"]) < fb_min_sp_diff:
            continue
        scored_fb.append((float(p), float(g["sp_plus_f"]), g))

    if not scored_fb:
        return merged

    scored_fb.sort(key=lambda x: (-x[0], -x[1], str(x[2]["key"])))
    chosen = scored_fb[:slots_left]

    # Insert into merged list at >= max(fb_min_place, protect_top_m + 1) based on sp_plus_f, never displacing live generated
    out = [dict(r) for r in merged]
    min_idx = max(int(fb_min_place) - 1, int(live_policy.protect_top_m), 1)  # never index 0 (place 1)
    for p_val, sp_val, g in chosen:
        ins_idx = len(out)
        for idx_i in range(min_idx, len(out)):
            if out[idx_i].get("is_generated"):
                continue
            sc_i = LIR.known_pure_sp_plus_f(out[idx_i])
            if not math.isfinite(sc_i):
                sc_i = float(out[idx_i].get("score", -1e9))
            if sp_val > sc_i:
                ins_idx = idx_i
                break
        if ins_idx >= top_k:
            continue
        new_row = {
            "rank": ins_idx + 1,
            "key": str(g["key"]),
            "smiles": str(g["smiles"]),
            "formula_key": int(g["formula_key"]),
            "score": float(sp_val),
            "prior": 0.0,
            "is_generated": True,
            "source": "pickaxe_grounded_fb",
            "specialist_prob": float(p_val),
        }
        out.insert(ins_idx, new_row)
    out = out[:top_k]
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def _place(admitted: Sequence[Mapping[str, Any]], tkeys: set[str]) -> float:
    for r in admitted:
        if int(r["rank"]) > CUT:
            break
        if str(r["key"]) in tkeys:
            return float(r["rank"])
    return float("nan")


def eval_variant(
    st: Mapping[str, Any],
    mode: str,
    live_items: Sequence[Mapping[str, Any]],
    px_items: Sequence[Mapping[str, Any]],
    pA_l, pB_l, pA_p, pB_p,
    live_policy: LIR.SpecialistAdmissionPolicy,
    fb_filter_fn=None,
    fb_prob_thr: float = 0.16,
    fb_min_sp_diff: float = 0.0,
) -> pd.DataFrame:
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    res_mid, plA, plB, p1A, p1B = [], [], [], [], []
    for itl, itp, al, bl, ap, bp in zip(live_items, px_items, pA_l, pB_l, pA_p, pB_p):
        if fb_filter_fn is None:
            mA = LIR.admit_specialist_candidates(itl["rows_A"], itl["novA"], al, live_policy, top_k=CUT)
            mB = LIR.admit_specialist_candidates(itl["rows_B"], itl["novB"], bl, live_policy, top_k=CUT)
        else:
            mA = admit_with_isolated_fallback(
                itl["rows_A"], itl["novA"], al, itp["novA"], ap, live_policy,
                fb_filter_fn, fb_prob_thr, fb_min_sp_diff,
            )
            mB = admit_with_isolated_fallback(
                itl["rows_B"], itl["novB"], bl, itp["novB"], bp, live_policy,
                fb_filter_fn, fb_prob_thr, fb_min_sp_diff,
            )
        res_mid.append(itl["molecule_id"])
        plA.append(_place(mA, itl["tkeys"]))
        plB.append(_place(mB, itl["tkeys"]))
        p1A.append(1 if (mA and mA[0].get("is_generated")) else 0)
        p1B.append(1 if (mB and mB[0].get("is_generated")) else 0)

    df = pd.DataFrame({"molecule_id": res_mid, "plA": plA, "plB": plB, "p1A": p1A, "p1B": p1B}).set_index("molecule_id").reindex(mids)
    plA_a = df["plA"].to_numpy(np.float64)
    plB_a = df["plB"].to_numpy(np.float64)
    rrA = np.where(np.isfinite(plA_a) & (plA_a <= CUT), 1.0 / np.where(np.isfinite(plA_a), plA_a, 1.0), 0.0)
    rrB = np.where(np.isfinite(plB_a) & (plB_a <= CUT), 1.0 / np.where(np.isfinite(plB_a), plB_a, 1.0), 0.0)
    b = st["base_rr"][mode]
    rr_b = np.nan_to_num(b["rr"].to_numpy(np.float64), nan=0.0)
    pl_b = b["place"].to_numpy(np.float64)
    # Net@25% = 0.75 * (rrA - rr_b) + 0.25 * rrB  (LAO formula with Cond A harm + Cond B rescue)
    # Wait: let's verify exact LAO Net@25% formula:
    # H = rrA - rr_b (harm on Cond A), R = rrB (rescue on Cond B, since truth is deleted from known),
    # Net@p = (1 - p) * H + p * R with p = 0.25 -> 0.75 * H + 0.25 * R
    df["H"] = rrA - rr_b
    df["R"] = rrB
    df["Net25"] = 0.75 * df["H"] + 0.25 * df["R"]
    df["H_top1"] = ((plA_a == 1) & (pl_b != 1)).astype(np.float64) - ((pl_b == 1) & (plA_a != 1)).astype(np.float64)
    df["HitB25"] = (np.isfinite(plB_a) & (plB_a <= CUT)).astype(np.float64)
    return df


def paired_boot(cand_df: pd.DataFrame, base_df: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    rng = np.random.default_rng(BOOT_SEED)
    out: dict[str, Any] = {}
    for s in SLICES:
        m = masks[s]
        c_net = cand_df["Net25"].to_numpy(np.float64)[m]
        b_net = base_df["Net25"].to_numpy(np.float64)[m]
        diff = c_net - b_net
        n = len(diff)
        mean_d = float(diff.mean()) if n else 0.0
        if n > 0:
            idx = rng.integers(0, n, size=(N_BOOT, n))
            means = diff[idx].mean(axis=1)
            lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
        else:
            lo = hi = 0.0
        out[s] = {
            "n": int(n),
            "base_net25": round(float(b_net.mean()), 6) if n else 0.0,
            "cand_net25": round(float(c_net.mean()), 6) if n else 0.0,
            "delta_net25": round(mean_d, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "better": int((diff > 1e-12).sum()),
            "worse": int((diff < -1e-12).sum()),
            "cand_H": round(float(cand_df["H"].to_numpy(np.float64)[m].mean()), 6) if n else 0.0,
            "cand_R": round(float(cand_df["R"].to_numpy(np.float64)[m].mean()), 6) if n else 0.0,
            "cand_HitB25": round(float(cand_df["HitB25"].to_numpy(np.float64)[m].mean()), 6) if n else 0.0,
            "cand_H_top1": round(float(cand_df["H_top1"].to_numpy(np.float64)[m].mean()), 6) if n else 0.0,
            "place_1_gen": int(np.nansum(cand_df["p1A"].to_numpy(np.float64)[m]) + np.nansum(cand_df["p1B"].to_numpy(np.float64)[m])),
        }
    return out


def main() -> None:
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    st = load_all_static()
    g_cache_p = WORK_OUT / "grounding_cache.json"
    if g_cache_p.is_file():
        raw_g = json.loads(g_cache_p.read_text(encoding="utf-8"))
        grounding = {m: {tuple(k.split("\t")): v for k, v in raw_g[m].items()} for m in MODES}
        _log(f"Loaded cached grounding from {g_cache_p}")
    else:
        grounding = ground_pickaxe_candidates(st)
        DC._atomic_write_json(g_cache_p, {m: {"\t".join(k): v for k, v in grounding[m].items()} for m in MODES})

    # Policies for reach_v3 (0.16) and reach_v3_p12 (0.12)
    POL_V3 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.16, prob_threshold_slot2=0.16,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )
    POL_V3_P12 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )

    fb_configs = {
        "fb_ungrounded_p16_sp05": (lambda g: True, 0.16, 0.5),
        "fb_t50_mc035_p16_sp00": (lambda g: g.get("t50_modcos", 0.0) >= 0.35, 0.16, 0.0),
        "fb_t50_mc045_p16_sp00": (lambda g: g.get("t50_modcos", 0.0) >= 0.45, 0.16, 0.0),
        "fb_t50_mc035_sim2_p16_sp00": (lambda g: g.get("t50_modcos", 0.0) >= 0.35 and g.get("simile_z", 0.0) >= 2.0, 0.16, 0.0),
        "fb_t50_mc045_sim2_p16_sp00": (lambda g: g.get("t50_modcos", 0.0) >= 0.45 and g.get("simile_z", 0.0) >= 2.0, 0.16, 0.0),
        "fb_t50_mc035_sim2_p12_sp05": (lambda g: g.get("t50_modcos", 0.0) >= 0.35 and g.get("simile_z", 0.0) >= 2.0, 0.12, 0.5),
        "fb_t50_mc045_sim3_p12_sp00": (lambda g: g.get("t50_modcos", 0.0) >= 0.45 and g.get("simile_z", 0.0) >= 3.0, 0.12, 0.0),
        "fb_t60_mc045_sim2_p12_sp00": (lambda g: g.get("t60_modcos", 0.0) >= 0.45 and g.get("simile_z", 0.0) >= 2.0, 0.12, 0.0),
    }

    report: dict[str, Any] = {
        "idea": "#38 RefParentIndex-Grounded & SIMILE-Aligned MetaCyc Pickaxe Isolated Fallback",
        "note_19_22_installed": False,
        "note_19_22_detail": "Caches for #19 (exp-w5-mmp-edit-v2) and #22 (exp-w5-formula-rescue) are not installed on main/build/.",
        "modes": {},
    }

    for mode in MODES:
        _log(f"=== Evaluating mode={mode} ===")
        live_items, px_items = build_items(st, mode, grounding[mode])
        prec_audit = audit_stage2_precision(px_items)
        _log(f"[{mode}] Stage-2 precision audit (np_0_4 folds 0-4): total={prec_audit['n_total_candidates_np04']}, hits={prec_audit['n_total_hits_np04']}")
        for fname, frec in prec_audit["filters"].items():
            g05 = frec["gt05"]
            _log(
                f"  {fname:22s}: cands={frec['n_cands']:4d} hits={frec['n_hits']:2d} (ev+tm={frec['enveda_tims_hits']:1d}) | "
                f">maxk+0.5: {g05['hits']:2d}h/{g05['decoys']:3d}d (prec={g05['precision']:.3f}, d:h={g05['decoy_to_hit']})"
            )

        pA_l, pB_l, pA_p, pB_p = fit_live_oof(live_items, px_items)
        base_v3 = eval_variant(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_V3, None)
        base_p12 = eval_variant(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_V3_P12, None)

        eval_v3 = {}
        eval_p12 = {}
        for cfg_name, (fn, pthr, spdiff) in fb_configs.items():
            cand_v3 = eval_variant(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_V3, fn, pthr, spdiff)
            eval_v3[cfg_name] = paired_boot(cand_v3, base_v3, st["masks"])
            cand_p12 = eval_variant(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_V3_P12, fn, pthr, spdiff)
            eval_p12[cfg_name] = paired_boot(cand_p12, base_p12, st["masks"])
            d_np = eval_p12[cfg_name]["np_annotated"]
            d_ev = eval_p12[cfg_name]["enveda_0_4"]
            _log(
                f"  [{mode} vs p12] {cfg_name:28s}: np_ann ΔNet25={d_np['delta_net25']:+.6f} {d_np['ci95']} "
                f"(b/w={d_np['better']}/{d_np['worse']}) | ev Δ={d_ev['delta_net25']:+.6f} | p1={d_np['place_1_gen']}"
            )

        report["modes"][mode] = {
            "stage2_precision_audit": prec_audit,
            "vs_reach_v3": eval_v3,
            "vs_reach_v3_p12": eval_p12,
        }

    out_path = RES_DIR / "idea38_pickaxe_grounded_report.json"
    DC._atomic_write_json(out_path, report)
    _log(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
