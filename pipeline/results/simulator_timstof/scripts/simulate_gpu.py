"""Batched Colab GPU simulator, Stage 0 Step 4 fixed-fragment diagnostic engine, and local 200-molecule CPU parity checker.

Subcommands:
  1. `simulate`: runs batched GPU (or CPU) simulation over `gate/sim_manifest.parquet`, scores all gate
     spectra/rivals/proxy spectra directly into compact parquet files (avoiding GBs of peak downloads), saves
     `parity_gpu.parquet` (200-mol sample) and `answer_sims.parquet`, and optionally computes Stage 0's Step 4
     fixed-fragment diagnostics (answer-only closeness ceiling + answer-oracle vs baseline-rivals separation,
     both with and without `-H2O` and `-2H2O`, NEVER using a symmetric rival oracle).
  2. `parity_cpu`: runs locally on this box's CPU over the 200-molecule `parity_sample.parquet` and verifies
     numerical parity against Colab's `parity_gpu.parquet`, recording CPU simulations/sec.

Usage:
  python -I pipeline/results/simulator_timstof/scripts/simulate_gpu.py simulate \
      --ckpt build/glacier/glacier_msg.ckpt --mode baseline --gate build/simulator_timstof/gate \
      --out build/simulator_timstof/stage0/baseline --device cuda --stage0-diagnostics

  python -I pipeline/results/simulator_timstof/scripts/simulate_gpu.py parity_cpu \
      --ckpt build/glacier/glacier_msg.ckpt --run-dir build/simulator_timstof/stage0/baseline --threads 4
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from pipeline.glacier import STORE_TOP, merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    TrainableGLACIER,
    features_of,
    load_checkpoint,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402


# ------------------------------------------------------------------------------------------------ GPU batch dataset


class ManifestBatchDataset(torch.utils.data.Dataset):
    """Size-sorted manifest batches with parallel CPU Graphormer featurization and bounded LRU cache."""

    def __init__(self, manifest: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = manifest["glacier_smiles"].to_numpy()
        self.energies = manifest["energy"].to_numpy(dtype=np.float64)
        self.instruments = manifest["instrument"].astype(str).to_numpy()
        self.heavy = manifest["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        # Group by heavy-atom ranges to keep padding minimal and prevent OOM on 76..100 atoms
        n = len(manifest)
        i = 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            # Don't mix small (<=60) with large (>60) in one batch
            while j > i + 1 and int(self.heavy[j - 1]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(np.arange(i, j, dtype=np.int64))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 4000:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ["[M+H]+"] * len(rows), inst, self.inten_instruments)
        return {"rows": rows, "batch": batch}


class CompactSimStore:
    """Flat contiguous float32 peak store keyed by (glacier_smiles, energy, instrument).

    Avoids millions of tiny per-entry numpy array objects and eliminates copy-on-write RAM blowup on fork.
    """

    def __init__(self, idx_map: dict[tuple[str, float, str], int], mz: np.ndarray, it: np.ndarray, off: np.ndarray):
        self.idx_map = idx_map
        self.mz = mz
        self.it = it
        self.off = off

    def get(self, key: tuple[str, float, str], default=None):
        i = self.idx_map.get(key)
        if i is None:
            return default
        a, b = int(self.off[i]), int(self.off[i + 1])
        return self.mz[a:b], self.it[a:b]

    def __getitem__(self, key: tuple[str, float, str]):
        res = self.get(key)
        if res is None:
            raise KeyError(key)
        return res


@torch.no_grad()
def run_batched_simulations(
    net: TrainableGLACIER,
    manifest: pd.DataFrame,
    device: str,
    batch_size: int,
    workers: int,
    answer_triples: set[tuple[str, float, str]] | None = None,
    parity_triples: set[tuple[str, float, str]] | None = None,
    collect_stage0_masses: bool = False,
) -> tuple[CompactSimStore, dict, dict, dict, dict]:
    """Simulate every unique (glacier_smiles, energy, instrument) triple in `manifest`.

    Returns:
      - sims: CompactSimStore mapping (smiles, energy, inst) -> (mz_f32_top256, it_f32_top256)
      - parity_f64: {(smiles, energy, inst): (mz_f64_top256, it_f64_top256)} for exact float64 GPU-vs-CPU parity
      - stage0_masses_base: {(smiles, energy, inst): valid_cand_mz_f64} for answer_triples (if collect_stage0_masses)
      - stage0_masses_water: {(smiles, energy, inst): valid_cand_mz_f64_with_H2O_2H2O}
      - timing_stats: dict
    """
    # Sort by (heavy_atoms, glacier_smiles, instrument, energy) so multiple energies of the same SMILES hit the LRU cache
    manifest = manifest.sort_values(
        ["heavy_atoms", "glacier_smiles", "instrument", "energy"], kind="mergesort"
    ).reset_index(drop=True)
    ds = ManifestBatchDataset(manifest, batch_size, net.inten_instruments)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=4 if workers else None,
        persistent_workers=False,
    )
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    idx_map: dict[tuple[str, float, str], int] = {}
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    off = np.zeros(len(manifest) + 1, dtype=np.int64)
    cursor = 0
    entry_i = 0

    parity_f64: dict[tuple[str, float, str], tuple[np.ndarray, np.ndarray]] = {}
    masses_base: dict[tuple[str, float, str], np.ndarray] = {}
    masses_water: dict[tuple[str, float, str], np.ndarray] = {}

    sm_arr = manifest["glacier_smiles"].to_numpy()
    en_arr = manifest["energy"].to_numpy(dtype=np.float64)
    in_arr = manifest["instrument"].astype(str).to_numpy()
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size

    t0 = time.time()
    t_last = t0
    done = 0
    total = len(manifest)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in loader:
            rows = item["rows"]
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64)
            i_np = i_t.detach().cpu().numpy().astype(np.float64)
            c_np = counts_t.detach().cpu().numpy()

            # Check if any row in this batch is an answer triple needing exact valid_candidate_masses
            need_ans_idx = []
            if collect_stage0_masses and answer_triples is not None:
                for j, r in enumerate(rows):
                    key = (str(sm_arr[r]), float(en_arr[r]), str(in_arr[r]))
                    if key in answer_triples:
                        need_ans_idx.append((j, key))
                if need_ans_idx:
                    cand_base = net.valid_candidate_masses(batch, prop=prop, extra_losses=())
                    cand_water = net.valid_candidate_masses(batch, prop=prop, extra_losses=("H2O", "2H2O"))
                    for j, key in need_ans_idx:
                        masses_base[key] = cand_base[j]
                        masses_water[key] = cand_water[j]

            batch_mz = []
            batch_it = []
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                key = (str(sm_arr[r]), float(en_arr[r]), str(in_arr[r]))
                if parity_triples is not None and key in parity_triples:
                    parity_f64[key] = (mz.copy(), it.copy())
                mz32 = mz.astype(np.float32)
                it32 = it.astype(np.float32)
                idx_map[key] = entry_i
                cursor += len(mz32)
                off[entry_i + 1] = cursor
                entry_i += 1
                batch_mz.append(mz32)
                batch_it.append(it32)
            if batch_mz:
                mz_chunks.append(np.concatenate(batch_mz))
                it_chunks.append(np.concatenate(batch_it))

            done += len(rows)
            if time.time() - t_last >= 30.0 or done == total:
                el = time.time() - t0
                C.log(f"  simulated {done:,} / {total:,} ({done / max(el, 1e-6):.1f} sims/s, elapsed {el:.1f} s)")
                t_last = time.time()

    all_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    del mz_chunks, it_chunks
    sims = CompactSimStore(idx_map, all_mz, all_it, off[: entry_i + 1])

    el = time.time() - t0
    timing = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "simulations": total,
        "seconds": round(el, 2),
        "simulations_per_second": round(total / max(el, 1e-6), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0,
        "compact_store_mb": round((all_mz.nbytes + all_it.nbytes + off.nbytes) / (1024 * 1024), 1),
    }
    return sims, parity_f64, masses_base, masses_water, timing


# ------------------------------------------------------------------------------------------------ scoring helpers


def _sim_for_spectrum(
    sims: dict,
    smiles: str,
    energies: list[float],
    inst: str,
    merge_mode: str = "equal",
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch single-energy or merged simulated spectrum `(mz_f64, it_f64)`."""
    if not smiles:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if len(energies) == 1:
        res = sims.get((smiles, float(energies[0]), inst))
        if res is None:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return res[0].astype(np.float64), res[1].astype(np.float64)
    parts = []
    weights = []
    for e in energies:
        res = sims.get((smiles, float(e), inst))
        if res is not None and len(res[0]):
            parts.append((res[0].astype(np.float64), res[1].astype(np.float64)))
            weights.append(C.ENVEDA_MERGE_WEIGHTS.get(float(e), 1.0) if merge_mode == "enveda" else 1.0)
    if not parts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return C.summed_spectra(parts, weights=weights)


def _cand_masses_for_spectrum(masses_map: dict, smiles: str, energies: list[float], inst: str) -> np.ndarray:
    parts = []
    for e in energies:
        arr = masses_map.get((smiles, float(e), inst))
        if arr is not None and len(arr):
            parts.append(arr)
    if not parts:
        return np.zeros(0, dtype=np.float64)
    if len(parts) == 1:
        return parts[0]
    return np.sort(np.unique(np.concatenate(parts)))


def _resolve_inst(raw_inst: str, mode: str) -> str:
    """Resolve instrument queried for a spectrum: published baseline uses QTOF for timsTOF; candidate uses timsTOF."""
    if raw_inst == "timsTOF":
        return "QTOF" if mode == "baseline" else "timsTOF"
    return raw_inst


def _eval_modes_for_spectrum(group: str, energies: list[float], raw_inst: str, mode: str) -> list[tuple[str, list[float], str, str]]:
    """Return list of `(eval_setting, energies_used, inst_used, merge_mode)` to score for one spectrum."""
    inst = _resolve_inst(raw_inst, mode)
    out = []
    if group == "group_a":
        if len(energies) == 1:
            e = float(energies[0])
            out.append((f"own_{int(round(e))}eV", [e], inst, "equal"))
            out.append(("fixed_35eV", [35.0], inst, "equal"))
        else:
            out.append(("own_merged_equal", [20.0, 40.0, 60.0], inst, "equal"))
            out.append(("own_merged_enveda", [20.0, 40.0, 60.0], inst, "enveda"))
            out.append(("fixed_35eV_on_merged", [35.0], inst, "equal"))
    elif group == "group_a_cho":
        out.append(("own_energy", [float(e) for e in energies], inst, "equal"))
        out.append(("fixed_35eV", [35.0], inst, "equal"))
    elif group == "group_b":
        # Group B has no recorded energy: ALWAYS 35 eV QTOF (baseline) / 35 eV timsTOF (candidate), NEVER NaN!
        out.append(("fixed_35eV", [35.0], inst, "equal"))
    else:  # group_c, group_d_np, group_d_gnps
        if energies:
            out.append(("own_energy", [float(e) for e in energies], inst, "equal"))
        else:
            out.append(("own_energy", [35.0], inst, "equal"))
        out.append(("fixed_35eV", [35.0], inst, "equal"))
        if raw_inst == "timsTOF" and mode == "baseline":
            pass  # already QTOF
    return out


# Globals for fork-based parallel scoring
_G_SIMS = None
_G_MASS_BASE = None
_G_MASS_WATER = None
_G_RIVALS = None
_G_MODE = None
_G_STAGE0 = False


def _score_mh_chunk(rows_chunk: list[dict]) -> tuple[list[dict], list[dict]]:
    """Score a chunk of [M+H]+ spectra: answer closeness, coverage, rival separation, and optional Stage 0 oracle diagnostics."""
    spec_rows = []
    mol_rival_rows = []
    for r in rows_chunk:
        gmid = r["gate_mol_id"]
        grp = r["group"]
        sid = r["spectrum_id"]
        ans_gs = r["glacier_smiles"] or ""
        pmz = float(r["precursor_mz"])
        mmz = np.asarray(r["ms2_mzs"], dtype=np.float64)
        mit = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
        ev = [float(x) for x in r["energies"]] if r["energies"] is not None else []
        raw_inst = str(r["instrument_class"])

        tv = C.term_peaks(mmz, mit, pmz, "[M+H]+")
        fv = C.full_cleaned_peaks(mmz, mit, pmz)
        # Precursor-region intensity share in full cleaned view
        prec_share = float("nan")
        if fv is not None:
            f_cut, f_mz, f_w, f_it = fv
            tot_it = float(f_it.sum())
            prec_share = float(f_it[f_mz > pmz - C.TERM_BELOW_PRECURSOR].sum() / tot_it) if tot_it > 0 else 0.0

        rivals_by_set = _G_RIVALS.get(gmid, {})

        for setting, use_e, use_inst, merge_mode in _eval_modes_for_spectrum(grp, ev, raw_inst, _G_MODE):
            smz, sit = _sim_for_spectrum(_G_SIMS, ans_gs, use_e, use_inst, merge_mode=merge_mode)
            cos_term = C.cosine_against_sim(tv[0], tv[1], tv[2], smz, sit) if tv is not None else float("nan")
            cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz, sit) if fv is not None else float("nan")

            # Forward & reverse coverage on merged simulated peaks
            cov_fwd_term = float("nan")
            cov_rev_term = float("nan")
            if tv is not None:
                t_cut, t_mz, _, t_it = tv
                cov_fwd_term = C.coverage_forward(t_mz, t_it, smz[smz <= t_cut])
                s_k = smz <= t_cut
                cov_rev_term = C.coverage_reverse(smz[s_k], sit[s_k], t_mz)
            cov_fwd_full = float("nan")
            cov_rev_full = float("nan")
            if fv is not None:
                f_cut, f_mz, _, f_it = fv
                cov_fwd_full = C.coverage_forward(f_mz, f_it, smz[smz <= f_cut])
                s_k = smz <= f_cut
                cov_rev_full = C.coverage_reverse(smz[s_k], sit[s_k], f_mz)

            # Stage 0 Step 4: exact valid_candidate_masses coverage + answer-only closeness ceiling
            cov_prop_base_term = cov_prop_water_term = float("nan")
            cov_prop_base_full = cov_prop_water_full = float("nan")
            oracle_base_term = oracle_water_term = float("nan")
            oracle_base_full = oracle_water_full = float("nan")
            if _G_STAGE0 and _G_MASS_BASE is not None:
                cm_b = _cand_masses_for_spectrum(_G_MASS_BASE, ans_gs, use_e, use_inst)
                cm_w = _cand_masses_for_spectrum(_G_MASS_WATER, ans_gs, use_e, use_inst)
                if tv is not None:
                    t_cut, t_mz, t_w, t_it = tv
                    cov_prop_base_term = C.coverage_forward(t_mz, t_it, cm_b[cm_b <= t_cut])
                    cov_prop_water_term = C.coverage_forward(t_mz, t_it, cm_w[cm_w <= t_cut])
                    om_b, oi_b = C.oracle_intensity_spectrum(t_mz, t_it, cm_b, t_cut)
                    om_w, oi_w = C.oracle_intensity_spectrum(t_mz, t_it, cm_w, t_cut)
                    oracle_base_term = C.cosine_against_sim(t_cut, t_mz, t_w, om_b, oi_b)
                    oracle_water_term = C.cosine_against_sim(t_cut, t_mz, t_w, om_w, oi_w)
                if fv is not None:
                    f_cut, f_mz, f_w, f_it = fv
                    cov_prop_base_full = C.coverage_forward(f_mz, f_it, cm_b[cm_b <= f_cut])
                    cov_prop_water_full = C.coverage_forward(f_mz, f_it, cm_w[cm_w <= f_cut])
                    om_b, oi_b = C.oracle_intensity_spectrum(f_mz, f_it, cm_b, f_cut)
                    om_w, oi_w = C.oracle_intensity_spectrum(f_mz, f_it, cm_w, f_cut)
                    oracle_base_full = C.cosine_against_sim(f_cut, f_mz, f_w, om_b, oi_b)
                    oracle_water_full = C.cosine_against_sim(f_cut, f_mz, f_w, om_w, oi_w)

            spec_rows.append({
                "gate_mol_id": gmid,
                "group": grp,
                "spectrum_id": sid,
                "eval_setting": setting,
                "instrument_used": use_inst,
                "cos_term": cos_term,
                "cos_full": cos_full,
                "prec_intensity_share": prec_share,
                "cov_fwd_term": cov_fwd_term,
                "cov_rev_term": cov_rev_term,
                "cov_fwd_full": cov_fwd_full,
                "cov_rev_full": cov_rev_full,
                "cov_prop_base_term": cov_prop_base_term,
                "cov_prop_water_term": cov_prop_water_term,
                "cov_prop_base_full": cov_prop_base_full,
                "cov_prop_water_full": cov_prop_water_full,
                "oracle_base_term": oracle_base_term,
                "oracle_water_term": oracle_water_term,
                "oracle_base_full": oracle_base_full,
                "oracle_water_full": oracle_water_full,
            })

            # Rival cosines for this spectrum & setting (kept compact per (spectrum, setting, rival_set))
            for rset_name, r_smiles_list in rivals_by_set.items():
                if not r_smiles_list:
                    continue
                rc_term = []
                rc_full = []
                for rs in r_smiles_list:
                    rsmz, rsit = _sim_for_spectrum(_G_SIMS, rs, use_e, use_inst, merge_mode=merge_mode)
                    rc_term.append(C.cosine_against_sim(tv[0], tv[1], tv[2], rsmz, rsit) if tv is not None else float("nan"))
                    rc_full.append(C.cosine_against_sim(fv[0], fv[1], fv[2], rsmz, rsit) if fv is not None else float("nan"))
                mol_rival_rows.append({
                    "gate_mol_id": gmid,
                    "group": grp,
                    "spectrum_id": sid,
                    "eval_setting": setting,
                    "rival_set": rset_name,
                    "rival_cos_term": rc_term,
                    "rival_cos_full": rc_full,
                })

    return spec_rows, mol_rival_rows


def _score_proxy_chunk(rows_chunk: list[dict]) -> list[dict]:
    """Score comparable non-[M+H]+ proxy spectra (via simulated.py's exact proton shift and ion loss mapping)."""
    out = []
    for r in rows_chunk:
        gmid = r["gate_mol_id"]
        grp = r["group"]
        sid = r["spectrum_id"]
        ad = str(r["adduct"])
        ans_gs = r["glacier_smiles"] or ""
        pmz = float(r["precursor_mz"])
        mmz = np.asarray(r["ms2_mzs"], dtype=np.float64)
        mit = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
        ev = [float(x) for x in r["energies"]] if r["energies"] is not None else []
        raw_inst = str(r["instrument_class"])

        tv = C.term_peaks(mmz, mit, pmz, ad)
        if tv is None:
            continue
        cut, t_mz, t_w, _ = tv
        shift = -2.0 * C.PROTON if C.FAMILY[ad] == "N" else 0.0
        use_inst = _resolve_inst(raw_inst, _G_MODE)
        use_e = [float(ev[0])] if (len(ev) == 1 and grp != "group_b") else [35.0]
        rivals_by_set = _G_RIVALS.get(gmid, {})

        smz, sit = _sim_for_spectrum(_G_SIMS, ans_gs, use_e, use_inst)
        ans_cos = C.cosine_against_sim(cut, t_mz, t_w, smz, sit, shift=shift)
        for rset_name, r_smiles_list in rivals_by_set.items():
            if not r_smiles_list:
                continue
            rc = []
            for rs in r_smiles_list:
                rsmz, rsit = _sim_for_spectrum(_G_SIMS, rs, use_e, use_inst)
                rc.append(C.cosine_against_sim(cut, t_mz, t_w, rsmz, rsit, shift=shift))
            out.append({
                "gate_mol_id": gmid,
                "group": grp,
                "spectrum_id": sid,
                "adduct": ad,
                "rival_set": rset_name,
                "ans_cos": ans_cos,
                "rival_cos": rc,
            })
    return out


def aggregate_molecule_separation(spec_df: pd.DataFrame, rival_spec_df: pd.DataFrame, stage0: bool) -> pd.DataFrame:
    """Aggregate spectrum-level scores to molecule-level closeness & separation (mean over a molecule's spectra first!).

    Per Section 7: "A molecule's value is the mean over its [M+H]+ spectra."
    For each (gate_mol_id, eval_setting, rival_set), averages the answer cosine and each rival's cosine
    across the molecule's spectra under that setting, then computes pairwise win rate and MRR@25 (and for
    Stage 0, computes answer-oracle vs baseline-rivals win rate & MRR@25 — NEVER symmetric rival oracle!).
    """
    if len(rival_spec_df) == 0:
        return pd.DataFrame()
    ans_agg = spec_df.groupby(["gate_mol_id", "group", "eval_setting"], as_index=False).agg(
        cos_term=("cos_term", "mean"),
        cos_full=("cos_full", "mean"),
        oracle_base_term=("oracle_base_term", "mean"),
        oracle_water_term=("oracle_water_term", "mean"),
        oracle_base_full=("oracle_base_full", "mean"),
        oracle_water_full=("oracle_water_full", "mean"),
    )
    ans_map = ans_agg.set_index(["gate_mol_id", "eval_setting"]).to_dict("index")

    out_rows = []
    for (gmid, grp, setting, rset), g in rival_spec_df.groupby(["gate_mol_id", "group", "eval_setting", "rival_set"], sort=False):
        a = ans_map.get((gmid, setting))
        if a is None:
            continue
        mat_term = np.asarray(g["rival_cos_term"].tolist(), dtype=np.float64)
        mat_full = np.asarray(g["rival_cos_full"].tolist(), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r_term = np.nanmean(mat_term, axis=0)
            r_full = np.nanmean(mat_full, axis=0)
        ok_t = np.isfinite(r_term)
        ok_f = np.isfinite(r_full)

        win_t, mrr_t = C.separation_metrics(a["cos_term"], r_term[ok_t]) if np.isfinite(a["cos_term"]) and ok_t.any() else (float("nan"), float("nan"))
        win_f, mrr_f = C.separation_metrics(a["cos_full"], r_full[ok_f]) if np.isfinite(a["cos_full"]) and ok_f.any() else (float("nan"), float("nan"))

        row = {
            "gate_mol_id": gmid,
            "group": grp,
            "eval_setting": setting,
            "rival_set": rset,
            "n_rivals": int(ok_t.sum()),
            "ans_cos_term": float(a["cos_term"]),
            "ans_cos_full": float(a["cos_full"]),
            "mean_rival_cos_term": float(r_term[ok_t].mean()) if ok_t.any() else float("nan"),
            "mean_rival_cos_full": float(r_full[ok_f].mean()) if ok_f.any() else float("nan"),
            "win_rate_term": win_t,
            "mrr25_term": mrr_t,
            "win_rate_full": win_f,
            "mrr25_full": mrr_f,
        }
        if stage0:
            # Answer-oracle vs baseline-rivals separation (Section 9 Stage 0 Step 4)
            ob_wt, ob_mt = C.separation_metrics(a["oracle_base_term"], r_term[ok_t]) if np.isfinite(a["oracle_base_term"]) and ok_t.any() else (float("nan"), float("nan"))
            ow_wt, ow_mt = C.separation_metrics(a["oracle_water_term"], r_term[ok_t]) if np.isfinite(a["oracle_water_term"]) and ok_t.any() else (float("nan"), float("nan"))
            ob_wf, ob_mf = C.separation_metrics(a["oracle_base_full"], r_full[ok_f]) if np.isfinite(a["oracle_base_full"]) and ok_f.any() else (float("nan"), float("nan"))
            ow_wf, ow_mf = C.separation_metrics(a["oracle_water_full"], r_full[ok_f]) if np.isfinite(a["oracle_water_full"]) and ok_f.any() else (float("nan"), float("nan"))
            row.update({
                "oracle_base_win_term": ob_wt,
                "oracle_base_mrr25_term": ob_mt,
                "oracle_water_win_term": ow_wt,
                "oracle_water_mrr25_term": ow_mt,
                "oracle_base_win_full": ob_wf,
                "oracle_base_mrr25_full": ob_mf,
                "oracle_water_win_full": ow_wf,
                "oracle_water_mrr25_full": ow_mf,
            })
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def aggregate_proxy_separation(proxy_raw_df: pd.DataFrame) -> pd.DataFrame:
    if len(proxy_raw_df) == 0:
        return pd.DataFrame()
    out_rows = []
    for (gmid, grp, rset), g in proxy_raw_df.groupby(["gate_mol_id", "group", "rival_set"], sort=False):
        ans_m = float(g["ans_cos"].mean())
        mat = np.asarray(g["rival_cos"].tolist(), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rv = np.nanmean(mat, axis=0)
        ok = np.isfinite(rv)
        win, mrr = C.separation_metrics(ans_m, rv[ok]) if np.isfinite(ans_m) and ok.any() else (float("nan"), float("nan"))
        out_rows.append({
            "gate_mol_id": gmid,
            "group": grp,
            "rival_set": rset,
            "n_proxy_spectra": int(len(g)),
            "ans_cos_proxy": ans_m,
            "win_rate_proxy": win,
            "mrr25_proxy": mrr,
        })
    return pd.DataFrame(out_rows)


def assign_molecule_shards(
    mols_df: pd.DataFrame,
    rivals_idx_df: pd.DataFrame,
    rivals_sl_df: pd.DataFrame,
    sub_manifest: pd.DataFrame,
    num_shards: int,
) -> dict[str, int]:
    """Deterministically bin-pack Gate molecules by molecular formula into `num_shards` balanced shards (~0% rival duplication)."""
    if num_shards <= 1:
        return {str(g): 0 for g in mols_df["gate_mol_id"]}
    smi_counts = sub_manifest["glacier_smiles"].value_counts().to_dict()
    formula_mols: dict[str, list[str]] = {}
    formula_smis: dict[str, set[str]] = {}
    mol_to_fkey: dict[str, str] = {}
    for gmid, gf, gs in zip(mols_df["gate_mol_id"], mols_df["glacier_formula"], mols_df["glacier_smiles"]):
        gmid_s = str(gmid)
        fkey = str(gf) if pd.notna(gf) and str(gf) else f"__mol_{gmid_s}"
        mol_to_fkey[gmid_s] = fkey
        formula_mols.setdefault(fkey, []).append(gmid_s)
        if pd.notna(gs) and str(gs):
            formula_smis.setdefault(fkey, set()).add(str(gs))
    for rdf in (rivals_idx_df, rivals_sl_df):
        if len(rdf) == 0:
            continue
        for gmid, rgs in zip(rdf["gate_mol_id"], rdf["rival_glacier_smiles"]):
            fkey = mol_to_fkey.get(str(gmid))
            if fkey is not None and pd.notna(rgs) and str(rgs):
                formula_smis.setdefault(fkey, set()).add(str(rgs))
    weights = [
        (sum(int(smi_counts.get(s, 0)) for s in formula_smis.get(fk, ())), fk)
        for fk in formula_mols
    ]
    weights.sort(key=lambda x: (-x[0], x[1]))
    loads = [0] * num_shards
    mol_shard: dict[str, int] = {}
    for w, fk in weights:
        s_idx = int(np.argmin(loads))
        loads[s_idx] += w
        for gmid_s in formula_mols[fk]:
            mol_shard[gmid_s] = s_idx
    return mol_shard


def _gpu_proc_worker(args_tuple: tuple, result_queue=None) -> dict:
    """Spawned non-daemonic child worker sharing the GPU to overlap CPU _dag.unique_rows/merge_rows with CUDA kernels."""
    rank, ckpt_path, manifest_df, device, batch_size, workers, parity_triples, tmp_npz = args_tuple
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    net = load_checkpoint(ckpt_path, device=device)
    sims, parity_f64, _, _, timing = run_batched_simulations(
        net,
        manifest_df,
        device=device,
        batch_size=batch_size,
        workers=workers,
        answer_triples=None,
        parity_triples=parity_triples,
        collect_stage0_masses=False,
    )
    inv_keys = [None] * len(sims.idx_map)
    for k, i in sims.idx_map.items():
        inv_keys[i] = k
    np.savez(tmp_npz, mz=sims.mz, it=sims.it, off=sims.off)
    import pickle
    meta_path = Path(str(tmp_npz) + ".meta.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump({"keys": inv_keys, "parity_f64": parity_f64, "timing": timing}, f, protocol=pickle.HIGHEST_PROTOCOL)
    out = {"rank": rank, "npz": str(tmp_npz), "meta": str(meta_path), "timing": timing}
    if result_queue is not None:
        result_queue.put(out)
    return out


def run_batched_simulations_multiprocess(
    ckpt_path: str,
    manifest: pd.DataFrame,
    device: str,
    batch_size: int,
    workers: int,
    gpu_procs: int,
    parity_triples: set[tuple[str, float, str]] | None,
    scratch_dir: Path,
) -> tuple[CompactSimStore, dict, dict]:
    """Run `gpu_procs` concurrent non-daemonic CUDA simulation processes sharing one GPU, then combine into one CompactSimStore."""
    import pickle

    manifest = manifest.sort_values(
        ["heavy_atoms", "glacier_smiles", "instrument", "energy"], kind="mergesort"
    ).reset_index(drop=True)
    t0 = time.time()
    per_workers = max(1, workers // gpu_procs)
    ctx = get_context("spawn")
    q = ctx.Queue()
    procs = []
    for r in range(gpu_procs):
        sub_m = manifest.iloc[r::gpu_procs].reset_index(drop=True)
        tmp_npz = scratch_dir / f"_gpuw_{r}.npz"
        item = (r, str(ckpt_path), sub_m, device, batch_size, per_workers, parity_triples, str(tmp_npz))
        # Non-daemonic Process so each GPU worker can spawn its own DataLoader child workers cleanly
        p = ctx.Process(target=_gpu_proc_worker, args=(item, q), daemon=False)
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"GPU worker process(es) exited non-zero: {bad}")
    results = sorted([q.get_nowait() for _ in range(gpu_procs)], key=lambda d: d["rank"])

    idx_map: dict[tuple[str, float, str], int] = {}
    mz_parts, it_parts, off_parts = [], [], []
    parity_f64: dict = {}
    peak_vram = 0.0
    gpu_name = "cuda"
    cursor = 0
    entry_i = 0

    for res in results:
        npz_p = Path(res["npz"])
        meta_p = Path(res["meta"])
        try:
            d = np.load(npz_p)
            mz_r, it_r, off_r = d["mz"], d["it"], d["off"]
            with open(meta_p, "rb") as f:
                meta = pickle.load(f)
            keys_r = meta["keys"]
            parity_f64.update(meta["parity_f64"])
            peak_vram += float(meta["timing"].get("peak_vram_mb", 0.0))
            gpu_name = meta["timing"].get("gpu_name", gpu_name)
            for k in keys_r:
                idx_map[k] = entry_i
                entry_i += 1
            mz_parts.append(mz_r)
            it_parts.append(it_r)
            off_parts.append(off_r[1:] + cursor)
            cursor += len(mz_r)
        finally:
            if npz_p.exists():
                npz_p.unlink()
            if meta_p.exists():
                meta_p.unlink()

    all_mz = np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_parts) if it_parts else np.zeros(0, dtype=np.float32)
    all_off = np.concatenate([np.zeros(1, dtype=np.int64), *off_parts]) if off_parts else np.zeros(1, dtype=np.int64)
    el = time.time() - t0
    timing = {
        "device": device,
        "gpu_name": gpu_name,
        "gpu_procs": int(gpu_procs),
        "simulations": int(len(manifest)),
        "seconds": round(el, 2),
        "simulations_per_second": round(len(manifest) / max(el, 1e-6), 2),
        "peak_vram_mb": round(peak_vram, 1),
        "compact_store_mb": round((all_mz.nbytes + all_it.nbytes + all_off.nbytes) / (1024 * 1024), 1),
    }
    return CompactSimStore(idx_map, all_mz, all_it, all_off), parity_f64, timing


def cmd_simulate(args) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    gate_dir = Path(args.gate)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        t0 = time.time()
        mols_df = pd.read_parquet(gate_dir / "molecules.parquet")
        mh_df = pd.read_parquet(gate_dir / "spectra_mh.parquet")
        proxy_df = pd.read_parquet(gate_dir / "spectra_proxy.parquet")
        rivals_idx_df = pd.read_parquet(gate_dir / "rivals_index.parquet")
        rivals_sl_df = pd.read_parquet(gate_dir / "rivals_shortlist.parquet")
        manifest = pd.read_parquet(gate_dir / "sim_manifest.parquet")
        parity_df = pd.read_parquet(gate_dir / "parity_sample.parquet")

        need_col = "need_baseline" if args.mode == "baseline" else "need_candidate"
        sub_manifest = manifest[manifest[need_col]].reset_index(drop=True)

        # Optional zero-overlap formula-partitioned sharding across parallel GPU VMs
        if args.num_shards > 1:
            if not (0 <= args.shard_id < args.num_shards):
                raise ValueError(f"shard-id {args.shard_id} out of range for num-shards {args.num_shards}")
            mol_shard = assign_molecule_shards(mols_df, rivals_idx_df, rivals_sl_df, sub_manifest, args.num_shards)
            keep_gmids = {g for g, s in mol_shard.items() if s == args.shard_id}
            mols_df = mols_df[mols_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            mh_df = mh_df[mh_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            proxy_df = proxy_df[proxy_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            rivals_idx_df = rivals_idx_df[rivals_idx_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            rivals_sl_df = rivals_sl_df[rivals_sl_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            parity_df = parity_df[parity_df["gate_mol_id"].isin(keep_gmids)].reset_index(drop=True)
            needed_smis = set(mols_df["glacier_smiles"].dropna().tolist())
            needed_smis.update(rivals_idx_df["rival_glacier_smiles"].dropna().tolist())
            needed_smis.update(rivals_sl_df["rival_glacier_smiles"].dropna().tolist())
            needed_smis.update(parity_df["glacier_smiles"].dropna().tolist())
            sub_manifest = sub_manifest[sub_manifest["glacier_smiles"].isin(needed_smis)].reset_index(drop=True)
            C.log(
                f"Shard {args.shard_id}/{args.num_shards}: {len(mols_df):,} mols, "
                f"{len(mh_df):,} [M+H]+ spectra, {len(sub_manifest):,} manifest sims"
            )

        C.log(
            f"Running {len(sub_manifest):,} deduplicated simulations "
            f"(mode={args.mode}, device={args.device}, batch={args.batch}, gpu_procs={args.gpu_procs})..."
        )

        # Identify answer triples for Stage 0 valid_candidate_masses extraction
        ans_smis = set(mols_df["glacier_smiles"].dropna().tolist())
        answer_triples = {
            (str(s), float(e), str(i))
            for s, e, i in zip(sub_manifest["glacier_smiles"], sub_manifest["energy"], sub_manifest["instrument"])
            if str(s) in ans_smis
        }

        inst_col = "instrument_baseline" if args.mode == "baseline" else "instrument_candidate"
        parity_triples = {
            (str(r["glacier_smiles"]), float(r["energy"]), str(r[inst_col]))
            for _, r in parity_df.iterrows()
        }

        eff_gpu_procs = int(args.gpu_procs)
        eff_workers = int(args.workers)
        if eff_gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available():
            host_ram_gb = 0.0
            try:
                with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                    for line in mf:
                        if line.startswith("MemTotal:"):
                            host_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                            break
            except OSError:
                host_ram_gb = 0.0
            if 0.0 < host_ram_gb < 24.0:
                C.log(
                    f"Host RAM is {host_ram_gb:.1f} GiB (< 24 GiB, e.g. Colab T4): "
                    f"clamping gpu_procs {eff_gpu_procs} -> 1 and workers {eff_workers} -> {min(eff_workers, 2)} "
                    f"to avoid Linux OOM-kill of DataLoader workers."
                )
                eff_gpu_procs = 1
                eff_workers = min(eff_workers, 2)

        use_mp_gpu = (
            eff_gpu_procs > 1
            and args.device.startswith("cuda")
            and torch.cuda.is_available()
            and not args.stage0_diagnostics
            and len(sub_manifest) >= eff_gpu_procs * 2
        )
        if use_mp_gpu:
            sims, parity_f64, sim_timing = run_batched_simulations_multiprocess(
                args.ckpt,
                sub_manifest,
                device=args.device,
                batch_size=args.batch,
                workers=eff_workers,
                gpu_procs=eff_gpu_procs,
                parity_triples=parity_triples,
                scratch_dir=out_dir,
            )
            masses_base, masses_water = {}, {}
        else:
            C.log(f"Loading checkpoint {args.ckpt} onto {args.device}...")
            net = load_checkpoint(args.ckpt, threads=args.threads if args.device == "cpu" else None, device=args.device)
            sims, parity_f64, masses_base, masses_water, sim_timing = run_batched_simulations(
                net,
                sub_manifest,
                device=args.device,
                batch_size=args.batch,
                workers=eff_workers,
                answer_triples=answer_triples,
                parity_triples=parity_triples,
                collect_stage0_masses=bool(args.stage0_diagnostics),
            )
        C.log(f"GPU/batched simulation complete: {sim_timing}")

        # Save 200-molecule parity sample raw spectra in exact float64 (avoids float32 m/z rounding artifacts)
        p_rows = []
        for _, r in parity_df.iterrows():
            key = (str(r["glacier_smiles"]), float(r["energy"]), str(r[inst_col]))
            mz, it = parity_f64.get(key, (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)))
            p_rows.append({
                "gate_mol_id": str(r["gate_mol_id"]),
                "group": str(r["group"]),
                "glacier_smiles": str(r["glacier_smiles"]),
                "energy": float(r["energy"]),
                "instrument": str(r[inst_col]),
                "mz": mz.astype(np.float64).tolist(),
                "intensity": it.astype(np.float64).tolist(),
            })
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(p_rows), preserve_index=False), out_dir / "parity_gpu.parquet", compression="zstd")

        # Save answer simulations compactly (useful for diagnostics & inspection)
        ans_rows = []
        for s, e, inst in sorted(answer_triples):
            mz, it = sims[(s, e, inst)]
            ans_rows.append({
                "glacier_smiles": s,
                "energy": e,
                "instrument": inst,
                "mz": mz.astype(np.float32).tolist(),
                "intensity": it.astype(np.float32).tolist(),
            })
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(ans_rows), preserve_index=False), out_dir / "answer_sims.parquet", compression="zstd")

        # Build rivals lookup dict: gate_mol_id -> {rival_set -> [glacier_smiles, ...]}
        C.log("Scoring gate [M+H]+ spectra, rivals and non-[M+H]+ proxy spectra...")
        rivals_map: dict[str, dict[str, list[str]]] = {}
        for df_r in (rivals_idx_df, rivals_sl_df):
            if len(df_r) == 0:
                continue
            for gmid, rset, rgs in zip(df_r["gate_mol_id"], df_r["rival_set"], df_r["rival_glacier_smiles"]):
                rivals_map.setdefault(str(gmid), {}).setdefault(str(rset), []).append(str(rgs) if pd.notna(rgs) else "")

        # Join answer glacier_smiles onto mh_df and proxy_df
        gs_map = dict(zip(mols_df["gate_mol_id"], mols_df["glacier_smiles"]))
        mh_df["glacier_smiles"] = mh_df["gate_mol_id"].map(gs_map)
        if len(proxy_df):
            proxy_df["glacier_smiles"] = proxy_df["gate_mol_id"].map(gs_map)

        global _G_SIMS, _G_MASS_BASE, _G_MASS_WATER, _G_RIVALS, _G_MODE, _G_STAGE0
        _G_SIMS = sims
        _G_MASS_BASE = masses_base if args.stage0_diagnostics else None
        _G_MASS_WATER = masses_water if args.stage0_diagnostics else None
        _G_RIVALS = rivals_map
        _G_MODE = args.mode
        _G_STAGE0 = bool(args.stage0_diagnostics)

        t_sc0 = time.time()
        mh_records = mh_df.to_dict("records")
        score_procs = max(1, min(args.score_workers, os.cpu_count() or 1))
        chunk = max(1, (len(mh_records) + score_procs * 4 - 1) // (score_procs * 4))
        chunks = [mh_records[i : i + chunk] for i in range(0, len(mh_records), chunk)]

        spec_rows, rival_spec_rows = [], []
        if score_procs <= 1 or len(chunks) == 1:
            for ch in chunks:
                sr, rr = _score_mh_chunk(ch)
                spec_rows.extend(sr)
                rival_spec_rows.extend(rr)
        else:
            with get_context("fork").Pool(score_procs) as pool:
                for sr, rr in pool.imap(_score_mh_chunk, chunks, chunksize=1):
                    spec_rows.extend(sr)
                    rival_spec_rows.extend(rr)

        proxy_raw_rows = []
        if len(proxy_df):
            pr_recs = proxy_df.to_dict("records")
            pchunk = max(1, (len(pr_recs) + score_procs * 4 - 1) // (score_procs * 4))
            pchunks = [pr_recs[i : i + pchunk] for i in range(0, len(pr_recs), pchunk)]
            if score_procs <= 1 or len(pchunks) == 1:
                for ch in pchunks:
                    proxy_raw_rows.extend(_score_proxy_chunk(ch))
            else:
                with get_context("fork").Pool(score_procs) as pool:
                    for res in pool.imap(_score_proxy_chunk, pchunks, chunksize=1):
                        proxy_raw_rows.extend(res)

        _G_SIMS = _G_MASS_BASE = _G_MASS_WATER = _G_RIVALS = None

        spec_df = pd.DataFrame(spec_rows)
        rival_spec_df = pd.DataFrame(rival_spec_rows)
        mol_sep_df = aggregate_molecule_separation(spec_df, rival_spec_df, stage0=bool(args.stage0_diagnostics))
        proxy_mol_df = aggregate_proxy_separation(pd.DataFrame(proxy_raw_rows))

        pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), out_dir / "scores_spectra.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(mol_sep_df, preserve_index=False), out_dir / "scores_molecules.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(proxy_mol_df, preserve_index=False), out_dir / "scores_proxy.parquet", compression="zstd")

        rec = {
            "what": "Batched GPU/CPU gate simulation and scoring output",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": args.mode,
            "shard_id": int(args.shard_id),
            "num_shards": int(args.num_shards),
            "checkpoint": str(args.ckpt),
            "checkpoint_sha256": C.sha256_file(args.ckpt),
            "stage0_diagnostics": bool(args.stage0_diagnostics),
            "simulation_timing": sim_timing,
            "scoring_seconds": round(time.time() - t_sc0, 2),
            "total_seconds": round(time.time() - t0, 2),
            "rows": {
                "scores_spectra": int(len(spec_df)),
                "scores_molecules": int(len(mol_sep_df)),
                "scores_proxy": int(len(proxy_mol_df)),
                "parity_gpu": int(len(p_rows)),
            },
        }
        C.write_json(rec, out_dir / "sim_record.json")
        C.log(f"Saved compact gate scores to {out_dir} in {rec['total_seconds']} s")


def cmd_merge_shards(args) -> None:
    """Verify and merge disjoint molecule-sharded Gate simulation outputs into one exact evaluation directory."""
    shard_dirs = [Path(p) for p in args.shards]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        recs = [json.loads((d / "sim_record.json").read_text()) for d in shard_dirs]
        n_sh = int(recs[0]["num_shards"])
        sha = recs[0]["checkpoint_sha256"]
        mode = recs[0]["mode"]
        seen_ids = set()
        for d, r in zip(shard_dirs, recs):
            if r["checkpoint_sha256"] != sha:
                raise ValueError(f"checkpoint SHA-256 mismatch in shard {d}: {r['checkpoint_sha256']} != {sha}")
            if r["mode"] != mode:
                raise ValueError(f"mode mismatch in shard {d}: {r['mode']} != {mode}")
            if int(r["num_shards"]) != n_sh:
                raise ValueError(f"num_shards mismatch in shard {d}: {r['num_shards']} != {n_sh}")
            seen_ids.add(int(r["shard_id"]))
        if seen_ids != set(range(n_sh)):
            raise ValueError(f"incomplete shard set: got {sorted(seen_ids)}, expected 0..{n_sh - 1}")

        def _cat_pq(fname: str, dedup_cols: list[str] | None = None) -> pd.DataFrame:
            parts = [pd.read_parquet(d / fname) for d in shard_dirs if (d / fname).exists()]
            parts = [p for p in parts if len(p) > 0]
            if not parts:
                return pd.read_parquet(shard_dirs[0] / fname)
            df = pd.concat(parts, ignore_index=True)
            if dedup_cols:
                df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
            return df

        spec_df = _cat_pq("scores_spectra.parquet")
        mol_df = _cat_pq("scores_molecules.parquet")
        proxy_df = _cat_pq("scores_proxy.parquet")
        parity_df = _cat_pq("parity_gpu.parquet")
        ans_df = _cat_pq("answer_sims.parquet", dedup_cols=["glacier_smiles", "energy", "instrument"])

        # Assert disjoint molecules across shards (zero duplicate (gate_mol_id, eval_setting, rival_set))
        if len(mol_df) and mol_df.duplicated(subset=["gate_mol_id", "eval_setting", "rival_set"]).any():
            raise ValueError("duplicate molecule rows detected across merged shards")
        if len(parity_df) and parity_df.duplicated(subset=["gate_mol_id"]).any():
            raise ValueError("duplicate parity_gpu rows detected across merged shards")

        for fname, df_out in (
            ("scores_spectra.parquet", spec_df),
            ("scores_molecules.parquet", mol_df),
            ("scores_proxy.parquet", proxy_df),
            ("parity_gpu.parquet", parity_df),
            ("answer_sims.parquet", ans_df),
        ):
            pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), out_dir / fname, compression="zstd")

        tot_sims = sum(int(r["simulation_timing"]["simulations"]) for r in recs)
        tot_sim_s = sum(float(r["simulation_timing"]["seconds"]) for r in recs)
        max_sim_s = max(float(r["simulation_timing"]["seconds"]) for r in recs)
        max_tot_s = max(float(r["total_seconds"]) for r in recs)
        merged_rec = {
            "what": "Merged multi-shard GPU gate simulation and scoring output",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "num_shards": n_sh,
            "checkpoint": recs[0]["checkpoint"],
            "checkpoint_sha256": sha,
            "stage0_diagnostics": bool(recs[0]["stage0_diagnostics"]),
            "simulation_timing": {
                "device": recs[0]["simulation_timing"]["device"],
                "gpu_name": recs[0]["simulation_timing"]["gpu_name"],
                "num_shards": n_sh,
                "simulations": tot_sims,
                "seconds": round(max_sim_s, 2),
                "aggregate_gpu_seconds": round(tot_sim_s, 2),
                "simulations_per_second": round(tot_sims / max(tot_sim_s, 1e-6), 2),
                "effective_wall_simulations_per_second": round(tot_sims / max(max_sim_s, 1e-6), 2),
                "peak_vram_mb": max(float(r["simulation_timing"]["peak_vram_mb"]) for r in recs),
            },
            "scoring_seconds": round(max(float(r["scoring_seconds"]) for r in recs), 2),
            "total_seconds": round(max_tot_s, 2),
            "shard_records": [r["simulation_timing"] for r in recs],
            "rows": {
                "scores_spectra": int(len(spec_df)),
                "scores_molecules": int(len(mol_df)),
                "scores_proxy": int(len(proxy_df)),
                "parity_gpu": int(len(parity_df)),
            },
        }
        C.write_json(merged_rec, out_dir / "sim_record.json")
        C.log(f"Merged {n_sh} shards ({tot_sims:,} sims) into {out_dir} (max shard wall={max_tot_s:.1f}s)")


def cmd_parity_cpu(args) -> None:
    """Run local 200-molecule CPU parity check on this box against Colab GPU output."""
    run_dir = Path(args.run_dir)
    gpu_df = pd.read_parquet(run_dir / "parity_gpu.parquet")
    net = load_checkpoint(args.ckpt, threads=args.threads, device="cpu")
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size

    same_pos = 0
    max_inten_diff = 0.0
    cosines = []
    t0 = time.time()
    for _, r in gpu_df.iterrows():
        s = str(r["glacier_smiles"])
        e = float(r["energy"])
        inst = str(r["instrument"])
        res = net.predict_mol(s, e, "[M+H]+", "cpu", instrument=inst)
        spec = res["spec"].detach().cpu().numpy().astype(np.float64)
        mz_c, it_c = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
        mz_c, it_c = strongest(mz_c, it_c)

        mz_g = np.asarray(r["mz"], dtype=np.float64)
        it_g = np.asarray(r["intensity"], dtype=np.float64)
        if len(mz_c) == len(mz_g) and np.allclose(mz_c, mz_g, rtol=0.0, atol=1e-5):
            same_pos += 1
            if len(it_c):
                max_inten_diff = max(max_inten_diff, float(np.abs(it_c - it_g).max()))
        # Matched cosine between CPU and GPU simulation (full range)
        if len(mz_c) and len(mz_g):
            wc = np.sqrt(it_c)
            wc /= np.linalg.norm(wc)
            wg = np.sqrt(it_g)
            wg /= np.linalg.norm(wg)
            cosines.append(C.matched_cosine_unit(mz_c, wc, mz_g, wg))
        elif len(mz_c) == 0 and len(mz_g) == 0:
            cosines.append(1.0)
        else:
            cosines.append(0.0)
    el = time.time() - t0
    doc = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": C.sha256_file(args.ckpt),
        "threads": int(args.threads),
        "compared": int(len(gpu_df)),
        "same_peak_positions": int(same_pos),
        "max_intensity_diff_where_positions_agree": round(max_inten_diff, 8),
        "min_gpu_cpu_cosine": round(float(min(cosines)), 8) if cosines else None,
        "mean_gpu_cpu_cosine": round(float(np.mean(cosines)), 8) if cosines else None,
        "cpu_seconds": round(el, 2),
        "cpu_simulations_per_second_1proc": round(len(gpu_df) / max(el, 1e-6), 2),
        "cpu_seconds_per_simulation_1proc": round(el / max(len(gpu_df), 1), 4),
    }
    C.write_json(doc, run_dir / "parity_cpu.json")
    C.log(f"CPU parity check: {json.dumps(doc, indent=2)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--mode", choices=("baseline", "candidate"), required=True)
    s.add_argument("--gate", default=str(C.GATE_DIR))
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--score-workers", type=int, default=8)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--gpu-procs", type=int, default=1, help="concurrent CUDA worker processes sharing 1 GPU")
    s.add_argument("--shard-id", type=int, default=0)
    s.add_argument("--num-shards", type=int, default=1)
    s.add_argument("--stage0-diagnostics", action="store_true")

    m = sub.add_parser("merge-shards")
    m.add_argument("--shards", nargs="+", required=True)
    m.add_argument("--out", required=True)

    p = sub.add_parser("parity_cpu")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--threads", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "simulate":
        cmd_simulate(args)
    elif args.cmd == "merge-shards":
        cmd_merge_shards(args)
    else:
        cmd_parity_cpu(args)


if __name__ == "__main__":
    main()
