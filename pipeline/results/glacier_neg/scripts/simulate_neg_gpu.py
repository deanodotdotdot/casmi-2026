"""Batched GPU/CPU Negative Gate simulator, scorer, sparsity analyzer, and 200-molecule CPU parity checker.

Modes for `simulate`:
  - `base_shift`: published `glacier_msg.ckpt` simulating `[M+H]+`, scored with `-2 H+` shift (`-2.014552 Da`)
                  against negative query spectra (exact production `simulated.py` baseline!).
  - `base_neg`:   published `glacier_msg.ckpt` simulating `[M-H]-` directly (untrained negative weights), `shift=0`.
  - `candidate`:  fine-tuned `TrainableGLACIER` (`s1_neg` or `s2_neg`) simulating native negative adducts at
                  matched instruments (`timsTOF`, `Orbitrap`, `QTOF`), `shift=0` (both adduct-matched AND
                  universal `[M-H]-` 35 eV settings).

Always disables TF32 (`allow_tf32 = False`) on CUDA for >= 0.999 GPU-CPU parity.
Includes `< 24 GiB` host-RAM guard clamping `gpu_procs=1, workers<=2` on T4 VMs.

Usage:
  python -I pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py simulate \
      --ckpt build/glacier/glacier_msg.ckpt --mode base_shift --gate build/glacier_neg/gate \
      --out build/glacier_neg/stage0/base_shift --device cuda --gpu-procs 2
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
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

import neg_common as C  # noqa: E402
from pipeline.glacier import merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    TrainableGLACIER,
    features_of,
    load_checkpoint,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402


class NegManifestBatchDataset(torch.utils.data.Dataset):
    """Size-sorted manifest batches over (glacier_smiles, adduct, energy, instrument) with bounded LRU feat cache."""

    def __init__(self, manifest: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = manifest["glacier_smiles"].to_numpy()
        self.adducts = manifest["adduct"].astype(str).to_numpy()
        self.energies = manifest["energy"].to_numpy(dtype=np.float64)
        self.instruments = manifest["instrument"].astype(str).to_numpy()
        self.heavy = manifest["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        n = len(manifest)
        i = 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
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
        ad = [str(self.adducts[r]) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ad, inst, self.inten_instruments)
        return {"rows": rows, "batch": batch}


class CompactNegSimStore:
    """Flat contiguous float32 peak store keyed by (glacier_smiles, adduct, energy, instrument)."""

    def __init__(self, idx_map: dict[tuple[str, str, float, str], int], mz: np.ndarray, it: np.ndarray, off: np.ndarray):
        self.idx_map = idx_map
        self.mz = mz
        self.it = it
        self.off = off

    def get(self, key: tuple[str, str, float, str], default=None):
        i = self.idx_map.get(key)
        if i is None:
            return default
        a, b = int(self.off[i]), int(self.off[i + 1])
        return self.mz[a:b], self.it[a:b]

    def __getitem__(self, key: tuple[str, str, float, str]):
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
    parity_quads: set[tuple[str, str, float, str]] | None = None,
) -> tuple[CompactNegSimStore, dict, dict]:
    manifest = manifest.sort_values(
        ["heavy_atoms", "glacier_smiles", "instrument", "adduct", "energy"], kind="mergesort"
    ).reset_index(drop=True)
    ds = NegManifestBatchDataset(manifest, batch_size, net.inten_instruments)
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

    idx_map: dict[tuple[str, str, float, str], int] = {}
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    off = np.zeros(len(manifest) + 1, dtype=np.int64)
    cursor = 0
    entry_i = 0
    parity_f64: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}

    sm_arr = manifest["glacier_smiles"].to_numpy()
    ad_arr = manifest["adduct"].astype(str).to_numpy()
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

            batch_mz, batch_it = [], []
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                key = (str(sm_arr[r]), str(ad_arr[r]), float(en_arr[r]), str(in_arr[r]))
                if parity_quads is not None and key in parity_quads:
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
                C.log(f"  simulated {done:,} / {total:,} ({done / max(el, 1e-6):.1f} sims/s, elapsed {el:.1f}s)")
                t_last = time.time()

    all_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    del mz_chunks, it_chunks
    sims = CompactNegSimStore(idx_map, all_mz, all_it, off[: entry_i + 1])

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
    return sims, parity_f64, timing


def _gpu_proc_worker(args_tuple: tuple, result_queue=None) -> dict:
    rank, ckpt_path, manifest_df, device, batch_size, workers, parity_quads, tmp_npz = args_tuple
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    net = load_checkpoint(ckpt_path, device=device)
    sims, parity_f64, timing = run_batched_simulations(
        net, manifest_df, device=device, batch_size=batch_size, workers=workers, parity_quads=parity_quads
    )
    inv_keys = [None] * len(sims.idx_map)
    for k, i in sims.idx_map.items():
        inv_keys[i] = k
    np.savez(tmp_npz, mz=sims.mz, it=sims.it, off=sims.off)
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
    parity_quads: set[tuple[str, str, float, str]] | None,
    scratch_dir: Path,
) -> tuple[CompactNegSimStore, dict, dict]:
    manifest = manifest.sort_values(
        ["heavy_atoms", "glacier_smiles", "instrument", "adduct", "energy"], kind="mergesort"
    ).reset_index(drop=True)
    t0 = time.time()
    per_workers = max(1, workers // gpu_procs)
    ctx = get_context("spawn")
    q = ctx.Queue()
    procs = []
    for r in range(gpu_procs):
        sub_m = manifest.iloc[r::gpu_procs].reset_index(drop=True)
        tmp_npz = scratch_dir / f"_gpuw_{r}.npz"
        item = (r, str(ckpt_path), sub_m, device, batch_size, per_workers, parity_quads, str(tmp_npz))
        p = ctx.Process(target=_gpu_proc_worker, args=(item, q), daemon=False)
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"GPU worker process(es) exited non-zero: {bad}")
    results = sorted([q.get_nowait() for _ in range(gpu_procs)], key=lambda d: d["rank"])

    idx_map: dict[tuple[str, str, float, str], int] = {}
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
            parity_f64.update(meta["parity_f64"])
            peak_vram += float(meta["timing"].get("peak_vram_mb", 0.0))
            gpu_name = meta["timing"].get("gpu_name", gpu_name)
            for k in meta["keys"]:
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
    return CompactNegSimStore(idx_map, all_mz, all_it, all_off), parity_f64, timing


# ------------------------------------------------------------------------------------------------ scoring helpers


def _sim_for_spectrum(
    sims: CompactNegSimStore,
    smiles: str,
    sim_adduct: str,
    energies: list[float],
    inst: str,
    merge_mode: str = "equal",
) -> tuple[np.ndarray, np.ndarray]:
    if not smiles:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if len(energies) == 1:
        res = sims.get((smiles, sim_adduct, float(energies[0]), inst))
        if res is None:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return res[0].astype(np.float64), res[1].astype(np.float64)
    parts, weights = [], []
    for e in energies:
        res = sims.get((smiles, sim_adduct, float(e), inst))
        if res is not None and len(res[0]):
            parts.append((res[0].astype(np.float64), res[1].astype(np.float64)))
            weights.append(C.ENVEDA_MERGE_WEIGHTS.get(float(e), 1.0) if merge_mode == "enveda" else 1.0)
    if not parts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return C.summed_spectra(parts, weights=weights)


def _eval_modes_for_neg_spectrum(group: str, adduct: str, energies: list[float], raw_inst: str, mode: str):
    """Return list of `(eval_setting, sim_adduct, energies_used, inst_used, merge_mode, mz_shift)`."""
    if mode == "base_shift":
        inst = "QTOF" if raw_inst == "timsTOF" else raw_inst
        sim_ad = "[M+H]+"
        shift = -2.0 * C.PROTON
        mh_uni_ad = "[M+H]+"
    elif mode == "base_neg":
        inst = "QTOF" if raw_inst == "timsTOF" else raw_inst
        sim_ad = "[M-H]-"
        shift = 0.0
        mh_uni_ad = "[M-H]-"
    else:  # candidate
        inst = raw_inst
        sim_ad = adduct
        shift = 0.0
        mh_uni_ad = "[M-H]-"

    out = []
    if group == "neg_group_a":
        if len(energies) == 1:
            e = float(energies[0])
            out.append((f"own_{int(round(e))}eV", sim_ad, [e], inst, "equal", shift))
            out.append(("fixed_35eV", sim_ad, [35.0], inst, "equal", shift))
            out.append(("fixed_35eV_mh_only", mh_uni_ad, [35.0], inst, "equal", shift))
        else:
            out.append(("own_merged_enveda", sim_ad, [20.0, 40.0, 60.0], inst, "enveda", shift))
            out.append(("fixed_35eV_on_merged", sim_ad, [35.0], inst, "equal", shift))
    elif group == "neg_group_a_cho":
        out.append(("own_energy", sim_ad, [float(e) for e in energies], inst, "equal", shift))
        out.append(("fixed_35eV", sim_ad, [35.0], inst, "equal", shift))
        out.append(("fixed_35eV_mh_only", mh_uni_ad, [35.0], inst, "equal", shift))
    else:  # neg_enveda, neg_public_np
        ev_use = [float(e) for e in energies] if energies else [35.0]
        out.append(("own_energy", sim_ad, ev_use, inst, "equal", shift))
        out.append(("fixed_35eV", sim_ad, [35.0], inst, "equal", shift))
        out.append(("fixed_35eV_mh_only", mh_uni_ad, [35.0], inst, "equal", shift))
    return out


_G_SIMS = None
_G_RIVALS = None
_G_MODE = None


def _score_neg_chunk(rows_chunk: list[dict]) -> tuple[list[dict], list[dict]]:
    spec_rows = []
    rival_spec_rows = []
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

        tv = C.neg_term_peaks(mmz, mit, pmz, ad)
        fv = C.neg_full_cleaned_peaks(mmz, mit, pmz, ad)
        rivals_by_set = _G_RIVALS.get(gmid, {})

        for setting, sim_ad, use_e, use_inst, merge_mode, shift in _eval_modes_for_neg_spectrum(grp, ad, ev, raw_inst, _G_MODE):
            smz, sit = _sim_for_spectrum(_G_SIMS, ans_gs, sim_ad, use_e, use_inst, merge_mode=merge_mode)
            _, _, sim_exp_h = C.sparsity_metrics(sit)
            cos_term = C.cosine_against_sim(tv[0], tv[1], tv[2], smz, sit, shift=shift) if tv is not None else float("nan")
            cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz, sit, shift=shift) if fv is not None else float("nan")

            cov_fwd_term = cov_rev_term = float("nan")
            if tv is not None:
                t_cut, t_mz, _, t_it = tv
                sh_mz = smz + shift if shift != 0.0 else smz
                s_k = (sh_mz > 0) & (sh_mz <= t_cut)
                cov_fwd_term = C.coverage_forward(t_mz, t_it, sh_mz[s_k])
                cov_rev_term = C.coverage_reverse(sh_mz[s_k], sit[s_k], t_mz)
            cov_fwd_full = cov_rev_full = float("nan")
            if fv is not None:
                f_cut, f_mz, _, f_it = fv
                sh_mz = smz + shift if shift != 0.0 else smz
                s_k = (sh_mz > 0) & (sh_mz <= f_cut)
                cov_fwd_full = C.coverage_forward(f_mz, f_it, sh_mz[s_k])
                cov_rev_full = C.coverage_reverse(sh_mz[s_k], sit[s_k], f_mz)

            spec_rows.append({
                "gate_mol_id": gmid,
                "group": grp,
                "spectrum_id": sid,
                "adduct": ad,
                "eval_setting": setting,
                "instrument_used": use_inst,
                "instrument_raw": raw_inst,
                "collision_energy": float(np.mean(use_e)) if len(use_e) > 0 else float("nan"),
                "is_merged_energy": bool(len(use_e) > 1),
                "measured_n_peaks_term": int(len(tv[1])) if tv is not None else 0,
                "measured_n_peaks_full": int(len(fv[1])) if fv is not None else 0,
                "sim_exp_h": float(sim_exp_h),
                "cos_term": cos_term,
                "cos_full": cos_full,
                "cov_fwd_term": cov_fwd_term,
                "cov_rev_term": cov_rev_term,
                "cov_fwd_full": cov_fwd_full,
                "cov_rev_full": cov_rev_full,
            })

            for rset_name, r_smiles_list in rivals_by_set.items():
                if not r_smiles_list:
                    continue
                rc_term, rc_full = [], []
                for rs in r_smiles_list:
                    rsmz, rsit = _sim_for_spectrum(_G_SIMS, rs, sim_ad, use_e, use_inst, merge_mode=merge_mode)
                    rc_term.append(C.cosine_against_sim(tv[0], tv[1], tv[2], rsmz, rsit, shift=shift) if tv is not None else float("nan"))
                    rc_full.append(C.cosine_against_sim(fv[0], fv[1], fv[2], rsmz, rsit, shift=shift) if fv is not None else float("nan"))
                rival_spec_rows.append({
                    "gate_mol_id": gmid,
                    "group": grp,
                    "spectrum_id": sid,
                    "adduct": ad,
                    "eval_setting": setting,
                    "rival_set": rset_name,
                    "rival_cos_term": rc_term,
                    "rival_cos_full": rc_full,
                })

    return spec_rows, rival_spec_rows


def aggregate_molecule_separation(spec_df: pd.DataFrame, rival_spec_df: pd.DataFrame) -> pd.DataFrame:
    if len(rival_spec_df) == 0:
        return pd.DataFrame()
    agg_spec = {
        "cos_term": ("cos_term", "mean"),
        "cos_full": ("cos_full", "mean"),
        "adduct": ("adduct", "first"),
    }
    if "sim_exp_h" in spec_df.columns:
        agg_spec["sim_exp_h"] = ("sim_exp_h", "mean")
    ans_agg = spec_df.groupby(["gate_mol_id", "group", "eval_setting"], as_index=False).agg(**agg_spec)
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
        out_rows.append({
            "gate_mol_id": gmid,
            "group": grp,
            "adduct": a["adduct"],
            "eval_setting": setting,
            "rival_set": rset,
            "n_rivals": int(ok_t.sum()),
            "ans_cos_term": float(a["cos_term"]),
            "ans_cos_full": float(a["cos_full"]),
            "mean_rival_cos_term": float(r_term[ok_t].mean()) if ok_t.any() else float("nan"),
            "mean_rival_cos_full": float(r_full[ok_f].mean()) if ok_f.any() else float("nan"),
            "rival_std_term": float(r_term[ok_t].std(ddof=0)) if ok_t.any() else float("nan"),
            "rival_std_full": float(r_full[ok_f].std(ddof=0)) if ok_f.any() else float("nan"),
            "sim_exp_h": float(a.get("sim_exp_h", float("nan"))),
            "win_rate_term": win_t,
            "mrr25_term": mrr_t,
            "win_rate_full": win_f,
            "mrr25_full": mrr_f,
        })
    return pd.DataFrame(out_rows)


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
        spec_neg_df = pd.read_parquet(gate_dir / "spectra_neg.parquet")
        rivals_idx_df = pd.read_parquet(gate_dir / "rivals_index.parquet")
        rivals_sl_df = pd.read_parquet(gate_dir / "rivals_shortlist.parquet")
        manifest = pd.read_parquet(gate_dir / "sim_manifest.parquet")
        parity_df = pd.read_parquet(gate_dir / "parity_sample.parquet")

        need_col = {"base_shift": "need_base_shift", "base_neg": "need_base_neg", "candidate": "need_candidate"}[args.mode]
        sub_manifest = manifest[manifest[need_col]].reset_index(drop=True)

        C.log(f"Running {len(sub_manifest):,} deduplicated simulations (mode={args.mode}, device={args.device}, batch={args.batch}, gpu_procs={args.gpu_procs})...")

        if args.mode == "base_shift":
            parity_quads = {
                (str(r["glacier_smiles"]), "[M+H]+", float(r["energy"]), str(r["instrument_baseline"]))
                for _, r in parity_df.iterrows()
            }
        elif args.mode == "base_neg":
            parity_quads = {
                (str(r["glacier_smiles"]), "[M-H]-", float(r["energy"]), str(r["instrument_baseline"]))
                for _, r in parity_df.iterrows()
            }
        else:
            parity_quads = {
                (str(r["glacier_smiles"]), str(r["adduct_candidate"]), float(r["energy"]), str(r["instrument_candidate"]))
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
                C.log(f"Host RAM {host_ram_gb:.1f} GiB < 24 GiB: clamping gpu_procs -> 1, workers -> {min(eff_workers, 2)}")
                eff_gpu_procs = 1
                eff_workers = min(eff_workers, 2)

        if eff_gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available() and len(sub_manifest) >= eff_gpu_procs * 2:
            sims, parity_f64, sim_timing = run_batched_simulations_multiprocess(
                args.ckpt, sub_manifest, args.device, args.batch, eff_workers, eff_gpu_procs, parity_quads, out_dir
            )
        else:
            net = load_checkpoint(args.ckpt, threads=args.threads if args.device == "cpu" else None, device=args.device)
            sims, parity_f64, sim_timing = run_batched_simulations(
                net, sub_manifest, args.device, args.batch, eff_workers, parity_quads=parity_quads
            )
        C.log(f"Simulation complete: {sim_timing}")

        # Save 200-molecule parity sample in exact float64
        p_rows = []
        for _, r in parity_df.iterrows():
            if args.mode == "base_shift":
                ad_p, inst_p = "[M+H]+", str(r["instrument_baseline"])
            elif args.mode == "base_neg":
                ad_p, inst_p = "[M-H]-", str(r["instrument_baseline"])
            else:
                ad_p, inst_p = str(r["adduct_candidate"]), str(r["instrument_candidate"])
            key = (str(r["glacier_smiles"]), ad_p, float(r["energy"]), inst_p)
            mz, it = parity_f64.get(key, (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)))
            p_rows.append({
                "gate_mol_id": str(r["gate_mol_id"]),
                "group": str(r["group"]),
                "glacier_smiles": str(r["glacier_smiles"]),
                "adduct": ad_p,
                "energy": float(r["energy"]),
                "instrument": inst_p,
                "mz": mz.astype(np.float64).tolist(),
                "intensity": it.astype(np.float64).tolist(),
            })
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(p_rows), preserve_index=False), out_dir / "parity_gpu.parquet", compression="zstd")

        # Save answer simulations + compute peak sparsity summary!
        ans_smis = set(mols_df["glacier_smiles"].dropna().tolist())
        ans_quads = sorted(
            {
                (str(s), str(a), float(e), str(i))
                for s, a, e, i in zip(sub_manifest["glacier_smiles"], sub_manifest["adduct"], sub_manifest["energy"], sub_manifest["instrument"])
                if str(s) in ans_smis
            }
        )
        ans_rows = []
        n1s, n5s, ehs = [], [], []
        for s, a, e, inst in ans_quads:
            mz, it = sims[(s, a, e, inst)]
            n1, n5, eh = C.sparsity_metrics(it)
            n1s.append(n1)
            n5s.append(n5)
            ehs.append(eh)
            ans_rows.append({
                "glacier_smiles": s,
                "adduct": a,
                "energy": e,
                "instrument": inst,
                "mz": mz.astype(np.float32).tolist(),
                "intensity": it.astype(np.float32).tolist(),
            })
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(ans_rows), preserve_index=False), out_dir / "answer_sims.parquet", compression="zstd")
        sparsity_summary = {
            "n_answer_sims": len(ans_rows),
            "mean_peaks_ge_1pct": round(float(np.mean(n1s)), 2) if n1s else None,
            "mean_peaks_ge_5pct": round(float(np.mean(n5s)), 2) if n5s else None,
            "mean_exp_entropy": round(float(np.mean(ehs)), 2) if ehs else None,
        }
        C.log(f"Answer simulation sparsity: {sparsity_summary}")

        # Score negative spectra & rivals
        C.log("Scoring Negative Gate spectra and rivals...")
        rivals_map: dict[str, dict[str, list[str]]] = {}
        for df_r in (rivals_idx_df, rivals_sl_df):
            if len(df_r) == 0:
                continue
            for gmid, rset, rgs in zip(df_r["gate_mol_id"], df_r["rival_set"], df_r["rival_glacier_smiles"]):
                rivals_map.setdefault(str(gmid), {}).setdefault(str(rset), []).append(str(rgs) if pd.notna(rgs) else "")

        gs_map = dict(zip(mols_df["gate_mol_id"], mols_df["glacier_smiles"]))
        spec_neg_df["glacier_smiles"] = spec_neg_df["gate_mol_id"].map(gs_map)

        global _G_SIMS, _G_RIVALS, _G_MODE
        _G_SIMS = sims
        _G_RIVALS = rivals_map
        _G_MODE = args.mode

        t_sc0 = time.time()
        records = spec_neg_df.to_dict("records")
        score_procs = max(1, min(args.score_workers, os.cpu_count() or 1))
        chunk = max(1, (len(records) + score_procs * 4 - 1) // (score_procs * 4))
        chunks = [records[i : i + chunk] for i in range(0, len(records), chunk)]

        spec_rows, rival_spec_rows = [], []
        if score_procs <= 1 or len(chunks) == 1:
            for ch in chunks:
                sr, rr = _score_neg_chunk(ch)
                spec_rows.extend(sr)
                rival_spec_rows.extend(rr)
        else:
            with get_context("fork").Pool(score_procs) as pool:
                for sr, rr in pool.imap(_score_neg_chunk, chunks, chunksize=1):
                    spec_rows.extend(sr)
                    rival_spec_rows.extend(rr)
        _G_SIMS = _G_RIVALS = None

        spec_df = pd.DataFrame(spec_rows)
        mol_sep_df = aggregate_molecule_separation(spec_df, pd.DataFrame(rival_spec_rows))

        pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), out_dir / "scores_spectra.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(mol_sep_df, preserve_index=False), out_dir / "scores_molecules.parquet", compression="zstd")

        rec = {
            "what": "Negative Gate batched GPU/CPU simulation and scoring output",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": args.mode,
            "checkpoint": str(args.ckpt),
            "checkpoint_sha256": C.sha256_file(args.ckpt),
            "simulation_timing": sim_timing,
            "sparsity_summary": sparsity_summary,
            "scoring_seconds": round(time.time() - t_sc0, 2),
            "total_seconds": round(time.time() - t0, 2),
            "rows": {
                "scores_spectra": int(len(spec_df)),
                "scores_molecules": int(len(mol_sep_df)),
                "parity_gpu": int(len(p_rows)),
            },
        }
        C.write_json(rec, out_dir / "sim_record.json")
        C.log(f"Saved Negative Gate scores -> {out_dir} in {rec['total_seconds']} s")


def cmd_parity_cpu(args) -> None:
    """Run local 200-molecule CPU parity check against Colab GPU output across all present negative adducts."""
    run_dir = Path(args.run_dir)
    gpu_df = pd.read_parquet(run_dir / "parity_gpu.parquet")
    net = load_checkpoint(args.ckpt, threads=args.threads, device="cpu")
    upper, nbins = float(net.upper_limit), int(net.num_bins)

    same_pos = 0
    max_inten_diff = 0.0
    cosines = []
    t0 = time.time()
    for _, r in gpu_df.iterrows():
        s = str(r["glacier_smiles"])
        ad = str(r["adduct"])
        e = float(r["energy"])
        inst = str(r["instrument"])
        res = net.predict_mol(s, e, ad, "cpu", instrument=inst)
        spec = res["spec"].detach().cpu().numpy().astype(np.float64)
        mz_c, it_c = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
        mz_c, it_c = strongest(mz_c, it_c)

        mz_g = np.asarray(r["mz"], dtype=np.float64)
        it_g = np.asarray(r["intensity"], dtype=np.float64)
        if len(mz_c) == len(mz_g) and np.allclose(mz_c, mz_g, rtol=0.0, atol=1e-5):
            same_pos += 1
            if len(it_c):
                max_inten_diff = max(max_inten_diff, float(np.abs(it_c - it_g).max()))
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
        "by_adduct": {k: int(v) for k, v in gpu_df["adduct"].value_counts().items()},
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
    s.add_argument("--mode", choices=("base_shift", "base_neg", "candidate"), required=True)
    s.add_argument("--gate", default=str(C.GATE_DIR))
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--score-workers", type=int, default=8)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--gpu-procs", type=int, default=2)

    p = sub.add_parser("parity_cpu")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--threads", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "simulate":
        cmd_simulate(args)
    else:
        cmd_parity_cpu(args)


if __name__ == "__main__":
    main()
