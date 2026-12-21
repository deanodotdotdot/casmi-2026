#!/usr/bin/env python3
"""Colab L4 GPU (and 0-CU local smoke) per-scan scorer for Wave 18 Class 2A Exp 4 (`up_to_16`).

Scores ALL 6 shipped neural channels per-scan on `up_to_16_spectra.parquet` across ALL 4 dev datasets
(is_dev04 == True, folds 0-4 ONLY, ZERO CASMI / external_check):
  1. `ens4` (4 individual checkpoints: A_ema, B_ema, sim67, final30B) -> `per_scan_ens4.parquet`
  2. `FLARE v1` + `FLARE v2` -> `per_scan_flare.parquet`
  3. `W13-C1 v2` (`per_candidate_formula=True, infer_missing_adduct=True`, per-scan `h2` & `h1_bce`) -> `per_scan_w13c1.parquet`
  4. `GLACIER v2` (pos `s3_arm3_v2.pt` + neg `s3_neg_v2.pt`, energy-matched `hybrid/cos/ent`) -> `per_scan_glacier_v2.parquet`
  5. `F7-AnaCross` (2-seed `anacross_seed1.pt` + `anacross_seed2.pt`, P3 blind check == 0.0) -> `anacross_up16_z.npz`

Every stage is independently resumable (checks existing output files before computing) and syncs
mid-run during Colab execution. Hard cumulative CU cap <= 5.0 CU (session `-s w18-c2a-full16`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_PACK_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_pack"
DEFAULT_OUT_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_scored"

CKPT_REL_PATHS: dict[str, str] = {
    "rk_A": "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "rk_B": "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "rk_sim67": "isomer_rank/ranker/sim67.pt",
    "rk_f30B": "isomer_rank/ranker/final30B.pt",
    "flare_v1": "flare/flare_v1_last.pt",
    "flare_v2": "flare/flare_v2_ema.pt",
    "w13c1": "w13c1_subformula_v2/w13c1_subformula_v2_last.pt",
    "glacier_pos": "glacier/s3_arm3_v2.pt",
    "glacier_neg": "glacier/s3_neg_v2.pt",
    "anacross_1": "orth_anacross/anacross_seed1.pt",
    "anacross_2": "orth_anacross/anacross_seed2.pt",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers (module-level for spawn pickling!)
# ---------------------------------------------------------------------------

def _worker_w13_fp_formula(smis: list[str]) -> list[tuple[bytes | None, str]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    from pipeline.subformula_ranker.scorer import _pack_fp5286

    RDLogger.DisableLog("rdApp.*")
    uncharger = rdMolStandardize.Uncharger()
    out: list[tuple[bytes | None, str]] = []
    for smi in smis:
        if not smi:
            out.append((None, ""))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((None, ""))
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        if "+" in form or "-" in form:
            try:
                u = uncharger.uncharge(mol)
                if u is not None:
                    form = rdMolDescriptors.CalcMolFormula(u)
            except Exception:
                pass
            form = re.sub(r"[+-]\d*$", "", form)
        fp_b = _pack_fp5286(compute_fp_5286(smi)).tobytes()
        out.append((fp_b, form))
    return out


def _worker_w13_tokenize(args: tuple[list[tuple[int, str, list[float], list[float], float, str, str, list[float]]], Any]) -> list[dict[str, Any]]:
    items, tok_cfg = args
    from pipeline.subformula_ranker.data import (
        UNKNOWN_ADDUCT_ID,
        encode_adduct_id,
        encode_energy_vec,
        encode_polarity_id,
    )
    from pipeline.subformula_ranker.scorer import parse_collision_energy
    from pipeline.subformula_ranker.tokenizer import infer_adduct_from_precursor, tokenize_spectrum

    out: list[dict[str, Any]] = []
    for _idx, form, mzs, its, pmz, adduct, pol_hint, ce_list in items:
        eff_add = adduct
        if encode_adduct_id(eff_add) == UNKNOWN_ADDUCT_ID:
            inf = infer_adduct_from_precursor(pmz, form, polarity=(pol_hint or None))
            if inf is not None:
                eff_add = inf
        tok = tokenize_spectrum(mzs, its, pmz, form, eff_add, cfg=tok_cfg)
        ce_v, stp_v = parse_collision_energy(ce_list if ce_list else None)
        out.append({
            "tok": tok,
            "add_id": encode_adduct_id(eff_add),
            "pol_id": encode_polarity_id(eff_add, pol_hint or None),
            "en_vec": encode_energy_vec(ce_v),
            "stp": stp_v,
        })
    return out


def _worker_glacier_sim_chunk(
    args: tuple[
        list[tuple[int, list[str], list[tuple[int, float, np.ndarray, np.ndarray, str, tuple, str | None, str | None]]]],
        dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]],
        dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]],
    ]
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute per-(scan, candidate) GLACIER v2 (cos, ent, hybrid) for a chunk of molecules."""
    mol_tasks, pos_sub, neg_sub = args
    from pipeline.isomer_rank import simulated as SIM

    out: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for off, smis, scan_specs in mol_tasks:
        k_m = len(smis)
        v_m = len(scan_specs)
        cos_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        ent_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        hyb_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        for si, (is_comp, cut, mmz, mw, fam, plan, neg_ad, neg_inst) in enumerate(scan_specs):
            if not is_comp:
                continue
            for ji, smi in enumerate(smis):
                if fam == "N":
                    ad_k = neg_ad or "[M-H]-"
                    in_k = neg_inst or "timsTOF"
                    if len(plan) == 1:
                        ev = plan[0][0]
                        smz, sit = neg_sub[(ad_k, ev, in_k)].get(smi, (np.zeros(0), np.zeros(0)))
                    else:
                        mk = (smi, "N", ad_k, in_k, plan)
                        if mk not in merged_cache:
                            parts = [
                                (*neg_sub[(ad_k, ev, in_k)].get(smi, (np.zeros(0), np.zeros(0))), wt)
                                for ev, wt in plan
                            ]
                            merged_cache[mk] = SIM.merge_energy_spectra(parts)
                        smz, sit = merged_cache[mk]
                else:
                    if len(plan) == 1:
                        ev = plan[0][0]
                        smz, sit = pos_sub[("[M+H]+", ev, "timsTOF")].get(smi, (np.zeros(0), np.zeros(0)))
                    else:
                        mk = (smi, "H", plan)
                        if mk not in merged_cache:
                            parts = [
                                (*pos_sub[("[M+H]+", ev, "timsTOF")].get(smi, (np.zeros(0), np.zeros(0))), wt)
                                for ev, wt in plan
                            ]
                            merged_cache[mk] = SIM.merge_energy_spectra(parts)
                        smz, sit = merged_cache[mk]
                c_v = SIM.cosine(cut, mmz, mw, smz, sit)
                e_v = SIM.entropy_similarity(cut, mmz, mw, smz, sit)
                cos_mat[si, ji] = np.float32(c_v)
                ent_mat[si, ji] = np.float32(e_v)
                hyb_mat[si, ji] = np.float32(0.5 * c_v + 0.5 * e_v)
        out.append((off, cos_mat.ravel(), ent_mat.ravel(), hyb_mat.ravel()))
    return out


# ---------------------------------------------------------------------------
# Core GPU / CPU Per-Scan Scorer (runs remotely on Colab L4 or locally on smoke)
# ---------------------------------------------------------------------------

def build_pair_layout(
    sl_df: pd.DataFrame,
    scans_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build deterministic flat pair index aligned across all channels: off + si * K_m + ji."""
    sl_df = sl_df.sort_values(["mol_idx", "cand_row_idx"], kind="mergesort").reset_index(drop=True)
    scans_df = scans_df.sort_values(["mol_idx", "scan_idx"], kind="mergesort").reset_index(drop=True)

    cand_by_mol: dict[int, np.ndarray] = {}
    smis_by_mol: dict[int, list[str]] = {}
    for mi, g in sl_df.groupby("mol_idx", sort=True):
        cand_by_mol[int(mi)] = g["cand_row_idx"].to_numpy(dtype=np.int32)
        smis_by_mol[int(mi)] = g["smiles"].fillna("").astype(str).tolist()

    scans_by_mol: dict[int, np.ndarray] = {}
    for mi, g in scans_df.groupby("mol_idx", sort=True):
        scans_by_mol[int(mi)] = g["scan_global_id"].to_numpy(dtype=np.int32)

    active_mols = sorted(set(cand_by_mol.keys()) & set(scans_by_mol.keys()))
    mol_offset: dict[int, int] = {}
    pair_cand_parts: list[np.ndarray] = []
    pair_scan_parts: list[np.ndarray] = []
    cur = 0
    for mi in active_mols:
        c_arr = cand_by_mol[mi]
        s_arr = scans_by_mol[mi]
        k_m, v_m = len(c_arr), len(s_arr)
        mol_offset[mi] = cur
        pair_scan_parts.append(np.repeat(s_arr, k_m))
        pair_cand_parts.append(np.tile(c_arr, v_m))
        cur += v_m * k_m

    pair_cand = np.concatenate(pair_cand_parts) if pair_cand_parts else np.zeros(0, dtype=np.int32)
    pair_scan = np.concatenate(pair_scan_parts) if pair_scan_parts else np.zeros(0, dtype=np.int32)

    uniq_smis = sorted(set(sl_df["smiles"].fillna("").astype(str).tolist()))
    smi_to_uid = {s: i for i, s in enumerate(uniq_smis)}
    uids_by_mol = {
        mi: np.array([smi_to_uid[s] for s in smis_by_mol[mi]], dtype=np.int32)
        for mi in active_mols
    }

    return {
        "sl_df": sl_df,
        "scans_df": scans_df,
        "active_mols": active_mols,
        "cand_by_mol": cand_by_mol,
        "smis_by_mol": smis_by_mol,
        "uids_by_mol": uids_by_mol,
        "scans_by_mol": scans_by_mol,
        "mol_offset": mol_offset,
        "n_pairs": int(cur),
        "pair_cand": pair_cand,
        "pair_scan": pair_scan,
        "uniq_smis": uniq_smis,
        "smi_to_uid": smi_to_uid,
    }


def score_stage_ens4(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
) -> dict[str, Any]:
    out_p = out_dir / "per_scan_ens4.parquet"
    if out_p.is_file():
        log(f"[Stage 1 ens4] Found existing {out_p.name}, skipping.")
        return {"skipped": True, "path": str(out_p)}

    t0 = time.time()
    from pipeline.isomer_rank import contrastive, fingerprint

    scans_df = layout["scans_df"]
    sgid_to_pos = {int(g): i for i, g in enumerate(scans_df["scan_global_id"].to_numpy())}
    mzs = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_mzs"]]
    its = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_normalized_intensities"]]
    precs = scans_df["precursor_mz"].to_numpy(dtype=np.float64).tolist()
    adducts = scans_df["adduct"].astype(str).tolist()
    insts = [x if x else None for x in scans_df["instrument_type"].astype(str).tolist()]
    energies = [list(x) if len(x) else None for x in scans_df["collision_energy_ev"]]

    uniq_smis = layout["uniq_smis"]
    log(f"[Stage 1 ens4] Fingerprinting {len(uniq_smis):,} unique SMILES across {n_cpu} CPUs...")
    t_fp = time.time()
    fps = fingerprint.fingerprints(uniq_smis, processes=n_cpu, strip_stereo=False)
    log(f"[Stage 1 ens4] Fingerprints done in {time.time() - t_fp:.1f}s (valid={int(fps.ok.sum()):,}/{len(uniq_smis):,})")

    n_pairs = layout["n_pairs"]
    cols_out: dict[str, np.ndarray] = {}
    for key in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
        tc = time.time()
        rk = contrastive.Ranker(ckpt_map[key], threads=n_cpu, device=device, log=log)
        q = np.asarray(rk.embed_spectra(mzs, its, precs, adducts, insts, energies, batch_size=256), dtype=np.float32)
        q_ok = np.isfinite(q).all(axis=1)
        q[~q_ok] = np.nan

        emb = np.empty((len(uniq_smis), rk.model.spectrum_encoder.d_model), dtype=np.float32)
        blk = 16384
        for s0 in range(0, len(uniq_smis), blk):
            s1 = min(s0 + blk, len(uniq_smis))
            emb[s0:s1] = rk.embed_dense(fps.dense(s0, s1), batch_size=4096)
        emb[~fps.ok] = np.nan

        arr = np.full(n_pairs, np.nan, dtype=np.float32)
        for mi in layout["active_mols"]:
            off = layout["mol_offset"][mi]
            s_pos = np.array([sgid_to_pos[int(g)] for g in layout["scans_by_mol"][mi]], dtype=np.int64)
            u_ids = layout["uids_by_mol"][mi]
            mat = q[s_pos] @ emb[u_ids].T
            arr[off : off + mat.size] = mat.ravel()
        cols_out[key] = arr
        del rk, q, emb
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"[Stage 1 ens4] {key} done in {time.time() - tc:.1f}s (finite={int(np.isfinite(arr).sum()):,}/{n_pairs:,})")

    pd.DataFrame(cols_out).to_parquet(out_p, index=False, compression="zstd")
    del fps, cols_out
    gc.collect()
    dt = round(time.time() - t0, 1)
    log(f"[Stage 1 ens4] Saved {out_p.name} ({out_p.stat().st_size / 1e6:.2f} MB) in {dt}s")
    return {"seconds": dt, "path": str(out_p), "bytes": int(out_p.stat().st_size)}


def _encode_compact_graphs_to_host(
    model,
    graphs: list[dict[str, Any] | None],
    valid_sorted: list[int],
    d_model: int,
    device: torch.device,
    mol_batch_size: int = 256,
    *,
    is_w13c1: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode compact graphs once on GPU -> packed fp16 atom_tokens + offsets + fp32 global_vecs."""
    from pipeline.amp_utils import amp_context
    from pipeline.flare.graph_data import collate_compact_graphs, move_graph_batch

    n_u = len(graphs)
    n_atoms_arr = np.zeros(n_u, dtype=np.int32)
    for uid in valid_sorted:
        g = graphs[uid]
        assert g is not None
        n_atoms_arr[uid] = int(g["num_atoms"])
    atom_off = np.zeros(n_u + 1, dtype=np.int64)
    np.cumsum(n_atoms_arr, out=atom_off[1:])
    total_atoms = int(atom_off[-1])
    atom_buf: np.ndarray | None = None
    glob_buf: np.ndarray | None = None
    ok_mask = np.zeros(n_u, dtype=bool)
    out_dim = int(d_model)

    with torch.inference_mode(), amp_context(device, use_amp=(device.type == "cuda")):
        for i in range(0, len(valid_sorted), mol_batch_size):
            b_uids = valid_sorted[i : i + mol_batch_size]
            gb = move_graph_batch(collate_compact_graphs([graphs[u] for u in b_uids]), device)
            enc = model.encode_molecules(gb)
            at_np = enc["atom_tokens"].detach().to(dtype=torch.float16).cpu().numpy()
            gv_np = enc["global_vec"].detach().to(dtype=torch.float32).cpu().numpy()
            if atom_buf is None:
                out_dim = int(at_np.shape[-1])
                atom_buf = np.zeros((total_atoms, out_dim), dtype=np.float16)
                glob_buf = np.full((n_u, out_dim), np.nan, dtype=np.float32)
            assert glob_buf is not None
            for j, uid in enumerate(b_uids):
                na = int(n_atoms_arr[uid])
                a0 = int(atom_off[uid])
                atom_buf[a0 : a0 + na] = at_np[j, :na]
                glob_buf[uid] = gv_np[j]
                ok_mask[uid] = True
    if atom_buf is None:
        atom_buf = np.zeros((total_atoms, out_dim), dtype=np.float16)
        glob_buf = np.full((n_u, out_dim), np.nan, dtype=np.float32)
    assert glob_buf is not None
    return atom_buf, atom_off, glob_buf, ok_mask


def score_stage_flare_and_w13c1(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
    mol_chunk_size: int = 400,
) -> dict[str, Any]:
    """Memory-bounded (< 3.5 GB host RAM, safe on 12 GB Colab T4 AND 53 GB L4!) chunked scorer
    sharing compact graph featurization once per chunk across FLARE v1, FLARE v2, and W13-C1 v2."""
    out_fl = out_dir / "per_scan_flare.parquet"
    out_w13 = out_dir / "per_scan_w13c1.parquet"
    need_fl = not out_fl.is_file()
    need_w13 = not out_w13.is_file()
    if (not need_fl) and (not need_w13):
        log(f"[Stage 2+3 FLARE/W13C1] Found existing {out_fl.name} & {out_w13.name}, skipping.")
        return {"skipped": True}

    t0 = time.time()
    from pipeline.flare.model import FlareMaxSimModel, score_candidates as flare_score_candidates
    from pipeline.flare.scorer import _move_spec_batch, featurize_unique_smiles
    from pipeline.isomer_rank.featurise import query_batch
    from pipeline.subformula_ranker.model import SubformulaRankerModel, score_candidates as w13_score_candidates
    from pipeline.subformula_ranker.scorer import _SPEC_ARRAY_KEYS, _unpack_fp5286

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    scans_df = layout["scans_df"]
    sgid_to_pos = {int(g): i for i, g in enumerate(scans_df["scan_global_id"].to_numpy())}
    n_pairs = layout["n_pairs"]
    active_mols = layout["active_mols"]
    mol_chunks = [active_mols[i : i + mol_chunk_size] for i in range(0, len(active_mols), mol_chunk_size)]

    # Pre-load models (on CPU between chunks -> <1.5 GB VRAM peak) and pre-encode all FLARE spectra once (~60 MB RAM)
    fl_models: dict[str, tuple[Any, float, float, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    fl_cols: dict[str, np.ndarray] = {}
    if need_fl:
        mzs = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_mzs"]]
        its = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_normalized_intensities"]]
        precs = scans_df["precursor_mz"].to_numpy(dtype=np.float64).tolist()
        adducts = scans_df["adduct"].astype(str).tolist()
        insts = [x if x else None for x in scans_df["instrument_type"].astype(str).tolist()]
        energies = [list(x) if len(x) else None for x in scans_df["collision_energy_ev"]]
        for key in ("flare_v1", "flare_v2"):
            tc = time.time()
            model, rec = FlareMaxSimModel.load(ckpt_map[key], device=dev)
            model.eval()
            model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True, compile_dreams=False, compile_graphormer=False)
            scalars = model.scorer.scalar_values()
            alpha, gamma = float(scalars["alpha"]), float(scalars["gamma"])
            itf = str(rec.get("intensity_transform", "linear"))
            d_int = int(model.spec_encoder.d_int)
            parts = []
            with torch.inference_mode():
                for i in range(0, len(mzs), 256):
                    sl = slice(i, i + 256)
                    qb = query_batch(mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl], intensity_transform=itf)
                    so = model.encode_spectra(_move_spec_batch(qb, dev))
                    parts.append({k: v.detach().cpu() for k, v in so.items()})
            max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
            pt = torch.zeros((len(mzs), max_p, d_int), dtype=torch.float32)
            pm = torch.zeros((len(mzs), max_p), dtype=torch.bool)
            pw = torch.zeros((len(mzs), max_p), dtype=torch.float32)
            pg = torch.zeros((len(mzs), d_int), dtype=torch.float32)
            c_i = 0
            for p in parts:
                b, np_c, _ = p["peak_tokens"].shape
                pt[c_i : c_i + b, :np_c] = p["peak_tokens"]
                pm[c_i : c_i + b, :np_c] = p["peak_mask"]
                pw[c_i : c_i + b, :np_c] = p["peak_weights"]
                pg[c_i : c_i + b] = p["global_vec"]
                c_i += b
            del parts
            model.to("cpu")
            fl_models[key] = (model, alpha, gamma, d_int, pt, pm, pw, pg)
            fl_cols[key] = np.full(n_pairs, np.nan, dtype=np.float32)
            log(f"[Stage 2+3] Pre-encoded {len(mzs):,} spectra for {key} in {time.time() - tc:.1f}s")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    w13_model = None
    w13_h2_arr = np.full(n_pairs, np.nan, dtype=np.float32) if need_w13 else None
    w13_h1_arr = np.full(n_pairs, np.nan, dtype=np.float32) if need_w13 else None
    scan_rows_lookup: dict[int, tuple] = {}
    if need_w13:
        w13_model, _meta = SubformulaRankerModel.load(ckpt_map["w13c1"], device="cpu")
        w13_model.eval()
        scan_rows_lookup = {
            int(r.scan_global_id): (
                list(r.ms2_mzs),
                list(r.ms2_normalized_intensities),
                float(r.precursor_mz),
                str(r.adduct),
                str(r.ionization_mode),
                list(r.collision_energy_ev),
            )
            for r in scans_df.itertuples(index=False)
        }

    # Process molecules in memory-safe chunks (~400 mols / ~32k unique SMILES per chunk -> < 3.5 GB peak RAM!)
    for ci_idx, m_chunk in enumerate(mol_chunks, 1):
        t_ch = time.time()
        chunk_smis = sorted({s for mi in m_chunk for s in layout["smis_by_mol"][mi]})
        csmi_to_lid = {s: i for i, s in enumerate(chunk_smis)}
        lids_by_mol = {mi: np.array([csmi_to_lid[s] for s in layout["smis_by_mol"][mi]], dtype=np.int32) for mi in m_chunk}

        graphs = featurize_unique_smiles(chunk_smis, processes=n_cpu, strip_stereo=False)
        valid_sorted = sorted([i for i, g in enumerate(graphs) if g is not None], key=lambda i: int(graphs[i]["num_atoms"]))
        log(f"[Stage 2+3 chunk {ci_idx}/{len(mol_chunks)}] {len(m_chunk)} mols, {len(chunk_smis):,} uniq SMILES ({len(valid_sorted):,} valid)")

        # FLARE v1 + FLARE v2 on this chunk
        if need_fl:
            for key in ("flare_v1", "flare_v2"):
                model, alpha, gamma, d_int, pt, pm, pw, pg = fl_models[key]
                model.to(dev)
                atom_buf, atom_off, glob_buf, ok_mask = _encode_compact_graphs_to_host(
                    model, graphs, valid_sorted, d_int, dev, mol_batch_size=192
                )
                model.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                arr = fl_cols[key]
                with torch.inference_mode():
                    for mi in m_chunk:
                        off = layout["mol_offset"][mi]
                        l_ids = lids_by_mol[mi]
                        k_m = len(l_ids)
                        s_pos = np.array([sgid_to_pos[int(g)] for g in layout["scans_by_mol"][mi]], dtype=np.int64)
                        v_m = len(s_pos)
                        ok_local = np.flatnonzero(ok_mask[l_ids])
                        if len(ok_local) == 0:
                            continue
                        ok_lids = l_ids[ok_local]
                        max_na = int(np.max(atom_off[ok_lids + 1] - atom_off[ok_lids]))
                        a_t = np.zeros((len(ok_lids), max_na, d_int), dtype=np.float32)
                        a_m = np.zeros((len(ok_lids), max_na), dtype=bool)
                        for j, lid in enumerate(ok_lids):
                            a0, a1 = int(atom_off[lid]), int(atom_off[lid + 1])
                            na = a1 - a0
                            a_t[j, :na] = atom_buf[a0:a1]
                            a_m[j, :na] = True
                        a_g = glob_buf[ok_lids]
                        pm_u = pm[s_pos]
                        col_any = pm_u.any(dim=0)
                        last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                        sc = flare_score_candidates(
                            pt[s_pos, :last_p].to(dev),
                            pm_u[:, :last_p].to(dev),
                            pw[s_pos, :last_p].to(dev),
                            pg[s_pos].to(dev),
                            torch.from_numpy(a_t).to(dev),
                            torch.from_numpy(a_m).to(dev),
                            torch.from_numpy(a_g).to(dev),
                            alpha=alpha,
                            gamma=gamma,
                        )["score"].detach().cpu().numpy().astype(np.float32)
                        mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
                        mat[:, ok_local] = sc
                        arr[off : off + v_m * k_m] = mat.ravel()
                del atom_buf, atom_off, glob_buf
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        # W13-C1 v2 on this chunk
        if need_w13:
            assert w13_model is not None and w13_h2_arr is not None and w13_h1_arr is not None
            chunk_sz = max(256, (len(chunk_smis) + n_cpu * 4 - 1) // (n_cpu * 4))
            smi_chunks = [chunk_smis[i : i + chunk_sz] for i in range(0, len(chunk_smis), chunk_sz)]
            if n_cpu > 1 and len(smi_chunks) > 1:
                with mp.get_context("spawn").Pool(n_cpu) as pool:
                    fp_form_parts = pool.map(_worker_w13_fp_formula, smi_chunks)
            else:
                fp_form_parts = [_worker_w13_fp_formula(c) for c in smi_chunks]
            fp_packed = np.zeros((len(chunk_smis), 661), dtype=np.uint8)
            fp_ok = np.zeros(len(chunk_smis), dtype=bool)
            smi_forms: list[str] = []
            idx_c = 0
            for part in fp_form_parts:
                for fpb, fm in part:
                    smi_forms.append(fm)
                    if fpb is not None:
                        fp_packed[idx_c] = np.frombuffer(fpb, dtype=np.uint8)
                        fp_ok[idx_c] = True
                    idx_c += 1
            del fp_form_parts

            w13_model.to(dev)
            tok_cfg = w13_model.tokenizer_cfg
            alpha = float(w13_model.scorer.alpha.item())
            gamma = float(w13_model.scorer.gamma.item())
            d_w13 = int(getattr(w13_model.cfg, "d_int", w13_model.cfg.d_model))
            atom_buf, atom_off, glob_buf, ok_mask = _encode_compact_graphs_to_host(
                w13_model, graphs, valid_sorted, d_w13, dev, mol_batch_size=192, is_w13c1=True
            )
            d_w13 = int(atom_buf.shape[-1])
            ok_both = ok_mask & fp_ok

            mol_groups: dict[int, dict[str, list[int]]] = {}
            tok_items: list[tuple] = []
            pair_slices: list[tuple[tuple[int, str], int, int]] = []
            for mi in m_chunk:
                l_ids = lids_by_mol[mi]
                sgids = layout["scans_by_mol"][mi]
                groups: dict[str, list[int]] = {}
                for ji, lid in enumerate(l_ids.tolist()):
                    if not ok_both[lid]:
                        continue
                    groups.setdefault(smi_forms[lid], []).append(ji)
                mol_groups[mi] = groups
                for fm in groups:
                    s0 = len(tok_items)
                    for g in sgids.tolist():
                        mzs_g, its_g, pmz_g, add_g, pol_g, ce_g = scan_rows_lookup[g]
                        tok_items.append((len(tok_items), fm, mzs_g, its_g, pmz_g, add_g, pol_g, ce_g))
                    pair_slices.append(((mi, fm), s0, len(tok_items)))

            tk_chunk = max(128, (len(tok_items) + n_cpu * 4 - 1) // (n_cpu * 4))
            tk_tasks = [(tok_items[i : i + tk_chunk], tok_cfg) for i in range(0, len(tok_items), tk_chunk)]
            if n_cpu > 1 and len(tk_tasks) > 1:
                with mp.get_context("spawn").Pool(n_cpu) as pool:
                    tk_parts = pool.map(_worker_w13_tokenize, tk_tasks)
            else:
                tk_parts = [_worker_w13_tokenize(t) for t in tk_tasks]
            flat_enc_inputs = [x for part in tk_parts for x in part]
            del tk_parts, tok_items

            def _flush_w13(chunk_ps: list[tuple[tuple[int, str], int, int]]) -> None:
                if not chunk_ps:
                    return
                i0, i1 = chunk_ps[0][1], chunk_ps[-1][2]
                pt_l, pm_l, pw_l, gv_l, fp_l = [], [], [], [], []
                with torch.inference_mode():
                    for a in range(i0, i1, 256):
                        b = min(a + 256, i1)
                        sl_in = flat_enc_inputs[a:b]
                        sb: dict[str, torch.Tensor] = {
                            k: torch.from_numpy(np.stack([x["tok"][k] for x in sl_in], axis=0)).to(dev, non_blocking=True)
                            for k in _SPEC_ARRAY_KEYS
                        }
                        sb["precursor_mz"] = torch.tensor([float(x["tok"]["precursor_mz"]) for x in sl_in], dtype=torch.float32, device=dev)
                        sb["adduct_id"] = torch.tensor([x["add_id"] for x in sl_in], dtype=torch.long, device=dev)
                        sb["polarity_id"] = torch.tensor([x["pol_id"] for x in sl_in], dtype=torch.long, device=dev)
                        sb["energy_vec"] = torch.from_numpy(np.stack([x["en_vec"] for x in sl_in], axis=0)).to(dev, non_blocking=True)
                        sb["is_stepped_ce"] = torch.tensor([x["stp"] for x in sl_in], dtype=torch.long, device=dev)
                        enc = w13_model.encode_spectra(sb)
                        pt_l.append(enc["peak_tokens"].detach().float())
                        pm_l.append(enc["peak_mask"].detach())
                        pw_l.append(enc["peak_weights"].detach().float())
                        gv_l.append(enc["global_vec"].detach().float())
                        fp_l.append(enc["fp_logits"].detach().float())
                    pt_c, pm_c, pw_c, gv_c, fp_c = torch.cat(pt_l, 0), torch.cat(pm_l, 0), torch.cat(pw_l, 0), torch.cat(gv_l, 0), torch.cat(fp_l, 0)
                    for (mi, fm), s0, s1 in chunk_ps:
                        loc0, loc1 = s0 - i0, s1 - i0
                        v_m = loc1 - loc0
                        jis = mol_groups[mi][fm]
                        l_ids_m = lids_by_mol[mi]
                        k_m = len(l_ids_m)
                        off = layout["mol_offset"][mi]
                        grp_lids = np.array([l_ids_m[j] for j in jis], dtype=np.int32)
                        n_g = len(grp_lids)
                        y_c = torch.from_numpy(_unpack_fp5286(fp_packed[grp_lids])).to(dev)
                        h1_mat = (fp_c[loc0:loc1] @ y_c.T).cpu().numpy().astype(np.float32)
                        max_na = int(np.max(atom_off[grp_lids + 1] - atom_off[grp_lids]))
                        a_t = np.zeros((n_g, max_na, d_w13), dtype=np.float32)
                        a_m = np.zeros((n_g, max_na), dtype=bool)
                        for jj, lid in enumerate(grp_lids):
                            a0, a1 = int(atom_off[lid]), int(atom_off[lid + 1])
                            na = a1 - a0
                            a_t[jj, :na] = atom_buf[a0:a1]
                            a_m[jj, :na] = True
                        h2_mat = w13_score_candidates(
                            pt_c[loc0:loc1], pm_c[loc0:loc1], pw_c[loc0:loc1], gv_c[loc0:loc1],
                            torch.from_numpy(a_t).to(dev), torch.from_numpy(a_m).to(dev),
                            torch.from_numpy(glob_buf[grp_lids]).to(dev), alpha=alpha, gamma=gamma,
                        )["score"].detach().cpu().numpy().astype(np.float32)
                        jis_arr = np.asarray(jis, dtype=np.int64)
                        for si in range(v_m):
                            bp = off + si * k_m
                            w13_h2_arr[bp + jis_arr] = h2_mat[si]
                            w13_h1_arr[bp + jis_arr] = h1_mat[si]

            batch_ps: list[tuple[tuple[int, str], int, int]] = []
            cur_s = 0
            for ps in pair_slices:
                ns = ps[2] - ps[1]
                if batch_ps and cur_s + ns > 2048:
                    _flush_w13(batch_ps)
                    batch_ps, cur_s = [], 0
                batch_ps.append(ps)
                cur_s += ns
            _flush_w13(batch_ps)
            w13_model.to("cpu")
            del atom_buf, atom_off, glob_buf, fp_packed, flat_enc_inputs
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        del graphs
        gc.collect()
        log(f"[Stage 2+3 chunk {ci_idx}/{len(mol_chunks)}] DONE in {time.time() - t_ch:.1f}s")

    res_info: dict[str, Any] = {}
    if need_fl:
        pd.DataFrame(fl_cols).to_parquet(out_fl, index=False, compression="zstd")
        res_info["flare"] = {"bytes": int(out_fl.stat().st_size)}
        log(f"[Stage 2 FLARE] Saved {out_fl.name} ({out_fl.stat().st_size / 1e6:.2f} MB)")
        del fl_cols, fl_models
    if need_w13:
        assert w13_h2_arr is not None and w13_h1_arr is not None
        pd.DataFrame({"w13_h2": w13_h2_arr, "w13_h1": w13_h1_arr}).to_parquet(out_w13, index=False, compression="zstd")
        res_info["w13c1"] = {"bytes": int(out_w13.stat().st_size)}
        log(f"[Stage 3 W13-C1] Saved {out_w13.name} ({out_w13.stat().st_size / 1e6:.2f} MB)")
        del w13_model, w13_h2_arr, w13_h1_arr
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    res_info["total_seconds"] = round(time.time() - t0, 1)
    return res_info


def score_stage_glacier_v2(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
    mol_chunk_size: int = 500,
) -> dict[str, Any]:
    out_p = out_dir / "per_scan_glacier_v2.parquet"
    if out_p.is_file():
        log(f"[Stage 4 GLACIER v2] Found existing {out_p.name}, skipping.")
        return {"skipped": True, "path": str(out_p)}

    t0 = time.time()
    from pipeline.isomer_rank import simulated as SIM

    scans_df = layout["scans_df"]
    scan_meta_by_gid: dict[int, tuple[int, float, np.ndarray, np.ndarray, str, tuple, str | None, str | None]] = {}
    for r in scans_df.itertuples(index=False):
        ad = str(r.adduct)
        pmz = float(r.precursor_mz)
        mz_a = np.asarray(r.ms2_mzs, dtype=np.float64)
        it_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ce_v = list(r.collision_energy_ev) if len(r.collision_energy_ev) else None
        c = SIM.comparable(mz_a, it_a, pmz, ad)
        if c is None:
            scan_meta_by_gid[int(r.scan_global_id)] = (0, 0.0, np.zeros(0), np.zeros(0), "", (), None, None)
            continue
        fam = SIM.FAMILY[ad]
        if fam == "H":
            plan = SIM.resolve_energy_plan(ce_v, null_policy="merge204060", merge_mode="bpi")
            scan_meta_by_gid[int(r.scan_global_id)] = (1, c[0], c[1], c[2], "H", plan, None, None)
        else:
            plan = SIM.resolve_energy_plan(ce_v, null_policy="35ev", merge_mode="bpi")
            scan_meta_by_gid[int(r.scan_global_id)] = (1, c[0], c[1], c[2], "N", plan, ad, "timsTOF")

    g2_cos = np.full(layout["n_pairs"], np.nan, dtype=np.float32)
    g2_ent = np.full(layout["n_pairs"], np.nan, dtype=np.float32)
    g2_hyb = np.full(layout["n_pairs"], np.nan, dtype=np.float32)

    mols_all = layout["active_mols"]
    mol_chunks = [mols_all[i : i + mol_chunk_size] for i in range(0, len(mols_all), mol_chunk_size)]
    tot_pos_jobs = 0
    tot_neg_jobs = 0
    for ci_idx, m_chunk in enumerate(mol_chunks, 1):
        t_ch = time.time()
        pos_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)
        neg_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)
        for mi in m_chunk:
            smis = layout["smis_by_mol"][mi]
            for g in layout["scans_by_mol"][mi].tolist():
                is_comp, _, _, _, fam, plan, neg_ad, neg_inst = scan_meta_by_gid[g]
                if not is_comp:
                    continue
                if fam == "H":
                    for ev, _ in plan:
                        pos_need[("[M+H]+", float(ev), "timsTOF")].update(smis)
                else:
                    for ev, _ in plan:
                        neg_need[(neg_ad or "[M-H]-", float(ev), neg_inst or "timsTOF")].update(smis)

        pos_jobs = {k: sorted(v) for k, v in pos_need.items() if v}
        neg_jobs = {k: sorted(v) for k, v in neg_need.items() if v}
        np_j = sum(len(v) for v in pos_jobs.values())
        nn_j = sum(len(v) for v in neg_jobs.values())
        tot_pos_jobs += np_j
        tot_neg_jobs += nn_j
        log(f"[Stage 4 GLACIER v2 chunk {ci_idx}/{len(mol_chunks)}] {len(m_chunk)} mols: POS={np_j:,} jobs, NEG={nn_j:,} jobs...")
        g_bs = 128 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else 48
        pos_sims = SIM.simulate_missing_multi(pos_jobs, ckpt_map["glacier_pos"], None, device=device, batch_size=g_bs, log=log)[0] if pos_jobs else {}
        neg_sims = SIM.simulate_missing_multi(neg_jobs, ckpt_map["glacier_neg"], None, device=device, batch_size=g_bs, log=log)[0] if neg_jobs else {}

        sub_sz = max(16, (len(m_chunk) + n_cpu * 2 - 1) // (n_cpu * 2))
        tasks = []
        for i in range(0, len(m_chunk), sub_sz):
            mc = m_chunk[i : i + sub_sz]
            mol_items = []
            need_p: dict[tuple[str, float, str], set[str]] = defaultdict(set)
            need_n: dict[tuple[str, float, str], set[str]] = defaultdict(set)
            for mi in mc:
                smis = layout["smis_by_mol"][mi]
                s_specs = [scan_meta_by_gid[int(g)] for g in layout["scans_by_mol"][mi]]
                mol_items.append((layout["mol_offset"][mi], smis, s_specs))
                for is_comp, _, _, _, fam, plan, neg_ad, neg_inst in s_specs:
                    if not is_comp:
                        continue
                    if fam == "H":
                        for ev, _ in plan:
                            need_p[("[M+H]+", float(ev), "timsTOF")].update(smis)
                    else:
                        for ev, _ in plan:
                            need_n[(neg_ad or "[M-H]-", float(ev), neg_inst or "timsTOF")].update(smis)
            p_sub = {k: {s: pos_sims[k][s] for s in ss if s in pos_sims.get(k, {})} for k, ss in need_p.items()}
            n_sub = {k: {s: neg_sims[k][s] for s in ss if s in neg_sims.get(k, {})} for k, ss in need_n.items()}
            tasks.append((mol_items, p_sub, n_sub))

        if n_cpu > 1 and len(tasks) > 1:
            with mp.get_context("spawn").Pool(n_cpu) as pool:
                for part in pool.imap(_worker_glacier_sim_chunk, tasks, chunksize=1):
                    for off, cv, ev, hv in part:
                        g2_cos[off : off + len(cv)] = cv
                        g2_ent[off : off + len(ev)] = ev
                        g2_hyb[off : off + len(hv)] = hv
        else:
            for t in tasks:
                for off, cv, ev, hv in _worker_glacier_sim_chunk(t):
                    g2_cos[off : off + len(cv)] = cv
                    g2_ent[off : off + len(ev)] = ev
                    g2_hyb[off : off + len(hv)] = hv

        del pos_sims, neg_sims, tasks
        gc.collect()
        log(f"[Stage 4 GLACIER v2 chunk {ci_idx}/{len(mol_chunks)}] DONE in {time.time() - t_ch:.1f}s")

    pd.DataFrame({"g2_hybrid": g2_hyb, "g2_cos": g2_cos, "g2_ent": g2_ent}).to_parquet(out_p, index=False, compression="zstd")
    del g2_cos, g2_ent, g2_hyb
    gc.collect()
    dt = round(time.time() - t0, 1)
    log(f"[Stage 4 GLACIER v2] Saved {out_p.name} ({out_p.stat().st_size / 1e6:.2f} MB) in {dt}s")
    return {"seconds": dt, "tot_pos_jobs": tot_pos_jobs, "tot_neg_jobs": tot_neg_jobs, "bytes": int(out_p.stat().st_size)}


def score_stage_anacross(
    pack_dir: Path,
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    out_z = out_dir / "anacross_up16_z.npz"
    bpath = pack_dir / "anacross_up16.npz"
    if not bpath.is_file():
        log(f"[Stage 5 F7-AnaCross] Bundle {bpath} absent, skipping.")
        return {"skipped": True, "reason": "no_bundle"}
    if out_z.is_file():
        log(f"[Stage 5 F7-AnaCross] Found existing {out_z.name}, skipping.")
        return {"skipped": True, "path": str(out_z)}

    t0 = time.time()
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC

    dev = torch.device(device)
    ident = SC.bundle_identity(bpath)
    st, uq, uc, ju, _extra = SC.load_bundle(bpath)
    log(f"[Stage 5 F7-AnaCross] Loaded bundle: units={len(uq):,}, jobs={len(ju):,}, digest={ident['bundle_digest'][:12]}...")

    zs = []
    blind_maxes = []
    # On T4 (FP16, no BF16), allow built-in <=1e-3 E2E parity-gated AMP; on L4/A100 use FP32+TF32 (`use_amp=False`)
    want_f7_amp = bool(dev.type == "cuda" and not torch.cuda.is_bf16_supported())
    for ci, key in enumerate(("anacross_1", "anacross_2")):
        tc = time.time()
        model = SC.load_model(ckpt_map[key], dev)
        z = PS._score_bundle_accel(
            model, st, uq, uc, ju, dev, batch_units=512, use_amp=want_f7_amp, bit_exact=False
        )
        bmax = SC.blind_check(model, st, uq, uc, ju, dev, n_jobs=min(256, len(ju)))
        zs.append(z)
        blind_maxes.append(bmax)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"[Stage 5 F7-AnaCross] seed{ci} done in {time.time() - tc:.1f}s, P3 blind_max_abs={bmax}")

    z_ens, _, ens_info = SC.ensemble_z(zs)
    np.savez_compressed(
        out_z,
        z_ens=z_ens.astype(np.float32),
        bundle_digest=np.array([ident["bundle_digest"]]),
        recon_digest=np.array([ident.get("recon_digest", "")]),
        blind_max_abs=np.array([max(blind_maxes)], dtype=np.float64),
    )
    dt = round(time.time() - t0, 1)
    log(f"[Stage 5 F7-AnaCross] Saved {out_z.name} ({out_z.stat().st_size / 1e6:.2f} MB) in {dt}s, spread_ratio={ens_info['spread_ratio']:.4f}")
    return {
        "seconds": dt,
        "n_units": int(len(uq)),
        "n_jobs": int(len(ju)),
        "blind_max_abs": float(max(blind_maxes)),
        "ensemble": ens_info,
        "bytes": int(out_z.stat().st_size),
    }


def run_all_stages(
    pack_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    *,
    device: str = "auto",
    n_cpu: int | None = None,
    smoke_n: int | None = None,
    skip_anacross: bool = False,
    stages: str = "all",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cpus = int(n_cpu or max(1, min(10, os.cpu_count() or 2)))
    want_stages = {"ens4", "flare_w13c1", "glacier", "anacross"} if stages == "all" else {s.strip() for s in stages.split(",") if s.strip()}
    log(f"[run_all_stages] device={dev_str} ({torch.cuda.get_device_name(0) if dev_str.startswith('cuda') else 'cpu'}), cpus={cpus}, stages={sorted(want_stages)}")

    if ckpt_dir is not None:
        ckpt_map = {k: ckpt_dir / Path(v).name for k, v in CKPT_REL_PATHS.items()}
    else:
        ckpt_map = {k: INPUTS / v for k, v in CKPT_REL_PATHS.items()}

    sl_df = pd.read_parquet(pack_dir / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_full.parquet")
    if smoke_n is not None:
        # Deterministic 3-molecule Enveda smoke subset (has multi-scan & dual-polarity!)
        env_mols = sorted(sl_df.loc[sl_df["dataset"] == "enveda_natural_products", "mol_idx"].unique().tolist())[:smoke_n]
        sl_df = sl_df[sl_df["mol_idx"].isin(env_mols)].reset_index(drop=True)
        scans_df = scans_df[scans_df["mol_idx"].isin(env_mols)].reset_index(drop=True)
        log(f"[SMOKE] Restricted to {len(env_mols)} Enveda mols: {len(sl_df)} cand rows, {len(scans_df)} scans")

    layout = build_pair_layout(sl_df, scans_df)
    idx_p = out_dir / "pair_index.parquet"
    if not idx_p.is_file():
        pd.DataFrame({"cand_row_idx": layout["pair_cand"], "scan_global_id": layout["pair_scan"]}).to_parquet(
            idx_p, index=False, compression="zstd"
        )
    log(
        f"[layout] {len(layout['active_mols']):,} active mols, {len(layout['uniq_smis']):,} unique SMILES, "
        f"{layout['n_pairs']:,} (cand, scan) pairs (pair_index={idx_p.stat().st_size / 1e6:.2f} MB)"
    )

    meta: dict[str, Any] = {
        "schema_version": "w18_c2a_up16_per_scan_scores/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "gpu": torch.cuda.get_device_name(0) if dev_str.startswith("cuda") else None,
        "n_active_mols": len(layout["active_mols"]),
        "n_unique_smiles": len(layout["uniq_smis"]),
        "n_pairs": layout["n_pairs"],
        "stages": {},
    }
    chunk_sz = 1 if smoke_n is not None else 400
    g_chunk_sz = 1 if smoke_n is not None else (1000 if (dev_str.startswith("cuda") and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else 500)
    if "ens4" in want_stages:
        meta["stages"]["ens4"] = score_stage_ens4(layout, ckpt_map, out_dir, dev_str, cpus)
    if "flare_w13c1" in want_stages:
        meta["stages"]["flare_w13c1"] = score_stage_flare_and_w13c1(layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=chunk_sz)
    if "glacier" in want_stages:
        meta["stages"]["glacier_v2"] = score_stage_glacier_v2(layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=g_chunk_sz)
    if "anacross" in want_stages and not skip_anacross and smoke_n is None:
        meta["stages"]["anacross"] = score_stage_anacross(pack_dir, ckpt_map, out_dir, dev_str)
    meta["total_seconds"] = round(time.time() - t0, 1)
    meta_name = "up16_score_meta.json" if stages == "all" else f"up16_score_meta_{stages.replace(',', '_')}.json"
    (out_dir / meta_name).write_text(json.dumps(meta, indent=2) + "\n")
    log(f"ALL STAGES COMPLETE in {meta['total_seconds']}s -> {out_dir}")
    return meta


# ---------------------------------------------------------------------------
# Local Colab L4 Launcher (explicit tarball including gpu_accel.py, subformula_ranker, orth_anacross!)
# ---------------------------------------------------------------------------

def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.colab_client import (
        APPROX_CU_PER_HR,
        BUNDLE_INCLUDE_DIRS,
        BUNDLE_INCLUDE_FILES,
        MIN_CU_BALANCE_GUARD,
        build_code_tarball,
        build_usage_cmd,
        parse_colab_usage,
        session_config_path,
        sha256_file,
    )
    from pipeline.colab_job import read_cumulative_cu, run_colab_job

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify explicit code tarball files will include gpu_accel.py, subformula_ranker, orth_anacross + deps
    extra_files = (
        "pipeline/gpu_accel.py",
        "pipeline/evaluation/orthogonal_scorecard.py",
        "pipeline/colab_job.py",
        "pipeline/colab_client.py",
    )
    extra_dirs = ("pipeline/subformula_ranker", "pipeline/orth_anacross")
    code_check_tar = out_dir / "code_up16_check.tar.gz"
    inc_files = tuple(dict.fromkeys((*BUNDLE_INCLUDE_FILES, *extra_files)))
    inc_dirs = tuple(dict.fromkeys((*BUNDLE_INCLUDE_DIRS, *extra_dirs)))
    build_code_tarball(code_check_tar, root=ROOT, include_files=inc_files, include_dirs=inc_dirs)
    with tarfile.open(code_check_tar, "r:gz") as tf:
        names = set(tf.getnames())
    for req in ("pipeline/gpu_accel.py", "pipeline/subformula_ranker/scorer.py", "pipeline/orth_anacross/prod_scorer.py"):
        assert req in names, f"Code tarball missing required file: {req}"
    code_check_tar.unlink(missing_ok=True)
    log(f"Verified explicit code tarball spec ({len(names)} files, incl. gpu_accel.py, subformula_ranker, orth_anacross)")

    # 2. Pack data inputs into one tarball (reuse if already built and fresh)
    data_tar = out_dir / "up16_data.tar.gz"
    req_data = ["up16_shortlist.parquet", "up16_scans_full.parquet", "anacross_up16.npz"]
    for fn in req_data:
        if not (pack_dir / fn).is_file():
            raise FileNotFoundError(f"Missing packed data file: {pack_dir / fn}")
    newest_src = max((pack_dir / fn).stat().st_mtime for fn in req_data)
    if not data_tar.is_file() or data_tar.stat().st_mtime < newest_src:
        with tarfile.open(data_tar, "w:gz", compresslevel=1) as tf:
            for fn in req_data:
                tf.add(pack_dir / fn, arcname=fn)
    data_sha = sha256_file(data_tar)
    log(f"Ready data tarball {data_tar.name} ({data_tar.stat().st_size / 1e6:.1f} MB, SHA={data_sha[:12]}...)")

    # 3. Upload list (scorer script, up16_data.tar.gz, and all 11 checkpoints flat into /content/)
    scorer_path = Path(__file__).resolve()
    scorer_sha = sha256_file(scorer_path)
    uploads: list[tuple[Path, str]] = [
        (scorer_path, "/content/colab_score_up16.py"),
        (data_tar, "/content/up16_data.tar.gz"),
    ]
    sha_checks = [
        f"echo {shlex.quote(scorer_sha + '  /content/colab_score_up16.py')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(data_sha + '  /content/up16_data.tar.gz')} | sha256sum -c - || exit 91",
    ]
    want_stages = {"ens4", "flare_w13c1", "glacier", "anacross"} if args.stages == "all" else {s.strip() for s in args.stages.split(",") if s.strip()}
    stage_ckpts = {
        "ens4": ("rk_A", "rk_B", "rk_sim67", "rk_f30B"),
        "flare_w13c1": ("flare_v1", "flare_v2", "w13c1"),
        "glacier": ("glacier_pos", "glacier_neg"),
        "anacross": ("anacross_1", "anacross_2"),
    }
    need_ckpts = {k for st in want_stages for k in stage_ckpts.get(st, ())}
    for k, rel in CKPT_REL_PATHS.items():
        if k not in need_ckpts:
            continue
        lp = INPUTS / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Missing checkpoint {k}: {lp}")
        rp = f"/content/{lp.name}"
        uploads.append((lp, rp))
        sha_checks.append(f"echo {shlex.quote(sha256_file(lp) + '  ' + rp)} | sha256sum -c - || exit 92")

    remote_out = "/content/up16_scored"
    remote_out_tar = "/content/up16_scored.tar.gz"
    remote_cmd = (
        "( cd /content/code || exit 90; "
        f"mkdir -p /content/data_up16 {remote_out} && "
        + " && ".join(sha_checks) + " && "
        "tar xzf /content/up16_data.tar.gz -C /content/data_up16 && "
        "python -c 'import rdkit' 2>/dev/null || pip install -q rdkit && "
        "python -c 'import torch, rdkit, pyarrow, numba; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)' && "
        f"PYTHONPATH=/content/code python -u /content/colab_score_up16.py --remote --stages {shlex.quote(args.stages)} "
        f"--pack-dir /content/data_up16 --ckpt-dir /content --out-dir {remote_out} --device cuda:0; "
        "rc=$?; "
        f"tar czf {remote_out_tar} -C /content up16_scored; "
        "exit $rc )"
    )

    meta_name = "up16_score_meta.json" if args.stages == "all" else f"up16_score_meta_{args.stages.replace(',', '_')}.json"
    sync_files = [(f"{remote_out}/pair_index.parquet", out_dir / "pair_index.parquet")]
    if "ens4" in want_stages:
        sync_files.append((f"{remote_out}/per_scan_ens4.parquet", out_dir / "per_scan_ens4.parquet"))
    if "flare_w13c1" in want_stages:
        sync_files.append((f"{remote_out}/per_scan_flare.parquet", out_dir / "per_scan_flare.parquet"))
        sync_files.append((f"{remote_out}/per_scan_w13c1.parquet", out_dir / "per_scan_w13c1.parquet"))
    if "glacier" in want_stages:
        sync_files.append((f"{remote_out}/per_scan_glacier_v2.parquet", out_dir / "per_scan_glacier_v2.parquet"))
    if "anacross" in want_stages:
        sync_files.append((f"{remote_out}/anacross_up16_z.npz", out_dir / "anacross_up16_z.npz"))
    sync_files.append((f"{remote_out}/{meta_name}", out_dir / meta_name))

    cap_cu = float(args.max_cu_budget)
    prior_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    rate = float(APPROX_CU_PER_HR.get(args.gpu, 2.73))
    max_s = max(300, int(max(0.0, cap_cu - prior_cu - 0.5) / rate * 3600.0) - 240)
    t_gpu = min(int(args.timeout_seconds), max_s)

    job_kw = dict(
        session=args.session,
        remote_cmd=remote_cmd,
        out_dir=out_dir,
        gpu=args.gpu,
        fallback_gpu=[],
        timeout_seconds=t_gpu,
        max_cu_budget=cap_cu,
        hard_cumulative_cu_cap=cap_cu,
        startup_buffer_cu=0.5,
        max_active_sessions=6,
        extra_include_files=extra_files,
        extra_include_dirs=extra_dirs,
        upload_files=uploads,
        download_artifacts=[(remote_out_tar, out_dir / "up16_scored.tar.gz")] + sync_files,
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=sync_files,
        checkpoint_sync_interval_seconds=600,
    )

    if args.dry_run:
        res = run_colab_job(**job_kw, dry_run=True)
        log(f"[dry-run] Validated GPU={args.gpu} timeout={t_gpu}s cap={cap_cu} CU (0 CU spent)")
        return res

    cfg = session_config_path(args.session, meta_dir)
    ures = subprocess.run(build_usage_cmd(cfg), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    uinfo = parse_colab_usage(ures.stdout)
    log(f"Pre-flight colab usage: {uinfo}")
    if uinfo.get("balance_cu") is None or float(uinfo["balance_cu"]) - MIN_CU_BALANCE_GUARD < cap_cu:
        raise RuntimeError(f"Insufficient CU balance: {uinfo}")

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    gpus_try = [args.gpu] + ([g for g in ("T4",) if g != args.gpu] if args.fallback_t4 else [])
    transient = ("could not allocate", "precondition failed", "503", "unavailable", "no gpu", "resource exhausted", "quota", "too many active")
    last_exc: BaseException | None = None
    for rnd in range(1, int(args.alloc_rounds) + 1):
        ures = subprocess.run(build_usage_cmd(cfg), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        uinfo = parse_colab_usage(ures.stdout)
        log(f"[round {rnd}/{args.alloc_rounds}] colab usage: {uinfo}")
        if uinfo.get("balance_cu") is None or float(uinfo["balance_cu"]) - MIN_CU_BALANCE_GUARD < cap_cu:
            raise RuntimeError(f"Insufficient CU balance: {uinfo}")
        for g in gpus_try:
            rate_g = float(APPROX_CU_PER_HR.get(g, 2.73))
            max_sg = max(300, int(max(0.0, cap_cu - float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl")) - 0.5) / rate_g * 3600.0) - 240)
            kw_g = {**job_kw, "gpu": g, "timeout_seconds": min(int(args.timeout_seconds), max_sg)}
            try:
                log(f"[round {rnd}/{args.alloc_rounds}] Trying GPU={g} (timeout={kw_g['timeout_seconds']}s)...")
                return run_colab_job(**kw_g, dry_run=False)
            except Exception as exc:
                last_exc = exc
                if any(m in str(exc).lower() for m in transient):
                    log(f"[round {rnd}/{args.alloc_rounds}] GPU={g} transient refusal: {str(exc)[:220]}")
                    continue
                raise
        if rnd < int(args.alloc_rounds):
            log(f"[round {rnd}/{args.alloc_rounds}] Waiting {int(args.round_pause_s)}s for a Colab GPU slot to free up...")
            time.sleep(float(args.round_pause_s))
    raise RuntimeError(f"Exhausted {args.alloc_rounds} Colab allocation rounds: {last_exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", action="store_true", default=False)
    ap.add_argument("--local-smoke-n", type=int, default=None)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-cpu", type=int, default=None)
    ap.add_argument("-s", "--session", type=str, default="w18-c2a-full16")
    ap.add_argument("--gpu", type=str, default="L4")
    ap.add_argument("--fallback-t4", action="store_true", default=False)
    ap.add_argument("--alloc-rounds", type=int, default=20)
    ap.add_argument("--round-pause-s", type=float, default=90.0)
    ap.add_argument("--max-cu-budget", type=float, default=5.0)
    ap.add_argument("--timeout-seconds", type=int, default=5400)
    ap.add_argument("--stages", type=str, default="all")
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args()

    if args.remote or args.local_smoke_n is not None:
        run_all_stages(
            args.pack_dir,
            args.ckpt_dir,
            args.out_dir,
            device=("cpu" if args.local_smoke_n is not None else args.device),
            n_cpu=(2 if args.local_smoke_n is not None else args.n_cpu),
            smoke_n=args.local_smoke_n,
            stages=args.stages,
        )
        return 0

    launch_colab(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
