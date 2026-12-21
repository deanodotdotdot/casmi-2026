#!/usr/bin/env python3
"""Remote Colab NVIDIA L4 worker for Wave 18C Workstream B (DreaMS-Ana v2 Kaggle Pack + 16-mol GPU Smoke).

Phase 1 — Build Self-Contained 694k Single-File Production Index (`dreams_ana_v2_index_694k.npz`):
  - Downloads & verifies DreaMS (`embedding_model.ckpt`) and MS2DeepScore 2 v4 (`ms2deepscore_v4.pt`,
    `ms2ds_v4_settings.json`) with exact MD5 + SHA-256 checks (`weights_only=True` safe loading).
  - Audits DreaMS FP32 vs BF16-SDPA vs FP16-SDPA (Kaggle T4 compatibility!) AND Exp 1 embedding space parity.
  - Embeds Pool C (`419,221` pos DreaMS + `419,221` neg MS2DeepScore 2 v4) -> full-dim `int8` (ZERO SVD loss!).
  - Assembles single-file `dreams_ana_v2_index_694k.npz` combining Pool A + Pool B + Pool C WITH exact verified
    `offline_scales` (`component_stds`, `pos_pair_std`, `neg_pair_std`, `final_std`) embedded in `meta_json`.
  - Verifies `ReferenceIndex.load(..., allow_pickle=False)` and `validate_index_scales(idx)` (no fallback needed).

Phase 2 — Unmocked Live 16-Molecule Multi-Scan GPU `stage.py` Smoke (ZERO CASMI / ZERO `sealed_1_3`):
  - Runs 4 full end-to-end live `pipeline/isomer_rank/stage.py` arms on 16 multi-scan `up_to_16` Enveda (12) +
    TIMS Bench (4) `dev04` molecules using the brand-new `dreams_ana_v2_index_694k.npz`:
      1. `arm1_base_0494`: `w15_0492_anacross` (`0.494` baseline)
      2. `arm2_exp4_lse`: `w18_c2a_full16_lse` (`0.494 + Exp 4 LSE`)
      3. `arm3_exp4_lse_exp6_dreams_v2`: `0.494 + Exp 4 LSE + Exp 6 DreaMS-Ana v2 (w=0.20)`
      4. `arm4_exp4_lse_exp6_dreams_v2_exp8_idf`: `+ Exp 8 IDF-ModCos-Ana (w=0.40, armC_sqrt_mz)`
  - Measures exact wall-clock seconds (`s/mol`), per-stage timings, per-arm peak RSS, peak CUDA VRAM,
    `0` fallbacks, exact `stdR == 1.0`, `dreams_ana` coverage & seconds, exact live MRR@25, and
    projected 400-molecule Kaggle `2x T4` runtime.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/content/repo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.dreams_ana import models as MDL  # noqa: E402
from pipeline.dreams_ana import prod_scorer as PS  # noqa: E402

CHECKPOINTS = {
    "dreams_emb": {
        "urls": [
            "https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model.ckpt",
            "https://zenodo.org/records/10997887/files/embedding_model.ckpt?download=1",
        ],
        "expected_md5": "4f6913c242b219b75e667dd1ed5add59",
        "expected_sha256": "630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4",
    },
    "ms2ds_v4": {
        "urls": [
            "https://zenodo.org/records/17826815/files/ms2deepscore_model.pt?download=1",
        ],
        "expected_md5": "2150e186969862e276287b2b958b9273",
        "expected_sha256": "d62426d95a0d167f638643a90ea09ccb6d7f4340be7588bc8e65a052f46cd6f0",
    },
    "ms2ds_settings": {
        "urls": [
            "https://zenodo.org/records/17826815/files/settings.json?download=1",
        ],
        "expected_md5": "518d5479e50ac9f7bc91b7baa7b49136",
        "expected_sha256": "f760fad9f72dcb75ae35fad2797ab2a4b3c556cbcb0dcfc1d157799b13082d65",
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hash_file(path: Path) -> tuple[str, str, int]:
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h_md5.update(blk)
            h_sha.update(blk)
            nbytes += len(blk)
    return h_md5.hexdigest(), h_sha.hexdigest(), nbytes


def download_checked(urls: list[str], dst: Path, expected_md5: str, expected_sha256: str) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100:
        md5, sha, sz = hash_file(dst)
        if md5 == expected_md5 and sha == expected_sha256:
            log(f"  reusing cached {dst.name} ({sz / (1024 * 1024):.1f} MB, sha256={sha[:12]})")
            return {"url": "cached", "bytes": sz, "md5": md5, "sha256": sha}
        dst.unlink(missing_ok=True)
    last_err = None
    for url in urls:
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        t0 = time.time()
        log(f"  downloading {dst.name} from {url} ...")
        try:
            subprocess.run(
                ["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "--connect-timeout", "30", "-o", str(tmp), url],
                check=True,
                timeout=600,
            )
            md5, sha, sz = hash_file(tmp)
            if md5 != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {url}: got {md5}, expected {expected_md5}")
            if sha != expected_sha256:
                raise RuntimeError(f"SHA256 mismatch for {url}: got {sha}, expected {expected_sha256}")
            tmp.replace(dst)
            log(f"  downloaded {dst.name} ({sz / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s, sha256={sha[:16]})")
            return {"url": url, "bytes": sz, "md5": md5, "sha256": sha}
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            log(f"  download failed from {url}: {exc}")
    raise RuntimeError(f"Failed to download {dst.name}: {last_err}")


def build_dreams_batch(
    indices: np.ndarray,
    ptr: np.ndarray,
    mz_all: np.ndarray,
    it_all: np.ndarray,
    prec_all: np.ndarray,
    n_peaks: int = 100,
    prec_intens: float = 1.1,
) -> np.ndarray:
    bsz = len(indices)
    out = np.zeros((bsz, n_peaks + 1, 2), dtype=np.float32)
    for b, idx in enumerate(indices):
        idx_i = int(idx)
        out[b, 0, 0] = float(prec_all[idx_i])
        out[b, 0, 1] = prec_intens
        a, z = int(ptr[idx_i]), int(ptr[idx_i + 1])
        m = z - a
        if m <= 0:
            continue
        mz = mz_all[a:z]
        it = it_all[a:z]
        if m > n_peaks:
            keep = np.sort(np.argsort(it)[-n_peaks:])
            mz = mz[keep]
            it = it[keep]
            m = n_peaks
        mx = float(it.max())
        out[b, 1 : 1 + m, 0] = mz
        out[b, 1 : 1 + m, 1] = (it / mx) if mx > 0.0 else it
    return out


def build_ms2ds_batch_gpu(
    indices: np.ndarray,
    ptr: np.ndarray,
    mz_all: np.ndarray,
    it_all: np.ndarray,
    prec_all: np.ndarray,
    pol_all: np.ndarray,
    *,
    min_mz: float,
    max_mz: float,
    bin_width: float,
    intensity_scaling: float,
    num_bins: int,
    prec_mean: float,
    prec_std: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(indices)
    pol_b = (pol_all[indices] > 0).astype(np.float32)
    prec_b = ((prec_all[indices].astype(np.float64) - prec_mean) / prec_std).astype(np.float32)
    meta = torch.from_numpy(np.stack([pol_b, prec_b], axis=1)).to(device)
    starts = ptr[indices]
    stops = ptr[indices + 1]
    lens = stops - starts
    total_p = int(lens.sum())
    binned = torch.zeros((bsz, num_bins), dtype=torch.float32, device=device)
    if total_p == 0:
        return binned, meta
    if bsz > 0 and int(indices[-1]) - int(indices[0]) + 1 == bsz and np.all(np.diff(indices) == 1):
        a0, z0 = int(ptr[indices[0]]), int(ptr[indices[-1] + 1])
        mzs = mz_all[a0:z0]
        its = it_all[a0:z0]
    else:
        mzs = np.concatenate([mz_all[int(a) : int(z)] for a, z in zip(starts, stops)])
        its = np.concatenate([it_all[int(a) : int(z)] for a, z in zip(starts, stops)])
    rows = np.repeat(np.arange(bsz, dtype=np.int64), lens)
    in_range = (mzs >= min_mz) & (mzs < max_mz) & (its > 0)
    if not in_range.any():
        return binned, meta
    r_ok = rows[in_range]
    mz_ok = mzs[in_range].astype(np.float64)
    it_ok = its[in_range].astype(np.float64)
    b_idx = np.clip(((mz_ok - min_mz) / bin_width).astype(np.int64), 0, num_bins - 1)
    vals = (it_ok ** intensity_scaling).astype(np.float32)
    flat_idx = torch.from_numpy(r_ok * num_bins + b_idx).to(device)
    vals_t = torch.from_numpy(vals).to(device)
    binned.view(-1).scatter_reduce_(0, flat_idx, vals_t, reduce="amax", include_self=True)
    return binned, meta


def quantize_int8_rows(emb_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f32 = emb_f16.astype(np.float32)
    mx = np.max(np.abs(f32), axis=1, keepdims=True)
    scale = np.where(mx > 1e-12, mx / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(f32 / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale.ravel()


def write_mixed_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write standard allow_pickle=False .npz: ZIP_STORED for large int8 `*__emb`, ZIP_DEFLATED for metadata."""
    tmp = path.with_suffix(".npz.tmp")
    tmp.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
            for key, arr in arrays.items():
                ct = zipfile.ZIP_STORED if key.endswith("__emb") else zipfile.ZIP_DEFLATED
                zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 12, 11, 0, 0, 0))
                zi.compress_type = ct
                with zf.open(zi, "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run_phase1_build_index(
    ab_pack_path: Path,
    pc_pack_path: Path,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    t_p1 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    log(f"=== PHASE 1: Build 694k Single-File Index on {gpu_name} ({vram_gb:.1f} GB VRAM, torch={torch.__version__}) ===")

    # 1. Load Pool C spectra & metadata
    pc = np.load(pc_pack_path, allow_pickle=False)
    meta_bundle = json.loads(str(pc["meta_json"][0]))
    pc_prec = pc["pool_c_precursor_mz"]
    pc_pol = pc["pool_c_polarity"]
    pc_ptr = pc["pool_c_peak_ptr"]
    pc_mz = pc["pool_c_peak_mz"]
    pc_it = pc["pool_c_peak_it"]
    tb_prec = pc["tb_precursor_mz"]
    tb_ptr = pc["tb_peak_ptr"]
    tb_mz = pc["tb_peak_mz"]
    tb_it = pc["tb_peak_it"]
    tb_d1_exp1 = pc["tb_d1_exp1_f16"].astype(np.float32)

    pc_pos_idx = np.flatnonzero(pc_pol > 0).astype(np.int64)
    pc_neg_idx = np.flatnonzero(pc_pol < 0).astype(np.int64)
    log(f"Loaded Pool C pack: pos={len(pc_pos_idx):,}, neg={len(pc_neg_idx):,}, tb_parity={len(tb_prec)}")

    # 2. Download & verify DreaMS + export clean inference-only fp32 checkpoint
    t0 = time.time()
    raw_d = ckpt_dir / "_raw_dreams_embedding_model.ckpt"
    dl_d = download_checked(
        CHECKPOINTS["dreams_emb"]["urls"],
        raw_d,
        CHECKPOINTS["dreams_emb"]["expected_md5"],
        CHECKPOINTS["dreams_emb"]["expected_sha256"],
    )
    d_args, d_state = MDL.read_dreams_ckpt_safe(raw_d)
    m_d = MDL.DreamsEmbeddingModel(d_args)
    d_linfo = m_d.load_contrastive_state(d_state)
    del d_state

    clean_d_path = out_dir / "embedding_model.ckpt"
    torch.save(
        {
            "schema_version": "dreams_embedding_inference_fp32/v1",
            "source_raw_sha256": dl_d["sha256"],
            "source_raw_md5": dl_d["md5"],
            "hyper_parameters": {"args": dict(d_args)},
            "state_dict": {k: v.detach().cpu().contiguous() for k, v in m_d.state_dict().items()},
        },
        clean_d_path,
    )
    raw_d.unlink(missing_ok=True)
    m_d = m_d.to(device).eval()

    # Parity check: FP32 vs BF16-SDPA vs FP16-SDPA (Kaggle T4 compatibility!) on 73 timsbench queries
    cc = torch.cuda.get_device_capability(0) if device.type == "cuda" else (0, 0)
    tb_arr = build_dreams_batch(np.arange(len(tb_prec), dtype=np.int64), tb_ptr, tb_mz, tb_it, tb_prec, prec_intens=m_d.prec_intens)
    tb_t = torch.from_numpy(tb_arr).to(device)
    with torch.inference_mode():
        m_d.transformer_encoder.set_sdpa(False)
        e_fp32 = m_d(tb_t, amp_dtype=None)
        m_d.transformer_encoder.set_sdpa(True, align_bias=True)
        e_bf16 = m_d(tb_t, amp_dtype=torch.bfloat16) if (device.type == "cuda" and cc >= (8, 0)) else e_fp32
        e_fp16 = m_d(tb_t, amp_dtype=torch.float16) if device.type == "cuda" else e_fp32
        cos_bf16 = F.cosine_similarity(e_fp32, e_bf16, dim=-1).cpu().numpy()
        cos_fp16 = F.cosine_similarity(e_fp32, e_fp16, dim=-1).cpu().numpy()
        bf16_finite = bool(torch.isfinite(e_bf16).all())
        fp16_finite = bool(torch.isfinite(e_fp16).all())
        if device.type == "cuda" and cc >= (8, 0) and bf16_finite and float(cos_bf16.min()) >= 0.999:
            use_amp_dtype: torch.dtype | None = torch.bfloat16
            e_ref_amp = e_bf16
        elif device.type == "cuda" and fp16_finite and float(cos_fp16.min()) >= 0.995:
            use_amp_dtype = torch.float16
            e_ref_amp = e_fp16
        else:
            use_amp_dtype = None
            e_ref_amp = e_fp32
        tb_exp1_cos = np.sum(e_ref_amp.cpu().numpy() * tb_d1_exp1, axis=1)
    log(
        f"  [DreaMS parity 73 tb] cc={cc}, active_amp={use_amp_dtype} | "
        f"BF16: finite={bf16_finite}, mean_cos={cos_bf16.mean():.6f}, min_cos={cos_bf16.min():.6f} | "
        f"FP16 (T4): finite={fp16_finite}, mean_cos={cos_fp16.mean():.6f}, min_cos={cos_fp16.min():.6f} | "
        f"Exp1 space: mean_cos={tb_exp1_cos.mean():.6f}, min_cos={tb_exp1_cos.min():.6f}"
    )
    assert float(tb_exp1_cos.min()) >= 0.998

    # Embed Pool C pos (419,221 spectra) -> full-dim 1024d int8 + float16 scale
    d_bs = 1024 if vram_gb >= 20.0 else 512
    n_pos = len(pc_pos_idx)
    coc_pos_emb = np.empty((n_pos, m_d.d_model), dtype=np.int8)
    coc_pos_scale = np.empty(n_pos, dtype=np.float16)
    sample_pos_f16 = None
    t_emb_d = time.time()
    with torch.inference_mode():
        for a in range(0, n_pos, d_bs):
            b = min(n_pos, a + d_bs)
            arr = build_dreams_batch(pc_pos_idx[a:b], pc_ptr, pc_mz, pc_it, pc_prec, n_peaks=100, prec_intens=m_d.prec_intens)
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            emb = m_d(x, amp_dtype=use_amp_dtype)
            emb_f16 = emb.cpu().to(torch.float16).numpy()
            if a == 0:
                sample_pos_f16 = emb_f16[: min(500, len(emb_f16))].copy()
            q_b, sc_b = quantize_int8_rows(emb_f16)
            coc_pos_emb[a:b] = q_b
            coc_pos_scale[a:b] = sc_b
            if a == 0 or b == n_pos or ((a // d_bs) % 80 == 0):
                dt = max(time.time() - t_emb_d, 1e-6)
                log(f"  [dreams_pool_c_pos] {b:,}/{n_pos:,} ({b / dt:,.0f} spec/s)")

    assert sample_pos_f16 is not None
    # Quantization RMSE check (500 x 500 pairwise cosine)
    r_deq = coc_pos_emb[: len(sample_pos_f16)].astype(np.float32) * coc_pos_scale[: len(sample_pos_f16)].astype(np.float32)[:, None]
    s_f16 = sample_pos_f16.astype(np.float32) @ sample_pos_f16.astype(np.float32).T
    s_i8 = r_deq @ r_deq.T
    pos_i8_rmse = float(np.sqrt(np.mean((s_f16 - s_i8) ** 2)))
    dreams_secs = round(time.time() - t0, 1)
    log(f"  Pool C pos DreaMS int8 done in {dreams_secs}s (int8 cosine RMSE={pos_i8_rmse:.6f})")
    del m_d, sample_pos_f16, r_deq, s_f16, s_i8
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Reuse pre-uploaded MS2DeepScore 2 v4 (or download from Zenodo) -> embed Pool C neg (419,221 spectra) -> full-dim 500d int8
    t1 = time.time()
    ms_ckpt_p = out_dir / "ms2deepscore_v4.pt"
    ms_set_p = out_dir / "ms2ds_v4_settings.json"
    pre_ms = REPO_ROOT / "build" / "ms2ds_v4" / "ms2deepscore_v4.pt"
    pre_set = REPO_ROOT / "build" / "ms2ds_v4" / "ms2ds_v4_settings.json"
    if pre_ms.is_file() and not ms_ckpt_p.is_file():
        shutil.copy2(pre_ms, ms_ckpt_p)
    if pre_set.is_file() and not ms_set_p.is_file():
        shutil.copy2(pre_set, ms_set_p)
    dl_m = download_checked(
        CHECKPOINTS["ms2ds_v4"]["urls"],
        ms_ckpt_p,
        CHECKPOINTS["ms2ds_v4"]["expected_md5"],
        CHECKPOINTS["ms2ds_v4"]["expected_sha256"],
    )
    dl_s = download_checked(
        CHECKPOINTS["ms2ds_settings"]["urls"],
        ms_set_p,
        CHECKPOINTS["ms2ds_settings"]["expected_md5"],
        CHECKPOINTS["ms2ds_settings"]["expected_sha256"],
    )
    m_ms, ms_info = MDL.load_ms2ds_model(ms_ckpt_p, ms_set_p, device)
    settings = ms_info["settings"]
    m1_cfg = settings["additional_metadata"][1][1]
    prec_mean = float(m1_cfg.get("mean", 0.0))
    prec_std = float(m1_cfg.get("standard_deviation", 1000.0))

    n_neg = len(pc_neg_idx)
    coc_neg_emb = np.empty((n_neg, m_ms.embedding_dim), dtype=np.int8)
    coc_neg_scale = np.empty(n_neg, dtype=np.float16)
    sample_neg_f16 = None
    m_bs = 4096
    t_emb_m = time.time()
    with torch.inference_mode():
        for a in range(0, n_neg, m_bs):
            b = min(n_neg, a + m_bs)
            binned, meta = build_ms2ds_batch_gpu(
                pc_neg_idx[a:b], pc_ptr, pc_mz, pc_it, pc_prec, pc_pol,
                min_mz=m_ms.min_mz, max_mz=m_ms.max_mz, bin_width=m_ms.mz_bin_width,
                intensity_scaling=m_ms.intensity_scaling, num_bins=m_ms.num_bins,
                prec_mean=prec_mean, prec_std=prec_std, device=device,
            )
            emb = m_ms(binned, meta)
            emb_f16 = emb.cpu().to(torch.float16).numpy()
            if a == 0:
                sample_neg_f16 = emb_f16[: min(500, len(emb_f16))].copy()
            q_b, sc_b = quantize_int8_rows(emb_f16)
            coc_neg_emb[a:b] = q_b
            coc_neg_scale[a:b] = sc_b
            if a == 0 or b == n_neg or ((a // m_bs) % 25 == 0):
                dt = max(time.time() - t_emb_m, 1e-6)
                log(f"  [ms2ds_pool_c_neg] {b:,}/{n_neg:,} ({b / dt:,.0f} spec/s)")

    assert sample_neg_f16 is not None
    r_deq_n = coc_neg_emb[: len(sample_neg_f16)].astype(np.float32) * coc_neg_scale[: len(sample_neg_f16)].astype(np.float32)[:, None]
    s_f16_n = sample_neg_f16.astype(np.float32) @ sample_neg_f16.astype(np.float32).T
    s_i8_n = r_deq_n @ r_deq_n.T
    neg_i8_rmse = float(np.sqrt(np.mean((s_f16_n - s_i8_n) ** 2)))
    ms2ds_secs = round(time.time() - t1, 1)
    log(f"  Pool C neg MS2DS2 int8 done in {ms2ds_secs}s (int8 cosine RMSE={neg_i8_rmse:.6f})")
    del m_ms, sample_neg_f16, r_deq_n, s_f16_n, s_i8_n, pc_prec, pc_pol, pc_ptr, pc_mz, pc_it
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Assemble single-file dreams_ana_v2_index_694k.npz (Pool A + Pool B + Pool C + embedded offline_scales!)
    t_asm = time.time()
    meta_bundle["pool_c_pos_int8_cos_rmse"] = pos_i8_rmse
    meta_bundle["pool_c_neg_int8_cos_rmse"] = neg_i8_rmse
    meta_bundle["dreams_fp32_vs_bf16_min_cos"] = float(cos_bf16.min())
    meta_bundle["dreams_fp32_vs_fp16_min_cos"] = float(cos_fp16.min())
    meta_bundle["dreams_fp16_all_finite"] = fp16_finite
    meta_bundle["dreams_exp1_space_min_cos"] = float(tb_exp1_cos.min())

    ab = np.load(ab_pack_path, allow_pickle=False)
    full_arrays: dict[str, np.ndarray] = {"meta_json": np.array([json.dumps(meta_bundle)])}
    for k in ab.files:
        full_arrays[k] = ab[k]
    ab.close()

    full_arrays["coc_pos__emb"] = coc_pos_emb
    full_arrays["coc_pos__scale"] = coc_pos_scale
    full_arrays["coc_pos__neutral_mass"] = pc["coc_pos__neutral_mass"]
    full_arrays["coc_pos__molecule_key"] = pc["coc_pos__molecule_key"]
    full_arrays["coc_pos__ik14"] = pc["coc_pos__ik14"]
    full_arrays["coc_pos__smiles"] = pc["coc_pos__smiles"]

    full_arrays["coc_neg__emb"] = coc_neg_emb
    full_arrays["coc_neg__scale"] = coc_neg_scale
    full_arrays["coc_neg__neutral_mass"] = pc["coc_neg__neutral_mass"]
    full_arrays["coc_neg__molecule_key"] = pc["coc_neg__molecule_key"]
    full_arrays["coc_neg__ik14"] = pc["coc_neg__ik14"]
    full_arrays["coc_neg__smiles"] = pc["coc_neg__smiles"]
    pc.close()

    idx_path = out_dir / "dreams_ana_v2_index_694k.npz"
    write_mixed_npz(idx_path, full_arrays)
    del full_arrays, coc_pos_emb, coc_pos_scale, coc_neg_emb, coc_neg_scale
    gc.collect()
    asm_secs = round(time.time() - t_asm, 1)

    idx_md5, idx_sha, idx_sz = hash_file(idx_path)
    t_load = time.time()
    idx_obj = PS.ReferenceIndex.load(idx_path)
    load_secs = round(time.time() - t_load, 2)
    comp_s, pos_ps, neg_ps, fin_s = PS.validate_index_scales(idx_obj)
    pool_shapes = {pn: {k: list(v.shape) for k, v in p.items() if k in ("emb", "scale", "smiles")} for pn, p in idx_obj.pools.items()}
    del idx_obj
    gc.collect()

    log(
        f"  assembled & verified {idx_path.name}: {idx_sz / (1024 * 1024):.1f} MB "
        f"(write={asm_secs}s, load={load_secs}s, sha256={idx_sha[:16]}, scales_ok=True)"
    )

    # 5. Write self-contained dreams_ana_v2_config.json
    cfg_path = out_dir / "dreams_ana_v2_config.json"
    cfg_doc = {
        "schema_version": "dreams_ana_v2_config/v1",
        "index": "dreams_ana_v2_index_694k.npz",
        "dreams_ckpt": "embedding_model.ckpt",
        "ms2ds_ckpt": "ms2deepscore_v4.pt",
        "ms2ds_settings": "ms2ds_v4_settings.json",
        "coconut_weight_pos": 0.20,
        "coconut_weight_neg": 0.25,
        "dual_neg_weight": 0.15,
        "scan_tau_pos": 0.05,
        "scan_tau_neg": 0.10,
        "df_beta0": 0.0,
        "df_beta1": 2.0,
        "df_beta2": 0.5,
        "top_k_real": 512,
        "top_k_aux": 256,
        "offline_scales": {
            "component_stds": comp_s,
            "pos_pair_std": pos_ps,
            "neg_pair_std": neg_ps,
            "final_std": fin_s,
        },
    }
    cfg_path.write_text(json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8")
    _, cfg_sha, cfg_sz = hash_file(cfg_path)
    _, dclean_sha, dclean_sz = hash_file(clean_d_path)

    p1_rec = {
        "schema_version": "w18c_dreams_v2_index_build/v1",
        "device": gpu_name,
        "torch_version": torch.__version__,
        "zero_svd": True,
        "index_file": {
            "name": idx_path.name,
            "bytes": idx_sz,
            "mb": round(idx_sz / (1024 * 1024), 2),
            "md5": idx_md5,
            "sha256": idx_sha,
            "write_seconds": asm_secs,
            "load_seconds": load_secs,
            "pool_shapes": pool_shapes,
            "pool_counts": meta_bundle["pool_counts"],
        },
        "config_file": {
            "name": cfg_path.name,
            "bytes": cfg_sz,
            "sha256": cfg_sha,
        },
        "checkpoints": {
            "embedding_model.ckpt": {
                "source_raw_sha256": dl_d["sha256"],
                "clean_bytes": dclean_sz,
                "clean_sha256": dclean_sha,
                "load_info": d_linfo,
            },
            "ms2deepscore_v4.pt": dl_m,
            "ms2ds_v4_settings.json": dl_s,
        },
        "parity": {
            "dreams_fp32_vs_bf16_mean_cos": float(cos_bf16.mean()),
            "dreams_fp32_vs_bf16_min_cos": float(cos_bf16.min()),
            "dreams_bf16_all_finite": bf16_finite,
            "dreams_fp32_vs_fp16_mean_cos": float(cos_fp16.mean()),
            "dreams_fp32_vs_fp16_min_cos": float(cos_fp16.min()),
            "dreams_fp16_all_finite": fp16_finite,
            "dreams_exp1_space_mean_cos": float(tb_exp1_cos.mean()),
            "dreams_exp1_space_min_cos": float(tb_exp1_cos.min()),
            "pool_c_pos_int8_cos_rmse": pos_i8_rmse,
            "pool_c_neg_int8_cos_rmse": neg_i8_rmse,
        },
        "offline_scales_validated": cfg_doc["offline_scales"],
        "dreams_embed_seconds": dreams_secs,
        "ms2ds_embed_seconds": ms2ds_secs,
        "phase1_total_seconds": round(time.time() - t_p1, 1),
    }
    (out_dir / "pool_c_embed_record.json").write_text(json.dumps(p1_rec, indent=2) + "\n", encoding="utf-8")
    return p1_rec


def _sample_vram_peak(stop_ev: threading.Event, box: list[float]) -> None:
    peak_mb = 0.0
    while not stop_ev.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                vals = [float(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
                if vals:
                    peak_mb = max(peak_mb, max(vals))
        except Exception:
            pass
        stop_ev.wait(1.0)
    box.append(peak_mb)


def _score_ranked(ranked_path: Path, answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    df = pd.read_parquet(ranked_path, columns=["molecule_id", "rank", "key", "source"])
    per_mol: dict[str, Any] = {}
    all_rr, all_h1, all_h3, all_h25 = [], [], [], []
    by_ds: dict[str, list[tuple[float, float, float, float]]] = {}
    for mid, meta in answers.items():
        sub = df[df["molecule_id"].astype(str) == mid].sort_values("rank")
        truth = str(meta["plain_ik14"])[:14]
        rnk, src = None, None
        for i, (k, s) in enumerate(zip(sub["key"].astype(str), sub["source"].astype(str)), start=1):
            if k[:14] == truth:
                rnk, src = i, s
                break
        rr = (1.0 / rnk) if (rnk is not None and rnk <= 25) else 0.0
        h1 = 1.0 if rnk == 1 else 0.0
        h3 = 1.0 if (rnk is not None and rnk <= 3) else 0.0
        h25 = 1.0 if (rnk is not None and rnk <= 25) else 0.0
        all_rr.append(rr)
        all_h1.append(h1)
        all_h3.append(h3)
        all_h25.append(h25)
        by_ds.setdefault(str(meta["dataset"]), []).append((rr, h1, h3, h25))
        per_mol[mid] = {
            "dataset": meta["dataset"],
            "n_scans": meta["n_scans"],
            "n_pos_scans": meta["n_pos_scans"],
            "n_neg_scans": meta["n_neg_scans"],
            "rank": rnk,
            "rr": round(rr, 6),
            "source": src,
        }

    def _agg(rows: list[tuple[float, float, float, float]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "mrr25": round(float(np.mean([x[0] for x in rows])), 6),
            "hit1": round(float(np.mean([x[1] for x in rows])), 6),
            "hit3": round(float(np.mean([x[2] for x in rows])), 6),
            "hit25": round(float(np.mean([x[3] for x in rows])), 6),
        }

    return {
        "overall": _agg(list(zip(all_rr, all_h1, all_h3, all_h25))),
        "by_dataset": {ds: _agg(vals) for ds, vals in sorted(by_ds.items())},
        "per_mol": per_mol,
    }


def _run_one_stage_arm(
    arm_name: str,
    profile: str,
    extra_sets: list[str],
    smoke_dir: Path,
    arm_out: Path,
    answers: dict[str, dict[str, Any]],
    *,
    processes: int = 8,
    fast_chem_so: Path | None = None,
) -> dict[str, Any]:
    if arm_out.exists():
        shutil.rmtree(arm_out)
    arm_out.mkdir(parents=True, exist_ok=True)
    log_path = arm_out / "stage.log"

    cmd = [
        sys.executable,
        "-I",
        str(REPO_ROOT / "pipeline" / "isomer_rank" / "stage.py"),
        "--candidates",
        str(smoke_dir / "formula_to_isomer"),
        "--spectra",
        str(smoke_dir / "spectra.parquet"),
        "--out",
        str(arm_out),
        "--hide",
        str(smoke_dir / "hide_noref.parquet"),
        "--profile",
        profile,
        "--processes",
        str(processes),
    ]
    for kv in extra_sets:
        cmd += ["--set", kv]

    # Run inside a tiny wrapper subprocess so ru_maxrss measures ONLY this arm's exact peak RSS!
    wrapper = (
        "import json, resource, subprocess, sys\n"
        "rc = subprocess.run(json.loads(sys.argv[1])).returncode\n"
        "ru_s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "ru_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
        "print(f'__ARM_PEAK_RSS_KB__={max(ru_s, ru_c)}', flush=True)\n"
        "sys.exit(rc)\n"
    )
    env = {
        **os.environ,
        "MASS_SPEC_INPUTS": str(REPO_ROOT / "build"),
        "OMP_NUM_THREADS": str(processes),
        "MKL_NUM_THREADS": str(processes),
        "TORCH_NUM_THREADS": str(processes),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if fast_chem_so is not None:
        env["MASS_SPEC_FAST_CHEM_SO"] = str(fast_chem_so)

    stop_ev = threading.Event()
    vram_box: list[float] = []
    th = threading.Thread(target=_sample_vram_peak, args=(stop_ev, vram_box), daemon=True)
    th.start()
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [sys.executable, "-c", wrapper, json.dumps(cmd)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
    finally:
        stop_ev.set()
        th.join(timeout=5)
    elapsed = round(time.time() - t0, 2)
    peak_vram_mb = round(vram_box[0], 1) if vram_box else 0.0

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Arm {arm_name} failed (rc={proc.returncode}):\n{log_txt[-3000:]}")

    peak_rss_kb = 0
    for ln in reversed(log_txt.splitlines()):
        if ln.startswith("__ARM_PEAK_RSS_KB__="):
            peak_rss_kb = int(ln.split("=", 1)[1].strip())
            break
    peak_rss_gb = round(peak_rss_kb / (1024.0 * 1024.0), 2)

    rec = json.loads((arm_out / "record.json").read_text(encoding="utf-8"))
    counts = rec.get("counts", {})
    by_status = counts.get("molecules_by_status", {})
    fallbacks = int(by_status.get("fallback", 0))
    timing_s = rec.get("timing_s", {})
    da_info = (rec.get("input") or {}).get("dreams_ana")
    idf_info = (rec.get("input") or {}).get("idf_modcos_ana")
    scored = _score_ranked(arm_out / "ranked.parquet", answers)

    n_mols = len(answers)
    sec_per_mol = round(elapsed / max(n_mols, 1), 2)
    proj_400_l4_min = round((sec_per_mol * 400.0) / 60.0, 1)
    # Conservative 1.5x L4 -> Kaggle 2x T4 scaling (2x T4 has 2 GPUs in parallel for GLACIER/FLARE/ranker!)
    proj_400_2xt4_hr = round((sec_per_mol * 400.0 * 1.5) / 3600.0, 2)

    log(
        f"  [{arm_name}] {elapsed:.1f}s ({sec_per_mol:.2f} s/mol), RSS={peak_rss_gb} GB, VRAM={peak_vram_mb / 1024:.2f} GB, "
        f"fallbacks={fallbacks}, MRR@25={scored['overall']['mrr25']:.4f} "
        f"(Enveda={scored['by_dataset']['enveda_natural_products']['mrr25']:.4f}, "
        f"TIMS={scored['by_dataset']['timsbench_plant_standards']['mrr25']:.4f}), "
        f"proj_400mol_2xT4={proj_400_2xt4_hr:.2f} hr"
    )
    if da_info:
        bs = da_info.get("blend_stats") or {}
        log(
            f"    dreams_ana: covered={da_info.get('n_covered_mols')}/{n_mols} mols "
            f"({da_info.get('n_covered_rows')} rows), scales_source={da_info.get('scales_source')}, "
            f"stdR={bs.get('mean_std_ratio')}, max_err={bs.get('max_abs_std_ratio_err'):.2e}, "
            f"reverted={bs.get('molecules_reverted_degenerate')}, elapsed={da_info.get('elapsed_s')}s"
        )

    return {
        "arm": arm_name,
        "profile": profile,
        "extra_sets": list(extra_sets),
        "wall_seconds": elapsed,
        "seconds_per_mol": sec_per_mol,
        "projected_400mol_l4_minutes": proj_400_l4_min,
        "projected_400mol_kaggle_2xt4_hours_conservative_1p5x": proj_400_2xt4_hr,
        "peak_rss_gb": peak_rss_gb,
        "peak_vram_mb": peak_vram_mb,
        "molecules_by_status": by_status,
        "fallbacks": fallbacks,
        "timing_s": timing_s,
        "dreams_ana": da_info,
        "idf_modcos_ana": idf_info,
        "scores": scored,
    }


def _host_ram_gib() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                return float(ln.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 32.0


def run_phase2_gpu_smoke(smoke_dir: Path, pack_out_dir: Path, processes: int = 8) -> dict[str, Any]:
    t_p2 = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ram_gib = _host_ram_gib()
    eff_procs = min(processes, 2) if ram_gib < 24.0 else processes
    log(
        f"=== PHASE 2: Unmocked 16-Molecule Live GPU stage.py Smoke on {gpu_name} "
        f"(host_ram={ram_gib:.1f} GiB, processes={eff_procs}) ==="
    )

    # Check if native fast_chem .so is loadable on Colab glibc
    fc_so = REPO_ROOT / "build" / "fast_chem" / "_fast_chem_native.so"
    use_fc_so: Path | None = None
    if fc_so.is_file():
        try:
            ctypes.CDLL(str(fc_so))
            use_fc_so = fc_so
            log(f"  _fast_chem_native.so loaded cleanly: {fc_so}")
        except Exception as exc:
            log(f"  _fast_chem_native.so unavailable on Colab glibc ({exc}); using RDKit fallback")

    answers = json.loads((smoke_dir / "answers.json").read_text(encoding="utf-8"))
    cfg_path = pack_out_dir / "dreams_ana_v2_config.json"
    idf_path = REPO_ROOT / "build" / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz"
    smoke_root = Path("/content/smoke_runs")

    arms_spec = [
        ("arm1_base_0494", "w15_0492_anacross", []),
        ("arm2_exp4_lse", "w18_c2a_full16_lse", []),
        (
            "arm3_exp4_lse_exp6_dreams_v2",
            "w18_c2a_full16_lse",
            [f"dreams_ana_config={cfg_path}", "dreams_ana_weight=0.20"],
        ),
        (
            "arm4_exp4_lse_exp6_dreams_v2_exp8_idf",
            "w18_c2a_full16_lse",
            [
                f"dreams_ana_config={cfg_path}",
                "dreams_ana_weight=0.20",
                f"idf_modcos_tables={idf_path}",
                "idf_modcos_weight=0.40",
                "idf_modcos_mode=armC_sqrt_mz",
            ],
        ),
    ]

    results: dict[str, Any] = {}
    for arm_name, prof, sets in arms_spec:
        results[arm_name] = _run_one_stage_arm(
            arm_name, prof, sets, smoke_dir, smoke_root / arm_name, answers,
            processes=eff_procs, fast_chem_so=use_fc_so,
        )

    # Assertions on key production gates
    for aname, res in results.items():
        assert res["fallbacks"] == 0, f"{aname} had {res['fallbacks']} fallbacks!"
        assert res["peak_rss_gb"] < 30.0, f"{aname} exceeded 30 GB RSS: {res['peak_rss_gb']} GB"
    for aname in ("arm3_exp4_lse_exp6_dreams_v2", "arm4_exp4_lse_exp6_dreams_v2_exp8_idf"):
        da = results[aname]["dreams_ana"]
        assert da is not None and da["active"] is True
        assert da["scales_source"] == "index_meta"
        assert da["n_covered_mols"] == 16
        assert da["blend_stats"]["max_abs_std_ratio_err"] < 1e-10
        assert da["blend_stats"]["molecules_reverted_degenerate"] == 0

    # Paired deltas vs base_0494 and vs exp4_lse
    b0 = results["arm1_base_0494"]["scores"]["overall"]["mrr25"]
    b1 = results["arm2_exp4_lse"]["scores"]["overall"]["mrr25"]
    b2 = results["arm3_exp4_lse_exp6_dreams_v2"]["scores"]["overall"]["mrr25"]
    b3 = results["arm4_exp4_lse_exp6_dreams_v2_exp8_idf"]["scores"]["overall"]["mrr25"]

    summary = {
        "schema_version": "w18c_dreams_v2_gpu_stage_smoke_16mol/v1",
        "device": gpu_name,
        "torch_version": torch.__version__,
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "n_molecules": len(answers),
        "n_enveda": sum(1 for v in answers.values() if v["dataset"] == "enveda_natural_products"),
        "n_timsbench": sum(1 for v in answers.values() if v["dataset"] == "timsbench_plant_standards"),
        "n_scans_up16": sum(int(v["n_scans"]) for v in answers.values()),
        "fast_chem_native_active": use_fc_so is not None,
        "headline_mrr25": {
            "arm1_base_0494": b0,
            "arm2_exp4_lse": b1,
            "arm3_exp4_lse_exp6_dreams_v2": b2,
            "arm4_exp4_lse_exp6_dreams_v2_exp8_idf": b3,
            "delta_lse_vs_0494": round(b1 - b0, 6),
            "delta_lse_dreams_vs_0494": round(b2 - b0, 6),
            "delta_lse_dreams_vs_lse": round(b2 - b1, 6),
            "delta_lse_dreams_idf_vs_0494": round(b3 - b0, 6),
        },
        "arms": results,
        "phase2_total_seconds": round(time.time() - t_p2, 1),
    }
    out_json = pack_out_dir / "gpu_stage_smoke_16mol.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(
        f"PHASE 2 DONE in {summary['phase2_total_seconds']}s | MRR@25 (16 mols): "
        f"0.494={b0:.4f}, +LSE={b1:.4f}, +LSE+DreaMSv2={b2:.4f}, +LSE+DreaMSv2+IDF={b3:.4f}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("1", "2", "all"), default="all")
    ap.add_argument("--ab-pack", type=Path, required=True)
    ap.add_argument("--pc-pack", type=Path, required=True)
    ap.add_argument("--smoke-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/ckpts"))
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()

    t_all = time.time()
    if args.phase in ("1", "all"):
        run_phase1_build_index(args.ab_pack, args.pc_pack, args.out_dir, args.ckpt_dir)
    if args.phase in ("2", "all"):
        run_phase2_gpu_smoke(args.smoke_dir, args.out_dir, processes=args.processes)
    log(f"COLAB PHASE {args.phase} COMPLETE in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
