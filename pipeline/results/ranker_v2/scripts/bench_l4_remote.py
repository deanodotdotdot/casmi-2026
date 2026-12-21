"""Remote Colab L4 A/B speed & numerical-parity benchmark for Ranker-v2.

Runs directly on a single Colab L4 GPU (no multi-GB parquet upload needed!):
  1. Downloads verified DreaMS `ssl_model.ckpt` directly from Zenodo (checks exact SHA-256).
  2. Measures exact `ssl_model.ckpt` cosine parity on 256 realistic spectra (m/z 50..999 Da, median 35 peaks) across:
     - Strict FP32 eager (exact CPU/Kaggle inference reference)
     - Exp 2b baseline (bf16 autocast, TF32 off, dense FP32 front_end, eager attention)
     - Sparse front_end (TF32 FP32 ff_fourier) + SDPA (unaligned vs stride-aligned bias)
     - Sparse front_end (sparse_ff_tail=True) + SDPA
     - Sparse front_end (BF16 ff_fourier AFTER strict FP32 cos/sin!) + SDPA
     - + torch.compile (dynamic=True)
  3. Probes CUDA SDPA backend dispatch on L4 (grad=False vs grad=True, unaligned vs stride-aligned bias).
  4. Runs an A/B/C/D/E (+ bonus B=512) training-step wall-clock & VRAM ablation over 50 timed steps (after 10 warmup
     steps) on BOTH normal steps (`B=256`, in-batch negatives) AND curriculum `K=16` steps (`~3,000` unique variable-M
     hard negatives/step), verifying ZERO torch.compile recompilations across dynamic M and frozen->all transition!
  5. Writes compact JSON report to `--out`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/work")

from ranker.data import ADDUCT_VOCAB, N_PEAKS, Batch, SpectrumStore  # noqa: E402
from ranker.loss import info_nce  # noqa: E402
from ranker.model import apply_regime, build_model  # noqa: E402
from ranker.structures import FP_BITS, FingerprintSet  # noqa: E402

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def ensure_dreams_ckpt(dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and sha256_file(dst) == DREAMS_SHA256:
        log(f"Using cached verified {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".ckpt.tmp")
    log(f"Downloading DreaMS ssl_model.ckpt directly on VM from Zenodo -> {dst}...")
    t0 = time.time()
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), DREAMS_URL], check=True)
    got = sha256_file(tmp)
    if got != DREAMS_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ssl_model.ckpt SHA-256 mismatch: {got} != {DREAMS_SHA256}")
    os.replace(tmp, dst)
    log(f"Downloaded & verified ssl_model.ckpt in {time.time() - t0:.1f} s ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def make_synthetic_benchmark_data(n_mols: int = 8192, n_pool: int = 20000, seed: int = 0):
    """Build realistic SpectrumStore (median ~35 peaks, 5..120 peaks, m/z 50..999 Da) + sparse FingerprintSets."""
    rng = np.random.default_rng(seed)
    # Realistic peak-count distribution matching real + Exp 2a timsTOF (median ~35, ~2% > 100 peaks)
    lengths = np.clip(np.round(rng.lognormal(mean=np.log(35.0), sigma=0.55, size=n_mols)).astype(np.int64), 3, 125)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total_peaks = int(offsets[-1])
    precursors = rng.uniform(160.0, 998.0, size=n_mols).astype(np.float64)
    # Make sure high-m/z (500..999 Da) are well represented for Fourier precision check
    precursors[:128] = rng.uniform(500.0, 999.0, size=128)
    mz = np.empty(total_peaks, dtype=np.float32)
    it = rng.exponential(scale=0.15, size=total_peaks).astype(np.float32) + 1e-3
    for i in range(n_mols):
        a, b = int(offsets[i]), int(offsets[i + 1])
        mzs = np.sort(rng.uniform(50.0, precursors[i], size=b - a)).astype(np.float32)
        mz[a:b] = mzs
        it[a:b] /= it[a:b].max()
    adduct = rng.choice([0, 1, 3], size=n_mols, p=[0.50, 0.35, 0.15]).astype(np.int64)
    inst = np.zeros(n_mols, dtype=np.int64)
    energy = np.zeros((n_mols, 31), dtype=np.uint8)
    energy[:, 4] = 1
    store = SpectrumStore(mz, it, offsets, precursors, adduct, inst, energy, np.arange(n_mols, dtype=np.int64), intensity_transform="sqrt")

    def _make_fps(prefix: str, count: int) -> FingerprintSet:
        keys = [f"{prefix}{i:08d}" for i in range(count)]
        nnz = rng.integers(35, 95, size=count, dtype=np.int64)
        fp_off = np.concatenate([[0], np.cumsum(nnz)]).astype(np.int64)
        tot = int(fp_off[-1])
        fp_idx = rng.integers(0, FP_BITS, size=tot, dtype=np.uint16)
        fp_cnt = rng.integers(1, 12, size=tot, dtype=np.uint16)
        mass = rng.uniform(160.0, 998.0, size=count).astype(np.float64)
        return FingerprintSet(keys, fp_off, fp_idx, fp_cnt, mass)

    lib_fps = _make_fps("MOL", n_mols)
    pool_fps = _make_fps("POL", n_pool)
    return store, lib_fps, pool_fps, float(np.median(lengths))


def probe_sdpa_backends(device: torch.device) -> dict:
    """Test which CUDA SDPA kernels run for DreaMS shapes (B=256, H=8, N=101, D=128, bf16) with float bias."""
    results = {}
    B, H, N, D = 256, 8, 101, 128
    from torch.nn.attention import SDPBackend, sdpa_kernel

    for req_grad in (False, True):
        for aligned in (False, True):
            q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
            if aligned:
                pad_n = (N + 7) & ~7
                buf = torch.randn(B, 1, N, pad_n, device=device, dtype=torch.bfloat16, requires_grad=req_grad)
                bias = buf[..., :N]
            else:
                bias = torch.randn(B, 1, N, N, device=device, dtype=torch.bfloat16, requires_grad=req_grad)
            key = f"bias_grad={req_grad}_aligned={aligned}"
            row = {}
            for name, backend in (
                ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
                ("cudnn", SDPBackend.CUDNN_ATTENTION),
                ("flash", SDPBackend.FLASH_ATTENTION),
                ("math", SDPBackend.MATH),
            ):
                try:
                    with sdpa_kernel(backend):
                        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.1)
                        out.sum().backward()
                    torch.cuda.synchronize()
                    row[name] = "ok"
                except Exception as e:
                    row[name] = f"no ({type(e).__name__}: {str(e).splitlines()[0][:120]})"
                q.grad = k.grad = v.grad = None
                if aligned and req_grad:
                    buf.grad = None
                elif not aligned and req_grad:
                    bias.grad = None
            results[key] = row
    return results


def measure_parity(ckpt_path: Path, store: SpectrumStore, device: torch.device) -> dict:
    """Measure exact ssl_model.ckpt cosine parity on 256 realistic spectra (including 128 at m/z 500..999 Da)."""
    batch = store.batch(np.arange(256, dtype=np.int64), fast=True).to(device)
    model = build_model(ckpt_path, log=lambda *_: None, mixed_precision=True).to(device).eval()

    def _run(use_amp: bool, tf32: bool, **fast_kw) -> torch.Tensor:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        model.configure_fast_path(**fast_kw)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.encode_spectra(batch)
        torch.cuda.synchronize()
        return out.float().cpu()

    ref_fp32 = _run(use_amp=False, tf32=False, sparse_front_end=False, use_sdpa=False)
    ref_base = _run(use_amp=True, tf32=False, sparse_front_end=False, use_sdpa=False)

    variants = {
        "baseline_bf16_eager": dict(use_amp=True, tf32=False, sparse_front_end=False, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=False, sdpa_align_bias=False, compile_model=False),
        "sparse_tf32_eager": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=False, sdpa_align_bias=False, compile_model=False),
        "sparse_tf32_sdpa": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, compile_model=False),
        "sparse_tail_tf32_sdpa": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=True, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, compile_model=False),
        "sparse_bf16ff_sdpa": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=True, use_sdpa=True, sdpa_align_bias=True, compile_model=False),
        "sparse_tf32_sdpa_compile": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, compile_model=True),
        "sparse_bf16ff_sdpa_compile": dict(use_amp=True, tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=True, use_sdpa=True, sdpa_align_bias=True, compile_model=True),
    }

    def _stats(a: torch.Tensor, b: torch.Tensor) -> dict:
        cos = (a * b).sum(dim=-1)
        return {
            "cosine_mean": round(float(cos.mean()), 6),
            "cosine_min": round(float(cos.min()), 6),
            "cosine_p01": round(float(torch.quantile(cos, 0.01)), 6),
            "max_abs_diff": round(float((a - b).abs().max()), 6),
            "has_nan": bool(not torch.isfinite(a).all()),
        }

    out = {}
    for name, kw in variants.items():
        y = _run(**kw)
        out[name] = {
            "vs_strict_fp32": _stats(y, ref_fp32),
            "vs_baseline_bf16": _stats(y, ref_base),
        }
        log(
            f"  parity {name:28s}: vs_fp32 cos_mean={out[name]['vs_strict_fp32']['cosine_mean']:.6f} "
            f"(min={out[name]['vs_strict_fp32']['cosine_min']:.6f}) | "
            f"vs_base cos_mean={out[name]['vs_baseline_bf16']['cosine_mean']:.6f} "
            f"(min={out[name]['vs_baseline_bf16']['cosine_min']:.6f})"
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def benchmark_arm(
    name: str,
    ckpt_path: Path,
    store: SpectrumStore,
    lib_fps: FingerprintSet,
    pool_fps: FingerprintSet,
    device: torch.device,
    *,
    batch_size: int = 256,
    curriculum: bool = False,
    tf32: bool = False,
    sparse_front_end: bool = False,
    sparse_ff_tail: bool = False,
    ff_fourier_bf16: bool = False,
    use_sdpa: bool = False,
    sdpa_align_bias: bool = False,
    fused_adamw: bool = False,
    fast_data: bool = False,
    prefetch: bool = False,
    defer_sync: bool = False,
    compile_model: bool = False,
    warmup_steps: int = 10,
    timed_steps: int = 50,
    profile_stages: bool = False,
) -> dict:
    """Measure end-to-end training step wall-clock time, peak VRAM, and Dynamo recompile count."""
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    model = build_model(ckpt_path, log=lambda *_: None, mixed_precision=True).to(device)
    apply_regime(model.spectrum_encoder, "all")
    model.train()
    model.configure_fast_path(
        sparse_front_end=sparse_front_end,
        sparse_ff_tail=sparse_ff_tail,
        ff_fourier_bf16=ff_fourier_bf16,
        use_sdpa=use_sdpa,
        sdpa_align_bias=sdpa_align_bias,
        compile_model=compile_model,
    )
    groups = [
        {"params": model.spectrum_encoder.pretrained_parameters(), "lr": 1e-5},
        {"params": model.spectrum_encoder.new_parameters() + list(model.structure_encoder.parameters()), "lr": 1e-3},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.01, fused=fused_adamw)

    n_mols = len(store)
    n_pool = len(pool_fps)
    mol_keys = lib_fps.keys
    pool_keys = pool_fps.keys
    mol_fp_idx = np.arange(n_mols, dtype=np.int64)
    pool_fp_idx = np.arange(n_pool, dtype=np.int64)
    rng = np.random.default_rng(123)

    # Pre-generate deterministic step specifications (varying M ~2,600..3,400 when curriculum=True!)
    total_steps = warmup_steps + timed_steps
    neg_base = int(round(batch_size * 11.7))  # ~3,000 for B=256, ~6,000 for B=512
    step_specs = []
    for s in range(total_steps):
        mols = rng.choice(n_mols, batch_size, replace=False).astype(np.int64)
        neg_rows = rng.choice(n_pool, int(rng.integers(int(neg_base * 0.87), int(neg_base * 1.13))), replace=False).astype(np.int64) if curriculum else None
        step_specs.append((mols, neg_rows))

    def _prep_one(idx: int):
        mols, neg_rows = step_specs[idx]
        step_rng = np.random.default_rng(1000 + idx)
        batch_cpu = store.batch(mols, condition_dropout=0.1, rng=step_rng, energy_dropout=0.5, fast=fast_data)
        if fast_data:
            feats_cpu = lib_fps.tensor(mol_fp_idx[mols], by_key=False)
            negs_cpu = pool_fps.tensor(pool_fp_idx[neg_rows], by_key=False) if neg_rows is not None else None
        else:
            feats_cpu = lib_fps.tensor([mol_keys[i] for i in mols], by_key=True)
            negs_cpu = pool_fps.tensor([pool_keys[i] for i in neg_rows], by_key=True) if neg_rows is not None else None
        if prefetch:
            batch_cpu = batch_cpu.pin_memory()
            feats_cpu = feats_cpu.pin_memory()
            if negs_cpu is not None:
                negs_cpu = negs_cpu.pin_memory()
        return batch_cpu, feats_cpu, negs_cpu

    def _make_iter():
        if not prefetch:
            for idx in range(total_steps):
                yield idx, _prep_one(idx)
            return
        q: queue.Queue = queue.Queue(maxsize=2)
        stop = threading.Event()

        def _worker():
            try:
                for idx in range(total_steps):
                    if stop.is_set():
                        return
                    q.put(("ok", idx, _prep_one(idx)))
                q.put(("done", None, None))
            except BaseException as exc:
                q.put(("err", None, exc))

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                kind, idx, payload = q.get()
                if kind == "ok":
                    yield idx, payload
                elif kind == "done":
                    break
                else:
                    raise payload
        finally:
            stop.set()
            th.join(timeout=5.0)

    non_blocking = prefetch
    pending_losses = []
    stage_ms = {k: 0.0 for k in ("data_wait", "h2d", "front_end", "transformer", "struct_enc", "neg_enc", "loss", "backward", "opt_step")}

    t_compile_start = time.perf_counter()
    t_timed_start = None
    dynamo_after_warmup = None
    it = _make_iter()
    prev_t = time.perf_counter()

    for idx, (batch_cpu, feats_cpu, negs_cpu) in it:
        t_after_data = time.perf_counter()
        if idx == warmup_steps:
            torch.cuda.synchronize()
            t_compile_end = time.perf_counter()
            if compile_model:
                dynamo_after_warmup = {
                    "frames_total": int(torch._dynamo.utils.counters["frames"]["total"]),
                    "frames_ok": int(torch._dynamo.utils.counters["frames"]["ok"]),
                    "graph_breaks": int(sum(torch._dynamo.utils.counters["graph_break"].values())),
                    "recompiles": int(sum(torch._dynamo.utils.counters["recompiles"].values())) if "recompiles" in torch._dynamo.utils.counters else 0,
                }
            t_timed_start = time.perf_counter()
            prev_t = t_timed_start

        if profile_stages and idx >= warmup_steps:
            stage_ms["data_wait"] += (t_after_data - prev_t) * 1000.0
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
            ev[0].record()

        batch = batch_cpu.to(device, non_blocking=non_blocking)
        feats = feats_cpu.to(device, non_blocking=non_blocking)
        negs = negs_cpu.to(device, non_blocking=non_blocking) if negs_cpu is not None else None
        if profile_stages and idx >= warmup_steps:
            ev[1].record()

        with model.autocast(device):
            if profile_stages and idx >= warmup_steps:
                spec_t = batch.spec
                x_fe, sums_fe = model.spectrum_encoder.front_end(spec_t)
                ev[2].record()
                mask = model.spectrum_encoder.backbone.padding_mask(spec_t)
                tok = model.spectrum_encoder.tokens(batch.adduct, batch.instrument, batch.energy)
                x_in = torch.cat([x_fe[:, :1] + tok.sum(dim=1, keepdim=True).to(x_fe.dtype), x_fe[:, 1:]], dim=1)
                bias = model.spectrum_encoder.backbone.attention_bias(sums_fe)
                te = model.spectrum_encoder._compiled.get("transformer")
                if te is None:
                    te = model.spectrum_encoder.backbone.transformer_encoder
                h = te(x_in, mask, bias)
                spec = F.normalize(h[:, 0].float(), dim=-1)
                ev[3].record()
                struct = model.encode_structures(feats)
                ev[4].record()
                neg = model.encode_structures(negs) if negs is not None else None
                ev[5].record()
            else:
                spec = model.encode_spectra(batch)
                struct = model.encode_structures(feats)
                neg = model.encode_structures(negs) if negs is not None else None

        loss = info_nce(spec, struct, model.temperature(), neg, None, check_diagonal=False)
        if profile_stages and idx >= warmup_steps:
            ev[6].record()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0)
        if profile_stages and idx >= warmup_steps:
            ev[7].record()
        opt.step()
        if profile_stages and idx >= warmup_steps:
            ev[8].record()
            torch.cuda.synchronize()
            for k, e0, e1 in zip(("h2d", "front_end", "transformer", "struct_enc", "neg_enc", "loss", "backward", "opt_step"), ev[:-1], ev[1:]):
                stage_ms[k] += e0.elapsed_time(e1)

        if defer_sync:
            pending_losses.append(loss.detach())
            if (idx + 1) % 20 == 0:
                _ = torch.stack(pending_losses).cpu().tolist()
                pending_losses.clear()
        else:
            _ = loss.item()
        prev_t = time.perf_counter()

    if pending_losses:
        _ = torch.stack(pending_losses).cpu().tolist()
    torch.cuda.synchronize()
    t_timed_end = time.perf_counter()

    warmup_s = t_compile_end - t_compile_start
    timed_s = t_timed_end - t_timed_start
    s_per_step = timed_s / timed_steps
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    res = {
        "name": name,
        "batch_size": batch_size,
        "curriculum": curriculum,
        "s_per_step": round(s_per_step, 4),
        "samples_per_sec": round(batch_size / s_per_step, 1),
        "warmup_s": round(warmup_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
    }
    if compile_model:
        dynamo_end = {
            "frames_total": int(torch._dynamo.utils.counters["frames"]["total"]),
            "frames_ok": int(torch._dynamo.utils.counters["frames"]["ok"]),
            "graph_breaks": int(sum(torch._dynamo.utils.counters["graph_break"].values())),
            "recompiles": int(sum(torch._dynamo.utils.counters["recompiles"].values())) if "recompiles" in torch._dynamo.utils.counters else 0,
        }
        res["dynamo_after_warmup"] = dynamo_after_warmup
        res["dynamo_after_timed"] = dynamo_end
        res["timed_new_frames"] = dynamo_end["frames_total"] - dynamo_after_warmup["frames_total"]
        res["timed_new_recompiles"] = dynamo_end["recompiles"] - dynamo_after_warmup["recompiles"]
    if profile_stages:
        res["stage_ms_per_step"] = {k: round(v / timed_steps, 2) for k, v in stage_ms.items()}

    log(
        f"  [{name:34s}] B={batch_size} curr={int(curriculum)} -> {s_per_step:.4f} s/step "
        f"({res['samples_per_sec']:6.1f} samp/s), VRAM={peak_vram_gb:.2f} GB, warmup={warmup_s:.1f}s"
        + (f", timed_new_frames={res['timed_new_frames']}" if compile_model else "")
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def test_warmup_transition_compile(ckpt_path: Path, store: SpectrumStore, lib_fps: FingerprintSet, device: torch.device) -> dict:
    """Verify frozen (epoch 0) -> all (epoch 1) transition works cleanly with torch.compile + fused AdamW."""
    torch._dynamo.reset()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_model(ckpt_path, log=lambda *_: None, mixed_precision=True).to(device)
    model.configure_fast_path(sparse_front_end=True, use_sdpa=True, sdpa_align_bias=True, compile_model=True)
    apply_regime(model.spectrum_encoder, "frozen")
    model.train()
    model.spectrum_encoder.backbone.eval()
    groups = [
        {"params": model.spectrum_encoder.pretrained_parameters(), "lr": 1e-5},
        {"params": model.spectrum_encoder.new_parameters() + list(model.structure_encoder.parameters()), "lr": 1e-3},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    losses = []
    for phase in ("frozen", "all", "eval"):
        if phase == "all":
            apply_regime(model.spectrum_encoder, "all")
            model.train()
        elif phase == "eval":
            model.eval()
        for bsz in (256, 173):  # include partial last batch!
            mols = np.arange(bsz, dtype=np.int64)
            batch = store.batch(mols, fast=True).to(device)
            feats = lib_fps.tensor(mols, by_key=False).to(device)
            if phase == "eval":
                with torch.no_grad(), model.autocast(device):
                    s = model.encode_spectra(batch)
                    t = model.encode_structures(feats)
                assert torch.isfinite(s).all() and torch.isfinite(t).all()
            else:
                with model.autocast(device):
                    s = model.encode_spectra(batch)
                    t = model.encode_structures(feats)
                loss = info_nce(s, t, model.temperature())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
    # Verify state_dict has zero _orig_mod keys
    bad_keys = [k for k in model.state_dict() if "_orig_mod" in k]
    assert not bad_keys, f"contaminated state_dict keys: {bad_keys[:5]}"
    torch.cuda.synchronize()
    frames = int(torch._dynamo.utils.counters["frames"]["total"])
    breaks = int(sum(torch._dynamo.utils.counters["graph_break"].values()))
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {"ok": True, "losses": [round(x, 4) for x in losses], "total_frames_across_frozen_all_eval_and_partial": frames, "graph_breaks": breaks, "clean_state_dict": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/bench_l4_results.json")
    ap.add_argument("--ckpt", default="/content/ssl_model.ckpt")
    ap.add_argument("--timed-steps", type=int, default=50)
    ap.add_argument("--warmup-steps", type=int, default=10)
    args = ap.parse_args()

    device = torch.device("cuda")
    t_total = time.time()
    hw = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "cpu_count": os.cpu_count(),
    }
    log(f"Hardware: {hw}")

    ckpt_path = ensure_dreams_ckpt(Path(args.ckpt))
    store, lib_fps, pool_fps, median_peaks = make_synthetic_benchmark_data()
    log(f"Synthetic benchmark data ready: {len(store):,} spectra (median {median_peaks:.0f} peaks), {len(pool_fps):,} pool fps")

    log("=== 1. Probing CUDA SDPA backends ===")
    sdpa_probe = probe_sdpa_backends(device)
    log(json.dumps(sdpa_probe, indent=2))

    log("=== 2. Measuring exact ssl_model.ckpt cosine parity (256 spectra, m/z up to 999 Da) ===")
    parity = measure_parity(ckpt_path, store, device)
    bf16_ff_passes_parity = (
        parity["sparse_bf16ff_sdpa"]["vs_strict_fp32"]["cosine_mean"] >= 0.9999
        and parity["sparse_bf16ff_sdpa"]["vs_strict_fp32"]["cosine_min"] >= 0.999
    )
    log(f"BF16 ff_fourier parity gate (>=0.9999 mean vs fp32): {'PASS' if bf16_ff_passes_parity else 'FAIL (keep TF32 FP32!)'}")

    log("=== 3. Running L4 wall-clock A/B/C/D/E ablation (normal + curriculum K=16) ===")
    arms_spec = [
        ("A_baseline_eager", dict(tf32=False, sparse_front_end=False, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=False, sdpa_align_bias=False, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False, profile_stages=True)),
        ("B1_tf32_sparse_fe", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=False, sdpa_align_bias=False, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False)),
        ("B2_tf32_sparse_fe_tail", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=True, ff_fourier_bf16=False, use_sdpa=False, sdpa_align_bias=False, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False)),
        ("B3_bf16ff_sparse_fe", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=True, use_sdpa=False, sdpa_align_bias=False, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False)),
        ("C1_plus_sdpa_unaligned", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=False, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False)),
        ("C2_plus_sdpa_aligned", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, fused_adamw=False, fast_data=False, prefetch=False, defer_sync=False, compile_model=False)),
        ("D_plus_fused_prefetch_defer", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, fused_adamw=True, fast_data=True, prefetch=True, defer_sync=True, compile_model=False)),
        ("E1_plus_compile_tf32ff", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=False, use_sdpa=True, sdpa_align_bias=True, fused_adamw=True, fast_data=True, prefetch=True, defer_sync=True, compile_model=True, profile_stages=True)),
        ("E2_plus_compile_bf16ff", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=False, ff_fourier_bf16=True, use_sdpa=True, sdpa_align_bias=True, fused_adamw=True, fast_data=True, prefetch=True, defer_sync=True, compile_model=True, profile_stages=True)),
        ("E3_plus_compile_bf16ff_tail", dict(tf32=True, sparse_front_end=True, sparse_ff_tail=True, ff_fourier_bf16=True, use_sdpa=True, sdpa_align_bias=True, fused_adamw=True, fast_data=True, prefetch=True, defer_sync=True, compile_model=True)),
    ]

    normal_results = []
    for name, kw in arms_spec:
        normal_results.append(benchmark_arm(name, ckpt_path, store, lib_fps, pool_fps, device, batch_size=256, curriculum=False, warmup_steps=args.warmup_steps, timed_steps=args.timed_steps, **kw))

    curriculum_arms = [
        ("A_baseline_eager", arms_spec[0][1]),
        ("D_plus_fused_prefetch_defer", arms_spec[6][1]),
        ("E1_plus_compile_tf32ff", arms_spec[7][1]),
        ("E2_plus_compile_bf16ff", arms_spec[8][1]),
        ("E3_plus_compile_bf16ff_tail", arms_spec[9][1]),
    ]
    curriculum_results = []
    for name, kw in curriculum_arms:
        curriculum_results.append(benchmark_arm(name, ckpt_path, store, lib_fps, pool_fps, device, batch_size=256, curriculum=True, warmup_steps=args.warmup_steps, timed_steps=args.timed_steps, **kw))

    log("=== 4. Bonus: Testing batch_size=512 on L4 24 GB VRAM ===")
    b512_results = {}
    best_bf16 = bf16_ff_passes_parity
    for curr in (False, True):
        key = "curriculum_k16" if curr else "normal"
        try:
            b512_results[key] = benchmark_arm(
                f"F_b512_{key}", ckpt_path, store, lib_fps, pool_fps, device,
                batch_size=512, curriculum=curr, tf32=True, sparse_front_end=True, sparse_ff_tail=False,
                ff_fourier_bf16=best_bf16, use_sdpa=True, sdpa_align_bias=True, fused_adamw=True,
                fast_data=True, prefetch=True, defer_sync=True, compile_model=True,
                warmup_steps=args.warmup_steps, timed_steps=30,
            )
        except Exception as e:
            b512_results[key] = {"error": f"{type(e).__name__}: {e}"}
            gc.collect()
            torch.cuda.empty_cache()

    log("=== 5. Verifying frozen -> all -> eval + partial batch transition with torch.compile ===")
    transition = test_warmup_transition_compile(ckpt_path, store, lib_fps, device)
    log(f"Transition check: {transition}")

    out = {
        "hardware": hw,
        "median_peaks": median_peaks,
        "sdpa_probe": sdpa_probe,
        "parity": parity,
        "bf16_ff_passes_parity_gate": bf16_ff_passes_parity,
        "normal_b256": normal_results,
        "curriculum_k16_b256": curriculum_results,
        "bonus_b512": b512_results,
        "warmup_transition_compile": transition,
        "elapsed_s": round(time.time() - t_total, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    log(f"BENCH_L4_DONE in {out['elapsed_s']} s -> {args.out}")


if __name__ == "__main__":
    main()
