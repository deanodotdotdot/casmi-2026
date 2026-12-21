#!/usr/bin/env python3
"""Remote Colab GPU worker for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2).

Reuses Exp 1's ALREADY-COMPUTED dev04 query embeddings (`dreams_emb_q_f16.npy`, `ms2ds_v4_q_f16.npy`)
and embeds ONLY the NEW permitted NIST-free reference spectra:
  - Pool B (real_ext): 846 MetaSci timsTOF Pro 2 + 7,979 diverse ExtLib gapfill spectra
  - Pool C (coconut_glacier): 419,221 pos + 419,221 neg unannotated COCONUT 2.0 GLACIER v2 spectra
  - Plus 73 repaired timsbench up_to_16 query scans for ms2ds_v4 polarity metadata.

Verifies:
  - MD5 + SHA-256 of downloaded checkpoints (Zenodo 10997887 DreaMS, Zenodo 17826815 MS2DeepScore 2 v4)
  - Strictly `weights_only=True` safe loading (ZERO unrestricted pickle!)
  - FP32 vs BF16-SDPA parity AND exact cosine parity vs Exp 1's precomputed `dreams_emb_q_f16.npy`!
  - Exact FP32-matmul Top-256 neighbor tables for Pool B and Pool C across all_samepol, win200_samepol, win300_samepol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
try:
    from _dreams import FeedForward, FourierFeatures, TransformerEncoder  # noqa: E402
except ImportError:
    for cand in (SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 3 else SCRIPT_DIR, Path("/content/repo")):
        if (cand / "pipeline" / "flare" / "_dreams.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from pipeline.flare._dreams import FeedForward, FourierFeatures, TransformerEncoder  # noqa: E402

CHECKPOINTS = {
    "dreams_emb": {
        "urls": [
            "https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model.ckpt",
            "https://zenodo.org/records/10997887/files/embedding_model.ckpt?download=1",
        ],
        "filename": "dreams_embedding_model.ckpt",
        "expected_md5": "4f6913c242b219b75e667dd1ed5add59",
        "expected_sha256": "630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4",
    },
    "ms2ds_v4": {
        "urls": [
            "https://zenodo.org/records/17826815/files/ms2deepscore_model.pt?download=1",
        ],
        "settings_url": "https://zenodo.org/records/17826815/files/settings.json?download=1",
        "filename": "ms2ds_v4_model.pt",
        "settings_filename": "ms2ds_v4_settings.json",
        "expected_md5": "2150e186969862e276287b2b958b9273",
        "expected_sha256": "d62426d95a0d167f638643a90ea09ccb6d7f4340be7588bc8e65a052f46cd6f0",
    },
}

DEFAULT_DREAMS_ARGS = {
    "d_fourier": 980,
    "d_peak": 44,
    "d_mz_token": 0,
    "n_layers": 7,
    "n_heads": 8,
    "fourier_strategy": "lin_float_int",
    "fourier_num_freqs": None,
    "fourier_min_freq": None,
    "fourier_trainable": False,
    "ff_fourier_depth": 5,
    "ff_fourier_d": 512,
    "ff_peak_depth": 1,
    "dropout": 0.1,
    "att_dropout": 0.1,
    "ff_dropout": 0.1,
    "residual_dropout": 0.1,
    "no_ffs_bias": False,
    "no_transformer_bias": True,
    "pre_norm": True,
    "scnorm": False,
    "attn_mech": "dot-product",
    "charge_feature": False,
    "graphormer_mz_diffs": True,
    "graphormer_parametrized": False,
    "vanilla_transformer": False,
    "max_mz": 1000.0,
    "prec_intens": 1.1,
    "max_tbxic_stdev": 1e-4,
    "attention_mask_mode": "legacy_query",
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


def download_checked(urls: list[str], dst: Path, expected_md5: str | None = None, expected_sha256: str | None = None) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        md5, sha, sz = hash_file(dst)
        if (expected_md5 is None or md5 == expected_md5) and (expected_sha256 is None or sha == expected_sha256):
            log(f"  reusing cached {dst.name} ({sz / 1e6:.1f} MB, sha256={sha[:12]})")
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
            if expected_md5 is not None and md5 != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {url}: got {md5}, expected {expected_md5}")
            if expected_sha256 is not None and sha != expected_sha256:
                raise RuntimeError(f"SHA256 mismatch for {url}: got {sha}, expected {expected_sha256}")
            tmp.replace(dst)
            log(f"  downloaded {dst.name} ({sz / (1024*1024):.1f} MB in {time.time()-t0:.1f}s, sha256={sha[:16]})")
            return {"url": url, "bytes": sz, "md5": md5, "sha256": sha}
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            log(f"  download failed from {url}: {exc}")
    raise RuntimeError(f"Failed to download {dst.name}: {last_err}")


class _Inert:
    def __init__(self, *args, **kwargs):
        self._args = args

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _DataFormatA(_Inert): pass
class _SpectrumPreprocessor(_Inert): pass
class _DreamsCls(_Inert): pass
class _ContrastiveHeadCls(_Inert): pass


_DREAMS_SAFE = [
    (argparse.Namespace, "argparse.Namespace"),
    (pathlib.PosixPath, "pathlib.PosixPath"),
    (pathlib.WindowsPath, "pathlib.WindowsPath"),
    (_DataFormatA, "msml.utils.dformats.DataFormatA"),
    (_SpectrumPreprocessor, "msml.utils.data.SpectrumPreprocessor"),
    (_DataFormatA, "dreams.utils.dformats.DataFormatA"),
    (_SpectrumPreprocessor, "dreams.utils.data.SpectrumPreprocessor"),
    (_DreamsCls, "dreams.models.dreams.dreams.DreaMS"),
    (_DreamsCls, "msml.models.dreams.dreams.DreaMS"),
    (_ContrastiveHeadCls, "dreams.models.heads.heads.ContrastiveHead"),
    (_ContrastiveHeadCls, "msml.models.heads.heads.ContrastiveHead"),
]


def _plain(val: Any) -> Any:
    if isinstance(val, argparse.Namespace):
        return {k: _plain(v) for k, v in vars(val).items()}
    if isinstance(val, _Inert):
        return {k: _plain(v) for k, v in vars(val).items() if not k.startswith("_")}
    if isinstance(val, pathlib.PurePath):
        return str(val)
    if isinstance(val, (list, tuple)):
        return [_plain(v) for v in val]
    if isinstance(val, dict):
        return {k: _plain(v) for k, v in val.items()}
    return val


def read_dreams_ckpt_safe(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    safe_list = list(_DREAMS_SAFE)
    seen_globals = {g for _, g in safe_list}
    allowed_prefixes = ("dreams.", "msml.", "pathlib.", "argparse.", "collections.", "pytorch_lightning.", "lightning.")
    ckpt = None
    for attempt in range(12):
        try:
            with torch.serialization.safe_globals(safe_list):
                ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
            break
        except Exception as exc:
            extra = re.findall(r"GLOBAL\s+([A-Za-z0-9_.]+\.[A-Za-z0-9_]+)", str(exc))
            added = []
            for gname in sorted(set(extra)):
                if gname in seen_globals:
                    continue
                if not any(gname.startswith(pref) for pref in allowed_prefixes):
                    raise RuntimeError(f"Refusing unexpected pickled global {gname!r} in {path}") from exc
                cls = type(f"_Inert_{len(safe_list)}", (_Inert,), {})
                safe_list.append((cls, gname))
                seen_globals.add(gname)
                added.append(gname)
            if not added:
                raise
            log(f"  [safe_load attempt {attempt+1}] inert stand-ins: {added}")
    if ckpt is None:
        raise RuntimeError(f"Exhausted safe_globals loading {path}")
    hp = ckpt.get("hyper_parameters", {})
    args = _plain(hp.get("args", {})) if isinstance(hp, dict) else {}
    if not isinstance(args, dict):
        args = {}
    preproc = _plain(hp.get("spec_preproc", {})) if isinstance(hp, dict) else {}
    if not isinstance(preproc, dict):
        preproc = {}
    dformat = args.pop("dformat", None) or preproc.get("dformat") or {}
    if not isinstance(dformat, dict):
        dformat = {}
    args.setdefault("max_mz", dformat.get("max_mz", DEFAULT_DREAMS_ARGS["max_mz"]))
    args.setdefault("max_tbxic_stdev", dformat.get("max_tbxic_stdev", DEFAULT_DREAMS_ARGS["max_tbxic_stdev"]))
    args.setdefault("prec_intens", preproc.get("prec_intens", DEFAULT_DREAMS_ARGS["prec_intens"]))
    return args, dict(ckpt["state_dict"])


class DreamsEmbeddingModel(nn.Module):
    def __init__(self, args_dict: dict[str, Any]):
        super().__init__()
        a = dict(DEFAULT_DREAMS_ARGS)
        a.update({k: v for k, v in (args_dict or {}).items() if k in DEFAULT_DREAMS_ARGS})
        ns = SimpleNamespace(**a)
        ns.d_model = sum(d for d in [ns.d_fourier, ns.d_peak, ns.d_mz_token] if d)
        ns.d_graphormer_params = 0
        if isinstance(ns.ff_fourier_d, str) and ns.ff_fourier_d.isdigit():
            ns.ff_fourier_d = int(ns.ff_fourier_d)
        self.args = ns
        self.d_model = ns.d_model
        self.max_mz = float(ns.max_mz)
        self.prec_intens = float(ns.prec_intens)
        self.graphormer = bool(ns.graphormer_mz_diffs)
        self.fourier_enc = FourierFeatures(
            strategy=ns.fourier_strategy,
            num_freqs=ns.fourier_num_freqs,
            x_min=ns.max_tbxic_stdev if not ns.fourier_min_freq else ns.fourier_min_freq,
            x_max=ns.max_mz,
            trainable=ns.fourier_trainable,
        )
        self.ff_fourier = FeedForward(
            in_dim=self.fourier_enc.num_features(),
            out_dim=ns.d_fourier,
            dropout=ns.dropout,
            depth=ns.ff_fourier_depth,
            hidden_dim=ns.ff_fourier_d,
            bias=not ns.no_ffs_bias,
        )
        self.ff_peak = FeedForward(
            in_dim=2,
            hidden_dim=ns.d_peak,
            out_dim=ns.d_peak,
            depth=ns.ff_peak_depth,
            dropout=ns.dropout,
            bias=not ns.no_ffs_bias,
        )
        self.transformer_encoder = TransformerEncoder(ns)
        self.head = nn.Linear(self.d_model, self.d_model, bias=True)
        self.register_buffer("mz_scale", torch.tensor([self.max_mz, 1.0]), persistent=False)

    def load_contrastive_state(self, state: dict[str, torch.Tensor]) -> dict[str, Any]:
        mapped: dict[str, torch.Tensor] = {}
        dropped: list[str] = []
        own = set(self.state_dict())
        for k, v in state.items():
            k2 = k[len("backbone."):] if k.startswith("backbone.") else k
            if k2 in own:
                mapped[k2] = v.to(torch.float32) if v.is_floating_point() else v
            else:
                dropped.append(k)
        missing = own - set(mapped)
        if missing:
            raise KeyError(f"DreaMS missing keys: {sorted(missing)[:10]}")
        self.load_state_dict(mapped, strict=True)
        return {"loaded_keys": len(mapped), "dropped_keys": sorted(dropped)}

    def forward(self, spec: torch.Tensor, *, amp_dtype: torch.dtype | None = torch.bfloat16) -> torch.Tensor:
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec_f = spec.float()
            peak_embs = self.ff_peak(spec_f / self.mz_scale)
            fourier = self.ff_fourier(self.fourier_enc(spec_f[..., [0]])).float()
            x = torch.cat([peak_embs, fourier], dim=-1)
            sums = fourier.sum(-1) if self.graphormer else None
            bias = (sums.unsqueeze(2) - sums.unsqueeze(1)).unsqueeze(-1) if sums is not None else None
            pad_mask = spec_f[:, :, 0] == 0
        if amp_dtype is not None and spec.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                h = self.transformer_encoder(x.to(amp_dtype), pad_mask, bias)
        else:
            with torch.autocast(device_type=spec.device.type, enabled=False):
                h = self.transformer_encoder(x, pad_mask, bias)
        with torch.autocast(device_type=spec.device.type, enabled=False):
            out = self.head(h[:, 0, :].float())
            return F.normalize(out, dim=-1, eps=1e-8)


def build_dreams_batch(
    indices: np.ndarray,
    ptr: np.ndarray,
    mz_all: np.ndarray,
    it_all: np.ndarray,
    prec_all: np.ndarray,
    n_peaks: int = 100,
    prec_intens: float = 1.1,
) -> np.ndarray:
    B = len(indices)
    out = np.zeros((B, n_peaks + 1, 2), dtype=np.float32)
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


class MS2DS2Encoder(nn.Module):
    def __init__(self, settings: dict[str, Any]):
        super().__init__()
        self.min_mz = float(settings["min_mz"])
        self.max_mz = float(settings["max_mz"])
        self.mz_bin_width = float(settings["mz_bin_width"])
        self.intensity_scaling = float(settings["intensity_scaling"])
        self.num_bins = int(round((self.max_mz - self.min_mz) / self.mz_bin_width))
        self.base_dims = [int(x) for x in settings["base_dims"]]
        self.embedding_dim = int(settings["embedding_dim"])
        self.additional_metadata = settings.get("additional_metadata", [])
        self.n_meta = len(self.additional_metadata)
        act_cls = {"relu": nn.ReLU, "lrelu": nn.LeakyReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}[
            str(settings.get("activation_function", "relu")).lower()
        ]
        self.dense_layers = nn.ModuleList()
        in_d = self.num_bins + self.n_meta
        for out_d in self.base_dims:
            self.dense_layers.append(nn.Sequential(nn.Linear(in_d, out_d), act_cls()))
            in_d = out_d
        self.embedding_layer = nn.Sequential(nn.Linear(in_d, self.embedding_dim), nn.Tanh())

    def load_ms2ds_state(self, state: dict[str, torch.Tensor]) -> dict[str, Any]:
        own = set(self.state_dict())
        mapped = {}
        dropped = []
        for k, v in state.items():
            k2 = k[len("encoder."):] if k.startswith("encoder.") else k
            if k2 in own:
                mapped[k2] = v.to(torch.float32) if v.is_floating_point() else v
            else:
                dropped.append(k)
        missing = own - set(mapped)
        if missing:
            raise KeyError(f"MS2DS2 missing keys: {sorted(missing)[:10]}")
        self.load_state_dict(mapped, strict=True)
        return {"loaded_keys": len(mapped), "dropped_keys": sorted(dropped)}

    def forward(self, binned: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        x = torch.cat([meta, binned], dim=1)
        for layer in self.dense_layers:
            x = layer(x)
        x = self.embedding_layer(x)
        return F.normalize(x, dim=-1, eps=1e-6)


def load_ms2ds_safe(ckpt_path: Path, settings_path: Path) -> tuple[MS2DS2Encoder, dict[str, Any]]:
    safe_list: list[tuple[Any, str]] = []
    seen: set[str] = set()
    allowed_prefixes = ("ms2deepscore.", "collections.")
    ckpt = None
    for attempt in range(6):
        try:
            with torch.serialization.safe_globals(safe_list):
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            break
        except Exception as exc:
            extra = re.findall(r"GLOBAL\s+([A-Za-z0-9_.]+\.[A-Za-z0-9_]+)", str(exc))
            added = []
            for gname in sorted(set(extra)):
                if gname in seen:
                    continue
                if not any(gname.startswith(pref) for pref in allowed_prefixes):
                    raise RuntimeError(f"Refusing unexpected pickled global {gname!r} in {ckpt_path}") from exc
                cls = type(f"_InertMS2DS_{len(safe_list)}", (_Inert,), {})
                safe_list.append((cls, gname))
                seen.add(gname)
                added.append(gname)
            if not added:
                raise
    if ckpt is None:
        raise RuntimeError(f"Could not safely load {ckpt_path}")
    settings = json.loads(settings_path.read_text())
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    add_meta = settings.get("additional_metadata", [])
    assert len(add_meta) == 2 and add_meta[0][1].get("metadata_field") == "ionmode" and add_meta[1][1].get("metadata_field") == "precursor_mz"
    model = MS2DS2Encoder(settings)
    linfo = model.load_ms2ds_state(state)
    return model, {"settings_summary": {k: settings.get(k) for k in ("base_dims", "embedding_dim", "min_mz", "max_mz", "mz_bin_width", "intensity_scaling", "activation_function", "additional_metadata")}, **linfo}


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
    B = len(indices)
    pol_b = (pol_all[indices] > 0).astype(np.float32)
    prec_b = ((prec_all[indices].astype(np.float64) - prec_mean) / prec_std).astype(np.float32)
    meta = torch.from_numpy(np.stack([pol_b, prec_b], axis=1)).to(device)
    starts = ptr[indices]
    stops = ptr[indices + 1]
    lens = stops - starts
    total_p = int(lens.sum())
    binned = torch.zeros((B, num_bins), dtype=torch.float32, device=device)
    if total_p == 0:
        return binned, meta
    if len(indices) > 0 and int(indices[-1]) - int(indices[0]) + 1 == B and np.all(np.diff(indices) == 1):
        a0, z0 = int(ptr[indices[0]]), int(ptr[indices[-1] + 1])
        mzs = mz_all[a0:z0]
        its = it_all[a0:z0]
    else:
        mzs = np.concatenate([mz_all[int(a):int(z)] for a, z in zip(starts, stops)])
        its = np.concatenate([it_all[int(a):int(z)] for a, z in zip(starts, stops)])
    rows = np.repeat(np.arange(B, dtype=np.int64), lens)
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


def embed_dreams_all(
    model: DreamsEmbeddingModel,
    ptr: np.ndarray,
    mz_all: np.ndarray,
    it_all: np.ndarray,
    prec_all: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 1024,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    label: str = "dreams",
) -> np.ndarray:
    n = len(indices)
    out = np.empty((n, model.d_model), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            arr = build_dreams_batch(indices[a:b], ptr, mz_all, it_all, prec_all, n_peaks=100, prec_intens=model.prec_intens)
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            emb = model(x, amp_dtype=amp_dtype)
            out[a:b] = emb.cpu().to(torch.float16).numpy()
            if a == 0 or b == n or ((a // batch_size) % 80 == 0):
                dt = max(time.time() - t0, 1e-6)
                log(f"  [{label}] {b:,}/{n:,} ({b / dt:,.0f} spec/s)")
    return out


def embed_ms2ds_all(
    model: MS2DS2Encoder,
    settings_summary: dict[str, Any],
    ptr: np.ndarray,
    mz_all: np.ndarray,
    it_all: np.ndarray,
    prec_all: np.ndarray,
    pol_all: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 4096,
    label: str = "ms2ds",
) -> np.ndarray:
    n = len(indices)
    out = np.empty((n, model.embedding_dim), dtype=np.float16)
    m1_cfg = settings_summary["additional_metadata"][1][1]
    prec_mean = float(m1_cfg.get("mean", 0.0))
    prec_std = float(m1_cfg.get("standard_deviation", 1000.0))
    t0 = time.time()
    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            binned, meta = build_ms2ds_batch_gpu(
                indices[a:b], ptr, mz_all, it_all, prec_all, pol_all,
                min_mz=model.min_mz, max_mz=model.max_mz, bin_width=model.mz_bin_width,
                intensity_scaling=model.intensity_scaling, num_bins=model.num_bins,
                prec_mean=prec_mean, prec_std=prec_std, device=device,
            )
            emb = model(binned, meta)
            out[a:b] = emb.cpu().to(torch.float16).numpy()
            if a == 0 or b == n or ((a // batch_size) % 30 == 0):
                dt = max(time.time() - t0, 1e-6)
                log(f"  [{label}] {b:,}/{n:,} ({b / dt:,.0f} spec/s)")
    return out


def quantize_int8_rows(emb_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f32 = emb_f16.astype(np.float32)
    mx = np.max(np.abs(f32), axis=1, keepdims=True)
    scale = np.where(mx > 1e-12, mx / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(f32 / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale.ravel()


def gpu_topk_search(
    q_emb: np.ndarray,
    ref_emb: np.ndarray,
    ref_global_idx: np.ndarray,
    *,
    q_pol: np.ndarray,
    ref_pol: np.ndarray,
    q_mass: np.ndarray | None = None,
    ref_mass: np.ndarray | None = None,
    same_polarity: bool = True,
    mass_window_da: float | None = None,
    k: int = 256,
    device: torch.device,
    q_batch: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    n_q = len(q_emb)
    out_idx = np.full((n_q, k), -1, dtype=np.int32)
    out_sim = np.full((n_q, k), -2.0, dtype=np.float16)

    def _run_subset(q_sel: np.ndarray, r_sel: np.ndarray) -> None:
        if len(q_sel) == 0 or len(r_sel) == 0:
            return
        k_eff = min(k, len(r_sel))
        R = torch.from_numpy(ref_emb[r_sel]).to(device=device, dtype=torch.float32)
        r_gidx = ref_global_idx[r_sel]
        r_mass_t = (
            torch.from_numpy(ref_mass[r_sel]).to(device=device, dtype=torch.float32)
            if (mass_window_da is not None and ref_mass is not None)
            else None
        )
        with torch.inference_mode():
            for a in range(0, len(q_sel), q_batch):
                b = min(len(q_sel), a + q_batch)
                qs = q_sel[a:b]
                Q = torch.from_numpy(q_emb[qs]).to(device=device, dtype=torch.float32)
                sims = torch.matmul(Q, R.T)
                if mass_window_da is not None and r_mass_t is not None and q_mass is not None:
                    qm = torch.from_numpy(q_mass[qs]).to(device=device, dtype=torch.float32).unsqueeze(1)
                    valid_m = torch.isfinite(qm) & (torch.abs(qm - r_mass_t.unsqueeze(0)) <= float(mass_window_da))
                    sims = sims.masked_fill(~valid_m, -2.0)
                vals, loc = torch.topk(sims, k=k_eff, dim=1, largest=True, sorted=True)
                loc_np = loc.cpu().numpy()
                vals_np = vals.cpu().to(torch.float16).numpy()
                g_np = r_gidx[loc_np]
                bad = vals_np <= -1.5
                g_np[bad] = -1
                out_idx[qs, :k_eff] = g_np
                out_sim[qs, :k_eff] = vals_np
        del R
        if r_mass_t is not None:
            del r_mass_t
        torch.cuda.empty_cache()

    if same_polarity:
        for pol in (1, -1):
            _run_subset(np.flatnonzero(q_pol == pol), np.flatnonzero(ref_pol == pol))
    else:
        _run_subset(np.flatnonzero(q_pol != 0), np.arange(len(ref_emb), dtype=np.int64))
    return out_idx, out_sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--query-meta", type=Path, required=True)
    ap.add_argument("--q-dreams", type=Path, required=True)
    ap.add_argument("--q-ms2ds", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/ckpts"))
    ap.add_argument("--topk", type=int, default=256)
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log(f"Device: {device} ({gpu_name}), torch={torch.__version__}")

    pack = np.load(args.pack)
    pb_prec = pack["pool_b_precursor_mz"]
    pb_mass = pack["pool_b_neutral_mass"]
    pb_pol = pack["pool_b_polarity"]
    pb_ptr = pack["pool_b_peak_ptr"]
    pb_mz = pack["pool_b_peak_mz"]
    pb_it = pack["pool_b_peak_it"]

    pc_prec = pack["pool_c_precursor_mz"]
    pc_mass = pack["pool_c_neutral_mass"]
    pc_pol = pack["pool_c_polarity"]
    pc_ptr = pack["pool_c_peak_ptr"]
    pc_mz = pack["pool_c_peak_mz"]
    pc_it = pack["pool_c_peak_it"]

    tb_q_idx = pack["tb_q_idx"]
    tb_prec = pack["tb_precursor_mz"]
    tb_pol = pack["tb_polarity"]
    tb_ptr = pack["tb_peak_ptr"]
    tb_mz = pack["tb_peak_mz"]
    tb_it = pack["tb_peak_it"]

    q_meta = pd.read_parquet(args.query_meta)
    q_pol = q_meta["polarity"].to_numpy(dtype=np.int8)
    q_mass = q_meta["neutral_mass"].to_numpy(dtype=np.float32)
    q_has_peaks = q_meta["n_peaks"].to_numpy(dtype=np.int64) > 0

    d1_q = np.load(args.q_dreams)
    m4_q = np.load(args.q_ms2ds).copy()
    assert len(d1_q) == len(q_meta) and len(m4_q) == len(q_meta)
    log(
        f"Loaded delta pack: PoolB={len(pb_prec):,} (pos={(pb_pol>0).sum():,}, neg={(pb_pol<0).sum():,}), "
        f"PoolC={len(pc_prec):,} (pos={(pc_pol>0).sum():,}, neg={(pc_pol<0).sum():,}), "
        f"queries={len(q_meta):,}, tb_repaired={len(tb_q_idx)}"
    )

    record: dict[str, Any] = {
        "schema_version": "w18b_c2a_delta_embed/v1",
        "device": gpu_name,
        "torch_version": torch.__version__,
        "n_pool_b": int(len(pb_prec)),
        "n_pool_c": int(len(pc_prec)),
        "n_query": int(len(q_meta)),
        "topk": int(args.topk),
        "models": {},
    }

    # ------------------------------------------------------------------ 1. DreaMS embedding_model.ckpt
    log("=== [1/2] DreaMS embedding_model.ckpt (Pool B ALL + Pool C POS) ===")
    t0 = time.time()
    c1 = CHECKPOINTS["dreams_emb"]
    p1 = args.ckpt_dir / c1["filename"]
    dl1 = download_checked(c1["urls"], p1, expected_md5=c1["expected_md5"], expected_sha256=c1["expected_sha256"])
    d_args1, d_state1 = read_dreams_ckpt_safe(p1)
    m_d1 = DreamsEmbeddingModel(d_args1)
    linfo1 = m_d1.load_contrastive_state(d_state1)
    del d_state1
    m_d1.transformer_encoder.set_sdpa(True, align_bias=True)
    m_d1 = m_d1.to(device).eval()

    # Parity check 1: FP32 vs native AMP (BF16 on Ampere/Ada L4, FP16 on Turing T4) on 64 Pool B spectra
    sample_arr = build_dreams_batch(np.arange(64, dtype=np.int64), pb_ptr, pb_mz, pb_it, pb_prec)
    sample_t = torch.from_numpy(sample_arr).to(device)
    cc = torch.cuda.get_device_capability(0) if device.type == "cuda" else (0, 0)
    cand_amp = torch.bfloat16 if cc >= (8, 0) else torch.float16
    with torch.inference_mode():
        m_d1.transformer_encoder.set_sdpa(False)
        e_fp32 = m_d1(sample_t, amp_dtype=None)
        m_d1.transformer_encoder.set_sdpa(True, align_bias=True)
        e_amp = m_d1(sample_t, amp_dtype=cand_amp)
        cos_par = F.cosine_similarity(e_fp32, e_amp, dim=-1).cpu().numpy()
    use_amp_dtype = cand_amp if (bool(cos_par.min() >= 0.995 and cos_par.mean() >= 0.999) and bool(torch.isfinite(e_amp).all())) else None
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    d_bs = 1024 if vram_gb >= 20.0 else 512
    log(f"  [dreams_emb] cc={cc} FP32 vs {cand_amp} parity: mean_cos={cos_par.mean():.6f}, min_cos={cos_par.min():.6f}, active_amp={use_amp_dtype}, batch_size={d_bs}")

    # Parity check 2: Exact cosine compatibility vs Exp 1's precomputed dreams_emb_q_f16.npy on the 73 tb queries!
    tb_re = embed_dreams_all(m_d1, tb_ptr, tb_mz, tb_it, tb_prec, np.arange(len(tb_q_idx), dtype=np.int64), device, batch_size=128, amp_dtype=use_amp_dtype, label="dreams_tb_parity")
    tb_exp1 = d1_q[tb_q_idx].astype(np.float32)
    tb_cos = np.sum(tb_re.astype(np.float32) * tb_exp1, axis=1)
    log(f"  [dreams_emb] Exp 1 space compatibility check (73 tb queries): mean_cos={tb_cos.mean():.6f}, min_cos={tb_cos.min():.6f}")
    assert float(tb_cos.min()) >= 0.998, f"DreaMS space mismatch vs Exp 1: min_cos={tb_cos.min()}"

    # Pool B: ALL 8,825 real spectra
    pb_all_idx = np.arange(len(pb_prec), dtype=np.int64)
    pb_d1 = embed_dreams_all(m_d1, pb_ptr, pb_mz, pb_it, pb_prec, pb_all_idx, device, batch_size=d_bs, amp_dtype=use_amp_dtype, label="dreams_pool_b")
    assert np.isfinite(pb_d1).all()
    pb_d1_i8, pb_d1_sc = quantize_int8_rows(pb_d1)
    np.savez(args.out_dir / "pool_b_dreams_emb_i8.npz", emb=pb_d1_i8, scale=pb_d1_sc)

    for mname, win_da in [("all_samepol", None), ("win200_samepol", 200.0), ("win300_samepol", 300.0)]:
        t_s = time.time()
        idx_k, sim_k = gpu_topk_search(
            d1_q, pb_d1, pb_all_idx.astype(np.int32),
            q_pol=q_pol, ref_pol=pb_pol, q_mass=q_mass, ref_mass=pb_mass,
            same_polarity=True, mass_window_da=win_da, k=args.topk, device=device,
        )
        np.savez_compressed(args.out_dir / f"pool_b_dreams_top{args.topk}_{mname}.npz", idx=idx_k, sim=sim_k)
        pos_top1 = float(sim_k[(q_pol > 0) & q_has_peaks, 0].astype(np.float32).mean())
        log(f"    Pool B dreams {mname}: pos_top1={pos_top1:.4f} ({time.time()-t_s:.1f}s)")
    del pb_d1, pb_d1_i8, pb_d1_sc

    # Pool C: POS 419,221 COCONUT-GLACIER spectra
    pc_pos_idx = np.flatnonzero(pc_pol > 0).astype(np.int64)
    pc_d1_pos = embed_dreams_all(m_d1, pc_ptr, pc_mz, pc_it, pc_prec, pc_pos_idx, device, batch_size=d_bs, amp_dtype=use_amp_dtype, label="dreams_pool_c_pos")
    assert np.isfinite(pc_d1_pos).all()

    # Quantization error check on 5,000 Pool C samples
    q_i8, q_sc = quantize_int8_rows(d1_q[:500])
    r_i8, r_sc = quantize_int8_rows(pc_d1_pos[:5000])
    s_f16 = d1_q[:500].astype(np.float32) @ pc_d1_pos[:5000].astype(np.float32).T
    s_i8 = (q_i8.astype(np.float32) * q_sc[:, None].astype(np.float32)) @ (r_i8.astype(np.float32) * r_sc[:, None].astype(np.float32)).T
    pc_d1_i8_rmse = float(np.sqrt(np.mean((s_f16 - s_i8) ** 2)))
    log(f"  [dreams_emb] Pool C int8 cosine RMSE={pc_d1_i8_rmse:.6f}")

    pc_pos_gidx = pc_pos_idx.astype(np.int32)
    pc_pos_pol = np.ones(len(pc_pos_idx), dtype=np.int8)
    pc_pos_mass = pc_mass[pc_pos_idx]
    for mname, win_da in [("all_samepol", None), ("win200_samepol", 200.0), ("win300_samepol", 300.0)]:
        t_s = time.time()
        idx_k, sim_k = gpu_topk_search(
            d1_q, pc_d1_pos, pc_pos_gidx,
            q_pol=q_pol, ref_pol=pc_pos_pol, q_mass=q_mass, ref_mass=pc_pos_mass,
            same_polarity=True, mass_window_da=win_da, k=args.topk, device=device,
        )
        np.savez_compressed(args.out_dir / f"pool_c_dreams_top{args.topk}_{mname}.npz", idx=idx_k, sim=sim_k)
        pos_top1 = float(sim_k[(q_pol > 0) & q_has_peaks, 0].astype(np.float32).mean())
        log(f"    Pool C dreams {mname}: pos_top1={pos_top1:.4f} ({time.time()-t_s:.1f}s)")

    record["models"]["dreams_emb"] = {
        **dl1,
        "load_info": linfo1,
        "parity_fp32_bf16_mean_cos": float(cos_par.mean()),
        "parity_fp32_bf16_min_cos": float(cos_par.min()),
        "exp1_space_parity_mean_cos": float(tb_cos.mean()),
        "exp1_space_parity_min_cos": float(tb_cos.min()),
        "pool_c_int8_cos_rmse": pc_d1_i8_rmse,
        "seconds": round(time.time() - t0, 1),
    }
    del m_d1, pc_d1_pos
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ 2. MS2DeepScore 2 v4
    log("=== [2/2] MS2DeepScore 2 v4 (repaired tb queries + Pool B ALL + Pool C POS+NEG) ===")
    t0 = time.time()
    cm = CHECKPOINTS["ms2ds_v4"]
    pm = args.ckpt_dir / cm["filename"]
    ps = args.ckpt_dir / cm["settings_filename"]
    dlm = download_checked(cm["urls"], pm, expected_md5=cm["expected_md5"], expected_sha256=cm["expected_sha256"])
    dls = download_checked([cm["settings_url"]], ps)
    model_m, minfo = load_ms2ds_safe(pm, ps)
    model_m = model_m.to(device).eval()

    # Re-embed 73 repaired timsbench up_to_16 scans with true polarity and patch m4_q
    tb_m4 = embed_ms2ds_all(
        model_m, minfo["settings_summary"], tb_ptr, tb_mz, tb_it, tb_prec, tb_pol,
        np.arange(len(tb_q_idx), dtype=np.int64), device, batch_size=256, label="ms2ds_tb_repaired",
    )
    m4_q[tb_q_idx] = tb_m4
    np.save(args.out_dir / "ms2ds_v4_q_v2_f16.npy", m4_q)

    # Pool B: ALL 8,825 spectra
    pb_m4 = embed_ms2ds_all(
        model_m, minfo["settings_summary"], pb_ptr, pb_mz, pb_it, pb_prec, pb_pol,
        pb_all_idx, device, batch_size=4096, label="ms2ds_pool_b",
    )
    assert np.isfinite(pb_m4).all()
    pb_m4_i8, pb_m4_sc = quantize_int8_rows(pb_m4)
    np.savez(args.out_dir / "pool_b_ms2ds_v4_i8.npz", emb=pb_m4_i8, scale=pb_m4_sc)

    for mname, same_pol, win_da in [
        ("all_samepol", True, None),
        ("win200_samepol", True, 200.0),
        ("win300_samepol", True, 300.0),
        ("all_anypol", False, None),
    ]:
        t_s = time.time()
        idx_k, sim_k = gpu_topk_search(
            m4_q, pb_m4, pb_all_idx.astype(np.int32),
            q_pol=q_pol, ref_pol=pb_pol, q_mass=q_mass, ref_mass=pb_mass,
            same_polarity=same_pol, mass_window_da=win_da, k=args.topk, device=device,
        )
        np.savez_compressed(args.out_dir / f"pool_b_ms2ds_top{args.topk}_{mname}.npz", idx=idx_k, sim=sim_k)
        pos_top1 = float(sim_k[(q_pol > 0) & q_has_peaks, 0].astype(np.float32).mean())
        neg_top1 = float(sim_k[(q_pol < 0) & q_has_peaks, 0].astype(np.float32).mean())
        log(f"    Pool B ms2ds {mname}: pos_top1={pos_top1:.4f}, neg_top1={neg_top1:.4f} ({time.time()-t_s:.1f}s)")
    del pb_m4, pb_m4_i8, pb_m4_sc

    # Pool C: ALL 838,442 spectra (pos + neg)
    pc_all_idx = np.arange(len(pc_prec), dtype=np.int64)
    pc_m4 = embed_ms2ds_all(
        model_m, minfo["settings_summary"], pc_ptr, pc_mz, pc_it, pc_prec, pc_pol,
        pc_all_idx, device, batch_size=4096, label="ms2ds_pool_c",
    )
    assert np.isfinite(pc_m4).all()

    for mname, win_da in [("all_samepol", None), ("win200_samepol", 200.0), ("win300_samepol", 300.0)]:
        t_s = time.time()
        idx_k, sim_k = gpu_topk_search(
            m4_q, pc_m4, pc_all_idx.astype(np.int32),
            q_pol=q_pol, ref_pol=pc_pol, q_mass=q_mass, ref_mass=pc_mass,
            same_polarity=True, mass_window_da=win_da, k=args.topk, device=device,
        )
        np.savez_compressed(args.out_dir / f"pool_c_ms2ds_top{args.topk}_{mname}.npz", idx=idx_k, sim=sim_k)
        pos_top1 = float(sim_k[(q_pol > 0) & q_has_peaks, 0].astype(np.float32).mean())
        neg_top1 = float(sim_k[(q_pol < 0) & q_has_peaks, 0].astype(np.float32).mean())
        log(f"    Pool C ms2ds {mname}: pos_top1={pos_top1:.4f}, neg_top1={neg_top1:.4f} ({time.time()-t_s:.1f}s)")

    record["models"]["ms2ds_v4"] = {
        **dlm,
        "settings_dl": dls,
        "load_info": minfo,
        "seconds": round(time.time() - t0, 1),
    }
    del model_m, pc_m4
    torch.cuda.empty_cache()

    record["total_seconds"] = round(time.time() - t_all, 1)
    (args.out_dir / "delta_embed_record.json").write_text(json.dumps(record, indent=2) + "\n")
    log(f"ALL DONE in {record['total_seconds']}s! Output files:")
    for f in sorted(args.out_dir.iterdir()):
        log(f"  {f.name:46s} {f.stat().st_size / (1024 * 1024):7.1f} MB")


if __name__ == "__main__":
    main()
