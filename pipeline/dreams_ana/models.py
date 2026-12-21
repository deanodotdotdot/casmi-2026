"""Safe (`weights_only=True`) pure-PyTorch inference loaders for DreaMS and MS2DeepScore 2 v4.

Zero external `dreams` / `matchms` / `ms2deepscore` dependencies and zero unrestricted pickle.
Uses vendored MIT DreaMS transformer layers from `pipeline/flare/_dreams.py`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.flare._dreams import FeedForward, FourierFeatures, TransformerEncoder

DEFAULT_DREAMS_ARGS: dict[str, Any] = {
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


class _Inert:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _DataFormatA(_Inert):
    pass


class _SpectrumPreprocessor(_Inert):
    pass


class _DreamsCls(_Inert):
    pass


class _ContrastiveHeadCls(_Inert):
    pass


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


def read_dreams_ckpt_safe(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load a DreaMS checkpoint strictly through `torch.load(..., weights_only=True)`."""
    p = Path(path)
    safe_list = list(_DREAMS_SAFE)
    seen_globals = {g for _, g in safe_list}
    allowed_prefixes = (
        "dreams.", "msml.", "pathlib.", "argparse.", "collections.", "pytorch_lightning.", "lightning.",
    )
    ckpt = None
    for _ in range(12):
        try:
            with torch.serialization.safe_globals(safe_list):
                ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
            break
        except Exception as exc:
            extra = re.findall(r"GLOBAL\s+([A-Za-z0-9_.]+\.[A-Za-z0-9_]+)", str(exc))
            added = []
            for gname in sorted(set(extra)):
                if gname in seen_globals:
                    continue
                if not any(gname.startswith(pref) for pref in allowed_prefixes):
                    raise RuntimeError(f"Refusing unexpected pickled global {gname!r} in {p}") from exc
                cls = type(f"_Inert_{len(safe_list)}", (_Inert,), {})
                safe_list.append((cls, gname))
                seen_globals.add(gname)
                added.append(gname)
            if not added:
                raise
    if ckpt is None:
        raise RuntimeError(f"Exhausted safe_globals attempts loading {p}")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = dict(ckpt["state_dict"])
        hp = ckpt.get("hyper_parameters", {})
    elif isinstance(ckpt, dict):
        state = dict(ckpt)
        hp = {}
    else:
        raise ValueError(f"Unexpected DreaMS checkpoint object type: {type(ckpt)}")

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
    return args, state


class DreamsEmbeddingModel(nn.Module):
    """Exact DreaMS ContrastiveHead (DreamsBackbone + Linear(1024, 1024)) with FP32 Fourier m/z front-end."""

    def __init__(self, args_dict: dict[str, Any] | None = None) -> None:
        super().__init__()
        a = dict(DEFAULT_DREAMS_ARGS)
        if args_dict:
            a.update({k: v for k, v in args_dict.items() if k in DEFAULT_DREAMS_ARGS})
        ns = SimpleNamespace(**a)
        ns.d_model = sum(d for d in [ns.d_fourier, ns.d_peak, ns.d_mz_token] if d)
        ns.d_graphormer_params = 0
        if isinstance(ns.ff_fourier_d, str) and ns.ff_fourier_d.isdigit():
            ns.ff_fourier_d = int(ns.ff_fourier_d)
        self.args = ns
        self.d_model = int(ns.d_model)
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
            raise KeyError(f"DreaMS checkpoint missing required keys: {sorted(missing)[:10]}")
        self.load_state_dict(mapped, strict=True)
        return {"loaded_keys": len(mapped), "dropped_keys": sorted(dropped)}

    def forward(self, spec: torch.Tensor, *, amp_dtype: torch.dtype | None = None) -> torch.Tensor:
        """spec: (B, 101, 2) float32 -> (B, 1024) float32 L2-normalized embedding."""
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


def load_dreams_model(ckpt_path: str | Path, device: torch.device) -> tuple[DreamsEmbeddingModel, dict[str, Any]]:
    args, state = read_dreams_ckpt_safe(ckpt_path)
    model = DreamsEmbeddingModel(args)
    info = model.load_contrastive_state(state)
    if device.type == "cuda":
        model.transformer_encoder.set_sdpa(True, align_bias=True)
    return model.to(device).eval(), info


def embed_dreams_spectra(
    model: DreamsEmbeddingModel,
    spectra: Sequence[tuple[np.ndarray, np.ndarray, float]],
    device: torch.device,
    *,
    batch_size: int = 512,
    n_peaks: int = 100,
) -> np.ndarray:
    """Embed a list of `(mz, inten, precursor_mz)` tuples -> `(N, d_model)` float32 L2-normalized."""
    n = len(spectra)
    if n == 0:
        return np.zeros((0, model.d_model), dtype=np.float32)
    amp_dtype = None
    if device.type == "cuda":
        cc = torch.cuda.get_device_capability(device)
        amp_dtype = torch.bfloat16 if cc >= (8, 0) else torch.float16
    out = np.empty((n, model.d_model), dtype=np.float32)
    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            arr = np.zeros((b - a, n_peaks + 1, 2), dtype=np.float32)
            for j, (mz_raw, it_raw, prec) in enumerate(spectra[a:b]):
                arr[j, 0, 0] = float(prec)
                arr[j, 0, 1] = model.prec_intens
                mz = np.asarray(mz_raw, dtype=np.float32)
                it = np.asarray(it_raw, dtype=np.float32)
                m = len(mz)
                if m == 0:
                    continue
                if m > n_peaks:
                    keep = np.sort(np.argsort(it)[-n_peaks:])
                    mz, it = mz[keep], it[keep]
                    m = n_peaks
                elif m > 1 and np.any(mz[1:] < mz[:-1]):
                    o = np.argsort(mz, kind="mergesort")
                    mz, it = mz[o], it[o]
                mx = float(it.max())
                arr[j, 1 : 1 + m, 0] = mz
                arr[j, 1 : 1 + m, 1] = (it / mx) if mx > 0.0 else it
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            emb = model(x, amp_dtype=amp_dtype)
            out[a:b] = emb.cpu().numpy()
    return out


class MS2DS2Encoder(nn.Module):
    """Pure-PyTorch MS2DeepScore 2 SpectralEncoder (zero matchms/ms2deepscore deps)."""

    def __init__(self, settings: dict[str, Any]) -> None:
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
        act_name = str(settings.get("activation_function", "relu")).lower()
        act_cls = {"relu": nn.ReLU, "lrelu": nn.LeakyReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}[act_name]
        self.dense_layers = nn.ModuleList()
        in_d = self.num_bins + self.n_meta
        for out_d in self.base_dims:
            self.dense_layers.append(nn.Sequential(nn.Linear(in_d, out_d), act_cls()))
            in_d = out_d
        self.embedding_layer = nn.Sequential(nn.Linear(in_d, self.embedding_dim), nn.Tanh())

    def load_ms2ds_state(self, state: dict[str, torch.Tensor]) -> dict[str, Any]:
        own = set(self.state_dict())
        mapped: dict[str, torch.Tensor] = {}
        dropped: list[str] = []
        for k, v in state.items():
            k2 = k[len("encoder."):] if k.startswith("encoder.") else k
            if k2 in own:
                mapped[k2] = v.to(torch.float32) if v.is_floating_point() else v
            else:
                dropped.append(k)
        missing = own - set(mapped)
        if missing:
            raise KeyError(f"MS2DS2 checkpoint missing required keys: {sorted(missing)[:10]}")
        self.load_state_dict(mapped, strict=True)
        return {"loaded_keys": len(mapped), "dropped_keys": sorted(dropped)}

    def forward(self, binned: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        x = torch.cat([meta, binned], dim=1)
        for layer in self.dense_layers:
            x = layer(x)
        x = self.embedding_layer(x)
        return F.normalize(x, dim=-1, eps=1e-6)


def load_ms2ds_model(
    ckpt_path: str | Path,
    settings_path: str | Path,
    device: torch.device,
) -> tuple[MS2DS2Encoder, dict[str, Any]]:
    """Load MS2DeepScore 2 v4 strictly via `torch.load(..., weights_only=True)`."""
    p = Path(ckpt_path)
    safe_list: list[tuple[Any, str]] = []
    seen: set[str] = set()
    allowed_prefixes = ("ms2deepscore.", "collections.")
    ckpt = None
    for _ in range(6):
        try:
            with torch.serialization.safe_globals(safe_list):
                ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
            break
        except Exception as exc:
            extra = re.findall(r"GLOBAL\s+([A-Za-z0-9_.]+\.[A-Za-z0-9_]+)", str(exc))
            added = []
            for gname in sorted(set(extra)):
                if gname in seen:
                    continue
                if not any(gname.startswith(pref) for pref in allowed_prefixes):
                    raise RuntimeError(f"Refusing unexpected pickled global {gname!r} in {p}") from exc
                cls = type(f"_InertMS2DS_{len(safe_list)}", (_Inert,), {})
                safe_list.append((cls, gname))
                seen.add(gname)
                added.append(gname)
            if not added:
                raise
    if ckpt is None:
        raise RuntimeError(f"Could not safely load {p}")
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model = MS2DS2Encoder(settings)
    linfo = model.load_ms2ds_state(state)
    return model.to(device).eval(), {"settings": settings, **linfo}


def embed_ms2ds_spectra(
    model: MS2DS2Encoder,
    settings: dict[str, Any],
    spectra: Sequence[tuple[np.ndarray, np.ndarray, float, int]],
    device: torch.device,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    """Embed a list of `(mz, inten, precursor_mz, polarity)` tuples -> `(N, emb_dim)` float32."""
    n = len(spectra)
    if n == 0:
        return np.zeros((0, model.embedding_dim), dtype=np.float32)
    add_meta = settings.get("additional_metadata", [])
    prec_mean = float(add_meta[1][1].get("mean", 0.0)) if len(add_meta) >= 2 else 0.0
    prec_std = float(add_meta[1][1].get("standard_deviation", 1000.0)) if len(add_meta) >= 2 else 1000.0
    out = np.empty((n, model.embedding_dim), dtype=np.float32)
    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            bsz = b - a
            binned = np.zeros((bsz, model.num_bins), dtype=np.float32)
            meta = np.zeros((bsz, 2), dtype=np.float32)
            for j, (mz_raw, it_raw, prec, pol) in enumerate(spectra[a:b]):
                meta[j, 0] = 1.0 if int(pol) > 0 else 0.0
                meta[j, 1] = float((float(prec) - prec_mean) / prec_std)
                mz = np.asarray(mz_raw, dtype=np.float64)
                it = np.asarray(it_raw, dtype=np.float64)
                if len(mz) == 0:
                    continue
                mx = float(it.max())
                if mx > 0.0:
                    it = it / mx
                ok = (mz >= model.min_mz) & (mz < model.max_mz) & (it > 0.0)
                if not ok.any():
                    continue
                bins = np.clip(((mz[ok] - model.min_mz) / model.mz_bin_width).astype(np.int64), 0, model.num_bins - 1)
                vals = (it[ok] ** model.intensity_scaling).astype(np.float32)
                np.maximum.at(binned[j], bins, vals)
            emb = model(torch.from_numpy(binned).to(device), torch.from_numpy(meta).to(device))
            out[a:b] = emb.cpu().numpy()
    return out
