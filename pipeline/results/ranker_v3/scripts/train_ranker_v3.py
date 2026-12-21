"""Ranker v3 Zero-Leakage Trainer: fixes every Ranker v2 / DreaMS audit finding.

Uses `pipeline.isomer_rank.model` (`PairModel`, `HybridStructureEncoder`, `FingerprintEncoder`) directly so
trained checkpoints load via `PairModel.load(..., weights_only=True, strict=True)` with zero runtime drift!

Audit fixes integrated cleanly:
  1. `attention_mask_mode="key"`, `use_instrument_token=True`, `condition_dropout=0.10` (`energy_dropout=0.50`),
     unfreezes top 3-4 DreaMS layers (`unfreeze_top_layers=4`, `lr_pretrained_top=8e-5`, `dreams_layer_decay=0.75`),
     logging per-layer `rel_l2` movement + unknown-adduct/instrument probes every epoch.
  2. Fixes `T = 0.01` hard clamp: supports `min_temp=0.003` (for `learn_temperature=True`, with floor warning) OR
     calibrated fixed `T=0.025-0.03`, AND computes + saves validation cosine `(mean, std, within_mol_std)`
     calibration metadata in every checkpoint so ensemble blending is never skewed 1.69x!
  3. Upgraded `HybridStructureEncoder` (Morgan r=2 4096-bit + Morgan r=3 2048-bit + MACCS 167-bit + 56 standardized
     RDKit physicochemical/ring/chiral/Murcko/NP descriptors -> 3-branch fusion + SwiGLU gated residual LayerNorm MLP),
     registering exact training-set `(desc_mean, desc_std)` buffers in the checkpoint `state_dict`.
  4. Strict superset zero-leakage (full key + 14-char prefix + `inchikey14`) + multi-simulator synthetic manifests
     (`sim_factory` + `sim_factory_v2` + future stores) + EMA with exact 0 ULP frozen-tensor protection.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[4] if len(_THIS.parents) >= 5 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None, Path("/content/work")):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    LIBRARY_COLUMNS,
    MoleculeSampler,
    SpectrumStore,
    SubsetSampler,
    assert_zero_leakage,
    build_row_sampling_cdfs,
    interleave,
    key_hash,
    move_spec_batch,
    parse_adduct_or_source_weights,
    pin_spec_batch,
    read_key_file,
    resolve_simulated_manifests,
    split_val_neg_pool_keys,
)
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.dreams_layers import ScaleNorm  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    SIMULATED_INSTRUMENT_ID,
    UNKNOWN_ID,
    VOCAB_SIZES,
    VOCAB_SIZES_V31,
)
from pipeline.isomer_rank.fingerprint import (  # noqa: E402
    HybridSparse,
    Sparse,
    fingerprints,
    hybrid_fingerprints,
)
from pipeline.isomer_rank.hybrid_cache import HybridFeatureCache  # noqa: E402
from pipeline.isomer_rank.model import (  # noqa: E402
    DreamsBackbone,
    FingerprintEncoder,
    HybridStructureEncoder,
    PairModel,
    SpectrumEncoder,
    backbone_args,
)

SIMULATED_SEED_OFFSET = 7919
TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)
LIBRARY_ADDUCT_PRESETS: dict[str, dict[str, float]] = {
    "balanced_target": {
        "[M+H]+": 1.0, "[M-H]-": 2.0, "[M+CH2O2-H]-": 3.0, "[M+Na]+": 5.0,
        "[M+K]+": 6.0, "[M+NH4]+": 4.0, "[M-H2O+H]+": 6.0, "[M-2H2O+H]+": 6.0,
        "[M+Cl]-": 5.0, "[M-H2O-H]-": 8.0, "__other__": 0.1,
    },
    "equal_adduct": {a: 1.0 for a in ADDUCT_VOCAB},
}
_NO_DECAY_MODULE_TYPES = (
    nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.GroupNorm, nn.Embedding, ScaleNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


class HealthGateError(RuntimeError):
    """Raised when a training run violates Mandatory ML/DL Model-Health Gates under strict mode."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _clean_state_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _host_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / 1e9, 3)
    return 0.0


def _maybe_sync(do_sync: bool) -> None:
    if do_sync:
        torch.cuda.synchronize()


def parse_library_adduct_weights(spec: str) -> dict[int, float] | None:
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec in LIBRARY_ADDUCT_PRESETS:
        raw_map = dict(LIBRARY_ADDUCT_PRESETS[spec])
        other_w = float(raw_map.pop("__other__", 1.0))
        return {i: float(raw_map.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}
    parsed: dict[str, float] = {}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        key, sep, val = item.rpartition(":")
        if not sep or not key.strip():
            raise ValueError(f"cannot parse library_adduct_weights {item!r}")
        parsed[key.strip()] = float(val.strip())
    other_w = parsed.pop("__other__", 1.0)
    return {i: float(parsed.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}


# ---------------------------------------------------------------------------------------------------
# Temperature (min_temp=0.003 or calibrated fixed T) & InfoNCE
# ---------------------------------------------------------------------------------------------------

class Temperature(nn.Module):
    """InfoNCE temperature: fixed or learned through log_t with configurable `min_temp` (default 0.003)."""

    def __init__(self, value: float = 0.028, learn: bool = False, min_temp: float = 0.003, max_temp: float = 0.5):
        super().__init__()
        if value <= 0 or min_temp <= 0 or min_temp >= max_temp:
            raise ValueError(f"invalid temperature bounds: value={value}, min_temp={min_temp}, max_temp={max_temp}")
        self.learn = bool(learn)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.log_t = nn.Parameter(torch.tensor(math.log(float(value)), dtype=torch.float32), requires_grad=self.learn)

    def forward(self) -> torch.Tensor:
        if self.learn:
            return self.log_t.exp().clamp(min=self.min_temp, max=self.max_temp)
        return self.log_t.exp().detach()

    @property
    def value(self) -> float:
        return float(self().item())

    def is_near_floor(self, factor: float = 1.05) -> bool:
        return self.learn and self.value <= self.min_temp * float(factor)


def symmetric_infonce(
    spec: torch.Tensor,
    struct: torch.Tensor,
    temperature: torch.Tensor,
    negatives: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    b = spec.shape[0]
    target = torch.arange(b, device=spec.device)
    logits = (spec.float() @ struct.float().T) / temperature.float()
    if negatives is not None and negatives.shape[0] > 0:
        s2t = torch.cat([logits, (spec.float() @ negatives.float().T) / temperature.float()], dim=1)
    else:
        s2t = logits
    s2t_per = F.cross_entropy(s2t, target, reduction="none")
    t2s_per = F.cross_entropy(logits.T, target, reduction="none")
    loss = 0.5 * (s2t_per.mean() + t2s_per.mean())
    return loss, {
        "loss_s2t": float(s2t_per.mean().detach().item()),
        "loss_t2s": float(t2s_per.mean().detach().item()),
        "per_sample": (0.5 * (s2t_per + t2s_per)).detach(),
    }


# ---------------------------------------------------------------------------------------------------
# DreaMS Pretrained Reader (weights_only=True safe)
# ---------------------------------------------------------------------------------------------------

def load_dreams_pretrained_weights(backbone: DreamsBackbone, path: str | Path) -> dict[str, Any]:
    """Load DreaMS `ssl_model.ckpt` OR an existing Ranker `PairModel` checkpoint into `backbone` strictly."""
    import argparse as _ap
    import pathlib as _pl

    class _Inert:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, st):
            if isinstance(st, dict):
                self.__dict__.update(st)

    class _DF(_Inert):
        pass

    class _SP(_Inert):
        pass

    safe = [
        (_ap.Namespace, "argparse.Namespace"),
        (_pl.PosixPath, "pathlib.PosixPath"),
        (_DF, "msml.utils.dformats.DataFormatA"),
        (_SP, "msml.utils.data.SpectrumPreprocessor"),
        (_DF, "dreams.utils.dformats.DataFormatA"),
        (_SP, "dreams.utils.data.SpectrumPreprocessor"),
    ]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"]
    # Support both raw DreaMS ssl_model.ckpt and PairModel checkpoints (spectrum_encoder.backbone.*)
    if any(k.startswith("spectrum_encoder.backbone.") for k in sd):
        sub = {
            k[len("spectrum_encoder.backbone."):]: v.to(torch.float32) if v.is_floating_point() else v
            for k, v in sd.items()
            if k.startswith("spectrum_encoder.backbone.")
        }
        source = "pair_model"
    else:
        own = set(backbone.state_dict())
        sub = {k: (v.to(torch.float32) if v.is_floating_point() else v) for k, v in sd.items() if k in own}
        source = "dreams_ssl"
    backbone.load_state_dict(sub, strict=True)
    return {"source": source, "loaded_tensors": len(sub), "path": str(path)}


# ---------------------------------------------------------------------------------------------------
# Observability (Per-layer rel_l2) + ModelEMA
# ---------------------------------------------------------------------------------------------------

def _ranker_buckets(model: PairModel) -> dict[str, list[nn.Parameter]]:
    def _uniq(mod: nn.Module | None) -> list[nn.Parameter]:
        if mod is None:
            return []
        seen: dict[int, nn.Parameter] = {}
        for p in mod.parameters():
            seen.setdefault(id(p), p)
        return list(seen.values())

    bb = model.spectrum_encoder.backbone
    te = bb.transformer_encoder
    out: dict[str, list[nn.Parameter]] = {
        "dreams_front_end": _uniq(bb.ff_fourier) + _uniq(bb.ff_peak),
    }
    for i in range(te.n_layers):
        out[f"dreams_layer_{i}"] = _uniq(te.atts[i]) + _uniq(te.ffs[i]) + _uniq(te.scales[2 * i]) + _uniq(te.scales[2 * i + 1])
    if te.pre_norm:
        out["dreams_final_norm"] = _uniq(te.scales[-1])
    out["cond_tokens_adduct"] = [model.spectrum_encoder.tokens.adduct.weight]
    if model.spectrum_encoder.tokens.instrument is not None:
        out["cond_tokens_instrument"] = [model.spectrum_encoder.tokens.instrument.weight]
    out["cond_tokens_energy"] = [model.spectrum_encoder.tokens.energy.weight]
    if model.spectrum_encoder.fourier_ext is not None:
        out["fourier_ext"] = [model.spectrum_encoder.fourier_ext.proj.weight]
    out["structure_encoder"] = _uniq(model.structure_encoder)
    return out


def _ranker_conditioning_tables(model: PairModel) -> dict[str, tuple[str, nn.Parameter]]:
    """Map every active Ranker conditioning embedding table to `(kind, weight_param)`."""
    toks = model.spectrum_encoder.tokens
    tables: dict[str, tuple[str, nn.Parameter]] = {
        "tokens.adduct": ("adduct", toks.adduct.weight),
        "tokens.energy": ("energy", toks.energy.weight),
    }
    if toks.instrument is not None:
        tables["tokens.instrument"] = ("instrument", toks.instrument.weight)
    return tables


class RankerMovementTracker:
    def __init__(self, model: PairModel):
        self.init_tensors: dict[str, list[torch.Tensor]] = {}
        self.init_norms: dict[str, float] = {}
        for name, params in _ranker_buckets(model).items():
            snaps = [p.detach().float().cpu().clone() for p in params]
            self.init_tensors[name] = snaps
            self.init_norms[name] = math.sqrt(sum(float((t * t).sum().item()) for t in snaps))
        self.cond_init_weights: dict[str, torch.Tensor] = {
            tname: param.detach().float().cpu().clone()
            for tname, (_, param) in _ranker_conditioning_tables(model).items()
        }

    def load_cond_init_weights(self, saved: dict[str, torch.Tensor] | None) -> None:
        if not isinstance(saved, dict):
            return
        for k, v in saved.items():
            if k in self.cond_init_weights and isinstance(v, torch.Tensor) and v.shape == self.cond_init_weights[k].shape:
                self.cond_init_weights[k] = v.detach().float().cpu().clone()

    @torch.no_grad()
    def measure(self, model: PairModel) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, params in _ranker_buckets(model).items():
            snaps = self.init_tensors[name]
            diff_sq = sum(float(((p.detach().float().cpu() - p0) ** 2).sum().item()) for p, p0 in zip(params, snaps))
            cur_sq = sum(float((p.detach().float().cpu() ** 2).sum().item()) for p in params)
            abs_l2 = math.sqrt(diff_sq)
            n0 = self.init_norms[name]
            out[name] = {
                "rel_l2": round((abs_l2 / n0) if n0 > 1e-12 else abs_l2, 6),
                "abs_l2": round(abs_l2, 6),
                "cur_l2": round(math.sqrt(cur_sq), 6),
            }
        unk_a = model.spectrum_encoder.tokens.adduct.weight[UNKNOWN_ID["adduct"]].detach().float().cpu()
        out["probe_adduct_unknown_l2"] = round(float(unk_a.norm().item()), 6)
        unk_e = model.spectrum_encoder.tokens.energy.weight[ENERGY_UNKNOWN].detach().float().cpu()
        out["probe_energy_unknown_l2"] = round(float(unk_e.norm().item()), 6)
        if model.spectrum_encoder.tokens.instrument is not None:
            inst_w = model.spectrum_encoder.tokens.instrument.weight.detach().float().cpu()
            out["probe_instrument_timstof_l2"] = round(float(inst_w[0].norm().item()), 6)
            out["probe_instrument_unknown_l2"] = round(float(inst_w[UNKNOWN_ID["instrument"]].norm().item()), 6)
            if inst_w.shape[0] > SIMULATED_INSTRUMENT_ID:
                out["probe_instrument_simulated_l2"] = round(float(inst_w[SIMULATED_INSTRUMENT_ID].norm().item()), 6)
        return out


class RankerEMA:
    """EMA for `PairModel` with exact 0 ULP protection for frozen tensors & buffers (including desc_mean/desc_std!)."""

    def __init__(self, model: PairModel, decay: float = 0.999):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys = {_clean_state_key(k) for k, _ in model.named_buffers()}
        self.shadow = {_clean_state_key(k): v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: PairModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        req_grad = {_clean_state_key(k): bool(p.requires_grad) for k, p in model.named_parameters(remove_duplicate=False)}
        s_fl, v_fl = [], []
        for raw_k, v in model.state_dict().items():
            k = _clean_state_key(raw_k)
            s = self.shadow[k]
            vd = v.detach()
            if k in self._buffer_keys or not vd.is_floating_point() or not req_grad.get(k, False):
                s.copy_(vd.to(device=s.device, dtype=s.dtype))
            elif vd.device == s.device and vd.dtype == s.dtype:
                s_fl.append(s)
                v_fl.append(vd)
            else:
                s.mul_(d).add_(vd.to(device=s.device, dtype=s.dtype), alpha=1.0 - d)
        if s_fl:
            torch._foreach_mul_(s_fl, d)
            torch._foreach_add_(s_fl, v_fl, alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: PairModel):
        sd = model.state_dict()
        backup = {k: v.detach().cpu().clone() for k, v in sd.items()}
        try:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    v.copy_(self.shadow[_clean_state_key(raw_k)].to(device=v.device, dtype=v.dtype))
            yield model
        finally:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    v.copy_(backup[raw_k].to(device=v.device, dtype=v.dtype))

    def save(
        self,
        path: str | Path,
        model: PairModel,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
    ) -> None:
        with self.apply_to(model):
            ext = {**(extra or {}), "ema_decay": self.decay, "ema_updates": self.num_updates, "val_is_raw_model": False}
            model.save(path, config=config, extra=ext, calibration=calibration)


# ---------------------------------------------------------------------------------------------------
# Parameter Grouping with Layerwise Decay
# ---------------------------------------------------------------------------------------------------

def _is_no_decay_param(mod: nn.Module, param_name: str, param: nn.Parameter) -> bool:
    if isinstance(mod, _NO_DECAY_MODULE_TYPES):
        return True
    if param_name in ("bias", "biases", "b", "Fourier frequencies", "log_t", "scale"):
        return True
    if param_name.endswith(".bias") or param_name.endswith(".biases"):
        return True
    return param.ndim <= 1


def _split_decay(root: nn.Module, seen: set[int]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    dec, ndec = [], []
    for _, mod in root.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            pid = id(p)
            if pid in seen or not p.requires_grad:
                continue
            seen.add(pid)
            if _is_no_decay_param(mod, pname, p):
                ndec.append(p)
            else:
                dec.append(p)
    return dec, ndec


def build_parameter_groups(model: PairModel, temp: Temperature, cfg: "TrainConfig") -> list[dict[str, Any]]:
    model.spectrum_encoder.set_dreams_trainable(
        unfreeze_top_layers=cfg.unfreeze_top_layers,
        train_front_end=cfg.train_dreams_front_end,
        train_tokens=True,
        train_fourier_ext=True,
    )
    seen: set[int] = set()
    groups: list[dict[str, Any]] = []

    def _add(name: str, params: list[nn.Parameter], base_lr: float, wd: float, role: str) -> None:
        if params:
            groups.append({
                "name": name, "role": role, "base_lr": float(base_lr),
                "params": params, "lr": float(base_lr), "weight_decay": float(wd),
            })

    te = model.spectrum_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    for i in range(n_layers):
        layer_lr = cfg.lr_pretrained_top * (cfg.dreams_layer_decay ** ((n_layers - 1) - i))
        ld, lnd = [], []
        for mod in (te.atts[i], te.ffs[i], te.scales[2 * i], te.scales[2 * i + 1]):
            d_p, nd_p = _split_decay(mod, seen)
            ld.extend(d_p)
            lnd.extend(nd_p)
        _add(f"dreams_L{i}_decay", ld, layer_lr, cfg.weight_decay, "backbone")
        _add(f"dreams_L{i}_no_decay", lnd, layer_lr, 0.0, "backbone")

    if te.pre_norm:
        fn_d, fn_nd = _split_decay(te.scales[-1], seen)
        _add("dreams_final_norm_decay", fn_d, cfg.lr_pretrained_top, cfg.weight_decay, "backbone")
        _add("dreams_final_norm_no_decay", fn_nd, cfg.lr_pretrained_top, 0.0, "backbone")

    if cfg.train_dreams_front_end:
        fe_lr = cfg.lr_pretrained_top * (cfg.dreams_layer_decay ** n_layers)
        fe_d, fe_nd = [], []
        for mod in (model.spectrum_encoder.backbone.ff_fourier, model.spectrum_encoder.backbone.ff_peak):
            d_p, nd_p = _split_decay(mod, seen)
            fe_d.extend(d_p)
            fe_nd.extend(nd_p)
        _add("dreams_fe_decay", fe_d, fe_lr, cfg.weight_decay, "backbone")
        _add("dreams_fe_no_decay", fe_nd, fe_lr, 0.0, "backbone")

    tok_d, tok_nd = _split_decay(model.spectrum_encoder.tokens, seen)
    _add("cond_tokens_decay", tok_d, cfg.lr_cond_tokens, cfg.weight_decay, "head")
    _add("cond_tokens_no_decay", tok_nd, cfg.lr_cond_tokens, 0.0, "head")

    if model.spectrum_encoder.fourier_ext is not None:
        fx_d, fx_nd = _split_decay(model.spectrum_encoder.fourier_ext, seen)
        _add("fourier_ext_decay", fx_d, cfg.lr_fourier_ext, cfg.weight_decay, "backbone")
        _add("fourier_ext_no_decay", fx_nd, cfg.lr_fourier_ext, 0.0, "backbone")

    st_d, st_nd = _split_decay(model.structure_encoder, seen)
    if temp.learn:
        t_d, t_nd = _split_decay(temp, seen)
        st_d.extend(t_d)
        st_nd.extend(t_nd)
    _add("structure_decay", st_d, cfg.lr_new, cfg.weight_decay, "head")
    _add("structure_no_decay", st_nd, cfg.lr_new, 0.0, "head")

    all_ids = [id(p) for g in groups for p in g["params"]]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("build_parameter_groups invariant violated: duplicate parameter across groups")
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if temp.learn:
        trainable_ids |= {id(p) for p in temp.parameters() if p.requires_grad}
    missing = trainable_ids - set(all_ids)
    if missing:
        raise RuntimeError(f"build_parameter_groups invariant violated: {len(missing)} trainable params missing")
    return groups


# ---------------------------------------------------------------------------------------------------
# Config & Zero-Leakage Data Loader (with HybridSparse / Sparse + multi-simulator manifests)
# ---------------------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    run_name: str = "ranker_v3"
    dreams_checkpoint: str = ""
    library: str = ""
    pool_a: str = ""
    library_keys: str = ""
    banned_keys: str = ""
    sim_exclude_keys: str = ""
    simulated_manifests: str = ""  # comma-separated manifest JSONs or parquets
    simulated_molecules: str = ""
    library_adduct_weights: str = "balanced_target"
    simulated_adduct_weights: str = ""
    exact_formula_negatives: str = ""
    train_molecule_formulas: str = ""
    val_exact_formula_panel: str = ""
    hybrid_cache: str = ""
    out_dir: str = ""

    # Ranker v3/v3.1 architecture
    attention_mask_mode: str = "key"
    condition_mode: str = "additive"
    use_instrument_token: bool = True
    use_simulated_inst_token: bool = True
    strip_stereo: bool = True
    fourier_periods: tuple[float, ...] = (2000.0, 4000.0)
    structure_encoder: str = "hybrid"  # hybrid | fingerprint
    hybrid_hidden_fp: int = 1024
    hybrid_hidden_maccs: int = 128
    hybrid_hidden_desc: int = 128
    hybrid_n_blocks: int = 2
    hybrid_swiglu_hidden: int = 1536
    hybrid_dropout: float = 0.10

    # Temperature (fixes T=0.01 hard clamp!)
    temperature: float = 0.028
    learn_temperature: bool = True
    min_temp: float = 0.003

    # Schedule & regularization
    epochs: int = 30
    batch_size: int = 512
    grad_accum: int = 1
    synthetic_cap: float = 0.30
    simulated_cap: float = 0.6666667
    batch_mode: str = "mixed"
    condition_dropout: float = 0.10
    energy_dropout: float = 0.50
    intensity_transform: str = "linear"

    hard_negatives: bool = True
    k_negatives: int = 16
    max_neg_per_batch: int = 8192
    neg_encode_chunk: int = 2048
    exact_pubchem_share: float = 0.50
    negative_library_share: float = 0.50
    curriculum_final_share: float = 0.35
    curriculum_lr_restart: float = 0.35
    curriculum_warmup_steps: int = 150
    min_epochs_for_health_gate: int = 5
    strict_health_gate: bool = True
    val_adduct_weights: str = "multi_adduct"
    val_in_neg_pool_frac: float = 0.5
    val_select_metric: str = "in_neg_pool"

    unfreeze_top_layers: int = 4
    train_dreams_front_end: bool = False
    lr_pretrained_top: float = 8e-5
    dreams_layer_decay: float = 0.75
    lr_cond_tokens: float = 4e-4
    lr_fourier_ext: float = 1e-4
    lr_new: float = 1e-3
    weight_decay: float = 0.01
    head_warmup_steps: int = 250
    backbone_warmup_steps: int = 300
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    mixed_precision: bool = True

    n_val_molecules: int = 3000
    n_train_molecules: int | None = None
    n_simulated_molecules: int | None = None
    max_steps_per_epoch: int | None = None
    processes: int = 0
    prefetch_batches: bool = True
    use_tf32: bool = True
    compile_model: bool = True
    seed: int = 0
    device: str = "auto"
    log_every: int = 50
    profile_sync: bool = False
    max_wall_seconds: float = 0.0
    resume: str = ""
    tiny_model_test: bool = False


def resolve_default_processes(requested: int = 0) -> int:
    """Auto-size CPU featurization processes to `min(max(os.cpu_count() or 8, 4), 12)` when `<= 0`."""
    if int(requested) > 0:
        return int(requested)
    return min(max(os.cpu_count() or 8, 4), 12)


def make_log(path: Path | None):
    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(line + "\n")

    return log


def cosine_decay(step: int, total: int, warmup: int = 0) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def lr_schedule_mult(
    step: int, total_steps: int, head_warmup: int, backbone_warmup: int,
    curriculum_start: int | None, curriculum_restart: float, curriculum_warmup: int,
) -> tuple[float, float]:
    if head_warmup > 0 and step < head_warmup:
        return 0.0, (step + 1) / max(1, head_warmup)
    if curriculum_start is not None and step >= curriculum_start:
        s = step - curriculum_start
        if curriculum_warmup and s < curriculum_warmup:
            m = curriculum_restart * (s + 1) / curriculum_warmup
        else:
            m = curriculum_restart * cosine_decay(s - curriculum_warmup, max(1, total_steps - curriculum_start - curriculum_warmup))
        return m, m
    s_post = step - head_warmup
    t_post = max(1, total_steps - head_warmup)
    base = cosine_decay(s_post, t_post, warmup=0)
    b_warm = min(1.0, (s_post + 1) / max(1, backbone_warmup)) if backbone_warmup > 0 else 1.0
    return base * b_warm, base


def _take_feats(feats: HybridSparse | Sparse, keep_indices: list[int]) -> HybridSparse | Sparse:
    """Slice a `HybridSparse` or `Sparse` table cleanly to `keep_indices` without recomputing RDKit features."""
    idx_arr = np.asarray(keep_indices, dtype=np.int64)
    if isinstance(feats, HybridSparse):
        n = len(keep_indices)
        r2_lens = np.empty(n, dtype=np.int32)
        r3_lens = np.empty(n, dtype=np.int32)
        r2_i, r2_c, r3_i, r3_c = [], [], [], []
        for out_i, p in enumerate(keep_indices):
            if not feats.ok[p]:
                r2_lens[out_i] = -1
                r3_lens[out_i] = 0
                continue
            a2, b2 = int(feats.r2_offsets[p]), int(feats.r2_offsets[p + 1])
            r2_lens[out_i] = b2 - a2
            r2_i.append(feats.r2_idx[a2:b2])
            r2_c.append(feats.r2_cnt[a2:b2])
            a3, b3 = int(feats.r3_offsets[p]), int(feats.r3_offsets[p + 1])
            r3_lens[out_i] = b3 - a3
            r3_i.append(feats.r3_idx[a3:b3])
            r3_c.append(feats.r3_cnt[a3:b3])
        empty_u16 = np.zeros(0, np.uint16)
        return HybridSparse(
            r2_lens=r2_lens,
            r2_idx=np.concatenate(r2_i) if r2_i else empty_u16,
            r2_cnt=np.concatenate(r2_c) if r2_c else empty_u16,
            r3_lens=r3_lens,
            r3_idx=np.concatenate(r3_i) if r3_i else empty_u16,
            r3_cnt=np.concatenate(r3_c) if r3_c else empty_u16,
            maccs=feats.maccs[idx_arr].copy(),
            desc=feats.desc[idx_arr].copy(),
        )
    n = len(keep_indices)
    lens = np.empty(n, dtype=np.int32)
    idx_l, cnt_l = [], []
    for out_i, p in enumerate(keep_indices):
        if not feats.ok[p]:
            lens[out_i] = -1
            continue
        a, b = int(feats.offsets[p]), int(feats.offsets[p + 1])
        lens[out_i] = b - a
        idx_l.append(feats.idx[a:b])
        cnt_l.append(feats.cnt[a:b])
    empty_u16 = np.zeros(0, np.uint16)
    return Sparse(
        lens=lens,
        idx=np.concatenate(idx_l) if idx_l else empty_u16,
        cnt=np.concatenate(cnt_l) if cnt_l else empty_u16,
    )


def _concat_feats(parts: list[HybridSparse | Sparse]) -> HybridSparse | Sparse:
    """Concatenate multiple `HybridSparse` or `Sparse` tables along the molecule axis."""
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], HybridSparse):
        r2_lens = np.concatenate([
            np.where(p.ok, np.diff(p.r2_offsets), -1).astype(np.int32)
            for p in parts
        ])
        r3_lens = np.concatenate([np.diff(p.r3_offsets).astype(np.int32) for p in parts])
        return HybridSparse(
            r2_lens=r2_lens,
            r2_idx=np.concatenate([p.r2_idx for p in parts]),
            r2_cnt=np.concatenate([p.r2_cnt for p in parts]),
            r3_lens=r3_lens,
            r3_idx=np.concatenate([p.r3_idx for p in parts]),
            r3_cnt=np.concatenate([p.r3_cnt for p in parts]),
            maccs=np.concatenate([p.maccs for p in parts], axis=0),
            desc=np.concatenate([p.desc for p in parts], axis=0),
        )
    lens = np.concatenate([
        np.where(p.ok, np.diff(p.offsets), -1).astype(np.int32)
        for p in parts
    ])
    return Sparse(
        lens=lens,
        idx=np.concatenate([p.idx for p in parts]),
        cnt=np.concatenate([p.cnt for p in parts]),
    )


def _featurize_smiles(
    smiles: list[str],
    structure_encoder: str,
    processes: int,
    *,
    strip_stereo: bool = False,
    hybrid_cache: HybridFeatureCache | None = None,
    log=None,
    label: str = "featurize",
) -> HybridSparse | Sparse:
    if structure_encoder == "hybrid":
        if hybrid_cache is not None:
            return hybrid_cache.lookup(
                smiles,
                strip_stereo=strip_stereo,
                fallback_processes=processes,
                log=log,
                label=label,
            )
        return hybrid_fingerprints(smiles, processes=processes, strip_stereo=strip_stereo, log=log, label=label)
    return fingerprints(smiles, processes=processes, strip_stereo=strip_stereo)


def _check_embedding_table_rows(
    weight: torch.Tensor,
    active_rows: list[int] | None = None,
    *,
    init_weight: torch.Tensor | None = None,
    min_norm: float = 1e-6,
    min_delta: float = 1e-6,
) -> dict[str, Any]:
    w = weight.detach().float().cpu()
    n_total = int(w.shape[0])
    rows = sorted({int(r) for r in active_rows if 0 <= int(r) < n_total}) if active_rows is not None else list(range(n_total))
    row_norms = w.norm(dim=-1)
    row_deltas = (w - init_weight.detach().float().cpu()).norm(dim=-1) if init_weight is not None else None
    dead: list[int] = []
    unmoved: list[int] = []
    min_seen = float("inf")
    min_delta_seen = float("inf")
    for r in rows:
        nv = float(row_norms[r].item())
        if not math.isfinite(nv) or nv <= min_norm:
            dead.append(r)
        if math.isfinite(nv) and nv < min_seen:
            min_seen = nv
        if row_deltas is not None:
            dv = float(row_deltas[r].item())
            if not math.isfinite(dv) or dv <= min_delta:
                unmoved.append(r)
            if math.isfinite(dv) and dv < min_delta_seen:
                min_delta_seen = dv
    return {
        "total_rows": n_total,
        "checked_rows": len(rows),
        "dead_rows": dead,
        "unmoved_rows": unmoved,
        "min_row_l2": round(0.0 if not rows or not math.isfinite(min_seen) else min_seen, 6),
        "min_row_delta_l2": (
            round(0.0 if not rows or not math.isfinite(min_delta_seen) else min_delta_seen, 6)
            if row_deltas is not None
            else None
        ),
        "ok": len(dead) == 0 and len(unmoved) == 0 and len(rows) > 0,
    }


def evaluate_ranker_health_gate(
    model: PairModel,
    temp: Temperature,
    movement: dict[str, Any],
    best_epoch: int,
    completed_epochs: int,
    cfg: TrainConfig,
    *,
    active_rows: dict[str, list[int]] | None = None,
    cond_init_weights: dict[str, torch.Tensor] | None = None,
    rare_rows: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mandatory ML/DL Health Gates (#1 & #2): movement >= 1%, no step-0 revert, scalar headroom >= 5%, per-row norms & deltas."""
    te = model.spectrum_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    n_unf = n_layers if (cfg.unfreeze_top_layers < 0 or cfg.unfreeze_top_layers >= n_layers) else int(cfg.unfreeze_top_layers)
    first_unf = n_layers - n_unf
    unfrozen_rels = [
        float(movement[f"dreams_layer_{i}"]["rel_l2"])
        for i in range(first_unf, n_layers)
        if f"dreams_layer_{i}" in movement
    ]
    unfrozen_min_rel = min(unfrozen_rels) if unfrozen_rels else 0.0
    struct_rel = float((movement.get("structure_encoder") or {}).get("rel_l2", 0.0))
    unk_ad = float(movement.get("probe_adduct_unknown_l2", 0.0))
    unk_in = float(movement.get("probe_instrument_unknown_l2", 0.0))
    within_5pct = bool(temp.is_near_floor(1.05) or (temp.learn and temp.value >= temp.max_temp * 0.95))

    table_checks: dict[str, Any] = {}
    rare_checks: dict[str, Any] = {}
    for tname, (kind, param) in _ranker_conditioning_tables(model).items():
        rows_k = active_rows.get(kind) if active_rows is not None else None
        init_w = cond_init_weights.get(tname) if cond_init_weights is not None else None
        table_checks[tname] = _check_embedding_table_rows(param, rows_k, init_weight=init_w)
        if rare_rows is not None:
            r_list = rare_rows.get(kind) or []
            if r_list:
                rc = _check_embedding_table_rows(param, r_list, init_weight=init_w)
                rare_checks[tname] = {
                    "checked_rare_rows": rc["checked_rows"],
                    "dead_rows": rc["dead_rows"],
                    "unmoved_rows": rc["unmoved_rows"],
                }
    all_cond_rows_live = all(bool(tc["ok"]) for tc in table_checks.values())

    checks = {
        "not_step0_revert": bool(best_epoch > 0),
        "unfrozen_moved_ge_1pct": bool((unfrozen_min_rel >= 0.01) if n_unf > 0 else True),
        "structure_encoder_moved_ge_1pct": bool(struct_rel >= 0.01),
        "unknown_adduct_nonzero": bool(unk_ad > 1e-6),
        "unknown_instrument_nonzero": bool((unk_in > 1e-6) if cfg.use_instrument_token else True),
        "conditioning_rows_live": bool(all_cond_rows_live),
        "scalar_unclamped": bool(not within_5pct),
    }
    failures = [k for k, ok in checks.items() if not ok]
    enforced = int(completed_epochs) >= int(cfg.min_epochs_for_health_gate)
    return {
        "enforced": enforced,
        "strict": bool(cfg.strict_health_gate),
        "completed_epochs": int(completed_epochs),
        "min_epochs_for_health_gate": int(cfg.min_epochs_for_health_gate),
        "best_epoch": int(best_epoch),
        "reverted_to_step0": bool(best_epoch == 0),
        "unfrozen_dreams_layers": list(range(first_unf, n_layers)),
        "unfrozen_min_rel_l2": round(unfrozen_min_rel, 6),
        "dreams_final_norm_rel_l2": (
            round(float(movement["dreams_final_norm"]["rel_l2"]), 6)
            if "dreams_final_norm" in movement
            else None
        ),
        "gate1_1pct_exempt_buckets": {
            "dreams_final_norm": (
                "1D LayerNorm scale/bias initialized at 1.0 (~1K params); naturally moves 0.1-0.8% "
                "under healthy training and is exempt from the >=1% dense-matrix floor (logged for observability)."
            )
        },
        "structure_encoder_rel_l2": round(struct_rel, 6),
        "probe_adduct_unknown_l2": round(unk_ad, 6),
        "probe_instrument_unknown_l2": round(unk_in, 6),
        "conditioning_row_checks": table_checks,
        "informational_rare_row_checks": rare_checks,
        "scalar_headroom": {
            "temperature": round(temp.value, 6),
            "learn_temperature": bool(temp.learn),
            "min_temp": temp.min_temp,
            "max_temp": temp.max_temp,
            "within_5pct_of_bound": within_5pct,
        },
        "checks": checks,
        "health_gate_failures": failures,
        "health_gate_passed": len(failures) == 0,
    }


def evaluate_ranker_epoch1_sanity(
    model: PairModel,
    temp: Temperature,
    movement: dict[str, Any],
    cfg: TrainConfig,
    *,
    backbones_unfrozen: bool = True,
) -> dict[str, Any]:
    """Fast-fail Epoch-1 health probe: catches NaN/Inf weights, clamped scalars, or frozen optimizer after 1 epoch."""
    nonfinite: list[str] = []
    for name, p in model.named_parameters():
        if not torch.isfinite(p.detach()).all():
            nonfinite.append(name)
    for name, b in model.named_buffers():
        if b.is_floating_point() and not torch.isfinite(b.detach()).all():
            nonfinite.append(name)
    t_val = temp.value
    if not math.isfinite(t_val) or not torch.isfinite(temp.log_t.detach()).all():
        nonfinite.append("temperature")

    finite_ok = len(nonfinite) == 0
    within_5pct = bool(temp.is_near_floor(1.05) or (temp.learn and t_val >= temp.max_temp * 0.95))

    te = model.spectrum_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    n_unf = n_layers if (cfg.unfreeze_top_layers < 0 or cfg.unfreeze_top_layers >= n_layers) else int(cfg.unfreeze_top_layers)
    top_l = n_layers - 1
    top_rel = float((movement.get(f"dreams_layer_{top_l}") or {}).get("rel_l2", 0.0))
    struct_rel = float((movement.get("structure_encoder") or {}).get("rel_l2", 0.0))
    top_dreams_ok = bool((top_rel > 1e-4) if (n_unf > 0 and backbones_unfrozen) else True)
    struct_ok = bool(struct_rel > 1e-4)

    checks = {
        "finite_weights_and_scalars": finite_ok,
        "scalars_unclamped": bool(not within_5pct),
        "structure_encoder_moved_gt_1e4": struct_ok,
        "top_dreams_moved_gt_1e4": top_dreams_ok,
    }
    failures = [k for k, ok in checks.items() if not ok]
    enforced = int(cfg.epochs) >= int(cfg.min_epochs_for_health_gate)
    return {
        "epoch": 1,
        "enforced": enforced,
        "fatal_nonfinite": not finite_ok,
        "nonfinite_tensors": nonfinite[:10],
        "temperature": round(t_val, 6) if math.isfinite(t_val) else None,
        "top_dreams_layer": top_l,
        "top_dreams_rel_l2": round(top_rel, 6),
        "structure_encoder_rel_l2": round(struct_rel, 6),
        "checks": checks,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def _select_ranker_val_mrr(
    val: dict[str, Any],
    cfg: TrainConfig,
    *,
    has_exact_sampler: bool = True,
) -> tuple[float, str]:
    in_blk = val.get("rest_in_neg_pool") or {}
    if (
        has_exact_sampler
        and cfg.val_select_metric == "in_neg_pool"
        and float(cfg.val_in_neg_pool_frac) > 0.0
        and int(in_blk.get("n", 0)) > 0
    ):
        return float(in_blk.get("mrr@25", 0.0)), "in_neg_pool"
    return float((val.get("rest") or {}).get("mrr@25", 0.0)), "all"


def _write_checkpoint_record(
    ckpt_path: Path,
    *,
    epoch: int,
    step: int,
    val: dict[str, Any],
    calibration: dict[str, Any],
    temperature: float,
    movement: dict[str, Any],
    health_gate: dict[str, Any],
    is_ema: bool,
    strip_stereo: bool = True,
    use_simulated_inst_token: bool = True,
    val_select_metric: str = "all",
) -> Path:
    rec_path = ckpt_path.with_suffix(".record.json")
    val_all = float((val.get("rest") or {}).get("mrr@25", 0.0))
    val_in = float(val.get("val_mrr_in_neg_pool", (val.get("rest_in_neg_pool") or {}).get("mrr@25", 0.0)))
    val_out = float(val.get("val_mrr_out_neg_pool", (val.get("rest_out_neg_pool") or {}).get("mrr@25", 0.0)))
    payload = {
        "checkpoint": ckpt_path.name,
        "version": "ranker_v3.1",
        "strip_stereo": bool(strip_stereo),
        "use_simulated_inst_token": bool(use_simulated_inst_token),
        "is_ema": bool(is_ema),
        "epoch": int(epoch),
        "step": int(step),
        "val_rest_mrr25": val_all,
        "val_mrr_all": val_all,
        "val_mrr_in_neg_pool": val_in,
        "val_mrr_out_neg_pool": val_out,
        "val_mrr_neg_pool_gap": float(val.get("val_mrr_neg_pool_gap", 0.0)),
        "val_select_metric": str(val_select_metric),
        "temperature": round(float(temperature), 6),
        "calibration": calibration,
        "movement_rel_l2": movement,
        "health_gate": health_gate,
        "health_gate_passed": bool(health_gate["health_gate_passed"]),
        "health_gate_failures": list(health_gate.get("health_gate_failures") or []),
    }
    _atomic_write_text(rec_path, json.dumps(_json_safe(payload), indent=2, default=str) + "\n")
    return rec_path


def _dense_rows_of(feats: HybridSparse | Sparse, positions: np.ndarray) -> np.ndarray:
    pos = np.asarray(positions, dtype=np.int64)
    if isinstance(feats, HybridSparse):
        return feats.dense_rows(pos)
    out = np.zeros((len(pos), 4096), dtype=np.float32)
    for i, p in enumerate(pos.tolist()):
        a, b = int(feats.offsets[p]), int(feats.offsets[p + 1])
        if b > a:
            out[i, feats.idx[a:b].astype(np.int64)] = np.log1p(feats.cnt[a:b].astype(np.float32))
    return out


class RankerV3TrainingData:
    """Zero-leakage data loader for Ranker v3 with HybridStructureEncoder & multi-simulator manifests."""

    def __init__(self, cfg: TrainConfig, log=print):
        t0 = time.time()
        eff_processes = resolve_default_processes(cfg.processes)
        self.strip_stereo = bool(cfg.strip_stereo)
        self.use_simulated_inst_token = bool(cfg.use_instrument_token and cfg.use_simulated_inst_token)
        hybrid_cache: HybridFeatureCache | None = None
        if cfg.hybrid_cache and cfg.structure_encoder == "hybrid":
            cache_p = Path(cfg.hybrid_cache)
            if not cache_p.is_file():
                raise FileNotFoundError(f"--hybrid-cache file not found: {cache_p}")
            hybrid_cache = HybridFeatureCache.load(
                cache_p,
                expected_strip_stereo=self.strip_stereo,
                log=log,
            )

        self.banned = read_key_file(cfg.banned_keys, required=True)
        self.banned14 = {k[:14] for k in self.banned}
        if not self.banned:
            raise RuntimeError(f"banned_keys file is empty: {cfg.banned_keys}")
        self.sim_exclude = read_key_file(cfg.sim_exclude_keys, required=True) if cfg.sim_exclude_keys else set()

        lib_path = Path(cfg.library)
        schema_names = set(pq.read_schema(lib_path).names)
        read_meta = ["molecule_key", "normalized_smiles"]
        for opt_c in ("exact_mass", "ingest_lib", "inchikey14"):
            if opt_c in schema_names:
                read_meta.append(opt_c)
        lib_tbl = pq.read_table(lib_path, columns=read_meta)
        row_keys = lib_tbl.column("molecule_key").to_pylist()
        row_smiles = lib_tbl.column("normalized_smiles").to_pylist()
        row_mass = lib_tbl.column("exact_mass").to_numpy(zero_copy_only=False) if "exact_mass" in schema_names else None
        row_ing = lib_tbl.column("ingest_lib").to_pylist() if "ingest_lib" in schema_names else None
        row_ik = lib_tbl.column("inchikey14").to_pylist() if "inchikey14" in schema_names else None

        smiles_of: dict[str, str] = {}
        mass_of: dict[str, float] = {}
        ik14_of: dict[str, str] = {}
        ik14_banned: set[str] = set()
        e180_from_lib: dict[str, bool] = {}
        for i, (k, s) in enumerate(zip(row_keys, row_smiles)):
            if k not in smiles_of and s:
                smiles_of[k] = s
                if row_mass is not None:
                    mass_of[k] = float(row_mass[i])
            if row_ing is not None:
                e180_from_lib[k] = e180_from_lib.get(k, True) and (row_ing[i] == "enveda-180")
            if row_ik is not None and row_ik[i]:
                ik_val = str(row_ik[i])[:14]
                if k not in ik14_of:
                    ik14_of[k] = ik_val
                if ik_val in self.banned14:
                    ik14_banned.add(k)
        if ik14_banned:
            self.banned |= ik14_banned
            self.banned14 = {k[:14] for k in self.banned}

        all_lib_keys = set(smiles_of.keys())
        kept = sorted((k for k in all_lib_keys if k not in self.banned and k[:14] not in self.banned14), key=key_hash)
        val_keys_raw = kept[: cfg.n_val_molecules]
        train_keys_raw = (
            kept[cfg.n_val_molecules :]
            if cfg.n_train_molecules is None
            else kept[cfg.n_val_molecules : cfg.n_val_molecules + cfg.n_train_molecules]
        )

        # Featurize real library molecules ONCE (with live progress logging!)
        real_keys = train_keys_raw + val_keys_raw
        log(
            f"featurizing {len(real_keys):,} real library molecules ({cfg.structure_encoder}, "
            f"strip_stereo={self.strip_stereo}, processes={eff_processes})..."
        )
        real_feats = _featurize_smiles(
            [smiles_of[k] for k in real_keys],
            cfg.structure_encoder,
            eff_processes,
            strip_stereo=self.strip_stereo,
            hybrid_cache=hybrid_cache,
            log=log,
            label="real_mols",
        )
        n_tr_raw = len(train_keys_raw)
        ok_tr_pos = [i for i in range(n_tr_raw) if real_feats.ok[i]]
        ok_val_pos = [i for i in range(n_tr_raw, len(real_keys)) if real_feats.ok[i]]
        train_keys = [real_keys[i] for i in ok_tr_pos]
        val_keys = [real_keys[i] for i in ok_val_pos]

        if cfg.library_keys and Path(cfg.library_keys).is_file():
            lk = pq.read_table(cfg.library_keys)
            e180 = {
                k for k, e in zip(lk.column("molecule_key").to_pylist(), lk.column("enveda180_only").to_numpy(zero_copy_only=False)) if e
            }
        else:
            e180 = {k for k, fl in e180_from_lib.items() if fl}

        # Multi-simulator synthetic molecules (filtered cleanly for RDKit featurization `ok`)
        self.n_library_train = len(train_keys)
        val_set = set(val_keys)
        val14 = {k[:14] for k in val_keys} | {ik14_of[k] for k in val_keys if k in ik14_of}
        sim_keys: list[str] = []
        sim_sources: list[tuple[str, Path]] = []
        sim_feats_ok: HybridSparse | Sparse | None = None
        if cfg.simulated_manifests:
            sim_sources, sim_mol_paths = resolve_simulated_manifests(cfg.simulated_manifests, cfg.simulated_molecules)
            lib14 = {k[:14] for k in all_lib_keys}
            seen_sim: set[str] = set()
            filtered_sim: list[tuple[str, str, float]] = []
            for mp in sim_mol_paths:
                if not mp.is_file():
                    raise FileNotFoundError(f"Simulated molecules table not found: {mp}")
                st = pq.read_table(mp, columns=["molecule_key", "smiles", "exact_mass"])
                for k, s, m in zip(
                    st.column("molecule_key").to_pylist(),
                    st.column("smiles").to_pylist(),
                    st.column("exact_mass").to_numpy(zero_copy_only=False),
                ):
                    if k in seen_sim or not s:
                        continue
                    if (
                        k in self.banned or k[:14] in self.banned14
                        or k in self.sim_exclude
                        or k in all_lib_keys or k[:14] in lib14
                        or k in val_set or k[:14] in val14
                    ):
                        continue
                    seen_sim.add(k)
                    filtered_sim.append((k, s, float(m)))
            if cfg.n_simulated_molecules is not None:
                filtered_sim = filtered_sim[: cfg.n_simulated_molecules]
            if filtered_sim:
                log(
                    f"featurizing {len(filtered_sim):,} simulated molecules ({cfg.structure_encoder}, "
                    f"strip_stereo={self.strip_stereo}, processes={eff_processes})..."
                )
                raw_sim_feats = _featurize_smiles(
                    [s for _, s, _ in filtered_sim],
                    cfg.structure_encoder,
                    eff_processes,
                    strip_stereo=self.strip_stereo,
                    hybrid_cache=hybrid_cache,
                    log=log,
                    label="sim_mols",
                )
                ok_sim_pos = [i for i in range(len(filtered_sim)) if raw_sim_feats.ok[i]]
                sim_feats_ok = _take_feats(raw_sim_feats, ok_sim_pos)
                for i in ok_sim_pos:
                    k, s, m = filtered_sim[i]
                    sim_keys.append(k)
                    smiles_of[k] = s
                    mass_of[k] = m
            train_keys = train_keys + sim_keys

        # Hard zero-leakage assertions!
        self.leakage_audit = {
            "banned_total": len(self.banned),
            "banned14_total": len(self.banned14),
            "real_train": assert_zero_leakage("real_train", train_keys[: self.n_library_train], self.banned, self.banned14),
            "sim_train": assert_zero_leakage("sim_train", sim_keys, self.banned, self.banned14),
            "val": assert_zero_leakage("val", val_keys, self.banned, self.banned14),
            "train_vs_val_overlap": 0,
        }
        if any(k in val_set or k[:14] in val14 for k in train_keys):
            raise RuntimeError("ZERO-LEAKAGE VIOLATION: train_vs_val overlap")

        self.molecules = train_keys + val_keys
        self.smiles = [smiles_of[k] for k in self.molecules]
        self.n_train = len(train_keys)
        self.n_val = len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))
        self.simulated = np.zeros(len(self.molecules), bool)
        self.simulated[self.n_library_train : self.n_train] = True

        # Assemble structure features in exact `self.molecules` order: [real_train, sim_train, val]
        feat_parts: list[HybridSparse | Sparse] = [_take_feats(real_feats, ok_tr_pos)]
        if sim_feats_ok is not None and len(sim_keys) > 0:
            feat_parts.append(sim_feats_ok)
        if ok_val_pos:
            feat_parts.append(_take_feats(real_feats, ok_val_pos))
        self.mol_feats = _concat_feats(feat_parts)
        if len(self.mol_feats) != len(self.molecules) or not bool(self.mol_feats.ok.all()):
            raise RuntimeError("admitted molecule structure features alignment check failed")

        # Descriptor standardization stats computed strictly on training molecules in float64 (avoids float32 accumulation error!)
        self.desc_mean: np.ndarray | None = None
        self.desc_std: np.ndarray | None = None
        if isinstance(self.mol_feats, HybridSparse) and self.n_train > 0:
            tr_desc64 = self.mol_feats.desc[: self.n_train].astype(np.float64)
            self.desc_mean = tr_desc64.mean(axis=0).astype(np.float32)
            self.desc_std = np.maximum(tr_desc64.std(axis=0), 1e-4).astype(np.float32)

        log(
            f"molecules: {self.n_library_train:,} real train + {len(sim_keys):,} sim train + {self.n_val:,} val "
            f"(banned={len(self.banned):,}, runtime_leakage=0)"
        )

        if any(k not in mass_of for k in self.molecules):
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt

            for k, s in zip(self.molecules, self.smiles):
                if k not in mass_of:
                    m = Chem.MolFromSmiles(s)
                    mass_of[k] = float(ExactMolWt(m)) if m is not None else 0.0
        self.masses = np.array([mass_of[k] for k in self.molecules], dtype=np.float64)

        # Load real spectra
        keep_real = set(self.molecules[: self.n_library_train]) | val_set
        mask_real = np.fromiter((k in keep_real for k in row_keys), bool, len(row_keys))
        real_parts: list[SpectrumStore] = []
        start = 0
        pf = pq.ParquetFile(lib_path)
        for b in pf.iter_batches(batch_size=100_000, columns=LIBRARY_COLUMNS):
            m = mask_real[start : start + b.num_rows]
            start += b.num_rows
            if not m.any():
                continue
            t = pa.Table.from_batches([b]) if m.all() else pa.Table.from_batches([b]).filter(pa.array(m))
            real_parts.append(SpectrumStore.from_arrow(t, self.index, intensity_transform=cfg.intensity_transform))
        self.store = SpectrumStore.concat(real_parts)
        n_lib_spectra = self.store.n
        log(f"real spectra loaded: {n_lib_spectra:,} rows, {len(self.store.mz):,} peaks ({time.time() - t0:.1f} s)")

        # Load multi-simulator synthetic spectra
        self.sim_row_sampling = None
        if sim_keys and sim_sources:
            keep_sim = set(sim_keys)
            sim_parts: list[SpectrumStore] = []
            src_parts: list[np.ndarray] = []
            for src_i, (_, src_path) in enumerate(sim_sources):
                f_sim = pq.ParquetFile(src_path)
                for b in f_sim.iter_batches(batch_size=200_000, columns=LIBRARY_COLUMNS):
                    t = pa.Table.from_batches([b])
                    m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
                    if not m.any():
                        continue
                    t = t if m.all() else t.filter(pa.array(m))
                    st_part = SpectrumStore.from_arrow(
                        t,
                        self.index,
                        intensity_transform=cfg.intensity_transform,
                        instrument_override=SIMULATED_INSTRUMENT_ID if self.use_simulated_inst_token else None,
                    )
                    sim_parts.append(st_part)
                    src_parts.append(np.full(st_part.n, src_i, dtype=np.int16))
            sim_store = SpectrumStore.concat(sim_parts)
            sim_src_ids = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int16)
            self.store = SpectrumStore.concat([self.store, sim_store])
            log(f"simulated spectra loaded: {self.store.n - n_lib_spectra:,} rows across {len(sim_sources)} sources ({time.time() - t0:.1f} s)")
            self.rows = self.store.rows_by_molecule(len(self.molecules))
            parsed_w = parse_adduct_or_source_weights(cfg.simulated_adduct_weights, [n for n, _ in sim_sources])
            if parsed_w is not None:
                w_mode, w_map = parsed_w
                if w_mode == "source":
                    full_groups = np.full(self.store.n, -1, dtype=np.int64)
                    full_groups[n_lib_spectra:] = sim_src_ids
                    n_grp = len(sim_sources)
                else:
                    full_groups = self.store.adduct
                    n_grp = len(ADDUCT_VOCAB)
                self.sim_row_sampling = build_row_sampling_cdfs(
                    self.rows[self.n_library_train : self.n_train], full_groups, w_map, n_grp
                )
        else:
            self.rows = self.store.rows_by_molecule(len(self.molecules))

        self.lib_row_sampling = None
        if cfg.library_adduct_weights and self.n_library_train > 0:
            lib_w_map = parse_library_adduct_weights(cfg.library_adduct_weights)
            if lib_w_map is not None:
                self.lib_row_sampling = build_row_sampling_cdfs(
                    self.rows[: self.n_library_train], self.store.adduct, lib_w_map, len(ADDUCT_VOCAB)
                )

        # Track mandatory core+populated conditioning rows vs informational ultra-rare rows (Gate #2)
        if self.n_train > 0 and self.store.n > 0:
            tr_rows_list = [r for r in self.rows[: self.n_train] if len(r) > 0]
            tr_rows = np.concatenate(tr_rows_list) if tr_rows_list else np.zeros(0, dtype=np.int64)
        else:
            tr_rows = np.zeros(0, dtype=np.int64)
        if len(tr_rows) > 0:
            tr_mols = self.store.molecule[tr_rows]
            tr_ads = self.store.adduct[tr_rows]
            tr_ins = self.store.instrument[tr_rows]
            tr_ens = self.store.energy[tr_rows]

            ad_mol_counts: dict[int, int] = {}
            for aid in np.unique(tr_ads).tolist():
                ad_mol_counts[int(aid)] = int(np.unique(tr_mols[tr_ads == aid]).size)
            en_mol_counts: dict[int, int] = {}
            for eid in np.flatnonzero(tr_ens.any(axis=0)).tolist():
                en_mol_counts[int(eid)] = int(np.unique(tr_mols[tr_ens[:, eid] > 0]).size)

            small_ds = self.n_train < 100
            target10_ids = {ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS}
            present_ad = set(ad_mol_counts.keys())
            if small_ds:
                act_ad = set(present_ad)
            else:
                act_ad = (present_ad & target10_ids) | {aid for aid, cnt in ad_mol_counts.items() if cnt >= 200}
            if cfg.condition_dropout > 0:
                act_ad.add(int(UNKNOWN_ID["adduct"]))
            rare_ad = sorted(present_ad - act_ad)

            act_in = set(int(x) for x in np.unique(tr_ins).tolist())
            if cfg.condition_dropout > 0 and self.n_library_train > 0:
                act_in.add(int(UNKNOWN_ID["instrument"]))
            if self.use_simulated_inst_token and self.n_train > self.n_library_train:
                act_in.add(int(SIMULATED_INSTRUMENT_ID))

            present_en = set(en_mol_counts.keys())
            if small_ds:
                act_en = set(present_en)
            else:
                act_en = {eid for eid, cnt in en_mol_counts.items() if cnt >= 50}
            if cfg.energy_dropout > 0 or int(ENERGY_UNKNOWN) in present_en:
                act_en.add(int(ENERGY_UNKNOWN))
            rare_en = sorted(present_en - act_en)

            self.active_conditioning_rows: dict[str, list[int]] = {
                "adduct": sorted(act_ad),
                "instrument": sorted(act_in),
                "energy": sorted(act_en),
            }
            self.informational_rare_conditioning_rows: dict[str, Any] = {
                "adduct": rare_ad,
                "energy": rare_en,
                "adduct_mol_counts": {ADDUCT_VOCAB[a]: ad_mol_counts[a] for a in rare_ad},
                "energy_mol_counts": {int(e): en_mol_counts[e] for e in rare_en},
            }
        else:
            self.active_conditioning_rows = {"adduct": [], "instrument": [], "energy": []}
            self.informational_rare_conditioning_rows = {
                "adduct": [], "energy": [], "adduct_mol_counts": {}, "energy_mol_counts": {}
            }

        # Deterministic connected-component split of internal validation molecules by {k[:14], inchikey14}:
        #   - val_in_neg_pool: injected/kept in exact_formula_negatives as decoys (honest hidden-test proxy;
        #     still 100% excluded from positive train rows & 100% disjoint from banned/banned14!)
        #   - val_out_neg_pool: excluded from exact_formula_negatives (both k[:14] and inchikey14!)
        exneg_p = Path(cfg.exact_formula_negatives) if cfg.exact_formula_negatives else None
        tmf_p = (
            Path(cfg.train_molecule_formulas)
            if cfg.train_molecule_formulas
            else (exneg_p.with_name("train_molecule_formulas.parquet") if exneg_p is not None else None)
        )
        if tmf_p is not None and tmf_p.is_file():
            tmf_ik_tbl = pq.read_table(tmf_p, columns=["molecule_key", "inchikey14"])
            for mk, ikv in zip(tmf_ik_tbl.column("molecule_key").to_pylist(), tmf_ik_tbl.column("inchikey14").to_pylist()):
                if mk in val_set and mk not in ik14_of and ikv:
                    ik14_of[mk] = str(ikv)[:14]

        (
            self.val_in_neg_pool_keys,
            self.val_out_neg_pool_keys,
            in_v14,
            out_v14,
        ) = split_val_neg_pool_keys(val_keys, ik14_of, cfg.val_in_neg_pool_frac, self.banned, self.banned14)
        self.val_in_neg_pool_v14 = in_v14
        self.val_out_neg_pool_v14 = out_v14
        self.leakage_audit["val_neg_pool_split"] = {
            "val_in_neg_pool_frac": float(cfg.val_in_neg_pool_frac),
            "n_val_in_neg_pool": len(self.val_in_neg_pool_keys),
            "n_val_out_neg_pool": len(self.val_out_neg_pool_keys),
            "n_val_in_v14": len(in_v14),
            "n_val_out_v14": len(out_v14),
        }

        # Validation windows (exact-formula panel preferred, fallback pool_A)
        self.val_eval_mols = np.arange(self.n_train, self.n_train + self.n_val, dtype=np.int64)
        self.val_windows: list[tuple[list[int], list[bool]]] = []
        self.val_cand_feats: HybridSparse | Sparse | None = None
        self._build_val_windows(cfg, log, hybrid_cache=hybrid_cache, processes=eff_processes)
        self.val_eval_in_neg_pool = np.array(
            [self.molecules[int(m)] in self.val_in_neg_pool_keys for m in self.val_eval_mols.tolist()],
            dtype=bool,
        )

        # Exact-formula hard negatives (zero-leakage against banned | val_out_neg_pool; val_in_neg_pool injected as decoys)
        self.exact_sampler = None
        if exneg_p is not None:
            from pipeline.flare.data import ExactFormulaGraphSampler

            if not exneg_p.is_file():
                raise FileNotFoundError(f"--exact-formula-negatives not found: {exneg_p}")
            if tmf_p is None or not tmf_p.is_file():
                raise FileNotFoundError(f"--train-molecule-formulas not found: {tmf_p}")
            extra_negs = (
                [(None, k, ik14_of.get(k, ""), smiles_of[k]) for k in sorted(self.val_in_neg_pool_keys) if k in smiles_of]
                if float(cfg.val_in_neg_pool_frac) > 0.0
                else None
            )
            self.exact_sampler = ExactFormulaGraphSampler.load(
                exneg_p,
                tmf_p,
                self.molecules[: self.n_train],
                self.banned | self.val_out_neg_pool_keys,
                self.banned14 | out_v14,
                log=log,
                extra_negatives=extra_negs,
                strip_stereo=self.strip_stereo,
            )
            n_shared = int(self.exact_sampler.summary.get("extra_negatives_shared_formula", 0))
            n_inj = int(self.exact_sampler.summary.get("extra_negatives_injected", 0))
            n_in_samp = int(self.exact_sampler.summary.get("extra_negatives_in_sampler", 0))
            self.leakage_audit["val_neg_pool_split"].update(
                {
                    "n_val_in_neg_pool_shared_formula": n_shared,
                    "n_val_in_neg_pool_injected": n_inj,
                    "n_val_in_neg_pool_in_sampler": n_in_samp,
                }
            )
            if float(cfg.val_in_neg_pool_frac) > 0.0 and n_shared > 0 and n_in_samp == 0:
                raise RuntimeError(
                    f"Split-val negative-pool injection failed: val_in_neg_pool_frac={cfg.val_in_neg_pool_frac}, "
                    f"n_val_in_neg_pool_shared_formula={n_shared}, but n_val_in_neg_pool_in_sampler=0!"
                )
            log(
                f"featurizing {len(self.exact_sampler.smiles):,} exact-formula hard negatives "
                f"({cfg.structure_encoder}, strip_stereo={self.strip_stereo}, processes={eff_processes})..."
            )
            self.exact_neg_feats = _featurize_smiles(
                self.exact_sampler.smiles,
                cfg.structure_encoder,
                eff_processes,
                strip_stereo=self.strip_stereo,
                hybrid_cache=hybrid_cache,
                log=log,
                label="exact_negs",
            )
            self.exact_smi_to_pos = {s: i for i, s in enumerate(self.exact_sampler.smiles) if self.exact_neg_feats.ok[i]}

        if hybrid_cache is not None:
            del hybrid_cache
            gc.collect()

        log(f"RankerV3TrainingData ready in {time.time() - t0:.1f} s")

    def _build_val_windows(
        self,
        cfg: TrainConfig,
        log,
        *,
        hybrid_cache: HybridFeatureCache | None = None,
        processes: int | None = None,
    ) -> None:
        if self.n_val == 0:
            return
        eff_processes = resolve_default_processes(cfg.processes) if processes is None else int(processes)
        panel_p = Path(cfg.val_exact_formula_panel) if cfg.val_exact_formula_panel else None
        if panel_p is not None and not panel_p.is_file():
            raise FileNotFoundError(f"--val-exact-formula-panel not found: {panel_p}")
        if panel_p is not None and panel_p.is_file():
            tbl = pq.read_table(panel_p, columns=["molecule_key", "candidate_key", "smiles", "is_answer"])
            assert_zero_leakage("val_exact_formula_panel", tbl.column("candidate_key").to_pylist(), self.banned, self.banned14)
            val_k2i = {self.molecules[i]: i for i in range(self.n_train, self.n_train + self.n_val)}
            by_mol: dict[int, list[tuple[str, str, bool]]] = {}
            for mk, ck, smi, ans in zip(
                tbl.column("molecule_key").to_pylist(),
                tbl.column("candidate_key").to_pylist(),
                tbl.column("smiles").to_pylist(),
                tbl.column("is_answer").to_numpy(zero_copy_only=False).astype(bool).tolist(),
            ):
                mi = val_k2i.get(mk)
                if mi is not None and smi:
                    by_mol.setdefault(mi, []).append((ck, smi, bool(ans)))
            self.val_eval_mols = np.array(sorted(by_mol.keys()), dtype=np.int64)
            cand_k2id: dict[str, int] = {}
            cand_smis: list[str] = []
            raw_wins: list[tuple[list[int], list[bool]]] = []
            for mi in self.val_eval_mols.tolist():
                cids, fls = [], []
                for ck, smi, ans in sorted(by_mol[mi], key=lambda x: x[0]):
                    cid = cand_k2id.get(ck)
                    if cid is None:
                        cid = len(cand_smis)
                        cand_k2id[ck] = cid
                        cand_smis.append(smi)
                    cids.append(cid)
                    fls.append(ans)
                raw_wins.append((cids, fls))
            self.val_cand_feats = _featurize_smiles(
                cand_smis,
                cfg.structure_encoder,
                eff_processes,
                strip_stereo=self.strip_stereo,
                hybrid_cache=hybrid_cache,
                log=log,
                label="val_cands",
            )
            for cids, fls in raw_wins:
                nc = [c for c in cids if self.val_cand_feats.ok[c]]
                nf = [fl for c, fl in zip(cids, fls) if self.val_cand_feats.ok[c]]
                self.val_windows.append((nc, nf))
            return

        # Fallback: in-val mass/candidate window from validation molecules themselves or pool_A
        pool_p = Path(cfg.pool_a) if cfg.pool_a else None
        if pool_p is not None and pool_p.is_file():
            ptbl = pq.read_table(pool_p, columns=["molecule_key", "smiles", "exact_mass"])
            pm = ptbl.column("exact_mass").to_numpy(zero_copy_only=False).astype(np.float64)
            pk = ptbl.column("molecule_key").to_pylist()
            ps = ptbl.column("smiles").to_pylist()
            order = np.argsort(pm, kind="stable")
            pm = pm[order]
            pk = [pk[i] for i in order.tolist()]
            ps = [ps[i] for i in order.tolist()]
            vm = self.masses[self.val_eval_mols]
            lo = np.searchsorted(pm, vm * (1.0 - 5e-6))
            hi = np.searchsorted(pm, vm * (1.0 + 5e-6))
            cand_k2id, cand_smis, raw_wins = {}, [], []
            for mi, a, b in zip(self.val_eval_mols.tolist(), lo.tolist(), hi.tolist()):
                own = self.molecules[mi]
                bkt: dict[str, tuple[str, bool]] = {}
                for r in range(a, b):
                    k = pk[r]
                    if k != own and (k in self.banned or k[:14] in self.banned14):
                        continue
                    bkt[k] = (ps[r], k == own)
                if own not in bkt:
                    bkt[own] = (self.smiles[mi], True)
                cids, fls = [], []
                for k in sorted(bkt):
                    smi, fl = bkt[k]
                    cid = cand_k2id.get(k)
                    if cid is None:
                        cid = len(cand_smis)
                        cand_k2id[k] = cid
                        cand_smis.append(smi)
                    cids.append(cid)
                    fls.append(fl)
                raw_wins.append((cids, fls))
            self.val_cand_feats = _featurize_smiles(
                cand_smis,
                cfg.structure_encoder,
                eff_processes,
                strip_stereo=self.strip_stereo,
                hybrid_cache=hybrid_cache,
                log=log,
                label="val_cands",
            )
            for cids, fls in raw_wins:
                nc = [c for c in cids if self.val_cand_feats.ok[c]]
                nf = [fl for c, fl in zip(cids, fls) if self.val_cand_feats.ok[c]]
                self.val_windows.append((nc, nf))
        else:
            # Self-contained validation across all validation molecules (unit/smoke tests without pool_A)
            cand_smis = [self.smiles[int(mi)] for mi in self.val_eval_mols.tolist()]
            self.val_cand_feats = _featurize_smiles(
                cand_smis,
                cfg.structure_encoder,
                eff_processes,
                strip_stereo=self.strip_stereo,
                hybrid_cache=hybrid_cache,
                log=log,
                label="val_cands",
            )
            n_v = len(cand_smis)
            for j in range(n_v):
                self.val_windows.append((list(range(n_v)), [i == j for i in range(n_v)]))


# ---------------------------------------------------------------------------------------------------
# Deterministic Validation + Calibration Metadata Computation
# ---------------------------------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: PairModel,
    data: RankerV3TrainingData,
    device: torch.device,
    batch_size: int = 256,
    adduct_weights_preset: str = "multi_adduct",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate retrieval metrics AND compute runtime-exact cosine `(mean, std, within_mol_std)` calibration metadata.

    Pools per-spectrum cosines via `contrastive.weighted_mean(spec @ cand.T, adduct_weights)` (matching runtime
    scoring without mean-vector re-normalization skew) in strict FP32 with TF32 disabled.
    """
    was_training = [(m, m.training) for m in model.modules()]
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    prev_ff_bf16 = model.spectrum_encoder.ff_fourier_bf16
    prev_comp_t = dict(model.spectrum_encoder._compiled)
    prev_comp_s = dict(model._compiled)
    model.eval()
    model.spectrum_encoder.ff_fourier_bf16 = False
    model.spectrum_encoder._compiled.clear()
    model._compiled.clear()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        mols = data.val_eval_mols
        n_q = len(mols)
        if n_q == 0 or data.val_cand_feats is None or len(data.val_cand_feats) == 0:
            empty_cal = {
                "cosine_mean": 0.0, "cosine_std": 0.1, "within_mol_std": 0.1,
                "pos_mean": 0.0, "neg_mean": 0.0, "n_pairs": 0, "n_molecules": 0,
                "pooling": "weighted-mean", "adduct_weights_preset": adduct_weights_preset,
            }
            return {
                "n": 0,
                "rest": {"n": 0, "mrr@25": 0.0, "hit@1": 0.0},
                "rest_in_neg_pool": {"n": 0, "mrr@25": 0.0, "hit@1": 0.0},
                "rest_out_neg_pool": {"n": 0, "mrr@25": 0.0, "hit@1": 0.0},
                "val_mrr_all": 0.0,
                "val_mrr_in_neg_pool": 0.0,
                "val_mrr_out_neg_pool": 0.0,
                "val_mrr_neg_pool_gap": 0.0,
            }, empty_cal

        ad_tbl = contrastive.resolve_adduct_weights(adduct_weights_preset)
        per_mol_rows = [data.rows[int(m)] for m in mols.tolist()]
        lengths = np.fromiter((len(r) for r in per_mol_rows), dtype=np.int64, count=n_q)
        mol_off = np.concatenate([[0], np.cumsum(lengths)])
        all_rows = np.concatenate(per_mol_rows)
        all_aids = data.store.adduct[all_rows]
        all_w = np.array(
            [float(ad_tbl.get(ADDUCT_VOCAB[int(a)], contrastive.DEFAULT_ADDUCT_WEIGHT)) for a in all_aids.tolist()],
            dtype=np.float32,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            spec_parts = []
            for i in range(0, len(all_rows), batch_size):
                sb = move_spec_batch(
                    data.store.batch(all_rows[i : i + batch_size], condition_dropout=0.0, energy_dropout=0.0),
                    device,
                )
                spec_parts.append(model.encode_spectra(sb).detach().cpu().float())
            spec_embs = torch.cat(spec_parts, dim=0)

            n_c = len(data.val_cand_feats)
            cand_parts = []
            for i in range(0, n_c, 2048):
                x_c = torch.from_numpy(data.val_cand_feats.dense(i, min(i + 2048, n_c))).to(device)
                cand_parts.append(model.encode_structures(x_c).detach().cpu().float())
            cand_embs = torch.cat(cand_parts, dim=0)

        rr = np.zeros(n_q, dtype=np.float64)
        h1 = np.zeros(n_q, dtype=np.float64)
        all_cos: list[np.ndarray] = []
        pos_cos: list[float] = []
        neg_cos: list[np.ndarray] = []
        within_stds: list[float] = []

        for j in range(n_q):
            a, b = int(mol_off[j]), int(mol_off[j + 1])
            cids, is_self = data.val_windows[j]
            if b <= a or not cids or not any(is_self):
                continue
            w_mat = cand_embs[torch.tensor(cids, dtype=torch.long)]
            # Runtime-exact per-spectrum cosine pooling via contrastive.weighted_mean (zero mean-vector renorm skew!)
            mat = (spec_embs[a:b] @ w_mat.T).numpy().astype(np.float64)
            scores = contrastive.weighted_mean(mat, all_w[a:b], capped=False).astype(np.float64)
            ans = np.asarray(is_self, dtype=bool)
            all_cos.append(scores)
            pos_cos.append(float(scores[ans].max()))
            if (~ans).any():
                neg_cos.append(scores[~ans])
            if len(scores) >= 2:
                within_stds.append(float(np.std(scores)))
            ord_s = np.argsort(-scores, kind="stable")
            rk = int(np.flatnonzero(ans[ord_s])[0]) + 1
            if rk <= 25:
                rr[j] = 1.0 / rk
            if rk == 1:
                h1[j] = 1.0

        syn = data.synthetic[mols]
        rest_m = ~syn
        in_neg_mask = (
            data.val_eval_in_neg_pool
            if hasattr(data, "val_eval_in_neg_pool") and len(data.val_eval_in_neg_pool) == n_q
            else np.zeros(n_q, dtype=bool)
        )
        rest_in_m = rest_m & in_neg_mask
        rest_out_m = rest_m & ~in_neg_mask
        flat_cos = np.concatenate(all_cos) if all_cos else np.zeros(0, dtype=np.float64)
        flat_neg = np.concatenate(neg_cos) if neg_cos else np.zeros(0, dtype=np.float64)
        calibration = {
            "cosine_mean": round(float(flat_cos.mean()), 6) if len(flat_cos) else 0.0,
            "cosine_std": round(float(flat_cos.std()), 6) if len(flat_cos) else 0.1,
            "within_mol_std": round(float(np.median(within_stds)), 6) if within_stds else 0.1,
            "pos_mean": round(float(np.mean(pos_cos)), 6) if pos_cos else 0.0,
            "neg_mean": round(float(flat_neg.mean()), 6) if len(flat_neg) else 0.0,
            "n_pairs": int(len(flat_cos)),
            "n_molecules": int(len(within_stds)),
            "pooling": "weighted-mean",
            "adduct_weights_preset": adduct_weights_preset,
        }
        mrr_all = round(float(rr[rest_m].mean()), 4) if rest_m.any() else 0.0
        mrr_in = round(float(rr[rest_in_m].mean()), 4) if rest_in_m.any() else 0.0
        mrr_out = round(float(rr[rest_out_m].mean()), 4) if rest_out_m.any() else 0.0
        val = {
            "n": int(n_q),
            "overall": {"n": int(n_q), "mrr@25": round(float(rr.mean()), 4), "hit@1": round(float(h1.mean()), 4)},
            "rest": {
                "n": int(rest_m.sum()),
                "mrr@25": mrr_all,
                "hit@1": round(float(h1[rest_m].mean()), 4) if rest_m.any() else 0.0,
            },
            "rest_in_neg_pool": {
                "n": int(rest_in_m.sum()),
                "mrr@25": mrr_in,
                "hit@1": round(float(h1[rest_in_m].mean()), 4) if rest_in_m.any() else 0.0,
            },
            "rest_out_neg_pool": {
                "n": int(rest_out_m.sum()),
                "mrr@25": mrr_out,
                "hit@1": round(float(h1[rest_out_m].mean()), 4) if rest_out_m.any() else 0.0,
            },
            "enveda180": {
                "n": int(syn.sum()),
                "mrr@25": round(float(rr[syn].mean()), 4) if syn.any() else 0.0,
                "hit@1": round(float(h1[syn].mean()), 4) if syn.any() else 0.0,
            },
            "val_mrr_all": mrr_all,
            "val_mrr_in_neg_pool": mrr_in,
            "val_mrr_out_neg_pool": mrr_out,
            "val_mrr_neg_pool_gap": round(mrr_out - mrr_in, 4) if (rest_in_m.any() and rest_out_m.any()) else 0.0,
            "calibration": calibration,
        }
        return val, calibration
    finally:
        model.spectrum_encoder.ff_fourier_bf16 = prev_ff_bf16
        model.spectrum_encoder._compiled.clear()
        model.spectrum_encoder._compiled.update(prev_comp_t)
        model._compiled.clear()
        model._compiled.update(prev_comp_s)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        for mod, tr in was_training:
            mod.train(tr)


def build_model_and_opt(
    cfg: TrainConfig,
    device: torch.device,
    log,
    desc_mean: np.ndarray | None = None,
    desc_std: np.ndarray | None = None,
) -> tuple[PairModel, Temperature, torch.optim.Optimizer, dict[str, Any]]:
    if cfg.tiny_model_test:
        b_args_dict = vars(backbone_args({
            "d_fourier": 48, "d_peak": 16, "n_layers": 4, "n_heads": 4,
            "ff_fourier_depth": 2, "ff_fourier_d": 32, "fourier_strategy": "voronov_et_al",
            "fourier_num_freqs": 32, "fourier_min_freq": 1e-3,
            "attention_mask_mode": cfg.attention_mask_mode,
        }))
        backbone = DreamsBackbone(backbone_args(b_args_dict))
        init_info: dict[str, Any] = {"tiny_model_test": True}
    else:
        b_args_dict = vars(backbone_args({"attention_mask_mode": cfg.attention_mask_mode}))
        backbone = DreamsBackbone(backbone_args(b_args_dict))
        if cfg.dreams_checkpoint and Path(cfg.dreams_checkpoint).is_file():
            init_info = load_dreams_pretrained_weights(backbone, cfg.dreams_checkpoint)
        else:
            init_info = {"scratch": True}

    inst_vocab = (
        VOCAB_SIZES_V31["instrument"]
        if (cfg.use_instrument_token and cfg.use_simulated_inst_token)
        else VOCAB_SIZES["instrument"]
    )
    enc = SpectrumEncoder(
        backbone=backbone,
        fourier_periods=tuple(cfg.fourier_periods),
        condition_mode=cfg.condition_mode,
        use_instrument_token=cfg.use_instrument_token,
        instrument_vocab_size=inst_vocab,
    )
    if cfg.structure_encoder == "hybrid":
        struct: nn.Module = HybridStructureEncoder(
            hidden_fp=min(cfg.hybrid_hidden_fp, 128) if cfg.tiny_model_test else cfg.hybrid_hidden_fp,
            hidden_maccs=min(cfg.hybrid_hidden_maccs, 32) if cfg.tiny_model_test else cfg.hybrid_hidden_maccs,
            hidden_desc=min(cfg.hybrid_hidden_desc, 32) if cfg.tiny_model_test else cfg.hybrid_hidden_desc,
            n_blocks=1 if cfg.tiny_model_test else cfg.hybrid_n_blocks,
            swiglu_hidden=128 if cfg.tiny_model_test else cfg.hybrid_swiglu_hidden,
            out_dim=backbone.d_model,
            dropout=cfg.hybrid_dropout,
        )
        if desc_mean is not None and desc_std is not None:
            struct.set_descriptor_stats(torch.from_numpy(desc_mean), torch.from_numpy(desc_std))
    else:
        struct = FingerprintEncoder(out_dim=backbone.d_model, hidden=128 if cfg.tiny_model_test else 2048)

    model = PairModel(enc, struct, b_args_dict, cfg.mixed_precision, strip_stereo=cfg.strip_stereo).to(device)
    temp = Temperature(cfg.temperature, learn=cfg.learn_temperature, min_temp=cfg.min_temp).to(device)

    is_cuda = device.type == "cuda"
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=is_cuda,
        use_sdpa=True,
        compile_model=bool(cfg.compile_model and is_cuda),
    )
    groups = build_parameter_groups(model, temp, cfg)
    log(
        "param groups: "
        + ", ".join(
            f"{g['name']}(lr={g['base_lr']:g},wd={g['weight_decay']:g},{sum(p.numel() for p in g['params']):,})"
            for g in groups
        )
    )
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=is_cuda)
    return model, temp, opt, init_info


def train(cfg: TrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "train.log")
    metrics_jsonl = out_dir / "metrics.jsonl"
    t_run0 = time.monotonic()

    device = torch.device(
        "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    eff_processes = resolve_default_processes(cfg.processes)
    grad_accum = max(1, int(cfg.grad_accum))
    preserve_inst_ids = (SIMULATED_INSTRUMENT_ID,) if (cfg.use_instrument_token and cfg.use_simulated_inst_token) else ()
    log(
        f"=== Ranker v3.1 Training: {cfg.run_name} on {device} "
        f"(bs={cfg.batch_size}, ga={grad_accum}, eff_bs={cfg.batch_size * grad_accum}, "
        f"strip_stereo={cfg.strip_stereo}, sim_inst_tok={bool(preserve_inst_ids)}, "
        f"processes={eff_processes}, prefetch_batches={int(cfg.prefetch_batches)}"
        f"{', hybrid_cache=' + Path(cfg.hybrid_cache).name if cfg.hybrid_cache else ''}) ==="
    )
    t_startup0 = time.perf_counter()
    data = RankerV3TrainingData(cfg, log=log)
    startup_featurize_s = round(time.perf_counter() - t_startup0, 2)
    startup_rss_gb = _host_rss_gb()
    log(f"startup: startup_featurize_s={startup_featurize_s:.2f}s host_rss_gb={startup_rss_gb:.3f}")
    model, temp, opt, init_info = build_model_and_opt(cfg, device, log, data.desc_mean, data.desc_std)
    tracker = RankerMovementTracker(model)
    ema = RankerEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    n_lib = data.n_library_train
    sampler = MoleculeSampler(
        data.rows[:n_lib], cfg.batch_size, rng, data.masses[:n_lib],
        data.synthetic[:n_lib], cfg.synthetic_cap, cfg.batch_mode,
        row_sampling=data.lib_row_sampling,
    )
    sim_sampler, rng_sim = None, None
    if data.n_train > n_lib:
        rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
        n_sim_ep = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
        sim_sampler = SubsetSampler(
            data.rows[n_lib : data.n_train], cfg.batch_size, rng_sim,
            data.masses[n_lib : data.n_train], n_sim_ep, cfg.batch_mode,
            row_sampling=data.sim_row_sampling,
        )

    micro_steps_per_epoch = min(
        sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0),
        cfg.max_steps_per_epoch or 10**9,
    )
    steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / grad_accum)) if micro_steps_per_epoch > 0 else 0
    total_steps = steps_per_epoch * cfg.epochs
    curr_start = (
        int(round(total_steps * (1.0 - cfg.curriculum_final_share)))
        if (cfg.hard_negatives and data.exact_sampler is not None)
        else None
    )
    head_warmup = min(cfg.head_warmup_steps, max(1, steps_per_epoch // 2)) if cfg.head_warmup_steps > 0 else 0

    record: dict[str, Any] = {
        "run": cfg.run_name,
        "version": "ranker_v3.1",
        "strip_stereo": bool(cfg.strip_stereo),
        "use_simulated_inst_token": bool(cfg.use_instrument_token and cfg.use_simulated_inst_token),
        "config": asdict(cfg),
        "init": init_info,
        "leakage_audit": data.leakage_audit,
        "active_conditioning_rows": data.active_conditioning_rows,
        "informational_rare_conditioning_rows": data.informational_rare_conditioning_rows,
        "runtime_leakage": 0,
        "epochs": [],
        "best": None,
        "best_ema": None,
    }

    start_epoch = 0
    step = 0
    best_mrr = -1.0
    best_ema_mrr = -1.0
    best_epoch = 0
    best_ema_epoch = 0

    resume_path: Path | None = None
    if cfg.resume:
        cand_r = (out_dir / "resume_state.pt") if cfg.resume == "auto" else Path(cfg.resume)
        if cand_r.is_file():
            resume_path = cand_r
        elif cfg.resume != "auto":
            raise FileNotFoundError(f"--resume checkpoint does not exist: {cand_r}")

    if resume_path is not None:
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model_state_dict"], strict=True)
        model.to(device)
        if rs.get("temp_state_dict") is not None:
            temp.load_state_dict(rs["temp_state_dict"], strict=True)
        opt.load_state_dict(rs["optimizer_state_dict"])
        if ema is not None and rs.get("ema_shadow") is not None:
            for k, v in rs["ema_shadow"].items():
                ema.shadow[k].copy_(v.to(device=ema.shadow[k].device, dtype=ema.shadow[k].dtype))
            ema.num_updates = int(rs.get("ema_num_updates", 0))
        if rs.get("torch_rng_state") is not None:
            torch.set_rng_state(rs["torch_rng_state"])
        if device.type == "cuda" and rs.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(rs["cuda_rng_state"])
        if rs.get("numpy_rng_state") is not None:
            rng.bit_generator.state = rs["numpy_rng_state"]
        if rng_sim is not None and rs.get("numpy_rng_sim_state") is not None:
            rng_sim.bit_generator.state = rs["numpy_rng_sim_state"]
        start_epoch = int(rs["epoch"])
        step = int(rs["step"])
        best_mrr = float(rs["best_mrr"])
        best_epoch = int(rs["best_epoch"])
        best_ema_mrr = float(rs["best_ema_mrr"])
        best_ema_epoch = int(rs["best_ema_epoch"])
        if isinstance(rs.get("record"), dict):
            record = rs["record"]
        tracker.load_cond_init_weights(rs.get("cond_init_weights"))
        best_hg = record.get("best_health_gate")
        best_ema_hg = record.get("best_ema_health_gate")
    else:
        best_hg = None
        best_ema_hg = None
        metrics_jsonl.write_text("")
        val0, cal0 = validate(model, data, device, adduct_weights_preset=cfg.val_adduct_weights)
        step0_mrr = float(val0["rest"]["mrr@25"])
        mv0 = tracker.measure(model)
        hg0 = evaluate_ranker_health_gate(
            model,
            temp,
            mv0,
            0,
            0,
            cfg,
            active_rows=data.active_conditioning_rows,
            cond_init_weights=tracker.cond_init_weights,
            rare_rows=data.informational_rare_conditioning_rows,
        )
        record["step0_baseline"] = {"val": val0, "calibration": cal0, "movement": mv0}
        record["health_gate"] = hg0
        log(
            f"STEP 0 BASELINE VAL: rest_mrr25={step0_mrr:.4f} hit1={val0['rest']['hit@1']:.4f} | "
            f"cal_within_std={cal0['within_mol_std']:.5f} T={temp.value:.5f} "
            f"(not promoted as best.pt/best_ema.pt)"
        )
        # Gate #1: NEVER promote step-0 weights as best.pt/best_ema.pt; record baseline separately.
        _, step0_sel_name = _select_ranker_val_mrr(val0, cfg, has_exact_sampler=(data.exact_sampler is not None))
        _write_checkpoint_record(
            out_dir / "step0_baseline.pt",
            epoch=0,
            step=0,
            val=val0,
            calibration=cal0,
            temperature=temp.value,
            movement=mv0,
            health_gate=hg0,
            is_ema=False,
            strip_stereo=cfg.strip_stereo,
            use_simulated_inst_token=bool(preserve_inst_ids),
            val_select_metric=step0_sel_name,
        )

    record["startup_featurize_s"] = startup_featurize_s
    record["startup_host_rss_gb"] = startup_rss_gb
    with open(metrics_jsonl, "a") as mf:
        mf.write(json.dumps(_json_safe({
            "event": "startup",
            "startup_featurize_s": startup_featurize_s,
            "host_rss_gb": startup_rss_gb,
        })) + "\n")

    backbones_unfrozen = (head_warmup == 0) or (step >= head_warmup)
    if not backbones_unfrozen:
        model.spectrum_encoder.set_dreams_trainable(0, train_front_end=False, train_tokens=True, train_fourier_ext=False)
    else:
        model.spectrum_encoder.set_dreams_trainable(
            cfg.unfreeze_top_layers, train_front_end=cfg.train_dreams_front_end, train_tokens=True, train_fourier_ext=True
        )

    def _new_prof() -> dict[str, float]:
        return {"data": 0.0, "h2d": 0.0, "fwd": 0.0, "bwd": 0.0, "opt": 0.0, "step": 0.0, "n_neg": 0.0, "n": 0.0, "sync_n": 0.0}

    def _prof_summary(p: dict[str, float], unfrozen_flag: int) -> dict[str, Any]:
        n = max(1.0, p["n"])
        st_ms = p["step"] / n
        return {
            "data_ms": round(p["data"] / n, 2),
            "h2d_ms": round(p["h2d"] / n, 2),
            "fwd_ms": round(p["fwd"] / n, 2),
            "bwd_ms": round(p["bwd"] / n, 2),
            "opt_ms": round(p["opt"] / n, 2),
            "step_ms": round(st_ms, 2),
            "steps_per_s": round(1000.0 / max(st_ms, 1e-6), 3),
            "peak_vram_gb": _peak_vram_gb(device),
            "host_rss_gb": _host_rss_gb(),
            "unfrozen": int(unfrozen_flag),
            "n_neg_mean": round(p["n_neg"] / n, 1),
            "cuda_synced": bool(device.type == "cuda" and p["n"] > 0 and p["sync_n"] == p["n"]),
        }

    run_total_steps = max(1, (cfg.epochs - start_epoch) * steps_per_epoch)
    run_step_idx = 0
    last_completed_epoch = start_epoch
    for epoch in range(start_epoch, cfg.epochs):
        t_ep = time.monotonic()
        model.train()
        if not backbones_unfrozen:
            model.spectrum_encoder.backbone.eval()

        def _epoch_iter():
            if sim_sampler is None:
                for m_arr, r_arr in sampler.epoch():
                    yield m_arr, r_arr, False
                return
            r_it, s_it = sampler.epoch(), sim_sampler.epoch()
            for kind in interleave(sampler.batches_per_epoch(), sim_sampler.batches_per_epoch()):
                got = next(s_it if kind else r_it, None)
                if got is not None:
                    yield (got[0] + n_lib if kind else got[0]), got[1], bool(kind)

        losses: list[float] = []
        n_neg_epoch = 0
        temp_floor_warnings = 0
        win_prof = _new_prof()
        ep_prof = _new_prof()

        def _prepare_batch_meta(mols_b: np.ndarray, rows_b: np.ndarray, is_sim_b: bool, batch_step: int):
            step_rng = rng_sim if is_sim_b else rng
            sb_cpu_b = data.store.batch(
                rows_b,
                cfg.condition_dropout,
                step_rng,
                cfg.energy_dropout,
                preserve_instrument_ids=preserve_inst_ids,
            )
            neg_pos_arr: np.ndarray | None = None
            active_curr = curr_start is not None and batch_step >= curr_start and data.exact_sampler is not None
            if active_curr:
                ex14 = {data.molecules[int(m)][:14] for m in mols_b}
                ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols_b if data.exact_sampler.mol_ik14[int(m)]}
                neg_smis = data.exact_sampler.sample_smiles(
                    mols_b, cfg.k_negatives, cfg.exact_pubchem_share,
                    0.0 if is_sim_b else cfg.negative_library_share,
                    step_rng, ex14, max_total_neg=cfg.max_neg_per_batch,
                )
                neg_pos = [data.exact_smi_to_pos[s] for s in neg_smis if s in data.exact_smi_to_pos]
                if neg_pos:
                    neg_pos_arr = np.array(neg_pos, dtype=np.int64)
            return sb_cpu_b, mols_b, neg_pos_arr

        def _materialize_batch(sb_cpu_b, mols_b: np.ndarray, neg_pos_arr: np.ndarray | None):
            pos_x_b = torch.from_numpy(_dense_rows_of(data.mol_feats, mols_b))
            neg_x_b = (
                torch.from_numpy(_dense_rows_of(data.exact_neg_feats, neg_pos_arr))
                if neg_pos_arr is not None
                else None
            )
            if device.type == "cuda":
                sb_cpu_b = pin_spec_batch(sb_cpu_b)
                pos_x_b = pos_x_b.pin_memory()
                if neg_x_b is not None:
                    neg_x_b = neg_x_b.pin_memory()
            return sb_cpu_b, pos_x_b, neg_x_b

        epoch_iter = _epoch_iter()
        prefetch_depth = 2
        prefetch_pool = ThreadPoolExecutor(max_workers=1) if cfg.prefetch_batches else None
        pending: deque = deque()
        submitted = 0
        iter_exhausted = False
        epoch_step_start = step

        def _submit_one() -> bool:
            nonlocal submitted, iter_exhausted
            if iter_exhausted or submitted >= micro_steps_per_epoch:
                return False
            nxt_item = next(epoch_iter, None)
            if nxt_item is None:
                iter_exhausted = True
                return False
            mols_i, rows_i, is_sim_i = nxt_item
            meta = _prepare_batch_meta(mols_i, rows_i, is_sim_i, epoch_step_start + (submitted // grad_accum))
            assert prefetch_pool is not None
            pending.append(prefetch_pool.submit(_materialize_batch, *meta))
            submitted += 1
            return True

        accum_pos = 0
        opt_step_in_ep = 0
        try:
            for b_idx in range(micro_steps_per_epoch):
                if prefetch_pool is None:
                    nxt = next(epoch_iter, None)
                    if nxt is None:
                        break
                elif not pending and (iter_exhausted or submitted >= micro_steps_per_epoch):
                    break
                do_sync = bool(cfg.profile_sync and device.type == "cuda" and (run_total_steps <= 100 or run_step_idx < 30))
                _maybe_sync(do_sync)
                t_step0 = time.perf_counter()

                if accum_pos == 0:
                    if not backbones_unfrozen and step >= head_warmup:
                        backbones_unfrozen = True
                        model.spectrum_encoder.set_dreams_trainable(
                            cfg.unfreeze_top_layers,
                            train_front_end=cfg.train_dreams_front_end,
                            train_tokens=True,
                            train_fourier_ext=True,
                        )
                        model.train()
                        log(f"step {step}: head warmup complete -> unfroze top-{cfg.unfreeze_top_layers} DreaMS layers!")

                    b_mult, h_mult = lr_schedule_mult(
                        step, total_steps, head_warmup, cfg.backbone_warmup_steps,
                        curr_start, cfg.curriculum_lr_restart, cfg.curriculum_warmup_steps,
                    )
                    for g in opt.param_groups:
                        g["lr"] = g["base_lr"] * (b_mult if g["role"] == "backbone" else h_mult)
                    opt.zero_grad(set_to_none=True)

                t_data0 = time.perf_counter()
                if prefetch_pool is None:
                    mols, rows, is_sim = nxt
                    sb_cpu, pos_x_cpu, neg_x_cpu = _materialize_batch(*_prepare_batch_meta(mols, rows, is_sim, step))
                else:
                    while len(pending) <= prefetch_depth and _submit_one():
                        pass
                    if not pending:
                        break
                    sb_cpu, pos_x_cpu, neg_x_cpu = pending.popleft().result()
                if neg_x_cpu is not None:
                    n_neg_epoch += int(neg_x_cpu.shape[0])

                t_h2d0 = time.perf_counter()
                sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                pos_x = pos_x_cpu.to(device, non_blocking=(device.type == "cuda"))
                neg_x = neg_x_cpu.to(device, non_blocking=(device.type == "cuda")) if neg_x_cpu is not None else None
                _maybe_sync(do_sync)

                t_fwd0 = time.perf_counter()
                with model.autocast(device):
                    s_vec = model.encode_spectra(sb)
                    t_vec = model.encode_structures(pos_x)
                    if neg_x is not None:
                        if cfg.neg_encode_chunk > 0 and neg_x.shape[0] > cfg.neg_encode_chunk:
                            n_vec = torch.cat(
                                [model.encode_structures(neg_x[c0 : c0 + cfg.neg_encode_chunk]) for c0 in range(0, neg_x.shape[0], cfg.neg_encode_chunk)],
                                dim=0,
                            )
                        else:
                            n_vec = model.encode_structures(neg_x)
                    else:
                        n_vec = None

                with torch.autocast(device_type=device.type, enabled=False):
                    loss, _ = symmetric_infonce(s_vec, t_vec, temp(), n_vec)
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
                _maybe_sync(do_sync)

                group_start = b_idx - accum_pos
                cur_group_size = min(grad_accum, micro_steps_per_epoch - group_start)
                is_last_micro = (accum_pos + 1 >= cur_group_size) or (b_idx + 1 == micro_steps_per_epoch)

                t_bwd0 = time.perf_counter()
                if cur_group_size > 1:
                    (loss / float(cur_group_size)).backward()
                else:
                    loss.backward()
                accum_pos += 1
                _maybe_sync(do_sync)

                t_opt0 = time.perf_counter()
                if is_last_micro:
                    if cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                            cfg.grad_clip,
                        )
                    opt.step()
                    if ema is not None:
                        ema.update(model)
                    step += 1
                    opt_step_in_ep += 1
                    accum_pos = 0
                _maybe_sync(do_sync)
                t_step1 = time.perf_counter()

                n_neg_step = float(neg_x.shape[0] if neg_x is not None else 0)
                for acc_p in (win_prof, ep_prof):
                    acc_p["data"] += (t_h2d0 - t_data0) * 1000.0
                    acc_p["h2d"] += (t_fwd0 - t_h2d0) * 1000.0
                    acc_p["fwd"] += (t_bwd0 - t_fwd0) * 1000.0
                    acc_p["bwd"] += (t_opt0 - t_bwd0) * 1000.0
                    acc_p["opt"] += (t_step1 - t_opt0) * 1000.0
                    acc_p["step"] += (t_step1 - t_step0) * 1000.0
                    acc_p["n_neg"] += n_neg_step
                    acc_p["n"] += 1.0
                    acc_p["sync_n"] += 1.0 if do_sync else 0.0

                if temp.is_near_floor(1.05):
                    temp_floor_warnings += 1
                    if temp_floor_warnings <= 3:
                        log(f"WARNING: Ranker v3.1 temperature={temp.value:.5f} approached min_temp={temp.min_temp:.5f}!")

                losses.append(float(loss.detach().item()))
                if is_last_micro:
                    run_step_idx += 1

                is_sync_flush = bool(cfg.profile_sync and device.type == "cuda" and run_total_steps > 100 and run_step_idx == 30 and is_last_micro)
                if is_last_micro and (
                    (cfg.log_every and (opt_step_in_ep % cfg.log_every == 0 or opt_step_in_ep == steps_per_epoch))
                    or is_sync_flush
                ):
                    prof_w = _prof_summary(win_prof, 1 if backbones_unfrozen else 0)
                    loss_w = round(float(np.mean(losses[-max(1, cfg.log_every * grad_accum):])), 4)
                    log(
                        f"ep {epoch + 1}/{cfg.epochs} step {opt_step_in_ep}/{steps_per_epoch} "
                        f"loss={loss_w:.4f} T={temp.value:.5f} negs={int(n_neg_step)} | "
                        f"step={prof_w['step_ms']:.1f}ms ({prof_w['steps_per_s']:.2f}/s) "
                        f"data={prof_w['data_ms']:.1f} h2d={prof_w['h2d_ms']:.1f} fwd={prof_w['fwd_ms']:.1f} "
                        f"bwd={prof_w['bwd_ms']:.1f} opt={prof_w['opt_ms']:.1f} "
                        f"vram={prof_w['peak_vram_gb']:.2f}GB rss={prof_w['host_rss_gb']:.2f}GB unf={prof_w['unfrozen']}"
                    )
                    with open(metrics_jsonl, "a") as mf:
                        mf.write(json.dumps(_json_safe({
                            "event": "step",
                            "epoch": epoch + 1,
                            "step": step,
                            "batch": opt_step_in_ep,
                            "steps_per_epoch": steps_per_epoch,
                            "loss": loss_w,
                            "temperature": round(temp.value, 5),
                            "profile": prof_w,
                        })) + "\n")
                    win_prof = _new_prof()

            if accum_pos > 0:
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                        cfg.grad_clip,
                    )
                opt.step()
                if ema is not None:
                    ema.update(model)
                step += 1
                accum_pos = 0
        finally:
            pending.clear()
            if prefetch_pool is not None:
                prefetch_pool.shutdown(wait=True, cancel_futures=True)

        prof_ep = _prof_summary(ep_prof, 1 if backbones_unfrozen else 0)
        val, cal = validate(model, data, device, adduct_weights_preset=cfg.val_adduct_weights)
        val_ema, cal_ema = (None, None)
        if ema is not None:
            with ema.apply_to(model):
                val_ema, cal_ema = validate(model, data, device, adduct_weights_preset=cfg.val_adduct_weights)
        movement = tracker.measure(model)
        has_ex = data.exact_sampler is not None
        rest_mrr = float(val["rest"]["mrr@25"])
        sel_mrr, sel_metric_name = _select_ranker_val_mrr(val, cfg, has_exact_sampler=has_ex)
        entry = {
            "epoch": epoch + 1,
            "steps": step,
            "loss": round(float(np.mean(losses)), 4) if losses else None,
            "temperature": round(temp.value, 5),
            "negatives_used": int(n_neg_epoch),
            "temp_floor_warnings": int(temp_floor_warnings),
            "profile": prof_ep,
            "movement_rel_l2": movement,
            "val_mrr_all": float(val.get("val_mrr_all", rest_mrr)),
            "val_mrr_in_neg_pool": float(val.get("val_mrr_in_neg_pool", 0.0)),
            "val_mrr_out_neg_pool": float(val.get("val_mrr_out_neg_pool", 0.0)),
            "val_mrr_neg_pool_gap": float(val.get("val_mrr_neg_pool_gap", 0.0)),
            "val_select_metric": sel_metric_name,
            "val": val,
            **({"val_ema": val_ema} if val_ema is not None else {}),
            "train_s": round(time.monotonic() - t_ep, 1),
        }
        record["epochs"].append(entry)
        with open(metrics_jsonl, "a") as mf:
            mf.write(json.dumps(_json_safe({"event": "epoch", **entry})) + "\n")

        top_l = model.spectrum_encoder.backbone.transformer_encoder.n_layers - 1
        if val_ema is not None:
            ema_sel_mrr_log, _ = _select_ranker_val_mrr(val_ema, cfg, has_exact_sampler=has_ex)
            ema_str = (
                f" | ema_all={val_ema.get('val_mrr_all', val_ema['rest']['mrr@25']):.4f} "
                f"ema_in={val_ema.get('val_mrr_in_neg_pool', 0.0):.4f} "
                f"ema_gap={val_ema.get('val_mrr_neg_pool_gap', 0.0):+.4f} "
                f"(ema_sel={ema_sel_mrr_log:.4f})"
            )
        else:
            ema_str = ""
        log(
            f"EPOCH {epoch + 1}/{cfg.epochs}: loss={entry['loss']:.4f} | "
            f"val_all={entry['val_mrr_all']:.4f} in_neg={entry['val_mrr_in_neg_pool']:.4f} "
            f"out_neg={entry['val_mrr_out_neg_pool']:.4f} (sel={sel_metric_name}:{sel_mrr:.4f}){ema_str} | "
            f"T={temp.value:.5f} | cal_within_std={cal['within_mol_std']:.5f} | "
            f"dreams_L{top_l}_rel={movement[f'dreams_layer_{top_l}']['rel_l2']:.4f} "
            f"ad_unk={movement['probe_adduct_unknown_l2']:.4f} "
            f"inst_unk={movement.get('probe_instrument_unknown_l2', 0.0):.4f} | "
            f"step={prof_ep['step_ms']:.1f}ms ({prof_ep['steps_per_s']:.2f}/s) "
            f"vram={prof_ep['peak_vram_gb']:.2f}GB rss={prof_ep['host_rss_gb']:.2f}GB"
        )

        cand_raw_ep = (epoch + 1) if (best_epoch == 0 or sel_mrr > best_mrr) else best_epoch
        hg_raw = evaluate_ranker_health_gate(
            model,
            temp,
            movement,
            cand_raw_ep,
            epoch + 1,
            cfg,
            active_rows=data.active_conditioning_rows,
            cond_init_weights=tracker.cond_init_weights,
            rare_rows=data.informational_rare_conditioning_rows,
        )
        model.save(out_dir / "last.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "temperature": temp.value, "movement": movement, "health_gate": hg_raw}, calibration=cal)
        _write_checkpoint_record(
            out_dir / "last.pt", epoch=epoch + 1, step=step, val=val, calibration=cal, temperature=temp.value,
            movement=movement, health_gate=hg_raw, is_ema=False,
            strip_stereo=cfg.strip_stereo, use_simulated_inst_token=bool(preserve_inst_ids),
            val_select_metric=sel_metric_name,
        )
        if best_epoch == 0 or sel_mrr > best_mrr:
            best_mrr = sel_mrr
            best_epoch = epoch + 1
            best_hg = hg_raw
            model.save(out_dir / "best.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "temperature": temp.value, "movement": movement, "health_gate": hg_raw}, calibration=cal)
            _write_checkpoint_record(
                out_dir / "best.pt", epoch=epoch + 1, step=step, val=val, calibration=cal, temperature=temp.value,
                movement=movement, health_gate=hg_raw, is_ema=False,
                strip_stereo=cfg.strip_stereo, use_simulated_inst_token=bool(preserve_inst_ids),
                val_select_metric=sel_metric_name,
            )
        if ema is not None and val_ema is not None and cal_ema is not None:
            with ema.apply_to(model):
                mv_ema = tracker.measure(model)
                ema_sel_mrr, ema_sel_name = _select_ranker_val_mrr(val_ema, cfg, has_exact_sampler=has_ex)
                cand_ema_ep = (epoch + 1) if (best_ema_epoch == 0 or ema_sel_mrr > best_ema_mrr) else best_ema_epoch
                hg_ema = evaluate_ranker_health_gate(
                    model,
                    temp,
                    mv_ema,
                    cand_ema_ep,
                    epoch + 1,
                    cfg,
                    active_rows=data.active_conditioning_rows,
                    cond_init_weights=tracker.cond_init_weights,
                    rare_rows=data.informational_rare_conditioning_rows,
                )
            ema.save(out_dir / "ema.pt", model, asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val_ema, "temperature": temp.value, "movement": mv_ema, "health_gate": hg_ema}, calibration=cal_ema)
            _write_checkpoint_record(
                out_dir / "ema.pt", epoch=epoch + 1, step=step, val=val_ema, calibration=cal_ema, temperature=temp.value,
                movement=mv_ema, health_gate=hg_ema, is_ema=True,
                strip_stereo=cfg.strip_stereo, use_simulated_inst_token=bool(preserve_inst_ids),
                val_select_metric=ema_sel_name,
            )
            if best_ema_epoch == 0 or ema_sel_mrr > best_ema_mrr:
                best_ema_mrr = ema_sel_mrr
                best_ema_epoch = epoch + 1
                best_ema_hg = hg_ema
                ema.save(out_dir / "best_ema.pt", model, asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val_ema, "temperature": temp.value, "movement": mv_ema, "health_gate": hg_ema}, calibration=cal_ema)
                _write_checkpoint_record(
                    out_dir / "best_ema.pt", epoch=epoch + 1, step=step, val=val_ema, calibration=cal_ema, temperature=temp.value,
                    movement=mv_ema, health_gate=hg_ema, is_ema=True,
                    strip_stereo=cfg.strip_stereo, use_simulated_inst_token=bool(preserve_inst_ids),
                    val_select_metric=ema_sel_name,
                )

        last_completed_epoch = epoch + 1
        record["best"] = {"epoch": best_epoch, "rest_mrr25": best_mrr, "select_metric": sel_metric_name}
        record["best_health_gate"] = best_hg
        if ema is not None and val_ema is not None:
            record["best_ema"] = {"epoch": best_ema_epoch, "rest_mrr25": best_ema_mrr, "select_metric": ema_sel_name}
            record["best_ema_health_gate"] = best_ema_hg
            record["last_health_gate"] = hg_ema
            promoted_hg = dict(best_ema_hg or hg_ema)
        else:
            record["last_health_gate"] = hg_raw
            promoted_hg = dict(best_hg or hg_raw)
        promoted_hg["enforced"] = int(last_completed_epoch) >= int(cfg.min_epochs_for_health_gate)
        promoted_hg["completed_epochs"] = int(last_completed_epoch)
        record["health_gate"] = promoted_hg
        record["health_gate_passed"] = bool(promoted_hg["health_gate_passed"])
        record["health_gate_failures"] = list(promoted_hg.get("health_gate_failures") or [])
        record["health_gate_terminal_failure"] = False
        record["elapsed_s"] = round(time.monotonic() - t_run0, 1)

        # Item #5: Fast-fail Epoch-1 sanity probe (catches NaN/clamped scalars/frozen weights after 1 epoch!)
        if epoch == 0:
            ep1_sanity = evaluate_ranker_epoch1_sanity(
                model, temp, movement, cfg, backbones_unfrozen=backbones_unfrozen
            )
            record["epoch1_sanity"] = ep1_sanity
            with open(metrics_jsonl, "a") as mf:
                mf.write(json.dumps(_json_safe({"event": "epoch1_sanity", **ep1_sanity})) + "\n")
            log(
                f"EPOCH 1 SANITY PROBE (enforced={ep1_sanity['enforced']}): "
                f"passed={ep1_sanity['passed']} failures={ep1_sanity['failures']}"
            )
            if cfg.strict_health_gate and (ep1_sanity["fatal_nonfinite"] or (ep1_sanity["enforced"] and not ep1_sanity["passed"])):
                record["health_gate_passed"] = False
                record["health_gate_failures"] = [f"epoch1_sanity:{f}" for f in ep1_sanity["failures"]]
                record["health_gate_terminal_failure"] = True
                for stem in ("best", "best_ema"):
                    pt_p = out_dir / f"{stem}.pt"
                    if pt_p.is_file():
                        os.replace(pt_p, out_dir / f"{stem}.FAILED_HEALTH_GATE.pt")
                _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
                raise HealthGateError(
                    f"Ranker v3.1 epoch-1 fast-fail health gate FAILED: {ep1_sanity['failures']}"
                )

        _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
        _atomic_torch_save(
            {
                "epoch": int(epoch + 1),
                "step": int(step),
                "best_mrr": float(best_mrr),
                "best_epoch": int(best_epoch),
                "best_ema_mrr": float(best_ema_mrr),
                "best_ema_epoch": int(best_ema_epoch),
                "model_state_dict": {_clean_state_key(k): v.detach().cpu() for k, v in model.state_dict().items()},
                "temp_state_dict": {k: v.detach().cpu() for k, v in temp.state_dict().items()},
                "optimizer_state_dict": opt.state_dict(),
                "ema_shadow": ({k: v.detach().cpu() for k, v in ema.shadow.items()} if ema is not None else None),
                "ema_num_updates": (int(ema.num_updates) if ema is not None else 0),
                "cond_init_weights": {k: v.detach().cpu() for k, v in tracker.cond_init_weights.items()},
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "numpy_rng_state": rng.bit_generator.state,
                "numpy_rng_sim_state": (rng_sim.bit_generator.state if rng_sim is not None else None),
                "record": record,
            },
            out_dir / "resume_state.pt",
        )

        if cfg.max_wall_seconds > 0 and (time.monotonic() - t_run0) >= cfg.max_wall_seconds:
            break

    final_hg = record.get("health_gate") or {}
    record["health_gate_passed"] = bool(final_hg.get("health_gate_passed", False))
    record["health_gate_failures"] = list(final_hg.get("health_gate_failures") or [])
    if final_hg.get("enforced") and not final_hg.get("health_gate_passed", False):
        log(f"HEALTH GATE FAILED (epoch {last_completed_epoch}): {final_hg.get('health_gate_failures')} | {final_hg}")
        record["health_gate_terminal_failure"] = True
        if cfg.strict_health_gate:
            for stem in ("best", "best_ema"):
                pt_p = out_dir / f"{stem}.pt"
                if pt_p.is_file():
                    os.replace(pt_p, out_dir / f"{stem}.FAILED_HEALTH_GATE.pt")
        _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
        if cfg.strict_health_gate:
            raise HealthGateError(
                f"Ranker v3.1 health gate FAILED (epoch {last_completed_epoch}): {final_hg.get('health_gate_failures')}"
            )
    else:
        record["health_gate_terminal_failure"] = False
        log(f"HEALTH GATE STATUS (epoch {last_completed_epoch}, enforced={final_hg.get('enforced')}): passed={final_hg.get('health_gate_passed')} failures={final_hg.get('health_gate_failures')}")
        _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ranker v3 Zero-Leakage Trainer")
    ap.add_argument("--run-name", default="ranker_v3")
    ap.add_argument("--dreams-checkpoint", default="")
    ap.add_argument("--library", required=True)
    ap.add_argument("--pool-a", default="")
    ap.add_argument("--library-keys", default="")
    ap.add_argument("--banned-keys", required=True)
    ap.add_argument("--sim-exclude-keys", default="")
    ap.add_argument("--simulated-manifests", default="")
    ap.add_argument("--simulated-molecules", default="")
    ap.add_argument("--library-adduct-weights", default="balanced_target")
    ap.add_argument("--simulated-adduct-weights", default="")
    ap.add_argument("--exact-formula-negatives", default="")
    ap.add_argument("--train-molecule-formulas", default="")
    ap.add_argument("--val-exact-formula-panel", default="")
    ap.add_argument("--hybrid-cache", default="", help="Optional pre-computed ZSTD HybridFeatureCache (.v1.zst)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--attention-mask-mode", default="key", choices=("legacy_query", "key"))
    ap.add_argument("--use-instrument-token", type=int, default=1)
    ap.add_argument("--use-simulated-inst-token", type=int, default=1)
    ap.add_argument("--strip-stereo", type=int, default=1)
    ap.add_argument("--structure-encoder", default="hybrid", choices=("hybrid", "fingerprint"))
    ap.add_argument("--temperature", type=float, default=0.028)
    ap.add_argument("--learn-temperature", type=int, default=1)
    ap.add_argument("--min-temp", type=float, default=0.003)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--condition-dropout", type=float, default=0.10)
    ap.add_argument("--energy-dropout", type=float, default=0.50)
    ap.add_argument("--hard-negatives", type=int, default=1)
    ap.add_argument("--k-negatives", type=int, default=16)
    ap.add_argument("--max-neg-per-batch", type=int, default=8192)
    ap.add_argument("--neg-encode-chunk", type=int, default=2048)
    ap.add_argument("--min-epochs-for-health-gate", type=int, default=5)
    ap.add_argument("--strict-health-gate", type=int, default=1)
    ap.add_argument("--val-adduct-weights", default="multi_adduct")
    ap.add_argument("--val-in-neg-pool-frac", type=float, default=0.5, help="Fraction of internal val mols left in exact-formula neg pool as honest hidden-test proxy (0.0 = legacy)")
    ap.add_argument("--val-select-metric", default="in_neg_pool", choices=("in_neg_pool", "all"))
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-sync", type=int, default=0)
    ap.add_argument("--unfreeze-top-layers", type=int, default=4)
    ap.add_argument("--lr-pretrained-top", type=float, default=8e-5)
    ap.add_argument("--dreams-layer-decay", type=float, default=0.75)
    ap.add_argument("--lr-cond-tokens", type=float, default=4e-4)
    ap.add_argument("--lr-fourier-ext", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--n-val-molecules", type=int, default=3000)
    ap.add_argument("--n-train-molecules", type=int, default=None)
    ap.add_argument("--n-simulated-molecules", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--processes", type=int, default=0, help="0 = auto: min(max(os.cpu_count() or 8, 4), 12)")
    ap.add_argument("--prefetch-batches", type=int, default=1, help="1 = 1-thread async dense-row + pin_memory prefetch (deterministic RNG)")
    ap.add_argument("--compile-model", type=int, default=1)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny-model-test", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = TrainConfig(
        run_name=a.run_name,
        dreams_checkpoint=a.dreams_checkpoint,
        library=a.library,
        pool_a=a.pool_a,
        library_keys=a.library_keys,
        banned_keys=a.banned_keys,
        sim_exclude_keys=a.sim_exclude_keys,
        simulated_manifests=a.simulated_manifests,
        simulated_molecules=a.simulated_molecules,
        library_adduct_weights=a.library_adduct_weights,
        simulated_adduct_weights=a.simulated_adduct_weights,
        exact_formula_negatives=a.exact_formula_negatives,
        train_molecule_formulas=a.train_molecule_formulas,
        val_exact_formula_panel=a.val_exact_formula_panel,
        hybrid_cache=a.hybrid_cache,
        out_dir=a.out_dir,
        attention_mask_mode=a.attention_mask_mode,
        use_instrument_token=bool(a.use_instrument_token),
        use_simulated_inst_token=bool(a.use_simulated_inst_token),
        strip_stereo=bool(a.strip_stereo),
        structure_encoder=a.structure_encoder,
        temperature=a.temperature,
        learn_temperature=bool(a.learn_temperature),
        min_temp=a.min_temp,
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        condition_dropout=a.condition_dropout,
        energy_dropout=a.energy_dropout,
        hard_negatives=bool(a.hard_negatives),
        k_negatives=a.k_negatives,
        max_neg_per_batch=a.max_neg_per_batch,
        neg_encode_chunk=a.neg_encode_chunk,
        min_epochs_for_health_gate=a.min_epochs_for_health_gate,
        strict_health_gate=bool(a.strict_health_gate),
        val_adduct_weights=a.val_adduct_weights,
        val_in_neg_pool_frac=a.val_in_neg_pool_frac,
        val_select_metric=a.val_select_metric,
        log_every=a.log_every,
        profile_sync=bool(a.profile_sync),
        unfreeze_top_layers=a.unfreeze_top_layers,
        lr_pretrained_top=a.lr_pretrained_top,
        dreams_layer_decay=a.dreams_layer_decay,
        lr_cond_tokens=a.lr_cond_tokens,
        lr_fourier_ext=a.lr_fourier_ext,
        lr_new=a.lr_new,
        ema_decay=a.ema_decay,
        n_val_molecules=a.n_val_molecules,
        n_train_molecules=a.n_train_molecules,
        n_simulated_molecules=a.n_simulated_molecules,
        max_steps_per_epoch=a.max_steps_per_epoch,
        processes=a.processes,
        prefetch_batches=bool(a.prefetch_batches),
        compile_model=bool(a.compile_model),
        max_wall_seconds=a.max_wall_seconds,
        resume=a.resume,
        device=a.device,
        seed=a.seed,
        tiny_model_test=bool(a.tiny_model_test),
    )
    train(cfg)


if __name__ == "__main__":
    main()
