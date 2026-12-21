"""The contrastive ranker's two encoders, for inference only: copied on 11 November 2026 from the archive's
legacy-pipeline/ranker/model.py and ranker/backbone.py (the classes the archived `final30` checkpoint needs, unchanged in
their arithmetic), with the training code left out (freezing regimes, the learning-rate schedules, the DreaMS
pretraining checkpoint reader, the graph-encoder stub, the temperature module). The design of the model is the
archive's (legacy-pipeline/ranker/README.md, docs/rankers/class2_ranker.md); the layers are DreaMS's, vendored under
their MIT licence in dreams_layers.py.

Spectrum encoder: the DreaMS backbone (`DreamsBackbone`) with the archive's two additions.
  - Conditions: embedding tables for the adduct and the collision energy (5 eV bins, a multi-hot energy row summed),
    and for the instrument class when the checkpoint has one (final30 has none: `use_instrument_token` false). In the
    `additive` condition mode (final30's) the condition vectors are summed into the precursor row's input embedding;
    the `tokens` mode inserts them as rows after the precursor pseudo-peak.
  - Extended Fourier range: two sinusoid pairs with periods of 2,000 and 4,000 Da, added to the pre-activation of
    ff_fourier's first layer.
  The output is the precursor token's final hidden state, L2-normalised.

Backbone (DreaMS.forward at the pinned commit): peaks lifted by `ff_peak` on (m/z / max_mz, intensity), Fourier
features of the raw m/z through `ff_fourier`, concatenated to d_model, the pre-norm transformer encoder with rows whose
m/z is 0 masked as padding, and the graphormer attention bias between every pair of rows, sum_d (f_i - f_j)_d, computed
as s_i - s_j from the row sums s = f.sum(-1).

Precision: the m/z front end (the Fourier features, the extension, ff_fourier, ff_peak and the row sums) runs in
float32 inside an autocast-disabled region; the transformer runs in the surrounding dtype. `PairModel.autocast` is the
archive's rule: bfloat16 on CUDA when the checkpoint was trained with mixed precision, nothing elsewhere. On a CPU the
whole forward pass is float32, as the archive's scorer and its Kaggle kernels ran it.

Structure encoder: `FingerprintEncoder`, 4,096 -> 2,048 -> 1,024, GELU, L2-normalised (fingerprint.py makes its input).

`PairModel.load(path)` reads a checkpoint with torch's weights-only unpickler (tensors and plain values) and
`load_state_dict(strict=True)`; the model is returned in eval mode, so every dropout is off.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.isomer_rank.dreams_layers import (
    ATTENTION_MASK_MODES,
    FeedForward,
    FourierFeatures,
    TransformerEncoder,
    _validate_attention_mask_mode,
)
from pipeline.isomer_rank.featurise import VOCAB_SIZES, VOCAB_SIZES_V31, Batch
from pipeline.isomer_rank.fingerprint import (
    FP_BITS,
    HYBRID_DESC_DIM,
    HYBRID_FP_BITS,
    HYBRID_MACCS_BITS,
    HYBRID_TOTAL_DIM,
)

CONDITION_MODES = ("additive", "tokens")
STRUCTURE_ENCODERS = ("fingerprint", "hybrid")

# DreaMS's constructor arguments with the released checkpoint's values (legacy-pipeline/ranker/backbone.py); every value
# is overwritten by the ranker checkpoint's own `backbone_args`.
DEFAULT_ARGS = {
    "d_fourier": 980, "d_peak": 44, "d_mz_token": 0, "n_layers": 7, "n_heads": 8, "fourier_strategy": "lin_float_int",
    "fourier_num_freqs": None, "fourier_min_freq": None, "fourier_trainable": False, "ff_fourier_depth": 5, "ff_fourier_d": 512,
    "ff_peak_depth": 1, "dropout": 0.1, "att_dropout": 0.1, "ff_dropout": 0.1, "residual_dropout": 0.1, "no_ffs_bias": False,
    "no_transformer_bias": True, "pre_norm": True, "scnorm": False, "attn_mech": "dot-product", "charge_feature": False,
    "graphormer_mz_diffs": True, "graphormer_parametrized": False, "vanilla_transformer": False, "max_mz": 1000.0,
    "prec_intens": 1.1, "max_tbxic_stdev": 1e-4, "attention_mask_mode": "legacy_query",
}


def surrounding_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype the transformer runs in: the autocast dtype when autocast is on for x's device, else x's own."""
    device_type = x.device.type
    return torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else x.dtype


def backbone_args(args: dict | None = None) -> SimpleNamespace:
    """The constructor arguments as a namespace, defaults filled in, derived fields computed as DreaMS does."""
    a = dict(DEFAULT_ARGS)
    a.update({k: v for k, v in (args or {}).items() if k in DEFAULT_ARGS})
    ns = SimpleNamespace(**a)
    ns.d_model = sum(d for d in [ns.d_fourier, ns.d_peak, ns.d_mz_token] if d)
    ns.d_graphormer_params = (ns.d_fourier if ns.d_fourier else 1) if (ns.graphormer_mz_diffs and ns.graphormer_parametrized) else 0
    if isinstance(ns.ff_fourier_d, str) and ns.ff_fourier_d.isdigit():
        ns.ff_fourier_d = int(ns.ff_fourier_d)
    return ns


class DreamsBackbone(nn.Module):
    """DreaMS's spectrum transformer (the parts `forward` uses; the pretraining heads are not built)."""

    def __init__(self, args: dict | SimpleNamespace | None = None):
        super().__init__()
        a = args if isinstance(args, SimpleNamespace) else backbone_args(args)
        for unsupported in ("charge_feature", "graphormer_parametrized", "vanilla_transformer", "d_mz_token"):
            if getattr(a, unsupported):
                raise NotImplementedError(f"{unsupported} is not used by the released checkpoint and is not reproduced here")
        self.args = a
        self.d_model, self.n_layers, self.n_heads, self.max_mz = a.d_model, a.n_layers, a.n_heads, float(a.max_mz)
        self.graphormer = bool(a.graphormer_mz_diffs)
        self.fourier_enc = FourierFeatures(strategy=a.fourier_strategy, num_freqs=a.fourier_num_freqs,
                                           x_min=a.max_tbxic_stdev if not a.fourier_min_freq else a.fourier_min_freq,
                                           x_max=a.max_mz, trainable=a.fourier_trainable)
        self.ff_fourier = FeedForward(in_dim=self.fourier_enc.num_features(), out_dim=a.d_fourier, dropout=a.dropout,
                                      depth=a.ff_fourier_depth, hidden_dim=a.ff_fourier_d, bias=not a.no_ffs_bias)
        self.ff_peak = FeedForward(in_dim=2, hidden_dim=a.d_peak, out_dim=a.d_peak, depth=a.ff_peak_depth, dropout=a.dropout, bias=not a.no_ffs_bias)
        self.transformer_encoder = TransformerEncoder(a)
        self.register_buffer("mz_scale", torch.tensor([self.max_mz, 1.0]), persistent=False)

    def padding_mask(self, spec: torch.Tensor) -> torch.Tensor:
        return spec[:, :, 0] == 0

    def front_end(self, spec: torch.Tensor, fourier: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(input embeddings (B, N, d_model) in float32, the per-row Fourier sums for the attention bias or None), in
        float32 whatever the autocast state. `fourier` is ff_fourier's output, computed the same way by the caller."""
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = spec.float()
            peak_embs = self.ff_peak(spec / self.mz_scale)
            fourier = fourier.float()
            x = torch.cat([peak_embs, fourier], dim=-1)
            return x, (fourier.sum(-1) if self.graphormer else None)

    @staticmethod
    def attention_bias(sums: torch.Tensor | None) -> torch.Tensor | None:
        """DreaMS's graphormer_dists reduced: (B, N, N, 1) holding s_i - s_j, which the attention sums over its last
        axis (the identity here) and adds to every head's logits."""
        if sums is None:
            return None
        return (sums.unsqueeze(2) - sums.unsqueeze(1)).unsqueeze(-1)


class ConditionTokens(nn.Module):
    """The condition tables; forward gives (B, n_tokens, d): adduct, instrument (when the checkpoint has its table),
    energy (the sum of the marked bins' rows)."""

    def __init__(self, d_model: int, use_instrument: bool = False, instrument_vocab_size: int | None = None):
        super().__init__()
        inst_vocab = int(VOCAB_SIZES["instrument"] if instrument_vocab_size is None else instrument_vocab_size)
        if use_instrument and inst_vocab <= 0:
            raise ValueError(f"instrument_vocab_size must be positive when use_instrument=True, got {inst_vocab}")
        self.adduct = nn.Embedding(VOCAB_SIZES["adduct"], d_model)
        self.instrument = nn.Embedding(inst_vocab, d_model) if use_instrument else None
        self.energy = nn.Embedding(VOCAB_SIZES["energy"], d_model)
        self.instrument_vocab_size = inst_vocab if use_instrument else 0
        # Zero-init preserves step-0 pretrained DreaMS precursor embeddings and prevents false-positive norm probes
        nn.init.zeros_(self.adduct.weight)
        if self.instrument is not None:
            nn.init.zeros_(self.instrument.weight)
        nn.init.zeros_(self.energy.weight)
        self.n_tokens = 3 if use_instrument else 2

    @property
    def use_instrument(self) -> bool:
        return self.instrument is not None

    def forward(self, adduct: torch.Tensor, instrument: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        e = energy.to(self.energy.weight.dtype) @ self.energy.weight
        toks = [self.adduct(adduct)] + ([self.instrument(instrument)] if self.instrument is not None else []) + [e]
        return torch.stack(toks, dim=1)


class FourierExtension(nn.Module):
    """Added sinusoid pairs (cos, sin at 1/period) feeding extra columns of ff_fourier's first layer."""

    def __init__(self, periods, out_dim: int, trainable: bool):
        super().__init__()
        self.b = nn.Parameter(torch.tensor([[1.0 / p for p in periods]], dtype=torch.float32), requires_grad=trainable)
        self.proj = nn.Linear(2 * len(periods), out_dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        x = 2 * torch.pi * mz @ self.b.to(mz.dtype)
        return self.proj(torch.cat((torch.cos(x), torch.sin(x)), dim=-1))


class SpectrumEncoder(nn.Module):
    def __init__(
        self,
        backbone: DreamsBackbone,
        fourier_periods=(),
        condition_mode: str = "additive",
        use_instrument_token: bool = False,
        instrument_vocab_size: int | None = None,
    ):
        super().__init__()
        if condition_mode not in CONDITION_MODES:
            raise ValueError(condition_mode)
        self.backbone, self.condition_mode = backbone, condition_mode
        self.d_model = backbone.d_model
        self.tokens = ConditionTokens(backbone.d_model, use_instrument_token, instrument_vocab_size=instrument_vocab_size)
        self.n_tokens = self.tokens.n_tokens
        self.fourier_ext = FourierExtension(fourier_periods, backbone.ff_fourier.ff[0].out_features, backbone.fourier_enc.trainable) if fourier_periods else None
        # Plain Python training/inference optimization flags (never affect state_dict)
        self.sparse_front_end = False
        self.ff_fourier_bf16 = False
        self._compiled: dict[str, Any] = {}

    @property
    def instrument_vocab_size(self) -> int:
        return int(self.tokens.instrument_vocab_size)

    @property
    def use_simulated_inst_token(self) -> bool:
        return bool(self.tokens.use_instrument and self.tokens.instrument_vocab_size >= VOCAB_SIZES_V31["instrument"])

    def enable_compile(self) -> None:
        if "transformer" not in self._compiled:
            self._compiled["transformer"] = torch.compile(self.backbone.transformer_encoder, dynamic=True)

    def disable_compile(self) -> None:
        self._compiled.pop("transformer", None)

    def set_dreams_trainable(
        self,
        unfreeze_top_layers: int = 4,
        *,
        train_front_end: bool = False,
        train_tokens: bool = True,
        train_fourier_ext: bool = True,
    ) -> dict[str, Any]:
        """Selectively unfreeze the top `unfreeze_top_layers` DreaMS transformer layers + final norm."""
        te = self.backbone.transformer_encoder
        n_layers = int(te.n_layers)
        first_unfrozen = 0 if (unfreeze_top_layers < 0 or unfreeze_top_layers >= n_layers) else (n_layers - int(unfreeze_top_layers))
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if train_front_end:
            for p in self.backbone.ff_fourier.parameters():
                p.requires_grad_(True)
            for p in self.backbone.ff_peak.parameters():
                p.requires_grad_(True)
        for i in range(first_unfrozen, n_layers):
            for mod in (te.atts[i], te.ffs[i], te.scales[2 * i], te.scales[2 * i + 1]):
                for p in mod.parameters():
                    p.requires_grad_(True)
        if te.pre_norm and first_unfrozen < n_layers:
            for p in te.scales[-1].parameters():
                p.requires_grad_(True)
        if not self.backbone.fourier_enc.trainable:
            self.backbone.fourier_enc.b.requires_grad_(False)
        for p in self.tokens.parameters():
            p.requires_grad_(bool(train_tokens))
        if self.fourier_ext is not None:
            self.fourier_ext.proj.weight.requires_grad_(bool(train_fourier_ext))
            if not self.backbone.fourier_enc.trainable:
                self.fourier_ext.b.requires_grad_(False)
        return {
            "n_layers": n_layers,
            "first_unfrozen_layer": first_unfrozen,
            "unfrozen_layers": list(range(first_unfrozen, n_layers)),
            "train_front_end": bool(train_front_end),
            "train_tokens": bool(train_tokens),
            "train_fourier_ext": bool(train_fourier_ext),
        }

    def fourier_features(self, spec: torch.Tensor) -> torch.Tensor:
        """ff_fourier with the extension's columns added to its first layer's pre-activation (float32: see front_end)."""
        ff = self.backbone.ff_fourier.ff
        if not self.sparse_front_end:
            h = ff[0](self.backbone.fourier_enc(spec[..., [0]]))
            if self.fourier_ext is not None:
                h = h + self.fourier_ext(spec[..., [0]])
            return ff[1:](h)

        bsz, n_tok = spec.shape[0], spec.shape[1]
        mz_flat = spec[..., 0].reshape(-1)
        active_idx = torch.nonzero(mz_flat != 0, as_tuple=False).squeeze(-1)
        mz_act = mz_flat.index_select(0, active_idx).unsqueeze(-1)
        mz_unique = torch.cat([mz_act, mz_flat.new_zeros((1, 1))], dim=0)

        fourier_raw = self.backbone.fourier_enc(mz_unique)
        if self.fourier_ext is not None:
            ext_x = (2 * torch.pi * mz_unique) * self.fourier_ext.b.to(mz_unique.dtype)
            ext_raw = torch.cat((torch.cos(ext_x), torch.sin(ext_x)), dim=-1)
        else:
            ext_raw = None

        from pipeline.amp_utils import resolve_amp_dtype

        amp_dt = resolve_amp_dtype(spec.device, use_amp=bool(self.ff_fourier_bf16))
        if amp_dt is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=True):
                h_unique = ff[0](fourier_raw)
                if ext_raw is not None:
                    h_unique = h_unique + self.fourier_ext.proj(ext_raw)
                h = h_unique[-1].unsqueeze(0).expand(bsz * n_tok, -1).clone()
                if active_idx.numel() > 0:
                    h.index_copy_(0, active_idx, h_unique[:-1])
                return ff[1:](h.view(bsz, n_tok, -1)).float()

        h_unique = ff[0](fourier_raw)
        if ext_raw is not None:
            h_unique = h_unique + self.fourier_ext.proj(ext_raw)
        h = h_unique[-1].unsqueeze(0).expand(bsz * n_tok, -1).clone()
        if active_idx.numel() > 0:
            h.index_copy_(0, active_idx, h_unique[:-1])
        return ff[1:](h.view(bsz, n_tok, -1))

    def front_end(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The m/z front end in float32 whatever the autocast state, then the embeddings in the surrounding dtype for
        the transformer; the Fourier row sums (the attention bias) stay float32."""
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = spec.float()
            x, sums = self.backbone.front_end(spec, self.fourier_features(spec))
        return x.to(surrounding_dtype(x)), sums

    def forward(self, batch: Batch) -> torch.Tensor:
        spec = batch.spec
        x, sums = self.front_end(spec)
        mask = self.backbone.padding_mask(spec)
        tok = self.tokens(batch.adduct, batch.instrument, batch.energy)
        if self.condition_mode == "tokens":
            b, n_tok = spec.shape[0], self.n_tokens
            x = torch.cat([x[:, :1], tok.to(x.dtype), x[:, 1:]], dim=1)
            mask = torch.cat([mask[:, :1], torch.zeros(b, n_tok, dtype=torch.bool, device=mask.device), mask[:, 1:]], dim=1)
            bias = None
            if sums is not None:
                s = torch.cat([sums[:, :1], torch.zeros(b, n_tok, dtype=sums.dtype, device=sums.device), sums[:, 1:]], dim=1)
                bias = self.backbone.attention_bias(s)
                bias[:, 1:1 + n_tok, :, :] = 0
                bias[:, :, 1:1 + n_tok, :] = 0
        else:  # additive: the condition vectors enter the precursor row; the sequence, the mask and the bias are the backbone's own
            x = torch.cat([x[:, :1] + tok.sum(dim=1, keepdim=True).to(x.dtype), x[:, 1:]], dim=1)
            bias = self.backbone.attention_bias(sums)
        te = self._compiled.get("transformer")
        if te is None:
            te = self.backbone.transformer_encoder
        h = te(x, mask, bias)
        return F.normalize(h[:, 0].float(), dim=-1)


class FingerprintEncoder(nn.Module):
    """4,096 -> 2,048 -> 1,024 with GELU; the dropout of training is the identity in eval mode."""

    structure_kind = "fingerprint"

    def __init__(self, in_dim: int = FP_BITS, hidden: int = 2048, out_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(features).float(), dim=-1)


class SwiGLUResidualBlock(nn.Module):
    """Pre-LayerNorm SwiGLU gated residual block."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        h = int(hidden_dim or dim)
        self.norm = nn.LayerNorm(dim)
        self.w_gate_up = nn.Linear(dim, 2 * h, bias=True)
        self.w_down = nn.Linear(h, dim, bias=True)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(self.norm(x)).chunk(2, dim=-1)
        h = F.silu(gate) * up
        return x + self.drop(self.w_down(self.drop(h)))


class HybridStructureEncoder(nn.Module):
    """Ranker v3 hybrid structure encoder:
      - Branch 1: Multi-radius Morgan count FPs (r=2 4096 + r=3 2048 = 6144) -> LayerNorm + GELU
      - Branch 2: MACCS structural keys (167) -> LayerNorm + GELU
      - Branch 3: Standardized RDKit physicochemical / ring / stereo / Murcko / NP descriptors (56)
                  with persistent `(desc_mean, desc_std)` buffers -> 2-layer SiLU MLP + LayerNorm
      - Fusion: Concat -> N SwiGLU gated residual LayerNorm blocks -> LayerNorm -> Linear -> L2-normalize.
    """

    structure_kind = "hybrid"

    def __init__(
        self,
        fp_dim: int = HYBRID_FP_BITS,
        maccs_dim: int = HYBRID_MACCS_BITS,
        desc_dim: int = HYBRID_DESC_DIM,
        hidden_fp: int = 1024,
        hidden_maccs: int = 128,
        hidden_desc: int = 128,
        n_blocks: int = 2,
        swiglu_hidden: int = 1536,
        out_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fp_dim = int(fp_dim)
        self.maccs_dim = int(maccs_dim)
        self.desc_dim = int(desc_dim)
        self.in_dim = self.fp_dim + self.maccs_dim + self.desc_dim
        self.hidden_fp = int(hidden_fp)
        self.hidden_maccs = int(hidden_maccs)
        self.hidden_desc = int(hidden_desc)
        self.n_blocks = int(n_blocks)
        self.swiglu_hidden = int(swiglu_hidden)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)

        self.register_buffer("desc_mean", torch.zeros(self.desc_dim, dtype=torch.float32))
        self.register_buffer("desc_std", torch.ones(self.desc_dim, dtype=torch.float32))

        self.fp_branch = nn.Sequential(
            nn.Linear(self.fp_dim, self.hidden_fp),
            nn.LayerNorm(self.hidden_fp),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.maccs_branch = nn.Sequential(
            nn.Linear(self.maccs_dim, self.hidden_maccs),
            nn.LayerNorm(self.hidden_maccs),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.desc_branch = nn.Sequential(
            nn.Linear(self.desc_dim, self.hidden_desc),
            nn.LayerNorm(self.hidden_desc),
            nn.SiLU(),
            nn.Linear(self.hidden_desc, self.hidden_desc),
            nn.LayerNorm(self.hidden_desc),
            nn.SiLU(),
            nn.Dropout(self.dropout),
        )
        fused_dim = self.hidden_fp + self.hidden_maccs + self.hidden_desc
        self.blocks = nn.ModuleList([
            SwiGLUResidualBlock(fused_dim, hidden_dim=self.swiglu_hidden, dropout=self.dropout)
            for _ in range(self.n_blocks)
        ])
        self.out_norm = nn.LayerNorm(fused_dim)
        self.out_proj = nn.Linear(fused_dim, self.out_dim)

    def config_dict(self) -> dict[str, Any]:
        return {
            "fp_dim": self.fp_dim,
            "maccs_dim": self.maccs_dim,
            "desc_dim": self.desc_dim,
            "hidden_fp": self.hidden_fp,
            "hidden_maccs": self.hidden_maccs,
            "hidden_desc": self.hidden_desc,
            "n_blocks": self.n_blocks,
            "swiglu_hidden": self.swiglu_hidden,
            "dropout": self.dropout,
        }

    @torch.no_grad()
    def set_descriptor_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.desc_mean.device)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.desc_std.device).clamp(min=1e-4)
        self.desc_mean.copy_(m)
        self.desc_std.copy_(s)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.in_dim:
            raise ValueError(f"HybridStructureEncoder expects input dim {self.in_dim}, got {features.shape[-1]}")
        fp_x = features[..., : self.fp_dim]
        maccs_x = features[..., self.fp_dim : self.fp_dim + self.maccs_dim]
        desc_raw = features[..., self.fp_dim + self.maccs_dim :]
        desc_x = ((desc_raw.float() - self.desc_mean) / self.desc_std).clamp(-10.0, 10.0).to(features.dtype)

        h = torch.cat([self.fp_branch(fp_x), self.maccs_branch(maccs_x), self.desc_branch(desc_x)], dim=-1)
        for blk in self.blocks:
            h = blk(h)
        return F.normalize(self.out_proj(self.out_norm(h)).float(), dim=-1)


class PairModel(nn.Module):
    """Both encoders, read from one checkpoint. `mixed_precision` is the training run's flag: `autocast` gives bfloat16
    on CUDA when it is set and nothing elsewhere (the archive's one rule)."""

    def __init__(
        self,
        spectrum_encoder: SpectrumEncoder,
        structure_encoder: nn.Module,
        backbone_args_dict: dict,
        mixed_precision: bool,
        *,
        strip_stereo: bool = False,
    ):
        super().__init__()
        self.spectrum_encoder, self.structure_encoder = spectrum_encoder, structure_encoder
        self.backbone_args = dict(backbone_args_dict)
        self.mixed_precision = bool(mixed_precision)
        self.strip_stereo = bool(strip_stereo)
        self._compiled: dict[str, Any] = {}

    @property
    def structure_kind(self) -> str:
        return str(getattr(self.structure_encoder, "structure_kind", "fingerprint"))

    @property
    def attention_mask_mode(self) -> str:
        return self.spectrum_encoder.backbone.transformer_encoder.attention_mask_mode

    @property
    def instrument_vocab_size(self) -> int:
        return self.spectrum_encoder.instrument_vocab_size

    @property
    def use_simulated_inst_token(self) -> bool:
        return self.spectrum_encoder.use_simulated_inst_token

    def configure_fast_path(
        self,
        *,
        sparse_front_end: bool = True,
        ff_fourier_bf16: bool = True,
        use_sdpa: bool = True,
        compile_model: bool = False,
    ) -> None:
        self.spectrum_encoder.sparse_front_end = bool(sparse_front_end)
        self.spectrum_encoder.ff_fourier_bf16 = bool(ff_fourier_bf16)
        self.spectrum_encoder.backbone.transformer_encoder.set_sdpa(bool(use_sdpa), align_bias=False)
        if compile_model:
            self.spectrum_encoder.enable_compile()
            if "structure" not in self._compiled:
                self._compiled["structure"] = torch.compile(self.structure_encoder, dynamic=True)
        else:
            self.spectrum_encoder.disable_compile()
            self._compiled.pop("structure", None)

    def autocast(self, device) -> torch.autocast:
        from pipeline.amp_utils import amp_context

        return amp_context(device, use_amp=bool(self.mixed_precision))

    def encode_spectra(self, batch: Batch) -> torch.Tensor:
        return self.spectrum_encoder(batch)

    def encode_structures(self, features: torch.Tensor) -> torch.Tensor:
        enc = self._compiled.get("structure")
        if enc is None:
            enc = self.structure_encoder
        return enc(features)

    def save(
        self,
        path: str | Path,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu() for k, v in self.state_dict().items()}
        attn_mode = self.attention_mask_mode
        b_args = dict(self.backbone_args)
        b_args["attention_mask_mode"] = attn_mode
        cfg = dict(config or {})
        payload: dict[str, Any] = {
            "config": cfg,
            "backbone_args": b_args,
            "condition_mode": self.spectrum_encoder.condition_mode,
            "use_instrument_token": self.spectrum_encoder.tokens.use_instrument,
            "instrument_vocab_size": int(self.instrument_vocab_size),
            "use_simulated_inst_token": bool(self.use_simulated_inst_token),
            "strip_stereo": bool(self.strip_stereo),
            "attention_mask_mode": attn_mode,
            "fourier_periods": (
                [float(1.0 / b) for b in self.spectrum_encoder.fourier_ext.b[0].tolist()]
                if self.spectrum_encoder.fourier_ext is not None
                else []
            ),
            "structure_encoder": self.structure_kind,
            "intensity_transform": cfg.get("intensity_transform", "linear"),
            "state_dict": sd,
            "extra": extra or {},
        }
        if isinstance(self.structure_encoder, HybridStructureEncoder):
            payload["structure_encoder_args"] = self.structure_encoder.config_dict()
        if calibration is not None:
            payload["calibration"] = dict(calibration)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path, device="cpu") -> tuple["PairModel", dict]:
        """A ranker checkpoint (weights-only unpickling) -> (model in eval mode, its record without the weights). The
        state dict's temperature (training only) is not loaded; everything else must match exactly."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        s_kind = ckpt.get("structure_encoder", "fingerprint")
        if s_kind not in STRUCTURE_ENCODERS:
            raise ValueError(f"{path}: structure encoder {s_kind!r}; expected one of {STRUCTURE_ENCODERS}")
        b_args = dict(ckpt["backbone_args"])
        if "attention_mask_mode" in ckpt:
            b_args["attention_mask_mode"] = _validate_attention_mask_mode(str(ckpt["attention_mask_mode"]))
        backbone = DreamsBackbone(backbone_args(b_args))
        use_inst = bool(ckpt.get("use_instrument_token", True))
        inst_vocab: int | None = None
        if use_inst:
            raw_iv = ckpt.get("instrument_vocab_size")
            if raw_iv is not None and int(raw_iv) > 0:
                inst_vocab = int(raw_iv)
            elif bool(ckpt.get("use_simulated_inst_token", False)):
                inst_vocab = int(VOCAB_SIZES_V31["instrument"])
            elif "spectrum_encoder.tokens.instrument.weight" in ckpt["state_dict"]:
                inst_vocab = int(ckpt["state_dict"]["spectrum_encoder.tokens.instrument.weight"].shape[0])
            else:
                inst_vocab = int(VOCAB_SIZES["instrument"])
        enc = SpectrumEncoder(
            backbone,
            tuple(ckpt.get("fourier_periods") or ()),
            ckpt.get("condition_mode", "tokens"),
            use_inst,
            instrument_vocab_size=inst_vocab,
        )
        if s_kind == "fingerprint":
            struct: nn.Module = FingerprintEncoder(out_dim=backbone.d_model)
        else:
            s_args = dict(ckpt.get("structure_encoder_args") or {})
            struct = HybridStructureEncoder(out_dim=backbone.d_model, **s_args)
        cfg = ckpt.get("config", {}) or {}
        top_ss = ckpt.get("strip_stereo")
        cfg_ss = cfg.get("strip_stereo")
        if top_ss is not None and cfg_ss is not None and bool(top_ss) != bool(cfg_ss):
            raise ValueError(f"{path}: conflicting strip_stereo metadata ({top_ss!r} vs config {cfg_ss!r})")
        strip_stereo = bool(top_ss) if top_ss is not None else bool(cfg_ss or False)
        model = cls(enc, struct, b_args, cfg.get("mixed_precision", True), strip_stereo=strip_stereo)
        state = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("temperature.")}
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return model, {k: v for k, v in ckpt.items() if k != "state_dict"}
