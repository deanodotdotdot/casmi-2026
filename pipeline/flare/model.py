"""FLARE: Bidirectional Peak-to-Atom MaxSim Late-Interaction Reranker.

Architecture:
1. Spectrum Peak-Token Encoder (`FlareSpectrumEncoder`):
   - Pretrained DreaMS backbone + ConditionTokens + FourierExtension initialized from
     `ranker_v2_mp50_35_15_clean/last.pt` (multi-polarity timsTOF warm start).
   - Projects ALL non-padded peak token states (rows 1..N_p where m/z > 0) to L2-normalized
     `d_int = 128` embeddings, plus precursor row 0 as L2-normalized global spectrum vector.
   - Computes strictly positive per-peak importance weights `w_p` initialized at exact
     normalized `sqrt(intensity)` with a zero-initialized learned softplus gate.
2. Molecule Atom-Token Encoder (`FlareMoleculeEncoder`):
   - Pretrained 5-layer Graphormer initialized from `s3_arm3.pt`'s `inten_root_module`
     (timsTOF-adapted fragmentation/intensity Graphormer), with canonical timsTOF conditioning
     folded into `atom_encoder.bias` for exact step-0 parity and 100% spectrum-independent
     molecule encoding.
   - Fast exact `CompactGraphAttnBias` reproduces `GraphAttnBias` bit-for-bit using compact
     `(bond_feats, path_edge_idx)` gather-accumulate (~50x lower memory & H2D bandwidth).
   - Projects ALL valid heavy-atom states (excluding virtual super-node) to L2-normalized
     `d_int = 128` embeddings, plus virtual super-node as L2-normalized global molecule vector.
3. Bidirectional Peak-to-Atom MaxSim Scorer (`FlareMaxSimScorer`):
   - `s_{P->A} = sum_{i in m_p} w_{p,i} max_{j in m_a} <p_i, a_j>`
   - `s_{A->P} = (1 / |m_a|) sum_{j in m_a} max_{i in m_p} <p_i, a_j>`
   - `s(P, A) = alpha * s_{P->A} + (1 - alpha) * s_{A->P} + gamma * <g_p, g_a>`
     with bounded learnable `alpha in (0, 1)` (init 0.5), bounded learnable `gamma in (0, max_gamma)`
     (default `max_gamma = 0.30`, init 0.10 to prevent collapse onto the global vector),
     and clamped learnable logit scale `exp(log_scale)` (init 20.0, clamped to `[1, 100]`).
   - Exact full-batch `B_s x B_m` scoring via chunked `torch.mm` in float32.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.flare._dreams import (
    ATTENTION_MASK_MODES,
    FeedForward,
    FourierFeatures,
    TransformerEncoder,
    _validate_attention_mask_mode,
)
from pipeline.glacier import _chem as glacier_chem
from pipeline.glacier._graphormer import GraphAttnBias, GraphormerGraphEncoder
from pipeline.isomer_rank.featurise import (
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    UNKNOWN_ID,
    VOCAB_SIZES,
    VOCAB_SIZES_V31,
    Batch,
)

CONDITION_MODES = ("additive", "tokens")
PROJ_KINDS = ("linear", "res_ln")
SOFTPLUS_ONE_BIAS = math.log(math.e - 1.0)  # softplus(SOFTPLUS_ONE_BIAS) == 1.0 exactly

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

DEFAULT_GRAPHORMER_ARGS: dict[str, Any] = {
    "num_atom_features": 89,
    "num_degree": 8,
    "num_edge_features": 30,
    "num_spatial": 1025,
    "num_edge_dis": 10,
    "edge_type": "multi_hop",
    "multi_hop_max_dist": 10,
    "num_encoder_layers": 5,
    "embedding_dim": 256,
    "ffn_embedding_dim": 1024,
    "num_attention_heads": 8,
    "dropout": 0.1,
    "attention_dropout": 0.1,
    "activation_dropout": 0.1,
}


def surrounding_dtype(x: torch.Tensor) -> torch.dtype:
    device_type = x.device.type
    return torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else x.dtype


def dreams_backbone_args(args: dict | None = None) -> SimpleNamespace:
    a = dict(DEFAULT_DREAMS_ARGS)
    a.update({k: v for k, v in (args or {}).items() if k in DEFAULT_DREAMS_ARGS})
    ns = SimpleNamespace(**a)
    ns.d_model = sum(d for d in [ns.d_fourier, ns.d_peak, ns.d_mz_token] if d)
    ns.d_graphormer_params = (
        (ns.d_fourier if ns.d_fourier else 1) if (ns.graphormer_mz_diffs and ns.graphormer_parametrized) else 0
    )
    if isinstance(ns.ff_fourier_d, str) and ns.ff_fourier_d.isdigit():
        ns.ff_fourier_d = int(ns.ff_fourier_d)
    return ns


class DreamsBackbone(nn.Module):
    """DreaMS spectrum transformer with SDPA-capable vendored layers."""

    def __init__(self, args: dict | SimpleNamespace | None = None):
        super().__init__()
        a = args if isinstance(args, SimpleNamespace) else dreams_backbone_args(args)
        for unsupported in ("charge_feature", "graphormer_parametrized", "vanilla_transformer", "d_mz_token"):
            if getattr(a, unsupported):
                raise NotImplementedError(f"{unsupported} is not supported")
        self.args = a
        self.d_model, self.n_layers, self.n_heads, self.max_mz = a.d_model, a.n_layers, a.n_heads, float(a.max_mz)
        self.graphormer = bool(a.graphormer_mz_diffs)
        self.fourier_enc = FourierFeatures(
            strategy=a.fourier_strategy,
            num_freqs=a.fourier_num_freqs,
            x_min=a.max_tbxic_stdev if not a.fourier_min_freq else a.fourier_min_freq,
            x_max=a.max_mz,
            trainable=a.fourier_trainable,
        )
        self.ff_fourier = FeedForward(
            in_dim=self.fourier_enc.num_features(),
            out_dim=a.d_fourier,
            dropout=a.dropout,
            depth=a.ff_fourier_depth,
            hidden_dim=a.ff_fourier_d,
            bias=not a.no_ffs_bias,
        )
        self.ff_peak = FeedForward(
            in_dim=2,
            hidden_dim=a.d_peak,
            out_dim=a.d_peak,
            depth=a.ff_peak_depth,
            dropout=a.dropout,
            bias=not a.no_ffs_bias,
        )
        self.transformer_encoder = TransformerEncoder(a)
        self.register_buffer("mz_scale", torch.tensor([self.max_mz, 1.0]), persistent=False)

    def padding_mask(self, spec: torch.Tensor) -> torch.Tensor:
        return spec[:, :, 0] == 0

    def front_end(self, spec: torch.Tensor, fourier: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = spec.float()
            peak_embs = self.ff_peak(spec / self.mz_scale)
            fourier = fourier.float()
            x = torch.cat([peak_embs, fourier], dim=-1)
            return x, (fourier.sum(-1) if self.graphormer else None)

    @staticmethod
    def attention_bias(sums: torch.Tensor | None) -> torch.Tensor | None:
        if sums is None:
            return None
        return (sums.unsqueeze(2) - sums.unsqueeze(1)).unsqueeze(-1)


class ConditionTokens(nn.Module):
    def __init__(self, d_model: int, use_instrument: bool = False, instrument_vocab_size: int | None = None):
        super().__init__()
        inst_vocab = int(VOCAB_SIZES["instrument"] if instrument_vocab_size is None else instrument_vocab_size)
        if use_instrument and inst_vocab <= 0:
            raise ValueError(f"instrument_vocab_size must be positive when use_instrument=True, got {inst_vocab}")
        self.adduct = nn.Embedding(VOCAB_SIZES["adduct"], d_model)
        self.instrument = nn.Embedding(inst_vocab, d_model) if use_instrument else None
        self.energy = nn.Embedding(VOCAB_SIZES["energy"], d_model)
        self.instrument_vocab_size = inst_vocab if use_instrument else 0
        self.n_tokens = 3 if use_instrument else 2
        for table in self.tables():
            nn.init.zeros_(table.weight)

    def tables(self) -> list[nn.Embedding]:
        return [t for t in (self.adduct, self.instrument, self.energy) if t is not None]

    @property
    def use_instrument(self) -> bool:
        return self.instrument is not None

    def forward(self, adduct: torch.Tensor, instrument: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        e = energy.to(self.energy.weight.dtype) @ self.energy.weight
        toks = [self.adduct(adduct)] + ([self.instrument(instrument)] if self.instrument is not None else []) + [e]
        return torch.stack(toks, dim=1)


class FourierExtension(nn.Module):
    def __init__(self, periods, out_dim: int, trainable: bool):
        super().__init__()
        self.b = nn.Parameter(torch.tensor([[1.0 / p for p in periods]], dtype=torch.float32), requires_grad=trainable)
        self.proj = nn.Linear(2 * len(periods), out_dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        x = (2 * torch.pi * mz) * self.b.to(mz.dtype)
        return self.proj(torch.cat((torch.cos(x), torch.sin(x)), dim=-1))


class ResidualLNProjection(nn.Module):
    """2-layer LayerNorm + GELU residual projection to prevent low-rank linear bottleneck collapse."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None, dropout: float = 0.05):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        h = int(hidden_dim or max(self.in_dim, self.out_dim))
        self.in_norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, h, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(h, self.out_dim, bias=False)
        self.skip = nn.Linear(self.in_dim, self.out_dim, bias=False)
        self.out_norm = nn.LayerNorm(self.out_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        res = self.fc2(self.drop(self.act(self.fc1(h))))
        return self.out_norm(self.skip(h) + res)


def make_token_projection(
    in_dim: int,
    out_dim: int,
    proj_kind: str = "linear",
    hidden_dim: int | None = None,
    dropout: float = 0.05,
) -> nn.Module:
    if proj_kind == "linear":
        return nn.Linear(in_dim, out_dim, bias=False)
    if proj_kind == "res_ln":
        return ResidualLNProjection(in_dim, out_dim, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"unknown proj_kind {proj_kind!r}; expected one of {PROJ_KINDS}")


class MoleculeConditioner(nn.Module):
    """Zero-initialized (adduct, collision_energy, instrument) Graphormer input-additive + output-FiLM conditioner.

    Step-0 warm-start guarantee:
      - `input_shift` is strictly 0.0 at step 0 (zero-init direct tables -> exact step-0 GLACIER parity AND
        non-zero gradients on step 1).
      - `output_film` returns `(delta_gamma=0.0, beta=0.0)` at step 0 (non-zero-init embeddings + SiLU MLP feeding
        a zero-init output linear -> exact identity `(1 + 0) * h + 0 = h` at step 0 AND non-zero gradients on step 1).
    """

    def __init__(
        self,
        d_atom: int,
        cond_dim: int = 128,
        use_instrument: bool = True,
        instrument_vocab_size: int | None = None,
    ):
        super().__init__()
        self.d_atom = int(d_atom)
        self.cond_dim = int(cond_dim)
        self.use_instrument = bool(use_instrument)
        inst_vocab = int(VOCAB_SIZES["instrument"] if instrument_vocab_size is None else instrument_vocab_size)
        if self.use_instrument and inst_vocab <= 0:
            raise ValueError(f"instrument_vocab_size must be positive when use_instrument=True, got {inst_vocab}")
        self.instrument_vocab_size = inst_vocab if self.use_instrument else 0

        self.in_adduct = nn.Embedding(VOCAB_SIZES["adduct"], self.d_atom)
        self.in_instrument = nn.Embedding(inst_vocab, self.d_atom) if self.use_instrument else None
        self.in_energy = nn.Embedding(VOCAB_SIZES["energy"], self.d_atom)
        nn.init.zeros_(self.in_adduct.weight)
        if self.in_instrument is not None:
            nn.init.zeros_(self.in_instrument.weight)
        nn.init.zeros_(self.in_energy.weight)

        self.out_adduct = nn.Embedding(VOCAB_SIZES["adduct"], self.cond_dim)
        self.out_instrument = nn.Embedding(inst_vocab, self.cond_dim) if self.use_instrument else None
        self.out_energy = nn.Embedding(VOCAB_SIZES["energy"], self.cond_dim)
        nn.init.normal_(self.out_adduct.weight, mean=0.0, std=0.02)
        if self.out_instrument is not None:
            nn.init.normal_(self.out_instrument.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_energy.weight, mean=0.0, std=0.02)
        self.out_mlp = nn.Sequential(
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.SiLU(),
        )
        self.out_film = nn.Linear(self.cond_dim, 2 * self.d_atom)
        nn.init.zeros_(self.out_film.weight)
        nn.init.zeros_(self.out_film.bias)

    def input_shift(self, adduct: torch.Tensor, instrument: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        e = energy.to(self.in_energy.weight.dtype) @ self.in_energy.weight
        s = self.in_adduct(adduct) + e
        if self.in_instrument is not None:
            s = s + self.in_instrument(instrument)
        return s

    def output_film(
        self, adduct: torch.Tensor, instrument: torch.Tensor, energy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = energy.to(self.out_energy.weight.dtype) @ self.out_energy.weight
        c = self.out_adduct(adduct) + e
        if self.out_instrument is not None:
            c = c + self.out_instrument(instrument)
        film = self.out_film(self.out_mlp(c))
        delta_gamma, beta = film.chunk(2, dim=-1)
        return delta_gamma, beta


class FlareSpectrumEncoder(nn.Module):
    """DreaMS peak-token encoder returning per-peak embeddings, learned importance weights, and global token."""

    def __init__(
        self,
        backbone: DreamsBackbone,
        d_int: int = 128,
        fourier_periods=(2000.0, 4000.0),
        condition_mode: str = "additive",
        use_instrument_token: bool = False,
        instrument_vocab_size: int | None = None,
        proj_kind: str = "linear",
        proj_dropout: float = 0.05,
    ):
        super().__init__()
        if condition_mode not in CONDITION_MODES:
            raise ValueError(condition_mode)
        if proj_kind not in PROJ_KINDS:
            raise ValueError(f"unknown proj_kind {proj_kind!r}; expected one of {PROJ_KINDS}")
        self.backbone = backbone
        self.condition_mode = condition_mode
        self.proj_kind = proj_kind
        self.proj_dropout = float(proj_dropout)
        self.d_model = backbone.d_model
        self.d_int = int(d_int)
        self.tokens = ConditionTokens(backbone.d_model, use_instrument_token, instrument_vocab_size=instrument_vocab_size)
        self.n_tokens = self.tokens.n_tokens
        self.fourier_ext = (
            FourierExtension(fourier_periods, backbone.ff_fourier.ff[0].out_features, backbone.fourier_enc.trainable)
            if fourier_periods
            else None
        )
        self.peak_proj = make_token_projection(backbone.d_model, self.d_int, proj_kind=proj_kind, dropout=proj_dropout)
        self.global_proj = make_token_projection(backbone.d_model, self.d_int, proj_kind=proj_kind, dropout=proj_dropout)
        self.peak_gate = nn.Linear(backbone.d_model, 1, bias=True)
        nn.init.zeros_(self.peak_gate.weight)
        nn.init.zeros_(self.peak_gate.bias)

        # Plain Python optimization flags (not part of state_dict)
        self.sparse_front_end = False
        self.ff_fourier_bf16 = False
        self._compiled: dict[str, Any] = {}
        self._compiled_meta: dict[str, dict[str, Any]] = {}

    def enable_compile(
        self,
        *,
        sample_args: tuple[Any, ...] | None = None,
        bit_exact: bool | None = None,
        max_tol: float | None = None,
        compiler: Any = None,
    ) -> dict[str, Any]:
        """Enable verified `torch.compile` on DreaMS transformer encoder (Finding #6: never bypasses verification)."""
        from pipeline.gpu_accel import maybe_compile_bit_exact, resolve_verify_tolerance

        eff_tol = resolve_verify_tolerance(bit_exact=bit_exact, max_tol=max_tol)
        cached_meta = self._compiled_meta.get("transformer")
        if "transformer" in self._compiled and cached_meta is not None:
            if cached_meta.get("verified") and float(cached_meta.get("max_tol", float("inf"))) <= eff_tol:
                return {"compiled": True, "reason": "cached", **cached_meta}
            # Stricter tolerance requested than cached compilation -> revalidate!
            self._compiled.pop("transformer", None)
            self._compiled_meta.pop("transformer", None)

        if sample_args is None:
            return {"compiled": False, "reason": "deferred_missing_calibration_sample", "max_tol": eff_tol}

        fn, info = maybe_compile_bit_exact(
            self.backbone.transformer_encoder,
            sample_args=sample_args,
            compile_model=True,
            bit_exact=bit_exact,
            max_tol=eff_tol,
            dynamic=True,
            compiler=compiler,
        )
        if info.get("compiled"):
            self._compiled["transformer"] = fn
            self._compiled_meta["transformer"] = {"verified": True, "max_tol": eff_tol, "max_abs_diff": info.get("max_abs_diff", 0.0)}
        return info

    def disable_compile(self) -> None:
        self._compiled.pop("transformer", None)
        self._compiled_meta.pop("transformer", None)

    def fourier_features(self, spec: torch.Tensor) -> torch.Tensor:
        ff = self.backbone.ff_fourier.ff
        if not self.sparse_front_end:
            mz = spec[..., [0]]
            h = ff[0](self.backbone.fourier_enc(mz))
            if self.fourier_ext is not None:
                h = h + self.fourier_ext(mz)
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
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = spec.float()
            x, sums = self.backbone.front_end(spec, self.fourier_features(spec))
        return x.to(surrounding_dtype(x)), sums

    def forward(self, batch: Batch) -> dict[str, torch.Tensor]:
        spec = batch.spec
        x, sums = self.front_end(spec)
        mask = self.backbone.padding_mask(spec)
        tok = self.tokens(batch.adduct, batch.instrument, batch.energy)
        if self.condition_mode == "tokens":
            b, n_tok = spec.shape[0], self.n_tokens
            x = torch.cat([x[:, :1], tok.to(x.dtype), x[:, 1:]], dim=1)
            mask = torch.cat(
                [mask[:, :1], torch.zeros(b, n_tok, dtype=torch.bool, device=mask.device), mask[:, 1:]], dim=1
            )
            bias = None
            if sums is not None:
                s = torch.cat(
                    [sums[:, :1], torch.zeros(b, n_tok, dtype=sums.dtype, device=sums.device), sums[:, 1:]], dim=1
                )
                bias = self.backbone.attention_bias(s)
                bias[:, 1 : 1 + n_tok, :, :] = 0
                bias[:, :, 1 : 1 + n_tok, :] = 0
            peak_offset = 1 + n_tok
        else:
            x = torch.cat([x[:, :1] + tok.sum(dim=1, keepdim=True).to(x.dtype), x[:, 1:]], dim=1)
            bias = self.backbone.attention_bias(sums)
            peak_offset = 1

        te = self._compiled.get("transformer")
        if te is None:
            te = self.backbone.transformer_encoder
        h = te(x, mask, bias)

        h_global = h[:, 0]
        h_peaks = h[:, peak_offset:]  # (B, N_p, d_model)
        peak_mask = spec[:, 1:, 0] > 0  # (B, N_p)
        intens = spec[:, 1:, 1].float().clamp(min=0.0)

        # Trim trailing columns that are padded for every spectrum in the batch (exact & permutation-invariant)
        col_any = peak_mask.any(dim=0)
        if col_any.any():
            last_col = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1
            h_peaks = h_peaks[:, :last_col]
            peak_mask = peak_mask[:, :last_col]
            intens = intens[:, :last_col]
        else:
            h_peaks = h_peaks[:, :1]
            peak_mask = peak_mask[:, :1]
            intens = intens[:, :1]

        peak_tok = F.normalize(self.peak_proj(h_peaks).float(), dim=-1, eps=1e-6)
        peak_tok = peak_tok * peak_mask.unsqueeze(-1).to(peak_tok.dtype)
        global_vec = F.normalize(self.global_proj(h_global).float(), dim=-1, eps=1e-6)

        # Learned positive gate initialized to 1.0 * sqrt(intensity)
        gate_raw = self.peak_gate(h_peaks).float().squeeze(-1)
        gate = F.softplus(gate_raw + SOFTPLUS_ONE_BIAS)
        w_prior = torch.sqrt(intens.clamp(min=1e-6))
        w_unnorm = (w_prior * gate) * peak_mask.float()
        w_denom = w_unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        peak_weights = w_unnorm / w_denom

        return {
            "peak_tokens": peak_tok,
            "peak_mask": peak_mask,
            "peak_weights": peak_weights,
            "global_vec": global_vec,
        }

    def pretrained_parameters(self) -> list[nn.Parameter]:
        params = list(self.backbone.parameters()) + list(self.tokens.parameters())
        if self.fourier_ext is not None:
            params += list(self.fourier_ext.parameters())
        seen: dict[int, nn.Parameter] = {}
        out: list[nn.Parameter] = []
        for p in params:
            if id(p) not in seen and p.requires_grad:
                seen[id(p)] = p
                out.append(p)
        return out

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.peak_proj.parameters()) + list(self.global_proj.parameters()) + list(self.peak_gate.parameters())

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(trainable)
        if not self.backbone.fourier_enc.trainable:
            self.backbone.fourier_enc.b.requires_grad_(False)
        for p in self.tokens.parameters():
            p.requires_grad_(trainable)
        if self.fourier_ext is not None:
            self.fourier_ext.proj.weight.requires_grad_(trainable)
            if not self.backbone.fourier_enc.trainable:
                self.fourier_ext.b.requires_grad_(False)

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
        if unfreeze_top_layers < 0 or unfreeze_top_layers >= n_layers:
            first_unfrozen = 0
        else:
            first_unfrozen = n_layers - int(unfreeze_top_layers)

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

    def init_from_ranker_checkpoint(self, path: str | Path, allow_missing_instrument: bool = True) -> dict[str, Any]:
        """Strictly initialize backbone + ConditionTokens + FourierExtension from a ranker_v2 / PairModel checkpoint."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"]
        prefix = "spectrum_encoder."
        sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not sub:
            raise ValueError(f"{path}: no spectrum_encoder.* tensors found")
        target_keys = (
            {f"backbone.{k}" for k in self.backbone.state_dict()}
            | {f"tokens.{k}" for k in self.tokens.state_dict()}
            | ({f"fourier_ext.{k}" for k in self.fourier_ext.state_dict()} if self.fourier_ext is not None else set())
        )
        missing_in_ckpt = sorted(target_keys - set(sub))
        unexpected_in_ckpt = sorted(set(sub) - target_keys)
        instrument_token_init = "disabled"
        if self.tokens.use_instrument:
            if "tokens.instrument.weight" in missing_in_ckpt and allow_missing_instrument:
                missing_in_ckpt.remove("tokens.instrument.weight")
                instrument_token_init = "zero_init"
            elif "tokens.instrument.weight" not in missing_in_ckpt:
                src_w = sub["tokens.instrument.weight"]
                assert self.tokens.instrument is not None
                dst_n, dst_d = self.tokens.instrument.weight.shape
                if src_w.shape[1] != dst_d:
                    raise ValueError(
                        f"ranker instrument token width mismatch: {tuple(src_w.shape)} vs {(dst_n, dst_d)}"
                    )
                if src_w.shape[0] == dst_n:
                    instrument_token_init = "loaded_from_ranker"
                elif src_w.shape[0] < dst_n:
                    ext_w = torch.zeros((dst_n, dst_d), dtype=src_w.dtype)
                    ext_w[: src_w.shape[0]] = src_w
                    sub["tokens.instrument.weight"] = ext_w
                    instrument_token_init = f"loaded_and_zero_extended_{src_w.shape[0]}_to_{dst_n}"
                else:
                    raise ValueError(
                        f"ranker instrument token vocab ({src_w.shape[0]}) exceeds target ({dst_n}); refusing truncation"
                    )
        if missing_in_ckpt or unexpected_in_ckpt:
            raise ValueError(
                f"ranker checkpoint mismatch: missing={missing_in_ckpt[:5]}, unexpected={unexpected_in_ckpt[:5]}"
            )
        missing, unexpected = self.load_state_dict(sub, strict=False)
        head_prefixes = ("peak_proj.", "global_proj.", "peak_gate.")
        allowed_missing = {"tokens.instrument.weight"} if instrument_token_init == "zero_init" else set()
        bad_missing = [
            m for m in missing if (m not in allowed_missing) and not m.startswith(head_prefixes)
        ]
        if unexpected or bad_missing:
            raise ValueError(f"FlareSpectrumEncoder load mismatch: missing={bad_missing}, unexpected={unexpected}")
        return {
            "loaded_tensors": len(sub),
            "source_path": str(path),
            "condition_mode": ckpt.get("condition_mode"),
            "fourier_periods": ckpt.get("fourier_periods"),
            "instrument_token_init": instrument_token_init,
        }


class CompactGraphAttnBias(GraphAttnBias):
    """Exact bit-for-bit GraphAttnBias supporting compact `(bond_feats, path_edge_idx)` gather-accumulate."""

    def forward(self, batched_data: dict[str, torch.Tensor]) -> torch.Tensor:
        if "path_edge_idx" not in batched_data:
            return super().forward(batched_data)

        attn_bias = batched_data["attn_bias"]
        spatial_pos = batched_data["spatial_pos"]
        x = batched_data["x"]
        bond_feats = batched_data["bond_feats"]  # (B, M_max, E)
        path_edge_idx = batched_data["path_edge_idx"]  # (B, N, N, D)

        n_graph, n_node = x.size()[:2]
        dtype = x.dtype
        graph_attn_bias = attn_bias.to(dtype).unsqueeze(1).repeat(1, self.num_heads, 1, 1)

        spatial_pos_bias = self.spatial_pos_encoder(spatial_pos).to(dtype).permute(0, 3, 1, 2)
        graph_attn_bias[:, :, 1:, 1:] = graph_attn_bias[:, :, 1:, 1:] + spatial_pos_bias

        t = self.graph_token_virtual_distance.weight.to(dtype).view(1, self.num_heads, 1)
        graph_attn_bias[:, :, 1:, 0] = graph_attn_bias[:, :, 1:, 0] + t
        graph_attn_bias[:, :, 0, :] = graph_attn_bias[:, :, 0, :] + t

        if self.edge_type == "multi_hop":
            spatial_pos_ = spatial_pos.clone()
            spatial_pos_[spatial_pos_ == 0] = 1
            spatial_pos_ = torch.where(spatial_pos_ > 1, spatial_pos_ - 1, spatial_pos_)
            if self.multi_hop_max_dist > 0:
                spatial_pos_ = spatial_pos_.clamp(0, self.multi_hop_max_dist)
                path_edge_idx = path_edge_idx[:, :, :, : self.multi_hop_max_dist]
            max_dist = path_edge_idx.size(-1)
            # 1. Project only the M_max unique bonds per molecule instead of N*N*D copies!
            edge_proj = self.edge_encoder(bond_feats.to(dtype))  # (B, M_max, H)
            w_dis = self.edge_dis_encoder.weight.to(dtype).reshape(-1, self.num_heads, self.num_heads)[:max_dist]
            # (B, D, M_max, H_out): pre-applied hop-distance projection for every bond
            hop_proj = torch.einsum("bmh,dhk->bdmk", edge_proj, w_dis)
            # 2. Gather and accumulate across hops without materializing (B, N, N, D, H)
            nn_flat = n_node * n_node
            pei_long = path_edge_idx.reshape(n_graph, nn_flat, max_dist).long()
            acc = torch.zeros((n_graph, nn_flat, self.num_heads), dtype=hop_proj.dtype, device=hop_proj.device)
            for d in range(max_dist):
                idx_d = pei_long[:, :, d].unsqueeze(-1).expand(-1, -1, self.num_heads)
                acc = acc + torch.gather(hop_proj[:, d], dim=1, index=idx_d)
            edge_bias = (
                acc.view(n_graph, n_node, n_node, self.num_heads)
                / spatial_pos_.to(acc.dtype).unsqueeze(-1)
            ).permute(0, 3, 1, 2)
        else:
            raise NotImplementedError(f"CompactGraphAttnBias only supports multi_hop, got {self.edge_type!r}")

        graph_attn_bias[:, :, 1:, 1:] = graph_attn_bias[:, :, 1:, 1:] + edge_bias.to(dtype)
        graph_attn_bias = graph_attn_bias + attn_bias.to(dtype).unsqueeze(1)
        return graph_attn_bias


class FlareMoleculeEncoder(nn.Module):
    """Graphormer atom-token encoder initialized from GLACIER, with optional (adduct, CE, instrument) conditioning."""

    def __init__(
        self,
        graphormer_args: dict[str, Any] | None = None,
        d_int: int = 128,
        *,
        proj_kind: str = "linear",
        proj_dropout: float = 0.05,
        condition_molecule: bool = False,
        mol_cond_dim: int = 128,
        use_instrument_token: bool = True,
        instrument_vocab_size: int | None = None,
    ):
        super().__init__()
        if proj_kind not in PROJ_KINDS:
            raise ValueError(f"unknown proj_kind {proj_kind!r}; expected one of {PROJ_KINDS}")
        gcfg = dict(DEFAULT_GRAPHORMER_ARGS)
        if graphormer_args:
            gcfg.update(graphormer_args)
        self.graphormer_args = gcfg
        self.d_atom = int(gcfg["embedding_dim"])
        self.d_int = int(d_int)
        self.proj_kind = proj_kind
        self.proj_dropout = float(proj_dropout)
        self.condition_molecule = bool(condition_molecule)
        self.mol_cond_dim = int(mol_cond_dim)
        self.graphormer = GraphormerGraphEncoder(**gcfg)
        # Swap graph_attn_bias to CompactGraphAttnBias (exact same parameter names & shapes)
        self.graphormer.graph_attn_bias = CompactGraphAttnBias(
            num_heads=gcfg["num_attention_heads"],
            num_atom_features=gcfg["num_atom_features"],
            num_edge_features=gcfg["num_edge_features"],
            num_spatial=gcfg["num_spatial"],
            num_edge_dis=gcfg["num_edge_dis"],
            edge_type=gcfg["edge_type"],
            multi_hop_max_dist=gcfg["multi_hop_max_dist"],
            hidden_dim=gcfg["embedding_dim"],
            n_layers=gcfg["num_encoder_layers"],
        )
        self.conditioner = (
            MoleculeConditioner(
                self.d_atom,
                cond_dim=self.mol_cond_dim,
                use_instrument=use_instrument_token,
                instrument_vocab_size=instrument_vocab_size,
            )
            if self.condition_molecule
            else None
        )
        self.atom_proj = make_token_projection(self.d_atom, self.d_int, proj_kind=proj_kind, dropout=proj_dropout)
        self.global_proj = make_token_projection(self.d_atom, self.d_int, proj_kind=proj_kind, dropout=proj_dropout)
        self._compiled: dict[str, Any] = {}
        self._compiled_meta: dict[str, dict[str, Any]] = {}

    def enable_compile(
        self,
        *,
        sample_args: tuple[Any, ...] | None = None,
        bit_exact: bool | None = None,
        max_tol: float | None = None,
        compiler: Any = None,
    ) -> dict[str, Any]:
        """Enable verified `torch.compile` on Graphormer encoder (Finding #6: never bypasses verification)."""
        from pipeline.gpu_accel import maybe_compile_bit_exact, resolve_verify_tolerance

        eff_tol = resolve_verify_tolerance(bit_exact=bit_exact, max_tol=max_tol)
        cached_meta = self._compiled_meta.get("graphormer")
        if "graphormer" in self._compiled and cached_meta is not None:
            if cached_meta.get("verified") and float(cached_meta.get("max_tol", float("inf"))) <= eff_tol:
                return {"compiled": True, "reason": "cached", **cached_meta}
            self._compiled.pop("graphormer", None)
            self._compiled_meta.pop("graphormer", None)

        if sample_args is None:
            return {"compiled": False, "reason": "deferred_missing_calibration_sample", "max_tol": eff_tol}

        fn, info = maybe_compile_bit_exact(
            self.graphormer,
            sample_args=sample_args,
            compile_model=True,
            bit_exact=bit_exact,
            max_tol=eff_tol,
            dynamic=True,
            compiler=compiler,
        )
        if info.get("compiled"):
            self._compiled["graphormer"] = fn
            self._compiled_meta["graphormer"] = {"verified": True, "max_tol": eff_tol, "max_abs_diff": info.get("max_abs_diff", 0.0)}
        return info

    def disable_compile(self) -> None:
        self._compiled.pop("graphormer", None)
        self._compiled_meta.pop("graphormer", None)

    def _resolve_conditions(
        self,
        graph_batch: dict[str, torch.Tensor],
        adduct: torch.Tensor | None,
        instrument: torch.Tensor | None,
        energy: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if adduct is None:
            adduct = graph_batch.get("adduct")
        if instrument is None:
            instrument = graph_batch.get("instrument")
        if energy is None:
            energy = graph_batch.get("energy")
        if adduct is None:
            adduct = torch.full((batch_size,), UNKNOWN_ID["adduct"], dtype=torch.long, device=device)
        if instrument is None:
            instrument = torch.full((batch_size,), UNKNOWN_ID["instrument"], dtype=torch.long, device=device)
        if energy is None:
            energy = torch.zeros((batch_size, N_ENERGY_BINS + 1), dtype=torch.float32, device=device)
            energy[:, ENERGY_UNKNOWN] = 1.0
        return adduct, instrument, energy

    def forward(
        self,
        graph_batch: dict[str, torch.Tensor],
        *,
        adduct: torch.Tensor | None = None,
        instrument: torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc = self._compiled.get("graphormer")
        if enc is None:
            enc = self.graphormer
        x_in = graph_batch["x"]
        dev_type = x_in.device.type
        target_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else torch.float32
        atom_mask = graph_batch["atom_mask"]  # (B, N_a) bool
        b_sz = atom_mask.shape[0]
        valid_root = torch.cat([torch.ones((b_sz, 1), dtype=torch.bool, device=atom_mask.device), atom_mask], dim=1)
        attn_bias = graph_batch.get("attn_bias")
        if attn_bias is None:
            valid_pair = valid_root[:, :, None] & valid_root[:, None, :]
            pad_bias = -1e4 if target_dtype == torch.float16 else -99999.0
            attn_bias = torch.where(
                valid_pair,
                torch.zeros((), dtype=target_dtype, device=atom_mask.device),
                torch.full((), pad_bias, dtype=target_dtype, device=atom_mask.device),
            )
        gb = {
            **graph_batch,
            "x": x_in.to(target_dtype),
            "degree": graph_batch["degree"].long(),
            "spatial_pos": graph_batch["spatial_pos"].long(),
            "attn_bias": attn_bias,
        }
        if self.conditioner is not None:
            ad, inst, en = self._resolve_conditions(graph_batch, adduct, instrument, energy, b_sz, atom_mask.device)
            token_embs = self.graphormer.graph_node_feature(gb)
            cond_in = self.conditioner.input_shift(ad, inst, en).to(token_embs.dtype)
            token_embs = token_embs + cond_in.unsqueeze(1) * valid_root.unsqueeze(-1).to(token_embs.dtype)
            inner_states, graph_rep = enc(gb, last_state_only=True, token_embeddings=token_embs)
            node_embs = inner_states[-1][1:].transpose(0, 1)  # (B, N_a, d_atom)
            delta_gamma, beta = self.conditioner.output_film(ad, inst, en)
            dg = delta_gamma.to(node_embs.dtype)
            bt = beta.to(node_embs.dtype)
            node_embs = (1.0 + dg.unsqueeze(1)) * node_embs + bt.unsqueeze(1)
            graph_rep = (1.0 + dg.to(graph_rep.dtype)) * graph_rep + bt.to(graph_rep.dtype)
        else:
            inner_states, graph_rep = enc(gb, last_state_only=True)
            # inner_states[-1] has shape (1 + N_a, B, d_atom): index 0 is virtual super-node, 1..N_a are heavy atoms
            node_embs = inner_states[-1][1:].transpose(0, 1)  # (B, N_a, d_atom)

        atom_tok = F.normalize(self.atom_proj(node_embs).float(), dim=-1, eps=1e-6)
        atom_tok = atom_tok * atom_mask.unsqueeze(-1).to(atom_tok.dtype)
        global_vec = F.normalize(self.global_proj(graph_rep).float(), dim=-1, eps=1e-6)
        return {
            "atom_tokens": atom_tok,
            "atom_mask": atom_mask,
            "global_vec": global_vec,
        }

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.graphormer.parameters() if p.requires_grad]

    def conditioner_parameters(self) -> list[nn.Parameter]:
        return list(self.conditioner.parameters()) if self.conditioner is not None else []

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.atom_proj.parameters()) + list(self.global_proj.parameters()) + self.conditioner_parameters()

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.graphormer.parameters():
            p.requires_grad_(trainable)

    def init_from_glacier_checkpoint(
        self,
        path: str | Path,
        source: str = "inten_root_module",
    ) -> dict[str, Any]:
        """Initialize Graphormer strictly from GLACIER `s3_arm3.pt`, folding canonical timsTOF conditioning into bias."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sd = ck["state_dict"]
        hp = ck["hyper_parameters"]
        node_feats = int(hp["node_feats"])
        if node_feats != int(self.graphormer_args["num_atom_features"]):
            raise ValueError(f"GLACIER node_feats={node_feats} != {self.graphormer_args['num_atom_features']}")

        if source == "inten_root_module" and any(k.startswith("inten_root_module.") for k in sd):
            prefix = "inten_root_module."
            has_is_timstof = True
        else:
            prefix = "root_module."
            has_is_timstof = False

        sub = {k[len(prefix):]: v.clone() for k, v in sd.items() if k.startswith(prefix)}
        if not sub:
            raise ValueError(f"{path}: no {prefix}* weights found")

        # Build canonical neutral-polarity timsTOF conditioning vector matching TrainableGLACIER._embed()
        ae_w = sub["graph_node_feature.atom_encoder.weight"]  # (256, 179 or 180)
        ae_b = sub["graph_node_feature.atom_encoder.bias"]  # (256,)
        parts: list[torch.Tensor] = []
        if "adduct_embedder" in sd:
            # Mean of canonical [M+H]+ (idx 0) and [M-H]- (idx 10) for balanced dual-polarity initialization
            ad_pos = sd["adduct_embedder"][glacier_chem.ion2onehot_pos["[M+H]+"]]
            ad_neg = sd["adduct_embedder"][glacier_chem.ion2onehot_pos["[M-H]-"]]
            parts.append(0.5 * (ad_pos + ad_neg))
        if "collision_embed_merged" in sd:
            parts.append(sd["collision_embed_merged"])
        if "instrument_embedder" in sd:
            parts.append(sd["instrument_embedder"][glacier_chem.instrument2onehot_pos["QTOF"]])
        if has_is_timstof:
            parts.append(torch.tensor([1.0], dtype=ae_w.dtype))
        cond_vec = torch.cat(parts, dim=0).to(ae_w.dtype)
        expected_in = node_feats + cond_vec.shape[0]
        if ae_w.shape[1] != expected_in:
            raise ValueError(f"atom_encoder in_features={ae_w.shape[1]} != expected {expected_in}")

        # Exact mathematical fold: W[:, :89] @ x + (W[:, 89:] @ cond_vec + b)
        sub["graph_node_feature.atom_encoder.weight"] = ae_w[:, :node_feats].contiguous()
        sub["graph_node_feature.atom_encoder.bias"] = (ae_b + ae_w[:, node_feats:] @ cond_vec).contiguous()

        self.graphormer.load_state_dict(sub, strict=True)
        return {
            "loaded_tensors": len(sub),
            "source_module": prefix.rstrip("."),
            "source_path": str(path),
            "folded_cond_dim": int(cond_vec.shape[0]),
        }


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class FlareMaxSimScorer(nn.Module):
    """Bidirectional Peak-to-Atom MaxSim + bounded global skip + clamped CLIP temperature."""

    def __init__(
        self,
        init_alpha: float = 0.5,
        init_gamma: float = 0.10,
        max_gamma: float = 0.30,
        init_scale: float = 20.0,
        min_scale: float = 1.0,
        max_scale: float = 100.0,
        chunk_m: int = 128,
    ):
        super().__init__()
        if not (0.0 < init_alpha < 1.0):
            raise ValueError(f"init_alpha must be in (0, 1), got {init_alpha}")
        if not (0.0 < init_gamma < max_gamma):
            raise ValueError(f"init_gamma must be in (0, {max_gamma}), got {init_gamma}")
        self.max_gamma = float(max_gamma)
        self.min_log_scale = math.log(float(min_scale))
        self.max_log_scale = math.log(float(max_scale))
        self.chunk_m = int(chunk_m)
        self.alpha_logit = nn.Parameter(torch.tensor(_logit(init_alpha), dtype=torch.float32))
        self.gamma_logit = nn.Parameter(torch.tensor(_logit(init_gamma / max_gamma), dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(math.log(float(init_scale)), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    @property
    def gamma(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit)

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.clamp(self.min_log_scale, self.max_log_scale).exp()

    @property
    def max_scale(self) -> float:
        return float(math.exp(self.max_log_scale))

    @property
    def min_scale(self) -> float:
        return float(math.exp(self.min_log_scale))

    def scale_ceiling_fraction(self) -> float:
        return float(self.scale.detach().item()) / max(self.max_scale, 1e-12)

    def is_near_scale_ceiling(self, threshold: float = 0.95) -> bool:
        return self.scale_ceiling_fraction() >= float(threshold)

    def scalar_values(self) -> dict[str, float]:
        sc = float(self.scale.detach().item())
        return {
            "alpha": float(self.alpha.detach().item()),
            "gamma": float(self.gamma.detach().item()),
            "scale": sc,
            "max_scale": self.max_scale,
            "scale_ceiling_frac": sc / max(self.max_scale, 1e-12),
            "temperature": float(1.0 / sc),
        }

    def score_all_pairs(
        self,
        peak_tokens: torch.Tensor,
        peak_mask: torch.Tensor,
        peak_weights: torch.Tensor,
        spec_global: torch.Tensor,
        atom_tokens: torch.Tensor,
        atom_mask: torch.Tensor,
        mol_global: torch.Tensor,
        chunk_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact `(B_s, B_m)` bidirectional MaxSim + global scores via chunked `torch.mm` (float32)."""
        bs, n_p, d = peak_tokens.shape
        bm, n_a, d_m = atom_tokens.shape
        if d != d_m:
            raise ValueError(f"token dim mismatch: {d} != {d_m}")

        # Always compute MaxSim dot products in float32 for cosine accuracy (no bf16 quantization of isomer gaps)
        p_f = peak_tokens.float()
        w_p = (peak_weights.float() * peak_mask.float())  # (B_s, N_p)
        a_f = atom_tokens.float()
        g_p = spec_global.float()
        g_a = mol_global.float()

        has_peaks = peak_mask.any(dim=1).float()  # (B_s,)
        atom_counts = atom_mask.sum(dim=1).float().clamp(min=1.0)  # (B_m,)
        has_atoms = atom_mask.any(dim=1).float()  # (B_m,)

        cm = int(chunk_m or self.chunk_m)
        if cm <= 0:
            cm = bm
        p_flat = p_f.reshape(bs * n_p, d)

        p2a_chunks: list[torch.Tensor] = []
        a2p_chunks: list[torch.Tensor] = []
        for m0 in range(0, bm, cm):
            m1 = min(m0 + cm, bm)
            mb = m1 - m0
            a_blk = a_f[m0:m1]  # (mb, N_a, d)
            ma_blk = atom_mask[m0:m1]  # (mb, N_a)
            # Single GEMM for ALL (bs*n_p) x (mb*n_a) peak-atom pairs!
            sim = torch.mm(p_flat, a_blk.reshape(mb * n_a, d).T).view(bs, n_p, mb, n_a)

            # Peak -> Atom MaxSim: mask invalid atoms to -2.0 (< -1.0 min cosine, zero NaN grad risk)
            p2a_max = sim.masked_fill(~ma_blk[None, None, :, :], -2.0).max(dim=-1).values  # (bs, n_p, mb)
            s_p2a = torch.einsum("bp,bpm->bm", w_p, p2a_max) * has_atoms[None, m0:m1]

            # Atom -> Peak MaxSim: mask invalid peaks to -2.0 before max over peaks
            a2p_max = sim.masked_fill(~peak_mask[:, :, None, None], -2.0).max(dim=1).values  # (bs, mb, n_a)
            s_a2p = (
                (a2p_max * ma_blk[None, :, :].float()).sum(dim=-1) / atom_counts[None, m0:m1]
            ) * has_peaks[:, None]

            p2a_chunks.append(s_p2a)
            a2p_chunks.append(s_a2p)

        p2a = p2a_chunks[0] if len(p2a_chunks) == 1 else torch.cat(p2a_chunks, dim=1)
        a2p = a2p_chunks[0] if len(a2p_chunks) == 1 else torch.cat(a2p_chunks, dim=1)
        glob = torch.mm(g_p, g_a.T)

        alpha = self.alpha
        gamma = self.gamma
        maxsim = alpha * p2a + (1.0 - alpha) * a2p
        score = maxsim + gamma * glob
        return {
            "score": score,
            "maxsim": maxsim,
            "p2a": p2a,
            "a2p": a2p,
            "global": glob,
        }


def score_candidates(
    spec_tokens: torch.Tensor,
    spec_mask: torch.Tensor,
    spec_weights: torch.Tensor,
    spec_global: torch.Tensor,
    atom_tokens: torch.Tensor,
    atom_mask: torch.Tensor,
    atom_global: torch.Tensor,
    alpha: float | torch.Tensor = 0.5,
    gamma: float | torch.Tensor = 0.1,
) -> dict[str, torch.Tensor]:
    """Fast inference helper scoring query spectra against candidate molecules.

    Supports two shapes cleanly (for Kaggle T4x2 top-100 reranking & local dev evaluation):
      1. 1-to-K (or S-to-K for a molecule's S query spectra against its K candidates):
         `spec_tokens: (S, N_p, d)`, `atom_tokens: (K, N_a, d)` -> outputs shape `(S, K)`.
         (If `spec_tokens` is 2D `(N_p, d)`, squeezes output to `(K,)`.)
      2. Batched B-to-K:
         `spec_tokens: (B, N_p, d)`, `atom_tokens: (B, K, N_a, d)` -> outputs shape `(B, K)`.
    """
    squeeze_s = False
    if spec_tokens.ndim == 2:
        squeeze_s = True
        spec_tokens = spec_tokens.unsqueeze(0)
        spec_mask = spec_mask.unsqueeze(0)
        spec_weights = spec_weights.unsqueeze(0)
        spec_global = spec_global.unsqueeze(0)

    p_f = spec_tokens.float()
    w_p = spec_weights.float() * spec_mask.float()
    has_peaks = spec_mask.any(dim=-1).float()
    g_p = spec_global.float()

    if atom_tokens.ndim == 3:
        # S spectra vs K candidates (chunked over K when S*N_p*K*N_a is large to bound T4 VRAM)
        s_n, n_p, d = p_f.shape
        k_n, n_a, _ = atom_tokens.shape
        a_f = atom_tokens.float()
        g_a = atom_global.float()
        has_atoms = atom_mask.any(dim=-1).float()
        atom_counts = atom_mask.sum(dim=-1).float().clamp(min=1.0)

        p_flat = p_f.reshape(s_n * n_p, d)
        max_sim_elems = 8_000_000  # ~32 MB fp32 cap per similarity block
        per_cand = max(1, s_n * n_p * max(n_a, 1))
        chunk_k = max(1, min(k_n, max_sim_elems // per_cand)) if k_n > 0 else 1
        if chunk_k >= k_n:
            sim = torch.mm(p_flat, a_f.reshape(k_n * n_a, d).T).view(s_n, n_p, k_n, n_a)
            p2a_max = sim.masked_fill(~atom_mask[None, None, :, :], -2.0).max(dim=-1).values
            p2a = torch.einsum("sp,spk->sk", w_p, p2a_max) * has_atoms[None, :]
            a2p_max = sim.masked_fill(~spec_mask[:, :, None, None], -2.0).max(dim=1).values
            a2p = ((a2p_max * atom_mask[None, :, :].float()).sum(dim=-1) / atom_counts[None, :]) * has_peaks[:, None]
        else:
            p2a_parts: list[torch.Tensor] = []
            a2p_parts: list[torch.Tensor] = []
            for k0 in range(0, k_n, chunk_k):
                k1 = min(k0 + chunk_k, k_n)
                kb = k1 - k0
                a_blk = a_f[k0:k1]
                ma_blk = atom_mask[k0:k1]
                sim = torch.mm(p_flat, a_blk.reshape(kb * n_a, d).T).view(s_n, n_p, kb, n_a)
                p2a_max = sim.masked_fill(~ma_blk[None, None, :, :], -2.0).max(dim=-1).values
                p2a_parts.append(torch.einsum("sp,spk->sk", w_p, p2a_max) * has_atoms[None, k0:k1])
                a2p_max = sim.masked_fill(~spec_mask[:, :, None, None], -2.0).max(dim=1).values
                a2p_parts.append(
                    ((a2p_max * ma_blk[None, :, :].float()).sum(dim=-1) / atom_counts[None, k0:k1]) * has_peaks[:, None]
                )
            p2a = torch.cat(p2a_parts, dim=1)
            a2p = torch.cat(a2p_parts, dim=1)
        glob = torch.mm(g_p, g_a.T)
    elif atom_tokens.ndim == 4:
        # Batched (B, N_p, d) vs (B, K, N_a, d)
        a_f = atom_tokens.float()
        g_a = atom_global.float()
        has_atoms = atom_mask.any(dim=-1).float()  # (B, K)
        atom_counts = atom_mask.sum(dim=-1).float().clamp(min=1.0)  # (B, K)

        sim = torch.einsum("bpd,bkad->bpka", p_f, a_f)
        p2a_max = sim.masked_fill(~atom_mask[:, None, :, :], -2.0).max(dim=-1).values  # (B, N_p, K)
        p2a = torch.einsum("bp,bpk->bk", w_p, p2a_max) * has_atoms
        a2p_max = sim.masked_fill(~spec_mask[:, :, None, None], -2.0).max(dim=1).values  # (B, K, N_a)
        a2p = ((a2p_max * atom_mask.float()).sum(dim=-1) / atom_counts) * has_peaks[:, None]
        glob = torch.einsum("bd,bkd->bk", g_p, g_a)
    else:
        raise ValueError(f"atom_tokens must be 3D (K, N_a, d) or 4D (B, K, N_a, d), got shape {tuple(atom_tokens.shape)}")

    maxsim = alpha * p2a + (1.0 - alpha) * a2p
    score = maxsim + gamma * glob
    out = {"score": score, "maxsim": maxsim, "p2a": p2a, "a2p": a2p, "global": glob}
    if squeeze_s:
        out = {k: v.squeeze(0) for k, v in out.items()}
    return out


class FlareMaxSimModel(nn.Module):
    """Complete FLARE Bidirectional Peak-to-Atom MaxSim Late-Interaction Reranker."""

    def __init__(
        self,
        spec_encoder: FlareSpectrumEncoder,
        mol_encoder: FlareMoleculeEncoder,
        scorer: FlareMaxSimScorer,
        dreams_args: dict[str, Any],
        graphormer_args: dict[str, Any],
        mixed_precision: bool = True,
        *,
        strip_stereo: bool = False,
    ):
        super().__init__()
        self.spec_encoder = spec_encoder
        self.mol_encoder = mol_encoder
        self.scorer = scorer
        self.dreams_args = dict(dreams_args)
        self.graphormer_args = dict(graphormer_args)
        self.mixed_precision = bool(mixed_precision)
        self.strip_stereo = bool(strip_stereo)

    @property
    def is_molecule_conditioned(self) -> bool:
        return self.mol_encoder.conditioner is not None

    @property
    def attention_mask_mode(self) -> str:
        return self.spec_encoder.backbone.transformer_encoder.attention_mask_mode

    @property
    def instrument_vocab_size(self) -> int:
        if self.spec_encoder.tokens.use_instrument:
            return int(self.spec_encoder.tokens.instrument_vocab_size)
        if self.mol_encoder.conditioner is not None and self.mol_encoder.conditioner.use_instrument:
            return int(self.mol_encoder.conditioner.instrument_vocab_size)
        return 0

    @property
    def use_simulated_inst_token(self) -> bool:
        return bool(self.instrument_vocab_size >= VOCAB_SIZES_V31["instrument"])

    @classmethod
    def build(
        cls,
        d_int: int = 128,
        dreams_args: dict[str, Any] | None = None,
        graphormer_args: dict[str, Any] | None = None,
        fourier_periods=(2000.0, 4000.0),
        condition_mode: str = "additive",
        use_instrument_token: bool = False,
        use_simulated_inst_token: bool = False,
        instrument_vocab_size: int | None = None,
        strip_stereo: bool = False,
        attention_mask_mode: str | None = None,
        proj_kind: str = "linear",
        proj_dropout: float = 0.05,
        condition_molecule: bool = False,
        mol_cond_dim: int = 128,
        init_alpha: float = 0.5,
        init_gamma: float = 0.10,
        max_gamma: float = 0.30,
        init_scale: float = 20.0,
        min_scale: float = 1.0,
        max_scale: float = 100.0,
        mixed_precision: bool = True,
        chunk_m: int = 128,
    ) -> "FlareMaxSimModel":
        d_args_in = dict(dreams_args or {})
        if attention_mask_mode is not None:
            d_args_in["attention_mask_mode"] = _validate_attention_mask_mode(attention_mask_mode)
        d_ns = dreams_backbone_args(d_args_in)
        backbone = DreamsBackbone(d_ns)
        if instrument_vocab_size is not None:
            eff_inst_vocab: int | None = int(instrument_vocab_size)
        elif use_simulated_inst_token:
            eff_inst_vocab = int(VOCAB_SIZES_V31["instrument"])
        else:
            eff_inst_vocab = int(VOCAB_SIZES["instrument"])
        spec_enc = FlareSpectrumEncoder(
            backbone=backbone,
            d_int=d_int,
            fourier_periods=tuple(fourier_periods),
            condition_mode=condition_mode,
            use_instrument_token=use_instrument_token,
            instrument_vocab_size=eff_inst_vocab,
            proj_kind=proj_kind,
            proj_dropout=proj_dropout,
        )
        mol_enc = FlareMoleculeEncoder(
            graphormer_args=graphormer_args,
            d_int=d_int,
            proj_kind=proj_kind,
            proj_dropout=proj_dropout,
            condition_molecule=condition_molecule,
            mol_cond_dim=mol_cond_dim,
            use_instrument_token=use_instrument_token,
            instrument_vocab_size=eff_inst_vocab,
        )
        scorer = FlareMaxSimScorer(
            init_alpha=init_alpha,
            init_gamma=init_gamma,
            max_gamma=max_gamma,
            init_scale=init_scale,
            min_scale=min_scale,
            max_scale=max_scale,
            chunk_m=chunk_m,
        )
        return cls(
            spec_encoder=spec_enc,
            mol_encoder=mol_enc,
            scorer=scorer,
            dreams_args={k: v for k, v in vars(d_ns).items()},
            graphormer_args=mol_enc.graphormer_args,
            mixed_precision=mixed_precision,
            strip_stereo=strip_stereo,
        )

    @classmethod
    def from_pretrained(
        cls,
        ranker_ckpt: str | Path,
        glacier_ckpt: str | Path,
        d_int: int = 128,
        init_alpha: float = 0.5,
        init_gamma: float = 0.10,
        max_gamma: float = 0.30,
        init_scale: float = 20.0,
        min_scale: float = 1.0,
        max_scale: float = 100.0,
        mixed_precision: bool = True,
        chunk_m: int = 128,
        glacier_source: str = "inten_root_module",
        attention_mask_mode: str | None = None,
        use_instrument_token: bool | None = None,
        use_simulated_inst_token: bool = False,
        instrument_vocab_size: int | None = None,
        strip_stereo: bool = False,
        proj_kind: str = "linear",
        proj_dropout: float = 0.05,
        condition_molecule: bool = False,
        mol_cond_dim: int = 128,
    ) -> tuple["FlareMaxSimModel", dict[str, Any]]:
        r_meta = torch.load(ranker_ckpt, map_location="cpu", weights_only=True)
        g_meta = torch.load(glacier_ckpt, map_location="cpu", weights_only=True)
        g_hp = g_meta["hyper_parameters"]
        graphormer_args = {
            "num_atom_features": int(g_hp["node_feats"]),
            "num_degree": 8,
            "num_edge_features": int(g_hp["edge_feats"]),
            "num_spatial": 1025,
            "num_edge_dis": int(g_hp["num_edge_dis"]),
            "edge_type": "multi_hop",
            "multi_hop_max_dist": int(g_hp["multi_hop_max_dist"]),
            "num_encoder_layers": int(g_hp["graphormer_layers"]),
            "embedding_dim": int(g_hp["hidden_size"]),
            "ffn_embedding_dim": 4 * int(g_hp["hidden_size"]),
            "num_attention_heads": 8,
            "dropout": float(g_hp.get("graphormer_dropout", 0.1)),
            "attention_dropout": float(g_hp.get("graphormer_dropout", 0.1)),
            "activation_dropout": float(g_hp.get("graphormer_dropout", 0.1)),
        }
        use_inst = bool(r_meta.get("use_instrument_token", False)) if use_instrument_token is None else bool(use_instrument_token)
        attn_mode = (
            str(r_meta.get("attention_mask_mode") or r_meta.get("backbone_args", {}).get("attention_mask_mode", "legacy_query"))
            if attention_mask_mode is None
            else str(attention_mask_mode)
        )
        model = cls.build(
            d_int=d_int,
            dreams_args=r_meta["backbone_args"],
            graphormer_args=graphormer_args,
            fourier_periods=tuple(r_meta.get("fourier_periods") or ()),
            condition_mode=str(r_meta.get("condition_mode", "additive")),
            use_instrument_token=use_inst,
            use_simulated_inst_token=bool(use_simulated_inst_token),
            instrument_vocab_size=instrument_vocab_size,
            strip_stereo=bool(strip_stereo),
            attention_mask_mode=attn_mode,
            proj_kind=proj_kind,
            proj_dropout=proj_dropout,
            condition_molecule=condition_molecule,
            mol_cond_dim=mol_cond_dim,
            init_alpha=init_alpha,
            init_gamma=init_gamma,
            max_gamma=max_gamma,
            init_scale=init_scale,
            min_scale=min_scale,
            max_scale=max_scale,
            mixed_precision=mixed_precision,
            chunk_m=chunk_m,
        )
        r_info = model.spec_encoder.init_from_ranker_checkpoint(ranker_ckpt, allow_missing_instrument=True)
        g_info = model.mol_encoder.init_from_glacier_checkpoint(glacier_ckpt, source=glacier_source)
        return model, {"ranker_init": r_info, "glacier_init": g_info}

    def configure_fast_path(
        self,
        *,
        sparse_front_end: bool = True,
        ff_fourier_bf16: bool = True,
        use_sdpa: bool = True,
        compile_dreams: bool = False,
        compile_graphormer: bool = False,
    ) -> None:
        self.spec_encoder.sparse_front_end = bool(sparse_front_end)
        self.spec_encoder.ff_fourier_bf16 = bool(ff_fourier_bf16)
        self.spec_encoder.backbone.transformer_encoder.set_sdpa(bool(use_sdpa), align_bias=False)
        if compile_dreams:
            self.spec_encoder.enable_compile()
        else:
            self.spec_encoder.disable_compile()
        if compile_graphormer:
            self.mol_encoder.enable_compile()
        else:
            self.mol_encoder.disable_compile()

    def autocast(self, device: str | torch.device) -> torch.autocast:
        from pipeline.amp_utils import amp_context

        return amp_context(device, use_amp=bool(self.mixed_precision))

    def encode_spectra(self, batch: Batch) -> dict[str, torch.Tensor]:
        return self.spec_encoder(batch)

    def encode_molecules(
        self,
        graph_batch: dict[str, torch.Tensor],
        *,
        adduct: torch.Tensor | None = None,
        instrument: torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.mol_encoder(graph_batch, adduct=adduct, instrument=instrument, energy=energy)

    def score_all_pairs(
        self,
        spec_out: dict[str, torch.Tensor],
        mol_out: dict[str, torch.Tensor],
        chunk_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.scorer.score_all_pairs(
            spec_out["peak_tokens"],
            spec_out["peak_mask"],
            spec_out["peak_weights"],
            spec_out["global_vec"],
            mol_out["atom_tokens"],
            mol_out["atom_mask"],
            mol_out["global_vec"],
            chunk_m=chunk_m,
        )

    def score_candidates(
        self,
        spec_out: dict[str, torch.Tensor],
        mol_out: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return score_candidates(
            spec_out["peak_tokens"],
            spec_out["peak_mask"],
            spec_out["peak_weights"],
            spec_out["global_vec"],
            mol_out["atom_tokens"],
            mol_out["atom_mask"],
            mol_out["global_vec"],
            alpha=self.scorer.alpha,
            gamma=self.scorer.gamma,
        )

    def contrastive_loss(
        self,
        spec_out: dict[str, torch.Tensor],
        pos_mol_out: dict[str, torch.Tensor],
        neg_mol_out: dict[str, torch.Tensor] | None = None,
        aux_maxsim_weight: float = 0.2,
        return_per_sample: bool = False,
        *,
        spec_cond_sig: torch.Tensor | None = None,
        neg_owner_idx: torch.Tensor | None = None,
        mask_mismatched_conditions: bool = False,
        min_same_cond_negs: int = 1,
        hard_isomer_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Symmetric InfoNCE on combined score (+ optional auxiliary MaxSim-only InfoNCE and
        shortcut-proof exact-condition masking + per-positive hard-isomer InfoNCE).

        When `mask_mismatched_conditions=True` and `spec_cond_sig` is provided, mismatched-condition
        negatives are masked UNCONDITIONALLY (never falling back to unmasked cross-condition negatives,
        which would allow `MoleculeConditioner` to match `ConditionTokens` instead of chemistry).
        Rows with fewer than `max(1, min_same_cond_negs)` same-condition negatives are cleanly excluded
        from that direction's mean (zero NaNs, zero dilution).
        """
        b = spec_out["global_vec"].shape[0]
        dev = spec_out["global_vec"].device
        target = torch.arange(b, device=dev)
        scale = self.scorer.scale

        pos_scores = self.score_all_pairs(spec_out, pos_mol_out)
        logits_pos = scale * pos_scores["score"]
        logits_ms_pos = scale * pos_scores["maxsim"]

        has_negs = neg_mol_out is not None and neg_mol_out["global_vec"].shape[0] > 0
        if has_negs:
            neg_scores = self.score_all_pairs(spec_out, neg_mol_out)
            logits_neg = scale * neg_scores["score"]
            logits_ms_neg = scale * neg_scores["maxsim"]
            s2m = torch.cat([logits_pos, logits_neg], dim=1)
            s2m_ms = torch.cat([logits_ms_pos, logits_ms_neg], dim=1)
        else:
            logits_neg = None
            s2m = logits_pos
            s2m_ms = logits_ms_pos

        m2s = logits_pos.T
        m2s_ms = logits_ms_pos.T

        valid_s2m = torch.ones(b, dtype=torch.bool, device=dev)
        valid_m2s = torch.ones(b, dtype=torch.bool, device=dev)
        if mask_mismatched_conditions and spec_cond_sig is not None:
            min_req = max(1, int(min_same_cond_negs))
            sig = spec_cond_sig.to(dev)
            if has_negs and neg_owner_idx is not None:
                neg_sig = sig[neg_owner_idx.to(dev)]
                col_sig = torch.cat([sig, neg_sig], dim=0)
            elif has_negs:
                # Unknown negative condition cannot be assumed to match any query condition
                col_sig = torch.cat([sig, torch.full((logits_neg.shape[1],), -1, dtype=sig.dtype, device=dev)], dim=0)
            else:
                col_sig = sig
            same_s2m = sig[:, None] == col_sig[None, :]
            same_s2m[target, target] = True
            valid_s2m = (same_s2m.sum(dim=1) - 1) >= min_req
            drop_s2m = ~same_s2m
            if bool(drop_s2m.any()):
                s2m = s2m.masked_fill(drop_s2m, float("-inf"))
                s2m_ms = s2m_ms.masked_fill(drop_s2m, float("-inf"))

            same_m2s = sig[:, None] == sig[None, :]
            same_m2s[target, target] = True
            valid_m2s = (same_m2s.sum(dim=1) - 1) >= min_req
            drop_m2s = ~same_m2s
            if bool(drop_m2s.any()):
                m2s = m2s.masked_fill(drop_m2s, float("-inf"))
                m2s_ms = m2s_ms.masked_fill(drop_m2s, float("-inf"))

        def _masked_ce(logits: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            per = F.cross_entropy(logits, target, reduction="none")
            if bool(valid.all()):
                return per.mean(), per
            if bool(valid.any()):
                mean_v = per[valid].mean()
                per_out = torch.where(valid, per, torch.zeros_like(per))
                return mean_v, per_out
            zero = logits.new_zeros(()) + 0.0 * logits_pos.sum()
            return zero, torch.zeros_like(per)

        loss_s2m, per_s2m = _masked_ce(s2m, valid_s2m)
        loss_m2s, _ = _masked_ce(m2s, valid_m2s)
        has_v_s2m = bool(valid_s2m.any())
        has_v_m2s = bool(valid_m2s.any())
        if has_v_s2m and has_v_m2s:
            loss_main = 0.5 * (loss_s2m + loss_m2s)
        elif has_v_s2m:
            loss_main = loss_s2m
        elif has_v_m2s:
            loss_main = loss_m2s
        else:
            loss_main = 0.5 * (loss_s2m + loss_m2s)

        if aux_maxsim_weight > 0.0:
            l_ms_s2m, _ = _masked_ce(s2m_ms, valid_s2m)
            l_ms_m2s, _ = _masked_ce(m2s_ms, valid_m2s)
            if has_v_s2m and has_v_m2s:
                loss_ms = 0.5 * (l_ms_s2m + l_ms_m2s)
            elif has_v_s2m:
                loss_ms = l_ms_s2m
            elif has_v_m2s:
                loss_ms = l_ms_m2s
            else:
                loss_ms = 0.5 * (l_ms_s2m + l_ms_m2s)
            loss = loss_main + float(aux_maxsim_weight) * loss_ms
        else:
            loss_ms = loss_main.detach()
            loss = loss_main

        loss_hard = None
        if hard_isomer_weight > 0.0 and has_negs and neg_owner_idx is not None and logits_neg is not None:
            owner = neg_owner_idx.to(dev)
            own_mask = owner[None, :] == target[:, None]  # (B, M)
            has_own = own_mask.any(dim=1)
            if bool(has_own.any()):
                pos_diag = logits_pos.diagonal().unsqueeze(1)  # (B, 1)
                neg_own_logits = logits_neg.masked_fill(~own_mask, float("-inf"))  # (B, M)
                iso_logits = torch.cat([pos_diag, neg_own_logits], dim=1)[has_own]
                iso_target = torch.zeros(iso_logits.shape[0], dtype=torch.long, device=dev)
                loss_hard = F.cross_entropy(iso_logits, iso_target)
                loss = loss + float(hard_isomer_weight) * loss_hard

        metrics: dict[str, Any] = {
            "loss_main": float(loss_main.detach().item()),
            "loss_maxsim": float(loss_ms.detach().item()),
            "frac_valid_s2m": float(valid_s2m.float().mean().item()),
            "frac_valid_m2s": float(valid_m2s.float().mean().item()),
        }
        if loss_hard is not None:
            metrics["loss_hard_isomer"] = float(loss_hard.detach().item())
        if return_per_sample:
            metrics["loss_s2m"] = float(loss_s2m.detach().item())
            metrics["loss_m2s"] = float(loss_m2s.detach().item())
            metrics["per_sample_s2m"] = per_s2m.detach().float()
            metrics["valid_s2m"] = valid_s2m.detach()
        return loss, metrics

    def save(self, path: str | Path, config: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu() for k, v in self.state_dict().items()}
        attn_mode = self.attention_mask_mode
        proj_kind = self.spec_encoder.proj_kind
        cond_mol = self.is_molecule_conditioned
        is_v3 = (
            (attn_mode != "legacy_query")
            or (proj_kind != "linear")
            or cond_mol
            or self.strip_stereo
            or self.use_simulated_inst_token
        )
        dreams_args_out = dict(self.dreams_args)
        dreams_args_out["attention_mask_mode"] = attn_mode
        payload = {
            "checkpoint_kind": "flare_maxsim_v3" if is_v3 else "flare_maxsim_v1",
            "d_int": self.spec_encoder.d_int,
            "dreams_args": dreams_args_out,
            "graphormer_args": self.graphormer_args,
            "condition_mode": self.spec_encoder.condition_mode,
            "use_instrument_token": self.spec_encoder.tokens.use_instrument,
            "instrument_vocab_size": int(self.instrument_vocab_size),
            "use_simulated_inst_token": bool(self.use_simulated_inst_token),
            "strip_stereo": bool(self.strip_stereo),
            "attention_mask_mode": attn_mode,
            "proj_kind": proj_kind,
            "proj_dropout": self.spec_encoder.proj_dropout,
            "condition_molecule": cond_mol,
            "mol_cond_dim": self.mol_encoder.mol_cond_dim,
            "fourier_periods": (
                [float(1.0 / b) for b in self.spec_encoder.fourier_ext.b[0].tolist()]
                if self.spec_encoder.fourier_ext is not None
                else []
            ),
            "max_gamma": self.scorer.max_gamma,
            "min_scale": math.exp(self.scorer.min_log_scale),
            "max_scale": math.exp(self.scorer.max_log_scale),
            "mixed_precision": self.mixed_precision,
            "intensity_transform": (config or {}).get("intensity_transform", "linear"),
            "config": config or {},
            "extra": extra or {},
            "state_dict": sd,
        }
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> tuple["FlareMaxSimModel", dict[str, Any]]:
        """Strictly load a FLARE v1/v2/v3/v3.1 checkpoint with `weights_only=True` and `strict=True` in eval mode."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("checkpoint_kind") not in ("flare_maxsim_v1", "flare_maxsim_v3"):
            raise ValueError(f"{path}: unexpected checkpoint_kind {ckpt.get('checkpoint_kind')!r}")
        dreams_args = dict(ckpt["dreams_args"])
        attn_mode = str(ckpt.get("attention_mask_mode") or dreams_args.get("attention_mask_mode", "legacy_query"))
        use_inst = bool(ckpt.get("use_instrument_token", False))
        sd = ckpt["state_dict"]
        inst_vocab: int | None = None
        if use_inst:
            raw_iv = ckpt.get("instrument_vocab_size")
            if raw_iv is not None and int(raw_iv) > 0:
                inst_vocab = int(raw_iv)
            elif bool(ckpt.get("use_simulated_inst_token", False)):
                inst_vocab = int(VOCAB_SIZES_V31["instrument"])
            elif "spec_encoder.tokens.instrument.weight" in sd:
                inst_vocab = int(sd["spec_encoder.tokens.instrument.weight"].shape[0])
            elif "mol_encoder.conditioner.in_instrument.weight" in sd:
                inst_vocab = int(sd["mol_encoder.conditioner.in_instrument.weight"].shape[0])
            else:
                inst_vocab = int(VOCAB_SIZES["instrument"])
        cfg = ckpt.get("config") or {}
        top_ss = ckpt.get("strip_stereo")
        cfg_ss = cfg.get("strip_stereo") if isinstance(cfg, dict) else None
        if top_ss is not None and cfg_ss is not None and bool(top_ss) != bool(cfg_ss):
            raise ValueError(f"{path}: conflicting strip_stereo metadata ({top_ss!r} vs config {cfg_ss!r})")
        strip_stereo = bool(top_ss) if top_ss is not None else bool(cfg_ss or False)
        model = cls.build(
            d_int=int(ckpt["d_int"]),
            dreams_args=dreams_args,
            graphormer_args=ckpt["graphormer_args"],
            fourier_periods=tuple(ckpt.get("fourier_periods") or ()),
            condition_mode=str(ckpt.get("condition_mode", "additive")),
            use_instrument_token=use_inst,
            instrument_vocab_size=inst_vocab,
            strip_stereo=strip_stereo,
            attention_mask_mode=attn_mode,
            proj_kind=str(ckpt.get("proj_kind", "linear")),
            proj_dropout=float(ckpt.get("proj_dropout", 0.05)),
            condition_molecule=bool(ckpt.get("condition_molecule", False)),
            mol_cond_dim=int(ckpt.get("mol_cond_dim", 128)),
            max_gamma=float(ckpt.get("max_gamma", 0.30)),
            min_scale=float(ckpt.get("min_scale", 1.0)),
            max_scale=float(ckpt.get("max_scale", 100.0)),
            mixed_precision=bool(ckpt.get("mixed_precision", True)),
        )
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        record = {k: v for k, v in ckpt.items() if k != "state_dict"}
        return model, record
