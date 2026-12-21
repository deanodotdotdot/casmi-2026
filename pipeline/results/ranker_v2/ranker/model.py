"""The ranker's two encoders (docs/rankers/class2_ranker_plan.md, "Model").

Spectrum encoder: the DreaMS backbone (ranker/backbone.py) with three additions.

1. Conditions: zero-initialised embedding tables (adduct, energy bins and, when `use_instrument_token` is set,
   instrument class) of the backbone's width; the energy vector of a merged list is the sum of its bins' rows. By
   default the condition vectors are summed into the precursor row's input embedding (`condition_mode="additive"`,
   the design notes' "added to the precursor token" option), which leaves the backbone's arithmetic untouched at
   step 0: with the tables at zero the encoder equals the unmodified backbone exactly. The alternative,
   `condition_mode="tokens"`, inserts the vectors as rows after the precursor pseudo-peak, attended like peaks (no
   m/z, so DreaMS's m/z-difference attention bias is zero for every pair that involves one); it is kept as an
   experiment because it is not a no-op at step 0 even with zero tables: the pre-norm LayerNorm maps a zero row to
   its bias, so the token rows are non-zero keys and values that renormalise every peak's softmax (mean cosine 0.81
   to the unmodified backbone on 1,000 library spectra, results/ranker/backbone_check.json; docs/rankers/class2_ranker.md,
   the 28 October 2026 amendments to decision 3). The dropout rates, the instrument flag and the tokens-unknown
   scoring control act on the batch, so they are the same in both modes. The instrument token is off by default: in
   the library "timsTOF" is 98.6 % enveda-180, so it named the source library rather than the instrument.
2. Extended Fourier range: two added sinusoid pairs with periods of 2,000 and 4,000 Da, continuing DreaMS's
   `lin_float_int` layout (integer periods appended after the last, 999 Da), consumed by zero-initialised input
   columns of ff_fourier's first layer. The columns are held as a separate bias-free linear layer added to that
   layer's pre-activation, which is the same arithmetic as widening its weight and lets the frozen regimes train
   them on their own. The frequencies follow DreaMS's trainability (fixed in the released checkpoint). The division
   of m/z by 1,000 is untouched.
3. Freezing regimes: `frozen` (backbone frozen; tokens, Fourier additions and the structure encoder train),
   `lower_frozen` (the front end and the lower half of the transformer layers frozen), `all` (everything, the
   pretrained weights at their own learning rate).

Output: the precursor token's final hidden state, L2-normalised, no projection head.

Precision: Fourier phases (`2π·m/z * b` and `cos`/`sin`) always run in float32 inside an autocast-disabled region
whatever the surrounding state, because bfloat16 cannot resolve `2π·m/z` (ranker/backbone.py, "Precision"); when
`ff_fourier_bf16=True` on CUDA, the downstream `ff_fourier` linear layers run in bfloat16 after `cos`/`sin` while
preserving `0.999977` cosine parity against strict fp32. The embeddings are then cast to the surrounding dtype for
the transformer. `PairModel.autocast(device)` is the one autocast rule for training, validation, embedding and scoring:
bfloat16 on CUDA when the run's `mixed_precision` is set, nothing elsewhere.

Structure encoder: `FingerprintEncoder`, 4,096 -> 2,048 -> 1,024, GELU, dropout 0.1, L2-normalised. The
`StructureEncoder` interface has `encode(features) -> tensor`; `GraphEncoder` is the E3 stub.
"""
from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from ranker.backbone import DreamsBackbone, backbone_args, parameter_count, pretrained_backbone, surrounding_dtype
from ranker.data import Batch, VOCAB_SIZES
from ranker.structures import FP_BITS

REGIMES = ("frozen", "lower_frozen", "all")
CONDITION_MODES = ("additive", "tokens")
DEFAULT_CONDITION_MODE = "additive"  # exact at step 0; "tokens" is the experiment (module docstring, item 1)
FOURIER_PERIODS = (2000.0, 4000.0)


class ConditionTokens(nn.Module):
    """Zero-initialised tables; forward gives (B, n_tokens, d): adduct, instrument (when enabled), energy (the sum of
    the marked bins)."""

    def __init__(self, d_model: int, use_instrument: bool = False):
        super().__init__()
        self.adduct = nn.Embedding(VOCAB_SIZES["adduct"], d_model)
        self.instrument = nn.Embedding(VOCAB_SIZES["instrument"], d_model) if use_instrument else None
        self.energy = nn.Embedding(VOCAB_SIZES["energy"], d_model)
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
    """Added sinusoid pairs (cos, sin at 1/period) feeding zero-initialised columns of ff_fourier's first layer."""

    def __init__(self, periods, out_dim: int, trainable: bool):
        super().__init__()
        self.b = nn.Parameter(torch.tensor([[1.0 / p for p in periods]], dtype=torch.float32), requires_grad=trainable)
        self.proj = nn.Linear(2 * len(periods), out_dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        x = (2 * torch.pi * mz) * self.b.to(mz.dtype)
        return self.proj(torch.cat((torch.cos(x), torch.sin(x)), dim=-1))


class SpectrumEncoder(nn.Module):
    def __init__(self, backbone: DreamsBackbone, fourier_periods=FOURIER_PERIODS, condition_mode: str = DEFAULT_CONDITION_MODE, use_instrument_token: bool = False):
        super().__init__()
        if condition_mode not in CONDITION_MODES:
            raise ValueError(condition_mode)
        self.backbone, self.condition_mode = backbone, condition_mode
        self.d_model = backbone.d_model
        self.tokens = ConditionTokens(backbone.d_model, use_instrument_token)
        self.n_tokens = self.tokens.n_tokens
        self.fourier_ext = FourierExtension(fourier_periods, backbone.ff_fourier.ff[0].out_features, backbone.fourier_enc.trainable) if fourier_periods else None
        # Plain Python flags / dict (never registered as submodules/parameters so state_dict is 100% invariant!)
        self.sparse_front_end = False
        self.sparse_ff_tail = False
        self.ff_fourier_bf16 = False
        self._compiled: dict[str, object] = {}

    def enable_compile(self) -> None:
        if "transformer" not in self._compiled:
            self._compiled["transformer"] = torch.compile(self.backbone.transformer_encoder, dynamic=True)

    def disable_compile(self) -> None:
        self._compiled.pop("transformer", None)

    def fourier_features(self, spec: torch.Tensor) -> torch.Tensor:
        """ff_fourier with the extension's columns added to its first layer's pre-activation (float32: see front_end).

        When `sparse_front_end` is set, runs `fourier_enc`, `ff[0]`, and `fourier_ext` ONLY on active non-pad tokens
        (`m/z != 0`) plus ONE single zero token, keeping `2*pi*m/z * b` and `cos`/`sin` in strict float32 always.
        """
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
        mz_act = mz_flat.index_select(0, active_idx).unsqueeze(-1)  # (K, 1) float32
        mz_unique = torch.cat([mz_act, mz_flat.new_zeros((1, 1))], dim=0)  # (K + 1, 1) float32

        # Strict FP32 elementwise multiplication for Fourier phases and cos/sin (never bf16 or TF32!)
        fourier_raw = self.backbone.fourier_enc(mz_unique)
        if self.fourier_ext is not None:
            ext_x = (2 * torch.pi * mz_unique) * self.fourier_ext.b.to(mz_unique.dtype)
            ext_raw = torch.cat((torch.cos(ext_x), torch.sin(ext_x)), dim=-1)
        else:
            ext_raw = None

        use_bf16 = self.ff_fourier_bf16 and spec.device.type == "cuda"
        if use_bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                h_unique = ff[0](fourier_raw)
                if ext_raw is not None:
                    h_unique = h_unique + self.fourier_ext.proj(ext_raw)
                if self.sparse_ff_tail:
                    out_unique = ff[1:](h_unique)
                    out = out_unique[-1].unsqueeze(0).expand(bsz * n_tok, -1).clone()
                    if active_idx.numel() > 0:
                        out.index_copy_(0, active_idx, out_unique[:-1])
                    return out.view(bsz, n_tok, -1).float()
                h = h_unique[-1].unsqueeze(0).expand(bsz * n_tok, -1).clone()
                if active_idx.numel() > 0:
                    h.index_copy_(0, active_idx, h_unique[:-1])
                return ff[1:](h.view(bsz, n_tok, -1)).float()

        h_unique = ff[0](fourier_raw)
        if ext_raw is not None:
            h_unique = h_unique + self.fourier_ext.proj(ext_raw)
        if self.sparse_ff_tail:
            out_unique = ff[1:](h_unique)
            out = out_unique[-1].unsqueeze(0).expand(bsz * n_tok, -1).clone()
            if active_idx.numel() > 0:
                out.index_copy_(0, active_idx, out_unique[:-1])
            return out.view(bsz, n_tok, -1)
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

    def new_parameters(self) -> list[nn.Parameter]:
        params = list(self.tokens.parameters())
        if self.fourier_ext is not None:
            params += [p for p in self.fourier_ext.parameters() if p.requires_grad]
        return params

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return list({id(p): p for p in self.backbone.parameters()}.values())


def apply_regime(encoder: SpectrumEncoder, regime: str) -> dict:
    """Set requires_grad on the backbone per regime; the additions always train. Returns the counts."""
    if regime not in REGIMES:
        raise ValueError(regime)
    bb = encoder.backbone
    for p in bb.parameters():
        p.requires_grad_(regime == "all")
    if regime == "lower_frozen":
        enc = bb.transformer_encoder
        lower = enc.n_layers // 2
        for i in range(lower, enc.n_layers):
            for p in list(enc.atts[i].parameters()) + list(enc.ffs[i].parameters()) + list(enc.scales[2 * i].parameters()) + list(enc.scales[2 * i + 1].parameters()):
                p.requires_grad_(True)
        for p in enc.scales[-1].parameters():  # the final norm belongs with the upper layers
            p.requires_grad_(True)
    if not bb.fourier_enc.trainable:  # DreaMS's frequencies stay as the checkpoint has them
        bb.fourier_enc.b.requires_grad_(False)
    for p in encoder.tokens.parameters():
        p.requires_grad_(True)
    if encoder.fourier_ext is not None:
        encoder.fourier_ext.proj.weight.requires_grad_(True)
    return {"regime": regime, "backbone_trainable": parameter_count(bb, True), "backbone_total": parameter_count(bb),
            "additions_trainable": sum(p.numel() for p in encoder.new_parameters())}


class StructureEncoder(nn.Module, ABC):
    """A structure encoder maps a batch of structure features to L2-normalised vectors of the spectrum's width."""

    features = "fingerprint"  # what `encode` consumes: dense fingerprints, or graphs for the graph encoder

    @abstractmethod
    def encode(self, features: torch.Tensor) -> torch.Tensor:
        ...

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.encode(features)


class FingerprintEncoder(StructureEncoder):
    def __init__(self, in_dim: int = FP_BITS, hidden: int = 2048, out_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(features).float(), dim=-1)


class GraphEncoder(StructureEncoder):
    """E3: a message-passing network over atoms and bonds so the structure enters as itself rather than as hashed
    environments (docs/rankers/class2_ranker.md, question 1). Interface: `encode` takes a batched graph (atom features, bond
    features, edge index, a graph id per atom) built from SMILES by a featuriser that this class will also provide,
    and returns L2-normalised 1,024-d vectors; training, loss, negatives and scoring are unchanged, so the swap is
    `structure_encoder: "graph"` in the config. Not implemented in the first pull request."""

    features = "graph"

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("the graph encoder is the E3 pull request; use structure_encoder='fingerprint'")

    def encode(self, features):
        raise NotImplementedError


def make_structure_encoder(kind: str, out_dim: int = 1024) -> StructureEncoder:
    if kind == "fingerprint":
        return FingerprintEncoder(out_dim=out_dim)
    if kind == "graph":
        return GraphEncoder()
    raise ValueError(kind)


def amp_enabled(mixed_precision: bool, device) -> bool:
    """The one autocast rule: bfloat16 on CUDA when the run asks for mixed precision (fp16 would overflow DreaMS's -1e9
    attention mask); nothing on CPU or MPS. Training, validation, embed.py and score.py all go through it."""
    return bool(mixed_precision) and torch.device(device).type == "cuda"


class PairModel(nn.Module):
    """Both encoders and the temperature, saved and loaded as one checkpoint; `mixed_precision` is the run's flag, so a
    loaded checkpoint embeds and scores on the precision path it trained on (`autocast`)."""

    def __init__(self, spectrum_encoder: SpectrumEncoder, structure_encoder: StructureEncoder, temperature: nn.Module, backbone_args_dict: dict,
                 mixed_precision: bool = True):
        super().__init__()
        self.spectrum_encoder, self.structure_encoder, self.temperature = spectrum_encoder, structure_encoder, temperature
        self.backbone_args = dict(backbone_args_dict)
        self.mixed_precision = bool(mixed_precision)
        self._compiled: dict[str, object] = {}

    def enable_structure_compile(self) -> None:
        if "structure" not in self._compiled:
            self._compiled["structure"] = torch.compile(self.structure_encoder, dynamic=True)

    def disable_structure_compile(self) -> None:
        self._compiled.pop("structure", None)

    def configure_fast_path(
        self,
        *,
        sparse_front_end: bool = False,
        sparse_ff_tail: bool = False,
        ff_fourier_bf16: bool = False,
        use_sdpa: bool = False,
        sdpa_align_bias: bool = False,
        compile_model: bool = False,
    ) -> None:
        self.spectrum_encoder.sparse_front_end = bool(sparse_front_end)
        self.spectrum_encoder.sparse_ff_tail = bool(sparse_ff_tail)
        self.spectrum_encoder.ff_fourier_bf16 = bool(ff_fourier_bf16)
        self.spectrum_encoder.backbone.transformer_encoder.set_sdpa(bool(use_sdpa), align_bias=bool(sdpa_align_bias))
        if compile_model:
            self.spectrum_encoder.enable_compile()
            self.enable_structure_compile()
        else:
            self.spectrum_encoder.disable_compile()
            self.disable_structure_compile()

    def autocast(self, device) -> torch.autocast:
        """The autocast context for a forward pass on `device`: bf16 on CUDA when mixed_precision, else disabled. The
        m/z front end ignores it (SpectrumEncoder.front_end); the transformer and the structure encoder follow it."""
        d = torch.device(device)
        return torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=amp_enabled(self.mixed_precision, d))

    def encode_spectra(self, batch: Batch) -> torch.Tensor:
        return self.spectrum_encoder(batch)

    def encode_structures(self, features: torch.Tensor) -> torch.Tensor:
        enc = self._compiled.get("structure")
        if enc is None:
            enc = self.structure_encoder
        return enc(features)

    def save(self, path, config: dict, extra: dict | None = None) -> None:
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in self.state_dict().items()}
        payload = {"config": config, "backbone_args": self.backbone_args, "condition_mode": self.spectrum_encoder.condition_mode,
                   "use_instrument_token": self.spectrum_encoder.tokens.use_instrument,
                   "fourier_periods": [float(1 / b) for b in self.spectrum_encoder.fourier_ext.b[0].tolist()] if self.spectrum_encoder.fourier_ext is not None else [],
                   "structure_encoder": getattr(config, "structure_encoder", None) or config.get("structure_encoder", "fingerprint"),
                   "intensity_transform": config.get("intensity_transform", "linear") if isinstance(config, dict) else getattr(config, "intensity_transform", "linear"),
                   "state_dict": sd, "extra": extra or {}}
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path, device="cpu") -> tuple["PairModel", dict]:
        """A ranker checkpoint (plain tensors and primitives; weights-only unpickling) -> (model in eval mode, record)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        from ranker.loss import Temperature
        backbone = DreamsBackbone(backbone_args(ckpt["backbone_args"]))
        # every checkpoint carries its condition_mode; the fallbacks describe the first pull request's checkpoints (tokens, three of them)
        enc = SpectrumEncoder(backbone, tuple(ckpt.get("fourier_periods") or ()), ckpt.get("condition_mode", "tokens"), ckpt.get("use_instrument_token", True))
        struct = make_structure_encoder(ckpt.get("structure_encoder", "fingerprint"), backbone.d_model)
        cfg = ckpt.get("config", {})
        model = cls(enc, struct, Temperature(cfg.get("temperature", 0.05), cfg.get("learn_temperature", False)), ckpt["backbone_args"],
                    cfg.get("mixed_precision", True))
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device).eval()
        return model, {k: v for k, v in ckpt.items() if k != "state_dict"}


def build_model(dreams_checkpoint, structure_encoder: str = "fingerprint", backbone_init: str = "dreams", fourier_periods=FOURIER_PERIODS,
                condition_mode: str = DEFAULT_CONDITION_MODE, temperature: float = 0.05, learn_temperature: bool = False, backbone_args_override: dict | None = None,
                log=print, mixed_precision: bool = True, use_instrument_token: bool = False) -> PairModel:
    """The pair model: the DreaMS backbone from its checkpoint, or the same architecture from scratch (E4)."""
    from ranker.loss import Temperature
    if backbone_init == "dreams":
        backbone, args = pretrained_backbone(dreams_checkpoint)
    elif backbone_init == "scratch":
        args = dict(backbone_args_override or {})
        backbone = DreamsBackbone(backbone_args(args))
    else:
        raise ValueError(backbone_init)
    if backbone_args_override and backbone_init == "dreams":
        raise ValueError("backbone_args_override applies to the from-scratch backbone only")
    enc = SpectrumEncoder(backbone, fourier_periods, condition_mode, use_instrument_token)
    struct = make_structure_encoder(structure_encoder, backbone.d_model)
    log(f"spectrum encoder: {backbone_init}, d_model {backbone.d_model}, {backbone.n_layers} layers, {backbone.n_heads} heads, "
        f"{parameter_count(backbone):,} backbone parameters, {enc.n_tokens} condition tokens ({condition_mode}); "
        f"structure encoder {structure_encoder} {parameter_count(struct):,} parameters")
    return PairModel(enc, struct, Temperature(temperature, learn_temperature), {k: v for k, v in vars(backbone.args).items()}, mixed_precision)


def cosine_decay(step: int, total: int, warmup: int = 0) -> float:
    """The learning-rate multiplier: linear warm-up over `warmup` steps, then cosine to zero at `total`."""
    if total <= 0 or step >= total:
        return 0.0
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


def linear_warmup(step: int, warmup: int) -> float:
    """The multiplier of a linear warm-up over `warmup` steps: (step + 1) / warmup during it, 1 after. A backbone
    trained from scratch (E4) multiplies the run's schedule by it (train.group_learning_rates); DreaMS pretrained with
    5,000 such steps at batch 256."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    return 1.0


def curriculum_restart(step: int, total: int, start: int, restart: float = 0.3, warmup: int = 200, initial_warmup: int = 0) -> float:
    """The learning-rate multiplier of a run with the hard-negative curriculum: `cosine_decay` over `total` (with
    optional linear `initial_warmup` at step 0) before the curriculum's first step `start`; from `start`, a linear
    warm-up over `warmup` steps to `restart` of the peak, then a cosine decay to zero at `total`. Without the restart
    the cosine tail left 0.16 % of the learning-rate budget to the final 10 % of steps, so the hard negatives were seen
    at a near-zero rate."""
    if total <= 0 or step >= total:
        return 0.0
    if step < start:
        return cosine_decay(step, total, warmup=initial_warmup)
    s = step - start
    if warmup > 0 and s < warmup:
        return restart * (s + 1) / warmup
    return restart * cosine_decay(s - warmup, max(1, total - start - warmup))
