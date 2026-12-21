"""The DreaMS backbone: the checkpoint reader and the module that runs its forward pass.

`read_checkpoint` opens `ssl_model.ckpt` (a Lightning checkpoint, a zip of pickled tensors) through torch's
weights-only unpickler, which admits tensors, plain containers and the classes listed here and refuses everything
else, so nothing from data/ is executed. The checkpoint's hyper-parameters pickle an `argparse.Namespace`, a
`pathlib.PosixPath` and two objects under DreaMS's old package name (`msml.utils.dformats.DataFormatA`,
`msml.utils.data.SpectrumPreprocessor`); inert stand-ins are registered under those names and their attributes
are read as plain values. The model arguments are returned as a dict.

`DreamsBackbone` builds the model from those arguments with the vendored layers (ranker/dreams_layers.py) and
reproduces `DreaMS.forward` (dreams/models/dreams/dreams.py at the pinned commit): peaks lifted by `ff_peak` on
(m/z / max_mz, intensity), Fourier features of the raw m/z through `ff_fourier`, concatenated to d_model, the
pre-norm transformer encoder with rows whose m/z is 0 masked as padding, and, because the released checkpoint was
trained with `graphormer_mz_diffs` (non-parametrised), an attention bias between every pair of rows equal to the
sum over the 980 Fourier-embedding dimensions of their difference. DreaMS materialises that (B, N, N, 980) tensor
and sums it; `sum_d (f_i - f_j)_d` is `s_i - s_j` with `s = f.sum(-1)`, so the bias is computed from the row sums,
the same number without the 980-wide intermediate. The output is the whole token sequence after the final norm;
the precursor token is position 0, as DreaMS's fine-tuning heads take it (dreams/models/heads/heads.py,
FineTuningHead.forward: `embs[:, 0, ...]`).

Precision: the m/z front end (the Fourier matmul `2π·m/z @ b`, ff_fourier, ff_peak and the row sums) always runs in
float32, inside `torch.autocast(..., enabled=False)`, whatever the surrounding autocast state. bfloat16 keeps 8
significant bits, so 2π·m/z at 500 Da is quantised in steps of about 1.3 Da and every sub-dalton Fourier period
(DreaMS has 4,999 of them) becomes noise; the pretrained precursor embedding under bf16 autocast agreed with the
fp32 one at a mean cosine of 0.26 (ranker/check_backbone.py measures the unfixed and the fixed path). The embeddings
are cast to the surrounding dtype (`surrounding_dtype`) for the transformer, which may run in bf16.

The released checkpoint (read 27 October 2026; ranker/README.md has the table): d_model 1,024 = d_peak 44 +
d_fourier 980, 7 layers, 8 heads, no attention or feed-forward biases, LayerNorm, Fourier strategy `lin_float_int`
with 5,997 fixed frequencies (periods 2e-4..0.9998 Da in steps of 2e-4, then 2..999 Da in steps of 1 Da),
ff_fourier depth 5 (hidden 512), ff_peak depth 1, dropout 0.1, max m/z 1,000, the precursor pseudo-peak at 1.1.
"""
from __future__ import annotations

import argparse
import pathlib
from types import SimpleNamespace

import torch
import torch.nn as nn

from ranker.dreams_layers import FeedForward, FourierFeatures, TransformerEncoder

# The arguments DreaMS's constructor reads (dreams.py, DreaMS.__init__ and the layer constructors), with the released
# checkpoint's values as defaults so that a from-scratch build (E4) has the same architecture. Every value is
# overwritten by the checkpoint's own when one is read.
DEFAULT_ARGS = {
    "d_fourier": 980, "d_peak": 44, "d_mz_token": 0, "n_layers": 7, "n_heads": 8, "fourier_strategy": "lin_float_int",
    "fourier_num_freqs": None, "fourier_min_freq": None, "fourier_trainable": False, "ff_fourier_depth": 5, "ff_fourier_d": 512,
    "ff_peak_depth": 1, "dropout": 0.1, "att_dropout": 0.1, "ff_dropout": 0.1, "residual_dropout": 0.1, "no_ffs_bias": False,
    "no_transformer_bias": True, "pre_norm": True, "scnorm": False, "attn_mech": "dot-product", "charge_feature": False,
    "graphormer_mz_diffs": True, "graphormer_parametrized": False, "vanilla_transformer": False, "max_mz": 1000.0,
    "prec_intens": 1.1, "max_tbxic_stdev": 1e-4,
}


class _Inert:
    """A stand-in for a pickled object whose class is not imported: its attributes are kept as plain values."""

    def __init__(self, *args, **kwargs):
        self._args = args

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})


class _DataFormatA(_Inert):
    pass


class _SpectrumPreprocessor(_Inert):
    pass


_SAFE = [(argparse.Namespace, "argparse.Namespace"), (pathlib.PosixPath, "pathlib.PosixPath"),
         (_DataFormatA, "msml.utils.dformats.DataFormatA"), (_SpectrumPreprocessor, "msml.utils.data.SpectrumPreprocessor"),
         (_DataFormatA, "dreams.utils.dformats.DataFormatA"), (_SpectrumPreprocessor, "dreams.utils.data.SpectrumPreprocessor")]


def _plain(value):
    """Namespaces, stand-ins and paths as plain values (dicts and strings) for the arguments dict."""
    if isinstance(value, argparse.Namespace):
        return {k: _plain(v) for k, v in vars(value).items()}
    if isinstance(value, _Inert):
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    if isinstance(value, pathlib.PurePath):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def read_checkpoint(path) -> tuple[dict, dict]:
    """(model arguments, state dict) of a DreaMS Lightning checkpoint, through the weights-only unpickler."""
    with torch.serialization.safe_globals(_SAFE):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    hp = ckpt.get("hyper_parameters", {})
    args = _plain(hp.get("args", {}))
    preproc = _plain(hp.get("spec_preproc", {}))
    dformat = args.pop("dformat", None) or preproc.get("dformat") or {}
    # DataFormatA's limits are class attributes (dreams/utils/dformats.py), not in the pickled instance's state
    args.setdefault("max_mz", dformat.get("max_mz", DEFAULT_ARGS["max_mz"]))
    args.setdefault("max_tbxic_stdev", dformat.get("max_tbxic_stdev", DEFAULT_ARGS["max_tbxic_stdev"]))
    args.setdefault("prec_intens", preproc.get("prec_intens", DEFAULT_ARGS["prec_intens"]))
    args["lightning_version"] = ckpt.get("pytorch-lightning_version")
    args["global_step"] = ckpt.get("global_step")
    return args, dict(ckpt["state_dict"])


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

    def fourier_features(self, spec: torch.Tensor) -> torch.Tensor:
        """ff_fourier over the Fourier features of the raw m/z: (B, N, d_fourier). Callers run it in float32 (front_end)."""
        return self.ff_fourier(self.fourier_enc(spec[..., [0]]))

    def front_end(self, spec: torch.Tensor, fourier: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(input embeddings (B, N, d_model) in float32, the per-row Fourier sums for the attention bias or None), computed
        in float32 whatever the autocast state (module docstring, "Precision"). A `fourier` given by the caller must have
        been computed the same way (SpectrumEncoder.front_end does)."""
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = spec.float()
            peak_embs = self.ff_peak(spec / self.mz_scale)
            if fourier is None:
                fourier = self.fourier_features(spec)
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

    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor, sums: torch.Tensor | None) -> torch.Tensor:
        return self.transformer_encoder(x, padding_mask, self.attention_bias(sums))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """(B, N, 2) rows of (m/z, intensity), row 0 the precursor pseudo-peak, zero rows padding -> (B, N, d_model)."""
        x, sums = self.front_end(spec)
        return self.encode(x.to(surrounding_dtype(x)), self.padding_mask(spec), sums)

    def load_pretrained(self, state: dict) -> None:
        """Load a DreaMS state dict, dropping the pretraining heads (ff_out, ff_out_intens, ro_out)."""
        own = set(self.state_dict())
        kept = {k: (v.to(torch.float32) if v.is_floating_point() else v) for k, v in state.items() if k in own}
        missing = own - set(kept)
        if missing:
            raise KeyError(f"checkpoint lacks {sorted(missing)[:5]}...")
        self.load_state_dict(kept, strict=True)


def pretrained_backbone(path) -> tuple[DreamsBackbone, dict]:
    """The backbone with the checkpoint's weights, and the checkpoint's arguments."""
    args, state = read_checkpoint(path)
    model = DreamsBackbone(args)
    model.load_pretrained(state)
    return model, args


def parameter_count(module: nn.Module, trainable_only: bool = False) -> int:
    """Distinct parameters (DreaMS registers its Fourier frequencies under two names)."""
    seen = {id(p): p for p in module.parameters() if not trainable_only or p.requires_grad}
    return sum(p.numel() for p in seen.values())
