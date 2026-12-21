"""MIST's fingerprint model (ScaledMIST), vendored for inference from github.com/coleygroup/MIST at commit 48e339b
(21 October 2026; MIT, see LICENSE.txt next to this file): src/mist/models/scaled_mist.py, modules.py,
transformer_layer.py and form_embedders.py, cut to the configuration of the four released checkpoints (Zenodo
23303289: hidden 1024, 4 peak-attention layers, 16 heads, 4 refine layers, pairwise featurization, no formula
differences, the "pos-cos" formula embedder, CLS pooling, scaled dot-product attention, no instrument embedding).

What changed against upstream, none of it in the arithmetic of that configuration:
  - the options the checkpoints do not use are removed (additive attention, the other formula embedders and pooling
    modes, categorical intensities, instrument embedding, the auxiliary outputs); a checkpoint whose config asks for
    one of them is refused;
  - the zeroed formula-difference embedding (`no_diffs`) is built as zeros directly, which is what upstream's
    embed-then-fill_(0) produces;
  - the key-padding mask is applied as -inf before the softmax, as upstream's coleygroup/MIST already does (the
    original samgoldman/mist added the boolean mask as 0/1, the batched-inference bug of other_data.md section 5.6);
    every row keeps its CLS token, so no row is fully masked;
  - parameter names are unchanged, so the released EMA state dicts load with strict=True.

Inputs (one batch, B spectra padded to W tokens): form_vec (B, W, 18) element counts in VALID_ELEMENTS order, ion_vec
(B, W) adduct indices into ION_LST, intens (B, W), types (B, W) 0 for a fragment and 3 for the CLS token, num_peaks
(B,) the valid token count. Output: (B, 4096) fingerprint probabilities (Morgan radius 2, 4096 bits, no chirality).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

N_ELEMENTS = 18
N_IONS = 7  # len(featurize.ION_LST)
N_INSTRUMENTS = 6  # upstream's max_instr_idx (five instrument types + 1); the embedding is unused
CONFIG = {"hidden_size": 1024, "peak_attn_layers": 4, "num_heads": 16, "refine_layers": 4, "spectra_dropout": 0.1,
          "pairwise_featurization": True, "no_diffs": True, "form_embedder": "pos-cos", "output_size": 4096}


class FourierFeaturizerPosCos(nn.Module):
    """Element counts to 1 - cos(2 pi f n) features at nine frequencies; counts >= 255 take a learned embedding
    (upstream's IntFeaturizer with FourierFeaturizerPosCos)."""

    MAX_COUNT_INT = 255
    NUM_EXTRA_EMBEDDINGS = 1

    def __init__(self, num_funcs: int = 9):
        super().__init__()
        max_freq = int(np.ceil(np.log2(self.MAX_COUNT_INT))) + 1
        freqs = 0.5 ** np.linspace(1, max_freq, num_funcs)
        freqs_time_2pi = torch.from_numpy(2 * np.pi * freqs).float()
        self.embedding_dim = freqs_time_2pi.shape[0]
        self._extra_embeddings = nn.Parameter(torch.zeros(self.NUM_EXTRA_EMBEDDINGS, self.embedding_dim))
        args = torch.arange(self.MAX_COUNT_INT, dtype=torch.float32)[:, None] * freqs_time_2pi[None, :]
        self.int_to_feat_matrix = nn.Parameter((-torch.cos(args) + 1).float(), requires_grad=False)

    @property
    def full_dim(self) -> int:
        return self.embedding_dim * N_ELEMENTS

    def forward(self, tensor: Tensor) -> Tensor:
        orig_shape = tensor.shape
        out = torch.empty((*orig_shape, self.embedding_dim), device=tensor.device)
        extra = tensor >= self.MAX_COUNT_INT
        tensor = tensor.long()
        out[~extra] = self.int_to_feat_matrix[tensor[~extra]]
        out[extra] = self._extra_embeddings[tensor[extra] - self.MAX_COUNT_INT]
        return out.reshape(*orig_shape[:-1], -1)


class MLPBlocks(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float, num_layers: int):
        super().__init__()
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(p=dropout)
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList([copy.deepcopy(nn.Linear(hidden_size, hidden_size)) for _ in range(num_layers - 1)])

    def forward(self, x: Tensor) -> Tensor:
        out = self.activation(self.dropout_layer(self.input_layer(x)))
        for layer in self.layers:
            out = self.activation(self.dropout_layer(layer(out)))
        return out


def subset_formula_differences(form_diffs: Tensor) -> Tensor:
    """Keep only elementwise subset/superset differences and take magnitudes."""
    same_sign = torch.all(form_diffs >= 0, dim=-1) | torch.all(form_diffs <= 0, dim=-1)
    return torch.where(same_sign.unsqueeze(-1), form_diffs.abs(), torch.zeros_like(form_diffs))


class MultiheadAttention(nn.Module):
    """Scaled dot-product attention with pairwise (formula-difference) terms, TransformerXL style."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim, self.num_heads, self.dropout = embed_dim, num_heads, dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.bias_u = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.xavier_uniform_(self.in_proj_weight)

    def forward(self, query: Tensor, key_padding_mask: Tensor, pairwise_features: Tensor) -> Tensor:
        tgt_len, bsz, embed_dim = query.shape
        num_heads, head_dim = self.num_heads, self.head_dim
        q, k, v = F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(k.shape[0], bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(v.shape[0], bsz * num_heads, head_dim).transpose(0, 1)
        # B x L x L x H => (B*Nh) x L x L x (H/Nh)
        pairwise = pairwise_features.permute(1, 2, 0, 3).contiguous().view(tgt_len, tgt_len, bsz * num_heads, head_dim).permute(2, 0, 1, 3)
        src_len = k.size(1)
        assert key_padding_mask.shape == (bsz, src_len) and key_padding_mask.dtype == torch.bool
        mask = key_padding_mask.view(bsz, 1, 1, src_len).expand(-1, num_heads, -1, -1).reshape(bsz * num_heads, 1, src_len)

        _, nt, e = q.shape
        q = q / math.sqrt(e)
        q = q.view(-1, num_heads, nt, e)
        q_1 = (q + self.bias_u[None, :, None, :]).view(-1, nt, e)
        q_2 = (q + self.bias_v[None, :, None, :]).view(-1, nt, e)
        attn = torch.einsum("ble,bwe->blw", q_1, k) + torch.einsum("ble,blwe->blw", q_2, pairwise)
        additive = torch.zeros_like(mask, dtype=q.dtype)
        additive.masked_fill_(mask, float("-inf"))  # padding keys get -inf, not 0/1
        attn = F.softmax(attn + additive, dim=-1)
        if self.training and self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout)
        out = torch.bmm(attn, v)
        out = out.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)
        return F.linear(out, self.out_proj.weight, self.out_proj.bias).view(tgt_len, bsz, embed_dim)


class TransformerEncoderLayer(nn.Module):
    """Post-norm encoder layer (self-attention with pairwise terms, then a ReLU feed-forward block)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, pairwise_features: Tensor, src_key_padding_mask: Tensor) -> Tensor:
        x = self.norm1(x + self.dropout1(self.self_attn(x, src_key_padding_mask, pairwise_features)))
        return self.norm2(x + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(x))))))


class FormulaTransformer(nn.Module):
    NUM_TYPES, CLS_TYPE = 4, 3

    def __init__(self, hidden_size: int, peak_attn_layers: int, num_heads: int, spectra_dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.form_embedder_mod = FourierFeaturizerPosCos()
        self.instrument_embedder = nn.Parameter(torch.eye(N_INSTRUMENTS))  # kept for the state dict; unused
        self.adduct_dim = N_IONS + 1
        self.formula_dim = self.form_embedder_mod.full_dim
        input_dim = self.formula_dim * 2 + self.NUM_TYPES + N_INSTRUMENTS + 1 + self.adduct_dim
        self.intermediate_layer = MLPBlocks(input_dim, hidden_size, spectra_dropout, 2)
        self.pairwise_featurizer = MLPBlocks(self.formula_dim, hidden_size, spectra_dropout, 2)
        layer = TransformerEncoderLayer(hidden_size, num_heads, hidden_size * 4, spectra_dropout)
        self.peak_attn_layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(peak_attn_layers)])

    def forward(self, batch: dict) -> Tensor:
        num_peaks, peak_types = batch["num_peaks"], batch["types"]
        device = num_peaks.device
        batch_dim, peak_dim = peak_types.shape
        form = batch["form_vec"]
        form_diffs = form[:, :, None, :] - form[:, None, :, :]
        form_vec = self.form_embedder_mod(form)
        diff_vec = torch.zeros_like(form_vec)  # no_diffs: upstream embeds the CLS row's differences, then fills 0
        input_vec = torch.cat([form_vec, diff_vec, F.one_hot(peak_types, self.NUM_TYPES), F.one_hot(batch["ion_vec"].long(), self.adduct_dim),
                               batch["intens"][:, :, None], torch.zeros(batch_dim, peak_dim, N_INSTRUMENTS, device=device)], dim=-1)
        peak_tensor = self.intermediate_layer(input_vec).transpose(0, 1)  # L x B x d
        attn_mask = ~(torch.arange(peak_dim, device=device)[None, :] < num_peaks[:, None])
        pairwise = self.pairwise_featurizer(self.form_embedder_mod(subset_formula_differences(form_diffs)))
        for layer in self.peak_attn_layers:
            peak_tensor = layer(peak_tensor, pairwise, attn_mask)
        zero_mask = attn_mask[:, :, None].repeat(1, 1, self.hidden_size).transpose(0, 1)
        peak_tensor = peak_tensor.masked_fill(zero_mask, 0.0)
        pool = (peak_types == self.CLS_TYPE).float()
        return torch.einsum("nbd,bn->bd", peak_tensor, pool)


class FPGrowingModule(nn.Module):
    """Coarse-to-fine fingerprint unfolding: 256 -> 512 -> ... -> 4096 bits, each stage gated by the encoding."""

    def __init__(self, hidden_input_dim: int, final_target_dim: int, num_splits: int, reduce_factor: int = 2):
        super().__init__()
        dims = [int(np.ceil(final_target_dim / (reduce_factor ** i))) for i in range(num_splits + 1)][::-1]
        self.output_dims = dims
        self.initial_predict = nn.Sequential(nn.Linear(hidden_input_dim, dims[0]), nn.Sigmoid())
        self.predict_bricks = nn.ModuleList([nn.Sequential(nn.Linear(d, dims[i + 1]), nn.Sigmoid()) for i, d in enumerate(dims[:-1])])
        self.gate_bricks = nn.ModuleList([nn.Sequential(nn.Linear(hidden_input_dim, dims[i + 1]), nn.Sigmoid()) for i in range(len(dims) - 1)])

    def forward(self, hidden: Tensor) -> Tensor:
        cur = self.initial_predict(hidden)
        for predict, gate in zip(self.predict_bricks, self.gate_bricks):
            cur = gate(hidden) * predict(cur)
        return cur


class ScaledMIST(nn.Module):
    def __init__(self, **config):
        super().__init__()
        unsupported = {k: v for k, v in config.items() if CONFIG.get(k, v) != v} | {k: v for k, v in config.items() if k not in CONFIG}
        if unsupported:
            raise ValueError(f"MIST configuration outside the vendored subset: {unsupported}")
        c = {**CONFIG, **config}
        self.encoder = FormulaTransformer(c["hidden_size"], c["peak_attn_layers"], c["num_heads"], c["spectra_dropout"])
        self.decoder = FPGrowingModule(c["hidden_size"], c["output_size"], c["refine_layers"])

    def forward(self, batch: dict) -> Tensor:
        return self.decoder(self.encoder(batch))


def load(path, device: str = "cpu") -> tuple[ScaledMIST, dict]:
    """The released EMA model of a checkpoint file, read with torch.load(weights_only=True) only (no pickle code runs),
    in eval mode; and the checkpoint's metadata (config, step, kind)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck.get("checkpoint_kind") != "mist_ema_release":
        raise ValueError(f"{path}: not a MIST EMA release checkpoint ({ck.get('checkpoint_kind')!r})")
    model = ScaledMIST(**ck["config"]["model"])
    model.load_state_dict(ck["ema_model"], strict=True)
    model.to(device).eval()
    return model, {k: v for k, v in ck.items() if k != "ema_model"}
