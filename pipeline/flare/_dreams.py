"""The DreaMS layer code, vendored verbatim from github.com/pluskal-lab/DreaMS at commit
dbec3a0b514a99e5056cfccde4559fda8cfe8129 (27 April 2026; fetched 27 October 2026):

  dreams/models/layers/fourier_features.py   FourierFeatures
  dreams/models/layers/feed_forward.py       FeedForward (with dreams.utils.misc.interpolate_interval inlined)
  dreams/models/dreams/layers.py             MultiheadAttention, FeedForward (renamed TransformerFeedForward here),
                                             ScaleNorm, TransformerEncoder

Why a copy and not the package: `dreams` on PyPI is an unrelated project, and the DreaMS repository's setup.py pins
rdkit==2023.9.6 (the scorer needs 2026.03.3), torch==2.2.1, pandas==2.2.1, pyarrow==15.0.2, numpy==1.25.0 and
matchms==0.27.0 (numpy<1.27, Python<3.13), and its model module imports dreams.utils.data, which imports matchms,
h5py, umap, igraph and pytorch_lightning. The classes below depend on torch only. Nothing else is changed: the
parameter names are the checkpoint's, so ssl_model.ckpt loads with strict=True (ranker/backbone.py).

MIT License

Copyright (c) 2024 Roman Bushuiev

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of
the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from math import ceil
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter


# ---------------------------------------------------------------------------------------------------------------
# dreams/models/layers/fourier_features.py
# ---------------------------------------------------------------------------------------------------------------


class FourierFeatures(nn.Module):
    def __init__(self, strategy, x_min, x_max, trainable=True, funcs='both', sigma=10, num_freqs=512):

        assert strategy in {'random', 'voronov_et_al', 'lin_float_int'}
        assert funcs in {'both', 'sin', 'cos'}
        assert x_min < 1

        super().__init__()
        self.funcs = funcs
        self.strategy = strategy
        self.trainable = trainable
        self.num_freqs = num_freqs

        if strategy == 'random':
            self.b = torch.randn(num_freqs) * sigma
        if self.strategy == 'voronov_et_al':
            self.b = torch.tensor(
                [1 / (x_min * (x_max / x_min) ** (2 * i / (num_freqs - 2))) for i in range(1, num_freqs)],
            )
        elif self.strategy == 'lin_float_int':
            self.b = torch.tensor(
                [1 / (x_min * i) for i in range(2, ceil(1 / x_min), 2)] +
                [1 / (1 * i) for i in range(2, ceil(x_max), 1)],
            )
        self.b = self.b.unsqueeze(0)

        self.b = nn.Parameter(self.b, requires_grad=self.trainable)
        self.register_parameter('Fourier frequencies', self.b)

    def forward(self, x):
        # Elementwise multiply guarantees exact FP32 phases regardless of CUDA allow_tf32,
        # while `(2 * torch.pi * x) * self.b` preserves the exact evaluation order of `2 * torch.pi * x @ self.b`.
        x = (2 * torch.pi * x) * self.b
        if self.funcs == 'both':
            x = torch.cat((torch.cos(x), torch.sin(x)), dim=-1)
        elif self.funcs == 'cos':
            x = torch.cos(x)
        elif self.funcs == 'sin':
            x = torch.sin(x)
        return x

    def num_features(self):
        return self.b.shape[1] if self.funcs != 'both' else 2 * self.b.shape[1]


# ---------------------------------------------------------------------------------------------------------------
# dreams/utils/misc.py: interpolate_interval (the one helper feed_forward.py needs)
# ---------------------------------------------------------------------------------------------------------------


def interpolate_interval(a, b, n, only_inter=False, rounded=False):
    """
    :param a: Start point.
    :param b: End point.
    :param n: Num. of steps.
    :param only_inter: Does not return interval ends a and b.
    :param rounded:
    """
    x_min, x_max = min(a, b), max(a, b)
    res = [x_min + i * (x_max - x_min) / (n + 1) for i in range(1 if only_inter else 0, n + 1 if only_inter else n + 2)]
    if x_max == a:
        res.reverse()
    if rounded:
        res = [round(x) for x in res]
    return res


# ---------------------------------------------------------------------------------------------------------------
# dreams/models/layers/feed_forward.py
# ---------------------------------------------------------------------------------------------------------------


class FeedForward(nn.Module):

    def __init__(self, in_dim, out_dim, hidden_dim, depth=None, act_last=True, act=nn.ReLU, bias=True, dropout=0):
        super().__init__()

        if isinstance(hidden_dim, int):
            assert depth is not None
            hidden_dim = [hidden_dim] * depth
        elif hidden_dim == 'interpolated':
            assert depth is not None
            hidden_dim = interpolate_interval(a=in_dim, b=out_dim, n=depth - 1, only_inter=True, rounded=True)
        elif isinstance(hidden_dim, Sequence):  # e.g. is List or Tuple
            depth = len(hidden_dim)
        else:
            raise ValueError

        self.ff = nn.ModuleList([])
        for l in range(depth):  # noqa: E741
            d1 = hidden_dim[l - 1] if l != 0 else in_dim
            d2 = hidden_dim[l] if l != depth - 1 else out_dim
            self.ff.append(nn.Linear(d1, d2, bias=bias))
            if l != depth - 1:
                self.ff.append(nn.Dropout(p=dropout))
            if l != depth - 1 or act_last:
                self.ff.append(act())
        self.ff = nn.Sequential(*self.ff)

    def forward(self, x):
        return self.ff(x)


# ---------------------------------------------------------------------------------------------------------------
# dreams/models/dreams/layers.py
# "The code is mainly reproduced from https://github.com/tnq177/transformers_without_tears/tree/master."
# ---------------------------------------------------------------------------------------------------------------


ATTENTION_MASK_MODES = ("legacy_query", "key")


def _validate_attention_mask_mode(mode: str) -> str:
    if mode not in ATTENTION_MASK_MODES:
        raise ValueError(f"unknown attention_mask_mode {mode!r}; expected one of {ATTENTION_MASK_MODES}")
    return mode


class MultiheadAttention(nn.Module):
    """
    MultiheadAttention module
    I learned a lot from https://github.com/pytorch/fairseq/blob/master/fairseq/modules/multihead_attention.py
    """
    def __init__(self, args):
        super(MultiheadAttention, self).__init__()
        self.d_model = args.d_model
        self.n_heads = args.n_heads
        self.dropout = args.att_dropout
        self.use_transformer_bias = not args.no_transformer_bias
        self.attn_mech = args.attn_mech
        self.d_graphormer_params = args.d_graphormer_params
        self.attention_mask_mode = _validate_attention_mask_mode(getattr(args, "attention_mask_mode", "legacy_query"))

        if self.d_model % self.n_heads != 0:
            raise ValueError('Required: d_model % n_heads == 0.')

        self.head_dim = self.d_model // self.n_heads
        self.scale = self.head_dim ** -0.5
        # Plain Python flags (not Parameters/Buffers) so checkpoints stay 100% compatible with pipeline/isomer_rank/model.py
        self.use_sdpa = False
        self.sdpa_align_bias = False

        # Parameters for linear projections of queries, keys, values and output
        self.weights = Parameter(torch.Tensor(4 * self.d_model, self.d_model))
        if self.use_transformer_bias:
            self.biases = Parameter(torch.Tensor(4 * self.d_model))

        if self.d_graphormer_params:
            self.lin_graphormer = nn.Linear(self.d_graphormer_params, self.n_heads, bias=False)

        # initializing
        # If we do Xavier normal initialization, std = sqrt(2/(2D))
        # but it's too big and causes unstability in PostNorm
        # so we use the smaller std of feedforward module, i.e. sqrt(2/(5D))
        mean = 0
        std = (2 / (5 * self.d_model)) ** 0.5
        nn.init.normal_(self.weights, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.biases, 0.)

        if self.attn_mech == 'additive_v':
            self.additive_v = Parameter(torch.Tensor(self.n_heads, self.head_dim))
            nn.init.normal_(self.additive_v, mean=mean, std=std)

    def forward(self, q, k, v, mask, graphormer_dists=None, do_proj_qkv=True, need_weights=True, precomputed_bias=None):
        """
        :param q: (B, N, D)
        :param k: (B, N, D)
        :param v: (B, N, D)
        :param mask: (B, N) bool where True marks padded slots (m/z == 0)
        :param do_proj_qkv: whether to project q, k, v through self.weights
        :return: (output (B, N, D), att_weights or None)
        """
        bs, n, d = q.size()

        def _split_heads(tensor):
            bsz, length, d_model = tensor.size()
            return tensor.reshape(bsz, length, self.n_heads, self.head_dim).transpose(1, 2)

        if do_proj_qkv:
            q, k, v = self.proj_qkv(q, k, v)

        q = _split_heads(q)
        k = _split_heads(k)
        v = _split_heads(v)

        if self.use_sdpa and not need_weights and self.attn_mech == 'dot-product':
            if self.attention_mask_mode == "key":
                safe_mask_k = (
                    (mask & (~mask.all(dim=-1, keepdim=True))).unsqueeze(1).unsqueeze(2)
                    if mask is not None
                    else None
                )
                if precomputed_bias is not None:
                    att_bias = precomputed_bias
                elif graphormer_dists is not None:
                    if self.d_graphormer_params:
                        att_bias = self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
                    elif graphormer_dists.ndim == 4 and graphormer_dists.shape[-1] == 1:
                        att_bias = graphormer_dists.squeeze(-1).unsqueeze(1)
                    else:
                        att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
                    att_bias = att_bias.to(q.dtype)
                    if safe_mask_k is not None:
                        att_bias = att_bias.masked_fill(safe_mask_k, float("-inf"))
                    if self.sdpa_align_bias and q.is_cuda:
                        pad_n = (n + 7) & ~7
                        if pad_n != n:
                            buf = torch.empty((bs, att_bias.shape[1], n, pad_n), dtype=att_bias.dtype, device=att_bias.device)
                            buf[..., :n] = att_bias
                            att_bias = buf[..., :n]
                elif safe_mask_k is not None:
                    att_bias = torch.zeros((bs, 1, 1, n), dtype=q.dtype, device=q.device).masked_fill(
                        safe_mask_k, float("-inf")
                    )
                else:
                    att_bias = None
                output = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=att_bias,
                    dropout_p=self.dropout if self.training else 0.0,
                    scale=self.scale,
                )
                output = output.transpose(1, 2).reshape(bs, n, self.d_model)
                output = self.proj_o(output)
                if mask is not None:
                    output = output.masked_fill(mask.unsqueeze(-1), 0.0)
                return output, None

            # Preserve DreaMS's exact (B, 1, N, 1) query-mask semantics in BOTH forward AND backward:
            # In eager attention, masked_fill_(mask_q, -1e9) replaces every logit in a padded query row with a
            # constant so softmax produces exact uniform 1/N AND blocks gradients from padded queries into q, k, bias.
            # Zeroing q and attn_bias on mask_q gives logits == 0 -> exact uniform 1/N in fp32 & bf16, zero risk of
            # -1e9 precision loss, and exact zero gradients into padded q, k, and bias!
            mask_q = mask.unsqueeze(1).unsqueeze(-1) if mask is not None else None
            if mask_q is not None:
                q = q.masked_fill(mask_q, 0.0)
            if precomputed_bias is not None:
                att_bias = precomputed_bias
            elif graphormer_dists is not None:
                if self.d_graphormer_params:
                    att_bias = self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
                elif graphormer_dists.ndim == 4 and graphormer_dists.shape[-1] == 1:
                    att_bias = graphormer_dists.squeeze(-1).unsqueeze(1)
                else:
                    att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
                att_bias = att_bias.to(q.dtype)
                if mask_q is not None:
                    att_bias = att_bias.masked_fill(mask_q, 0.0)
                if self.sdpa_align_bias and q.is_cuda:
                    pad_n = (n + 7) & ~7
                    if pad_n != n:
                        buf = torch.empty((bs, att_bias.shape[1], n, pad_n), dtype=att_bias.dtype, device=att_bias.device)
                        buf[..., :n] = att_bias
                        att_bias = buf[..., :n]
            else:
                att_bias = None
            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=att_bias,
                dropout_p=self.dropout if self.training else 0.0,
                scale=self.scale,
            )
            output = output.transpose(1, 2).reshape(bs, n, self.d_model)
            output = self.proj_o(output)
            return output, None

        if self.attn_mech == 'dot-product':
            att_weights = torch.einsum('bhnd,bhdm->bhnm', q, k.transpose(-2, -1))
        elif self.attn_mech == 'additive_v' or self.attn_mech == 'additive_fixed':
            att_weights = (q.unsqueeze(-2) - k.unsqueeze(-3))
            if self.attn_mech == 'additive_v':
                att_weights = (att_weights * self.additive_v.unsqueeze(0).unsqueeze(2).unsqueeze(3))
            att_weights = att_weights.sum(dim=-1)
        else:
            raise NotImplementedError(f'"{self.attn_mech}" attention mechanism is not implemented.')
        att_weights = att_weights * self.scale

        if graphormer_dists is not None:
            if self.d_graphormer_params:
                # (bs, n, n, dists_d) -> (bs, n, n, n_heads) -> (bs, n_heads, n, n) = A.shape
                att_bias = self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
            else:
                # (bs, n, n, dists_d) -> (bs, 1, n, n) broadcastable with A
                att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
            att_weights = att_weights + att_bias

        if self.attention_mask_mode == "key":
            if mask is not None:
                safe_mask = mask & (~mask.all(dim=-1, keepdim=True))
                att_weights = att_weights.masked_fill(safe_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            att_weights = F.softmax(att_weights, dim=-1)
            if mask is not None:
                att_weights = att_weights.masked_fill(mask.unsqueeze(1).unsqueeze(-1), 0.0)
            att_weights = F.dropout(att_weights, p=self.dropout, training=self.training)
            _att_weights = att_weights.reshape(-1, n, n)
            output = torch.bmm(_att_weights, v.reshape(bs * self.n_heads, -1, self.head_dim))
            output = output.reshape(bs, self.n_heads, n, self.head_dim).transpose(1, 2).reshape(bs, n, -1)
            output = self.proj_o(output)
            if mask is not None:
                output = output.masked_fill(mask.unsqueeze(-1), 0.0)
            return output, att_weights

        if mask is not None:
            mask_val = -1e4 if att_weights.dtype == torch.float16 else -1e9
            att_weights.masked_fill_(mask.unsqueeze(1).unsqueeze(-1), mask_val)

        att_weights = F.softmax(att_weights.float(), dim=-1).to(att_weights.dtype)
        att_weights = F.dropout(att_weights, p=self.dropout, training=self.training)
        _att_weights = att_weights.reshape(-1, n, n)
        output = torch.bmm(_att_weights, v.reshape(bs * self.n_heads, -1, self.head_dim))
        output = output.reshape(bs, self.n_heads, n, self.head_dim).transpose(1, 2).reshape(bs, n, -1)
        output = self.proj_o(output)

        return output, att_weights

    def proj_qkv(self, q, k, v):
        # Check Python object identity first so torch.compile traces self-attention with zero graph breaks
        # (calling .data_ptr() triggers a Dynamo graph break).
        if q is k and k is v:
            q, k, v = self._proj(q, end=3 * self.d_model).chunk(3, dim=-1)
        elif k is v:
            q = self._proj(q, end=self.d_model)
            k, v = self._proj(k, start=self.d_model, end=3 * self.d_model).chunk(2, dim=-1)
        elif not torch.compiler.is_compiling() and q.data_ptr() == k.data_ptr() == v.data_ptr():
            q, k, v = self._proj(q, end=3 * self.d_model).chunk(3, dim=-1)
        elif not torch.compiler.is_compiling() and k.data_ptr() == v.data_ptr():
            q = self._proj(q, end=self.d_model)
            k, v = self._proj(k, start=self.d_model, end=3 * self.d_model).chunk(2, dim=-1)
        else:
            q = self.proj_q(q)
            k = self.proj_k(k)
            v = self.proj_v(v)

        return q, k, v

    def _proj(self, x, start=0, end=None):
        weight = self.weights[start:end, :]
        bias = None if not self.use_transformer_bias else self.biases[start:end]
        return F.linear(x, weight=weight, bias=bias)

    def proj_q(self, q):
        return self._proj(q, end=self.d_model)

    def proj_k(self, k):
        return self._proj(k, start=self.d_model, end=2 * self.d_model)

    def proj_v(self, v):
        return self._proj(v, start=2 * self.d_model, end=3 * self.d_model)

    def proj_o(self, x):
        return self._proj(x, start=3 * self.d_model)


class TransformerFeedForward(nn.Module):
    """FeedForward"""
    def __init__(self, args):
        super(TransformerFeedForward, self).__init__()
        self.dropout = args.ff_dropout
        self.d_model = args.d_model
        self.ff_dim = 4 * args.d_model
        self.use_transformer_bias = not args.no_transformer_bias

        self.in_proj = nn.Linear(self.d_model, self.ff_dim, bias=self.use_transformer_bias)
        self.out_proj = nn.Linear(self.ff_dim, self.d_model, bias=self.use_transformer_bias)

        # initializing
        mean = 0
        std = (2 / (self.ff_dim + self.d_model)) ** 0.5
        nn.init.normal_(self.in_proj.weight, mean=mean, std=std)
        nn.init.normal_(self.out_proj.weight, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.in_proj.bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)

    def forward(self, x):
        # my preliminary experiments show all RELU-variants
        # work the same and slower, RELU FTW!!!
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class ScaleNorm(nn.Module):
    """ScaleNorm"""
    def __init__(self, scale, eps=1e-5):
        super(ScaleNorm, self).__init__()
        self.scale = Parameter(torch.tensor(scale))
        self.eps = eps

    def forward(self, x):
        norm = self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x * norm


class TransformerEncoder(nn.Module):
    """Self-attention Transformer Encoder"""
    def __init__(self, args):
        super(TransformerEncoder, self).__init__()
        self.residual_dropout = args.residual_dropout
        self.n_layers = args.n_layers
        self.pre_norm = args.pre_norm
        self.attention_mask_mode = _validate_attention_mask_mode(getattr(args, "attention_mask_mode", "legacy_query"))
        self._gradient_checkpointing = False
        self.use_sdpa = False
        self.sdpa_align_bias = False

        self.atts = nn.ModuleList([MultiheadAttention(args) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([TransformerFeedForward(args) for _ in range(self.n_layers)])

        num_scales = self.n_layers * 2 + 1 if self.pre_norm else self.n_layers * 2
        if args.scnorm:
            self.scales = nn.ModuleList([ScaleNorm(args.d_model ** 0.5) for _ in range(num_scales)])
        else:
            self.scales = nn.ModuleList([nn.LayerNorm(args.d_model) for _ in range(num_scales)])

    def set_sdpa(self, enabled: bool, align_bias: bool = False) -> None:
        self.use_sdpa = bool(enabled)
        self.sdpa_align_bias = bool(align_bias)
        for att in self.atts:
            att.use_sdpa = self.use_sdpa
            att.sdpa_align_bias = self.sdpa_align_bias

    def set_attention_mask_mode(self, mode: str) -> None:
        mode = _validate_attention_mask_mode(mode)
        self.attention_mask_mode = mode
        for att in self.atts:
            att.attention_mask_mode = mode

    def gradient_checkpointing_enable(self):
        self._gradient_checkpointing = True

    def _layer_forward(self, i, x, src_mask, graphormer_dists, precomputed_bias=None):
        pre_norm = self.pre_norm
        post_norm = not pre_norm
        att = self.atts[i]
        ff = self.ffs[i]
        att_scale = self.scales[2 * i]
        ff_scale = self.scales[2 * i + 1]

        residual = x
        x = att_scale(x) if pre_norm else x
        x, _ = att(q=x, k=x, v=x, mask=src_mask, graphormer_dists=graphormer_dists, need_weights=False, precomputed_bias=precomputed_bias)
        x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
        x = att_scale(x) if post_norm else x

        residual = x
        x = ff_scale(x) if pre_norm else x
        x = ff(x)
        x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
        x = ff_scale(x) if post_norm else x
        if self.attention_mask_mode == "key" and src_mask is not None:
            x = x.masked_fill(src_mask.unsqueeze(-1), 0.0)
        return x

    def forward(self, src_inputs, src_mask, graphormer_dists=None):
        precomputed_bias = None
        if self.use_sdpa and graphormer_dists is not None and self.n_layers > 0 and not self.atts[0].d_graphormer_params:
            if graphormer_dists.ndim == 4 and graphormer_dists.shape[-1] == 1:
                att_bias = graphormer_dists.squeeze(-1).unsqueeze(1)
            else:
                att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
            dev_type = src_inputs.device.type
            q_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else src_inputs.dtype
            att_bias = att_bias.to(q_dtype)
            if src_mask is not None:
                if self.attention_mask_mode == "key":
                    safe_mask = src_mask & (~src_mask.all(dim=-1, keepdim=True))
                    att_bias = att_bias.masked_fill(safe_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
                else:
                    att_bias = att_bias.masked_fill(src_mask.unsqueeze(1).unsqueeze(-1), 0.0)
            if self.sdpa_align_bias and src_inputs.is_cuda:
                n = att_bias.shape[-1]
                pad_n = (n + 7) & ~7
                if pad_n != n:
                    buf = torch.empty((att_bias.shape[0], att_bias.shape[1], n, pad_n), dtype=att_bias.dtype, device=att_bias.device)
                    buf[..., :n] = att_bias
                    att_bias = buf[..., :n]
            precomputed_bias = att_bias

        x = F.dropout(src_inputs, p=self.residual_dropout, training=self.training)
        if self.attention_mask_mode == "key" and src_mask is not None:
            x = x.masked_fill(src_mask.unsqueeze(-1), 0.0)
        for i in range(self.n_layers):
            if self._gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    self._layer_forward, i, x, src_mask, graphormer_dists, precomputed_bias,
                    use_reentrant=False
                )
            else:
                x = self._layer_forward(i, x, src_mask, graphormer_dists, precomputed_bias)

        x = self.scales[-1](x) if self.pre_norm else x
        if self.attention_mask_mode == "key" and src_mask is not None:
            x = x.masked_fill(src_mask.unsqueeze(-1), 0.0)
        return x
