"""Neural-network utilities GLACIER's inference reads, without DGL or torch_scatter.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at revision
708148c2a8eb0c32120644436fefd2fe90cd2214:
  src/ms_pred/nn_utils/form_embedder.py   IntFeaturizer, FourierFeaturizerAbsoluteSines ("abs-sines")
  src/ms_pred/nn_utils/nn_utils.py        SlotDecoder, get_clones, pad_packed_tensor, pack_padded_tensor,
                                          random_walk_pe
The modules keep their parameter names, so the checkpoint's state dict loads strictly. random_walk_pe took a DGL graph
and summed the edge weights per source node with torch_scatter.scatter(reduce="sum"); here it takes the edge arrays
and sums with Tensor.index_add_, then follows the original's dense path (N <= 2000) unchanged.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init

from ._chem import NORM_VEC


class IntFeaturizer(nn.Module):
    MAX_COUNT_INT = 255
    NUM_EXTRA_EMBEDDINGS = 1

    def __init__(self, embedding_dim):
        super().__init__()
        weights = torch.zeros(self.NUM_EXTRA_EMBEDDINGS, embedding_dim)
        self._extra_embeddings = nn.Parameter(weights, requires_grad=True)
        nn.init.normal_(self._extra_embeddings, 0.0, 1.0)
        self.embedding_dim = embedding_dim

    def forward(self, tensor):
        # unchanged, including the in-place clamp of counts >= MAX_COUNT_INT in the caller's tensor
        orig_shape = tensor.shape
        out_tensor = torch.empty((*orig_shape, self.embedding_dim), device=tensor.device)
        extra_embed = tensor >= self.MAX_COUNT_INT
        tensor[extra_embed] = torch.clamp(min=self.MAX_COUNT_INT, max=self.MAX_COUNT_INT + self.NUM_EXTRA_EMBEDDINGS - 1,
                                          input=tensor[extra_embed])
        tensor = tensor.long()
        norm_embeds = self.int_to_feat_matrix[tensor[~extra_embed]]
        extra_embeds = self._extra_embeddings[tensor[extra_embed] - self.MAX_COUNT_INT]
        out_tensor[~extra_embed] = norm_embeds
        out_tensor[extra_embed] = extra_embeds
        return out_tensor.reshape(*orig_shape[:-1], -1)

    @property
    def num_dim(self):
        return self.int_to_feat_matrix.shape[1]

    @property
    def full_dim(self):
        return self.num_dim * NORM_VEC.shape[0]


class FourierFeaturizerAbsoluteSines(IntFeaturizer):
    def __init__(self):
        num_freqs = int(np.ceil(np.log2(self.MAX_COUNT_INT))) + 2
        freqs = (0.5 ** torch.arange(num_freqs, dtype=torch.float32))[2:]
        freqs_time_2pi = 2 * np.pi * freqs
        super().__init__(embedding_dim=freqs_time_2pi.shape[0])
        combo = torch.arange(self.MAX_COUNT_INT, dtype=torch.float32)[:, None] * freqs_time_2pi[None, :]
        self.int_to_feat_matrix = nn.Parameter(torch.abs(torch.sin(combo)).float())
        self.int_to_feat_matrix.requires_grad = False


def get_embedder(embedder: str):
    if embedder == "abs-sines":
        return FourierFeaturizerAbsoluteSines()
    raise NotImplementedError(f"embedder {embedder!r} is not vendored")


def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class SlotDecoder(nn.Module):
    def __init__(self, hidden_dim=256, num_slots=40, nhead=8, num_layers=3, dropout=0.1, enable_norm=False):
        super().__init__()
        self.num_slots = num_slots
        self.slots = nn.Parameter(torch.empty(num_slots, hidden_dim))
        init.orthogonal_(self.slots, gain=0.02)
        self.dropout = dropout
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 4, batch_first=True,
                                                   dropout=self.dropout)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.enable_norm = enable_norm
        self.decoder_norm = nn.LayerNorm(hidden_dim) if self.enable_norm else None
        self.decoder_layers = get_clones(decoder_layer, self.num_layers)

    def forward(self, graph_tokens, node_embeddings, memory_key_padding_mask=None):
        B, N, d = node_embeddings.size()
        slots = self.slots.unsqueeze(0).expand(B, self.num_slots, self.hidden_dim)
        memory = torch.cat([graph_tokens, node_embeddings], dim=1)
        outs = []
        for decoder_layer in self.decoder_layers:
            slots = decoder_layer(tgt=slots, memory=memory, memory_key_padding_mask=memory_key_padding_mask)
            outs.append(self.decoder_norm(slots) if self.enable_norm else slots)
        return torch.stack(outs, dim=0)


def pad_packed_tensor(input, lengths, value):
    old_shape = input.shape
    device = input.device
    if not isinstance(lengths, torch.Tensor):
        lengths = lengths.clone().detach().long().to(device)
    else:
        lengths = lengths.to(device)
    max_len = (lengths.max()).item()
    batch_size = len(lengths)
    x = input.new(batch_size * max_len, *old_shape[1:])
    x.fill_(value)
    index = torch.ones(len(input), dtype=torch.int64, device=device)
    row_shifts = torch.cumsum(max_len - lengths, 0)
    row_shifts_expanded = row_shifts[:-1].repeat_interleave(lengths[1:])
    cumsum_inds = torch.cumsum(index, 0) - 1
    cumsum_inds[lengths[0]:] += row_shifts_expanded
    x[cumsum_inds] = input
    return x.view(batch_size, max_len, *old_shape[1:])


def pack_padded_tensor(input, lengths):
    device = input.device
    lengths = lengths.to(device) if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=device).long()
    return torch.cat([input[i, :lengths[i].item()] for i in range(len(lengths))])


def random_walk_pe(row: torch.Tensor, col: torch.Tensor, value: torch.Tensor, num_nodes: int, k: int) -> torch.Tensor:
    """(num_nodes, k): the landing probabilities of 1..k random-walk steps back to the start node, over the directed
    edges row -> col with weights `value` normalised per source node (ms-pred's random_walk_pe with eweight_name,
    dense path). `value` float32 as the original's edge data."""
    N = num_nodes
    value = value.reshape(-1)  # the original's .squeeze() (a one-edge graph gives a 0-d tensor there, the same values)
    value_norm = torch.zeros(N, dtype=value.dtype, device=value.device).index_add_(0, row, value)[row] + 1e-30
    value = value / value_norm
    adj = torch.zeros((N, N), device=row.device)
    adj[row, col] = value
    loop_index = torch.arange(N, device=row.device)
    out = adj
    pe_list = [out[loop_index, loop_index]]
    for _ in range(k - 1):
        out = out @ adj
        pe_list.append(out[loop_index, loop_index])
    return torch.stack(pe_list, dim=-1)
