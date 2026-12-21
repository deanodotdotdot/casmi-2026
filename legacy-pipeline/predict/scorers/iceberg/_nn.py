"""Neural-network modules ICEBERG's two checkpoints use, without DGL or torch_scatter.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at fc25cec6:
  src/ms_pred/nn_utils/dgl_modules.py      GatedGraphConv
  src/ms_pred/nn_utils/nn_utils.py         MoleculeGNN (GGNN branch; set_transform_layers 0, so no set transformer),
                                           GGNN, MLPBlocks, random_walk_pe
  src/ms_pred/nn_utils/form_embedder.py    IntFeaturizer, FourierFeaturizerAbsoluteSines ("abs-sines")
  src/ms_pred/nn_utils/transformer_layer.py TransformerEncoderLayer, MultiheadAttention (scaled dot product, no pairwise
                                           features: the branch the intensity model takes)
The modules keep their parameter names, so the checkpoints' state dicts load strictly. A graph is a Graph (node
features, edge arrays both ways, edge types) instead of a DGLGraph:
  - GatedGraphConv applied each edge type's linear map to the edges' source states (DGL's apply_edges) and summed the
    messages per destination (update_all with copy_e and sum); here the map is applied to each distinct source node of
    that type once and the messages are gathered and summed with Tensor.index_add_ (the same values; float sums may
    differ in the last bits);
  - random_walk_pe summed the edge weights per source node with torch_scatter.scatter(reduce="sum"); here
    Tensor.index_add_, then the original's dense path (every graph here is one fragment, far below its 2,000 nodes);
  - AvgPooling (DGL) is the mean over a graph's nodes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _chem as common


@dataclass
class Graph:
    x: torch.Tensor  # (N, F) float32 node features
    src: torch.Tensor  # (E,) int64, both directions of every bond
    dst: torch.Tensor
    etype: torch.Tensor  # (E,) int64 bond type (e_ind)

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


class GatedGraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, n_steps, n_etypes, bias=True):
        super().__init__()
        self._in_feats, self._out_feats, self._n_steps, self._n_etypes = in_feats, out_feats, n_steps, n_etypes
        self.linears = nn.ModuleList([nn.Linear(out_feats, out_feats) for _ in range(n_etypes)])
        self.gru = nn.GRUCell(out_feats, out_feats, bias=bias)

    def forward(self, feat, src, dst, etypes):
        if self._n_etypes != 1 and len(etypes):
            assert int(etypes.min()) >= 0 and int(etypes.max()) < self._n_etypes, "edge type indices out of range"
        zero_pad = feat.new_zeros((feat.shape[0], self._out_feats - feat.shape[1]))
        feat = torch.cat([feat, zero_pad], -1)
        groups = []
        for i in range(self._n_etypes):
            eids = torch.nonzero(etypes == i, as_tuple=False).view(-1)
            if len(eids) > 0:
                s = src[eids]
                uniq, inv = torch.unique(s, return_inverse=True)
                groups.append((i, uniq, inv, dst[eids]))
        for _ in range(self._n_steps):
            a = feat.new_zeros(feat.shape)
            for i, uniq, inv, d in groups:
                msg = self.linears[i](feat[uniq])[inv]
                a.index_add_(0, d, msg)
            feat = self.gru(a, feat)
        return feat


class GGNN(nn.Module):
    def __init__(self, hidden_size=64, edge_feats=4, num_step_message_passing=4, **kwargs):
        super().__init__()
        self.model = GatedGraphConv(in_feats=hidden_size, out_feats=hidden_size, n_steps=num_step_message_passing, n_etypes=edge_feats)

    def forward(self, h, src, dst, etype):
        return self.model(h, src, dst, etype)


class MoleculeGNN(nn.Module):
    """MoleculeGNN with mpnn_type GGNN and no set-transformer layers (both checkpoints' setting)."""

    def __init__(self, hidden_size: int, num_step_message_passing: int = 4, gnn_node_feats: int = 74, gnn_edge_feats: int = 4,
                 mpnn_type: str = "GGNN", set_transform_layers: int = 2, dropout: float = 0, **kwargs):
        super().__init__()
        if mpnn_type != "GGNN" or set_transform_layers != 0:
            raise ValueError("only the GGNN encoder without set-transformer layers is vendored")
        self.hidden_size = hidden_size
        self.input_project = nn.Linear(gnn_node_feats, hidden_size)
        self.gnn = GGNN(hidden_size=hidden_size, edge_feats=gnn_edge_feats, node_feats=gnn_node_feats,
                        num_step_message_passing=num_step_message_passing)

    def forward(self, x, src, dst, etype):
        return self.gnn(self.input_project(x), src, dst, etype)


class MLPBlocks(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float, num_layers: int, output_size: int | None = None,
                 use_residuals: bool = False, use_batchnorm: bool = False):
        super().__init__()
        if use_batchnorm:
            raise ValueError("batch norm is not used by the ICEBERG checkpoints")
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(p=dropout)
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers - 1)])
        self.output_layer = nn.Linear(hidden_size, output_size) if output_size is not None else None
        self.use_residuals = use_residuals

    def forward(self, x):
        output = self.dropout_layer(self.activation(self.input_layer(x)))
        old_op = output
        for layer in self.layers:
            output = self.dropout_layer(self.activation(layer(output)))
            if self.use_residuals:
                output += old_op
                old_op = output
        if self.output_layer is not None:
            output = self.output_layer(output)
        return output


class FourierFeaturizerAbsoluteSines(nn.Module):
    """IntFeaturizer with the "abs-sines" table: count n -> |sin(2 pi n f)| for f = 0.5**2 .. 0.5**9; counts >=
    MAX_COUNT_INT take the learned extra embedding."""
    MAX_COUNT_INT = 255
    NUM_EXTRA_EMBEDDINGS = 1

    def __init__(self):
        super().__init__()
        num_freqs = int(np.ceil(np.log2(self.MAX_COUNT_INT))) + 2
        freqs = (0.5 ** torch.arange(num_freqs, dtype=torch.float32))[2:]
        freqs_time_2pi = 2 * np.pi * freqs
        self.embedding_dim = freqs_time_2pi.shape[0]
        self._extra_embeddings = nn.Parameter(torch.zeros(self.NUM_EXTRA_EMBEDDINGS, self.embedding_dim))
        args = torch.arange(self.MAX_COUNT_INT, dtype=torch.float32)[:, None] * freqs_time_2pi[None, :]
        self.int_to_feat_matrix = nn.Parameter(torch.abs(torch.sin(args)).float(), requires_grad=False)

    def forward(self, tensor):
        orig_shape = tensor.shape
        out_tensor = torch.empty((*orig_shape, self.embedding_dim), device=tensor.device)
        extra_embed = tensor >= self.MAX_COUNT_INT
        tensor = tensor.long()
        out_tensor[~extra_embed] = self.int_to_feat_matrix[tensor[~extra_embed]]
        out_tensor[extra_embed] = self._extra_embeddings[tensor[extra_embed] - self.MAX_COUNT_INT]
        return out_tensor.reshape(*orig_shape[:-1], -1)

    @property
    def num_dim(self):
        return self.int_to_feat_matrix.shape[1]


class MultiheadAttention(nn.Module):
    """transformer_layer.MultiheadAttention without additive attention or pairwise features (the intensity model's)."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, batch_first=False):
        super().__init__()
        self.embed_dim, self.num_heads, self.batch_first = embed_dim, num_heads, batch_first
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.in_proj_weight = nn.Parameter(torch.empty((3 * embed_dim, embed_dim)))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, query, key_padding_mask=None):
        """Self-attention of `query` (B, L, E with batch_first). key_padding_mask (B, L): True = ignored."""
        x = query.transpose(1, 0) if self.batch_first else query  # (L, B, E)
        tgt_len, bsz, embed_dim = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(k.shape[0], bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(v.shape[0], bsz * self.num_heads, self.head_dim).transpose(0, 1)
        src_len = k.size(1)
        q = q / math.sqrt(q.shape[-1])
        attn = torch.bmm(q, k.transpose(-2, -1))
        if key_padding_mask is not None:
            m = key_padding_mask.view(bsz, 1, 1, src_len).expand(-1, self.num_heads, -1, -1).reshape(bsz * self.num_heads, 1, src_len)
            add = torch.zeros_like(m, dtype=q.dtype)
            add.masked_fill_(m, float("-inf"))
            attn += add
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, v)
        out = out.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)
        out = F.linear(out, self.out_proj.weight, self.out_proj.bias).view(tgt_len, bsz, embed_dim)
        return out.transpose(1, 0) if self.batch_first else out


class TransformerEncoderLayer(nn.Module):
    """Post-norm (norm_first=False) encoder layer with ReLU, as the intensity model builds it."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, layer_norm_eps: float = 1e-5,
                 batch_first: bool = False, norm_first: bool = False):
        super().__init__()
        if norm_first:
            raise ValueError("the intensity model's layers are post-norm")
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        x = self.norm1(src + self.dropout1(self.self_attn(src, key_padding_mask=src_key_padding_mask)))
        x = self.norm2(x + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(x))))))
        return x


def random_walk_pe(row: torch.Tensor, col: torch.Tensor, value: torch.Tensor, num_nodes: int, k: int) -> torch.Tensor:
    """Landing probabilities of 1..k-step random walks back to the start node, the edge weights `value` normalised per
    source node (nn_utils.random_walk_pe, dense path)."""
    N = int(num_nodes)
    value = value.to(torch.float32)
    out_sum = torch.zeros(N, dtype=value.dtype).index_add_(0, row, value)
    value = value / (out_sum[row] + 1e-30)
    adj = torch.zeros((N, N), dtype=value.dtype)
    adj[row, col] = value
    loop = torch.arange(N)
    out = adj
    pe_list = [out[loop, loop]]
    for _ in range(k - 1):
        out = out @ adj
        pe_list.append(out[loop, loop])
    return torch.stack(pe_list, dim=-1)


def frag_graph(engine, frag: int, embed_elem_group: bool = True, add_hs: bool = True) -> tuple[Graph, list[int]]:
    """TreeProcessor.featurize_frag + dgl_featurize: the fragment's kept atoms (ascending) with one-hot element, element
    group and hydrogen count (the root molecule's hydrogens on each atom), and its bonds (in the engine's bond order)
    both ways with their types. Also the kept atom indices (new_to_old). The per-atom rows and the bond arrays are built
    once per engine (frag_graph_reference in tests/test_iceberg.py is the original's per-fragment construction)."""
    key = (embed_elem_group, add_hs)
    tab = engine.__dict__.setdefault("_graph_tables", {}).get(key)
    if tab is None:
        rows = []
        for a, el in enumerate(engine.atom_symbols):
            r = [common.element_to_position[el]]
            if embed_elem_group:
                r.append(common.element_to_group[el])
            r.append(np.eye(common.MAX_H)[engine.atom_hs[a]] if add_hs else np.zeros(common.MAX_H))
            rows.append(np.concatenate(r))
        X = torch.from_numpy(np.vstack(rows)).float()
        b = np.array(engine.bond_inds_list, dtype=np.int64).reshape(-1, 2)
        t = np.array([engine.bond_to_type[x] for x in engine.bonds_list], dtype=np.int64)
        tab = engine._graph_tables[key] = (X, b, t)
    X, b, t = tab
    kept = [a for a in range(engine.natoms) if (frag >> a) & 1]
    inside = np.zeros(engine.natoms, dtype=bool)
    inside[kept] = True
    old_to_new = np.zeros(engine.natoms, dtype=np.int64)
    old_to_new[kept] = np.arange(len(kept))
    sel = inside[b[:, 0]] & inside[b[:, 1]] if len(b) else np.zeros(0, dtype=bool)
    nb = old_to_new[b[sel]]
    s, d = torch.from_numpy(nb[:, 0].copy()), torch.from_numpy(nb[:, 1].copy())
    tt = torch.from_numpy(t[sel].copy())
    return Graph(X[kept], torch.cat([s, d]), torch.cat([d, s]), torch.cat([tt, tt])), kept


def with_pe(g: Graph, k: int) -> Graph:
    """TreeProcessor.add_pe_embed: the random-walk encoding (edge weights = bond types) appended to the node features."""
    if k <= 0:
        return g
    pe = random_walk_pe(g.src, g.dst, g.etype.to(torch.float32), g.n, k)
    return Graph(torch.cat((g.x, pe), -1).float(), g.src, g.dst, g.etype)


def batch_graphs(graphs: list[Graph]) -> tuple[Graph, torch.Tensor]:
    """dgl.batch: one graph with node offsets; and the node counts."""
    xs, ss, ds, ts, n, off = [], [], [], [], [], 0
    for g in graphs:
        xs.append(g.x)
        ss.append(g.src + off)
        ds.append(g.dst + off)
        ts.append(g.etype)
        n.append(g.n)
        off += g.n
    return Graph(torch.cat(xs), torch.cat(ss), torch.cat(ds), torch.cat(ts)), torch.tensor(n, dtype=torch.int64)


def segment_mean(h: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """AvgPooling: the mean of each graph's node rows."""
    seg = torch.repeat_interleave(torch.arange(len(counts)), counts)
    out = h.new_zeros((len(counts), h.shape[1])).index_add_(0, seg, h)
    return out / counts.to(h.dtype)[:, None]
