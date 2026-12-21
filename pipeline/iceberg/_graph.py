"""Pure-PyTorch batched molecular graph & fragment-DAG operations for ICEBERG 2.1.

Replaces DGL (`dgl`, `dgl.nn`) and `torch_scatter` completely with native PyTorch tensors
so ICEBERG runs offline on CPU and Kaggle 2x T4 GPU with torch, numpy, and RDKit only.

Derived from coleygroup/ms-pred (MIT License, LICENSE-ms-pred.txt):
  - src/ms_pred/nn_utils/dgl_graph_ops.py
  - src/ms_pred/nn_utils/nn_utils.py (pad_packed_tensor, pack_padded_tensor, random_walk_pe)
  - src/ms_pred/iceberg/dag_data.py (TreeProcessor.dgl_featurize)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from . import _chem as C


@dataclass
class BatchedGraph:
    """Lightweight pure-PyTorch replacement for `dgl.DGLGraph` (batched homogeneous molecular graphs)."""

    h: torch.Tensor          # [N_tot, F] float32 node features
    n_id: torch.Tensor       # [N_tot] int64 original atom index in root molecule
    src: torch.Tensor        # [E_tot] int64 directed edge sources
    dst: torch.Tensor        # [E_tot] int64 directed edge targets
    e_ind: torch.Tensor      # [E_tot] int64 bond type in {1, 2, 3}
    num_nodes: torch.Tensor  # [B] int64 nodes per graph
    num_edges: torch.Tensor  # [B] int64 directed edges per graph

    @property
    def device(self) -> torch.device:
        return self.h.device

    @property
    def batch_size(self) -> int:
        return int(self.num_nodes.numel())

    @property
    def total_nodes(self) -> int:
        return int(self.h.shape[0])

    @property
    def total_edges(self) -> int:
        return int(self.src.numel())

    def to(self, device: str | torch.device, non_blocking: bool = False) -> "BatchedGraph":
        return BatchedGraph(
            h=self.h.to(device, non_blocking=non_blocking),
            n_id=self.n_id.to(device, non_blocking=non_blocking),
            src=self.src.to(device, non_blocking=non_blocking),
            dst=self.dst.to(device, non_blocking=non_blocking),
            e_ind=self.e_ind.to(device, non_blocking=non_blocking),
            num_nodes=self.num_nodes.to(device, non_blocking=non_blocking),
            num_edges=self.num_edges.to(device, non_blocking=non_blocking),
        )

    def clone_with_h(self, new_h: torch.Tensor) -> "BatchedGraph":
        return BatchedGraph(
            h=new_h,
            n_id=self.n_id,
            src=self.src,
            dst=self.dst,
            e_ind=self.e_ind,
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
        )

    def node_batch_ids(self) -> torch.Tensor:
        return torch.arange(self.batch_size, device=self.device, dtype=torch.long).repeat_interleave(self.num_nodes)


def featurize_mol_graph(
    info: dict[str, Any],
    add_hs: bool = True,
    embed_elem_group: bool = True,
) -> BatchedGraph:
    """Build a single-molecule `BatchedGraph` (B=1) matching `ms-pred` `TreeProcessor.dgl_featurize`."""
    atom_symbols = info["atom_symbols"]
    n_atoms = int(info["natoms"])
    parts = [np.vstack([C.element_to_position[el] for el in atom_symbols])]
    if embed_elem_group:
        parts.append(np.vstack([C.element_to_group[el] for el in atom_symbols]))
    if add_hs:
        h_eye = np.eye(C.MAX_H, dtype=np.float32)
        parts.append(h_eye[info["atom_hs"]])
    else:
        parts.append(np.zeros((n_atoms, C.MAX_H), dtype=np.float32))
    h = torch.from_numpy(np.hstack(parts).astype(np.float32, copy=False))

    bonds = info["bonds"]
    btypes = info["bond_types"]
    if len(bonds) > 0:
        u = torch.from_numpy(bonds[:, 0].astype(np.int64, copy=False))
        v = torch.from_numpy(bonds[:, 1].astype(np.int64, copy=False))
        bt = torch.from_numpy(btypes.astype(np.int64, copy=False))
        src = torch.cat([u, v], dim=0)
        dst = torch.cat([v, u], dim=0)
        e_ind = torch.cat([bt, bt], dim=0)
    else:
        src = torch.zeros(0, dtype=torch.long)
        dst = torch.zeros(0, dtype=torch.long)
        e_ind = torch.zeros(0, dtype=torch.long)

    return BatchedGraph(
        h=h,
        n_id=torch.arange(n_atoms, dtype=torch.long),
        src=src,
        dst=dst,
        e_ind=e_ind,
        num_nodes=torch.tensor([n_atoms], dtype=torch.long),
        num_edges=torch.tensor([int(src.numel())], dtype=torch.long),
    )


def batch_graphs(graphs: list[BatchedGraph]) -> BatchedGraph:
    """Concatenate a list of `BatchedGraph` objects into one batched graph with shifted edge indices."""
    if len(graphs) == 1:
        return graphs[0]
    device = graphs[0].device
    num_nodes = torch.cat([g.num_nodes for g in graphs], dim=0)
    num_edges = torch.cat([g.num_edges for g in graphs], dim=0)
    node_counts = torch.tensor([g.total_nodes for g in graphs], device=device, dtype=torch.long)
    edge_counts = torch.tensor([g.total_edges for g in graphs], device=device, dtype=torch.long)
    node_offsets = torch.zeros_like(node_counts)
    if len(graphs) > 1:
        node_offsets[1:] = node_counts[:-1].cumsum(0)
    edge_shift = node_offsets.repeat_interleave(edge_counts)
    src = torch.cat([g.src for g in graphs], dim=0) + edge_shift
    dst = torch.cat([g.dst for g in graphs], dim=0) + edge_shift
    return BatchedGraph(
        h=torch.cat([g.h for g in graphs], dim=0),
        n_id=torch.cat([g.n_id for g in graphs], dim=0),
        src=src,
        dst=dst,
        e_ind=torch.cat([g.e_ind for g in graphs], dim=0),
        num_nodes=num_nodes,
        num_edges=num_edges,
    )


def pad_packed_tensor(inp: torch.Tensor, lengths: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Pad a packed tensor `[sum(lengths), *rest]` into `[B, max(lengths), *rest]`."""
    device = inp.device
    lengths = lengths.to(device=device, dtype=torch.long)
    batch_size = int(lengths.numel())
    if batch_size == 0:
        return inp.new_full((0, 0, *inp.shape[1:]), value)
    max_len = int(lengths.max().item())
    out = inp.new_full((batch_size, max_len, *inp.shape[1:]), value)
    if inp.shape[0] == 0:
        return out
    row_idx = torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(lengths)
    starts = torch.cumsum(lengths, dim=0) - lengths
    col_idx = torch.arange(inp.shape[0], device=device, dtype=torch.long) - starts.repeat_interleave(lengths)
    out[row_idx, col_idx] = inp
    return out


def pack_padded_tensor(inp: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Pack `[B, max_len, *rest]` into `[sum(lengths), *rest]` using boolean mask indexing (GPU-friendly)."""
    device = inp.device
    lengths = lengths.to(device=device, dtype=torch.long)
    if inp.shape[0] == 0:
        return inp.new_empty((0, *inp.shape[2:]))
    max_len = inp.shape[1]
    mask = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0) < lengths.unsqueeze(1)
    return inp[mask]


def avg_pool(bg: BatchedGraph, feat: torch.Tensor) -> torch.Tensor:
    """Average-pool node features `[N_tot, D]` -> `[B, D]`."""
    b = bg.batch_size
    out = feat.new_zeros((b, feat.shape[-1]))
    if feat.shape[0] == 0:
        return out
    g_ids = bg.node_batch_ids()
    out.index_add_(0, g_ids, feat)
    denom = bg.num_nodes.to(dtype=feat.dtype).clamp(min=1.0).unsqueeze(-1)
    return out / denom


def sum_pool(bg: BatchedGraph, feat: torch.Tensor) -> torch.Tensor:
    """Sum-pool node features `[N_tot, D]` -> `[B, D]`."""
    b = bg.batch_size
    out = feat.new_zeros((b, feat.shape[-1]))
    if feat.shape[0] == 0:
        return out
    g_ids = bg.node_batch_ids()
    out.index_add_(0, g_ids, feat)
    return out


def scatter_softmax(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Pure-PyTorch equivalent of `torch_scatter.scatter_softmax(src, index, dim=-1)`."""
    lead = src.shape[:-1]
    max_buf = torch.full((*lead, dim_size), -float("inf"), dtype=src.dtype, device=src.device)
    max_buf.scatter_reduce_(-1, index, src.detach(), reduce="amax", include_self=True)
    max_vals = max_buf.gather(-1, index)
    shifted = src - max_vals
    exp_val = torch.where(torch.isfinite(shifted), torch.exp(shifted), torch.zeros_like(shifted))
    sum_buf = torch.zeros((*lead, dim_size), dtype=src.dtype, device=src.device)
    sum_buf.scatter_add_(-1, index, exp_val)
    denom = sum_buf.gather(-1, index).clamp(min=1e-22)
    return exp_val / denom


def scatter_add_last(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Pure-PyTorch equivalent of `torch_scatter.scatter_add(src, index, dim=-1, dim_size=dim_size)`."""
    out = torch.zeros((*src.shape[:-1], dim_size), dtype=src.dtype, device=src.device)
    out.scatter_add_(-1, index, src)
    return out


def scatter_max_bool_last(valid: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Pure-PyTorch equivalent of `torch_scatter.scatter_max(valid.long(), index, dim=-1, dim_size=dim_size)[0].bool()`."""
    out = torch.zeros((*valid.shape[:-1], dim_size), dtype=torch.int32, device=valid.device)
    out.scatter_add_(-1, index, valid.to(torch.int32))
    return out > 0


def random_walk_pe(bg: BatchedGraph, k: int) -> torch.Tensor:
    """Exact random-walk landing-probability PE matching `ms-pred` `nn_utils.random_walk_pe(g, k, eweight_name='e_ind')`.

    Uses batched block-diagonal dense matmul `(B, M, M)` (exact identity to global sparse/dense
    `adj @ adj` since graphs in a batch have no cross-edges, and ~10x faster on GPU/CPU).
    """
    device = bg.device
    n_tot = bg.total_nodes
    if k <= 0:
        return bg.h.new_zeros((n_tot, 0))
    if n_tot == 0:
        return bg.h.new_zeros((0, k))
    b = bg.batch_size
    max_n = int(bg.num_nodes.max().item())
    if max_n == 0:
        return bg.h.new_zeros((n_tot, k))

    # Row-normalize edge weights: value_norm[row] = sum_{e=(row, col)} e_ind + 1e-30
    e_val = bg.e_ind.to(dtype=torch.float32)
    row_sum = torch.zeros(n_tot, device=device, dtype=torch.float32)
    if bg.total_edges > 0:
        row_sum.index_add_(0, bg.src, e_val)
    e_norm = e_val / (row_sum[bg.src] + 1e-30)

    # Map global node indices to (graph_id, local_idx)
    node_g = bg.node_batch_ids()
    starts = torch.cumsum(bg.num_nodes, dim=0) - bg.num_nodes
    node_local = torch.arange(n_tot, device=device, dtype=torch.long) - starts.repeat_interleave(bg.num_nodes)

    adj = torch.zeros((b, max_n, max_n), device=device, dtype=torch.float32)
    if bg.total_edges > 0:
        eg = node_g[bg.src]
        er = node_local[bg.src]
        ec = node_local[bg.dst]
        adj[eg, er, ec] = e_norm

    diag_idx = torch.arange(max_n, device=device, dtype=torch.long)
    cur = adj
    pe_steps = [cur[:, diag_idx, diag_idx]]
    for _ in range(k - 1):
        cur = torch.bmm(cur, adj)
        pe_steps.append(cur[:, diag_idx, diag_idx])
    pe_dense = torch.stack(pe_steps, dim=-1)  # [B, max_n, k]
    return pe_dense[node_g, node_local]


def msg_passing_frag_graph_hash(bg: BatchedGraph) -> torch.Tensor:
    """Exact match to `ms-pred` `msg_passing_frag_graph_hash` (1-hop weighted sum + graph sum)."""
    n_tot = bg.total_nodes
    h = bg.h
    h_new = h.new_zeros((n_tot, h.shape[-1]))
    if bg.total_edges > 0:
        w = bg.e_ind.to(dtype=h.dtype).unsqueeze(-1)
        h_new.index_add_(0, bg.dst, h[bg.src] * w)
    return sum_pool(bg, h_new)


def frag_to_form_vec(bg: BatchedGraph, add_hs: bool = True, embed_elem_group: bool = True) -> torch.Tensor:
    """Compute `[B, 18]` element-count vectors from batched fragment graphs."""
    heavy = bg.h[:, : C.CHEM_ELEMENT_NUM]
    form_vecs = sum_pool(bg, heavy)
    if add_hs:
        start_id = C.CHEM_ELEMENT_NUM + (C.ELEMENT_GROUP_DIM if embed_elem_group else 0)
        end_id = start_id + C.MAX_H
        h_weights = torch.arange(C.MAX_H, device=bg.device, dtype=bg.h.dtype)
        node_h = (bg.h[:, start_id:end_id] * h_weights).sum(dim=1, keepdim=True)
        form_vecs[:, C.element_to_ind["H"]] = sum_pool(bg, node_h).squeeze(1)
    return form_vecs


def form_vec_to_mass(form_vec: torch.Tensor) -> torch.Tensor:
    """Convert `[..., 18]` formula count vectors to exact monoisotopic masses."""
    mass_vec = torch.tensor(C.VALID_MONO_MASSES, device=form_vec.device, dtype=form_vec.dtype)
    return (form_vec[..., : mass_vec.shape[0]] * mass_vec).sum(dim=-1)


def slice_batched_graph(
    bg: BatchedGraph,
    batch_idx: torch.Tensor,
) -> tuple[BatchedGraph, torch.Tensor, torch.Tensor]:
    """Replicate and reorder subgraphs in `bg` according to `batch_idx` (with duplicates)."""
    device = bg.device
    batch_idx = batch_idx.to(device=device, dtype=torch.long)
    nn_t = bg.num_nodes
    ne_t = bg.num_edges
    k = int(batch_idx.numel())
    if k == 0:
        empty = BatchedGraph(
            h=bg.h.new_empty((0, bg.h.shape[-1])),
            n_id=bg.n_id.new_empty((0,)),
            src=bg.src.new_empty((0,)),
            dst=bg.dst.new_empty((0,)),
            e_ind=bg.e_ind.new_empty((0,)),
            num_nodes=nn_t.new_empty((0,)),
            num_edges=ne_t.new_empty((0,)),
        )
        return empty, nn_t.new_empty((0,)), nn_t.new_empty((0,))

    old_node_off = torch.cumsum(nn_t, dim=0) - nn_t
    old_edge_off = torch.cumsum(ne_t, dim=0) - ne_t

    sizes = nn_t[batch_idx]
    offsets = torch.cumsum(sizes, dim=0) - sizes
    sizes_e = ne_t[batch_idx]
    offsets_e = torch.cumsum(sizes_e, dim=0) - sizes_e

    tot_n = int(sizes.sum().item())
    old_node_idx = (
        torch.arange(tot_n, device=device, dtype=torch.long)
        - offsets.repeat_interleave(sizes)
        + old_node_off[batch_idx].repeat_interleave(sizes)
    )
    new_h = bg.h[old_node_idx]
    new_n_id = bg.n_id[old_node_idx]

    tot_e = int(sizes_e.sum().item())
    if tot_e > 0:
        edge_pos = (
            torch.arange(tot_e, device=device, dtype=torch.long)
            - offsets_e.repeat_interleave(sizes_e)
            + old_edge_off[batch_idx].repeat_interleave(sizes_e)
        )
        edge_j = torch.arange(k, device=device, dtype=torch.long).repeat_interleave(sizes_e)
        old_frag = batch_idx[edge_j]
        new_src = (bg.src[edge_pos] - old_node_off[old_frag]) + offsets[edge_j]
        new_dst = (bg.dst[edge_pos] - old_node_off[old_frag]) + offsets[edge_j]
        new_e_ind = bg.e_ind[edge_pos]
    else:
        new_src = bg.src.new_empty((0,))
        new_dst = bg.dst.new_empty((0,))
        new_e_ind = bg.e_ind.new_empty((0,))

    out = BatchedGraph(
        h=new_h,
        n_id=new_n_id,
        src=new_src,
        dst=new_dst,
        e_ind=new_e_ind,
        num_nodes=sizes,
        num_edges=sizes_e,
    )
    return out, sizes, offsets


def _node_subgraph(bg: BatchedGraph, keep_mask: torch.Tensor) -> tuple[BatchedGraph, torch.Tensor]:
    """Induce subgraph over `keep_mask` nodes (`[N_tot]` bool). Returns `(subg, kept_orig_ids)`."""
    device = bg.device
    kept_orig = torch.nonzero(keep_mask, as_tuple=True)[0]
    n_new = int(kept_orig.numel())
    inv = torch.full((bg.total_nodes,), -1, device=device, dtype=torch.long)
    inv[kept_orig] = torch.arange(n_new, device=device, dtype=torch.long)

    if bg.total_edges > 0:
        e_keep = keep_mask[bg.src] & keep_mask[bg.dst]
        new_src = inv[bg.src[e_keep]]
        new_dst = inv[bg.dst[e_keep]]
        new_e_ind = bg.e_ind[e_keep]
    else:
        new_src = bg.src.new_empty((0,))
        new_dst = bg.dst.new_empty((0,))
        new_e_ind = bg.e_ind.new_empty((0,))

    subg = BatchedGraph(
        h=bg.h[kept_orig],
        n_id=bg.n_id[kept_orig],
        src=new_src,
        dst=new_dst,
        e_ind=new_e_ind,
        num_nodes=torch.tensor([n_new], device=device, dtype=torch.long),
        num_edges=torch.tensor([int(new_src.numel())], device=device, dtype=torch.long),
    )
    return subg, kept_orig


def batched_mask_subgraph(
    bg: BatchedGraph,
    node_mask: torch.Tensor,
    nnodes_new: torch.Tensor,
) -> BatchedGraph:
    """Exact match to `ms-pred` `batched_mask_subgraph`."""
    device = bg.device
    ngraphs = bg.batch_size
    nnodes_new = nnodes_new.to(device=device, dtype=torch.long)
    subg, _ = _node_subgraph(bg, node_mask.bool())
    newgraph_ids = torch.arange(ngraphs, device=device, dtype=torch.long).repeat_interleave(nnodes_new)
    if subg.total_edges > 0:
        f_u = newgraph_ids[subg.src]
        f_v = newgraph_ids[subg.dst]
        intra = f_u == f_v
        edge_frag_ids = f_u[intra]
        num_edges_per_frag = torch.bincount(edge_frag_ids, minlength=ngraphs)
        subg.src = subg.src[intra]
        subg.dst = subg.dst[intra]
        subg.e_ind = subg.e_ind[intra]
    else:
        num_edges_per_frag = torch.zeros(ngraphs, device=device, dtype=torch.long)
    subg.num_nodes = nnodes_new
    subg.num_edges = num_edges_per_frag
    return subg


def connected_components(src: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Pure-PyTorch GPU/CPU connected components via label propagation (zero `torch_scatter`).

    Returns `[num_nodes]` int64: `0` for isolated (degree-0) nodes, `1..C` for components of >=2 nodes.
    """
    device = src.device
    if num_nodes == 0:
        return torch.zeros(0, device=device, dtype=torch.long)
    if src.numel() == 0:
        return torch.zeros(num_nodes, device=device, dtype=torch.long)

    labels = torch.arange(1, num_nodes + 1, device=device, dtype=torch.long)
    while True:
        new_labels = labels.clone()
        new_labels.scatter_reduce_(0, dst, labels[src], reduce="amin", include_self=True)
        new_labels.scatter_reduce_(0, src, labels[dst], reduce="amin", include_self=True)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels

    deg = torch.zeros(num_nodes, device=device, dtype=torch.long)
    ones = torch.ones_like(src)
    deg.scatter_add_(0, src, ones)
    deg.scatter_add_(0, dst, ones)
    iso = deg == 0

    out = torch.zeros(num_nodes, device=device, dtype=torch.long)
    if (~iso).any():
        _, inv = torch.unique(labels[~iso], return_inverse=True)
        out[~iso] = inv + 1
    return out


def np_like_unique(x: torch.Tensor, dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(unique_vals, first_occurrence_indices)` matching `ms-pred` `np_like_unique`."""
    unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
    perm = torch.arange(inverse.size(0), dtype=inverse.dtype, device=inverse.device)
    rev_idx = inverse.new_full((unique.size(dim),), int(perm.max().item()) + 1)
    rev_idx.scatter_reduce_(0, inverse, perm, reduce="amin", include_self=True)
    return unique, rev_idx


def batch_remove_single_atoms(
    frag_batch: BatchedGraph,
    batch_idx: torch.Tensor,
    sel_idx: torch.Tensor,
    map_info: dict[str, torch.Tensor],
) -> tuple[BatchedGraph | None, torch.Tensor | None, dict[str, torch.Tensor] | None]:
    """Pure-PyTorch GPU/CPU equivalent of `ms-pred` `batch_remove_single_atoms`."""
    device = frag_batch.device
    k = int(batch_idx.numel())
    if k == 0:
        return None, None, None

    # 1) Replicate the K selected fragment graphs
    job_batch, sizes, offsets = slice_batched_graph(frag_batch, batch_idx)
    n_tot = job_batch.total_nodes

    # 2) Build removal mask
    global_removed = offsets + sel_idx
    rm_flat = torch.zeros(n_tot, dtype=torch.bool, device=device)
    rm_flat[global_removed] = True

    # 3) Detect cut edges (one endpoint removed, one kept)
    is_cut = rm_flat[job_batch.src] ^ rm_flat[job_batch.dst]
    cut_eids = torch.nonzero(is_cut, as_tuple=True)[0]
    if cut_eids.numel() == 0:
        return None, None, None
    src_c, dst_c = job_batch.src[cut_eids], job_batch.dst[cut_eids]
    rm_src = rm_flat[src_c]
    kept_nodes = torch.where(rm_src, dst_c, src_c)
    bond_types = job_batch.e_ind[cut_eids]

    # 4) Induce kept-node subgraph
    subg, orig_ids = _node_subgraph(job_batch, ~rm_flat)
    if subg.total_nodes == 0 or subg.total_edges == 0:
        return None, None, None

    inv_map = torch.full((n_tot,), -1, dtype=torch.long, device=device)
    inv_map[orig_ids] = torch.arange(orig_ids.numel(), device=device, dtype=torch.long)
    kept_local = inv_map[kept_nodes]

    # 5) Connected components on remaining atoms
    comp_flat = connected_components(subg.src, subg.dst, num_nodes=subg.total_nodes)
    comp_for_cut = comp_flat[kept_local]
    valid_cut_comps = comp_for_cut[comp_for_cut > 0]
    if valid_cut_comps.numel() == 0:
        return None, None, None

    keep_comp_mask = (comp_flat > 0) & torch.isin(comp_flat, valid_cut_comps)
    if not keep_comp_mask.any():
        return None, None, None

    subg, sub_orig_ids = _node_subgraph(subg, keep_comp_mask)
    comp_kept = comp_flat[keep_comp_mask]

    # Relabel surviving components contiguously to [0 .. F-1]
    uniq_comps, comp_0 = torch.unique(comp_kept, return_inverse=True)
    n_frags = int(uniq_comps.numel())
    if n_frags == 0:
        return None, None, None

    # Map each cut edge's component into [0 .. F-1] (invalid / isolated cuts -> -1)
    cut_ok = torch.isin(comp_for_cut, uniq_comps)
    cut_comp_0 = torch.searchsorted(uniq_comps, comp_for_cut[cut_ok])
    cut_bond_types = bond_types[cut_ok]
    cut_kept_nodes = kept_nodes[cut_ok]

    # 6) Permute nodes grouped by component ID [0 .. F-1]
    perm = torch.argsort(comp_0, stable=True)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), device=device, dtype=torch.long)

    comp_sorted = comp_0[perm]
    new_src = inv_perm[subg.src]
    new_dst = inv_perm[subg.dst]
    # Also sort edges by component so slice_batched_graph's contiguous edge offsets hold!
    edge_comp = comp_sorted[new_src]
    edge_perm = torch.argsort(edge_comp, stable=True)
    new_src = new_src[edge_perm]
    new_dst = new_dst[edge_perm]
    new_e_ind = subg.e_ind[edge_perm]

    batched_num_nodes = torch.bincount(comp_sorted, minlength=n_frags)
    batched_num_edges = torch.bincount(edge_comp[edge_perm], minlength=n_frags)

    out_g = BatchedGraph(
        h=subg.h[perm],
        n_id=subg.n_id[perm],
        src=new_src,
        dst=new_dst,
        e_ind=new_e_ind,
        num_nodes=batched_num_nodes,
        num_edges=batched_num_edges,
    )

    # 7) Aggregate broken bond orders and mapped metadata per component
    bb_sum = torch.zeros(n_frags, device=device, dtype=torch.float32)
    bb_sum.scatter_add_(0, cut_comp_0, cut_bond_types.to(torch.float32))
    broken_bonds = torch.floor(bb_sum / 2.0)

    job_idx_map = torch.arange(k, device=device, dtype=torch.long).repeat_interleave(sizes)
    cut_jobs = job_idx_map[cut_kept_nodes]
    mapped_info: dict[str, torch.Tensor] = {}
    for key, info in map_info.items():
        src_vals = info[cut_jobs]
        out_v = torch.full((n_frags,), -1, device=device, dtype=src_vals.dtype)
        out_v.scatter_reduce_(0, cut_comp_0, src_vals, reduce="amax", include_self=False)
        mapped_info[key] = out_v

    return out_g, broken_bonds, mapped_info
