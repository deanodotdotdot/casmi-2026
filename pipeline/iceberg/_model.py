"""Pure-PyTorch ICEBERG 2.1 two-stage model (`IcebergGen` + `IcebergInten` + `IcebergJoint`).

Vendored from coleygroup/ms-pred (MIT License, LICENSE-ms-pred.txt) at commit
e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6, rewritten in pure PyTorch with ZERO dependency on
DGL, torch_scatter, pygmtools, einops, or PyTorch Lightning.

Key properties:
  1. Loads official MIT-licensed MassSpecGym ICEBERG 2.1 (`msg_all`) checkpoints
     (`gen/best.ckpt` and `inten_contr/best.ckpt`) with `weights_only=True, strict=True`.
  2. Optional `timstof_conditioning=True` adds a 5th instrument row `timsTOF` = `[0, 1, 0, 0, 1]`
     (QTOF + `is_timstof`) and expands `gnn.input_project` by 1 zero-initialized column so step-0
     predictions satisfy `timsTOF == QTOF` bit-for-bit.
  3. Optional `allow_root_adduct_loss=True` unlocks `k=+1` (`[M+H]+`) on the unshifted channel for
     `[M+NH4]+`/`[M+Na]+`/`[M+K]+` and `k=-1` (`[M-H]-`) for `[M+CHO2]-`/`[M+Cl]-` at `broken=0`.
  4. Saves and loads unified `iceberg_timstof_v1` checkpoints with plain `torch.load(..., weights_only=True)`
     and `strict=True` (no PosixPath or Lightning objects in checkpoints).
"""
from __future__ import annotations

import copy
import math
import pathlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _chem as C
from . import _graph as G

UPPER_LIMIT = 1500.0
MERGE_NUM_BINS = 150000  # 0.01 Da coalescing resolution matching pipeline/glacier
STORE_TOP = 256


@dataclass
class IcebergSimulation:
    smiles: str
    adduct: str
    energy: float
    instrument: str
    mz: np.ndarray            # merged peaks, ascending (0.01 Da coalesced)
    intensity: np.ndarray     # non-negative model intensities
    rows_mz: np.ndarray       # positive fragment-level m/z rows before coalescing
    rows_intensity: np.ndarray
    n_frags: int


# --------------------------------------------------------------------------------------------- building blocks


class FourierFeaturizerAbsoluteSines(nn.Module):
    """Exact match to `ms-pred` `form_embedder.FourierFeaturizerAbsoluteSines`."""

    MAX_COUNT_INT = 255
    NUM_EXTRA_EMBEDDINGS = 1

    def __init__(self) -> None:
        super().__init__()
        num_freqs = int(np.ceil(np.log2(self.MAX_COUNT_INT))) + 2
        freqs = (0.5 ** torch.arange(num_freqs, dtype=torch.float32))[2:]
        freqs_time_2pi = 2.0 * math.pi * freqs
        self.embedding_dim = int(freqs_time_2pi.shape[0])  # 8
        self._extra_embeddings = nn.Parameter(torch.zeros(self.NUM_EXTRA_EMBEDDINGS, self.embedding_dim))
        args = torch.arange(self.MAX_COUNT_INT, dtype=torch.float32)[:, None] * freqs_time_2pi[None, :]
        self.register_buffer("int_to_feat_matrix", torch.abs(torch.sin(args)).float())

    @property
    def num_dim(self) -> int:
        return int(self.int_to_feat_matrix.shape[1])

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        orig_shape = tensor.shape
        t = tensor.clone()
        extra_mask = t >= self.MAX_COUNT_INT
        if extra_mask.any():
            t = torch.where(
                extra_mask,
                torch.clamp(t, min=self.MAX_COUNT_INT, max=self.MAX_COUNT_INT + self.NUM_EXTRA_EMBEDDINGS - 1),
                t,
            )
        t_long = t.long().clamp(min=0)
        out = torch.empty((*orig_shape, self.embedding_dim), device=tensor.device, dtype=self.int_to_feat_matrix.dtype)
        norm_idx = t_long[~extra_mask]
        out[~extra_mask] = self.int_to_feat_matrix[norm_idx]
        if extra_mask.any():
            out[extra_mask] = self._extra_embeddings[t_long[extra_mask] - self.MAX_COUNT_INT]
        return out.reshape(*orig_shape[:-1], -1)


class GatedGraphConv(nn.Module):
    """Pure-PyTorch equivalent of `ms-pred` `dgl_modules.GatedGraphConv` (exact state_dict keys)."""

    def __init__(self, in_feats: int, out_feats: int, n_steps: int, n_etypes: int, bias: bool = True) -> None:
        super().__init__()
        self._in_feats = int(in_feats)
        self._out_feats = int(out_feats)
        self._n_steps = int(n_steps)
        self._n_etypes = int(n_etypes)
        self.linears = nn.ModuleList([nn.Linear(out_feats, out_feats) for _ in range(n_etypes)])
        self.gru = nn.GRUCell(out_feats, out_feats, bias=bias)

    def forward(self, bg: G.BatchedGraph, feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[1] < self._out_feats:
            pad = feat.new_zeros((feat.shape[0], self._out_feats - feat.shape[1]))
            feat = torch.cat([feat, pad], dim=-1)
        src = bg.src
        dst = bg.dst
        etypes = bg.e_ind
        n_nodes = feat.shape[0]
        # Pre-partition edges by bond type once per forward call
        type_edges = []
        if src.numel() > 0:
            for i in range(self._n_etypes):
                mask = etypes == i
                if mask.any():
                    type_edges.append((i, src[mask], dst[mask]))
        for _ in range(self._n_steps):
            a = feat.new_zeros((n_nodes, self._out_feats))
            for i, s_i, d_i in type_edges:
                msg = self.linears[i](feat[s_i])
                a.index_add_(0, d_i, msg)
            feat = self.gru(a, feat)
        return feat


class GGNNWrapper(nn.Module):
    """Preserves exact state_dict nesting `gnn.gnn.model.{linears,gru}` of `ms-pred` `MoleculeGNN`."""

    def __init__(self, hidden_size: int, edge_feats: int, num_step_message_passing: int) -> None:
        super().__init__()
        self.model = GatedGraphConv(
            in_feats=hidden_size,
            out_feats=hidden_size,
            n_steps=num_step_message_passing,
            n_etypes=edge_feats,
        )

    def forward(self, bg: G.BatchedGraph, feat: torch.Tensor) -> torch.Tensor:
        return self.model(bg, feat)


class MoleculeGNN(nn.Module):
    """Pure-PyTorch equivalent of `ms-pred` `MoleculeGNN` for `mpnn_type='GGNN'`, `set_layers=0`."""

    def __init__(
        self,
        hidden_size: int,
        num_step_message_passing: int,
        gnn_node_feats: int,
        gnn_edge_feats: int = C.MAX_BONDS,
        mpnn_type: str = "GGNN",
        set_transform_layers: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mpnn_type != "GGNN":
            raise ValueError(f"Only mpnn_type='GGNN' is vendored; got {mpnn_type!r}")
        if set_transform_layers != 0:
            raise ValueError(f"Only set_transform_layers=0 is vendored; got {set_transform_layers}")
        self.hidden_size = int(hidden_size)
        self.gnn_node_feats = int(gnn_node_feats)
        self.gnn_edge_feats = int(gnn_edge_feats)
        self.num_step_message_passing = int(num_step_message_passing)
        self.input_project = nn.Linear(self.gnn_node_feats, self.hidden_size)
        self.gnn = GGNNWrapper(
            hidden_size=self.hidden_size,
            edge_feats=self.gnn_edge_feats,
            num_step_message_passing=self.num_step_message_passing,
        )

    def forward(self, bg: G.BatchedGraph) -> torch.Tensor:
        h_init = self.input_project(bg.h)
        return self.gnn(bg, h_init)


class MLPBlocks(nn.Module):
    """Exact match to `ms-pred` `nn_utils.MLPBlocks`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        output_size: int | None = None,
        use_residuals: bool = False,
    ) -> None:
        super().__init__()
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(max(0, num_layers - 1))])
        self.output_size = output_size
        self.output_layer = nn.Linear(hidden_size, output_size) if output_size is not None else None
        self.use_residuals = bool(use_residuals)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout_layer(self.activation(self.input_layer(x)))
        old_op = out
        for layer in self.layers:
            out = self.dropout_layer(self.activation(layer(out)))
            if self.use_residuals:
                out = out + old_op
                old_op = out
        if self.output_layer is not None:
            out = self.output_layer(out)
        return out


class IcebergTransformerLayer(nn.Module):
    """Standard post-LN TransformerEncoderLayer matching `ms-pred` `transformer_layer.TransformerEncoderLayer`."""

    def __init__(self, d_model: int, nhead: int = 8, dim_feedforward: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        sa = self.self_attn(src, src, src, key_padding_mask=src_key_padding_mask, need_weights=False)[0]
        x = self.norm1(src + self.dropout1(sa))
        ff = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm2(x + self.dropout2(ff))


def _collision_pe(
    collision_engs: torch.Tensor,
    denominators: torch.Tensor,
    merged_embed: torch.Tensor,
) -> torch.Tensor:
    ce_f = collision_engs.float()
    is_nan = torch.isnan(ce_f)
    safe_ce = torch.where(is_nan, torch.zeros_like(ce_f), ce_f)
    ce = safe_ce.unsqueeze(1) / denominators.unsqueeze(0)
    emb = torch.cat((torch.sin(ce), torch.cos(ce)), dim=1)
    return torch.where(is_nan.unsqueeze(1), merged_embed.unsqueeze(0), emb)


def _expand_linear_in(layer: nn.Linear, extra_in: int) -> nn.Linear:
    new = nn.Linear(layer.in_features + extra_in, layer.out_features, bias=layer.bias is not None)
    with torch.no_grad():
        new.weight[:, : layer.in_features].copy_(layer.weight)
        new.weight[:, layer.in_features :].zero_()
        if layer.bias is not None:
            new.bias.copy_(layer.bias)
    return new


def _filter_gnn_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Ensure `gnn.*` and `root_module.*` stay consistent when loading Lightning checkpoints."""
    return {k: v for k, v in sd.items() if not k.startswith("root_module.")}


# --------------------------------------------------------------------------------------------- Stage 1: IcebergGen


class IcebergGen(nn.Module):
    """Pure-PyTorch port of `ms-pred` ICEBERG 2.1 `FragGNN` (autoregressive depth-3 DAG generator)."""

    def __init__(
        self,
        hidden_size: int = 512,
        layers: int = 6,
        set_layers: int = 0,
        dropout: float = 0.2,
        mpnn_type: str = "GGNN",
        pool_op: str = "avg",
        node_feats: int = 46,
        pe_embed_k: int = 14,
        max_broken: int = C.MAX_BROKEN_BONDS,
        root_encode: str = "gnn",
        inject_early: bool = False,
        embed_adduct: bool = True,
        embed_collision: bool = True,
        embed_instrument: bool = True,
        embed_elem_group: bool = True,
        encode_forms: bool = True,
        add_hs: bool = True,
        timstof_conditioning: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if pool_op != "avg" or root_encode != "gnn" or inject_early:
            raise ValueError(f"Unsupported IcebergGen config: pool_op={pool_op}, root_encode={root_encode}, inject_early={inject_early}")
        self.config: dict[str, Any] = {
            "hidden_size": int(hidden_size),
            "layers": int(layers),
            "set_layers": int(set_layers),
            "dropout": float(dropout),
            "mpnn_type": str(mpnn_type),
            "pool_op": str(pool_op),
            "node_feats": int(node_feats),
            "pe_embed_k": int(pe_embed_k),
            "max_broken": int(max_broken),
            "root_encode": str(root_encode),
            "inject_early": bool(inject_early),
            "embed_adduct": bool(embed_adduct),
            "embed_collision": bool(embed_collision),
            "embed_instrument": bool(embed_instrument),
            "embed_elem_group": bool(embed_elem_group),
            "encode_forms": bool(encode_forms),
            "add_hs": bool(add_hs),
            "timstof_conditioning": bool(timstof_conditioning),
        }
        self.hidden_size = int(hidden_size)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.node_feats = int(node_feats)
        self.pe_embed_k = int(pe_embed_k)
        self.embed_adduct = bool(embed_adduct)
        self.embed_collision = bool(embed_collision)
        self.embed_instrument = bool(embed_instrument)
        self.embed_elem_group = bool(embed_elem_group)
        self.encode_forms = bool(encode_forms)
        self.add_hs = bool(add_hs)
        self.timstof_conditioning = bool(timstof_conditioning)

        self.max_broken = int(max_broken) + 1
        self.broken_clamp = int(max_broken)
        self.register_buffer("broken_onehot", torch.eye(self.max_broken))

        self.formula_in_dim = 0
        if self.encode_forms:
            self.embedder = FourierFeaturizerAbsoluteSines()
            self.formula_dim = C.CHEM_ELEMENT_NUM
            self.formula_in_dim = self.formula_dim * self.embedder.num_dim * 2

        adduct_shift = 0
        if self.embed_adduct:
            add_mat = torch.from_numpy(C.build_adduct_embedder(self.embed_elem_group))
            self.register_buffer("adduct_embedder", add_mat)
            adduct_shift = int(add_mat.shape[1])

        collision_shift = 0
        if self.embed_collision:
            pe_dim = C.COLLISION_PE_DIM
            pe_power = 2.0 * torch.arange(pe_dim // 2, dtype=torch.float32) / pe_dim
            self.register_buffer(
                "collision_embedder_denominators",
                torch.pow(float(C.COLLISION_PE_SCALAR), pe_power),
            )
            self.register_buffer("collision_embed_merged", torch.zeros(pe_dim))
            collision_shift = pe_dim

        instrument_shift = 0
        if self.embed_instrument:
            inst_mat = torch.from_numpy(C.build_instrument_embedder(self.timstof_conditioning))
            self.register_buffer("instrument_embedder", inst_mat)
            instrument_shift = int(inst_mat.shape[1])

        self.gnn = MoleculeGNN(
            hidden_size=self.hidden_size,
            num_step_message_passing=self.layers,
            gnn_node_feats=self.node_feats + adduct_shift + collision_shift + instrument_shift,
            gnn_edge_feats=C.MAX_BONDS,
            mpnn_type=mpnn_type,
            set_transform_layers=set_layers,
            dropout=self.dropout,
        )
        # Note: in ms-pred FragGNN (root_encode='gnn', inject_early=False), root_module IS gnn.
        self.output_map = MLPBlocks(
            input_size=self.hidden_size * 3 + self.max_broken + self.formula_in_dim,
            hidden_size=self.hidden_size,
            output_size=1,
            dropout=self.dropout,
            num_layers=1,
            use_residuals=True,
        )

    def _concat_node_conds(
        self,
        bg: G.BatchedGraph,
        adducts: torch.Tensor | None,
        collision_engs: torch.Tensor,
        instruments: torch.Tensor | None,
        ind_maps: torch.Tensor | None = None,
    ) -> G.BatchedGraph:
        parts = [bg.h]
        counts = bg.num_nodes
        if self.embed_adduct:
            assert adducts is not None
            ea = self.adduct_embedder[adducts.long()]
            if ind_maps is not None:
                ea = ea[ind_maps]
            parts.append(ea.repeat_interleave(counts, dim=0))
        if self.embed_collision:
            ec = _collision_pe(collision_engs, self.collision_embedder_denominators, self.collision_embed_merged)
            if ind_maps is not None:
                ec = ec[ind_maps]
            parts.append(ec.repeat_interleave(counts, dim=0))
        if self.embed_instrument:
            assert instruments is not None
            ei = self.instrument_embedder[instruments.long()]
            if ind_maps is not None:
                ei = ei[ind_maps]
            parts.append(ei.repeat_interleave(counts, dim=0))
        return bg.clone_with_h(torch.cat(parts, dim=-1).float())

    def forward_logits(
        self,
        frag_graphs: G.BatchedGraph,
        root_graphs: G.BatchedGraph,
        ind_maps: torch.Tensor,
        broken: torch.Tensor,
        collision_engs: torch.Tensor,
        adducts: torch.Tensor | None = None,
        instruments: torch.Tensor | None = None,
        root_forms: torch.Tensor | None = None,
        frag_forms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict raw per-atom leaving logits `[F, max_frag_atoms]` (before sigmoid)."""
        root_in = self._concat_node_conds(root_graphs, adducts, collision_engs, instruments, ind_maps=None)
        root_node_emb = self.gnn(root_in)
        root_emb = G.avg_pool(root_graphs, root_node_emb)  # [B, H]

        ext_root = root_emb[ind_maps]  # [F, H]
        exp_num = frag_graphs.num_nodes
        ext_root_atoms = ext_root.repeat_interleave(exp_num, dim=0)

        frag_in = self._concat_node_conds(frag_graphs, adducts, collision_engs, instruments, ind_maps=ind_maps)
        frag_node_emb = self.gnn(frag_in)
        avg_frags = G.avg_pool(frag_graphs, frag_node_emb)
        ext_frag_atoms = avg_frags.repeat_interleave(exp_num, dim=0)

        br = torch.clamp(broken, min=0, max=self.broken_clamp).long()
        broken_oh = self.broken_onehot[br.repeat_interleave(exp_num, dim=0)]

        mlp_parts = [ext_root_atoms, ext_root_atoms - ext_frag_atoms, frag_node_emb, broken_oh]
        if self.encode_forms:
            assert root_forms is not None and frag_forms is not None
            root_exp = root_forms[ind_maps]
            diffs = (root_exp - frag_forms).clamp(min=0)
            form_enc = self.embedder(frag_forms).repeat_interleave(exp_num, dim=0)
            diff_enc = self.embedder(diffs).repeat_interleave(exp_num, dim=0)
            mlp_parts.extend([form_enc, diff_enc])

        logits = self.output_map(torch.cat(mlp_parts, dim=-1))
        padded = G.pad_packed_tensor(logits, exp_num, value=-1e4).squeeze(-1)
        return padded

    def forward(
        self,
        frag_graphs: G.BatchedGraph,
        root_graphs: G.BatchedGraph,
        ind_maps: torch.Tensor,
        broken: torch.Tensor,
        collision_engs: torch.Tensor,
        adducts: torch.Tensor | None = None,
        instruments: torch.Tensor | None = None,
        root_forms: torch.Tensor | None = None,
        frag_forms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict per-atom leaving probabilities `[F, max_frag_atoms]` (masked to 0 on padding)."""
        logits = self.forward_logits(
            frag_graphs, root_graphs, ind_maps, broken, collision_engs,
            adducts=adducts, instruments=instruments, root_forms=root_forms, frag_forms=frag_forms,
        )
        probs = torch.sigmoid(logits)
        valid = torch.arange(probs.shape[1], device=probs.device)[None, :] < frag_graphs.num_nodes[:, None]
        return probs * valid.to(probs.dtype)

    @torch.no_grad()
    def predict_batch(
        self,
        mol_infos: list[dict[str, Any]],
        collision_engs: list[float],
        adducts: list[str],
        instruments: list[str],
        *,
        max_nodes: int = 100,
        threshold: float = 0.0,
        device: str | torch.device = "cpu",
        root_graphs_cpu: list[G.BatchedGraph] | None = None,
    ) -> tuple[dict[str, torch.Tensor], G.BatchedGraph]:
        """Batched autoregressive depth-3 DAG prediction matching `ms-pred` `FragGNN.predict_mol`."""
        dev = torch.device(device)
        batch_size = len(mol_infos)
        assert batch_size > 0

        if root_graphs_cpu is None:
            root_graphs_cpu = [
                G.featurize_mol_graph(info, add_hs=self.add_hs, embed_elem_group=self.embed_elem_group)
                for info in mol_infos
            ]
        root_base = G.batch_graphs(root_graphs_cpu).to(dev)
        if self.pe_embed_k > 0:
            root_pe = G.random_walk_pe(root_base, self.pe_embed_k)
            root_with_pe = root_base.clone_with_h(torch.cat([root_base.h, root_pe], dim=-1))
        else:
            root_with_pe = root_base

        root_form_vec = torch.from_numpy(
            np.stack([info["root_form_vec"] for info in mol_infos], axis=0)
        ).to(dev, dtype=torch.float32)

        inst_map = C.instrument2onehot_pos_timstof if self.timstof_conditioning else C.instrument2onehot_pos
        adduct_ids = torch.tensor(
            [C.ion2onehot_pos[C.normalize_iceberg_adduct(a)] for a in adducts], device=dev, dtype=torch.long
        )
        inst_ids = torch.tensor(
            [inst_map[C.normalize_iceberg_instrument(i, self.timstof_conditioning)] for i in instruments],
            device=dev, dtype=torch.long,
        )
        ce_t = torch.tensor([float("nan") if e is None else float(e) for e in collision_engs], device=dev, dtype=torch.float32)

        natoms = root_base.num_nodes.clone()
        max_atoms = int(natoms.max().item())
        frags_bin = torch.arange(max_atoms, device=dev)[None, :] < natoms[:, None]  # [B, max_atoms]
        mol_batch_ids = torch.arange(batch_size, device=dev, dtype=torch.long)
        broken_nums = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        frag_form_vecs = root_form_vec
        accu_prob = torch.ones(batch_size, device=dev, dtype=torch.float32)

        all_pred_prob = torch.zeros((batch_size, max_nodes), device=dev, dtype=torch.float32)
        all_pred_broken = torch.zeros((batch_size, max_nodes), device=dev, dtype=torch.float32)
        all_pred_frags = torch.zeros((batch_size, max_nodes, max_atoms), device=dev, dtype=torch.bool)
        all_pred_mass = torch.zeros((batch_size, max_nodes), device=dev, dtype=torch.float64)
        all_pred_forms = torch.zeros((batch_size, max_nodes, C.CHEM_ELEMENT_NUM), device=dev, dtype=torch.float32)

        all_pred_prob[:, 0] = 1.0
        all_pred_frags[:, 0, :] = frags_bin
        all_pred_mass[:, 0] = G.form_vec_to_mass(root_form_vec.double())
        all_pred_forms[:, 0, :] = root_form_vec

        # Un-PE'd base graphs are carried for exact hash & atom removal; PE is added fresh before forward
        frag_base = root_base
        base_h_dim = int(root_base.h.shape[1])
        all_pred_hash = torch.zeros((batch_size, max_nodes, base_h_dim), device=dev, dtype=torch.float32)
        all_pred_hash[:, 0, :] = G.msg_passing_frag_graph_hash(frag_base)

        batch_ar = torch.arange(batch_size, device=dev, dtype=torch.long)

        for _depth in range(C.MAX_TREE_DEPTH):
            if self.pe_embed_k > 0:
                pe = G.random_walk_pe(frag_base, self.pe_embed_k)
                frag_in = frag_base.clone_with_h(torch.cat([frag_base.h, pe], dim=-1))
            else:
                frag_in = frag_base

            pred_leaving = self.forward(
                frag_graphs=frag_in,
                root_graphs=root_with_pe,
                ind_maps=mol_batch_ids,
                broken=broken_nums,
                collision_engs=ce_t,
                adducts=adduct_ids if self.embed_adduct else None,
                instruments=inst_ids if self.embed_instrument else None,
                root_forms=root_form_vec,
                frag_forms=frag_form_vecs,
            )  # [F, cur_max_atoms]

            cur_max_atoms = int(pred_leaving.shape[1])
            step_probs = accu_prob.unsqueeze(-1) * pred_leaving  # [F, cur_max_atoms]
            graph_batch_sizes = torch.bincount(mol_batch_ids, minlength=batch_size)
            padded_probs = G.pad_packed_tensor(step_probs, graph_batch_sizes, value=0.0).reshape(batch_size, -1)

            temp_prev_prob = torch.cat((all_pred_prob, padded_probs), dim=1)
            k_cand = min(max_nodes * 2, int(temp_prev_prob.shape[1]))
            prev_kept_indices = torch.argsort(temp_prev_prob, dim=1, descending=True, stable=True)[:, :k_cand]

            kept_vals = temp_prev_prob[batch_ar.unsqueeze(-1), prev_kept_indices]
            select_mask = (prev_kept_indices >= max_nodes) & (kept_vals > threshold)
            select_b, select_pos = select_mask.nonzero(as_tuple=True)
            if select_b.numel() == 0:
                break

            sel_idx = prev_kept_indices[select_b, select_pos] - max_nodes
            sel_prob = padded_probs[select_b, sel_idx]
            offsets_f = torch.cumsum(graph_batch_sizes, dim=0) - graph_batch_sizes
            frag_batch_idx = offsets_f[select_b] + (sel_idx // cur_max_atoms)
            atom_local_idx = sel_idx % cur_max_atoms
            # Safety guard: atom_local_idx must be < num_nodes of that fragment
            ok_atom = atom_local_idx < frag_base.num_nodes[frag_batch_idx]
            if not ok_atom.all():
                select_b = select_b[ok_atom]
                sel_prob = sel_prob[ok_atom]
                frag_batch_idx = frag_batch_idx[ok_atom]
                atom_local_idx = atom_local_idx[ok_atom]
                if select_b.numel() == 0:
                    break

            broken_per_frag = broken_nums[frag_batch_idx]
            new_frag_base, broken_orders, new_info = G.batch_remove_single_atoms(
                frag_base,
                frag_batch_idx,
                atom_local_idx,
                {"sel_prob": sel_prob, "mol_batch_id": select_b, "broken_bonds": broken_per_frag},
            )
            if new_frag_base is None or broken_orders is None or new_info is None:
                break
            broken_orders = broken_orders + new_info["broken_bonds"]

            new_mol_ids = new_info["mol_batch_id"]
            count_per_mol = torch.bincount(new_mol_ids, minlength=batch_size)
            max_new = int(count_per_mol.max().item())
            if max_new == 0:
                break

            # Sort new fragments by mol_batch_id so pad_packed_tensor aligns cleanly
            mol_order = torch.argsort(new_mol_ids, stable=True)
            if not torch.equal(mol_order, torch.arange(mol_order.numel(), device=dev)):
                new_frag_base, _, _ = G.slice_batched_graph(new_frag_base, mol_order)
                broken_orders = broken_orders[mol_order]
                new_info = {k: v[mol_order] for k, v in new_info.items()}
                new_mol_ids = new_info["mol_batch_id"]

            # Build binary atom membership masks for new fragments
            frag_pos = torch.arange(new_mol_ids.numel(), device=dev) - (
                torch.cumsum(count_per_mol, dim=0) - count_per_mol
            ).repeat_interleave(count_per_mol)
            frag_ids_per_node = new_frag_base.node_batch_ids()
            mol_per_node = new_mol_ids[frag_ids_per_node]
            pos_per_node = frag_pos[frag_ids_per_node]
            new_frags_bin = torch.zeros((batch_size, max_new, max_atoms), device=dev, dtype=torch.bool)
            new_frags_bin[mol_per_node, pos_per_node, new_frag_base.n_id] = True
            temp_new_frags = torch.cat((all_pred_frags, new_frags_bin), dim=1)

            new_accu_prob = G.pad_packed_tensor(new_info["sel_prob"], count_per_mol, value=0.0)
            temp_new_prob = torch.cat((all_pred_prob, new_accu_prob), dim=1)

            new_frag_hash = G.msg_passing_frag_graph_hash(new_frag_base)
            temp_hash = torch.cat(
                (all_pred_hash, G.pad_packed_tensor(new_frag_hash, count_per_mol, value=0.0)), dim=1
            )

            # Deduplicate per-molecule by fragment structural hash (preserving highest-prob / earliest)
            tmp_max_frag = max_nodes + max_new
            frag_id_b = batch_ar.unsqueeze(-1).expand(-1, tmp_max_frag)
            hash_keys = torch.cat((frag_id_b.unsqueeze(-1).float(), temp_hash), dim=-1).reshape(-1, base_h_dim + 1)
            _, uniq_inv = G.np_like_unique(hash_keys, dim=0)
            uniq_mask = torch.zeros_like(temp_new_prob, dtype=torch.bool)
            uniq_mask[uniq_inv // tmp_max_frag, uniq_inv % tmp_max_frag] = True
            temp_new_prob = torch.where((~uniq_mask) & (temp_new_prob > 0), torch.full_like(temp_new_prob, -1.0), temp_new_prob)

            new_kept = torch.argsort(temp_new_prob, dim=1, descending=True, stable=True)[:, :max_nodes]
            all_pred_prob = torch.gather(temp_new_prob, 1, new_kept)
            b_exp = batch_ar.unsqueeze(1).expand(-1, max_nodes)
            all_pred_frags = temp_new_frags[b_exp, new_kept]

            new_bb = G.pad_packed_tensor(broken_orders, count_per_mol, value=0.0)
            temp_new_bb = torch.cat((all_pred_broken, new_bb), dim=1)
            all_pred_broken = torch.gather(temp_new_bb, 1, new_kept)

            # Select newly promoted fragments to expand at next depth
            is_new_kept = (new_kept >= max_nodes) & (all_pred_prob > threshold)
            t_b, t_pos = is_new_kept.nonzero(as_tuple=True)
            if t_b.numel() == 0:
                break
            temp_offset = torch.cumsum(count_per_mol, dim=0) - count_per_mol
            new_kept_flat = (new_kept[t_b, t_pos] - max_nodes) + temp_offset[t_b]

            frag_base, _, _ = G.slice_batched_graph(new_frag_base, new_kept_flat)
            mol_batch_ids = new_mol_ids[new_kept_flat]
            broken_nums = broken_orders[new_kept_flat]
            accu_prob = new_info["sel_prob"][new_kept_flat]
            frag_form_vecs = G.frag_to_form_vec(frag_base, add_hs=self.add_hs, embed_elem_group=self.embed_elem_group)

            # Update mass, formula vectors, and hashes for kept entries
            prev_mass = all_pred_mass.clone()
            prev_forms = all_pred_forms.clone()
            prev_hash = all_pred_hash.clone()
            rerank_mask = new_kept < max_nodes
            rr_b, rr_pos = rerank_mask.nonzero(as_tuple=True)
            all_pred_mass[rr_b, rr_pos] = prev_mass[rr_b, new_kept[rr_b, rr_pos]]
            all_pred_forms[rr_b, rr_pos] = prev_forms[rr_b, new_kept[rr_b, rr_pos]]
            all_pred_hash[rr_b, rr_pos] = prev_hash[rr_b, new_kept[rr_b, rr_pos]]

            all_pred_mass[t_b, t_pos] = G.form_vec_to_mass(frag_form_vecs.double())
            all_pred_forms[t_b, t_pos] = frag_form_vecs
            all_pred_hash[t_b, t_pos] = new_frag_hash[new_kept_flat]

        nfrags = (all_pred_prob > threshold).sum(dim=-1).clamp(min=1)
        out = {
            "frags": all_pred_frags,
            "probs": all_pred_prob,
            "brokens": all_pred_broken,
            "masses_no_adduct": all_pred_mass,
            "frag_form_vecs": all_pred_forms,
            "root_form_vec": root_form_vec,
            "natoms": natoms,
            "nfrags": nfrags,
        }
        return out, root_base


# --------------------------------------------------------------------------------------------- Stage 2: IcebergInten


class IcebergInten(nn.Module):
    """Pure-PyTorch port of `ms-pred` ICEBERG 2.1 `IntenGNN` (fragment-DAG intensity predictor)."""

    def __init__(
        self,
        hidden_size: int = 256,
        gnn_layers: int = 4,
        mlp_layers: int = 1,
        set_layers: int = 0,
        dropout: float = 0.1,
        mpnn_type: str = "GGNN",
        pool_op: str = "avg",
        node_feats: int = 32,
        pe_embed_k: int = 0,
        max_broken: int = C.MAX_BROKEN_BONDS,
        frag_set_layers: int = 3,
        root_encode: str = "gnn",
        inject_early: bool = False,
        embed_adduct: bool = True,
        embed_collision: bool = True,
        embed_elem_group: bool = True,
        embed_instrument: bool = True,
        include_unshifted_mz: bool = True,
        encode_forms: bool = True,
        add_hs: bool = True,
        timstof_conditioning: bool = False,
        allow_root_adduct_loss: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if pool_op != "avg" or root_encode != "gnn" or inject_early:
            raise ValueError(f"Unsupported IcebergInten config: pool_op={pool_op}, root_encode={root_encode}, inject_early={inject_early}")
        self.config: dict[str, Any] = {
            "hidden_size": int(hidden_size),
            "gnn_layers": int(gnn_layers),
            "mlp_layers": int(mlp_layers),
            "set_layers": int(set_layers),
            "dropout": float(dropout),
            "mpnn_type": str(mpnn_type),
            "pool_op": str(pool_op),
            "node_feats": int(node_feats),
            "pe_embed_k": int(pe_embed_k),
            "max_broken": int(max_broken),
            "frag_set_layers": int(frag_set_layers),
            "root_encode": str(root_encode),
            "inject_early": bool(inject_early),
            "embed_adduct": bool(embed_adduct),
            "embed_collision": bool(embed_collision),
            "embed_elem_group": bool(embed_elem_group),
            "embed_instrument": bool(embed_instrument),
            "include_unshifted_mz": bool(include_unshifted_mz),
            "encode_forms": bool(encode_forms),
            "add_hs": bool(add_hs),
            "timstof_conditioning": bool(timstof_conditioning),
            "allow_root_adduct_loss": bool(allow_root_adduct_loss),
        }
        self.hidden_size = int(hidden_size)
        self.gnn_layers = int(gnn_layers)
        self.mlp_layers = int(mlp_layers)
        self.frag_set_layers = int(frag_set_layers)
        self.dropout = float(dropout)
        self.node_feats = int(node_feats)
        self.pe_embed_k = int(pe_embed_k)
        self.embed_adduct = bool(embed_adduct)
        self.embed_collision = bool(embed_collision)
        self.embed_elem_group = bool(embed_elem_group)
        self.embed_instrument = bool(embed_instrument)
        self.include_unshifted_mz = bool(include_unshifted_mz)
        self.encode_forms = bool(encode_forms)
        self.add_hs = bool(add_hs)
        self.timstof_conditioning = bool(timstof_conditioning)
        self.allow_root_adduct_loss = bool(allow_root_adduct_loss)

        self.max_broken = int(max_broken) + 1
        self.broken_clamp = int(max_broken)
        self.register_buffer("broken_onehot", torch.eye(self.max_broken))

        self.formula_in_dim = 0
        if self.encode_forms:
            self.embedder = FourierFeaturizerAbsoluteSines()
            self.formula_dim = C.CHEM_ELEMENT_NUM
            self.formula_in_dim = self.formula_dim * self.embedder.num_dim * 2

        adduct_shift = 0
        if self.embed_adduct:
            add_mat = torch.from_numpy(C.build_adduct_embedder(self.embed_elem_group))
            self.register_buffer("adduct_embedder", add_mat)
            adduct_shift = int(add_mat.shape[1])

        collision_shift = 0
        if self.embed_collision:
            pe_dim = C.COLLISION_PE_DIM
            pe_power = 2.0 * torch.arange(pe_dim // 2, dtype=torch.float32) / pe_dim
            self.register_buffer(
                "collision_embedder_denominators",
                torch.pow(float(C.COLLISION_PE_SCALAR), pe_power),
            )
            self.register_buffer("collision_embed_merged", torch.zeros(pe_dim))
            collision_shift = pe_dim

        instrument_shift = 0
        if self.embed_instrument:
            inst_mat = torch.from_numpy(C.build_instrument_embedder(self.timstof_conditioning))
            self.register_buffer("instrument_embedder", inst_mat)
            instrument_shift = int(inst_mat.shape[1])

        self.gnn = MoleculeGNN(
            hidden_size=self.hidden_size,
            num_step_message_passing=self.gnn_layers,
            gnn_node_feats=self.node_feats + adduct_shift + collision_shift + instrument_shift,
            gnn_edge_feats=C.MAX_BONDS,
            mpnn_type=mpnn_type,
            set_transform_layers=set_layers,
            dropout=self.dropout,
        )
        self.intermediate_out = MLPBlocks(
            input_size=self.hidden_size * 3 + self.max_broken + self.formula_in_dim,
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            dropout=self.dropout,
            num_layers=self.mlp_layers,
            use_residuals=True,
        )
        self.trans_layers = nn.ModuleList(
            [
                IcebergTransformerLayer(
                    d_model=self.hidden_size,
                    nhead=8,
                    dim_feedforward=self.hidden_size * 4,
                    dropout=0.1,
                )
                for _ in range(self.frag_set_layers)
            ]
        )

        self.num_outputs = 1
        self.output_size = self.broken_clamp * 2 + 1  # 13
        mz_groups = 2 if self.include_unshifted_mz else 1
        self.output_map = nn.Linear(self.hidden_size, self.num_outputs * self.output_size * mz_groups)
        self.isomer_attn_out = copy.deepcopy(self.output_map)

        buckets = torch.DoubleTensor(np.linspace(0.0, 1500.0, 15000))
        self.register_buffer("inten_buckets", buckets)

    def _concat_node_conds(
        self,
        bg: G.BatchedGraph,
        adducts: torch.Tensor | None,
        collision_engs: torch.Tensor,
        instruments: torch.Tensor | None,
        ind_maps: torch.Tensor | None = None,
    ) -> G.BatchedGraph:
        parts = [bg.h]
        counts = bg.num_nodes
        if self.embed_adduct:
            assert adducts is not None
            ea = self.adduct_embedder[adducts.long()]
            if ind_maps is not None:
                ea = ea[ind_maps]
            parts.append(ea.repeat_interleave(counts, dim=0))
        if self.embed_collision:
            ec = _collision_pe(collision_engs, self.collision_embedder_denominators, self.collision_embed_merged)
            if ind_maps is not None:
                ec = ec[ind_maps]
            parts.append(ec.repeat_interleave(counts, dim=0))
        if self.embed_instrument:
            assert instruments is not None
            ei = self.instrument_embedder[instruments.long()]
            if ind_maps is not None:
                ei = ei[ind_maps]
            parts.append(ei.repeat_interleave(counts, dim=0))
        return bg.clone_with_h(torch.cat(parts, dim=-1).float())

    def forward(
        self,
        frag_graphs: G.BatchedGraph,
        root_graphs: G.BatchedGraph,
        ind_maps: torch.Tensor,
        num_frags: torch.Tensor,
        broken: torch.Tensor,
        collision_engs: torch.Tensor,
        adducts: torch.Tensor | None = None,
        instruments: torch.Tensor | None = None,
        max_add_hs: torch.Tensor | None = None,
        max_remove_hs: torch.Tensor | None = None,
        masses: torch.Tensor | None = None,
        root_forms: torch.Tensor | None = None,
        frag_forms: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward intensity prediction returning `output_binned` `[B, 1, 15000]` and unbinned `output` `[B, L, 1, G*13]`."""
        device = num_frags.device
        assert masses is not None and max_add_hs is not None and max_remove_hs is not None

        mz_groups = 2 if self.include_unshifted_mz else 1
        if not self.include_unshifted_mz:
            masses = masses[:, :, :1, :].contiguous()

        root_in = self._concat_node_conds(root_graphs, adducts, collision_engs, instruments, ind_maps=None)
        root_emb = G.avg_pool(root_graphs, self.gnn(root_in))  # [B, H]
        ext_root = root_emb[ind_maps]

        frag_in = self._concat_node_conds(frag_graphs, adducts, collision_engs, instruments, ind_maps=ind_maps)
        avg_frags = G.avg_pool(frag_graphs, self.gnn(frag_in))

        broken_arange = torch.arange(broken.shape[-1], device=device)
        broken_mask = broken_arange[None, :] < num_frags[:, None]
        broken_flat = torch.clamp(broken[broken_mask], min=0, max=self.broken_clamp).long()
        broken_oh = self.broken_onehot[broken_flat]

        hidden = torch.cat([ext_root, ext_root - avg_frags, avg_frags, broken_oh], dim=1)
        padded_hidden = G.pad_packed_tensor(hidden, num_frags, value=0.0)

        if self.encode_forms:
            assert root_forms is not None and frag_forms is not None
            diffs = (root_forms[:, None, :] - frag_forms).clamp(min=0)
            form_enc = self.embedder(frag_forms)
            diff_enc = self.embedder(diffs)
            padded_hidden = torch.cat([padded_hidden, form_enc, diff_enc], dim=-1)

        padded_hidden = self.intermediate_out(padded_hidden)
        batch_size, max_frags, _ = padded_hidden.shape

        arange_frags = torch.arange(max_frags, device=device)
        attn_mask = ~(arange_frags[None, :] < num_frags[:, None])

        h = padded_hidden
        for trans_layer in self.trans_layers:
            h = trans_layer(h, src_key_padding_mask=attn_mask)

        max_inten_shift = (self.output_size - 1) // 2  # 6
        shift_ar = torch.arange(self.output_size, device=device)[None, None, :]  # [1, 1, 13]
        ub_base = max_add_hs + max_inten_shift
        lb_base = -max_remove_hs + max_inten_shift
        valid_base = (shift_ar <= ub_base[:, :, None]) & (shift_ar >= lb_base[:, :, None]) & (~attn_mask[:, :, None])

        if self.include_unshifted_mz and self.allow_root_adduct_loss and adducts is not None:
            # Allow unshifted adduct-loss ions at depth 0: [M+H]+ (k=+1) for NH4+/Na+/K+, [M-H]- (k=-1) for HCOO-/Cl-.
            add_long = adducts.long()
            is_pos_loss = torch.zeros(batch_size, device=device, dtype=torch.bool)
            for aid in C.ROOT_ADDUCT_LOSS_POS_IDS:
                is_pos_loss |= (add_long == aid)
            is_neg_loss = torch.zeros(batch_size, device=device, dtype=torch.bool)
            for aid in C.ROOT_ADDUCT_LOSS_NEG_IDS:
                is_neg_loss |= (add_long == aid)
            ub_unsh = torch.where(
                is_pos_loss[:, None],
                torch.clamp(max_add_hs, min=1.0, max=float(self.broken_clamp)) + max_inten_shift,
                ub_base,
            )
            if frag_forms is not None:
                nhs = frag_forms[:, :, C.element_to_ind["H"]]
                neg_min_rm = torch.clamp(nhs, max=1.0)
            else:
                neg_min_rm = torch.ones_like(max_remove_hs)
            lb_unsh = torch.where(
                is_neg_loss[:, None],
                -torch.clamp(torch.maximum(max_remove_hs, neg_min_rm), max=float(self.broken_clamp)) + max_inten_shift,
                lb_base,
            )
            valid_unsh = (shift_ar <= ub_unsh[:, :, None]) & (shift_ar >= lb_unsh[:, :, None]) & (~attn_mask[:, :, None])
            # [B, L, 1, 2, 13]
            valid_pos = torch.stack([valid_base, valid_unsh], dim=2)[:, :, None, :, :].expand(
                batch_size, max_frags, self.num_outputs, 2, self.output_size
            )
        else:
            valid_pos = valid_base[:, :, None, None, :].expand(
                batch_size, max_frags, self.num_outputs, mz_groups, self.output_size
            )

        # Also guard against non-positive fragment m/z (e.g., [F-H2O+H]+ on tiny fragments)
        pos_mz_mask = (masses > 0.5)[:, :, None, :, :].expand_as(valid_pos)
        valid_pos = valid_pos & pos_mz_mask

        output = self.output_map(h).reshape(batch_size, max_frags, self.num_outputs, mz_groups, self.output_size)
        attn_weights = self.isomer_attn_out(h).reshape(batch_size, max_frags, self.num_outputs, mz_groups, self.output_size)
        attn_weights = attn_weights.masked_fill(~valid_pos, -99999.0)

        # [B, Out, L, G, 13]
        output = output.transpose(1, 2)
        attn_weights = attn_weights.transpose(1, 2)
        valid_pos_t = valid_pos.transpose(1, 2)

        n_bins = int(self.inten_buckets.shape[0])
        inv_idx = torch.clamp(
            torch.bucketize(masses.to(self.inten_buckets.dtype), self.inten_buckets, right=False),
            max=n_bins - 1,
        )
        inv_idx = inv_idx[:, None, :, :, :].expand_as(attn_weights)

        attn_flat = attn_weights.reshape(batch_size, self.num_outputs, -1)
        out_flat = output.reshape(batch_size, self.num_outputs, -1)
        inv_flat = inv_idx.reshape(batch_size, self.num_outputs, -1)
        val_flat = valid_pos_t.reshape(batch_size, self.num_outputs, -1)

        pool_weights = G.scatter_softmax(attn_flat, inv_flat, dim_size=n_bins)
        output_binned = G.scatter_add_last(pool_weights * out_flat, inv_flat, dim_size=n_bins)
        valid_binned = G.scatter_max_bool_last(val_flat, inv_flat, dim_size=n_bins)

        output_binned = torch.sigmoid(output_binned)
        output_binned = output_binned.masked_fill(~valid_binned, 0.0)

        output_unbinned = torch.take_along_dim(output_binned, inv_flat, dim=-1)
        output_unbinned_alpha = (output_unbinned * pool_weights).reshape(
            batch_size, self.num_outputs, max_frags, mz_groups * self.output_size
        ).transpose(1, 2)  # [B, L, 1, G*13]
        # Zero invalid entries explicitly (handles all-masked bins cleanly)
        valid_unb = valid_pos.reshape(batch_size, max_frags, self.num_outputs, mz_groups * self.output_size)
        output_unbinned_alpha = output_unbinned_alpha * valid_unb.to(output_unbinned_alpha.dtype)

        return {
            "output_binned": output_binned,
            "output": output_unbinned_alpha,
            "valid_pos": valid_unb,
        }


# --------------------------------------------------------------------------------------------- Joint wrapper & I/O


def merge_rows(
    mz: np.ndarray,
    inten: np.ndarray,
    upper_limit: float = UPPER_LIMIT,
    num_bins: int = MERGE_NUM_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Coalesce fragment-level m/z & intensity rows into 0.01 Da bins (SUM per bin, m/z of strongest contributor, ascending)."""
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)
    scale = (num_bins - 1) / float(upper_limit)
    b = np.floor(mz * scale).astype(np.int64) + 1
    ok = np.isfinite(mz) & np.isfinite(inten) & (inten > 0.0) & (b >= 0) & (b < num_bins)
    mz, inten, b = mz[ok], inten[ok], b[ok]
    if len(mz) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    o = np.lexsort((np.arange(len(b)), -inten, b))
    b, mz, inten = b[o], mz[o], inten[o]
    first = np.r_[True, b[1:] != b[:-1]]
    idx = np.flatnonzero(first)
    return mz[idx], np.add.reduceat(inten, idx)


def strongest(mz: np.ndarray, it: np.ndarray, top: int = STORE_TOP) -> tuple[np.ndarray, np.ndarray]:
    """Keep the `top` strongest peaks, m/z ascending."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) > top:
        o = np.sort(np.argsort(-it, kind="stable")[:top])
        mz, it = mz[o], it[o]
    return mz, it


def compute_fragment_masses(
    masses_no_adduct: torch.Tensor,
    adducts: list[str],
    max_broken: int = C.MAX_BROKEN_BONDS,
) -> torch.Tensor:
    """Compute `[B, L, 2, 2*max_broken+1]` monoisotopic fragment m/z tensor (adduct-shifted & unshifted)."""
    device = masses_no_adduct.device
    norm_adds = [C.normalize_iceberg_adduct(a) for a in adducts]
    pair_shifts = torch.tensor(
        [
            (C.ion2mass[a], -C.ELECTRON_MASS) if C.is_positive_adduct(a) else (C.ion2mass[a], C.ELECTRON_MASS)
            for a in norm_adds
        ],
        device=device,
        dtype=torch.float64,
    )  # [B, 2]
    h_shifts = (
        torch.arange(max_broken * 2 + 1, device=device, dtype=torch.float64) - float(max_broken)
    ) * C.ELEMENT_TO_MASS["H"]  # [13]
    offset = pair_shifts[:, :, None] + h_shifts[None, None, :]  # [B, 2, 13]
    return masses_no_adduct.double()[:, :, None, None] + offset[:, None, :, :]


def build_inten_inputs_from_dag(
    frag_preds: dict[str, torch.Tensor],
    root_base: G.BatchedGraph,
    adducts: list[str],
    max_broken: int = C.MAX_BROKEN_BONDS,
) -> dict[str, torch.Tensor]:
    """Convert `IcebergGen.predict_batch` outputs into exact `IcebergInten.forward` graph & mass inputs."""
    device = root_base.device
    batch_size = root_base.batch_size
    num_frags = frag_preds["nfrags"]
    max_nfrags = int(num_frags.max().item())
    ind_maps = torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(num_frags)

    rep_roots, _, _ = G.slice_batched_graph(root_base, ind_maps)
    frag_mask = G.pack_padded_tensor(frag_preds["frags"][:, :max_nfrags], num_frags)  # [F, max_atoms]
    natoms_rep = frag_preds["natoms"].repeat_interleave(num_frags)
    node_mask = G.pack_padded_tensor(frag_mask, natoms_rep)
    nnodes_new = frag_mask.sum(dim=-1).long()
    frag_graphs = G.batched_mask_subgraph(rep_roots, node_mask, nnodes_new)

    broken = frag_preds["brokens"][:, :max_nfrags]
    frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]
    nhs = frag_forms[:, :, C.element_to_ind["H"]]
    max_add_hs = broken
    max_remove_hs = torch.minimum(broken, nhs)
    masses = compute_fragment_masses(frag_preds["masses_no_adduct"][:, :max_nfrags], adducts, max_broken=max_broken)

    return {
        "frag_graphs": frag_graphs,
        "root_graphs": root_base,
        "ind_maps": ind_maps,
        "num_frags": num_frags,
        "broken": broken,
        "max_add_hs": max_add_hs,
        "max_remove_hs": max_remove_hs,
        "masses": masses,
        "root_forms": frag_preds["root_form_vec"],
        "frag_forms": frag_forms,
    }


class IcebergJoint(nn.Module):
    """Unified two-stage ICEBERG 2.1 (`gen` + `inten`) model with safe `weights_only=True` I/O."""

    CHECKPOINT_KIND = "iceberg_timstof_v1"

    def __init__(self, gen: IcebergGen, inten: IcebergInten) -> None:
        super().__init__()
        self.gen = gen
        self.inten = inten
        self.timstof_conditioning = bool(gen.timstof_conditioning or inten.timstof_conditioning)

    @classmethod
    def from_ms_pred_checkpoints(
        cls,
        gen_ckpt: str | Path,
        inten_ckpt: str | Path,
        *,
        timstof_conditioning: bool = True,
        allow_root_adduct_loss: bool = True,
    ) -> "IcebergJoint":
        """Load official MassSpecGym `ms-pred` Lightning checkpoints strictly (`weights_only=True`) and optionally
        expand them for timsTOF conditioning with exact step-0 `timsTOF == QTOF` parity."""
        with torch.serialization.safe_globals([pathlib.PosixPath]):
            ck_g = torch.load(gen_ckpt, map_location="cpu", weights_only=True)
            ck_i = torch.load(inten_ckpt, map_location="cpu", weights_only=True)

        if not {"state_dict", "hyper_parameters"} <= set(ck_g):
            raise ValueError(f"{gen_ckpt}: expected ms-pred gen checkpoint with state_dict and hyper_parameters")
        if not {"state_dict", "hyper_parameters"} <= set(ck_i):
            raise ValueError(f"{inten_ckpt}: expected ms-pred inten checkpoint with state_dict and hyper_parameters")

        gen_hp = dict(ck_g["hyper_parameters"])
        inten_hp = dict(ck_i["hyper_parameters"])
        gen_hp["timstof_conditioning"] = False
        inten_hp["timstof_conditioning"] = False
        inten_hp["allow_root_adduct_loss"] = bool(allow_root_adduct_loss)

        gen = IcebergGen(**gen_hp)
        inten = IcebergInten(**inten_hp)

        sd_g = _filter_gnn_state_dict(ck_g["state_dict"])
        sd_i = _filter_gnn_state_dict(ck_i["state_dict"])
        gen.load_state_dict(sd_g, strict=True)
        inten.load_state_dict(sd_i, strict=True)

        if timstof_conditioning:
            gen = cls._add_timstof_conditioning_gen(gen)
            inten = cls._add_timstof_conditioning_inten(inten)

        return cls(gen, inten).eval().requires_grad_(False)

    @staticmethod
    def _add_timstof_conditioning_gen(gen: IcebergGen) -> IcebergGen:
        if gen.timstof_conditioning:
            return gen
        gen.timstof_conditioning = True
        gen.config["timstof_conditioning"] = True
        gen.register_buffer(
            "instrument_embedder",
            torch.from_numpy(C.build_instrument_embedder(timstof_conditioning=True)),
        )
        gen.gnn.input_project = _expand_linear_in(gen.gnn.input_project, 1)
        gen.gnn.gnn_node_feats = int(gen.gnn.input_project.in_features)
        return gen

    @staticmethod
    def _add_timstof_conditioning_inten(inten: IcebergInten) -> IcebergInten:
        if inten.timstof_conditioning:
            return inten
        inten.timstof_conditioning = True
        inten.config["timstof_conditioning"] = True
        inten.register_buffer(
            "instrument_embedder",
            torch.from_numpy(C.build_instrument_embedder(timstof_conditioning=True)),
        )
        inten.gnn.input_project = _expand_linear_in(inten.gnn.input_project, 1)
        inten.gnn.gnn_node_feats = int(inten.gnn.input_project.in_features)
        return inten

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        """Save atomic pure-tensor checkpoint readable by plain `torch.load(..., weights_only=True)`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "checkpoint_kind": self.CHECKPOINT_KIND,
            "gen_config": dict(self.gen.config),
            "inten_config": dict(self.inten.config),
            "gen_state_dict": self.gen.state_dict(),
            "inten_state_dict": self.inten.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, threads: int | None = None, device: str = "cpu") -> "IcebergJoint":
        """Load a unified `iceberg_timstof_v1` checkpoint strictly with `weights_only=True`."""
        if threads:
            torch.set_num_threads(int(threads))
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict) or ck.get("checkpoint_kind") != cls.CHECKPOINT_KIND:
            raise ValueError(f"{path}: expected {cls.CHECKPOINT_KIND!r} checkpoint")
        gen = IcebergGen(**ck["gen_config"])
        inten = IcebergInten(**ck["inten_config"])
        gen.load_state_dict(ck["gen_state_dict"], strict=True)
        inten.load_state_dict(ck["inten_state_dict"], strict=True)
        return cls(gen, inten).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def predict_batch(
        self,
        mol_infos: list[dict[str, Any]],
        energies: list[float],
        adducts: list[str],
        instruments: list[str],
        *,
        max_nodes: int = 100,
        threshold: float = 0.0,
        device: str | torch.device = "cpu",
        root_graphs_cpu: list[G.BatchedGraph] | None = None,
    ) -> list[dict[str, Any]]:
        """Run full 2-stage (`IcebergGen` -> `IcebergInten`) inference for a batch of `(mol, energy, adduct, inst)`."""
        dev = torch.device(device)
        frag_preds, root_base = self.gen.predict_batch(
            mol_infos,
            energies,
            adducts,
            instruments,
            max_nodes=max_nodes,
            threshold=threshold,
            device=dev,
            root_graphs_cpu=root_graphs_cpu,
        )
        inten_in = build_inten_inputs_from_dag(
            frag_preds, root_base, adducts, max_broken=self.inten.broken_clamp
        )
        inst_map = C.instrument2onehot_pos_timstof if self.inten.timstof_conditioning else C.instrument2onehot_pos
        adduct_ids = torch.tensor(
            [C.ion2onehot_pos[C.normalize_iceberg_adduct(a)] for a in adducts], device=dev, dtype=torch.long
        )
        inst_ids = torch.tensor(
            [inst_map[C.normalize_iceberg_instrument(i, self.inten.timstof_conditioning)] for i in instruments],
            device=dev, dtype=torch.long,
        )
        ce_t = torch.tensor([float("nan") if e is None else float(e) for e in energies], device=dev, dtype=torch.float32)

        inten_out = self.inten(
            frag_graphs=inten_in["frag_graphs"],
            root_graphs=inten_in["root_graphs"],
            ind_maps=inten_in["ind_maps"],
            num_frags=inten_in["num_frags"],
            broken=inten_in["broken"],
            collision_engs=ce_t,
            adducts=adduct_ids if self.inten.embed_adduct else None,
            instruments=inst_ids if self.inten.embed_instrument else None,
            max_add_hs=inten_in["max_add_hs"],
            max_remove_hs=inten_in["max_remove_hs"],
            masses=inten_in["masses"],
            root_forms=inten_in["root_forms"],
            frag_forms=inten_in["frag_forms"],
        )

        masses = inten_in["masses"]
        if not self.inten.include_unshifted_mz:
            masses = masses[:, :, :1, :].contiguous()
        unb = inten_out["output"][:, :, 0, :]  # [B, L, G*13]
        nfrags = inten_in["num_frags"].detach().cpu().tolist()
        masses_np = masses.detach().cpu().numpy()
        unb_np = unb.detach().cpu().numpy().astype(np.float64, copy=False)

        results = []
        for i, nf in enumerate(nfrags):
            m_i = masses_np[i, :nf].reshape(-1)
            it_i = unb_np[i, :nf].reshape(-1)
            results.append({"rows_mz": m_i, "rows_intensity": it_i, "n_frags": int(nf)})
        return results

    @torch.no_grad()
    def predict_multi_energy_shared_dag(
        self,
        mol_infos: list[dict[str, Any]],
        adducts: list[str],
        instruments: list[str],
        energies_per_mol: list[list[float]],
        *,
        dag_energy: float = 35.0,
        max_nodes: int = 100,
        threshold: float = 0.0,
        device: str | torch.device = "cpu",
        root_graphs_cpu: list[G.BatchedGraph] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Run `IcebergGen` ONCE per `(mol, adduct, inst)` at `dag_energy`, then score all requested
        collision energies with `IcebergInten` in one batched pass (~2.5-3x faster for stepped-merge queries)."""
        dev = torch.device(device)
        b_mol = len(mol_infos)
        frag_preds, root_base = self.gen.predict_batch(
            mol_infos,
            [float(dag_energy)] * b_mol,
            adducts,
            instruments,
            max_nodes=max_nodes,
            threshold=threshold,
            device=dev,
            root_graphs_cpu=root_graphs_cpu,
        )
        # Replicate DAGs across each molecule's energy list
        counts = [len(es) for es in energies_per_mol]
        mol_rep = [i for i, c in enumerate(counts) for _ in range(c)]
        flat_energies = [float("nan") if e is None else float(e) for es in energies_per_mol for e in es]
        flat_adducts = [adducts[i] for i in mol_rep]
        flat_insts = [instruments[i] for i in mol_rep]
        rep_idx = torch.tensor(mol_rep, device=dev, dtype=torch.long)

        rep_root, _, _ = G.slice_batched_graph(root_base, rep_idx)
        rep_preds = {k: v[rep_idx] for k, v in frag_preds.items()}
        inten_in = build_inten_inputs_from_dag(
            rep_preds, rep_root, flat_adducts, max_broken=self.inten.broken_clamp
        )
        inst_map = C.instrument2onehot_pos_timstof if self.inten.timstof_conditioning else C.instrument2onehot_pos
        adduct_ids = torch.tensor(
            [C.ion2onehot_pos[C.normalize_iceberg_adduct(a)] for a in flat_adducts], device=dev, dtype=torch.long
        )
        inst_ids = torch.tensor(
            [inst_map[C.normalize_iceberg_instrument(i, self.inten.timstof_conditioning)] for i in flat_insts],
            device=dev, dtype=torch.long,
        )
        ce_t = torch.tensor(flat_energies, device=dev, dtype=torch.float32)

        inten_out = self.inten(
            frag_graphs=inten_in["frag_graphs"],
            root_graphs=inten_in["root_graphs"],
            ind_maps=inten_in["ind_maps"],
            num_frags=inten_in["num_frags"],
            broken=inten_in["broken"],
            collision_engs=ce_t,
            adducts=adduct_ids if self.inten.embed_adduct else None,
            instruments=inst_ids if self.inten.embed_instrument else None,
            max_add_hs=inten_in["max_add_hs"],
            max_remove_hs=inten_in["max_remove_hs"],
            masses=inten_in["masses"],
            root_forms=inten_in["root_forms"],
            frag_forms=inten_in["frag_forms"],
        )
        masses = inten_in["masses"]
        if not self.inten.include_unshifted_mz:
            masses = masses[:, :, :1, :].contiguous()
        unb = inten_out["output"][:, :, 0, :]
        nfrags = inten_in["num_frags"].detach().cpu().tolist()
        masses_np = masses.detach().cpu().numpy()
        unb_np = unb.detach().cpu().numpy().astype(np.float64, copy=False)

        grouped: list[list[dict[str, Any]]] = [[] for _ in range(b_mol)]
        for k, (mi, nf) in enumerate(zip(mol_rep, nfrags)):
            grouped[mi].append(
                {
                    "rows_mz": masses_np[k, :nf].reshape(-1),
                    "rows_intensity": unb_np[k, :nf].reshape(-1),
                    "n_frags": int(nf),
                }
            )
        return grouped


def load_checkpoint(path: str | Path, threads: int | None = None, device: str = "cpu") -> IcebergJoint:
    """Load an `IcebergJoint` checkpoint strictly (`weights_only=True`)."""
    return IcebergJoint.load(path, threads=threads, device=device)


def simulate(
    model: IcebergJoint,
    smiles: list[str],
    energies: float | list[float | None] = 35.0,
    adducts: str | list[str] = "[M+H]+",
    instruments: str | list[str] = "timsTOF",
    *,
    max_nodes: int = 100,
    threshold: float = 0.0,
    batch_size: int = 16,
    device: str = "cpu",
) -> list[IcebergSimulation | None]:
    """Simulate a list of `(smiles, energy, adduct, instrument)` queries with pre-GPU safety guards."""
    smiles = list(smiles)
    n = len(smiles)
    if n == 0:
        return []
    if np.ndim(energies) == 0:
        energies_l = [energies] * n
    else:
        energies_l = list(energies)
    if isinstance(adducts, str):
        adducts_l = [adducts] * n
    else:
        adducts_l = list(adducts)
    if isinstance(instruments, str):
        insts_l = [instruments] * n
    else:
        insts_l = list(instruments)
    if not (len(energies_l) == len(adducts_l) == len(insts_l) == n):
        raise ValueError("smiles, energies, adducts, and instruments must have the same length")

    ev_l = [float("nan") if e is None else float(e) for e in energies_l]
    for e in ev_l:
        if not math.isnan(e) and (not math.isfinite(e) or e < 0.0):
            raise ValueError(f"collision energy must be a nonnegative finite float or None, got {e!r}")

    canons: list[str | None] = []
    infos: dict[str, dict[str, Any]] = {}
    for s, a in zip(smiles, adducts_l):
        c = C.simulable_smiles(s, adduct=a)
        canons.append(c)
        if c is not None and c not in infos:
            infos[c] = C.mol_atom_info(c)

    todo = sorted(
        (i for i, c in enumerate(canons) if c is not None),
        key=lambda i: (infos[canons[i]]["natoms"], canons[i], adducts_l[i], ev_l[i], i),
    )
    out: list[IcebergSimulation | None] = [None] * n
    dev = torch.device(device)

    for start in range(0, len(todo), max(1, int(batch_size))):
        idx = todo[start : start + max(1, int(batch_size))]
        b_infos = [infos[canons[i]] for i in idx]
        b_ev = [ev_l[i] for i in idx]
        b_ad = [adducts_l[i] for i in idx]
        b_in = [insts_l[i] for i in idx]
        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
            preds = model.predict_batch(
                b_infos, b_ev, b_ad, b_in, max_nodes=max_nodes, threshold=threshold, device=dev
            )
        for i, pr in zip(idx, preds):
            rmz, rit = pr["rows_mz"], pr["rows_intensity"]
            pos = rit > 0.0
            mz_m, it_m = merge_rows(rmz, rit, upper_limit=UPPER_LIMIT, num_bins=MERGE_NUM_BINS)
            out[i] = IcebergSimulation(
                smiles=canons[i],
                adduct=adducts_l[i],
                energy=ev_l[i],
                instrument=insts_l[i],
                mz=mz_m,
                intensity=it_m,
                rows_mz=rmz[pos],
                rows_intensity=rit[pos],
                n_frags=pr["n_frags"],
            )
    return out
