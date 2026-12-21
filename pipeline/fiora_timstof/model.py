"""Pure-PyTorch Edge-Aware Multi-Cut Bond-Cleavage GNN (`FIORA-timsTOF v2`).

Zero `torch_geometric` dependency: uses pure PyTorch `index_add_` Edge-GINE layers
(`d=352`, 6 structural + 2 FiLM-conditioned = 8 GINE layers), Tensor-Core `torch.bmm`
128-bit subgraph mask pooling, FiLM conditioning on `(adduct, instrument, continuous
min/mean/max eV + stepped flag)`, 3 Pre-LN Fragment Competition Transformer layers
using fused `F.scaled_dot_product_attention`, and exact `scatter_add`-accelerated
differentiable dual-metric loss `0.5 * (1 - Cos_sqrt) + 0.5 * (1 - EntSim)`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.fiora_timstof.chemistry import (
    ADDUCT_CARRIER_OFFSETS,
    ADDUCT_CARRIER_ON_LOSS,
    ADDUCT_CARRIER_REQ,
    ADDUCT_PREC_OFFSET,
    ADDUCTS,
    ATOM_CAT_DIMS,
    ATOM_CONT_DIM,
    BOND_CAT_DIMS,
    CE_KINDS,
    ELEM_DIM,
    H_SHIFT_COUNTS,
    H_SHIFT_DA,
    INSTRUMENTS,
    MAX_ATOMS,
    MAX_FRAGS,
    MIN_FRAG_MZ,
    MolCleavageGraph,
    N_CARRIERS,
    N_FRAG_TYPES,
    N_H_SHIFTS,
    N_LOSSES,
    N_SLOTS_PER_FRAG,
)

TOL_DA = 0.01
TOL_PPM = 15.0
BELOW_PRECURSOR_DA = 1.5
_LN4 = math.log(4.0)


@dataclass
class FioraTimsTOFConfig:
    d_model: int = 352
    d_frag: int = 320
    n_struct_layers: int = 6
    n_cond_layers: int = 2
    n_frag_layers: int = 3
    n_frag_heads: int = 8
    dropout: float = 0.10
    max_atoms: int = MAX_ATOMS
    max_frags: int = MAX_FRAGS
    n_adducts: int = len(ADDUCTS)
    n_instruments: int = len(INSTRUMENTS)
    n_ce_kinds: int = len(CE_KINDS)
    n_losses: int = N_LOSSES
    n_carriers: int = N_CARRIERS
    n_frag_types: int = N_FRAG_TYPES
    schema_version: str = "fiora_timstof/v2"


# ----------------------------------------------------------------------------- building blocks


class _CatEncoder(nn.Module):
    def __init__(self, dims: tuple[int, ...], d_out: int, cont_dim: int = 0) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, d_out) for c in dims])
        self.cont_proj = nn.Linear(cont_dim, d_out) if cont_dim > 0 else None
        self.norm = nn.LayerNorm(d_out)
        self.out = nn.Linear(d_out, d_out)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embs[0](cat[..., 0].long())
        for i in range(1, len(self.embs)):
            h = h + self.embs[i](cat[..., i].long())
        if self.cont_proj is not None and cont is not None:
            h = h + self.cont_proj(cont)
        return self.out(F.silu(self.norm(h)))


class _ConditionEncoder(nn.Module):
    """Explicit embeddings for adduct (incl. unknown), instrument (incl. unknown),
    CE kind (missing/single/stepped), and continuous stepped collision energy
    `(ce_min, ce_mean, ce_max, ce_span, ce_known, is_stepped)` + mol mass."""

    def __init__(self, cfg: FioraTimsTOFConfig) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 64)
        self.instrument_emb = nn.Embedding(cfg.n_instruments, 32)
        self.ce_kind_emb = nn.Embedding(cfg.n_ce_kinds, 16)
        # Continuous features (19 dims):
        #   x_mean (1) + 4-freq sin/cos(x_mean) (8)
        #   + x_min (1) + x_max (1) + x_span (1)
        #   + sin/cos(pi*x_min) (2) + sin/cos(pi*x_max) (2)
        #   + ce_known (1) + is_stepped (1) + log1p(mass/500) (1) = 19
        self.ce_cont_mlp = nn.Sequential(
            nn.Linear(19, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + 32 + 16 + 64, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.register_buffer("freqs", torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi, persistent=False)

    def forward(
        self,
        adduct: torch.Tensor,
        instrument: torch.Tensor,
        ce_kind: torch.Tensor,
        ce_min: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_max: torch.Tensor,
        ce_known: torch.Tensor,
        mol_mass: torch.Tensor,
    ) -> torch.Tensor:
        x_mean = (ce_ev.float().clamp(0.0, 200.0) / 100.0).unsqueeze(-1)
        x_min = (ce_min.float().clamp(0.0, 200.0) / 100.0).unsqueeze(-1)
        x_max = (ce_max.float().clamp(0.0, 200.0) / 100.0).unsqueeze(-1)
        x_span = (x_max - x_min).clamp_min(0.0)
        ang = x_mean * self.freqs.unsqueeze(0)
        ang_min = x_min * math.pi
        ang_max = x_max * math.pi
        is_stepped = (ce_kind.long() == 2).float().unsqueeze(-1)
        ce_feat = torch.cat(
            [
                x_mean,
                torch.sin(ang),
                torch.cos(ang),
                x_min,
                x_max,
                x_span,
                torch.sin(ang_min),
                torch.cos(ang_min),
                torch.sin(ang_max),
                torch.cos(ang_max),
                ce_known.float().unsqueeze(-1),
                is_stepped,
                torch.log1p(mol_mass.float().clamp_min(0.0) / 500.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        c = torch.cat(
            [
                self.adduct_emb(adduct.long()),
                self.instrument_emb(instrument.long()),
                self.ce_kind_emb(ce_kind.long()),
                self.ce_cont_mlp(ce_feat),
            ],
            dim=-1,
        )
        return self.proj(c)


class _EdgeGINELayer(nn.Module):
    """Pure-PyTorch Edge-Aware GINE layer (sum + degree-mean aggregation via `index_add_`)."""

    def __init__(self, d: int, dropout: float = 0.10, conditioned: bool = False) -> None:
        super().__init__()
        self.conditioned = conditioned
        self.edge_norm = nn.LayerNorm(3 * d)
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.msg_proj = nn.Linear(2 * d, d)
        self.node_norm = nn.LayerNorm(3 * d)
        self.node_mlp = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        if conditioned:
            self.node_film = nn.Linear(d, 2 * d)
            self.edge_film = nn.Linear(d, 2 * d)
            nn.init.zeros_(self.node_film.weight)
            nn.init.zeros_(self.node_film.bias)
            nn.init.zeros_(self.edge_film.weight)
            nn.init.zeros_(self.edge_film.bias)

    def forward(
        self,
        h: torch.Tensor,          # [N_tot, d]
        e: torch.Tensor,          # [E_tot, d]
        src: torch.Tensor,        # [E_tot]
        dst: torch.Tensor,        # [E_tot]
        deg_inv: torch.Tensor,    # [N_tot, 1]
        cond_node: torch.Tensor | None = None,  # [N_tot, d]
        cond_edge: torch.Tensor | None = None,  # [E_tot, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.conditioned and cond_node is not None and cond_edge is not None:
            gn, bn = self.node_film(cond_node).chunk(2, dim=-1)
            ge, be = self.edge_film(cond_edge).chunk(2, dim=-1)
            h_in = h * (1.0 + gn) + bn
            e_in = e * (1.0 + ge) + be
        else:
            h_in, e_in = h, e

        if src.numel() > 0:
            e_cat = torch.cat([h_in[src], h_in[dst], e_in], dim=-1)
            e_new = e + self.edge_mlp(self.edge_norm(e_cat))
            msg = F.silu(self.msg_proj(torch.cat([h_in[src], e_new], dim=-1)))
            agg_sum = torch.zeros_like(h)
            agg_sum.index_add_(0, dst, msg.to(agg_sum.dtype))
            agg_mean = agg_sum * deg_inv
        else:
            e_new = e
            agg_sum = torch.zeros_like(h)
            agg_mean = torch.zeros_like(h)

        h_cat = torch.cat([h_in, agg_sum, agg_mean], dim=-1)
        h_new = h + self.node_mlp(self.node_norm(h_cat))
        return h_new, e_new


class _FragTransformerBlock(nn.Module):
    """Pre-LN Fragment Competition Self-Attention block with FiLM conditioning and fused SDPA."""

    def __init__(self, d_frag: int, d_cond: int, n_heads: int, dropout: float = 0.10) -> None:
        super().__init__()
        assert d_frag % n_heads == 0, f"d_frag={d_frag} must be divisible by n_heads={n_heads}"
        self.n_heads = n_heads
        self.d_head = d_frag // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_frag)
        self.qkv = nn.Linear(d_frag, 3 * d_frag)
        self.out_proj = nn.Linear(d_frag, d_frag)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_frag)
        self.ffn = nn.Sequential(
            nn.Linear(d_frag, d_frag * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_frag * 2, d_frag),
            nn.Dropout(dropout),
        )
        self.film = nn.Linear(d_cond, 2 * d_frag)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, tok_valid: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        g, b = self.film(cond).chunk(2, dim=-1)
        x_mod = self.norm1(x) * (1.0 + g.unsqueeze(1)) + b.unsqueeze(1)
        qkv = self.qkv(x_mod).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, dh]
        q = q.transpose(1, 2)  # [B, H, L, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # tok_valid: [B, L] bool (True = valid, token 0 always True -> zero all-False rows!)
        attn_mask = tok_valid[:, None, None, :]  # [B, 1, 1, L]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )  # [B, H, L, dh]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop1(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


# ----------------------------------------------------------------------------- main model


class FioraTimsTOFModel(nn.Module):
    """Multi-cut bond-cleavage forward MS/MS simulator (<=256 frags, 20 slots/frag, ~16M params)."""

    def __init__(self, cfg: FioraTimsTOFConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FioraTimsTOFConfig()
        d = self.cfg.d_model
        df = self.cfg.d_frag

        self.node_enc = _CatEncoder(ATOM_CAT_DIMS, d, cont_dim=ATOM_CONT_DIM)
        self.edge_enc = _CatEncoder(BOND_CAT_DIMS, d, cont_dim=0)
        self.cond_enc = _ConditionEncoder(self.cfg)

        self.struct_gnn = nn.ModuleList([
            _EdgeGINELayer(d, dropout=self.cfg.dropout, conditioned=False)
            for _ in range(self.cfg.n_struct_layers)
        ])
        self.cond_gnn = nn.ModuleList([
            _EdgeGINELayer(d, dropout=self.cfg.dropout, conditioned=True)
            for _ in range(self.cfg.n_cond_layers)
        ])

        # Loss-specific attention pooling queries for the 28 parent neutral losses
        self.loss_attn_emb = nn.Embedding(self.cfg.n_losses, d)
        self.loss_attn_k = nn.Linear(d, d, bias=False)
        self.frag_type_emb = nn.Embedding(self.cfg.n_frag_types, 32)
        self.loss_id_emb = nn.Embedding(self.cfg.n_losses + 1, 32)  # 0 = non-loss, 1..28 = loss_id + 1

        # Fragment representation: h_frag (d) + h_comp (d) + e_cut (d) + h_end (d) + cond (d) + type(32) + lid(32) + meta(24)
        frag_in_dim = 5 * d + 64 + 24
        self.frag_proj = nn.Sequential(
            nn.Linear(frag_in_dim, df),
            nn.LayerNorm(df),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(df, df),
        )

        # Precursor token: mol_mean (d) + mol_max (d) + cond (d) + mol_meta (10)
        prec_in_dim = 3 * d + 10
        self.prec_proj = nn.Sequential(
            nn.Linear(prec_in_dim, df),
            nn.LayerNorm(df),
            nn.SiLU(),
            nn.Linear(df, df),
        )

        self.frag_transformer = nn.ModuleList([
            _FragTransformerBlock(df, d, self.cfg.n_frag_heads, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_frag_layers)
        ])

        n_slots = self.cfg.n_carriers * N_H_SHIFTS
        self.peak_head = nn.Sequential(
            nn.LayerNorm(df),
            nn.Linear(df, df),
            nn.SiLU(),
            nn.Linear(df, n_slots),
        )
        self.prec_head = nn.Sequential(
            nn.LayerNorm(df),
            nn.Linear(df, df // 2),
            nn.SiLU(),
            nn.Linear(df // 2, 1),
        )

        # Physics lookup tables as non-persistent buffers
        self.register_buffer("carrier_offsets", torch.tensor(ADDUCT_CARRIER_OFFSETS[:, :self.cfg.n_carriers], dtype=torch.float32), persistent=False)
        self.register_buffer("carrier_req", torch.tensor(ADDUCT_CARRIER_REQ[:, :self.cfg.n_carriers], dtype=torch.int8), persistent=False)
        self.register_buffer("carrier_on_loss", torch.tensor(ADDUCT_CARRIER_ON_LOSS[:, :self.cfg.n_carriers], dtype=torch.int8), persistent=False)
        self.register_buffer("prec_offsets", torch.tensor(ADDUCT_PREC_OFFSET, dtype=torch.float32), persistent=False)
        self.register_buffer("h_shift_da", torch.tensor(H_SHIFT_DA, dtype=torch.float32), persistent=False)
        self.register_buffer("h_shift_cnt", torch.tensor(H_SHIFT_COUNTS, dtype=torch.int8), persistent=False)
        self.register_buffer("bit_pos", torch.arange(64, dtype=torch.int64), persistent=False)

    def encode_structure(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run condition-independent structure GINE layers once per unique molecule batch."""
        h = self.node_enc(batch["atom_cat"], batch["atom_cont"])
        e_undir = self.edge_enc(batch["bond_cat"])
        e = torch.cat([e_undir, e_undir], dim=0)
        src = batch["edge_src"]
        dst = batch["edge_dst"]
        deg_inv = batch["deg_inv"]
        for layer in self.struct_gnn:
            h, e = layer(h, e, src, dst, deg_inv)
        return {"h_struct": h, "e_struct": e}

    def decode_from_structure(
        self,
        batch: dict[str, torch.Tensor],
        struct_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Run condition-modulated GINE + bitmask subgraph pooling + Fragment Competition Transformer."""
        device = struct_state["h_struct"].device
        B = int(batch["batch_size"])
        N_max = int(batch["n_max"])
        B_max = int(batch["b_max"])
        F_max = int(batch["f_max"])
        d = self.cfg.d_model
        nc = self.cfg.n_carriers
        n_slots = nc * N_H_SHIFTS

        ce_ev = batch["ce_ev"]
        ce_min = batch.get("ce_min", ce_ev)
        ce_max = batch.get("ce_max", ce_ev)
        cond = self.cond_enc(
            batch["adduct"],
            batch["instrument"],
            batch["ce_kind"],
            ce_min,
            ce_ev,
            ce_max,
            batch["ce_known"],
            batch["mol_mass"],
        )  # [B, d]

        h = struct_state["h_struct"]
        e = struct_state["e_struct"]
        src = batch["edge_src"]
        dst = batch["edge_dst"]
        deg_inv = batch["deg_inv"]
        node_batch = batch["node_batch"]
        edge_batch = batch["edge_batch"]
        cond_node = cond[node_batch]
        cond_edge = cond[edge_batch] if edge_batch.numel() > 0 else cond.new_empty((0, d))

        for layer in self.cond_gnn:
            h, e = layer(h, e, src, dst, deg_inv, cond_node, cond_edge)

        # Unpack flat node embeddings into padded [B, N_max, d]
        h_pad = h.new_zeros((B, N_max, d))
        h_pad[node_batch, batch["node_local_idx"]] = h
        node_valid = batch["node_valid"]  # [B, N_max] bool
        mol_cnt = node_valid.sum(dim=1, keepdim=True).to(h.dtype).clamp_min(1.0)  # [B, 1]
        mol_sum = (h_pad * node_valid.unsqueeze(-1).to(h.dtype)).sum(dim=1)  # [B, d]
        mol_mean = mol_sum / mol_cnt  # [B, d]
        h_for_max = h_pad.masked_fill(~node_valid.unsqueeze(-1), -1e4)
        mol_max = h_for_max.max(dim=1).values  # [B, d]

        # Undirected edge embeddings padded to [B, B_max, d]
        n_undir = e.shape[0] // 2
        if n_undir > 0:
            e_undir = 0.5 * (e[:n_undir] + e[n_undir:])
            e_pad = h.new_zeros((B, max(B_max, 1), d))
            e_pad[batch["bond_batch"], batch["bond_local_idx"]] = e_undir
        else:
            e_pad = h.new_zeros((B, 1, d))

        # Unpack 128-bit fragment masks [B, F_max] -> [B, F_max, N_max]
        lo = batch["frag_mask_lo"]
        hi = batch["frag_mask_hi"]
        n_lo = min(N_max, 64)
        bits_lo = ((lo.unsqueeze(-1) >> self.bit_pos[:n_lo]) & 1).to(h.dtype)
        if N_max > 64:
            n_hi = N_max - 64
            bits_hi = ((hi.unsqueeze(-1) >> self.bit_pos[:n_hi]) & 1).to(h.dtype)
            mask_mat = torch.cat([bits_lo, bits_hi], dim=-1)
        else:
            mask_mat = bits_lo
        mask_mat = mask_mat * node_valid.unsqueeze(1).to(h.dtype)

        # Single Tensor-Core GEMM for exact fragment & complementary-loss pooling
        frag_sum = torch.bmm(mask_mat, h_pad)  # [B, F_max, d]
        frag_cnt = mask_mat.sum(dim=-1, keepdim=True)  # [B, F_max, 1]
        h_frag = frag_sum / frag_cnt.clamp_min(1.0)
        comp_cnt = (mol_cnt.unsqueeze(1) - frag_cnt).clamp_min(1.0)
        h_comp = (mol_sum.unsqueeze(1) - frag_sum) / comp_cnt

        # Attention-pooled atom representation for parent neutral losses (frag_type == 3)
        frag_type = batch["frag_type"].long()  # [B, F_max]
        frag_loss_id = batch["frag_loss_id"].long()  # [B, F_max] (-1 or 0..27)
        is_loss_frag = frag_type == 3
        loss_q = self.loss_attn_emb(frag_loss_id.clamp(0, self.cfg.n_losses - 1))  # [B, F_max, d]
        atom_k = self.loss_attn_k(h_pad)  # [B, N_max, d]
        attn_logits = torch.bmm(loss_q, atom_k.transpose(1, 2)) * (1.0 / math.sqrt(d))
        attn_logits = attn_logits.masked_fill(~node_valid.unsqueeze(1), -1e4)
        attn_w = F.softmax(attn_logits, dim=-1)
        h_loss_attn = torch.bmm(attn_w, h_pad)

        h_frag = torch.where(is_loss_frag.unsqueeze(-1), h_loss_attn, h_frag)
        h_comp = torch.where(is_loss_frag.unsqueeze(-1), mol_mean.unsqueeze(1).expand_as(h_comp), h_comp)

        # Cut-bond embeddings and endpoint atom embeddings (supports 1, 2, or 3 cut bonds)
        b1 = batch["frag_cut_b1"].long()
        b2 = batch["frag_cut_b2"].long()
        b3 = batch.get("frag_cut_b3")
        if b3 is None:
            b3 = torch.full_like(b1, -1)
        else:
            b3 = b3.long()
        has_b1 = (b1 >= 0).unsqueeze(-1).to(h.dtype)
        has_b2 = (b2 >= 0).unsqueeze(-1).to(h.dtype)
        has_b3 = (b3 >= 0).unsqueeze(-1).to(h.dtype)
        b_idx = torch.arange(B, device=device).unsqueeze(1)
        e_cut = (
            e_pad[b_idx, b1.clamp_min(0)] * has_b1
            + e_pad[b_idx, b2.clamp_min(0)] * has_b2
            + e_pad[b_idx, b3.clamp_min(0)] * has_b3
        )

        bu_pad = batch["bond_u_pad"].long()
        bv_pad = batch["bond_v_pad"].long()
        h_end1 = 0.5 * (h_pad[b_idx, bu_pad[b_idx, b1.clamp_min(0)]] + h_pad[b_idx, bv_pad[b_idx, b1.clamp_min(0)]]) * has_b1
        h_end2 = 0.5 * (h_pad[b_idx, bu_pad[b_idx, b2.clamp_min(0)]] + h_pad[b_idx, bv_pad[b_idx, b2.clamp_min(0)]]) * has_b2
        h_end3 = 0.5 * (h_pad[b_idx, bu_pad[b_idx, b3.clamp_min(0)]] + h_pad[b_idx, bv_pad[b_idx, b3.clamp_min(0)]]) * has_b3
        raw_cuts = has_b1 + has_b2 + has_b3
        h_end = (h_end1 + h_end2 + h_end3) / raw_cuts.clamp_min(1.0)

        # Fragment metadata vector (24 dims)
        mol_mass = batch["mol_mass"].to(h.dtype).clamp_min(1.0)
        frag_mass = batch["frag_mass"].to(h.dtype)
        loss_mass = (mol_mass.unsqueeze(1) - frag_mass).clamp_min(0.0)
        frag_elem = batch["frag_elem"].to(h.dtype)
        mol_elem = batch["mol_elem"].to(h.dtype)
        loss_elem = (mol_elem.unsqueeze(1) - frag_elem).clamp_min(0.0)
        rdbe_frag = (frag_elem[..., 0] - 0.5 * (frag_elem[..., 1] + frag_elem[..., 6]) + 0.5 * frag_elem[..., 3] + 1.0) / 10.0
        has_het = ((frag_elem[..., 2] + frag_elem[..., 3] + frag_elem[..., 4] + frag_elem[..., 5] + frag_elem[..., 6]) > 0).to(h.dtype)
        is_ring_cut = ((frag_type == 1) | (frag_type == 4)).to(h.dtype).unsqueeze(-1)
        meta = torch.cat(
            [
                (frag_mass / 500.0).unsqueeze(-1),
                (loss_mass / 500.0).unsqueeze(-1),
                (frag_mass / mol_mass.unsqueeze(1)).unsqueeze(-1),
                frag_cnt / mol_cnt.unsqueeze(1),
                frag_elem / 10.0,
                loss_elem / 10.0,
                rdbe_frag.unsqueeze(-1),
                raw_cuts / 3.0,
                is_ring_cut,
                has_het.unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, F_max, 24]

        cond_f = cond.unsqueeze(1).expand(B, F_max, d)
        ft_emb = self.frag_type_emb(frag_type.clamp(0, self.cfg.n_frag_types - 1))
        lid_emb = self.loss_id_emb((frag_loss_id + 1).clamp(0, self.cfg.n_losses))
        frag_in = torch.cat([h_frag, h_comp, e_cut, h_end, cond_f, ft_emb, lid_emb, meta], dim=-1)
        frag_tok = self.frag_proj(frag_in)  # [B, F_max, df]

        # Precursor token (token 0)
        mol_meta = torch.cat(
            [
                mol_elem / 10.0,
                (mol_mass / 500.0).unsqueeze(-1),
                (mol_cnt.squeeze(-1) / 64.0).unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, 10]
        prec_tok = self.prec_proj(torch.cat([mol_mean, mol_max, cond, mol_meta], dim=-1)).unsqueeze(1)  # [B, 1, df]

        tokens = torch.cat([prec_tok, frag_tok], dim=1)  # [B, 1 + F_max, df]
        frag_valid = batch["frag_valid"]  # [B, F_max] bool
        tok_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), frag_valid], dim=1)

        for blk in self.frag_transformer:
            tokens = blk(tokens, cond, tok_valid)

        prec_logit = self.prec_head(tokens[:, 0, :])  # [B, 1]
        frag_logits = self.peak_head(tokens[:, 1:, :])  # [B, F_max, n_slots]

        # Compute exact predicted m/z and physical validity mask per slot in fp32!
        c_adduct = batch.get("carrier_adduct", batch["adduct"]).long()
        c_off = self.carrier_offsets[c_adduct]  # [B, nc]
        c_req = self.carrier_req[c_adduct]  # [B, nc]
        c_on_loss = self.carrier_on_loss[c_adduct]  # [B, nc]
        prec_mz_calc = batch["mol_mass"].float() + self.prec_offsets[c_adduct]
        prec_mz_obs = batch.get("precursor_mz", None)
        if prec_mz_obs is not None:
            prec_mz_use = torch.where(prec_mz_obs.float() > 1.0, prec_mz_obs.float(), prec_mz_calc)
        else:
            prec_mz_use = prec_mz_calc

        fm32 = batch["frag_mass"].float()  # [B, F_max]
        slot_mz = fm32[:, :, None, None] + c_off[:, None, :, None] + self.h_shift_da[None, None, None, :]  # [B, F_max, nc, 5]

        # Physical validity checks per (fragment, carrier, h_shift)
        fe_i = batch["frag_elem"].int()  # [B, F_max, 8] -> C=0, H=1, O=2
        fC, fH, fO = fe_i[..., 0], fe_i[..., 1], fe_i[..., 2]
        req_ok = torch.ones((B, F_max, nc), dtype=torch.bool, device=device)
        req_ok = torch.where(c_req[:, None, :] == 1, (fO.unsqueeze(-1) >= 1) & (fH.unsqueeze(-1) >= 2), req_ok)
        req_ok = torch.where(c_req[:, None, :] == 2, (fC.unsqueeze(-1) >= 1) & (fO.unsqueeze(-1) >= 1), req_ok)
        req_ok = torch.where(c_req[:, None, :] == 3, (fO.unsqueeze(-1) >= 2) & (fH.unsqueeze(-1) >= 4), req_ok)
        req_ok = torch.where(c_req[:, None, :] == 4, (fC.unsqueeze(-1) >= 1) & (fO.unsqueeze(-1) >= 2), req_ok)
        loss_c_ok = torch.where(is_loss_frag.unsqueeze(-1), c_on_loss[:, None, :] > 0, torch.ones_like(req_ok))
        # Account for H atoms removed by H2O (req==1 -> 2 H) or 2*H2O (req==3 -> 4 H) carrier channels
        carrier_h_used = torch.where(c_req == 1, 2, torch.where(c_req == 3, 4, 0)).int()  # [B, nc]
        h_rem = fH[:, :, None] - carrier_h_used[:, None, :]  # [B, F_max, nc]
        h_ok = (h_rem[:, :, :, None] + self.h_shift_cnt[None, None, None, :].int()) >= 0
        mz_ok = (slot_mz >= MIN_FRAG_MZ) & (slot_mz <= (prec_mz_use[:, None, None, None] + 2.5))

        slot_valid_4d = frag_valid[:, :, None, None] & req_ok[:, :, :, None] & loss_c_ok[:, :, :, None] & h_ok & mz_ok
        slot_mz_flat = torch.cat([slot_mz.reshape(B, F_max * n_slots), prec_mz_use.unsqueeze(1)], dim=1)
        slot_valid = torch.cat(
            [slot_valid_4d.reshape(B, F_max * n_slots), torch.ones((B, 1), dtype=torch.bool, device=device)],
            dim=1,
        )
        logits = torch.cat([frag_logits.float().reshape(B, F_max * n_slots), prec_logit.float()], dim=1)
        logits = logits.masked_fill(~slot_valid, -1e9)

        return {
            "logits": logits,           # [B, K] fp32
            "slot_mz": slot_mz_flat,    # [B, K] fp32
            "slot_valid": slot_valid,   # [B, K] bool
            "prec_mz": prec_mz_use,     # [B] fp32
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        st = self.encode_structure(batch)
        return self.decode_from_structure(batch, st)


# ----------------------------------------------------------------------------- exact scatter-accelerated dual spectral loss


def compute_spectral_loss(
    out: dict[str, torch.Tensor],
    true_mz: torch.Tensor,      # [B, T] fp32
    true_int: torch.Tensor,     # [B, T] fp32 (non-negative; 0 for padding)
    true_valid: torch.Tensor,   # [B, T] bool
    *,
    sample_weight: torch.Tensor | None = None,  # [B] fp32
    frag_weight: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact differentiable dual-metric cosine + entropy loss:
        `0.5 * (1 - sqrt_cos) + 0.5 * (1 - spectral_entropy)`
    on fragment (`<= prec_mz - 1.5 Da`, 85%) and full spectra (15%).

    Uses `no_grad()` nearest-peak matching + differentiable `scatter_add` (`[B, K] -> [B, T]`),
    eliminating dense `[B, T, K]` autograd tensors for 5x faster backward with bit-identical math.
    """
    logits = out["logits"].float()        # [B, K]
    slot_mz = out["slot_mz"].float()      # [B, K]
    slot_valid = out["slot_valid"]        # [B, K]
    prec_mz = out["prec_mz"].float()      # [B]

    B, K = logits.shape
    T = true_mz.shape[1]
    cut = prec_mz - BELOW_PRECURSOR_DA    # [B]

    tmz = true_mz.float()
    tint = true_int.float().clamp_min(0.0) * true_valid.float()

    # Nearest measured peak matching within tol = max(TOL_DA, TOL_PPM * 1e-6 * mz) under no_grad!
    # Also compute a separate nearest-peak assignment restricted to true fragment peaks so
    # a fragment slot just below the cut never gets stolen by a precursor peak above the cut.
    with torch.no_grad():
        tol = torch.clamp(tmz * (TOL_PPM * 1e-6), min=TOL_DA)  # [B, T]
        diff = torch.abs(tmz.unsqueeze(2) - slot_mz.unsqueeze(1))  # [B, T, K]
        in_tol_full = (diff <= tol.unsqueeze(2)) & true_valid.unsqueeze(2) & slot_valid.unsqueeze(1)
        big = torch.full_like(diff, 1e6)
        min_d_full, argmin_full = torch.where(in_tol_full, diff, big).min(dim=1)  # [B, K]
        has_match_full = min_d_full < 1e5

        true_frag_mask = true_valid & (tmz <= cut.unsqueeze(1))
        slot_frag_mask = slot_valid & (slot_mz <= cut.unsqueeze(1))
        in_tol_frag = (diff <= tol.unsqueeze(2)) & true_frag_mask.unsqueeze(2) & slot_frag_mask.unsqueeze(1)
        min_d_frag, argmin_frag = torch.where(in_tol_frag, diff, big).min(dim=1)  # [B, K]
        has_match_frag = min_d_frag < 1e5

    def _dual_metrics(
        p: torch.Tensor,
        y: torch.Tensor,
        y_valid: torch.Tensor,
        argmin_t: torch.Tensor,
        has_match: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_matched = torch.zeros((B, T), dtype=p.dtype, device=p.device)
        p_matched = p_matched.scatter_add(1, argmin_t, p * has_match.to(p.dtype))

        # 1. Exact Sqrt-Cosine (Bhattacharyya coefficient; sum(p)=1, sum(y)=1)
        cos_sqrt = torch.where(
            y_valid,
            torch.sqrt(p_matched.clamp_min(0.0) + 1e-7) * torch.sqrt(y.clamp_min(0.0)),
            torch.zeros_like(y),
        ).sum(dim=1).clamp(0.0, 1.0)

        # 2. Exact Spectral Entropy Similarity (JSD / ln(4)):
        a = p_matched.clamp_min(1e-7)
        b = y.clamp_min(1e-7)
        ab = a + b
        g = ab * torch.log(ab) - a * torch.log(a) - b * torch.log(b)
        g = torch.where(y_valid & (p_matched > 0.0), g, torch.zeros_like(g))
        ent_sim = (g.sum(dim=1) / _LN4).clamp(0.0, 1.0)
        return cos_sqrt, ent_sim

    # Full spectrum view (includes precursor survival)
    y_full_sum = tint.sum(dim=1, keepdim=True)
    has_full = y_full_sum.squeeze(1) > 0.0
    y_full = tint / y_full_sum.clamp_min(1e-8)
    p_full = F.softmax(logits, dim=-1)
    cs_full, ent_full = _dual_metrics(p_full, y_full, true_valid, argmin_full, has_match_full)
    loss_full = 0.50 * (1.0 - cs_full) + 0.50 * (1.0 - ent_full)

    # Fragment-only view (m/z <= precursor_mz - 1.5 Da, exact inference scoring regime!)
    tint_frag = tint * true_frag_mask.float()
    y_frag_sum = tint_frag.sum(dim=1, keepdim=True)
    has_frag_true = y_frag_sum.squeeze(1) > 0.0
    has_frag_slot = slot_frag_mask.any(dim=1)
    use_frag = has_frag_true & has_frag_slot

    logits_frag = logits.masked_fill(~slot_frag_mask, -1e9)
    safe_logits_frag = torch.where(has_frag_slot.unsqueeze(1), logits_frag, logits)
    p_frag = F.softmax(safe_logits_frag, dim=-1)
    y_frag = tint_frag / y_frag_sum.clamp_min(1e-8)
    cs_frag, ent_frag = _dual_metrics(p_frag, y_frag, true_frag_mask, argmin_frag, has_match_frag)
    loss_frag = 0.50 * (1.0 - cs_frag) + 0.50 * (1.0 - ent_frag)

    # Combine per-sample loss (0.85 frag + 0.15 full when frag peaks exist; 1.0 full otherwise)
    w_f = torch.where(use_frag, torch.full_like(loss_full, frag_weight), torch.zeros_like(loss_full))
    per_sample = w_f * loss_frag + (1.0 - w_f) * loss_full

    if sample_weight is not None:
        sw = sample_weight.float() * has_full.float()
    else:
        sw = has_full.float()
    denom = sw.sum().clamp_min(1e-8)
    loss = (per_sample * sw).sum() / denom

    with torch.no_grad():
        uf = use_frag.float()
        uf_den = uf.sum().clamp_min(1.0)
        hf = has_full.float()
        hf_den = hf.sum().clamp_min(1.0)
        metrics = {
            "loss": float(loss.item()),
            "cos_sqrt_frag": float((cs_frag * uf).sum().item() / uf_den.item()),
            "ent_frag": float((ent_frag * uf).sum().item() / uf_den.item()),
            "cos_sqrt_full": float((cs_full * hf).sum().item() / hf_den.item()),
            "ent_full": float((ent_full * hf).sum().item() / hf_den.item()),
            "frag_frac": float(uf.mean().item()),
        }
    return loss, metrics


# ----------------------------------------------------------------------------- collation


def collate_graphs(
    graphs: list[MolCleavageGraph],
    *,
    adducts: np.ndarray | list[int],
    instruments: np.ndarray | list[int],
    ce_kinds: np.ndarray | list[int],
    ce_evs: np.ndarray | list[float],
    ce_knowns: np.ndarray | list[bool],
    ce_mins: np.ndarray | list[float] | None = None,
    ce_maxs: np.ndarray | list[float] | None = None,
    precursor_mzs: np.ndarray | list[float] | None = None,
    carrier_adducts: np.ndarray | list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Collate a list of `MolCleavageGraph` objects and per-spectrum conditioning into model tensors."""
    B = len(graphs)
    n_max = max(g.n_atoms for g in graphs)
    b_max = max((g.n_bonds for g in graphs), default=1)
    f_max = max((g.n_frags for g in graphs), default=1)
    b_max_pad = max(b_max, 1)

    n_tot = sum(g.n_atoms for g in graphs)
    e_undir_tot = sum(g.n_bonds for g in graphs)

    atom_cat = np.empty((n_tot, 9), dtype=np.uint8)
    atom_cont = np.empty((n_tot, 4), dtype=np.float32)
    node_batch = np.empty(n_tot, dtype=np.int64)
    node_local_idx = np.empty(n_tot, dtype=np.int64)
    node_valid = np.zeros((B, n_max), dtype=np.bool_)

    bond_cat = np.empty((e_undir_tot, 6), dtype=np.uint8)
    bond_batch = np.empty(e_undir_tot, dtype=np.int64)
    bond_local_idx = np.empty(e_undir_tot, dtype=np.int64)
    src_u = np.empty(e_undir_tot, dtype=np.int64)
    dst_v = np.empty(e_undir_tot, dtype=np.int64)
    bond_u_pad = np.zeros((B, b_max_pad), dtype=np.int64)
    bond_v_pad = np.zeros((B, b_max_pad), dtype=np.int64)

    frag_valid = np.zeros((B, f_max), dtype=np.bool_)
    frag_type = np.zeros((B, f_max), dtype=np.uint8)
    frag_mask_lo = np.zeros((B, f_max), dtype=np.int64)
    frag_mask_hi = np.zeros((B, f_max), dtype=np.int64)
    frag_cut_b1 = np.full((B, f_max), -1, dtype=np.int16)
    frag_cut_b2 = np.full((B, f_max), -1, dtype=np.int16)
    frag_cut_b3 = np.full((B, f_max), -1, dtype=np.int16)
    frag_loss_id = np.full((B, f_max), -1, dtype=np.int8)
    frag_mass = np.zeros((B, f_max), dtype=np.float32)
    frag_elem = np.zeros((B, f_max, ELEM_DIM), dtype=np.uint8)
    mol_mass = np.zeros(B, dtype=np.float32)
    mol_elem = np.zeros((B, ELEM_DIM), dtype=np.uint8)

    n_off = 0
    b_off = 0
    for i, g in enumerate(graphs):
        na = g.n_atoms
        nb = g.n_bonds
        nf = g.n_frags
        atom_cat[n_off : n_off + na] = g.atom_cat
        atom_cont[n_off : n_off + na] = g.atom_cont
        node_batch[n_off : n_off + na] = i
        node_local_idx[n_off : n_off + na] = np.arange(na, dtype=np.int64)
        node_valid[i, :na] = True

        if nb > 0:
            bond_cat[b_off : b_off + nb] = g.bond_cat
            bond_batch[b_off : b_off + nb] = i
            bond_local_idx[b_off : b_off + nb] = np.arange(nb, dtype=np.int64)
            src_u[b_off : b_off + nb] = g.bond_u.astype(np.int64) + n_off
            dst_v[b_off : b_off + nb] = g.bond_v.astype(np.int64) + n_off
            bond_u_pad[i, :nb] = g.bond_u
            bond_v_pad[i, :nb] = g.bond_v

        if nf > 0:
            frag_valid[i, :nf] = True
            frag_type[i, :nf] = g.frag_type
            frag_mask_lo[i, :nf] = g.frag_mask_lo.view(np.int64)
            frag_mask_hi[i, :nf] = g.frag_mask_hi.view(np.int64)
            frag_cut_b1[i, :nf] = g.frag_cut_b1
            frag_cut_b2[i, :nf] = g.frag_cut_b2
            frag_cut_b3[i, :nf] = g.frag_cut_b3
            frag_loss_id[i, :nf] = g.frag_loss_id
            frag_mass[i, :nf] = g.frag_mass
            frag_elem[i, :nf] = g.frag_elem

        mol_mass[i] = g.mol_mass
        mol_elem[i] = g.mol_elem
        n_off += na
        b_off += nb

    edge_src = np.concatenate([src_u, dst_v]) if e_undir_tot > 0 else np.zeros(0, dtype=np.int64)
    edge_dst = np.concatenate([dst_v, src_u]) if e_undir_tot > 0 else np.zeros(0, dtype=np.int64)
    edge_batch = np.concatenate([bond_batch, bond_batch]) if e_undir_tot > 0 else np.zeros(0, dtype=np.int64)

    deg = np.zeros(n_tot, dtype=np.float32)
    if edge_dst.size > 0:
        np.add.at(deg, edge_dst, 1.0)
    deg_inv = (1.0 / np.maximum(deg, 1.0)).reshape(-1, 1)

    ce_ev_arr = np.asarray(ce_evs, dtype=np.float32)
    ce_min_arr = np.asarray(ce_mins, dtype=np.float32) if ce_mins is not None else ce_ev_arr
    ce_max_arr = np.asarray(ce_maxs, dtype=np.float32) if ce_maxs is not None else ce_ev_arr

    batch: dict[str, Any] = {
        "batch_size": B,
        "n_max": n_max,
        "b_max": b_max_pad,
        "f_max": f_max,
        "atom_cat": torch.from_numpy(atom_cat),
        "atom_cont": torch.from_numpy(atom_cont),
        "node_batch": torch.from_numpy(node_batch),
        "node_local_idx": torch.from_numpy(node_local_idx),
        "node_valid": torch.from_numpy(node_valid),
        "bond_cat": torch.from_numpy(bond_cat),
        "bond_batch": torch.from_numpy(bond_batch),
        "bond_local_idx": torch.from_numpy(bond_local_idx),
        "bond_u_pad": torch.from_numpy(bond_u_pad),
        "bond_v_pad": torch.from_numpy(bond_v_pad),
        "edge_src": torch.from_numpy(edge_src),
        "edge_dst": torch.from_numpy(edge_dst),
        "edge_batch": torch.from_numpy(edge_batch),
        "deg_inv": torch.from_numpy(deg_inv),
        "frag_valid": torch.from_numpy(frag_valid),
        "frag_type": torch.from_numpy(frag_type),
        "frag_mask_lo": torch.from_numpy(frag_mask_lo),
        "frag_mask_hi": torch.from_numpy(frag_mask_hi),
        "frag_cut_b1": torch.from_numpy(frag_cut_b1),
        "frag_cut_b2": torch.from_numpy(frag_cut_b2),
        "frag_cut_b3": torch.from_numpy(frag_cut_b3),
        "frag_loss_id": torch.from_numpy(frag_loss_id),
        "frag_mass": torch.from_numpy(frag_mass),
        "frag_elem": torch.from_numpy(frag_elem),
        "mol_mass": torch.from_numpy(mol_mass),
        "mol_elem": torch.from_numpy(mol_elem),
        "adduct": torch.as_tensor(np.asarray(adducts, dtype=np.int64)),
        "instrument": torch.as_tensor(np.asarray(instruments, dtype=np.int64)),
        "ce_kind": torch.as_tensor(np.asarray(ce_kinds, dtype=np.int64)),
        "ce_min": torch.as_tensor(ce_min_arr),
        "ce_ev": torch.as_tensor(ce_ev_arr),
        "ce_max": torch.as_tensor(ce_max_arr),
        "ce_known": torch.as_tensor(np.asarray(ce_knowns, dtype=np.bool_)),
    }
    if precursor_mzs is not None:
        batch["precursor_mz"] = torch.as_tensor(np.asarray(precursor_mzs, dtype=np.float32))
    if carrier_adducts is not None:
        batch["carrier_adduct"] = torch.as_tensor(np.asarray(carrier_adducts, dtype=np.int64))
    return batch


def batch_to_device(batch: dict[str, Any], device: str | torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


# ----------------------------------------------------------------------------- model health & checkpoint I/O

TRACKED_MODULES: tuple[str, ...] = (
    "node_enc",
    "edge_enc",
    "cond_enc.adduct_emb",
    "cond_enc.instrument_emb",
    "cond_enc.ce_kind_emb",
    "cond_enc.ce_cont_mlp",
    "cond_enc.proj",
    "struct_gnn",
    "cond_gnn",
    "loss_attn_emb",
    "loss_attn_k",
    "frag_proj",
    "prec_proj",
    "frag_transformer",
    "peak_head",
    "prec_head",
)


def _get_submodule(model: nn.Module, path: str) -> nn.Module:
    cur: nn.Module = model
    for part in path.split("."):
        cur = getattr(cur, part)
    return cur


def snapshot_init_weights(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    """Snapshot initial parameter tensors per tracked module for `model_health.py` `rel_l2`."""
    snap: dict[str, dict[str, torch.Tensor]] = {}
    for mod_name in TRACKED_MODULES:
        m = _get_submodule(model, mod_name)
        snap[mod_name] = {k: v.detach().float().cpu().clone() for k, v in m.named_parameters()}
    return snap


def compute_model_health(
    model: nn.Module,
    init_snap: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Compute per-module `rel_l2` and conditioning embedding norms for `model_health.py`."""
    rel_l2: dict[str, float] = {}
    for mod_name in TRACKED_MODULES:
        m = _get_submodule(model, mod_name)
        num_sq = 0.0
        den_sq = 0.0
        for k, v in m.named_parameters():
            cur = v.detach().float().cpu()
            ini = init_snap[mod_name][k]
            diff = cur - ini
            num_sq += float((diff * diff).sum().item())
            den_sq += float((ini * ini).sum().item())
        rel_l2[mod_name] = float(math.sqrt(num_sq) / max(math.sqrt(den_sq), 1e-12))

    cond_norms: dict[str, dict[str, float]] = {
        "adduct_emb": {
            ADDUCTS[i]: float(model.cond_enc.adduct_emb.weight[i].detach().float().norm().item())
            for i in range(len(ADDUCTS))
        },
        "instrument_emb": {
            INSTRUMENTS[i]: float(model.cond_enc.instrument_emb.weight[i].detach().float().norm().item())
            for i in range(len(INSTRUMENTS))
        },
        "ce_kind_emb": {
            CE_KINDS[i]: float(model.cond_enc.ce_kind_emb.weight[i].detach().float().norm().item())
            for i in range(len(CE_KINDS))
        },
    }
    return {
        "rel_l2": rel_l2,
        "expected_modules": list(TRACKED_MODULES),
        "scalars": {},
        "expected_scalars": [],
        "conditioning_norms": cond_norms,
    }


def save_checkpoint(
    path: str | Path,
    model: FioraTimsTOFModel,
    *,
    ema_state: dict[str, torch.Tensor] | None = None,
    optimizer_state: dict[str, Any] | None = None,
    init_snap: dict[str, dict[str, torch.Tensor]] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": model.cfg.schema_version,
        "config": asdict(model.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    if ema_state is not None:
        payload["ema_state_dict"] = {k: v.detach().cpu() for k, v in ema_state.items()}
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    if init_snap is not None:
        payload["init_snap"] = init_snap
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[FioraTimsTOFModel, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = FioraTimsTOFConfig(**ckpt["config"])
    model = FioraTimsTOFModel(cfg)
    sd = ckpt["ema_state_dict"] if (use_ema and "ema_state_dict" in ckpt) else ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ckpt.get("meta", {})
