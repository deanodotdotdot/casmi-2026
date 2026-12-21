"""Pure-PyTorch Hybrid 2D Graphormer + Edge-GINE Multi-Cut MS/MS Simulator (`FIORA-Graphormer v3`).

Zero `torch_geometric` / `dgl` dependency, 100% stereo-free, `weights_only=True` checkpoints:
  - 8-layer FiLM-conditioned Hybrid 2D Graphormer (Shortest-Path-Distance + per-bond attention
    bias + Virtual Global Node) + Symmetric Edge-GINE + SwiGLU FFN (`d_model=384`, `d_edge=224`,
    `n_heads=8`, `d_ff=768`).
  - Condition-aware exact masked softmax atom-salience pooling (`frag_pool_gate`, O(B*F*d)
    Tensor-Core `bmm`) alongside mean fragment/complement pooling, cut-bond & endpoint pooling,
    virtual-node context, and 36-loss attention pooling.
  - 4-layer FiLM-conditioned SwiGLU Cross-Fragment Competition Transformer (`d_frag=320`,
    `n_frag_heads=8`, `d_frag_ff=896`) with explicit precursor-peak + 36 parent-loss competition.
  - Exact `0.0001 Da` monoisotopic peak coordinates across `max_frags=384` x `N_CARRIERS=6` x
    `5` H-shifts (`30` chemistry-checked slots/frag) + precursor slot (`<= 11,521` slots).
  - Chunked memory-safe exact `scatter_add`-accelerated dual-metric FP32 loss:
    `0.50 * (1 - cos_sqrt) + 0.50 * (1 - ent_sim)` (`0.85` fragment + `0.15` full).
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

from pipeline.fiora_g3.chemistry import (
    ADDUCT_CARRIER_OFFSETS,
    ADDUCT_CARRIER_ON_LOSS,
    ADDUCT_CARRIER_REQ,
    ADDUCT_POLARITY,
    ADDUCT_PREC_OFFSET,
    ADDUCTS,
    ATOM_CAT_DIMS,
    ATOM_CONT_DIM,
    BOND_CAT_DIMS,
    CARRIER_REQ_H_USED,
    CE_KINDS,
    ELEM_DIM,
    H_SHIFT_COUNTS,
    H_SHIFT_DA,
    INSTRUMENTS,
    MAX_ATOMS,
    MAX_FRAGS,
    MAX_SPD,
    MIN_FRAG_MZ,
    N_CARRIERS,
    N_FRAG_TYPES,
    N_H_SHIFTS,
    N_LOSSES,
    POLARITIES,
    MolCleavageGraphV3,
)

TOL_DA = 0.01
TOL_PPM = 15.0
BELOW_PRECURSOR_DA = 1.5
_LN4 = math.log(4.0)


@dataclass
class FioraG3Config:
    d_model: int = 384
    d_edge: int = 224
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 768
    d_film: int = 64
    d_frag: int = 320
    n_frag_layers: int = 4
    n_frag_heads: int = 8
    d_frag_ff: int = 896
    dropout: float = 0.10
    max_atoms: int = MAX_ATOMS
    max_frags: int = MAX_FRAGS
    max_spd: int = MAX_SPD
    n_adducts: int = len(ADDUCTS)
    n_instruments: int = len(INSTRUMENTS)
    n_ce_kinds: int = len(CE_KINDS)
    n_polarities: int = len(POLARITIES)
    n_losses: int = N_LOSSES
    n_carriers: int = N_CARRIERS
    n_frag_types: int = N_FRAG_TYPES
    schema_version: str = "fiora_g3/v1"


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
    """Explicit learned conditioning embeddings (`adduct`, `instrument`, `ce_kind`, `polarity`)
    + continuous Fourier stepped/single collision energy + mass/precursor MLP."""

    def __init__(self, cfg: FioraG3Config) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 64)
        self.instrument_emb = nn.Embedding(cfg.n_instruments, 32)
        self.ce_kind_emb = nn.Embedding(cfg.n_ce_kinds, 16)
        self.polarity_emb = nn.Embedding(cfg.n_polarities, 16)
        # 20 continuous features:
        #   x_mean (1) + 4-freq sin/cos(x_mean) (8)
        #   + x_min (1) + x_max (1) + x_span (1)
        #   + sin/cos(pi*x_min) (2) + sin/cos(pi*x_max) (2)
        #   + ce_known (1) + is_stepped (1) + log1p(mol_mass/500) (1) + log1p(prec_mz/500) (1) = 20
        self.ce_cont_mlp = nn.Sequential(
            nn.Linear(20, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + 32 + 16 + 16 + 64, cfg.d_model),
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
        polarity: torch.Tensor,
        ce_min: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_max: torch.Tensor,
        ce_known: torch.Tensor,
        mol_mass: torch.Tensor,
        prec_mz: torch.Tensor,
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
                torch.log1p(prec_mz.float().clamp_min(0.0) / 500.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        c = torch.cat(
            [
                self.adduct_emb(adduct.long()),
                self.instrument_emb(instrument.long()),
                self.ce_kind_emb(ce_kind.long()),
                self.polarity_emb(polarity.long()),
                self.ce_cont_mlp(ce_feat),
            ],
            dim=-1,
        )
        return self.proj(c)


class _FiLMGen(nn.Module):
    """Low-rank bottleneck FiLM generator producing `n_chunks` modulation vectors of width `d_out`."""

    def __init__(self, d_cond: int, d_film: int, d_out: int, n_chunks: int) -> None:
        super().__init__()
        self.n_chunks = n_chunks
        self.net = nn.Sequential(
            nn.Linear(d_cond, d_film),
            nn.SiLU(),
            nn.Linear(d_film, n_chunks * d_out),
        )
        # Small near-zero init keeps step-0 near-identity while guaranteeing immediate
        # non-zero gradient flow into film.net[0] from step 1.
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.net(cond).chunk(self.n_chunks, dim=-1)


class _GraphormerGINEBlock(nn.Module):
    """Hybrid Symmetric Edge-GINE + Graphormer SPD Global Attention + SwiGLU FFN block with FiLM."""

    def __init__(self, cfg: FioraG3Config) -> None:
        super().__init__()
        d = cfg.d_model
        de = cfg.d_edge
        h = cfg.n_heads
        assert d % h == 0, f"d_model={d} must be divisible by n_heads={h}"
        self.n_heads = h
        self.d_head = d // h
        self.dropout = cfg.dropout

        # FiLM modulation vectors: (g_gine, b_gine, g_attn, b_attn, g_ffn, b_ffn)
        self.film = _FiLMGen(d, cfg.d_film, d, n_chunks=6)

        # 1. Local symmetric Edge-GINE message passing
        self.gine_norm = nn.LayerNorm(d)
        self.edge_norm = nn.LayerNorm(2 * d + de)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d + de, de),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(de, de),
        )
        self.msg_proj = nn.Linear(d + de, d)
        self.gine_out = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.Dropout(cfg.dropout),
        )

        # 2. Global Graphormer Self-Attention (with SPD + per-bond attention bias)
        self.attn_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.edge_attn_bias = nn.Linear(de, h)

        # 3. FiLM-modulated SwiGLU FFN
        self.ffn_norm = nn.LayerNorm(d)
        self.swiglu_w12 = nn.Linear(d, 2 * cfg.d_ff)
        self.swiglu_w3 = nn.Linear(cfg.d_ff, d)
        self.ffn_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        h_atoms: torch.Tensor,        # [N_tot, d]
        h_vnode: torch.Tensor,        # [B, d]
        e_edge: torch.Tensor,         # [E_undir, de]
        cond: torch.Tensor,           # [B, d]
        spd_bias: torch.Tensor,       # [B, H, 1+N_max, 1+N_max]
        tok_valid: torch.Tensor,      # [B, 1+N_max] bool
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(batch["batch_size"])
        n_max = int(batch["n_max"])
        T = 1 + n_max
        d = h_atoms.shape[-1]

        g_gine, b_gine, g_attn, b_attn, g_ffn, b_ffn = self.film(cond)

        # ---- 1. Local Edge-GINE message passing on packed molecular bonds ----
        node_batch = batch["node_batch"]
        h_mod = self.gine_norm(h_atoms) * (1.0 + g_gine[node_batch]) + b_gine[node_batch]

        src_u = batch["src_u"]
        dst_v = batch["dst_v"]
        if src_u.numel() > 0:
            hu = h_mod[src_u]
            hv = h_mod[dst_v]
            e_sym = torch.cat([hu + hv, torch.abs(hu - hv), e_edge], dim=-1)
            e_edge = e_edge + self.edge_mlp(self.edge_norm(e_sym))

            edge_src = batch["edge_src"]
            edge_dst = batch["edge_dst"]
            e_dir = torch.cat([e_edge, e_edge], dim=0)
            msg = F.silu(self.msg_proj(torch.cat([h_mod[edge_src], e_dir], dim=-1)))
            agg_sum = torch.zeros_like(h_atoms)
            agg_sum.index_add_(0, edge_dst, msg.to(agg_sum.dtype))
            agg_mean = agg_sum * batch["deg_inv"].to(h_atoms.dtype)
            h_atoms = h_atoms + self.gine_out(0.5 * (agg_mean + 0.25 * agg_sum))

        # ---- 2. Global Graphormer Self-Attention over [VNODE, atom_1..atom_N] ----
        x_pad = h_atoms.new_zeros((B, T, d))
        x_pad[:, 0, :] = h_vnode
        x_pad[node_batch, batch["node_local_idx"] + 1] = h_atoms

        x_n = self.attn_norm(x_pad) * (1.0 + g_attn.unsqueeze(1)) + b_attn.unsqueeze(1)
        qkv = self.qkv(x_n).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias = spd_bias.to(q.dtype)
        if src_u.numel() > 0:
            eb = self.edge_attn_bias(e_edge).to(q.dtype)  # [E_undir, H]
            bb = batch["bond_batch"]
            bu = batch["bond_u_local"] + 1
            bv = batch["bond_v_local"] + 1
            attn_bias = attn_bias.clone()
            attn_bias[bb, :, bu, bv] = attn_bias[bb, :, bu, bv] + eb
            attn_bias[bb, :, bv, bu] = attn_bias[bb, :, bv, bu] + eb
        attn_bias = attn_bias.masked_fill(~tok_valid[:, None, None, :], float("-inf"))

        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(B, T, d)
        x_pad = x_pad + self.attn_drop(self.attn_out(out))
        x_pad = x_pad * tok_valid.unsqueeze(-1).to(x_pad.dtype)

        # ---- 3. FiLM-modulated SwiGLU FFN ----
        x_f = self.ffn_norm(x_pad) * (1.0 + g_ffn.unsqueeze(1)) + b_ffn.unsqueeze(1)
        g_act, val_act = self.swiglu_w12(x_f).chunk(2, dim=-1)
        x_pad = x_pad + self.ffn_drop(self.swiglu_w3(F.silu(g_act) * val_act))
        x_pad = x_pad * tok_valid.unsqueeze(-1).to(x_pad.dtype)

        h_vnode_out = x_pad[:, 0, :]
        h_atoms_out = x_pad[node_batch, batch["node_local_idx"] + 1]
        return h_atoms_out, h_vnode_out, e_edge


class _SwiGLUFragTransformerBlock(nn.Module):
    """Pre-LN FiLM-conditioned SwiGLU Cross-Fragment Competition Transformer block."""

    def __init__(
        self,
        d_frag: int,
        d_cond: int,
        d_film: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        assert d_frag % n_heads == 0, f"d_frag={d_frag} must be divisible by n_heads={n_heads}"
        self.n_heads = n_heads
        self.d_head = d_frag // n_heads
        self.dropout = dropout

        self.film = _FiLMGen(d_cond, d_film, d_frag, n_chunks=4)
        self.norm1 = nn.LayerNorm(d_frag)
        self.qkv = nn.Linear(d_frag, 3 * d_frag)
        self.out_proj = nn.Linear(d_frag, d_frag)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_frag)
        self.swiglu_w12 = nn.Linear(d_frag, 2 * d_ff)
        self.swiglu_w3 = nn.Linear(d_ff, d_frag)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, tok_valid: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        g_attn, b_attn, g_ffn, b_ffn = self.film(cond)

        x_mod = self.norm1(x) * (1.0 + g_attn.unsqueeze(1)) + b_attn.unsqueeze(1)
        qkv = self.qkv(x_mod).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # tok_valid[:, 0] is always True (precursor token) -> zero all-False rows!
        attn_mask = tok_valid[:, None, None, :]
        dp = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop1(self.out_proj(attn_out))
        x = x * tok_valid.unsqueeze(-1).to(x.dtype)

        x_f = self.norm2(x) * (1.0 + g_ffn.unsqueeze(1)) + b_ffn.unsqueeze(1)
        g_act, val_act = self.swiglu_w12(x_f).chunk(2, dim=-1)
        x = x + self.drop2(self.swiglu_w3(F.silu(g_act) * val_act))
        x = x * tok_valid.unsqueeze(-1).to(x.dtype)
        return x


# ----------------------------------------------------------------------------- main model


class FioraG3Model(nn.Module):
    """FIORA-Graphormer v3 (~28.5M params, <=384 frags, 6 carriers x 5 H-shifts = 30 slots/frag)."""

    def __init__(self, cfg: FioraG3Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FioraG3Config()
        c = self.cfg
        d = c.d_model
        de = c.d_edge
        df = c.d_frag

        self.node_enc = _CatEncoder(ATOM_CAT_DIMS, d, cont_dim=ATOM_CONT_DIM)
        self.edge_enc = _CatEncoder(BOND_CAT_DIMS, de, cont_dim=0)
        self.cond_enc = _ConditionEncoder(c)

        # Global virtual node + additive conditioning projection
        self.virtual_node = nn.Parameter(torch.randn(1, d) * 0.02)
        self.vnode_cond_proj = nn.Linear(d, d)

        # Graphormer SPD bias: 0..MAX_SPD, MAX_SPD+1=unreachable, MAX_SPD+2=virtual_node_link
        # Small N(0, 0.02) init (Graphormer standard) avoids random head saturation at step 0.
        self.spd_bias = nn.Embedding(c.max_spd + 3, c.n_heads)
        nn.init.normal_(self.spd_bias.weight, mean=0.0, std=0.02)
        self.gt_layers = nn.ModuleList([_GraphormerGINEBlock(c) for _ in range(c.n_layers)])

        # Condition-aware atom-salience gate for charge-site weighted fragment pooling (O(B*F*d) bmm!)
        self.frag_pool_gate = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

        # Loss-specific attention pooling queries for the 36 parent neutral losses
        # Moderate N(0, 0.2) init keeps step-0 attention smooth and prevents premature atom locking.
        self.loss_attn_emb = nn.Embedding(c.n_losses, d)
        nn.init.normal_(self.loss_attn_emb.weight, mean=0.0, std=0.2)
        self.loss_attn_k = nn.Linear(d, d, bias=False)
        self.frag_type_emb = nn.Embedding(c.n_frag_types, 32)
        self.loss_id_emb = nn.Embedding(c.n_losses + 1, 32)  # 0 = non-loss, 1..36 = loss_id + 1

        # Fragment representation:
        #   h_frag_mean(d) + h_frag_attn(d) + h_comp(d) + h_vnode(d) + e_cut(de) + h_end(d)
        #   + cond(d) + frag_type(32) + loss_id(32) + meta(26) = 6*d + de + 90
        frag_in_dim = 6 * d + de + 90
        frag_hid = max(df * 2, 512)
        self.frag_proj = nn.Sequential(
            nn.Linear(frag_in_dim, frag_hid),
            nn.LayerNorm(frag_hid),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(frag_hid, df),
        )

        # Precursor token: h_vnode(d) + mol_mean(d) + mol_max(d) + cond(d) + mol_meta(10) = 4*d + 10
        prec_in_dim = 4 * d + 10
        self.prec_proj = nn.Sequential(
            nn.Linear(prec_in_dim, df),
            nn.LayerNorm(df),
            nn.SiLU(),
            nn.Linear(df, df),
        )

        self.frag_transformer = nn.ModuleList([
            _SwiGLUFragTransformerBlock(df, d, c.d_film, c.n_frag_heads, c.d_frag_ff, dropout=c.dropout)
            for _ in range(c.n_frag_layers)
        ])

        n_slots = c.n_carriers * N_H_SHIFTS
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
        self.register_buffer("carrier_offsets", torch.tensor(ADDUCT_CARRIER_OFFSETS[:, :c.n_carriers], dtype=torch.float32), persistent=False)
        self.register_buffer("carrier_req", torch.tensor(ADDUCT_CARRIER_REQ[:, :c.n_carriers], dtype=torch.int8), persistent=False)
        self.register_buffer("carrier_on_loss", torch.tensor(ADDUCT_CARRIER_ON_LOSS[:, :c.n_carriers], dtype=torch.int8), persistent=False)
        self.register_buffer("req_h_used", torch.tensor(CARRIER_REQ_H_USED, dtype=torch.int32), persistent=False)
        self.register_buffer("prec_offsets", torch.tensor(ADDUCT_PREC_OFFSET, dtype=torch.float32), persistent=False)
        self.register_buffer("adduct_pol", torch.tensor(ADDUCT_POLARITY, dtype=torch.long), persistent=False)
        self.register_buffer("h_shift_da", torch.tensor(H_SHIFT_DA, dtype=torch.float32), persistent=False)
        self.register_buffer("h_shift_cnt", torch.tensor(H_SHIFT_COUNTS, dtype=torch.int32), persistent=False)
        self.register_buffer("bit_pos", torch.arange(64, dtype=torch.int64), persistent=False)

    def _resolve_precursor_mz(self, batch: dict[str, Any]) -> torch.Tensor:
        c_add = batch.get("carrier_adduct", batch["adduct"]).long()
        pmz_calc = batch["mol_mass"].float() + self.prec_offsets[c_add]
        pmz_obs = batch.get("precursor_mz", None)
        if pmz_obs is not None:
            return torch.where(pmz_obs.float() > 1.0, pmz_obs.float(), pmz_calc)
        return pmz_calc

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        B = int(batch["batch_size"])
        N_max = int(batch["n_max"])
        B_max = int(batch["b_max"])
        F_max = int(batch["f_max"])
        d = self.cfg.d_model
        de = self.cfg.d_edge
        nc = self.cfg.n_carriers
        n_slots = nc * N_H_SHIFTS
        device = batch["atom_cat"].device

        prec_mz_use = self._resolve_precursor_mz(batch)
        polarity = batch.get("polarity")
        if polarity is None:
            polarity = self.adduct_pol[batch["adduct"].long()]

        ce_ev = batch["ce_ev"]
        ce_min = batch.get("ce_min", ce_ev)
        ce_max = batch.get("ce_max", ce_ev)
        cond = self.cond_enc(
            batch["adduct"],
            batch["instrument"],
            batch["ce_kind"],
            polarity,
            ce_min,
            ce_ev,
            ce_max,
            batch["ce_known"],
            batch["mol_mass"],
            prec_mz_use,
        )  # [B, d]

        # ---- 1. Hybrid 2D Graphormer-SPD + Edge-GINE Atom & Bond Encoder ----
        h_atoms = self.node_enc(batch["atom_cat"], batch["atom_cont"])
        e_edge = self.edge_enc(batch["bond_cat"]) if batch["bond_cat"].numel() > 0 else h_atoms.new_zeros((0, de))
        h_vnode = self.virtual_node.expand(B, -1) + self.vnode_cond_proj(cond)

        spd_b = self.spd_bias(batch["spd_full"].long()).permute(0, 3, 1, 2).contiguous()
        gt_tok_valid = batch["tok_valid"]  # [B, 1+N_max]

        for blk in self.gt_layers:
            h_atoms, h_vnode, e_edge = blk(h_atoms, h_vnode, e_edge, cond, spd_b, gt_tok_valid, batch)

        # ---- 2. Unpack padded atoms & undirected bonds ----
        node_batch = batch["node_batch"]
        h_pad = h_atoms.new_zeros((B, N_max, d))
        h_pad[node_batch, batch["node_local_idx"]] = h_atoms
        node_valid = gt_tok_valid[:, 1:]  # [B, N_max] bool
        mol_cnt = node_valid.sum(dim=1, keepdim=True).to(h_atoms.dtype).clamp_min(1.0)
        mol_sum = (h_pad * node_valid.unsqueeze(-1).to(h_atoms.dtype)).sum(dim=1)
        mol_mean = mol_sum / mol_cnt
        mol_max = h_pad.masked_fill(~node_valid.unsqueeze(-1), -1e4).max(dim=1).values

        if e_edge.shape[0] > 0:
            e_pad = h_atoms.new_zeros((B, max(B_max, 1), de))
            e_pad[batch["bond_batch"], batch["bond_local_idx"]] = e_edge
        else:
            e_pad = h_atoms.new_zeros((B, 1, de))

        # ---- 3. Exact 128-bit subgraph pooling (mean + condition-aware charge-site attention!) ----
        lo = batch["frag_mask_lo"]
        hi = batch["frag_mask_hi"]
        n_lo = min(N_max, 64)
        bits_lo = ((lo.unsqueeze(-1) >> self.bit_pos[:n_lo]) & 1).to(h_atoms.dtype)
        if N_max > 64:
            n_hi = N_max - 64
            bits_hi = ((hi.unsqueeze(-1) >> self.bit_pos[:n_hi]) & 1).to(h_atoms.dtype)
            mask_mat = torch.cat([bits_lo, bits_hi], dim=-1)
        else:
            mask_mat = bits_lo
        mask_mat = mask_mat * node_valid.unsqueeze(1).to(h_atoms.dtype)

        frag_sum = torch.bmm(mask_mat, h_pad)  # [B, F_max, d]
        frag_cnt = mask_mat.sum(dim=-1, keepdim=True)  # [B, F_max, 1]
        h_frag_mean = frag_sum / frag_cnt.clamp_min(1.0)
        comp_cnt = (mol_cnt.unsqueeze(1) - frag_cnt).clamp_min(1.0)
        h_comp = (mol_sum.unsqueeze(1) - frag_sum) / comp_cnt

        # Condition-aware exact masked softmax pooling over fragment atoms (fp32 stabilized, O(B*F*d) bmm!)
        cond_atoms = cond.unsqueeze(1).expand(B, N_max, d)
        atom_gate_in = torch.cat([h_pad, cond_atoms], dim=-1)
        atom_logit = self.frag_pool_gate(atom_gate_in).squeeze(-1).float().clamp(-6.0, 6.0)
        w_atom = torch.exp(atom_logit) * node_valid.float()  # [B, N_max] fp32
        mask_f32 = mask_mat.float()
        w_frag_sum = torch.bmm(mask_f32, h_pad.float() * w_atom.unsqueeze(-1))
        w_frag_den = torch.bmm(mask_f32, w_atom.unsqueeze(-1)).clamp_min(1e-6)
        h_frag_attn = (w_frag_sum / w_frag_den).to(h_atoms.dtype)

        # Loss-specific attention pooling for the 36 parent neutral losses (frag_type == 3)
        frag_type = batch["frag_type"].long()
        frag_loss_id = batch["frag_loss_id"].long()
        is_loss_frag = frag_type == 3
        loss_q = self.loss_attn_emb(frag_loss_id.clamp(0, self.cfg.n_losses - 1))
        atom_k = self.loss_attn_k(h_pad)
        attn_logits = torch.bmm(loss_q, atom_k.transpose(1, 2)) * (1.0 / math.sqrt(d))
        attn_logits = attn_logits.masked_fill(~node_valid.unsqueeze(1), -1e4)
        attn_w = F.softmax(attn_logits.float(), dim=-1).to(h_atoms.dtype)
        h_loss_attn = torch.bmm(attn_w, h_pad)

        h_frag_mean = torch.where(is_loss_frag.unsqueeze(-1), h_loss_attn, h_frag_mean)
        h_comp = torch.where(is_loss_frag.unsqueeze(-1), mol_mean.unsqueeze(1).expand_as(h_comp), h_comp)

        # ---- 4. Cut-bond embeddings and endpoint atom embeddings (1, 2, or 3 cut bonds) ----
        b1 = batch["frag_cut_b1"].long()
        b2 = batch["frag_cut_b2"].long()
        b3 = batch["frag_cut_b3"].long()
        has_b1 = (b1 >= 0).unsqueeze(-1).to(h_atoms.dtype)
        has_b2 = (b2 >= 0).unsqueeze(-1).to(h_atoms.dtype)
        has_b3 = (b3 >= 0).unsqueeze(-1).to(h_atoms.dtype)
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

        # ---- 5. Fragment & Precursor Tokens -> 4-Layer SwiGLU Competition Transformer ----
        mol_mass = batch["mol_mass"].to(h_atoms.dtype).clamp_min(1.0)
        frag_mass = batch["frag_mass"].to(h_atoms.dtype)
        loss_mass = (mol_mass.unsqueeze(1) - frag_mass).clamp_min(0.0)
        frag_elem = batch["frag_elem"].to(h_atoms.dtype)
        mol_elem = batch["mol_elem"].to(h_atoms.dtype)
        loss_elem = (mol_elem.unsqueeze(1) - frag_elem).clamp_min(0.0)
        rdbe_frag = (frag_elem[..., 0] - 0.5 * (frag_elem[..., 1] + frag_elem[..., 6]) + 0.5 * frag_elem[..., 3] + 1.0) / 10.0
        has_het = ((frag_elem[..., 2] + frag_elem[..., 3] + frag_elem[..., 4] + frag_elem[..., 5] + frag_elem[..., 6]) > 0).to(h_atoms.dtype)
        has_n = (frag_elem[..., 3] > 0).to(h_atoms.dtype)
        has_o = (frag_elem[..., 2] > 0).to(h_atoms.dtype)
        is_ring_cut = ((frag_type == 1) | (frag_type == 4)).to(h_atoms.dtype).unsqueeze(-1)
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
                has_n.unsqueeze(-1),
                has_o.unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, F_max, 26]

        cond_f = cond.unsqueeze(1).expand(B, F_max, d)
        vnode_f = h_vnode.unsqueeze(1).expand(B, F_max, d)
        ft_emb = self.frag_type_emb(frag_type.clamp(0, self.cfg.n_frag_types - 1))
        lid_emb = self.loss_id_emb((frag_loss_id + 1).clamp(0, self.cfg.n_losses))
        frag_in = torch.cat(
            [h_frag_mean, h_frag_attn, h_comp, vnode_f, e_cut, h_end, cond_f, ft_emb, lid_emb, meta],
            dim=-1,
        )
        frag_tok = self.frag_proj(frag_in)

        mol_meta = torch.cat(
            [
                mol_elem / 10.0,
                (mol_mass / 500.0).unsqueeze(-1),
                (mol_cnt.squeeze(-1) / 64.0).unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, 10]
        prec_tok = self.prec_proj(torch.cat([h_vnode, mol_mean, mol_max, cond, mol_meta], dim=-1)).unsqueeze(1)

        tokens = torch.cat([prec_tok, frag_tok], dim=1)  # [B, 1 + F_max, df]
        frag_valid = batch["frag_valid"]
        frag_tok_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), frag_valid], dim=1)
        tokens = tokens * frag_tok_valid.unsqueeze(-1).to(tokens.dtype)

        for blk in self.frag_transformer:
            tokens = blk(tokens, cond, frag_tok_valid)

        # ---- 6. Output heads & exact 0.0001 Da physical slot masking strictly in fp32 ----
        with torch.amp.autocast(device_type=device.type, enabled=False):
            tok_f32 = tokens.float()
            prec_logit = self.prec_head(tok_f32[:, 0, :])       # [B, 1]
            frag_logits = self.peak_head(tok_f32[:, 1:, :])     # [B, F_max, n_slots]

            c_adduct = batch.get("carrier_adduct", batch["adduct"]).long()
            c_off = self.carrier_offsets[c_adduct]              # [B, nc]
            c_req = self.carrier_req[c_adduct]                  # [B, nc]
            c_on_loss = self.carrier_on_loss[c_adduct]          # [B, nc]

            fm32 = batch["frag_mass"].float()                   # [B, F_max]
            slot_mz = fm32[:, :, None, None] + c_off[:, None, :, None] + self.h_shift_da[None, None, None, :]

            # Strict per-fragment elemental composition & remaining-hydrogen validity checks
            fe_i = batch["frag_elem"].int()  # [B, F_max, 8]: C=0, H=1, O=2, N=3
            fC, fH, fO, fN = fe_i[..., 0], fe_i[..., 1], fe_i[..., 2], fe_i[..., 3]
            creq_b = c_req[:, None, :]  # [B, 1, nc]
            req_ok = torch.ones((B, F_max, nc), dtype=torch.bool, device=device)
            req_ok = torch.where(creq_b == 1, (fO.unsqueeze(-1) >= 1) & (fH.unsqueeze(-1) >= 2), req_ok)
            req_ok = torch.where(creq_b == 2, (fC.unsqueeze(-1) >= 1) & (fO.unsqueeze(-1) >= 1), req_ok)
            req_ok = torch.where(creq_b == 3, (fO.unsqueeze(-1) >= 2) & (fH.unsqueeze(-1) >= 4), req_ok)
            req_ok = torch.where(creq_b == 4, (fC.unsqueeze(-1) >= 1) & (fO.unsqueeze(-1) >= 2), req_ok)
            req_ok = torch.where(creq_b == 5, (fC.unsqueeze(-1) >= 1) & (fO.unsqueeze(-1) >= 1) & (fH.unsqueeze(-1) >= 4), req_ok)
            req_ok = torch.where(creq_b == 6, (fN.unsqueeze(-1) >= 1) & (fH.unsqueeze(-1) >= 3), req_ok)
            req_ok = torch.where(creq_b == 7, (fC.unsqueeze(-1) >= 2) & (fH.unsqueeze(-1) >= 4), req_ok)

            loss_c_ok = torch.where(is_loss_frag.unsqueeze(-1), c_on_loss[:, None, :] > 0, torch.ones_like(req_ok))
            carrier_h_used = self.req_h_used[c_req.long()]  # [B, nc] int32
            h_rem = fH[:, :, None] - carrier_h_used[:, None, :]  # [B, F_max, nc]
            h_ok = (h_rem[:, :, :, None] + self.h_shift_cnt[None, None, None, :]) >= 0
            mz_ok = (slot_mz >= MIN_FRAG_MZ) & (slot_mz <= (prec_mz_use[:, None, None, None] + 2.5))

            slot_valid_4d = frag_valid[:, :, None, None] & req_ok[:, :, :, None] & loss_c_ok[:, :, :, None] & h_ok & mz_ok
            slot_mz_flat = torch.cat([slot_mz.reshape(B, F_max * n_slots), prec_mz_use.unsqueeze(1)], dim=1)
            slot_valid = torch.cat(
                [slot_valid_4d.reshape(B, F_max * n_slots), torch.ones((B, 1), dtype=torch.bool, device=device)],
                dim=1,
            )
            logits = torch.cat([frag_logits.reshape(B, F_max * n_slots), prec_logit], dim=1)
            logits = logits.masked_fill(~slot_valid, -1e9)

        return {
            "logits": logits,           # [B, K] fp32
            "slot_mz": slot_mz_flat,    # [B, K] fp32
            "slot_valid": slot_valid,   # [B, K] bool
            "prec_mz": prec_mz_use,     # [B] fp32
        }


# ----------------------------------------------------------------------------- chunked exact scatter-accelerated dual loss


def compute_spectral_loss(
    out: dict[str, torch.Tensor],
    true_mz: torch.Tensor,      # [B, T] fp32
    true_int: torch.Tensor,     # [B, T] fp32 (non-negative; 0 for padding)
    true_valid: torch.Tensor,   # [B, T] bool
    *,
    sample_weight: torch.Tensor | None = None,  # [B] fp32
    frag_weight: float = 0.85,
    match_chunk_size: int = 32,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact differentiable dual-metric cosine + entropy loss in fp32:
        `0.50 * (1 - cos_sqrt) + 0.50 * (1 - spectral_entropy)`
    on fragment (`<= prec_mz - 1.5 Da`, 85%) and full spectra (15%).

    Uses chunked `no_grad()` nearest-peak matching (bounding transient `[chunk_b, T, K]` VRAM
    to `< 200 MB` even at `B=512, K=11,521`) + differentiable `scatter_add` (`[B, K] -> [B, T]`).
    """
    logits = out["logits"].float()        # [B, K]
    slot_mz = out["slot_mz"].float()      # [B, K]
    slot_valid = out["slot_valid"]        # [B, K]
    prec_mz = out["prec_mz"].float()      # [B]

    B, K = logits.shape
    T = true_mz.shape[1]
    device = logits.device
    cut = prec_mz - BELOW_PRECURSOR_DA

    with torch.amp.autocast(device_type=device.type, enabled=False):
        tmz = true_mz.float()
        tint = true_int.float().clamp_min(0.0) * true_valid.float()

        true_frag_mask = true_valid & (tmz <= cut.unsqueeze(1))
        slot_frag_mask = slot_valid & (slot_mz <= cut.unsqueeze(1))

        with torch.no_grad():
            tol = torch.clamp(tmz * (TOL_PPM * 1e-6), min=TOL_DA)  # [B, T]
            argmin_full = torch.empty((B, K), dtype=torch.long, device=device)
            has_match_full = torch.empty((B, K), dtype=torch.bool, device=device)
            argmin_frag = torch.empty((B, K), dtype=torch.long, device=device)
            has_match_frag = torch.empty((B, K), dtype=torch.bool, device=device)

            step = max(1, int(match_chunk_size))
            for s0 in range(0, B, step):
                s1 = min(s0 + step, B)
                diff = torch.abs(tmz[s0:s1].unsqueeze(2) - slot_mz[s0:s1].unsqueeze(1))  # [cb, T, K]
                tol_c = tol[s0:s1].unsqueeze(2)
                in_tol_full = (diff <= tol_c) & true_valid[s0:s1].unsqueeze(2) & slot_valid[s0:s1].unsqueeze(1)
                d_full = diff.masked_fill(~in_tol_full, 1e6)
                md_full, am_full = d_full.min(dim=1)
                argmin_full[s0:s1] = am_full
                has_match_full[s0:s1] = md_full < 1e5

                in_tol_frag = (diff <= tol_c) & true_frag_mask[s0:s1].unsqueeze(2) & slot_frag_mask[s0:s1].unsqueeze(1)
                d_frag = diff.masked_fill(~in_tol_frag, 1e6)
                md_frag, am_frag = d_frag.min(dim=1)
                argmin_frag[s0:s1] = am_frag
                has_match_frag[s0:s1] = md_frag < 1e5

        def _dual_metrics(
            p: torch.Tensor,
            y: torch.Tensor,
            y_valid: torch.Tensor,
            argmin_t: torch.Tensor,
            has_match: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            p_matched = torch.zeros((B, T), dtype=p.dtype, device=device)
            p_matched = p_matched.scatter_add(1, argmin_t, p * has_match.to(p.dtype))

            # 1. Exact Sqrt-Cosine (Bhattacharyya coefficient)
            cos_sqrt = torch.where(
                y_valid,
                torch.sqrt(p_matched.clamp_min(0.0) + 1e-7) * torch.sqrt(y.clamp_min(0.0)),
                torch.zeros_like(y),
            ).sum(dim=1).clamp(0.0, 1.0)

            # 2. Exact Spectral Entropy Similarity (JSD / ln(4))
            a = p_matched.clamp_min(1e-7)
            b = y.clamp_min(1e-7)
            ab = a + b
            g = ab * torch.log(ab) - a * torch.log(a) - b * torch.log(b)
            g = torch.where(y_valid & (p_matched > 0.0), g, torch.zeros_like(g))
            ent_sim = (g.sum(dim=1) / _LN4).clamp(0.0, 1.0)
            return cos_sqrt, ent_sim

        # Full spectrum view
        y_full_sum = tint.sum(dim=1, keepdim=True)
        has_full = y_full_sum.squeeze(1) > 0.0
        y_full = tint / y_full_sum.clamp_min(1e-8)
        p_full = F.softmax(logits, dim=-1)
        cs_full, ent_full = _dual_metrics(p_full, y_full, true_valid, argmin_full, has_match_full)
        loss_full = 0.50 * (1.0 - cs_full) + 0.50 * (1.0 - ent_full)

        # Fragment-only view (<= prec_mz - 1.5 Da, exact inference scoring regime!)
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

        w_f = torch.where(use_frag, torch.full_like(loss_full, float(frag_weight)), torch.zeros_like(loss_full))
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
    graphs: list[MolCleavageGraphV3],
    *,
    adducts: np.ndarray | list[int],
    instruments: np.ndarray | list[int],
    ce_kinds: np.ndarray | list[int],
    ce_evs: np.ndarray | list[float],
    ce_knowns: np.ndarray | list[bool],
    ce_mins: np.ndarray | list[float] | None = None,
    ce_maxs: np.ndarray | list[float] | None = None,
    polarities: np.ndarray | list[int] | None = None,
    precursor_mzs: np.ndarray | list[float] | None = None,
    carrier_adducts: np.ndarray | list[int] | None = None,
    max_spd: int = MAX_SPD,
) -> dict[str, Any]:
    """Collate a batch of stereo-free `MolCleavageGraphV3` objects and spectrum conditioning tensors."""
    B = len(graphs)
    n_max = max(g.n_atoms for g in graphs)
    b_max = max((g.n_bonds for g in graphs), default=1)
    f_max = max((g.n_frags for g in graphs), default=1)
    b_max_pad = max(b_max, 1)
    T = 1 + n_max

    n_tot = sum(g.n_atoms for g in graphs)
    e_undir_tot = sum(g.n_bonds for g in graphs)

    atom_cat = np.empty((n_tot, 9), dtype=np.uint8)
    atom_cont = np.empty((n_tot, ATOM_CONT_DIM), dtype=np.float32)
    node_batch = np.empty(n_tot, dtype=np.int64)
    node_local_idx = np.empty(n_tot, dtype=np.int64)
    tok_valid = np.zeros((B, T), dtype=np.bool_)
    tok_valid[:, 0] = True  # virtual node always valid

    bond_cat = np.empty((e_undir_tot, 7), dtype=np.uint8)
    bond_batch = np.empty(e_undir_tot, dtype=np.int64)
    bond_local_idx = np.empty(e_undir_tot, dtype=np.int64)
    bond_u_local = np.empty(e_undir_tot, dtype=np.int64)
    bond_v_local = np.empty(e_undir_tot, dtype=np.int64)
    src_u = np.empty(e_undir_tot, dtype=np.int64)
    dst_v = np.empty(e_undir_tot, dtype=np.int64)
    bond_u_pad = np.zeros((B, b_max_pad), dtype=np.int64)
    bond_v_pad = np.zeros((B, b_max_pad), dtype=np.int64)

    vnode_spd = max_spd + 2
    unreach_spd = max_spd + 1
    spd_full = np.full((B, T, T), unreach_spd, dtype=np.uint8)
    spd_full[:, 0, :] = vnode_spd
    spd_full[:, :, 0] = vnode_spd
    spd_full[:, 0, 0] = 0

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
        tok_valid[i, 1 : 1 + na] = True
        spd_full[i, 1 : 1 + na, 1 : 1 + na] = g.spd

        if nb > 0:
            bond_cat[b_off : b_off + nb] = g.bond_cat
            bond_batch[b_off : b_off + nb] = i
            bond_local_idx[b_off : b_off + nb] = np.arange(nb, dtype=np.int64)
            bu = g.bond_u.astype(np.int64)
            bv = g.bond_v.astype(np.int64)
            bond_u_local[b_off : b_off + nb] = bu
            bond_v_local[b_off : b_off + nb] = bv
            src_u[b_off : b_off + nb] = bu + n_off
            dst_v[b_off : b_off + nb] = bv + n_off
            bond_u_pad[i, :nb] = bu
            bond_v_pad[i, :nb] = bv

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
    deg = np.zeros(n_tot, dtype=np.float32)
    if edge_dst.size > 0:
        np.add.at(deg, edge_dst, 1.0)
    deg_inv = (1.0 / np.maximum(deg, 1.0)).reshape(-1, 1)

    add_arr = np.asarray(adducts, dtype=np.int64)
    pol_arr = (
        np.asarray(polarities, dtype=np.int64)
        if polarities is not None
        else ADDUCT_POLARITY[np.clip(add_arr, 0, len(ADDUCT_POLARITY) - 1)].astype(np.int64)
    )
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
        "tok_valid": torch.from_numpy(tok_valid),
        "spd_full": torch.from_numpy(spd_full),
        "bond_cat": torch.from_numpy(bond_cat),
        "bond_batch": torch.from_numpy(bond_batch),
        "bond_local_idx": torch.from_numpy(bond_local_idx),
        "bond_u_local": torch.from_numpy(bond_u_local),
        "bond_v_local": torch.from_numpy(bond_v_local),
        "bond_u_pad": torch.from_numpy(bond_u_pad),
        "bond_v_pad": torch.from_numpy(bond_v_pad),
        "src_u": torch.from_numpy(src_u),
        "dst_v": torch.from_numpy(dst_v),
        "edge_src": torch.from_numpy(edge_src),
        "edge_dst": torch.from_numpy(edge_dst),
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
        "adduct": torch.as_tensor(add_arr),
        "polarity": torch.as_tensor(pol_arr),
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


# ----------------------------------------------------------------------------- 100%-coverage model health & checkpoint I/O

TRACKED_MODULES: tuple[str, ...] = (
    "node_enc",
    "edge_enc",
    "cond_enc.adduct_emb",
    "cond_enc.instrument_emb",
    "cond_enc.ce_kind_emb",
    "cond_enc.polarity_emb",
    "cond_enc.ce_cont_mlp",
    "cond_enc.proj",
    "virtual_node",
    "vnode_cond_proj",
    "spd_bias",
    "gt_layers",
    "frag_pool_gate",
    "loss_attn_emb",
    "loss_attn_k",
    "frag_type_emb",
    "loss_id_emb",
    "frag_proj",
    "prec_proj",
    "frag_transformer",
    "peak_head",
    "prec_head",
)


def _iter_tracked_params(model: nn.Module, path: str) -> list[tuple[str, torch.Tensor]]:
    cur: Any = model
    for part in path.split("."):
        cur = getattr(cur, part)
    if isinstance(cur, nn.Parameter):
        return [("weight", cur)]
    return list(cur.named_parameters())


def snapshot_init_weights(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    """Snapshot initial parameter tensors per tracked module/parameter for `pipeline/model_health.py`."""
    snap: dict[str, dict[str, torch.Tensor]] = {}
    for mod_name in TRACKED_MODULES:
        snap[mod_name] = {k: v.detach().float().cpu().clone() for k, v in _iter_tracked_params(model, mod_name)}
    return snap


def compute_model_health(
    model: FioraG3Model,
    init_snap: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Compute per-module `rel_l2` and conditioning embedding norms for `pipeline/model_health.py`."""
    rel_l2: dict[str, float] = {}
    for mod_name in TRACKED_MODULES:
        num_sq = 0.0
        den_sq = 0.0
        for k, v in _iter_tracked_params(model, mod_name):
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
        "polarity_emb": {
            POLARITIES[i]: float(model.cond_enc.polarity_emb.weight[i].detach().float().norm().item())
            for i in range(len(POLARITIES))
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
    model: FioraG3Model,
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
) -> tuple[FioraG3Model, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = FioraG3Config(**ckpt["config"])
    model = FioraG3Model(cfg)
    sd = ckpt["ema_state_dict"] if (use_ema and "ema_state_dict" in ckpt) else ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ckpt.get("meta", {})
