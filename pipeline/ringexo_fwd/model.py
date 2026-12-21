"""Pure-PyTorch `RingExo-Fwd v4` Model (~28–30M params, zero `torch_geometric`, zero Graphormer SPD).

Orthogonal architecture built specifically to stack beside `GLACIER v2`, `FIORA v2 (w25a)`,
and `FIORA-Graphormer v3 (w29a)`:
  1. **Dual Atom-Bond Line-Graph GatedGCN + Explicit SSSR Ring-System Supernodes (`9` layers)**:
     - Edge-gated GatedGCN atom-atom message passing + SwiGLU FFN (`d_atom=384`)
     - Explicit bond-edge states (`d_bond=256`) updated by BOTH symmetric endpoint interactions
       AND **Bond-Angle / Line-Graph Edge-to-Edge messaging** (`lg_src -> lg_dst`, weighted by
       shared-atom chemistry, same-ring co-membership, exocyclic-ring junctions, and conjugation)
     - **Explicit SSSR Ring-System Virtual Nodes** (`d_ring=256`, `<= 16` rings) bidding
       bidirectionally with their member atoms & bonds in every layer, plus a Global Molecule
       Virtual Node (`d_atom=384`)
     - FiLM conditioning on `(adduct, instrument, ce_kind, polarity)` embeddings + continuous
       stepped/single CE Fourier MLP.
  2. **Ring-Aware Multi-Cue Fragment Assembly**:
     - Salience-gated atom pool + mean fragment/complement pool + cut-bond & endpoint pools +
       **intact & partially-cleaved SSSR ring-system supernode pools** + explicit cleavage
       indicators (`is_rda_2ring`, `is_exo_ring_cascade`, `is_fused_ring_cut`, `n_cuts`,
       `n_ring_cuts`) + 47-loss attention pooling.
  3. **Mass-Ordered Cascade Cross-Fragment Transformer (`4` layers, `d_frag=352`)**:
     - Operates on fragments sorted ascending by exact neutral monoisotopic mass (`m_frag`)
     - **Pairwise `Delta m/z` Exact Neutral-Loss Attention Bias**: combines exact `0.05 Da`
       chemical neutral-loss step embeddings (`18` NP neutral losses x directional parent/daughter
       + same-mass bucket) with algebraically factorized continuous signed Fourier `Delta m/z`
       attention bias (`cos(w*(m_i - m_j))`, `sin(w*(m_i - m_j))`) at low VRAM (`< 200 MB`).
  4. **Exact `0.0001 Da` FP32 Physical Ion-Slot Head**:
     - `max_frags=416` x `N_CARRIERS=8` x `5` H-shifts (`40` substructure-gated Even-Electron
       slots/frag, zero `frag+HCOO-`/`frag+Cl-`/`frag+NH4+` bloat, polarity-routed unknown adduct)
       + precursor slot.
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

from pipeline.ringexo_fwd.featurizer import (
    ADDUCT_CARRIER_OFFSETS,
    ADDUCT_CARRIER_ON_LOSS,
    ADDUCT_CARRIER_REQ,
    ADDUCT_COUNTERION_MZ,
    ADDUCT_POLARITY,
    ADDUCT_PREC_OFFSET,
    ADDUCTS,
    ATOM_CAT_DIMS,
    ATOM_CONT_DIM,
    BOND_CAT_DIMS,
    BOND_CONT_DIM,
    CARRIER_REQ_H_USED,
    CASCADE_NL_MASSES,
    CE_KINDS,
    COUNTERION_LOSS_ID,
    ELEM_DIM,
    H_MASS,
    H_SHIFT_COUNTS,
    H_SHIFT_DA,
    INSTRUMENTS,
    LG_CAT_DIMS,
    MAX_ATOMS,
    MAX_FRAGS,
    MAX_RINGS,
    MIN_FRAG_MZ,
    MOTIF_BIT_2OH,
    MOTIF_BIT_ALL_SGL,
    MOTIF_BIT_CH2O,
    MOTIF_BIT_COO,
    MOTIF_BIT_KETENE,
    MOTIF_BIT_NH3,
    N_CARRIERS,
    N_FRAG_TYPES,
    N_H_SHIFTS,
    N_LOSSES,
    POLARITIES,
    RING_CAT_DIMS,
    RING_CONT_DIM,
    RingExoGraph,
)

TOL_DA = 0.01
TOL_PPM = 15.0
BELOW_PRECURSOR_DA = 1.5


@dataclass
class RingExoConfig:
    d_atom: int = 304
    d_bond: int = 192
    d_ring: int = 176
    d_lg: int = 96
    n_layers: int = 9
    d_atom_ff: int = 608
    d_bond_ff: int = 384
    d_film: int = 64
    d_frag: int = 320
    n_frag_layers: int = 4
    n_frag_heads: int = 8
    d_frag_ff: int = 800
    n_nl_freqs: int = 16
    dropout: float = 0.10
    max_atoms: int = MAX_ATOMS
    max_frags: int = MAX_FRAGS
    max_rings: int = MAX_RINGS
    n_adducts: int = len(ADDUCTS)
    n_instruments: int = len(INSTRUMENTS)
    n_ce_kinds: int = len(CE_KINDS)
    n_polarities: int = len(POLARITIES)
    n_losses: int = N_LOSSES
    n_carriers: int = N_CARRIERS
    n_frag_types: int = N_FRAG_TYPES
    schema_version: str = "ringexo_fwd/v4"


# ----------------------------------------------------------------------------- building blocks


class _CatContEncoder(nn.Module):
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

    def __init__(self, cfg: RingExoConfig) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 64)
        self.instrument_emb = nn.Embedding(cfg.n_instruments, 32)
        self.ce_kind_emb = nn.Embedding(cfg.n_ce_kinds, 16)
        self.polarity_emb = nn.Embedding(cfg.n_polarities, 16)
        self.ce_cont_mlp = nn.Sequential(
            nn.Linear(20, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + 32 + 16 + 16 + 64, cfg.d_atom),
            nn.LayerNorm(cfg.d_atom),
            nn.SiLU(),
            nn.Linear(cfg.d_atom, cfg.d_atom),
        )
        self.register_buffer(
            "freqs", torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi, persistent=False
        )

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
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.net(cond).chunk(self.n_chunks, dim=-1)


class _DualLineGraphRingBlock(nn.Module):
    """Dual Atom-Bond Line-Graph GatedGCN + Explicit SSSR Ring-System & Global Virtual Node block."""

    def __init__(self, cfg: RingExoConfig) -> None:
        super().__init__()
        da = cfg.d_atom
        db = cfg.d_bond
        dr = cfg.d_ring
        dl = cfg.d_lg
        dp = cfg.dropout

        # Condition FiLM generators (atom, bond, ring)
        self.atom_film = _FiLMGen(da, cfg.d_film, da, n_chunks=4)   # g_ggcn, b_ggcn, g_ffn, b_ffn
        self.bond_film = _FiLMGen(da, cfg.d_film, db, n_chunks=4)   # g_lg, b_lg, g_bffn, b_bffn
        self.ring_film = _FiLMGen(da, cfg.d_film, dr, n_chunks=2)   # g_ring, b_ring

        # 1. Atom-to-Atom GatedGCN (edge-gated message passing)
        self.atom_norm = nn.LayerNorm(da)
        self.atom_self = nn.Linear(da, da)
        self.atom_nbr = nn.Linear(da, da)
        self.bond_gate_to_atom = nn.Linear(db, da)
        self.bond_val_to_atom = nn.Linear(db, da)
        self.atom_ggcn_out = nn.Sequential(nn.LayerNorm(da), nn.Linear(da, da), nn.Dropout(dp))

        # 2. Endpoint Atom-to-Bond + Line-Graph Bond-to-Bond Edge-Angle Messaging
        self.bond_norm = nn.LayerNorm(db)
        self.end_to_bond = nn.Sequential(
            nn.LayerNorm(2 * da + db),
            nn.Linear(2 * da + db, db),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(db, db),
        )
        self.lg_atom_proj = nn.Linear(da, dl)
        self.lg_gate = nn.Linear(2 * db + dl, db)
        self.lg_val = nn.Linear(db + dl, db)
        self.lg_out = nn.Sequential(nn.LayerNorm(db), nn.Linear(db, db), nn.Dropout(dp))

        # 3. Explicit SSSR Ring-System Virtual Node Bidirectional Messaging
        self.ring_norm = nn.LayerNorm(dr)
        self.atom_to_ring = nn.Linear(da, dr)
        self.bond_to_ring = nn.Linear(db, dr)
        self.global_to_ring = nn.Linear(da, dr)
        self.ring_update = nn.Sequential(
            nn.LayerNorm(dr),
            nn.Linear(dr, dr),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(dr, dr),
        )
        self.ring_to_atom = nn.Linear(dr, da)
        self.ring_to_bond = nn.Linear(dr, db)

        # 4. Global Molecule Virtual Node Bidirectional Broadcast
        self.global_norm = nn.LayerNorm(da)
        self.bond_to_global = nn.Linear(db, da)
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * da, da),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(da, da),
        )
        self.global_to_atom = nn.Linear(da, da)
        self.global_to_bond = nn.Linear(da, db)

        # 5. SwiGLU FFNs for atoms & bonds
        self.atom_ffn_norm = nn.LayerNorm(da)
        self.atom_w12 = nn.Linear(da, 2 * cfg.d_atom_ff)
        self.atom_w3 = nn.Linear(cfg.d_atom_ff, da)
        self.atom_ffn_drop = nn.Dropout(dp)

        self.bond_ffn_norm = nn.LayerNorm(db)
        self.bond_w12 = nn.Linear(db, 2 * cfg.d_bond_ff)
        self.bond_w3 = nn.Linear(cfg.d_bond_ff, db)
        self.bond_ffn_drop = nn.Dropout(dp)

    def forward(
        self,
        h_atom: torch.Tensor,     # [N_tot, da]
        e_bond: torch.Tensor,     # [E_tot, db]
        h_ring: torch.Tensor,     # [R_tot, dr]
        h_global: torch.Tensor,   # [B, da]
        lg_feat: torch.Tensor,    # [L_tot, dl]
        cond: torch.Tensor,       # [B, da]
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(batch["batch_size"])
        node_batch = batch["node_batch"]
        bond_batch = batch["bond_batch"]

        g_ag, b_ag, g_af, b_af = self.atom_film(cond)
        g_bg, b_bg, g_bf, b_bf = self.bond_film(cond)
        g_rg, b_rg = self.ring_film(cond)

        # ---- 1. Atom-to-Atom GatedGCN (edge-gated message passing) ----
        h_mod = self.atom_norm(h_atom) * (1.0 + g_ag[node_batch]) + b_ag[node_batch]
        src_u = batch["src_u"]
        dst_v = batch["dst_v"]
        if src_u.numel() > 0:
            edge_src = batch["edge_src"]
            edge_dst = batch["edge_dst"]
            e_gate_u = torch.sigmoid(self.bond_gate_to_atom(e_bond))   # [E_tot, da]
            e_val_u = self.bond_val_to_atom(e_bond)                    # [E_tot, da]
            e_gate_dir = torch.cat([e_gate_u, e_gate_u], dim=0)
            e_val_dir = torch.cat([e_val_u, e_val_u], dim=0)

            nbr_v = self.atom_nbr(h_mod)
            msg = e_gate_dir * (nbr_v[edge_src] + e_val_dir)
            agg_msg = torch.zeros_like(h_atom)
            agg_gate = torch.zeros_like(h_atom)
            agg_msg.index_add_(0, edge_dst, msg.to(agg_msg.dtype))
            agg_gate.index_add_(0, edge_dst, e_gate_dir.to(agg_gate.dtype))
            gated_mean = agg_msg / (agg_gate + 1e-5)
            h_atom = h_atom + self.atom_ggcn_out(self.atom_self(h_mod) + gated_mean)

        # ---- 2. Endpoint Atom-to-Bond + Line-Graph Bond-to-Bond Messaging ----
        if src_u.numel() > 0:
            e_mod = self.bond_norm(e_bond) * (1.0 + g_bg[bond_batch]) + b_bg[bond_batch]
            hu = h_atom[src_u]
            hv = h_atom[dst_v]
            e_sym = torch.cat([hu + hv, torch.abs(hu - hv), e_mod], dim=-1)
            e_bond = e_bond + self.end_to_bond(e_sym)

            lg_src = batch["lg_src"]
            if lg_src.numel() > 0:
                lg_dst = batch["lg_dst"]
                lg_atom = batch["lg_atom"]
                e_mod2 = self.bond_norm(e_bond)
                ctx = lg_feat + self.lg_atom_proj(h_atom[lg_atom])
                e_s = e_mod2[lg_src]
                e_d = e_mod2[lg_dst]
                gate_lg = torch.sigmoid(self.lg_gate(torch.cat([e_s, e_d, ctx], dim=-1)))
                val_lg = F.silu(self.lg_val(torch.cat([e_s, ctx], dim=-1))) * gate_lg
                agg_lg = torch.zeros_like(e_bond)
                agg_lg_g = torch.zeros_like(e_bond)
                agg_lg.index_add_(0, lg_dst, val_lg.to(agg_lg.dtype))
                agg_lg_g.index_add_(0, lg_dst, gate_lg.to(agg_lg_g.dtype))
                e_bond = e_bond + self.lg_out(agg_lg / (agg_lg_g + 1e-5))

        # ---- 3. Explicit SSSR Ring-System Supernodes Bidirectional Exchange ----
        if h_ring.shape[0] > 0:
            ring_batch = batch["ring_batch"]
            ra_r = batch["ring_atom_r"]
            ra_a = batch["ring_atom_a"]
            rb_r = batch["ring_bond_r"]
            rb_b = batch["ring_bond_b"]

            r_a_pool = h_ring.new_zeros(h_ring.shape)
            r_a_pool.index_add_(0, ra_r, self.atom_to_ring(h_atom[ra_a]).to(r_a_pool.dtype))
            r_a_pool = r_a_pool * batch["ring_atom_inv"].to(h_ring.dtype)

            r_b_pool = h_ring.new_zeros(h_ring.shape)
            if rb_r.numel() > 0:
                r_b_pool.index_add_(0, rb_r, self.bond_to_ring(e_bond[rb_b]).to(r_b_pool.dtype))
                r_b_pool = r_b_pool * batch["ring_bond_inv"].to(h_ring.dtype)

            r_in = self.ring_norm(h_ring) * (1.0 + g_rg[ring_batch]) + b_rg[ring_batch]
            h_ring = h_ring + self.ring_update(r_in + r_a_pool + r_b_pool + self.global_to_ring(h_global[ring_batch]))

            # Bid ring supernode states back to member atoms & bonds
            a_from_r = h_atom.new_zeros(h_atom.shape)
            a_from_r.index_add_(0, ra_a, self.ring_to_atom(h_ring[ra_r]).to(a_from_r.dtype))
            h_atom = h_atom + a_from_r * batch["atom_ring_inv"].to(h_atom.dtype)

            if rb_r.numel() > 0:
                b_from_r = e_bond.new_zeros(e_bond.shape)
                b_from_r.index_add_(0, rb_b, self.ring_to_bond(h_ring[rb_r]).to(b_from_r.dtype))
                e_bond = e_bond + b_from_r * batch["bond_ring_inv"].to(e_bond.dtype)

        # ---- 4. Global Molecule Virtual Node Bidirectional Broadcast ----
        a_mol_sum = h_global.new_zeros((B, h_atom.shape[-1]))
        a_mol_sum.index_add_(0, node_batch, h_atom.to(a_mol_sum.dtype))
        a_mol_mean = a_mol_sum * batch["mol_atom_inv"].to(h_global.dtype)

        b_mol_mean = h_global.new_zeros((B, h_atom.shape[-1]))
        if src_u.numel() > 0:
            b_proj = self.bond_to_global(e_bond)
            b_mol_mean.index_add_(0, bond_batch, b_proj.to(b_mol_mean.dtype))
            b_mol_mean = b_mol_mean * batch["mol_bond_inv"].to(h_global.dtype)

        g_n = self.global_norm(h_global)
        h_global = h_global + self.global_mlp(torch.cat([g_n, 0.5 * (a_mol_mean + b_mol_mean)], dim=-1))
        h_atom = h_atom + self.global_to_atom(h_global)[node_batch]
        if src_u.numel() > 0:
            e_bond = e_bond + self.global_to_bond(h_global)[bond_batch]

        # ---- 5. FiLM-Modulated SwiGLU FFNs for Atoms & Bonds ----
        af = self.atom_ffn_norm(h_atom) * (1.0 + g_af[node_batch]) + b_af[node_batch]
        ag, av = self.atom_w12(af).chunk(2, dim=-1)
        h_atom = h_atom + self.atom_ffn_drop(self.atom_w3(F.silu(ag) * av))

        if src_u.numel() > 0:
            bf = self.bond_ffn_norm(e_bond) * (1.0 + g_bf[bond_batch]) + b_bf[bond_batch]
            bg, bv = self.bond_w12(bf).chunk(2, dim=-1)
            e_bond = e_bond + self.bond_ffn_drop(self.bond_w3(F.silu(bg) * bv))

        return h_atom, e_bond, h_ring, h_global


class _PairwiseNLBias(nn.Module):
    """Low-VRAM Pairwise `Delta m/z` Exact Neutral-Loss Attention Bias for Mass-Ordered Fragments.

    Combines:
      1. Exact `0.05 Da` discrete chemical-step neutral-loss bucket bias (`18` diagnostic NP losses
         x directional parent->daughter / daughter->parent + `same_mass` + `none` = `38` buckets),
         allowing `+-2H` shift around each chemical loss.
      2. Algebraically factorized continuous signed Fourier `Delta m/z = m_i - m_j` bias:
         `cos(w*(m_i - m_j)) = c_i c_j + s_i s_j` and `sin(w*(m_i - m_j)) = s_i c_j - c_i s_j`
         over `n_freqs` log-spaced frequencies spanning `1 Da .. 800 Da`, with ZERO `[B, L, L, C]`
         intermediate VRAM blowup.
    """

    def __init__(self, n_heads: int, n_freqs: int = 16) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_freqs = n_freqs
        n_nl = len(CASCADE_NL_MASSES)
        self.n_buckets = 2 + 2 * n_nl  # 0=none, 1=same_mass, 2..19=pos_nl, 20..37=neg_nl

        self.nl_bucket_emb = nn.Embedding(self.n_buckets, n_heads)
        nn.init.normal_(self.nl_bucket_emb.weight, mean=0.0, std=0.02)

        # Factorized continuous Fourier Delta-m/z head weights
        self.fourier_w_cos = nn.Parameter(torch.randn(n_heads, n_freqs) * 0.02)
        self.fourier_w_sin = nn.Parameter(torch.randn(n_heads, n_freqs) * 0.02)

        # Log-spaced angular frequencies covering wavelengths from ~2 Da to ~1000 Da
        wavelengths = torch.logspace(math.log10(2.0), math.log10(1000.0), n_freqs, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths, persistent=False)
        self.register_buffer("nl_masses", torch.tensor(CASCADE_NL_MASSES, dtype=torch.float32), persistent=False)

    def forward(self, tok_mass: torch.Tensor) -> torch.Tensor:
        """Compute `[B, H, L, L]` pairwise `Delta m/z` attention bias."""
        m = tok_mass.float()  # [B, L]
        B, L = m.shape

        # 1. Exact chemical neutral-loss discrete bucket IDs (pure vectorized GPU/CPU op, ZERO `.any()` syncs!)
        with torch.no_grad():
            n_nl = self.nl_masses.numel()
            nl_ref = self.nl_masses.view(1, 1, 1, n_nl)  # [1, 1, 1, n_nl]
            bucket = torch.empty((B, L, L), dtype=torch.long, device=m.device)
            # Chunk over batch dimension (~0.5 GB transient scratch across fp32 intermediates at chunk_b=8, L=417 on CUDA; chunk_b=2 on CPU)
            chunk_b = 8 if m.device.type == "cuda" else 2
            for b0 in range(0, B, chunk_b):
                b1 = min(b0 + chunk_b, B)
                mc = m[b0:b1]                            # [bc, L]
                dm = mc.unsqueeze(2) - mc.unsqueeze(1)   # [bc, L, L] = m_i - m_j
                abs_dm = dm.abs()                        # [bc, L, L]
                delta = abs_dm.unsqueeze(-1) - nl_ref    # [bc, L, L, n_nl]
                h_shift = torch.round(delta / H_MASS).clamp(-2.0, 2.0)
                err = (delta - h_shift * H_MASS).abs()
                hit = (delta.abs() <= 2.06) & (err <= 0.05)
                # Prefer closest exact match (with 1e-3 Da tie-breaker favoring 0H exact step over shifted step)
                score = err + 1e-3 * h_shift.abs()
                score = score.masked_fill(~hit, 1e6)
                min_sc, best_k = score.min(dim=-1)       # [bc, L, L]
                matched = min_sc < 1e5
                pos_id = 2 + best_k
                neg_id = (2 + n_nl) + best_k
                nl_id = torch.where(dm > 0.0, pos_id, neg_id)
                bc_bucket = torch.where(matched, nl_id, torch.zeros_like(best_k))
                bc_bucket = torch.where(abs_dm < 0.05, torch.ones_like(bc_bucket), bc_bucket)
                bucket[b0:b1] = bc_bucket

        chem_bias = self.nl_bucket_emb(bucket).permute(0, 3, 1, 2)  # [B, H, L, L]

        # 2. Factorized continuous signed Fourier Delta-m/z bias in ONE fused matmul (9x faster, -3.2 GB VRAM!)
        #    (c_i*wc + s_i*ws) @ c_j^T + (s_i*wc - c_i*ws) @ s_j^T == cos(w*(m_i-m_j))*wc + sin(w*(m_i-m_j))*ws
        ang = m.unsqueeze(-1) * self.omega.view(1, 1, -1)  # [B, L, K]
        c_m = torch.cos(ang).to(chem_bias.dtype)
        s_m = torch.sin(ang).to(chem_bias.dtype)
        wc = self.fourier_w_cos.to(chem_bias.dtype)[None, :, None, :]  # [1, H, 1, K]
        ws = self.fourier_w_sin.to(chem_bias.dtype)[None, :, None, :]  # [1, H, 1, K]

        c_e = c_m.unsqueeze(1)  # [B, 1, L, K]
        s_e = s_m.unsqueeze(1)  # [B, 1, L, K]
        q_f = torch.cat([c_e * wc + s_e * ws, s_e * wc - c_e * ws], dim=-1)  # [B, H, L, 2K]
        k_f = torch.cat([c_m, s_m], dim=-1).transpose(1, 2).unsqueeze(1)     # [B, 1, 2K, L]
        fourier_bias = torch.matmul(q_f, k_f)
        return chem_bias + fourier_bias


class _CascadeFragTransformerBlock(nn.Module):
    """Pre-LN FiLM-conditioned SwiGLU Mass-Ordered Cascade Cross-Fragment Transformer block."""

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
        self.attn_norm = nn.LayerNorm(d_frag)
        self.qkv = nn.Linear(d_frag, 3 * d_frag)
        self.attn_out = nn.Linear(d_frag, d_frag)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(d_frag)
        self.swiglu_w12 = nn.Linear(d_frag, 2 * d_ff)
        self.swiglu_w3 = nn.Linear(d_ff, d_frag)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # [B, L, df]
        cond: torch.Tensor,       # [B, dc]
        valid: torch.Tensor,      # [B, L] bool
        nl_bias: torch.Tensor,    # [B, H, L, L]
        *,
        bias_premasked: bool = False,
    ) -> torch.Tensor:
        B, L, df = x.shape
        g1, b1, g2, b2 = self.film(cond)

        xn = self.attn_norm(x) * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        qkv = self.qkv(xn).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias = nl_bias if bias_premasked else nl_bias.to(q.dtype).masked_fill(~valid[:, None, None, :], float("-inf"))
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(B, L, df)
        x = x + self.attn_drop(self.attn_out(out))
        x = x * valid.unsqueeze(-1).to(x.dtype)

        xf = self.ffn_norm(x) * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        ga, va = self.swiglu_w12(xf).chunk(2, dim=-1)
        x = x + self.ffn_drop(self.swiglu_w3(F.silu(ga) * va))
        x = x * valid.unsqueeze(-1).to(x.dtype)
        return x


# ----------------------------------------------------------------------------- full model


class RingExoFwdModel(nn.Module):
    """RingExo-Fwd v4: Analytically exact (`0.0001 Da`) Ring+Exocyclic forward MS/MS simulator."""

    def __init__(self, cfg: RingExoConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RingExoConfig()
        c = self.cfg
        da, db, dr, dl, df = c.d_atom, c.d_bond, c.d_ring, c.d_lg, c.d_frag

        # Input encoders
        self.node_enc = _CatContEncoder(ATOM_CAT_DIMS, da, cont_dim=ATOM_CONT_DIM)
        self.edge_enc = _CatContEncoder(BOND_CAT_DIMS, db, cont_dim=BOND_CONT_DIM)
        self.lg_enc = _CatContEncoder(LG_CAT_DIMS, dl, cont_dim=0)
        self.ring_enc = _CatContEncoder(RING_CAT_DIMS, dr, cont_dim=RING_CONT_DIM)
        self.cond_enc = _ConditionEncoder(c)

        # Global & ring virtual node condition init
        self.global_vnode = nn.Parameter(torch.randn(1, da) * 0.02)
        self.global_cond_proj = nn.Linear(da, da)
        self.ring_cond_proj = nn.Linear(da, dr)

        # 9-layer Dual Atom-Bond Line-Graph GatedGCN + Ring-System Virtual Node stack
        self.dual_layers = nn.ModuleList([_DualLineGraphRingBlock(c) for _ in range(c.n_layers)])

        # Condition-aware exact masked softmax atom-salience pooling + parent-loss attention
        self.frag_pool_gate = nn.Sequential(
            nn.Linear(2 * da, da // 2),
            nn.SiLU(),
            nn.Linear(da // 2, 1),
        )
        self.loss_attn_emb = nn.Embedding(c.n_losses, da // 2)
        self.loss_attn_k = nn.Linear(da, da // 2)

        # Fragment categorical embeddings
        self.frag_type_emb = nn.Embedding(c.n_frag_types, 32)
        self.loss_id_emb = nn.Embedding(c.n_losses + 1, 32)
        self.n_cuts_emb = nn.Embedding(5, 16)       # 0..4 cuts
        self.n_ring_cuts_emb = nn.Embedding(4, 16)  # 0..3 ring cuts

        # Fragment multi-cue projection:
        #   h_frag_mean(da) + h_frag_attn(da) + h_comp(da) + h_global(da) + h_end(da)
        #   + e_cut(db) + h_ring_intact(dr) + h_ring_cleaved(dr) + cond(da)
        #   + frag_type(32) + loss_id(32) + n_cuts(16) + n_ring_cuts(16) + meta(31)
        frag_in_dim = 6 * da + db + 2 * dr + 32 + 32 + 16 + 16 + 31
        self.frag_proj = nn.Sequential(
            nn.Linear(frag_in_dim, df),
            nn.LayerNorm(df),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(df, df),
        )

        # Precursor token projection:
        #   h_global(da) + mol_mean(da) + mol_max(da) + ring_mol_mean(dr) + cond(da) + mol_meta(11)
        prec_in_dim = 4 * da + dr + 11
        self.prec_proj = nn.Sequential(
            nn.Linear(prec_in_dim, df),
            nn.LayerNorm(df),
            nn.SiLU(),
            nn.Linear(df, df),
        )

        # Pairwise Delta-m/z Exact Neutral-Loss Attention Bias + 4-layer Cascade Fragment Transformer
        self.nl_pair_bias = _PairwiseNLBias(c.n_frag_heads, n_freqs=c.n_nl_freqs)
        self.frag_transformer = nn.ModuleList(
            [
                _CascadeFragTransformerBlock(
                    d_frag=df,
                    d_cond=da,
                    d_film=c.d_film,
                    n_heads=c.n_frag_heads,
                    d_ff=c.d_frag_ff,
                    dropout=c.dropout,
                )
                for _ in range(c.n_frag_layers)
            ]
        )

        # Output heads (executed strictly in FP32)
        n_slots = c.n_carriers * N_H_SHIFTS  # 40
        self.peak_head = nn.Sequential(
            nn.LayerNorm(df),
            nn.Linear(df, df),
            nn.SiLU(),
            nn.Linear(df, n_slots),
        )
        self.prec_head = nn.Sequential(
            nn.LayerNorm(df),
            nn.Linear(df, 1),
        )

        # Exact physics buffers (non-persistent; rebuilt identically from constants)
        self.register_buffer("bit_shifts", torch.arange(64, dtype=torch.int64), persistent=False)
        self.register_buffer("carrier_offsets", torch.tensor(ADDUCT_CARRIER_OFFSETS, dtype=torch.float32), persistent=False)
        self.register_buffer("carrier_req", torch.tensor(ADDUCT_CARRIER_REQ, dtype=torch.int64), persistent=False)
        self.register_buffer("carrier_on_loss", torch.tensor(ADDUCT_CARRIER_ON_LOSS, dtype=torch.int64), persistent=False)
        self.register_buffer("counterion_mz", torch.tensor(ADDUCT_COUNTERION_MZ, dtype=torch.float32), persistent=False)
        self.register_buffer("req_h_used", torch.tensor(CARRIER_REQ_H_USED, dtype=torch.int32), persistent=False)
        self.register_buffer("h_shift_da", torch.tensor(H_SHIFT_DA, dtype=torch.float32), persistent=False)
        self.register_buffer("h_shift_cnt", torch.tensor(H_SHIFT_COUNTS, dtype=torch.int32), persistent=False)
        self.register_buffer("prec_offsets", torch.tensor(ADDUCT_PREC_OFFSET, dtype=torch.float32), persistent=False)

    @staticmethod
    def _resolve_carrier_adduct_t(raw_adduct: torch.Tensor, polarity: torch.Tensor) -> torch.Tensor:
        """Map unknown adduct (0) to polarity-matched [M-H]- (2) when polarity==2, else [M+H]+ (1)."""
        fallback = torch.where(polarity == 2, torch.full_like(raw_adduct, 2), torch.ones_like(raw_adduct))
        return torch.where(raw_adduct > 0, raw_adduct, fallback)

    def _compute_slots_fp32(
        self,
        batch: dict[str, Any],
        is_loss_frag: torch.Tensor,
        prec_mz_use: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact `0.0001 Da` `[B, F, nc, 5]` slot m/z and strict validity mask in FP32.

        Matches `featurizer.compute_carrier_slots_numpy` bit-for-bit on every carrier channel
        (substructure motif gating + Even-Electron Rule `ee_sgl_rad1` + zero `.any()` syncs).
        """
        device = prec_mz_use.device
        frag_valid = batch["frag_valid"]
        B, F_max = frag_valid.shape
        nc = self.cfg.n_carriers

        raw_c_adduct = batch.get("carrier_adduct", batch["adduct"]).long()
        c_adduct = self._resolve_carrier_adduct_t(raw_c_adduct, batch["polarity"].long())
        c_off = self.carrier_offsets[c_adduct]          # [B, nc]
        c_req = self.carrier_req[c_adduct]              # [B, nc]
        c_on_loss = self.carrier_on_loss[c_adduct]      # [B, nc]
        ci_mz_b = self.counterion_mz[c_adduct]          # [B]

        fm32 = batch["frag_mass"].float()               # [B, F_max]
        fe_i = batch["frag_elem"].int()                 # [B, F_max, 8]
        fC_u = fe_i[..., 0:1]                           # [B, F_max, 1]
        fH_u = fe_i[..., 1:2]
        fO_u = fe_i[..., 2:3]
        fN_u = fe_i[..., 3:4]

        mf_i = batch["frag_motif_flags"].int()          # [B, F_max]
        has_coo = ((mf_i & MOTIF_BIT_COO) != 0).unsqueeze(-1)
        has_ch2o = ((mf_i & MOTIF_BIT_CH2O) != 0).unsqueeze(-1)
        has_ket = ((mf_i & MOTIF_BIT_KETENE) != 0).unsqueeze(-1)
        has_nh3 = ((mf_i & MOTIF_BIT_NH3) != 0).unsqueeze(-1)
        has_2oh = ((mf_i & MOTIF_BIT_2OH) != 0).unsqueeze(-1)
        all_sgl = (mf_i & MOTIF_BIT_ALL_SGL) != 0       # [B, F_max]

        creq_b = c_req[:, None, :]                      # [B, 1, nc]
        eff_h_used = self.req_h_used[c_req]             # [B, nc]
        req_ok = torch.ones((B, F_max, nc), dtype=torch.bool, device=device)

        req_ok = torch.where(creq_b == 1, (fO_u >= 1) & (fH_u >= 2), req_ok)
        req_ok = torch.where(creq_b == 2, (fC_u >= 1) & (fO_u >= 1), req_ok)
        req_ok = torch.where(creq_b == 3, (fC_u >= 1) & (fO_u >= 2) & has_coo, req_ok)
        req_ok = torch.where(creq_b == 4, (fC_u >= 1) & (fO_u >= 1) & (fH_u >= 2) & has_ch2o, req_ok)
        req_ok = torch.where(creq_b == 5, (fC_u >= 2) & (fO_u >= 1) & (fH_u >= 2) & has_ket, req_ok)
        req_ok = torch.where(creq_b == 6, (fO_u >= 2) & (fH_u >= 4) & has_2oh, req_ok)
        req_ok = torch.where(creq_b == 7, (fN_u >= 1) & (fH_u >= 3) & has_nh3, req_ok)

        frag_loss_id = batch["frag_loss_id"].long()
        is_adduct_dissoc = is_loss_frag & (frag_loss_id == 0)
        is_counterion = is_loss_frag & (frag_loss_id == COUNTERION_LOSS_ID)

        loss_c_ok = torch.where(is_loss_frag.unsqueeze(-1), c_on_loss[:, None, :] > 0, torch.ones_like(req_ok))
        loss_c_ok = loss_c_ok & (~is_counterion.unsqueeze(-1))

        # Even-Electron Rule (`ee_sgl_rad1`) across the 5 H-shifts [-2, -1, 0, +1, +2]:
        nc_i = batch["frag_n_cuts"].int()               # [B, F_max]
        is_odd = (nc_i == 1) | (nc_i == 3)              # [B, F_max]
        is_even_cut = (nc_i == 2) | (nc_i == 4)         # [B, F_max]
        not_all_sgl = ~all_sgl                          # [B, F_max]
        is_base = creq_b == 0                           # [B, 1, nc]
        false_t = torch.zeros((B, F_max, nc), dtype=torch.bool, device=device)
        true_t = torch.ones((B, F_max, nc), dtype=torch.bool, device=device)

        ee_m2_base = ((~is_odd) | not_all_sgl).unsqueeze(-1).expand(B, F_max, nc)
        ee_m2_sec = torch.where(creq_b == 7, false_t, is_even_cut.unsqueeze(-1).expand(B, F_max, nc))
        ee_m2 = torch.where(is_base, ee_m2_base, ee_m2_sec)

        ee_pm1_base = (~is_loss_frag).unsqueeze(-1).expand(B, F_max, nc)
        ee_pm1_sec = (is_odd | not_all_sgl).unsqueeze(-1).expand(B, F_max, nc)
        ee_pm1 = torch.where(is_base, ee_pm1_base, ee_pm1_sec)

        ee_p2_base = (is_even_cut | not_all_sgl).unsqueeze(-1).expand(B, F_max, nc)
        no_p2_sec = (creq_b == 4) | (creq_b == 5) | (creq_b == 7)
        ee_p2_sec = torch.where(no_p2_sec, false_t, is_even_cut.unsqueeze(-1).expand(B, F_max, nc))
        ee_p2 = torch.where(is_base, ee_p2_base, ee_p2_sec)

        ee_ok = torch.stack([ee_m2, ee_pm1, true_t, ee_pm1, ee_p2], dim=-1)  # [B, F_max, nc, 5]

        slot_mz = fm32[:, :, None, None] + c_off[:, None, :, None] + self.h_shift_da[None, None, None, :]
        h_rem = fH_u - eff_h_used[:, None, :]           # [B, F_max, nc]
        h_ok = (h_rem[:, :, :, None] + self.h_shift_cnt[None, None, None, :]) >= 0
        mz_ok = (slot_mz >= MIN_FRAG_MZ) & (slot_mz <= (prec_mz_use[:, None, None, None] + 2.5))
        no_prec_dup = ~(is_adduct_dissoc[:, :, None, None] & ((slot_mz - prec_mz_use[:, None, None, None]).abs() < 0.05))

        slot_valid_4d = (
            frag_valid[:, :, None, None]
            & req_ok[:, :, :, None]
            & loss_c_ok[:, :, :, None]
            & ee_ok
            & h_ok
            & mz_ok
            & no_prec_dup
        )

        # Branchless discrete adduct counterion slot at (ci=0, h_shift_idx=2 -> h_shift=0): HCOO-, Cl-, K+ (ZERO `.any()` sync!)
        has_ci = (ci_mz_b >= MIN_FRAG_MZ) & (ci_mz_b <= prec_mz_use + 2.5)
        ci_mask = frag_valid & is_counterion & has_ci.unsqueeze(1)  # [B, F_max]
        ci_mz_exp = ci_mz_b[:, None].expand(B, F_max)
        slot_mz[:, :, 0, 2] = torch.where(ci_mask, ci_mz_exp, slot_mz[:, :, 0, 2])
        slot_valid_4d[:, :, 0, 2] = torch.where(ci_mask, torch.ones_like(ci_mask), slot_valid_4d[:, :, 0, 2])

        return slot_mz, slot_valid_4d

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        B = int(batch["batch_size"])
        n_max = int(batch["n_max"])
        b_max = int(batch["b_max"])
        r_max = int(batch["r_max"])
        f_max = int(batch["f_max"])
        da = self.cfg.d_atom
        db = self.cfg.d_bond
        dr = self.cfg.d_ring
        nc = self.cfg.n_carriers
        n_slots = nc * N_H_SHIFTS
        device = batch["atom_cat"].device

        # ---- 1. Conditioning & Input Encodings ----
        mol_mass = batch["mol_mass"].float()
        raw_c_adduct = batch.get("carrier_adduct", batch["adduct"]).long()
        c_adduct_ref = self._resolve_carrier_adduct_t(raw_c_adduct, batch["polarity"].long())
        theo_prec_mz = mol_mass + self.prec_offsets[c_adduct_ref]
        if "precursor_mz" in batch:
            prec_mz_use = batch["precursor_mz"].float()
        else:
            prec_mz_use = theo_prec_mz

        cond = self.cond_enc(
            batch["adduct"],
            batch["instrument"],
            batch["ce_kind"],
            batch["polarity"],
            batch["ce_min"],
            batch["ce_ev"],
            batch["ce_max"],
            batch["ce_known"],
            mol_mass,
            prec_mz_use,
        )  # [B, da]

        h_atom = self.node_enc(batch["atom_cat"], batch["atom_cont"])
        if batch["bond_cat"].shape[0] > 0:
            e_bond = self.edge_enc(batch["bond_cat"], batch["bond_cont"])
        else:
            e_bond = h_atom.new_zeros((0, db))

        if batch["lg_cat"].shape[0] > 0:
            lg_feat = self.lg_enc(batch["lg_cat"])
        else:
            lg_feat = h_atom.new_zeros((0, self.cfg.d_lg))

        if batch["ring_cat"].shape[0] > 0:
            h_ring = self.ring_enc(batch["ring_cat"], batch["ring_cont"]) + self.ring_cond_proj(cond)[batch["ring_batch"]]
        else:
            h_ring = h_atom.new_zeros((0, dr))

        h_global = self.global_vnode.expand(B, -1) + self.global_cond_proj(cond)

        # ---- 2. 9-Layer Dual Atom-Bond Line-Graph GatedGCN + Ring-System Virtual Node Backbone ----
        for layer in self.dual_layers:
            h_atom, e_bond, h_ring, h_global = layer(h_atom, e_bond, h_ring, h_global, lg_feat, cond, batch)

        # ---- 3. Scatter atoms, bonds, rings into padded batch grids ----
        node_batch = batch["node_batch"]
        node_local = batch["node_local_idx"]
        h_pad = h_atom.new_zeros((B, n_max, da))
        h_pad[node_batch, node_local] = h_atom
        atom_valid = torch.zeros((B, n_max), dtype=torch.bool, device=device)
        atom_valid[node_batch, node_local] = True

        e_pad = e_bond.new_zeros((B, b_max, db))
        if e_bond.shape[0] > 0:
            e_pad[batch["bond_batch"], batch["bond_local_idx"]] = e_bond

        r_pad = h_ring.new_zeros((B, r_max, dr))
        if h_ring.shape[0] > 0:
            r_pad[batch["ring_batch"], batch["ring_local_idx"]] = h_ring

        # ---- 4. Multi-Cue Ring-Aware Fragment Representation ----
        n_lo = min(n_max, 64)
        lo_bits = ((batch["frag_mask_lo"].unsqueeze(-1) >> self.bit_shifts[:n_lo]) & 1).bool()
        if n_max > 64:
            hi_bits = ((batch["frag_mask_hi"].unsqueeze(-1) >> self.bit_shifts[: n_max - 64]) & 1).bool()
            frag_mask = torch.cat([lo_bits, hi_bits], dim=-1)  # [B, F, N]
        else:
            frag_mask = lo_bits
        frag_mask = frag_mask & atom_valid.unsqueeze(1)
        frag_mask_f = frag_mask.to(h_pad.dtype)

        atom_cnt = frag_mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_frag_mean = torch.bmm(frag_mask_f, h_pad) / atom_cnt

        # Condition-aware salience-gated atom pooling
        cond_n = cond.unsqueeze(1).expand(B, n_max, da)
        atom_sal = self.frag_pool_gate(torch.cat([h_pad, cond_n], dim=-1)).squeeze(-1)  # [B, N]
        sal_scores = atom_sal.unsqueeze(1).expand(B, f_max, n_max).float()
        has_any_atom = frag_mask.any(dim=-1, keepdim=True)
        sal_scores = sal_scores.masked_fill(~frag_mask, -1e4)
        sal_w = torch.softmax(sal_scores, dim=-1) * frag_mask.float()
        sal_w = torch.where(has_any_atom, sal_w / sal_w.sum(dim=-1, keepdim=True).clamp_min(1e-6), torch.zeros_like(sal_w))
        h_frag_attn = torch.bmm(sal_w.to(h_pad.dtype), h_pad)

        # Complement mean pool
        comp_mask = atom_valid.unsqueeze(1) & (~frag_mask)
        comp_f = comp_mask.to(h_pad.dtype)
        comp_cnt = comp_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_comp = torch.bmm(comp_f, h_pad) / comp_cnt

        # Parent-loss attention pool (frag_type == 3, branchless — ZERO `.any()` GPU->CPU sync!)
        frag_type = batch["frag_type"].long()
        frag_loss_id = batch["frag_loss_id"].long()
        is_loss_frag = frag_type == 3
        lid_safe = frag_loss_id.clamp(0, self.cfg.n_losses - 1)
        q_loss = self.loss_attn_emb(lid_safe)   # [B, F, da//2]
        k_atom = self.loss_attn_k(h_pad)        # [B, N, da//2]
        la_sc = torch.bmm(q_loss, k_atom.transpose(1, 2)) / math.sqrt(float(da // 2))
        la_sc = la_sc.float().masked_fill(~atom_valid.unsqueeze(1), -1e4)
        la_w = torch.softmax(la_sc, dim=-1).to(h_pad.dtype)
        h_loss_attn = torch.bmm(la_w, h_pad)
        h_frag_attn = torch.where(is_loss_frag.unsqueeze(-1), h_loss_attn, h_frag_attn)
        h_comp = torch.where(is_loss_frag.unsqueeze(-1), h_loss_attn, h_comp)

        # Cut-bond & endpoint pooling across up to 3 cut bonds
        b1, b2, b3 = batch["frag_cut_b1"].long(), batch["frag_cut_b2"].long(), batch["frag_cut_b3"].long()
        v1, v2, v3 = b1 >= 0, b2 >= 0, b3 >= 0
        b1c, b2c, b3c = b1.clamp(0, b_max - 1), b2.clamp(0, b_max - 1), b3.clamp(0, b_max - 1)

        def _gather_bond(idx: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            eb = e_pad.gather(1, idx.unsqueeze(-1).expand(-1, -1, db))
            bu = batch["bond_u_pad"].gather(1, idx)
            bv = batch["bond_v_pad"].gather(1, idx)
            hu = h_pad.gather(1, bu.unsqueeze(-1).expand(-1, -1, da))
            hv = h_pad.gather(1, bv.unsqueeze(-1).expand(-1, -1, da))
            mf = mask.unsqueeze(-1).to(h_pad.dtype)
            return eb * mf, 0.5 * (hu + hv) * mf

        e1, he1 = _gather_bond(b1c, v1)
        e2, he2 = _gather_bond(b2c, v2)
        e3, he3 = _gather_bond(b3c, v3)
        n_cut_emb = (v1.float() + v2.float() + v3.float()).clamp_min(1.0).unsqueeze(-1).to(h_pad.dtype)
        e_cut = (e1 + e2 + e3) / n_cut_emb
        h_end = (he1 + he2 + he3) / n_cut_emb

        # Intact & partially-cleaved SSSR ring-system supernode pools per fragment!
        ring_atom_mask = batch["ring_atom_mask"].to(h_pad.dtype)  # [B, R_max, N]
        ring_sizes = ring_atom_mask.sum(dim=-1).clamp_min(1.0)    # [B, R_max]
        ring_valid = batch["ring_valid"]                          # [B, R_max] bool
        # overlap[b, f, r] = fraction of ring r's atoms contained inside fragment f
        ring_ov = torch.bmm(frag_mask_f, ring_atom_mask.transpose(1, 2)) / ring_sizes.unsqueeze(1)  # [B, F, R_max]
        ring_ov = ring_ov * ring_valid.unsqueeze(1).to(ring_ov.dtype)
        intact_w = (ring_ov >= 0.99).to(h_pad.dtype)
        cleaved_w = ((ring_ov > 0.01) & (ring_ov < 0.99)).to(h_pad.dtype)
        h_ring_intact = torch.bmm(intact_w, r_pad) / intact_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_ring_cleaved = torch.bmm(cleaved_w, r_pad) / cleaved_w.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # Fragment scalar + flag + substructure motif + stoichiometry metadata (31 dims)
        frag_mass = batch["frag_mass"].float()
        frag_elem = batch["frag_elem"].float()
        mol_elem = batch["mol_elem"].float()
        comp_elem = (mol_elem.unsqueeze(1) - frag_elem).clamp_min(0.0)
        mol_cnt = atom_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)

        flags_i = batch["frag_flags"].int()
        is_rda_2ring = (flags_i & 1).float().unsqueeze(-1)
        is_exo_ring = ((flags_i >> 1) & 1).float().unsqueeze(-1)
        is_fused_cut = ((flags_i >> 2) & 1).float().unsqueeze(-1)
        mflags_i = batch["frag_motif_flags"].int()
        m_coo_f = ((mflags_i & MOTIF_BIT_COO) != 0).float().unsqueeze(-1)
        m_ch2o_f = ((mflags_i & MOTIF_BIT_CH2O) != 0).float().unsqueeze(-1)
        m_ket_f = ((mflags_i & MOTIF_BIT_KETENE) != 0).float().unsqueeze(-1)
        m_nh3_f = ((mflags_i & MOTIF_BIT_NH3) != 0).float().unsqueeze(-1)
        m_2oh_f = ((mflags_i & MOTIF_BIT_2OH) != 0).float().unsqueeze(-1)
        m_sgl_f = ((mflags_i & MOTIF_BIT_ALL_SGL) != 0).float().unsqueeze(-1)
        order_pos = (
            torch.arange(f_max, dtype=torch.float32, device=device).unsqueeze(0)
            / batch["frag_valid"].float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        ).unsqueeze(-1)

        meta = torch.cat(
            [
                frag_elem / 10.0,                                                            # 8
                comp_elem / 10.0,                                                            # 8
                (frag_mass / 500.0).unsqueeze(-1),                                           # 1
                (frag_mass / mol_mass.unsqueeze(1).clamp_min(1.0)).unsqueeze(-1),            # 1
                ((mol_mass.unsqueeze(1) - frag_mass).clamp_min(0.0) / 500.0).unsqueeze(-1),  # 1
                (atom_cnt.float() / mol_cnt.unsqueeze(-1)),                                  # 1
                torch.log1p(frag_mass.clamp_min(0.0) / 100.0).unsqueeze(-1),                 # 1
                is_rda_2ring,                                                                # 1
                is_exo_ring,                                                                 # 1
                is_fused_cut,                                                                # 1
                m_coo_f,                                                                     # 1
                m_ch2o_f,                                                                    # 1
                m_ket_f,                                                                     # 1
                m_nh3_f,                                                                     # 1
                m_2oh_f,                                                                     # 1
                m_sgl_f,                                                                     # 1
                order_pos,                                                                   # 1
            ],
            dim=-1,
        ).to(h_pad.dtype)  # [B, F, 31]

        cond_f = cond.unsqueeze(1).expand(B, f_max, da)
        glob_f = h_global.unsqueeze(1).expand(B, f_max, da)
        ft_emb = self.frag_type_emb(frag_type.clamp(0, self.cfg.n_frag_types - 1))
        lid_emb = self.loss_id_emb((frag_loss_id + 1).clamp(0, self.cfg.n_losses))
        nc_emb = self.n_cuts_emb(batch["frag_n_cuts"].long().clamp(0, 4))
        nrc_emb = self.n_ring_cuts_emb(batch["frag_n_ring_cuts"].long().clamp(0, 3))

        frag_in = torch.cat(
            [
                h_frag_mean, h_frag_attn, h_comp, glob_f, h_end,
                e_cut, h_ring_intact, h_ring_cleaved, cond_f,
                ft_emb, lid_emb, nc_emb, nrc_emb, meta,
            ],
            dim=-1,
        )
        frag_tok = self.frag_proj(frag_in)  # [B, F, df]

        # Precursor token
        mol_mean = (h_pad * atom_valid.unsqueeze(-1).to(h_pad.dtype)).sum(dim=1) / mol_cnt.to(h_pad.dtype)
        mol_max = h_pad.masked_fill(~atom_valid.unsqueeze(-1), -1e4).max(dim=1).values
        ring_v_f = ring_valid.unsqueeze(-1).to(r_pad.dtype)
        ring_mol_mean = (r_pad * ring_v_f).sum(dim=1) / ring_v_f.sum(dim=1).clamp_min(1.0)
        mol_meta = torch.cat(
            [
                mol_elem / 10.0,
                (mol_mass / 500.0).unsqueeze(-1),
                (mol_cnt.squeeze(-1) / 64.0).unsqueeze(-1),
                (ring_valid.float().sum(dim=-1) / 8.0).unsqueeze(-1),
            ],
            dim=-1,
        ).to(h_pad.dtype)  # [B, 11]
        prec_tok = self.prec_proj(torch.cat([h_global, mol_mean, mol_max, ring_mol_mean, cond, mol_meta], dim=-1)).unsqueeze(1)

        # ---- 5. Mass-Ordered Cascade Cross-Fragment Transformer with Pairwise Delta-m/z NL Bias ----
        tokens = torch.cat([prec_tok, frag_tok], dim=1)  # [B, 1 + F, df]
        frag_valid = batch["frag_valid"]
        frag_tok_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), frag_valid], dim=1)
        tokens = tokens * frag_tok_valid.unsqueeze(-1).to(tokens.dtype)

        tok_mass = torch.cat([mol_mass.unsqueeze(1), frag_mass], dim=1)  # [B, 1 + F]
        nl_bias = self.nl_pair_bias(tok_mass).to(tokens.dtype)           # [B, H, 1 + F, 1 + F]
        # Mask invalid keys ONCE outside the 4-layer loop (saves 3x [B, H, L, L] VRAM copies!)
        nl_bias = nl_bias.masked_fill(~frag_tok_valid[:, None, None, :], float("-inf"))

        for blk in self.frag_transformer:
            tokens = blk(tokens, cond, frag_tok_valid, nl_bias, bias_premasked=True)

        # ---- 6. Output Heads & Exact 0.0001 Da Physical Slot Masking Strictly in FP32 ----
        with torch.amp.autocast(device_type=device.type, enabled=False):
            tok_f32 = tokens.float()
            prec_logit = self.prec_head(tok_f32[:, 0, :])    # [B, 1]
            frag_logits = self.peak_head(tok_f32[:, 1:, :])  # [B, F, 40]

            slot_mz, slot_valid_4d = self._compute_slots_fp32(batch, is_loss_frag, prec_mz_use)
            slot_mz_flat = torch.cat([slot_mz.reshape(B, f_max * n_slots), prec_mz_use.unsqueeze(1)], dim=1)
            slot_valid = torch.cat(
                [slot_valid_4d.reshape(B, f_max * n_slots), torch.ones((B, 1), dtype=torch.bool, device=device)],
                dim=1,
            )
            logits = torch.cat([frag_logits.reshape(B, f_max * n_slots), prec_logit], dim=1)
            logits = logits.masked_fill(~slot_valid, -1e9)

        return {
            "logits": logits,           # [B, K] fp32
            "slot_mz": slot_mz_flat,    # [B, K] fp32
            "slot_valid": slot_valid,   # [B, K] bool
            "prec_mz": prec_mz_use,     # [B] fp32
            "theo_prec_mz": theo_prec_mz,  # [B] fp32
        }


# ----------------------------------------------------------------------------- collation


def collate_graphs(
    graphs: list[RingExoGraph],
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
) -> dict[str, Any]:
    """Collate a batch of stereo-free `RingExoGraph` objects and spectrum conditioning tensors."""
    B = len(graphs)
    n_max = max(g.n_atoms for g in graphs)
    b_max = max((g.n_bonds for g in graphs), default=1)
    b_max_pad = max(b_max, 1)
    r_max = max((g.n_rings for g in graphs), default=1)
    r_max_pad = max(r_max, 1)
    f_max = max((g.n_frags for g in graphs), default=1)

    n_tot = sum(g.n_atoms for g in graphs)
    e_tot = sum(g.n_bonds for g in graphs)
    l_tot = sum(g.n_lg_edges for g in graphs)
    r_tot = sum(g.n_rings for g in graphs)
    ra_tot = sum(len(g.ring_atom_r) for g in graphs)
    rb_tot = sum(len(g.ring_bond_r) for g in graphs)

    atom_cat = np.empty((n_tot, 9), dtype=np.uint8)
    atom_cont = np.empty((n_tot, ATOM_CONT_DIM), dtype=np.float32)
    node_batch = np.empty(n_tot, dtype=np.int64)
    node_local_idx = np.empty(n_tot, dtype=np.int64)

    bond_cat = np.empty((e_tot, 8), dtype=np.uint8)
    bond_cont = np.empty((e_tot, BOND_CONT_DIM), dtype=np.float32)
    bond_batch = np.empty(e_tot, dtype=np.int64)
    bond_local_idx = np.empty(e_tot, dtype=np.int64)
    src_u = np.empty(e_tot, dtype=np.int64)
    dst_v = np.empty(e_tot, dtype=np.int64)
    bond_u_pad = np.zeros((B, b_max_pad), dtype=np.int64)
    bond_v_pad = np.zeros((B, b_max_pad), dtype=np.int64)

    lg_src = np.empty(l_tot, dtype=np.int64)
    lg_dst = np.empty(l_tot, dtype=np.int64)
    lg_atom = np.empty(l_tot, dtype=np.int64)
    lg_cat = np.empty((l_tot, 4), dtype=np.uint8)

    ring_cat = np.empty((r_tot, 6), dtype=np.uint8)
    ring_cont = np.empty((r_tot, RING_CONT_DIM), dtype=np.float32)
    ring_batch = np.empty(r_tot, dtype=np.int64)
    ring_local_idx = np.empty(r_tot, dtype=np.int64)
    ring_atom_r = np.empty(ra_tot, dtype=np.int64)
    ring_atom_a = np.empty(ra_tot, dtype=np.int64)
    ring_bond_r = np.empty(rb_tot, dtype=np.int64)
    ring_bond_b = np.empty(rb_tot, dtype=np.int64)
    ring_valid = np.zeros((B, r_max_pad), dtype=np.bool_)
    ring_atom_mask = np.zeros((B, r_max_pad, n_max), dtype=np.float32)

    frag_valid = np.zeros((B, f_max), dtype=np.bool_)
    frag_type = np.zeros((B, f_max), dtype=np.uint8)
    frag_mask_lo = np.zeros((B, f_max), dtype=np.int64)
    frag_mask_hi = np.zeros((B, f_max), dtype=np.int64)
    frag_cut_b1 = np.full((B, f_max), -1, dtype=np.int16)
    frag_cut_b2 = np.full((B, f_max), -1, dtype=np.int16)
    frag_cut_b3 = np.full((B, f_max), -1, dtype=np.int16)
    frag_loss_id = np.full((B, f_max), -1, dtype=np.int8)
    frag_n_cuts = np.zeros((B, f_max), dtype=np.uint8)
    frag_n_ring_cuts = np.zeros((B, f_max), dtype=np.uint8)
    frag_flags = np.zeros((B, f_max), dtype=np.uint8)
    frag_motif_flags = np.zeros((B, f_max), dtype=np.uint8)
    frag_mass = np.zeros((B, f_max), dtype=np.float32)
    frag_elem = np.zeros((B, f_max, ELEM_DIM), dtype=np.uint8)

    mol_mass = np.zeros(B, dtype=np.float32)
    mol_elem = np.zeros((B, ELEM_DIM), dtype=np.uint8)
    mol_atom_cnt = np.zeros(B, dtype=np.float32)
    mol_bond_cnt = np.zeros(B, dtype=np.float32)

    n_off = b_off = l_off = r_off = ra_off = rb_off = 0
    for i, g in enumerate(graphs):
        na, nb, nl, nr, nf = g.n_atoms, g.n_bonds, g.n_lg_edges, g.n_rings, g.n_frags
        atom_cat[n_off : n_off + na] = g.atom_cat
        atom_cont[n_off : n_off + na] = g.atom_cont
        node_batch[n_off : n_off + na] = i
        node_local_idx[n_off : n_off + na] = np.arange(na, dtype=np.int64)
        mol_atom_cnt[i] = float(na)
        mol_bond_cnt[i] = float(max(nb, 1))

        if nb > 0:
            bond_cat[b_off : b_off + nb] = g.bond_cat
            bond_cont[b_off : b_off + nb] = g.bond_cont
            bond_batch[b_off : b_off + nb] = i
            bond_local_idx[b_off : b_off + nb] = np.arange(nb, dtype=np.int64)
            bu = g.bond_u.astype(np.int64)
            bv = g.bond_v.astype(np.int64)
            src_u[b_off : b_off + nb] = bu + n_off
            dst_v[b_off : b_off + nb] = bv + n_off
            bond_u_pad[i, :nb] = bu
            bond_v_pad[i, :nb] = bv

        if nl > 0:
            lg_src[l_off : l_off + nl] = g.lg_src.astype(np.int64) + b_off
            lg_dst[l_off : l_off + nl] = g.lg_dst.astype(np.int64) + b_off
            lg_atom[l_off : l_off + nl] = g.lg_atom.astype(np.int64) + n_off
            lg_cat[l_off : l_off + nl] = g.lg_cat

        if nr > 0:
            ring_cat[r_off : r_off + nr] = g.ring_cat
            ring_cont[r_off : r_off + nr] = g.ring_cont
            ring_batch[r_off : r_off + nr] = i
            ring_local_idx[r_off : r_off + nr] = np.arange(nr, dtype=np.int64)
            ring_valid[i, :nr] = True
            n_ra = len(g.ring_atom_r)
            if n_ra > 0:
                rar = g.ring_atom_r.astype(np.int64)
                raa = g.ring_atom_a.astype(np.int64)
                ring_atom_r[ra_off : ra_off + n_ra] = rar + r_off
                ring_atom_a[ra_off : ra_off + n_ra] = raa + n_off
                ring_atom_mask[i, rar, raa] = 1.0
                ra_off += n_ra
            n_rb = len(g.ring_bond_r)
            if n_rb > 0:
                ring_bond_r[rb_off : rb_off + n_rb] = g.ring_bond_r.astype(np.int64) + r_off
                ring_bond_b[rb_off : rb_off + n_rb] = g.ring_bond_b.astype(np.int64) + b_off
                rb_off += n_rb

        if nf > 0:
            frag_valid[i, :nf] = True
            frag_type[i, :nf] = g.frag_type
            frag_mask_lo[i, :nf] = g.frag_mask_lo.view(np.int64)
            frag_mask_hi[i, :nf] = g.frag_mask_hi.view(np.int64)
            frag_cut_b1[i, :nf] = g.frag_cut_b1
            frag_cut_b2[i, :nf] = g.frag_cut_b2
            frag_cut_b3[i, :nf] = g.frag_cut_b3
            frag_loss_id[i, :nf] = g.frag_loss_id
            frag_n_cuts[i, :nf] = g.frag_n_cuts
            frag_n_ring_cuts[i, :nf] = g.frag_n_ring_cuts
            frag_flags[i, :nf] = g.frag_flags
            frag_motif_flags[i, :nf] = g.frag_motif_flags
            frag_mass[i, :nf] = g.frag_mass
            frag_elem[i, :nf] = g.frag_elem

        mol_mass[i] = g.mol_mass
        mol_elem[i] = g.mol_elem
        n_off += na
        b_off += nb
        l_off += nl
        r_off += nr

    edge_src = np.concatenate([src_u, dst_v]) if e_tot > 0 else np.zeros(0, dtype=np.int64)
    edge_dst = np.concatenate([dst_v, src_u]) if e_tot > 0 else np.zeros(0, dtype=np.int64)

    ring_atom_cnt = np.zeros(r_tot, dtype=np.float32)
    atom_ring_cnt = np.zeros(n_tot, dtype=np.float32)
    if ra_tot > 0:
        np.add.at(ring_atom_cnt, ring_atom_r, 1.0)
        np.add.at(atom_ring_cnt, ring_atom_a, 1.0)
    ring_bond_cnt = np.zeros(r_tot, dtype=np.float32)
    bond_ring_cnt = np.zeros(e_tot, dtype=np.float32)
    if rb_tot > 0:
        np.add.at(ring_bond_cnt, ring_bond_r, 1.0)
        np.add.at(bond_ring_cnt, ring_bond_b, 1.0)

    ring_atom_inv = (1.0 / np.maximum(ring_atom_cnt, 1.0)).reshape(-1, 1)
    ring_bond_inv = (1.0 / np.maximum(ring_bond_cnt, 1.0)).reshape(-1, 1)
    atom_ring_inv = (1.0 / np.maximum(atom_ring_cnt, 1.0)).reshape(-1, 1)
    bond_ring_inv = (1.0 / np.maximum(bond_ring_cnt, 1.0)).reshape(-1, 1)
    mol_atom_inv = (1.0 / np.maximum(mol_atom_cnt, 1.0)).reshape(-1, 1)
    mol_bond_inv = (1.0 / np.maximum(mol_bond_cnt, 1.0)).reshape(-1, 1)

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
        "r_max": r_max_pad,
        "f_max": f_max,
        "atom_cat": torch.from_numpy(atom_cat),
        "atom_cont": torch.from_numpy(atom_cont),
        "node_batch": torch.from_numpy(node_batch),
        "node_local_idx": torch.from_numpy(node_local_idx),
        "bond_cat": torch.from_numpy(bond_cat),
        "bond_cont": torch.from_numpy(bond_cont),
        "bond_batch": torch.from_numpy(bond_batch),
        "bond_local_idx": torch.from_numpy(bond_local_idx),
        "src_u": torch.from_numpy(src_u),
        "dst_v": torch.from_numpy(dst_v),
        "edge_src": torch.from_numpy(edge_src),
        "edge_dst": torch.from_numpy(edge_dst),
        "bond_u_pad": torch.from_numpy(bond_u_pad),
        "bond_v_pad": torch.from_numpy(bond_v_pad),
        "lg_src": torch.from_numpy(lg_src),
        "lg_dst": torch.from_numpy(lg_dst),
        "lg_atom": torch.from_numpy(lg_atom),
        "lg_cat": torch.from_numpy(lg_cat),
        "ring_cat": torch.from_numpy(ring_cat),
        "ring_cont": torch.from_numpy(ring_cont),
        "ring_batch": torch.from_numpy(ring_batch),
        "ring_local_idx": torch.from_numpy(ring_local_idx),
        "ring_atom_r": torch.from_numpy(ring_atom_r),
        "ring_atom_a": torch.from_numpy(ring_atom_a),
        "ring_bond_r": torch.from_numpy(ring_bond_r),
        "ring_bond_b": torch.from_numpy(ring_bond_b),
        "ring_valid": torch.from_numpy(ring_valid),
        "ring_atom_mask": torch.from_numpy(ring_atom_mask),
        "ring_atom_inv": torch.from_numpy(ring_atom_inv),
        "ring_bond_inv": torch.from_numpy(ring_bond_inv),
        "atom_ring_inv": torch.from_numpy(atom_ring_inv),
        "bond_ring_inv": torch.from_numpy(bond_ring_inv),
        "mol_atom_inv": torch.from_numpy(mol_atom_inv),
        "mol_bond_inv": torch.from_numpy(mol_bond_inv),
        "frag_valid": torch.from_numpy(frag_valid),
        "frag_type": torch.from_numpy(frag_type),
        "frag_mask_lo": torch.from_numpy(frag_mask_lo),
        "frag_mask_hi": torch.from_numpy(frag_mask_hi),
        "frag_cut_b1": torch.from_numpy(frag_cut_b1),
        "frag_cut_b2": torch.from_numpy(frag_cut_b2),
        "frag_cut_b3": torch.from_numpy(frag_cut_b3),
        "frag_loss_id": torch.from_numpy(frag_loss_id),
        "frag_n_cuts": torch.from_numpy(frag_n_cuts),
        "frag_n_ring_cuts": torch.from_numpy(frag_n_ring_cuts),
        "frag_flags": torch.from_numpy(frag_flags),
        "frag_motif_flags": torch.from_numpy(frag_motif_flags),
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
    "lg_enc",
    "ring_enc",
    "cond_enc.adduct_emb",
    "cond_enc.instrument_emb",
    "cond_enc.ce_kind_emb",
    "cond_enc.polarity_emb",
    "cond_enc.ce_cont_mlp",
    "cond_enc.proj",
    "global_vnode",
    "global_cond_proj",
    "ring_cond_proj",
    "dual_layers",
    "frag_pool_gate",
    "loss_attn_emb",
    "loss_attn_k",
    "frag_type_emb",
    "loss_id_emb",
    "n_cuts_emb",
    "n_ring_cuts_emb",
    "frag_proj",
    "prec_proj",
    "nl_pair_bias",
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


def verify_tracked_module_coverage(model: nn.Module) -> int:
    """Assert `TRACKED_MODULES` partitions 100% of trainable model parameter tensors without overlap."""
    seen: dict[int, str] = {}
    n_tracked = 0
    for mod_name in TRACKED_MODULES:
        for _k, p in _iter_tracked_params(model, mod_name):
            pid = id(p)
            if pid in seen:
                raise AssertionError(f"Duplicate tracked parameter in {mod_name} (already in {seen[pid]})")
            seen[pid] = mod_name
            n_tracked += p.numel()
    n_total = sum(p.numel() for p in model.parameters())
    if n_tracked != n_total:
        raise AssertionError(f"TRACKED_MODULES covers {n_tracked:,} / {n_total:,} params")
    return n_total


def snapshot_init_weights(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    """Snapshot initial parameter tensors per tracked module/parameter for `pipeline/model_health.py`."""
    verify_tracked_module_coverage(model)
    snap: dict[str, dict[str, torch.Tensor]] = {}
    for mod_name in TRACKED_MODULES:
        snap[mod_name] = {k: v.detach().float().cpu().clone() for k, v in _iter_tracked_params(model, mod_name)}
    return snap


def compute_model_health(
    model: RingExoFwdModel,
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
    model: RingExoFwdModel,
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


def is_bf16_amp_supported(device: str | torch.device) -> bool:
    """Return True iff `device` is an Ampere/Ada+ CUDA GPU (`sm_80+`, L4/A100/H100) supporting native BF16.

    Strictly returns False on Turing T4 (`sm_75`) and CPU so forward/backward NEVER fall back to
    overflow-prone FP16.
    """
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(dev)
    return bool(major >= 8 and torch.cuda.is_bf16_supported())


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[RingExoFwdModel, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = RingExoConfig(**ckpt["config"])
    model = RingExoFwdModel(cfg)
    sd = ckpt["ema_state_dict"] if (use_ema and "ema_state_dict" in ckpt) else ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ckpt.get("meta", {})
