"""PeakFragCross: Orthogonal Discriminative Query-Peak <-> Candidate-Fragment-Graph Cross-Attention Scorer.

Architecture (~3.4M params, `d_model = 192`, `n_heads = 6`):
  1. Stereo-free exact `0.0001 Da` 1-cut/2-cut `PeakFragmentMatcher` producing query-conditioned
     atom (`16d`), bond (`10d`), peak (`18d`), peak<->atom physics attribution bias (`3d`), and
     global match (`28d`) tensors.
  2. Conditioning tower (`adduct_emb`, `inst_emb`, `ce_kind_emb`, `ce_cont_proj`) with FiLM
     modulation across GINE, Peak Transformer, and Bidirectional Cross-Attention (guaranteed
     gradient flow to every conditioning token including `unknown`!).
  3. 4-layer FiLM-conditioned Peak-Annotated Edge-GINE molecular graph encoder (with chemical
     embedding dropout `0.15` to suppress training-corpus memorization).
  4. 2-layer FiLM-conditioned Candidate-Annotated Pre-LN Peak Transformer (`P <= 64` peaks,
     multi-octave Fourier `m/z` + neutral loss `prec_mz - m/z` + intensity/rank features).
  5. 2-layer Bidirectional Peak <-> Fragment-Atom Cross-Attention with exact Physics Fragment-
     Attribution Attention Bias `B_pa [B, H, P, N]`.
  6. Structurally Peak-Gated Zero-Bias Scoring Readout:
       - Cross-attended peak pooling strictly masked by `q_mask` (`0.0` when empty),
       - Zero-bias global-match residual MLP gated by `has_peaks` (`0.0` when empty),
       - NO unconditional `GNN(mol) -> score` bypass!
     Guarantees exact `P3 blind == 0.0` AND `P3 stereo == 0.0` by mathematical construction!
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.fiora_g3 import chemistry as FG3
from pipeline.results.w34a_peak_frag_cross.fragment_match import (
    ATOM_MATCH_DIM,
    BOND_MATCH_DIM,
    GLOB_MATCH_DIM,
    PA_BIAS_DIM,
    PEAK_MATCH_DIM,
    PeakFragmentMatcher,
)

SCHEMA_VERSION = "peak_frag_cross/v1"


@dataclass(slots=True)
class PeakFragCrossConfig:
    d_model: int = 168
    n_heads: int = 6
    n_gine_layers: int = 4
    n_peak_layers: int = 2
    n_cross_layers: int = 2
    dropout: float = 0.12
    chem_dropout: float = 0.15
    n_fourier_freqs: int = 12
    glob_gate_min: float = 0.05
    glob_gate_max: float = 4.0
    pa_bias_scale_min: float = 0.05
    pa_bias_scale_max: float = 4.0


class FiLMNorm(nn.Module):
    """LayerNorm with conditioning FiLM scale & shift (small non-zero init for immediate Step-0 grad flow)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        while gamma.dim() < h.dim():
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta


class EdgeGINEBlock(nn.Module):
    """Dense batched Edge-GINE layer over `[B, N, d]` nodes and `[B, E, d]` undirected edges."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.film_n = FiLMNorm(d_model)
        self.film_e = FiLMNorm(d_model)
        self.msg_proj = nn.Linear(d_model, d_model)
        self.node_mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        self.eps = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        h_a: torch.Tensor,         # [B, N, d]
        h_e: torch.Tensor,         # [B, E, d]
        bond_u: torch.Tensor,      # [B, E] long
        bond_v: torch.Tensor,      # [B, E] long
        atom_mask: torch.Tensor,   # [B, N] bool
        bond_mask: torch.Tensor,   # [B, E] bool
        cond: torch.Tensor,        # [B, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h_a.shape
        x_a = self.film_n(h_a, cond)
        x_e = self.film_e(h_e, cond)
        bm = bond_mask.float().unsqueeze(-1)

        idx_u = bond_u.unsqueeze(-1).expand(-1, -1, d)
        idx_v = bond_v.unsqueeze(-1).expand(-1, -1, d)
        hu = torch.gather(x_a, 1, idx_u)
        hv = torch.gather(x_a, 1, idx_v)

        # Undirected GINE message aggregation: sum_{v in N(u)} ReLU(h_v + h_e)
        m_u2v = F.gelu(self.msg_proj(hu + x_e)) * bm
        m_v2u = F.gelu(self.msg_proj(hv + x_e)) * bm
        agg = torch.zeros_like(x_a)
        agg.scatter_add_(1, idx_v, m_u2v)
        agg.scatter_add_(1, idx_u, m_v2u)

        # Degree-normalized stabilization (prevents high-degree hubs from blowing up)
        deg = torch.zeros((B, N, 1), dtype=x_a.dtype, device=x_a.device)
        ones_e = bm
        deg.scatter_add_(1, bond_u.unsqueeze(-1), ones_e)
        deg.scatter_add_(1, bond_v.unsqueeze(-1), ones_e)
        agg = agg / torch.sqrt(deg.clamp(min=1.0))

        h_a_new = h_a + self.node_mlp((1.0 + self.eps) * x_a + agg)
        h_a_new = h_a_new * atom_mask.float().unsqueeze(-1)

        h_e_new = h_e + self.edge_mlp(torch.cat([hu, hv, x_e], dim=-1))
        h_e_new = h_e_new * bm
        return h_a_new, h_e_new


class PeakSelfAttnBlock(nn.Module):
    """Pre-LN FiLM-conditioned self-attention block over `[B, P, d]` query peaks."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.film1 = FiLMNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.film2 = FiLMNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h_p: torch.Tensor, q_mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, P, d = h_p.shape
        x = self.film1(h_p, cond)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, P, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # Mask invalid keys safely; if a sample has 0 valid peaks, softmax output is zeroed by q_mask below
        key_valid = q_mask[:, None, None, :]  # [B, 1, 1, P]
        any_valid = q_mask.any(dim=1)         # [B]
        safe_mask = key_valid | (~any_valid[:, None, None, None])
        logits = logits.masked_fill(~safe_mask, -1e4)
        attn = self.drop(torch.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, P, d)
        h_p = (h_p + self.drop(self.o_proj(out))) * q_mask.float().unsqueeze(-1)
        h_p = (h_p + self.ffn(self.film2(h_p, cond))) * q_mask.float().unsqueeze(-1)
        return h_p


class BiCrossAttnBlock(nn.Module):
    """Bidirectional Query-Peak <-> Fragment-Atom Cross-Attention with Physics Attribution Bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Peak <- Atom cross-attention
        self.film_p = FiLMNorm(d_model)
        self.film_a_kv = FiLMNorm(d_model)
        self.p_q = nn.Linear(d_model, d_model)
        self.a_kv = nn.Linear(d_model, 2 * d_model)
        self.p_out = nn.Linear(d_model, d_model)
        self.film_p_ffn = FiLMNorm(d_model)
        self.p_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

        # Atom <- Peak cross-attention
        self.film_a = FiLMNorm(d_model)
        self.film_p_kv = FiLMNorm(d_model)
        self.a_q = nn.Linear(d_model, d_model)
        self.p_kv = nn.Linear(d_model, 2 * d_model)
        self.a_out = nn.Linear(d_model, d_model)
        self.film_a_ffn = FiLMNorm(d_model)
        self.a_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_p: torch.Tensor,          # [B, P, d]
        h_a: torch.Tensor,          # [B, N, d]
        pa_bias: torch.Tensor,      # [B, H, P, N]
        q_mask: torch.Tensor,       # [B, P] bool
        atom_mask: torch.Tensor,    # [B, N] bool
        cond: torch.Tensor,         # [B, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, P, d = h_p.shape
        N = h_a.shape[1]
        H, dh = self.n_heads, self.d_head

        # 1. Peak attends to Fragment-Atoms (with Physics Attribution Bias B_pa)
        qp = self.p_q(self.film_p(h_p, cond)).view(B, P, H, dh).transpose(1, 2)
        ka, va = self.a_kv(self.film_a_kv(h_a, cond)).chunk(2, dim=-1)
        ka = ka.view(B, N, H, dh).transpose(1, 2)
        va = va.view(B, N, H, dh).transpose(1, 2)
        logits_pa = torch.matmul(qp, ka.transpose(-2, -1)) / math.sqrt(dh) + pa_bias
        any_a = atom_mask.any(dim=1)
        a_safe = atom_mask[:, None, None, :] | (~any_a[:, None, None, None])
        logits_pa = logits_pa.masked_fill(~a_safe, -1e4)
        attn_pa = self.drop(torch.softmax(logits_pa, dim=-1))
        dp = torch.matmul(attn_pa, va).transpose(1, 2).contiguous().view(B, P, d)
        h_p_new = (h_p + self.drop(self.p_out(dp))) * q_mask.float().unsqueeze(-1)
        h_p_new = (h_p_new + self.p_ffn(self.film_p_ffn(h_p_new, cond))) * q_mask.float().unsqueeze(-1)

        # 2. Fragment-Atoms attend back to Query-Peaks (transpose of B_pa; masked by q_mask)
        qa = self.a_q(self.film_a(h_a, cond)).view(B, N, H, dh).transpose(1, 2)
        kp, vp = self.p_kv(self.film_p_kv(h_p_new, cond)).chunk(2, dim=-1)
        kp = kp.view(B, P, H, dh).transpose(1, 2)
        vp = vp.view(B, P, H, dh).transpose(1, 2)
        logits_ap = torch.matmul(qa, kp.transpose(-2, -1)) / math.sqrt(dh) + pa_bias.transpose(-2, -1)
        any_p = q_mask.any(dim=1)
        p_safe = q_mask[:, None, None, :] | (~any_p[:, None, None, None])
        logits_ap = logits_ap.masked_fill(~p_safe, -1e4)
        attn_ap = self.drop(torch.softmax(logits_ap, dim=-1))
        da = torch.matmul(attn_ap, vp).transpose(1, 2).contiguous().view(B, N, d)
        # Gate atom update strictly by has_peaks so empty spectrum never perturbs atoms
        has_p_f = any_p.float()[:, None, None]
        h_a_new = (h_a + self.drop(self.a_out(da)) * has_p_f) * atom_mask.float().unsqueeze(-1)
        h_a_new = (h_a_new + self.a_ffn(self.film_a_ffn(h_a_new, cond)) * has_p_f) * atom_mask.float().unsqueeze(-1)
        return h_p_new, h_a_new


class PeakFragCross(nn.Module):
    """Orthogonal Discriminative Query-Peak <-> Candidate-Fragment-Graph Cross-Attention Scorer."""

    def __init__(self, cfg: PeakFragCrossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PeakFragCrossConfig()
        d = self.cfg.d_model
        H = self.cfg.n_heads
        assert d % H == 0, f"d_model={d} must be divisible by n_heads={H}"

        self.matcher = PeakFragmentMatcher()

        # 1. Conditioning embeddings (adduct, instrument, ce_kind, ce_cont — all receive direct gradients!)
        self.adduct_emb = nn.Embedding(len(FG3.ADDUCTS), d)       # 11 tokens (0=unknown)
        self.inst_emb = nn.Embedding(len(FG3.INSTRUMENTS), d)     # 5 tokens (0=unknown)
        self.ce_kind_emb = nn.Embedding(len(FG3.CE_KINDS), d)     # 3 tokens (0=missing, 1=single, 2=stepped)
        self.ce_cont_proj = nn.Sequential(
            nn.Linear(4, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.cond_norm = nn.LayerNorm(d)

        # 2. Atom & Bond encoders (chemistry + exact query-peak match annotations)
        self.atom_cat_embs = nn.ModuleList([nn.Embedding(dim, 16) for dim in FG3.ATOM_CAT_DIMS])
        a_chem_in = 16 * len(FG3.ATOM_CAT_DIMS) + FG3.ATOM_CONT_DIM
        self.atom_chem_proj = nn.Sequential(
            nn.Linear(a_chem_in, d),
            nn.GELU(),
            nn.Dropout(self.cfg.chem_dropout),
            nn.Linear(d, d),
        )
        self.atom_match_proj = nn.Sequential(
            nn.Linear(ATOM_MATCH_DIM, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.atom_fuse = nn.LayerNorm(d)

        self.bond_cat_embs = nn.ModuleList([nn.Embedding(dim, 12) for dim in FG3.BOND_CAT_DIMS])
        b_chem_in = 12 * len(FG3.BOND_CAT_DIMS)
        self.bond_chem_proj = nn.Sequential(
            nn.Linear(b_chem_in, d),
            nn.GELU(),
            nn.Dropout(self.cfg.chem_dropout),
            nn.Linear(d, d),
        )
        self.bond_match_proj = nn.Sequential(
            nn.Linear(BOND_MATCH_DIM, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.bond_fuse = nn.LayerNorm(d)

        # 3. Query-Peak encoder (Fourier m/z + Fourier NL + intensity/rank + candidate match annotations)
        nf = self.cfg.n_fourier_freqs
        freqs = torch.tensor([2.0 ** k for k in range(nf)], dtype=torch.float32) * (math.pi / 1000.0)
        self.register_buffer("fourier_freqs", freqs, persistent=False)
        # 2*nf (mz) + 2*nf (nl) + 6 scalar peak features + PEAK_MATCH_DIM
        p_in = 4 * nf + 6 + PEAK_MATCH_DIM
        self.peak_in_proj = nn.Sequential(
            nn.Linear(p_in, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )

        # 4. Physics Attribution Attention Bias projection (`pa_bias_feat [3]` -> `H` heads)
        self.pa_bias_proj = nn.Sequential(
            nn.Linear(PA_BIAS_DIM, H * 2, bias=False),
            nn.GELU(),
            nn.Linear(H * 2, H, bias=False),
        )
        self.raw_pa_bias_scale = nn.Parameter(torch.tensor(0.0))  # softplus/sigmoid mapped into [0.05, 4.0]

        # 5. Backbones: Edge-GINE + Peak Transformer + Bidirectional Cross-Attention
        self.gine_layers = nn.ModuleList([EdgeGINEBlock(d, self.cfg.dropout) for _ in range(self.cfg.n_gine_layers)])
        self.peak_layers = nn.ModuleList(
            [PeakSelfAttnBlock(d, H, self.cfg.dropout) for _ in range(self.cfg.n_peak_layers)]
        )
        self.cross_layers = nn.ModuleList(
            [BiCrossAttnBlock(d, H, self.cfg.dropout) for _ in range(self.cfg.n_cross_layers)]
        )

        # 6. Structurally Peak-Gated Zero-Bias Scoring Readout (EXACT `P3 blind == 0.0`!)
        self.peak_readout_norm = FiLMNorm(d)
        self.peak_att_head = nn.Linear(d, 1)
        self.peak_score_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d // 2, 1),
        )
        # Zero-bias global physics match residual (exact 0.0 when glob_match == 0!)
        self.glob_mlp = nn.Sequential(
            nn.Linear(GLOB_MATCH_DIM, d // 2, bias=False),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d // 2, 1, bias=False),
        )
        self.raw_glob_gate = nn.Parameter(torch.tensor(0.0))  # mapped cleanly into [0.05, 4.0]

    def get_glob_gate(self) -> torch.Tensor:
        lo, hi = self.cfg.glob_gate_min, self.cfg.glob_gate_max
        return lo + (hi - lo) * torch.sigmoid(self.raw_glob_gate)

    def get_pa_bias_scale(self) -> torch.Tensor:
        lo, hi = self.cfg.pa_bias_scale_min, self.cfg.pa_bias_scale_max
        return lo + (hi - lo) * torch.sigmoid(self.raw_pa_bias_scale)

    def get_health_scalars(self) -> dict[str, dict[str, float]]:
        return {
            "glob_gate": {
                "value": float(self.get_glob_gate().detach().cpu().item()),
                "min": float(self.cfg.glob_gate_min),
                "max": float(self.cfg.glob_gate_max),
            },
            "pa_bias_scale": {
                "value": float(self.get_pa_bias_scale().detach().cpu().item()),
                "min": float(self.cfg.pa_bias_scale_min),
                "max": float(self.cfg.pa_bias_scale_max),
            },
        }

    def named_health_modules(self) -> dict[str, nn.Module]:
        return {
            "cond_tower": nn.ModuleList([self.adduct_emb, self.inst_emb, self.ce_kind_emb, self.ce_cont_proj]),
            "atom_encoder": nn.ModuleList([self.atom_cat_embs, self.atom_chem_proj, self.atom_match_proj]),
            "bond_encoder": nn.ModuleList([self.bond_cat_embs, self.bond_chem_proj, self.bond_match_proj]),
            "peak_encoder": nn.ModuleList([self.peak_in_proj, self.peak_layers]),
            "gine_backbone": self.gine_layers,
            "bi_cross_attn": nn.ModuleList([self.pa_bias_proj, self.cross_layers]),
            "readout_heads": nn.ModuleList([self.peak_readout_norm, self.peak_att_head, self.peak_score_head, self.glob_mlp]),
        }

    def _encode_cond(
        self,
        adduct_id: torch.Tensor,
        inst_id: torch.Tensor,
        ce_kind: torch.Tensor,
        ce_cont: torch.Tensor,
    ) -> torch.Tensor:
        c = (
            self.adduct_emb(adduct_id.long().clamp(0, len(FG3.ADDUCTS) - 1))
            + self.inst_emb(inst_id.long().clamp(0, len(FG3.INSTRUMENTS) - 1))
            + self.ce_kind_emb(ce_kind.long().clamp(0, len(FG3.CE_KINDS) - 1))
            + self.ce_cont_proj(ce_cont.float())
        )
        return self.cond_norm(c)

    def _encode_peaks(
        self,
        q_mz: torch.Tensor,
        q_int: torch.Tensor,
        q_mask: torch.Tensor,
        prec_mz: torch.Tensor,
        peak_match: torch.Tensor,
    ) -> torch.Tensor:
        qm_f = q_mask.float()
        mz_clean = torch.where(q_mask, q_mz.float(), torch.zeros_like(q_mz.float()))
        nl_clean = torch.where(q_mask, (prec_mz.float()[:, None] - mz_clean).clamp(min=-50.0, max=1500.0), torch.zeros_like(mz_clean))
        int_clean = (q_int.float() * qm_f).clamp(0.0, 1.0)
        int_sum = int_clean.sum(dim=1, keepdim=True).clamp(min=1e-9)
        int_frac = int_clean / int_sum

        # Fourier positional encodings for exact m/z and neutral loss
        ang_mz = mz_clean.unsqueeze(-1) * self.fourier_freqs[None, None, :]
        ang_nl = nl_clean.unsqueeze(-1) * self.fourier_freqs[None, None, :]
        f_mz = torch.cat([torch.sin(ang_mz), torch.cos(ang_mz)], dim=-1)
        f_nl = torch.cat([torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1)

        scalars = torch.stack(
            [
                mz_clean / 1000.0,
                nl_clean / 1000.0,
                (mz_clean / prec_mz.float()[:, None].clamp(min=50.0)).clamp(0.0, 1.5),
                torch.sqrt(int_clean.clamp(min=0.0)),
                torch.log1p(int_clean * 10.0) / 2.5,
                int_frac,
            ],
            dim=-1,
        )
        x_p = torch.cat([f_mz, f_nl, scalars, peak_match.to(scalars.dtype)], dim=-1)
        return self.peak_in_proj(x_p) * qm_f.unsqueeze(-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        q_mz = batch["q_mz"]
        q_int = batch["q_int"]
        q_mask = batch["q_mask"]
        adduct_id = batch["adduct_id"]
        inst_id = batch["inst_id"]
        ce_kind = batch["ce_kind"]
        ce_cont = batch["ce_cont"]
        prec_mz = batch["prec_mz"]
        atom_mask = batch["atom_mask"]
        bond_mask = batch["bond_mask"]

        # 1. Exact 0.0001 Da peak <-> fragment annotations (always FP32 inside matcher!)
        m = self.matcher(
            mol_mass=batch["mol_mass"],
            atom_mask=atom_mask,
            bond_mask=bond_mask,
            frag_type=batch["frag_type"],
            frag_atom_mask=batch["frag_atom_mask"],
            frag_cut_b1=batch["frag_cut_b1"],
            frag_cut_b2=batch["frag_cut_b2"],
            frag_mass=batch["frag_mass"],
            frag_elem=batch["frag_elem"],
            frag_valid=batch["frag_valid"],
            adduct_id=adduct_id,
            prec_mz=prec_mz,
            q_mz=q_mz,
            q_int=q_int,
            q_mask=q_mask,
        )

        cond = self._encode_cond(adduct_id, inst_id, ce_kind, ce_cont)

        # 2. Atom & bond initial states (chemistry + peak-match annotations)
        ac = batch["atom_cat"].long()
        a_embs = [emb(ac[:, :, i]) for i, emb in enumerate(self.atom_cat_embs)]
        a_chem = torch.cat(a_embs + [batch["atom_cont"].float()], dim=-1)
        h_a = self.atom_fuse(self.atom_chem_proj(a_chem) + self.atom_match_proj(m["atom_match"]))
        h_a = h_a * atom_mask.float().unsqueeze(-1)

        bc = batch["bond_cat"].long()
        b_embs = [emb(bc[:, :, i]) for i, emb in enumerate(self.bond_cat_embs)]
        h_e = self.bond_fuse(self.bond_chem_proj(torch.cat(b_embs, dim=-1)) + self.bond_match_proj(m["bond_match"]))
        h_e = h_e * bond_mask.float().unsqueeze(-1)

        # 3. 4-layer FiLM Edge-GINE
        bond_u = batch["bond_u"].long()
        bond_v = batch["bond_v"].long()
        for blk in self.gine_layers:
            h_a, h_e = blk(h_a, h_e, bond_u, bond_v, atom_mask, bond_mask, cond)

        # 4. 2-layer FiLM Candidate-Annotated Peak Transformer
        h_p = self._encode_peaks(q_mz, q_int, q_mask, prec_mz, m["peak_match"])
        for pblk in self.peak_layers:
            h_p = pblk(h_p, q_mask, cond)

        # 5. 2-layer Bidirectional Peak <-> Fragment-Atom Cross-Attention with Physics Attribution Bias
        pa_bias = self.pa_bias_proj(m["pa_bias_feat"]).permute(0, 3, 1, 2).contiguous()  # [B, H, P, N]
        pa_bias = pa_bias * self.get_pa_bias_scale()
        for cblk in self.cross_layers:
            h_p, h_a = cblk(h_p, h_a, pa_bias, q_mask, atom_mask, cond)

        # 6. Structurally Peak-Gated Zero-Bias Scoring Readout (EXACT 0.0 when q_mask is empty!)
        has_peaks = m["has_peaks"]  # [B] float (0.0 if empty spectrum, 1.0 else)
        h_p_out = self.peak_readout_norm(h_p, cond)
        p_logits = self.peak_score_head(h_p_out).squeeze(-1)  # [B, P]
        # Intensity-anchored attention pooling strictly over valid peaks
        int_prior = torch.log((q_int.float() * q_mask.float()).clamp(min=1e-4))
        att_logits = self.peak_att_head(h_p_out).squeeze(-1) + 0.5 * int_prior
        any_p = q_mask.any(dim=1)
        safe_q = q_mask | (~any_p[:, None])
        att_logits = att_logits.masked_fill(~safe_q, -1e4)
        att_w = torch.softmax(att_logits, dim=-1) * q_mask.float()
        s_cross = (att_w * p_logits).sum(dim=1) * has_peaks

        s_glob = self.glob_mlp(m["glob_match"]).squeeze(-1) * self.get_glob_gate() * has_peaks
        score = (s_cross + s_glob) * has_peaks
        return {
            "score": score,
            "s_cross": s_cross,
            "s_glob": s_glob,
            "has_peaks": has_peaks,
        }


def snapshot_module_weights(model: PeakFragCross) -> dict[str, torch.Tensor]:
    """Snapshot initial flattened parameter vectors per health module for `pipeline/model_health.py`."""
    snaps: dict[str, torch.Tensor] = {}
    for name, mod in model.named_health_modules().items():
        vecs = [p.detach().float().cpu().reshape(-1) for p in mod.parameters() if p.requires_grad]
        snaps[name] = torch.cat(vecs).clone() if vecs else torch.zeros(1)
    return snaps


def compute_health_record(
    model: PeakFragCross,
    init_snaps: dict[str, torch.Tensor],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a `pipeline/model_health.py`-compliant `.record.json` dict."""
    rel_l2: dict[str, float] = {}
    for name, mod in model.named_health_modules().items():
        vecs = [p.detach().float().cpu().reshape(-1) for p in mod.parameters() if p.requires_grad]
        cur = torch.cat(vecs) if vecs else torch.zeros(1)
        w0 = init_snaps[name]
        denom = float(torch.linalg.vector_norm(w0).item())
        diff = float(torch.linalg.vector_norm(cur - w0).item())
        rel_l2[name] = round(diff / max(denom, 1e-12), 6)

    # Also log conditioning embedding norms explicitly for AGENTS.md audit!
    cond_norms = {
        "adduct_emb_norm": round(float(model.adduct_emb.weight.detach().float().norm().item()), 6),
        "adduct_unknown_norm": round(float(model.adduct_emb.weight[0].detach().float().norm().item()), 6),
        "inst_emb_norm": round(float(model.inst_emb.weight.detach().float().norm().item()), 6),
        "inst_unknown_norm": round(float(model.inst_emb.weight[0].detach().float().norm().item()), 6),
        "ce_kind_emb_norm": round(float(model.ce_kind_emb.weight.detach().float().norm().item()), 6),
        "ce_missing_norm": round(float(model.ce_kind_emb.weight[0].detach().float().norm().item()), 6),
    }
    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "rel_l2": rel_l2,
        "expected_modules": sorted(rel_l2.keys()),
        "scalars": model.get_health_scalars(),
        "expected_scalars": ["glob_gate", "pa_bias_scale"],
        "cond_embedding_norms": cond_norms,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    if extra:
        rec.update(extra)
    return rec


def save_checkpoint(
    path: Path,
    model: PeakFragCross,
    *,
    epoch: int,
    global_step: int,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Save a strictly `weights_only=True`-compatible checkpoint (primitives + tensors only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(model.cfg),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "metrics": dict(metrics or {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> tuple[PeakFragCross, dict[str, Any]]:
    """Load a `PeakFragCross` checkpoint strictly with `weights_only=True`."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported PeakFragCross schema_version: {ckpt.get('schema_version')!r}")
    cfg = PeakFragCrossConfig(**ckpt["config"])
    model = PeakFragCross(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
