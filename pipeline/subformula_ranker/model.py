"""W13-C1 MIST-style Dual-Polarity Subformula + Pairwise Neutral-Loss Transformer with Two Heads.

Architecture:
  1. `ContinuousFourierMzEncoder`: mandatory multi-scale sinusoidal Fourier `m/z` & neutral-loss
     residual embedding (PG-02 REQUIRED: 8/10 adducts & >500 Da have >10% unassigned TIC).
  2. `SubformulaPeakEmbedder`: encodes top-k=4 M2 subformula candidates `(C, H, O, N, P, S, F, Cl,
     Br, I, RDBE, mass_err_ppm, log_i, rel_i, assigned)` with ppm-error-weighted softmax attention
     and learned `<UNASSIGNED_SUBFORMULA>` token + continuous Fourier `m/z` residual.
  3. `SpectrumConditioner`: adduct + collision-energy + polarity embeddings (`use_instrument_token=False`
     strictly enforced per Wave 13 rule).
  4. `PairwiseNeutralLossTransformer`: MIST-style Pre-LN Transformer with pairwise subformula
     neutral-loss `(f_i - f_j)` AND continuous `Delta(m/z)` attention bias. All padding masks
     strictly use `-inf` (`masked_fill(~valid, float("-inf"))`), NEVER `0/1` additive masks.
  5. Head 1 (`FingerprintHead`): `5,286`-bit FP predictor (`[Morgan-4096 r=2 | MACCS-166 |
     Morgan-1024 r=3]`, PG-03 locked spec).
  6. Head 2 (`FlareMoleculeEncoder` + `FlareMaxSimScorer`): 2D heavy-atom Graphormer (`CompactGraphAttnBias`
     initialized from `build/glacier/s3_arm3_v2.pt`, `strip_stereo=False`) + Bidirectional MaxSim
     + global contrastive cosine (`max_scale = 150.0`, verified by `pipeline/model_health.py`).

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from pipeline.flare.model import (
    DEFAULT_GRAPHORMER_ARGS,
    FlareMaxSimScorer,
    FlareMoleculeEncoder,
    ResidualLNProjection,
    score_candidates,
)
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB, N_ENERGY_BINS
from pipeline.subformula_ranker.fp_targets import FP_LAYOUT, FP_TOTAL_BITS, MORGAN_R2_BITS
from pipeline.subformula_ranker.multiview import (
    RXN_BATCH_KEYS,
    TAU_MAX,
    TAU_MIN,
    CrossViewPeakFusion,
    ViewQualityPooler,
    compute_sy_features,
    enable_graphormer_checkpointing,
    make_sy_projection,
    uniform_view_weights,
)
from pipeline.subformula_ranker.tokenizer import CAND_FEAT_DIM, N_ELEMENTS, TokenizerConfig

SCHEMA_VERSION: str = "w13c1_subformula_ranker/v1"
ATTENTION_MASK_MODE: str = "key"

# 24 geometric Fourier periods spanning sub-mDa mass defect (0.005 Da) up to 2000 Da
DEFAULT_MZ_FOURIER_PERIODS: tuple[float, ...] = (
    0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0,
    2.0, 4.0, 8.0, 14.0, 18.0, 28.0, 44.0, 72.0,
    100.0, 150.0, 220.0, 350.0, 500.0, 800.0, 1200.0, 2000.0,
)
DEFAULT_DMZ_FOURIER_PERIODS: tuple[float, ...] = (
    0.01, 0.05, 0.2, 1.0, 5.0, 14.0, 18.0, 44.0, 100.0, 250.0, 600.0, 1500.0,
)


@dataclass
class SubformulaRankerConfig:
    """Complete serializable architecture config for W13-C1."""

    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    ffn_dim: int = 1536
    dropout: float = 0.10
    d_int: int = 128
    fp_bits: int = FP_TOTAL_BITS
    fp_hidden: int = 1024
    fp_dropout: float = 0.10
    use_instrument_token: bool = False
    strip_stereo: bool = False
    attention_mask_mode: str = ATTENTION_MASK_MODE
    max_scale: float = 150.0
    min_scale: float = 1.0
    init_scale: float = 20.0
    init_alpha: float = 0.50
    init_gamma: float = 0.10
    max_gamma: float = 0.30
    mol_proj_kind: str = "res_ln"
    grad_checkpointing: bool = False
    adduct_vocab_size: int = len(ADDUCT_VOCAB)
    energy_dim: int = N_ENERGY_BINS + 1
    # MA-1A-Lite checkpoint flags (all default False: legacy v1/v2 checkpoints keep the exact legacy computation)
    use_sy_conditioning: bool = False
    use_view_quality_pooler: bool = False
    view_pooler_hidden: int = 96
    graphormer_grad_checkpointing: bool = False
    # MA-1A-Joint checkpoint flags (all default False: v2 and MA-1A-Lite checkpoints keep their exact computation)
    use_cross_view_fusion: bool = False
    cross_view_n_layers: int = 2
    use_joint_maxsim: bool = False
    use_fused_fp_head: bool = False
    # MA-1A-Joint-Rxn checkpoint flags (default False: v2, MA-1A-Lite and MA-1A-Joint keep their exact computation)
    use_rxn_pair_bias: bool = False
    rxn_pair_hidden: int = 32

    @property
    def uses_joint_views(self) -> bool:
        """True when any MA-1A-Joint flag routes molecule scoring through `fuse_molecule_views`."""
        return bool(self.use_cross_view_fusion or self.use_joint_maxsim or self.use_fused_fp_head)

    def __post_init__(self) -> None:
        if self.use_instrument_token:
            raise ValueError("W13-C1 enforces use_instrument_token=False (no instrument-token bias)")
        if self.strip_stereo:
            raise ValueError("W13-C1 enforces strip_stereo=False on Graphormer encoder")
        if self.attention_mask_mode != "key":
            raise ValueError(f"W13-C1 enforces attention_mask_mode='key', got {self.attention_mask_mode!r}")
        if self.fp_bits != FP_TOTAL_BITS:
            raise ValueError(f"W13-C1 Head-1 requires locked PG-03 fp_bits={FP_TOTAL_BITS}, got {self.fp_bits}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.use_cross_view_fusion and int(self.cross_view_n_layers) < 1:
            raise ValueError(f"cross_view_n_layers must be >= 1 when use_cross_view_fusion, got {self.cross_view_n_layers}")
        if self.use_rxn_pair_bias and not self.use_cross_view_fusion:
            raise ValueError("use_rxn_pair_bias lives inside the cross-view fusion: it needs use_cross_view_fusion=True")
        if self.use_rxn_pair_bias and int(self.rxn_pair_hidden) < 1:
            raise ValueError(f"rxn_pair_hidden must be >= 1, got {self.rxn_pair_hidden}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SubformulaRankerConfig":
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid})


class ContinuousFourierMzEncoder(nn.Module):
    """Mandatory continuous Fourier `m/z` & neutral-loss residual encoder (PG-02 REQUIRED)."""

    def __init__(
        self,
        d_model: int,
        periods: tuple[float, ...] = DEFAULT_MZ_FOURIER_PERIODS,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = int(d_model)
        freqs = torch.tensor([2.0 * math.pi / float(p) for p in periods], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=True)
        # 2 * len(periods) for peak_mz + 2 * len(periods) for neutral_loss_mz + 3 scalar intensity/mass features
        in_dim = 4 * len(periods) + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.d_model),
        )

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_nl_mz: torch.Tensor,
        peak_log_inten: torch.Tensor,
        peak_rel_inten: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `(B, N_p)` continuous m/z, neutral-loss m/z, and intensity into `(B, N_p, d_model)`."""
        f = self.freqs.to(dtype=peak_mz.dtype, device=peak_mz.device)
        ang_mz = peak_mz.unsqueeze(-1) * f
        ang_nl = peak_nl_mz.unsqueeze(-1) * f
        feats = torch.cat(
            [
                torch.cos(ang_mz),
                torch.sin(ang_mz),
                torch.cos(ang_nl),
                torch.sin(ang_nl),
                (peak_mz / 500.0).unsqueeze(-1),
                (peak_log_inten / 10.0).unsqueeze(-1),
                peak_rel_inten.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(feats)


class SubformulaPeakEmbedder(nn.Module):
    """Encodes top-k=4 M2 subformula candidates with ppm-error-weighted softmax + continuous Fourier residual."""

    # Normalization scales for 15-d candidate feature vector:
    # (C, H, O, N, P, S, F, Cl, Br, I, RDBE, signed_ppm, log_i, rel_i, assigned_flag)
    _FEAT_SCALES = (20.0, 40.0, 10.0, 5.0, 2.0, 2.0, 3.0, 2.0, 1.0, 1.0, 10.0, 15.0, 10.0, 1.0, 1.0)

    def __init__(self, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.d_model = int(d_model)
        self.register_buffer(
            "feat_scales",
            torch.tensor(self._FEAT_SCALES, dtype=torch.float32),
            persistent=True,
        )
        self.cand_mlp = nn.Sequential(
            nn.Linear(CAND_FEAT_DIM, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cand_score = nn.Linear(self.d_model, 1)
        # Learnable positive weight on |ppm_err| for ppm-error-weighted softmax pooling
        self.raw_ppm_beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.unassigned_emb = nn.Parameter(torch.randn(self.d_model) * 0.02)
        self.fourier_mz = ContinuousFourierMzEncoder(self.d_model, dropout=dropout)
        self.out_norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        cand_counts: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_ppm: torch.Tensor,
        assigned_flag: torch.Tensor,
        peak_mz: torch.Tensor,
        peak_nl_mz: torch.Tensor,
        peak_log_inten: torch.Tensor,
        peak_rel_inten: torch.Tensor,
        peak_mask: torch.Tensor,
        *,
        return_cand_weights: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Return `(peak_repr: (B, N_p, d_model), pooled_counts: (B, N_p, 10))`, plus the candidate softmax weights
        `(B, N_p, K)` as a third element when `return_cand_weights` (MA-1A-Joint-Rxn; default off)."""
        scales = self.feat_scales.to(dtype=cand_feats.dtype, device=cand_feats.device)
        norm_feats = cand_feats / scales
        h_cand = self.cand_mlp(norm_feats)  # (B, N_p, K, d_model)

        # ppm-error-weighted softmax over valid top_k candidates using STRICT -inf masking
        ppm_beta = F.softplus(self.raw_ppm_beta).to(dtype=h_cand.dtype)
        logits = self.cand_score(h_cand).squeeze(-1) - ppm_beta * (cand_ppm.to(h_cand.dtype) / 15.0)
        has_cand = cand_valid.any(dim=-1)  # (B, N_p)
        # Ensure at least slot 0 is unmasked during softmax on all-false rows to prevent NaN grads,
        # then zero out weights on rows with ~has_cand.
        safe_valid = cand_valid.clone()
        safe_valid[..., 0] = safe_valid[..., 0] | (~has_cand)
        logits_masked = logits.masked_fill(~safe_valid, float("-inf"))
        weights = torch.softmax(logits_masked, dim=-1) * cand_valid.to(logits.dtype)  # (B, N_p, K)

        pooled_subf = torch.einsum("bpk,bpkd->bpd", weights, h_cand)
        pooled_counts = torch.einsum("bpk,bpke->bpe", weights, cand_counts.to(weights.dtype))

        asgn = (assigned_flag > 0.5) & has_cand
        unassigned_vec = self.unassigned_emb.to(dtype=pooled_subf.dtype).view(1, 1, -1)
        subf_tok = torch.where(asgn.unsqueeze(-1), pooled_subf, unassigned_vec)
        pooled_counts = pooled_counts * asgn.unsqueeze(-1).to(pooled_counts.dtype)

        # Mandatory continuous Fourier m/z + neutral-loss residual embedding
        mz_res = self.fourier_mz(peak_mz, peak_nl_mz, peak_log_inten, peak_rel_inten)
        peak_repr = self.out_norm(subf_tok + mz_res)
        peak_repr = peak_repr * peak_mask.unsqueeze(-1).to(peak_repr.dtype)
        pooled_counts = pooled_counts * peak_mask.unsqueeze(-1).to(pooled_counts.dtype)
        if return_cand_weights:
            return peak_repr, pooled_counts, weights
        return peak_repr, pooled_counts


class SpectrumConditioner(nn.Module):
    """Dual-polarity adduct + collision-energy conditioning (`use_instrument_token=False` locked)."""

    def __init__(
        self,
        d_model: int,
        adduct_vocab_size: int = len(ADDUCT_VOCAB),
        energy_dim: int = N_ENERGY_BINS + 1,
        use_instrument_token: bool = False,
        use_sy_conditioning: bool = False,
    ):
        super().__init__()
        if use_instrument_token:
            raise ValueError("SpectrumConditioner forbids use_instrument_token=True (Wave 13 rule)")
        self.use_instrument_token = False
        self.d_model = int(d_model)
        self.adduct_emb = nn.Embedding(int(adduct_vocab_size), self.d_model)
        self.energy_emb = nn.Embedding(int(energy_dim), self.d_model)
        self.polarity_emb = nn.Embedding(2, self.d_model)  # 0 = negative, 1 = positive
        self.stepped_emb = nn.Embedding(2, self.d_model)   # 0 = single/unknown, 1 = stepped CE
        nn.init.normal_(self.adduct_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.energy_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.polarity_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.stepped_emb.weight, mean=0.0, std=0.02)
        # Registered only when enabled, so legacy state_dicts keep their exact key set
        self.sy_proj: nn.Module | None = make_sy_projection(self.d_model) if use_sy_conditioning else None
        self.norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        adduct_id: torch.Tensor,
        energy_vec: torch.Tensor,
        polarity_id: torch.Tensor,
        is_stepped_ce: torch.Tensor | None = None,
        sy_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `(B, d_model)` conditioning vector."""
        e_vec = energy_vec.to(self.energy_emb.weight.dtype) @ self.energy_emb.weight
        h = self.adduct_emb(adduct_id.long()) + e_vec + self.polarity_emb(polarity_id.long().clamp(0, 1))
        if is_stepped_ce is not None:
            h = h + self.stepped_emb(is_stepped_ce.long().clamp(0, 1))
        if self.sy_proj is not None and sy_feats is not None:
            h = h + self.sy_proj(sy_feats.to(h.dtype))
        return self.norm(h)


class PairwiseNeutralLossBias(nn.Module):
    """MIST-style pairwise attention bias combining subformula difference `(f_i - f_j)` AND `Delta(m/z)`."""

    def __init__(
        self,
        n_heads: int,
        hidden_dim: int = 64,
        dmz_periods: tuple[float, ...] = DEFAULT_DMZ_FOURIER_PERIODS,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        freqs = torch.tensor([2.0 * math.pi / float(p) for p in dmz_periods], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=True)
        # 10 subformula diff + 2*len(dmz_periods) Fourier dmz + asinh(dmz/10) + abs(dmz)/500 + both_assigned
        in_dim = N_ELEMENTS + 2 * len(dmz_periods) + 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.n_heads),
        )
        # Small init so early attention is well-conditioned
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        pooled_counts: torch.Tensor,
        peak_mz: torch.Tensor,
        assigned_flag: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(B, n_heads, N_p, N_p)` additive attention bias for peak-peak pairs."""
        # Subformula neutral loss: f_i - f_j, gated by both peaks being assigned
        both_asgn = ((assigned_flag > 0.5)[:, :, None] & (assigned_flag > 0.5)[:, None, :]).to(pooled_counts.dtype)
        df = ((pooled_counts[:, :, None, :] - pooled_counts[:, None, :, :]) / 10.0) * both_asgn.unsqueeze(-1)

        # Continuous Delta(m/z) features (active for ALL peak pairs, critical for unassigned peaks)
        dmz = peak_mz[:, :, None] - peak_mz[:, None, :]  # (B, N_p, N_p)
        f = self.freqs.to(dtype=dmz.dtype, device=dmz.device)
        ang = dmz.unsqueeze(-1) * f
        pair_feats = torch.cat(
            [
                df,
                torch.cos(ang),
                torch.sin(ang),
                torch.asinh(dmz / 10.0).unsqueeze(-1),
                (dmz.abs() / 500.0).unsqueeze(-1),
                both_asgn.unsqueeze(-1),
            ],
            dim=-1,
        )
        bias = self.mlp(pair_feats)  # (B, N_p, N_p, n_heads)
        return bias.permute(0, 3, 1, 2).contiguous()


class PairwiseNeutralLossLayer(nn.Module):
    """Pre-LN Transformer layer with pairwise neutral-loss bias and strict `-inf` key padding mask."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.10):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(dropout))
        self.resid_drop = nn.Dropout(float(dropout))

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(float(dropout)),
        )

    def _compute_attn_logits(
        self,
        h: torch.Tensor,
        pair_bias: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked attention logits `(B, H, L, L)` and values `(B, H, L, D_h)`."""
        bsz, seq_len, _ = h.shape
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        # Add pairwise neutral-loss bias strictly on peak-peak block [1:, 1:]
        logits = logits.clone()
        logits[:, :, 1:, 1:] = logits[:, :, 1:, 1:] + pair_bias.to(logits.dtype)
        # STRICT -inf key padding mask (NEVER 0/1 additive!)
        logits = logits.masked_fill(~valid_mask[:, None, None, :], float("-inf"))
        return logits, v

    def forward(
        self,
        x: torch.Tensor,
        pair_bias: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        logits, v = self._compute_attn_logits(h, pair_bias, valid_mask)
        attn = torch.softmax(logits, dim=-1)
        attn_dropped = self.attn_drop(attn)
        ctx = torch.matmul(attn_dropped, v).transpose(1, 2).contiguous().view_as(x)
        x = x + self.resid_drop(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        if return_attn_weights:
            return x, attn
        return x


class SubformulaSpectrumEncoder(nn.Module):
    """Full dual-polarity MIST-style Subformula + Pairwise Neutral-Loss Spectrum Encoder."""

    def __init__(self, cfg: SubformulaRankerConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = int(cfg.d_model)
        self.d_int = int(cfg.d_int)
        self.peak_embedder = SubformulaPeakEmbedder(self.d_model, dropout=cfg.dropout)
        self.conditioner = SpectrumConditioner(
            self.d_model,
            adduct_vocab_size=cfg.adduct_vocab_size,
            energy_dim=cfg.energy_dim,
            use_instrument_token=cfg.use_instrument_token,
            use_sy_conditioning=cfg.use_sy_conditioning,
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.precursor_proj = nn.Linear(1, self.d_model)
        self.pair_bias = PairwiseNeutralLossBias(n_heads=cfg.n_heads)
        self.layers = nn.ModuleList(
            [
                PairwiseNeutralLossLayer(
                    d_model=self.d_model,
                    n_heads=cfg.n_heads,
                    ffn_dim=cfg.ffn_dim,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        # Peak importance gate (for Head-2 MaxSim and Head-1 pooled representation)
        self.peak_gate = nn.Linear(self.d_model, 1)
        # Head-2 MaxSim & global contrastive projections
        self.peak_proj = ResidualLNProjection(self.d_model, self.d_int, dropout=cfg.dropout)
        self.global_proj = ResidualLNProjection(self.d_model, self.d_int, dropout=cfg.dropout)

    def pool_and_project(
        self, cls_out: torch.Tensor, peak_out: torch.Tensor, peak_mask: torch.Tensor, *, fp32_pool: bool = False
    ) -> dict[str, torch.Tensor]:
        """Peak gate, attention pooling and Head-2 projections on `(B, D)` CLS and masked `(B, N_p, D)` peaks.

        `forward` runs this on the encoder output (`fp32_pool=False`: the legacy computation, bit-exact for v2 and
        MA-1A-Lite). `SubformulaRankerModel.fuse_molecule_views` runs it on the cross-view fused tokens with
        `fp32_pool=True`: the gate softmax and the weighted peak reduction then run in fp32 with autocast disabled
        (under bf16 autocast the `einsum` would otherwise round `fp_pool`). The Linear layers keep the caller's AMP."""
        # Learned peak importance weights (strict -inf mask on padded peaks)
        gate_logits = self.peak_gate(peak_out).squeeze(-1)  # (B, N_p)
        has_peaks = peak_mask.any(dim=1)
        safe_pmask = peak_mask.clone()
        safe_pmask[:, 0] = safe_pmask[:, 0] | (~has_peaks)
        if fp32_pool:
            with torch.autocast(device_type=peak_out.device.type, enabled=False):
                gl = gate_logits.float().masked_fill(~safe_pmask, float("-inf"))
                peak_weights = torch.softmax(gl, dim=-1) * peak_mask.float()
                pooled_peaks = torch.einsum("bp,bpd->bd", peak_weights, peak_out.float())
                fp_pool = cls_out.float() + pooled_peaks
        else:
            gate_logits = gate_logits.masked_fill(~safe_pmask, float("-inf"))
            peak_weights = torch.softmax(gate_logits, dim=-1) * peak_mask.to(gate_logits.dtype)

            # Attention-pooled spectrum embedding for Head 1 (5,286-bit FP predictor)
            pooled_peaks = torch.einsum("bp,bpd->bd", peak_weights.to(peak_out.dtype), peak_out)
            fp_pool = cls_out + pooled_peaks

        # L2-normalized Head-2 tokens & global vector (float32 for cosine accuracy)
        peak_tokens = F.normalize(self.peak_proj(peak_out).float(), dim=-1, eps=1e-6)
        peak_tokens = peak_tokens * peak_mask.unsqueeze(-1).float()
        global_vec = F.normalize(self.global_proj(fp_pool).float(), dim=-1, eps=1e-6)
        return {
            "fp_pool": fp_pool,
            "peak_tokens": peak_tokens,
            "peak_weights": peak_weights.float(),
            "peak_mask": peak_mask,
            "global_vec": global_vec,
        }

    def forward(
        self,
        spec_batch: Mapping[str, torch.Tensor],
        *,
        return_attn_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        cand_counts = spec_batch["cand_counts"]
        cand_feats = spec_batch["cand_feats"]
        cand_valid = spec_batch["cand_valid"]
        cand_ppm = spec_batch["cand_ppm"]
        assigned_flag = spec_batch["assigned_flag"]
        peak_mz = spec_batch["peak_mz"]
        peak_nl_mz = spec_batch["peak_nl_mz"]
        peak_log_inten = spec_batch["peak_log_inten"]
        peak_rel_inten = spec_batch["peak_rel_inten"]
        peak_mask = spec_batch["peak_mask"].bool()
        precursor_mz = spec_batch["precursor_mz"]
        adduct_id = spec_batch["adduct_id"]
        energy_vec = spec_batch["energy_vec"]
        polarity_id = spec_batch["polarity_id"]
        is_stepped_ce = spec_batch.get("is_stepped_ce")

        bsz = peak_mask.shape[0]
        rxn = bool(self.cfg.use_rxn_pair_bias)
        embedded = self.peak_embedder(
            cand_counts=cand_counts,
            cand_feats=cand_feats,
            cand_valid=cand_valid,
            cand_ppm=cand_ppm,
            assigned_flag=assigned_flag,
            peak_mz=peak_mz,
            peak_nl_mz=peak_nl_mz,
            peak_log_inten=peak_log_inten,
            peak_rel_inten=peak_rel_inten,
            peak_mask=peak_mask,
            **({"return_cand_weights": True} if rxn else {}),
        )
        peak_h, pooled_counts = embedded[0], embedded[1]
        sy_feats = (
            compute_sy_features(spec_batch)
            if (self.cfg.use_sy_conditioning or self.cfg.use_view_quality_pooler or self.cfg.use_cross_view_fusion)
            else None
        )
        cond_vec = (
            self.conditioner(adduct_id, energy_vec, polarity_id, is_stepped_ce=is_stepped_ce, sy_feats=sy_feats)
            if self.cfg.use_sy_conditioning
            else self.conditioner(adduct_id, energy_vec, polarity_id, is_stepped_ce=is_stepped_ce)
        )
        prec_vec = self.precursor_proj((precursor_mz.to(cond_vec.dtype) / 500.0).unsqueeze(-1))

        cls_h = self.cls_token.expand(bsz, -1, -1).to(cond_vec.dtype) + (cond_vec + prec_vec).unsqueeze(1)
        peak_h = (peak_h + cond_vec.unsqueeze(1)) * peak_mask.unsqueeze(-1).to(peak_h.dtype)

        x = torch.cat([cls_h, peak_h], dim=1)  # (B, 1 + N_p, d_model)
        valid_mask = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=peak_mask.device), peak_mask], dim=1
        )
        pbias = self.pair_bias(pooled_counts, peak_mz, assigned_flag)

        last_attn: torch.Tensor | None = None
        for layer in self.layers:
            if self.cfg.grad_checkpointing and self.training and not return_attn_weights:
                x = grad_checkpoint(layer, x, pbias, valid_mask, use_reentrant=False)
            elif return_attn_weights:
                x, last_attn = layer(x, pbias, valid_mask, return_attn_weights=True)
            else:
                x = layer(x, pbias, valid_mask)

        x = self.final_norm(x)
        cls_out = x[:, 0, :]
        peak_out = x[:, 1:, :] * peak_mask.unsqueeze(-1).to(x.dtype)

        out: dict[str, torch.Tensor] = {"cls_emb": cls_out, **self.pool_and_project(cls_out, peak_out, peak_mask)}
        # MA-1A-Joint inputs (pre-projection, post-`final_norm`); no existing output changes
        out["cond_vec"] = cond_vec
        out["peak_out"] = peak_out
        if sy_feats is not None:
            out["sy_feats"] = sy_feats
        if rxn:
            out["cand_weights"] = embedded[2]  # MA-1A-Joint-Rxn: candidate softmax weights (B, N_p, K)
        if return_attn_weights and last_attn is not None:
            out["last_attn_weights"] = last_attn
        return out


class FingerprintHead(nn.Module):
    """Head 1: 5,286-bit stereo-stripped fingerprint predictor (`[Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3]`)."""

    def __init__(self, d_model: int, hidden_dim: int = 1024, fp_bits: int = FP_TOTAL_BITS, dropout: float = 0.10):
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.fp_bits = int(fp_bits)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.fc1 = nn.Linear(self.d_model, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.res_fc = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.res_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.fp_bits)

    def forward(self, fp_pool: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.in_norm(fp_pool)))
        h = self.res_norm(h + self.drop(self.act(self.res_fc(self.drop(h)))))
        return self.out_proj(h)

    @staticmethod
    def slice_morgan4096(logits_or_probs: torch.Tensor) -> torch.Tensor:
        """Clean `[:4096]` Morgan-4096 (r=2) slice for `W13-B` (`MS-BART`) conditioning."""
        return logits_or_probs[..., :MORGAN_R2_BITS]


class SubformulaRankerModel(nn.Module):
    """Complete W13-C1 Two-Head Model (Head 1: 5,286-bit FP; Head 2: Graphormer Bidirectional MaxSim)."""

    def __init__(
        self,
        cfg: SubformulaRankerConfig | None = None,
        graphormer_args: dict[str, Any] | None = None,
        tokenizer_cfg: TokenizerConfig | None = None,
    ):
        super().__init__()
        self.cfg = cfg or SubformulaRankerConfig()
        self.tokenizer_cfg = tokenizer_cfg or TokenizerConfig()
        gcfg = dict(DEFAULT_GRAPHORMER_ARGS)
        if graphormer_args:
            gcfg.update(graphormer_args)
        self.graphormer_args = gcfg

        self.spec_encoder = SubformulaSpectrumEncoder(self.cfg)
        self.fp_head = FingerprintHead(
            d_model=self.cfg.d_model,
            hidden_dim=self.cfg.fp_hidden,
            fp_bits=self.cfg.fp_bits,
            dropout=self.cfg.fp_dropout,
        )
        # Head-2 2D Heavy-Atom Graphormer (CompactGraphAttnBias, strip_stereo=False locked!)
        self.mol_encoder = FlareMoleculeEncoder(
            graphormer_args=self.graphormer_args,
            d_int=self.cfg.d_int,
            proj_kind=self.cfg.mol_proj_kind,
            proj_dropout=self.cfg.dropout,
            condition_molecule=False,
            use_instrument_token=False,
        )
        self.scorer = FlareMaxSimScorer(
            init_alpha=self.cfg.init_alpha,
            init_gamma=self.cfg.init_gamma,
            max_gamma=self.cfg.max_gamma,
            init_scale=self.cfg.init_scale,
            min_scale=self.cfg.min_scale,
            max_scale=self.cfg.max_scale,
        )
        # MA-1A-Lite dual-gate view pooler (absent unless the checkpoint config enables it)
        self.view_quality_pooler: ViewQualityPooler | None = (
            ViewQualityPooler(self.cfg.d_model, hidden=self.cfg.view_pooler_hidden)
            if self.cfg.use_view_quality_pooler
            else None
        )
        # MA-1A-Joint cross-view peak fusion (absent unless the checkpoint config enables it)
        self.cross_view_fusion: CrossViewPeakFusion | None = (
            CrossViewPeakFusion(
                d_model=self.cfg.d_model,
                n_heads=self.cfg.n_heads,
                ffn_dim=self.cfg.ffn_dim,
                n_layers=self.cfg.cross_view_n_layers,
                dropout=self.cfg.dropout,
                grad_checkpointing=self.cfg.grad_checkpointing,
                **({"use_rxn_pair_bias": True, "rxn_pair_hidden": int(self.cfg.rxn_pair_hidden)}
                   if self.cfg.use_rxn_pair_bias else {}),
            )
            if self.cfg.use_cross_view_fusion
            else None
        )
        if self.cfg.graphormer_grad_checkpointing:
            enable_graphormer_checkpointing(self.mol_encoder.graphormer)

    @property
    def strip_stereo(self) -> bool:
        return bool(self.cfg.strip_stereo)

    @property
    def use_instrument_token(self) -> bool:
        return bool(self.cfg.use_instrument_token)

    def init_graphormer_from_glacier(
        self,
        path: str | Path,
        source: str = "inten_root_module",
    ) -> dict[str, Any]:
        """Initialize 2D Graphormer tower from `build/glacier/s3_arm3_v2.pt`."""
        return self.mol_encoder.init_from_glacier_checkpoint(path, source=source)

    def encode_spectra(
        self,
        spec_batch: Mapping[str, torch.Tensor],
        *,
        return_attn_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        enc = self.spec_encoder(spec_batch, return_attn_weights=return_attn_weights)
        enc["fp_logits"] = self.fp_head(enc["fp_pool"])
        if self.view_quality_pooler is not None:
            cond = self.spec_encoder.conditioner
            enc["view_gate_logits"] = self.view_quality_pooler.view_logits(
                enc["cls_emb"],
                cond.adduct_emb(spec_batch["adduct_id"].long()),
                cond.polarity_emb(spec_batch["polarity_id"].long().clamp(0, 1)),
                enc["sy_feats"],
            )
        return enc

    def encode_molecules(self, graph_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.mol_encoder(graph_batch)

    @staticmethod
    def rxn_inputs(enc: Mapping[str, torch.Tensor], spec_batch: Mapping[str, torch.Tensor], vi: torch.Tensor
                   ) -> dict[str, torch.Tensor]:
        """MA-1A-Joint-Rxn: the per-view arrays of the chemistry pair bias, grouped `(G, V, ...)` by `vi`."""
        out = {k: spec_batch[k][vi] for k in RXN_BATCH_KEYS if k in spec_batch}
        if "is_stepped_ce" in spec_batch and spec_batch["is_stepped_ce"] is not None:
            out["is_stepped_ce"] = spec_batch["is_stepped_ce"][vi]
        if "cand_weights" in enc:
            out["cand_weights"] = enc["cand_weights"][vi]
        return out

    def fuse_molecule_views(
        self,
        enc: Mapping[str, torch.Tensor],
        spec_batch: Mapping[str, torch.Tensor],
        view_index: torch.Tensor,
        view_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """MA-1A-Joint molecule-level outputs from flat per-view `encode_spectra` outputs; training and the live
        scorer both call this, so their molecule scores are the same computation.

        `view_index (G, V)` indexes rows of `enc` (`-1` = padded view), `view_mask (G, V)` marks the real views.
        The fusion transformer, the shared peak gate / projections and the pooler gates run under the caller's
        autocast (as `encode_spectra` does); view pooling, the joint pool and the fused FP head run in fp32 with
        autocast disabled. Returns `w_fp`, `w_h2 (G, V)`, the per-view fused tokens, and when enabled the joint pool
        `pt_joint (G, V*P_eff, d_int)`, `pm_joint`, `pw_joint (G, V*P_eff)`, `gv_joint (G, d_int)` and
        `fp_logits_mol (G, fp_bits)`."""
        cfg = self.cfg
        vm = view_mask.bool()
        vi = view_index.clamp(min=0).long()
        g_n, v_n = vm.shape
        pooler = self.view_quality_pooler
        out: dict[str, torch.Tensor] = {}
        if cfg.use_cross_view_fusion:
            assert self.cross_view_fusion is not None
            pol = spec_batch["polarity_id"].long()
            rxn_kw: dict[str, Any] = {}
            if cfg.use_rxn_pair_bias:
                rxn_kw["rxn_inputs"] = self.rxn_inputs(enc, spec_batch, vi)
            cls_f, peak_f, pm_f = self.cross_view_fusion(
                enc["cls_emb"][vi], enc["peak_out"][vi], enc["peak_mask"].bool()[vi], vm, enc["cond_vec"][vi],
                pol[vi], enc["sy_feats"][vi], **rxn_kw,
            )
            p_eff = int(pm_f.shape[2])
            tail = self.spec_encoder.pool_and_project(
                cls_f.reshape(g_n * v_n, -1), peak_f.reshape(g_n * v_n, p_eff, -1), pm_f.reshape(g_n * v_n, p_eff),
                fp32_pool=True,
            )
            pt = tail["peak_tokens"].view(g_n, v_n, p_eff, -1)
            pw = tail["peak_weights"].view(g_n, v_n, p_eff)
            gv = tail["global_vec"].view(g_n, v_n, -1)
            fp_pool = tail["fp_pool"].view(g_n, v_n, -1)
            pm = pm_f
            gate_logits = None
            if pooler is not None:
                cond = self.spec_encoder.conditioner
                gate_logits = pooler.view_logits(
                    cls_f.reshape(g_n * v_n, -1),
                    cond.adduct_emb(spec_batch["adduct_id"].long()[vi].reshape(-1)),
                    cond.polarity_emb(pol[vi].reshape(-1).clamp(0, 1)),
                    enc["sy_feats"][vi].reshape(g_n * v_n, -1),
                )
                gate_index = torch.arange(g_n * v_n, device=vm.device).view(g_n, v_n)
            out["cls_fused"] = cls_f
        else:
            pt, pm, pw = enc["peak_tokens"][vi], enc["peak_mask"].bool()[vi] & vm[:, :, None], enc["peak_weights"][vi]
            gv, fp_pool = enc["global_vec"][vi], enc["fp_pool"][vi]
            gate_logits = enc.get("view_gate_logits") if pooler is not None else None
            gate_index = view_index
        with torch.autocast(device_type=vm.device.type, enabled=False):
            if gate_logits is not None:
                w_fp, w_h2 = pooler.pool_weights(gate_logits.float(), gate_index, vm)
            else:
                w_fp = w_h2 = uniform_view_weights(vm)
            pt, pw, gv = pt.float(), pw.float(), gv.float()
            out.update(w_fp=w_fp, w_h2=w_h2, peak_tokens_fused=pt, peak_mask_fused=pm, peak_weights_fused=pw,
                       global_vec_fused=gv)
            if cfg.use_joint_maxsim:
                p_n = pt.shape[2]
                pm_joint = pm.reshape(g_n, v_n * p_n)
                pw_joint = (w_h2[:, :, None] * pw).reshape(g_n, v_n * p_n) * pm_joint.float()
                pw_joint = pw_joint / pw_joint.sum(dim=1, keepdim=True).clamp(min=1e-8)
                out["pt_joint"] = pt.reshape(g_n, v_n * p_n, -1)
                out["pm_joint"] = pm_joint
                out["pw_joint"] = pw_joint
                out["gv_joint"] = F.normalize((w_h2[:, :, None] * gv).sum(dim=1), dim=-1, eps=1e-6)
            if cfg.use_fused_fp_head:
                fp_pool_mol = torch.einsum("gv,gvd->gd", w_fp, fp_pool.float())
                out["fp_pool_mol"] = fp_pool_mol
                out["fp_logits_mol"] = self.fp_head(fp_pool_mol).float()
        return out

    def forward_loss(
        self,
        spec_batch: Mapping[str, torch.Tensor],
        pos_graph_batch: dict[str, torch.Tensor] | None,
        fp_targets: torch.Tensor,
        *,
        hard_neg_graph_batch: dict[str, torch.Tensor] | None = None,
        cand_graph_batch: dict[str, torch.Tensor] | None = None,
        pos_cand_idx: torch.Tensor | None = None,
        hn_cand_idx: torch.Tensor | None = None,
        hn_valid: torch.Tensor | None = None,
        bank_atom_tokens: torch.Tensor | None = None,
        bank_atom_mask: torch.Tensor | None = None,
        bank_mol_global: torch.Tensor | None = None,
        w_contrastive: float = 0.5,
        w_same_formula: float = 1.5,
        w_fp: float = 2.0,
        fp_pos_weight: float = 1.0,
        pos_mol_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint Head-1 (5,286-bit FP BCE) + Head-2 (Global InfoNCE + Within-Formula InfoNCE) loss."""
        spec_out = self.encode_spectra(spec_batch)

        # Head 1: 5,286-bit BCEWithLogitsLoss
        fp_logits = spec_out["fp_logits"].float()
        fp_tgt = fp_targets.to(dtype=torch.float32, device=fp_logits.device)
        if fp_pos_weight != 1.0:
            pw = torch.tensor(float(fp_pos_weight), dtype=torch.float32, device=fp_logits.device)
            loss_fp = F.binary_cross_entropy_with_logits(fp_logits, fp_tgt, pos_weight=pw)
        else:
            loss_fp = F.binary_cross_entropy_with_logits(fp_logits, fp_tgt)

        # Head 2: Encode deduplicated candidate graphs (fast v2 path) or legacy pos + hard_neg batches
        if cand_graph_batch is not None and pos_cand_idx is not None:
            cand_out = self.encode_molecules(cand_graph_batch)
            atom_tokens = cand_out["atom_tokens"]
            atom_mask = cand_out["atom_mask"]
            mol_global = cand_out["global_vec"]
            pos_idx = pos_cand_idx.to(device=atom_tokens.device, dtype=torch.long)
            pos_atom_det = atom_tokens.index_select(0, pos_idx).detach()
            pos_mask_det = atom_mask.index_select(0, pos_idx).detach()
            pos_glob_det = mol_global.index_select(0, pos_idx).detach()
            all_atoms = [atom_tokens]
            all_masks = [atom_mask]
            all_globals = [mol_global]
        else:
            assert pos_graph_batch is not None
            mol_out = self.encode_molecules(pos_graph_batch)
            atom_tokens = mol_out["atom_tokens"]
            atom_mask = mol_out["atom_mask"]
            mol_global = mol_out["global_vec"]
            bsz_p = atom_tokens.shape[0]
            pos_idx = torch.arange(bsz_p, dtype=torch.long, device=atom_tokens.device)
            pos_atom_det = atom_tokens.detach()
            pos_mask_det = atom_mask.detach()
            pos_glob_det = mol_global.detach()
            all_atoms = [atom_tokens]
            all_masks = [atom_mask]
            all_globals = [mol_global]
            if hard_neg_graph_batch is not None:
                hn_out = self.encode_molecules(hard_neg_graph_batch)
                all_atoms.append(hn_out["atom_tokens"])
                all_masks.append(hn_out["atom_mask"])
                all_globals.append(hn_out["global_vec"])

        if bank_atom_tokens is not None and bank_atom_mask is not None and bank_mol_global is not None:
            all_atoms.append(bank_atom_tokens.to(device=atom_tokens.device, dtype=atom_tokens.dtype))
            all_masks.append(bank_atom_mask.to(device=atom_mask.device, dtype=torch.bool))
            all_globals.append(bank_mol_global.to(device=mol_global.device, dtype=mol_global.dtype))

        if len(all_atoms) > 1:
            max_na = max(t.shape[1] for t in all_atoms)
            padded_atoms = []
            padded_masks = []
            for a_t, m_t in zip(all_atoms, all_masks):
                pad_n = max_na - a_t.shape[1]
                if pad_n > 0:
                    a_t = F.pad(a_t, (0, 0, 0, pad_n))
                    m_t = F.pad(m_t, (0, pad_n), value=False)
                padded_atoms.append(a_t)
                padded_masks.append(m_t)
            cat_atoms = torch.cat(padded_atoms, dim=0)
            cat_masks = torch.cat(padded_masks, dim=0)
            cat_globals = torch.cat(all_globals, dim=0)
        else:
            cat_atoms = atom_tokens
            cat_masks = atom_mask
            cat_globals = mol_global

        scores_dict = self.scorer.score_all_pairs(
            peak_tokens=spec_out["peak_tokens"],
            peak_mask=spec_out["peak_mask"],
            peak_weights=spec_out["peak_weights"],
            spec_global=spec_out["global_vec"],
            atom_tokens=cat_atoms,
            atom_mask=cat_masks,
            mol_global=cat_globals,
        )
        scale = self.scorer.scale
        logits = scores_dict["score"] * scale  # (B_s, M_total)
        bsz = logits.shape[0]

        # Global S->M InfoNCE (masking duplicate positive mol_idx collisions in the candidate block)
        logits_glob = logits
        if pos_mol_indices is not None and cand_graph_batch is None:
            mid = pos_mol_indices.to(device=logits.device)
            same_mol = mid[:, None] == mid[None, :]
            same_mol.fill_diagonal_(False)
            if same_mol.any():
                mask_full = torch.zeros_like(logits, dtype=torch.bool)
                mask_full[:, :bsz] = same_mol
                logits_glob = logits.masked_fill(mask_full, -1e4)

        loss_s2m = F.cross_entropy(logits_glob, pos_idx)
        if cand_graph_batch is None:
            loss_m2s = F.cross_entropy(logits_glob[:, :bsz].T, pos_idx)
            loss_contrastive = 0.5 * (loss_s2m + loss_m2s)
        else:
            loss_m2s = loss_s2m.detach()
            loss_contrastive = loss_s2m

        # Explicit Within-Formula Close-Isomer InfoNCE (`L_same_formula`):
        # Softmax strictly over [pos_i, hn_{i,1}, ..., hn_{i,K}] so formula counts CANNOT shortcut!
        loss_same_formula = logits.new_zeros(())
        if hn_cand_idx is not None and hn_valid is not None and hn_cand_idx.shape[1] > 0:
            hn_idx_d = hn_cand_idx.to(device=logits.device, dtype=torch.long)
            hn_val_d = hn_valid.to(device=logits.device, dtype=torch.bool)
            has_hn = hn_val_d.any(dim=1)  # (B,)
            if has_hn.any():
                sf_idx = torch.cat([pos_idx.unsqueeze(1), hn_idx_d.clamp(min=0)], dim=1)  # (B, 1 + K)
                sf_valid = torch.cat(
                    [torch.ones((bsz, 1), dtype=torch.bool, device=logits.device), hn_val_d], dim=1
                )
                sf_logits = torch.gather(logits, dim=1, index=sf_idx)
                sf_logits = sf_logits.masked_fill(~sf_valid, float("-inf"))
                sf_targets = torch.zeros(int(has_hn.sum().item()), dtype=torch.long, device=logits.device)
                loss_same_formula = F.cross_entropy(sf_logits[has_hn], sf_targets)

        loss_total = (
            float(w_contrastive) * loss_contrastive
            + float(w_same_formula) * loss_same_formula
            + float(w_fp) * loss_fp
        )
        return {
            "loss": loss_total,
            "loss_contrastive": loss_contrastive,
            "loss_same_formula": loss_same_formula,
            "loss_fp": loss_fp,
            "loss_s2m": loss_s2m,
            "loss_m2s": loss_m2s,
            "atom_tokens_pos": pos_atom_det,
            "atom_mask_pos": pos_mask_det,
            "mol_global_pos": pos_glob_det,
        }

    def module_groups(self) -> dict[str, nn.Module]:
        """Named module groups audited by `pipeline/model_health.py`."""
        return {
            "peak_embedder": self.spec_encoder.peak_embedder,
            "conditioner": self.spec_encoder.conditioner,
            "pair_bias": self.spec_encoder.pair_bias,
            "spec_transformer": self.spec_encoder.layers,
            "spec_proj": nn.ModuleList([self.spec_encoder.peak_proj, self.spec_encoder.global_proj, self.spec_encoder.peak_gate]),
            "fp_head": self.fp_head,
            "mol_graphormer": self.mol_encoder.graphormer,
            "mol_proj": nn.ModuleList([self.mol_encoder.atom_proj, self.mol_encoder.global_proj]),
            **({"sy_conditioner": self.spec_encoder.conditioner.sy_proj} if self.spec_encoder.conditioner.sy_proj is not None else {}),
            **({"view_quality_pooler": self.view_quality_pooler} if self.view_quality_pooler is not None else {}),
            **({"cross_view_fusion": self.cross_view_fusion} if self.cross_view_fusion is not None else {}),
            **({"rxn_pair_bias": self.cross_view_fusion.rxn_pair_mlp}
               if self.cross_view_fusion is not None and self.cross_view_fusion.rxn_pair_mlp is not None else {}),
        }

    def snapshot_init_weights(self) -> dict[str, dict[str, torch.Tensor]]:
        """Capture CPU float32 trainable-parameter snapshots per module group for `rel_l2` tracking."""
        snap: dict[str, dict[str, torch.Tensor]] = {}
        for gname, mod in self.module_groups().items():
            snap[gname] = {
                k: p.detach().cpu().float().clone()
                for k, p in mod.named_parameters()
                if p.requires_grad and p.is_floating_point()
            }
        return snap

    def build_health_record(
        self,
        init_snapshot: Mapping[str, Mapping[str, torch.Tensor]],
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build `.record.json` dict conforming to `pipeline/model_health.py`."""
        rel_l2: dict[str, float] = {}
        for gname, mod in self.module_groups().items():
            init_sd = init_snapshot.get(gname, {})
            cur_params = dict(mod.named_parameters())
            diff_sq = 0.0
            base_sq = 0.0
            for k, w0 in init_sd.items():
                if k not in cur_params:
                    continue
                w1 = cur_params[k].detach().cpu().float()
                diff_sq += float((w1 - w0).pow(2).sum().item())
                base_sq += float(w0.pow(2).sum().item())
            rel_l2[gname] = math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1e-12)

        sv = self.scorer.scalar_values()
        scalars: dict[str, dict[str, float | None]] = {
            "maxsim_scale": {
                "value": float(sv["scale"]),
                "min": float(self.scorer.min_scale),
                "max": float(self.scorer.max_scale),
            },
            "maxsim_alpha": {
                "value": float(sv["alpha"]),
                "min": 0.0,
                "max": 1.0,
            },
            "maxsim_gamma": {
                "value": float(sv["gamma"]),
                "min": 0.0,
                "max": float(self.scorer.max_gamma),
            },
            "ppm_beta": {
                "value": float(F.softplus(self.spec_encoder.peak_embedder.raw_ppm_beta).detach().item()),
                "min": 0.0,
                "max": None,
            },
        }
        if self.view_quality_pooler is not None:
            for nm in ("tau_fp", "tau_h2"):
                scalars[nm] = {"value": float(getattr(self.view_quality_pooler, nm).detach().item()), "min": TAU_MIN, "max": TAU_MAX}
        cond_norms = {
            "adduct_emb_l2": float(self.spec_encoder.conditioner.adduct_emb.weight.detach().float().norm().item()),
            "energy_emb_l2": float(self.spec_encoder.conditioner.energy_emb.weight.detach().float().norm().item()),
            "polarity_emb_l2": float(self.spec_encoder.conditioner.polarity_emb.weight.detach().float().norm().item()),
            "stepped_emb_l2": float(self.spec_encoder.conditioner.stepped_emb.weight.detach().float().norm().item()),
        }
        if self.spec_encoder.conditioner.sy_proj is not None:
            cond_norms["sy_proj_l2"] = math.sqrt(sum(float(p.detach().float().pow(2).sum()) for p in self.spec_encoder.conditioner.sy_proj.parameters()))
        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "rel_l2": rel_l2,
            "scalars": scalars,
            "conditioning_norms": cond_norms,
            "use_instrument_token": self.use_instrument_token,
            "strip_stereo": self.strip_stereo,
            "attention_mask_mode": self.cfg.attention_mask_mode,
            "fp_bits": self.cfg.fp_bits,
            "fp_layout": list(FP_LAYOUT),
            "tokenizer": self.tokenizer_cfg.to_dict(),
        }
        if self.cfg.use_sy_conditioning or self.cfg.use_view_quality_pooler or self.cfg.uses_joint_views:
            rec["expected_modules"] = sorted(self.module_groups())
            rec["expected_scalars"] = sorted(scalars)
        if self.cfg.uses_joint_views:
            rec["joint_views"] = {
                "use_cross_view_fusion": bool(self.cfg.use_cross_view_fusion),
                "cross_view_n_layers": int(self.cfg.cross_view_n_layers),
                "use_joint_maxsim": bool(self.cfg.use_joint_maxsim),
                "use_fused_fp_head": bool(self.cfg.use_fused_fp_head),
            }
            if self.cfg.use_rxn_pair_bias:
                rec["joint_views"]["use_rxn_pair_bias"] = True
                rec["joint_views"]["rxn_pair_hidden"] = int(self.cfg.rxn_pair_hidden)
        if extra:
            rec.update(dict(extra))
        return rec

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> Path:
        """Save checkpoint cleanly for `weights_only=True, strict=True` reload."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "config": self.cfg.to_dict(),
            "graphormer_args": dict(self.graphormer_args),
            "tokenizer_config": self.tokenizer_cfg.to_dict(),
            "fp_layout": list(FP_LAYOUT),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if metadata:
            payload["metadata"] = dict(metadata)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(p)
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple["SubformulaRankerModel", dict[str, Any]]:
        """Load checkpoint with strict `weights_only=True` and `strict=True`."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SubformulaRankerConfig.from_dict(ckpt["config"])
        gargs = ckpt.get("graphormer_args")
        tcfg = TokenizerConfig.from_dict(ckpt.get("tokenizer_config", {}))
        model = cls(cfg=cfg, graphormer_args=gargs, tokenizer_cfg=tcfg)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device)
        meta = dict(ckpt.get("metadata", {}))
        meta["schema_version"] = ckpt.get("schema_version", SCHEMA_VERSION)
        return model, meta


__all__ = [
    "ATTENTION_MASK_MODE",
    "ContinuousFourierMzEncoder",
    "FingerprintHead",
    "PairwiseNeutralLossBias",
    "PairwiseNeutralLossLayer",
    "SCHEMA_VERSION",
    "SpectrumConditioner",
    "SubformulaPeakEmbedder",
    "SubformulaRankerConfig",
    "SubformulaRankerModel",
    "SubformulaSpectrumEncoder",
    "score_candidates",
]
