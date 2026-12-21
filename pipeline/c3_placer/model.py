"""Neural novel-versus-in-database set model (`c3_placer_model/v1`).

Input: one padded batch of episodes. Each episode is the joint set {top-N in-database rivals} U {top-M generated
candidates} of one query. Output per episode:
  * `logits`  [B, 1 + L]: a listwise distribution over {null, candidates}; `null` means "the answer is not in the
    set". Head (i): within-set ranking, trained listwise (cross-entropy + a smooth reciprocal-rank surrogate).
  * `admit`   [B]: head (ii), the admission logit P(the answer is one of the generated candidates).

Architecture: masked numeric features -> candidate MLP (+ source embedding) -> FiLM by a query context vector
(numeric context + adduct and collision-energy embeddings) -> `n_layers` set self-attention blocks with
key padding -> a pooling cross-attention token. A linear skip on the positive-evidence z-scores carries
non-negative weights (softplus), so more spectral evidence can never lower a candidate's score through that path.

Every conditioning embedding starts at std 0.02 and has a trained fallback row: training token dropout (p = 0.1) maps
the adduct and the collision energy to `<unk>` (index 0) and a generated row's source to "other", so an unseen adduct,
a missing energy or a new generator source reads a trained row at inference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from pipeline.c3_placer import schema as S

MODEL_VERSION = "c3_placer_model/v2"  # v2: audit #157 (std 0.02 embeddings, no instrument token, token dropout)
EMB_INIT_STD = 0.02


@dataclass
class PlacerConfig:
    n_cand_features: int = len(S.CAND_FEATURES)
    n_query_features: int = len(S.QUERY_FEATURES)
    n_sources: int = len(S.SOURCES)
    n_adducts: int = len(S.ADDUCTS)
    n_instruments: int = len(S.INSTRUMENTS)
    n_ce: int = S.N_CE_BUCKETS
    d_model: int = 160
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 448
    dropout: float = 0.1
    token_dropout: float = 0.1  # training only: adduct / CE -> <unk> (0), generated source -> "other"
    mono_init: float = -0.5
    # Indices (into CAND_FEATURES) of the positive-evidence z-score features on the monotone skip path.
    monotone_idx: tuple[int, ...] = field(default_factory=lambda: tuple(
        S.CAND_FEATURES.index(f"z_{f}") for f in S.POSITIVE_EVIDENCE if f"z_{f}" in S.CAND_FEATURES))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["monotone_idx"] = list(self.monotone_idx)
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "PlacerConfig":
        d = dict(d)
        d["monotone_idx"] = tuple(d.get("monotone_idx", ()))
        return PlacerConfig(**d)


class FeatureScaler(nn.Module):
    """Fixed (fitted, not learned) per-feature centre and scale; masked entries stay 0."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return ((x - self.center) / self.scale).clamp(-8.0, 8.0) * m


class SetBlock(nn.Module):
    def __init__(self, d: int, h: int, ff: int, p: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        a = self.ln1(h)
        a, _ = self.att(a, a, a, key_padding_mask=pad, need_weights=False)
        h = h + self.drop(a)
        return h + self.drop(self.ff(self.ln2(h)))


class C3Placer(nn.Module):
    def __init__(self, cfg: PlacerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or PlacerConfig()
        d = cfg.d_model
        self.cand_scaler = FeatureScaler(cfg.n_cand_features)
        self.query_scaler = FeatureScaler(cfg.n_query_features)
        self.cand_in = nn.Sequential(nn.Linear(2 * cfg.n_cand_features, d), nn.GELU(), nn.Linear(d, d))
        self.source_emb = nn.Embedding(cfg.n_sources, d)
        self.query_in = nn.Sequential(nn.Linear(2 * cfg.n_query_features, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(cfg.n_adducts, d)
        # No instrument token: every development episode is timsTOF (W13 `use_instrument_token=False`, graveyard #66).
        self.ce_emb = nn.Embedding(cfg.n_ce, d)
        for emb in (self.source_emb, self.adduct_emb, self.ce_emb):
            nn.init.normal_(emb.weight, std=EMB_INIT_STD)
        self.film = nn.Linear(d, 2 * d)
        self.blocks = nn.ModuleList(SetBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.ln_out = nn.LayerNorm(d)
        self.pool_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool_att = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.score_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.null_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.admit_head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        n_mono = len(cfg.monotone_idx)
        self.register_buffer("mono_idx", torch.tensor(list(cfg.monotone_idx), dtype=torch.long))
        self.mono_raw = nn.Parameter(torch.full((max(n_mono, 1),), float(cfg.mono_init)))
        self.register_buffer("other_src", torch.tensor(S.SOURCES.index("other"), dtype=torch.long))

    # ------------------------------------------------------------------ forward
    def monotone_weights(self) -> torch.Tensor:
        """Non-negative weights of the positive-evidence skip path (softplus, always >= 0)."""
        return F.softplus(self.mono_raw)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cx, cm = batch["cand_x"], batch["cand_m"]
        valid = batch["cand_valid"]
        pad = ~valid
        xs = self.cand_scaler(cx, cm)
        src, add, ce = batch["cand_src"], batch["adduct"], batch["ce"]
        if self.training and self.cfg.token_dropout > 0:
            p = self.cfg.token_dropout
            add = torch.where(torch.rand(add.shape, device=add.device) < p, torch.zeros_like(add), add)
            ce = torch.where(torch.rand(ce.shape, device=ce.device) < p, torch.zeros_like(ce), ce)
            drop_src = (torch.rand(src.shape, device=src.device) < p) & batch["cand_novel"]
            src = torch.where(drop_src, self.other_src.expand_as(src), src)
        h = self.cand_in(torch.cat([xs, cm], -1)) + self.source_emb(src)
        q = self.query_in(torch.cat([self.query_scaler(batch["query_x"], batch["query_m"]), batch["query_m"]], -1))
        q = q + self.adduct_emb(add) + self.ce_emb(ce)
        g, b = self.film(q).chunk(2, -1)
        h = h * (1.0 + torch.tanh(g)[:, None, :]) + b[:, None, :]
        # An all-padding row would make attention undefined: keep slot 0 attendable (it is masked out of the loss).
        safe_pad = pad.clone()
        safe_pad[:, 0] = False
        for blk in self.blocks:
            h = blk(h, safe_pad)
        h = self.ln_out(h)
        tok = self.pool_token.expand(h.shape[0], -1, -1) + q[:, None, :]
        pooled, _ = self.pool_att(tok, h, h, key_padding_mask=safe_pad, need_weights=False)
        pooled = pooled[:, 0]
        s = self.score_head(torch.cat([h, pooled[:, None, :].expand_as(h)], -1)).squeeze(-1)
        if len(self.cfg.monotone_idx):
            z = xs.index_select(-1, self.mono_idx)
            s = s + (z * self.monotone_weights()).sum(-1)
        s = s.masked_fill(pad, -1e4)
        null = self.null_head(pooled).squeeze(-1)
        is_novel = batch["cand_novel"] & valid
        nov_w = is_novel.float() * torch.softmax(s.masked_fill(~is_novel, -1e4), -1)
        best_novel = (nov_w[..., None] * h).sum(1)
        kn = (~batch["cand_novel"]) & valid
        kn_w = kn.float() * torch.softmax(s.masked_fill(~kn, -1e4), -1)
        best_known = (kn_w[..., None] * h).sum(1)
        admit = self.admit_head(torch.cat([pooled, best_novel, best_known], -1)).squeeze(-1)
        return {"logits": torch.cat([null[:, None], s], -1), "admit": admit}


# ---------------------------------------------------------------------- losses


def listwise_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over {null, candidates}; target 0 = answer not in the set, j >= 1 = candidate j - 1."""
    return F.cross_entropy(logits, target)


def smooth_rr_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """1 - 1 / smooth_rank(answer) over episodes whose answer is in the set (null excluded from the ranking).

    smooth_rank = 1 + sum_{j != t} sigmoid((s_j - s_t) / tau): a differentiable surrogate of the exact MRR term."""
    has = target > 0
    if not bool(has.any()):
        return logits.sum() * 0.0
    s = logits[has, 1:]
    v = valid[has]
    t = target[has] - 1
    st = s.gather(1, t[:, None])
    diff = torch.sigmoid((s - st) / tau) * v.float()
    diff = diff.scatter(1, t[:, None], 0.0)
    rank = 1.0 + diff.sum(1)
    return (1.0 - 1.0 / rank).mean()


def admission_loss(admit: torch.Tensor, y: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
    pw = torch.tensor(float(pos_weight), device=admit.device)
    return F.binary_cross_entropy_with_logits(admit, y.float(), pos_weight=pw)


def total_loss(out: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor], *, w_rr: float = 1.0,
               w_admit: float = 0.5, pos_weight: float = 1.0) -> dict[str, torch.Tensor]:
    ce = listwise_loss(out["logits"], batch["target"])
    rr = smooth_rr_loss(out["logits"], batch["target"], batch["cand_valid"])
    ad = admission_loss(out["admit"], batch["truth_novel"], pos_weight)
    return {"loss": ce + w_rr * rr + w_admit * ad, "ce": ce, "rr": rr, "admit": ad}


# ---------------------------------------------------------------------- health record


CONDITIONING = ("adduct_emb", "ce_emb", "source_emb")
ADAPTING_MODULES = ("cand_in", "source_emb", "query_in", "adduct_emb", "ce_emb", "film", "blocks",
                    "pool_att", "score_head", "null_head", "admit_head")


def module_params(model: C3Placer) -> dict[str, torch.Tensor]:
    out = {}
    for name in ADAPTING_MODULES:
        mod = getattr(model, name)
        out[name] = torch.cat([p.detach().flatten().float().cpu() for p in mod.parameters()]).clone()
    # clone(): a single parameter's flatten() is a view of the live tensor, so an init snapshot would move with it.
    out["pool_token"] = model.pool_token.detach().flatten().float().cpu().clone()
    out["mono_raw"] = model.mono_raw.detach().flatten().float().cpu().clone()
    return out


def health_record(model: C3Placer, init: Mapping[str, torch.Tensor], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`model_health.py` record: per-module relative L2 movement, conditioning norms, monotone weights."""
    fin = module_params(model)
    rel = {}
    for k, v0 in init.items():
        n0 = float(v0.norm())
        rel[k] = float((fin[k] - v0).norm()) / max(n0, 1e-12)
    cond = {f"{n}_l2": float(getattr(model, n).weight.detach().norm()) for n in CONDITIONING}
    mono = model.monotone_weights().detach().cpu().tolist()
    rec = {"model_version": MODEL_VERSION, "rel_l2": rel, "scalars": {}, "expected_modules": sorted(rel),
           "conditioning_norms": cond, "monotone_weights": dict(zip(
               [S.CAND_FEATURES[i] for i in model.cfg.monotone_idx], mono)),
           "n_params": int(sum(p.numel() for p in model.parameters())), "config": model.cfg.to_dict()}
    if extra:
        rec.update(extra)
    return rec


def save_checkpoint(path, model: C3Placer, meta: Mapping[str, Any]) -> None:
    torch.save({"model_version": MODEL_VERSION, "config": model.cfg.to_dict(), "state_dict": model.state_dict(),
                "meta": dict(meta)}, path)


def load_checkpoint(path, map_location: str = "cpu") -> tuple[C3Placer, dict[str, Any]]:
    ck = torch.load(path, map_location=map_location, weights_only=True)
    if ck.get("model_version") != MODEL_VERSION:
        raise ValueError(f"checkpoint version {ck.get('model_version')!r} != {MODEL_VERSION}")
    model = C3Placer(PlacerConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, dict(ck.get("meta", {}))
