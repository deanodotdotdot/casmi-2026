"""AnaCross: physics-guided neural cross-spectrum comparator over each candidate's measured structural relatives.

Per slate b with candidates k = 1..K and, per candidate, up to M relatives m with a measured spectrum:

  1. Shared peak-token spectrum encoder (query and relative spectra; d = 256, pre-LN transformer): peak tokens from
     multi-scale Fourier features of m/z and of (precursor - m/z) plus intensity; one conditioning token from the
     adduct, polarity and collision-energy embeddings (each with an unknown row) and the precursor. No instrument
     token (`use_instrument_token=False`). The unique relative spectra of a batch are encoded once.
  2. CrossSpecBlock (2 layers): the query peak tokens of every (query, relative) pair attend to the relative's peak
     tokens with a per-head additive bias computed from the pairwise mass physics (physics.bias_features: direct and
     dM-shifted Gaussian kernels, intensity products, asinh and Fourier of the m/z difference). A learned null key keeps
     every attention row defined. Pooled by intensity-weighted mean and max over the query peaks.
  3. Pair vector: MLP of [pooled cross representation, analytical physics vector (physics.physics_vector), stereo-free
     edit features, relative conditioning token, query conditioning token].
  4. Relative-set aggregator: multi-head attention pooling over the candidate's valid relatives; a learned empty vector
     when the candidate has none (exactly, independent of everything else).
  5. Comparative slate transformer (2 layers, no positional encoding: permutation equivariant; candidates arrive in a
     canonical structure-key order) -> scalar head / tau, tau = tau_min + (tau_max - tau_min) sigmoid(raw).
  6. Blind twin: the same network with every query peak removed (the conditioning token kept, the cross representation
     and the peak-derived physics entries exactly 0). z = real - blind, zero-meaned over the valid candidates, and
     exactly 0 for a query without peaks.

`forward(batch, queries=("q",))` returns {prefix: {"real", "blind", "z"}} for each query prefix in the batch ("q" the
own spectrum, "d" the donor spectrum of the donor-null loss); the relative spectra are encoded once for all prefixes.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import physics as PH

MODEL_FORMAT = "orth_anacross_model/v1"


@dataclass
class AnaCrossConfig:
    d: int = 256
    n_heads: int = 8
    enc_layers: int = 4
    cross_layers: int = 2
    cross_ffn_mult: int = 2
    slate_layers: int = 2
    ffn_mult: int = 4
    agg_heads: int = 4
    n_fourier: int = 16
    dropout: float = 0.1
    tau_min: float = 0.05
    tau_max: float = 5.0
    tau_init: float = 1.0
    cond_init_std: float = 0.05
    n_edit: int = C.N_EDIT
    n_phys: int = PH.N_PHYS
    use_instrument_token: bool = False
    strip_stereo: bool = True

    def __post_init__(self) -> None:
        if self.use_instrument_token:
            raise ValueError("AnaCross forbids use_instrument_token=True (graveyard #66)")
        if not self.strip_stereo:
            raise ValueError("AnaCross is stereo-free by construction (strip_stereo=True)")
        if self.d % self.n_heads or self.d % self.agg_heads:
            raise ValueError("d must be divisible by n_heads and agg_heads")
        if not (self.tau_min < self.tau_init < self.tau_max):
            raise ValueError("tau_init must lie strictly inside (tau_min, tau_max)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AnaCrossConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def fourier(x: torch.Tensor, n: int, lo: float = 0.05, hi: float = 2000.0) -> torch.Tensor:
    """[..., 2n] sin/cos of x at n wavelengths geometrically spaced in [lo, hi] Da."""
    lam = torch.exp(torch.linspace(math.log(lo), math.log(hi), n, device=x.device, dtype=torch.float32))
    a = x.float()[..., None] * (2 * math.pi / lam)
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class SpectrumEncoder(nn.Module):
    def __init__(self, cfg: AnaCrossConfig) -> None:
        super().__init__()
        d = cfg.d
        self.n_fourier = cfg.n_fourier
        self.peak_in = nn.Sequential(nn.Linear(4 * cfg.n_fourier + 2, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(len(C.ADDUCTS), d)
        self.polarity_emb = nn.Embedding(len(C.POLARITIES), d)
        self.ce_kind_emb = nn.Embedding(len(C.CE_KINDS), d)
        for e in (self.adduct_emb, self.polarity_emb, self.ce_kind_emb):
            nn.init.normal_(e.weight, std=cfg.cond_init_std)
        self.ce_val = nn.Linear(1, d)
        self.prec_in = nn.Linear(2 * cfg.n_fourier, d)
        self.cls = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ffn_mult * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, cfg.enc_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, mz: torch.Tensor, inten: torch.Tensor, mask: torch.Tensor, prec: torch.Tensor,
                adduct: torch.Tensor, pol: torch.Tensor, ce_kind: torch.Tensor, ce_val: torch.Tensor,
                ce_known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(peak tokens [B, P, d], conditioning token [B, d])."""
        it = inten.float()
        x = torch.cat([fourier(mz, self.n_fourier), fourier(prec.float()[:, None] - mz.float(), self.n_fourier),
                       it[..., None], torch.log(torch.clamp(it, min=1e-4))[..., None] / 4.0], -1)
        tok = self.peak_in(x)
        cev = torch.where(ce_known, ce_val.float() / 100.0, torch.zeros_like(ce_val, dtype=torch.float32))
        cls = (self.cls + self.adduct_emb(adduct) + self.polarity_emb(pol) + self.ce_kind_emb(ce_kind)
               + self.ce_val(cev[:, None]) + self.prec_in(fourier(prec, self.n_fourier) * (prec > 0).float()[:, None]))
        h = torch.cat([cls[:, None, :], tok], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        h = self.norm(self.layers(h, src_key_padding_mask=pad))
        return h[:, 1:], h[:, 0]


class CrossSpecLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.h = n_heads
        self.dh = d // n_heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d) for _ in range(4))
        self.null_k = nn.Parameter(torch.zeros(d))
        self.null_v = nn.Parameter(torch.zeros(d))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, r: torch.Tensor, bias: torch.Tensor, r_mask: torch.Tensor) -> torch.Tensor:
        """x [N, Pq, d] query tokens; r [N, Pr, d] relative tokens; bias [N, H, Pq, Pr]; r_mask [N, Pr]."""
        N, Pq, d = x.shape
        q = self.wq(self.nq(x)).view(N, Pq, self.h, self.dh).transpose(1, 2)
        rn = self.nk(r)
        k = torch.cat([self.null_k.expand(N, 1, d), self.wk(rn)], 1)
        v = torch.cat([self.null_v.expand(N, 1, d), self.wv(rn)], 1)
        k = k.view(N, -1, self.h, self.dh).transpose(1, 2)
        v = v.view(N, -1, self.h, self.dh).transpose(1, 2)
        neg = torch.finfo(q.dtype).min
        m = torch.cat([torch.ones_like(r_mask[:, :1]), r_mask], 1)  # [N, 1 + Pr]
        b = torch.cat([torch.zeros_like(bias[..., :1]), bias], -1).to(q.dtype)
        b = b.masked_fill(~m[:, None, None, :], neg)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=b)
        x = x + self.drop(self.wo(a.transpose(1, 2).reshape(N, Pq, d)))
        return x + self.drop(self.ff(x))


class AnaCross(nn.Module):
    def __init__(self, cfg: AnaCrossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.enc = SpectrumEncoder(cfg)
        self.q_proj = nn.Linear(d, d)
        self.r_proj = nn.Linear(d, d)
        self.bias = nn.Linear(PH.N_BIAS, cfg.n_heads * cfg.cross_layers)
        self.cross = nn.ModuleList(CrossSpecLayer(d, cfg.n_heads, cfg.cross_ffn_mult, cfg.dropout)
                                   for _ in range(cfg.cross_layers))
        self.pool = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d))
        self.phys_in = nn.Linear(cfg.n_phys, d)
        self.edit_in = nn.Linear(cfg.n_edit, d)
        self.pair_mlp = nn.Sequential(nn.LayerNorm(5 * d), nn.Linear(5 * d, d), nn.GELU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(d, d))
        self.agg_score = nn.Linear(d, cfg.agg_heads)
        self.agg_out = nn.Linear(d, d)
        self.count_in = nn.Linear(1, d)
        self.empty = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.ffn_mult * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.slate = nn.TransformerEncoder(layer, cfg.slate_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        p = (cfg.tau_init - cfg.tau_min) / (cfg.tau_max - cfg.tau_min)
        self.tau_raw = nn.Parameter(torch.tensor(math.log(p / (1 - p))))

    @property
    def tau(self) -> torch.Tensor:
        return self.cfg.tau_min + (self.cfg.tau_max - self.cfg.tau_min) * torch.sigmoid(self.tau_raw)

    # ------------------------------------------------------------------ pieces

    def _encode(self, b: Mapping[str, torch.Tensor], p: str, no_peaks: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mask = b[f"{p}_mask"]
        if no_peaks:
            mask = torch.zeros_like(mask)
        return self.enc(b[f"{p}_mz"], b[f"{p}_int"], mask, b[f"{p}_prec"], b[f"{p}_adduct"], b[f"{p}_pol"],
                        b[f"{p}_ce_kind"], b[f"{p}_ce_val"], b[f"{p}_ce_known"])

    def _pairs(self, b: Mapping[str, torch.Tensor], p: str, q_tok: torch.Tensor | None, q_cls: torch.Tensor,
               r_tok: torch.Tensor, r_cls: torch.Tensor, idx: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Pair vectors [n_pairs, d] for the valid (b, k, m) slots `idx`; q_tok None = the blind pass."""
        bi, ki, mi = idx
        if len(bi) == 0:  # no candidate of the batch has a relative: _aggregate supplies the learned empty vector
            return torch.zeros(0, self.cfg.d, device=q_cls.device, dtype=q_cls.dtype)
        u = b["pair_u"][bi, ki, mi]
        dm = b["pair_dm"][bi, ki, mi]
        edit = b["pair_edit"][bi, ki, mi]
        qp, rp = b[f"{p}_pol"][bi], b["r_pol"][u]
        qa, ra = b[f"{p}_adduct"][bi], b["r_adduct"][u]
        same_pol = (qp == rp) & (qp > 0)
        same_add = (qa == ra) & (qa > 0)
        n = len(bi)
        d = self.cfg.d
        if q_tok is None:
            pooled = torch.zeros(n, d, device=r_cls.device, dtype=r_cls.dtype)
            phys = torch.zeros(n, self.cfg.n_phys, device=r_cls.device)
            phys[:, -2] = same_pol.float()
            phys[:, -1] = same_add.float()
        else:
            q_mz, q_int, q_mask = b[f"{p}_mz"][bi], b[f"{p}_int"][bi], b[f"{p}_mask"][bi]
            r_mz, r_int, r_mask = b["r_mz"][u], b["r_int"][u], b["r_mask"][u]
            phys = PH.physics_vector(q_mz, q_int, q_mask, b[f"{p}_prec"][bi], r_mz, r_int, r_mask, b["r_prec"][u], dm,
                                     same_pol, same_add)
            with torch.no_grad():
                bf = PH.bias_features(q_mz, q_int, r_mz, r_int, dm)
            bias = self.bias(bf.to(self.bias.weight.dtype))  # [n, Pq, Pr, H * L]
            H = self.cfg.n_heads
            bias = bias.view(*bias.shape[:3], self.cfg.cross_layers, H).permute(3, 0, 4, 1, 2)  # [L, n, H, Pq, Pr]
            x = self.q_proj(q_tok[bi])
            r = self.r_proj(r_tok[u])
            for li, layer in enumerate(self.cross):
                x = layer(x, r, bias[li], r_mask)
            w = torch.where(q_mask, q_int.float(), torch.zeros_like(q_int, dtype=torch.float32))
            w = w / torch.clamp(w.sum(1, keepdim=True), min=1e-12)
            mean = (x.float() * w[..., None]).sum(1)
            mx = x.float().masked_fill(~q_mask[..., None], -1e4).max(1).values
            has = q_mask.any(1)
            pooled = self.pool(torch.cat([mean, mx], -1).to(x.dtype))
            pooled = torch.where(has[:, None], pooled, torch.zeros_like(pooled))
        z = torch.cat([pooled, self.phys_in(phys.to(pooled.dtype)), self.edit_in(edit.to(pooled.dtype)),
                       r_cls[u].to(pooled.dtype), q_cls[bi].to(pooled.dtype)], -1)
        return self.pair_mlp(z)

    def _aggregate(self, b: Mapping[str, torch.Tensor], v: torch.Tensor, idx: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Candidate vectors [B, K, d]: attention pooling of the pair vectors over each candidate's valid relatives; the
        learned empty vector for a candidate without relatives."""
        pm = b["pair_mask"]
        B, K, M = pm.shape
        d = self.cfg.d
        H = self.cfg.agg_heads
        full = torch.zeros(B, K, M, d, device=v.device, dtype=v.dtype)
        full[idx] = v
        logit = self.agg_score(full).float().masked_fill(~pm[..., None], float("-inf"))  # [B, K, M, H]
        has = pm.any(-1)  # [B, K]
        att = torch.softmax(torch.where(has[..., None, None], logit, torch.zeros_like(logit)), dim=2)
        att = torch.where(pm[..., None], att, torch.zeros_like(att))
        vh = full.view(B, K, M, H, d // H)
        pooled = (att[..., None].to(vh.dtype) * vh).sum(2).reshape(B, K, d)
        cnt = pm.float().sum(-1, keepdim=True)
        c = self.agg_out(pooled) + self.count_in(torch.log1p(cnt).to(pooled.dtype))
        return torch.where(has[..., None], c, self.empty.to(c.dtype).expand_as(c))

    def slate_logits(self, c: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        """Comparative slate transformer + head: [B, K] logits / tau (0 at padding)."""
        h = self.slate(c, src_key_padding_mask=~cm)
        s = self.head(h).squeeze(-1).float() / self.tau
        return s.masked_fill(~cm, 0.0)

    def encode_relatives(self, b: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.enc(b["r_mz"], b["r_int"], b["r_mask"], b["r_prec"], b["r_adduct"], b["r_pol"], b["r_ce_kind"],
                        b["r_ce_val"], b["r_ce_known"])

    def cand_vectors(self, b: Mapping[str, torch.Tensor], p: str = "q",
                     r_enc: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(real, blind) candidate vectors [B, K, d] under query prefix p. They depend on the query and the candidate's
        own relatives only (not on the other slate members), so a scorer may compute them once per (spectrum,
        candidate) and reuse them in every slate."""
        idx = tuple(t for t in torch.nonzero(b["pair_mask"], as_tuple=True))
        r_tok, r_cls = r_enc if r_enc is not None else self.encode_relatives(b)
        q_tok, q_cls = self._encode(b, p)
        _, q_cls_blind = self._encode(b, p, no_peaks=True)
        c_real = self._aggregate(b, self._pairs(b, p, q_tok, q_cls, r_tok, r_cls, idx), idx)
        c_blind = self._aggregate(b, self._pairs(b, p, None, q_cls_blind, r_tok, r_cls, idx), idx)
        return c_real, c_blind

    @staticmethod
    def comparative(real: torch.Tensor, blind: torch.Tensor, has_peaks: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        """z = real - blind, zero-meaned over the valid candidates; exactly 0 for a query without peaks; -inf at
        padding."""
        ok = has_peaks[:, None] & cm
        z = torch.where(ok, real - blind, torch.zeros_like(real))
        n = cm.float().sum(1, keepdim=True).clamp(min=1.0)
        z = z - (z * cm.float()).sum(1, keepdim=True) / n
        z = torch.where(ok, z, torch.zeros_like(z))
        return torch.where(cm, z, torch.full_like(z, float("-inf")))

    # ------------------------------------------------------------------ forward

    def forward(self, b: Mapping[str, torch.Tensor], queries: tuple[str, ...] = ("q",)) -> Any:
        r_enc = self.encode_relatives(b)
        cm = b["cand_mask"]
        ninf = torch.tensor(float("-inf"), device=cm.device)
        out = {}
        for p in queries:
            c_real, c_blind = self.cand_vectors(b, p, r_enc)
            real = self.slate_logits(c_real, cm)
            blind = self.slate_logits(c_blind, cm)
            z = self.comparative(real, blind, b[f"{p}_mask"].any(1), cm)
            out[p] = {"real": torch.where(cm, real, ninf), "blind": torch.where(cm, blind, ninf), "z": z}
        return out if len(queries) > 1 else out[queries[0]]

    # ------------------------------------------------------------------ health

    def module_groups(self) -> dict[str, list[str]]:
        groups = {"spec_encoder": "enc.layers", "peak_in": "enc.peak_in", "cond_embeddings": "enc.adduct_emb|enc.polarity_emb|enc.ce_kind_emb",
                  "cross_attention": "cross", "physics_bias": "bias", "pair_mlp": "pair_mlp|phys_in|edit_in|pool|q_proj|r_proj",
                  "aggregator": "agg_score|agg_out|count_in", "slate_transformer": "slate", "head": "head"}
        names = [n for n, _ in self.named_parameters()]
        out = {}
        for g, pat in groups.items():
            pre = pat.split("|")
            out[g] = [n for n in names if any(n == x or n.startswith(x + ".") for x in pre)]
        return out

    def scalars(self) -> dict[str, dict[str, float]]:
        return {"tau": {"value": float(self.tau.detach()), "min": self.cfg.tau_min, "max": self.cfg.tau_max}}

    @torch.no_grad()
    def conditioning_norms(self) -> dict[str, float]:
        e = self.enc
        return {"adduct_emb": float(e.adduct_emb.weight.norm()), "polarity_emb": float(e.polarity_emb.weight.norm()),
                "ce_kind_emb": float(e.ce_kind_emb.weight.norm()), "unknown_adduct_row": float(e.adduct_emb.weight[0].norm()),
                "unknown_polarity_row": float(e.polarity_emb.weight[0].norm()),
                "missing_ce_row": float(e.ce_kind_emb.weight[0].norm()), "ce_val": float(e.ce_val.weight.norm())}


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in model.named_parameters()}


def health_record(model: AnaCross, init: Mapping[str, torch.Tensor], **extra: Any) -> dict[str, Any]:
    """`model_health.py` record: rel_l2 per module group, the bounded scalar tau, conditioning embedding norms."""
    cur = snapshot(model)
    rel = {}
    for g, names in model.module_groups().items():
        num = math.sqrt(sum(float((cur[n] - init[n]).pow(2).sum()) for n in names))
        den = math.sqrt(sum(float(init[n].pow(2).sum()) for n in names))
        rel[g] = num / max(den, 1e-12)
    rows = {}
    for n in ("enc.adduct_emb", "enc.polarity_emb", "enc.ce_kind_emb"):
        w0, w1 = init[f"{n}.weight"], cur[f"{n}.weight"]
        rows[n] = [float(x) for x in (w1 - w0).norm(dim=1) / w0.norm(dim=1).clamp(min=1e-12)]
    return {"rel_l2": rel, "scalars": model.scalars(), "conditioning_norms": model.conditioning_norms(),
            "conditioning_row_rel_l2": rows, "use_instrument_token": model.cfg.use_instrument_token,
            "config": model.cfg.to_dict(), "model_format": MODEL_FORMAT,
            "n_params": int(sum(p.numel() for p in model.parameters())), **extra}
