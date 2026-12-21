"""Big 1D v3 DenovoTransformer architecture + formula/grammar constraints (inference-only clean port)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.big1d_lift import features as FT
from pipeline.big1d_lift import tokenizer as T

N_SEGMENTS = 5
N_HEAVY = len(T.HEAVY)
MAX_REM = 127
MAX_DEPTH = 7
MAX_RINGS = 7
AUX_FP_BIAS_INIT = -3.5
HEAVY_COLS = [T.ELEMENTS.index(e) for e in T.HEAVY]


@dataclass
class DenovoConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    n_enc: int = 8
    n_dec: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 210
    n_fourier: int = 48
    fp_bits: int = 2048
    n_maccs: int = FT.N_MACCS
    n_counts: int = FT.N_COUNTS
    grad_checkpointing: bool = False
    use_multiview: bool = False
    max_views: int = FT.MAX_VIEWS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fourier(x: torch.Tensor, n: int, lo: float = 0.01, hi: float = 2000.0) -> torch.Tensor:
    wl = torch.exp(torch.linspace(math.log(lo), math.log(hi), n, device=x.device, dtype=torch.float32))
    a = x.float().unsqueeze(-1) * (2 * math.pi / wl)
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class Attention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float, cross: bool = False):
        super().__init__()
        self.h, self.dh, self.cross, self.p = h, d // h, cross, dropout
        if cross:
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
        else:
            self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def memory_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(mem).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward(self, x, mem=None, mask=None, causal=False, cache=None, mem_kv=None):
        B, L, D = x.shape
        p = self.p if self.training else 0.0
        if self.cross:
            q = self._split(self.q(x))
            k, v = mem_kv if mem_kv is not None else self.memory_kv(mem)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        else:
            q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, dim=-1))
            if cache is not None:
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(B, L, D))


class EncLayer(nn.Module):
    def __init__(self, c: DenovoConfig):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.att = Attention(c.d_model, c.n_heads, c.dropout)
        self.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(c.d_ff, c.d_model))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.att(self.n1(x), mask=mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecLayer(nn.Module):
    def __init__(self, c: DenovoConfig):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.self_att = Attention(c.d_model, c.n_heads, c.dropout)
        self.cross_att = Attention(c.d_model, c.n_heads, c.dropout, cross=True)
        self.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(c.d_ff, c.d_model))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mem, mem_mask, cache=None, mem_kv=None):
        x = x + self.drop(self.self_att(self.n1(x), causal=cache is None, cache=cache))
        x = x + self.drop(self.cross_att(self.n2(x), mem=mem, mask=mem_mask, mem_kv=mem_kv))
        return x + self.drop(self.ff(self.n3(x)))


class PeakEncoder(nn.Module):
    def __init__(self, c: DenovoConfig):
        super().__init__()
        nf = c.n_fourier
        self.mlp = nn.Sequential(nn.Linear(4 * nf + 2, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model))
        self.nf = nf

    def forward(self, mz, it, prec):
        nl = ((prec if prec.dim() == mz.dim() else prec.unsqueeze(-1)) - mz).clamp(min=0.0)
        it = it.clamp(min=0.0)
        f = torch.cat(
            [
                fourier(mz, self.nf),
                fourier(nl, self.nf),
                it.sqrt().unsqueeze(-1),
                (torch.log(it.clamp(min=1e-4)) / 9.21 + 1.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.mlp(f)


class DenovoTransformer(nn.Module):
    def __init__(self, c: DenovoConfig):
        super().__init__()
        self.cfg = c
        d = c.d_model
        self.tok_emb = nn.Embedding(c.vocab_size, d, padding_idx=T.PAD)
        self.pos_emb = nn.Embedding(c.max_len, d)
        self.seg_emb = nn.Embedding(N_SEGMENTS, d)
        self.cls_emb = nn.Embedding(1, d)
        self.elem_emb = nn.Embedding(len(T.ELEMENTS), d)
        self.count_emb = nn.Embedding(FT.MAX_COUNT + 1, d)
        self.scalar_proj = nn.Sequential(nn.Linear(3 * 2 * 8, d), nn.GELU(), nn.Linear(d, d))
        self.peak_enc = PeakEncoder(c)
        self.rank_emb = nn.Embedding(FT.MAX_PEAKS, d)
        self.adduct_emb = nn.Embedding(len(FT.ADDUCT_VOCAB), d)
        self.pol_emb = nn.Embedding(3, d)
        self.ce_emb = nn.Embedding(FT.N_CE_BUCKETS, d)
        self.sim_emb = nn.Embedding(len(FT.SIM_FLAGS), d)
        self.prec_proj = nn.Linear(2 * 16, d)
        self.rem_emb = nn.Embedding(N_HEAVY * (MAX_REM + 1), d)
        self.branch_emb = nn.Embedding(MAX_DEPTH + 1, d)
        self.ring_emb = nn.Embedding(MAX_RINGS + 1, d)
        self.encoder = nn.ModuleList([EncLayer(c) for _ in range(c.n_enc)])
        self.enc_norm = nn.LayerNorm(d)
        self.decoder = nn.ModuleList([DecLayer(c) for _ in range(c.n_dec)])
        self.dec_norm = nn.LayerNorm(d)
        self.aux_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, c.fp_bits + c.n_maccs + c.n_counts),
        )
        self.drop = nn.Dropout(c.dropout)
        if c.use_multiview:
            self.view_emb = nn.Embedding(c.max_views, d)
        self.register_buffer("rem_offset", torch.arange(N_HEAVY, dtype=torch.long) * (MAX_REM + 1), persistent=False)

    def encode(self, b: dict[str, torch.Tensor], spectrum_blind: bool = False):
        B = b["f_target"].shape[0]
        dev = b["f_target"].device
        cls = self.cls_emb.weight.unsqueeze(0).expand(B, 1, -1) + self.seg_emb.weight[0]
        el = self.elem_emb.weight.unsqueeze(0).expand(B, -1, -1)
        form = el + self.count_emb(b["f_target"].clamp(0, FT.MAX_COUNT)) + self.seg_emb.weight[1]
        sc = self.scalar_proj(fourier(b["scalars"], 8, lo=0.05, hi=20.0).flatten(1)).unsqueeze(1) + self.seg_emb.weight[2]
        present = b["present"]
        if spectrum_blind:
            present = torch.zeros_like(present)
        ones = torch.ones(B, 1 + form.shape[1] + 1, dtype=torch.bool, device=dev)
        if self.cfg.use_multiview:
            a, p, ce, _ins, _src, sim = b["vmeta"].unbind(-1)
            nv = b["vmeta"].shape[1]
            vidx = torch.arange(nv, device=dev).clamp(max=self.cfg.max_views - 1)
            meta = (
                self.adduct_emb(a)
                + self.pol_emb(p)
                + self.ce_emb(ce)
                + self.sim_emb(sim)
                + self.prec_proj(fourier(b["vprec"], 16, lo=0.1, hi=2000.0))
                + self.seg_emb.weight[3]
                + self.view_emb(vidx).unsqueeze(0)
            )
            pk = (
                self.peak_enc(b["mz"], b["it"], b["pprec"])
                + self.rank_emb(b["rank"].clamp(0, FT.MAX_PEAKS - 1))
                + self.seg_emb.weight[4]
                + self.view_emb(b["pview"].clamp(0, self.cfg.max_views - 1))
            )
            x = torch.cat([cls, form, sc, meta, pk], dim=1)
            mask = torch.cat([ones, b["vmask"] & present.unsqueeze(1), b["peak_mask"] & present.unsqueeze(1)], dim=1)
        else:
            a, p, ce, _ins, _src, sim = b["meta"].unbind(-1)
            meta = (
                self.adduct_emb(a)
                + self.pol_emb(p)
                + self.ce_emb(ce)
                + self.sim_emb(sim)
                + self.prec_proj(fourier(b["prec"], 16, lo=0.1, hi=2000.0))
                + self.seg_emb.weight[3]
            )
            pk = (
                self.peak_enc(b["mz"], b["it"], b["prec"])
                + self.rank_emb(b["rank"].clamp(0, FT.MAX_PEAKS - 1))
                + self.seg_emb.weight[4]
            )
            x = torch.cat([cls, form, sc, meta.unsqueeze(1), pk], dim=1)
            mask = torch.cat([ones, present.unsqueeze(1), b["peak_mask"] & present.unsqueeze(1)], dim=1)
        x = self.drop(x)
        amask = mask[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, amask)
        x = self.enc_norm(x)
        return x, amask, x[:, 0]

    def budget_embedding(self, rem: torch.Tensor, depth: torch.Tensor, rings: torch.Tensor) -> torch.Tensor:
        idx = rem.clamp(0, MAX_REM).long() + self.rem_offset
        return (
            self.rem_emb(idx).sum(-2)
            + self.branch_emb(depth.clamp(0, MAX_DEPTH).long())
            + self.ring_emb(rings.clamp(0, MAX_RINGS).long())
        )

    def _embed_inputs(self, ids, rem, depth, rings, start: int = 0):
        L = ids.shape[1]
        pos = torch.arange(start, start + L, device=ids.device).clamp(max=self.cfg.max_len - 1)
        return self.tok_emb(ids) + self.pos_emb(pos).unsqueeze(0) + self.budget_embedding(rem, depth, rings)

    def logits(self, h):
        return F.linear(self.dec_norm(h), self.tok_emb.weight)


def constraint_tensors(vocab: T.Vocab, device) -> dict[str, Any]:
    digits = np.flatnonzero(vocab.ring_digit)
    banned = np.zeros(len(vocab), bool)
    banned[[T.PAD, T.BOS, T.UNK]] = True
    banned |= vocab.other_element
    dangling = np.asarray([t in ("=", "#", "-", ":", "/", "\\", "(", ".", "~", T.SPECIALS[T.BOS]) for t in vocab.itos])
    bond = np.asarray([t in ("=", "#", "-", ":", "/", "\\", "~") for t in vocab.itos])
    atom = vocab.heavy.sum(1) > 0
    digit = np.asarray(vocab.ring_digit, bool)
    opn = np.asarray(vocab.open_branch, bool)
    cls = np.asarray(vocab.close_branch, bool)
    after_digit = atom | digit | bond
    after_open = atom | digit | cls
    after_close = atom | digit | cls
    after_bond = atom | digit | opn | cls
    return {
        "bond": torch.as_tensor(bond, device=device),
        "atom": torch.as_tensor(atom, device=device),
        "is_digit": torch.as_tensor(digit, device=device),
        "after_digit": torch.as_tensor(after_digit, device=device),
        "after_open": torch.as_tensor(after_open, device=device),
        "after_close": torch.as_tensor(after_close, device=device),
        "after_bond": torch.as_tensor(after_bond, device=device),
        "heavy": torch.as_tensor(vocab.heavy.astype(np.int64), device=device),
        "banned": torch.as_tensor(banned, device=device),
        "open": torch.as_tensor(vocab.open_branch, device=device),
        "close": torch.as_tensor(vocab.close_branch, device=device),
        "digit_col": torch.as_tensor(np.where(vocab.ring_digit, np.cumsum(vocab.ring_digit) - 1, -1), device=device),
        "dangling": torch.as_tensor(dangling, device=device),
        "n_digits": int(max(1, len(digits))),
    }


def allowed_mask(
    cs: dict[str, Any],
    rem: torch.Tensor,
    branches: torch.Tensor,
    rings: torch.Tensor,
    last_tok: torch.Tensor,
    steps_left: int | None = None,
) -> torch.Tensor:
    N = rem.shape[0]
    V = cs["banned"].shape[0]
    allowed = ~cs["banned"].unsqueeze(0).expand(N, V).clone()
    allowed &= (rem.unsqueeze(1) - cs["heavy"].unsqueeze(0) >= 0).all(-1)
    allowed[:, cs["close"]] &= (branches > 0).unsqueeze(1)
    allowed[:, cs["is_digit"]] &= cs["after_digit"][last_tok].unsqueeze(1)
    allowed[:, cs["open"]] &= cs["after_open"][last_tok].unsqueeze(1)
    allowed[:, cs["close"]] &= cs["after_close"][last_tok].unsqueeze(1)
    allowed[:, cs["bond"]] &= cs["after_bond"][last_tok].unsqueeze(1)
    n_atoms = rem.sum(-1)
    n_rings = rings.sum(-1)
    allowed[:, cs["open"]] &= (branches + 1 <= n_atoms).unsqueeze(1)
    allowed[:, cs["bond"]] &= ((n_atoms > 0) | (n_rings > 0)).unsqueeze(1)
    allowed[:, cs["close"]] &= ((n_atoms > 0) | (n_rings == 0)).unsqueeze(1)
    dcol = cs["digit_col"]
    is_d = dcol >= 0
    open_now = torch.zeros(N, V, dtype=torch.bool, device=rem.device)
    open_now[:, is_d] = rings[:, dcol[is_d]]
    allowed &= ~(is_d.unsqueeze(0) & ~open_now & (n_atoms == 0).unsqueeze(1))
    if steps_left is not None:
        ring_delta = torch.zeros(N, V, dtype=torch.long, device=rem.device)
        ring_delta[:, is_d] = 1 - 2 * open_now[:, is_d].long()
        need_after = (
            (n_atoms + branches + n_rings + 1).unsqueeze(1)
            - cs["heavy"].sum(1).unsqueeze(0)
            + cs["open"].long().unsqueeze(0)
            - cs["close"].long().unsqueeze(0)
            + ring_delta
        )
        allowed &= need_after + 1 <= int(steps_left)
    done_ok = (rem == 0).all(-1) & (branches == 0) & (~rings.any(-1)) & ~cs["dangling"][last_tok]
    allowed[:, T.EOS] = done_ok
    return allowed


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[DenovoTransformer, T.Vocab, dict[str, Any]]:
    """Load a slim or full Big 1D v3 checkpoint in eval mode."""
    p = Path(path)
    try:
        ck = torch.load(p, map_location=device, weights_only=True)
    except Exception:
        ck = torch.load(p, map_location=device, weights_only=False)
    cfg = DenovoConfig(**ck["config"])
    cfg.grad_checkpointing = False
    model = DenovoTransformer(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    vocab = T.Vocab.from_json(ck["vocab_json"])
    return model, vocab, ck
