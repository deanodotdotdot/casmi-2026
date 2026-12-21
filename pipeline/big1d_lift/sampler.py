"""Formula-constrained batched stochastic sampler for Big 1D v3 (pure PyTorch, no RDKit)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.big1d_lift import model as M
from pipeline.big1d_lift import tokenizer as T

ARM_RE = re.compile(r"^(blind_)?t(\d+(?:\.\d+)?)(?:_p(0?\.\d+|1(?:\.0+)?))?$")
DEFAULT_MAX_LEN = 200
SCHEMA = "w16_o6_big1d_lift_sample/v1"


@dataclass(frozen=True)
class Arm:
    name: str
    temperature: float
    top_p: float = 1.0
    spectrum_blind: bool = False


def parse_arm(name: str) -> Arm:
    m = ARM_RE.fullmatch(str(name).strip())
    if not m:
        raise ValueError(f"bad arm name {name!r}; expected [blind_]t<T>[_p<P>]")
    t = float(m.group(2))
    p = float(m.group(3)) if m.group(3) else 1.0
    if not (0.05 <= t <= 5.0) or not math.isfinite(t):
        raise ValueError(f"temperature out of range in {name!r}")
    if not (0.0 < p <= 1.0):
        raise ValueError(f"top-p out of range in {name!r}")
    return Arm(str(name).strip(), t, p, bool(m.group(1)))


def row_seed(base_seed: int, query_id: int, formula: str, spectrum_blind: bool) -> int:
    """63-bit deterministic seed matching Z1/v3 (`w16b_z1|...`) for paired comparison with best_val_ce."""
    h = hashlib.sha256(f"w16b_z1|{int(base_seed)}|{int(query_id)}|{formula}|{int(bool(spectrum_blind))}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def encode_rows(model: M.DenovoTransformer, batch: dict[str, torch.Tensor], spectrum_blind: bool = False) -> dict[str, Any]:
    model.eval()
    mem, amask, _ = model.encode(batch, spectrum_blind=spectrum_blind)
    return {
        "mem": mem,
        "amask": amask,
        "mem_kv": [layer.cross_att.memory_kv(mem) for layer in model.decoder],
        "f_target": batch["f_target"],
        "spectrum_blind": bool(spectrum_blind),
    }


class GroupedDecoder:
    """KV-cached incremental decoder sharing cross-attention memory across N draws per row."""

    def __init__(self, model: M.DenovoTransformer, enc: dict[str, Any], n_per_row: int, cap: int):
        self.model = model
        self.G = int(enc["mem"].shape[0])
        self.N = int(n_per_row)
        self.mem_kv = enc["mem_kv"]
        self.amask = enc["amask"]
        dev = enc["mem"].device
        self.grp = torch.arange(self.G, device=dev).repeat_interleave(self.N)
        self.pos = torch.arange(self.N, device=dev).repeat(self.G)
        self.npad = self.N
        self.cap = int(cap)
        self.t = 0
        self.ck: list[torch.Tensor | None] = [None] * len(model.decoder)
        self.cv: list[torch.Tensor | None] = [None] * len(model.decoder)

    def keep(self, idx: torch.Tensor) -> None:
        self.grp = self.grp.index_select(0, idx)
        start = torch.searchsorted(self.grp, self.grp, right=False)
        self.pos = torch.arange(self.grp.shape[0], device=idx.device) - start
        self.npad = int(torch.bincount(self.grp, minlength=self.G).max().item()) if self.grp.numel() else 0
        for li in range(len(self.ck)):
            for cache in (self.ck, self.cv):
                old = cache[li]
                if old is None:
                    continue
                new = old.new_empty((idx.shape[0],) + tuple(old.shape[1:]))
                new[:, :, : self.t] = old[:, :, : self.t].index_select(0, idx)
                cache[li] = new

    def step(self, ids_t: torch.Tensor, rem: torch.Tensor, depth: torch.Tensor, rings: torch.Tensor) -> torch.Tensor:
        m = self.model
        if self.t >= self.cap:
            raise RuntimeError("decoder cache capacity exceeded")
        x = m._embed_inputs(ids_t, rem.unsqueeze(1), depth.unsqueeze(1), rings.unsqueeze(1), start=self.t)
        R, _, D = x.shape
        t = self.t
        for li, layer in enumerate(m.decoder):
            sa = layer.self_att
            q, k, v = (sa._split(z) for z in sa.qkv(layer.n1(x)).chunk(3, dim=-1))
            if self.ck[li] is None:
                self.ck[li] = k.new_empty((R, sa.h, self.cap, sa.dh))
                self.cv[li] = v.new_empty((R, sa.h, self.cap, sa.dh))
            self.ck[li][:, :, t] = k[:, :, 0]
            self.cv[li][:, :, t] = v[:, :, 0]
            y = F.scaled_dot_product_attention(q, self.ck[li][:, :, : t + 1], self.cv[li][:, :, : t + 1])
            x = x + layer.drop(sa.o(y.transpose(1, 2).reshape(R, 1, D)))
            ca = layer.cross_att
            qc = ca.q(layer.n2(x))[:, 0]
            qp = qc.new_zeros((self.G, self.npad, D))
            qp[self.grp, self.pos] = qc
            qh = qp.view(self.G, self.npad, ca.h, ca.dh).transpose(1, 2)
            kk, vv = self.mem_kv[li]
            yc = F.scaled_dot_product_attention(qh, kk, vv, attn_mask=self.amask)
            yc = yc.transpose(1, 2).reshape(self.G, self.npad, D)[self.grp, self.pos]
            x = x + layer.drop(ca.o(yc).unsqueeze(1))
            x = x + layer.drop(layer.ff(layer.n3(x)))
        self.t += 1
        return F.log_softmax(m.logits(x)[:, -1].float(), dim=-1)


def nucleus_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    sp, si = torch.sort(probs, dim=-1, descending=True, stable=True)
    drop_sorted = (sp.cumsum(-1) - sp) >= top_p
    drop = torch.zeros_like(drop_sorted).scatter(1, si, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


@torch.no_grad()
def sample_rows(
    model: M.DenovoTransformer,
    enc: dict[str, Any],
    vocab: T.Vocab,
    arm: Arm,
    n: int,
    seeds: Sequence[int],
    max_len: int = DEFAULT_MAX_LEN,
    compact_below: float = 0.6,
    cs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if bool(enc["spectrum_blind"]) != arm.spectrum_blind:
        raise ValueError("encoder cache mode does not match arm")
    model.eval()
    dev = enc["mem"].device
    G = int(enc["mem"].shape[0])
    if len(seeds) != G:
        raise ValueError("one seed per row")
    cs = M.constraint_tensors(vocab, dev) if cs is None else cs
    V = len(vocab)
    R0 = G * n
    dec = GroupedDecoder(model, enc, n, max_len + 1)
    sid = torch.arange(R0, device=dev)
    rem = enc["f_target"][:, M.HEAVY_COLS].long().repeat_interleave(n, 0).clone()
    branches = torch.zeros(R0, dtype=torch.long, device=dev)
    rings = torch.zeros(R0, cs["n_digits"], dtype=torch.bool, device=dev)
    last = torch.full((R0,), T.BOS, dtype=torch.long, device=dev)
    fin = torch.zeros(R0, dtype=torch.bool, device=dev)
    lp_sum = torch.zeros(R0, dtype=torch.float32, device=dev)
    lq_sum = torch.zeros(R0, dtype=torch.float32, device=dev)
    out_tok = torch.full((R0, max_len + 1), T.PAD, dtype=torch.int16, device=dev)
    f_lp = torch.full((R0,), float("nan"), dtype=torch.float32, device=dev)
    f_lq = torch.full((R0,), float("nan"), dtype=torch.float32, device=dev)
    ntok = torch.zeros(R0, dtype=torch.int32, device=dev)
    dead = torch.zeros(R0, dtype=torch.bool, device=dev)
    gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
    inv_t = 1.0 / float(arm.temperature)

    for t in range(max_len + 1):
        lp = dec.step(last.unsqueeze(1), rem, branches, rings.sum(-1))
        allowed = M.allowed_mask(cs, rem, branches, rings, last, steps_left=max_len + 1 - t)
        if t == max_len:
            eos_ok = allowed[:, T.EOS].clone()
            allowed[:] = False
            allowed[:, T.EOS] = eos_ok
        has = allowed.any(-1)
        stuck = ~has & ~fin
        allowed[~has, T.PAD] = True
        allowed[fin] = False
        allowed[fin, T.PAD] = True
        u = torch.stack([torch.rand((n, V), generator=g, device=dev) for g in gens]).view(R0, V)
        gumbel = -torch.log(-torch.log(u.index_select(0, sid).clamp_(min=1e-20, max=1.0 - 1e-7)))
        logits = lp.masked_fill(~allowed, float("-inf")) * inv_t
        if arm.top_p < 1.0:
            logits = nucleus_filter(logits, arm.top_p)
        tok = (logits + gumbel).argmax(-1)
        lq = torch.log_softmax(logits, dim=-1).gather(1, tok.unsqueeze(1)).squeeze(1)
        lpt = lp.gather(1, tok.unsqueeze(1)).squeeze(1)
        run = ~fin & has
        lp_sum = lp_sum + torch.where(run, lpt, torch.zeros_like(lpt))
        lq_sum = lq_sum + torch.where(run, lq, torch.zeros_like(lq))
        out_tok[sid, t] = torch.where(run, tok, torch.full_like(tok, T.PAD)).to(torch.int16)
        tok = torch.where(run, tok, torch.full_like(tok, T.PAD))
        rem = rem - cs["heavy"][tok]
        branches = branches + cs["open"][tok].long() - cs["close"][tok].long()
        dc = cs["digit_col"][tok]
        rings = rings ^ (F.one_hot(dc.clamp(min=0), cs["n_digits"]).bool() & (dc >= 0).unsqueeze(1))
        last = tok
        newly = run & (tok == T.EOS)
        f_lp[sid] = torch.where(newly, lp_sum, f_lp[sid])
        f_lq[sid] = torch.where(newly, lq_sum, f_lq[sid])
        ntok[sid] = torch.where(newly, torch.full_like(ntok[sid], t + 1), ntok[sid])
        dead[sid] = dead[sid] | stuck
        fin = fin | newly | stuck
        n_run = int((~fin).sum().item())
        if n_run == 0:
            break
        if n_run < compact_below * fin.shape[0]:
            keep = torch.nonzero(~fin).squeeze(1)
            dec.keep(keep)
            sid, rem, branches, rings, last = sid[keep], rem[keep], branches[keep], rings[keep], last[keep]
            lp_sum, lq_sum, fin = lp_sum[keep], lq_sum[keep], fin[keep]

    unfinished = torch.isnan(f_lp) & ~dead
    dead = dead | unfinished
    return {
        "tokens": out_tok.cpu().numpy(),
        "ntok": ntok.cpu().numpy(),
        "logp": f_lp.cpu().numpy().astype(np.float64),
        "logq": f_lq.cpu().numpy().astype(np.float64),
        "dead": dead.cpu().numpy(),
        "G": G,
        "n": int(n),
    }


def row_payloads(sample: dict[str, Any], vocab: T.Vocab, keys: Sequence[Any], formulas: Sequence[str]) -> list[dict[str, Any]]:
    G, n = sample["G"], sample["n"]
    out = []
    for g in range(G):
        sp_idx: dict[str, int] = {}
        spellings: list[str] = []
        lps: list[float] = []
        lqs: list[float] = []
        nts: list[int] = []
        draw = np.full(n, -1, np.int32)
        for j in range(n):
            r = g * n + j
            if sample["dead"][r]:
                continue
            smi = vocab.decode(sample["tokens"][r].tolist())
            i = sp_idx.get(smi)
            if i is None:
                i = len(spellings)
                sp_idx[smi] = i
                spellings.append(smi)
                lps.append(float(sample["logp"][r]))
                lqs.append(float(sample["logq"][r]))
                nts.append(int(sample["ntok"][r]))
            draw[j] = i
        out.append(
            {
                "key": keys[g],
                "formula": formulas[g],
                "spellings": spellings,
                "draw_spell": draw,
                "logp": np.asarray(lps, np.float64),
                "logq": np.asarray(lqs, np.float64),
                "ntok": np.asarray(nts, np.int32),
            }
        )
    return out
