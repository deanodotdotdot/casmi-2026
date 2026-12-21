"""Pairwise mass physics of a (query spectrum, relative spectrum) pair (torch, float32, no gradient).

Notation: query peaks (m_i, I_i), relative peaks (m_j, I_j), dM = M_cand - M_rel (exact neutral masses of the
stereo-free structures), tolerance tol_i = max(0.01 Da, 15 ppm * m_i).

  direct kernel   k_d(i, j) = exp(-0.5 * ((m_i - m_j) / tol_i)^2)              (conserved fragment)
  shifted kernel  k_s(i, j) = exp(-0.5 * ((m_i - m_j - dM) / tol_i)^2)         (fragment carrying the edit)

`bias_features` gives, per peak pair, [k_d, k_s, sqrt(I_i I_j), k_d sqrt(I_i I_j), k_s sqrt(I_i I_j),
asinh((m_i - m_j) / 10), sin / cos(2 pi (m_i - m_j) / lambda) for lambda in FOURIER_DA]: the attention-bias inputs of the
CrossSpecBlock.

`physics_vector` gives the analytical vector [direct_cos, shifted_cos, modcos, direct_ent, shifted_ent, frac_q_direct,
frac_q_shifted, frac_r_direct, frac_r_shifted, same_polarity, same_adduct]. Peaks within LOSS_MIN of their precursor
m/z are left out (when the precursor is known). A peak pair matches when |difference| <= tol_i (direct) or
|difference - dM| <= tol_i (shifted); "mod" matches either. Matching is one-to-one by mutual best: (i, j) is kept when j
is the best partner of i and i the best partner of j by w_i w_j (w = sqrt intensity, L2-normalized). Cosines sum
w_i w_j over the kept pairs; entropy similarities are the unweighted spectral entropy similarity
1 - (2 H(P+R / 2) - H(P) - H(R)) / ln 4 over the kept pairs (P, R intensity distributions); the fractions are the
query (relative) intensity share in kept pairs. Every entry is 0 when either side has no peak.
"""
from __future__ import annotations

import math

import torch

TOL_DA = 0.01
TOL_PPM = 15.0
LOSS_MIN = 17.0
FOURIER_DA = (1.0, 14.01565, 60.0)
N_BIAS = 5 + 1 + 2 * len(FOURIER_DA)
PHYS_NAMES = ("direct_cos", "shifted_cos", "modcos", "direct_ent", "shifted_ent", "frac_q_direct", "frac_q_shifted",
              "frac_r_direct", "frac_r_shifted", "same_polarity", "same_adduct")
N_PHYS = len(PHYS_NAMES)
LN2 = math.log(2.0)


def tolerance(mz: torch.Tensor) -> torch.Tensor:
    return torch.clamp(mz * (TOL_PPM * 1e-6), min=TOL_DA)


def bias_features(q_mz: torch.Tensor, q_int: torch.Tensor, r_mz: torch.Tensor, r_int: torch.Tensor,
                  dm: torch.Tensor) -> torch.Tensor:
    """[N, Pq, Pr, N_BIAS] for pairs (q_mz [N, Pq], r_mz [N, Pr], dm [N]). Padded peaks give finite garbage that the
    attention mask removes."""
    qm = q_mz.float()[:, :, None]
    rm = r_mz.float()[:, None, :]
    d = qm - rm
    tol = tolerance(qm)
    kd = torch.exp(-0.5 * (d / tol) ** 2)
    ks = torch.exp(-0.5 * ((d - dm.float()[:, None, None]) / tol) ** 2)
    ii = torch.sqrt(torch.clamp(q_int.float()[:, :, None] * r_int.float()[:, None, :], min=0.0))
    feats = [kd, ks, ii, kd * ii, ks * ii, torch.asinh(d / 10.0)]
    for lam in FOURIER_DA:
        a = d * (2.0 * math.pi / lam)
        feats += [torch.sin(a), torch.cos(a)]
    return torch.stack(feats, -1)


def _mutual_best(score: torch.Tensor) -> torch.Tensor:
    """Bool [N, Pq, Pr]: (i, j) kept when score > 0, j = argmax_j score[i] and i = argmax_i score[:, j]."""
    bi = score.argmax(2, keepdim=True)
    bj = score.argmax(1, keepdim=True)
    ii = torch.zeros_like(score, dtype=torch.bool).scatter_(2, bi, True)
    jj = torch.zeros_like(score, dtype=torch.bool).scatter_(1, bj, True)
    return ii & jj & (score > 0)


def _ent_sim(keep: torch.Tensor, p: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Spectral entropy similarity over kept pairs (p [N, Pq], r [N, Pr] distributions)."""
    kf = keep.float()
    pk = (kf * p[:, :, None]).sum(2)  # matched query mass per i (one-to-one: at most one j)
    rk = (kf * r[:, None, :]).sum(1)
    pp = p[:, :, None].expand_as(kf)
    rr = r[:, None, :].expand_as(kf)
    s = pp + rr
    xlogx = lambda x: torch.where(x > 0, x * torch.log(torch.clamp(x, min=1e-30)), torch.zeros_like(x))  # noqa: E731
    term = (xlogx(pp) + xlogx(rr) - xlogx(s) + s * LN2) * kf
    d = LN2 * ((1.0 - pk.sum(1)) + (1.0 - rk.sum(1))) + term.sum((1, 2))
    return torch.clamp(1.0 - d / (2.0 * LN2), 0.0, 1.0)


@torch.no_grad()
def physics_vector(q_mz: torch.Tensor, q_int: torch.Tensor, q_mask: torch.Tensor, q_prec: torch.Tensor,
                   r_mz: torch.Tensor, r_int: torch.Tensor, r_mask: torch.Tensor, r_prec: torch.Tensor,
                   dm: torch.Tensor, same_pol: torch.Tensor, same_add: torch.Tensor) -> torch.Tensor:
    """[N, N_PHYS] float32 (see the module docstring)."""
    qm, qi = q_mz.float(), q_int.float()
    rm, ri = r_mz.float(), r_int.float()
    qv = q_mask & (qi > 0) & ((q_prec.float()[:, None] <= 0) | (qm < q_prec.float()[:, None] - LOSS_MIN))
    rv = r_mask & (ri > 0) & ((r_prec.float()[:, None] <= 0) | (rm < r_prec.float()[:, None] - LOSS_MIN))
    qi = torch.where(qv, qi, torch.zeros_like(qi))
    ri = torch.where(rv, ri, torch.zeros_like(ri))
    wq = torch.sqrt(qi)
    wq = wq / torch.clamp(wq.norm(dim=1, keepdim=True), min=1e-12)
    wr = torch.sqrt(ri)
    wr = wr / torch.clamp(wr.norm(dim=1, keepdim=True), min=1e-12)
    pq = qi / torch.clamp(qi.sum(1, keepdim=True), min=1e-12)
    pr = ri / torch.clamp(ri.sum(1, keepdim=True), min=1e-12)
    d = qm[:, :, None] - rm[:, None, :]
    tol = tolerance(qm)[:, :, None]
    both = qv[:, :, None] & rv[:, None, :]
    md = (d.abs() <= tol) & both
    ms = ((d - dm.float()[:, None, None]).abs() <= tol) & both
    w2 = wq[:, :, None] * wr[:, None, :]
    out = []
    keeps = {}
    for name, m in (("d", md), ("s", ms), ("m", md | ms)):
        k = _mutual_best(torch.where(m, w2, torch.zeros_like(w2)))
        keeps[name] = k
        out.append((w2 * k.float()).sum((1, 2)))
    cos_d, cos_s, cos_m = out
    ent_d = _ent_sim(keeps["d"], pq, pr)
    ent_s = _ent_sim(keeps["s"], pq, pr)
    fq_d = (keeps["d"].float() * pq[:, :, None]).sum((1, 2))
    fq_s = (keeps["s"].float() * pq[:, :, None]).sum((1, 2))
    fr_d = (keeps["d"].float() * pr[:, None, :]).sum((1, 2))
    fr_s = (keeps["s"].float() * pr[:, None, :]).sum((1, 2))
    has = (qv.any(1) & rv.any(1)).float()
    vec = torch.stack([cos_d, cos_s, cos_m, ent_d, ent_s, fq_d, fq_s, fr_d, fr_s], -1) * has[:, None]
    return torch.cat([vec, same_pol.float()[:, None], same_add.float()[:, None]], -1)
