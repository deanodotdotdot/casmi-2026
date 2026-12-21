"""MA-1A-Lite multi-view pieces for W13-C1: SY features, dual-gate `ViewQualityPooler`, Graphormer layer
checkpointing, ID-aware memory banks, the multi-view objective, and the strict partial warm-start loader.

Everything here is reached only when a checkpoint's config sets `use_sy_conditioning`, `use_view_quality_pooler`
or `graphormer_grad_checkpointing` (all default `False`), so the shipped `w13c1_subformula_v2_last.pt` keeps the
exact legacy computation.

Multi-view objective (Fable M8), with `w_fp` / `w_h2` the pooler's per-molecule view weights:
    L = 0.65 L_mol_h2_sf + 0.35 L_view_h2_sf + 0.65 L_mol_fp_bce + 0.35 L_view_fp_bce
        + 0.15 L_mol_global_infonce + 0.10 L_cross_view_align
  - `*_h2_sf`: within-formula InfoNCE over `[positive, hard negatives]` on Head-2 logits (molecule-pooled or per view).
  - `*_fp_bce`: 5,286-bit BCE on Head-1 logits (molecule-pooled or per view).
  - `L_mol_global_infonce`: pooled spectrum -> all batch candidates + memory bank (bank rows of the same molecule
    are masked, so a molecule never counts as its own negative).
  - `L_cross_view_align`: supervised InfoNCE on L2-normalized `CLS_v` of molecules with `V_i >= 2`: other views of
    the same molecule are positives; views of other batch molecules and a detached CLS bank are negatives.

MA-1A-Joint (checkpoint flags `use_cross_view_fusion`, `use_joint_maxsim`, `use_fused_fp_head`, all default `False`):
`CrossViewPeakFusion` attends over the CLS and peaks of all views of a molecule; `SubformulaRankerModel.
fuse_molecule_views` (shared with the live scorer) turns the fused views into one joint peak pool scored by a single
MaxSim per molecule, and one fused Head-1 FP. The molecule terms then use those, with weights
`0.75 mol_h2_sf + 0.25 view_h2_sf + 0.75 mol_fp_bce + 0.25 view_fp_bce` (the per-view terms stay on the pre-fusion
outputs; `L_mol_global_infonce` and `L_cross_view_align` are unchanged).

MA-1A-Joint-Rxn (checkpoint flag `use_rxn_pair_bias`, default `False`; needs `use_cross_view_fusion`): the fusion's
attention also gets a learned per-head bias `rxn_pair_mlp(B_rxn)` from a 12-dim chemistry vector per cross-view peak
pair (`rxn_pair_features`, `RXN_FEATURE_NAMES`): assignment-marginalized neutral-fragment matches over the top-4
candidates (exact, H-rearrangement, complementary cleavage), fp32 Gaussian mass-shift kernels at 15 ppm for all 10
adducts (same carrier, 2H, Na/K, NH4/HCOO/Cl exchange, dehydration, carrier-aware complementary sum) and two intensity
cues. The features are computed without autograd in float32 with autocast disabled; only the bounded bias joins the
attention logits.

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from pipeline.glacier._graphormer import GraphormerGraphEncoderLayer
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB, ENERGY_BIN_EV, N_ENERGY_BINS
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_LIST,
    ADDUCT_MASS_SHIFTS,
    CL_ION,
    HCOO_ION,
    K_ION,
    M_BR,
    M_C,
    M_CL,
    M_F,
    M_H,
    M_H2O,
    M_I,
    M_N,
    M_O,
    M_P,
    M_S,
    NA_ION,
    NH4_ION,
    POSITIVE_ADDUCTS,
    PROTON,
    SUBFORMULA_ELEMENT_ORDER,
)

N_SY_FEATS: int = 5  # (sy_proxy, unassigned_tic, log1p(n_peaks)/5, ce_norm, ce_unknown)
TAU_MIN: float = 0.2
TAU_MAX: float = 5.0
# Parameter-name prefixes the warm-start loader accepts as "missing from v2" (newly added modules only)
NEW_MODULE_PREFIXES: tuple[str, ...] = ("spec_encoder.conditioner.sy_proj.", "view_quality_pooler.", "cross_view_fusion.")


# --------------------------------------------------------------------------------------------- SY features
def compute_sy_features(spec_batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """`(B, 5)` float32 scalar cues computed from the tokenized spectrum alone (no CPU subgraphs).

    sy_proxy: TIC fraction within max(15 ppm, 0.01 Da) of the precursor (precursor survival).
    unassigned_tic: TIC fraction on valid peaks without an M2 subformula assignment.
    log1p(n_peaks) / 5; ce_norm: mean known collision-energy bin centre / 150 eV; ce_unknown: 1 if no known bin.
    """
    pm = spec_batch["peak_mask"].bool()
    inten = spec_batch["peak_rel_inten"].float().clamp(min=0.0) * pm.float()
    tic = inten.sum(dim=1).clamp(min=1e-8)
    pmz = spec_batch["precursor_mz"].float()
    tol = torch.clamp(pmz.abs() * 15e-6, min=0.01)
    is_prec = pm & ((spec_batch["peak_mz"].float() - pmz.unsqueeze(1)).abs() <= tol.unsqueeze(1))
    sy = (inten * is_prec.float()).sum(dim=1) / tic
    is_unasgn = pm & (spec_batch["assigned_flag"].float() < 0.5)
    unasgn = (inten * is_unasgn.float()).sum(dim=1) / tic
    log_n = torch.log1p(pm.sum(dim=1).float()) / 5.0
    ev = spec_batch["energy_vec"].float()
    known = ev[:, :N_ENERGY_BINS]
    centres = (torch.arange(N_ENERGY_BINS, device=ev.device, dtype=torch.float32) + 0.5) * float(ENERGY_BIN_EV)
    n_known = known.sum(dim=1)
    ce_norm = (known * centres).sum(dim=1) / n_known.clamp(min=1.0) / 150.0
    ce_unknown = (n_known <= 0.0).float()
    return torch.stack([sy.clamp(0.0, 1.0), unasgn.clamp(0.0, 1.0), log_n, ce_norm, ce_unknown], dim=-1)


def make_sy_projection(d_model: int) -> nn.Sequential:
    """Small SY conditioning MLP added to the conditioner sum (small normal init: near-identity warm start)."""
    proj = nn.Sequential(nn.Linear(N_SY_FEATS, d_model), nn.GELU(), nn.Linear(d_model, d_model))
    nn.init.normal_(proj[0].weight, mean=0.0, std=0.02)
    nn.init.zeros_(proj[0].bias)
    nn.init.normal_(proj[2].weight, mean=0.0, std=0.02)
    nn.init.zeros_(proj[2].bias)
    return proj


# --------------------------------------------------------------------------------------------- view pooler
class ViewQualityPooler(nn.Module):
    """Dual-gate per-view softmax pooler: `w_fp` pools Head-1 logits, `w_h2` pools Head-2 scores across views.

    Gate input per view: `[CLS_v, adduct_emb_v, pol_emb_v, sy_feats_v (5)]`. Each gate is a 2-layer MLP whose final
    layer starts near zero, so the initial pooling is ~uniform `1/V`. Temperatures `tau = 0.2 + 4.8 sigmoid(raw)`
    stay inside the declared `[0.2, 5.0]` bounds (registered in `pipeline/model_health.py`), start at `1.0`.
    """

    def __init__(self, d_model: int, hidden: int = 96, init_tau: float = 1.0):
        super().__init__()
        in_dim = 3 * int(d_model) + N_SY_FEATS
        self.in_norm = nn.LayerNorm(in_dim)
        self.gate_fp = nn.Sequential(nn.Linear(in_dim, int(hidden)), nn.GELU(), nn.Linear(int(hidden), 1))
        self.gate_h2 = nn.Sequential(nn.Linear(in_dim, int(hidden)), nn.GELU(), nn.Linear(int(hidden), 1))
        for g in (self.gate_fp, self.gate_h2):
            nn.init.normal_(g[2].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(g[2].bias)
        frac = (float(init_tau) - TAU_MIN) / (TAU_MAX - TAU_MIN)
        raw = math.log(frac / (1.0 - frac))
        self.raw_tau_fp = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        self.raw_tau_h2 = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    @property
    def tau_fp(self) -> torch.Tensor:
        return TAU_MIN + (TAU_MAX - TAU_MIN) * torch.sigmoid(self.raw_tau_fp)

    @property
    def tau_h2(self) -> torch.Tensor:
        return TAU_MIN + (TAU_MAX - TAU_MIN) * torch.sigmoid(self.raw_tau_h2)

    def view_logits(self, cls: torch.Tensor, adduct_vec: torch.Tensor, pol_vec: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
        """Per-view gate logits `(N, 2)` = `[fp, h2]` in float32."""
        x = torch.cat([cls.float(), adduct_vec.float(), pol_vec.float(), sy.float()], dim=-1)
        x = self.in_norm(x)
        return torch.cat([self.gate_fp(x), self.gate_h2(x)], dim=-1).float()

    def pool_weights(self, logits: torch.Tensor, view_index: torch.Tensor, view_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather `(N, 2)` view logits into `(G, V_max)` softmax weights; padded views get exactly 0; `V=1` gets 1."""
        vm = view_mask.bool()
        idx = view_index.clamp(min=0).long()
        out = []
        for c, tau in ((0, self.tau_fp), (1, self.tau_h2)):
            lg = logits[:, c][idx] / tau
            lg = lg.masked_fill(~vm, float("-inf"))
            out.append(torch.softmax(lg, dim=-1).masked_fill(~vm, 0.0))
        return out[0], out[1]


def uniform_view_weights(view_mask: torch.Tensor) -> torch.Tensor:
    vm = view_mask.float()
    return vm / vm.sum(dim=1, keepdim=True).clamp(min=1.0)


# --------------------------------------------------------------------------------------------- MA-1A-Joint-Rxn chemistry
# Everything below is reached only when a checkpoint's config sets `use_rxn_pair_bias` (default False).
N_RXN_FEATS: int = 12
RXN_FEATURE_NAMES: tuple[str, ...] = (
    "both_asgn_prob", "marg_exact_neutral_frag", "marg_h_rearr_neutral_frag", "marg_comp_cleavage",
    "k_same_carrier_0da", "k_pos_neg_2h", "k_metal_exchange", "k_neutral_adduct_exchange", "k_dehyd_shift",
    "k_comp_cleavage_carrier_aware", "inten_contrast_multice", "joint_inten_salience",
)
# Tokenizer arrays the chemistry bias needs in `spec_batch` besides the legacy keys (absent from legacy batches).
RXN_SPEC_KEYS: tuple[str, ...] = ("cand_tier", "parent_counts")
# Every `spec_batch` entry the chemistry bias reads (`SubformulaRankerModel.rxn_inputs` groups them per molecule).
RXN_BATCH_KEYS: tuple[str, ...] = ("peak_mz", "peak_rel_inten", "assigned_flag", "cand_counts", "cand_valid",
                                   "adduct_id", "precursor_mz") + RXN_SPEC_KEYS
RXN_BIAS_BOUND: float = 8.0  # fixed soft bound |b| < 8 on the learned per-head chemistry bias (not a learnable scalar)
SIGMA_FLOOR_DA: float = 0.003
SIGMA_PPM: float = 15e-6
SIGMA_COMP_FLOOR_DA: float = 0.0042  # sqrt(2) * 0.003: the error of a sum of two peak masses
SIGMA_COMP_PPM: float = 21.2e-6      # sqrt(2) * 15 ppm

_TOK_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_LIST)}
# `spec_batch["adduct_id"]` holds `featurise.ADDUCT_VOCAB` ids (51 entries); the chemistry tables below are indexed by
# the tokenizer's `ADDUCT_LIST` ids (10 entries, another order). -1 = not one of the 10 (unknown, [M+Li]+, 2M, ...).
VOCAB_TO_TOK_ADDUCT: tuple[int, ...] = tuple(_TOK_ID.get(a, -1) for a in ADDUCT_VOCAB)
# Fragment-ion carriers (ion m/z = neutral fragment mass + carrier); every adduct has one or two.
RXN_CARRIERS: dict[str, tuple[float, ...]] = {
    "[M+H]+": (PROTON,), "[M+Na]+": (NA_ION, PROTON), "[M+K]+": (K_ION, PROTON), "[M+NH4]+": (NH4_ION, PROTON),
    "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
    "[M-H]-": (-PROTON,), "[M+CH2O2-H]-": (HCOO_ION, -PROTON), "[M+Cl]-": (CL_ION, -PROTON), "[M-H2O-H]-": (-PROTON,),
}
DEHYD_WATERS: dict[str, int] = {"[M-H2O+H]+": 1, "[M-2H2O+H]+": 2, "[M-H2O-H]-": 1}
# Precursor-level carrier exchanges (shift = m(adduct ion) - m(base ion) of the same neutral):
METAL_SHIFTS: dict[str, float] = {"[M+Na]+": NA_ION - PROTON, "[M+K]+": K_ION - PROTON}  # vs [M+H]+ / [M+NH4]+
METAL_BASES: tuple[str, ...] = ("[M+H]+", "[M+NH4]+")
NEUTRAL_ADDUCT_SHIFTS: dict[str, tuple[str, float]] = {  # adduct -> (same-polarity base, shift)
    "[M+NH4]+": ("[M+H]+", NH4_ION - PROTON),
    "[M+CH2O2-H]-": ("[M-H]-", HCOO_ION + PROTON),
    "[M+Cl]-": ("[M-H]-", CL_ION + PROTON),
}
# The proton-carrier family of each polarity, for the dehydration shift (intact and dehydrated precursors).
H_FAMILY: tuple[str, ...] = ("[M+H]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M-H]-", "[M-H2O-H]-")
_ELEM_MASS: tuple[float, ...] = (M_C, M_H, M_O, M_N, M_P, M_S, M_F, M_CL, M_BR, M_I)  # SUBFORMULA_ELEMENT_ORDER
assert SUBFORMULA_ELEMENT_ORDER == ("C", "H", "O", "N", "P", "S", "F", "Cl", "Br", "I")
_IC, _IH, _IO, _IN, _ICL = 0, 1, 2, 3, 7
# Heavy-atom key: C (7 bits) then O, N, P, S, F, Cl, Br, I (6 bits each) = 55 bits of an int64, no field can carry.
_HEAVY_IDX: tuple[int, ...] = (0, 2, 3, 4, 5, 6, 7, 8, 9)
_HEAVY_BITS: tuple[int, ...] = (7, 6, 6, 6, 6, 6, 6, 6, 6)


def _tok_table(values: Mapping[str, float], default: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """`(11,)` table over tokenizer adduct ids 0..9 plus a last row (index 10) for "not one of the 10"."""
    return torch.tensor([float(values.get(a, default)) for a in ADDUCT_LIST] + [default], dtype=dtype, device=device)


def vocab_to_tok_adduct(adduct_id: torch.Tensor) -> torch.Tensor:
    """Map `featurise.ADDUCT_VOCAB` ids (the ids in `spec_batch["adduct_id"]`) to tokenizer `ADDUCT_LIST` ids (-1 when
    the adduct is not one of the 10 or the id is out of range)."""
    lut = torch.tensor(VOCAB_TO_TOK_ADDUCT, dtype=torch.long, device=adduct_id.device)
    a = adduct_id.long()
    ok = (a >= 0) & (a < lut.numel())
    return torch.where(ok, lut[a.clamp(0, lut.numel() - 1)], torch.full_like(a, -1))


def ion_to_neutral_cand_counts(
    cand_counts: torch.Tensor, cand_tier: torch.Tensor, adduct_tok_id: torch.Tensor, peak_mz: torch.Tensor | None = None,
    parent_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert the tokenizer's ION candidate formulas `(..., P, K, 10)` into NEUTRAL fragment formulas.

    `adduct_tok_id` holds tokenizer `ADDUCT_LIST` ids with shape `cand_tier.shape[:-2]` (one per spectrum); `peak_mz`
    `(..., P)` is optional. The carrier rules mirror `tokenizer._enumerate_peak_m2_jit`:
      - `[M+H]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`: H - 1.  `[M-H]-`, `[M-H2O-H]-`: H + 1.
      - `[M+Na]+`, `[M+K]+`: a metal-carrier candidate is already neutral; a proton-carrier one has H - 1. Tier 0 is
        always the metal channel and tier 1 always the proton channel; tier 2 (odd-electron) occurs in both, so with
        `peak_mz` the carrier is read from the mass residual `m/z - mass(ion formula)` (~23 or ~39 Da for the metal,
        ~0 Da for the proton). Without `peak_mz`, tier 2 is taken as the proton channel.
      - `[M+NH4]+` (adduct reading N - 1, H - 4; proton reading H - 1), `[M+CH2O2-H]-` (adduct reading C - 1, H - 1,
        O - 2; proton reading H + 1), `[M+Cl]-` (adduct reading Cl - 1; proton reading H + 1). Here the two channels
        give the SAME ion formula at the same mass (the tokenizer merges them and keeps the lower tier), so neither the
        tier nor the m/z decides. With `parent_counts` (`(..., 10)` neutral parent per spectrum, same order): tier 1 is
        the proton reading; tiers 0 and 2 take the proton reading when it is a sub-formula of the parent (e.g. a
        fragment that already lost NH3 / HCOOH, as in the [M+H]+ / [M-H]- views), else the adduct reading (e.g. the
        precursor ion, or a Cl-carrying ion of a Cl-free molecule). Without `parent_counts`: tier 0 -> adduct reading,
        else proton reading.
    Returns `(neutral_counts float32 (..., P, K, 10), valid bool (..., P, K))`; invalid rows (tier -1, adduct not one of
    the 10, or a negative count) are all zero."""
    cc = cand_counts.float()
    tier = cand_tier.long()
    add = adduct_tok_id.long().reshape(*adduct_tok_id.shape, 1, 1).expand_as(tier)
    valid = (tier >= 0) & (add >= 0)
    t0 = tier == 0

    def is_in(*names: str) -> torch.Tensor:
        return torch.isin(add, torch.tensor([_TOK_ID[n] for n in names], device=add.device))

    metal_add = is_in("[M+Na]+", "[M+K]+")
    if peak_mz is not None:
        ion_mass = (cc * torch.tensor(_ELEM_MASS, dtype=torch.float32, device=cc.device)).sum(dim=-1)
        metal_carrier = metal_add & ((peak_mz.float().unsqueeze(-1) - ion_mass) > 10.0)
    else:
        metal_carrier = metal_add & t0
    nh4, fa, cl = is_in("[M+NH4]+"), is_in("[M+CH2O2-H]-"), is_in("[M+Cl]-")
    if parent_counts is not None:
        par = parent_counts.float().reshape(*parent_counts.shape[:-1], 1, 1, parent_counts.shape[-1])
        h_dir = torch.where(nh4, -1.0, 1.0).float()  # NH4+: protonated (H - 1); HCOO- / Cl-: deprotonated (H + 1)
        proton = cc.clone()
        proton[..., _IH] = proton[..., _IH] + h_dir
        proton_fits = ((proton >= 0.0) & (proton <= par)).all(dim=-1)
        adduct_reading = (tier != 1) & ~proton_fits
    else:
        adduct_reading = t0
    ad = (nh4 | fa | cl) & adduct_reading
    h_minus = is_in("[M+H]+", "[M-H2O+H]+", "[M-2H2O+H]+") | (metal_add & ~metal_carrier) | (nh4 & ~ad)
    h_plus = is_in("[M-H]-", "[M-H2O-H]-") | ((fa | cl) & ~ad)
    delta = torch.zeros_like(cc)
    delta[..., _IH] = h_plus.float() - h_minus.float() - 4.0 * (nh4 & ad).float() - (fa & ad).float()
    delta[..., _IN] = -(nh4 & ad).float()
    delta[..., _IC] = -(fa & ad).float()
    delta[..., _IO] = -2.0 * (fa & ad).float()
    delta[..., _ICL] = -(cl & ad).float()
    out = cc + delta
    valid = valid & (out >= 0.0).all(dim=-1)
    return out * valid.unsqueeze(-1).float(), valid


def pack_heavy_key(counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack integer `(..., 10)` counts (`SUBFORMULA_ELEMENT_ORDER`) into an int64 key over the 9 heavy elements
    (C 7 bits, O/N/P/S/F/Cl/Br/I 6 bits each = 55 bits). Two keys are equal iff every heavy count is equal; rows with a
    count outside its field (`C > 127`, another element `> 63`, or any count `< 0`) are flagged `ok = False`."""
    c = torch.round(counts.float()).long()
    key = torch.zeros(c.shape[:-1], dtype=torch.long, device=c.device)
    ok = torch.ones(c.shape[:-1], dtype=torch.bool, device=c.device)
    for idx, bits in zip(_HEAVY_IDX, _HEAVY_BITS):
        v = c[..., idx]
        ok = ok & (v >= 0) & (v < (1 << bits))
        key = (key << bits) | v.clamp(0, (1 << bits) - 1)
    return key, ok


def _gauss(err: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * (err / sigma) ** 2)


def rxn_pair_features(
    *, peak_mz: torch.Tensor, peak_rel_inten: torch.Tensor, peak_mask: torch.Tensor, view_mask: torch.Tensor,
    assigned_flag: torch.Tensor, cand_counts: torch.Tensor, cand_valid: torch.Tensor, cand_tier: torch.Tensor,
    cand_weights: torch.Tensor, adduct_id: torch.Tensor, polarity_id: torch.Tensor, precursor_mz: torch.Tensor,
    parent_counts: torch.Tensor, ce_norm: torch.Tensor, ce_unknown: torch.Tensor, is_stepped: torch.Tensor,
) -> torch.Tensor:
    """The 12-dim cross-view chemistry pair vector `B_rxn (G, V*P, V*P, 12)` for one batch of grouped views.

    Inputs are grouped per molecule: `(G, V, P)` peaks, `(G, V, P, K[, 10])` candidates, `(G, V)` view attributes
    (`adduct_id` = `featurise.ADDUCT_VOCAB` ids), `(G, V, 10)` neutral parent counts. Token `t = v * P + p`.

    Everything runs in float32 with autocast disabled and without autograd (the features are fixed inputs of the
    learned `rxn_pair_mlp`; the candidate softmax weights are read, not trained through this path). Gaussian widths:
    `sigma = max(0.003 Da, 15 ppm * max(m_i, m_j))` and, for a sum of two masses, `sigma_comp = max(0.0042 Da,
    21.2 ppm * max(m_i, m_j))`. Every channel is exactly 0 unless `i` and `j` are valid peaks of two different valid
    views. Channel order: `RXN_FEATURE_NAMES`."""
    dev = peak_mz.device
    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
        g_n, v_n, p_n = peak_mask.shape
        k_n = cand_valid.shape[-1]
        l_n = v_n * p_n
        f32 = torch.float32
        vm = view_mask.bool()
        pm = peak_mask.bool() & vm[:, :, None]
        mz = peak_mz.float() * pm.float()
        inten = peak_rel_inten.float().clamp(min=0.0) * pm.float()

        def tok(x: torch.Tensor) -> torch.Tensor:  # (G, V) view attribute -> (G, L) token attribute
            return x[:, :, None].expand(g_n, v_n, p_n).reshape(g_n, l_n)

        def pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # (G, L) -> (G, L, 1), (G, 1, L)
            return x[:, :, None], x[:, None, :]

        view_of = torch.arange(v_n, device=dev).repeat_interleave(p_n)
        pm_t = pm.reshape(g_n, l_n)
        cross = pm_t[:, :, None] & pm_t[:, None, :] & (view_of[:, None] != view_of[None, :])
        xf = cross.float()
        mi, mj = pair(mz.reshape(g_n, l_n))
        m_max = torch.maximum(mi, mj)
        sigma = torch.clamp(SIGMA_PPM * m_max, min=SIGMA_FLOOR_DA)
        sigma_comp = torch.clamp(SIGMA_COMP_PPM * m_max, min=SIGMA_COMP_FLOOR_DA)

        # per-view adduct attributes (tokenizer ids; row 10 of every table = "not one of the 10")
        ta = vocab_to_tok_adduct(adduct_id)
        known = ta >= 0
        ti = torch.where(known, ta, torch.full_like(ta, len(ADDUCT_LIST)))
        is_pos = torch.where(known, _tok_table({a: 1.0 for a in POSITIVE_ADDUCTS}, 0.0, f32, dev)[ti] > 0.5,
                             polarity_id.long() == 1)
        n_w = _tok_table({a: float(n) for a, n in DEHYD_WATERS.items()}, 0.0, f32, dev)[ti]
        dehyd = n_w > 0
        in_h_family = _tok_table({a: 1.0 for a in H_FAMILY}, 0.0, f32, dev)[ti] > 0.5
        metal_shift = _tok_table(METAL_SHIFTS, 0.0, f32, dev)[ti]
        is_metal = metal_shift != 0.0
        is_metal_base = _tok_table({a: 1.0 for a in METAL_BASES}, 0.0, f32, dev)[ti] > 0.5
        na_shift = _tok_table({a: v[1] for a, v in NEUTRAL_ADDUCT_SHIFTS.items()}, 0.0, f32, dev)[ti]
        na_base = torch.tensor([_TOK_ID[NEUTRAL_ADDUCT_SHIFTS[a][0]] if a in NEUTRAL_ADDUCT_SHIFTS else -2
                                for a in ADDUCT_LIST] + [-2], dtype=torch.long, device=dev)[ti]
        is_nadd = na_base >= 0
        # carriers (G, V, 2): the adduct's one or two fragment carriers; an unknown adduct gets the proton carrier
        c0 = _tok_table({a: v[0] for a, v in RXN_CARRIERS.items()}, 0.0, f32, dev)[ti]
        c0 = torch.where(known, c0, torch.where(is_pos, torch.full_like(c0, PROTON), torch.full_like(c0, -PROTON)))
        c1 = _tok_table({a: v[-1] for a, v in RXN_CARRIERS.items()}, 0.0, f32, dev)[ti]
        c1_ok = _tok_table({a: float(len(v) == 2) for a, v in RXN_CARRIERS.items()}, 0.0, f32, dev)[ti] > 0.5

        pos_i, pos_j = pair(tok(is_pos))
        opp = (pos_i != pos_j).float()
        same_pol = (pos_i == pos_j).float()
        dh_i, dh_j = pair(tok(dehyd))
        not_dehyd = (~(dh_i | dh_j)).float()

        # 1-4: assignment-marginalized neutral-formula channels over the (K x K) candidate pairs of every token pair
        asgn = (assigned_flag.float() > 0.5) & cand_valid.bool().any(dim=-1) & pm
        neutral, n_ok = ion_to_neutral_cand_counts(cand_counts, cand_tier, ta, peak_mz, parent_counts)
        key, key_ok = pack_heavy_key(neutral)
        prob = cand_weights.float() * (cand_valid.bool() & n_ok & key_ok & asgn[..., None]).float()
        h_cnt = torch.round(neutral[..., _IH]).long()
        par = torch.round(parent_counts.float()).long()  # (G, V, 10)
        comp_cnt = par[:, :, None, None, :] - torch.round(neutral).long()
        comp_key, comp_ok = pack_heavy_key(comp_cnt.float())
        # candidate slots as (G, L, K); one (G, L, L) accumulation per candidate pair (a, b): no (L*K)^2 buffer
        key_t, h_t, p_t = key.reshape(g_n, l_n, k_n), h_cnt.reshape(g_n, l_n, k_n), prob.reshape(g_n, l_n, k_n)
        ck_t = torch.where(comp_ok, comp_key, torch.full_like(comp_key, -1)).reshape(g_n, l_n, k_n)
        hp_t = tok(par[..., _IH])  # parent H of token i's view
        f_exact = torch.zeros(g_n, l_n, l_n, dtype=f32, device=dev)
        f_rearr = torch.zeros_like(f_exact)
        f_comp = torch.zeros_like(f_exact)
        for a in range(k_n):
            ka, ha, pa, ca = key_t[:, :, a, None], h_t[:, :, a, None], p_t[:, :, a, None], ck_t[:, :, a, None]
            for b in range(k_n):
                kb, hb = key_t[:, None, :, b], h_t[:, None, :, b]
                pab = pa * p_t[:, None, :, b]
                d_h = (ha - hb).abs()
                heavy_eq = ka == kb
                f_exact += pab * (heavy_eq & (d_h == 0)).float()
                f_rearr += pab * (heavy_eq & (d_h >= 1) & (d_h <= 2)).float()
                f_comp += pab * ((ca == kb) & ((ha + hb - hp_t[:, :, None]).abs() <= 2)).float()
        par_key, par_ok = pack_heavy_key(par.float())
        par_id = torch.where(par_ok & (par.sum(dim=-1) > 0), par_key, torch.full_like(par_key, -1))
        pk_i, pk_j = pair(tok(par_id))
        ph_i, ph_j = pair(tok(par[..., _IH]))
        same_parent = ((pk_i == pk_j) & (ph_i == ph_j) & (pk_i >= 0)).float()
        f_comp = f_comp * opp * not_dehyd * same_parent
        a_i, a_j = pair(asgn.reshape(g_n, l_n).float())
        f_asgn = a_i * a_j

        # 5-10: fp32 mass-shift kernels
        k_same = _gauss(mi - mj, sigma)
        s_i = torch.where(pos_i, torch.ones_like(mi), -torch.ones_like(mi))
        k_2h = opp * _gauss(s_i * (mi - mj) - 2.0 * PROTON, sigma)  # m_pos - m_neg = 2 * proton

        mt_i, mt_j = pair(tok(is_metal))
        mb_i, mb_j = pair(tok(is_metal_base))
        ms_i, ms_j = pair(tok(metal_shift))
        k_metal = ((mt_i & mb_j).float() * _gauss(mi - mj - ms_i, sigma)
                   + (mt_j & mb_i).float() * _gauss(mj - mi - ms_j, sigma))

        ta_i, ta_j = pair(tok(ta))
        nb_i, nb_j = pair(tok(na_base))
        ns_i, ns_j = pair(tok(na_shift))
        nd_i, nd_j = pair(tok(is_nadd))
        k_nadd = ((nd_i & (ta_j == nb_i)).float() * _gauss(mi - mj - ns_i, sigma)
                  + (nd_j & (ta_i == nb_j)).float() * _gauss(mj - mi - ns_j, sigma))

        hf_i, hf_j = pair(tok(in_h_family))
        nw_i, nw_j = pair(tok(n_w))
        dn = nw_j - nw_i  # view j lost dn more waters than view i: m_i - m_j = dn * H2O
        k_dehyd = (hf_i & hf_j).float() * same_pol * (dn != 0).float() * _gauss(mi - mj - dn * M_H2O, sigma)

        # neutral mass: the parent formula's exact mass, else the precursor m/z minus the adduct's shift
        m_formula = (parent_counts.double() * torch.tensor(_ELEM_MASS, dtype=torch.float64, device=dev)).sum(-1)
        shift = _tok_table(ADDUCT_MASS_SHIFTS, 0.0, torch.float64, dev)[ti]
        m_prec = precursor_mz.double() - shift
        prec_ok = known & ~dehyd & (precursor_mz.double() > 0)
        has_formula = parent_counts.float().sum(dim=-1) > 0
        m_neu = torch.where(has_formula, m_formula, m_prec).float()
        m_neu_ok = has_formula | prec_ok
        mn_i, mn_j = pair(tok(m_neu))
        mo_i, mo_j = pair(tok(m_neu_ok))
        hfm_i, _ = pair(tok(has_formula))
        # both views formula-based on the same parent, or (no formula) the mean of the two precursor estimates
        m_pair = torch.where(hfm_i, mn_i, 0.5 * (mn_i + mn_j))
        neu_ok = (mo_i & mo_j).float() * torch.where(hfm_i, same_parent, torch.ones_like(same_parent))
        c0_i, c0_j = pair(tok(c0))
        c1_i, c1_j = pair(tok(c1))
        c1ok_i, c1ok_j = pair(tok(c1_ok))
        k_comp = torch.zeros_like(mi.expand(g_n, l_n, l_n))
        for ci, oki in ((c0_i, None), (c1_i, c1ok_i)):
            for cj, okj in ((c0_j, None), (c1_j, c1ok_j)):
                kk = _gauss(mi + mj - (m_pair + ci + cj), sigma_comp)
                if oki is not None:
                    kk = kk * oki.float()
                if okj is not None:
                    kk = kk * okj.float()
                k_comp = torch.maximum(k_comp, kk)
        k_comp = k_comp * opp * not_dehyd * neu_ok

        # 11-12: intensity cues
        log_i = torch.log(inten.reshape(g_n, l_n) + 1e-3)
        li, lj = pair(log_i)
        av_i, av_j = pair(tok(adduct_id.long()))
        unknown_vocab = ADDUCT_VOCAB.index("unknown")
        ce_i, ce_j = pair(tok(ce_norm.float()))
        ok_ce = (~(ce_unknown.float() > 0.5)) & (~(is_stepped.long() > 0))
        okc_i, okc_j = pair(tok(ok_ce))
        same_add = (av_i == av_j) & (av_i != unknown_vocab) & (ta_i >= 0)
        multi_ce = (same_add & (ce_i != ce_j) & okc_i & okc_j).float()
        f_contrast = multi_ce * k_same * torch.tanh(0.5 * (li - lj)) * torch.sign(ce_i - ce_j)
        evidence = torch.stack([f_exact, f_rearr, f_comp, k_same.expand_as(f_exact), k_2h.expand_as(f_exact),
                                k_metal.expand_as(f_exact), k_nadd.expand_as(f_exact), k_dehyd.expand_as(f_exact),
                                k_comp], dim=-1).amax(dim=-1)
        f_sal = evidence * torch.tanh(0.25 * (li + lj) + 1.0)

        feats = torch.stack([
            f_asgn.expand(g_n, l_n, l_n), f_exact, f_rearr, f_comp, k_same.expand(g_n, l_n, l_n),
            k_2h.expand(g_n, l_n, l_n), k_metal.expand(g_n, l_n, l_n), k_nadd.expand(g_n, l_n, l_n),
            k_dehyd.expand(g_n, l_n, l_n), k_comp, f_contrast.expand(g_n, l_n, l_n), f_sal.expand(g_n, l_n, l_n),
        ], dim=-1)
        return feats * xf.unsqueeze(-1)


# --------------------------------------------------------------------------------------------- MA-1A-Joint fusion
class CrossViewFusionLayer(nn.Module):
    """Pre-LN Transformer layer over one molecule's views (CLS + peaks of every view) with a strict `-inf` key mask.

    `out_proj` and the second FFN Linear start at `std=1e-3` (zero bias): the layer starts near identity, yet every
    parameter gets a non-zero gradient on the first step."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.10):
        super().__init__()
        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(float(dropout))
        self.resid_drop = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)), nn.GELU(), nn.Dropout(float(dropout)),
            nn.Linear(int(ffn_dim), self.d_model), nn.Dropout(float(dropout)),
        )
        for lin in (self.out_proj, self.ffn[3]):
            nn.init.normal_(lin.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, key_valid: torch.Tensor, tok_valid: torch.Tensor) -> torch.Tensor:
        """`x (G, L, D)`, `attn_bias (G, H, L, L)`, `key_valid` / `tok_valid` `(G, L)` bool."""
        g_n, seq_len, _ = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(g_n, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias.to(q.dtype)
        logits = logits.masked_fill(~key_valid[:, None, None, :], float("-inf"))  # STRICT -inf key mask
        attn = self.attn_drop(torch.softmax(logits, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view_as(x)
        x = x + self.resid_drop(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        return x * tok_valid.unsqueeze(-1).to(x.dtype)


class CrossViewPeakFusion(nn.Module):
    """MA-1A-Joint: peak-to-peak attention across all views of one molecule.

    Each molecule is one flat sequence of `L = V * (1 + P_eff)` tokens (per view: its CLS, then its peaks). There is no
    view-index encoding, so the output is equivariant to the order of the views. Pairwise attention bias comes from
    three zero-initialised tables: same/cross view, same/cross polarity, and the query/key roles (`2*is_cls_q +
    is_cls_k`). A view tag `MLP([cond_vec, sy_feats])` (final layer `std=1e-3`) is added to the CLS and valid peaks of
    its view. The update is purely residual (no final norm), and masked tokens are zeroed after each layer.

    MA-1A-Joint-Rxn (`use_rxn_pair_bias`): `rxn_attention_bias` adds the learned chemistry bias on cross-view
    peak-peak positions (zero on CLS rows / columns and within a view)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, n_layers: int = 2, dropout: float = 0.10,
                 grad_checkpointing: bool = False, use_rxn_pair_bias: bool = False, rxn_pair_hidden: int = 32):
        super().__init__()
        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.view_tag_proj = nn.Sequential(nn.Linear(self.d_model + N_SY_FEATS, self.d_model), nn.GELU(),
                                           nn.Linear(self.d_model, self.d_model))
        nn.init.normal_(self.view_tag_proj[2].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.view_tag_proj[2].bias)
        self.view_rel_bias = nn.Embedding(2, self.n_heads)  # 0 = cross-view, 1 = same-view
        self.pol_rel_bias = nn.Embedding(2, self.n_heads)   # 0 = cross-polarity, 1 = same-polarity
        self.role_rel_bias = nn.Embedding(4, self.n_heads)  # 2 * is_cls_q + is_cls_k
        for emb in (self.view_rel_bias, self.pol_rel_bias, self.role_rel_bias):
            nn.init.zeros_(emb.weight)
        self.layers = nn.ModuleList(
            [CrossViewFusionLayer(self.d_model, self.n_heads, int(ffn_dim), dropout=dropout) for _ in range(int(n_layers))]
        )
        # MA-1A-Joint-Rxn: learned per-head bias from the 12 chemistry pair features (absent unless enabled, so the
        # MA-1A-Joint state_dict keys are unchanged). The final layer starts at std 1e-3 (near-zero bias).
        self.rxn_pair_mlp: nn.Sequential | None = None
        if use_rxn_pair_bias:
            self.rxn_pair_mlp = nn.Sequential(nn.Linear(N_RXN_FEATS, int(rxn_pair_hidden)), nn.GELU(),
                                              nn.Linear(int(rxn_pair_hidden), self.n_heads))
            nn.init.normal_(self.rxn_pair_mlp[2].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.rxn_pair_mlp[2].bias)

    @staticmethod
    def effective_peaks(peak_mask: torch.Tensor, view_mask: torch.Tensor) -> int:
        """`P_eff = max(1, last valid peak column + 1)` over the valid views of every molecule in the batch."""
        any_col = (peak_mask.bool() & view_mask.bool()[:, :, None]).flatten(0, 1).any(dim=0)
        nz = torch.nonzero(any_col)
        return max(1, int(nz[-1].item()) + 1) if nz.numel() else 1

    def attention_bias(self, polarity_id: torch.Tensor, n_views: int, n_peaks: int) -> torch.Tensor:
        """`(G, H, L, L)` pairwise bias from the three tables via factorized broadcasts (zero CUDA `index_put` atomicAdd)."""
        dev = polarity_id.device
        v_n = int(n_views)
        per = 1 + int(n_peaks)
        l_n = v_n * per
        g_n = int(polarity_id.shape[0])

        # Same/cross view bias (1, H, L, L)
        view_of = torch.arange(v_n, device=dev).repeat_interleave(per)
        sv_w = self.view_rel_bias.weight
        sv_f = (view_of[:, None] == view_of[None, :]).to(sv_w.dtype)
        b_sv = sv_w[0].view(1, -1, 1, 1) + (sv_w[1] - sv_w[0]).view(1, -1, 1, 1) * sv_f.view(1, 1, l_n, l_n)

        # Query/key role bias (1, H, L, L): 0=(peak,peak), 1=(peak,cls), 2=(cls,peak), 3=(cls,cls)
        rw = self.role_rel_bias.weight
        is_cls = (torch.arange(l_n, device=dev) % per == 0).to(rw.dtype)
        q1, k1 = is_cls.view(1, 1, l_n, 1), is_cls.view(1, 1, 1, l_n)
        q0, k0 = 1.0 - q1, 1.0 - k1
        b_role = (
            (q0 * k0) * rw[0].view(1, -1, 1, 1)
            + (q0 * k1) * rw[1].view(1, -1, 1, 1)
            + (q1 * k0) * rw[2].view(1, -1, 1, 1)
            + (q1 * k1) * rw[3].view(1, -1, 1, 1)
        )

        # Same/cross polarity bias computed on (G, V, V) then expanded to (G, H, L, L)
        sp_w = self.pol_rel_bias.weight
        pol = polarity_id.long().clamp(0, 1)
        sp_f = (pol[:, :, None] == pol[:, None, :]).to(sp_w.dtype)
        b_pol_vv = sp_w[0].view(1, -1, 1, 1) + (sp_w[1] - sp_w[0]).view(1, -1, 1, 1) * sp_f.unsqueeze(1)
        b_pol = (
            b_pol_vv[:, :, :, None, :, None]
            .expand(g_n, self.n_heads, v_n, per, v_n, per)
            .reshape(g_n, self.n_heads, l_n, l_n)
        )
        return b_sv + b_role + b_pol

    def rxn_attention_bias(self, rxn_inputs: Mapping[str, torch.Tensor], peak_mask: torch.Tensor, view_mask: torch.Tensor,
                           polarity_id: torch.Tensor, sy_feats: torch.Tensor, p_eff: int) -> torch.Tensor:
        """MA-1A-Joint-Rxn `(G, H, L, L)` chemistry bias, non-zero only on cross-view peak-peak positions.

        The 12 features (`rxn_pair_features`) and the MLP run in float32 with autocast disabled; the output is softly
        bounded to `(-8, 8)` and multiplied by the cross-view valid-pair mask. It is placed on the peak-peak block of
        the `(V, 1 + P_eff) x (V, 1 + P_eff)` layout with a zero pad of the CLS rows / columns (no `index_put`)."""
        assert self.rxn_pair_mlp is not None
        g_n, v_n = view_mask.shape
        sl = slice(0, p_eff)
        missing = [k for k in ("peak_mz", "peak_rel_inten", "assigned_flag", "cand_counts", "cand_valid", "cand_tier",
                               "cand_weights", "adduct_id", "precursor_mz", "parent_counts") if k not in rxn_inputs]
        if missing:
            raise KeyError(f"use_rxn_pair_bias needs {missing} in the batch (tokenize_spectrum outputs `cand_tier` and "
                           f"`parent_counts`; the encoder outputs `cand_weights`)")
        stepped = rxn_inputs.get("is_stepped_ce")
        feats = rxn_pair_features(
            peak_mz=rxn_inputs["peak_mz"][:, :, sl], peak_rel_inten=rxn_inputs["peak_rel_inten"][:, :, sl],
            peak_mask=peak_mask, view_mask=view_mask, assigned_flag=rxn_inputs["assigned_flag"][:, :, sl],
            cand_counts=rxn_inputs["cand_counts"][:, :, sl], cand_valid=rxn_inputs["cand_valid"][:, :, sl],
            cand_tier=rxn_inputs["cand_tier"][:, :, sl], cand_weights=rxn_inputs["cand_weights"][:, :, sl],
            adduct_id=rxn_inputs["adduct_id"], polarity_id=polarity_id, precursor_mz=rxn_inputs["precursor_mz"],
            parent_counts=rxn_inputs["parent_counts"], ce_norm=sy_feats[..., 3], ce_unknown=sy_feats[..., 4],
            is_stepped=stepped if stepped is not None else torch.zeros_like(view_mask, dtype=torch.long),
        )
        l_p = v_n * p_eff
        pm_t = (peak_mask.bool() & view_mask.bool()[:, :, None]).reshape(g_n, l_p)
        view_of = torch.arange(v_n, device=pm_t.device).repeat_interleave(p_eff)
        cross = (pm_t[:, :, None] & pm_t[:, None, :] & (view_of[:, None] != view_of[None, :])).float()
        with torch.autocast(device_type=feats.device.type, enabled=False):
            rb = self.rxn_pair_mlp(feats.float()).float()
            rb = RXN_BIAS_BOUND * torch.tanh(rb / RXN_BIAS_BOUND) * cross.unsqueeze(-1)  # (G, L_p, L_p, H)
            rb = rb.view(g_n, v_n, p_eff, v_n, p_eff, self.n_heads).permute(0, 5, 1, 2, 3, 4)
            rb = F.pad(rb, (1, 0, 0, 0, 1, 0))  # zero CLS row / column: (G, H, V, 1 + P_eff, V, 1 + P_eff)
        per = 1 + p_eff
        return rb.reshape(g_n, self.n_heads, v_n * per, v_n * per)

    def forward(self, cls_out: torch.Tensor, peak_out: torch.Tensor, peak_mask: torch.Tensor, view_mask: torch.Tensor,
                cond_vec: torch.Tensor, polarity_id: torch.Tensor, sy_feats: torch.Tensor,
                rxn_inputs: Mapping[str, torch.Tensor] | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Grouped views in: `cls_out (G,V,D)`, `peak_out (G,V,P,D)`, `peak_mask (G,V,P)`, `view_mask (G,V)`,
        `cond_vec (G,V,D)`, `polarity_id (G,V)`, `sy_feats (G,V,5)`, and with the chemistry bias the grouped
        `rxn_inputs` (see `rxn_attention_bias`). Returns `(cls_fused (G,V,D), peak_fused (G,V,P_eff,D),
        peak_mask_eff (G,V,P_eff))`."""
        vm = view_mask.bool()
        p_eff = self.effective_peaks(peak_mask, vm)
        pm = peak_mask.bool()[:, :, :p_eff] & vm[:, :, None]
        g_n, v_n = vm.shape
        tag = self.view_tag_proj(torch.cat([cond_vec, sy_feats.to(cond_vec.dtype)], dim=-1))  # (G, V, D)
        cls_h = (cls_out + tag) * vm[:, :, None].to(cls_out.dtype)
        peak_h = (peak_out[:, :, :p_eff] + tag[:, :, None, :]) * pm[..., None].to(peak_out.dtype)
        x = torch.cat([cls_h.unsqueeze(2), peak_h], dim=2).reshape(g_n, v_n * (1 + p_eff), -1)
        tok_valid = torch.cat([vm.unsqueeze(2), pm], dim=2).reshape(g_n, v_n * (1 + p_eff))
        key_valid = tok_valid.clone()
        key_valid[:, 0] = key_valid[:, 0] | ~tok_valid.any(dim=1)  # all-False row guard (no NaN softmax)
        bias = self.attention_bias(polarity_id, v_n, p_eff)
        if self.rxn_pair_mlp is not None:
            if rxn_inputs is None:
                raise ValueError("use_rxn_pair_bias needs rxn_inputs")
            bias = bias + self.rxn_attention_bias(rxn_inputs, pm, vm, polarity_id, sy_feats, p_eff)
        for layer in self.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = grad_checkpoint(layer, x, bias, key_valid, tok_valid, use_reentrant=False)
            else:
                x = layer(x, bias, key_valid, tok_valid)
        x = x.reshape(g_n, v_n, 1 + p_eff, -1)
        return x[:, :, 0], x[:, :, 1:], pm


# --------------------------------------------------------------------------------------------- Graphormer checkpointing
class CheckpointedGraphormerLayer(GraphormerGraphEncoderLayer):
    """Same parameters & output as `GraphormerGraphEncoderLayer`; recomputes activations in backward when training."""

    def forward(self, x: torch.Tensor, self_attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return grad_checkpoint(super().forward, x, self_attn_bias, use_reentrant=False)
        return super().forward(x, self_attn_bias)


def enable_graphormer_checkpointing(graphormer: nn.Module) -> int:
    """Swap each encoder layer's class in place (state_dict keys unchanged; deepcopy-safe). Returns layer count."""
    n = 0
    for layer in graphormer.layers:
        if type(layer) is GraphormerGraphEncoderLayer:
            layer.__class__ = CheckpointedGraphormerLayer
            n += 1
        elif isinstance(layer, CheckpointedGraphormerLayer):
            n += 1
    return n


# --------------------------------------------------------------------------------------------- memory banks
class MolIdMemoryBank:
    """FIFO bank of detached molecule embeddings WITH their `mol_idx` (for same-molecule collision masking)."""

    def __init__(self, max_size: int = 256):
        self.max_size = int(max_size)
        self._items: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = deque()
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def push(self, atoms: torch.Tensor, mask: torch.Tensor, glob: torch.Tensor, mol_ids: torch.Tensor) -> None:
        if self.max_size <= 0:
            return
        item = (atoms.detach().cpu(), mask.detach().cpu(), glob.detach().cpu(), mol_ids.detach().cpu().long())
        self._items.append(item)
        self._count += int(item[0].shape[0])
        while self._count - int(self._items[0][0].shape[0]) >= self.max_size and len(self._items) > 1:
            self._count -= int(self._items.popleft()[0].shape[0])

    def get(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not self._items:
            return None
        max_na = max(int(a.shape[1]) for a, _, _, _ in self._items)
        atoms = torch.cat([F.pad(a, (0, 0, 0, max_na - a.shape[1])) for a, _, _, _ in self._items], dim=0)
        masks = torch.cat([F.pad(m, (0, max_na - m.shape[1]), value=False) for _, m, _, _ in self._items], dim=0)
        globs = torch.cat([g for _, _, g, _ in self._items], dim=0)
        ids = torch.cat([i for _, _, _, i in self._items], dim=0)
        return atoms, masks, globs, ids

    def state_dict(self) -> dict[str, Any]:
        return {"max_size": self.max_size, "items": list(self._items)}

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        self.max_size = int(sd["max_size"])
        self._items = deque(tuple(x) for x in sd["items"])
        self._count = sum(int(x[0].shape[0]) for x in self._items)


class ClsMemoryBank:
    """FIFO bank of detached L2-normalized CLS view embeddings with their `mol_idx` (cross-view negatives)."""

    def __init__(self, max_size: int = 256):
        self.max_size = int(max_size)
        self.emb: torch.Tensor | None = None
        self.ids: torch.Tensor | None = None

    def push(self, emb: torch.Tensor, mol_ids: torch.Tensor) -> None:
        if self.max_size <= 0:
            return
        e, i = emb.detach().float().cpu(), mol_ids.detach().cpu().long()
        self.emb = e if self.emb is None else torch.cat([self.emb, e], dim=0)
        self.ids = i if self.ids is None else torch.cat([self.ids, i], dim=0)
        self.emb, self.ids = self.emb[-self.max_size:], self.ids[-self.max_size:]

    def get(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None if self.emb is None else (self.emb, self.ids)

    def state_dict(self) -> dict[str, Any]:
        return {"max_size": self.max_size, "emb": self.emb, "ids": self.ids}

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        self.max_size, self.emb, self.ids = int(sd["max_size"]), sd["emb"], sd["ids"]


# --------------------------------------------------------------------------------------------- the objective
@dataclass(frozen=True)
class MultiViewLossWeights:
    mol_h2_sf: float = 0.65
    view_h2_sf: float = 0.35
    mol_fp_bce: float = 0.65
    view_fp_bce: float = 0.35
    mol_global_infonce: float = 0.15
    cross_view_align: float = 0.10
    align_temperature: float = 0.10

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def joint(cls) -> "MultiViewLossWeights":
        """MA-1A-Joint weights: the molecule terms use the fused / joint-pool scores; the per-view (pre-fusion) terms
        stay as auxiliaries so single-view scoring keeps working."""
        return cls(mol_h2_sf=0.75, view_h2_sf=0.25, mol_fp_bce=0.75, view_fp_bce=0.25)


def _same_formula_ce(logits: torch.Tensor, pos_idx: torch.Tensor, hn_idx: torch.Tensor, hn_valid: torch.Tensor) -> torch.Tensor:
    """Within-formula InfoNCE over `[pos, hn_1..hn_K]` (rows with no valid negative are skipped)."""
    if hn_idx.shape[1] == 0 or not bool(hn_valid.any()):
        return logits.sum() * 0.0
    has = hn_valid.any(dim=1)
    idx = torch.cat([pos_idx.unsqueeze(1), hn_idx.clamp(min=0)], dim=1)
    val = torch.cat([torch.ones_like(hn_valid[:, :1]), hn_valid], dim=1)
    sf = torch.gather(logits, 1, idx).masked_fill(~val, float("-inf"))
    tgt = torch.zeros(int(has.sum().item()), dtype=torch.long, device=logits.device)
    return F.cross_entropy(sf[has], tgt)


def multiview_loss(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    bank: MolIdMemoryBank | None = None,
    cls_bank: ClsMemoryBank | None = None,
    weights: MultiViewLossWeights | None = None,
    fp_pos_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute the MA-1A-Lite objective on one collated (device-resident) multi-view micro-batch.

    The two encoders run under the caller's autocast (bf16 on the GPU). Everything after them (view pooling, the FP
    heads, MaxSim / global scoring, the losses and the cross-view alignment) runs in fp32 with autocast disabled, as
    the live scorer does; `.float()` alone would not stop autocast from running those matmuls in bf16.

    MA-1A-Joint (any of `use_cross_view_fusion`, `use_joint_maxsim`, `use_fused_fp_head` in the model config): the
    molecule terms come from `model.fuse_molecule_views` (the same call the live scorer makes); `weights=None` then
    means `MultiViewLossWeights.joint()`. With every Joint flag off the computation is the MA-1A-Lite one."""
    dev = batch["view_index"].device
    joint = bool(getattr(getattr(model, "cfg", None), "uses_joint_views", False))
    if weights is None:
        weights = MultiViewLossWeights.joint() if joint else MultiViewLossWeights()
    enc = model.encode_spectra(batch["spec_batch"])
    cand = model.encode_molecules(batch["cand_graphs"])
    fused = (model.fuse_molecule_views(enc, batch["spec_batch"], batch["view_index"], batch["view_mask"])
             if joint else None)
    with torch.autocast(device_type=dev.type, enabled=False):
        return _multiview_loss_fp32(model, batch, _to_f32(enc), _to_f32(cand), bank=bank, cls_bank=cls_bank, weights=weights,
                                    fp_pos_weight=fp_pos_weight, fused=_to_f32(fused) if fused is not None else None)


def _to_f32(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in d.items()}


def _multiview_loss_fp32(model, batch, enc, cand, *, bank, cls_bank, weights, fp_pos_weight, fused=None) -> dict[str, torch.Tensor]:
    view_index, view_mask = batch["view_index"], batch["view_mask"].bool()
    vgroup = batch["view_group"].long()
    dev = view_index.device
    cfg = getattr(model, "cfg", None)
    if fused is not None:
        w_fp, w_h2 = fused["w_fp"], fused["w_h2"]
    elif getattr(model, "view_quality_pooler", None) is not None:
        w_fp, w_h2 = model.view_quality_pooler.pool_weights(enc["view_gate_logits"], view_index, view_mask)
    else:
        w_fp = w_h2 = uniform_view_weights(view_mask)
    vi = view_index.clamp(min=0)

    # Head 1: pooled molecule logits + per-view logits
    fp_view = enc["fp_logits"].float()
    if fused is not None and "fp_logits_mol" in fused:
        fp_mol = fused["fp_logits_mol"]
    else:
        fp_mol = torch.einsum("gv,gvb->gb", w_fp, fp_view[vi])
    tgt = batch["fp_targets"].float().to(dev)
    pw = torch.tensor(float(fp_pos_weight), device=dev) if fp_pos_weight != 1.0 else None
    l_mol_fp = F.binary_cross_entropy_with_logits(fp_mol, tgt, pos_weight=pw)
    l_view_fp = F.binary_cross_entropy_with_logits(fp_view, tgt[vgroup], pos_weight=pw)

    # Head 2: candidates (+ bank) scored against every view
    atoms, amask, glob = cand["atom_tokens"], cand["atom_mask"], cand["global_vec"]
    cand_ids = batch["cand_mol_indices"].to(dev).long()
    b = bank.get() if bank is not None else None
    if b is not None:
        b_atoms, b_mask, b_glob, b_ids = (t.to(dev) for t in b)
        na = max(atoms.shape[1], b_atoms.shape[1])
        atoms = torch.cat([F.pad(atoms, (0, 0, 0, na - atoms.shape[1])), F.pad(b_atoms.to(atoms.dtype), (0, 0, 0, na - b_atoms.shape[1]))], 0)
        amask = torch.cat([F.pad(amask, (0, na - amask.shape[1]), value=False), F.pad(b_mask.bool(), (0, na - b_mask.shape[1]), value=False)], 0)
        glob = torch.cat([glob, b_glob.to(glob.dtype)], 0)
        all_ids = torch.cat([cand_ids, b_ids.long()], 0)
    else:
        all_ids = cand_ids
    scale = model.scorer.scale
    if fused is not None and ("pt_joint" in fused or (cfg is not None and cfg.use_cross_view_fusion)):
        # In Joint mode, per-view scores only feed l_view_sf (batch candidates :n_cand, never the memory bank).
        scores = model.scorer.score_all_pairs(
            peak_tokens=enc["peak_tokens"], peak_mask=enc["peak_mask"], peak_weights=enc["peak_weights"],
            spec_global=enc["global_vec"], atom_tokens=cand["atom_tokens"], atom_mask=cand["atom_mask"],
            mol_global=cand["global_vec"],
        )["score"].float()
        view_logits = scores * scale
        if "pt_joint" in fused:
            # Compact each molecule's valid peaks to 0..p_jmax-1 before MaxSim (exact identity, ~3x faster GEMM).
            pt_j, pm_j, pw_j = fused["pt_joint"], fused["pm_joint"], fused["pw_joint"]
            p_jmax = max(1, int(pm_j.sum(dim=1).max().item()))
            if p_jmax < pm_j.shape[1]:
                pack_idx = torch.argsort(pm_j.to(torch.int8), dim=1, descending=True, stable=True)[:, :p_jmax]
                pm_j = torch.gather(pm_j, 1, pack_idx)
                pw_j = torch.gather(pw_j, 1, pack_idx)
                pt_j = torch.gather(pt_j, 1, pack_idx.unsqueeze(-1).expand(-1, -1, pt_j.shape[-1]))
            mol_scores = model.scorer.score_all_pairs(
                peak_tokens=pt_j, peak_mask=pm_j, peak_weights=pw_j,
                spec_global=fused["gv_joint"], atom_tokens=atoms, atom_mask=amask, mol_global=glob,
            )["score"].float()
        else:
            g_n, v_n, p_n, d_i = fused["peak_tokens_fused"].shape
            sv = model.scorer.score_all_pairs(
                peak_tokens=fused["peak_tokens_fused"].reshape(g_n * v_n, p_n, d_i),
                peak_mask=fused["peak_mask_fused"].reshape(g_n * v_n, p_n),
                peak_weights=fused["peak_weights_fused"].reshape(g_n * v_n, p_n),
                spec_global=fused["global_vec_fused"].reshape(g_n * v_n, d_i), atom_tokens=atoms, atom_mask=amask, mol_global=glob,
            )["score"].float().view(g_n, v_n, -1)
            mol_scores = torch.einsum("gv,gvm->gm", w_h2, sv)
    else:
        scores = model.scorer.score_all_pairs(
            peak_tokens=enc["peak_tokens"], peak_mask=enc["peak_mask"], peak_weights=enc["peak_weights"],
            spec_global=enc["global_vec"], atom_tokens=atoms, atom_mask=amask, mol_global=glob,
        )["score"].float()
        view_logits = scores * scale
        mol_scores = torch.einsum("gv,gvm->gm", w_h2, scores[vi])
    mol_logits = mol_scores * scale

    pos = batch["pos_cand_idx"].to(dev).long()
    hn_idx, hn_val = batch["hn_cand_idx"].to(dev).long(), batch["hn_valid"].to(dev).bool()
    mol_ids = batch["mol_indices"].to(dev).long()
    n_cand = cand_ids.shape[0]
    collide = (all_ids[None, :] == mol_ids[:, None])
    collide[torch.arange(collide.shape[0], device=dev), pos] = False
    l_mol_global = F.cross_entropy(mol_logits.masked_fill(collide, -1e4), pos)
    l_mol_sf = _same_formula_ce(mol_logits[:, :n_cand], pos, hn_idx, hn_val)
    l_view_sf = _same_formula_ce(view_logits[:, :n_cand], pos[vgroup], hn_idx[vgroup], hn_val[vgroup])

    # Cross-view CLS alignment (molecules with >= 2 views)
    cls = F.normalize(enc["cls_emb"].float(), dim=-1, eps=1e-6)
    view_mol = mol_ids[vgroup]
    keys, key_ids = cls, view_mol
    cb = cls_bank.get() if cls_bank is not None else None
    if cb is not None:
        keys = torch.cat([cls, cb[0].to(dev)], 0)
        key_ids = torch.cat([view_mol, cb[1].to(dev)], 0)
    n_v = cls.shape[0]
    sim = cls @ keys.T / float(weights.align_temperature)
    same = key_ids[None, :] == view_mol[:, None]
    self_m = torch.zeros_like(same)
    self_m[:, :n_v] = torch.eye(n_v, dtype=torch.bool, device=dev)
    pos_m = same.clone()
    pos_m[:, n_v:] = False  # bank copies of the same molecule are neither positives nor negatives
    pos_m &= ~self_m
    drop = self_m | (same & ~pos_m)
    anchors = pos_m.any(dim=1)
    if bool(anchors.any()):
        logp = torch.log_softmax(sim.masked_fill(drop, float("-inf")), dim=1)
        per = -(logp.masked_fill(~pos_m, 0.0).sum(dim=1) / pos_m.sum(dim=1).clamp(min=1))
        l_align = per[anchors].mean()
    else:
        l_align = cls.sum() * 0.0

    w = weights
    total = (w.mol_h2_sf * l_mol_sf + w.view_h2_sf * l_view_sf + w.mol_fp_bce * l_mol_fp + w.view_fp_bce * l_view_fp
             + w.mol_global_infonce * l_mol_global + w.cross_view_align * l_align)
    return {
        "loss": total, "l_mol_h2_sf": l_mol_sf, "l_view_h2_sf": l_view_sf, "l_mol_fp_bce": l_mol_fp,
        "l_view_fp_bce": l_view_fp, "l_mol_global_infonce": l_mol_global, "l_cross_view_align": l_align,
        "w_fp": w_fp.detach(), "w_h2": w_h2.detach(), "n_align_anchors": anchors.sum().detach(),
        "mol_scores": mol_scores.detach(), "fp_mol": fp_mol.detach(),
        "pos_atoms": cand["atom_tokens"].index_select(0, pos).detach(),
        "pos_mask": cand["atom_mask"].index_select(0, pos).detach(),
        "pos_glob": cand["global_vec"].index_select(0, pos).detach(),
        "cls_views": cls.detach(), "view_mol_ids": view_mol.detach(),
    }


# --------------------------------------------------------------------------------------------- strict warm start
def warm_start_from_checkpoint(model: nn.Module, path: str | Path, *, allowed_missing_prefixes: Sequence[str] = NEW_MODULE_PREFIXES) -> dict[str, Any]:
    """Load a v2 checkpoint into a (possibly larger) model with `strict=False` under an explicit allowlist.

    Raises `ValueError` on any unexpected key, any shape mismatch, or any missing key outside
    `allowed_missing_prefixes`. Returns counts and the list of newly initialised parameter names.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if isinstance(ckpt, Mapping) and "state_dict" in ckpt else ckpt
    own = model.state_dict()
    unexpected = sorted(k for k in sd if k not in own)
    shape_bad = sorted(k for k in sd if k in own and tuple(sd[k].shape) != tuple(own[k].shape))
    missing = sorted(k for k in own if k not in sd)
    not_allowed = [k for k in missing if not any(k.startswith(p) for p in allowed_missing_prefixes)]
    if unexpected or shape_bad or not_allowed:
        raise ValueError(
            f"warm start refused: unexpected={unexpected[:5]} shape_mismatch={shape_bad[:5]} "
            f"missing_not_allowlisted={not_allowed[:5]}"
        )
    res = model.load_state_dict(sd, strict=False)
    if list(res.unexpected_keys) or sorted(res.missing_keys) != missing:
        raise ValueError(f"warm start load disagreed with the pre-check: {res}")
    return {"path": str(path), "n_loaded": len(sd), "n_new": len(missing), "new_keys": missing,
            "source_config": dict(ckpt.get("config", {})) if isinstance(ckpt, Mapping) else {}}


__all__ = [
    "CheckpointedGraphormerLayer", "ClsMemoryBank", "CrossViewFusionLayer", "CrossViewPeakFusion", "MolIdMemoryBank", "MultiViewLossWeights", "N_SY_FEATS",
    "N_RXN_FEATS", "NEW_MODULE_PREFIXES", "RXN_BATCH_KEYS", "RXN_FEATURE_NAMES", "RXN_SPEC_KEYS", "TAU_MAX", "TAU_MIN",
    "VOCAB_TO_TOK_ADDUCT", "ViewQualityPooler", "compute_sy_features", "enable_graphormer_checkpointing",
    "ion_to_neutral_cand_counts", "make_sy_projection", "multiview_loss", "pack_heavy_key", "rxn_pair_features",
    "uniform_view_weights", "vocab_to_tok_adduct", "warm_start_from_checkpoint",
]
