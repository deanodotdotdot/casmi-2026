"""Candidate-specific fragment detail and individual diagnostic-loss evidence.

Experimental scorer; see results/missing_features/candidate.md. Enumeration and
peak selection are frag2's, with no second cleaning. Raw measurements are averaged
over usable spectra, then centred within the current list's heavy-atom formula
groups. Missing structures/spectra remain NaN. No labels or fitted loss tables.
"""
from __future__ import annotations

from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from predict.scorers import Scorer
from predict.scorers import frag2 as F

DETAIL = ("expl_lin", "expl_sqrt", "tight_lin", "tight_sqrt", "top3", "top5",
          "top10", "high", "low", "one_cut", "two_cut_only", "error_mean_mda",
          "error_signed_mda", "unshifted_share")
LOSSES = tuple(f"{name}_{kind}" for name in F.LOSSES for kind in ("agree", "conflict"))
RAW = DETAIL + LOSSES
COLUMNS = tuple(f"fragdetail_{name}{suffix}" for suffix in ("", "_center") for name in RAW)
DETAIL_COLUMNS = tuple(c for c in COLUMNS if c.removeprefix("fragdetail_").removesuffix("_center") in DETAIL)
LOSS_COLUMNS = tuple(c for c in COLUMNS if c not in DETAIL_COLUMNS)


@lru_cache(maxsize=8192)
def structure(smiles):
    return F.structure(smiles)


def residuals(peaks, masses):
    """Signed observed-minus-theoretical distance to the nearest ion; NaN if none."""
    if not len(masses):
        return np.full(len(peaks), np.nan)
    masses = np.sort(masses)
    j = np.searchsorted(masses, peaks)
    left = peaks - masses[np.clip(j - 1, 0, len(masses) - 1)]
    right = peaks - masses[np.clip(j, 0, len(masses) - 1)]
    return np.where(np.abs(left) <= np.abs(right), left, right)


def spectrum_detail(s, sp):
    masses = np.concatenate([s.frag[:, None] + F.SHIFTS[None, :] * F.H_ATOM + carrier
                             for carrier in sp.carriers], axis=1)
    err = residuals(sp.mz, masses.ravel())
    loose = np.maximum(.012, sp.mz * 1e-5)
    tight = np.maximum(.005, sp.mz * 1e-5)
    hit, thit = np.abs(err) <= loose, np.abs(err) <= tight
    one = np.abs(residuals(sp.mz, masses[s.frag_kind == 1].ravel())) <= loose
    two = np.abs(residuals(sp.mz, masses[s.frag_kind != 1].ravel())) <= loose
    unshifted = np.concatenate([s.frag + carrier for carrier in sp.carriers])
    unshifted = np.abs(residuals(sp.mz, unshifted)) <= loose
    linear = sp.w ** 2
    linear /= linear.sum()
    order = np.argsort(-linear, kind="stable")
    high = sp.mz >= .5 * (sp.hi + F.BELOW_PRECURSOR)
    matched = float(linear[hit].sum())
    return np.array([
        matched, sp.w[hit].sum(), linear[thit].sum(), sp.w[thit].sum(),
        *[hit[order[:k]].mean() for k in (3, 5, 10)],
        linear[hit & high].sum(), linear[hit & ~high].sum(),
        linear[one].sum(), linear[two & ~one].sum(),
        np.average(np.abs(err[hit]) * 1000, weights=linear[hit]) if hit.any() else np.nan,
        np.average(err[hit] * 1000, weights=linear[hit]) if hit.any() else np.nan,
        linear[unshifted].sum() / matched if matched else np.nan,
    ])


def raw_features(rows, smiles):
    """Candidate-independent raw rows and composition; reusable across candidate lists."""
    specs = F.spectra_of(rows)
    structs = [structure(s) for s in smiles]
    compositions = [s.composition if s is not None else None for s in structs]
    out = np.full((len(smiles), len(RAW)), np.nan)
    if not specs:
        return out, compositions
    observed = np.mean([F.loss_strengths(sp) for sp in specs], axis=0)
    for i, s in enumerate(structs):
        if s is None:
            continue
        per = np.array([spectrum_detail(s, sp) for sp in specs])
        count = np.isfinite(per).sum(axis=0)
        out[i, :len(DETAIL)] = np.divide(np.nansum(per, axis=0), count,
                                        out=np.full(len(DETAIL), np.nan), where=count > 0)
        capable = s.groups @ F.LOSS_GROUPS.T > 0
        out[i, len(DETAIL):] = np.column_stack((observed * capable, observed * ~capable)).ravel()
    return out, compositions


def centered(raw, compositions, keys):
    """Raw plus finite-value group means subtracted; canonical key order for sums."""
    delta = np.full_like(raw, np.nan)
    for formula in sorted({c for c in compositions if c is not None}):
        idx = sorted((i for i, c in enumerate(compositions) if c == formula), key=lambda i: keys[i])
        block = raw[idx]
        count = np.isfinite(block).sum(axis=0)
        mean = np.divide(np.nansum(block, axis=0), count,
                         out=np.full(raw.shape[1], np.nan), where=count > 0)
        delta[idx] = block - mean
    return np.column_stack((raw, delta))


def score_one(mol):
    raw, compositions = raw_features(mol.rows, mol.smiles)
    return centered(raw, compositions, mol.keys)


class FragDetail(Scorer):
    name = "fragdetail"
    columns = COLUMNS
    uses_library = False
    version = "0"

    def score(self, molecules, ctx):
        if ctx.processes <= 1:
            values = [score_one(m) for m in molecules]
        else:
            with get_context("spawn").Pool(ctx.processes) as pool:
                values = pool.map(score_one, molecules)
        return {m.molecule_id: v for m, v in zip(molecules, values)}


SCORER = FragDetail()
