"""The glacier2 scorer (rankers/README.md's contract; results/rankers/glacier2/README.md): GLACIER's simulated spectra
of the same-formula candidates among S4's first G keys, as the glacier scorer, with the simulation energy taken from the
spectrum's measured conditions by an energy policy and with the adducts glacier skips.

Which candidates: glacier's (predict.scorers.glacier._scorer.GlacierScorer.chosen): the first G keys whose heavy-atom
composition occurs at least twice among them, G from Context.extra["glacier_top_positions"] (40 without it).

Which spectra, by family (FAMILY) and what each is compared with (the fragment cut is the compared ion minus
BELOW_PRECURSOR, as glacier's):
  H   [M+H]+ against the [M+H]+ simulation; the [M+H]+ proxies [M+NH4]+ (cut below the [M+H]+ ion), [M-H2O+H]+ and
      [M-2H2O+H]+ (cut below the precursor), as glacier;
  Na  [M+Na]+ against the [M+Na]+ simulation;
  K   [M+K]+ (K_MODE): "direct", GLACIER's [M+K]+ condition embedding (in the vocabulary, never trained); "na", the
      [M+Na]+ embedding with the [M+K]+ ion masses (predict.scorers.glacier2._sim.simulate_as); "off", no value;
  N   the negative spectra (N_MODE), compared with an [M-H]- spectrum below the [M-H]- ion: [M-H]- itself, the formate
      and chloride adducts (the [M-H]- ion is the precursor minus HCOOH or HCl) and [M-H2O-H]- (below the precursor);
      "direct": GLACIER's [M-H]- embedding (in the vocabulary, never trained) with the [M-H]- masses; "shift": the
      [M+H]+ simulation's peaks moved by -2 protons (a deprotonated fragment for each protonated one); "off".
Energy (ENERGY_POLICY, one of POLICIES; policy_energies): the energies each spectrum is compared at, from its
collision_energy_ev list (energy_list: finite values >= 0), rounded to ROUND_EV; FALLBACK_EV where a spectrum lists
none. "fixedE": E eV for every spectrum (glacier's is fixed35); "mol_mean": one energy per molecule and family, the mean
of its spectra's list means; "spec_mean": each spectrum's list mean; "each_mean" / "each_max": each listed energy
simulated and the spectrum's cosines averaged / maxed; "each_sum": the simulations at the listed energies summed (each
scaled to its own base peak, per 0.01 Da bin) and compared once. Instrument: QTOF, as glacier.
Comparison: glacier's cosine (predict.scorers.glacier._scorer.cosine) of the measured spectrum as the pipeline cleaned
it (never cleaned again) and the simulation below the same cut.
Columns: glacier's seven over the H family and Na at this energy policy (glacier2_cos, _cos_max, _cos_rank, _cos_gap,
_cos_z, glacier2_n, glacier2_na_cos), the K family's mean (glacier2_k_cos), the N family's mean, rank, gap and count
(glacier2_neg_*), and every comparable spectrum of either polarity pooled (glacier2_all_*: mean, rank, gap, z, count).
Ranks, gaps and z are within the simulated members of the candidate's formula group; NaN where nothing is simulated or
comparable.

Simulations: run one at a time (batch 1), on the glacier scorer's model and in its store (predict.scorers.glacier's
SCORER, unless another base is given): glacier's [M+H]+ and [M+Na]+ simulations at any energy are made by glacier's own
code and keyed (SMILES, adduct, energy) as glacier keys them, so the two scorers share them and their values are
identical; the new adducts are keyed by their own labels (SIM_LABEL) and appended to the same disk cache
(build/rankers/glacier/sim_cache on the laptop, nothing on Kaggle) by glacier's flush.
"""
from __future__ import annotations

import math
import time

import numpy as np

from clean.adducts import CL, HCOOH, NH4, PROTON
from predict.scorers import Context, MoleculeInput, Scorer
from predict.scorers.glacier._scorer import (BELOW_PRECURSOR, FLOOR, INSTRUMENT, MEASURED_TOP, TOP_POSITIONS, TOP_POSITIONS_KEY,  # noqa: F401
                                             cosine, strongest)

FAMILY = {"[M+H]+": "H", "[M+NH4]+": "H", "[M-H2O+H]+": "H", "[M-2H2O+H]+": "H", "[M+Na]+": "Na", "[M+K]+": "K",
          "[M-H]-": "N", "[M+CH2O2-H]-": "N", "[M+Cl]-": "N", "[M-H2O-H]-": "N"}
ION_LOSS = {"[M+NH4]+": NH4 - PROTON, "[M+CH2O2-H]-": HCOOH, "[M+Cl]-": CL + PROTON}  # precursor - this = the compared ion ([M+H]+ / [M-H]-)
SIM_LABEL = {("H", None): "[M+H]+", ("Na", None): "[M+Na]+", ("K", "direct"): "[M+K]+", ("K", "na"): "[M+K]+@[M+Na]+",
             ("N", "direct"): "[M-H]-", ("N", "shift"): "[M+H]+"}  # the cache's adduct label of each simulation
SIM_ARGS = {"[M+K]+": ("[M+K]+", "[M+K]+"), "[M+K]+@[M+Na]+": ("[M+Na]+", "[M+K]+"), "[M-H]-": ("[M-H]-", "[M-H]-")}  # label -> (embedding, masses)
SHIFT = {("N", "shift"): -2 * PROTON}  # m/z moved after the simulation
POLICIES = ("fixed35", "fixed20", "fixed40", "fixed50", "fixed60", "mol_mean", "spec_mean", "each_mean", "each_max", "each_sum")
ENERGY_POLICY = "fixed35"  # chosen by the energy rule (results/rankers/glacier2/policy_energy.json)
K_MODE, N_MODE = "direct", "shift"  # chosen by the adduct rule (policy_adducts.json)
FALLBACK_EV, ROUND_EV = 35.0, 5.0
COLUMNS = ("glacier2_cos", "glacier2_cos_max", "glacier2_cos_rank", "glacier2_cos_gap", "glacier2_cos_z", "glacier2_n", "glacier2_na_cos",
           "glacier2_k_cos", "glacier2_neg_cos", "glacier2_neg_rank", "glacier2_neg_gap", "glacier2_neg_n",
           "glacier2_all_cos", "glacier2_all_rank", "glacier2_all_gap", "glacier2_all_z", "glacier2_all_n")


def round_ev(x: float) -> float:
    return float(ROUND_EV * math.floor(x / ROUND_EV + 0.5))


def energy_list(ev) -> tuple[float, ...]:
    """A spectrum's listed collision energies (eV): the finite values >= 0 of collision_energy_ev, in order."""
    if ev is None:
        return ()
    try:
        vals = list(np.atleast_1d(np.asarray(ev, dtype=object)))
    except Exception:  # noqa: BLE001
        return ()
    out = []
    for v in vals:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f >= 0:
            out.append(f)
    return tuple(out)


def aggregation(policy: str) -> str:
    return {"each_mean": "mean", "each_max": "max", "each_sum": "sum"}.get(policy, "one")


def policy_energies(policy: str, lists: list[tuple]) -> list[tuple[float, ...]]:
    """The simulation energies of each spectrum of one molecule's family (`lists`: each spectrum's energy_list) under
    `policy`: a tuple per spectrum, ascending."""
    if policy.startswith("fixed"):
        return [(float(policy[5:]),)] * len(lists)
    if policy == "mol_mean":
        means = [float(np.mean(v)) for v in lists if v]
        e = round_ev(float(np.mean(means))) if means else FALLBACK_EV
        return [(e,)] * len(lists)
    if policy == "spec_mean":
        return [(round_ev(float(np.mean(v))),) if v else (FALLBACK_EV,) for v in lists]
    if policy in ("each_mean", "each_max", "each_sum"):
        return [tuple(sorted({round_ev(x) for x in v})) if v else (FALLBACK_EV,) for v in lists]
    raise ValueError(f"energy policy {policy!r}: one of {POLICIES}")


class Spectrum:
    """One comparable spectrum: its family, the simulation label, the energies, the fragment cut, the peaks, the m/z
    shift applied to its simulations and its row's position in the molecule's rows."""
    __slots__ = ("family", "label", "energies", "cut", "mz", "w", "shift", "row")

    def __init__(self, family, label, energies, cut, mz, w, shift=0.0, row=-1):
        self.family, self.label, self.energies, self.cut, self.mz, self.w, self.shift, self.row = family, label, energies, cut, mz, w, shift, row


def mode_of(family: str, k_mode: str | None = None, n_mode: str | None = None) -> str | None:
    """The family's mode: None for H and Na (always simulated), else K_MODE / N_MODE (or the given ones)."""
    if family == "K":
        return k_mode or K_MODE
    if family == "N":
        return n_mode or N_MODE
    return None


def peaks_of(mz, it, precursor_mz, adduct) -> tuple | None:
    """A cleaned row's peaks as glacier compares them (never cleaned again): at or above FLOOR of the base peak, at or
    below the cut (the compared ion minus BELOW_PRECURSOR), the MEASURED_TOP strongest; (cut, mz, unit sqrt weights)."""
    if adduct not in FAMILY or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = float(precursor_mz) - ION_LOSS.get(adduct, 0.0) - BELOW_PRECURSOR
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MEASURED_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:MEASURED_TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w)


def spectra_of(rows, policy: str | None = None, k_mode: str | None = None, n_mode: str | None = None, families=None) -> list[Spectrum]:
    """The molecule's comparable spectra under an energy policy and the K and N modes (module defaults when None)."""
    policy = policy or ENERGY_POLICY
    if rows is None or len(rows) == 0:
        return []
    evs = rows["collision_energy_ev"] if "collision_energy_ev" in rows.columns else [None] * len(rows)
    kept = []
    for n, (mz, it, p, a, ev) in enumerate(zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"], evs)):
        f = FAMILY.get(a) if isinstance(a, str) else None
        if f is None or (families is not None and f not in families):
            continue
        mode = mode_of(f, k_mode, n_mode)
        if mode == "off":
            continue
        pk = peaks_of(mz, it, p, a)
        if pk is not None:
            kept.append((f, mode, energy_list(ev), pk, n))
    out = []
    for fam in ("H", "Na", "K", "N"):
        sub = [x for x in kept if x[0] == fam]
        if not sub:
            continue
        energies = policy_energies(policy, [x[2] for x in sub])
        for (f, mode, _, (cut, mz, w), n), es in zip(sub, energies):
            out.append(Spectrum(f, SIM_LABEL[(f, mode)], es, cut, mz, w, SHIFT.get((f, mode), 0.0), n))
    return out


def summed(sims: list) -> tuple[np.ndarray, np.ndarray]:
    """Simulations at several energies summed: each scaled to its own base peak, intensities added per GLACIER bin
    (0.01 Da), the m/z of the bin's strongest contribution."""
    sims = [s for s in sims if s is not None and len(s[0])]
    if not sims:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([s[0] for s in sims])
    it = np.concatenate([s[1] / s[1].max() for s in sims])
    b = np.floor(mz * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    tot = np.add.reduceat(it, np.flatnonzero(first))
    return mz[first], tot


def spectrum_cosine(sp: Spectrum, sims_at: list, policy: str | None = None) -> float:
    """The spectrum's cosine against its simulations (one per energy, aligned with sp.energies) under the policy's
    aggregation; NaN when no simulation exists."""
    agg = aggregation(policy or ENERGY_POLICY)
    sims_at = [None if s is None else ((s[0] + sp.shift, s[1]) if sp.shift else s) for s in sims_at]
    if agg == "sum":
        mz, it = summed(sims_at)
        return float("nan") if len(mz) == 0 else cosine(sp, mz, it)
    v = [cosine(sp, *s) for s in sims_at if s is not None]
    if not v:
        return float("nan")
    return float(max(v)) if agg == "max" else float(np.mean(v))


def group_stats(values: np.ndarray, comps: np.ndarray, z: bool = True):
    """Rank (1 + members above), gap (the value minus the best other member) and z within each composition group, over
    the members with a value; NaN elsewhere."""
    rank, gap, zz = (np.full(len(values), np.nan) for _ in range(3))
    for c in set(comps.tolist()):
        g = np.flatnonzero((comps == c) & ~np.isnan(values))
        if len(g) == 0:
            continue
        v = values[g]
        rank[g] = 1 + (v[None, :] > v[:, None]).sum(axis=1)
        if len(g) >= 2:
            srt = np.sort(v)
            gap[g] = v - np.where(v == srt[-1], srt[-2], srt[-1])
            sd = v.std()
            zz[g] = (v - v.mean()) / sd if sd > 0 else 0.0
    return rank, gap, zz


class Glacier2Scorer(Scorer):
    name = "glacier2"
    columns = COLUMNS
    version = "1"

    def __init__(self, base=None):
        self.base = base  # the glacier scorer whose model and simulation store are shared (glacier's SCORER by default)
        self.cos: dict = {}
        self.timing = {"simulations": 0, "simulate_s": 0.0, "compare_s": 0.0}

    def prepare(self, ctx: Context) -> None:
        if self.base is None:
            from predict.scorers.glacier._scorer import SCORER as base
            self.base = base
        self.base.prepare(ctx)

    def simulate(self, pairs, log=print) -> None:
        """The (SMILES, label, energy) simulations the store lacks: glacier's own adducts through glacier's simulate (the
        same values glacier makes), the others through simulate_as; one at a time, appended to the disk cache."""
        b = self.base
        todo = [p for p in dict.fromkeys(pairs) if p not in b.sims]
        if not todo:
            return
        t = time.time()
        own = [p for p in todo if p[1] in ("[M+H]+", "[M+Na]+")]
        if own:
            b.simulate(own, log)
        from ._sim import simulate_as
        rest = [p for p in todo if p[1] not in ("[M+H]+", "[M+Na]+")]
        for n, (s, a, e) in enumerate(rest):
            embed, mass = SIM_ARGS[a]
            sim = simulate_as(b.model, s, float("nan") if e < 0 else e, embed, mass, INSTRUMENT, device=b.device)
            b.sims[(s, a, e)] = None if sim is None else strongest(sim.mz, sim.intensity)
            b.new.append((s, a, e))
            if (n + 1) % 2000 == 0:
                log(f"glacier2: {n + 1:,}/{len(rest):,} simulations of new adducts ({time.time() - t:.0f} s)")
                b.flush()
        if rest:
            b.flush()
        secs = time.time() - t
        self.timing["simulations"] += len(todo)
        self.timing["simulate_s"] += secs
        log(f"glacier2: {len(todo):,} simulations ({len(own):,} [M+H]+ / [M+Na]+, {len(rest):,} other) in {secs:.1f} s ({1000 * secs / len(todo):.1f} ms each)")

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        b = self.base
        g = int((getattr(ctx, "extra", None) or {}).get(TOP_POSITIONS_KEY, TOP_POSITIONS))
        plan = []
        for m in molecules:
            spectra = spectra_of(m.rows)
            idx = b.chosen(m, g) if spectra else []
            plan.append((m, spectra, idx))
        self.simulate([(m.smiles[i], sp.label, e) for m, spectra, idx in plan for i in idx for sp in spectra for e in sp.energies], ctx.log)
        t = time.time()
        col = {c: j for j, c in enumerate(COLUMNS)}
        out = {}
        for m, spectra, idx in plan:
            X = np.full((len(m.keys), len(COLUMNS)), np.nan)
            if idx:
                sig = (m.molecule_id, ENERGY_POLICY, K_MODE, N_MODE,
                       tuple((sp.label, sp.energies, sp.shift, len(sp.mz), float(sp.mz.sum())) for sp in spectra))
                cos = np.full((len(idx), len(spectra)), np.nan)
                for r, i in enumerate(idx):
                    ck = (sig, m.smiles[i])
                    if ck not in self.cos:
                        self.cos[ck] = np.array([spectrum_cosine(sp, [b.sims[(m.smiles[i], sp.label, e)] for e in sp.energies]) for sp in spectra])
                    cos[r] = self.cos[ck]
                fam = np.array([sp.family for sp in spectra])
                comps = np.array([b.comp[m.smiles[i]] for i in idx], dtype=object)
                rows = np.array(idx)

                def mean_of(mask):
                    c = np.where(mask[None, :], cos, np.nan)
                    n = (~np.isnan(c)).sum(axis=1)
                    return np.where(n > 0, np.nansum(c, axis=1) / np.maximum(n, 1), np.nan), n, c

                h, nh, ch = mean_of(fam == "H")
                X[rows, col["glacier2_cos"]] = h
                X[rows, col["glacier2_cos_max"]] = np.where(nh > 0, np.max(np.where(np.isnan(ch), -np.inf, ch), axis=1), np.nan)
                X[rows, col["glacier2_n"]] = np.where(nh > 0, nh, np.nan)
                rk, gp, zz = group_stats(h, comps)
                X[rows, col["glacier2_cos_rank"]], X[rows, col["glacier2_cos_gap"]], X[rows, col["glacier2_cos_z"]] = rk, gp, zz
                X[rows, col["glacier2_na_cos"]] = mean_of(fam == "Na")[0]
                X[rows, col["glacier2_k_cos"]] = mean_of(fam == "K")[0]
                ng, nn, _ = mean_of(fam == "N")
                X[rows, col["glacier2_neg_cos"]] = ng
                X[rows, col["glacier2_neg_n"]] = np.where(nn > 0, nn, np.nan)
                rk, gp, _ = group_stats(ng, comps)
                X[rows, col["glacier2_neg_rank"]], X[rows, col["glacier2_neg_gap"]] = rk, gp
                al, na, _ = mean_of(np.ones(len(spectra), bool))
                X[rows, col["glacier2_all_cos"]] = al
                X[rows, col["glacier2_all_n"]] = np.where(na > 0, na, np.nan)
                rk, gp, zz = group_stats(al, comps)
                X[rows, col["glacier2_all_rank"]], X[rows, col["glacier2_all_gap"]], X[rows, col["glacier2_all_z"]] = rk, gp, zz
            out[m.molecule_id] = X
        self.timing["compare_s"] += time.time() - t
        return out


SCORER = Glacier2Scorer()
