"""Answer-blind, query-local spectral fragment assembly. No data-loading API.

Dummy atoms preserve the donor's hydrogen counts: the exact masses of cut pieces
sum to the intact mass. Reconnecting dummy neighbours conserves that composition.
Spectrum matching is a hypothesis, not an annotated fragmentation mechanism.
"""
from __future__ import annotations
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import combinations
import math
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from predict.class3.generate import Candidate, Relative
from predict.fragments import H_ATOM

ARMS = ('complement', 'loss_paths', 'consensus_core')
MAX_REFERENCES = 80
MAX_CUTS = 24
MAX_CUT_PAIRS = 64
MAX_HEAVY = 64
MAX_ONE = 2400
MAX_TWO = 2400
EXTRA_CAP = 1200
ATTEMPTS = {'complement': 6000, 'loss_paths': 12000, 'consensus_core': 12000}
OPERATIONS = {
 'complement': ('spectra_cut_retain', 'spectra_attach_complement'),
 'loss_paths': ('spectra_cut_retain', 'spectra_loss_attach', 'spectra_loss_attach'),
 'consensus_core': ('spectra_double_cut_retain', 'spectra_consensus_attach', 'spectra_consensus_attach'),
}

@dataclass(frozen=True)
class ObservedSpectrum:
    mz: tuple[float, ...]
    weights: tuple[float, ...]
    carriers: tuple[float, ...]
    # The adapter supplies only numerical observations and charge-carrier hypotheses.

@dataclass(frozen=True)
class Query:
    mass: float
    relatives: tuple[Relative, ...]
    spectra: tuple[ObservedSpectrum, ...]


def distinct_spectra(spectra):
    """Do not let repeated exports of one query acquisition create consensus."""
    out = []
    for s in spectra:
        duplicate = any(s.carriers == v.carriers and len(s.mz) == len(v.mz)
                        and np.allclose(s.mz, v.mz, atol=1e-4, rtol=0)
                        and np.allclose(s.weights, v.weights, atol=1e-4, rtol=0) for v in out)
        if not duplicate:
            out.append(s)
    return tuple(out)

@dataclass
class Fragment:
    smiles: str
    mass: float
    heavy: int
    ports: tuple[int, ...]
    donors: list[Relative] = field(default_factory=list)
    mol: object = field(default=None, repr=False)

@dataclass
class Product:
    candidate: Candidate
    support: float
    traces: list[dict]


def fragment(smiles, donor=None):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    ports = tuple(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0)
    if len(ports) not in (1, 2) or Chem.GetFormalCharge(m) != 0:
        return None
    if any(m.GetAtomWithIdx(i).GetDegree() != 1 or
           m.GetAtomWithIdx(i).GetBonds()[0].GetBondType() != Chem.BondType.SINGLE for i in ports):
        return None
    heavy = sum(a.GetAtomicNum() > 1 for a in m.GetAtoms())
    return Fragment(smiles, float(Descriptors.ExactMolWt(m)), heavy, ports, [] if donor is None else [donor], m)


def pieces(relative, pairs=False):
    m = Chem.MolFromSmiles(relative.smiles)
    if m is None or '.' in relative.smiles or m.GetNumHeavyAtoms() > MAX_HEAVY or Chem.GetFormalCharge(m):
        return []
    Chem.RemoveStereochemistry(m)
    # Canonicalization makes the cut budget independent of input atom ordering.
    m = Chem.MolFromSmiles(Chem.MolToSmiles(m))
    cut = [b.GetIdx() for b in m.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
           and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1][:MAX_CUTS]
    cuts = list(combinations(cut, 2))[:MAX_CUT_PAIRS] if pairs else [(b,) for b in cut]
    out = {}
    for ids in cuts:
        f = Chem.FragmentOnBonds(m, list(ids), addDummies=True, dummyLabels=[(0, 0)] * len(ids))
        for p in Chem.GetMolFrags(f, asMols=True, sanitizeFrags=True):
            np_ = sum(a.GetAtomicNum() == 0 for a in p.GetAtoms())
            if np_ != (2 if pairs else 1):
                continue
            s = Chem.MolToSmiles(p, isomericSmiles=False)
            if s not in out:
                q = fragment(s, relative)
                if q is not None and 2 <= q.heavy <= 48:
                    out[s] = q
    return [out[s] for s in sorted(out)]


def vocabulary(query, need_two):
    bins = ({}, {})
    for r in sorted(query.relatives, key=lambda x: (x.rank, x.key))[:MAX_REFERENCES]:
        for pair in (False, True) if need_two else (False,):
            for f in pieces(r, pair):
                if f.mass >= query.mass:
                    continue
                old = bins[int(pair)].get(f.smiles)
                if old is None:
                    bins[int(pair)][f.smiles] = f
                elif all(x.key != r.key for x in old.donors):
                    old.donors.append(r)
    key = lambda f: (f.donors[0].rank, f.smiles)
    # Explicit vocabulary caps, separate from output and search budgets.
    one = sorted(bins[0].values(), key=key)
    two = sorted(bins[1].values(), key=key)
    return one[:MAX_ONE], two[:MAX_TWO], {'one_uncapped': len(one), 'two_uncapped': len(two),
                                       'one_vocabulary': min(len(one), MAX_ONE), 'two_vocabulary': min(len(two), MAX_TWO)}


def join(parts, links):
    """Connect specified (part, port) pairs and remove every dummy; no new H.

    All ports must be used exactly once. RDKit validates the completed graph.
    """
    offsets, total = [], 0
    combo = None
    for f in parts:
        offsets.append(total)
        total += f.mol.GetNumAtoms()
        combo = Chem.Mol(f.mol) if combo is None else Chem.CombineMols(combo, f.mol)
    rw = Chem.RWMol(combo)
    used = set()
    for (i, pi), (j, pj) in links:
        a, b = offsets[i] + parts[i].ports[pi], offsets[j] + parts[j].ports[pj]
        if a in used or b in used:
            return None
        used.update((a, b))
        na = rw.GetAtomWithIdx(a).GetNeighbors()[0].GetIdx()
        nb = rw.GetAtomWithIdx(b).GetNeighbors()[0].GetIdx()
        rw.AddBond(na, nb, Chem.BondType.SINGLE)
    dummies = {a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0}
    if used != dummies:
        return None
    for i in sorted(dummies, reverse=True):
        rw.RemoveAtom(i)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except (ValueError, RuntimeError):
        return None
    if Chem.GetFormalCharge(m) or len(Chem.GetMolFrags(m)) != 1:
        return None
    mass = float(Descriptors.ExactMolWt(m))
    if abs(mass - sum(p.mass for p in parts)) > 1e-4:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m), mass


class MassIndex:
    def __init__(self, items):
        self.items = sorted(items, key=lambda f: (f.mass, f.smiles))
        self.masses = [f.mass for f in self.items]

    def near(self, mass, tol):
        return self.items[bisect_left(self.masses, mass - tol):bisect_right(self.masses, mass + tol)]


class Evidence:
    def __init__(self, spectra):
        self.spectra = spectra
        self.cache = {}

    def matches(self, mass):
        if mass not in self.cache:
            found = []
            for si, s in enumerate(self.spectra):
                mz = np.asarray(s.mz)
                for carrier in s.carriers:
                    for shift in (-1, 0, 1):
                        ion = mass + carrier + shift * H_ATOM
                        lo, hi = np.searchsorted(mz, [ion - max(.005, ion * 1e-5), ion + max(.005, ion * 1e-5)], side='left')
                        for k in range(int(lo), int(hi)):
                            found.append((si, k, carrier, shift, s.weights[k]))
            self.cache[mass] = tuple(found)
        return self.cache[mass]

    def score(self, mass):
        found = self.matches(mass)
        best = {}
        for si, _, _, _, w in found:
            best[si] = max(best.get(si, 0.), w)
        return sum(best.values()) / max(1, len(self.spectra))

    def spectra_count(self, mass):
        return len({x[0] for x in self.matches(mass)})


def distinct_sources(parts):
    return len({r.key for f in parts for r in f.donors}) >= 2


def proposals(arm, query, one, two, ev, stats):
    tol = query.mass * 5e-6
    one_index = MassIndex(one)
    support_key = lambda f: (-ev.score(f.mass), f.donors[0].rank, f.smiles)
    if arm == 'complement':
        supported = sorted((f for f in one if ev.matches(f.mass)), key=support_key)[:256]
        supported_index = MassIndex(supported)
        stats['supported_fragments'] = len(supported)
        for a in supported:
            for b in sorted(supported_index.near(query.mass-a.mass, tol), key=support_key):
                if a.smiles > b.smiles or not distinct_sources((a,b)):
                    continue
                # Two fragment ions must be distinct observations, not one ambiguous peak counted twice.
                if not any(x[:2] != y[:2] for x in ev.matches(a.mass) for y in ev.matches(b.mass)):
                    continue
                yield (a,b), [((0,0),(1,0))], ev.score(a.mass)+ev.score(b.mass), {'kind':'complement', 'masses':[a.mass,b.mass]}
    elif arm == 'loss_paths':
        anchors = sorted((f for f in one if ev.matches(f.mass)), key=support_key)[:128]
        bridges = MassIndex(f for f in two if f.heavy <= 14)
        seen = set()
        stats['supported_fragments'] = len(anchors)
        intermediates = 0
        for a in anchors:
            for si, pi, carrier, shift, w in sorted(ev.matches(a.mass), key=lambda x:(-x[4],x[:4])):
                s = query.spectra[si]
                for pj in sorted(range(pi+1, len(s.mz)), key=lambda j:(-s.weights[j],s.mz[j])):
                    loss = s.mz[pj] - s.mz[pi]
                    # Same spectrum, charge carrier and H shift across both nodes.
                    dtol = max(.010, (s.mz[pj]+s.mz[pi])*1e-5)
                    for b in sorted(bridges.near(loss, dtol), key=lambda f:(f.donors[0].rank,f.smiles))[:32]:
                        if abs(a.mass+b.mass+carrier+shift*H_ATOM-s.mz[pj]) > max(.005,s.mz[pj]*1e-5):
                            continue
                        tails = sorted(one_index.near(query.mass-a.mass-b.mass, tol), key=support_key)[:64]
                        if not tails:
                            continue
                        ck = (a.smiles,b.smiles)
                        if ck in seen:
                            continue
                        seen.add(ck)
                        intermediates += 1
                        if intermediates > 2048:
                            stats['intermediate_saturated'] = True
                            return
                        for c in tails:
                            if not distinct_sources((a,b,c)):
                                continue
                            for orientation in (0,1):
                                yield (a,b,c), [((0,0),(1,orientation)),((1,1-orientation),(2,0))], w+s.weights[pj]+ev.score(c.mass), {
                                    'kind':'loss_path','spectrum':si,'peaks':[s.mz[pi],s.mz[pj]],'bridge_mass':b.mass,
                                    'precursor_residual':c.mass,'orientation':orientation}
    elif arm == 'consensus_core':
        cores = sorted((f for f in two if f.heavy >= 6 and .25*query.mass <= f.mass <= .85*query.mass
                        and ev.spectra_count(f.mass) >= 2), key=lambda f:(-ev.spectra_count(f.mass),*support_key(f)))[:128]
        tails = sorted((f for f in one if ev.matches(f.mass)),key=support_key)[:256]
        stats['supported_fragments'] = len(cores)
        for core in cores:
            for a in tails:
                for b in sorted(one_index.near(query.mass-core.mass-a.mass,tol),key=support_key)[:64]:
                    if not distinct_sources((core,a,b)):
                        continue
                    for orientation in (0,1):
                        yield (core,a,b), [((0,orientation),(1,0)),((0,1-orientation),(2,0))], ev.score(core.mass)+ev.score(a.mass)+ev.score(b.mass), {
                            'kind':'consensus_core','core_mass':core.mass,'supporting_spectra':ev.spectra_count(core.mass),
                            'tail_masses':[a.mass,b.mass],'orientation':orientation}
    else:
        raise ValueError(arm)


def generate(arm: str, query: Query):
    """Return all valid search products and capped products with truthful provenance.

    A provenance is an executable derivation from an anchor donor: cut away its
    remainder, then attach the other selected pieces. Other donors are retained in
    audit traces, not misreported as independent whole-product derivations.
    """
    if arm not in ARMS or not math.isfinite(query.mass) or query.mass <= 0:
        raise ValueError((arm,query.mass))
    RDLogger.DisableLog('rdApp.*')
    query = Query(query.mass, query.relatives, distinct_spectra(query.spectra))
    if not query.spectra or (arm == 'consensus_core' and len(query.spectra) < 2):
        return [], [], {'one_uncapped':0,'two_uncapped':0,'one_vocabulary':0,'two_vocabulary':0,
                       'spectra':len(query.spectra),'attempts':0,'valid_assemblies':0,
                       'search_saturated':False,'intermediate_saturated':False,'supported_fragments':0,
                       'unique_smiles':0,'valid_metric_candidates':0,'output_saturated':False}
    one, two, stats = vocabulary(query, arm != 'complement')
    ev = Evidence(query.spectra)
    stats.update(spectra=len(query.spectra), attempts=0, valid_assemblies=0, search_saturated=False,
                 intermediate_saturated=False, supported_fragments=0)
    by_smiles = {}
    for parts, links, score, trace in proposals(arm,query,one,two,ev,stats):
        if stats['attempts'] >= ATTEMPTS[arm]:
            stats['search_saturated'] = True
            break
        stats['attempts'] += 1
        joined = join(parts,links)
        if joined is None or abs(joined[1]-query.mass) > query.mass*5e-6:
            continue
        stats['valid_assemblies'] += 1
        smiles, mass = joined
        # The anchor is parts[0]. Its fixed operation sequence actually yields this product.
        prov = [(r.rank,r.key,OPERATIONS[arm],0) for r in parts[0].donors]
        trace = {**trace,'fragments':[f.smiles for f in parts],
                 'donor_keys': [sorted({r.key for r in f.donors}) for f in parts],
                 'links':links}
        if smiles not in by_smiles:
            by_smiles[smiles] = Product(Candidate(smiles,mass,provenance=prov),float(score),[trace])
        else:
            p = by_smiles[smiles]
            p.support = max(p.support,float(score))
            known = {x[:3] for x in p.candidate.provenance}
            p.candidate.provenance.extend(x for x in prov if x[:3] not in known)
            if len(p.traces) < 4:
                p.traces.append(trace)
    # Specificity is counted on the whole sanitized search result, before either cap.
    counts = {}
    for p in by_smiles.values():
        for pr in p.candidate.provenance:
            counts[pr[:3]] = counts.get(pr[:3],0)+1
    for p in by_smiles.values():
        p.candidate.provenance = sorted((a,b,c,counts[(a,b,c)]) for a,b,c,_ in p.candidate.provenance)
    # Official key deduplication; composition is separately checked by the evaluator.
    from predict.merge import metric_key
    from predict.class3.generate import inchikey14
    keyed = {}
    for s,p in sorted(by_smiles.items()):
        k = metric_key(s)
        if k is None:
            continue
        p.candidate.key, p.candidate.inchikey14 = k, inchikey14(s)
        if k not in keyed:
            keyed[k] = p
        else:
            have = keyed[k]
            have.support = max(have.support,p.support)
            known = {pr[:3] for pr in have.candidate.provenance}
            have.candidate.provenance.extend(pr for pr in p.candidate.provenance if pr[:3] not in known)
    raw = sorted(keyed.values(),key=lambda p:(-p.support,min(r[0] for r in p.candidate.provenance),p.candidate.smiles))
    stats.update(unique_smiles=len(by_smiles),valid_metric_candidates=len(raw),output_saturated=len(raw)>EXTRA_CAP)
    return raw, raw[:EXTRA_CAP], stats
