"""Answer-blind fragment recombination. No files, labels, pools or learned vocabulary.

Fragments retain dummy bonds, so their exact masses add without hydrogen correction.
Each call builds its vocabulary only from the supplied visible relatives.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import combinations, permutations
import time

from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from predict.class3.generate import Candidate, Relative

ARMS = ('single_cut', 'brics_linker', 'scaffold_graft')
SETTINGS = {
    'single_cut': {'parents': 64, 'bonds': 48},
    'brics_linker': {'parents': 64, 'bonds': 16, 'cuts': 64},
    'scaffold_graft': {'parents': 96, 'attachments': 4, 'distance_slack': 1},
}
MAX_ATTEMPTS = 20000
MAX_RAW = 6000
MAX_NEW = 1000
PPM = 5.
COMPATIBLE = {frozenset((int(a.rstrip('ab')), int(b.rstrip('ab'))))
              for group in BRICS.reactionDefs for a, b, bond in group if bond == '-'}


@dataclass
class Block:
    mol: object
    smiles: str
    mass: float
    # dummy index, neighbour index, original atom index, own BRICS label
    ports: tuple


@dataclass
class Plan:
    relative: Relative
    core: Block
    sides: tuple[Block, ...]
    # one side per core port; all sides have exactly one port
    signature: tuple = ()
    distances: tuple = ()

    @property
    def side_mass(self):
        return sum(s.mass for s in self.sides)


def parse(smiles):
    if not isinstance(smiles, str) or '.' in smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None or any(a.GetIsotope() or a.GetAtomicNum() == 0 for a in m.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(m)
    # Canonicalise atom ordering before bounded cut enumeration.
    m = Chem.MolFromSmiles(Chem.MolToSmiles(m))
    for a in m.GetAtoms():
        a.SetIntProp('original_index', a.GetIdx())
    return m


def split(mol, bonds, labels=None):
    """Cut single, non-ring edges, retaining explicit typed exit ports."""
    cuts = [mol.GetBondWithIdx(i) for i in bonds]
    if any(b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE for b in cuts):
        return ()
    f = Chem.FragmentOnBonds(mol, list(bonds), dummyLabels=[(0, 0)] * len(bonds))
    # RDKit appends two dummies per bond: first connects to the bond's end.
    for ix, b in enumerate(cuts):
        for off, atom_index in enumerate((b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            d = f.GetAtomWithIdx(mol.GetNumAtoms() + 2 * ix + off)
            d.SetIntProp('cut_id', ix)
            d.SetIntProp('brics', int((labels or {}).get((b.GetIdx(), atom_index), 0)))
    out = []
    for piece in Chem.GetMolFrags(f, asMols=True):
        ports = []
        for a in piece.GetAtoms():
            if a.GetAtomicNum() == 0:
                n = a.GetNeighbors()[0]
                ports.append((a.GetIdx(), n.GetIdx(), n.GetIntProp('original_index'), a.GetIntProp('brics')))
        ports.sort(key=lambda p: piece.GetAtomWithIdx(p[0]).GetIntProp('cut_id'))
        out.append(Block(piece, Chem.MolToSmiles(piece), float(Descriptors.ExactMolWt(piece)), tuple(ports)))
    return tuple(out)


def plans_for(relative, arm):
    m = parse(relative.smiles)
    if m is None:
        return [], {'parents_invalid': 1}
    cfg = SETTINGS[arm]
    plans, stats = [], {'parents_valid': 1, 'fragment_budget_saturated': 0}
    bonds = [b.GetIdx() for b in m.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if arm == 'single_cut':
        stats['fragment_budget_saturated'] = int(len(bonds) > cfg['bonds'])
        for bi in bonds[:cfg['bonds']]:
            pieces = split(m, [bi])
            if len(pieces) != 2:
                continue
            for core, side in (pieces, pieces[::-1]):
                # Replacement preserves the element/aromaticity at the severed side's exit.
                atom = side.mol.GetAtomWithIdx(side.ports[0][1])
                plans.append(Plan(relative, core, (side,), ((atom.GetAtomicNum(), atom.GetIsAromatic()),)))
    elif arm == 'brics_linker':
        types = {}
        for (a, b), (ta, tb) in BRICS.FindBRICSBonds(m):
            bi = m.GetBondBetweenAtoms(a, b).GetIdx()
            if bi in bonds:
                types[(bi, a)], types[(bi, b)] = int(ta), int(tb)
        eligible = sorted({b for b, a in types})
        pairs = list(combinations(eligible[:cfg['bonds']], 2))
        stats['fragment_budget_saturated'] = int(len(eligible) > cfg['bonds'] or len(pairs) > cfg['cuts'])
        for pair in pairs[:cfg['cuts']]:
            pieces = split(m, pair, types)
            central = [x for x in pieces if len(x.ports) == 2]
            if len(pieces) != 3 or len(central) != 1:
                continue
            core = central[0]
            sides = []
            for p in core.ports:
                cut = core.mol.GetAtomWithIdx(p[0]).GetIntProp('cut_id')
                sides.append(next(x for x in pieces if len(x.ports) == 1 and
                                  x.mol.GetAtomWithIdx(x.ports[0][0]).GetIntProp('cut_id') == cut))
            plans.append(Plan(relative, core, tuple(sides)))
    else:
        scaffold = MurckoScaffold.GetScaffoldForMol(m)
        if not scaffold.GetNumAtoms():
            return [], stats
        indices = set(m.GetSubstructMatch(scaffold))
        exits = [b.GetIdx() for b in m.GetBonds() if (b.GetBeginAtomIdx() in indices) != (b.GetEndAtomIdx() in indices)]
        if not 1 <= len(exits) <= cfg['attachments'] or not set(exits) <= set(bonds):
            return [], stats
        pieces = split(m, exits)
        centers = [x for x in pieces if any(a.GetAtomicNum() and a.GetIntProp('original_index') in indices for a in x.mol.GetAtoms())]
        if len(centers) != 1 or len(pieces) != len(exits) + 1:
            return [], stats
        core = centers[0]
        sides = []
        for p in core.ports:
            cut = core.mol.GetAtomWithIdx(p[0]).GetIntProp('cut_id')
            sides.append(next(x for x in pieces if x is not core and len(x.ports) == 1 and
                              x.mol.GetAtomWithIdx(x.ports[0][0]).GetIntProp('cut_id') == cut))
        sig = tuple((core.mol.GetAtomWithIdx(p[1]).GetAtomicNum(), core.mol.GetAtomWithIdx(p[1]).GetIsAromatic()) for p in core.ports)
        dist = Chem.GetDistanceMatrix(core.mol)
        distances = tuple(tuple(int(dist[p[1], q[1]]) for q in core.ports) for p in core.ports)
        plans.append(Plan(relative, core, tuple(sides), sig, distances))
    # Avoid equivalent cuts without merging provenance across parents.
    unique = {}
    for p in plans:
        key = (p.core.smiles, tuple(s.smiles for s in p.sides), p.signature, p.distances,
               tuple(x[3] for x in p.core.ports), tuple(s.ports[0][3] for s in p.sides))
        unique.setdefault(key, p)
    return [unique[k] for k in sorted(unique)], stats


def join(core, sides, mapping):
    """Connect side i to core port mapping[i], and remove every dummy atom."""
    mol = Chem.Mol(core.mol)
    links = []
    for i, side in enumerate(sides):
        offset = mol.GetNumAtoms()
        mol = Chem.CombineMols(mol, side.mol)
        links.append((core.ports[mapping[i]][1], offset + side.ports[0][1]))
    rw = Chem.RWMol(mol)
    for a, b in links:
        rw.AddBond(a, b, Chem.BondType.SINGLE)
    for i in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), reverse=True):
        rw.RemoveAtom(i)
    q = rw.GetMol()
    try:
        Chem.SanitizeMol(q)
    except Exception:
        return None
    if any(a.GetNumRadicalElectrons() for a in q.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(q)
    return q


def assembly(mass: float, relatives: list[Relative], arm: str):
    """Return valid mass-compatible candidates and operational diagnostics only.

    There is deliberately no job, answer, formula, fingerprint, group or ID input.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    relatives = sorted(relatives, key=lambda r: (r.rank, r.key, r.smiles))
    started = time.monotonic()
    stats = {'parents_received': len(relatives), 'parents_selected': min(len(relatives), SETTINGS[arm]['parents']),
             'parents_valid': 0, 'parents_invalid': 0, 'fragment_budget_saturated': 0,
             'attempts': 0, 'mass_matches': 0, 'valid_products': 0, 'invalid_products': 0,
             'attempt_budget_saturated': False, 'raw_budget_saturated': False}
    plans = []
    for rel in relatives[:SETTINGS[arm]['parents']]:
        ps, st = plans_for(rel, arm)
        plans.extend(ps)
        for k, v in st.items():
            stats[k] += v
    stats['plans'] = len(plans)
    if arm == 'single_cut':
        donors = sorted(plans, key=lambda p: (p.sides[0].mass, p.relative.rank, p.core.smiles, p.sides[0].smiles))
        masses = [p.sides[0].mass for p in donors]
    else:
        donors = sorted(plans, key=lambda p: (p.core.mass, p.relative.rank, p.core.smiles, tuple(s.smiles for s in p.sides)))
        masses = [p.core.mass for p in donors]
    products = {}
    tol = mass * PPM * 1e-6
    exhausted = False
    for recipient in plans:
        deficit = mass - (recipient.core.mass if arm == 'single_cut' else recipient.side_mass)
        lo, hi = bisect_left(masses, deficit - tol - 1e-8), bisect_right(masses, deficit + tol + 1e-8)
        for donor in donors[lo:hi]:
            if recipient.relative.key == donor.relative.key:
                continue
            stats['mass_matches'] += 1
            if arm == 'single_cut':
                if recipient.signature != donor.signature:
                    continue
                core, sides, maps = recipient.core, donor.sides, [(0,)]
            else:
                core, sides = donor.core, recipient.sides
                if len(core.ports) != len(sides):
                    continue
                maps = permutations(range(len(sides)))
            for mapping in maps:
                if arm == 'brics_linker' and any(frozenset((s.ports[0][3], core.ports[mapping[i]][3])) not in COMPATIBLE for i, s in enumerate(sides)):
                    continue
                if arm == 'scaffold_graft':
                    if recipient.core.smiles == donor.core.smiles:
                        continue
                    if any(recipient.signature[i] != donor.signature[mapping[i]] for i in range(len(sides))):
                        continue
                    if any(abs(recipient.distances[i][j] - donor.distances[mapping[i]][mapping[j]]) > SETTINGS[arm]['distance_slack']
                           for i, j in combinations(range(len(sides)), 2)):
                        continue
                if stats['attempts'] >= MAX_ATTEMPTS:
                    stats['attempt_budget_saturated'] = exhausted = True
                    break
                stats['attempts'] += 1
                q = join(core, sides, mapping)
                if q is None or abs(Descriptors.ExactMolWt(q) - mass) > tol:
                    stats['invalid_products'] += 1
                    continue
                expected_charge = Chem.GetFormalCharge(core.mol) + sum(Chem.GetFormalCharge(s.mol) for s in sides)
                if Chem.GetFormalCharge(q) != expected_charge:
                    stats['invalid_products'] += 1
                    continue
                stats['valid_products'] += 1
                smiles = Chem.MolToSmiles(q)
                record = {'recipient': recipient.relative.key, 'recipient_rank': recipient.relative.rank,
                          'donor': donor.relative.key, 'donor_rank': donor.relative.rank,
                          'core': core.smiles, 'sides': [s.smiles for s in sides], 'mapping': list(mapping)}
                if smiles not in products:
                    products[smiles] = {'smiles': smiles, 'mass': float(Descriptors.ExactMolWt(q)), 'sources': [record]}
                elif record not in products[smiles]['sources']:
                    products[smiles]['sources'].append(record)
                if len(products) >= MAX_RAW:
                    stats['raw_budget_saturated'] = exhausted = True
                    break
            if exhausted:
                break
        if exhausted:
            break
    stats['distinct_smiles'] = len(products)
    stats['seconds'] = time.monotonic() - started
    return [products[s] for s in sorted(products)], stats


def priority(record):
    """Fixed source-rank preorder, independent of structure truth and fitted labels."""
    return min((max(p['recipient_rank'], p['donor_rank']), p['recipient_rank'] + p['donor_rank'])
               for p in record['sources']) + (record['smiles'],)
