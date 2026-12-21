"""Experimental generators; no answer structures or labels enter these functions.

They reuse the shipped generator's mass, charge, sanitation and product limits.
These are research implementations, not registered serving variants.
"""
from __future__ import annotations

import copy
import itertools
from functools import lru_cache

import numpy as np

from predict.class3.channel import preorder
from predict.class3.generate import Candidate, EditTable, Generator, Relative

ARMS = (
    "mass_feasible", "diverse_relatives", "fragment_preselection",
    "conjugate_core", "conjugate_exchange", "triple_core",
    "positional_isomers", "backbone_homologation", "heteroatom_exchange", "ring_topology",
)
CORE = {"CH2", "O", "CH2O", "H2", "H2O", "C2H2O", "C6H10O5", "C6H10O4", "C5H8O4", "C6H8O6", "C5H8", "SO3", "CO2"}


def extended_table(arm):
    t = EditTable()
    core = [i for i, e in enumerate(t.edits) if e.family in CORE]
    other = [i for i, e in enumerate(t.edits) if e.family not in CORE]
    combos = list(t.combos)
    if arm == "conjugate_core":
        combos += [(i, j) for i in core for j in other]
    elif arm == "conjugate_exchange":
        combos += [(i, j) for i in other for j in other
                   if t.edits[i].direction == "remove" and t.edits[j].direction == "add"
                   and t.edits[i].family != t.edits[j].family]
    elif arm == "triple_core":
        small = [i for i in core if t.edits[i].family in {"CH2", "O", "H2", "C2H2O"}]
        combos += [c for c in itertools.combinations_with_replacement(small, 3)
                   if not any(t.edits[i].family == t.edits[j].family and t.edits[i].direction != t.edits[j].direction
                              for i, j in itertools.combinations(c, 2))]
    combos = sorted(set(combos))
    mass = np.array([sum(t.edits[i].mass for i in c) for c in combos])
    order = sorted((i for i, m in enumerate(mass) if abs(m) >= .5), key=lambda i: (mass[i], len(combos[i]), combos[i]))
    t.combos = [combos[i] for i in order]
    t.combo_mass = mass[order]
    return t


class ExtendedGenerator(Generator):
    def apply_combo(self, smiles, combo):
        if len(combo) <= 2:
            return super().apply_combo(smiles, combo)
        out = set()
        for order in sorted(set(itertools.permutations(combo))):
            current = (smiles,)
            for step, edit in enumerate(order):
                products = {p for s in current for p in self.apply(s, edit)}
                cap = self.max_products if step == len(order) - 1 else self.max_intermediate
                current = tuple(sorted(products)[:cap])
            out.update(current)
        return tuple(sorted(out)[:self.max_products])


def merge_candidates(*parts):
    out = {}
    for part in parts:
        for c in part:
            if c.smiles not in out:
                out[c.smiles] = copy.deepcopy(c)
            else:
                have = set(out[c.smiles].provenance)
                out[c.smiles].provenance.extend(p for p in c.provenance if p not in have)
    return [out[s] for s in sorted(out)]


def feasible_relatives(gen, mass, rels, limit=20):
    out = []
    for r in rels:
        p = gen.parsed(r.smiles)
        if p is not None and gen.table.match(mass - p[1], mass * 5e-6):
            out.append(r)
        if len(out) == limit:
            break
    return out


def diverse_relatives(rels, limit=20):
    from predict.scorers.analogue import fingerprint, tanimoto
    selected, fps = [], []
    for r in rels:
        f = fingerprint(r.smiles)
        if f is None:
            continue
        if fps and float(tanimoto(f[None, :], np.stack(fps)).max()) >= .8:
            continue
        selected.append(r)
        fps.append(f)
        if len(selected) == limit:
            return selected
    keys = {r.key for r in selected}
    return (selected + [r for r in rels if r.key not in keys])[:limit]


@lru_cache(maxsize=20000)
def graph_products(smiles, mode):
    """Graph edits with no answer input. Return (SMILES, exact mass, operation)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or "." in smiles:
        return ()
    Chem.RemoveStereochemistry(mol)
    charge = Chem.GetFormalCharge(mol)
    original = Chem.MolToSmiles(mol)
    out = {}

    def add(rw, operation):
        try:
            q = rw.GetMol()
            Chem.SanitizeMol(q)
            if Chem.GetFormalCharge(q) != charge or len(Chem.GetMolFrags(q)) != 1:
                return
            Chem.RemoveStereochemistry(q)
            s = Chem.MolToSmiles(q)
            if s != original:
                out[s] = (s, float(Descriptors.ExactMolWt(q)), operation)
        except Exception:
            return  # invalid valence/charge/connectivity is never a candidate

    if mode == "positional_isomers":
        for atom in mol.GetAtoms():
            # Move a terminal OH, NH2 or methyl, preserving the whole heavy graph's composition.
            if atom.GetDegree() != 1 or (atom.GetAtomicNum(), atom.GetTotalNumHs()) not in {(8, 1), (7, 2), (6, 3)}:
                continue
            i, old = atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()
            if mol.GetBondBetweenAtoms(i, old).GetBondType() != Chem.BondType.SINGLE:
                continue
            for dest in mol.GetAtoms():
                j = dest.GetIdx()
                if j in (i, old) or dest.GetAtomicNum() != 6 or dest.GetTotalNumHs() < 1:
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(i, old)
                rw.AddBond(i, j, Chem.BondType.SINGLE)
                add(rw, "terminal group relocation")
    elif mode == "backbone_homologation":
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            if bond.GetBondType() == Chem.BondType.SINGLE and a.GetAtomicNum() == b.GetAtomicNum() == 6:
                rw = Chem.RWMol(mol)
                i, j = a.GetIdx(), b.GetIdx()
                k = rw.AddAtom(Chem.Atom(6))
                rw.RemoveBond(i, j)
                rw.AddBond(i, k, Chem.BondType.SINGLE)
                rw.AddBond(k, j, Chem.BondType.SINGLE)
                add(rw, "internal methylene insertion")
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6 or atom.GetDegree() != 2 or atom.GetTotalNumHs() != 2:
                continue
            a, b = atom.GetNeighbors()
            if a.GetAtomicNum() != 6 or b.GetAtomicNum() != 6 or mol.GetBondBetweenAtoms(a.GetIdx(), b.GetIdx()):
                continue
            if any(bond.GetBondType() != Chem.BondType.SINGLE for bond in atom.GetBonds()):
                continue
            rw = Chem.RWMol(mol)
            rw.AddBond(a.GetIdx(), b.GetIdx(), Chem.BondType.SINGLE)
            rw.RemoveAtom(atom.GetIdx())
            add(rw, "internal methylene deletion")
    elif mode == "heteroatom_exchange":
        for atom in mol.GetAtoms():
            replacements = []
            if atom.GetIsAromatic() and atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() == 1:
                replacements = [7]
            elif atom.GetIsAromatic() and atom.GetAtomicNum() == 7 and atom.GetTotalNumHs() == 0:
                replacements = [6]
            elif not atom.GetIsAromatic() and atom.GetFormalCharge() == 0:
                if atom.GetAtomicNum() == 8 and atom.GetDegree() in (1, 2) and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()):
                    replacements = [7]
                elif atom.GetAtomicNum() == 7 and atom.GetDegree() in (1, 2) and atom.GetTotalNumHs() >= 1 and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()):
                    replacements = [8]
            for z in replacements:
                rw = Chem.RWMol(mol)
                a = rw.GetAtomWithIdx(atom.GetIdx())
                a.SetAtomicNum(z)
                a.SetNumExplicitHs(0)
                a.SetNoImplicit(False)
                add(rw, "aromatic CH/N or aliphatic O/NH exchange")
    elif mode == "ring_topology":
        carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.GetIsAromatic() and a.GetTotalNumHs() > 0]
        for i, j in itertools.combinations(carbons, 2):
            # Five- or six-member closures only; net -H2.
            if not mol.GetBondBetweenAtoms(i, j) and len(Chem.GetShortestPath(mol, i, j)) in (5, 6):
                rw = Chem.RWMol(mol)
                rw.AddBond(i, j, Chem.BondType.SINGLE)
                add(rw, "five/six member carbon ring closure")
        for b in mol.GetBonds():
            if b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE and b.GetBeginAtom().GetAtomicNum() == b.GetEndAtom().GetAtomicNum() == 6:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                add(rw, "carbon ring opening")
    else:
        raise ValueError(mode)
    return tuple(out[s] for s in sorted(out))


def graph_candidates(mass, rels, mode, gen):
    out = []
    expected = {
        "positional_isomers": [0.0], "backbone_homologation": [14.015650, -14.015650],
        "heteroatom_exchange": [.995249, -.995249, .984016, -.984016],
        "ring_topology": [2.015650, -2.015650],
    }[mode]
    for r in rels:
        p = gen.parsed(r.smiles)
        if p is None or min(abs(mass - p[1] - dm) for dm in expected) > mass * 5e-6:
            continue
        products = [(s, m, op) for s, m, op in graph_products(r.smiles, mode) if abs(m - mass) <= mass * 5e-6][:gen.max_products]
        for s, m, op in products:
            out.append(Candidate(s, m, provenance=[(r.rank, r.key, (op,), len(products))]))
    return merge_candidates(out)


def run_arm(arm, mass, rels, baseline, gen, rows):
    """Return (uncapped candidates, selected <=300, edited relative count)."""
    selected_rels = rels[:20]
    if arm == "baseline":
        raw = baseline
    elif arm == "mass_feasible":
        selected_rels = feasible_relatives(gen, mass, rels)
        raw = gen.candidates(mass, selected_rels)
    elif arm == "diverse_relatives":
        selected_rels = diverse_relatives(rels)
        raw = gen.candidates(mass, selected_rels)
    elif arm == "fragment_preselection":
        raw = baseline
        if len(raw) > 300:
            from predict.scorers import frag2
            f = frag2.molecule_features([frag2.structure(c.smiles) for c in raw], frag2.spectra_of(rows))
            col = frag2.COLUMNS.index("frag2_weighted")
            best = sorted(range(len(raw)), key=lambda i: (-float(np.nan_to_num(f[i, col])), raw[i].smiles))[:300]
            return raw, sorted([raw[i] for i in best], key=lambda c: c.smiles), len(selected_rels)
    elif arm in {"conjugate_core", "conjugate_exchange", "triple_core"}:
        extra = ExtendedGenerator(extended_table(arm))
        raw = extra.candidates(mass, selected_rels)
    elif arm in {"positional_isomers", "backbone_homologation", "heteroatom_exchange", "ring_topology"}:
        raw = merge_candidates(baseline, graph_candidates(mass, selected_rels, arm, gen))
    else:
        raise ValueError(arm)
    return raw, preorder(raw, 300), len(selected_rels)
