"""Mass-directed graph transformations; no query answer or label is accepted.

These are candidate hypotheses, not assertions of biosynthetic pathways.
Every product must sanitize, remain connected and preserve net charge. Synthetic
examples pin each reaction's mass difference independently of evaluation data.
"""
from __future__ import annotations

from functools import lru_cache
import copy
import itertools

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from predict.class3.generate import Candidate
from predict.class3.channel import preorder

# (reaction SMARTS, synthetic input, expected synthetic product)
RULES = {
    'oxime': [('[CX3:1]=[OX1]>>[C:1]=N-O', 'CCC(C)=O', 'CCC(C)=NO'),
              ('[CX3:1]=[NX2]-[OX2H1]>>[C:1]=O', 'CCC(C)=NO', 'CCC(C)=O')],
    'thionation': [('[CX3:1]=[OX1]>>[C:1]=S', 'CCC(C)=O', 'CCC(C)=S'),
                   ('[CX3:1]=[SX1]>>[C:1]=O', 'CCC(C)=S', 'CCC(C)=O')],
    'imine': [('[CX3:1]=[OX1]>>[C:1]=[NH]', 'CCC(C)=O', 'CCC(C)=N'),
              ('[CX3:1]=[NX2H1]>>[C:1]=O', 'CCC(C)=N', 'CCC(C)=O')],
    'nitrile_hydration': [('[CX2:1]#[NX1]>>[C:1](=O)-N', 'CCC#N', 'CCC(N)=O'),
                          ('[CX3:1](=[OX1])-[NX3H2]>>[C:1]#N', 'CCC(N)=O', 'CCC#N')],
    'nitro_redox': [('[c:1]-[N+](=[OX1])-[O-]>>[c:1]-N', 'O=[N+]([O-])c1ccccc1', 'Nc1ccccc1'),
                    ('[c:1]-[NX3H2]>>[c:1]-[N+](=O)-[O-]', 'Nc1ccccc1', 'O=[N+]([O-])c1ccccc1')],
    'carbonyl_difluoride': [('[CX3:1]=[OX1]>>[C:1](F)-F', 'CCC(C)=O', 'CCC(C)(F)F'),
                            ('[CX4:1](-[F])-[F]>>[C:1]=O', 'CCC(C)(F)F', 'CCC(C)=O')],
    'ether_thioether': [('[#6:1]-[OX2:2]-[#6:3]>>[*:1]-[S:2]-[*:3]', 'CCOCC', 'CCSCC'),
                        ('[#6:1]-[SX2:2]-[#6:3]>>[*:1]-[O:2]-[*:3]', 'CCSCC', 'CCOCC')],
    'aryl_amination': [('[cH:1]>>[c:1]-N', 'c1ccccc1', 'Nc1ccccc1'),
                       ('[c:1]-[NX3H2]>>[cH:1]', 'Nc1ccccc1', 'c1ccccc1')],
    'halogenation': [(f'[cH,CX4;!H0:1]>>[*:1]-{z}', 'c1ccccc1', f'{z}c1ccccc1') for z in ('F', 'Cl', 'Br')]
                   + [(f'[#6:1]-[{z}]>>[*:1]', f'{z}c1ccccc1', 'c1ccccc1') for z in ('F', 'Cl', 'Br')],
    'halogen_exchange': [(f'[#6:1]-[{a}]>>[*:1]-{b}', f'{a}c1ccccc1', f'{b}c1ccccc1')
                          for a, b in itertools.permutations(('F', 'Cl', 'Br'), 2)],
    'nitration': [('[cH:1]>>[c:1]-[N+](=O)-[O-]', 'c1ccccc1', 'O=[N+]([O-])c1ccccc1'),
                  ('[c:1]-[N+](=[OX1])-[O-]>>[cH:1]', 'O=[N+]([O-])c1ccccc1', 'c1ccccc1')],
    'cyanation': [('[cH:1]>>[c:1]-C#N', 'c1ccccc1', 'N#Cc1ccccc1'),
                  ('[c:1]-[CX2]#[NX1]>>[cH:1]', 'N#Cc1ccccc1', 'c1ccccc1')],
    'phosphorylation': [('[OX2H1:1]-[#6:2]>>[*:2]-[O:1]-P(=O)(O)-O', 'CCO', 'CCOP(=O)(O)O'),
                        ('[#6:2]-[OX2:1]-P(=[OX1])(-[OX2H1])-[OX2H1]>>[*:2]-[OH:1]', 'CCOP(=O)(O)O', 'CCO')],
    'n_oxide': [('[nH0;+0:1]>>[n+:1]-[O-]', 'c1ccncc1', '[O-][n+]1ccccc1'),
                ('[n+:1]-[O-]>>[n+0:1]', '[O-][n+]1ccccc1', 'c1ccncc1'),
                ('[NX3;H0;+0:1]>>[N+:1]-[O-]', 'CN(C)CC', 'CC[N+](C)(C)[O-]'),
                ('[NX4+:1]-[O-]>>[N+0:1]', 'CC[N+](C)(C)[O-]', 'CN(C)CC')],
    'formylation': [('[NX3;H1,H2;!$(N-C=O):1]>>[N:1]-C=O', 'CCN', 'CCNC=O'),
                    ('[NX3:1]-[CX3H1]=[OX1]>>[N:1]', 'CCNC=O', 'CCN')],
    'carbamoylation': [('[NX3;H1,H2;!$(N-C=O):1]>>[N:1]-C(=O)-N', 'CCN', 'CCNC(N)=O'),
                       ('[OX2H1:1]>>[O:1]-C(=O)-N', 'CCO', 'CCOC(N)=O'),
                       ('[N,O:1]-[CX3](=[OX1])-[NX3H2]>>[*:1]', 'CCNC(N)=O', 'CCN')],
    'sulfamoylation': [('[NX3;H1,H2;!$(N-S=O):1]>>[N:1]-S(=O)(=O)-N', 'CCN', 'CCNS(N)(=O)=O'),
                       ('[cH:1]>>[c:1]-S(=O)(=O)-N', 'c1ccccc1', 'NS(=O)(=O)c1ccccc1'),
                       ('[N,c:1]-[SX4](=[OX1])(=[OX1])-[NX3H2]>>[*:1]', 'CCNS(N)(=O)=O', 'CCN')],
    'methylenedioxy': [('[OX2H1:1]-[c:2]:[c:3]-[OX2H1:4]>>[O:1]1-[c:2]:[c:3]-[O:4]-[CH2]-1',
                        'Oc1ccccc1O', 'c1ccc2c(c1)OCO2'),
                       ('[O:1]1-[c:2]:[c:3]-[O:4]-[CH2]-1>>[OH:1]-[c:2]:[c:3]-[OH:4]',
                        'c1ccc2c(c1)OCO2', 'Oc1ccccc1O')],
    'baeyer_villiger': [('[#6:1]-[CX3:2](=[OX1:3])-[#6:4]>>[*:1]-O-[C:2](=[O:3])-[*:4]', 'CCC(C)=O', 'CCOC(C)=O'),
                        ('[#6:1]-[OX2]-[CX3:2](=[OX1:3])-[#6:4]>>[*:1]-[C:2](=[O:3])-[*:4]', 'CCOC(C)=O', 'CCC(C)=O')],
    'beckmann': [('[#6:1]-[CX3:2](=[NX2:3]-[OX2H1])-[#6:4]>>[*:1]-[NH:3]-[C:2](=O)-[*:4]', 'CCC(C)=NO', 'CCNC(C)=O')],
    'alkyne_redox': [('[CX3H1:1]=[CX3H1:2]>>[C:1]#[C:2]', 'CC=CC', 'CC#CC'),
                     ('[CX2:1]#[CX2:2]>>[CH:1]=[CH:2]', 'CC#CC', 'CC=CC')],
    'aziridination': [('[CX3:1]=[CX3:2]>>[C:1]1-[C:2]-[NH]-1', 'CC=CC', 'CC1NC1C'),
                      ('[CX4:1]1-[CX4:2]-[NX3H1]-1>>[C:1]=[C:2]', 'CC1NC1C', 'CC=CC')],
    'cyclopropanation': [('[CX3:1]=[CX3:2]>>[C:1]1-[C:2]-[CH2]-1', 'CC=CC', 'CC1CC1C'),
                         ('[CX4:1]1-[CX4:2]-[CH2]-1>>[C:1]=[C:2]', 'CC1CC1C', 'CC=CC')],
    'thiolation': [('[cH,CX4;!H0:1]>>[*:1]-S', 'c1ccccc1', 'Sc1ccccc1'),
                   ('[#6:1]-[SX2H1]>>[*:1]', 'Sc1ccccc1', 'c1ccccc1')],
    'amide_reversal': [('[#6:1]-[CX3:2](=[OX1])-[NX3H1:3]-[#6:4]>>[*:1]-[NH:3]-[C:2](=O)-[*:4]',
                        'CC(=O)NCC', 'CNC(=O)CC')],
    'double_bond_migration': [('[CX3:1]=[CX3H1:2]-[CX4;!H0:3]>>[C:1]-[C:2]=[C:3]', 'C=CCC', 'CC=CC')],
}
GRAPH_EXAMPLES = {
    'lactonization': ('O=C(O)CCCO', 'O=C1CCCO1'),
    'lactamization': ('O=C(O)CCCN', 'O=C1CCCN1'),
    'disulfide_closure': ('SCCCS', 'C1CSSC1'),
    'branch_relocation': ('CCC(C)CCC', 'CCCCCCC'),
}
ARMS = tuple(RULES) + tuple(GRAPH_EXAMPLES)
assert len(ARMS) == 30


def exact_mass(smiles):
    return float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles)))


@lru_cache(maxsize=None)
def deltas(arm):
    pairs = [(a, b) for _, a, b in RULES[arm]] if arm in RULES else [GRAPH_EXAMPLES[arm]]
    return tuple(sorted(set(round(exact_mass(b) - exact_mass(a), 6) for a, b in pairs)))


@lru_cache(maxsize=None)
def reaction(smarts):
    rx = AllChem.ReactionFromSmarts(smarts)
    rx.Initialize()
    return rx


def graph_raw(mol, arm):
    """Intramolecular closures or relocation of a 2--6-heavy-atom branch."""
    if arm in ('lactonization', 'lactamization'):
        acid = Chem.MolFromSmarts('[CX3](=[OX1])-[OX2H1]')
        z = 8 if arm == 'lactonization' else 7
        for c, _, leaving in mol.GetSubstructMatches(acid):
            for atom in mol.GetAtoms():
                dest = atom.GetIdx()
                if dest == leaving or atom.GetAtomicNum() != z or atom.GetTotalNumHs() < 1:
                    continue
                if z == 8 and atom.GetDegree() != 1:
                    continue
                if len(Chem.GetShortestPath(mol, c, dest)) not in (5, 6, 7, 8):
                    continue
                rw = Chem.RWMol(mol)
                rw.AddBond(c, dest, Chem.BondType.SINGLE)
                rw.RemoveAtom(leaving)
                yield rw.GetMol()
    elif arm == 'disulfide_closure':
        thiols = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 16 and a.GetDegree() == 1 and a.GetTotalNumHs() == 1]
        for a, b in itertools.combinations(thiols, 2):
            if len(Chem.GetShortestPath(mol, a, b)) not in (5, 6, 7, 8):
                continue
            rw = Chem.RWMol(mol)
            rw.AddBond(a, b, Chem.BondType.SINGLE)
            yield rw.GetMol()
    elif arm == 'branch_relocation':
        for bond in mol.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in (a, b)):
                continue
            cut = Chem.RWMol(mol)
            cut.RemoveBond(a, b)
            comps = Chem.GetMolFrags(cut)
            for small in comps:
                if not 2 <= len(small) <= 6 or len(small) > mol.GetNumHeavyAtoms() / 2:
                    continue
                attach, old = (a, b) if a in small else (b, a)
                for dest in mol.GetAtoms():
                    j = dest.GetIdx()
                    if j in small or j == old or dest.GetAtomicNum() != 6 or dest.GetTotalNumHs() < 1:
                        continue
                    rw = Chem.RWMol(cut)
                    rw.AddBond(attach, j, Chem.BondType.SINGLE)
                    yield rw.GetMol()
    else:
        raise ValueError(arm)


@lru_cache(maxsize=10000)
def products(smiles, arm, delta):
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    Chem.RemoveStereochemistry(mol)
    start = Chem.MolToSmiles(mol)
    charge, mass = Chem.GetFormalCharge(mol), Descriptors.ExactMolWt(mol)
    target = mass + delta
    out = {}
    raw = graph_raw(mol, arm) if arm in GRAPH_EXAMPLES else (
        prods[0] for smarts, a, b in RULES[arm]
        if abs(exact_mass(b) - exact_mass(a) - delta) < 1e-4
        for prods in reaction(smarts).RunReactants((mol,), 5000))
    for q in raw:
        try:
            Chem.SanitizeMol(q)
            qm = float(Descriptors.ExactMolWt(q))
            if (Chem.GetFormalCharge(q) != charge or len(Chem.GetMolFrags(q)) != 1
                    or abs(qm - target) > 1e-4 or any(a.GetNumRadicalElectrons() for a in q.GetAtoms())):
                continue
            Chem.RemoveStereochemistry(q)
            s = Chem.MolToSmiles(q)
            if s != start:
                out[s] = qm
        except (ValueError, RuntimeError):
            continue
    return tuple(sorted(out.items())[:400])


def candidates(arm, mass, relatives, gen):
    out, used = {}, 0
    for r in relatives:
        parsed = gen.parsed(r.smiles)
        if parsed is None:
            continue
        matches = [d for d in deltas(arm) if abs(mass - parsed[1] - d) <= mass * 5e-6]
        if not matches:
            continue
        used += 1
        for d in matches:
            ps = [(s, m) for s, m in products(r.smiles, arm, d) if abs(m - mass) <= mass * 5e-6]
            for s, m in ps:
                c = out.setdefault(s, Candidate(s, m))
                c.provenance.append((r.rank, r.key, (arm,), len(ps)))
        if used == 20:
            break
    return list(out.values()), used


def augment(base, extras):
    """Preserve all baseline structures and provenance; fill unused budget only.

    This makes added chemistry's reach monotone before metric-key selection. New
    within-list features may still change rankings, so all changed lists are scored.
    """
    existing = {c.smiles for c in base}
    fresh = [c for c in extras if c.smiles not in existing]
    added = preorder(fresh, max(0, 300 - len(base)))
    return sorted([*copy.deepcopy(base), *added], key=lambda c: c.smiles), len(fresh), len(added)
