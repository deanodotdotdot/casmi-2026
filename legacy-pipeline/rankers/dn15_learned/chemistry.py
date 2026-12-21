"""Deterministic masked molecular fragments; no benchmark or answer dependencies."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

MAX_FRAGMENT = 18
MAX_CUTS = 48
MAX_PAIR_CUTS = 12


def parse(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None or len(Chem.GetMolFrags(m)) != 1 or Chem.GetFormalCharge(m) != 0:
        return None
    if any(a.GetAtomicNum() == 0 or a.GetIsotope() for a in m.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(m)
    return m


def canonical(m):
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def mass(m):
    if isinstance(m, str): m = Chem.MolFromSmiles(m)
    return rdMolDescriptors.CalcExactMolWt(m)


def fragment(m, bonds):
    """Cut single bonds and keep mass-zero mapped dummies; no implicit-H capping."""
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms(): a.SetIntProp('_original_index', a.GetIdx())
    for label, bond_index in enumerate(bonds, 1):
        bond = m.GetBondWithIdx(bond_index)
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rw.RemoveBond(a, b)
        for atom in (a, b):
            dummy = Chem.Atom(0)
            dummy.SetAtomMapNum(label)
            di = rw.AddAtom(dummy)
            rw.AddBond(atom, di, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)


def dummy_atoms(m):
    return [a for a in m.GetAtoms() if a.GetAtomicNum() == 0]


def context(m, label=1, radius=2):
    d = next(a for a in dummy_atoms(m) if a.GetAtomMapNum() == label)
    root = d.GetNeighbors()[0].GetIdx()
    seen, frontier = {root}, {root}
    for _ in range(radius):
        frontier = {a.GetIdx() for i in frontier for a in m.GetAtomWithIdx(i).GetNeighbors()
                    if a.GetAtomicNum() != 0 and a.GetIdx() not in seen}
        seen |= frontier
    # A rooted local graph, with boundary hydrogens inherited from the masked core.
    return Chem.MolFragmentToSmiles(m, sorted(seen), rootedAtAtom=root, canonical=True, isomericSmiles=False)


def scaffold_keys(m):
    sc = MurckoScaffold.GetScaffoldForMol(m)
    if not sc.GetNumAtoms(): return 'acyclic', 'acyclic'
    rings = sc.GetRingInfo().NumRings()
    aromatic = rdMolDescriptors.CalcNumAromaticRings(sc)
    hetero = sum(a.GetAtomicNum() not in (1, 6) for a in sc.GetAtoms())
    coarse = f'r{min(rings,6)}:a{min(aromatic,4)}:h{min(hetero,4)}'
    try:
        exact = canonical(MurckoScaffold.MakeScaffoldGeneric(sc))
    except (ValueError, RuntimeError):
        # E.g. hexacoordinate iron is valid, but converting it to carbon is not.
        # The declared coarse scaffold backoff remains well-defined.
        exact = '__unavailable__'
    return exact, coarse


@dataclass(frozen=True)
class Cut:
    core: str
    motif: str
    env1: str
    env2: str
    motif_mass: float
    core_mass: float
    branch: frozenset
    bond: int


@dataclass(frozen=True)
class PairCut:
    core: str
    motifs: tuple
    envs: tuple
    scaffold: tuple
    core_mass: float


def single_cuts(m, limit=MAX_CUTS):
    if isinstance(m, str): m = parse(m)
    if m is None: return []
    found = {}
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE: continue
        parts = fragment(m, [b.GetIdx()])
        if len(parts) != 2: continue
        for i, leaf in enumerate(parts):
            core = parts[1-i]
            n, c = leaf.GetNumHeavyAtoms(), core.GetNumHeavyAtoms()
            if not (1 <= n <= MAX_FRAGMENT and c >= max(6, n)): continue
            cs, fs = canonical(core), canonical(leaf)
            branch = frozenset(a.GetIntProp('_original_index') for a in leaf.GetAtoms() if a.GetAtomicNum())
            cut = Cut(cs, fs, context(core, radius=1), context(core), mass(leaf), mass(core), branch, b.GetIdx())
            # Keep distinct sites for pair masks, including symmetric single-cut sites.
            found[(cs, fs, tuple(sorted(branch)))] = cut
    return sorted(found.values(), key=lambda c:(len(c.branch), c.core, c.motif, tuple(sorted(c.branch))))[:limit]


def pair_cuts(m, cuts=None, limit=MAX_PAIR_CUTS):
    if isinstance(m, str): m = parse(m)
    if m is None: return []
    cuts = single_cuts(m) if cuts is None else cuts
    found = {}
    pairs = sorted(combinations(cuts, 2), key=lambda ab:(len(ab[0].branch)+len(ab[1].branch), ab[0].core, ab[0].motif, ab[1].core, ab[1].motif, ab[0].bond, ab[1].bond))
    for a,b in pairs:
        if a.bond == b.bond or a.branch & b.branch: continue
        if m.GetNumHeavyAtoms()-len(a.branch)-len(b.branch) < 6: continue
        parts = fragment(m, [a.bond,b.bond])
        if len(parts) != 3: continue
        core = next((p for p in parts if len(dummy_atoms(p))==2), None)
        if core is None: continue
        leaves = [p for p in parts if len(dummy_atoms(p))==1]
        if len(leaves) != 2: continue
        leaves.sort(key=lambda p:dummy_atoms(p)[0].GetAtomMapNum())
        motifs=[]
        for p in leaves:
            p=Chem.Mol(p)
            dummy_atoms(p)[0].SetAtomMapNum(1)
            motifs.append(canonical(p))
        pc = PairCut(canonical(core),tuple(motifs),(context(core,1,1),context(core,2,1)),scaffold_keys(core),mass(core))
        found[(pc.core,pc.motifs)] = pc
        if len(found) >= limit: break
    return sorted(found.values(),key=lambda p:(-Chem.MolFromSmiles(p.core).GetNumHeavyAtoms(),p.core,p.motifs))[:limit]


def join(core, motifs):
    """Fill mapped attachment sites with one-dummy fragments in slot order."""
    m=Chem.MolFromSmiles(core)
    if m is None: return None
    for label,smiles in enumerate(motifs,1):
        f=Chem.MolFromSmiles(smiles)
        if f is None or len(dummy_atoms(f)) != 1: return None
        dummy_atoms(f)[0].SetAtomMapNum(label)
        combo=Chem.CombineMols(m,f)
        ds=[a for a in dummy_atoms(combo) if a.GetAtomMapNum()==label]
        if len(ds)!=2 or any(a.GetDegree()!=1 for a in ds): return None
        ends=[a.GetNeighbors()[0].GetIdx() for a in ds]
        rw=Chem.RWMol(combo)
        rw.AddBond(*ends,Chem.BondType.SINGLE)
        for idx in sorted((a.GetIdx() for a in ds),reverse=True): rw.RemoveAtom(idx)
        m=rw.GetMol()
        try: Chem.SanitizeMol(m)
        except Exception: return None
    if dummy_atoms(m) or len(Chem.GetMolFrags(m))!=1 or Chem.GetFormalCharge(m)!=0: return None
    return canonical(m)
