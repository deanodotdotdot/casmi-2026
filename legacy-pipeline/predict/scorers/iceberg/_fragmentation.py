"""ICEBERG's fragment engine (MAGMa-style atom removal over a bit-string fragment), the parts inference reaches.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at fc25cec6,
src/ms_pred/magma/fragmentation.py: FragmentEngine (__init__ for an already canonical SMILES, score_fragment,
atom_pass_stats, formula_from_kept_inds, wl_hash, remove_atom, get_root_frag, get_present_atoms, get_present_edges),
extend and _hash_label. Changes, none of which changes a value:
  - wl_hash: the original's refinement loop assigns `cur_hash = new_hashes` (not `cur_hashes`), so every iteration after
    the first recomputes the first one's labels, the graph hash stops changing and the loop ends: the hash is always the
    graph hash after one refinement step. That one step is computed here directly (tests/test_iceberg.py checks it
    against a literal port of the loop).
  - score_fragment, wl_hash and remove_atom are memoised per fragment (pure functions of the fragment for a given
    engine); the numba-oriented numpy copies of the bond lists, which inference never reads, are left out.
  - A molecule ms-pred would crash on (a bond type outside TYPEW, an atom with more than MAX_ATOM_BONDS bonds) raises
    ValueError here.
"""
from __future__ import annotations

from collections import Counter
from hashlib import blake2b

import numpy as np
from rdkit import Chem

from . import _chem as common

TYPEW = {
    Chem.rdchem.BondType.names["AROMATIC"]: 2,
    Chem.rdchem.BondType.names["DOUBLE"]: 2,
    Chem.rdchem.BondType.names["TRIPLE"]: 3,
    Chem.rdchem.BondType.names["SINGLE"]: 1,
}
MAX_BONDS = max(list(TYPEW.values())) + 1
MAX_ATOM_BONDS = 6
HETEROW = {False: 2, True: 1}  # C-C bonds are strongest: higher score = harder to break
MAX_TREE_DEPTH = 3  # run_magma.FRAGMENT_ENGINE_PARAMS
MAX_BROKEN_BONDS = 6


def _hash_label(label, digest_size=32):
    return blake2b(label.encode("ascii"), digest_size=digest_size).hexdigest()


def extend(atom: int, bonded_atoms: list, template_fragment: int) -> int:
    """DFS extension of `atom` over the template fragment (unchanged: the start atom enters only through a neighbour)."""
    stack = [atom]
    new_fragment = 0
    while len(stack) > 0:
        atom = stack.pop()
        for a in bonded_atoms[atom]:
            atombit = 1 << a
            if (not (atombit & template_fragment)) or (atombit & new_fragment):
                continue
            new_fragment = new_fragment | atombit
            stack.append(a)
    return new_fragment


class FragmentEngine:
    """FragmentEngine(mol_str, mol_str_type="smiles", mol_str_canonicalized=True): the SMILES is already ICEBERG's root
    SMILES (_chem.root_smiles)."""

    def __init__(self, smiles: str, max_tree_depth: int = MAX_TREE_DEPTH, max_broken_bonds: int = MAX_BROKEN_BONDS):
        self.smiles = smiles
        self.mol = Chem.MolFromSmiles(smiles)
        if self.mol is None:
            raise ValueError(f"invalid SMILES {smiles!r}")
        self.natoms = self.mol.GetNumAtoms()
        Chem.Kekulize(self.mol, clearAromaticFlags=True)
        self.atom_symbols = [i.GetSymbol() for i in self.mol.GetAtoms()]
        self.atom_symbols_ar = np.array(self.atom_symbols)
        self.atom_hs = np.array([i.GetNumImplicitHs() + i.GetNumExplicitHs() for i in self.mol.GetAtoms()])
        self.total_hs = self.atom_hs.sum()
        self.atom_weights = np.array([common.ELEMENT_TO_MASS[sym] if i.GetIsotope() == 0 else
                                      common.P_TBL.GetMassForIsotope(i.GetSymbol(), i.GetIsotope())
                                      for sym, i in zip(self.atom_symbols, self.mol.GetAtoms())])
        self.atom_weights_h = self.atom_hs * common.ELEMENT_TO_MASS["H"] + self.atom_weights
        self.bonded_atoms = [[] for _ in self.atom_symbols]
        self.bonded_types = [[] for _ in self.atom_symbols]
        self.bond_to_type = {}
        self.bonds = set()
        self.bonds_list, self.bond_types_list, self.bond_inds_list = [], [], []
        self.bondscore = {}
        for bond in self.mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if bond.GetBondType() not in TYPEW:
                raise ValueError(f"bond type {bond.GetBondType()} outside ICEBERG's types")
            self.bonded_atoms[a1].append(a2)
            self.bonded_atoms[a2].append(a1)
            bondbits = 1 << a1 | 1 << a2
            bondtype = TYPEW[bond.GetBondType()]
            bondscore = bondtype * HETEROW[self.atom_symbols[a1] != "C" or self.atom_symbols[a2] != "C"]
            self.bonded_types[a1].append(bondtype)
            self.bonded_types[a2].append(bondtype)
            self.bond_to_type[bondbits] = bondtype
            self.bondscore[bondbits] = bondscore
            if bondbits not in self.bonds:
                self.bonds_list.append(bondbits)
                self.bond_types_list.append(bondtype)
                self.bond_inds_list.append((a1, a2))
            self.bonds.add(bondbits)
        if any(len(b) > MAX_ATOM_BONDS for b in self.bonded_atoms):
            raise ValueError(f"an atom with more than {MAX_ATOM_BONDS} bonds")
        self.max_broken_bonds = max_broken_bonds
        self.max_tree_depth = max_tree_depth
        self.shift_buckets = np.arange(self.max_broken_bonds * 2 + 1) - self.max_broken_bonds
        self.shift_bucket_masses = self.shift_buckets * common.ELEMENT_TO_MASS["H"]
        # wl_hash's constant parts: the initial labels (symbols) and each atom's neighbour labels
        self._symbol_counter = Counter(self.atom_symbols)
        self._neighbors = [[(t, 1 << t, f"{self.bond_to_type[(1 << t) | (1 << a)]}_{self.atom_symbols[t]}") for t in self.bonded_atoms[a]]
                           for a in range(self.natoms)]
        self._initial_hash = _hash_label(str(tuple(sorted(self._symbol_counter.items(), key=lambda x: x[0]))))
        self._hash_memo, self._score_memo, self._remove_memo = {}, {}, {}

    def get_root_frag(self) -> int:
        return (1 << self.natoms) - 1

    def score_fragment(self, fragment: int):
        """(breaks, score): the broken bonds of the fragment and the sum of their bond scores."""
        r = self._score_memo.get(fragment)
        if r is None:
            score, breaks = 0, 0
            for bond in self.bonds:
                if 0 < (fragment & bond) < bond:
                    score += self.bondscore[bond]
                    breaks += 1
            r = self._score_memo[fragment] = (breaks, score)
        return r

    def formula_from_kept_inds(self, kept_inds) -> str:
        form_vec = np.zeros(len(common.VALID_ELEMENTS))
        form_vec[common.element_to_ind["H"]] = self.atom_hs[kept_inds].sum()
        for atom_type, atom_ct in Counter(self.atom_symbols_ar[kept_inds]).items():
            form_vec[common.element_to_ind[atom_type]] = atom_ct
        return common.vec_to_formula(form_vec)

    def atom_pass_stats(self, frag: int, depth: int | None = None) -> dict:
        fragment_mass = 0.0
        form_vec = np.zeros(len(common.VALID_ELEMENTS))
        h_pos = common.element_to_ind["H"]
        for atom in range(self.natoms):
            if frag & (1 << atom):
                fragment_mass += self.atom_weights_h[atom]
                form_vec[common.element_to_ind[self.atom_symbols[atom]]] += 1
                form_vec[h_pos] += self.atom_hs[atom]
        form = common.vec_to_formula(form_vec)
        frag_hs = int(form_vec[h_pos])
        max_remove = int(min(frag_hs, self.max_broken_bonds))
        max_add = int(min(self.total_hs - frag_hs, self.max_broken_bonds))
        if depth is not None:
            max_remove = int(min(depth, max_remove))
            max_add = int(min(depth, max_add))
        return {"form": form, "base_mass": float(fragment_mass), "frag_hs": frag_hs, "max_remove_hs": max_remove, "max_add_hs": max_add}

    def wl_hash(self, template_fragment: int) -> str:
        """The original's graph hash after its one effective refinement step (see the module docstring)."""
        h = self._hash_memo.get(template_fragment)
        if h is not None:
            return h
        labels = []
        for atom in range(self.natoms):
            atombit = 1 << atom
            if not atombit & template_fragment:
                labels.append(self.atom_symbols[atom])
                continue
            nb = [lab for _, tb, lab in self._neighbors[atom] if tb & template_fragment]
            labels.append(_hash_label(self.atom_symbols[atom] + "".join(sorted(nb))))
        counter = Counter(labels)
        h = _hash_label(str(tuple(sorted(counter.items(), key=lambda x: x[0]))))
        if h == self._initial_hash:  # the original would then stop before its first step; only an empty fragment can
            raise ValueError("wl_hash of an empty fragment")
        self._hash_memo[template_fragment] = h
        return h

    def remove_atom(self, fragment: int, atom: int) -> list:
        """Every fragment left after removing `atom` from `fragment` (unchanged; memoised, the result is read only)."""
        key = (fragment, atom)
        r = self._remove_memo.get(key)
        if r is not None:
            return r
        r = self._remove_memo[key] = self._remove_atom(fragment, atom)
        return r

    def _remove_atom(self, fragment: int, atom: int) -> list:
        if not ((1 << atom) & fragment):
            return []
        template_fragment = fragment ^ (1 << atom)
        list_ext_atoms = set([])
        extended_fragments = []
        ext_atom_to_bo = {}
        for a in self.bonded_atoms[atom]:
            if (1 << a) & template_fragment:
                list_ext_atoms.add(a)
                bond_type = self.bond_to_type[(1 << atom) | (1 << a)]
                if a in ext_atom_to_bo:
                    raise ValueError("Double iterating bond atoms")
                ext_atom_to_bo[a] = bond_type
        if len(list_ext_atoms) == 1:
            if template_fragment == 0:
                return []
            bo = next(iter(ext_atom_to_bo.values()))
            extended_fragments.append({"new_frag": template_fragment, "new_hash": self.wl_hash(template_fragment), "removed_atom": atom,
                                       "rm_bond_t": bo})
        else:
            for a in list_ext_atoms:  # a set of ints: CPython iterates it in a fixed order, as the original
                is_ring = False
                rm_bond_t = ext_atom_to_bo[a]
                for frag_dict in extended_fragments:
                    if (1 << a) & frag_dict["new_frag"]:
                        is_ring = True
                if not is_ring:
                    new_fragment = extend(a, self.bonded_atoms, template_fragment)
                    if new_fragment == 0:
                        continue
                    extended_fragments.append({"new_frag": new_fragment, "new_hash": self.wl_hash(new_fragment), "removed_atom": atom,
                                               "rm_bond_t": rm_bond_t})
        return extended_fragments

    def get_present_atoms(self, frag: int):
        ret_inds, ret_symbs = [], []
        for atom in range(self.natoms):
            if (1 << atom) & frag:
                ret_inds.append(atom)
                ret_symbs.append(self.atom_symbols[atom])
        return ret_inds, ret_symbs

    def get_present_edges(self, frag: int):
        output_bonds, output_bond_types = [], []
        for bond, bond_inds in zip(self.bonds_list, self.bond_inds_list):
            if (frag & bond) == bond:
                output_bonds.append(bond_inds)
                output_bond_types.append(self.bond_to_type[bond])
        return output_bond_types, output_bonds
