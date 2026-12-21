"""Identities: structure resolution under the competition's semantics, the alias graph, protected identities.

A source structure (SMILES or InChI) goes through clean.chem.normalize (train's convention: largest fragment,
stereochemistry removed, charges kept) to the normalized SMILES that becomes an accepted answer; its metric key is
organizer_identity.canonicalize_smiles_to_ik14 of that SMILES and its heavy-atom composition the organiser's gate.
The plain InChIKey first block (no tautomer canonicalization) is kept as an alias key. A record without a structure
but with an InChIKey is resolved only by an exact, unambiguous InChIKey match in the reference structure tables
(never by name); the route is recorded.

Alias graph: nodes are 14-letter keys; each resolved structure joins its metric key and plain first block. A source
InChIKey whose first block equals neither is a label conflict: it is recorded and checked against the protected set
but is not a graph edge, so a wrong source key cannot merge unrelated molecules. Connected components are the global
identity groups; every alias, copy and spectrum of a molecule inherits its group.

Protected identities: the frozen final-slice molecule ids, their tier-1 molecule keys and their recorded alias keys.
Any record carrying one of those keys under any field is excluded, and so is every identity group that contains one.
"""
from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path

from clean.chem import normalize
from pipeline.evaluation.organizer_identity import (canonicalize_smiles_to_ik14, check_rdkit, composition_string,
                                                    heavy_atom_composition)

FIELDS = ["normalized_smiles", "inchikey", "plain_ik14", "raw_ik14", "clean_molecule_key", "metric_key", "composition",
          "formula", "exact_mass", "formal_charge", "n_fragments", "tautomer_failed", "metric_key_failed", "isotope_labelled"]


def resolve_one(structure: str) -> dict | None:
    """The identity record of one SMILES or InChI string, or None when RDKit cannot parse it."""
    n = normalize(structure)
    if n is None:
        return None
    smiles = n["normalized_smiles"]
    metric = canonicalize_smiles_to_ik14(smiles)
    from rdkit import Chem
    s = structure.strip()
    mol = Chem.MolFromInchi(s) if s.startswith("InChI=") else Chem.MolFromSmiles(s)
    raw_ik14 = None
    if n["n_fragments"] > 1 and mol is not None:  # a salt's own InChIKey block, so a source key of the whole salt is no conflict
        raw_ik14 = (Chem.MolToInchiKey(mol) or "")[:14] or None
    # isotope-labelled standards (e.g. [2H]): the metric key and composition ignore isotopes, the spectrum does not
    labelled = mol is not None and any(a.GetIsotope() for a in mol.GetAtoms())
    return {"normalized_smiles": smiles, "inchikey": n["inchikey"], "plain_ik14": n["inchikey14"], "raw_ik14": raw_ik14,
            "clean_molecule_key": n["molecule_key"], "metric_key": metric or n["molecule_key"],
            "composition": composition_string(heavy_atom_composition(smiles)), "formula": n["molecular_formula"],
            "exact_mass": float(n["exact_mass"]), "formal_charge": int(n["formal_charge"]), "n_fragments": int(n["n_fragments"]),
            "tautomer_failed": bool(n["tautomer_failed"]), "metric_key_failed": metric is None, "isotope_labelled": bool(labelled)}


def _init():
    check_rdkit()


def resolve_many(structures, processes: int = 16) -> dict:
    """{structure string: resolve_one(structure)} over the distinct non-empty strings."""
    check_rdkit()
    uniq = sorted({s.strip() for s in structures if isinstance(s, str) and s.strip()})
    if len(uniq) < 500 or processes <= 1:
        return {s: resolve_one(s) for s in uniq}
    with get_context("spawn").Pool(processes, initializer=_init) as pool:
        return dict(zip(uniq, pool.map(resolve_one, uniq, chunksize=50)))


class InchikeyResolver:
    """Exact InChIKey -> normalized SMILES through reference tables (full key first, then a first block that maps to
    exactly one metric key). Built from (inchikey, normalized_smiles, metric key) rows of the competition train and the
    cleaned library; ambiguous blocks resolve to nothing."""

    def __init__(self, rows):
        full, block = {}, {}
        for inchikey, smiles, key in rows:
            if not isinstance(inchikey, str) or not isinstance(smiles, str):
                continue
            full.setdefault(inchikey, set()).add((smiles, key))
            block.setdefault(inchikey[:14], set()).add((smiles, key))
        self.full, self.block = full, block

    def lookup(self, inchikey: str):
        """(normalized SMILES, route) or (None, reason)."""
        if not isinstance(inchikey, str) or len(inchikey) < 14:
            return None, "no_inchikey"
        hits = self.full.get(inchikey.strip())
        if hits and len({k for _, k in hits}) == 1:
            return sorted(hits)[0][0], "inchikey_full_exact"
        hits = self.block.get(inchikey.strip()[:14])
        if hits and len({k for _, k in hits}) == 1:
            return sorted(hits)[0][0], "inchikey_first_block_unique"
        return None, ("inchikey_ambiguous" if hits else "inchikey_not_in_reference_tables")


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra  # the lexicographically smaller key is the root: deterministic

    def components(self) -> dict:
        """{node: component id}; the id is 'g_' + the component's smallest key."""
        return {x: "g_" + self.find(x) for x in self.parent}


def key_lines(path: Path) -> list[str]:
    return [s for line in Path(path).read_text().splitlines() if (s := line.strip()) and not s.startswith("#")]


def load_protected(frozen_dir: Path) -> dict:
    """The protected final-holdout identities: ids from final_slice_t1.txt, their tier-1 molecule keys and alias keys.
    Only the frozen identity mapping is read; no outcome of the holdout is read."""
    frozen = Path(frozen_dir)
    ids = key_lines(frozen / "final_slice_t1.txt")
    tier1 = json.loads((frozen / "tier1.json").read_text())["molecules"]
    aliases = json.loads((frozen / "alias_keys_t1.json").read_text())
    missing = [m for m in ids if m not in tier1]
    if missing:
        raise ValueError(f"protected ids absent from tier1.json: {missing[:5]}")
    primary = {tier1[m]["molecule_key"] for m in ids}
    alias = {k for m in ids for k in aliases.get(m, [])}
    keys = primary | alias
    return {"ids": ids, "primary_keys": sorted(primary), "alias_keys": sorted(alias - primary), "keys": sorted(keys),
            "n_ids": len(ids), "n_keys": len(keys)}
