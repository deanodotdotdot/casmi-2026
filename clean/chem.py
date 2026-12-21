"""Structure normalisation, train's convention: parse, keep the largest fragment, remove stereochemistry, keep formal
charges, write RDKit's canonical SMILES; derive the InChIKey, its first block, the scorer's molecule key (first block
of the canonical tautomer's InChIKey), the formula, the exact mass and the formal charge.

`normalize` works on one SMILES or InChI string; `normalize_many` runs it over unique strings in a process pool.
"""
from __future__ import annotations

from multiprocessing import get_context

_TE = None  # per-process tautomer enumerator (built lazily so that the workers create their own)


def _enumerator():
    global _TE
    if _TE is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _TE = rdMolStandardize.TautomerEnumerator()
    return _TE


def normalize(structure: str) -> dict | None:
    """Normalised structure of a SMILES or InChI string, or None when RDKit cannot parse it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    if not isinstance(structure, str) or not structure.strip():
        return None
    s = structure.strip()
    mol = Chem.MolFromInchi(s) if s.startswith("InChI=") else Chem.MolFromSmiles(s)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    Chem.RemoveStereochemistry(mol)
    smiles = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(smiles)  # every derived value comes from the stored string
    if mol is None:
        return None
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        return None
    tautomer_failed = False
    try:
        molecule_key = Chem.MolToInchiKey(_enumerator().Canonicalize(mol))[:14] or inchikey[:14]
    except Exception:  # noqa: BLE001 - RDKit raises on a few exotic structures; fall back to the plain key
        molecule_key, tautomer_failed = inchikey[:14], True
    return {"normalized_smiles": smiles, "inchikey": inchikey, "inchikey14": inchikey[:14], "molecule_key": molecule_key,
            "molecular_formula": CalcMolFormula(mol), "exact_mass": ExactMolWt(mol), "formal_charge": Chem.GetFormalCharge(mol),
            "n_fragments": len(frags), "tautomer_failed": tautomer_failed}


def normalize_many(structures, processes: int = 12, chunksize: int = 200) -> dict:
    """{structure string: normalize(structure)} over the unique strings, computed in a process pool."""
    uniq = sorted({s for s in structures if isinstance(s, str) and s.strip()})
    if len(uniq) < 2000:
        return {s: normalize(s) for s in uniq}
    with get_context("spawn").Pool(processes) as pool:
        return dict(zip(uniq, pool.map(normalize, uniq, chunksize=chunksize)))
