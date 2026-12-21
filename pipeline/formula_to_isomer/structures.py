"""What one entry of the list of known structures becomes in the index: the formula it is filed under, the SMILES the
index stores, and the competition's identity key. Two small pure functions of a SMILES string.

  neutral_form(smiles)     how the entry is filed (the decisions of 10 November 2026):
                           1. RDKit parses the SMILES; an entry it cannot parse is dropped, and so is one with a "."
                              (several components).
                           2. Isotope labels: an entry with any labelled atom is filed under its unlabelled formula,
                              and the SMILES it stores is re-written with every atom's isotope set to 0
                              (Chem.MolToSmiles of the parsed molecule). Every other entry stores its SMILES exactly as
                              the list gives it.
                           3. Neutral form, without editing the structure: the entry's formula (CalcMolFormula, its
                              charge suffix removed) with one hydrogen removed per positive charge and one added per
                              negative charge, H' = H - q, q the net formal charge. A carboxylate CC(=O)[O-] is filed
                              under C2H4O2, a protonated amine C[NH3+] under CH5N, a quaternary ammonium cation under
                              its formula minus one H; a zwitterion (q = 0) is unchanged.
                           4. Dropped when that formula holds an element outside the ten (rules.parse_formula gives
                              None), H' < 0, a count overflows the formula key (rules.KEY_MAX), or the formula fails
                              rules.valid (carbon >= 1, parity, RDBE >= 0).
  competition_key(smiles)  the competition's identity key: the scorer's recipe exactly (README.md, "Facts to keep
                           straight"; legacy-pipeline/benchmark/scorer.py:key_and_composition, RDKit 2026.03.3): parse,
                           Chem.RemoveStereochemistry, rdMolStandardize.TautomerEnumerator().Canonicalize, the first
                           14 characters of Chem.MolToInchiKey; if that raises, the InChIKey of the stereo-stripped
                           molecule; None when that raises too, or when the SMILES does not parse.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from pipeline.formula.rules import INDEX, KEY_MAX, failing_rule, pack_keys, parse_formula, valid

VERSION = "1"
DROP_REASONS = ("unparsable", "several_components", "element_outside_the_ten", "negative_hydrogen", "count_overflows_the_key",
                "fails_the_rules", "no_competition_key")
_CHARGE_SUFFIX = re.compile(r"[+-]\d*$")  # CalcMolFormula writes a net charge as "+", "-", "+2", "-3" after the formula
_TE = None  # one tautomer enumerator per process, as the scorer keeps
_UNCHARGER = None  # one RDKit Uncharger per process, for opt-in standardize_smiles


@dataclass(frozen=True)
class Filed:
    """How one entry is filed. `drop` is None for an entry the index keeps, else one of DROP_REASONS (with `rule`, the
    first rule the formula fails, for "fails_the_rules"). `formula_key` is the uint64 key of the neutral-form formula
    (0 when dropped), `charge` the net formal charge q that was shifted, `labelled` whether isotope labels were
    stripped, `smiles` the SMILES the index stores (None when the entry does not parse)."""
    drop: str | None
    formula_key: int
    charge: int
    labelled: bool
    smiles: str | None
    rule: str | None = None


def neutral_form(smiles: str) -> Filed:
    """The formula key an entry is filed under, its stored SMILES, its charge and whether it was labelled; or the reason
    it is dropped (module docstring, steps 1-4)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return Filed("unparsable", 0, 0, False, None)
    if "." in smiles:
        return Filed("several_components", 0, 0, False, smiles)
    labelled = any(a.GetIsotope() != 0 for a in mol.GetAtoms())
    if labelled:
        for a in mol.GetAtoms():
            a.SetIsotope(0)
        smiles = Chem.MolToSmiles(mol)
    q = Chem.GetFormalCharge(mol)
    counts = parse_formula(_CHARGE_SUFFIX.sub("", rdMolDescriptors.CalcMolFormula(mol)))
    if counts is None:
        return Filed("element_outside_the_ten", 0, q, labelled, smiles)
    counts[INDEX["H"]] -= q
    if counts[INDEX["H"]] < 0:
        return Filed("negative_hydrogen", 0, q, labelled, smiles)
    if (counts > KEY_MAX).any():
        return Filed("count_overflows_the_key", 0, q, labelled, smiles)
    if not valid(counts)[0]:
        return Filed("fails_the_rules", 0, q, labelled, smiles, failing_rule(counts)[0])
    return Filed(None, int(pack_keys(counts)[0]), q, labelled, smiles)


def competition_key(smiles: str) -> str | None:
    """The competition's identity key of a SMILES (module docstring); the scorer's code line for line."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    if _TE is None:
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        key = Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14] or None
    except Exception:  # noqa: BLE001
        try:
            key = Chem.MolToInchiKey(mol)[:14] or None
        except Exception:  # noqa: BLE001
            key = None
    return key


def batch_competition_keys(
    smiles: Sequence[str | None],
    *,
    n_threads: int | None = None,
) -> list[str | None]:
    """Batch-compute exact `competition_key` via `pipeline.fast_chem` when available, else Python/RDKit fallback."""
    smis = list(smiles)
    if not smis:
        return []
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            return fast_chem.batch_competition_keys(smis, n_threads=n_threads)
    except Exception:  # noqa: BLE001
        pass
    return [competition_key(s) if isinstance(s, str) else None for s in smis]


def standardize_smiles(smiles: str) -> str:
    """Opt-in canonical neutral tautomer standardization using RDKit `Uncharger` + `TautomerEnumerator().Canonicalize`.

    Resolves keto/enol tautomer differences (e.g. emodin) and deprotonated/protonated ion forms (e.g. carboxylate anions
    such as fusidic acid) while preserving stereochemistry where possible. Any parse or standardization error safely
    falls back to the original input SMILES unchanged."""
    global _TE, _UNCHARGER
    if not isinstance(smiles, str) or not smiles:
        return smiles
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        if _UNCHARGER is None:
            _UNCHARGER = rdMolStandardize.Uncharger()
        if _TE is None:
            _TE = rdMolStandardize.TautomerEnumerator()
        try:
            res = _UNCHARGER.uncharge(mol)
            if res is not None:
                mol = res
        except Exception:  # noqa: BLE001
            pass
        try:
            res = _TE.Canonicalize(mol)
            if res is not None:
                mol = res
        except Exception:  # noqa: BLE001
            pass
        out = Chem.MolToSmiles(mol, canonical=True)
        return out if out else smiles
    except Exception:  # noqa: BLE001
        return smiles
