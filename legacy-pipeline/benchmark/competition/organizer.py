"""Audited scoring-function extraction from Kaggle Competition Metrics' CASMI MRR.

SPDX-License-Identifier: Apache-2.0
Copyright the Kaggle Competition Metrics notebook contributors.
See ORGANIZER-NOTICE.txt and LICENSE-Apache-2.0.txt beside this file.

Source: https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank
Downloaded notebook and sole-cell hashes: organizer_source.json. Indexed page
reported v14; the downloaded byte hashes are authoritative. Only the two error
classes and three pure scoring functions are retained (AST-equivalent after
removing docstrings). The notebook installer and all its OS/subprocess code are
excluded. This local install_dependencies only verifies the already installed
RDKit version. No notebook, raw data, installer, or arbitrary cell is executed.
"""
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()

def install_dependencies():
    if rdkit.__version__ != '2026.03.3':
        raise RuntimeError('CASMI metric requires RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')

class HostVisibleError(Exception):
    pass

def canonicalize_smiles_to_ik14(smiles: str) -> str:
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        return inchikey[:14]
    except (ValueError, RuntimeError, TypeError):
        return None

def heavy_atom_composition(smiles: str):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != 'H':
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))

class ParticipantVisibleError(Exception):
    pass

def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str, max_rank: int=25) -> float:
    install_dependencies()
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError(f'max_rank must be a positive integer, got {max_rank!r}')
    required = ['molecule_id', 'smiles']
    if not all((c in submission.columns for c in required)):
        raise ParticipantVisibleError(f'Missing columns: {required}')
    if len(submission) == 0:
        raise ParticipantVisibleError('Submission is empty')
    if submission[required].isna().any().any():
        raise ParticipantVisibleError('NaN in required columns')
    if 'smiles' not in solution.columns:
        raise ParticipantVisibleError('Solution missing smiles column')
    if submission['molecule_id'].duplicated().any():
        raise ParticipantVisibleError('Each molecule_id must appear exactly once')
    guesses_by_molecule = {}
    for molecule_id, raw_guesses in zip(submission['molecule_id'], submission['smiles']):
        parsed = [candidate.strip() for candidate in str(raw_guesses).split(';')]
        parsed = [candidate for candidate in parsed if candidate]
        if not parsed:
            raise ParticipantVisibleError(f'No guesses for molecule_id {molecule_id}')
        if len(parsed) > max_rank:
            raise ParticipantVisibleError(f'At most {max_rank} semicolon-separated guesses per molecule_id, got {len(parsed)} for {molecule_id}')
        guesses_by_molecule[molecule_id] = parsed
    gate_keys = {s: heavy_atom_composition(s) for guesses in guesses_by_molecule.values() for s in guesses}
    scores = []
    unknown_ids = set(submission['molecule_id']) - set(solution['molecule_id'])
    if unknown_ids:
        print(f"Unknown molecule_ids: {sorted(unknown_ids)[:5]}{('...' if len(unknown_ids) > 5 else '')}")
    sol_dict = {}
    for _, row in solution.iterrows():
        molecule_id = row['molecule_id']
        accept_smiles = row['smiles'] if isinstance(row['smiles'], str) else ''
        candidates = [s for s in accept_smiles.split(',') if s]
        if not candidates:
            raise HostVisibleError(f'Solution has no answer SMILES for molecule_id {molecule_id}')
        accept_ik14s = {k for k in map(canonicalize_smiles_to_ik14, candidates) if k}
        accept_keys = {k for k in map(heavy_atom_composition, candidates) if k}
        if not accept_ik14s or not accept_keys:
            raise HostVisibleError(f'Solution SMILES for molecule_id {molecule_id} could not be parsed: {accept_smiles!r}')
        sol_dict[molecule_id] = (accept_ik14s, accept_keys)
    canon_cache = {}

    def canon(smiles):
        if smiles not in canon_cache:
            canon_cache[smiles] = canonicalize_smiles_to_ik14(smiles)
        return canon_cache[smiles]
    for mol_id, (acceptable, accept_keys) in sol_dict.items():
        ap = 0.0
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if gate_keys[guess] not in accept_keys:
                continue
            if canon(guess) in acceptable:
                ap = 1.0 / rank
                break
        scores.append(ap)
    return float(np.mean(scores))
