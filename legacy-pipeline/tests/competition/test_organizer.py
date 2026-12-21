"""Differential checks against audited functions from the pinned organizer notebook."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark.competition import organizer
from benchmark.competition.metric import official_solution, rank_submission


def test_audited_extraction_matches_pinned_ast():
    source = Path(organizer.__file__)
    record = json.loads(source.with_name('organizer_source.json').read_text())
    names = {'HostVisibleError', 'ParticipantVisibleError', 'canonicalize_smiles_to_ik14', 'heavy_atom_composition', 'score'}
    nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    digest = hashlib.sha256(ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False).encode()).hexdigest()
    assert digest == record['upstream_scoring_ast_sha256']
    assert 'subprocess' not in {n.id for n in ast.walk(ast.parse(source.read_text())) if isinstance(n, ast.Name)}


@pytest.mark.parametrize('answer,guesses,expected', [
    ('CCO', 'invalid;CCO', 2),
    ('CCO', ';'.join(['C'] * 24 + ['CCO']), 25),
    ('CCO', 'C;C;CCO;CCO', 3),
    ('CC(=O)C', 'CC(O)=C', 1),
    ('C[C@H](N)C(=O)O', 'CC(N)C(=O)O', 1),
    ('C=C(C)C1CCC2CCC(=O)C=C2C1', 'C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1', 1),
    ('[NH3+]CC(=O)[O-]', '[NH3+]CC(=O)O', 1),
    ('CCO;CCCC', 'CCC;CCCC', 2),
    ('CCO', '*;CCO', 2),
    ('CCO', 'CC1=CC(=C(C(=C1)C)[Si+]2C3=C(C4CCC3CC4)C5=C(C6CCC5CC6)C7=C2C8CCC7CC8)C;CCO', 2),
    ('CCO', 'CCN', 0),
])
def test_per_molecule_rank_differential(answer, guesses, expected):
    answers = pd.DataFrame({'molecule_id': ['m'], 'smiles': [answer]})
    sub = pd.DataFrame({'molecule_id': ['m'], 'smiles': [guesses]})
    per = rank_submission(sub, answers)
    official = organizer.score(official_solution(answers), sub, 'molecule_id')
    assert per['rank'].tolist() == [expected]
    assert per.rr.iloc[0] == official


@pytest.mark.parametrize('rows', [[], [('m', '')], [('m', np.nan)], [('m', 'CCO'), ('m', 'C')], [('m', ';'.join(['C'] * 26))]])
def test_format_error_differential(rows):
    from predict.submission import SubmissionError
    answers = pd.DataFrame({'molecule_id': ['m'], 'smiles': ['CCO']})
    sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    with pytest.raises(organizer.ParticipantVisibleError):
        organizer.score(official_solution(answers), sub, 'molecule_id')
    with pytest.raises(SubmissionError):
        rank_submission(sub, answers)


def test_missing_and_unknown_differential():
    answers = pd.DataFrame({'molecule_id': ['m', 'missing'], 'smiles': ['CCO', 'CCCC']})
    sub = pd.DataFrame({'molecule_id': ['m', 'unknown'], 'smiles': ['C;CCO', 'CCCC']})
    per = rank_submission(sub, answers)
    assert per['rank'].tolist() == [2, 0]
    assert per.rr.mean() == organizer.score(official_solution(answers), sub, 'molecule_id') == .25


def test_canonicalization_failure_has_no_raw_molecule_fallback(monkeypatch):
    class Broken:
        def Canonicalize(self, mol):
            raise RuntimeError('controlled canonicalization failure')
    monkeypatch.setattr(organizer, '_tautomer_canonicalizer', Broken())
    assert organizer.canonicalize_smiles_to_ik14('CCO') is None
    assert organizer.heavy_atom_composition('*') == (('*', 1),)
