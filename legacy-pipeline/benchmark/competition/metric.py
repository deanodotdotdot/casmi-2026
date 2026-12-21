"""Per-molecule ranks using the pinned organizer's canonicalization and composition.

Internal answer lists use semicolons; the organizer's solution table uses commas.
Submission delimiters stay semicolons. The legacy benchmark scorer is unchanged.
"""
from functools import lru_cache

import pandas as pd

from predict.submission import split_guesses, validate_submission
from . import organizer


@lru_cache(maxsize=1_000_000)
def key_and_composition(smiles):
    organizer.install_dependencies()
    return organizer.canonicalize_smiles_to_ik14(smiles), organizer.heavy_atom_composition(smiles)


def official_solution(answers):
    result = answers[['molecule_id', 'smiles']].copy()
    result['smiles'] = result.smiles.map(lambda value: ','.join(split_guesses(value)))
    return result


def rank_submission(submission, answers, processes=1):
    """Ranks on every answer molecule; same semantics as pinned organizer.score.

    Processes is accepted for interface compatibility. The small metric-key
    memo is process-local: this judge never writes to a shared cache.
    """
    guesses = validate_submission(submission)
    organizer.install_dependencies()
    rows = []
    for row in answers.itertuples():
        mid = str(row.molecule_id)
        accepted = [key_and_composition(s) for s in split_guesses(row.smiles)]
        # Organizer uses separate sets, not paired key/composition tuples.
        keys = {k for k, _ in accepted if k}
        comps = {c for _, c in accepted if c}
        if not keys or not comps:
            raise organizer.HostVisibleError(f'no valid accepted structure for {mid}')
        rank, valid, formula_top1, formula_any = 0, 0, False, False
        for i, guess in enumerate(guesses.get(mid, ()), 1):
            key, comp = key_and_composition(guess)
            valid += bool(key)
            formula_ok = comp in comps
            formula_any |= formula_ok
            formula_top1 |= i == 1 and formula_ok
            if rank == 0 and formula_ok and key in keys:
                rank = i
        rows.append((mid, rank, 1.0 / rank if rank else 0.0, mid in guesses, formula_top1, formula_any, valid))
    return pd.DataFrame(rows, columns=['molecule_id', 'rank', 'rr', 'submitted', 'formula_top1', 'formula_any', 'n_valid'])
