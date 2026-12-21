"""Opt-in truth-free inference event stream. No labels or expected identities enter here."""
from __future__ import annotations

import json
import time
from pathlib import Path

TRACE = 'competition-trace/v1'


class Trace:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('')
        self.start = time.monotonic()
        self.sequence = 0

    def emit(self, molecule_id, stage, smiles=(), *, status='available', reason=None, **detail):
        # Ordered raw strings preserve duplicates/invalid guesses and never change
        # serving's own canonicalization, metric memo, RNG or ordering.
        values = list(smiles) if status == 'available' else None
        record = {'contract': TRACE, 'sequence': self.sequence, 'molecule_id': str(molecule_id),
                  'stage': stage, 'status': status, 'smiles': values,
                  'count': len(values) if values is not None else None,
                  'elapsed_seconds': time.monotonic() - self.start, **detail}
        if reason:
            record['reason'] = reason
        with self.path.open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        self.sequence += 1

    def keys(self, molecule_id, stage, keys, smiles_of, **detail):
        self.emit(molecule_id, stage, [smiles_of(k) for k in keys], **detail)
