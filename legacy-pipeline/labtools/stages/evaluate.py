"""Evaluate cached orderings through the unchanged, versioned local evaluator.

This adapter is for the current table-based development suite, not a new retrieval or
class-3 evaluation policy. It keeps cohort selection and promotion in labtools.evaluate.
"""
from copy import deepcopy
import json
from pathlib import Path

from .common import params


def run(request):
    p = params(request, (), ('candidate_name', 'baseline_name'))
    from labtools.artifacts import read_json, file_hash
    from labtools.evaluate import evaluate, VARIANTS
    inp = request['inputs']
    suite = deepcopy(read_json(inp['suite']))
    # Only bind each existing suite file reference to an explicitly supplied copy.
    # The files' bytes and suite policy are bound into the stage identity.
    for field in ('frozen', 'exclude', 'metadata', 'would_be'):
        suite[field] = inp[field]
    suite['tables'] = {v: inp['candidates_' + v] for v in VARIANTS}
    suite['metric_keys'] = [inp[k] for k in sorted(inp) if k.startswith('metric_keys')]
    exclusions = [inp[k] for k in sorted(inp) if k.startswith('training_exclusion_')]
    if not suite['metric_keys'] or len(exclusions) != len(suite['training_exclusions']):
        raise ValueError('explicit metric keys and all training exclusions are required')
    suite['training_exclusions'] = exclusions
    def spec(label):
        import pyarrow.parquet as pq
        populations = []
        for v in VARIANTS:
            metadata = pq.read_metadata(inp[label + '_' + v]).metadata or {}
            if metadata.get(b'lab.candidates_sha256') != file_hash(inp['candidates_' + v]).encode():
                raise ValueError('prediction belongs to different candidates or lacks candidate provenance')
            if b'lab.selection' not in metadata:
                raise ValueError('candidate-order/v1 requires eligible-population metadata')
            selection = json.loads(metadata[b'lab.selection'])
            if selection.get('version') != 1:
                raise ValueError('unsupported prediction population version')
            populations.append(set(selection['eligible_ids']))
        if any(pop != populations[0] for pop in populations[1:]):
            raise ValueError('prediction variants disagree on their eligible population')
        eligible = populations[0]
        if label + '_keep_ids' in inp:
            from .common import ids
            eligible &= ids(inp[label + '_keep_ids'])
        selection_file = Path(request['workspace']) / (label + '-eligible.txt')
        selection_file.write_text('\n'.join(sorted(eligible)) + '\n')
        result = {'version': 1, 'name': p.get(label + '_name', label), 'column': 'stage_order',
                  'training_exclusions': exclusions,
                  'scores': {v: inp[label + '_' + v] for v in VARIANTS}, 'keep_ids': str(selection_file)}
        return result
    result = evaluate(spec('candidate'), spec('baseline'), suite, request['outputs']['evaluation'], request['workspace'])
    # A completed comparison is publishable even if the promotion gate fails.
    print('Promotion:', result['promotion']['status'])
