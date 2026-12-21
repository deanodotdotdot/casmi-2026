"""Cache serving-equivalent ordering on declared development candidate tables."""
import numpy as np
import pandas as pd

from .common import KEY, ids, joined, params


def run(request):
    p = params(request, (), ('column', 'higher_better', 'top', 'table_tag', 'method', 'scorer_extra'))
    from labtools.evaluate import Inputs, score_frame, model_details, validate_model_scope
    inputs = request['inputs']
    df = joined(inputs)
    allowed, forbidden = ids(inputs['dev_ids']), ids(inputs['exclude_ids'])
    if allowed & forbidden:
        raise ValueError('development selection overlaps excluded molecules')
    df = df[df.molecule_id.isin(allowed)].copy().reset_index(drop=True)
    keys = pd.read_parquet(inputs['metric_keys'])[['candidate_key', 'metric_key']].drop_duplicates()
    if keys.candidate_key.duplicated().any() or not df.candidate_key.isin(keys.candidate_key).all():
        raise ValueError('ambiguous or missing metric keys')
    df['_metric_key'] = df.candidate_key.map(keys.set_index('candidate_key').metric_key)
    spec = {'model': inputs['model']} if 'model' in inputs else {'column': p['column'], 'higher_better': p.get('higher_better', True)}
    scope = {'top': p.get('top', 100), 'tag': p.get('table_tag'), 'scorer_extra': p.get('scorer_extra', {})}
    resolver = Inputs(request['workspace'])
    details = model_details(spec, resolver)
    validation_spec = spec
    if 'method' in p:
        if 'model' not in inputs or 'merge_parameters' not in inputs:
            raise ValueError('registered prediction requires explicit model and merge_parameters inputs')
        import json
        parameters = json.load(open(inputs['merge_parameters']))
        method = parameters['variants'][p['method']]
        cfg = dict(method['rerank'])
        cfg['leader_threshold'] = cfg.get('leader_threshold', parameters['cutoff'])
        cfg['_tag'] = method.get('ranker', {}).get('tag')
        if cfg.get('class3'):
            raise ValueError('class3 generation cannot be reproduced by candidate tables')
        details = cfg, details[1]
        validation_spec = {'method': p['method']}
    validate_model_scope(validation_spec, *details, {'scope': scope})
    model_keep = details[1].doc.get('meta', {}).get('keep_ids') if details[1] is not None else None
    if model_keep and 'keep_ids' not in inputs:
        raise ValueError('model declares keep_ids; supply that leakage-clean population as an explicit keep_ids input')
    if 'keep_ids' in inputs:
        allowed &= ids(inputs['keep_ids'])
        df = df[df.molecule_id.isin(allowed)].reset_index(drop=True)
    if details[0].get('extra'):
        # All feature blocks are already explicit inputs. Avoid legacy implicit score-table discovery.
        cfg, model = details
        cfg = dict(cfg)
        cfg.pop('extra')
        details = cfg, model
    ranks = score_frame(df, spec, 'ordinary', resolver, scope, details) if len(df) else np.array([], dtype=int)
    result = df[KEY].copy()
    result['stage_order'] = -ranks.astype(float)
    # Carry the eligible population, including molecules with no retrieved rows. The
    # evaluator intersects both methods' populations before joining their predictions.
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    tab = pa.Table.from_pandas(result, preserve_index=False)
    metadata = dict(tab.schema.metadata or {})
    metadata[b'lab.selection'] = json.dumps({'version': 1, 'eligible_ids': sorted(allowed)}).encode()
    from labtools.artifacts import file_hash
    metadata[b'lab.candidates_sha256'] = file_hash(inputs['candidates']).encode()
    pq.write_table(tab.replace_schema_metadata(metadata), request['outputs']['predictions'])
