"""Policy belongs to suites; experiments describe predictions, never selection or promotion."""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from labtools.artifacts import read_json
from labtools.paths import ROOT, file_hash, snapshot_path, snapshot_roots
KEY = ['condition', 'molecule_id', 'candidate_key']
VARIANTS = ('ordinary', 'kept', 'resampled')
GROUPS = ('class1_refs', 'class2_A', 'class2_B', 'regrouped_kept', 'regrouped_resampled')


def strict(doc, required, optional=()):
    missing, extra = set(required) - doc.keys(), doc.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f'configuration fields: missing {sorted(missing)}, unknown {sorted(extra)}')


def validate_suite(s):
    strict(s, ('version', 'name', 'metric', 'selection', 'frozen', 'exclude', 'training_exclusions',
               'library_mask', 'metadata', 'would_be', 'metric_keys', 'tables', 'scope', 'slices', 'promotion'))
    if s['version'] != 1 or s['metric'] != 'MRR@25' or s['selection'] != 'frozen-tier1-minus-final':
        raise ValueError('unsupported suite version, metric or molecule selection')
    if s['library_mask'] != 'benchmark.conditions.library_mask':
        raise ValueError('unsupported library mask')
    keys = s['metric_keys']
    if not (isinstance(keys, str) or (isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys))):
        raise ValueError('metric_keys must be a path or a non-empty list of paths')
    strict(s['tables'], VARIANTS)
    strict(s['scope'], ('top', 'tag', 'scorer_extra'))
    if type(s['scope']['top']) is not int or s['scope']['top'] <= 0:
        raise ValueError('suite scope.top must be a positive integer')
    if s['scope']['tag'] is not None:
        from rankers.common import check_tag
        check_tag(s['scope']['tag'])
    if not isinstance(s['scope']['scorer_extra'], dict):
        raise ValueError('scope.scorer_extra must be an object')
    strict(s['promotion'], ('description', 'min_delta', 'min_ci_low', 'required'))
    if set(s['promotion']['required']) != set(GROUPS):
        raise ValueError('promotion must require all five realistic readings')
    for k in ('min_delta', 'min_ci_low'):
        if not isinstance(s['promotion'][k], (float, int)) or not np.isfinite(s['promotion'][k]):
            raise ValueError(f'invalid promotion threshold {k}')


def validate_experiment(e):
    strict(e, ('version', 'name', 'training_exclusions'), ('method', 'model', 'column', 'higher_better', 'scores', 'keep_ids'))
    if e['version'] != 1 or sum(k in e for k in ('method', 'model', 'column')) != 1:
        raise ValueError('experiment needs version 1 and exactly one of method, model, column')
    if 'scores' in e:
        strict(e['scores'], VARIANTS)
    if 'higher_better' in e and not isinstance(e['higher_better'], bool):
        raise ValueError('higher_better must be boolean')


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.identities = {}

    def path(self, value):
        p = Path(value)
        base = ROOT if p.parts[:1] == ('predict',) or p.parts[:2] == ('benchmark', 'frozen') else self.root
        ranker_build = not p.is_absolute() and p.parts[:2] == ('build', 'rankers')
        overlay = snapshot_path(p) if ranker_build else None
        if ranker_build and 'scores_' in p.name and overlay is None and snapshot_roots():
            raise ValueError(f'score table missing from explicit snapshots: {p}')
        p = p if p.is_absolute() else overlay or base / p
        p = p.resolve()
        if str(p) not in self.identities:
            self.identities[str(p)] = {'sha256': file_hash(p), 'bytes': p.stat().st_size}
        return p

    def sha256(self, value):
        return self.identities[str(self.path(value))]['sha256']


def ids_file(path):
    return {l.split('#')[0].strip() for l in Path(path).read_text().splitlines() if l.split('#')[0].strip()}


def model_details(spec, inputs):
    """Resolve serving configuration and checkpoint before selecting the shared population.

    A method's configuration is its registered rerank block. A model export has none, so its extra scorers and table
    tag come from its metadata (rankers/stack.py: meta.scorers, meta.table_tag); its score tables are then joined
    exactly as a method's registered `extra` tables are."""
    from predict.rerank import TreeModel
    if 'column' in spec:
        return {}, None
    if 'method' in spec:
        params = read_json(inputs.path('predict/merge_params.json'))
        method = params['variants'][spec['method']]
        cfg = dict(method['rerank'])
        cfg['leader_threshold'] = cfg.get('leader_threshold', params['cutoff'])
        cfg['_tag'] = method.get('ranker', {}).get('tag')
        name = cfg.get('model', 'rerank_model.json')
        path = name if '/' in name else 'predict/' + name
    else:
        cfg, path = None, spec['model']
    model = TreeModel.read(inputs.path(path))
    if cfg is None:
        meta = model.doc.get('meta', {})
        cfg = {'_tag': meta.get('table_tag')}
        if meta.get('scorers'):
            cfg['extra'] = list(meta['scorers'])
    if cfg.get('class3'):
        raise ValueError('class3 generation changes the submitted list; candidate tables cannot reproduce it')
    return cfg, model


def validate_model_scope(spec, cfg, model, suite):
    """The model's candidate scope (top, table tag) must be the suite's. A method's registered scorer options must be
    the suite's too; a model export records none (its variant is registered separately, rankers/scope.py register), so
    it is read with the suite's score tables, which is what scope.scorer_extra describes."""
    if model is None:
        return
    meta = model.doc.get('meta', {})
    exported_top = 100 if meta.get('top') is None else meta['top']
    top = cfg.get('top', exported_top)
    tag = cfg['_tag']
    if top != suite['scope']['top'] or tag != suite['scope']['tag']:
        raise ValueError(f"model scope top={top}, tag={tag} differs from suite {suite['scope']}")
    if 'method' in spec:
        if 'top' in cfg and meta.get('top') is not None and cfg['top'] != meta['top']:
            raise ValueError('registered scope differs from exported model scope')
        if meta.get('table_tag') is not None and meta['table_tag'] != tag:
            raise ValueError('registered table tag differs from exported model table_tag')
        if cfg.get('scorer_extra', {}) != suite['scope']['scorer_extra']:
            raise ValueError('model scorer configuration differs from suite scope.scorer_extra')


def join_features(frame, path):
    """Missing computed rows are errors; present rows may legitimately contain NaN features."""
    scores = pd.read_parquet(path)
    scores['molecule_id'] = scores['molecule_id'].astype(str)
    if scores.duplicated(KEY).any():
        raise ValueError('duplicate score keys')
    if set(scores.columns).difference(KEY) & set(frame):
        raise ValueError('score columns collide with candidate table')
    joined = frame.merge(scores, on=KEY, how='left', validate='one_to_one', indicator=True, sort=False)
    if (joined['_merge'] != 'both').any():
        raise ValueError('score table is missing candidate rows; explicit NaN values are allowed')
    return joined.drop(columns='_merge')


def score_frame(df, spec, variant, inputs, scope=None, details=None):
    """Serving model/prior/adjustment/order semantics, with invalid and duplicate guesses removed."""
    from rankers.report import order_rank
    from benchmark.merge_rerank import order_key
    from predict.rerank import FEATURES
    from types import SimpleNamespace
    frame = df.copy()
    if 'scores' in spec:
        frame = join_features(frame, inputs.path(spec['scores'][variant]))
    cfg, model = details if details is not None else model_details(spec, inputs)
    if cfg.get('extra') and 'scores' not in spec:
        from rankers.common import table_name
        scope = scope or {'top': cfg.get('top', 100), 'tag': cfg.get('_tag')}
        suffix = table_name(1, variant != 'ordinary', 'resample' if variant == 'resampled' else None,
                            scope['top'], scope['tag'])
        for scorer in cfg['extra']:
            frame = join_features(frame, inputs.path(f'build/rankers/{scorer}/scores_{suffix}.parquet'))
    frame['mol'] = pd.factorize(pd.MultiIndex.from_frame(frame[['condition', 'molecule_id']]))[0]
    if model is not None:
        from predict import prior
        from predict.scorers import load
        from predict.adjust import from_config
        meta = prior.meta_of(model)
        extras = cfg.get('extra', [])
        if 'method' in spec or extras:
            features = tuple(FEATURES) + tuple(c for name in extras for c in load(name).columns)
        else:
            features = tuple(model.features)
            features += tuple(c for c in meta.get('feature_subset', {}).get('dropped', []) if c not in features)
        adjustment = from_config(cfg.get('adjust'))
        if adjustment is not None:
            if 'prior_beta' in cfg or meta.get('prior') is not None:
                raise ValueError('two-stage adjustment with a prior is unsupported by serving')
            served = adjustment.model_view(model, features)
        else:
            served = prior.served_model(model, features, cfg)
        values = served.raw(frame[list(served.features)].to_numpy(np.float64)).astype(np.float64)
        if adjustment is not None:
            values = adjustment.table(values, frame['mol'].to_numpy(), frame['position'].to_numpy(),
                                      frame['composition'].to_numpy(), frame[list(adjustment.columns)].to_numpy(np.float64))
        if not np.isfinite(values).all():
            raise ValueError('non-finite model margin')
    else:
        values = frame[spec['column']].to_numpy(float)
        if np.isinf(values).any():
            raise ValueError('infinite candidate scores')
        if not spec.get('higher_better', True):
            values = -values
        values = np.where(np.isnan(values), -np.finfo(np.float64).max, values)
    variant_order = cfg.get('variant', 'A')
    if variant_order not in ('A', 'B'):
        raise ValueError('unsupported ordering variant')
    t = SimpleNamespace(position=frame['position'].to_numpy(), group=frame['mol'].to_numpy(),
                        metric_key=frame['_metric_key'].to_numpy() if cfg.get('dedup', True) else None,
                        X=frame[list(FEATURES)].to_numpy() if variant_order == 'B' else None)
    frame['_order'] = order_key(t, values, variant_order, cfg.get('leader_threshold'))
    valid = frame['_metric_key'].notna() & frame['_metric_key'].ne('') & ~np.isneginf(frame['_order'])
    ranks = np.full(len(frame), np.iinfo(np.int32).max, dtype=np.int64)
    if valid.any():
        ranks[valid] = order_rank(frame.loc[valid], '_order')
    return ranks


def statistics(pm):
    from benchmark.scorer import bootstrap_ci, paired_difference
    a, b = pm['candidate_rr'].to_numpy(), pm['baseline_rr'].to_numpy()
    pair = paired_difference(pd.DataFrame({'molecule_id': pm.index, 'rr': a}),
                             pd.DataFrame({'molecule_id': pm.index, 'rr': b}))
    return {'n': len(pm), 'candidate_mrr': float(a.mean()), 'baseline_mrr': float(b.mean()),
            'candidate_ci95': list(bootstrap_ci(a)), 'baseline_ci95': list(bootstrap_ci(b)),
            'paired': pair, 'retrieval_recall': float(pm['retrieved'].mean())}


def render(result):
    lines = [f"# {result['experiment']['name']} against {result['baseline']['name']}", '',
             f"Evaluation: {result['evaluation_status']}. Promotion criteria: {result['promotion']['status']}.", '',
             '| reading | n | MRR@25 | baseline | paired delta (95% CI) | retrieval recall |',
             '|---|---:|---:|---:|---|---:|']
    for name, s in result['readings'].items():
        p = s['paired']
        lines.append(f"| {name} | {s['n']} | {s['candidate_mrr']:.6f} | {s['baseline_mrr']:.6f} | {p['difference']:.6f} {p['ci95']} | {s['retrieval_recall']:.6f} |")
    lines += ['', result['suite']['promotion']['description'], '',
              f"Runtime: {result['resources']['seconds']:.2f} s; peak process memory: {result['resources']['peak_rss_bytes']} bytes.",
              'Full slices, per-molecule ranks, identities and policy checks are in result.json.']
    return '\n'.join(lines) + '\n'


def metric_key_paths(suite):
    keys = suite['metric_keys']
    return [keys] if isinstance(keys, str) else keys


def metric_keys(suite, inputs):
    """candidate_key -> metric_key over the suite's files, layered in order (as rankers.regroup.metric_keys layers
    rankers-regroup2's keys under the shared file). A key with two different metric keys is an error."""
    frames = [pd.read_parquet(inputs.path(p), columns=['candidate_key', 'metric_key']) for p in metric_key_paths(suite)]
    keys = pd.concat(frames, ignore_index=True).drop_duplicates()
    if keys['candidate_key'].duplicated().any():
        raise ValueError('duplicate candidate metric keys')
    return keys.set_index('candidate_key')['metric_key']


def evaluation_inputs(experiment, baseline, suite, input_root):
    """Resolve dependencies before choosing a content-addressed evaluation workspace."""
    validate_suite(suite)
    inputs = Inputs(input_root)
    for field in ('frozen', 'exclude', 'metadata', 'would_be'):
        inputs.path(suite[field])
    for path in metric_key_paths(suite):
        inputs.path(path)
    for path in list(suite['tables'].values()) + suite['training_exclusions']:
        inputs.path(path)
    from rankers.common import table_name
    for spec in (experiment, baseline):
        validate_experiment(spec)
        cfg, model = model_details(spec, inputs)
        validate_model_scope(spec, cfg, model, suite)
        for path in spec['training_exclusions']:
            inputs.path(path)
        for path in [spec.get('keep_ids'), model.doc.get('meta', {}).get('keep_ids') if model else None]:
            if path:
                inputs.path(path)
        if 'scores' in spec:
            for path in spec['scores'].values():
                inputs.path(path)
        else:
            for scorer in cfg.get('extra', []):
                for variant in VARIANTS:
                    suffix = table_name(1, variant != 'ordinary', 'resample' if variant == 'resampled' else None,
                                        suite['scope']['top'], suite['scope']['tag'])
                    inputs.path(f'build/rankers/{scorer}/scores_{suffix}.parquet')
    return inputs.identities


def evaluate(experiment, baseline, suite, output, input_root=ROOT, expected_manifest=None):
    from rankers.report import per_molecule
    from labtools.artifacts import source_identity, environment_identity, verify_files, atomic_json, identity
    # The prepared inputs were hashed when the workspace was prepared; they are verified once, before the bundle is
    # published, which catches any change since then.
    source = source_identity()
    if expected_manifest is not None and source['sha256'] != expected_manifest['source']['sha256']:
        raise ValueError('working source differs from prepared manifest')
    environment = environment_identity()
    start = time.monotonic()
    validate_suite(suite)
    for spec in (experiment, baseline):
        validate_experiment(spec)
    inputs = Inputs(input_root)
    if expected_manifest is not None:
        inputs.identities.update(expected_manifest['inputs'])
    details = {name: model_details(spec, inputs) for name, spec in [('candidate', experiment), ('baseline', baseline)]}
    for spec, (cfg, model) in zip((experiment, baseline), details.values()):
        validate_model_scope(spec, cfg, model, suite)
    frozen = read_json(inputs.path(suite['frozen']))['molecules']
    ids = sorted(set(frozen) - ids_file(inputs.path(suite['exclude'])))
    clean_sources = []
    for label, spec in [('candidate', experiment), ('baseline', baseline)]:
        model = details[label][1]
        for path in [spec.get('keep_ids'), (model.doc.get('meta', {}).get('keep_ids') if model is not None else None)]:
            if path:
                ids = sorted(set(ids) & ids_file(inputs.path(path)))
                clean_sources.append(str(inputs.path(path)))
    if not ids:
        raise ValueError('suite selects no dev molecules')
    exclusion_hashes = sorted(inputs.sha256(p) for p in suite['training_exclusions'])
    for spec in (experiment, baseline):
        if sorted(inputs.sha256(p) for p in spec['training_exclusions']) != exclusion_hashes:
            raise ValueError('experiment training exclusions differ from suite (declaration, not proof of training hygiene)')
    metadata = pd.read_parquet(inputs.path(suite['metadata']))
    metadata['molecule_id'] = metadata['molecule_id'].astype(str)
    wb = pd.read_parquet(inputs.path(suite['would_be']), columns=['molecule_id', 'would_be']).drop_duplicates()
    wb['molecule_id'] = wb['molecule_id'].astype(str)
    metadata = metadata.merge(wb, on='molecule_id', validate='one_to_one').set_index('molecule_id').loc[ids]
    groups = {'class1_refs': ('ordinary', 'class1', metadata.index[metadata['refs'].astype(str) != '0'].tolist()),
              'class2_A': ('ordinary', 'class2', metadata.index[metadata['would_be'] == 'A'].tolist()),
              'class2_B': ('ordinary', 'class2', metadata.index[metadata['would_be'] == 'B'].tolist())}
    for v in ('kept', 'resampled'):
        groups['regrouped_' + v] = (v, 'class2', groups['class2_B'][2])
    keys = metric_keys(suite, inputs)
    readings, slices, per = {}, {}, {}
    for variant in VARIANTS:
        df = pd.read_parquet(inputs.path(suite['tables'][variant]))
        df['molecule_id'] = df['molecule_id'].astype(str)
        if not df['candidate_key'].isin(keys.index).all():
            raise ValueError('candidate missing from metric-key mapping')
        df['_metric_key'] = df['candidate_key'].map(keys)
        if not pd.api.types.is_bool_dtype(df['is_answer']) or df['is_answer'].isna().any():
            raise ValueError('is_answer must contain non-null booleans')
        positions = df['position'].to_numpy(float)
        if (df.duplicated(KEY).any() or df.duplicated(['condition', 'molecule_id', 'position']).any()
                or not np.isfinite(positions).all() or (positions < 1).any()
                or (positions != np.floor(positions)).any() or (positions > suite['scope']['top']).any()):
            raise ValueError('duplicate candidate keys or invalid positions')
        df = df[df['molecule_id'].isin(ids) & df['condition'].isin(['class1', 'class2'])].copy().reset_index(drop=True)
        all_ranks = {label: score_frame(df, spec, variant, inputs, suite['scope'], details[label]) if len(df) else np.array([], dtype=int)
                     for label, spec in [('candidate', experiment), ('baseline', baseline)]}
        for group, (v, cond, selected) in groups.items():
            if v != variant:
                continue
            if not selected:
                raise ValueError(f'empty required group: {group}')
            mask = df['molecule_id'].isin(selected) & (df['condition'] == cond)
            sub = df[mask].copy().reset_index(drop=True)
            # Conditions are ranked separately. Molecules missing from retrieval remain zero in per_molecule.
            ranks = {label: values[mask] for label, values in all_ranks.items()}
            pm = per_molecule(sub, ranks, selected)
            pm['retrieved'] = sub.groupby('molecule_id')['is_answer'].any().reindex(selected).fillna(False).astype(bool)
            readings[group] = statistics(pm)
            per[group] = pm.reset_index(names='molecule_id').to_dict('records')
            slices[group] = {}
            for field in suite['slices']:
                if field not in metadata:
                    raise ValueError(f'unknown slice field {field}')
                slices[group][field] = {str(value): statistics(pm.loc[m.index])
                                        for value, m in metadata.loc[selected].groupby(field, dropna=False)}
    policy = suite['promotion']
    checks = {g: readings[g]['paired']['difference'] > policy['min_delta'] and
              readings[g]['paired']['ci95'][0] >= policy['min_ci_low'] for g in policy['required']}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'format': 1, 'evaluation_status': 'completed', 'experiment': experiment, 'baseline': baseline,
              'suite': suite, 'promotion': {'status': 'passed' if all(checks.values()) else 'failed', 'checks': checks},
              'selection': {'molecule_ids': ids, 'leakage_clean_sources': sorted(set(clean_sources))},
              'readings': readings, 'slices': slices, 'per_molecule': per, 'inputs': inputs.identities,
              'resources': {'seconds': time.monotonic() - start, 'peak_rss_bytes': rss if sys.platform == 'darwin' else rss * 1024,
                            'memory_scope': 'current process high-water mark; excludes workers'},
              'source': source, 'environment': environment}
    manifest = {'format': 1, 'experiment': experiment, 'baseline': baseline, 'suite': suite,
                'selection': result['selection'], 'source': source, 'environment': environment,
                'inputs': inputs.identities, 'training_exclusions': exclusion_hashes}
    result['manifest_sha256'] = identity(manifest)
    output = Path(output)
    if output.exists():
        raise ValueError(f'output exists: {output}')
    # The complete bundle becomes visible together; failed evaluations leave no completed report.
    import os
    import shutil
    import tempfile
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.evaluation-', dir=output.parent))
    try:
        atomic_json(stage / 'manifest.json', manifest)
        atomic_json(stage / 'result.json', result)
        (stage / 'report.md').write_text(render(result))
        verify_files(inputs.identities)  # every read, and every prepared input (seeded above), hashed once here
        if source_identity()['sha256'] != source['sha256']:
            raise ValueError('working source changed during evaluation')
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return result
