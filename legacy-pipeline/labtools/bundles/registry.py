"""The deliberately narrow inventory of the existing champion baseline.

capture() records observed local bytes for review; publication never refreshes these
pins to suppress a mismatch. It cannot assert historical execution provenance.
"""
from pathlib import Path
import json
from labtools.artifacts import file_hash

VARIANTS = {1: {'ordinary': 't1_top300', 'kept': 't1_retier_top300', 'resampled': 't1_retier_resample_top300'},
            2: {'ordinary': 't2_top300', 'resampled': 't2_retier_resample_top300'}}
SCORERS = ('frag2', 'glacier', 'analogue', 'poolstruct')


def record(root, relative):
    path = Path(root) / relative
    return {'path': relative, 'bytes': path.stat().st_size, 'sha256': file_hash(path)}


def capture(input_root):
    root = Path(input_root)
    champion = json.loads((root / 'champion.json').read_text())
    result = {'format': 'legacy-baseline-bindings/v1', 'trust': 'reviewed-current-byte-pairing',
              'historical_execution_reproduced': False, 'champion_id': champion['id'],
              'limitations': ['Historical scorer sidecars do not bind candidate or model bytes.',
                             'Current champion pins are snapshot evidence, not historical training proof.',
                             'Tier2 source pairs are newly inventoried baseline bytes and historical sidecar claims.'],
              'bindings': {}, 'sources': {}}
    champion_pins = dict(champion['data']['files'])
    for section in ('model', 'parameters', 'experiment'):
        pin = champion[section]
        champion_pins[pin['path']] = pin
    champion_pins[champion['evaluation']['suite']['path']] = champion['evaluation']['suite']
    champion_pins.update(champion['evaluation']['frozen'])
    champion_pins.update(champion['evaluation']['engine'])
    def add(relative):
        if relative not in result['sources']:
            rec = record(root, relative)
            pin = champion_pins.get(relative)
            if pin and any(pin[k] != rec[k] for k in ('sha256', 'bytes') if k in pin):
                raise ValueError(f'current source differs from champion pin: {relative}')
            result['sources'][relative] = rec
        return result['sources'][relative]
    folds = json.loads((root / 'build/rankers/hygiene/folds_t2.json').read_text())
    for tier, variants in VARIANTS.items():
        for variant, tag in variants.items():
            candidate = add(f'build/merge/rerank_{tag}.parquet')
            for scorer in SCORERS:
                for fold in ([None] + list(range(5)) if tier == 2 and scorer == 'frag2' else [None]):
                    suffix = '' if fold is None else f'_fold{fold}'
                    feature = add(f'build/rankers/{scorer}/scores_{tag}{suffix}.parquet')
                    sidecar = add(feature['path'].replace('.parquet', '.json'))
                    metadata = json.loads((root / sidecar['path']).read_text())
                    if metadata['table'] != tag or metadata['scorer'] != scorer:
                        raise ValueError('legacy sidecar disagrees with canonical baseline inventory')
                    binding_id = f't{tier}_{variant}_{scorer}{suffix}'
                    binding = {'source_candidates': candidate, 'legacy_features': feature, 'legacy_record': sidecar,
                               'record': {f: metadata.get(f) for f in ('scorer', 'version', 'table', 'columns', 'rows', 'molecules', 'conditions', 'fold', 'derived_from')},
                               'top': 300, 'champion_pinned': feature['path'] in champion['data']['files']}
                    if metadata.get('scope', {}).get('molecules_file'):
                        binding['population_ids'] = add(metadata['scope']['molecules_file'])
                    if metadata.get('derived_from'):
                        binding['derivation_source'] = add(f'build/rankers/poolprior/scores_{tag}.parquet')
                    if fold is not None:
                        binding['scoring_molecule_ids'] = folds['folds'][str(fold)]
                    result['bindings'][binding_id] = binding
    paths = ['champion.json', champion['model']['path'], champion['parameters']['path'],
             'suites/dev-v2-top300.json', 'benchmark/frozen/tier1.json', 'benchmark/frozen/tier2.json',
             'benchmark/frozen/final_slice_t1.txt', 'benchmark/frozen/exclude_keys.txt',
             'benchmark/frozen/exclude_alias_keys.txt', 'benchmark/frozen/alias_keys_t1.json',
             'benchmark/frozen/alias_keys_t2.json', 'build/benchmark/tier1_answers.parquet',
             'build/benchmark/tier1_queries.parquet', 'build/benchmark/tier2_queries.parquet',
             'build/merge/features_t1_AB.parquet', 'build/rankers/scope/candidate_metric_keys.parquet',
             'build/rankers/regroup/dev_glacier_clean.txt', 'build/clean/combined.parquet',
             'build/benchmark/peak_twins.parquet', 'build/pool/pool.parquet',
             'build/rankers/hygiene/folds_t2.json', 'build/merge/rerank_t2.parquet',
             'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt',
             'build/rankers/analogue/kaggle_dataset/analogue_structures.parquet',
             'predict/scorers/frag2_losses.json']
    paths += [f'build/rankers/hygiene/{name}_fold{k}.{ext}' for k in range(5)
              for name, ext in [('train', 'txt'), ('test', 'txt'), ('frag2_losses', 'json')]]
    for relative in paths:
        add(relative)
    return result
