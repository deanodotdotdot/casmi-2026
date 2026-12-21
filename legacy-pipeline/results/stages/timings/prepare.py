"""Create deterministic, development-only timing graphs; never select by outcomes."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--bundle', default='champion-baseline')
    parser.add_argument('--per-group', type=int, default=10)
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error('--per-group must be positive')
    args.workspace.mkdir(parents=True, exist_ok=False)
    import pandas as pd
    from labtools.artifacts import atomic_json, file_hash
    from labtools.bundles import locate, resolve
    from labtools.recipes.champion import ref, output, asset
    from labtools.recipes.verify import scorer_pipeline
    from labtools.stages.common import ids
    manifest = locate(args.bundle)
    base = resolve(manifest)
    def source(stage, name):
        return base['stages'][stage]['inputs'][name]['file']
    permitted = (ids(source('policy', 'dev_ids')) & ids(source('policy', 'keep_ids'))
                 - ids(source('policy', 'exclude')))
    frame = pd.read_parquet(source('policy', 'would_be'), columns=['condition', 'molecule_id', 'would_be'])
    frame = frame[(frame.condition == 'class2') & frame.molecule_id.isin(permitted)]
    groups = {group: sorted(set(frame.loc[frame.would_be == group, 'molecule_id']))[:args.per_group]
              for group in ('A', 'B')}
    if any(len(v) != args.per_group for v in groups.values()):
        raise ValueError('insufficient permitted molecules for the requested sample')
    selected = sorted(set(sum(groups.values(), [])))
    graph = scorer_pipeline(str(manifest), selected)
    graph['name'] = 'timing-scorers'
    atomic_json(args.workspace / 'scorers.json', graph)
    representation = deepcopy(graph)
    stages = representation['stages']
    stages['requests'] = {'producer': 'labtools.representations.stage:requests',
        'parameters': {'kind': 'glacier', 'top_positions': 100},
        'inputs': {'candidates': ref('sample_ordinary', 'candidates', 'candidates/v1'),
                   'queries': asset(base, 'queries_t1', 'queries'),
                   'structures': deepcopy(base['stages']['structures']['inputs']['structures'])},
        'outputs': {'requests': output('requests.parquet', 'representation-requests/v1')}}
    stages['simulations'] = {'producer': 'labtools.representations.stage:run',
        'parameters': {'kind': 'glacier'},
        'inputs': {'requests': ref('requests', 'requests', 'representation-requests/v1'),
                   'checkpoint': asset(base, 'glacier_asset', 'checkpoint')},
        'outputs': {'representations': output('simulations.json', 'molecular-representations/v1')}}
    stages['representation_features'] = deepcopy(stages['computed_glacier_ordinary'])
    stages['representation_features']['inputs']['simulations'] = ref('simulations', 'representations', 'molecular-representations/v1')
    stages['representation_features']['parameters']['representations'] = {'glacier': 'simulations'}
    representation.update(name='timing-representations', target='representation_features')
    atomic_json(args.workspace / 'representations.json', representation)
    from labtools.stages.engine import load_pipeline
    for name in ('scorers', 'representations'):
        load_pipeline(args.workspace / (name + '.json'))
    atomic_json(args.workspace / 'selection.json', {
        'selection_rule': 'first lexicographic permitted class2 IDs in each would-be A/B group; no outcome selection',
        'groups': groups, 'molecule_ids': selected, 'final_slice_excluded': True,
        'bundle': {'path': str(manifest), 'sha256': file_hash(manifest)},
        'source_hashes': {name: file_hash(source('policy', name)) for name in ('would_be', 'dev_ids', 'keep_ids', 'exclude')},
        'scorer_graph_sha256': file_hash(args.workspace / 'scorers.json'),
        'representation_graph_sha256': file_hash(args.workspace / 'representations.json')})
    print(args.workspace / 'selection.json')


if __name__ == '__main__':
    main()
