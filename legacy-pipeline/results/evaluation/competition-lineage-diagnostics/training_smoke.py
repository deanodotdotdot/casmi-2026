"""Small actual XGBoost fits on explicit synthetic chemistry; no scientific score claim.

Run with the repository interpreter. All generated inputs/weights stay in a fresh
private build/lab directory. The active stage engine executes freeze -> fit.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    import pandas as pd
    from labtools.artifacts import atomic_json, identity
    from labtools.stages.engine import execute
    from benchmark.competition.lineage import load_receipt
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    molecules = ['a', 'b', 'c', 'd', 'neg']
    structures = ['CCO', 'c1ccccc1', 'C1CCCCC1', 'c1ccncc1', 'c1ccoc1']
    members = [dict(molecule_id=k, smiles=s, source='synthetic-fixture', partition='development' if k == 'd' else 'train')
               for k, s in zip(molecules, structures)]
    atomic_json(output / 'members.json', members)
    rows = []
    for m in molecules[:4]:
        for c in ('class1', 'class2'):
            rows += [dict(condition=c, molecule_id=m, candidate_key=m, is_answer=True, position=1, x=1.),
                     dict(condition=c, molecule_id=m, candidate_key='neg', is_answer=False, position=2, x=0.)]
    pd.DataFrame(rows).to_parquet(output / 'candidates.parquet', index=False)
    (output / 'train.txt').write_text('a\nb\nc\nd\nallowed-but-absent\n')
    (output / 'exclude.txt').write_text('policy-forbidden-fixture\n')
    def file(name, contract):
        return {'file': str(output / name), 'contract': contract}
    def edge(stage, name, contract):
        return {'stage': stage, 'output': name, 'contract': contract}
    graph = {'version': 1, 'name': 'competition-lineage-fit-smoke', 'target': 'fit', 'stages': {
        'split': {'producer': 'labtools.stages.competition:split', 'parameters': {'mode': 'family'},
                  'inputs': {'records': file('members.json', 'split-records/v1')},
                  'outputs': {'split': {'path': 'split.json', 'contract': 'competition-split/v1'}}},
        'fit': {'producer': 'labtools.stages.fit:run', 'parameters': {'features': ['x'], 'rounds': 2, 'folds': 2,
                 'top': 2, 'threads': 1, 'split_policy': 'filter', 'setting': {'max_depth': 1, 'min_child_weight': 0}},
                'inputs': {'candidates': file('candidates.parquet', 'candidates/v1'), 'train_ids': file('train.txt', 'molecule-ids/v1'),
                           'exclude_ids': file('exclude.txt', 'molecule-ids/v1'), 'split': edge('split', 'split', 'competition-split/v1')},
                'outputs': {'model': {'path': 'model.json', 'contract': 'tree-model/v1'},
                            'oof': {'path': 'oof.parquet', 'contract': 'oof/v1'},
                            'lineage': {'path': 'training.json', 'contract': 'competition-training/v1'}}}}}
    for stage in graph['stages'].values():
        stage['code'] = ['benchmark/competition', 'labtools/stages', 'predict', 'ranker']
    recipe = output / 'pipeline.json'
    atomic_json(recipe, graph)
    run_path, run = execute(recipe, input_root=output, store=output / 'stage-store', runs_root=output / 'runs')
    artifact = Path(run['stages'][-1]['artifact']) / 'outputs'
    receipt = load_receipt(artifact / 'training.json', artifact / 'model.json')
    assert receipt['components']['reranker_supervision']['values'] == ['a', 'b', 'c']
    assert receipt['components']['sampled_negatives']['values'] == ['neg']
    assert receipt['actual_rows']['count'] == 12
    # Same staged producer with reject policy must fail before producing any model.
    graph['name'] += '-reject'
    graph['stages']['fit']['parameters']['split_policy'] = 'reject'
    reject_recipe = output / 'reject.json'
    atomic_json(reject_recipe, graph)
    rejection = None
    try:
        execute(reject_recipe, input_root=output, store=output / 'stage-store', runs_root=output / 'runs')
    except Exception as exc:
        rejection = str(exc)
    assert rejection and 'see ' in rejection
    rejection_log = Path(rejection.rsplit('see ', 1)[1])
    assert 'heldout split supervision before fitting' in rejection_log.read_text()
    assert not list(rejection_log.parent.rglob('model.json'))
    record = {'data': 'explicit synthetic chemistry; actual optimizer and stage engine, not measured performance',
              'run_path': str(run_path), 'run_status': run['status'], 'receipt_path': str(artifact / 'training.json'),
              'receipt_identity': receipt['identity'], 'split_identity': receipt['split_identity'],
              'actual_supervised_ids': receipt['components']['reranker_supervision']['values'],
              'actual_negative_ids': receipt['components']['sampled_negatives']['values'],
              'actual_rows': receipt['actual_rows']['count'], 'rejection': rejection,
              'rejection_verified_before_model_output': True,
              'declared_but_absent_excluded_from_receipt': True}
    atomic_json(output / 'summary.json', record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
