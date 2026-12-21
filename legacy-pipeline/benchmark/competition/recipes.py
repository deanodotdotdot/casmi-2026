"""Generate a current-checkout recipe; historical recipe bytes stay unchanged."""
import json
from pathlib import Path

from .contracts import ROOT
from labtools.artifacts import atomic_json


def generate(output, *, name='competition-decisions-replay'):
    output = Path(output)
    if output.exists():
        raise ValueError('choose a fresh recipe output')
    def file(path, contract, local=False):
        return {'file': str(ROOT / path) if local else path, 'contract': contract}
    def edge(stage, name, contract):
        return {'stage': stage, 'output': name, 'contract': contract}
    def out(name, contract):
        return {'path': name, 'contract': contract}
    def stage(producer, inputs, outputs, parameters=None):
        return {'producer': 'labtools.stages.competition:' + producer, 'inputs': inputs, 'outputs': outputs,
                'parameters': parameters or {}, 'code': ['benchmark/competition', 'predict', 'ranker', 'pool', 'clean']}
    from .contracts import SERVING, JUDGE, PREDICTION, EVALUATION
    from .decisions import POLICY, DECISION
    raw = file('data/competition/train.parquet', 'raw-spectra-source/v1')
    exclusions = file('benchmark/frozen/final_slice_t1.txt', 'molecule-ids/v1', True)
    model_inputs = {'merge_params': file('predict/merge_params.json', 'merge-parameters/v1', True),
                    'checkpoint': file('build/ranker/checkpoints/final/best.pt', 'ranker-checkpoint/v1'),
                    'glacier': file('build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt', 'glacier-checkpoint/v1')}
    stages = {}
    stages['enroll'] = stage('enroll', {'selection': file('suites/competition-natural-products-smoke-v1.json', 'competition-selection/v1', True),
        'raw_source': raw, 'answers': file('build/benchmark/tier1_answers.parquet', 'answer-metadata/v1'),
        'metadata': file('build/benchmark/tier1_meta.parquet', 'spectrum-provenance/v1'), 'exclude_ids': exclusions},
        {'enrollment': out('enrollment.json', 'competition-enrollment/v1')})
    stages['split'] = stage('split', {'records': edge('enroll', 'enrollment', 'competition-enrollment/v1'),
        'source_history': file('suites/competition-development-history-v1.json', 'source-history/v1', True)},
        {'split': out('split.json', 'competition-split/v1')}, {'mode': 'joint', 'seed': 0})
    stages['panel'] = stage('panel', {'enrollment': edge('enroll', 'enrollment', 'competition-enrollment/v1'), 'raw_source': raw,
        'library': file('build/clean/combined.parquet', 'spectral-library/v1'), 'pool': file('build/pool/pool.parquet', 'structure-pool/v1'),
        'alias_map': file('benchmark/frozen/alias_keys_t1.json', 'identity-aliases/v1', True), 'exclude_ids': exclusions,
        'split': edge('split', 'split', 'competition-split/v1')}, {'serving': out('serving', SERVING), 'judge': out('judge', JUDGE)},
        {'scope': {'library_sources': ['enveda-np-examples'], 'pool_window_ppm': 25}})
    baseline = 'merge_rerank_combined3_regroup_top300_poolstruct'
    candidate = baseline + '_class3_c3'
    stages['policy'] = stage('policy', {'spec': file('suites/competition-decision-v1.json', 'competition-decision-spec/v1', True),
        'judge': edge('panel', 'judge', JUDGE), **model_inputs}, {'policy': out('policy.json', POLICY)},
        {'candidate': candidate, 'baseline': baseline, 'comparison': 'class3-c3-vs-poolstruct', 'processes': 4, 'threads': 4})
    for role, method in [('baseline', baseline), ('candidate', candidate)]:
        stages[role] = stage('predict', {'serving': edge('panel', 'serving', SERVING), 'policy': edge('policy', 'policy', POLICY), **model_inputs},
            {'prediction': out('prediction', PREDICTION)}, {'method': method, 'processes': 4, 'threads': 4, 'policy_role': role})
    bindings = {'judge': edge('panel', 'judge', JUDGE), 'candidate': edge('candidate', 'prediction', PREDICTION),
                'baseline': edge('baseline', 'prediction', PREDICTION), 'policy': edge('policy', 'policy', POLICY)}
    stages['judge'] = stage('judge', bindings, {'evaluation': out('evaluation', EVALUATION)}, {'bootstrap': 2000, 'seed': 0})
    stages['decision'] = stage('decision', {**bindings, 'evaluation': edge('judge', 'evaluation', EVALUATION)}, {'decision': out('decision', DECISION)})
    recipe = {'version': 1, 'name': name, 'target': 'decision', 'stages': stages}
    atomic_json(output, recipe)
    return recipe
