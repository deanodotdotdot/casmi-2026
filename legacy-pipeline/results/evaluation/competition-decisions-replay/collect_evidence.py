"""Collect concise sealed-run receipts; invoke after both rescoring jobs complete."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmark.competition.contracts import file_record, load
from labtools.artifacts import atomic_json


def record(path):
    return {'path': str(path.resolve()), **file_record(path)}


def main():
    work = ROOT / 'build/lab/competition-decisions-replay'
    out = Path(__file__).parent
    raw_path = work / 'pipeline-13d8ee7c07ea499a9326a6e4b64d5617/run.json'
    reuse_path = work / 'pipeline-d39357c2cb4a4197a49998dc725a328e/run.json'
    raw = json.loads(raw_path.read_text()); reuse = json.loads(reuse_path.read_text())
    stages = {s['name']: Path(s['artifact']) / 'outputs' for s in raw['stages']}
    decision = json.loads((stages['decision'] / 'decision/result.json').read_text())
    judged = json.loads((stages['judge'] / 'evaluation/result.json').read_text())
    atomic_json(out / 'decision.json', decision)
    summary = {'status': 'mechanical implementation validated; real transfer remains inconclusive',
        'run': record(raw_path), 'reuse': record(reuse_path),
        'all_eight_executed': len(raw['stages']) == 8 and all(s['action'] == 'executed' for s in raw['stages']),
        'all_eight_reused': len(reuse['stages']) == 8 and all(s['action'] == 'reused' for s in reuse['stages']),
        'stages': [{k: s[k] for k in ('name', 'action', 'key', 'artifact')} for s in raw['stages']],
        'measured_development': {'candidate': judged['candidate'], 'baseline': judged['baseline'], 'paired': judged['paired'],
                                'population_identity': judged['population_identity'], 'policy_identity': judged['policy_identity'],
                                'decision': decision['decision'], 'transfer_blockers': decision['transfer_blockers']},
        'post_run_dispatch_fix': json.loads((work / 'dispatch-source-parity.json').read_text()),
        'exact_prior_lists': {role: file_record(stages[role] / 'prediction/submission.csv') == file_record(ROOT / 'results/evaluation/competition-lineage-diagnostics' / (role+'.csv')) for role in ('candidate', 'baseline')},
        'limitations': ['two explored NP development molecules, one source, two families; scope/mechanical evidence only',
                       'legacy training/model-selection/prior/generator exposure unknown on both methods',
                       'independent naturally absent measured cohort and new prospective read unavailable',
                       'full93M pool-scale operational validation unavailable',
                       'post-run change only optional stage asset/receipt/cohort dispatch; final stage tests passed; audited serving identity unchanged',
                       'historical replay is DEV retained-list rescoring and seen calibration, never fresh raw replay',
                       'no new final/CASMI outcomes, retraining, downloads, uploads, submissions, pushes or champion changes']}
    for role in ('candidate', 'baseline'):
        (out / (role+'.csv')).write_bytes((stages[role] / 'prediction/submission.csv').read_bytes())
    registry = None
    for name in ('tierc', 'null'):
        directory = work / (name+'-rescore')
        manifest = load(directory)
        replay = json.loads((directory / 'result.json').read_text())
        gate = json.loads((directory / 'decision/result.json').read_text())
        concise = {k: v for k, v in replay.items() if k != 'imports'}
        concise['artifact'] = {'path': str(directory.resolve()), 'identity': manifest['identity'], 'manifest': file_record(directory / 'manifest.json')}
        concise['gate'] = {k: gate[k] for k in ('decision', 'development_selection', 'transfer_decision', 'development_reasons', 'transfer_statistical_reasons', 'transfer_blockers', 'groups', 'assumed_mixture_projections', 'unavailable_mixtures')}
        concise['per_condition'] = {r['condition'] if 'condition' in r else Path(r['judge']).parent.name:
            json.loads((Path(r['evaluation']) / 'result.json').read_text())['paired'] for r in json.loads((directory / 'records.json').read_text())}
        import pandas as pd
        concise['observed_panel_deltas'] = {}
        for binding in json.loads((directory / 'records.json').read_text()):
            per = pd.read_parquet(Path(binding['evaluation']) / 'per_molecule.parquet')
            condition = Path(binding['judge']).parent.name
            concise['observed_panel_deltas'][condition] = {str(kind): {'n': len(group), 'difference': float(group.delta_rr.mean())}
                for kind, group in per.groupby('panel_kind')}
        atomic_json(out / (name+'-rescore.json'), concise)
        registry = [{k:v for k,v in row.items() if k != 'historical_summary_values'} for row in replay['imports']]
        summary[name+'_replay'] = {'artifact_identity': manifest['identity'], 'decision': gate['decision'], 'development_n': replay['development_n']}
    atomic_json(out / 'registry-imports.json', registry)
    tests = ['final-focused-tests.log', 'dispatch-tests.log', 'happy-path-tests.log', 'final-check.log', 'doctor.log']
    validation = {'tests': {name: {'file': record(work / name), 'tail': (work / name).read_text().splitlines()[-4:]} for name in tests},
                  'commands': ['/Users/dean/dev/mass-spec/.venv/bin/python -m pytest -q tests/competition tests/test_class3.py tests/test_lab.py',
                               '/Users/dean/dev/mass-spec/.venv/bin/python -m pytest -q tests/competition/test_stages.py',
                               '/Users/dean/dev/mass-spec/.venv/bin/python lab doctor', '/Users/dean/dev/mass-spec/.venv/bin/python lab check',
                               '/Users/dean/dev/mass-spec/.venv/bin/python lab run --experiment experiments/competition-decisions-replay.json',
                               '/Users/dean/dev/mass-spec/.venv/bin/python lab competition replay --registry suites/competition-replay-v1.json --input-root /Users/dean/dev/mass-spec --intervention tierC --output build/lab/competition-decisions-replay/tierc-rescore',
                               '/Users/dean/dev/mass-spec/.venv/bin/python lab competition replay --registry suites/competition-replay-v1.json --input-root /Users/dean/dev/mass-spec --intervention no-change --output build/lab/competition-decisions-replay/null-rescore'],
                  'environment': 'existing shared interpreter; unchanged; no combined Torch/XGBoost optimizer test process',
                  'synthetic_confirmation': 'full eligible promote, reject/inconclusive, read reuse/tamper/access-order fixtures; not real new-cohort evidence'}
    atomic_json(out / 'validation.json', validation)
    atomic_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
