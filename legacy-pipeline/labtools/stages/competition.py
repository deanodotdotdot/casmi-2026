"""Raw competition stage adapters, separate from the fast fixed-candidate screen."""
from pathlib import Path
import shutil

from .common import params
from benchmark.competition.contracts import JUDGE, SERVING, PREDICTION, EVALUATION


def outputs(request, expected):
    if request['contracts'] != expected or set(request['outputs']) != set(expected):
        raise ValueError(f'competition output contracts must be {expected}')


def inputs(request, required, optional=()):
    actual = set(request['inputs'])
    if set(required) - actual or actual - set(required) - set(optional):
        raise ValueError(f'competition inputs require {required}, permit {optional}')
    return request['inputs']


def enroll(request):
    from benchmark.competition.panels import enroll_existing
    params(request)
    i = inputs(request, ('selection', 'raw_source', 'answers', 'metadata', 'exclude_ids'), ('multiplex_membership',))
    outputs(request, {'enrollment': 'competition-enrollment/v1'})
    enroll_existing(request['input_root'], i['selection'], request['outputs']['enrollment'], inputs=i)


def panel(request):
    from benchmark.competition.panels import build_panel
    p = params(request, (), ('scope',))
    i = inputs(request, ('enrollment', 'raw_source', 'library', 'pool', 'alias_map', 'exclude_ids'), ('side_pool', 'split', 'cohort'))
    outputs(request, {'serving': SERVING, 'judge': JUDGE})
    target = Path(request['workspace']) / 'panel-build'
    build_panel(i['enrollment'], i['raw_source'], i['library'], i['pool'], i['alias_map'], i['exclude_ids'],
                target, scope=p.get('scope'), side_pools=[i['side_pool']] if 'side_pool' in i else (), split=i.get('split'), cohort=i.get('cohort'))
    for name, out in request['outputs'].items():
        shutil.copytree(target / name, out)


def predict(request):
    from benchmark.competition.serving import predict as run
    p = params(request, ('method',), ('processes', 'threads', 'candidate_tiers', 'policy_role'))
    i = inputs(request, ('serving', 'merge_params'), ('checkpoint', 'glacier', 'ranker_lineage', 'glacier_lineage', 'reranker_lineage', 'generator_lineage', 'policy'))
    outputs(request, {'prediction': PREDICTION})
    run(i['serving'], request['outputs']['prediction'], p['method'], checkpoint=i.get('checkpoint'),
        glacier=i.get('glacier'), merge_params=i['merge_params'], processes=p.get('processes', 4),
        threads=p.get('threads', 4), candidate_tiers=p.get('candidate_tiers'),
        workspace=Path(request['workspace']) / 'raw-serving-work', training_receipts=[v for k, v in i.items() if k.endswith('_lineage')],
        policy=i.get('policy'), policy_role=p.get('policy_role'))


def judge(request):
    from benchmark.competition.judge import evaluate
    p = params(request, (), ('bootstrap', 'seed'))
    i = inputs(request, ('judge', 'candidate', 'baseline'), ('policy',))
    outputs(request, {'evaluation': EVALUATION})
    evaluate(i['judge'], i['candidate'], i['baseline'], request['outputs']['evaluation'],
             bootstrap=p.get('bootstrap', 2000), seed=p.get('seed', 0), policy=i.get('policy'))


def split(request):
    from benchmark.competition.splits import freeze, SPLIT
    p = params(request, (), ('mode', 'seed', 'fractions'))
    i = inputs(request, ('records',), ('source_history',))
    outputs(request, {'split': SPLIT})
    freeze(i['records'], request['outputs']['split'], mode=p.get('mode', 'joint'), seed=p.get('seed', 0),
           fractions=p.get('fractions', (.7, .2, .1)), source_history=i.get('source_history'))


def policy(request):
    from benchmark.competition.decisions import freeze_policy, POLICY
    from benchmark.competition.serving import planned_method
    from benchmark.competition.contracts import ROOT
    import subprocess
    p = params(request, ('candidate', 'baseline', 'comparison'), ('processes', 'threads', 'candidate_tiers'))
    assets = ('merge_params', 'checkpoint', 'glacier', 'ranker_lineage', 'glacier_lineage', 'reranker_lineage', 'generator_lineage')
    optional = (*assets, *(role + '_' + asset for role in ('candidate', 'baseline') for asset in assets))
    i = inputs(request, ('spec', 'judge'), optional)
    outputs(request, {'policy': POLICY})
    methods = {}
    for role in ('candidate', 'baseline'):
        resolved = {asset: i.get(role + '_' + asset, i.get(asset)) for asset in assets}
        if not resolved['merge_params']:
            raise ValueError(f'{role} needs common or role-specific merge_params')
        methods[role] = planned_method(p[role], checkpoint=resolved['checkpoint'], glacier=resolved['glacier'],
            merge_params=resolved['merge_params'], processes=p.get('processes', 4), threads=p.get('threads', 4),
            candidate_tiers=p.get('candidate_tiers'),
            training_receipts=[value for asset, value in resolved.items() if asset.endswith('_lineage') and value])
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    freeze_policy(i['spec'], [i['judge']], methods, request['outputs']['policy'], comparison=p['comparison'], base_revision=revision)


def decision(request):
    from benchmark.competition.decisions import decide, DECISION
    params(request)
    i = inputs(request, ('policy', 'evaluation', 'judge', 'candidate', 'baseline'), ('confirmation', 'cohort'))
    outputs(request, {'decision': DECISION})
    decide(i['policy'], [{k: i[k] for k in ('evaluation', 'judge', 'candidate', 'baseline', 'cohort') if k in i}],
           request['outputs']['decision'], confirmation=i.get('confirmation'))
