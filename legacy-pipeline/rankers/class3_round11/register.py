"""Register opt-in round-11 recipes without changing the submitted mass method."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.class3_round11.run import CFG, OPTIONS

BASE = 'merge_rerank_combined3_regroup_top300_poolstruct_t1'


def main():
    path = ROOT / 'predict/merge_params.json'
    params = json.loads(path.read_text())
    arms = {a: v for a, v in OPTIONS.items() if a not in ('baseline', 'mass_feasible')}
    arms['mass_exchange_single'] = {**OPTIONS['mass_exchange'], 'slots': [2]}
    added, recipes = {}, {}
    for arm, options in arms.items():
        method = BASE + '_class3_' + arm
        cfg = {**CFG, 'model': 'class3/channel_c3.json', **options}
        block = copy.deepcopy(params['variants'][BASE])
        block['rerank']['class3'] = cfg
        block['submission'] = ('Development candidate: fixed C3 round11 ' + arm +
                               '; results/c3_round11/README.md. No Kaggle submission of this method.')
        existing = params['variants'].get(method)
        if existing is not None and existing != block:
            raise ValueError('different registered recipe: ' + method)
        added[method] = block
        recipes[arm] = {'method': method, 'base': BASE, 'class3': cfg}
    variants = {}
    for name, block in params['variants'].items():
        if name in added:
            continue
        variants[name] = block
        if name == BASE:
            variants.update(added)
    params['variants'] = variants
    path.write_text(json.dumps(params, indent=2) + '\n')
    (Path(__file__).parent / 'recipes.json').write_text(json.dumps(recipes, indent=2) + '\n')
    print('Registered ' + ', '.join(recipes))


if __name__ == '__main__':
    main()
