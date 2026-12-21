"""The planned single-insertion arm against its identical three-insertion parent."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
from predict.paths import file_hash
from rankers.class3_round11.run import RESULTS, paired, write_json


def main():
    out = RESULTS / 'insertion_diagnostic.json'
    if out.exists():
        raise FileExistsError(out)
    r = json.loads((RESULTS / 'readings.json').read_text())
    c3 = pd.read_csv(RESULTS / 'class3_per_molecule.csv')
    costs = pd.read_csv(RESULTS / 'cost_per_molecule.csv')
    report = {'comparison': 'mass_exchange_single minus mass_exchange; same candidates and probabilities',
              'class3': {}, 'costs': {}, 'source_sha256': file_hash(Path(__file__))}
    for condition in ('exact', 'r0.7'):
        report['class3'][condition] = {}
        for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
            t = c3[c3.condition.eq(condition)]
            if group != 'all': t = t[t.group.eq(group)]
            pivot = t.pivot(index='molecule_id', columns='arm', values='rr')
            report['class3'][condition][group] = {'n': len(pivot), 'nn_lib': r['class3']['all_dev'][condition][group]['nn_lib'],
                **paired(pivot.mass_exchange_single - pivot.mass_exchange)}
    for group, t in costs.groupby('group'):
        pivot = t.pivot(index='molecule_id', columns='arm', values='with_rr')
        g = r['costs'][group]['arms']
        fraction = g['mass_exchange_single']['versus_pool_only']['delta'] / g['mass_exchange']['versus_pool_only']['delta']
        report['costs'][group] = {'n': len(pivot), **paired(pivot.mass_exchange_single - pivot.mass_exchange),
                                  'fraction_of_three_insertion_cost_remaining': fraction}
    write_json(out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
