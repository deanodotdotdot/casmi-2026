"""Independently check all learned-arm budget metadata and baseline retention."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
WORKER = ROOT.with_name('mass-spec-dn15-learned')
FOLDER = WORKER/'results/dn15/learned'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag(value):
    assert value in ('True', 'False', '0', '1'), value
    return value in ('True', '1')


def main():
    base = {(r['molecule_id'], r['condition']): r for r in csv.DictReader(
        (ROOT/'results/c3_followups/generation.csv').open()) if r['arm'] == 'mass_feasible'}
    worker_budget = json.loads((FOLDER/'budget_accounting.json').read_text())
    arms = {}
    for arm in ('matched_pairs', 'context_completion', 'motif_grammar'):
        path = FOLDER/f'{arm}_per_molecule.csv'
        rows = list(csv.DictReader(path.open()))
        assert len(rows) == len(base) == 4901
        assert {(r['molecule_id'], r['condition']) for r in rows} == set(base)
        for r in rows:
            b = base[r['molecule_id'], r['condition']]
            assert flag(r['base_reached']) == flag(b['reached'])
            assert int(r['base_count']) == int(b['n_candidates']) == int(r['baseline_rows_retained'])
            assert not flag(r['base_reached']) or flag(r['capped_reached'])
            assert int(r['raw_candidates']) == int(r['base_count']) + int(r['raw_new'])
            assert int(r['n_candidates']) == int(r['base_count']) + int(r['added'])
            assert int(r['added']) == min(1200, int(r['raw_new']))
            assert 0 <= int(r['attempts']) <= 20000 and 0 <= int(r['raw_smiles']) <= 4800
        groups = {}
        for condition, total in [('class1', 609), ('exact', 2146), ('r0.7', 2146)]:
            for group, expected in [('all', total), ('would-be A', 894), ('would-be B', 242), ('would-be 3', 1010)]:
                t = [r for r in rows if r['condition'] == condition and (group == 'all' or r['group'] == group)]
                if not t:
                    continue
                if condition != 'class1' or group == 'all':
                    assert len(t) == expected
                raw = [r for r in t if flag(r['search_saturated']) and not flag(r['attempt_saturated'])]
                early = [r for r in raw if int(r['raw_smiles']) < 4800]
                result = {'n': len(t), 'raw_threshold_stop': len(raw),
                          'raw_threshold_below_4800_distinct': len(early),
                          'early_raw_stop_and_new_key_cap_underfilled': sum(int(r['added']) < 1200 for r in early),
                          'raw_smiles_min_on_early_stop': min((int(r['raw_smiles']) for r in early), default=None),
                          'raw_smiles_max': max(int(r['raw_smiles']) for r in t),
                          'new_key_max': max(int(r['added']) for r in t),
                          'attempt_limit_stops': sum(flag(r['attempt_saturated']) for r in t),
                          'new_key_cap_saturated': sum(flag(r['cap_saturated']) for r in t)}
                assert result == worker_budget['arms'][arm][condition+' / '+group]
                groups[condition+' / '+group] = result
        generation = json.loads((FOLDER/f'{arm}_generation_run.json').read_text())
        source_checks = {}
        for name, digest in generation['source'].items():
            relative = 'rankers/dn15_learned/'+name
            assert sha(WORKER/relative) == digest
            commits = subprocess.check_output(['git', '-C', str(WORKER), 'log', '--format=%H', '--', relative], text=True).splitlines()
            match = next(c for c in commits if hashlib.sha256(subprocess.check_output(
                ['git', '-C', str(WORKER), 'show', c+':'+relative])).hexdigest() == digest)
            source_checks[name] = {'sha256': digest, 'immutable_git_commit': match, 'current_matches': True}
        arms[arm] = {'paired_sha256': sha(path), 'all_baseline_rows_and_answers_retained': True,
                     'raw_and_capped_count_arithmetic_checked': True, 'generation': generation,
                     'source_checks': source_checks, 'groups': groups}
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'all_checks_passed': True,
              'auditor_sha256': sha(Path(__file__)), 'worker_budget_sha256': sha(FOLDER/'budget_accounting.json'),
              'scope': 'Existing completed generation metadata only; raw stops exclude simultaneous attempt-limit stops. No candidates or settings changed.',
              'arms': arms}
    with (ROOT/'results/dn15/manager/learned_all_budget_review.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({arm: {k: v for k, v in doc['groups'].items() if k.endswith(' / all')}
                      for arm, doc in arms.items()}))


if __name__ == '__main__':
    main()
