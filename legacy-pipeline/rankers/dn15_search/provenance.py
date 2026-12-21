"""Audit actual stage pins against immutable Git; never invent missing old pins."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path('rankers/dn15_search')


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def immutable_snapshot(relative, expected):
    relative = str(relative)
    commits = git('log', '--format=%H', 'HEAD', '--', relative).decode().split()
    for commit in commits:
        content = git('show', f'{commit}:{relative}')
        if digest(content) == expected:
            subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', commit, 'HEAD'], check=True)
            return {'commit': commit, 'git_blob': git('rev-parse', f'{commit}:{relative}').decode().strip(),
                    'sha256': expected}
    raise ValueError(f'No immutable ancestor snapshot matches {relative}: {expected}')


def source_lineage(arms):
    results = ROOT / 'results/dn15/search'
    current = {}
    for path in sorted((ROOT / PACKAGE).glob('*.py')):
        sha = digest(path.read_bytes())
        current[path.name] = immutable_snapshot(path.relative_to(ROOT), sha)
    stages = {}
    for arm in arms:
        def read(suffix):
            return json.loads((results / f'{arm}_{suffix}.json').read_text())
        pins = {'generation': read('execution')['source'],
                'coverage': {'evaluate.py': read('coverage_read')['evaluation_source_sha256']},
                'ranking': {'score.py': read('ranking')['score_source_sha256']},
                'ranking_path_resolver': {'recover.py': read('rank_path_recovery')['wrapper_sha256']},
                'selection_path_resolver': {'recover.py': read('read_path_recovery')['wrapper_sha256']}}
        checked = {}
        for stage, files in pins.items():
            checked[stage] = {}
            for name, sha in files.items():
                assert current[name]['sha256'] == sha, (arm, stage, name, 'current source drift')
                checked[stage][name] = {'recorded_stage_sha256': sha,
                                       'immutable_git_snapshot': immutable_snapshot(PACKAGE / name, sha),
                                       'current_matches': True}
        report = read('report')
        report_pin = report.get('report_source_sha256')
        relative_report = str((results / f'{arm}_report.json').relative_to(ROOT))
        additions = git('log', '--reverse', '--diff-filter=A', '--format=%H', 'HEAD', '--', relative_report).decode().split()
        if not additions:
            raise ValueError(f'Commit completed report before closure: {arm}')
        first_commit = additions[0]
        snapshot = {}
        for relative in git('ls-tree', '-r', '--name-only', first_commit, '--', str(PACKAGE)).decode().splitlines():
            if relative.endswith('.py'):
                snapshot[Path(relative).name] = digest(git('show', f'{first_commit}:{relative}'))
        checked['report_and_helpers'] = {
            'recorded_report_execution_pin': report_pin,
            'pinned_report_git_snapshot': immutable_snapshot(PACKAGE / 'report.py', report_pin) if report_pin else None,
            'current_report_matches_runtime_pin': current['report.py']['sha256'] == report_pin if report_pin else None,
            'first_committed_report_revision': first_commit,
            'co_committed_helper_snapshot_sha256': snapshot,
            'scope': 'Co-committed source is archival evidence, not a retrospective runtime pin. Null means no runtime pin was recorded.'}
        stages[arm] = checked
    changes = [
        ('505ec1b', 'Missing-SMILES positional fix before generation; initial preparation failure preserved.'),
        ('099a3db', 'Reuse official candidate keys during selection, before all new arm scoring.'),
        ('1cc3b79', 'Saved-identity evaluator and separately pinned exact-input execution wrapper.'),
        ('60d7666', 'Require byte-identical ordered inputs, before Q2/Q3 generation.'),
        ('8adb954', 'Remove unused learned-loss artifact read; selected features unchanged, before Q1 scoring.'),
        ('8875705', 'Additive raw-row/union count reporting after Q1 coverage and before its report.'),
        ('296ef9c', 'Closure-only label, evidence-hash and mechanism assertions after Q1 report.')]
    return {'closure_head': git('rev-parse', 'HEAD').decode().strip(), 'current_helpers': current,
            'actual_stage_pins': stages, 'current_scorer_matches_all_recorded_ranking_pins': True,
            'current_evaluator_matches_all_recorded_coverage_pins': True,
            'no_retrospective_execution_pins_invented': True,
            'documented_changes': [{'commit': git('rev-parse', commit).decode().strip(), 'scope': scope}
                                   for commit, scope in changes]}
