"""Claim races, interrupted startup, reassignment fencing and durable outcomes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import pytest

from test_lab_control import project, git
from test_lab_startup import install_lab, cli
from labtools.artifacts import atomic_json, file_hash
from labtools.control import new_experiment, finish_experiment, status
from labtools.registry import Registry, validate_assignment
from labtools.startup import definition


def enqueue(project, key='idea'):
    spec = definition(key, 'Test a different fragment feature', ['predict/fragment.py'], root=project,
                      stages=['features', 'fit', 'evaluate'], acceptance=['Pass contracts and compare paired dev groups'],
                      revisit='When new spectra are available')
    return Registry(project).add_task(key, spec)


def test_empty_reads_do_not_create_registry(project):
    registry = Registry(project)
    assert registry.list('task') == []
    assert registry.export()['events'] == []
    assert not registry.path.exists()
    with pytest.raises(ValueError, match='unknown experiment'):
        registry.validate('missing')


def test_atomic_claim_and_history_survive_new_connections(project):
    enqueue(project)
    def claim(owner):
        try:
            return Registry(project).claim('idea', owner)
        except ValueError:
            return None
    with ThreadPoolExecutor(8) as pool:
        successes = [v for v in pool.map(claim, [f'agent{i}' for i in range(8)]) if v]
    assert len(successes) == 1
    task = Registry(project).show('task', 'idea')
    assert task['claim'] == successes[0]['claim']
    assert [x['action'] for x in task['history']] == ['added', 'claimed']
    assert len(Registry(project).list('task', owner=task['owner'], search='fragment')) == 1


def test_release_fences_old_worker_and_keeps_attempt_history(project):
    enqueue(project)
    registry = Registry(project); first = registry.claim('idea', 'one')
    made = new_experiment('attempt-one', root=project, task_id='idea', claim=first['claim'])
    worker = Path(made['worktree'])
    assert Registry(worker).path == registry.path
    registry.transition('idea', 'release', 'Worker interrupted; reassign explicitly', first['claim'])
    second = registry.claim('idea', 'two')
    assert first['claim'] != second['claim'] and second['attempt'] == 2
    with pytest.raises(ValueError, match='no longer current'):
        registry.transition('idea', 'release', 'stale worker', first['claim'])
    with pytest.raises(ValueError, match='abandoned'):
        validate_assignment(worker)
    with pytest.raises(ValueError, match='abandoned'):
        finish_experiment('old result', 'never', root=worker)
    made2 = new_experiment('attempt-two', root=project, task_id='idea', claim=second['claim'])
    assert made2['assignment']['owner'] == 'two'
    report = status(project)
    assert not report['ownership_overlaps']
    assert next(a for a in report['assignments'] if a['name'] == 'attempt-one')['state'] == 'abandoned'


def test_interrupted_worktree_creation_can_resume_without_duplicate_launch(project, monkeypatch):
    enqueue(project); registry = Registry(project); task = registry.claim('idea', 'one')
    original = Registry.activate
    def interrupted(*args):
        raise RuntimeError('simulated crash after assignment write')
    monkeypatch.setattr(Registry, 'activate', interrupted)
    with pytest.raises(RuntimeError):
        new_experiment('recover', root=project, task_id='idea', claim=task['claim'])
    assert registry.list('experiment')[0]['state'] == 'creating'
    monkeypatch.setattr(Registry, 'activate', original)
    made = new_experiment('recover', root=project, task_id='idea', claim=task['claim'])
    assert len(registry.list('experiment')) == 1
    assert registry.list('experiment')[0]['state'] == 'active'
    assert new_experiment('recover', root=project, task_id='idea', claim=task['claim']) == made
    with pytest.raises(ValueError, match='already has a worktree'):
        new_experiment('duplicate', root=project, task_id='idea', claim=task['claim'])


def test_finish_keeps_a_written_memory_and_appends_its_receipt_once(project):
    enqueue(project); registry = Registry(project); task = registry.claim('idea', 'one')
    worker = Path(new_experiment('memo', root=project, task_id='idea', claim=task['claim'])['worktree'])
    note = worker / 'experiments/memo.md'
    memory = '# memo\n\n## Hypothesis\n\nH\n\n## Outcome\n\nWritten by the experimenter.\n\n## Evidence\n\nE\n\n## Revisit when\n\nR\n'
    note.write_text(memory)
    evidence = project / 'build/memo.json'; atomic_json(evidence, {'value': 1})
    finish_experiment('Short outcome', 'later', [evidence], root=worker)
    text = note.read_text()
    assert text.startswith(memory.rstrip('\n'))  # the experimenter's memory is untouched
    assert text.count('## Completion receipt') == 1 and file_hash(evidence) in text
    finish_experiment('Short outcome', 'later', [evidence], root=worker)  # an identical re-run adds nothing
    assert note.read_text() == text


def test_finish_replaces_an_untouched_launch_template(project):
    enqueue(project); registry = Registry(project); task = registry.claim('idea', 'one')
    worker = Path(new_experiment('plain', root=project, task_id='idea', claim=task['claim'])['worktree'])
    assert 'Pending.' in (worker / 'experiments/plain.md').read_text()
    finish_experiment('The generated outcome', 'later', root=worker)
    text = (worker / 'experiments/plain.md').read_text()
    assert 'Pending.' not in text and 'The generated outcome' in text and '## Completion receipt' not in text


def test_finish_preserves_evidence_and_remains_searchable_after_worktree_removed(project):
    enqueue(project); registry = Registry(project); task = registry.claim('idea', 'one')
    made = new_experiment('result', root=project, task_id='idea', claim=task['claim'])
    worker = Path(made['worktree'])
    evidence = project / 'build/result.json'; atomic_json(evidence, {'status': 'completed', 'value': 7})
    result = finish_experiment('Rejected: no paired improvement', 'When more spectra arrive', [evidence], root=worker)
    assert result['result']['evidence'][0]['sha256'] == file_hash(evidence)
    assert registry.show('task', 'idea')['state'] == 'completed'
    assert finish_experiment('Rejected: no paired improvement', 'When more spectra arrive', [evidence], root=worker) == result
    with pytest.raises(ValueError, match='completed'):
        finish_experiment('Changed conclusion', 'later', root=worker)
    git(project, 'worktree', 'remove', '--force', str(worker))
    assert registry.list('experiment', state='completed', search='paired improvement')[0]['id'] == result['id']
    registry.transition('idea', 'reopen', 'New spectra arrived')
    assert registry.list('task', search='no paired improvement')  # earlier outcome remains searchable
    assert registry.show('task', 'idea')['attempt'] == 1


def test_index_committed_notes_retains_prior_versions_without_claiming_success(project):
    note = project / 'experiments/prior.md'
    note.write_text('# prior\n\n## Hypothesis\n\nUse fragments\n\n## Outcome\n\nNo gain\n\n## Evidence\n\nOld commit\n\n## Revisit when\n\nMore data\n')
    git(project, 'add', '.'); git(project, 'commit', '-m', 'historical experiment')
    registry = Registry(project)
    assert registry.index_notes(project)['indexed'] == 1
    assert registry.index_notes(project)['indexed'] == 0
    note.write_text(note.read_text().replace('No gain', 'Inconclusive'))
    assert registry.index_notes(project)['indexed'] == 0  # ignores dirty edits
    git(project, 'add', '.'); git(project, 'commit', '-m', 'updated history')
    assert registry.index_notes(project)['indexed'] == 1
    record = registry.show('experiment', 'note:experiments/prior.md')
    assert record['state'] == 'historical' and len(record['history']) == 2
    assert registry.list('experiment', search='No gain')


def test_cli_task_lifecycle_and_cross_process_claim(project):
    install_lab(project)
    cli(project, 'tasks', 'add', 'idea', '--hypothesis', 'shared snapshot', '--owns', 'feature.py', '--stage', 'snapshot',
        '--accept', 'matches inputs', '--template', 'experiments/tiny-pipeline.json')
    processes = [subprocess.Popen([sys.executable, str(project / 'lab'), 'tasks', 'claim', 'idea', '--owner', owner],
                                  cwd=project, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for owner in ('one', 'two')]
    replies = [(p, p.communicate()) for p in processes]
    assert sorted(p.returncode for p, _ in replies) == [0, 1]
    claim = next(json.loads(output[0]) for p, output in replies if p.returncode == 0)
    made = json.loads(cli(project, 'new', 'worker', '--task', 'idea', '--claim', claim['claim']).stdout)
    worker = Path(made['worktree'])
    assert 'EXECUTED snapshot' in cli(worker, 'run', '--experiment', 'experiments/worker.json').stdout
    done = json.loads(cli(worker, 'finish', '--outcome', 'Snapshot matches', '--revisit', 'Input changes').stdout)
    assert done['state'] == 'completed'
    assert cli(worker, 'run', '--experiment', 'experiments/worker.json', check=False).returncode == 1
    assert json.loads(cli(project, 'experiments', 'list', '--search', 'Snapshot matches', '--json').stdout)


def test_claimed_ownership_is_visible_before_launch(project):
    enqueue(project, 'one'); enqueue(project, 'two')
    registry = Registry(project)
    registry.claim('one', 'agent-one'); registry.claim('two', 'agent-two')
    assert status(project)['ownership_overlaps'] == [
        {'owners': ['agent-one', 'agent-two'], 'paths': ['predict/fragment.py', 'predict/fragment.py']}]


def test_finish_conflicting_receipt_does_not_close_claim(project):
    enqueue(project); registry = Registry(project); task = registry.claim('idea', 'one')
    made = new_experiment('conflict', root=project, task_id='idea', claim=task['claim'])
    worker = Path(made['worktree'])
    atomic_json(worker / 'experiments/conflict.result.json', {'different': 'evidence'})
    with pytest.raises(ValueError, match='will not be overwritten'):
        finish_experiment('done', 'later', root=worker)
    assert registry.show('task', 'idea')['state'] == 'claimed'
    assert registry.show('experiment', made['assignment']['experiment_id'])['state'] == 'active'


def test_direct_launch_can_be_abandoned_and_unrelated_branch_is_preserved(project):
    git(project, 'branch', 'lab/existing')
    with pytest.raises(ValueError, match='branch already exists'):
        new_experiment('existing', 'one', 'h', ['a.py'], root=project)
    assert not Registry(project).list('experiment')
    made = new_experiment('direct', 'one', 'h', ['a.py'], root=project)
    record = Registry(project).abandon(made['assignment']['experiment_id'], 'Superseded')
    assert record['state'] == 'abandoned'
    with pytest.raises(ValueError, match='abandoned'):
        validate_assignment(Path(made['worktree']))


def test_finish_captures_dirty_source_identity(project):
    made = new_experiment('source', 'one', 'h', ['predict/method.py'], root=project)
    worker = Path(made['worktree'])
    (worker / 'predict/method.py').write_text('VALUE = 2\n')
    record = finish_experiment('done', 'later', root=worker)
    assert record['result']['source']['files']['predict/method.py'] == file_hash(worker / 'predict/method.py')


def test_startup_resumes_branch_left_by_interrupted_git(project, monkeypatch):
    enqueue(project); task = Registry(project).claim('idea', 'one')
    original = subprocess.run
    def interrupted(command, **kwargs):
        if command[3:5] == ['worktree', 'add']:
            git(project, 'branch', 'lab/recover-branch')
            raise subprocess.CalledProcessError(1, command)
        return original(command, **kwargs)
    monkeypatch.setattr(subprocess, 'run', interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        new_experiment('recover-branch', root=project, task_id='idea', claim=task['claim'])
    monkeypatch.setattr(subprocess, 'run', original)
    made = new_experiment('recover-branch', root=project, task_id='idea', claim=task['claim'])
    assert made['assignment']['state'] == 'active'


def test_release_during_producer_prevents_stage_publication(project):
    install_lab(project)
    (project / 'release_probe.py').write_text('''from pathlib import Path
from labtools.registry import Registry
def run(request):
    registry = Registry()
    task = registry.show('task', 'idea')
    registry.transition('idea', 'release', 'Interrupted during producer', task['claim'])
    Path(request['outputs']['value']).write_text('unpublished result')
''')
    pipeline = {'version': 1, 'name': 'release', 'target': 'probe', 'stages': {
        'probe': {'producer': 'release_probe:run', 'inputs': {},
                  'outputs': {'value': {'path': 'value.txt', 'contract': 'text/v1'}}}}}
    atomic_json(project / 'experiments/release-pipeline.json', pipeline)
    git(project, 'add', '.'); git(project, 'commit', '-m', 'release probe')
    cli(project, 'tasks', 'add', 'idea', '--hypothesis', 'claim fencing', '--owns', 'feature.py',
        '--stage', 'probe', '--accept', 'no publication after release', '--template', 'experiments/release-pipeline.json')
    task = json.loads(cli(project, 'tasks', 'claim', 'idea', '--owner', 'one').stdout)
    made = json.loads(cli(project, 'new', 'worker', '--task', 'idea', '--claim', task['claim']).stdout)
    worker = Path(made['worktree'])
    plan = json.loads(cli(worker, 'plan', '--experiment', 'experiments/worker.json', '--json').stdout)
    result = cli(worker, 'run', '--experiment', 'experiments/worker.json', check=False)
    assert result.returncode == 1 and 'abandoned' in result.stderr
    assert not Path(plan['stages'][0]['artifact']).exists()
    assert Registry(project).show('task', 'idea')['state'] == 'queued'
