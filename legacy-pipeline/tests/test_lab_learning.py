"""Portable learning metadata, scoped retrieval and unchanged experiment lifecycle."""
import json
from pathlib import Path

import pytest

from test_lab_control import project, git
from test_lab_startup import install_lab, cli
from labtools.artifacts import atomic_json
from labtools.control import finish_experiment, new_experiment
from labtools.learning import validate
from labtools.registry import Registry


def test_cli_pins_learning_and_retrieves_final_scope(project):
    install_lab(project)
    metadata = project / 'build/context.json'
    proposed = {'mechanisms': ['seed-averaging'], 'populations': ['tier2'], 'regimes': ['quick-screen'],
                'related': ['gap-bag'], 'prerequisites': ['more-training-lists'],
                'changes': 'More independent training lists than gap-bag.'}
    atomic_json(metadata, proposed)
    cli(project, 'tasks', 'add', 'idea', '--hypothesis', 'Reduce seed variability', '--owns', 'feature.py',
        '--stage', 'fit', '--accept', 'One paired comparison', '--template', 'experiments/tiny-pipeline.json',
        '--learning', str(metadata))
    atomic_json(metadata, {'mechanisms': ['changed-after-enqueue']})
    task = json.loads(cli(project, 'tasks', 'claim', 'idea', '--owner', 'one').stdout)
    override = cli(project, 'new', 'override', '--task', 'idea', '--claim', task['claim'],
                   '--learning', str(metadata), check=False)
    assert override.returncode == 1 and 'pinned definition' in override.stderr
    made = json.loads(cli(project, 'new', 'worker', '--task', 'idea', '--claim', task['claim']).stdout)
    worker = Path(made['worktree'])
    assert made['assignment']['learning'] == proposed
    sidecar = worker / 'experiments/worker.learning.json'
    assert json.loads(sidecar.read_text()) == proposed
    assert json.loads(cli(project, 'tasks', 'list', '--mechanism', 'SEED-AVERAGING', '--json').stdout)
    final = {**proposed, 'populations': ['refs-zero', 'tier2'], 'regimes': ['grouped-crossfit']}
    atomic_json(sidecar, final)
    done = json.loads(cli(worker, 'finish', '--outcome', 'Null within seed variation', '--revisit',
                          'When independent training lists increase').stdout)
    assert done['result']['learning'] == final
    for kind in ('tasks', 'experiments'):
        found = json.loads(cli(project, kind, 'list', '--mechanism', 'seed-averaging', '--population', 'TIER2',
                               '--population', 'refs-zero', '--regime', 'grouped-crossfit', '--related', 'gap-bag',
                               '--prerequisite', 'more-training-lists', '--json').stdout)
        assert len(found) == 1
        assert not json.loads(cli(project, kind, 'list', '--regime', 'quick-screen', '--json').stdout)
    human = cli(project, 'experiments', 'list', '--mechanism', 'seed-averaging').stdout
    assert 'gap-bag' in human and 'More independent' in human and 'Revisit:' in human
    assert finish_experiment('Null within seed variation', 'When independent training lists increase', root=worker) == done
    atomic_json(sidecar, proposed)
    with pytest.raises(ValueError, match='completed'):
        finish_experiment('Null within seed variation', 'When independent training lists increase', root=worker)
    assert Registry(project).show('experiment', done['id'])['result']['learning'] == final


def test_direct_assignment_can_add_or_clear_metadata_before_completion(project):
    worker = Path(new_experiment('direct', 'one', 'h', ['a.py'], root=project)['worktree'])
    atomic_json(worker / 'experiments/direct.learning.json', {'mechanisms': ['diagnosis']})
    done = finish_experiment('Localized loss', 'New evidence', root=worker)
    assert Registry(project).list('experiment', learning={'mechanisms': ['diagnosis']})[0]['id'] == done['id']
    metadata = project / 'build/context.json'
    atomic_json(metadata, {'mechanisms': ['old']})
    other = Path(new_experiment('other', 'two', 'h', ['b.py'], root=project, learning=metadata)['worktree'])
    sidecar = other / 'experiments/other.learning.json'
    sidecar.unlink()
    with pytest.raises(ValueError, match='learning file is missing'):
        finish_experiment('done', 'later', root=other)
    atomic_json(sidecar, {})
    finish_experiment('Scope was inconclusive', 'later', root=other)
    assert not Registry(project).list('experiment', state='completed', learning={'mechanisms': ['old']})


def test_index_tracks_committed_metadata_without_rewriting_notes(project):
    note = project / 'experiments/prior.md'
    original = '# prior\n\n## Hypothesis\n\nH\n\n## Outcome\n\nNo gain\n\n## Evidence\n\nE\n\n## Revisit when\n\nMore data\n'
    note.write_text(original)
    git(project, 'add', '.'); git(project, 'commit', '-m', 'historical note')
    registry = Registry(project)
    assert registry.index_notes(project)['indexed'] == 1
    assert not registry.list('experiment', learning={'mechanisms': ['averaging']})
    sidecar = project / 'experiments/prior.learning.json'
    atomic_json(sidecar, {'mechanisms': ['averaging'], 'prerequisites': ['more-data']})
    assert registry.index_notes(project)['indexed'] == 0  # ignores uncommitted metadata
    git(project, 'add', '.'); git(project, 'commit', '-m', 'scope annotation')
    assert registry.index_notes(project)['indexed'] == 1
    assert registry.index_notes(project)['indexed'] == 0
    record = registry.list('experiment', learning={'mechanisms': ['AVERAGING'], 'prerequisites': ['more-data']})[0]
    assert record['note']['text'] == original and record['state'] == 'historical'
    assert record['learning_source']['path'] == 'experiments/prior.learning.json'
    atomic_json(sidecar, {'mechanisms': ['variance-estimation']})
    git(project, 'add', '.'); git(project, 'commit', '-m', 'refined scope annotation')
    assert registry.index_notes(project)['indexed'] == 1
    assert not registry.list('experiment', learning={'mechanisms': ['averaging']})
    assert registry.list('experiment', search='averaging')  # free text still searches earlier snapshots
    assert len(registry.show('experiment', record['id'])['history']) == 3
    sidecar.unlink()
    git(project, 'add', '-u'); git(project, 'commit', '-m', 'remove annotation')
    assert registry.index_notes(project)['indexed'] == 1
    assert not registry.list('experiment', learning={'mechanisms': ['variance-estimation']})
    assert note.read_text() == original


@pytest.mark.parametrize('doc', [[], {'mechanism': ['typo']}, {'mechanisms': 'wrong'},
                                {'regimes': [1]}, {'populations': [' ']}, {'changes': ''}])
def test_invalid_metadata_cannot_create_an_assignment(project, doc):
    metadata = project / 'build/context.json'
    atomic_json(metadata, doc)
    with pytest.raises(ValueError, match='learning'):
        new_experiment('invalid', 'one', 'h', ['a.py'], root=project, learning=metadata)
    assert not Registry(project).path.exists()


def test_old_records_remain_readable_and_tags_are_exact(project):
    worker = Path(new_experiment('old', 'one', 'h', ['a.py'], root=project)['worktree'])
    finish_experiment('old result', 'later', root=worker)
    registry = Registry(project)
    assert registry.list('experiment', search='old result')
    assert not registry.list('experiment', learning={'mechanisms': ['old']})
    assert validate({'mechanisms': [' x ', 'x']}) == {'mechanisms': ['x']}


def test_invalid_committed_metadata_rolls_back_index_batch(project):
    for name in ('a', 'b'):
        (project / f'experiments/{name}.md').write_text(f'# {name}\n\n## Hypothesis\n\nH\n')
    atomic_json(project / 'experiments/b.learning.json', {'mechanisms': 'invalid'})
    git(project, 'add', '.'); git(project, 'commit', '-m', 'invalid metadata fixture')
    registry = Registry(project)
    with pytest.raises(ValueError, match='learning mechanisms'):
        registry.index_notes(project)
    assert registry.list('experiment') == []
    assert registry.export()['events'] == []
    atomic_json(project / 'experiments/b.learning.json', {'mechanisms': ['valid']})
    git(project, 'add', '.'); git(project, 'commit', '-m', 'corrected metadata')
    assert registry.index_notes(project)['indexed'] == 2
