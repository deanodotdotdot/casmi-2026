"""CLI separates evaluator policy, candidate config, shared inputs and private writes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sqlite3

from .paths import ROOT
from .artifacts import (HASH_SEED_IGNORED, atomic_json, bootstrap, locked, prepare, producer_outputs, publish, read_json,
                        run_environment, verify_prepared, verify_snapshot)
from .control import assignment, job


def common(parser):
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--input-root', type=Path, default=Path(assignment().get('input_root', ROOT)), help='read-only shared input root (never symlink whole build/)')
    parser.add_argument('--owner', help='run owner; defaults to worktree assignment, then current user')
    parser.add_argument('--runs-root', type=Path, help='private workspace root; default build/lab/')
    parser.add_argument('--snapshot', type=Path, action='append', default=[], help='published immutable producer snapshot for reading score tables')
    parser.add_argument('--input', action='append', default=[], help='additional input file to bind by content; repeatable')


def absolute_option(args, name):
    """`args` with the path after `name` made absolute against the caller's directory: the producer runs from the
    checkout root, so a relative path would name another file than the one bound in the manifest."""
    if name not in args:
        return args
    i = args.index(name) + 1
    return args[:i] + [str(Path(args[i]).resolve())] + args[i + 1:]


def producer_inputs(args, input_root):
    """The score producer's automatic dependencies; anything else is declared with --input."""
    def option(name, default=None):
        return args[args.index(name) + 1] if name in args else default
    tier, scorer = option('--tier'), option('--scorer')
    if '--fold' in args:
        raise ValueError('fold production is not yet migrated; use the legacy fold workflow with explicit outputs')
    if tier is None or scorer is None or '--external' in args:
        raise ValueError('lab run score currently requires --tier and --scorer; external tables use their own producer')
    from rankers.common import table_name
    from predict.scorers import load
    name = table_name(int(tier), '--retier' in args, option('--variant'),
                      int(option('--top')) if option('--top') else None, option('--tag'))
    relative = ['build/pool/pool.parquet', f'build/benchmark/tier{tier}_queries.parquet',
                f'build/merge/rerank_{name}.parquet', 'build/merge/rerank_t1.parquet',
                'build/merge/rerank_t2.parquet', 'build/merge/rerank_t1_retier.parquet']
    loaded = load(scorer)
    if loaded.uses_library:
        relative.extend(['build/clean/combined.parquet', 'build/benchmark/peak_twins.parquet'])
    paths = [Path(input_root) / p for p in relative]
    owners = {scorer, {'poolstruct': 'poolprior', 'poolevid': 'poolprior', 'glacier2': 'glacier', 'iceberg': 'glacier'}.get(scorer, scorer)}
    for owner in owners:
        for dirname in ('kaggle_dataset', 'downloads'):
            paths += [p for p in (Path(input_root) / 'build/rankers' / owner / dirname).rglob('*') if p.is_file()]
    from predict.rerank import FEATURES
    from labtools.paths import snapshot_path
    for col in loaded.matrix_inputs:
        if col not in FEATURES:
            owner = col.split('_', 1)[0]
            relative_score = f'build/rankers/{owner}/scores_{name}.parquet'
            path = snapshot_path(relative_score)
            if path is None:
                raise ValueError(f'matrix scorer requires a published snapshot containing {relative_score}')
            paths.append(path)
    if option('--molecules'):
        paths.append(Path(option('--molecules')))
    return paths


def child_command(root, script, args=()):
    # -I ignores PYTHONPYCACHEPREFIX, so set this interpreter option explicitly.
    return [sys.executable, '-I', '-X', f'pycache_prefix={root / "cache/pycache"}', str(script), *args]


def run_producer(root, manifest, producer, args, env, snapshots):
    """Run the producer in its workspace. The workspace is content-addressed (source, environment, inputs, arguments),
    so an earlier successful run with unchanged outputs is the result of this one and is reused, not overwritten.
    prepare() hashed the inputs just now; they are verified again once the producer exits."""
    with locked(root / '.run.lock'):
        previous = read_json(root / 'run.json') if (root / 'run.json').exists() else {}
        if previous.get('status') == 'completed' and previous.get('exit_code') == 0:
            if previous.get('outputs') != producer_outputs(root):
                raise ValueError(f'producer outputs changed after completion: {root}; use another --runs-root')
            print('Identical run already completed; its outputs are reused', flush=True)
            return 0
        record = {'status': 'running', 'exit_code': None, 'producer': producer, 'args': args}
        atomic_json(root / 'run.json', record)  # invalidate an earlier failure marker before any output mutation
        try:
            with job(root, manifest, 'score') as activity:
                with (root / 'producer.log').open('a') as log:
                    status = subprocess.run(child_command(root, ROOT / 'rankers' / (producer + '.py'), args),
                                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                verify_prepared(manifest)
                for snapshot in snapshots:
                    verify_snapshot(snapshot)
                record.update(status='completed' if status == 0 else 'failed', exit_code=status)
                if status == 0:
                    record['outputs'] = producer_outputs(root)
                activity['exit_code'] = status
                return status
        except BaseException:
            record.update(status='failed', exit_code=1)
            raise
        finally:
            atomic_json(root / 'run.json', record)


def main():
    ap = argparse.ArgumentParser(description='Reproducible local experiments; docs/workflows/experiments.md')
    sub = ap.add_subparsers(dest='command', required=True)
    ev = sub.add_parser('evaluate', help='evaluate both regrouped variants; never reads held-out scores')
    common(ev)
    ev.add_argument('--baseline', help='baseline experiment; default is pinned by champion.json')
    ev.add_argument('--suite', help='versioned policy name under suites/; default is pinned by champion.json')
    ev.add_argument('--suite-file', type=Path, help='explicit evaluator policy for fixtures/custom studies; reviewed separately')
    ev.add_argument('--output', type=Path, help='new report directory; default private workspace/evaluation')
    run = sub.add_parser('run', help='run a migrated producer with private build/results/caches; no training is implicit')
    common(run)
    run.add_argument('--producer', choices=['score'], help='legacy single producer; omit for a stage pipeline')
    run.add_argument('--target', help='target stage of a pipeline')
    run.add_argument('--store', type=Path, help='explicit shared stage artifact store')
    run.add_argument('--representation-store', type=Path, help='shared molecular store; inherits assignment')
    run.add_argument('args', nargs=argparse.REMAINDER, help='arguments after -- are passed to the existing producer')
    plan = sub.add_parser('plan', help='show stage reuse, missing inputs and estimated work without running producers')
    common(plan)
    plan.add_argument('--target', help='target stage (default pipeline target)')
    plan.add_argument('--store', type=Path, help='explicit shared stage artifact store')
    plan.add_argument('--representation-store', type=Path, help='shared molecular store; inherits assignment')
    plan.add_argument('--json', action='store_true')
    pub = sub.add_parser('publish', help='atomically publish an immutable completed evaluation, independent of gate outcome')
    pub.add_argument('source', type=Path)
    pub.add_argument('--store', type=Path, default=ROOT / 'build/artifacts')
    boot = sub.add_parser('bootstrap', help='own uv environment, or explicitly reuse an environment with matching lock/project')
    boot.add_argument('--shared-env', type=Path)
    doctor = sub.add_parser('doctor', help='verify environment, champion artifacts and dependency hashes; never repairs')
    doctor.add_argument('--input-root', type=Path, default=Path(assignment().get('input_root', ROOT)))
    doctor.add_argument('--champion', type=Path, default=ROOT / 'champion.json')
    doctor.add_argument('--code-only', action='store_true', help='explicitly skip data readiness checks')
    doctor.add_argument('--run', type=Path, help='also check an existing workspace for stale source/inputs/environment')
    doctor.add_argument('--json', action='store_true')
    new = sub.add_parser('new', help='create a worktree, ownership record, experiment config and concise memory')
    new.add_argument('name')
    new.add_argument('--owner')
    from .queue_cli import add_parsers, definition_options, options
    definition_options(new)
    new.add_argument('--path', type=Path)
    new.add_argument('--task', dest='task_id', help='launch the pinned definition of a claimed task')
    new.add_argument('--claim', help='current task claim token')
    add_parsers(sub)
    check = sub.add_parser('check', help='fast contract and raw-input parity tests using synthetic fixtures')
    check.add_argument('--json', action='store_true')
    status = sub.add_parser('status', help='show lab jobs, owners, baseline revisions and results across worktrees')
    status.add_argument('--local', action='store_true')
    status.add_argument('--runs-root', type=Path)
    status.add_argument('--json', action='store_true')
    competition = sub.add_parser('competition', help='raw-spectrum panels and final ranked-SMILES judge')
    competition.add_argument('args', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    try:
        if a.command == 'competition':
            from benchmark.competition.__main__ import main as competition_command
            competition_command(a.args)
            return
        if a.command in ('tasks', 'experiments', 'finish'):
            from .queue_cli import run as queue_command
            queue_command(a)
            return
        if a.command == 'new':
            from .control import new_experiment
            print(json.dumps(new_experiment(a.name, a.owner, a.hypothesis, a.owns, path=a.path,
                                            task_id=a.task_id, claim=a.claim, **options(a)), indent=2))
            return
        if a.command == 'doctor':
            from .preflight import doctor as diagnose
            report = diagnose(input_root=a.input_root, champion_path=a.champion, code_only=a.code_only, run=a.run)
            if a.json:
                print(json.dumps(report, indent=2))
            else:
                for check in report['checks']:
                    if check['status'] != 'ok':
                        print(f"{check['status'].upper()}: {check['name']}: {check['detail']}")
                print(f"Doctor {report['status']} ({report['scope']}): {sum(c['status'] == 'ok' for c in report['checks'])} checks passed")
            ap.exit(0 if report['status'] == 'ready' else 1)
        if a.command == 'check':
            from .preflight import check as contracts
            report = contracts()
            print(json.dumps(report, indent=2) if a.json else report['scope'] + '\n' + report['output'])
            ap.exit(report['exit_code'])
        if a.command == 'status':
            from .control import status as inspect
            report = inspect(runs_root=a.runs_root, local=a.local)
            if a.json:
                print(json.dumps(report, indent=2))
            else:
                print(report['scope'])
                for task in report.get('tasks', []):
                    print(f"{task['state'].upper()} TASK {task['id']}: owner={task.get('owner') or '-'}")
                for context in report['assignments']:
                    print(f"{context.get('state', 'unknown').upper()} ASSIGNMENT {context['owner']}: {context['worktree']} at {context['base_commit'][:12]} owns {', '.join(context['owns'])}")
                for run in report['jobs']:
                    champion = run.get('champion') or {}
                    baseline = run.get('baseline') or {}
                    print(f"{run['status'].upper()} {run['name']} owner={run['owner']} pid={run['pid']} host={run['host']} code={run['source_revision'][:12]} base={run['base_revision'] or 'unrecorded'} baseline={baseline.get('method', baseline.get('model', 'unrecorded'))} champion_revision={champion.get('code_revision', 'unrecorded')} promotion={run['promotion']}\n  {run['result'] or run['workspace']}")
                if not report['jobs']:
                    print('No recorded lab jobs.')
                for overlap in report['ownership_overlaps']:
                    print(f"OWNERSHIP OVERLAP: {overlap}")
                for error in report['errors']:
                    print(f"ERROR: {error}")
            ap.exit(1 if report['errors'] else 0)
        if a.command == 'publish':
            print(publish(a.source, a.store))
            return
        if a.command == 'bootstrap':
            print(bootstrap(a.shared_env))
            return
        if 'PYTHONHASHSEED' in os.environ:
            raise ValueError(HASH_SEED_IGNORED)
        if a.command in ('run', 'evaluate'):
            from .registry import validate_assignment
            validate_assignment()
        if a.command == 'plan' or (a.command == 'run' and a.producer is None):
            from .stages.engine import plan as stage_plan, execute, display
            if a.snapshot or a.input:
                raise ValueError('declare pipeline inputs in the stage graph, not --snapshot or --input')
            if a.owner:
                os.environ['MASS_SPEC_OWNER'] = a.owner
            kwargs = {'input_root': a.input_root, 'store': a.store, 'target': a.target,
                      'representation_store': a.representation_store}
            if a.command == 'plan':
                report = stage_plan(a.experiment, **kwargs)
                print(json.dumps(report, indent=2)) if a.json else display(report)
                ap.exit(1 if any(s['status'] == 'blocked' for s in report['stages']) else 0)
            if a.args:
                raise ValueError('stage parameters belong in the pipeline file')
            run_path, report = execute(a.experiment, runs_root=a.runs_root, **kwargs)
            print(f'Pipeline {report["status"]}: {run_path / "run.json"}')
            if 'promotion' in report:
                print(f'Promotion criteria: {report["promotion"]}')
                ap.exit(0 if report['promotion'] == 'passed' else 2)
            return
        if a.command == 'run' and (a.target or a.store or a.representation_store):
            raise ValueError('--target, --store and --representation-store require a stage pipeline, without --producer')
        experiment = read_json(a.experiment)
        if a.owner:
            os.environ['MASS_SPEC_OWNER'] = a.owner
        snapshots = [verify_snapshot(p) for p in a.snapshot]
        os.environ.pop('MASS_SPEC_RUN', None)
        os.environ.pop('MASS_SPEC_IDENTITY', None)
        os.environ.pop('MASS_SPEC_SNAPSHOT', None)
        os.environ.pop('MASS_SPEC_INPUT_ROOT', None)
        # One encoding for this process and its children (run_environment copies os.environ): a JSON list, [] for none.
        os.environ['MASS_SPEC_SNAPSHOTS'] = json.dumps([str(p) for p in snapshots])
        if a.command == 'run':
            args = absolute_option(a.args[1:] if a.args[:1] == ['--'] else a.args, '--molecules')
            if '--register' in args:
                raise ValueError('registration changes source; export privately and register separately')
            config = {'name': experiment['name'], 'experiment': experiment, 'producer': a.producer, 'args': args, 'snapshots': [str(p) for p in snapshots]}
            dependencies = a.input + producer_inputs(args, a.input_root)
            root, key, manifest = prepare(config, a.input_root, dependencies, runs_root=a.runs_root)
            env = run_environment(root, key, a.input_root)
            print(f'Experiment workspace: {root}', flush=True)
            status = run_producer(root, manifest, a.producer, args, env, snapshots)
            print(f'Producer exit {status}; log: {root / "producer.log"}')
            ap.exit(status)
        champion = read_json(ROOT / 'champion.json') if not a.baseline or not (a.suite or a.suite_file) else {}
        a.baseline = a.baseline or str(ROOT / champion['experiment']['path'])
        a.suite = a.suite or (Path(champion['evaluation']['suite']['path']).stem if champion else 'dev-v2')
        if Path(a.suite).name != a.suite:
            raise ValueError('--suite must be a policy name')
        suite = read_json(a.suite_file or ROOT / 'suites' / (a.suite + '.json'))
        baseline = read_json(a.baseline)
        from .evaluate import evaluation_inputs
        dependencies = evaluation_inputs(experiment, baseline, suite, a.input_root)
        config = {'name': experiment['name'], 'experiment': experiment, 'baseline': baseline, 'snapshots': [str(p) for p in snapshots]}
        root, key, manifest = prepare(config, a.input_root, a.input + list(dependencies), suite=suite, runs_root=a.runs_root,
                                      known=dependencies)
        output = a.output or root / 'evaluation'
        if output.exists():
            raise ValueError(f'output exists: {output}; choose a new --output')
        env = run_environment(root, key, a.input_root)
        with locked(root / '.run.lock'):
            request = root / 'evaluation-request.json'
            atomic_json(request, {'experiment': experiment, 'baseline': baseline, 'suite': suite,
                                  'output': str(output.resolve()), 'input_root': str(a.input_root.resolve()), 'prepared_manifest': manifest})
            with job(root, manifest, 'evaluate', output) as activity:
                status = subprocess.run(child_command(root, ROOT / 'labtools/worker.py', [str(request)]),
                                        cwd=ROOT, env=env).returncode
                activity['exit_code'] = status
        if status in (0, 2):
            result = read_json(output / 'result.json')
            print(f"Evaluation completed: {output / 'result.json'}; promotion {result['promotion']['status']}")
        ap.exit(status)
    except (ValueError, KeyError, OSError, sqlite3.Error, subprocess.CalledProcessError) as e:
        ap.exit(1, f'{a.command} failed: {e}\n')
