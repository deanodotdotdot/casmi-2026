"""Measure the unchanged stage runner, including planning and cache validation.

Run from this checkout with the lab interpreter. A NEW workspace is required;
its empty store defines artifact-cold, not filesystem-cold. Workers remain the
normal isolated lab processes. Only this parent process's call sites are timed.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class MemorySamples:
    """Sample this runner and descendants, without inspecting command arguments."""
    def __init__(self):
        self.stop = threading.Event()
        self.rows = []
        self.stage = 'setup'

    def run(self):
        while not self.stop.is_set():
            started = time.time()
            output = subprocess.check_output(['ps', '-axo', 'pid=,ppid=,rss='], text=True)
            rows = [tuple(map(int, line.split())) for line in output.splitlines() if line.strip()]
            pids = {os.getpid()}
            while True:
                expanded = pids | {pid for pid, parent, rss in rows if parent in pids}
                if expanded == pids:
                    break
                pids = expanded
            self.rows.append({'utc': timestamp(), 'wall': started, 'stage': self.stage,
                              'rss_mib': sum(rss for pid, parent, rss in rows if pid in pids) / 1024,
                              'processes': len(pids)})
            self.stop.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--warm-runs', type=int, default=3)
    parser.add_argument('--target')
    parser.add_argument('--representation-store', type=Path,
                        help='reuse only molecular objects while leaving this run\'s stage store empty')
    args = parser.parse_args()
    if args.warm_runs < 0:
        parser.error('--warm-runs must be nonnegative')
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    store = workspace / 'store'
    from labtools.artifacts import atomic_json, file_hash, read_json, environment_identity
    from labtools.stages import engine
    original_plan, original_lock = engine.plan, engine.locked
    original_load, original_run = engine.load_pipeline, subprocess.run
    samples = MemorySamples()
    sampler = threading.Thread(target=samples.run, daemon=True)
    sampler.start()
    report = {'format': 1, 'started_at': timestamp(), 'experiment': str(args.experiment.resolve()),
              'experiment_sha256': file_hash(args.experiment), 'target': args.target,
              'input_root': str(args.input_root.resolve()), 'workspace': str(workspace),
              'representation_store': str((args.representation_store or workspace / 'molecular-store').resolve()),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'harness_sha256': file_hash(__file__), 'environment': environment_identity(),
              'hardware': {key: subprocess.check_output(['sysctl', '-n', key], text=True).strip()
                           for key in ('hw.model', 'hw.memsize', 'hw.ncpu', 'machdep.cpu.brand_string')},
              'method': {'clock': 'time.perf_counter', 'cold': 'empty stage store; OS file cache is not flushed',
                         'total': 'engine.execute including planning; excludes interpreter/setup and post-run summary collection',
                         'stage_wall': 'entire artifact lock scope: waiting, reuse verification or worker/verification/publication',
                         'worker_wall': 'isolated worker subprocess wall time only',
                         'artifact_seconds': 'runner-recorded original worker plus post-worker validation; NOT warm execution time',
                         'rss': '1 second samples, sum of runner/descendant RSS; shared pages may be counted repeatedly'},
              'runs': []}
    active = {}

    def load(*a, **kw):
        start = time.perf_counter()
        try:
            return original_load(*a, **kw)
        finally:
            active['resolve_seconds'] = time.perf_counter() - start

    def plan(*a, **kw):
        samples.stage = 'planning'
        start = time.perf_counter()
        try:
            result = original_plan(*a, **kw)
        finally:
            active['planning_seconds'] = time.perf_counter() - start
        active['plan'] = result
        samples.stage = 'run setup'
        return result

    @contextmanager
    def locked(path):
        if Path(path).parent != store / 'locks':
            with original_lock(path):
                yield
            return
        spec = active['plan']['stages'][len(active['stages'])]
        assert Path(path).stem == spec['key']
        row = {'name': spec['name'], 'key': spec['key'], 'producer': spec['recipe']['producer']}
        active['stages'].append(row)
        samples.stage = spec['name']
        start = time.perf_counter()
        print(f"TIMING START {active['label']} {spec['name']}", flush=True)
        try:
            with original_lock(path):
                row['lock_wait_seconds'] = time.perf_counter() - start
                yield
        finally:
            row['wall_seconds'] = time.perf_counter() - start
            print(f"TIMING END {active['label']} {spec['name']} {row['wall_seconds']:.3f}s", flush=True)

    def run(command, *a, **kw):
        is_worker = any(str(v).endswith('/stages/worker.py') for v in command)
        if not is_worker:
            return original_run(command, *a, **kw)
        start = time.perf_counter()
        try:
            return original_run(command, *a, **kw)
        finally:
            active['stages'][-1]['worker_seconds'] = time.perf_counter() - start

    engine.plan, engine.locked, engine.load_pipeline = plan, locked, load
    subprocess.run = run
    try:
        for index in range(1 + args.warm_runs):
            active = {'label': 'cold' if index == 0 else f'warm-{index}', 'stages': [], 'started_at': timestamp()}
            offset = len(samples.rows)
            start = time.perf_counter()
            wall_start = time.time()
            try:
                run_path, record = engine.execute(args.experiment, input_root=args.input_root, store=store,
                                                  target=args.target, runs_root=workspace / 'runs',
                                                  representation_store=args.representation_store or workspace / 'molecular-store')
            except BaseException as error:
                active['error'] = repr(error)
                raise
            finally:
                active['total_seconds'] = time.perf_counter() - start
                active['wall_clock_seconds'] = time.time() - wall_start
                active['finished_at'] = timestamp()
            active.update(run=str(run_path / 'run.json'), run_sha256=file_hash(run_path / 'run.json'),
                          status=record['status'], promotion=record.get('promotion'))
            active['outside_stage_and_plan_seconds'] = active['total_seconds'] - active['planning_seconds'] - sum(s['wall_seconds'] for s in active['stages'])
            measurements = samples.rows[offset:]
            active['sampled_peak_rss_mib'] = max((s['rss_mib'] for s in measurements), default=None)
            for row, stage in zip(active['stages'], record['stages'], strict=True):
                row.update(action=stage['action'], artifact=stage['artifact'])
                manifest = Path(stage['artifact']) / 'artifact.json'
                artifact = read_json(manifest)
                row.update(artifact_sha256=file_hash(manifest), original_artifact_seconds=artifact['seconds'],
                           sampled_peak_rss_mib=max((s['rss_mib'] for s in measurements if s['stage'] == row['name']), default=None))
            active.pop('plan')
            report['runs'].append(active)
            atomic_json(workspace / 'timings.json', report)
            print(f"TIMING RUN {active['label']} total={active['total_seconds']:.3f}s planning={active['planning_seconds']:.3f}s", flush=True)
    finally:
        engine.plan, engine.locked, engine.load_pipeline = original_plan, original_lock, original_load
        subprocess.run = original_run
        samples.stop.set(); sampler.join()
        report['finished_at'] = timestamp()
        report['sampling'] = {'samples': len(samples.rows),
                              'max_wall_gap_seconds': max((b['wall'] - a['wall'] for a, b in zip(samples.rows, samples.rows[1:])), default=0)}
        if 'error' in active:
            active.pop('plan', None)
            report['failed_run'] = active
        atomic_json(workspace / 'timings.json', report)
        atomic_json(workspace / 'resource-samples.json', samples.rows)
    print(workspace / 'timings.json')


if __name__ == '__main__':
    main()
