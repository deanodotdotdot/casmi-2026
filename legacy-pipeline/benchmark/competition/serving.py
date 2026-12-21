"""Audited raw-serving adapter using the shipped predictor in a fresh process.

The permitted view is a capability boundary for this adapter, not an OS sandbox.
New external scorers must declare and mask their lookup assets before admission.
Opaque learned weights are hashed; training hygiene remains a separate claim.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from labtools.artifacts import atomic_json, identity
from .contracts import (PREDICTION, ROOT, SERVING, file_record, load, metric_identity,
                        runtime_identity, seal, source_identity, verify_unchanged)

AUDITED_EXTRAS = {'frag2', 'glacier', 'analogue', 'poolstruct'}


def validate_method(method, params):
    from predict.methods import METHODS, MERGE_METHODS
    if method not in METHODS:
        raise ValueError(f'unknown serving method: {method}')
    if method not in MERGE_METHODS:
        return None
    cfg = params['variants'][method]
    rr = cfg.get('rerank', {})
    if set(rr.get('extra', ())) - AUDITED_EXTRAS:
        raise ValueError('scorer lookup assets have not been audited for physical permitted views')
    if set(rr.get('scorer_extra', {})) - {'glacier_top_positions'}:
        raise ValueError('scorer override can access undeclared lookup assets')
    if rr.get('adjust') or 'formula_order' in cfg:
        raise ValueError('additional model/lookup paths need an audited adapter')
    for name in [rr.get('model'), rr.get('class3', {}).get('model')]:
        if name and (Path(name).is_absolute() or '..' in Path(name).parts or not (ROOT / 'predict' / name).is_file()):
            raise ValueError('reranker/channel model must be a hashed repository asset')
    if cfg.get('ranker'):
        raise ValueError('ranker-block variants need an explicit audited checkpoint mapping')
    return cfg


def planned_method(method, *, checkpoint=None, glacier=None, merge_params=None, processes=4, threads=4, candidate_tiers=None, training_receipts=()):
    """Bind code/models/settings without executing predictions or reading labels."""
    params_path = Path(merge_params or ROOT / 'predict/merge_params.json').resolve()
    params = json.loads(params_path.read_text())
    cfg = validate_method(method, params)
    actual_tiers = cfg['tiers'] if cfg is not None else (candidate_tiers or 'AB')
    if cfg is not None and candidate_tiers is not None and candidate_tiers != actual_tiers:
        raise ValueError('merge candidate tiers are fixed by the registered method; requested scope differs')
    candidate_tiers = actual_tiers
    if set(candidate_tiers) - set('ABC') or not candidate_tiers:
        raise ValueError('invalid candidate tiers')
    if cfg is None and (checkpoint or glacier):
        raise ValueError('model-free method does not consume supplied checkpoint/glacier')
    if glacier and cfg and 'glacier' not in cfg.get('rerank', {}).get('extra', ()):
        raise ValueError('method does not consume supplied GLACIER checkpoint')
    if cfg is not None and checkpoint is None:
        raise ValueError('merge methods require an explicit ranker checkpoint')
    if cfg and 'glacier' in cfg.get('rerank', {}).get('extra', ()) and glacier is None:
        raise ValueError('GLACIER requires an explicit frozen checkpoint')
    if min(processes, threads) < 1 or threads != 4:
        raise ValueError('positive processes and canonical four-thread execution required')
    inputs = {str(p): file_record(p) for p in (params_path, *[Path(x).resolve() for x in (checkpoint, glacier) if x])}
    inputs.update({str(Path(path).resolve()): file_record(path) for path in training_receipts})
    return {'name': method, 'parameters': params, 'candidate_tiers': candidate_tiers,
            'models': inputs, 'runtime': {'processes': processes, 'threads': threads},
            'code_identity': source_identity()['identity'], 'environment_identity': identity(runtime_identity())}


def predict(serving_dir, output, method, *, checkpoint=None, glacier=None, merge_params=None,
            processes=4, threads=4, candidate_tiers=None, workspace=None, training_receipts=(), policy=None, policy_role=None):
    """Run registered retrieval/generation methods on exactly one frozen permitted view.

    Embeddings and analogue lookups are rebuilt from permitted structures. No
    original pool/count/alias/embedding table can bypass the mask. Separate runs
    may use distinct retrieval scopes and generated candidate sets.
    """
    serving_dir, output = Path(serving_dir).resolve(), Path(output).resolve()
    case = load(serving_dir, SERVING)
    if case['metric'] != metric_identity():
        raise ValueError('serving view metric source/runtime changed')
    # Defense in depth: even a separately constructed serving manifest must not
    # launch an unauthorized final-slice read.
    import pandas as pd
    from .panels import ids_file, reject_excluded
    mids = pd.read_parquet(serving_dir / 'queries.parquet', columns=['molecule_id']).molecule_id.unique().tolist()
    reject_excluded(mids, ids_file(ROOT / 'benchmark/frozen/final_slice_t1.txt'))
    if output.exists():
        raise ValueError(f'choose a fresh prediction output: {output}')
    params_path = Path(merge_params or ROOT / 'predict/merge_params.json').resolve()
    params = json.loads(params_path.read_text())
    cfg = validate_method(method, params)
    actual_tiers = cfg['tiers'] if cfg is not None else (candidate_tiers or 'AB')
    if cfg is not None and candidate_tiers is not None and candidate_tiers != actual_tiers:
        raise ValueError('merge candidate tiers are fixed by the registered method; requested scope differs')
    candidate_tiers = actual_tiers
    if set(candidate_tiers) - set('ABC') or not candidate_tiers:
        raise ValueError('invalid candidate tiers')
    if cfg is None and (checkpoint or glacier):
        raise ValueError('model-free method does not consume supplied checkpoint/glacier')
    if glacier and cfg and 'glacier' not in cfg.get('rerank', {}).get('extra', ()):
        raise ValueError('method does not consume supplied GLACIER checkpoint')
    if cfg is not None and checkpoint is None:
        raise ValueError('merge methods require an explicit ranker checkpoint')
    if cfg and 'glacier' in cfg.get('rerank', {}).get('extra', ()) and glacier is None:
        raise ValueError('GLACIER requires an explicit frozen checkpoint')
    if min(processes, threads) < 1 or threads != 4:
        raise ValueError('positive processes and canonical four-thread execution required')
    inputs = {str(p): file_record(p) for p in (params_path, *[Path(x).resolve() for x in (checkpoint, glacier) if x])}
    from .lineage import load_receipt, unknown, verify_model
    lineage = {}
    model_paths = [Path(x).resolve() for x in (checkpoint, glacier) if x]
    if cfg:
        model_paths += [ROOT / 'predict' / name for name in (cfg.get('rerank', {}).get('model'), cfg.get('rerank', {}).get('class3', {}).get('model')) if name]
    receipts = [load_receipt(path) for path in training_receipts]
    for path in model_paths:
        bound = [r for r in receipts if r.get('model') == file_record(path)]
        if len(bound) > 1:
            raise ValueError('multiple training receipts for one model')
        lineage[str(path)] = bound[0] if bound else verify_model(path) if path.suffix == '.json' else unknown('legacy checkpoint training populations unknown')
    if any(not any(r.get('model') == file_record(path) for path in model_paths) for r in receipts):
        raise ValueError('training receipt is not bound to a consumed model')
    rr = cfg.get('rerank', {}) if cfg else {}
    has_generator = bool(rr.get('class3'))
    lineage['installed_np_sa_priors'] = unknown('installed assets are byte-hashed; prior training corpora unknown', 'structure-prior corpora') if has_generator or 'poolstruct' in rr.get('extra', ()) else {'status': 'not-used', 'domain': 'structure-prior corpora'}
    lineage['generator_edit_corpus'] = unknown('edit definitions are code-hashed; derivation and selection corpora unknown', 'generator/edit model selection') if has_generator else {'status': 'not-used', 'domain': 'generator/edit corpus'}
    lineage['fitted_fragment_losses'] = unknown('shipped fitted feature table is code-hashed; actual fitting population unknown', 'fitted-feature supervision') if 'frag2' in rr.get('extra', ()) else {'status': 'not-used', 'domain': 'fitted-feature supervision'}
    inputs.update({str(Path(path).resolve()): file_record(path) for path in training_receipts})
    code, env = source_identity(), runtime_identity()
    method_record = {'name': method, 'parameters': params, 'candidate_tiers': candidate_tiers,
                     'models': inputs, 'runtime': {'processes': processes, 'threads': threads},
                     'code_identity': code['identity'], 'environment_identity': identity(env)}
    # Copy parameters before the private tier-C path is substituted below.
    import copy
    method_record = copy.deepcopy(method_record)
    policy_doc = None
    if policy:
        from .decisions import load_policy, bind_prediction
        policy_doc = load_policy(policy)
        bind_prediction(policy_doc, case, method_record, policy_role)
    elif policy_role:
        raise ValueError('policy role needs a frozen policy')
    output.mkdir(parents=True)
    # Private work is outside the completed prediction bundle. Caches are bound
    # to both view and method, never reused from the input root.
    work = Path(workspace) if workspace else output.parent / (output.name + '.work')
    work.mkdir(exist_ok=False)
    input_root = work / 'permitted'
    input_root.mkdir()
    analogue = input_root / 'build/rankers/analogue/kaggle_dataset/analogue_structures.parquet'
    analogue.parent.mkdir(parents=True)
    shutil.copyfile(serving_dir / 'analogue_structures.parquet', analogue)
    if glacier:
        dest = input_root / 'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt'
        dest.parent.mkdir(parents=True)
        shutil.copyfile(glacier, dest)
    # A tier-C variant may only read the physically masked C rows included in
    # this view; its original table/local fields are never allowed to resolve.
    if cfg and cfg.get('tier_c'):
        pool = pd.read_parquet(serving_dir / 'pool.parquet')
        tc = work / 'tierc'
        tc.mkdir()
        pool[pool.tier == 'C'][['molecule_key', 'smiles', 'exact_mass']].to_parquet(tc / 'tierc.parquet', index=False)
        cfg['tier_c'] = {**cfg['tier_c'], 'table': 'tierc.parquet', 'local': str(tc)}
    atomic_json(work / 'merge_params.json', params)
    request = {'serving': str(serving_dir), 'output': str(output), 'work': str(work), 'method': method,
               'checkpoint': str(Path(checkpoint).resolve()) if checkpoint else None,
               'merge_params': str(work / 'merge_params.json'), 'processes': processes, 'threads': threads,
               'candidate_tiers': candidate_tiers}
    atomic_json(work / 'request.json', request)
    child_env = {k: v for k, v in os.environ.items() if not k.startswith('MASS_SPEC_')}
    child_env.update(MASS_SPEC_RUN=str(work), MASS_SPEC_INPUT_ROOT=str(input_root),
                     MASS_SPEC_IDENTITY=identity({'view': case['identity'], 'method': method_record}),
                     NUMBA_CACHE_DIR=str(work / 'cache/numba'), GLACIER_SIM_CACHE=str(work / 'cache/glacier'),
                     ICEBERG_SIM_CACHE=str(work / 'cache/iceberg'), GLACIER_WORKERS='1x4')
    with (work / 'producer.log').open('w') as log:
        result = subprocess.run([sys.executable, '-I', '-X', f'pycache_prefix={work / "cache/pycache"}',
                                 str(Path(__file__).with_name('worker.py')), str(work / 'request.json')],
                                cwd=work, env=child_env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f'raw serving failed (incomplete, unsealed output); see {work / "producer.log"}')
    verify_unchanged(inputs)
    if runtime_identity() != env:
        raise ValueError('runtime or installed structure-prior assets changed during execution')
    load(serving_dir, SERVING)
    if source_identity() != code:
        raise ValueError('serving source changed during execution')
    atomic_json(output / 'source.json', code)
    atomic_json(output / 'environment.json', env)
    atomic_json(output / 'lineage.json', lineage)
    return seal(output, {'contract': PREDICTION, 'view_identity': case['identity'],
                         'population_identity': case['population_identity'], 'metric': case['metric'],
                         'method': method_record, 'raw_serving_verified': True,
                         'policy_identity': policy_doc['identity'] if policy_doc else None,
                         'split_identity': case.get('split_identity'), 'lineage_identity': identity(lineage),
                         'trace_identity': identity(file_record(output / 'trace.jsonl')),
                         'provenance_status': 'audited-adapter; learned-training-populations-unverified',
                         'training_exposure': 'unknown', 'cache_policy': 'fresh-view-and-method',
                         'cache_dependency_identity': child_env['MASS_SPEC_IDENTITY']})


def run_worker(request):
    """Fresh-process entry; no answers, aliases or novelty metadata are accepted."""
    import numpy as np
    import pandas as pd
    from predict.run import predict as raw_predict
    from predict.methods import MERGE_METHODS
    work = Path(request['work'])
    view = Path(request['serving'])
    output = Path(request['output'])
    args = {}
    if request['method'] in MERGE_METHODS:
        # Recompute, rather than trusting a possibly answer-bearing embedding
        # cache. Future reusable producers must bind the same permitted pool.
        import torch
        from ranker.embed import embed_structures, structure_digest, write_pool_embeddings
        from ranker.model import PairModel
        from ranker.structures import FingerprintSet
        torch.set_num_threads(request['threads'])
        stem = work / 'pool_A_embeddings'
        pool = pd.read_parquet(view / 'pool.parquet', filters=[('tier', '=', 'A')])
        model, _ = PairModel.load(request['checkpoint'], 'cpu')
        fps = FingerprintSet.compute(pool.molecule_key.tolist(), pool.smiles.tolist(), request['processes'])
        keys = [k for k in pool.molecule_key if k in fps.index]
        vectors = embed_structures(model, fps, keys, device='cpu').astype(np.float16)
        write_pool_embeddings(stem, keys, vectors, structure_digest(model), request['checkpoint'])
        del model, vectors, fps
        args = {'checkpoint': request['checkpoint'], 'pool_embeddings': stem,
                'merge_params': request['merge_params'], 'pool_cache_dir': work / 'pool_cache',
                'pool_counts': view / 'pool.parquet', 'fragment_cache': work / 'fragments',
                'processes': request['processes'], 'threads': request['threads']}
    raw_predict(view / 'queries.parquet', view / 'library.parquet', view / 'pool.parquet',
                request['method'], output / 'submission.csv', cleaned=False,
                timing_json=output / 'timing.json', trace_path=output / 'trace.jsonl', pool_tiers=request['candidate_tiers'], **args)
