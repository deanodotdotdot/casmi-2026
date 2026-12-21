"""Publish the inventoried real baseline into a local immutable bundle."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import time

import pandas as pd

from labtools.artifacts import atomic_json, environment_identity, file_hash, identity
from labtools.stages.common import KEY, ids, table
from labtools.stages.import_features import checked, import_frame, write_features
from labtools.bundles.registry import SCORERS, VARIANTS
from labtools.bundles.producers import check_folds, visibility

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINDINGS = ROOT / 'results/stages/bundles/source-bindings.json'


def freeze_publication(bindings_path):
    paths = [*sorted((ROOT / 'labtools/bundles').glob('*.py')),
             *[ROOT / p for p in ('labtools/stages/import_features.py', 'labtools/stages/common.py',
                                  'labtools/artifacts.py', 'labtools/paths.py',
                                  'benchmark/__init__.py', 'benchmark/conditions.py')]]
    return {'code': {str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            'bindings_sha256': file_hash(bindings_path), 'environment': environment_identity()}


def verify_publication(frozen, bindings_path):
    if freeze_publication(bindings_path) != frozen:
        raise ValueError('publisher code, bindings or environment changed during publication')


def publish(input_root, output_root, bindings_path=DEFAULT_BINDINGS):
    start = time.monotonic()
    source, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if not output_root.is_relative_to(ROOT / 'build/lab'):
        raise ValueError('bundle publication must stay in this checkout\'s private build/lab/')
    bindings_path = Path(bindings_path).resolve()
    publication = freeze_publication(bindings_path)
    pins = json.loads(bindings_path.read_text())
    if pins.get('format') != 'legacy-baseline-bindings/v1':
        raise ValueError('unsupported baseline source inventory')
    print('Verifying reviewed source bytes', flush=True)
    for relative, rec in pins['sources'].items():
        checked(source / relative, rec)
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.publishing-', dir=output_root))
    assets, details = {}, {}

    def register(group, name, path, contract, external=False):
        # External sources are recorded relative to the input root, so the bundle moves between machines.
        path = Path(path)
        assets.setdefault(group, {})[name] = {
            'path': str(path.relative_to(source) if external else path.relative_to(staging)),
            'sha256': file_hash(path), 'bytes': path.stat().st_size, 'contract': contract,
            'storage': 'external-read-only' if external else 'bundled'}

    def destination(group, name, suffix):
        path = staging / group / (name + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def copy(group, name, relative, contract='json/v1'):
        src = source / relative
        out = destination(group, name, src.suffix)
        shutil.copyfile(src, out)
        if file_hash(out) != pins['sources'][relative]['sha256']:
            raise ValueError(f'source changed during publication: {relative}')
        register(group, name, out, contract)
        return out

    def write_ids(name, values):
        out = destination('policy', name, '.txt')
        out.write_text(''.join(v + '\n' for v in sorted(values)))
        register('policy', name, out, 'molecule-ids/v1')
        return out

    def subset(group, name, relative, population, contract):
        out = destination(group, name, '.parquet')
        frame = pd.read_parquet(source / relative, filters=[('molecule_id', 'in', sorted(population))])
        frame.to_parquet(out, index=False)
        register(group, name, out, contract)
        return out

    try:
        frozen1 = json.loads((source / 'benchmark/frozen/tier1.json').read_text())
        frozen2 = json.loads((source / 'benchmark/frozen/tier2.json').read_text())
        final = ids(source / 'benchmark/frozen/final_slice_t1.txt')
        dev = set(frozen1['molecules']) - final
        keep = ids(source / 'build/rankers/regroup/dev_glacier_clean.txt')
        train = set(frozen2['molecules']) & keep
        if train & set(frozen1['molecules']):
            raise ValueError('tier2 training overlaps tier1')
        write_ids('dev_ids', dev)
        write_ids('train_ids', train)
        write_ids('train_exclude_ids', set(frozen1['molecules']) | final)
        for name, relative, contract in [
            ('suite', 'suites/dev-v2-top300.json', 'suite/v1'),
            ('frozen', 'benchmark/frozen/tier1.json', 'frozen-population/v1'),
            ('frozen_t2', 'benchmark/frozen/tier2.json', 'frozen-population/v1'),
            ('exclude', 'benchmark/frozen/final_slice_t1.txt', 'molecule-ids/v1'),
            ('exclude_keys', 'benchmark/frozen/exclude_keys.txt', 'molecule-keys/v1'),
            ('exclude_alias_keys', 'benchmark/frozen/exclude_alias_keys.txt', 'molecule-keys/v1'),
            ('alias_keys_t1', 'benchmark/frozen/alias_keys_t1.json', 'alias-keys/v1'),
            ('alias_keys_t2', 'benchmark/frozen/alias_keys_t2.json', 'alias-keys/v1'),
            ('keep_ids', 'build/rankers/regroup/dev_glacier_clean.txt', 'molecule-ids/v1'),
            ('metric_keys', 'build/rankers/scope/candidate_metric_keys.parquet', 'metric-keys/v1'),
            ('merge_parameters', 'predict/merge_params.json', 'merge-parameters/v1'),
        ]:
            copy('policy', name, relative, contract)
        subset('policy', 'metadata', 'build/benchmark/tier1_answers.parquet', dev, 'metadata/v1')
        subset('policy', 'would_be', 'build/merge/features_t1_AB.parquet', dev, 'would-be/v1')
        copy('model', 'model', 'predict/rerank_model_combined3_regroup_top300_poolstruct.json', 'tree-model/v1')
        copy('provenance', 'champion', 'champion.json', 'champion-record/v1')
        inventory = destination('provenance', 'bindings', '.json')
        shutil.copyfile(bindings_path, inventory)
        register('provenance', 'bindings', inventory, 'legacy-baseline-bindings/v1')
        for tier, variants in VARIANTS.items():
            population = dev if tier == 1 else train
            for variant, tag in variants.items():
                label = variant if tier == 1 else f't2_{variant}'
                print(f'Publishing {label} candidates and feature blocks', flush=True)
                candidate = subset(f'candidates_{label}', 'candidates', f'build/merge/rerank_{tag}.parquet', population, 'candidates/v1')
                # Candidate contract checks include uniqueness and ordered positions.
                frame = table(candidate)
                details[label] = {'rows': len(frame), 'molecules': frame.molecule_id.nunique(),
                                  'source_sha256': pins['sources'][f'build/merge/rerank_{tag}.parquet']['sha256']}
                del frame
                for scorer in SCORERS:
                    binding_id = f't{tier}_{variant}_{scorer}'
                    binding = pins['bindings'][binding_id]
                    inputs = {'bindings': str(bindings_path), 'candidates': str(candidate)}
                    inputs.update({key: str(source / binding[key]['path']) for key in ('source_candidates', 'legacy_features', 'legacy_record', 'derivation_source', 'population_ids') if key in binding})
                    frame, audit = import_frame(inputs, binding_id)
                    group = f'features_{scorer}_{variant}' if tier == 1 else f'features_t2_{scorer}_{variant}'
                    out = destination(group, 'features', '.parquet')
                    write_features(frame, out, file_hash(candidate), audit)
                    register(group, 'features', out, 'features/v1')
                    audit['features_sha256'] = file_hash(out)
                    provenance = destination(group, 'provenance', '.json')
                    atomic_json(provenance, audit)
                    register(group + '_provenance', 'provenance', provenance, 'legacy-feature-import/v1')
                    del frame
        print('Verifying molecule-grouped historical fold artifacts', flush=True)
        fold_records = check_folds(source / 'build/rankers/hygiene/folds_t2.json', source,
                                  source / 'build/merge/rerank_t2_top300.parquet', source / 'benchmark/frozen/tier1.json',
                                  source / 'benchmark/frozen/tier2.json', source / 'benchmark/frozen/final_slice_t1.txt')
        copy('folds', 'folds', 'build/rankers/hygiene/folds_t2.json', 'molecule-folds/v1')
        for k in range(5):
            for name, rel, contract in [
                (f'train_fold{k}', f'build/rankers/hygiene/train_fold{k}.txt', 'molecule-ids/v1'),
                (f'test_fold{k}', f'build/rankers/hygiene/test_fold{k}.txt', 'molecule-ids/v1'),
                (f'losses_fold{k}', f'build/rankers/hygiene/frag2_losses_fold{k}.json', 'frag2-losses/v1')]:
                copy('folds', name, rel, contract)
        for variant, tag in VARIANTS[2].items():
            candidate = staging / assets[f'candidates_t2_{variant}']['candidates']['path']
            candidates = table(candidate)
            pieces, audits, used_folds = [], [], []
            for fold in fold_records:
                k = fold['fold']
                selected = candidates[candidates.molecule_id.isin(fold['scoring_molecule_ids'])].copy()
                fold_candidate = destination('temporary', f'{variant}_fold{k}', '.parquet')
                selected.to_parquet(fold_candidate, index=False)
                binding_id = f't2_{variant}_frag2_fold{k}'
                binding = pins['bindings'][binding_id]
                inputs = {'bindings': str(bindings_path), 'candidates': str(fold_candidate)}
                inputs.update({key: str(source / binding[key]['path']) for key in ('source_candidates', 'legacy_features', 'legacy_record', 'derivation_source', 'population_ids') if key in binding})
                piece, audit = import_frame(inputs, binding_id)
                pieces.append(piece)
                audits.append(audit)
                used_folds.append({**fold, 'scoring_molecule_ids': sorted(set(selected.molecule_id)),
                                   'loss_table_sha256': assets['folds'][f'losses_fold{k}']['sha256'],
                                   'historical_fit_claim_only': True})
            frame = candidates[KEY].merge(pd.concat(pieces, ignore_index=True), on=KEY, how='left', validate='one_to_one', indicator=True, sort=False)
            if (frame.pop('_merge') != 'both').any():
                raise ValueError('combined source folds are missing target candidates')
            # Source-fold scores can only change the three label-fitted loss columns.
            full = pd.read_parquet(staging / assets[f'features_t2_frag2_{variant}']['features']['path'])
            fixed = [c for c in full if c not in ('frag2_loss_nb', 'frag2_loss_nb_rank', 'frag2_loss_nb_gap')]
            pd.testing.assert_frame_equal(frame[fixed], full[fixed], check_dtype=False, check_exact=True)
            group = f'features_t2_frag2_oof_{variant}'
            out = destination(group, 'features', '.parquet')
            provenance = {'version': 1, 'format': 'legacy-oof-features/v1', 'candidates_sha256': file_hash(candidate),
                          'trust': 'reviewed-current-byte-pairing', 'historical_execution_reproduced': False,
                          'folds': used_folds, 'imports': audits,
                          'checks': ['fold source table MD5', 'group partition', 'exact complementary train/test lists',
                                     'source train/test disjointness', 'historical loss table train-list declaration',
                                     'complete candidate coverage', 'non-loss columns equal full baseline']}
            write_features(frame, out, file_hash(candidate), {'format': provenance['format'], 'trust': provenance['trust']})
            provenance['features_sha256'] = file_hash(out)
            audit_path = destination(group, 'provenance', '.json')
            atomic_json(audit_path, provenance)
            register(group, 'features', out, 'features/v1')
            register(group, 'provenance', audit_path, 'legacy-oof-features/v1')
            del pieces, candidates, frame, full
        shutil.rmtree(staging / 'temporary')
        for tier, population in ((1, dev), (2, train)):
            group = f'queries_t{tier}'
            subset(group, 'queries', f'build/benchmark/tier{tier}_queries.parquet', population, 'clean-queries/v1')
            out = destination(f'visibility_t{tier}', 'visibility', '.parquet')
            print(f'Building tier{tier} visibility with benchmark condition/twin rules', flush=True)
            visibility({'parameters': {'tier': tier}, 'inputs': {
                'library': str(source / 'build/clean/combined.parquet'),
                'frozen': str(source / f'benchmark/frozen/tier{tier}.json'),
                'twins': str(source / 'build/benchmark/peak_twins.parquet')}, 'outputs': {'visibility': str(out)}})
            register(f'visibility_t{tier}', 'visibility', out, 'library-visibility/v1')
        for group, name, relative, contract in [
            ('library', 'library', 'build/clean/combined.parquet', 'clean-library/v1'),
            ('structures', 'structures', 'build/pool/pool.parquet', 'structures/v1'),
            ('glacier_asset', 'checkpoint', 'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt', 'model-asset/v1'),
            ('analogue_asset', 'structures', 'build/rankers/analogue/kaggle_dataset/analogue_structures.parquet', 'analogue-structures/v1'),
            ('frag2_asset', 'losses', 'predict/scorers/frag2_losses.json', 'frag2-losses/v1'),
            ('twins', 'twins', 'build/benchmark/peak_twins.parquet', 'query-twins/v1'),
        ]:
            register(group, name, source / relative, contract, external=True)
        doc = {'format': 'baseline-bundle/v1', 'target': 'model', 'champion_id': pins['champion_id'],
               'bindings_sha256': publication['bindings_sha256'], 'assets': assets,
               'code': publication['code'], 'publication_environment': publication['environment'],
               'publication_identity_scope': 'new bundle construction only; historical feature execution environment unknown',
               'populations': {'dev': len(dev), 'training': len(train), 'final_excluded': len(final)},
               'candidate_tables': details,
               'trust': 'verified bytes, schema, key scope and current declared population; historical execution not reproduced',
               'unavailable': ['tier2 kept top300 candidates/features: absent on disk; champion trains resampled'],
               'visibility': 'benchmark.conditions.library_mask with explicit frozen populations and query twins',
               'source_root': 'the input root (external asset paths are relative to it)'}
        doc['id'] = identity(doc)
        atomic_json(staging / 'bundle.json', doc)
        # Catch input mutation during the full publication, including unused numerical assets.
        print('Rechecking source identities before atomic publication', flush=True)
        for relative, rec in pins['sources'].items():
            checked(source / relative, rec)
        verify_publication(publication, bindings_path)
        final_path = output_root / doc['id']
        if final_path.exists():
            from labtools.bundles import verify
            if verify(final_path / 'bundle.json') != doc:
                raise ValueError('existing bundle identity collision')
            shutil.rmtree(staging)
        else:
            for path in staging.rglob('*'):
                if path.is_file():
                    path.chmod(0o444)
            os.rename(staging, final_path)
        print(f'Published {final_path / "bundle.json"} in {time.monotonic() - start:.1f}s', flush=True)
        return final_path / 'bundle.json'
    except BaseException:
        # Failed work remains private and inspectable; no completed manifest is published.
        raise
