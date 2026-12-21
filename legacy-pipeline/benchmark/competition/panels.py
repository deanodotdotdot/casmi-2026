"""Enroll measured development spectra and freeze class1/2/3 permitted lookup views.

Enrollment is judge-side work. Its answer keys and removal masks never enter the
serving bundle. Masking exact identities does not prohibit generated answers.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from labtools.artifacts import atomic_json, identity
from .contracts import load, JUDGE, PANEL, SERVING, file_record, metric_identity, seal, verify_unchanged

RAW_COLUMNS = ('adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities',
               'ionization_mode', 'instrument_type', 'collision_energy_ev')
KINDS = ('natural-product-withheld', 'naturally-absent-independent', 'multiplex-diagnostic', 'development-control')


@lru_cache(maxsize=1_000_000)
def metric(smiles):
    from .metric import key_and_composition
    return key_and_composition(smiles)


def ids_file(path):
    return {s.split('#')[0].strip() for s in Path(path).read_text().splitlines() if s.split('#')[0].strip()}


def reject_excluded(molecule_ids, excluded):
    overlap = set(molecule_ids) & set(excluded)
    if overlap:
        raise ValueError(f'final/confirmation-excluded molecules cannot be enrolled: {sorted(overlap)}')


def read_raw_rows(path, rows, columns):
    """Read only selected row groups, preserving explicit zero-based raw-file ordinals."""
    wanted = sorted(set(int(i) for i in rows))
    if not wanted or wanted[0] < 0:
        raise ValueError('raw row selection must be nonempty and nonnegative')
    pf = pq.ParquetFile(path)
    if wanted[-1] >= pf.metadata.num_rows:
        raise ValueError('raw row selection out of bounds')
    out, start = [], 0
    for group in range(pf.num_row_groups):
        stop = start + pf.metadata.row_group(group).num_rows
        selected = [i for i in wanted if start <= i < stop]
        if selected:
            t = pf.read_row_group(group, columns=columns).take(pa.array([i - start for i in selected]))
            df = t.to_pandas()
            df['_raw_row'] = selected
            out.append(df)
        start = stop
    return pd.concat(out, ignore_index=True).set_index('_raw_row', drop=False)


def enroll_existing(input_root, selection, output, *, inputs=None):
    """Use existing non-final tier1 metadata to locate actual train.parquet measurements.

    No cleaned query table is presented as raw. This adapter supports train:<row>
    sources; other sources require an explicit enrollment with raw row ordinals.
    """
    root, output = Path(input_root), Path(output)
    spec = json.loads(Path(selection).read_text())
    mids = spec['molecule_ids']
    exclusions = Path(__file__).resolve().parents[1] / 'frozen/final_slice_t1.txt'
    reject_excluded(mids, ids_file(exclusions))  # before reading labels or spectra
    if len(set(mids)) != len(mids) or not mids:
        raise ValueError('selection requires unique nonempty molecule_ids')
    if spec['panel_kind'] not in KINDS:
        raise ValueError('unknown panel kind')
    explicit = inputs or {}
    af = Path(explicit.get('answers', root / 'build/benchmark/tier1_answers.parquet'))
    mf = Path(explicit.get('metadata', root / 'build/benchmark/tier1_meta.parquet'))
    raw = Path(explicit.get('raw_source', root / 'data/competition/train.parquet'))
    extra_exclude = Path(explicit.get('exclude_ids', exclusions))
    reject_excluded(mids, ids_file(extra_exclude))
    dependencies = {str(p): file_record(p) for p in (selection, exclusions, extra_exclude, af, mf, raw)}
    multiplex = None
    if spec['panel_kind'] == 'multiplex-diagnostic':
        membership = Path(explicit.get('multiplex_membership', Path(__file__).resolve().parents[2] /
                                      'results/rankers/class3pool/proxy_coverage_filtered.csv'))
        dependencies[str(membership)] = file_record(membership)
        multiplex = pd.read_csv(membership).set_index('molecule_id')
        if not set(mids) <= set(multiplex.index):
            raise ValueError('multiplex diagnostics require recorded proxy membership')
    answers = pd.read_parquet(af, filters=[('molecule_id', 'in', mids)]).set_index('molecule_id')
    meta = pd.read_parquet(mf, filters=[('molecule_id', 'in', mids)])
    if set(answers.index) != set(mids) or set(meta.molecule_id) != set(mids):
        raise ValueError('selection is not fully represented in development data')
    rows = []
    for mid in mids:
        a = answers.loc[mid]
        source_rows = meta[meta.molecule_id == mid]
        if not source_rows.source_id.str.fullmatch(r'train:\d+').all():
            raise ValueError('non-train source needs explicit raw-row enrollment')
        if spec['panel_kind'] == 'natural-product-withheld' and not (
                a.query_lib == 'enveda-np-examples' and bool(a.in_coconut) and a.np_score > 0):
            raise ValueError('natural-product enrollment requires provider NP example, COCONUT and positive NP score')
        rows.append({'molecule_id': mid, 'smiles': a.smiles, 'molecule_key': a.molecule_key,
                     'raw_rows': [int(s.split(':')[1]) for s in source_rows.source_id],
                     'observation_keys': source_rows.observation_key.tolist(),
                     'source': str(a.query_lib), 'split': 'development',
                     'family_id': str(multiplex.loc[mid, 'family']) if multiplex is not None else 'unverified',
                     'natural_product_evidence': 'provider NP example + COCONUT membership; identity not independently reauthenticated'
                         if spec['panel_kind'] == 'natural-product-withheld' else 'not-asserted'})
    doc = {**{k: v for k, v in spec.items() if k != 'molecule_ids'}, 'format': 1,
           'raw_source': dependencies[str(raw)], 'source_format': 'competition-train-parquet-raw',
           'molecules': rows, 'dependencies': dependencies,
           'evidence': {'measured_spectra': 'existing-public-measured',
                        'independent_absence': 'unverified', 'pretrained_exposure': 'unknown',
                        'eligibility': 'repository-admitted-public-source; deeper provenance audit pending',
                        'use': 'diagnostic-only' if spec['panel_kind'] == 'multiplex-diagnostic' else 'development'}}
    if spec['panel_kind'] == 'naturally-absent-independent':
        raise ValueError('existing tier1 membership is not independent naturally absent evidence')
    verify_unchanged(dependencies)
    if output.exists():
        raise ValueError(f'enrollment already exists: {output}')
    atomic_json(output, doc)
    return doc


def _exact_mask(frame, smiles_column, accepted, aliases):
    """Mask metric-equivalent identities even when a source supplies an arbitrary key."""
    return frame.molecule_key.isin(aliases) | frame[smiles_column].map(metric).isin(accepted)


def permitted_pool(frame, accepted, aliases, condition):
    frame = frame.copy()
    exact = _exact_mask(frame, 'smiles', accepted, aliases)
    if condition == 'class3':
        return frame[~exact].copy()
    if condition == 'class2' and exact.any():
        # PubChem/public structural evidence is retained. Library-only membership
        # disappears, and rows whose only tier-A evidence was the library become B.
        if 'in_library' not in frame or 'cid' not in frame:
            raise ValueError('class2 requires library membership and PubChem provenance columns')
        frame.loc[exact, 'in_library'] = False
        flags = [c for c in ('in_coconut', 'in_taxonomy', 'in_pathway', 'in_pubchemlite',
                             'in_chebi', 'in_norman', 'drugbank', 'hmdb', 'kegg', 'lipidmaps',
                             'metabolights', 'metabolomics_workbench') if c in frame]
        biological = frame[flags].fillna(False).astype(bool).any(axis=1) if flags else pd.Series(False, index=frame.index)
        solely_library = exact & ~biological
        frame.loc[solely_library, 'tier'] = 'B'
        frame = frame[~(solely_library & (frame.cid.fillna(-1) < 0))].copy()
    return frame


def _twins(library, raw_queries):
    """Hide query copies under any key, including the 1e-4 rounding-boundary twins."""
    from clean.peaks import clean_peaks
    by_length = {}
    for row in raw_queries.itertuples():
        cleaned = clean_peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz)
        if cleaned is not None and len(cleaned[0]):
            by_length.setdefault(len(cleaned[0]), []).append((np.asarray(cleaned[0]), np.asarray(cleaned[1])))
    found = []
    for row in library.itertuples():
        mz, it = np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities)
        found.append(any(np.all(np.abs(mz - qm) <= 1e-4) and np.all(np.abs(it - qi) <= 1e-4)
                         for qm, qi in by_length.get(len(mz), ())))
    return np.array(found, dtype=bool)


def characterize(answers, pool):
    """Judge-only nearest permitted structural analogue, independently of generation success."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for s in pool.smiles.unique() if (m := Chem.MolFromSmiles(s)) is not None]
    out = []
    for row in answers:
        m = Chem.MolFromSmiles(row['smiles'].split(';')[0])
        similarity = max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps), default=0.0) if m else None
        out.append({**row, 'nearest_permitted_tanimoto': similarity,
                    'analogue_distance': 'unknown' if similarity is None else 'close' if similarity >= .5 else 'distant',
                    'analogue_definition': 'Morgan radius2 bits2048; close >= 0.5; scoped permitted pool'})
    return out


def build_panel(enrollment, raw_source, library, pool, alias_map, exclude_ids, output, *, scope=None, side_pools=(), split=None, cohort=None):
    """Freeze physical lookup inputs; every declared side pool is merged before exact masking.

    scope may restrict library_sources and pool_window_ppm for a bounded operational
    test. Those restrictions are explicit, shared by both methods, and block a
    generalization claim. Omit them for a full view. This can be an expensive build.
    """
    started = time.monotonic()
    output = Path(output)
    if output.exists():
        raise ValueError(f'choose a new panel output: {output}')
    doc = json.loads(Path(enrollment).read_text())
    if doc.get('format') != 1 or doc['panel_kind'] not in KINDS or doc['condition'] not in ('class1', 'class2', 'class3'):
        raise ValueError('invalid enrollment contract')
    molecules = doc['molecules']
    mids = [m['molecule_id'] for m in molecules]
    reject_excluded(mids, ids_file(exclude_ids))
    # The repository's final slice is mandatory even if a caller supplies an empty exclusion file.
    final = Path(__file__).resolve().parents[1] / 'frozen/final_slice_t1.txt'
    reject_excluded(mids, ids_file(final))
    if not mids or len(mids) != len(set(mids)) or any(m.get('split') != 'development' for m in molecules):
        raise ValueError('enrollment requires unique nonempty development population')
    if doc['panel_kind'] == 'naturally-absent-independent':
        from .cohorts import verify_cohort
        verify_cohort(cohort, doc, raw_source)
    from .splits import load_split, metric_keys, family_of, family_clusters
    split_doc = load_split(split) if split else None
    membership = {m['molecule_id']: m for m in split_doc['molecules']} if split_doc else {}
    for m in molecules:
        if split_doc and (m['molecule_id'] not in membership or membership[m['molecule_id']]['partition'] == 'train'
                          or membership[m['molecule_id']]['metric_keys'] != metric_keys(m['smiles'])):
            raise ValueError('panel identity or membership differs from frozen heldout split')
    scope = scope or {}
    if set(scope) - {'library_sources', 'pool_window_ppm'}:
        raise ValueError('unknown scope restriction')
    sources = [enrollment, raw_source, library, pool, alias_map, exclude_ids, final, *side_pools, *([split] if split else [])]
    dependencies = {str(Path(p).resolve()): file_record(p) for p in sources}
    if file_record(raw_source) != doc['raw_source']:
        raise ValueError('raw source differs from enrolled source')
    accepted = {metric(s.strip()) for m in molecules for s in m['smiles'].split(';') if s.strip()}
    if not accepted or any(not k for k, _ in accepted):
        raise ValueError('invalid accepted identity')
    aliases_doc = json.loads(Path(alias_map).read_text())
    aliases = {m['molecule_key'] for m in molecules} | {k for k, _ in accepted}
    # Repository alias maps use molecule_id; accept explicitly key-based maps
    # too. Record the union, while still checking actual structure identities.
    aliases |= {a for k in [*mids, *aliases] for a in aliases_doc.get(k, [])}
    row_to_mid = {}
    for m in molecules:
        for i in m['raw_rows']:
            if i in row_to_mid:
                raise ValueError('one raw acquisition assigned to multiple molecules')
            row_to_mid[i] = m['molecule_id']
    raw = read_raw_rows(raw_source, row_to_mid, [*RAW_COLUMNS, 'normalized_smiles'])
    expected = {m['molecule_id']: {metric(s.strip()) for s in m['smiles'].split(';') if s.strip()} for m in molecules}
    for i, row in raw.iterrows():
        if metric(row.normalized_smiles) not in expected[row_to_mid[i]]:
            raise ValueError(f'raw spectrum identity does not match enrollment at row {i}')
    raw['molecule_id'] = [row_to_mid[i] for i in raw.index]
    raw['spectrum_id'] = [f'q_{identity([doc["raw_source"], int(i)])[:20]}' for i in raw.index]
    queries = raw[['molecule_id', 'spectrum_id', *RAW_COLUMNS]].reset_index(drop=True)
    lf = [('ingest_lib', 'in', scope['library_sources'])] if scope.get('library_sources') else None
    lib = pd.read_parquet(library, filters=lf)
    if not {'normalized_smiles', 'molecule_key', 'observation_key'} <= set(lib):
        raise ValueError('library must retain source identities for masking')
    exact = _exact_mask(lib, 'normalized_smiles', accepted, aliases)
    twin = _twins(lib, queries)
    observations = {k for m in molecules for k in m.get('observation_keys', ())}
    hidden = twin | lib.observation_key.isin(observations)
    if doc['condition'] in ('class2', 'class3'):
        hidden |= exact
    removed_library = lib.loc[hidden, ['molecule_key', 'observation_key']]
    lib = lib.loc[~hidden].copy()
    # Restrict a smoke pool by query masses, not answer masses; retain all library
    # structural rows so the analogue generator can still reconstruct products.
    filters = None
    if scope.get('pool_window_ppm'):
        from clean.adducts import norm_adduct, ADDUCTS
        from predict.search import neutral_mass
        masses = sorted({neutral_mass(float(r.precursor_mz), norm_adduct(r.adduct)) for r in queries.itertuples()
                         if norm_adduct(r.adduct) in ADDUCTS})
        ppm = float(scope['pool_window_ppm'])
        if ppm <= 0 or not masses:
            raise ValueError('pool scope requires positive ppm and usable query adducts')
        filters = [[('exact_mass', '>=', m * (1 - ppm * 1e-6)), ('exact_mass', '<=', m * (1 + ppm * 1e-6))] for m in masses]
        if len(lib):
            filters.append([('molecule_key', 'in', sorted(set(lib.molecule_key)))])
    main_pool = pd.read_parquet(pool, filters=filters)
    parts = [main_pool]
    for path in side_pools:
        side = pd.read_parquet(path, filters=filters)
        # Compact tier-C tables often lack the main pool's annotation columns.
        # Their structural identities are still checked before any lookup use.
        defaults = {'tier': 'C', 'cid': -1, 'pmid_count': 0, 'patent_count': 0, 'n_taxa': 0}
        for column in main_pool:
            if column not in side:
                side[column] = defaults.get(column, False)
        parts.append(side)
    original_pool = pd.concat(parts, ignore_index=True)
    original_pool = original_pool.drop_duplicates('molecule_key', keep='first')
    allowed_pool = permitted_pool(original_pool, accepted, aliases, doc['condition']).sort_values('exact_mass', kind='stable').reset_index(drop=True)
    # No side tables copied verbatim: analogue fingerprints and embeddings derive
    # only from this permitted structural lookup; counts live in the filtered pool.
    allowed_keys = set(allowed_pool.molecule_key)
    lib = lib[lib.molecule_key.isin(allowed_keys)].copy()
    from predict.scorers.analogue import fingerprint, N_FP_BYTES
    lookup = allowed_pool.set_index('molecule_key').smiles.to_dict()
    analogue_keys, analogue_fps = [], []
    for key in sorted(set(lib.molecule_key)):
        fp = fingerprint(lookup[key])
        if fp is not None:
            analogue_keys.append(key)
            analogue_fps.append(fp)
    serving_dir, judge_dir = output / 'serving', output / 'judge'
    serving_dir.mkdir(parents=True)
    judge_dir.mkdir()
    queries.to_parquet(serving_dir / 'queries.parquet', index=False)
    from predict.search import LIBRARY_COLUMNS
    lib[[*LIBRARY_COLUMNS, 'observation_key']].to_parquet(serving_dir / 'library.parquet', index=False)
    allowed_pool.to_parquet(serving_dir / 'pool.parquet', index=False)
    pq.write_table(pa.table({'molecule_key': pa.array(analogue_keys, pa.string()),
                             'fp': pa.array([f.tobytes() for f in analogue_fps], type=pa.binary(N_FP_BYTES))}),
                   serving_dir / 'analogue_structures.parquet')
    # Opaque identity only: no class/answer/mask or source acquisition identifiers
    # are handed to a method. The query population itself remains public.
    condition_identity = identity({'condition': doc['condition'], 'enrollment': file_record(enrollment), 'scope': scope})
    view = seal(serving_dir, {'contract': SERVING, 'population_identity': identity(mids), 'metric': metric_identity(),
                             'split_identity': split_doc['identity'] if split_doc else None,
                             'condition_identity': condition_identity, 'query_schema': 'raw-test-spectra/v1',
                             'scope': scope, 'lookup_policy': 'physical-permitted-only',
                             'generated_answers_allowed': True, 'cache_policy': 'fresh-per-view-and-method'})
    answers = [{'molecule_id': m['molecule_id'], 'smiles': m['smiles'], 'molecule_key': m['molecule_key'],
                'panel_kind': doc['panel_kind'], 'condition': doc['condition'], 'source': m.get('source', 'unknown'),
                'family_ids': membership[m['molecule_id']]['family_ids'] if split_doc else family_of(m['smiles']),
                'family_definition': split_doc['definition']['family_definition'] if split_doc else 'RDKit Murcko; unpartitioned diagnostic',
                'population_unit': membership[m['molecule_id']]['population_unit'] if split_doc else 'molecule:' + identity(metric_keys(m['smiles']))[:24],
                'split_partition': membership[m['molecule_id']]['partition'] if split_doc else 'development',
                'source_exposure': membership[m['molecule_id']]['source_exposure'] if split_doc else 'unknown'} for m in molecules]
    families = family_clusters(answers)
    for answer in answers:
        answer['family_id'] = membership[answer['molecule_id']]['family_cluster'] if split_doc else families[answer['molecule_id']]
    answers = characterize(answers, allowed_pool)
    pd.DataFrame(answers).to_parquet(judge_dir / 'answers.parquet', index=False)
    removed_library.to_parquet(judge_dir / 'removed_library.parquet', index=False)
    atomic_json(judge_dir / 'lookup_mask.json', {'exact_identities': sorted(accepted), 'alias_keys': sorted(aliases),
                                               'removed_pool_keys': sorted(set(original_pool.molecule_key) - allowed_keys),
                                               'condition': doc['condition']})
    atomic_json(judge_dir / 'enrollment.json', doc)
    if split_doc:
        atomic_json(judge_dir / 'split.json', split_doc)
    evidence = {**doc.get('evidence', {}), 'bounded_scope': bool(scope),
                'generalization_ready': False, 'pretrained_exposure': doc.get('evidence', {}).get('pretrained_exposure', 'unknown'),
                'limitations': ['counterfactual lookup removal is not proof of pretraining exclusion',
                                'multiplex is diagnostic only', 'independent naturally absent chemistry needs separate evidence']}
    case_id = f'{doc["panel_id"]}:{doc["condition"]}:{condition_identity[:12]}'
    verify_unchanged(dependencies)
    judge = seal(judge_dir, {'contract': JUDGE, 'case_id': case_id, 'view_identity': view['identity'],
                            'population_identity': identity(mids), 'metric': metric_identity(),
                            'split_identity': split_doc['identity'] if split_doc else None,
                            'cohort_identity': load(cohort)['identity'] if cohort else None,
                            'partitions': sorted({a['split_partition'] for a in answers}),
                            'condition_identity': condition_identity, 'panel_kind': doc['panel_kind'],
                            'evidence': evidence, 'inputs': dependencies,
                            'build_seconds': time.monotonic() - started,
                            'counts': {'molecules': len(mids), 'raw_spectra': len(queries), 'library_rows': len(lib),
                                       'pool_rows': len(allowed_pool), 'removed_library_rows': len(removed_library)}})
    return seal(output, {'contract': PANEL, 'case_id': case_id, 'serving_identity': view['identity'],
                          'judge_identity': judge['identity'], 'split_identity': judge.get('split_identity'), 'evidence': evidence})
