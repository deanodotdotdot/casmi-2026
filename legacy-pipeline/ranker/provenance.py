"""Materialized representation training exposure, accumulated at consumption sites."""
from __future__ import annotations

from pathlib import Path

from benchmark.competition.lineage import base_receipt, population, unknown, write_receipt
from benchmark.competition.splits import SplitGuard
from labtools.artifacts import atomic_json, identity


def clean_membership(cfg, row_keys, smiles_of, excluded):
    guard = SplitGuard(cfg.split_manifest) if cfg.split_manifest else None
    if guard is None:
        return None, None, None
    train, validation = [], []
    for key in sorted(set(row_keys) - excluded):
        part = guard.partition(key, smiles_of[key])
        if part == 'train':
            train.append(key)
        elif part == 'development':
            validation.append(key)
    # A frozen split is authoritative; random split/caps must not repartition it.
    if cfg.n_train_molecules is not None:
        train = train[:cfg.n_train_molecules]
    validation = validation[:cfg.n_val_molecules]
    guard.require(train)
    guard.require(validation, ('development',))
    return guard, train, validation


def clean_negative_exclusions(guard, keys, smiles):
    """Strict clean protocol admits only registered training identities as negatives."""
    if guard is None:
        return set()
    excluded = set()
    for k, s in zip(keys, smiles):
        try:
            allowed = guard.partition(k, s) == 'train'
        except ValueError:
            allowed = False
        if not allowed:
            excluded.add(k)
    return excluded


class Exposure:
    def __init__(self, cfg, data):
        self.cfg, self.data = cfg, data
        inputs = {n: getattr(cfg, n) for n in ('library', 'pool', 'exclude_keys')}
        if cfg.split_manifest:
            inputs['split'] = cfg.split_manifest
        if cfg.backbone_init == 'dreams':
            inputs['pretrained_model'] = cfg.dreams_checkpoint
        self.base = base_receipt(inputs, data.split_guard, 'representation molecule-first InfoNCE')
        self.base['components']['pretrained_models'] = unknown('checkpoint bytes known; upstream training corpus unknown') if cfg.backbone_init == 'dreams' else {'status': 'not-used', 'domain': 'scratch spectrum backbone'}
        for name in ('reranker_supervision', 'fitted_features', 'generator_corpus'):
            self.base['components'][name] = {'status': 'not-used', 'domain': 'representation trainer'}
        self.base['positive_eligible_corpus'] = population(data.molecules[:data.n_train], meaning='eligible-not-consumed')
        rows = data.windows.rows[:data.windows.offsets[data.n_train]]
        flags = (~data.windows.is_self & ~data.windows.is_benchmark)[:len(rows)]
        self.base['negative_eligible_universe_A'] = population(data.pool.keys[rows[flags]], meaning='eligible-not-consumed')
        # Full B universe stays an artifact reference rather than copying millions
        # of values. Consumed B keys below are exact successful fingerprint draws.
        self.base['negative_eligible_universe_B'] = ({'status': 'recorded', 'meaning': 'eligible-not-consumed',
            'domain': 'tier B pool rows with exclusion mask', 'pool': self.base['inputs'][str(Path(cfg.pool).resolve())],
            'rows': data.tier_b.n, 'excluded_rows': int(data.tier_b.is_benchmark.sum()),
            'exclusions_identity': identity(sorted(data.negative_excluded))} if data.tier_b is not None else {'status': 'not-used'})
        self.positives, self.negatives, self.in_batch, self.selection, self.selection_candidates = set(), set(), set(), set(), set()
        self.spectra, self.validation_spectra = set(), set()
        self.steps, self.draws = 0, 0

    def consume(self, mols, rows, negatives):
        keys = {self.data.molecules[int(i)] for i in mols}
        if self.data.split_guard:
            self.data.split_guard.require(keys | set(negatives))
        self.positives.update(keys)
        if len(keys) > 1:
            self.in_batch.update(keys)
        self.negatives.update(negatives)
        self.spectra.update(map(int, rows))
        self.steps += 1
        self.draws += len(negatives)

    def validate(self, mols, rows, candidate_rows):
        keys = {self.data.molecules[int(i)] for i in mols}
        if self.data.split_guard:
            self.data.split_guard.require(keys, ('development',))
            self.data.split_guard.require(self.data.pool.keys[candidate_rows], ('train', 'development'))
        self.selection.update(keys)
        self.validation_spectra.update(map(int, rows))
        self.selection_candidates.update(self.data.pool.keys[candidate_rows].tolist())

    def save(self, model_path, epoch):
        import copy
        receipt = copy.deepcopy(self.base)
        receipt['checkpoint_cutoff'] = {'epoch': epoch, 'optimizer_steps': self.steps}
        receipt['components']['representation_positives'] = population(self.positives)
        receipt['components']['sampled_negatives'] = population(self.negatives | self.in_batch)
        receipt['negative_detail'] = {'hard': population(self.negatives), 'in_batch': population(self.in_batch), 'hard_draws': self.draws}
        receipt['components']['model_selection'] = population(self.selection)
        receipt['model_selection_candidates'] = population(self.selection_candidates, meaning='consumed-for-model-selection')
        receipt['spectrum_rows'] = population(self.spectra, domain='post-load SpectrumStore row index')
        receipt['validation_spectrum_rows'] = population(self.validation_spectra, domain='post-load SpectrumStore row index')
        receipt['store_mapping'] = {'identity': identity(self.data.molecules), 'molecule_keys': self.data.molecules,
                                    'row_molecule_identity': identity(self.data.store.molecule.tolist()),
                                    'input': 'consumed library bytes; ranker.data.load_spectra deterministic row order'}
        receipt['selection_scope'] = 'observations through this checkpoint save only; final run selection may compare later checkpoints'
        path = Path(str(model_path) + '.training.json')
        return write_receipt(path, model_path, receipt)


    def finalize_selection(self, model_path, through_epoch):
        """Bind the final best-checkpoint decision, preserving its gradient cutoff."""
        from benchmark.competition.lineage import load_receipt
        path = Path(str(model_path) + '.training.json')
        receipt = load_receipt(path, model_path)
        receipt['checkpoint_validation_through_cutoff'] = {
            'model_selection': receipt['components']['model_selection'],
            'model_selection_candidates': receipt['model_selection_candidates'],
            'validation_spectrum_rows': receipt['validation_spectrum_rows']}
        receipt['components']['model_selection'] = population(self.selection)
        receipt['model_selection_candidates'] = population(self.selection_candidates, meaning='consumed-for-model-selection')
        receipt['validation_spectrum_rows'] = population(self.validation_spectra, domain='post-load SpectrumStore row index')
        receipt['final_selection'] = {'through_epoch': through_epoch, 'optimizer_steps_observed': self.steps,
                                     'purpose': 'choose best checkpoint across all observed validation epochs'}
        receipt['selection_scope'] = 'final selection observations; gradient exposure remains checkpoint_cutoff'
        return write_receipt(path, model_path, receipt)
