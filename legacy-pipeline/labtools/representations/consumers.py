"""Stage-only consumers of verified artifacts; serving modules remain unchanged."""
from __future__ import annotations

from types import MethodType
import numpy as np

from .providers import glacier_request, recipe
from .store import Bundle


def bind(scorer, artifacts):
    """Bind explicit artifacts before scorer.prepare; missing items never fall back."""
    if set(artifacts) == {'glacier'} and scorer.name == 'glacier':
        bundle = Bundle(artifacts['glacier'])

        def prepare(self, ctx):
            from predict.paths import input_path
            path = input_path('build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt')
            if not path.is_file():
                raise ValueError('artifact GLACIER scoring requires its explicit checkpoint asset')
            bundle.require_recipe(recipe('glacier', path))
            # No unverified disk shards or stale global in-memory values may enter.
            self.sims, self.cos, self.comp = {}, {}, {}

        def simulate(self, pairs, log=print):
            for s, a, e in dict.fromkeys(pairs):
                self.sims[(s, a, e)] = bundle.get(glacier_request(s, a, e))

        scorer.prepare = MethodType(prepare, scorer)
        scorer.simulate = MethodType(simulate, scorer)
        return scorer
    if set(artifacts) == {'mist-fingerprints'} and scorer.name == 'mist':
        bundle = Bundle(artifacts['mist-fingerprints'])
        bundle.require_recipe(recipe('mist-fingerprints'))
        scorer.mol_cache, scorer.cand_cache = {}, {}
        scorer.candidate = MethodType(lambda self, smiles: bundle.get({'smiles': smiles}), scorer)
        return scorer
    raise ValueError(f'unsupported representation bindings {sorted(artifacts)} for scorer {scorer.name}')


def fingerprint_set(bundle, smiles_of):
    """Use exact SMILES to construct the existing FingerprintSet under caller keys."""
    from ranker.structures import FingerprintSet
    if not isinstance(bundle, Bundle):
        bundle = Bundle(bundle)
    bundle.require_recipe(recipe('ranker-fingerprints'))
    keys, idx, counts, masses, failures = [], [], [], [], []
    for key, smiles in smiles_of.items():
        value = bundle.get({'smiles': smiles})
        if value is None:
            failures.append(key)
        else:
            i, c, mass = value
            keys.append(key); idx.append(i); counts.append(c); masses.append(mass)
    offsets = np.r_[0, np.cumsum([len(i) for i in idx])].astype(np.int64)
    return FingerprintSet(keys, offsets, np.concatenate(idx) if idx else np.zeros(0, np.uint16),
                          np.concatenate(counts) if counts else np.zeros(0, np.uint16), np.array(masses), failures)


def bind_ranker(ranker, *, embeddings, checkpoint, batches, fingerprints=None):
    """Give RankerScorer exact vectors from explicit original numerical batches.

    batches is [{keys: [...], smiles: [...]}]. Each key selects its original batch
    position; duplicate SMILES in distinct batches may have different low bits.
    A caller must preserve the batch that produced the intended scientific value.
    """
    from ranker.embed import PoolEmbeddings, structure_digest
    from ranker.model import PairModel
    bundle = Bundle(embeddings)
    bundle.require_recipe(recipe('ranker-embeddings', checkpoint))
    # A path claim alone does not prove an already-loaded ranker's model identity.
    checkpoint_model, _ = PairModel.load(checkpoint, 'cpu')
    if structure_digest(ranker.model) != structure_digest(checkpoint_model):
        raise ValueError('active ranker structure weights differ from the bound checkpoint')
    keys, vectors, smiles_of = [], [], {}
    for batch in batches:
        if len(batch['keys']) != len(batch['smiles']):
            raise ValueError('embedding keys and SMILES differ in length')
        values = bundle.get({'smiles': list(batch['smiles'])})
        for key, smiles, vector in zip(batch['keys'], batch['smiles'], values):
            if key in smiles_of:
                raise ValueError('ambiguous key in numerical embedding batches')
            smiles_of[key] = smiles
            if vector is not None:
                keys.append(key); vectors.append(vector)
    if not vectors:
        raise ValueError('no valid embedding vectors')
    ranker.embeddings = PoolEmbeddings(keys, np.stack(vectors))
    if fingerprints is not None:
        fps_bundle = Bundle(fingerprints)
        fps_bundle.require_recipe(recipe('ranker-fingerprints'))

        def fingerprints_method(self, keys, smiles_for, cache=None, processes=1, log=print):
            smiles = list(smiles_for(list(range(len(keys)))))
            return fingerprint_set(fps_bundle, dict(zip(keys, smiles)))

        def embed_method(self, fps, requested_keys):
            # Fingerprints from callers cannot substitute a different structure.
            expected = fingerprint_set(fps_bundle, {k: smiles_of[k] for k in requested_keys})
            for key in requested_keys:
                a, b = fps.sparse(fps.index[key]), expected.sparse(expected.index[key])
                if not all(np.array_equal(x, y) for x, y in zip(a, b)):
                    raise ValueError('fingerprint input differs from embedding lineage')
            return self.vectors(requested_keys)

        ranker.fingerprints = MethodType(fingerprints_method, ranker)
        ranker.embed_fingerprints = MethodType(embed_method, ranker)
    return ranker
