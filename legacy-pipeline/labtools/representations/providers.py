"""Versioned numerical recipes around the existing scientific implementations."""
from __future__ import annotations

import importlib.metadata
import os
import platform
from pathlib import Path
import sys

import numpy as np

from labtools.artifacts import file_hash

ROOT = Path(__file__).resolve().parents[2]
KINDS = ('glacier', 'mist-fingerprints', 'ranker-fingerprints', 'ranker-embeddings')


def implementation(kind):
    # Explicit numerical closure. Auxiliary scorer/table/CLI changes do not silently
    # bless old work. All adapter code is conservative provenance for every kind.
    paths = ['labtools/representations']
    paths += {'glacier': ['predict/scorers/glacier', 'clean/adducts.py'],
              'mist-fingerprints': ['predict/scorers/mist/featurize.py'],
              'ranker-fingerprints': ['ranker/structures.py'],
              'ranker-embeddings': ['ranker']}[kind]
    files = []
    for rel in paths:
        p = ROOT / rel
        files.extend(p.rglob('*.py') if p.is_dir() else [p])
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(files))}


def runtime(kind):
    names = ['numpy', 'rdkit']
    if kind in ('glacier', 'ranker-embeddings'):
        names += ['torch', 'scipy', 'einops']
    if kind == 'glacier':
        names += ['numba', 'llvmlite']
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {'python': sys.version, 'host': platform.node(), 'platform': platform.platform(),
              'machine': platform.machine(), 'packages': packages,
              'env': {k: v for k, v in sorted(os.environ.items())
                      if k.startswith(('OMP_', 'MKL_', 'OPENBLAS_', 'VECLIB_', 'TORCH_', 'NUMBA_'))
                      and 'CACHE' not in k}}
    if kind in ('glacier', 'ranker-embeddings'):
        import torch
        torch.set_num_threads(4)
        result['torch'] = {'threads': 4, 'interop_threads': torch.get_num_interop_threads(),
                           'config': torch.__config__.show(), 'device': 'cpu',
                           'default_dtype': str(torch.get_default_dtype()),
                           'deterministic': torch.are_deterministic_algorithms_enabled(),
                           'mkldnn': torch.backends.mkldnn.enabled,
                           'matmul_precision': torch.get_float32_matmul_precision()}
    return result


def recipe(kind, checkpoint=None):
    if kind not in KINDS:
        raise ValueError(f'unsupported representation kind: {kind}')
    model_kind = kind in ('glacier', 'ranker-embeddings')
    if model_kind != (checkpoint is not None):
        raise ValueError('model representations require an explicit checkpoint; fingerprints do not')
    settings = {
        'glacier': {'instrument': 'QTOF', 'batch_size': 1, 'store_top': 256, 'threads': 4, 'device': 'cpu'},
        'mist-fingerprints': {'radius': 2, 'bits': 4096, 'chirality': False, 'formula_validation': 'mist'},
        'ranker-fingerprints': {'radius': 2, 'bits': 4096, 'count_simulation': True, 'chirality': False},
        'ranker-embeddings': {'batch_size': 4096, 'ordered_batch_identity': True,
                              'precision': 'float32-through-float16', 'threads': 4, 'device': 'cpu'},
    }[kind]
    if kind == 'glacier':
        from predict.scorers.glacier._scorer import INSTRUMENT, STORE_TOP
        if (INSTRUMENT, STORE_TOP) != ('QTOF', 256):
            raise ValueError('bump representation recipe for new GLACIER settings')
    return {'version': 1, 'kind': kind, 'model_sha256': file_hash(checkpoint) if model_kind else None,
            'implementation': implementation(kind), 'settings': settings, 'runtime': runtime(kind)}


def glacier_request(smiles, adduct, energy):
    if not isinstance(smiles, str):
        raise ValueError('SMILES must preserve its exact input string')
    if adduct not in ('[M+H]+', '[M+Na]+'):
        raise ValueError('unsupported GLACIER adduct')
    energy = None if energy is None or np.isnan(float(energy)) or float(energy) == -1 else float(energy)
    if energy is not None and (not np.isfinite(energy) or energy < 0):
        raise ValueError('invalid GLACIER collision energy')
    return {'smiles': smiles, 'adduct': adduct, 'energy': energy}


class Computer:
    """Loads weights lazily, only after a missing work unit has acquired its lock."""
    def __init__(self, kind, checkpoint=None, fingerprints=None, checkpoint_sha256=None):
        self.kind, self.checkpoint, self.model = kind, checkpoint, None
        self.fingerprints = fingerprints
        self.checkpoint_sha256 = checkpoint_sha256

    def checked_load(self, load):
        before = file_hash(self.checkpoint)
        if self.checkpoint_sha256 is not None and before != self.checkpoint_sha256:
            raise ValueError('checkpoint changed before loading')
        model = load()
        if file_hash(self.checkpoint) != before:
            raise ValueError('checkpoint changed while loading')
        return model

    def __call__(self, request):
        if self.kind == 'glacier':
            from predict.scorers.glacier import load, simulate
            from predict.scorers.glacier._scorer import strongest
            if self.model is None:
                self.model = self.checked_load(lambda: load(self.checkpoint, threads=4, device='cpu'))
            s = simulate(self.model, [request['smiles']], [request['energy']], request['adduct'],
                         'QTOF', batch_size=1, device='cpu')[0]
            return None if s is None else strongest(s.mz, s.intensity)
        if self.kind == 'mist-fingerprints':
            from predict.scorers.mist import featurize as F
            f = F.smiles_formula(request['smiles'])
            b = F.fingerprint(request['smiles']) if f is not None else None
            return None if b is None or F.heavy_formula_space(f) is None else (f, np.flatnonzero(b).astype(np.int32))
        if self.kind == 'ranker-fingerprints':
            from ranker.structures import _fp_and_mass
            i, c, m = _fp_and_mass(request['smiles'])
            return None if i is None else (i, c, m)
        if self.kind == 'ranker-embeddings':
            from ranker.model import PairModel
            from ranker.embed import embed_structures
            from .consumers import fingerprint_set
            if self.model is None:
                self.model, _ = self.checked_load(lambda: PairModel.load(self.checkpoint, 'cpu'))
            smiles = request['smiles']
            keys = [str(i) for i in range(len(smiles))]
            fps = fingerprint_set(self.fingerprints, dict(zip(keys, smiles)))
            # Invalid structures are represented by None, never zero vectors. The
            # numerical batch is the ordered valid subset, exactly as embed_structures.
            vectors = embed_structures(self.model, fps, fps.keys, batch_size=4096, device='cpu').astype(np.float16)
            by_key = dict(zip(fps.keys, vectors))
            return [by_key.get(k) for k in keys]
        raise ValueError(self.kind)
