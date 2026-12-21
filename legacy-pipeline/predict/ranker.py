"""The class-2 ranker behind a small adapter, for the merge (docs/merges/merge_experiments.md, step 2 of a prediction).

`RankerScorer` loads a ranker checkpoint, the precomputed pool embeddings that checkpoint produced (ranker/embed.py;
the structure-encoder digest must match) and the pool's mass-sorted rows of the requested tiers, then:

  embed(specs)                    query spectrum embeddings (n, d), unit norm, from the ranker's query loader's dicts
                                  (ranker.score.load_queries), with the adduct, energy and instrument tokens as given
  window(mass, ppm)               the pool keys within `ppm` of a neutral mass that have an embedding, in pool order
  scores(spectrum_vectors, keys)  the per-spectrum cosine matrix (n_spectra, n_keys)
  fingerprints(keys, smiles_for)  fingerprints of structures outside the precomputed file (the merge's tier B)
  embed_fingerprints(fps, keys)   their structure embeddings, rounded through float16 like the precomputed file

The arithmetic is ranker.score.rank_queries's: the same window bounds (ranker.negatives.PoolArrays.window_bounds), the
same embedding path, and cosines as a plain product of unit vectors. torch and the ranker package are imported only
when a RankerScorer is built, so that the cosine methods of predict/ still run without them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RANKER_BLOCK = "ranker"  # a merge variant's ranker files (predict/merge_params.json, variants.<method>.ranker; variant_ranker)


def variant_ranker(cfg: dict, checkpoint, pool_embeddings, log=print) -> tuple:
    """(checkpoint, pool-embeddings stem, table tag) a merge variant runs with. Without a `ranker` block (every variant
    before 3 November 2026) the given ones, as the caller has them (predict.CHECKPOINT and POOL_EMBEDDINGS, final30, by
    default; the kernel passes the pipeline dataset's copies), and tag None. With one, its files, each found by
    predict.scorers.find_input: "checkpoint" (a glob within a dataset, e.g. "mass-spec-ranker-b75/ranker.pt") and
    "pool_embeddings" (the stem's glob: its .npy and _keys.parquet), taken from the "local" directory when it holds them
    (the laptop: the dataset's directory under build/, relative to the repository) and from $KAGGLE_ROOT/input otherwise;
    "tag" names the benchmark tables built with that checkpoint (benchmark/rerank_features.py --tag). A missing file
    raises: a variant whose trees were fit on another ranker's scores never runs on final30's."""
    block = cfg.get(RANKER_BLOCK)
    if not block:
        return checkpoint, pool_embeddings, None
    from predict import ROOT
    from predict.scorers import find_input
    local = (ROOT / block["local"]) if block.get("local") else None

    def find(pattern: str) -> Path:
        path = find_input(pattern, local=None if local is None else local / Path(pattern).name)
        if path is None:
            raise FileNotFoundError(f"the variant's ranker file {pattern} is neither in {local} nor under $KAGGLE_ROOT/input: attach its dataset")
        return path

    ckpt = find(block["checkpoint"])
    npy = find(f"{block['pool_embeddings']}.npy")
    stem = npy.with_suffix("")
    if not Path(f"{stem}_keys.parquet").exists():
        raise FileNotFoundError(f"{stem}_keys.parquet is missing beside {npy}")
    log(f"ranker of the variant: checkpoint {ckpt}, tier-A embeddings {stem} (tag {block.get('tag')})")
    return ckpt, stem, block.get("tag")


class RankerScorer:
    """A ranker checkpoint with its precomputed pool embeddings and the pool window lookup."""

    def __init__(self, checkpoint, embeddings_stem, pool_path, pool_tiers: str = "A", device: str = "cpu", pool_cache_dir=None, log=print, threads: int | None = None):
        if threads:
            import torch
            torch.set_num_threads(int(threads))
        from ranker import BUILD
        from ranker.embed import PoolEmbeddings, structure_digest
        from ranker.model import PairModel
        from ranker.negatives import PoolArrays, load_pool
        self.device = device
        self.model, self.record = PairModel.load(checkpoint, device)
        self.embeddings = PoolEmbeddings.read(embeddings_stem, structure_digest(self.model))
        self.pool = PoolArrays(load_pool(pool_path, pool_tiers, Path(pool_cache_dir) if pool_cache_dir else BUILD, log))
        self.has_embedding = np.fromiter((k in self.embeddings.index for k in self.pool.keys), bool, self.pool.n)
        self.smiles_of = dict(zip(self.pool.keys, self.pool.smiles))

    def embed(self, specs: list[dict]) -> np.ndarray:
        """(n_spectra, d) float32 query embeddings, as ranker.score.embed_queries computes them."""
        from ranker.score import embed_queries
        return embed_queries(self.model, specs, self.device)

    def window_rows(self, mass: float, ppm: float) -> np.ndarray:
        """The pool rows within `ppm` of `mass` that have an embedding, in pool (mass) order."""
        lo, hi = self.pool.window_bounds(np.array([mass]), ppm)
        rows = np.arange(int(lo[0]), int(hi[0]))
        return rows[self.has_embedding[rows]]

    def window(self, mass: float, ppm: float) -> np.ndarray:
        """The keys of window_rows, as an object array."""
        return self.pool.keys[self.window_rows(mass, ppm)]

    def vectors(self, keys) -> np.ndarray:
        """(n_keys, d) float32 structure embeddings; every key must have one (window() returns only such keys)."""
        vec, ok = self.embeddings.get(list(keys))
        if not ok.all():
            raise KeyError(f"{int((~ok).sum())} keys without a precomputed embedding")
        return vec

    def scores(self, spectrum_vectors: np.ndarray, keys) -> np.ndarray:
        """(n_spectra, n_keys) cosines of the query embeddings against the keys' structure embeddings."""
        keys = list(keys)
        if not keys:
            return np.zeros((len(spectrum_vectors), 0), np.float32)
        return spectrum_vectors @ self.vectors(keys).T

    def fingerprints(self, keys: list[str], smiles_for, cache=None, processes: int = 1, log=print):
        """The fingerprints (ranker.structures.FingerprintSet) of structures outside the precomputed file (tier B):
        read from the parquet `cache` when given, computed for the keys it lacks (`smiles_for(positions)` gives the
        SMILES of keys[positions], fetched only for those) and written back to it. A SMILES RDKit cannot parse is
        recorded as a failure and has no fingerprint."""
        from ranker.structures import FingerprintSet
        have = FingerprintSet.read(cache) if cache is not None and Path(cache).exists() else None
        index = have.index if have is not None else {}
        failures = set(have.failures) if have is not None else set()
        todo = [i for i, k in enumerate(keys) if k not in index and k not in failures]
        if not todo:
            return have if have is not None else FingerprintSet.empty()
        log(f"fingerprinting {len(todo):,} structures ({len(keys) - len(todo):,} from {Path(cache).name if cache else 'no cache'}, {processes} processes)")
        new = FingerprintSet.compute([keys[i] for i in todo], list(smiles_for(todo)), processes)
        fps = have.merge(new) if have is not None else new
        if cache is not None:
            fps.write(cache)
        return fps

    def embed_fingerprints(self, fps, keys) -> np.ndarray:
        """(n_keys, d) float32 structure embeddings of keys in `fps`, rounded through float16 like the precomputed file."""
        from ranker.embed import embed_structures
        return embed_structures(self.model, fps, list(keys), device=self.device).astype(np.float16).astype(np.float32)
