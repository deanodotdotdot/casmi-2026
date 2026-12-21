"""Batch embedding with a ranker checkpoint: spectra (already-preprocessed batches or a SpectrumStore) and structures
(fingerprints). The pool's tier-A structures can be precomputed once per checkpoint to a float16 array with a key
index, which score.py reads instead of embedding each window on the fly:

  .venv/bin/python -I ranker/embed.py --checkpoint build/ranker/checkpoints/E0/best.pt [--pool-tiers A] [--device auto]
      -> build/ranker/pool_A_embeddings.npy (float16, one row per key) and build/ranker/pool_A_embeddings_keys.parquet

The key file's metadata records the checkpoint and a digest of its structure encoder's weights; score.py refuses a
precomputed file whose digest is not the scored checkpoint's, since the default file name is the same for every run.
"""
from __future__ import annotations

import os
import argparse
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from ranker import BUILD, FINGERPRINTS, POOL  # noqa: E402
from ranker.data import Batch, SpectrumStore  # noqa: E402
from ranker.model import PairModel  # noqa: E402
from ranker.negatives import PoolArrays, load_pool  # noqa: E402
from ranker.structures import FingerprintSet, ensure_fingerprints  # noqa: E402
from ranker.train import resolve_device  # noqa: E402


def embed_batches(model: PairModel, batches, device) -> np.ndarray:
    """Spectrum embeddings (n, d) float32 of an iterable of Batch objects, on the checkpoint's precision path."""
    model.eval()
    out = []
    with torch.no_grad(), model.autocast(device):
        for b in batches:
            out.append(model.encode_spectra(b.to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.spectrum_encoder.d_model), np.float32)


def embed_spectra(model: PairModel, store: SpectrumStore, rows=None, batch_size: int = 256, device="cpu") -> np.ndarray:
    rows = np.arange(store.n) if rows is None else np.asarray(rows)
    return embed_batches(model, (store.batch(rows[i:i + batch_size]) for i in range(0, len(rows), batch_size)), device)


def embed_structures(model: PairModel, fps: FingerprintSet, keys, batch_size: int = 4096, device="cpu") -> np.ndarray:
    """Structure embeddings (n, d) float32 for keys present in `fps` (callers filter the absent ones)."""
    model.eval()
    keys = list(keys)
    out = None
    with torch.no_grad(), model.autocast(device):
        for i in range(0, len(keys), batch_size):
            batch = model.encode_structures(fps.tensor(keys[i:i + batch_size]).to(device)).cpu().numpy()
            if out is None:
                out = np.empty((len(keys), batch.shape[1]), dtype=batch.dtype)
            out[i:i + len(batch)] = batch
    return out if out is not None else np.zeros((0, model.spectrum_encoder.d_model), np.float32)


def structure_digest(model: PairModel) -> str:
    """sha256 of the structure encoder's weights, which alone decide the structure embeddings."""
    h = hashlib.sha256()
    for name, t in sorted(model.structure_encoder.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_pool_embeddings(stem, keys: list[str], vectors: np.ndarray, digest: str, checkpoint) -> None:
    np.save(f"{stem}.npy", vectors)
    t = pa.table({"molecule_key": pa.array(keys, pa.string())}).replace_schema_metadata({"structure_digest": digest, "checkpoint": str(checkpoint)})
    pq.write_table(t, f"{stem}_keys.parquet")


class PoolEmbeddings:
    """A precomputed (float16) embedding per pool key, loaded from disk."""

    def __init__(self, keys: list[str], vectors: np.ndarray):
        self.index = {k: i for i, k in enumerate(keys)}
        self.vectors = vectors

    @classmethod
    def read(cls, stem, digest: str | None = None) -> "PoolEmbeddings":
        """The file at `stem`; with `digest`, refused unless it was computed by a structure encoder with that digest."""
        t = pq.read_table(f"{stem}_keys.parquet")
        meta = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
        if digest is not None and meta.get("structure_digest") != digest:
            raise ValueError(f"{stem}: precomputed by {meta.get('checkpoint', 'an unrecorded checkpoint')}, not by the checkpoint being scored; "
                             "rerun ranker/embed.py with this checkpoint or score without --pool-embeddings")
        return cls(t.column("molecule_key").to_pylist(), np.load(f"{stem}.npy", mmap_mode="r"))

    def get(self, keys) -> tuple[np.ndarray, np.ndarray]:
        """(embeddings float32, mask of the keys that were present)."""
        pos = np.array([self.index.get(k, -1) for k in keys])
        ok = pos >= 0
        return np.asarray(self.vectors[pos[ok]], dtype=np.float32), ok


def precompute_pool(checkpoint, pool_path=POOL, tiers: str = "A", out_stem=None, device="auto", processes: int = 8, log=print) -> Path:
    device = resolve_device(device)
    model, _ = PairModel.load(checkpoint, device)
    pool = PoolArrays(load_pool(pool_path, tiers, BUILD, log))
    t0 = time.time()
    fps = ensure_fingerprints(FINGERPRINTS / f"pool_{tiers}.parquet", list(pool.keys), pool.smiles, processes, log)
    keys = [k for k in pool.keys if k in fps]
    log(f"fingerprints: {len(keys):,} of {pool.n:,} pool rows ({time.time() - t0:.0f} s)")
    t0 = time.time()
    vec = embed_structures(model, fps, keys, device=device).astype(np.float16)
    stem = Path(out_stem) if out_stem else BUILD / f"pool_{tiers}_embeddings"
    write_pool_embeddings(stem, keys, vec, structure_digest(model), checkpoint)
    log(f"embedded {len(keys):,} structures to {stem}.npy ({vec.nbytes / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    return stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pool", default=str(POOL))
    ap.add_argument("--pool-tiers", default="A")
    ap.add_argument("--out-stem", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    precompute_pool(args.checkpoint, args.pool, args.pool_tiers, args.out_stem, args.device, args.processes)


if __name__ == "__main__":
    main()
