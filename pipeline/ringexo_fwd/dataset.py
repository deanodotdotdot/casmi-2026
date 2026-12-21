"""Verified Stage-1 Pack Loader, Precomputation & Length-Bucketed Batcher for `RingExo-Fwd v4`.

Strictly enforces:
  - `allow_pickle=False` on every `np.load`
  - Zero CASMI / `sealed_1_3` / `final_slice_t1` access
  - Wave 25A real-`timsTOF` conditioning rule (non-`e180` missing-CE `timsTOF` -> `QTOF`)
  - Strict `e180 <= 25%` per-epoch cap (`HARD_E180_MAX_FRAC = 0.25`)
  - Conditioning dropout (`adduct+polarity -> unknown`, `instrument -> unknown`, `CE -> missing`)
  - Length-bucketed batching by `n_frags` for high Tensor-Core utilization and bounded VRAM.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.ringexo_fwd.featurizer import (
    ADDUCT_POLARITY,
    INSTRUMENT_TO_ID,
    MAX_FRAGS,
    MAX_RINGS,
    RingExoGraph,
    featurize_molecule,
)
from pipeline.ringexo_fwd.model import collate_graphs

HARD_E180_MAX_FRAC = 0.25


def _guard_path(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _feat_chunk(args_triple: tuple[list[str], int, int]) -> list[RingExoGraph | None]:
    smiles, max_frags, max_rings = args_triple
    return [featurize_molecule(s, max_frags=max_frags, max_rings=max_rings) for s in smiles]


def precompute_mol_graphs(
    smiles_list: list[str],
    *,
    n_proc: int = 4,
    max_frags: int = MAX_FRAGS,
    max_rings: int = MAX_RINGS,
    log_fn: Any = None,
) -> list[RingExoGraph | None]:
    """Featurize a list of stereo-free SMILES into `RingExoGraph` objects."""
    t0 = time.time()
    n = len(smiles_list)
    if n < 256 or n_proc <= 1:
        graphs = [featurize_molecule(s, max_frags=max_frags, max_rings=max_rings) for s in smiles_list]
    else:
        chunk_sz = max(1, (n + n_proc * 4 - 1) // (n_proc * 4))
        chunks = [(smiles_list[i : i + chunk_sz], max_frags, max_rings) for i in range(0, n, chunk_sz)]
        graphs = []
        with ProcessPoolExecutor(max_workers=n_proc) as ex:
            for part in ex.map(_feat_chunk, chunks):
                graphs.extend(part)
    if log_fn is not None:
        n_ok = sum(1 for g in graphs if g is not None)
        mean_f = float(np.mean([g.n_frags for g in graphs if g is not None])) if n_ok else 0.0
        mean_r = float(np.mean([g.n_rings for g in graphs if g is not None])) if n_ok else 0.0
        log_fn(
            f"Precomputed {n_ok:,}/{n:,} RingExoGraph "
            f"(mean_frags={mean_f:.1f}, mean_rings={mean_r:.1f}) in {time.time() - t0:.1f}s"
        )
    return graphs


def load_stage1_pack(pack_dir: Path, *, log_fn: Any = None) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load verified leak-free Stage-1 pack (`molecules.parquet` + `spectra.npz`, `allow_pickle=False`)."""
    pack_dir = _guard_path(Path(pack_dir))
    mols = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas()
    mols = mols.sort_values("mol_idx").reset_index(drop=True)
    smiles = mols["canonical_smiles"].astype(str).tolist()

    with np.load(pack_dir / "spectra.npz", allow_pickle=False) as npz:
        sp = {k: npz[k].copy() for k in npz.files}

    # Enforce Wave 25A timsTOF conditioning rule defensively
    tims_id = int(INSTRUMENT_TO_ID["timsTOF"])
    qtof_id = int(INSTRUMENT_TO_ID["QTOF"])
    bad_tims = (
        (sp["instrument"] == tims_id)
        & (~sp["ce_known"].astype(bool))
        & (~sp["is_e180"].astype(bool))
    )
    if bad_tims.any():
        sp["instrument"][bad_tims] = qtof_id
        if log_fn is not None:
            log_fn(f"Remapped {int(bad_tims.sum()):,} non-e180 null-CE timsTOF rows -> QTOF")
    return smiles, sp


def sample_epoch_indices(
    train_non_e180: np.ndarray,
    train_e180: np.ndarray,
    *,
    e180_frac: float,
    rng: np.random.Generator,
    max_samples: int | None = None,
) -> np.ndarray:
    """Sample one training epoch enforcing strict `e180 <= HARD_E180_MAX_FRAC` (`<= 25%`)."""
    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac must be <= {HARD_E180_MAX_FRAC}, got {e180_frac}")
    if max_samples is not None and max_samples > 0:
        n_e180 = min(len(train_e180), int(math.floor(max_samples * e180_frac)))
        n_non = min(len(train_non_e180), max_samples - n_e180)
        non_pick = rng.choice(train_non_e180, size=n_non, replace=False) if n_non < len(train_non_e180) else train_non_e180.copy()
        e180_pick = rng.choice(train_e180, size=n_e180, replace=False) if n_e180 > 0 else np.zeros(0, dtype=np.int64)
        all_idx = np.concatenate([non_pick, e180_pick]) if len(e180_pick) else non_pick
    else:
        n_non = len(train_non_e180)
        e180_cap = int(math.floor(n_non * (e180_frac / max(1.0 - e180_frac, 1e-6))))
        n_e180 = min(len(train_e180), e180_cap)
        e180_pick = rng.choice(train_e180, size=n_e180, replace=False) if n_e180 > 0 else np.zeros(0, dtype=np.int64)
        all_idx = np.concatenate([train_non_e180, e180_pick]) if len(e180_pick) else train_non_e180.copy()
    rng.shuffle(all_idx)
    return all_idx


def make_length_bucketed_batches(
    ep_idx: np.ndarray,
    sp_mol_idx: np.ndarray,
    mol_n_frags: np.ndarray,
    *,
    batch_size: int,
    rng: np.random.Generator | None = None,
    mega_factor: int = 32,
) -> list[np.ndarray]:
    """Group spectra into near-equal `n_frags` buckets to minimize padding waste & peak VRAM."""
    n = len(ep_idx)
    if n == 0:
        return []
    mega_sz = max(batch_size, batch_size * mega_factor)
    batches: list[np.ndarray] = []
    for s0 in range(0, n, mega_sz):
        chunk = ep_idx[s0 : min(s0 + mega_sz, n)]
        lens = mol_n_frags[sp_mol_idx[chunk]]
        order = np.argsort(lens, kind="mergesort")
        chunk_sorted = chunk[order]
        for b0 in range(0, len(chunk_sorted), batch_size):
            batches.append(chunk_sorted[b0 : min(b0 + batch_size, len(chunk_sorted))])
    if rng is not None and len(batches) > 1:
        perm = rng.permutation(len(batches))
        batches = [batches[int(i)] for i in perm]
    return batches


def collate_train_batch(
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[RingExoGraph | None],
    *,
    rng: np.random.Generator | None = None,
    adduct_drop: float = 0.05,
    inst_drop: float = 0.15,
    ce_drop: float = 0.15,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Collate spectrum indices into a `(batch, true_mz, true_int, true_valid, sample_w)` tuple."""
    graphs: list[RingExoGraph] = []
    kept: list[int] = []
    for si in spec_indices:
        g = mol_graphs[int(sp["mol_idx"][si])]
        if g is not None:
            graphs.append(g)
            kept.append(int(si))
    if not kept:
        return None

    idx = np.asarray(kept, dtype=np.int64)
    B = len(idx)
    true_add = sp["adduct"][idx].astype(np.int64).copy()
    in_add = true_add.copy()
    pol = (
        sp["polarity"][idx].astype(np.int64).copy()
        if "polarity" in sp
        else ADDUCT_POLARITY[np.clip(true_add, 0, len(ADDUCT_POLARITY) - 1)].astype(np.int64)
    )
    inst = sp["instrument"][idx].astype(np.int64).copy()
    ck = sp["ce_kind"][idx].astype(np.int64).copy()
    cv = sp["ce_ev"][idx].astype(np.float32).copy()
    cmin = sp["ce_min"][idx].astype(np.float32).copy() if "ce_min" in sp else cv.copy()
    cmax = sp["ce_max"][idx].astype(np.float32).copy() if "ce_max" in sp else cv.copy()
    ckn = sp["ce_known"][idx].astype(np.bool_).copy()
    pmz = sp["prec_mz"][idx].astype(np.float32).copy()

    if rng is not None:
        if adduct_drop > 0.0:
            m = rng.random(B) < adduct_drop
            in_add[m] = 0
            # Drop polarity on half of dropped adducts so BOTH (unknown, pos/neg) and (unknown, unknown) train cleanly
            m_pol = m & (rng.random(B) < 0.5)
            pol[m_pol] = 0
        if inst_drop > 0.0:
            m = rng.random(B) < inst_drop
            inst[m] = 0
        if ce_drop > 0.0:
            m = rng.random(B) < ce_drop
            ck[m] = 0
            cmin[m] = 0.0
            cv[m] = 0.0
            cmax[m] = 0.0
            ckn[m] = False

    batch = collate_graphs(
        graphs,
        adducts=in_add,
        polarities=pol,
        instruments=inst,
        ce_kinds=ck,
        ce_mins=cmin,
        ce_evs=cv,
        ce_maxs=cmax,
        ce_knowns=ckn,
        precursor_mzs=pmz,
        carrier_adducts=true_add,
    )

    ptr = sp["peak_ptr"]
    pmz_all = sp["peak_mz"]
    pint_all = sp["peak_int"]
    lens = ptr[idx + 1] - ptr[idx]
    t_max = max(int(lens.max()), 1)
    true_mz = np.zeros((B, t_max), dtype=np.float32)
    true_int = np.zeros((B, t_max), dtype=np.float32)
    true_valid = np.zeros((B, t_max), dtype=np.bool_)
    for i, si in enumerate(idx):
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        L = p1 - p0
        if L > 0:
            true_mz[i, :L] = pmz_all[p0:p1]
            true_int[i, :L] = pint_all[p0:p1].astype(np.float32)
            true_valid[i, :L] = True

    sw = (
        np.asarray(sample_weights[idx], dtype=np.float32)
        if sample_weights is not None
        else np.ones(B, dtype=np.float32)
    )
    t_mz = torch.from_numpy(true_mz)
    t_in = torch.from_numpy(true_int)
    t_va = torch.from_numpy(true_valid)
    t_sw = torch.from_numpy(sw)
    if pin_memory:
        batch = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        t_mz, t_in, t_va, t_sw = t_mz.pin_memory(), t_in.pin_memory(), t_va.pin_memory(), t_sw.pin_memory()
    return batch, t_mz, t_in, t_va, t_sw
