"""Runtime inference scorer and variance-preserving blender for FLARE MaxSim reranking.

Self-contained runtime module (ZERO imports from `pipeline.results.*`, safe to bundle in Kaggle `code.zip`):
  1. Loads a `FlareMaxSimModel` checkpoint (`weights_only=True, strict=True`) on available CUDA GPU(s)
     (fp32, TF32 off, autocast off for tight GPU-vs-CPU parity; gracefully shards unique molecules across
     2+ GPUs such as Kaggle T4x2 and frees CUDA VRAM via `torch.cuda.empty_cache()` in `finally:`) or CPU.
  2. Scores ONLY shortlisted `(molecule, candidate SMILES)` rows, deduplicating unique query spectra and
     unique candidate SMILES.
  3. Pre-filters SMILES with `check_simulable_smiles` and validates compact graph index ranges on CPU
     before any GPU transfer (zero CUDA asserts, zero NaNs, zero crashes).
  4. Pools multi-spectrum scores per `(molecule, candidate)` using the exact adduct-weight pooling of
     `pipeline/isomer_rank/contrastive.py` (`resolve_adduct_weights`, `used_spectra`, `weighted_mean`).
  5. Applies zero-refit variance-preserving blending onto shortlisted `base_cos` values with per-molecule
     shortlist mean alignment (exact within-shortlist ordering parity with `eval_dev.py` and safe
     shortlist-vs-non-shortlist score boundary).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

from pipeline.amp_utils import amp_context, precision_label
from pipeline.flare.graph_data import (
    check_simulable_smiles,
    collate_compact_graphs,
    featurize_compact_graph,
    move_graph_batch,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, score_candidates
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank.featurise import (
    Batch,
    VALID_INSTRUMENT_OVERRIDES as FLARE_INSTRUMENTS,
    adduct_id,
    apply_instrument_override,
    energy_multihot,
    instrument_id,
    query_batch,
    validate_instrument_override as _validate_instrument_override,
)
from pipeline.isomer_rank.scorers import CAPPED, WEIGHTED_MEAN, check_pooling

FLARE_MODES = ("combined", "maxsim")
DEFAULT_FLARE_WEIGHT = 0.50
DEFAULT_FLARE_SCALE = 1.7380
DEFAULT_FLARE_RENORM = 1.1110
DEFAULT_FLARE_MODE = "combined"

SPECTRUM_BATCH = 256
MOLECULE_BATCH = 256
SMILES_CHUNK = 32768
FEAT_SUBCHUNK = 256


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


def validate_flare_params(
    weight: float = DEFAULT_FLARE_WEIGHT,
    scale: float = DEFAULT_FLARE_SCALE,
    renorm: float = DEFAULT_FLARE_RENORM,
    mode: str = DEFAULT_FLARE_MODE,
) -> tuple[float, float, float, str]:
    """Validate FLARE blending parameters upfront."""
    w = _parse_finite_float(weight, "flare_weight")
    if not (0.0 < w <= 1.0):
        raise ValueError(f"flare_weight {weight!r}: must be a finite float in (0, 1]")
    s = _parse_finite_float(scale, "flare_scale")
    if s <= 0.0:
        raise ValueError(f"flare_scale {scale!r}: must be a finite float > 0")
    r = _parse_finite_float(renorm, "flare_renorm")
    if r <= 0.0:
        raise ValueError(f"flare_renorm {renorm!r}: must be a finite float > 0")
    if mode not in FLARE_MODES:
        raise ValueError(f"flare_mode {mode!r}: one of {FLARE_MODES}")
    return w, s, r, str(mode)


def resolve_devices(device: str | None = "auto") -> list[str]:
    """Resolve runtime device(s): `'auto'` uses all available CUDA GPUs (`cuda:0`, `cuda:1`, ...) else `'cpu'`."""
    if device == "cpu":
        return ["cpu"]
    if device is None or device == "auto":
        if torch.cuda.is_available():
            n_gpu = int(torch.cuda.device_count())
            if n_gpu > 0:
                return [f"cuda:{i}" for i in range(n_gpu)]
        return ["cpu"]
    dev = str(device)
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"FLARE scorer requested device={dev!r}, but CUDA is not available")
        n_gpu = int(torch.cuda.device_count())
        if n_gpu <= 0:
            raise RuntimeError(f"FLARE scorer requested device={dev!r}, but no CUDA devices were detected")
        td = torch.device(dev)
        if td.index is not None and (td.index < 0 or td.index >= n_gpu):
            raise RuntimeError(f"FLARE scorer requested device={dev!r}, but only {n_gpu} CUDA device(s) available")
        return [dev]
    return [dev]


def _move_spec_batch(batch: Batch, device: str | torch.device) -> Batch:
    dev = torch.device(device)
    nb = dev.type == "cuda" and torch.cuda.is_available()
    return Batch(
        batch.spec.to(dev, non_blocking=nb),
        batch.adduct.to(dev, non_blocking=nb),
        batch.instrument.to(dev, non_blocking=nb),
        batch.energy.to(dev, non_blocking=nb),
    )


def _init_feat_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _featurize_one(smiles: str, *, strip_stereo: bool = False) -> dict[str, Any] | None:
    canon = check_simulable_smiles(smiles, strip_stereo=strip_stereo)
    if canon is None:
        return None
    return featurize_compact_graph(canon, canonicalized=True, strip_stereo=strip_stereo, fp16_x=True)


def _worker_featurize_chunk(args: tuple) -> tuple[int, list[dict[str, Any] | None]]:
    if len(args) == 3:
        idx, smis, strip_stereo = args
    else:
        idx, smis = args
        strip_stereo = False
    return idx, [_featurize_one(s, strip_stereo=strip_stereo) for s in smis]


def _can_spawn() -> bool:
    """True only when `multiprocessing` 'spawn' workers can safely import `__main__`.

    Returns False in IPython/Kaggle notebooks (`__main__.__file__` absent), `-c`, or `<stdin>`,
    where `get_context('spawn').Pool(...)` fails in an infinite respawn loop.
    """
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(isinstance(main_file, str) and main_file and os.path.isfile(main_file))


def featurize_unique_smiles(
    smiles_list: list[str],
    processes: int = 1,
    *,
    strip_stereo: bool = False,
) -> list[dict[str, Any] | None]:
    """Featurize unique SMILES safely via `pipeline.fast_chem.batch_compact_graphs` when available,
    falling back to pre-GPU `check_simulable_smiles` guard and spawn worker pool (or in-process
    featurization when `__main__.__file__` is not a real file, e.g., Kaggle IPython notebooks)."""
    n = len(smiles_list)
    if n == 0:
        return []
    ss = bool(strip_stereo)
    procs = max(1, int(processes))
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            return fast_chem.batch_compact_graphs(
                smiles_list,
                strip_stereo=ss,
                multi_hop_max_dist=10,
                spatial_pos_max=1024,
                fp16_x=True,
                n_threads=fast_chem.default_n_threads(procs if procs > 1 else None),
            )
    except Exception:  # noqa: BLE001
        pass
    if procs <= 1 or n < FEAT_SUBCHUNK or not _can_spawn():
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        return [_featurize_one(s, strip_stereo=ss) for s in smiles_list]
    tasks = [(i // FEAT_SUBCHUNK, smiles_list[i : i + FEAT_SUBCHUNK], ss) for i in range(0, n, FEAT_SUBCHUNK)]
    ordered: list[list[dict[str, Any] | None] | None] = [None] * len(tasks)
    with get_context("spawn").Pool(processes=min(procs, len(tasks)), initializer=_init_feat_worker) as pool:
        for idx, part in pool.imap_unordered(_worker_featurize_chunk, tasks, chunksize=1):
            ordered[idx] = part
    out: list[dict[str, Any] | None] = []
    for part in ordered:
        assert part is not None
        out.extend(part)
    return out


def _empty_cuda_cache(devices: list[str]) -> None:
    if not torch.cuda.is_available():
        return
    for d in devices:
        if d.startswith("cuda"):
            with torch.cuda.device(torch.device(d)):
                torch.cuda.empty_cache()


def _encode_molecules_on_model(
    model: FlareMaxSimModel,
    device: torch.device,
    graphs: list[dict[str, Any] | None],
    indices: list[int],
    batch_size: int,
    *,
    use_amp: bool = True,
    bit_exact: bool | None = None,
    index_batches: list[list[int]] | None = None,
    compile_model: bool | None = None,
    use_cuda_graph: bool | None = None,
    prefetch: int = 2,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Encode a length-sorted subset of compact graphs on one device (hardware-aware AMP on CUDA, FP32 on CPU).

    Uses pinned async H2D prefetch (`PinnedPrefetchLoader`), zero-sync chunked on-device accumulation,
    and optional bit-exact-gated `torch.compile` / CUDA Graph acceleration (`0.0` bit diff).
    """
    from pipeline.gpu_accel import (
        BucketedCudaGraphRunner,
        PinnedPrefetchLoader,
        compile_requested,
        cuda_graph_requested,
        maybe_compile_bit_exact,
        resolve_verify_tolerance,
    )

    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    batches = (
        list(index_batches)
        if index_batches is not None
        else [indices[bi : bi + batch_size] for bi in range(0, len(indices), batch_size)]
    )
    if not batches:
        return out
    want_compile = compile_requested(compile_model)
    want_cg = cuda_graph_requested(use_cuda_graph)
    verify_tol = resolve_verify_tolerance(bit_exact=bit_exact)
    is_cuda = device.type == "cuda"
    ctx = torch.cuda.device(device) if is_cuda else None
    if ctx is not None:
        ctx.__enter__()
    try:
        def _collate(b_loc: list[int]) -> dict[str, torch.Tensor]:
            gb_cpu = collate_compact_graphs([graphs[i] for i in b_loc])
            validate_compact_graph_batch(gb_cpu)
            return gb_cpu

        def _fwd(gb: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return model.encode_molecules(gb)

        exec_fn = _fwd
        cg_runner: BucketedCudaGraphRunner | None = None
        compile_checked = False
        pending: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
        flush_every = 8

        def _flush_pending() -> None:
            if not pending:
                return
            for b_loc_p, at_dev, gv_dev in pending:
                at_cpu = at_dev.cpu()
                gv_cpu = gv_dev.cpu()
                for j, loc_i in enumerate(b_loc_p):
                    na = int(graphs[loc_i]["num_atoms"])
                    out[loc_i] = (at_cpu[j, :na], gv_cpu[j])
            pending.clear()

        loader = PinnedPrefetchLoader(batches, _collate, device, prefetch=prefetch, pin_memory=True)
        with torch.no_grad(), amp_context(device, use_amp=use_amp, bit_exact=bit_exact):
            for bi, gb in loader:
                b_loc = batches[bi]
                if not compile_checked:
                    compile_checked = True
                    if want_compile:
                        exec_fn, _ = maybe_compile_bit_exact(
                            _fwd,
                            sample_args=(gb,),
                            compile_model=True,
                            bit_exact=bit_exact,
                            max_tol=verify_tol,
                        )
                    if want_cg:
                        cg_runner = BucketedCudaGraphRunner(exec_fn, device, enabled=True, max_tol=verify_tol)
                if cg_runner is not None:
                    shape_key = (len(b_loc), int(gb["x"].shape[1]), int(gb["bond_feats"].shape[1]))
                    mo = cg_runner(gb, shape_key=shape_key)
                else:
                    mo = exec_fn(gb)
                pending.append((b_loc, mo["atom_tokens"].detach().to(torch.float16), mo["global_vec"].detach().float()))
                if len(pending) >= flush_every:
                    _flush_pending()
            _flush_pending()
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return out


def _build_spectrum_conditions(
    adducts: list[Any],
    insts: list[Any],
    energies: list[Any],
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map each spectrum to a compact unique condition ID `(adduct_id, instrument_id, energy_multihot)`."""
    n = len(adducts)
    if n == 0:
        return (
            np.zeros(0, dtype=np.int64),
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
            torch.zeros((0, 31), dtype=torch.float32),
        )
    cond_to_id: dict[tuple[int, int, bytes], int] = {}
    u_ad: list[int] = []
    u_inst: list[int] = []
    u_en: list[np.ndarray] = []
    spec_cid = np.empty(n, dtype=np.int64)
    for i, (ad, inst, en) in enumerate(zip(adducts, insts, energies)):
        aid = adduct_id(ad)
        iid = instrument_id(inst)
        emh = energy_multihot(en)
        key = (aid, iid, emh.tobytes())
        cid = cond_to_id.get(key)
        if cid is None:
            cid = len(u_ad)
            cond_to_id[key] = cid
            u_ad.append(aid)
            u_inst.append(iid)
            u_en.append(emh)
        spec_cid[i] = cid
    return (
        spec_cid,
        torch.tensor(u_ad, dtype=torch.long),
        torch.tensor(u_inst, dtype=torch.long),
        torch.from_numpy(np.stack(u_en).astype(np.float32)),
    )


def _encode_conditioned_molecules_on_model(
    model: FlareMaxSimModel,
    device: torch.device,
    graphs: list[dict[str, Any] | None],
    pairs: list[tuple[int, int]],
    u_adduct: torch.Tensor,
    u_inst: torch.Tensor,
    u_energy: torch.Tensor,
    batch_size: int,
    *,
    use_amp: bool = True,
    bit_exact: bool | None = None,
    pair_batches: list[list[tuple[int, int]]] | None = None,
    prefetch: int = 2,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Encode length-sorted `(local_graph_idx, cond_id)` pairs on one device (hardware-aware AMP on CUDA, FP32 on CPU)."""
    from pipeline.gpu_accel import PinnedPrefetchLoader

    out: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    batches = (
        list(pair_batches)
        if pair_batches is not None
        else [pairs[bi : bi + batch_size] for bi in range(0, len(pairs), batch_size)]
    )
    if not batches:
        return out
    is_cuda = device.type == "cuda"
    ctx = torch.cuda.device(device) if is_cuda else None
    if ctx is not None:
        ctx.__enter__()
    try:
        def _collate(b_pairs: list[tuple[int, int]]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
            gb_cpu = collate_compact_graphs([graphs[loc_i] for loc_i, _ in b_pairs])
            validate_compact_graph_batch(gb_cpu)
            cids_t = torch.tensor([cid for _, cid in b_pairs], dtype=torch.long)
            return gb_cpu, u_adduct[cids_t], u_inst[cids_t], u_energy[cids_t]

        pending: list[tuple[list[tuple[int, int]], torch.Tensor, torch.Tensor]] = []
        flush_every = 8

        def _flush_pending() -> None:
            if not pending:
                return
            for b_pairs_p, at_dev, gv_dev in pending:
                at_cpu = at_dev.cpu()
                gv_cpu = gv_dev.cpu()
                for j, pair in enumerate(b_pairs_p):
                    na = int(graphs[pair[0]]["num_atoms"])
                    out[pair] = (at_cpu[j, :na], gv_cpu[j])
            pending.clear()

        loader = PinnedPrefetchLoader(batches, _collate, device, prefetch=prefetch, pin_memory=True)
        with torch.no_grad(), amp_context(device, use_amp=use_amp, bit_exact=bit_exact):
            for bi, (gb, ad_b, inst_b, en_b) in loader:
                b_pairs = batches[bi]
                mo = model.encode_molecules(gb, adduct=ad_b, instrument=inst_b, energy=en_b)
                pending.append((b_pairs, mo["atom_tokens"].detach().to(torch.float16), mo["global_vec"].detach().float()))
                if len(pending) >= flush_every:
                    _flush_pending()
            _flush_pending()
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return out


def _encode_conditioned_molecules_sharded(
    models: list[FlareMaxSimModel],
    use_devices: list[str],
    graphs: list[dict[str, Any] | None],
    pairs_sorted: list[tuple[int, int]],
    u_adduct: torch.Tensor,
    u_inst: torch.Tensor,
    u_energy: torch.Tensor,
    batch_size: int,
    *,
    bit_exact: bool | None = None,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Encode length-sorted `(local_graph_idx, cond_id)` pairs across 1+ device-pinned model replicas.

    Shards WHOLE micro-batches across GPUs so every batch has identical `(pairs, max_N)` on 1 vs N GPUs
    (`0.0` bit-exact multi-GPU parity!).
    """
    from pipeline.multi_gpu import balanced_shards

    if not pairs_sorted:
        return {}
    batches = [pairs_sorted[bi : bi + batch_size] for bi in range(0, len(pairs_sorted), batch_size)]
    if len(models) == 1 or len(batches) == 1:
        return _encode_conditioned_molecules_on_model(
            models[0], torch.device(use_devices[0]), graphs, pairs_sorted, u_adduct, u_inst, u_energy, batch_size,
            bit_exact=bit_exact, pair_batches=batches,
        )
    weights = [float(len(b)) * float(max(int(graphs[p[0]]["num_atoms"]) for p in b) ** 2) for b in batches]
    b_shards = balanced_shards(len(batches), len(models), weights=weights)
    enc_map: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    with ThreadPoolExecutor(max_workers=len(b_shards)) as ex:
        futs = [
            ex.submit(
                _encode_conditioned_molecules_on_model,
                models[si], torch.device(use_devices[si]), graphs, [], u_adduct, u_inst, u_energy, batch_size,
                bit_exact=bit_exact, pair_batches=[batches[bi] for bi in sh_b],
            )
            for si, sh_b in enumerate(b_shards)
        ]
        for fut in futs:
            enc_map.update(fut.result())
    return enc_map


def _collect_needed_mol_cond_pairs(
    ok_rows: np.ndarray,
    seg: np.ndarray,
    s_mol: np.ndarray,
    row_cid: np.ndarray,
    c0: int,
    spec_of: list[np.ndarray],
    used_masks: list[np.ndarray],
    spec_cond_ids: np.ndarray,
) -> list[tuple[int, int]]:
    """Collect deduplicated `(local_graph_idx, cond_id)` pairs needed for all molecules in a chunk."""
    needed: set[tuple[int, int]] = set()
    for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
        rr = ok_rows[lo:hi]
        mi = int(s_mol[rr[0]])
        sp_idx = spec_of[mi]
        if len(sp_idx) == 0:
            continue
        use = used_masks[mi]
        if not use.any():
            continue
        cids_mol = np.unique(spec_cond_ids[sp_idx[use]]).tolist()
        lcs = (row_cid[rr] - c0).tolist()
        for cid_cond in cids_mol:
            for lc in lcs:
                needed.add((int(lc), int(cid_cond)))
    return list(needed)


def _score_conditioned_chunk(
    ok_rows: np.ndarray,
    seg: np.ndarray,
    s_mol: np.ndarray,
    row_cid: np.ndarray,
    c0: int,
    graphs: list[dict[str, Any] | None],
    enc_cond_map: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    spec_of: list[np.ndarray],
    used_masks: list[np.ndarray],
    spec_cond_ids: np.ndarray,
    w_all: np.ndarray,
    pt: torch.Tensor,
    pm: torch.Tensor,
    pw: torch.Tensor,
    pg: torch.Tensor,
    d_int: int,
    alpha: float,
    gamma: float,
    capped: bool,
    primary_dev: torch.device,
    scores_out: dict[str, np.ndarray],
    lse_tau: float | None = None,
) -> None:
    """Score all molecules in a chunk when Graphormer is conditioned on `(adduct, CE, instrument)`."""
    out_keys = (
        ("flare_score", "score"),
        ("flare_maxsim", "maxsim"),
        ("flare_p2a", "p2a"),
        ("flare_a2p", "a2p"),
        ("flare_global", "global"),
    )
    with torch.autocast(device_type=primary_dev.type, enabled=False):
        for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
            rr = ok_rows[lo:hi]
            mi = int(s_mol[rr[0]])
            sp_idx = spec_of[mi]
            if len(sp_idx) == 0:
                continue
            use = used_masks[mi]
            if not use.any():
                continue
            sp_u = sp_idx[use]
            w_u = w_all[sp_u]
            n_u = len(sp_u)
            lcs = (row_cid[rr] - c0).tolist()
            k_r = len(lcs)
            max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
            sp_cids = spec_cond_ids[sp_u]

            mats = {res_k: np.empty((n_u, k_r), dtype=np.float32) for _, res_k in out_keys}
            # Group spectra of molecule `mi` by unique condition ID (usually 1-2 groups per molecule)
            for cid_cond in np.unique(sp_cids).tolist():
                pos_in_u = np.flatnonzero(sp_cids == cid_cond)
                sp_g = sp_u[pos_in_u]
                a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                a_g = torch.zeros((k_r, d_int), dtype=torch.float32)
                for j, lc in enumerate(lcs):
                    t_a, g_a = enc_cond_map[(int(lc), int(cid_cond))]
                    na = int(t_a.shape[0])
                    a_t[j, :na] = t_a.float()
                    a_m[j, :na] = True
                    a_g[j] = g_a
                pm_g = pm[sp_g]
                col_any = pm_g.any(dim=0)
                last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                res = score_candidates(
                    pt[sp_g, :last_p].to(primary_dev),
                    pm_g[:, :last_p].to(primary_dev),
                    pw[sp_g, :last_p].to(primary_dev),
                    pg[sp_g].to(primary_dev),
                    a_t.to(primary_dev),
                    a_m.to(primary_dev),
                    a_g.to(primary_dev),
                    alpha=alpha,
                    gamma=gamma,
                )
                for _, res_k in out_keys:
                    mats[res_k][pos_in_u] = res[res_k].detach().cpu().numpy().astype(np.float32)

            for out_k, res_k in out_keys:
                if lse_tau is not None:
                    pooled = contrastive.weighted_lse(mats[res_k], w_u, float(lse_tau))
                else:
                    pooled = contrastive.weighted_mean(mats[res_k], w_u, capped=capped)
                pooled = np.where(np.isfinite(pooled), pooled, np.nan)
                scores_out[out_k][rr] = pooled


def _encode_molecules_sharded(
    models: list[FlareMaxSimModel],
    use_devices: list[str],
    graphs: list[dict[str, Any] | None],
    valid_sorted: list[int],
    batch_size: int,
    *,
    bit_exact: bool | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Encode length-sorted graphs across 1 or more device-pinned model replicas.

    Shards WHOLE micro-batches across GPUs (LPT-balanced by `B * max_N^2`) so every batch has identical
    `(molecules, max_N)` on 1 vs N GPUs (`0.0` bit-exact multi-GPU parity!).
    """
    from pipeline.multi_gpu import balanced_shards

    if not valid_sorted:
        return {}
    batches = [valid_sorted[bi : bi + batch_size] for bi in range(0, len(valid_sorted), batch_size)]
    if len(models) == 1 or len(batches) == 1:
        return _encode_molecules_on_model(
            models[0], torch.device(use_devices[0]), graphs, valid_sorted, batch_size,
            bit_exact=bit_exact, index_batches=batches,
        )
    weights = [float(len(b)) * float(max(int(graphs[i]["num_atoms"]) for i in b) ** 2) for b in batches]
    b_shards = balanced_shards(len(batches), len(models), weights=weights)
    enc_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with ThreadPoolExecutor(max_workers=len(b_shards)) as ex:
        futs = [
            ex.submit(
                _encode_molecules_on_model,
                models[si], torch.device(use_devices[si]), graphs, [], batch_size,
                bit_exact=bit_exact, index_batches=[batches[bi] for bi in sh_b],
            )
            for si, sh_b in enumerate(b_shards)
        ]
        for fut in futs:
            enc_map.update(fut.result())
    return enc_map


def _resolve_flare_cache_ctx(
    *,
    ckpt_sha: str,
    spectra_path: str | Path | None,
    spectra_sha256: str | None,
    molecules: list[str] | None,
    flare_mode: str,
    adduct_weights_table: str | dict | None,
    pooling: str,
    cache_dir: str | Path | bool | None,
    shared_cache_dirs: list[str | Path] | tuple[str | Path, ...] | None,
    strip_stereo: bool = False,
    instrument_override: str | None = None,
    lse_tau: float | None = None,
    extra_cache_sig: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve FLARE disk score cache context (`meta`, `key`, `write_dir`, `read_dirs`), or `None` when inactive."""
    from pipeline.flare import cache as flare_cache

    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return None
    write_root = flare_cache.resolve_cache_dir(cache_dir)
    shared_roots = (
        [Path(d) for d in shared_cache_dirs]
        if shared_cache_dirs is not None
        else flare_cache.default_shared_cache_dirs(cache_dir)
    )
    if write_root is None and not shared_roots:
        return None
    if molecules is None:
        return None
    spec_sha = str(spectra_sha256) if spectra_sha256 else (file_sha256(spectra_path) if spectra_path is not None else None)
    if not spec_sha:
        return None

    extra_sig: dict[str, Any] = {
        **(extra_cache_sig or {}),
        "pooling": str(pooling),
        "instrument_override": None if instrument_override is None else str(instrument_override),
    }
    extra_sig.pop("strip_stereo", None)
    if bool(strip_stereo):
        extra_sig["strip_stereo"] = True
    extra_sig.pop("lse_tau", None)
    extra_sig.pop("unknown_adduct_weight", None)
    if lse_tau is not None:
        extra_sig["lse_tau"] = round(float(lse_tau), 8)
        extra_sig["unknown_adduct_weight"] = round(float(contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT), 8)
    meta = flare_cache.build_meta(
        checkpoint_sha256=ckpt_sha,
        spectra_sha256=spec_sha,
        flare_mode=flare_mode,
        adduct_weights=adduct_weights_table,
        extra_sig=extra_sig,
    )
    key = flare_cache.cache_key(meta)
    write_dir = (write_root / key) if write_root is not None else None
    read_dirs: list[Path] = []
    if write_dir is not None:
        read_dirs.append(write_dir)
    for sd in shared_roots:
        read_dirs.append(Path(sd) / key)
    return {"meta": meta, "key": key, "write_dir": write_dir, "read_dirs": read_dirs}


def _build_cache_hit_result(
    *,
    ckpt_path: Path,
    ckpt_sha: str,
    n_short: int,
    n_uniq_smis: int,
    active_key: str,
    cached_vals: np.ndarray,
    pooling: str,
    lse_tau: float | None = None,
    adduct_weights_table: str | dict | None,
    cctx: dict[str, Any],
    t0: float,
    log,
) -> dict[str, Any]:
    scores_out = {
        "flare_score": np.full(n_short, np.nan, dtype=np.float64),
        "flare_maxsim": np.full(n_short, np.nan, dtype=np.float64),
        "flare_p2a": np.full(n_short, np.nan, dtype=np.float64),
        "flare_a2p": np.full(n_short, np.nan, dtype=np.float64),
        "flare_global": np.full(n_short, np.nan, dtype=np.float64),
    }
    scores_out[active_key] = cached_vals.astype(np.float64, copy=True)
    simulable = np.isfinite(cached_vals)
    n_fin = int(simulable.sum())
    total_s = round(time.monotonic() - t0, 2)
    info = {
        "source": "cache",
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_name": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "pooling": pooling,
        **({"lse_tau": float(lse_tau)} if lse_tau is not None else {}),
        "adduct_weights": adduct_weights_table if isinstance(adduct_weights_table, str) else ("custom" if adduct_weights_table else "legacy"),
        "cache": {
            "key": cctx["key"],
            "hits": n_short,
            "misses": 0,
            "written": 0,
            "dir": None if cctx["write_dir"] is None else str(cctx["write_dir"]),
        },
        "counts": {
            "shortlist_rows": n_short,
            "unique_smiles": n_uniq_smis,
            "spectra_encoded": 0,
            "spectra_finite": 0,
            "spectra_nonfinite": 0,
            "rows_scored": n_fin,
            "rows_unsimulable": int(n_short - n_fin),
            "rows_missing_score": int(n_short - n_fin),
        },
        "timing_s": {"load": 0.0, "embed_spectra": 0.0, "featurize": 0.0, "embed_molecules": 0.0, "score": 0.0},
        "seconds": total_s,
    }
    log(f"  FLARE {ckpt_path.name}: 100% cache hit ({n_short:,} rows, key={cctx['key']}) in {total_s} s")
    return {**scores_out, "simulable": simulable, "info": info}


@torch.no_grad()
def _score_shortlist_compute(
    ckpt_path: Path,
    ckpt_sha: str,
    mol: np.ndarray,
    short: np.ndarray,
    smis_list: list[str],
    spectra: dict[str, Any],
    n_molecules: int,
    *,
    adduct_weights_table: str | dict | None = None,
    pooling: str = WEIGHTED_MEAN,
    lse_tau: float | None = None,
    flare_mode: str = DEFAULT_FLARE_MODE,
    strip_stereo: bool = False,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    spec_batch_size: int = SPECTRUM_BATCH,
    mol_batch_size: int = MOLECULE_BATCH,
    chunk_smis: int = SMILES_CHUNK,
    instrument_override: str | None = None,
    model_cache: dict[str, Any] | None = None,
    log=print,
) -> dict[str, Any]:
    """Core PyTorch shortlist scorer for one FLARE checkpoint (no cache I/O)."""
    t0 = time.monotonic()
    capped = check_pooling(pooling) == CAPPED
    inst_ov = _validate_instrument_override(instrument_override)
    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    s_mol = np.asarray(mol, dtype=np.int64)[short] if n_short else np.zeros(0, dtype=np.int64)

    devices = resolve_devices(device)
    primary_dev = torch.device(devices[0])
    is_cuda = primary_dev.type == "cuda"
    n_procs = int(processes or contrastive.cpus())
    n_threads = int(threads) if threads is not None else min(16, contrastive.cpus())

    if not is_cuda:
        torch.set_num_threads(n_threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    scores_out = {
        "flare_score": np.full(n_short, np.nan, dtype=np.float64),
        "flare_maxsim": np.full(n_short, np.nan, dtype=np.float64),
        "flare_p2a": np.full(n_short, np.nan, dtype=np.float64),
        "flare_a2p": np.full(n_short, np.nan, dtype=np.float64),
        "flare_global": np.full(n_short, np.nan, dtype=np.float64),
    }
    simulable = np.zeros(n_short, dtype=bool)
    timing = {"load": 0.0, "embed_spectra": 0.0, "featurize": 0.0, "embed_molecules": 0.0, "score": 0.0}

    # Shortlist-active molecules & their spectra
    active_mols = set(int(x) for x in np.unique(s_mol).tolist()) if n_short else set()
    smol_all = np.asarray(spectra["mol"], dtype=np.int64)
    keep_spec_idx = np.array([i for i, m in enumerate(smol_all.tolist()) if m in active_mols], dtype=np.int64)
    n_spec = int(len(keep_spec_idx))

    # Build unique SMILES table for shortlisted rows
    uniq_smis = sorted(set(smis_list)) if n_short else []
    smi_to_cid = {s: i for i, s in enumerate(uniq_smis)}
    row_cid = np.fromiter((smi_to_cid[s] for s in smis_list), dtype=np.int64, count=n_short) if n_short else np.zeros(0, dtype=np.int64)
    n_uniq_smis = len(uniq_smis)

    models: list[FlareMaxSimModel] = []
    loaded_devices: list[str] = []
    primary_model: FlareMaxSimModel | None = None
    m: FlareMaxSimModel | None = None
    so: dict[str, torch.Tensor] | None = None
    res: dict[str, torch.Tensor] | None = None
    rec: dict[str, Any] = {}
    scalars: dict[str, float] = {}
    gpu_names = [torch.cuda.get_device_name(torch.device(d)) for d in devices if d.startswith("cuda")]

    try:
        t_load = time.monotonic()
        # Load model on primary device (and replicas on additional GPUs only when worth sharding)
        use_devices = devices if (len(devices) > 1 and n_spec > 0 and n_uniq_smis >= mol_batch_size * 2) else [devices[0]]
        ck_key = ("flare_model", str(ckpt_path.resolve()))
        cached_pair = model_cache.get(ck_key) if model_cache is not None else None
        for di, d_str in enumerate(use_devices):
            if d_str not in loaded_devices:
                loaded_devices.append(d_str)
            if di == 0 and cached_pair is not None:
                m, rec = cached_pair[0].to(d_str), cached_pair[1]
            else:
                m, rec = FlareMaxSimModel.load(ckpt_path, device=d_str)
                m.configure_fast_path(
                    sparse_front_end=True,
                    ff_fourier_bf16=False,
                    use_sdpa=True,
                    compile_dreams=False,
                    compile_graphormer=False,
                )
            models.append(m)
        m = None
        timing["load"] = round(time.monotonic() - t_load, 2)
        primary_model = models[0]
        eff_strip_stereo = bool(primary_model.strip_stereo) or bool(strip_stereo)
        ckpt_inst_vocab = int(primary_model.instrument_vocab_size)
        ckpt_use_sim_inst = bool(primary_model.use_simulated_inst_token)
        scalars = primary_model.scorer.scalar_values()
        alpha = float(scalars["alpha"])
        gamma = float(scalars["gamma"])
        itf = str(rec.get("intensity_transform", "linear"))
        d_int = int(primary_model.spec_encoder.d_int)

        where = f"{', '.join(use_devices)} ({', '.join(gpu_names[:len(use_devices)])})" if is_cuda else f"cpu ({n_threads} threads)"
        extra_tags = []
        if eff_strip_stereo:
            extra_tags.append("strip_stereo=True")
        if inst_ov is not None:
            extra_tags.append(f"inst_override={inst_ov}")
        tag_str = (", " + ", ".join(extra_tags)) if extra_tags else ""
        log(
            f"  FLARE {ckpt_path.name} (SHA-256 {ckpt_sha[:12]}..., alpha={alpha:.4f}, gamma={gamma:.4f}{tag_str}): "
            f"loaded in {timing['load']} s on {where}; {n_short:,} shortlisted rows, {n_uniq_smis:,} unique SMILES, {n_spec:,} spectra"
        )

        spec_finite_count = 0
        spec_nonfinite_count = 0
        if n_short > 0 and n_spec > 0:
            # 1. Encode active query spectra once on primary device (fp32, autocast off)
            t_sp = time.monotonic()
            all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = contrastive.query_inputs(spectra)
            mzs = [all_mzs[i] for i in keep_spec_idx]
            its = [all_its[i] for i in keep_spec_idx]
            precs = [all_precs[i] for i in keep_spec_idx]
            adducts = [all_adducts[i] for i in keep_spec_idx]
            insts = apply_instrument_override([all_insts[i] for i in keep_spec_idx], inst_ov)
            energies = [all_energies[i] for i in keep_spec_idx]
            smol = smol_all[keep_spec_idx]
            has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
            eff_default_aw = (
                contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT
                if lse_tau is not None
                else contrastive.DEFAULT_ADDUCT_WEIGHT
            )
            w_all = contrastive.adduct_weights(adducts, adduct_weights_table, default=eff_default_aw)

            parts: list[dict[str, torch.Tensor]] = []
            with amp_context(primary_dev):
                for i in range(0, n_spec, spec_batch_size):
                    sl = slice(i, i + spec_batch_size)
                    qb = query_batch(
                        mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl],
                        intensity_transform=itf,
                    )
                    so = primary_model.encode_spectra(_move_spec_batch(qb, primary_dev))
                    parts.append({k: v.detach().cpu() for k, v in so.items()})
                    so = None
            if is_cuda:
                torch.cuda.synchronize(primary_dev)
            timing["embed_spectra"] = round(time.monotonic() - t_sp, 2)

            max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
            pt = torch.zeros((n_spec, max_p, d_int), dtype=torch.float32)
            pm = torch.zeros((n_spec, max_p), dtype=torch.bool)
            pw = torch.zeros((n_spec, max_p), dtype=torch.float32)
            pg = torch.zeros((n_spec, d_int), dtype=torch.float32)
            cur = 0
            for p in parts:
                b, np_c, _ = p["peak_tokens"].shape
                pt[cur : cur + b, :np_c] = p["peak_tokens"]
                pm[cur : cur + b, :np_c] = p["peak_mask"]
                pw[cur : cur + b, :np_c] = p["peak_weights"]
                pg[cur : cur + b] = p["global_vec"]
                cur += b

            finite_t = (
                torch.isfinite(pg).all(dim=1)
                & torch.isfinite(pt).all(dim=(1, 2))
                & torch.isfinite(pw).all(dim=1)
            )
            finite = finite_t.numpy()
            spec_finite_count = int(finite.sum())
            spec_nonfinite_count = int((~finite).sum())

            order_s = np.argsort(smol, kind="stable")
            per_s = np.bincount(smol, minlength=n_molecules)
            first_s = np.r_[0, np.cumsum(per_s)]
            spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_molecules)]
            used_masks = [contrastive.used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]

            spec_cond_ids, u_adduct, u_inst, u_energy = _build_spectrum_conditions(adducts, insts, energies)

            # 2. Chunked SMILES featurization -> molecule encoding -> per-molecule MaxSim + adduct pooling
            by_cid = np.argsort(row_cid, kind="stable")
            cid_bounds = np.searchsorted(row_cid[by_cid], np.arange(n_uniq_smis + 1))
            is_mol_cond = bool(primary_model.is_molecule_conditioned)

            for c0 in range(0, n_uniq_smis, chunk_smis):
                c1 = min(c0 + chunk_smis, n_uniq_smis)
                t_f = time.monotonic()
                graphs = featurize_unique_smiles(
                    uniq_smis[c0:c1],
                    processes=n_procs,
                    **({"strip_stereo": True} if eff_strip_stereo else {}),
                )
                timing["featurize"] += time.monotonic() - t_f

                valid_local = [i for i, g in enumerate(graphs) if g is not None]
                valid_set = set(valid_local)
                valid_sorted = sorted(valid_local, key=lambda i: int(graphs[i]["num_atoms"]))

                rows_chunk = by_cid[cid_bounds[c0] : cid_bounds[c1]]
                rows_chunk = rows_chunk[np.argsort(s_mol[rows_chunk], kind="stable")]
                local_cids = row_cid[rows_chunk] - c0
                is_ok_row = np.fromiter((int(lc) in valid_set for lc in local_cids), dtype=bool, count=len(local_cids))
                simulable[rows_chunk] = is_ok_row
                ok_rows = rows_chunk[is_ok_row]
                if len(ok_rows) == 0:
                    continue

                seg = np.flatnonzero(np.r_[True, s_mol[ok_rows][1:] != s_mol[ok_rows][:-1]])
                if is_mol_cond:
                    t_m = time.monotonic()
                    pairs_needed = _collect_needed_mol_cond_pairs(
                        ok_rows, seg, s_mol, row_cid, c0, spec_of, used_masks, spec_cond_ids
                    )
                    pairs_sorted = sorted(pairs_needed, key=lambda pair: int(graphs[pair[0]]["num_atoms"]))
                    enc_cond_map = _encode_conditioned_molecules_sharded(
                        models, use_devices, graphs, pairs_sorted, u_adduct, u_inst, u_energy, mol_batch_size
                    )
                    if is_cuda:
                        for d_i in use_devices:
                            torch.cuda.synchronize(torch.device(d_i))
                    timing["embed_molecules"] += time.monotonic() - t_m

                    t_sc = time.monotonic()
                    _score_conditioned_chunk(
                        ok_rows, seg, s_mol, row_cid, c0, graphs, enc_cond_map,
                        spec_of, used_masks, spec_cond_ids, w_all,
                        pt, pm, pw, pg, d_int, alpha, gamma, capped, primary_dev, scores_out,
                        lse_tau=lse_tau,
                    )
                    if is_cuda:
                        torch.cuda.synchronize(primary_dev)
                    timing["score"] += time.monotonic() - t_sc
                    continue

                t_m = time.monotonic()
                atom_toks: list[torch.Tensor | None] = [None] * (c1 - c0)
                mol_globs = torch.zeros((c1 - c0, d_int), dtype=torch.float32)
                enc_map = _encode_molecules_sharded(models, use_devices, graphs, valid_sorted, mol_batch_size)
                for loc_i, (at_i, gv_i) in enc_map.items():
                    atom_toks[loc_i] = at_i
                    mol_globs[loc_i] = gv_i
                if is_cuda:
                    for d_i in use_devices:
                        torch.cuda.synchronize(torch.device(d_i))
                timing["embed_molecules"] += time.monotonic() - t_m

                t_sc = time.monotonic()
                with torch.autocast(device_type=primary_dev.type, enabled=False):
                    for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
                        rr = ok_rows[lo:hi]
                        mi = int(s_mol[rr[0]])
                        sp_idx = spec_of[mi]
                        if len(sp_idx) == 0:
                            continue
                        use = used_masks[mi]
                        if not use.any():
                            continue
                        sp_u = sp_idx[use]
                        w_u = w_all[sp_u]

                        lcs = (row_cid[rr] - c0).tolist()
                        max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                        k_r = len(lcs)
                        a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                        a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                        for j, lc in enumerate(lcs):
                            t_a = atom_toks[lc]
                            assert t_a is not None
                            na = int(t_a.shape[0])
                            a_t[j, :na] = t_a.float()
                            a_m[j, :na] = True
                        a_g = mol_globs[lcs]

                        pm_u = pm[sp_u]
                        col_any = pm_u.any(dim=0)
                        last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                        res = score_candidates(
                            pt[sp_u, :last_p].to(primary_dev),
                            pm_u[:, :last_p].to(primary_dev),
                            pw[sp_u, :last_p].to(primary_dev),
                            pg[sp_u].to(primary_dev),
                            a_t.to(primary_dev),
                            a_m.to(primary_dev),
                            a_g.to(primary_dev),
                            alpha=alpha,
                            gamma=gamma,
                        )
                        for out_k, res_k in (
                            ("flare_score", "score"),
                            ("flare_maxsim", "maxsim"),
                            ("flare_p2a", "p2a"),
                            ("flare_a2p", "a2p"),
                            ("flare_global", "global"),
                        ):
                            mat = res[res_k].detach().cpu().numpy().astype(np.float32)
                            if lse_tau is not None:
                                pooled = contrastive.weighted_lse(mat, w_u, float(lse_tau))
                            else:
                                pooled = contrastive.weighted_mean(mat, w_u, capped=capped)
                            # Guard against any unexpected non-finite value
                            pooled = np.where(np.isfinite(pooled), pooled, np.nan)
                            scores_out[out_k][rr] = pooled
                        res = None
                if is_cuda:
                    torch.cuda.synchronize(primary_dev)
                timing["score"] += time.monotonic() - t_sc
    finally:
        if model_cache is not None and primary_model is not None:
            model_cache[("flare_model", str(ckpt_path.resolve()))] = (primary_model.to("cpu") if is_cuda else primary_model, rec)
        primary_model = None
        m = None
        so = None
        res = None
        models.clear()
        if is_cuda and loaded_devices:
            _empty_cuda_cache(loaded_devices)

    timing = {k: round(float(v), 2) for k, v in timing.items()}
    total_s = round(time.monotonic() - t0, 2)
    active_key = "flare_score" if flare_mode == "combined" else "flare_maxsim"
    n_finite_rows = int(np.isfinite(scores_out[active_key]).sum())
    n_unsim_rows = int((~simulable).sum()) if (n_short > 0 and n_spec > 0) else 0
    info = {
        "source": "computed",
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_name": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "intensity_transform": str(rec.get("intensity_transform", "linear")),
        "strip_stereo": eff_strip_stereo,
        "instrument_override": inst_ov,
        "instrument_vocab_size": ckpt_inst_vocab,
        "use_simulated_inst_token": ckpt_use_sim_inst,
        "scalars": scalars,
        "devices": devices,
        "gpu_names": gpu_names,
        "precision": precision_label(primary_dev, cpu_threads=n_threads),
        "pooling": pooling,
        **({"lse_tau": float(lse_tau)} if lse_tau is not None else {}),
        "adduct_weights": adduct_weights_table if isinstance(adduct_weights_table, str) else ("custom" if adduct_weights_table else "legacy"),
        "counts": {
            "shortlist_rows": n_short,
            "unique_smiles": n_uniq_smis,
            "spectra_encoded": n_spec,
            "spectra_finite": spec_finite_count,
            "spectra_nonfinite": spec_nonfinite_count,
            "rows_scored": n_finite_rows,
            "rows_unsimulable": n_unsim_rows,
            "rows_missing_score": int(n_short - n_finite_rows),
        },
        "timing_s": timing,
        "seconds": total_s,
    }
    log(
        f"  FLARE: scored {n_finite_rows:,}/{n_short:,} shortlisted rows ({n_unsim_rows:,} unsimulable) in {total_s} s "
        f"(spectra {timing['embed_spectra']} s, featurize {timing['featurize']} s, mols {timing['embed_molecules']} s, maxsim {timing['score']} s)"
    )
    return {**scores_out, "simulable": simulable, "info": info}


def _safe_append_flare_cache(
    write_dir: Path | None,
    meta: dict[str, Any],
    mol_ids: list[str],
    smis: list[str],
    vals: np.ndarray,
    log,
) -> int:
    if write_dir is None or len(mol_ids) == 0:
        return 0
    from pipeline.flare import cache as flare_cache

    try:
        part = flare_cache.append_cached(write_dir, meta, mol_ids, smis, vals, log=log)
        return len(set(zip(mol_ids, smis))) if part is not None else 0
    except flare_cache.ReadOnlyInputsError:
        raise
    except OSError as exc:
        log(f"  FLARE cache: write to {write_dir} failed ({type(exc).__name__}): continuing")
        return 0


@torch.no_grad()
def score_shortlist(
    checkpoint: str | Path,
    mol: np.ndarray,
    short: np.ndarray,
    short_smiles: list[str] | np.ndarray,
    spectra: dict[str, Any],
    n_molecules: int,
    *,
    adduct_weights_table: str | dict | None = None,
    pooling: str = WEIGHTED_MEAN,
    lse_tau: float | None = None,
    flare_mode: str = DEFAULT_FLARE_MODE,
    strip_stereo: bool = False,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    spec_batch_size: int = SPECTRUM_BATCH,
    mol_batch_size: int = MOLECULE_BATCH,
    chunk_smis: int = SMILES_CHUNK,
    molecules: list[str] | None = None,
    spectra_path: str | Path | None = None,
    spectra_sha256: str | None = None,
    cache_dir: str | Path | bool | None = False,
    shared_cache_dirs: list[str | Path] | tuple[str | Path, ...] | None = None,
    instrument_override: str | None = None,
    extra_cache_sig: dict[str, Any] | None = None,
    model_cache: dict[str, Any] | None = None,
    log=print,
) -> dict[str, Any]:
    """Score shortlisted `(molecule, candidate SMILES)` rows with a FLARE checkpoint, with optional SHA-256 disk score cache.

    Parameters
    ----------
    checkpoint : path to `FlareMaxSimModel` `.pt` file (`weights_only=True, strict=True`).
    mol : `(n_all,)` int64 molecule code per row (`0 .. n_molecules - 1`).
    short : `(n_short,)` int64 shortlisted row indices into `mol`.
    short_smiles : `(n_short,)` SMILES strings aligned with `short`.
    spectra : `stage.read_spectra(..., ranker_columns=True)` dict for all molecules.
    n_molecules : total number of molecules.
    adduct_weights_table : preset name or dict for `contrastive.resolve_adduct_weights`.
    pooling : `'weighted-mean'` or `'capped'` (`scorers.POOLINGS`).
    flare_mode : `'combined'` or `'maxsim'` (determines which score column is cached/restored).
    strip_stereo : strip SMILES stereochemistry before featurization (automatically enabled if
        the checkpoint's metadata declares `strip_stereo=True`).
    cache_dir : `False`/`'off'`/`'none'` disables disk cache; `None` defaults to `OUT/flare/cache` locally
        (auto-disabled on Kaggle or when `PIPELINE_LOCAL_SIMULATIONS=off`); a path enables caching at that root.

    Notes
    -----
    When disk caching is active, each cache bucket stores only the active score column (`flare_score` for
    `flare_mode='combined'`, `flare_maxsim` for `flare_mode='maxsim'`); on cached rows, the other four
    secondary output keys (`flare_score`/`flare_maxsim`, `flare_p2a`, `flare_a2p`, `flare_global`) remain `NaN`.
    """
    t0 = time.monotonic()
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{ckpt_path}: FLARE checkpoint does not exist")
    check_pooling(pooling)
    if flare_mode not in FLARE_MODES:
        raise ValueError(f"flare_mode {flare_mode!r}: one of {FLARE_MODES}")
    inst_ov = _validate_instrument_override(instrument_override)
    ckpt_sha = file_sha256(ckpt_path)

    short_arr = np.asarray(short, dtype=np.int64)
    n_short = int(len(short_arr))
    smis_list = ["" if s is None else str(s) for s in short_smiles]
    if len(smis_list) != n_short:
        raise ValueError(f"short_smiles length {len(smis_list)} != len(short) {n_short}")

    cctx = _resolve_flare_cache_ctx(
        ckpt_sha=ckpt_sha,
        spectra_path=spectra_path,
        spectra_sha256=spectra_sha256,
        molecules=molecules,
        flare_mode=flare_mode,
        adduct_weights_table=adduct_weights_table,
        pooling=pooling,
        cache_dir=cache_dir,
        shared_cache_dirs=shared_cache_dirs,
        strip_stereo=bool(strip_stereo),
        instrument_override=inst_ov,
        lse_tau=lse_tau,
        extra_cache_sig=extra_cache_sig,
    )
    if cctx is None or n_short == 0:
        return _score_shortlist_compute(
            ckpt_path, ckpt_sha, mol, short_arr, smis_list, spectra, n_molecules,
            adduct_weights_table=adduct_weights_table, pooling=pooling, lse_tau=lse_tau, flare_mode=flare_mode,
            strip_stereo=bool(strip_stereo),
            device=device, threads=threads, processes=processes,
            spec_batch_size=spec_batch_size, mol_batch_size=mol_batch_size, chunk_smis=chunk_smis,
            instrument_override=inst_ov, model_cache=model_cache, log=log,
        )

    from pipeline.flare import cache as flare_cache

    assert molecules is not None
    active_key = "flare_score" if flare_mode == "combined" else "flare_maxsim"
    s_mol = np.asarray(mol, dtype=np.int64)[short_arr]
    row_mol_ids = [molecules[int(m)] for m in s_mol.tolist()]
    n_uniq_smis = len(set(smis_list))

    cached_vals, hit_mask = flare_cache.read_cached(
        cctx["read_dirs"], row_mol_ids, smis_list, expected_meta=cctx["meta"], log=log,
    )
    n_hits = int(hit_mask.sum())
    n_miss = int(n_short - n_hits)
    if n_miss == 0:
        return _build_cache_hit_result(
            ckpt_path=ckpt_path, ckpt_sha=ckpt_sha, n_short=n_short, n_uniq_smis=n_uniq_smis,
            active_key=active_key, cached_vals=cached_vals, pooling=pooling, lse_tau=lse_tau,
            adduct_weights_table=adduct_weights_table, cctx=cctx, t0=t0, log=log,
        )

    miss_idx = np.flatnonzero(~hit_mask)
    miss_smis = [smis_list[i] for i in miss_idx]
    miss_mol_ids = [row_mol_ids[i] for i in miss_idx]
    sub = _score_shortlist_compute(
        ckpt_path, ckpt_sha, mol, short_arr[miss_idx], miss_smis, spectra, n_molecules,
        adduct_weights_table=adduct_weights_table, pooling=pooling, lse_tau=lse_tau, flare_mode=flare_mode,
        strip_stereo=bool(strip_stereo),
        device=device, threads=threads, processes=processes,
        spec_batch_size=spec_batch_size, mol_batch_size=mol_batch_size, chunk_smis=chunk_smis,
        instrument_override=inst_ov, model_cache=model_cache, log=log,
    )
    written = _safe_append_flare_cache(cctx["write_dir"], cctx["meta"], miss_mol_ids, miss_smis, sub[active_key], log)

    if n_hits == 0:
        info = {
            **sub["info"],
            "cache": {
                "key": cctx["key"],
                "hits": 0,
                "misses": n_miss,
                "written": written,
                "dir": None if cctx["write_dir"] is None else str(cctx["write_dir"]),
            },
        }
        return {**sub, "info": info}

    scores_out = {
        k: np.full(n_short, np.nan, dtype=np.float64)
        for k in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global")
    }
    scores_out[active_key][hit_mask] = cached_vals[hit_mask]
    for k in scores_out:
        scores_out[k][miss_idx] = sub[k]
    simulable = np.zeros(n_short, dtype=bool)
    simulable[hit_mask] = np.isfinite(cached_vals[hit_mask])
    simulable[miss_idx] = sub["simulable"]
    n_fin = int(np.isfinite(scores_out[active_key]).sum())
    total_s = round(time.monotonic() - t0, 2)
    info = {
        **sub["info"],
        "source": "cache+computed",
        "cache": {
            "key": cctx["key"],
            "hits": n_hits,
            "misses": n_miss,
            "written": written,
            "dir": None if cctx["write_dir"] is None else str(cctx["write_dir"]),
        },
        "counts": {
            **sub["info"]["counts"],
            "shortlist_rows": n_short,
            "unique_smiles": n_uniq_smis,
            "rows_scored": n_fin,
            "rows_missing_score": int(n_short - n_fin),
        },
        "seconds": total_s,
    }
    log(
        f"  FLARE {ckpt_path.name}: partial cache hit ({n_hits:,} cached, {n_miss:,} computed, {written:,} written, "
        f"key={cctx['key']}) in {total_s} s"
    )
    return {**scores_out, "simulable": simulable, "info": info}


@torch.no_grad()
def score_shortlist_multi(
    checkpoints: list[str | Path] | tuple[str | Path, ...],
    mol: np.ndarray,
    short: np.ndarray,
    short_smiles: list[str] | np.ndarray,
    spectra: dict[str, Any],
    n_molecules: int,
    *,
    adduct_weights_tables: list[str | dict | None] | None = None,
    pooling: str = WEIGHTED_MEAN,
    lse_taus: list[float | None] | None = None,
    flare_mode: str = DEFAULT_FLARE_MODE,
    strip_stereo: bool = False,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    spec_batch_size: int = SPECTRUM_BATCH,
    mol_batch_size: int = MOLECULE_BATCH,
    chunk_smis: int = SMILES_CHUNK,
    molecules: list[str] | None = None,
    spectra_path: str | Path | None = None,
    spectra_sha256: str | None = None,
    cache_dir: str | Path | bool | None = False,
    shared_cache_dirs: list[str | Path] | tuple[str | Path, ...] | None = None,
    instrument_override: str | None = None,
    extra_cache_sig: dict[str, Any] | None = None,
    model_cache: dict[str, Any] | None = None,
    log=print,
) -> list[dict[str, Any]]:
    """Score shortlisted `(molecule, candidate SMILES)` rows with 1+ FLARE checkpoints in ONE shared SMILES featurization pass.

    When `len(checkpoints) == 1`, delegates directly to `score_shortlist` for 100% bit-for-bit parity.
    When `len(checkpoints) >= 2`, checks each checkpoint's disk score cache first, skips fully cached checkpoints
    without loading PyTorch weights, and shares ONE CPU SMILES featurization pass per distinct effective
    `strip_stereo` setting across only the union of missed SMILES.

    Notes
    -----
    When disk caching is active, each cache bucket stores only the active score column (`flare_score` for
    `flare_mode='combined'`, `flare_maxsim` for `flare_mode='maxsim'`); on cached rows, the other four
    secondary output keys (`flare_score`/`flare_maxsim`, `flare_p2a`, `flare_a2p`, `flare_global`) remain `NaN`.
    """
    ckpts = [Path(c) for c in checkpoints]
    if not ckpts:
        raise ValueError("score_shortlist_multi requires at least one FLARE checkpoint")
    inst_ov = _validate_instrument_override(instrument_override)
    if flare_mode not in FLARE_MODES:
        raise ValueError(f"flare_mode {flare_mode!r}: one of {FLARE_MODES}")
    if adduct_weights_tables is None:
        aw_list: list[str | dict | None] = [None] * len(ckpts)
    else:
        aw_list = list(adduct_weights_tables)
        if len(aw_list) != len(ckpts):
            raise ValueError(f"adduct_weights_tables length {len(aw_list)} != len(checkpoints) {len(ckpts)}")
    if lse_taus is None:
        lt_list: list[float | None] = [None] * len(ckpts)
    else:
        lt_list = [None if v is None else float(v) for v in lse_taus]
        if len(lt_list) != len(ckpts):
            raise ValueError(f"lse_taus length {len(lt_list)} != len(checkpoints) {len(ckpts)}")
    if len(ckpts) == 1:
        return [
            score_shortlist(
                ckpts[0],
                mol,
                short,
                short_smiles,
                spectra,
                n_molecules,
                adduct_weights_table=aw_list[0],
                pooling=pooling,
                lse_tau=lt_list[0],
                flare_mode=flare_mode,
                strip_stereo=bool(strip_stereo),
                device=device,
                threads=threads,
                processes=processes,
                spec_batch_size=spec_batch_size,
                mol_batch_size=mol_batch_size,
                chunk_smis=chunk_smis,
                molecules=molecules,
                spectra_path=spectra_path,
                spectra_sha256=spectra_sha256,
                cache_dir=cache_dir,
                shared_cache_dirs=shared_cache_dirs,
                instrument_override=inst_ov,
                extra_cache_sig=extra_cache_sig,
                model_cache=model_cache,
                log=log,
            )
        ]

    t0 = time.monotonic()
    for p in ckpts:
        if not p.is_file():
            raise FileNotFoundError(f"{p}: FLARE checkpoint does not exist")
    capped = check_pooling(pooling) == CAPPED
    ckpt_shas = [file_sha256(p) for p in ckpts]
    active_key = "flare_score" if flare_mode == "combined" else "flare_maxsim"

    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    s_mol = np.asarray(mol, dtype=np.int64)[short] if n_short else np.zeros(0, dtype=np.int64)
    smis_list = ["" if s is None else str(s) for s in short_smiles]
    if len(smis_list) != n_short:
        raise ValueError(f"short_smiles length {len(smis_list)} != len(short) {n_short}")

    n_models = len(ckpts)
    n_all_uniq_smis = len(set(smis_list)) if n_short else 0

    # Per-checkpoint disk score cache lookup before touching PyTorch or RDKit (skip spectra hashing when caching is off)
    from pipeline.flare import cache as flare_cache

    cache_active = False
    if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        write_root = flare_cache.resolve_cache_dir(cache_dir)
        shared_roots = (
            [Path(d) for d in shared_cache_dirs]
            if shared_cache_dirs is not None
            else flare_cache.default_shared_cache_dirs(cache_dir)
        )
        cache_active = (write_root is not None or bool(shared_roots)) and (molecules is not None)

    spec_sha_resolved = (
        str(spectra_sha256)
        if spectra_sha256
        else (file_sha256(spectra_path) if (cache_active and spectra_path is not None) else None)
    )
    cctx_list: list[dict[str, Any] | None] = (
        [
            _resolve_flare_cache_ctx(
                ckpt_sha=ckpt_shas[mi],
                spectra_path=spectra_path,
                spectra_sha256=spec_sha_resolved,
                molecules=molecules,
                flare_mode=flare_mode,
                adduct_weights_table=aw_list[mi],
                pooling=pooling,
                cache_dir=cache_dir,
                shared_cache_dirs=shared_cache_dirs,
                strip_stereo=bool(strip_stereo),
                instrument_override=inst_ov,
                lse_tau=lt_list[mi],
                extra_cache_sig=extra_cache_sig,
            )
            for mi in range(n_models)
        ]
        if cache_active
        else [None] * n_models
    )

    scores_all = [
        {
            "flare_score": np.full(n_short, np.nan, dtype=np.float64),
            "flare_maxsim": np.full(n_short, np.nan, dtype=np.float64),
            "flare_p2a": np.full(n_short, np.nan, dtype=np.float64),
            "flare_a2p": np.full(n_short, np.nan, dtype=np.float64),
            "flare_global": np.full(n_short, np.nan, dtype=np.float64),
        }
        for _ in range(n_models)
    ]
    simulable_all = [np.zeros(n_short, dtype=bool) for _ in range(n_models)]
    hit_masks = [np.zeros(n_short, dtype=bool) for _ in range(n_models)]
    cached_results: list[dict[str, Any] | None] = [None] * n_models
    row_mol_ids = [molecules[int(m)] for m in s_mol.tolist()] if (molecules is not None and n_short > 0) else []

    if n_short > 0 and any(c is not None for c in cctx_list):
        from pipeline.flare import cache as flare_cache

        for mi in range(n_models):
            cctx = cctx_list[mi]
            if cctx is None:
                continue
            c_vals, h_mask = flare_cache.read_cached(
                cctx["read_dirs"], row_mol_ids, smis_list, expected_meta=cctx["meta"], log=log,
            )
            hit_masks[mi] = h_mask
            if h_mask.all():
                cached_results[mi] = _build_cache_hit_result(
                    ckpt_path=ckpts[mi], ckpt_sha=ckpt_shas[mi], n_short=n_short, n_uniq_smis=n_all_uniq_smis,
                    active_key=active_key, cached_vals=c_vals, pooling=pooling, lse_tau=lt_list[mi],
                    adduct_weights_table=aw_list[mi], cctx=cctx, t0=t0, log=log,
                )
            elif h_mask.any():
                scores_all[mi][active_key][h_mask] = c_vals[h_mask]
                simulable_all[mi][h_mask] = np.isfinite(c_vals[h_mask])

    active_models = [mi for mi in range(n_models) if cached_results[mi] is None]
    if not active_models:
        return [r for r in cached_results if r is not None]

    # If only 1 checkpoint has misses (all others 100% cached), delegate cleanly to single-model scorer!
    if len(active_models) == 1:
        mi = active_models[0]
        cached_results[mi] = score_shortlist(
            ckpts[mi], mol, short, smis_list, spectra, n_molecules,
            adduct_weights_table=aw_list[mi], pooling=pooling, lse_tau=lt_list[mi], flare_mode=flare_mode,
            strip_stereo=bool(strip_stereo),
            device=device, threads=threads, processes=processes,
            spec_batch_size=spec_batch_size, mol_batch_size=mol_batch_size, chunk_smis=chunk_smis,
            molecules=molecules, spectra_path=spectra_path, spectra_sha256=spec_sha_resolved,
            cache_dir=cache_dir, shared_cache_dirs=shared_cache_dirs,
            instrument_override=inst_ov, extra_cache_sig=extra_cache_sig, log=log,
        )
        return [r for r in cached_results if r is not None]

    devices = resolve_devices(device)
    primary_dev = torch.device(devices[0])
    is_cuda = primary_dev.type == "cuda"
    n_procs = int(processes or contrastive.cpus())
    n_threads = int(threads) if threads is not None else min(16, contrastive.cpus())

    if not is_cuda:
        torch.set_num_threads(n_threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    eff_strips = [False] * n_models
    ckpt_inst_vocabs = [0] * n_models
    ckpt_use_sim_insts = [False] * n_models
    timings = [{"load": 0.0, "embed_spectra": 0.0, "featurize": 0.0, "embed_molecules": 0.0, "score": 0.0} for _ in range(n_models)]
    miss_masks = {mi: (~hit_masks[mi]) for mi in active_models}
    union_miss_mask = np.zeros(n_short, dtype=bool)
    for mi in active_models:
        union_miss_mask |= miss_masks[mi]
    union_miss_rows = np.flatnonzero(union_miss_mask)

    active_mols = set(int(x) for x in np.unique(s_mol[union_miss_rows]).tolist()) if len(union_miss_rows) else set()
    smol_all = np.asarray(spectra["mol"], dtype=np.int64)
    keep_spec_idx = np.array([i for i, m in enumerate(smol_all.tolist()) if m in active_mols], dtype=np.int64)
    n_spec = int(len(keep_spec_idx))

    uniq_smis = sorted({smis_list[i] for i in union_miss_rows}) if len(union_miss_rows) else []
    smi_to_cid = {s: i for i, s in enumerate(uniq_smis)}
    row_cid = np.full(n_short, -1, dtype=np.int64)
    if len(union_miss_rows):
        row_cid[union_miss_rows] = np.fromiter(
            (smi_to_cid[smis_list[i]] for i in union_miss_rows), dtype=np.int64, count=len(union_miss_rows),
        )
    n_uniq_smis = len(uniq_smis)

    model_groups: dict[int, list[FlareMaxSimModel]] = {}
    loaded_devices: list[str] = []
    recs: dict[int, dict[str, Any]] = {}
    scalars_list: dict[int, dict[str, float]] = {}
    gpu_names = [torch.cuda.get_device_name(torch.device(d)) for d in devices if d.startswith("cuda")]

    spec_states: dict[int, dict[str, Any]] = {}
    spec_finite_counts = [0] * n_models
    spec_nonfinite_counts = [0] * n_models

    try:
        use_devices = devices if (len(devices) > 1 and n_spec > 0 and n_uniq_smis >= mol_batch_size * 2) else [devices[0]]
        for mi in active_models:
            ckpt_path, ckpt_sha = ckpts[mi], ckpt_shas[mi]
            t_load = time.monotonic()
            replicas: list[FlareMaxSimModel] = []
            rec: dict[str, Any] = {}
            ck_key = ("flare_model", str(ckpt_path.resolve()))
            cached_pair = model_cache.get(ck_key) if model_cache is not None else None
            for di, d_str in enumerate(use_devices):
                if d_str not in loaded_devices:
                    loaded_devices.append(d_str)
                if di == 0 and cached_pair is not None:
                    m, rec = cached_pair[0].to(d_str), cached_pair[1]
                else:
                    m, rec = FlareMaxSimModel.load(ckpt_path, device=d_str)
                    m.configure_fast_path(
                        sparse_front_end=True,
                        ff_fourier_bf16=False,
                        use_sdpa=True,
                        compile_dreams=False,
                        compile_graphormer=False,
                    )
                replicas.append(m)
            timings[mi]["load"] = round(time.monotonic() - t_load, 2)
            model_groups[mi] = replicas
            recs[mi] = rec
            eff_strips[mi] = bool(replicas[0].strip_stereo) or bool(strip_stereo)
            ckpt_inst_vocabs[mi] = int(replicas[0].instrument_vocab_size)
            ckpt_use_sim_insts[mi] = bool(replicas[0].use_simulated_inst_token)
            sc = replicas[0].scorer.scalar_values()
            scalars_list[mi] = sc
            where = f"{', '.join(use_devices)} ({', '.join(gpu_names[:len(use_devices)])})" if is_cuda else f"cpu ({n_threads} threads)"
            ov_tag = f", inst_override={inst_ov}" if inst_ov is not None else ""
            log(
                f"  FLARE[{mi + 1}/{n_models}] {ckpt_path.name} (SHA-256 {ckpt_sha[:12]}..., alpha={sc['alpha']:.4f}, "
                f"gamma={sc['gamma']:.4f}, strip_stereo={eff_strips[mi]}{ov_tag}): loaded in {timings[mi]['load']} s on {where}"
            )

        if len(union_miss_rows) > 0 and n_spec > 0:
            all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = contrastive.query_inputs(spectra)
            mzs = [all_mzs[i] for i in keep_spec_idx]
            its = [all_its[i] for i in keep_spec_idx]
            precs = [all_precs[i] for i in keep_spec_idx]
            adducts = [all_adducts[i] for i in keep_spec_idx]
            insts = apply_instrument_override([all_insts[i] for i in keep_spec_idx], inst_ov)
            energies = [all_energies[i] for i in keep_spec_idx]
            smol = smol_all[keep_spec_idx]
            has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
            order_s = np.argsort(smol, kind="stable")
            per_s = np.bincount(smol, minlength=n_molecules)
            first_s = np.r_[0, np.cumsum(per_s)]
            spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_molecules)]

            # 1. Encode query spectra once per active model
            for mi in active_models:
                t_sp = time.monotonic()
                primary_model = model_groups[mi][0]
                itf = str(recs[mi].get("intensity_transform", "linear"))
                d_int = int(primary_model.spec_encoder.d_int)
                eff_default_aw = (
                    contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT
                    if lt_list[mi] is not None
                    else contrastive.DEFAULT_ADDUCT_WEIGHT
                )
                w_all = contrastive.adduct_weights(adducts, aw_list[mi], default=eff_default_aw)
                parts: list[dict[str, torch.Tensor]] = []
                with amp_context(primary_dev):
                    for i in range(0, n_spec, spec_batch_size):
                        sl = slice(i, i + spec_batch_size)
                        qb = query_batch(
                            mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl],
                            intensity_transform=itf,
                        )
                        so = primary_model.encode_spectra(_move_spec_batch(qb, primary_dev))
                        parts.append({k: v.detach().cpu() for k, v in so.items()})
                if is_cuda:
                    torch.cuda.synchronize(primary_dev)
                timings[mi]["embed_spectra"] = round(time.monotonic() - t_sp, 2)

                max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
                pt = torch.zeros((n_spec, max_p, d_int), dtype=torch.float32)
                pm = torch.zeros((n_spec, max_p), dtype=torch.bool)
                pw = torch.zeros((n_spec, max_p), dtype=torch.float32)
                pg = torch.zeros((n_spec, d_int), dtype=torch.float32)
                cur = 0
                for p in parts:
                    b, np_c, _ = p["peak_tokens"].shape
                    pt[cur : cur + b, :np_c] = p["peak_tokens"]
                    pm[cur : cur + b, :np_c] = p["peak_mask"]
                    pw[cur : cur + b, :np_c] = p["peak_weights"]
                    pg[cur : cur + b] = p["global_vec"]
                    cur += b
                finite_t = (
                    torch.isfinite(pg).all(dim=1)
                    & torch.isfinite(pt).all(dim=(1, 2))
                    & torch.isfinite(pw).all(dim=1)
                )
                finite = finite_t.numpy()
                spec_finite_counts[mi] = int(finite.sum())
                spec_nonfinite_counts[mi] = int((~finite).sum())
                used_masks = [contrastive.used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]
                spec_states[mi] = {
                    "pt": pt,
                    "pm": pm,
                    "pw": pw,
                    "pg": pg,
                    "w_all": w_all,
                    "used_masks": used_masks,
                    "d_int": d_int,
                    "alpha": float(scalars_list[mi]["alpha"]),
                    "gamma": float(scalars_list[mi]["gamma"]),
                }

            # 2. ONE shared SMILES featurization pass per chunk per distinct effective strip_stereo over union of missed SMILES
            spec_cond_ids, u_adduct, u_inst, u_energy = _build_spectrum_conditions(adducts, insts, energies)
            miss_cids = row_cid[union_miss_rows]
            by_cid_local = np.argsort(miss_cids, kind="stable")
            by_cid = union_miss_rows[by_cid_local]
            cid_bounds = np.searchsorted(miss_cids[by_cid_local], np.arange(n_uniq_smis + 1))
            uniq_ss_vals = sorted({eff_strips[mi] for mi in active_models})

            for c0 in range(0, n_uniq_smis, chunk_smis):
                c1 = min(c0 + chunk_smis, n_uniq_smis)
                rows_chunk = by_cid[cid_bounds[c0] : cid_bounds[c1]]
                rows_chunk = rows_chunk[np.argsort(s_mol[rows_chunk], kind="stable")]
                local_cids = row_cid[rows_chunk] - c0

                chunk_by_ss: dict[bool, tuple[list[dict[str, Any] | None], np.ndarray, np.ndarray]] = {}
                for ss_val in uniq_ss_vals:
                    t_f = time.monotonic()
                    g_ss = featurize_unique_smiles(
                        uniq_smis[c0:c1],
                        processes=n_procs,
                        **({"strip_stereo": True} if ss_val else {}),
                    )
                    dt_f = time.monotonic() - t_f
                    first_mi = next(mi for mi in active_models if eff_strips[mi] == ss_val)
                    timings[first_mi]["featurize"] += dt_f
                    valid_set = {i for i, g in enumerate(g_ss) if g is not None}
                    is_ok_row = np.fromiter((int(lc) in valid_set for lc in local_cids), dtype=bool, count=len(local_cids))
                    ok_rows = rows_chunk[is_ok_row]
                    chunk_by_ss[ss_val] = (g_ss, is_ok_row, ok_rows)

                for mi in active_models:
                    graphs, is_ok_row, ok_rows = chunk_by_ss[eff_strips[mi]]
                    mi_sel = miss_masks[mi][rows_chunk]
                    if mi_sel.any():
                        simulable_all[mi][rows_chunk[mi_sel]] = is_ok_row[mi_sel]
                    if len(ok_rows) == 0:
                        continue
                    ok_rows_mi = ok_rows[miss_masks[mi][ok_rows]]
                    if len(ok_rows_mi) == 0:
                        continue
                    seg_mi = np.flatnonzero(np.r_[True, s_mol[ok_rows_mi][1:] != s_mol[ok_rows_mi][:-1]])
                    st = spec_states[mi]
                    d_int = st["d_int"]
                    if model_groups[mi][0].is_molecule_conditioned:
                        t_m = time.monotonic()
                        pairs_needed = _collect_needed_mol_cond_pairs(
                            ok_rows_mi, seg_mi, s_mol, row_cid, c0, spec_of, st["used_masks"], spec_cond_ids
                        )
                        pairs_sorted = sorted(pairs_needed, key=lambda pair: int(graphs[pair[0]]["num_atoms"]))
                        enc_cond_map = _encode_conditioned_molecules_sharded(
                            model_groups[mi], use_devices, graphs, pairs_sorted, u_adduct, u_inst, u_energy, mol_batch_size
                        )
                        if is_cuda:
                            for d_i in use_devices:
                                torch.cuda.synchronize(torch.device(d_i))
                        timings[mi]["embed_molecules"] += time.monotonic() - t_m

                        t_sc = time.monotonic()
                        _score_conditioned_chunk(
                            ok_rows_mi, seg_mi, s_mol, row_cid, c0, graphs, enc_cond_map,
                            spec_of, st["used_masks"], spec_cond_ids, st["w_all"],
                            st["pt"], st["pm"], st["pw"], st["pg"], d_int,
                            st["alpha"], st["gamma"], capped, primary_dev, scores_all[mi],
                            lse_tau=lt_list[mi],
                        )
                        if is_cuda:
                            torch.cuda.synchronize(primary_dev)
                        timings[mi]["score"] += time.monotonic() - t_sc
                        continue
                    t_m = time.monotonic()
                    needed_local_mi = sorted(
                        set((row_cid[ok_rows_mi] - c0).tolist()),
                        key=lambda i: int(graphs[i]["num_atoms"]),
                    )
                    atom_toks: list[torch.Tensor | None] = [None] * (c1 - c0)
                    mol_globs = torch.zeros((c1 - c0, d_int), dtype=torch.float32)
                    enc_map = _encode_molecules_sharded(model_groups[mi], use_devices, graphs, needed_local_mi, mol_batch_size)
                    for loc_i, (at_i, gv_i) in enc_map.items():
                        atom_toks[loc_i] = at_i
                        mol_globs[loc_i] = gv_i
                    if is_cuda:
                        for d_i in use_devices:
                            torch.cuda.synchronize(torch.device(d_i))
                    timings[mi]["embed_molecules"] += time.monotonic() - t_m

                    t_sc = time.monotonic()
                    pt_m, pm_m, pw_m, pg_m = st["pt"], st["pm"], st["pw"], st["pg"]
                    w_all_m, used_masks_m = st["w_all"], st["used_masks"]
                    alpha_m, gamma_m = st["alpha"], st["gamma"]
                    sc_out = scores_all[mi]
                    with torch.autocast(device_type=primary_dev.type, enabled=False):
                        for lo, hi in zip(seg_mi, np.r_[seg_mi[1:], len(ok_rows_mi)]):
                            rr = ok_rows_mi[lo:hi]
                            mol_i = int(s_mol[rr[0]])
                            sp_idx = spec_of[mol_i]
                            if len(sp_idx) == 0:
                                continue
                            use = used_masks_m[mol_i]
                            if not use.any():
                                continue
                            sp_u = sp_idx[use]
                            w_u = w_all_m[sp_u]

                            lcs = (row_cid[rr] - c0).tolist()
                            max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                            k_r = len(lcs)
                            a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                            a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                            for j, lc in enumerate(lcs):
                                t_a = atom_toks[lc]
                                assert t_a is not None
                                na = int(t_a.shape[0])
                                a_t[j, :na] = t_a.float()
                                a_m[j, :na] = True
                            a_g = mol_globs[lcs]

                            pm_u = pm_m[sp_u]
                            col_any = pm_u.any(dim=0)
                            last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                            res = score_candidates(
                                pt_m[sp_u, :last_p].to(primary_dev),
                                pm_u[:, :last_p].to(primary_dev),
                                pw_m[sp_u, :last_p].to(primary_dev),
                                pg_m[sp_u].to(primary_dev),
                                a_t.to(primary_dev),
                                a_m.to(primary_dev),
                                a_g.to(primary_dev),
                                alpha=alpha_m,
                                gamma=gamma_m,
                            )
                            for out_k, res_k in (
                                ("flare_score", "score"),
                                ("flare_maxsim", "maxsim"),
                                ("flare_p2a", "p2a"),
                                ("flare_a2p", "a2p"),
                                ("flare_global", "global"),
                            ):
                                mat = res[res_k].detach().cpu().numpy().astype(np.float32)
                                if lt_list[mi] is not None:
                                    pooled = contrastive.weighted_lse(mat, w_u, float(lt_list[mi]))
                                else:
                                    pooled = contrastive.weighted_mean(mat, w_u, capped=capped)
                                pooled = np.where(np.isfinite(pooled), pooled, np.nan)
                                sc_out[out_k][rr] = pooled
                    if is_cuda:
                        torch.cuda.synchronize(primary_dev)
                    timings[mi]["score"] += time.monotonic() - t_sc
    finally:
        if model_cache is not None:
            for mi, grp in model_groups.items():
                if grp:
                    ck_key = ("flare_model", str(ckpts[mi].resolve()))
                    model_cache[ck_key] = (grp[0].to("cpu") if is_cuda else grp[0], recs.get(mi, {}))
        primary_model = None
        m = None
        so = None
        res = None
        replicas = []
        for grp in model_groups.values():
            grp.clear()
        model_groups.clear()
        spec_states.clear()
        if is_cuda and loaded_devices:
            _empty_cuda_cache(loaded_devices)

    # Append newly computed rows per active model to disk score cache
    cache_written = [0] * n_models
    for mi in active_models:
        cctx = cctx_list[mi]
        if cctx is None or cctx["write_dir"] is None:
            continue
        miss_idx_mi = np.flatnonzero(miss_masks[mi])
        if len(miss_idx_mi):
            cache_written[mi] = _safe_append_flare_cache(
                cctx["write_dir"],
                cctx["meta"],
                [row_mol_ids[i] for i in miss_idx_mi],
                [smis_list[i] for i in miss_idx_mi],
                scores_all[mi][active_key][miss_idx_mi],
                log,
            )

    total_s = round(time.monotonic() - t0, 2)
    results: list[dict[str, Any]] = []
    for mi in range(n_models):
        if cached_results[mi] is not None:
            results.append(cached_results[mi])  # type: ignore[arg-type]
            continue
        tm = {k: round(float(v), 2) for k, v in timings[mi].items()}
        n_fin = int(np.isfinite(scores_all[mi][active_key]).sum())
        n_hits_mi = int(hit_masks[mi].sum())
        n_miss_mi = int(n_short - n_hits_mi)
        n_unsim_mi = int((~simulable_all[mi]).sum()) if (n_short > 0 and n_spec > 0) else 0
        cctx = cctx_list[mi]
        src_lbl = "cache+computed_multi_shared_featurize" if n_hits_mi > 0 else "computed_multi_shared_featurize"
        info = {
            "source": src_lbl,
            "checkpoint": str(ckpts[mi].resolve()),
            "checkpoint_name": ckpts[mi].name,
            "checkpoint_sha256": ckpt_shas[mi],
            "intensity_transform": str(recs[mi].get("intensity_transform", "linear")),
            "strip_stereo": eff_strips[mi],
            "instrument_override": inst_ov,
            "instrument_vocab_size": ckpt_inst_vocabs[mi],
            "use_simulated_inst_token": ckpt_use_sim_insts[mi],
            "scalars": scalars_list[mi],
            "devices": devices,
            "gpu_names": gpu_names,
            "precision": precision_label(primary_dev, cpu_threads=n_threads),
            "pooling": pooling,
            **({"lse_tau": float(lt_list[mi])} if lt_list[mi] is not None else {}),
            "adduct_weights": aw_list[mi] if isinstance(aw_list[mi], str) else ("custom" if aw_list[mi] else "legacy"),
            **(
                {
                    "cache": {
                        "key": cctx["key"],
                        "hits": n_hits_mi,
                        "misses": n_miss_mi,
                        "written": cache_written[mi],
                        "dir": None if cctx["write_dir"] is None else str(cctx["write_dir"]),
                    }
                }
                if cctx is not None
                else {}
            ),
            "counts": {
                "shortlist_rows": n_short,
                "unique_smiles": n_all_uniq_smis,
                "spectra_encoded": n_spec,
                "spectra_finite": spec_finite_counts[mi],
                "spectra_nonfinite": spec_nonfinite_counts[mi],
                "rows_scored": n_fin,
                "rows_unsimulable": n_unsim_mi,
                "rows_missing_score": int(n_short - n_fin),
            },
            "timing_s": tm,
            "seconds": total_s if mi == active_models[0] else round(tm["load"] + tm["embed_spectra"] + tm["embed_molecules"] + tm["score"], 2),
        }
        results.append({**scores_all[mi], "simulable": simulable_all[mi].copy(), "info": info})
    log(
        f"  FLARE-multi ({len(active_models)}/{n_models} computed, shared featurize {timings[active_models[0]]['featurize']:.2f} s): "
        f"scored {n_short:,} shortlisted rows ({n_uniq_smis:,} missed unique SMILES) in {total_s} s"
    )
    return results


def blend_two_flare_scores(
    flare_v1_short: np.ndarray,
    flare_v2_short: np.ndarray,
    *,
    weight_v2: float = 0.50,
    scale_v2: float = 1.0,
) -> np.ndarray:
    """NaN-safe linear combination `(1 - weight_v2) * v1 + weight_v2 * scale_v2 * v2` on shortlisted rows."""
    w2 = _parse_finite_float(weight_v2, "flare_v2_weight")
    if not (0.0 <= w2 <= 1.0):
        raise ValueError(f"flare_v2_weight {weight_v2!r}: must be a finite float in [0, 1]")
    s2 = _parse_finite_float(scale_v2, "flare_v2_scale")
    if s2 <= 0.0:
        raise ValueError(f"flare_v2_scale {scale_v2!r}: must be a finite float > 0")
    v1 = np.asarray(flare_v1_short, dtype=np.float64)
    v2 = np.asarray(flare_v2_short, dtype=np.float64)
    if len(v1) != len(v2):
        raise ValueError(f"flare_v1 length {len(v1)} != flare_v2 length {len(v2)}")
    f1 = np.isfinite(v1)
    f2 = np.isfinite(v2)
    out = np.full(len(v1), np.nan, dtype=np.float64)
    both = f1 & f2
    only1 = f1 & (~f2)
    only2 = (~f1) & f2
    out[both] = (1.0 - w2) * v1[both] + w2 * s2 * v2[both]
    out[only1] = v1[only1]
    out[only2] = s2 * v2[only2]
    return out


def lookup_precomputed_scores(
    parquet_path: str | Path,
    molecules: list[str],
    mol: np.ndarray,
    short: np.ndarray,
    short_keys: list[str],
    *,
    mode: str = DEFAULT_FLARE_MODE,
    dataset: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Lookup precomputed FLARE scores by `(molecule_id, key)` for fast local dev verification."""
    import pyarrow.parquet as pq

    p = Path(parquet_path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: precomputed FLARE scores parquet does not exist")
    if mode not in FLARE_MODES:
        raise ValueError(f"flare_mode {mode!r}: one of {FLARE_MODES}")
    short = np.asarray(short, dtype=np.int64)
    if len(short_keys) != len(short):
        raise ValueError(f"short_keys length {len(short_keys)} != len(short) {len(short)}")
    col_name = "flare_score" if mode == "combined" else "flare_maxsim"
    schema_names = set(pq.read_schema(p).names)
    read_cols = ["molecule_id", "key", col_name]
    missing_cols = [c for c in read_cols if c not in schema_names]
    if missing_cols:
        raise ValueError(f"{p}: missing required FLARE score column(s): {missing_cols}")
    if "dataset" in schema_names and dataset is not None:
        read_cols.append("dataset")
    df = pq.read_table(p, columns=read_cols).to_pandas()
    if dataset is not None and "dataset" in df.columns:
        df = df[df["dataset"].astype(str) == str(dataset)]
    m_set = set(molecules)
    df = df[df["molecule_id"].astype(str).isin(m_set)]
    if df.duplicated(["molecule_id", "key"]).any():
        raise ValueError(f"{p}: duplicate (molecule_id, key) rows found for requested molecules")
    lookup = dict(zip(zip(df["molecule_id"].astype(str), df["key"].astype(str)), df[col_name].to_numpy(np.float64)))
    s_mol = np.asarray(mol, dtype=np.int64)[short]
    vals = np.array(
        [lookup.get((molecules[int(mi)], str(k)), np.nan) for mi, k in zip(s_mol.tolist(), short_keys)],
        dtype=np.float64,
    )
    n_hit = int(np.isfinite(vals).sum())
    info = {
        "source": "precomputed",
        "path": str(p.resolve()),
        "sha256": file_sha256(p),
        "column": col_name,
        "counts": {
            "shortlist_rows": int(len(short)),
            "rows_scored": n_hit,
            "rows_missing_score": int(len(short) - n_hit),
        },
        "seconds": 0.0,
    }
    return vals, info


def blend_shortlist_cosines(
    base_cos: np.ndarray,
    mol: np.ndarray,
    short: np.ndarray,
    flare_raw_short: np.ndarray,
    n_molecules: int,
    *,
    weight: float = DEFAULT_FLARE_WEIGHT,
    scale: float = DEFAULT_FLARE_SCALE,
    renorm: float = DEFAULT_FLARE_RENORM,
    without_cosine: np.ndarray | None = None,
    preserve_shortlist_mean: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-preserving blend of FLARE scores into shortlisted `base_cos` rows.

    On shortlisted rows of every molecule that has at least one finite FLARE score (and has base cosines):
      - Any individual unsimulable/missing candidate in an otherwise scored molecule is filled with that
        molecule's minimum finite FLARE score (conservative fallback matching `fill_missing_cosines`).
      - `raw_blend = renorm * ((1 - weight) * base_cos + weight * scale * flare_filled)`.
      - When `preserve_shortlist_mean=True` (default), adds the per-molecule constant
        `mean(base_cos[short_m]) - mean(raw_blend[short_m])` so within-shortlist score differences and
        ranking order match `raw_blend` 100% identically while keeping the shortlist mean equal to
        `base_cos` at the shortlist-vs-non-shortlist boundary.
    Molecules with zero finite FLARE scores (or in `without_cosine`) keep `base_cos` untouched (`delta = 0.0`).
    """
    weight, scale, renorm, _ = validate_flare_params(weight=weight, scale=scale, renorm=renorm, mode=DEFAULT_FLARE_MODE)
    base = np.asarray(base_cos, dtype=np.float64)
    blended = base.copy()
    mol_arr = np.asarray(mol, dtype=np.int64)
    short_arr = np.asarray(short, dtype=np.int64)
    flare = np.asarray(flare_raw_short, dtype=np.float64)
    if len(flare) != len(short_arr):
        raise ValueError(f"flare_raw_short length {len(flare)} != len(short) {len(short_arr)}")

    if len(short_arr) == 0:
        return blended, {
            "molecules_with_shortlist": 0,
            "molecules_blended": 0,
            "molecules_fallback_no_flare": 0,
            "shortlist_rows_blended": 0,
            "shortlist_rows_filled_mol_min": 0,
            "preserve_shortlist_mean": bool(preserve_shortlist_mean),
        }

    s_mol = mol_arr[short_arr]
    s_base = base[short_arr]
    finite_f = np.isfinite(flare)
    mol_has_sl = np.bincount(s_mol, minlength=n_molecules) > 0
    mol_ok = np.ones(n_molecules, dtype=bool) if without_cosine is None else (~np.asarray(without_cosine, dtype=bool))
    mol_base_ok = np.bincount(s_mol[np.isfinite(s_base)], minlength=n_molecules) == np.bincount(s_mol, minlength=n_molecules)
    cnt_f = np.bincount(s_mol[finite_f], minlength=n_molecules)
    mol_scored = mol_has_sl & mol_ok & mol_base_ok & (cnt_f > 0)

    apply_mask = mol_scored[s_mol]
    fill_mask = apply_mask & (~finite_f)
    flare_filled = flare.copy()
    if fill_mask.any():
        min_f = np.full(n_molecules, np.inf, dtype=np.float64)
        np.minimum.at(min_f, s_mol[finite_f], flare[finite_f])
        flare_filled[fill_mask] = min_f[s_mol[fill_mask]]

    if apply_mask.any():
        am_mol = s_mol[apply_mask]
        am_base = s_base[apply_mask]
        am_flare = flare_filled[apply_mask]
        raw_blend = renorm * ((1.0 - weight) * am_base + weight * scale * am_flare)
        if preserve_shortlist_mean:
            cnt = np.bincount(am_mol, minlength=n_molecules)
            denom = np.maximum(cnt, 1).astype(np.float64)
            mean_base = np.bincount(am_mol, weights=am_base, minlength=n_molecules) / denom
            mean_raw = np.bincount(am_mol, weights=raw_blend, minlength=n_molecules) / denom
            shift = mean_base - mean_raw
            new_cos = raw_blend + shift[am_mol]
        else:
            new_cos = raw_blend
        if not np.isfinite(new_cos).all():
            raise RuntimeError("FLARE blending produced non-finite values")
        blended[short_arr[apply_mask]] = new_cos

    stats = {
        "molecules_with_shortlist": int(mol_has_sl.sum()),
        "molecules_blended": int(mol_scored.sum()),
        "molecules_fallback_no_flare": int((mol_has_sl & (~mol_scored)).sum()),
        "shortlist_rows_blended": int(apply_mask.sum()),
        "shortlist_rows_filled_mol_min": int(fill_mask.sum()),
        "preserve_shortlist_mean": bool(preserve_shortlist_mean),
    }
    return blended, stats
