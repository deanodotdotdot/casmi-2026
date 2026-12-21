"""Reusable multi-GPU device discovery, balanced sharding, parallel dispatch, and Big 1D sharded decode runner.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` (safe for offline Kaggle `code.zip`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Sequence

import torch


def available_cuda_devices(
    device: str | None = None,
    min_work: int = 1,
    *,
    n_work: int | None = None,
) -> list[str]:
    """Resolve execution device(s) for single- or multi-GPU inference.

    - Explicit `"cpu"` -> `["cpu"]`.
    - Explicit `"cuda:k"` -> `["cuda:k"]` (validates CUDA availability and index range).
    - `None`, `"auto"`, or `"cuda"` -> `["cuda:0", "cuda:1", ...]` when multiple CUDA GPUs are available
      (capped by `n_work // min_work` when `n_work` is provided), else `["cuda:0"]` on 1 GPU, else `["cpu"]`.
    """
    if device == "cpu":
        return ["cpu"]
    if device is None or device in ("auto", "cuda"):
        if not torch.cuda.is_available():
            if device == "cuda":
                raise RuntimeError("requested device='cuda', but CUDA is not available")
            return ["cpu"]
        n_gpu = int(torch.cuda.device_count())
        if n_gpu <= 0:
            if device == "cuda":
                raise RuntimeError("requested device='cuda', but no CUDA devices were detected")
            return ["cpu"]
        n_use = n_gpu
        if n_work is not None:
            mw = max(1, int(min_work))
            n_use = min(n_gpu, max(1, int(n_work) // mw))
        return [f"cuda:{i}" for i in range(n_use)]

    dev = str(device)
    td = torch.device(dev)
    if td.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested device={dev!r}, but CUDA is not available")
        n_gpu = int(torch.cuda.device_count())
        if n_gpu <= 0:
            raise RuntimeError(f"requested device={dev!r}, but no CUDA devices were detected")
        if td.index is not None and (td.index < 0 or td.index >= n_gpu):
            raise RuntimeError(f"requested device={dev!r}, but only {n_gpu} CUDA device(s) available")
    return [dev]


def balanced_shards(
    n_items: int,
    n_shards: int,
    weights: Sequence[float] | None = None,
) -> list[list[int]]:
    """Deterministically partition `range(n_items)` into up to `n_shards` balanced, order-preserving shards.

    - Without `weights`: contiguous balanced slices preserving exact index order within and across shards.
    - With `weights`: greedy LPT (longest-processing-time first) load balancing with deterministic tie-breaking,
      followed by ascending index sort within each shard so every shard preserves original relative order.
    """
    n = int(n_items)
    if n <= 0:
        return []
    k = min(n, max(1, int(n_shards)))
    if weights is None:
        base, rem = divmod(n, k)
        out: list[list[int]] = []
        pos = 0
        for i in range(k):
            sz = base + (1 if i < rem else 0)
            out.append(list(range(pos, pos + sz)))
            pos += sz
        return out

    w_list = [float(w) for w in weights]
    if len(w_list) != n:
        raise ValueError(f"weights length {len(w_list)} != n_items {n}")
    order = sorted(range(n), key=lambda i: (-w_list[i], i))
    bins: list[list[int]] = [[] for _ in range(k)]
    loads = [0.0] * k
    for idx in order:
        best = min(range(k), key=lambda b: (loads[b], len(bins[b]), b))
        bins[best].append(idx)
        loads[best] += max(0.0, w_list[idx])
    return [sorted(b) for b in bins if b]


def _empty_device_cache(dev_str: str) -> None:
    if not torch.cuda.is_available():
        return
    td = torch.device(dev_str)
    if td.type == "cuda":
        with torch.cuda.device(td):
            torch.cuda.empty_cache()


def run_parallel_on_devices(
    devices: Sequence[str],
    fn: Callable[[str, Any], Any],
    tasks: Sequence[Any],
) -> list[Any]:
    """Execute `fn(device, task)` across `devices`, returning results in exact `tasks` order.

    Guarantees at most one worker thread per device (preventing concurrent GPU contention), sets
    `torch.cuda.set_device` per CUDA worker thread, empties CUDA cache in `finally`, and propagates
    exceptions cleanly.
    """
    task_list = list(tasks)
    if not task_list:
        return []
    dev_list = list(devices) or ["cpu"]
    if len(dev_list) == 1 or len(task_list) == 1:
        dev = dev_list[0]
        td = torch.device(dev)
        is_cuda = td.type == "cuda" and torch.cuda.is_available()
        try:
            if is_cuda:
                torch.cuda.set_device(td)
            return [fn(dev, t) for t in task_list]
        finally:
            if is_cuda:
                _empty_device_cache(dev)

    n_workers = min(len(dev_list), len(task_list))
    buckets: list[list[tuple[int, Any]]] = [[] for _ in range(n_workers)]
    for i, t in enumerate(task_list):
        buckets[i % n_workers].append((i, t))

    def _run_worker(dev: str, items: list[tuple[int, Any]]) -> list[tuple[int, Any]]:
        td = torch.device(dev)
        is_cuda = td.type == "cuda" and torch.cuda.is_available()
        try:
            if is_cuda:
                torch.cuda.set_device(td)
            return [(idx, fn(dev, item)) for idx, item in items]
        finally:
            if is_cuda:
                _empty_device_cache(dev)

    results: list[Any] = [None] * len(task_list)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_worker, dev_list[w], buckets[w]) for w in range(n_workers)]
        for fut in futs:
            for idx, val in fut.result():
                results[idx] = val
    return results


# --------------------------------------------------------------------------- Big 1D sharded decode adapter


def shard_query_ids(
    query_ids: Sequence[int],
    n_shards: int,
    weights: Sequence[float] | None = None,
) -> list[list[int]]:
    """Deterministically shard `query_ids` across `n_shards` GPUs while preserving relative order."""
    qids = [int(q) for q in query_ids]
    idx_shards = balanced_shards(len(qids), n_shards, weights=weights)
    return [[qids[i] for i in sh] for sh in idx_shards]


def merge_parquet_shards(
    shard_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    sort_cols: Sequence[str] | None = None,
    query_order: Sequence[int] | None = None,
    query_col: str = "query_id",
) -> Path:
    """Merge sharded Parquet outputs into one canonical Parquet file (atomic replace).

    When `query_order` is provided and `query_col` exists in the merged frame, rows are ordered by
    canonical `query_order` first (with `sort_cols` as secondary keys) so multi-GPU merged output
    matches single-GPU output row-for-row.
    """
    import pandas as pd

    frames = []
    for p in shard_paths:
        pp = Path(p)
        if pp.is_file():
            df = pd.read_parquet(pp)
            if len(df) > 0 or not frames:
                frames.append(df)
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(merged) > 0:
        if query_order is not None and query_col in merged.columns:
            rank_map = {int(q): i for i, q in enumerate(query_order)}
            merged["_q_ord"] = merged[query_col].map(lambda q: rank_map.get(int(q), len(rank_map)))
            by = ["_q_ord"] + [c for c in (sort_cols or ()) if c in merged.columns and c != query_col]
            merged = merged.sort_values(by, kind="mergesort").drop(columns=["_q_ord"]).reset_index(drop=True)
        elif sort_cols:
            by = [c for c in sort_cols if c in merged.columns]
            if by:
                merged = merged.sort_values(by, kind="mergesort").reset_index(drop=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    merged.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return out


def _cuda_visible_for_device(dev_str: str) -> str | None:
    td = torch.device(dev_str)
    if td.type != "cuda":
        return None
    idx = 0 if td.index is None else int(td.index)
    existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing:
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        if 0 <= idx < len(parts):
            return parts[idx]
    return str(idx)


def run_sharded_decode_workers(
    query_ids: Sequence[int],
    devices: Sequence[str],
    *,
    mode: str = "thread",
    worker_fn: Callable[[str, list[int], int], Any] | None = None,
    build_cmd: Callable[[str, list[int], int, Path], Sequence[str]] | None = None,
    work_dir: str | Path | None = None,
    weights: Sequence[float] | None = None,
) -> list[Any]:
    """Run deterministic query-sharded decoding across `devices` in either `'thread'` or `'subprocess'` mode.

    - `mode='thread'`: invokes `worker_fn(device, shard_qids, shard_idx)` via `run_parallel_on_devices`.
    - `mode='subprocess'`: writes `<work_dir>/shard_<idx>_qids.json` for each shard, builds the command via
      `build_cmd(device, shard_qids, shard_idx, qid_json_path)`, pins `CUDA_VISIBLE_DEVICES` for each CUDA
      worker, runs all workers concurrently, and returns `[{"shard_idx", "device", "query_ids", "qid_file",
      "returncode"}]` in shard order.
    """
    dev_list = list(devices) or ["cpu"]
    shards = shard_query_ids(query_ids, len(dev_list), weights=weights)
    if not shards:
        return []

    if mode == "thread":
        if worker_fn is None:
            raise ValueError("worker_fn is required when mode='thread'")
        indexed = [(si, sh) for si, sh in enumerate(shards)]
        return run_parallel_on_devices(dev_list[: len(shards)], lambda d, item: worker_fn(d, item[1], item[0]), indexed)

    if mode == "subprocess":
        if build_cmd is None or work_dir is None:
            raise ValueError("build_cmd and work_dir are required when mode='subprocess'")
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        procs: list[tuple[int, str, list[int], Path, Path, Path, subprocess.Popen, Any, Any]] = []
        try:
            for si, (dev, sh) in enumerate(zip(dev_list[: len(shards)], shards)):
                qid_file = wdir / f"shard_{si}_qids.json"
                qid_file.write_text(json.dumps(sh) + "\n", encoding="utf-8")
                out_log = wdir / f"shard_{si}.out.log"
                err_log = wdir / f"shard_{si}.err.log"
                cmd = list(build_cmd(dev, sh, si, qid_file))
                env = dict(os.environ)
                vis = _cuda_visible_for_device(dev)
                if vis is not None:
                    env["CUDA_VISIBLE_DEVICES"] = vis
                fh_out = open(out_log, "w", encoding="utf-8")
                try:
                    fh_err = open(err_log, "w", encoding="utf-8")
                except Exception:
                    fh_out.close()
                    raise
                try:
                    p = subprocess.Popen(cmd, env=env, stdout=fh_out, stderr=fh_err, text=True)
                except Exception:
                    fh_out.close()
                    fh_err.close()
                    raise
                procs.append((si, dev, sh, qid_file, out_log, err_log, p, fh_out, fh_err))

            out: list[dict[str, Any]] = []
            errors: list[str] = []
            for si, dev, sh, qid_file, out_log, err_log, p, fh_out, fh_err in procs:
                p.wait()
                fh_out.close()
                fh_err.close()
                stdout = out_log.read_text(encoding="utf-8", errors="replace")
                stderr = err_log.read_text(encoding="utf-8", errors="replace")
                if p.returncode != 0:
                    errors.append(f"shard {si} ({dev}) exited {p.returncode}: {(stderr or stdout).strip()[-400:]}")
                out.append({
                    "shard_idx": si,
                    "device": dev,
                    "query_ids": sh,
                    "qid_file": str(qid_file),
                    "stdout_log": str(out_log),
                    "stderr_log": str(err_log),
                    "returncode": int(p.returncode),
                    "stdout": stdout,
                    "stderr": stderr,
                })
            if errors:
                raise RuntimeError("sharded decode worker failure:\n" + "\n".join(errors))
            return out
        except Exception:
            for _si, _dev, _sh, _qf, _ol, _el, p, fh_out, fh_err in procs:
                if p.poll() is None:
                    try:
                        p.terminate()
                        p.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        try:
                            p.kill()
                            p.wait(timeout=5)
                        except Exception:  # noqa: BLE001
                            pass
                for fh in (fh_out, fh_err):
                    if not fh.closed:
                        try:
                            fh.close()
                        except Exception:  # noqa: BLE001
                            pass
            raise

    raise ValueError(f"unsupported mode {mode!r}; expected 'thread' or 'subprocess'")


# --------------------------------------------------------------------------- Stage-2 Verifier 2x T4 multi-GPU sharding


def score_glacier_v2_multi_gpu(
    ckpt_or_model: str | Path | Any,
    smiles: Sequence[str],
    energies: Sequence[float] | float,
    *,
    adduct: str = "[M+H]+",
    instrument: str = "timsTOF",
    batch_size: int = 16,
    device: str | None = "auto",
    devices: Sequence[str] | None = None,
    bit_exact: bool | None = None,
    use_amp: bool = False,
    prefetch: int = 2,
) -> list[Any]:
    """Bit-exact (`0.0` diff vs 1-device) multi-GPU sharded GLACIER v2 simulation across `cuda:0, cuda:1, ...`.

    Plans canonical length-sorted micro-batches FIRST via `LengthBucketPlanner` (matching `simulate_timstof`),
    shards WHOLE micro-batches across `devices` balanced by quadratic `B * max_N^2` attention work, runs
    one isolated model replica per device in parallel, and merges `Simulation | None` outputs back into the
    exact original `smiles` order.
    """
    import copy
    import math
    import warnings
    import numpy as np
    from rdkit import Chem

    from pipeline.amp_utils import amp_context, no_tf32_guard
    from pipeline.glacier import Simulation, merge_rows
    from pipeline.glacier import timstof as GT
    from pipeline.gpu_accel import LengthBucketPlanner, PinnedPrefetchLoader, resolve_verify_tolerance, validate_amp_against_fp32

    smis = list(smiles)
    if np.ndim(energies) == 0:
        en_list = [energies] * len(smis)
    else:
        en_list = list(energies)
    en_list = [float("nan") if e is None else float(e) for e in en_list]
    if len(en_list) != len(smis):
        raise ValueError("smiles and energies differ in length")
    for e in en_list:
        if not math.isnan(e) and (not math.isfinite(e) or e < 0):
            raise ValueError("collision energy must be a nonnegative finite value in eV (or None)")

    dev_list = list(devices) if devices is not None else available_cuda_devices(device)
    if not dev_list:
        dev_list = ["cpu"]

    is_path = isinstance(ckpt_or_model, (str, Path))
    if len(dev_list) == 1:
        model = GT.load_checkpoint(ckpt_or_model, device=dev_list[0]) if is_path else ckpt_or_model.to(dev_list[0]).eval()
        return GT.simulate_timstof(
            model,
            smis,
            en_list,
            adduct=adduct,
            instrument=instrument,
            batch_size=batch_size,
            device=dev_list[0],
            bit_exact=bit_exact,
            use_amp=use_amp,
            prefetch=prefetch,
        )

    # Load one CPU reference model (for metadata/weights) or use provided model on CPU
    base_model = GT.load_checkpoint(ckpt_or_model, device="cpu") if is_path else ckpt_or_model
    max_deg = int(base_model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    norm_adduct = GT.normalize_glacier_adduct(adduct)
    if norm_adduct not in GT.SUPPORTED_ADDUCTS and adduct not in GT.SUPPORTED_ADDUCTS:
        raise ValueError(f"unsupported adduct {adduct!r}")
    valid_inst = base_model.inten_instruments if base_model.inten_instruments else ("Orbitrap", "QTOF")
    if instrument not in valid_inst and not (not base_model.inten_instruments and instrument == "timsTOF"):
        raise ValueError(f"instrument {instrument!r} not in {valid_inst}")

    canon = [GT.simulable_smiles(s, adduct=adduct, max_degree=max_deg) for s in smis]
    uniq_canon = sorted({c for c in canon if c is not None})
    out: list[Simulation | None] = [None] * len(smis)
    if not uniq_canon:
        return out

    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in uniq_canon}
    feat_by_canon = dict(zip(uniq_canon, GT.features_of_batch(uniq_canon, canonicalized=True)))
    valid_orig = [i for i, c in enumerate(canon) if c is not None]
    planner = LengthBucketPlanner(
        lengths=[size[canon[i]] for i in valid_orig],
        batch_size=batch_size,
        tie_breakers=[(canon[i], en_list[i], i) for i in valid_orig],
    )
    index_batches = [[valid_orig[pos] for pos in b] for b in planner.batches]
    weights = [float(len(b)) * float(mx * mx) for b, mx in zip(index_batches, planner.batch_max_lengths)]
    b_shards = balanced_shards(len(index_batches), len(dev_list), weights=weights)

    upper, nbins = float(base_model.upper_limit), int(base_model.num_bins)
    per = base_model.shifts * base_model.output_size
    inten_insts = base_model.inten_instruments

    def _run_shard(dev_str: str, sh_batch_ids: list[int]) -> list[tuple[int, Simulation]]:
        dev = torch.device(dev_str)
        m = (
            GT.load_checkpoint(ckpt_or_model, device=dev_str)
            if is_path
            else copy.deepcopy(base_model).to(dev).eval().requires_grad_(False)
        )
        sh_batches = [index_batches[bi] for bi in sh_batch_ids]
        res_pairs: list[tuple[int, Simulation]] = []
        try:
            def _collate(idx: list[int]) -> dict:
                cpu_b = GT.prepare(
                    [feat_by_canon[canon[i]] for i in idx],
                    [en_list[i] for i in idx],
                    [adduct] * len(idx),
                    [instrument] * len(idx),
                    inten_insts,
                )
                GT.validate_batch_indices(cpu_b, m)
                return cpu_b

            loader = PinnedPrefetchLoader(sh_batches, _collate, dev, prefetch=prefetch, pin_memory=True)
            eff_amp = bool(use_amp)
            amp_checked = False
            verify_tol = resolve_verify_tolerance(bit_exact=bit_exact)

            def _fwd_m(b_in: dict) -> dict:
                return m.forward(
                    b_in["graphormer"],
                    b_in["num_atoms"],
                    b_in["adducts"],
                    b_in["collision_engs"],
                    root_form_vecs=b_in["root_form_vecs"],
                    masses=b_in["masses"],
                    adduct_mass_shifts=b_in["adduct_mass_shifts"],
                    atom_form_vecs=b_in["atom_form_vecs"],
                    adj_matrices=b_in["adj_matrices"],
                    atom_hs=b_in["atom_hs"],
                    total_hs=b_in["total_hs"],
                    instruments=b_in["instruments"],
                    inten_instruments=b_in.get("inten_instruments"),
                    is_timstof=b_in.get("is_timstof"),
                )

            with torch.inference_mode(), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
                for loc_bi, batch in loader:
                    idx = sh_batches[loc_bi]
                    if not amp_checked:
                        amp_checked = True
                        if eff_amp:
                            eff_amp, _ = validate_amp_against_fp32(
                                _fwd_m, (batch,), dev, use_amp=True, bit_exact=bit_exact, max_tol=verify_tol
                            )
                    # Round-3 Finding #1: default GLACIER FP32 2-shard path also guards TF32 off!
                    prec_ctx = amp_context(dev, use_amp=True, bit_exact=bit_exact) if eff_amp else no_tf32_guard()
                    with prec_ctx, amp_context(dev, use_amp=eff_amp, bit_exact=bit_exact):
                        pred = _fwd_m(batch)
                        res = m._assemble_spec_frag(pred, batch["adduct_mass_shifts"])
                    specs_cpu = [s.detach().cpu().numpy().astype(np.float64) for s in res["spec"]]
                    frags_cpu = [f.detach().cpu().numpy().astype(bool) for f in res["frag"]]
                    for j, orig_i in enumerate(idx):
                        spec = specs_cpu[j]
                        frag_rows = frags_cpu[j]
                        n_rows = len(spec)
                        frag_idx = np.arange(n_rows) // per
                        n_atoms = size[canon[orig_i]]
                        fragments = frag_rows[::per, :n_atoms] if n_rows else np.zeros((0, n_atoms), bool)
                        pos = spec[:, 1] > 0
                        mz, it = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
                        sim = Simulation(
                            canon[orig_i], en_list[orig_i], mz, it, spec[pos, 0], spec[pos, 1], frag_idx[pos], fragments
                        )
                        res_pairs.append((orig_i, sim))
            return res_pairs
        finally:
            del m

    shard_results = run_parallel_on_devices(dev_list[: len(b_shards)], _run_shard, b_shards)
    for pairs in shard_results:
        for orig_i, sim in pairs:
            out[orig_i] = sim
    return out


def score_flare_multi_gpu(
    ckpt_or_model: str | Path | Any,
    smiles: Sequence[str],
    *,
    batch_size: int = 256,
    device: str | None = "auto",
    devices: Sequence[str] | None = None,
    strip_stereo: bool = False,
    processes: int = 1,
    bit_exact: bool | None = None,
    use_amp: bool = True,
) -> dict[str, tuple[torch.Tensor, torch.Tensor] | None]:
    """Bit-exact (`0.0` diff vs 1-device) multi-GPU sharded FLARE molecule encoder across `cuda:0, cuda:1, ...`.

    Featurizes unique SMILES once, plans canonical length-sorted micro-batches via `LengthBucketPlanner`,
    shards WHOLE micro-batches across `devices` balanced by `B * max_N^2`, encodes on isolated device
    replicas in parallel, and merges `{smiles: (atom_tokens_fp16, global_vec_fp32) | None}` bit-identically.
    """
    import copy

    from pipeline.flare import scorer as FS
    from pipeline.flare.model import FlareMaxSimModel
    from pipeline.gpu_accel import LengthBucketPlanner

    smis = list(smiles)
    uniq_smis = list(dict.fromkeys(smis))
    out: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {s: None for s in uniq_smis}
    if not uniq_smis:
        return out

    dev_list = list(devices) if devices is not None else available_cuda_devices(device)
    if not dev_list:
        dev_list = ["cpu"]

    is_path = isinstance(ckpt_or_model, (str, Path))
    eff_strip = bool(strip_stereo)
    if not is_path:
        eff_strip = eff_strip or bool(getattr(ckpt_or_model, "strip_stereo", False))

    graphs = FS.featurize_unique_smiles(uniq_smis, processes=processes, strip_stereo=eff_strip)
    valid_local = [i for i, g in enumerate(graphs) if g is not None]
    if not valid_local:
        return out

    planner = LengthBucketPlanner(
        lengths=[int(graphs[i]["num_atoms"]) for i in valid_local],
        batch_size=batch_size,
        tie_breakers=valid_local,
    )
    index_batches = [[valid_local[pos] for pos in b] for b in planner.batches]

    if len(dev_list) == 1 or len(index_batches) == 1:
        dev = torch.device(dev_list[0])
        if is_path:
            m, _ = FlareMaxSimModel.load(ckpt_or_model, device=dev_list[0])
        else:
            m = ckpt_or_model.to(dev).eval()
        enc_map = FS._encode_molecules_on_model(
            m, dev, graphs, [], batch_size,
            use_amp=use_amp, bit_exact=bit_exact, index_batches=index_batches,
        )
        for loc_i, pair in enc_map.items():
            out[uniq_smis[loc_i]] = pair
        return out

    weights = [float(len(b)) * float(mx * mx) for b, mx in zip(index_batches, planner.batch_max_lengths)]
    b_shards = balanced_shards(len(index_batches), len(dev_list), weights=weights)

    def _run_shard(dev_str: str, sh_batch_ids: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        dev = torch.device(dev_str)
        if is_path:
            m, _ = FlareMaxSimModel.load(ckpt_or_model, device=dev_str)
        else:
            m = copy.deepcopy(ckpt_or_model).to(dev).eval()
        try:
            return FS._encode_molecules_on_model(
                m, dev, graphs, [], batch_size,
                use_amp=use_amp, bit_exact=bit_exact,
                index_batches=[index_batches[bi] for bi in sh_batch_ids],
            )
        finally:
            del m

    shard_maps = run_parallel_on_devices(dev_list[: len(b_shards)], _run_shard, b_shards)
    for smap in shard_maps:
        for loc_i, pair in smap.items():
            out[uniq_smis[loc_i]] = pair
    return out


def score_w13c1_multi_gpu(
    ckpt_path: str | Path,
    smiles: Sequence[str],
    *,
    batch_size: int = 256,
    device: str | None = "auto",
    devices: Sequence[str] | None = None,
    bit_exact: bool | None = None,
    use_amp: bool = True,
    length_bucket: bool | None = None,
) -> dict[str, tuple[Any, Any, Any] | None]:
    """Whole-batch multi-GPU sharded W13-C1 molecule encoder across `cuda:0, cuda:1, ...`.

    Preserves exact batch membership across 1 vs N GPUs so strict `bit_exact=True` achieves `0.0` diff
    and fast mode (`length_bucket=True`, `<= 1e-3`) balances quadratic `B * max_N^2` work across GPUs.
    """
    import numpy as np

    from pipeline.amp_utils import amp_context, is_bit_exact
    from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph
    from pipeline.gpu_accel import LengthBucketPlanner, PinnedPrefetchLoader
    from pipeline.subformula_ranker import fp_targets as WFT
    from pipeline.subformula_ranker import scorer as WSC
    from pipeline.subformula_ranker.model import SubformulaRankerModel

    uniq_smis = list(dict.fromkeys(smiles))
    out: dict[str, tuple[Any, Any, Any] | None] = {s: None for s in uniq_smis}
    if not uniq_smis:
        return out

    dev_list = list(devices) if devices is not None else available_cuda_devices(device)
    if not dev_list:
        dev_list = ["cpu"]

    # Featurize + FP5286 once on CPU
    valid_smis: list[str] = []
    valid_graphs: list[dict[str, Any]] = []
    valid_fps: list[np.ndarray] = []
    for smi in uniq_smis:
        if not smi:
            continue
        g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
        if g is None:
            continue
        valid_smis.append(smi)
        valid_graphs.append(g)
        valid_fps.append(WSC._pack_fp5286(WFT.compute_fp_5286(smi)))
    if not valid_graphs:
        return out

    strict = is_bit_exact(bit_exact)
    use_bucket = (not strict) if length_bucket is None else (False if strict else bool(length_bucket))
    if use_bucket:
        planner = LengthBucketPlanner(
            lengths=[int(g["num_atoms"]) for g in valid_graphs],
            batch_size=batch_size,
            tie_breakers=valid_smis,
        )
        batches = planner.batches
        weights = [float(len(b)) * float(mx * mx) for b, mx in zip(batches, planner.batch_max_lengths)]
    else:
        batches = [list(range(i, min(i + batch_size, len(valid_graphs)))) for i in range(0, len(valid_graphs), batch_size)]
        weights = [float(len(b)) * float(max(int(valid_graphs[k]["num_atoms"]) for k in b) ** 2) for b in batches]

    b_shards = balanced_shards(len(batches), len(dev_list), weights=weights)

    def _run_shard(dev_str: str, sh_batch_ids: list[int]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        dev = torch.device(dev_str)
        m, _ = SubformulaRankerModel.load(ckpt_path, device=dev)
        m.eval()
        sh_batches = [batches[bi] for bi in sh_batch_ids]
        local_out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        try:
            loader = PinnedPrefetchLoader(
                sh_batches, lambda b_idx: collate_compact_graphs([valid_graphs[k] for k in b_idx]), dev, prefetch=2, pin_memory=True
            )
            with torch.inference_mode(), amp_context(dev, use_amp=use_amp, bit_exact=bit_exact):
                for loc_bi, gb in loader:
                    b_idx = sh_batches[loc_bi]
                    m_enc = m.encode_molecules(gb)
                    at_np = m_enc["atom_tokens"].detach().to(dtype=torch.float16, device="cpu").numpy()
                    am_np = m_enc["atom_mask"].detach().cpu().numpy()
                    gv_np = m_enc["global_vec"].detach().to(dtype=torch.float16, device="cpu").numpy()
                    for j, orig_k in enumerate(b_idx):
                        na = int(am_np[j].sum())
                        local_out[valid_smis[orig_k]] = (
                            np.ascontiguousarray(at_np[j, :na]),
                            np.ascontiguousarray(gv_np[j]),
                            valid_fps[orig_k],
                        )
            return local_out
        finally:
            del m

    shard_maps = run_parallel_on_devices(dev_list[: len(b_shards)], _run_shard, b_shards)
    for smap in shard_maps:
        out.update(smap)
    return out
