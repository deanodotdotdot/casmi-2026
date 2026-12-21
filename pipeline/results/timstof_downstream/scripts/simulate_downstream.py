"""Multi-process GPU simulator for Track 1 (simulations/v1 stores) and Track 2 (ranker training table).

Runs cleanly on Google Colab GPUs with:
  - TF32 disabled (`allow_tf32 = False`) for exact 0.99995+ GPU-CPU parity
  - Non-daemonic `--gpu-procs 2` spawn workers (each with its own DataLoader workers)
  - Automatic `< 24 GiB` host-RAM guard clamping `gpu_procs=1, workers<=2` on low-RAM T4 VMs
  - Deterministic contiguous sharding across VMs (`--shard-idx i --num-shards K`)

Subcommands:
  track1-store   Simulate a shard of Track 1 `(smiles, molecule_key, energy, instrument)` jobs and write
                 native `simulations/v1` parquet shards grouped by instrument (top 256 strongest peaks).
  merge-track1   Verify disjoint shard coverage + matching SHA-256 and assemble local `simulations/v1` stores.
  track2-table   Simulate a shard of Track 2 neutral annotated structures at 20, 40, 60 eV (`timsTOF`), compute
                 the Enveda base-peak-intensity-weighted merged spectrum (`0.507 / 0.331 / 0.162`), clean all 4
                 spectra via `clean.peaks.clean_peaks` + top-100 cut, and write exact `ranker` training-table shards.
  merge-track2   Verify disjoint shard coverage + matching SHA-256 and concatenate `simulated_timstof_s2_arm3.parquet`
                 and `simulated_timstof_s2_arm3_molecules.parquet`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from clean.adducts import precursor_mz  # noqa: E402
from clean.peaks import clean_peaks  # noqa: E402
from pipeline.glacier import STORE_TOP, merge_rows, strongest  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.glacier.timstof import features_of, load_checkpoint, prepare, to_device  # noqa: E402

ENVEDA_MERGE_WEIGHTS = (0.507, 0.331, 0.162)  # simulator-timstof.md §4.3 (20, 40, 60 eV)
TRACK2_ENERGIES = (20.0, 40.0, 60.0)
TRACK2_N_PEAKS = 100
TRACK2_SCHEMA = pa.schema(
    [
        ("molecule_key", pa.string()),
        ("adduct", pa.string()),
        ("instrument_class", pa.string()),
        ("collision_energy_ev", pa.list_(pa.float64())),
        ("precursor_mz", pa.float64()),
        ("ms2_mzs", pa.list_(pa.float32())),
        ("ms2_normalized_intensities", pa.list_(pa.float32())),
        ("variant", pa.string()),
    ]
)
SIM_V1_SCHEMA = pa.schema(
    [
        ("molecule_key", pa.string()),
        ("smiles", pa.string()),
        ("glacier_smiles", pa.string()),
        ("adduct", pa.string()),
        ("energy", pa.float64()),
        ("instrument", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("intensity", pa.list_(pa.float32())),
        ("peaks_merged", pa.int32()),
        ("error", pa.string()),
    ]
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def check_host_ram_guard(gpu_procs: int, workers: int, device: str) -> tuple[int, int]:
    if gpu_procs > 1 and device.startswith("cuda") and torch.cuda.is_available():
        host_ram_gb = 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                for line in mf:
                    if line.startswith("MemTotal:"):
                        host_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                        break
        except OSError:
            host_ram_gb = 0.0
        if 0.0 < host_ram_gb < 24.0:
            log(
                f"Host RAM is {host_ram_gb:.1f} GiB (< 24 GiB, e.g. Colab T4): "
                f"clamping gpu_procs {gpu_procs} -> 1 and workers {workers} -> {min(workers, 2)}"
            )
            return 1, min(workers, 2)
    return gpu_procs, workers


class _SimBatchDataset(Dataset):
    """Size-grouped pre-collated batches matching simulate_gpu.ManifestBatchDataset (544 sims/s on L4)."""

    def __init__(
        self,
        jobs: list[tuple[int, str, float, str, int]],
        base_batch: int,
        inten_instruments: tuple[str, ...],
    ):
        self.jobs = jobs
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[list[int]] = []
        n = len(jobs)
        i = 0
        while i < n:
            ha = int(jobs[i][4])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            while j > i + 1 and int(jobs[j - 1][4]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(list(range(i, j)))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, gsmi: str) -> dict:
        if self._cache is None:
            torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if gsmi in self._cache:
            self._cache.move_to_end(gsmi)
            return self._cache[gsmi]
        f = features_of(gsmi, compact_edge_input=True)
        self._cache[gsmi] = f
        if len(self._cache) > 64:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> dict:
        rows = self.batches[idx]
        orig_ids = [int(self.jobs[r][0]) for r in rows]
        feats = [self._feat(self.jobs[r][1]) for r in rows]
        en = [float(self.jobs[r][2]) for r in rows]
        inst = [str(self.jobs[r][3]) for r in rows]
        batch = prepare(feats, en, ["[M+H]+"] * len(rows), inst, self.inten_instruments)
        return {"orig_ids": orig_ids, "batch": batch}


def _normalize_chunk(smis: list[str]) -> list[tuple[str | None, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smis:
        gs = normalize_smiles(s)
        if gs is None:
            out.append((None, 0))
            continue
        m = Chem.MolFromSmiles(gs)
        if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > 100:
            out.append((None, 0))
            continue
        hm = Chem.RemoveHs(m)
        # Guard GLACIER's degree_encoder (nn.Embedding(8, 256)): ferrocenes/organometallics with heavy degree >= 8
        # raise IndexError on CPU (bulk.py catches per-molecule) but trigger fatal CUDA_ERROR_ASSERT on GPU.
        if hm is None or hm.GetNumAtoms() == 0 or any(
            (a.GetTotalDegree() - a.GetTotalNumHs()) >= 8 or (a.GetTotalDegree() - a.GetTotalNumHs()) < 0
            for a in hm.GetAtoms()
        ):
            out.append((None, 0))
        else:
            out.append((gs, int(hm.GetNumAtoms())))
    return out


def normalize_many(smis: list[str], workers: int = 8) -> list[tuple[str | None, int]]:
    if len(smis) < 2000 or workers <= 1:
        return _normalize_chunk(smis)
    chunk = max(1000, (len(smis) + workers * 4 - 1) // (workers * 4))
    parts = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_normalize_chunk, parts)
    return [x for sub in res for x in sub]


@torch.no_grad()
def _run_gpu_subset(
    ckpt: str,
    jobs: list[tuple[int, str, float, str, int]],
    device: str,
    batch_size: int,
    workers: int,
    keep_top: int,
    out_npz: Path,
    worker_id: int = 0,
) -> dict:
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    net = load_checkpoint(ckpt, threads=4 if device == "cpu" else None, device=device)
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size
    ds = _SimBatchDataset(jobs, batch_size, net.inten_instruments)
    loader = DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=2 if workers else None,
        persistent_workers=False,
    )

    n_jobs = len(jobs)
    orig_ids = np.empty(n_jobs, dtype=np.int64)
    peaks_merged = np.zeros(n_jobs, dtype=np.int32)
    offsets = np.zeros(n_jobs + 1, dtype=np.int64)
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []

    pos = 0
    total_peaks = 0
    t0 = time.time()
    last_log = t0

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in loader:
            ids = item["orig_ids"]
            dev_batch = to_device(item["batch"], device)
            prop = net.proposals(dev_batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(dev_batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64, copy=False)
            i_np = i_t.detach().cpu().numpy().astype(np.float64, copy=False)
            c_np = counts_t.detach().cpu().numpy()

            for b_idx, oi in enumerate(ids):
                k = int(c_np[b_idx]) * per
                mz, it = merge_rows(m_np[b_idx, :k], i_np[b_idx, :k], upper, nbins)
                orig_ids[pos] = oi
                peaks_merged[pos] = int(len(mz))
                if keep_top > 0 and len(mz) > keep_top:
                    mz, it = strongest(mz, it)
                mz32 = mz.astype(np.float32, copy=False)
                it32 = it.astype(np.float32, copy=False)
                mz_chunks.append(mz32)
                it_chunks.append(it32)
                total_peaks += len(mz32)
                pos += 1
                offsets[pos] = total_peaks

            now = time.time()
            if now - last_log >= 30.0 or pos == n_jobs:
                el = now - t0
                log(f"  [gpu{worker_id}] simulated {pos:,} / {n_jobs:,} ({pos / max(el, 1e-6):.1f} sims/s, elapsed {el:.1f} s)")
                last_log = now

    elapsed = time.time() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if is_cuda
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"

    all_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    np.savez(out_npz, orig_ids=orig_ids, peaks_merged=peaks_merged, offsets=offsets, mz=all_mz, intensity=all_it)
    return {
        "worker_id": worker_id,
        "device": device,
        "gpu_name": gpu_name,
        "simulations": n_jobs,
        "seconds": round(elapsed, 2),
        "simulations_per_second": round(n_jobs / max(elapsed, 1e-6), 2),
        "peak_vram_mb": peak_vram,
        "total_peaks": int(total_peaks),
    }


def _mp_worker_entry(args_tuple, res_q) -> None:
    try:
        timing = _run_gpu_subset(*args_tuple)
        res_q.put((True, timing))
    except Exception as e:  # noqa: BLE001
        import traceback

        res_q.put((False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


def run_parallel_gpu(
    ckpt: str,
    jobs: list[tuple[int, str, float, str, int]],
    device: str,
    batch_size: int,
    workers: int,
    gpu_procs: int,
    keep_top: int,
    scratch_dir: Path,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, int]], dict]:
    """Run jobs across `gpu_procs` non-daemonic spawn processes, returning {orig_idx: (mz32, it32, peaks_merged)}."""
    gpu_procs, workers = check_host_ram_guard(gpu_procs, workers, device)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if gpu_procs <= 1 or len(jobs) < 100 or not device.startswith("cuda"):
        npz = scratch_dir / "_sim_w0.npz"
        timing = _run_gpu_subset(ckpt, jobs, device, batch_size, workers, keep_top, npz, worker_id=0)
        npz_paths = [npz]
        timings = [timing]
    else:
        # Interleave size-sorted jobs so every GPU proc gets balanced molecule sizes
        slices = [jobs[w::gpu_procs] for w in range(gpu_procs)]
        ctx = mp.get_context("spawn")
        res_q = ctx.Queue()
        procs = []
        npz_paths = []
        for w, sl in enumerate(slices):
            npz = scratch_dir / f"_sim_w{w}.npz"
            npz_paths.append(npz)
            p = ctx.Process(
                target=_mp_worker_entry,
                args=((ckpt, sl, device, batch_size, workers, keep_top, npz, w), res_q),
                daemon=False,
            )
            p.start()
            procs.append(p)
        timings = []
        errors = []
        for _ in procs:
            ok, payload = res_q.get()
            if ok:
                timings.append(payload)
            else:
                errors.append(payload)
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if errors or bad:
            raise RuntimeError(f"GPU worker(s) failed (exitcodes={bad}): {errors}")

    wall = time.time() - t0
    out: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    for npz in npz_paths:
        z = np.load(npz)
        oids = z["orig_ids"]
        pm = z["peaks_merged"]
        off = z["offsets"]
        mz = z["mz"]
        it = z["intensity"]
        for i in range(len(oids)):
            out[int(oids[i])] = (mz[off[i] : off[i + 1]], it[off[i] : off[i + 1]], int(pm[i]))
        npz.unlink(missing_ok=True)

    summary = {
        "device": device,
        "gpu_name": timings[0]["gpu_name"] if timings else "cpu",
        "gpu_procs": len(timings),
        "simulations": len(jobs),
        "seconds": round(wall, 2),
        "simulations_per_second": round(len(jobs) / max(wall, 1e-6), 2),
        "peak_vram_mb": round(sum(t["peak_vram_mb"] for t in timings), 1),
        "workers": timings,
    }
    return out, summary


# ------------------------------------------------------------------------------------------------ Track 1: store


def cmd_track1_store(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ckpt_sha = sha256_file(Path(args.ckpt))
    t = pq.read_table(args.manifest)
    n_all = t.num_rows
    # Deterministic interleaved slice across shards so timsTOF + Orbitrap + molecule sizes balance cleanly
    idx = np.arange(args.shard_idx, n_all, args.num_shards, dtype=np.int64)
    sub = t.take(pa.array(idx))
    smis = sub.column("smiles").to_pylist()
    keys = sub.column("molecule_key").to_pylist()
    energies = sub.column("energy").to_pylist()
    insts = sub.column("instrument").to_pylist()
    log(f"Track 1 shard {args.shard_idx}/{args.num_shards}: {len(smis):,} jobs (ckpt={ckpt_sha[:12]}...)")

    norm = normalize_many(smis, workers=max(1, min(8, os.cpu_count() or 4)))
    valid_jobs: list[tuple[int, str, float, str, int]] = []
    gsmi_by_i: list[str | None] = [None] * len(smis)
    for i, (gs, nat) in enumerate(norm):
        gsmi_by_i[i] = gs
        if gs is not None:
            valid_jobs.append((i, gs, float(energies[i]), str(insts[i]), nat))
    # Sort by (heavy_atoms, glacier_smiles, instrument, energy) for tight Graphormer batching + LRU hits
    valid_jobs.sort(key=lambda x: (x[4], x[1], x[3], x[2], x[0]))

    sims, sim_timing = run_parallel_gpu(
        args.ckpt,
        valid_jobs,
        device=args.device,
        batch_size=args.batch,
        workers=args.workers,
        gpu_procs=args.gpu_procs,
        keep_top=STORE_TOP,
        scratch_dir=out_dir / "_tmp",
    )
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    log(f"Track 1 shard {args.shard_idx} GPU complete: {sim_timing}")

    # Write separate simulations/v1 parquet per instrument
    by_inst: dict[str, list[int]] = {}
    for i, inst in enumerate(insts):
        by_inst.setdefault(str(inst), []).append(i)

    files_written = {}
    empty_z = np.zeros(0, dtype=np.float32)
    for inst, rows in by_inst.items():
        inst_dir = out_dir / inst
        inst_dir.mkdir(parents=True, exist_ok=True)
        out_mkey = [keys[i] for i in rows]
        out_smi = [smis[i] for i in rows]
        out_gsmi = [gsmi_by_i[i] for i in rows]
        out_add = ["[M+H]+"] * len(rows)
        out_en = [float(energies[i]) for i in rows]
        out_in = [inst] * len(rows)
        out_mz = []
        out_it = []
        out_pm = []
        out_err = [""] * len(rows)
        n_empty = 0
        for i in rows:
            res = sims.get(i)
            if res is None:
                out_mz.append(empty_z)
                out_it.append(empty_z)
                out_pm.append(0)
                n_empty += 1
            else:
                out_mz.append(res[0])
                out_it.append(res[1])
                out_pm.append(res[2])
                if len(res[0]) == 0:
                    n_empty += 1
        tbl = pa.table(
            {
                "molecule_key": pa.array(out_mkey, pa.string()),
                "smiles": pa.array(out_smi, pa.string()),
                "glacier_smiles": pa.array(out_gsmi, pa.string()),
                "adduct": pa.array(out_add, pa.string()),
                "energy": pa.array(out_en, pa.float64()),
                "instrument": pa.array(out_in, pa.string()),
                "mz": pa.array(out_mz, pa.list_(pa.float32())),
                "intensity": pa.array(out_it, pa.list_(pa.float32())),
                "peaks_merged": pa.array(out_pm, pa.int32()),
                "error": pa.array(out_err, pa.string()),
            },
            schema=SIM_V1_SCHEMA,
        )
        tbl = tbl.replace_schema_metadata(
            {
                "glacier_sha256": ckpt_sha,
                "adduct": "[M+H]+",
                "energy": "35.0",
                "instrument": inst,
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        part_name = f"part-{args.shard_idx:05d}.parquet"
        part_path = inst_dir / part_name
        pq.write_table(tbl, part_path, compression="zstd")
        files_written[inst] = {
            "part": part_name,
            "rows": len(rows),
            "empty": n_empty,
            "bytes": part_path.stat().st_size,
        }

    rec = {
        "what": "Track 1 sharded GPU simulations/v1 output",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": ckpt_sha,
        "adduct": "[M+H]+",
        "energy_ev": 35.0,
        "simulation_timing": sim_timing,
        "instruments": files_written,
        "total_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "shard_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"Track 1 shard {args.shard_idx} wrote {files_written} in {rec['total_seconds']} s")


def cmd_merge_track1(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dirs = [Path(p) for p in args.shards]
    recs = [json.loads((d / "shard_record.json").read_text()) for d in shard_dirs]
    shas = {r["checkpoint_sha256"] for r in recs}
    if len(shas) != 1:
        raise ValueError(f"Mismatched checkpoint SHA-256 across shards: {shas}")
    ckpt_sha = next(iter(shas))
    all_insts = sorted({inst for r in recs for inst in r["instruments"]})

    summary = {"checkpoint_sha256": ckpt_sha, "num_shards": len(shard_dirs), "instruments": {}}
    for inst in all_insts:
        inst_out = out_dir / inst
        inst_out.mkdir(parents=True, exist_ok=True)
        total_rows = 0
        seen_smis: set[str] = set()
        for k, (sd, r) in enumerate(zip(shard_dirs, recs)):
            if inst not in r["instruments"]:
                continue
            src_part = sd / inst / r["instruments"][inst]["part"]
            dst_part = inst_out / f"part-{k:05d}.parquet"
            shutil.copy2(src_part, dst_part)
            col = pq.read_table(dst_part, columns=["smiles"]).column("smiles").to_pylist()
            if len(seen_smis & set(col)) > 0:
                raise ValueError(f"Duplicate SMILES across shards for instrument {inst}")
            seen_smis.update(col)
            total_rows += len(col)
        store_rec = {
            "contract": "simulations/v1",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint_sha256": ckpt_sha,
            "adduct": "[M+H]+",
            "energy_ev": 35.0,
            "instrument": inst,
            "rows": total_rows,
            "shards": len(shard_dirs),
            "shard_records": recs,
        }
        (inst_out / "record.json").write_text(json.dumps(store_rec, indent=2) + "\n")
        summary["instruments"][inst] = {"dir": str(inst_out), "rows": total_rows}
        log(f"Merged Track 1 {inst}: {total_rows:,} unique SMILES -> {inst_out}")

    (out_dir / "merge_record.json").write_text(json.dumps(summary, indent=2) + "\n")


# ------------------------------------------------------------------------------------------------ Track 2: ranker table


def _weighted_summed(sims: list[tuple[np.ndarray, np.ndarray]], weights: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Enveda base-peak-intensity-weighted sum across energies in 0.01 Da bins (matches training_table.py binning)."""
    mzs = []
    its = []
    for (mz, it), w in zip(sims, weights):
        if len(mz) == 0:
            continue
        mx = float(it.max())
        if mx <= 0.0:
            continue
        mzs.append(mz.astype(np.float64, copy=False))
        its.append((it.astype(np.float64, copy=False) / mx) * float(w))
    if not mzs:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mz_all = np.concatenate(mzs)
    it_all = np.concatenate(its)
    b = np.floor(mz_all * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it_all, b))
    b, mz_all, it_all = b[o], mz_all[o], it_all[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz_all[first], np.add.reduceat(it_all, np.flatnonzero(first))


def _clean_ranker_peaks(mz: np.ndarray, it: np.ndarray, pmz: float) -> tuple[np.ndarray, np.ndarray] | None:
    c = clean_peaks(mz, it, pmz)
    if c is None:
        return None
    cmz, cit = c[0], c[1]
    if len(cmz) > TRACK2_N_PEAKS:
        keep = np.sort(np.argsort(cit)[-TRACK2_N_PEAKS:])
        cmz, cit = cmz[keep], cit[keep]
    return cmz.astype(np.float32), cit.astype(np.float32)


def _clean_chunk_worker(chunk_items: list) -> tuple[list, list, dict]:
    rows = []
    mols = []
    counts = {"kept": 0, "not_simulated": 0, "emptied": 0, "precursor_at_20": 0}
    for key, smi, mass, raw3 in chunk_items:
        if raw3 is None or any(len(r[0]) == 0 for r in raw3):
            counts["not_simulated"] += 1
            continue
        pmz = float(precursor_mz(float(mass), "[M+H]+"))
        merged = _weighted_summed(raw3, ENVEDA_MERGE_WEIGHTS)
        variants = [
            ("20", [20.0], raw3[0]),
            ("40", [40.0], raw3[1]),
            ("60", [60.0], raw3[2]),
            ("sum", [20.0, 40.0, 60.0], merged),
        ]
        cleaned = [(v, ev, _clean_ranker_peaks(r[0], r[1], pmz)) for v, ev, r in variants]
        if any(pk is None for _, _, pk in cleaned):
            counts["emptied"] += 1
            continue
        counts["kept"] += 1
        if float(np.abs(raw3[0][0].astype(np.float64) - pmz).min()) <= 0.01:
            counts["precursor_at_20"] += 1
        mols.append((key, smi, float(mass)))
        for v, ev, (cmz, cit) in cleaned:
            rows.append((key, "[M+H]+", "timsTOF", ev, pmz, cmz, cit, v))
    return rows, mols, counts


def cmd_track2_table(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ckpt_sha = sha256_file(Path(args.ckpt))
    t = pq.read_table(args.structures, columns=["molecule_key", "smiles", "exact_mass"])
    n_all = t.num_rows
    idx = np.arange(args.shard_idx, n_all, args.num_shards, dtype=np.int64)
    sub = t.take(pa.array(idx))
    keys = sub.column("molecule_key").to_pylist()
    smis = sub.column("smiles").to_pylist()
    masses = sub.column("exact_mass").to_pylist()
    n_mol = len(keys)
    log(f"Track 2 shard {args.shard_idx}/{args.num_shards}: {n_mol:,} structures x 3 energies = {n_mol * 3:,} sims")

    norm = normalize_many(smis, workers=max(1, min(8, os.cpu_count() or 4)))
    valid_jobs: list[tuple[int, str, float, str, int]] = []
    for i, (gs, nat) in enumerate(norm):
        if gs is None:
            continue
        for ei, ev in enumerate(TRACK2_ENERGIES):
            # orig_idx encodes (mol_local_idx * 3 + energy_idx)
            valid_jobs.append((i * 3 + ei, gs, ev, "timsTOF", nat))
    valid_jobs.sort(key=lambda x: (x[4], x[1], x[3], x[2], x[0]))

    sims, sim_timing = run_parallel_gpu(
        args.ckpt,
        valid_jobs,
        device=args.device,
        batch_size=args.batch,
        workers=args.workers,
        gpu_procs=args.gpu_procs,
        keep_top=STORE_TOP,
        scratch_dir=out_dir / "_tmp",
    )
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    log(f"Track 2 shard {args.shard_idx} GPU complete: {sim_timing}")

    # Clean + merge (20, 40, 60, Enveda-weighted sum) in parallel across CPUs
    t_clean = time.time()
    items = []
    for i in range(n_mol):
        s0 = sims.get(i * 3)
        s1 = sims.get(i * 3 + 1)
        s2 = sims.get(i * 3 + 2)
        if s0 is None or s1 is None or s2 is None:
            items.append((keys[i], smis[i], masses[i], None))
        else:
            items.append((keys[i], smis[i], masses[i], [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1])]))
    del sims

    n_cpu = max(1, min(args.clean_workers, os.cpu_count() or 4))
    chunk_sz = max(500, (len(items) + n_cpu * 4 - 1) // (n_cpu * 4))
    chunks = [items[a : a + chunk_sz] for a in range(0, len(items), chunk_sz)]
    if n_cpu > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=n_cpu, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_clean_chunk_worker, chunks))
    else:
        results = [_clean_chunk_worker(c) for c in chunks]

    all_rows = [r for rows, _, _ in results for r in rows]
    all_mols = [m for _, mols, _ in results for m in mols]
    tot = {k: sum(c[k] for _, _, c in results) for k in ("kept", "not_simulated", "emptied", "precursor_at_20")}

    spec_tbl = pa.table(
        {name: pa.array([r[j] for r in all_rows], TRACK2_SCHEMA.field(name).type) for j, name in enumerate(TRACK2_SCHEMA.names)},
        schema=TRACK2_SCHEMA,
    )
    mol_tbl = pa.table(
        {
            "molecule_key": pa.array([m[0] for m in all_mols], pa.string()),
            "smiles": pa.array([m[1] for m in all_mols], pa.string()),
            "exact_mass": pa.array([m[2] for m in all_mols], pa.float64()),
        }
    )
    spec_path = out_dir / f"simulated_shard_{args.shard_idx}.parquet"
    mol_path = out_dir / f"molecules_shard_{args.shard_idx}.parquet"
    pq.write_table(spec_tbl, spec_path, compression="zstd")
    pq.write_table(mol_tbl, mol_path, compression="zstd")

    rec = {
        "what": "Track 2 sharded ranker simulated training table (s2_arm3, timsTOF 20/40/60 eV + Enveda merge)",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": ckpt_sha,
        "energies_ev": list(TRACK2_ENERGIES),
        "merge_weights_enveda": list(ENVEDA_MERGE_WEIGHTS),
        "instrument_class": "timsTOF",
        "counts": {"input_structures": n_mol, **tot, "spectra_rows": spec_tbl.num_rows},
        "simulation_timing": sim_timing,
        "clean_seconds": round(time.time() - t_clean, 2),
        "total_seconds": round(time.time() - t0, 2),
        "files": {
            spec_path.name: {"bytes": spec_path.stat().st_size},
            mol_path.name: {"bytes": mol_path.stat().st_size},
        },
    }
    (out_dir / "shard_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(
        f"Track 2 shard {args.shard_idx} complete: kept={tot['kept']:,}/{n_mol:,} "
        f"({spec_tbl.num_rows:,} spectra, {spec_path.stat().st_size / 1e6:.1f} MB) in {rec['total_seconds']} s"
    )


def cmd_merge_track2(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dirs = [Path(p) for p in args.shards]
    recs = [json.loads((d / "shard_record.json").read_text()) for d in shard_dirs]
    shas = {r["checkpoint_sha256"] for r in recs}
    if len(shas) != 1:
        raise ValueError(f"Mismatched checkpoint SHA-256 across shards: {shas}")
    ckpt_sha = next(iter(shas))

    name = args.name
    spec_out = out_dir / f"{name}.parquet"
    mol_out = out_dir / f"{name}_molecules.parquet"

    writer = pq.ParquetWriter(spec_out, TRACK2_SCHEMA, compression="zstd")
    mol_tables = []
    seen_keys: set[str] = set()
    total_rows = 0
    for sd, r in zip(shard_dirs, recs):
        si = r["shard_idx"]
        mt = pq.read_table(sd / f"molecules_shard_{si}.parquet")
        ks = mt.column("molecule_key").to_pylist()
        if len(seen_keys & set(ks)) > 0:
            raise ValueError(f"Duplicate molecule_key in shard {si}")
        seen_keys.update(ks)
        mol_tables.append(mt)
        st = pq.read_table(sd / f"simulated_shard_{si}.parquet")
        writer.write_table(st)
        total_rows += st.num_rows
    writer.close()
    all_mols = pa.concat_tables(mol_tables)
    pq.write_table(all_mols, mol_out, compression="zstd")

    tot = {k: sum(r["counts"][k] for r in recs) for k in ("input_structures", "kept", "not_simulated", "emptied", "precursor_at_20")}
    summary = {
        "what": "Merged Track 2 ranker simulated training table (s2_arm3, timsTOF 20/40/60 eV + Enveda merge)",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint_sha256": ckpt_sha,
        "energies_ev": list(TRACK2_ENERGIES),
        "merge_weights_enveda": list(ENVEDA_MERGE_WEIGHTS),
        "instrument_class": "timsTOF",
        "counts": {**tot, "molecules": all_mols.num_rows, "spectra_rows": total_rows},
        "files": {
            spec_out.name: {"bytes": spec_out.stat().st_size, "sha256": sha256_file(spec_out)},
            mol_out.name: {"bytes": mol_out.stat().st_size, "sha256": sha256_file(mol_out)},
        },
        "shard_records": recs,
    }
    (out_dir / f"{name}_record.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(
        f"Merged Track 2: {all_mols.num_rows:,} molecules, {total_rows:,} spectra "
        f"({spec_out.stat().st_size / 1e6:.1f} MB) -> {spec_out}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("track1-store")
    p1.add_argument("--manifest", required=True)
    p1.add_argument("--ckpt", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--shard-idx", type=int, default=0)
    p1.add_argument("--num-shards", type=int, default=1)
    p1.add_argument("--device", default="cuda")
    p1.add_argument("--batch", type=int, default=64)
    p1.add_argument("--workers", type=int, default=4)
    p1.add_argument("--gpu-procs", type=int, default=2)

    m1 = sub.add_parser("merge-track1")
    m1.add_argument("--shards", nargs="+", required=True)
    m1.add_argument("--out", required=True)

    p2 = sub.add_parser("track2-table")
    p2.add_argument("--structures", required=True)
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--shard-idx", type=int, default=0)
    p2.add_argument("--num-shards", type=int, default=1)
    p2.add_argument("--device", default="cuda")
    p2.add_argument("--batch", type=int, default=64)
    p2.add_argument("--workers", type=int, default=4)
    p2.add_argument("--gpu-procs", type=int, default=2)
    p2.add_argument("--clean-workers", type=int, default=8)

    m2 = sub.add_parser("merge-track2")
    m2.add_argument("--shards", nargs="+", required=True)
    m2.add_argument("--out", required=True)
    m2.add_argument("--name", default="simulated_timstof_s2_arm3")

    args = ap.parse_args()
    {
        "track1-store": cmd_track1_store,
        "merge-track1": cmd_merge_track1,
        "track2-table": cmd_track2_table,
        "merge-track2": cmd_merge_track2,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
