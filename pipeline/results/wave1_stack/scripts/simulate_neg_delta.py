"""Self-contained batched non-TF32 fp32 GPU simulator for negative-mode delta manifests.

Reads `(glacier_smiles, adduct, energy, instrument, heavy_atoms)` parquet, simulates with native negative-mode
`TrainableGLACIER` (TF32 off, `--gpu-procs 2` non-daemonic spawn workers with `< 24 GiB` RAM guard), and writes
a compact zstd parquet store `(glacier_smiles, adduct, energy, instrument, mz, intensity)` (top 256 peaks).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.glacier import STORE_TOP, merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import features_of, load_checkpoint, prepare, to_device  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


class _NegBatchDataset(torch.utils.data.Dataset):
    def __init__(self, manifest: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = manifest["glacier_smiles"].astype(str).to_numpy()
        self.adducts = manifest["adduct"].astype(str).to_numpy()
        self.energies = manifest["energy"].to_numpy(dtype=np.float64)
        self.instruments = manifest["instrument"].astype(str).to_numpy()
        self.heavy = manifest["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        n, i = len(manifest), 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            while j > i + 1 and int(self.heavy[j - 1]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(np.arange(i, j, dtype=np.int64))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 2048:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> dict:
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        ad = [str(self.adducts[r]) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        return {"rows": rows, "batch": prepare(feats, en, ad, inst, self.inten_instruments)}


@torch.no_grad()
def _run_subset(
    ckpt_path: str,
    manifest: pd.DataFrame,
    device: str,
    batch_size: int,
    workers: int,
    out_npz: Path,
    rank: int,
    q=None,
) -> dict:
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    net = load_checkpoint(ckpt_path, threads=4 if device == "cpu" else None, device=device)
    ds = _NegBatchDataset(manifest, batch_size, net.inten_instruments)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=None, shuffle=False, num_workers=workers,
        prefetch_factor=2 if workers else None, persistent_workers=False,
    )
    sm_arr = manifest["glacier_smiles"].astype(str).to_numpy()
    ad_arr = manifest["adduct"].astype(str).to_numpy()
    en_arr = manifest["energy"].to_numpy(dtype=np.float64)
    in_arr = manifest["instrument"].astype(str).to_numpy()
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size

    keys: list[tuple[str, str, float, str]] = []
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    off = np.zeros(len(manifest) + 1, dtype=np.int64)
    cursor, entry_i = 0, 0
    t0, t_last, done, total = time.time(), time.time(), 0, len(manifest)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in loader:
            rows = item["rows"]
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64)
            i_np = i_t.detach().cpu().numpy().astype(np.float64)
            c_np = counts_t.detach().cpu().numpy()

            bmz, bit = [], []
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                mz32 = mz.astype(np.float32)
                it32 = it.astype(np.float32)
                keys.append((str(sm_arr[r]), str(ad_arr[r]), float(en_arr[r]), str(in_arr[r])))
                cursor += len(mz32)
                off[entry_i + 1] = cursor
                entry_i += 1
                bmz.append(mz32)
                bit.append(it32)
            if bmz:
                mz_chunks.append(np.concatenate(bmz))
                it_chunks.append(np.concatenate(bit))
            done += len(rows)
            if time.time() - t_last >= 30.0 or done == total:
                el = time.time() - t0
                log(f"  [neg w{rank}] {done:,} / {total:,} ({done / max(el, 1e-6):.1f} sims/s, {el:.1f}s)")
                t_last = time.time()

    all_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    np.savez(out_npz, mz=all_mz, it=all_it, off=off[: entry_i + 1])
    meta_p = Path(str(out_npz) + ".meta.pkl")
    el = time.time() - t0
    timing = {
        "worker_id": rank,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "simulations": total,
        "seconds": round(el, 2),
        "simulations_per_second": round(total / max(el, 1e-6), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0,
    }
    with open(meta_p, "wb") as f:
        pickle.dump({"keys": keys, "timing": timing}, f, protocol=pickle.HIGHEST_PROTOCOL)
    res = {"rank": rank, "npz": str(out_npz), "meta": str(meta_p), "timing": timing}
    if q is not None:
        q.put(res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(args.manifest).drop_duplicates(
        subset=["glacier_smiles", "adduct", "energy", "instrument"]
    ).sort_values(["heavy_atoms", "glacier_smiles", "instrument", "adduct", "energy"], kind="mergesort").reset_index(drop=True)

    gpu_procs, workers = int(args.gpu_procs), int(args.workers)
    if gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available():
        host_ram_gb = 0.0
        try:
            with open("/proc/meminfo", encoding="utf-8") as mf:
                for line in mf:
                    if line.startswith("MemTotal:"):
                        host_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                        break
        except OSError:
            pass
        if 0.0 < host_ram_gb < 24.0:
            gpu_procs, workers = 1, min(workers, 2)

    log(f"Simulating {len(manifest):,} negative delta jobs (device={args.device}, gpu_procs={gpu_procs})")
    if gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available() and len(manifest) >= gpu_procs * 2:
        ctx = get_context("spawn")
        q = ctx.Queue()
        procs = []
        per_w = max(1, workers // gpu_procs)
        for r in range(gpu_procs):
            sub_m = manifest.iloc[r::gpu_procs].reset_index(drop=True)
            tmp_npz = out_p.parent / f"_negw_{r}.npz"
            p = ctx.Process(target=_run_subset, args=(str(args.ckpt), sub_m, args.device, args.batch, per_w, tmp_npz, r, q), daemon=False)
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"negative GPU worker(s) exited non-zero: {bad}")
        results = sorted([q.get_nowait() for _ in range(gpu_procs)], key=lambda d: d["rank"])
    else:
        results = [_run_subset(str(args.ckpt), manifest, args.device, args.batch, workers, out_p.parent / "_negw_0.npz", 0, None)]

    gs_l, ad_l, en_l, in_l, mz_l, it_l = [], [], [], [], [], []
    w_timings = []
    for res in results:
        npz_p, meta_p = Path(res["npz"]), Path(res["meta"])
        try:
            d = np.load(npz_p)
            mz_r, it_r, off_r = d["mz"], d["it"], d["off"]
            with open(meta_p, "rb") as f:
                meta = pickle.load(f)
            w_timings.append(meta["timing"])
            for idx, (gs, ad, en, ins) in enumerate(meta["keys"]):
                a, b = int(off_r[idx]), int(off_r[idx + 1])
                gs_l.append(gs)
                ad_l.append(ad)
                en_l.append(float(en))
                in_l.append(ins)
                mz_l.append(mz_r[a:b])
                it_l.append(it_r[a:b])
        finally:
            npz_p.unlink(missing_ok=True)
            meta_p.unlink(missing_ok=True)

    tbl = pa.table({
        "glacier_smiles": pa.array(gs_l, pa.string()),
        "adduct": pa.array(ad_l, pa.string()),
        "energy": pa.array(en_l, pa.float64()),
        "instrument": pa.array(in_l, pa.string()),
        "mz": pa.array(mz_l, pa.list_(pa.float32())),
        "intensity": pa.array(it_l, pa.list_(pa.float32())),
    })
    tmp = out_p.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.replace(out_p)
    el = round(time.time() - t0, 2)
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sha256_file(Path(args.ckpt)),
        "rows": int(len(tbl)),
        "bytes": out_p.stat().st_size,
        "workers": w_timings,
        "total_seconds": el,
        "simulations_per_second": round(len(tbl) / max(el, 1e-6), 2),
    }
    (out_p.parent / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"Wrote {len(tbl):,} negative delta sims -> {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) in {el}s")


if __name__ == "__main__":
    main()
