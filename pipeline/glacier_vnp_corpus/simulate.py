"""GPU (or CPU) simulator of the Track Y2 corpus: GLACIER v2 [M+H]+ and [M-H]- at 20/40/60 eV plus the stepped merge.

For each structure row it featurizes the GLACIER canonical SMILES once and runs every requested polarity's model on
the same features (s3_arm3_v2.pt for [M+H]+, s3_neg_v2.pt for [M-H]-, instrument "timsTOF", TF32 off). Per polarity
it stores, for each of 20, 40 and 60 eV, the 64 strongest binned peaks (m/z ascending, base peak 1) and the stepped
spectrum: the three energies merged with the Enveda weights (20: 0.507, 40: 0.331, 60: 0.162) in 0.01 Da bins,
the 100 strongest peaks (exactly `simulate_coconut_parents.compact_merge204060`, so the stepped spectra are on the
same footing as the installed 839k COCONUT parent store).

Discipline (as `pipeline/glacier/simulate_coconut_parents.py`): in-process featurization (no tensors cross a process
boundary), Graphormer-deduplicated multi-energy batches with the heavy-molecule OOM guard, atomic chunk writes
(`.tmp` -> `os.replace`) so a rerun skips finished chunks, a chunk-0 CU projection watchdog over the rows still to do, a continuous
wall-clock guard, SIGINT/SIGTERM -> clean abort manifest (exit 2). After every chunk the shard's finished chunks are
appended to `shard_XX_of_YY.tar`, so a download after a timeout still gets every finished chunk.

  python -I pipeline/glacier_vnp_corpus/simulate.py --structures S.parquet --out-dir OUT --shard-idx 0 --num-shards 3
         [--polarities pos,neg] [--smoke-n 1000] [--device cuda] [--gpu-type H100]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import tarfile
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.glacier import merge_rows, strongest
from pipeline.glacier.simulate_coconut_parents import compact_merge204060, effective_mol_step, select_shard_indices
from pipeline.glacier.timstof import (
    features_of,
    load_checkpoint,
    prepare_dedup,
    simulable_smiles,
    to_device,
    validate_batch_indices,
)
from pipeline.isomer_rank.simulated import ENVEDA_MERGE_WEIGHTS

SCHEMA_VERSION = "glacier_vnp_corpus_spectra/v1"
ADDUCT = {"pos": "[M+H]+", "neg": "[M-H]-"}
ENERGIES = tuple(float(e) for e, _ in ENVEDA_MERGE_WEIGHTS)  # (20, 40, 60)
TOP_K_ENERGY = 64
TOP_K_STEPPED = 100
DEFAULT_CHUNK = 2000
DEFAULT_BATCH = 96

_F32L = pa.list_(pa.float32())
OUT_SCHEMA = pa.schema(
    [("row", pa.int64()), ("child_ik14", pa.string()), ("polarity", pa.string()), ("ok", pa.bool_())]
    + [(f"{k}_{int(e)}", _F32L) for e in ENERGIES for k in ("mz", "in")]
    + [("mz_stepped", _F32L), ("in_stepped", _F32L)]
)

_INTERRUPTED = False
# A batch that fails index validation (ValueError) or runs out of GPU memory is retried one molecule at a time.
_RETRY_ERRORS: tuple[type[BaseException], ...] = (ValueError, getattr(torch.cuda, "OutOfMemoryError", ValueError))


def _on_signal(signum: int, _frame: Any) -> None:
    global _INTERRUPTED
    _INTERRUPTED = True
    print(f"[simulate] caught signal {signum}; finishing the current chunk and stopping", flush=True)


def top_k_normalized(mz: np.ndarray, it: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k strongest peaks (after `strongest`), m/z ascending, base peak 1.0, float32."""
    mz, it = strongest(mz, it)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    if len(mz) > k:
        o = np.sort(np.argsort(-it, kind="stable")[:k])
        mz, it = mz[o], it[o]
    o = np.argsort(mz, kind="mergesort")
    mz, it = np.asarray(mz[o], np.float64), np.asarray(it[o], np.float64)
    mx = float(it.max())
    if np.isfinite(mx) and mx > 0:
        it = it / mx
    return mz.astype(np.float32), it.astype(np.float32)


def _empty() -> dict[str, np.ndarray]:
    z = np.zeros(0, np.float32)
    out = {f"{k}_{int(e)}": z for e in ENERGIES for k in ("mz", "in")}
    out.update({"mz_stepped": z, "in_stepped": z})
    return out


def _forward(model, feats: list[dict], adduct: str, device: str) -> list[dict[str, np.ndarray]]:
    """One deduplicated multi-energy forward pass for a group of featurized molecules on one model."""
    inten_insts = getattr(model, "inten_instruments", ())
    upper, nbins = float(model.upper_limit), int(model.num_bins)
    per = model.shifts * model.output_size
    n_e = len(ENERGIES)
    mol_idx = [u for u in range(len(feats)) for _ in ENERGIES]
    energies = [e for _ in feats for e in ENERGIES]
    cpu_batch = prepare_dedup(feats, mol_idx, energies, [adduct] * len(mol_idx), ["timsTOF"] * len(mol_idx), inten_insts)
    validate_batch_indices(cpu_batch, model)
    batch = to_device(cpu_batch, device)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        pred = model.forward(
            batch["graphormer"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
            root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
            adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
            adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
            instruments=batch["instruments"], inten_instruments=batch.get("inten_instruments"),
            is_timstof=batch.get("is_timstof"), unique_graphormer=batch.get("unique_graphormer"),
            mol_idx=batch.get("mol_idx"),
        )
        output = pred["inten_pred_end_to_end"]["output"].detach().cpu().numpy()
        frag_counts = pred["frags_pred"]["fragment_count"].detach().cpu().numpy()
    out = []
    for u in range(len(feats)):
        rec: dict[str, np.ndarray] = {}
        parts = []
        for j, (ev, w) in enumerate(ENVEDA_MERGE_WEIGHTS):
            r = u * n_e + j
            n_fr = int(frag_counts[r])
            spec = output[r, : n_fr * per, :].astype(np.float64)
            mz_e, it_e = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
            parts.append((mz_e, it_e, float(w)))
            rec[f"mz_{int(ev)}"], rec[f"in_{int(ev)}"] = top_k_normalized(mz_e, it_e, TOP_K_ENERGY)
        rec["mz_stepped"], rec["in_stepped"] = compact_merge204060(parts, top_k=TOP_K_STEPPED)
        out.append(rec)
    del cpu_batch, batch, pred
    return out


def simulate_smiles(models: dict[str, Any], smiles: Sequence[str], *, device: str = "cpu",
                    batch_size: int = DEFAULT_BATCH) -> tuple[dict[str, list[dict[str, np.ndarray]]], np.ndarray]:
    """Spectra of every SMILES for every polarity in `models` (featurized once). Returns ({pol: [rec per smiles]},
    ok mask). A molecule that cannot be featurized, or whose batch fails index validation alone, gets empty spectra."""
    n = len(smiles)
    max_deg = min(int(m.root_module.graph_node_feature.degree_encoder.num_embeddings) for m in models.values())
    items = []
    for i, s in enumerate(smiles):
        c = simulable_smiles(s, adduct="[M+H]+", max_degree=max_deg)
        if c is None:
            continue
        try:
            f = features_of(c)
        except Exception:  # noqa: BLE001
            continue
        items.append((int(f["masses"].shape[0]), c, i, f))
    items.sort(key=lambda x: (x[0], x[1], x[2]))
    res = {p: [_empty() for _ in range(n)] for p in models}
    ok = np.zeros(n, bool)
    base = 1 if batch_size <= 1 else max(1, int(batch_size) // len(ENERGIES))
    pos = 0
    while pos < len(items):
        end = min(len(items), pos + base)
        step = effective_mol_step(base, items[end - 1][0])
        group = items[pos : pos + step]
        pos += len(group)
        feats = [g[3] for g in group]
        try:
            outs = {p: _forward(m, feats, ADDUCT[p], device) for p, m in models.items()}
        except _RETRY_ERRORS:
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            outs = {p: [] for p in models}
            for g in group:  # isolate the molecule that breaks the batch; it gets empty spectra
                try:
                    single = {p: _forward(m, [g[3]], ADDUCT[p], device)[0] for p, m in models.items()}
                except _RETRY_ERRORS:
                    single = {p: None for p in models}
                    if str(device).startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                for p in models:
                    outs[p].append(single[p])
        for k, g in enumerate(group):
            recs = {p: outs[p][k] for p in models}
            if any(r is None for r in recs.values()):
                continue
            for p in models:
                res[p][g[2]] = recs[p]
            ok[g[2]] = True
        del feats, outs
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res, ok


def _chunk_table(rows: np.ndarray, iks: list[str], res: dict[str, list[dict]], ok: np.ndarray) -> pa.Table:
    cols: dict[str, list] = {f.name: [] for f in OUT_SCHEMA}
    for p in sorted(res):
        for i, (r, ik) in enumerate(zip(rows.tolist(), iks)):
            rec = res[p][i]
            nonempty = bool(ok[i]) and len(rec["mz_stepped"]) > 0
            cols["row"].append(int(r))
            cols["child_ik14"].append(ik)
            cols["polarity"].append(p)
            cols["ok"].append(nonempty)
            for k in OUT_SCHEMA.names[4:]:
                cols[k].append(rec[k].tolist())
    return pa.table(cols, schema=OUT_SCHEMA)


def _append_tar(tar_path: Path, files: Sequence[Path]) -> None:
    with tarfile.open(tar_path, "a") as tf:
        have = set(tf.getnames())
        for f in files:
            if f.name not in have:
                tf.add(f, arcname=f.name)


def run_shard(*, structures: Path, out_dir: Path, shard_idx: int = 0, num_shards: int = 1,
              polarities: Sequence[str] = ("pos", "neg"), pos_ckpt: Path | None = None, neg_ckpt: Path | None = None,
              chunk_size: int = DEFAULT_CHUNK, batch_size: int = DEFAULT_BATCH, device: str = "cuda",
              gpu_type: str = "L4", smoke_n: int | None = None, skip_chunks: Sequence[int] = (),
              max_shard_minutes: float = 170.0, max_total_cu: float = 100.0, expect_sha256: str | None = None,
              label: str | None = None, parallel_on_gpu: bool = False) -> dict[str, Any]:
    """Simulate one strided shard of `structures`. With `parallel_on_gpu`, the `num_shards` processes run at the same
    time on one GPU, so the CU projection counts the projected wall time once instead of `num_shards` times."""
    global _INTERRUPTED
    _INTERRUPTED = False
    prev = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    tag = label or f"shard_{shard_idx:02d}_of_{num_shards:02d}"
    sdir = Path(out_dir) / tag
    sdir.mkdir(parents=True, exist_ok=True)
    tar_path = Path(out_dir) / f"{tag}.tar"
    try:
        if expect_sha256:
            import hashlib

            h = hashlib.sha256(Path(structures).read_bytes()).hexdigest()
            if h != expect_sha256:
                raise ValueError(f"structures SHA-256 {h} != expected {expect_sha256}")
        t = pq.read_table(structures, columns=["row", "child_ik14", "child_smiles"])
        idx = select_shard_indices(t.num_rows, shard_idx, num_shards)
        if smoke_n is not None:
            idx = idx[: int(smoke_n)]
        t = t.take(pa.array(idx))
        rows = t.column("row").to_numpy()
        iks = t.column("child_ik14").to_pylist()
        smis = t.column("child_smiles").to_pylist()
        dev = device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
        ckpts = {"pos": pos_ckpt, "neg": neg_ckpt}
        models = {}
        for p in polarities:
            if ckpts[p] is None:
                raise ValueError(f"polarity {p} needs its checkpoint")
            models[p] = load_checkpoint(ckpts[p], threads=1, device=dev)
            models[p].eval()
        gpu_type = detect_gpu_type(dev) if gpu_type == "auto" else gpu_type
        rate = float(APPROX_CU_PER_HR.get(gpu_type.upper(), max(APPROX_CU_PER_HR.values())))
        n = len(rows)
        n_chunks = (n + chunk_size - 1) // chunk_size
        skip = set(int(c) for c in skip_chunks)

        def _done(ci: int) -> bool:
            cp = sdir / f"chunk_{ci:04d}.parquet"
            return ci in skip or (cp.is_file() and cp.stat().st_size > 0)

        # rows this run still has to compute (a resumed shard projects only these)
        n_remaining = sum(min(n, (ci + 1) * chunk_size) - ci * chunk_size for ci in range(n_chunks) if not _done(ci))
        status, reason, watchdog = "complete", None, None
        n_done = n_comp = n_ok = 0
        comp_sec = 0.0
        chunk_log: list[list[float]] = []
        for ci in range(n_chunks):
            if _INTERRUPTED:
                status, reason = "interrupted", "signal"
                break
            lo, hi = ci * chunk_size, min(n, (ci + 1) * chunk_size)
            cpath = sdir / f"chunk_{ci:04d}.parquet"
            if _done(ci):
                n_done += hi - lo
                continue
            tc = time.time()
            res, ok = simulate_smiles(models, smis[lo:hi], device=dev, batch_size=batch_size)
            tab = _chunk_table(rows[lo:hi], iks[lo:hi], res, ok)
            tmp = cpath.with_suffix(".parquet.tmp")
            pq.write_table(tab, tmp, compression="zstd")
            os.replace(tmp, cpath)
            _append_tar(tar_path, [cpath])
            sec = max(1e-6, time.time() - tc)
            comp_sec += sec
            chunk_log.append([int(ci), int(hi - lo), round(sec, 3)])
            n_comp += hi - lo
            n_done += hi - lo
            n_ok += int(ok.sum())
            print(f"[simulate] {tag} chunk {ci + 1}/{n_chunks}: {hi - lo} mols in {sec:.1f}s ({(hi - lo) / sec:.2f} mol/s, "
                  f"{len(models)} polarities), ok {int(ok.sum())}/{hi - lo}", flush=True)
            if watchdog is None:
                # first computed chunk: project the rows this run still has to compute. Abort only when the projected
                # CU is over `max_total_cu` (a CPU fallback or a far slower GPU). A shard that needs more than one
                # session keeps going: the wall-clock guard below stops it cleanly, and a relaunch resumes it.
                mps = (hi - lo) / sec
                proj_min = n_remaining / mps / 60.0
                proj_cu = proj_min / 60.0 * rate * (1 if parallel_on_gpu else num_shards)
                watchdog = {"chunk_mols": hi - lo, "chunk_sec": round(sec, 2), "mols_per_sec": round(mps, 3),
                            "projected_rows": int(n_remaining), "projected_shard_min": round(proj_min, 1),
                            "projected_total_cu_all_shards": round(proj_cu, 2),
                            "projected_over_session_minutes": bool(proj_min > max_shard_minutes),
                            "gpu_type": gpu_type, "cu_per_hr": rate, "max_shard_minutes": max_shard_minutes,
                            "max_total_cu": max_total_cu}
                print(f"[watchdog] {json.dumps(watchdog)}", flush=True)
                if smoke_n is None and proj_cu > max_total_cu:
                    status, reason = "aborted_budget", f"projected {proj_cu:.1f} CU over the cap {max_total_cu}"
                    break
            if (time.time() - t0) / 60.0 > max_shard_minutes and ci + 1 < n_chunks:
                status, reason = "aborted_wallclock", f"elapsed over {max_shard_minutes} min"
                break
        el = time.time() - t0
        man = {
            "schema_version": SCHEMA_VERSION, "status": status, "abort_reason": reason, "shard_idx": shard_idx,
            "num_shards": num_shards, "parallel_on_gpu": bool(parallel_on_gpu), "polarities": list(models), "adducts": {p: ADDUCT[p] for p in models},
            "instrument": "timsTOF", "energies_ev": list(ENERGIES), "merge_weights": [list(x) for x in ENVEDA_MERGE_WEIGHTS],
            "top_k_energy": TOP_K_ENERGY, "top_k_stepped": TOP_K_STEPPED, "structures": str(structures),
            "smoke_n": smoke_n, "n_shard_rows": int(n), "n_chunks": int(n_chunks), "chunk_size": int(chunk_size),
            "n_done": int(n_done), "n_remaining_at_start": int(n_remaining), "n_computed": int(n_comp), "n_ok_computed": int(n_ok), "batch_size": int(batch_size),
            "device": dev, "gpu_name": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
            "elapsed_sec": round(el, 1), "compute_sec": round(comp_sec, 1),
            "mols_per_sec": round(n_comp / comp_sec, 3) if comp_sec > 0 else 0.0,
            "chunks_computed": chunk_log,
            "gpu_type": gpu_type, "cu_per_hr": rate,
            "estimated_cu_this_shard": round(el / 3600.0 * rate, 3), "watchdog": watchdog,
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
            "checkpoints": {p: str(ckpts[p]) for p in models},
        }
        mpath = Path(out_dir) / f"{tag}.manifest.json"
        tmpm = mpath.with_suffix(".json.tmp")
        tmpm.write_text(json.dumps(man, indent=2) + "\n")
        os.replace(tmpm, mpath)
        return man
    finally:
        signal.signal(signal.SIGINT, prev[0])
        signal.signal(signal.SIGTERM, prev[1])


def detect_gpu_type(device: str) -> str:
    """H100 / A100 / L4 / T4 from the CUDA device name (the CU-rate key); the dearest known rate when unknown."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return "CPU"
    name = torch.cuda.get_device_name(0).upper()
    for g in ("H100", "A100", "L4", "T4"):
        if g in name:
            return g
    return max(APPROX_CU_PER_HR, key=APPROX_CU_PER_HR.get)


def _parse_chunks(spec: str) -> list[int]:
    out: list[int] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--structures", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--polarities", default="pos,neg")
    ap.add_argument("--pos-ckpt", type=Path, default=None)
    ap.add_argument("--neg-ckpt", type=Path, default=None)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-type", default="auto", help="CU-rate key (H100, A100, L4, T4) or auto (from the device name)")
    ap.add_argument("--label", default=None, help="output name (default shard_XX_of_YY)")
    ap.add_argument("--smoke-n", type=int, default=None)
    ap.add_argument("--skip-chunks", default="", help="finished chunk ids to skip, e.g. 0-11,14")
    ap.add_argument("--max-shard-minutes", type=float, default=170.0, help="wall-clock guard: stop cleanly after this")
    ap.add_argument("--max-total-cu", type=float, default=100.0, help="abort after chunk 0 if the remaining rows project over this")
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--parallel-on-gpu", action="store_true",
                    help="the --num-shards processes share one GPU at the same time (CU projection counts wall time once)")
    a = ap.parse_args(argv)
    pols = [p.strip() for p in a.polarities.split(",") if p.strip()]
    if any(p not in ADDUCT for p in pols):
        raise SystemExit(f"--polarities must be from {sorted(ADDUCT)}")
    man = run_shard(structures=a.structures, out_dir=a.out_dir, shard_idx=a.shard_idx, num_shards=a.num_shards,
                    polarities=pols, pos_ckpt=a.pos_ckpt, neg_ckpt=a.neg_ckpt, chunk_size=a.chunk_size,
                    batch_size=a.batch_size, device=a.device, gpu_type=a.gpu_type, smoke_n=a.smoke_n,
                    skip_chunks=_parse_chunks(a.skip_chunks), max_shard_minutes=a.max_shard_minutes,
                    max_total_cu=a.max_total_cu, expect_sha256=a.expect_sha256, label=a.label,
                    parallel_on_gpu=a.parallel_on_gpu)
    print(json.dumps(man, indent=2), flush=True)
    return 0 if man["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
