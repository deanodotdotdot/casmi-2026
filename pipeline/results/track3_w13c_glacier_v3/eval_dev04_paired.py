"""Paired same-device `dev04` re-simulation & `judge.py` evaluator for W13-C3 GLACIER v3.

Only run AFTER `eval_pg04_gate.py` returns `verdict == "PASS"`.
Reuses W11's verified paired same-device simulation + frozen-negative fusion design:
  - `--mode export-pairs`: exports exact needed `(smiles, energy)` pairs from routed `dev04` plans.
  - `--mode sim`: runs BOTH `base_ckpt` (`s3_arm3_v2.pt`) and `v3_ckpt` (`best.pt`) in one paired
    Colab GPU process (sharing frozen `FRAGMENT_STAGE` proposals when bit-identical), with
    multi-VM sharding (`--num-shards`, `--shard-idx`) and built-in CU/minute watchdog.
  - `--mode judge`: local CPU judge (`--base-sim-out` REQUIRED) evaluating paired `dev04_cube`
    diffs vs `wave_d_s4_t1a_v2_t1c` (0% prior shrinkage, frozen priors, 0 CASMI reads).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
if len(_HERE.parents) > 3 and (_HERE.parents[3] / "pipeline").is_dir():
    ROOT = _HERE.parents[3]
else:
    ROOT = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.formula_rank.stage import sha256
from pipeline.glacier.timstof import (
    INTENSITY_STAGE,
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    simulable_smiles,
    to_device,
)
from pipeline.paths import INPUTS

POS_GRID: tuple[float, ...] = (20.0, 35.0, 40.0, 60.0, 80.0)
DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)


def fragment_stage_identical(net_a: TrainableGLACIER, net_b: TrainableGLACIER) -> bool:
    """Return True iff every parameter outside `INTENSITY_STAGE` is bit-exact identical."""
    pa_map = dict(net_a.named_parameters())
    pb_map = dict(net_b.named_parameters())
    for name, p_a in pa_map.items():
        if name.split(".")[0] in INTENSITY_STAGE:
            continue
        p_b = pb_map.get(name)
        if p_b is None or p_a.shape != p_b.shape:
            return False
        if not torch.equal(p_a.detach().cpu(), p_b.detach().cpu()):
            return False
    return True


def _assert_not_cached_store(sim_out_dir: Path) -> None:
    forbidden = (INPUTS / "glacier_v2" / "simulations_pos").resolve()
    out_resolved = sim_out_dir.resolve()
    if out_resolved == forbidden or forbidden in out_resolved.parents:
        raise ValueError(f"Refusing to write into cached {forbidden}; pass a fresh output directory")


@torch.no_grad()
def simulate_pos_pairs_paired(
    base_ckpt_path: Path,
    v3_ckpt_path: Path,
    pairs: list[tuple[str, float]],
    base_out_dir: Path,
    v3_out_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 128,
    smiles_chunk_size: int = 5000,
    shard_idx: int = 0,
    num_shards: int = 1,
    gpu_type: str = "L4",
    max_minutes: float = 45.0,
    max_cu: float = 2.2,
) -> dict[str, Any]:
    """Paired same-device simulation of `(smiles, energy)` for `base` and `v3`."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard_idx={shard_idx} / num_shards={num_shards}")
    _assert_not_cached_store(base_out_dir)
    _assert_not_cached_store(v3_out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)
    v3_out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cu_per_hr = float(APPROX_CU_PER_HR.get(gpu_type, 2.73))
    base_net = TrainableGLACIER.load(base_ckpt_path, device=device).eval()
    v3_net = TrainableGLACIER.load(v3_ckpt_path, device=device).eval()
    shared_frags = fragment_stage_identical(base_net, v3_net)
    max_deg = int(base_net.root_module.graph_node_feature.degree_encoder.num_embeddings)

    evs_by_smi: dict[str, list[float]] = {}
    for s, ev in pairs:
        evs_by_smi.setdefault(str(s), []).append(float(ev))
    uniq_smis = list(evs_by_smi.keys())
    rng = np.random.default_rng(0)
    if len(uniq_smis) > 1:
        uniq_smis = [uniq_smis[int(i)] for i in rng.permutation(len(uniq_smis))]

    chunk_sz = max(1, int(smiles_chunk_size))
    smi_chunks = [uniq_smis[i : i + chunk_sz] for i in range(0, len(uniq_smis), chunk_sz)]
    my_chunks = [(ci, smi_chunks[ci]) for ci in range(shard_idx, len(smi_chunks), num_shards)]
    my_total_pairs = sum(len(evs_by_smi[s]) for _, ch in my_chunks for s in ch)

    stop_flag = {"flag": False}

    def _on_sigint(signum, frame):
        stop_flag["flag"] = True

    prev_sig = signal.signal(signal.SIGINT, _on_sigint)
    aborted = False
    n_done = 0
    counts_by_energy: dict[str, int] = {}

    try:
        for ci, smi_chunk in my_chunks:
            feats_map: dict[str, dict] = {}
            for s in smi_chunk:
                c = simulable_smiles(s, adduct="[M+H]+", max_degree=max_deg)
                if c is not None:
                    try:
                        feats_map[s] = features_of(c)
                    except Exception:
                        pass

            chunk_pairs = [(s, ev) for s in smi_chunk if s in feats_map for ev in evs_by_smi[s]]
            out_base: dict[int, tuple[list[str], list[list[float]], list[list[float]]]] = {}
            out_v3: dict[int, tuple[list[str], list[list[float]], list[list[float]]]] = {}

            for b0 in range(0, len(chunk_pairs), batch_size):
                sub = chunk_pairs[b0 : b0 + batch_size]
                smis_b = [s for s, _ in sub]
                evs_b = [ev for _, ev in sub]
                cpu_b = prepare(
                    [feats_map[s] for s in smis_b],
                    evs_b,
                    ["[M+H]+"] * len(sub),
                    ["timsTOF"] * len(sub),
                    base_net.inten_instruments,
                )
                batch = to_device(cpu_b, device)
                prop = base_net.proposals(batch)
                mb, ib, _, cb = base_net.spectrum_rows(batch, prop=prop)
                mv, iv, _, cv = v3_net.spectrum_rows(batch, prop=prop if shared_frags else None)

                for j, (s, ev) in enumerate(sub):
                    ev_i = int(round(ev))
                    mz_b, it_b = merged(base_net, mb[j], ib[j], int(cb[j].item()))
                    mz_v, it_v = merged(v3_net, mv[j], iv[j], int(cv[j].item()))
                    ob = out_base.setdefault(ev_i, ([], [], []))
                    ob[0].append(s)
                    ob[1].append(mz_b.astype(np.float32).tolist())
                    ob[2].append(it_b.astype(np.float32).tolist())
                    ov = out_v3.setdefault(ev_i, ([], [], []))
                    ov[0].append(s)
                    ov[1].append(mz_v.astype(np.float32).tolist())
                    ov[2].append(it_v.astype(np.float32).tolist())
                    counts_by_energy[str(ev_i)] = counts_by_energy.get(str(ev_i), 0) + 1
                    n_done += 1

                elapsed_m = (time.time() - t0) / 60.0
                if stop_flag["flag"] or elapsed_m >= max_minutes or (elapsed_m / 60.0) * cu_per_hr >= max_cu:
                    aborted = True
                    break

            for ev_i, (s_l, m_l, i_l) in out_base.items():
                pq.write_table(
                    pa.Table.from_pydict({"smiles": s_l, "mz": m_l, "intensity": i_l}),
                    base_out_dir / f"pos_timstof_e{ev_i}_s{shard_idx:02d}_c{ci:04d}.parquet",
                    compression="zstd",
                )
            for ev_i, (s_l, m_l, i_l) in out_v3.items():
                pq.write_table(
                    pa.Table.from_pydict({"smiles": s_l, "mz": m_l, "intensity": i_l}),
                    v3_out_dir / f"pos_timstof_e{ev_i}_s{shard_idx:02d}_c{ci:04d}.parquet",
                    compression="zstd",
                )
            del feats_map
            gc.collect()
            if aborted:
                break
    finally:
        signal.signal(signal.SIGINT, prev_sig)

    for label, ckpt_p, out_d in (("base", base_ckpt_path, base_out_dir), ("v3", v3_ckpt_path, v3_out_dir)):
        man = {
            "label": label,
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": sha256(ckpt_p),
            "shared_fragment_proposals": bool(shared_frags),
            "shard_idx": int(shard_idx),
            "num_shards": int(num_shards),
            "pairs_done": int(n_done),
            "pairs_total_shard": int(my_total_pairs),
            "pairs_total_global": int(len(pairs)),
            "counts_by_energy": counts_by_energy,
            "aborted": bool(aborted),
            "seconds": round(time.time() - t0, 1),
        }
        fname = f"sim_manifest_s{shard_idx:02d}.json" if num_shards > 1 else "sim_manifest.json"
        (out_d / fname).write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("export-pairs", "sim", "judge"), required=True)
    ap.add_argument("--base-ckpt", type=Path, default=None)
    ap.add_argument("--v3-ckpt", type=Path, default=None)
    ap.add_argument("--pairs-file", type=Path, default=None)
    ap.add_argument("--base-sim-out", type=Path, default=None)
    ap.add_argument("--sim-out", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--datasets", default=",".join(DEV_DATASETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smiles-chunk-size", type=int, default=5000)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu-type", default="L4")
    ap.add_argument("--max-sim-minutes", type=float, default=45.0)
    ap.add_argument("--max-sim-cu", type=float, default=2.2)
    args = ap.parse_args(argv)

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.mode == "export-pairs":
        from pipeline.results.track3_w11_glacier_stepped_cho.eval_w11_dev04 import run_export_pairs
        run_export_pairs(ds_list, args.pairs_file)
    elif args.mode == "sim":
        t = pq.read_table(args.pairs_file, columns=["smiles", "energy"])
        pairs = list(zip(t.column("smiles").to_pylist(), t.column("energy").to_pylist()))
        simulate_pos_pairs_paired(
            args.base_ckpt,
            args.v3_ckpt,
            pairs,
            args.base_sim_out,
            args.sim_out,
            device=args.device,
            batch_size=args.batch_size,
            smiles_chunk_size=args.smiles_chunk_size,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            gpu_type=args.gpu_type,
            max_minutes=args.max_sim_minutes,
            max_cu=args.max_sim_cu,
        )
    elif args.mode == "judge":
        from pipeline.results.track3_w11_glacier_stepped_cho.eval_w11_dev04 import run_judge
        if args.base_sim_out is None:
            ap.error("--base-sim-out is REQUIRED in --mode judge for paired same-device evaluation")
        run_judge(args.sim_out, args.base_sim_out, args.out_json, ds_list, processes=args.workers)


if __name__ == "__main__":
    main()
