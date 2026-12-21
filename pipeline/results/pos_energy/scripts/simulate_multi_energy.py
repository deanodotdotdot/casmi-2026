"""Multi-energy GPU GLACIER simulation worker writing native simulations/v1 stores per energy.

Runs on Google Colab GPUs (or locally) with:
  - TF32 disabled (`allow_tf32 = False`) for exact 0.99995+ GPU-CPU parity
  - Non-daemonic `--gpu-procs 2` spawn workers + automatic `< 24 GiB` host-RAM guard for T4
  - Output partitioned by `<out>/<instrument>/e<int>/part-00000.parquet` + `record.json` so
    `pipeline.isomer_rank.simulated.store_lookup(..., energy=e, instrument=inst)` reads each
    energy store natively with SHA-256 + energy + instrument checks.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.glacier import STORE_TOP  # noqa: E402
from pipeline.results.timstof_downstream.scripts.simulate_downstream import (  # noqa: E402
    SIM_V1_SCHEMA,
    log,
    normalize_many,
    run_parallel_gpu,
    sha256_file,
)


def run_multi_energy(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ckpt_sha = sha256_file(Path(args.ckpt))
    t = pq.read_table(args.manifest)
    smis = t.column("smiles").to_pylist()
    keys = t.column("molecule_key").to_pylist()
    energies = t.column("energy").to_pylist()
    insts = t.column("instrument").to_pylist()
    log(f"Multi-energy simulation: {len(smis):,} jobs (ckpt={ckpt_sha[:12]}...)")

    # Deduplicate RDKit normalization across energies of the same SMILES (4x faster prep!)
    uniq_smis = sorted(set(smis))
    norm_vals = normalize_many(uniq_smis, workers=max(1, min(8, os.cpu_count() or 4)))
    norm_map = dict(zip(uniq_smis, norm_vals))

    valid_jobs: list[tuple[int, str, float, str, int]] = []
    gsmi_by_i: list[str | None] = [None] * len(smis)
    for i, s in enumerate(smis):
        gs, nat = norm_map[s]
        gsmi_by_i[i] = gs
        if gs is not None:
            valid_jobs.append((i, gs, float(energies[i]), str(insts[i]), nat))

    # Sort by (heavy_atoms, glacier_smiles, instrument, energy) so all 4 energies of each molecule
    # share DataLoader worker LRU feature cache!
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
    log(f"GPU simulation complete: {sim_timing}")

    # Partition into native simulations/v1 stores by (instrument, energy)
    by_ie: dict[tuple[str, float], list[int]] = {}
    for i, (inst, ev) in enumerate(zip(insts, energies)):
        by_ie.setdefault((str(inst), float(ev)), []).append(i)

    stores_written = {}
    empty_z = np.zeros(0, dtype=np.float32)
    for (inst, ev), rows in sorted(by_ie.items()):
        etag = f"e{int(round(ev))}"
        store_dir = out_dir / inst / etag
        store_dir.mkdir(parents=True, exist_ok=True)
        out_mkey = [keys[i] for i in rows]
        out_smi = [smis[i] for i in rows]
        out_gsmi = [gsmi_by_i[i] for i in rows]
        out_add = ["[M+H]+"] * len(rows)
        out_en = [ev] * len(rows)
        out_in = [inst] * len(rows)
        out_mz, out_it, out_pm = [], [], []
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
        ).replace_schema_metadata(
            {
                "glacier_sha256": ckpt_sha,
                "adduct": "[M+H]+",
                "energy": str(float(ev)),
                "instrument": inst,
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        part_path = store_dir / "part-00000.parquet"
        pq.write_table(tbl, part_path, compression="zstd")
        store_rec = {
            "contract": "simulations/v1",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint_sha256": ckpt_sha,
            "adduct": "[M+H]+",
            "energy_ev": float(ev),
            "instrument": inst,
            "rows": len(rows),
            "empty": n_empty,
            "bytes": part_path.stat().st_size,
        }
        (store_dir / "record.json").write_text(json.dumps(store_rec, indent=2) + "\n")
        stores_written[f"{inst}/{etag}"] = store_rec

    rec = {
        "what": "Experiment 0 multi-energy GPU simulations/v1 output",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": ckpt_sha,
        "adduct": "[M+H]+",
        "simulation_timing": sim_timing,
        "stores": stores_written,
        "total_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"Multi-energy simulation wrote {len(stores_written)} stores in {rec['total_seconds']} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    run_multi_energy(ap.parse_args())


if __name__ == "__main__":
    main()
