"""Prepare Track 1 (ranking-stage shortlist SMILES) and Track 2 (neutral annotated structures) manifests.

Track 1 manifest:
  Collects every unique candidate SMILES in the top-100 GLACIER shortlists across all six evaluation datasets:
    - Enveda natural products (171, timsTOF)
    - TIMS Bench plant standards (17, timsTOF)
    - Public natural products (3,332, Orbitrap/QTOF)
    - GNPS timsTOF stress (8,033, timsTOF)
    - CASMI 2022 transfer (468, Orbitrap)
    - CASMI 2017 (164, Orbitrap/QTOF)
  Builds `(smiles, molecule_key, energy=35.0, instrument)` jobs for:
    - `timsTOF` on all unique shortlist SMILES (Kaggle's exact inference instrument)
    - `Orbitrap` on the unique shortlist SMILES of the Orbitrap/NP+CASMI datasets (matched-instrument check)

Track 2 manifest:
  Reads `/home/dean/mass-spec/build/glacier/structures.parquet` (831,511 annotated structures without a public spectrum),
  filters `net_charge(smiles) == 0` identically to `pipeline/results/simulated_finetune/scripts/training_table.py`, and
  writes `structures_neutral.parquet` (~815,650 structures) plus zero-leakage verification against `final_slice_t1.txt`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
W30B = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/runs")
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
    "casmi2022_transfer",
    "casmi2017",
)
ORBITRAP_DATASETS = ("public_natural_products", "casmi2022_transfer", "casmi2017")


def _neutral_chunk(smiles_list: list[str]) -> list[bool]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        out.append(m is not None and Chem.GetFormalCharge(m) == 0)
    return out


def build_track1_manifest(out_dir: Path) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    smi_to_key: dict[str, str] = {}
    timstof_smis: set[str] = set()
    orbitrap_smis: set[str] = set()
    per_ds = {}

    for ds in DATASETS:
        p = W30B / ds / "ranked.parquet"
        src = "water_final30b"
        if not p.exists():
            alt = OUT / "timstof_downstream" / "runs" / "baseline_0425" / ds / "ranked.parquet"
            if alt.exists():
                p = alt
                src = "baseline_0425"
            else:
                p = CAPTURES / ds / "stage" / "ranked.parquet"
                src = "vendor_capture"
        t = pq.read_table(p, columns=["molecule_id", "key", "smiles", "simulated"])
        df = t.to_pandas()
        sub = df[df["simulated"].notna()]
        smis = sub["smiles"].dropna().tolist()
        keys = sub.loc[sub["smiles"].notna(), "key"].tolist()
        for s, k in zip(smis, keys):
            if s not in smi_to_key:
                smi_to_key[s] = str(k)
        uniq = set(smis)
        timstof_smis |= uniq
        if ds in ORBITRAP_DATASETS:
            orbitrap_smis |= uniq
        per_ds[ds] = {
            "source": src,
            "path": str(p),
            "molecules": int(df["molecule_id"].nunique()),
            "rows_with_simulated": int(len(sub)),
            "unique_smiles": len(uniq),
        }

    # Also include vendor_capture shortlists for the 5 datasets if any candidate differed slightly from water_final30b
    extra_vendor = 0
    for ds in DATASETS:
        vp = CAPTURES / ds / "stage" / "ranked.parquet"
        if vp.exists():
            t = pq.read_table(vp, columns=["key", "smiles", "simulated"])
            df = t.to_pandas()
            sub = df[df["simulated"].notna()]
            for s, k in zip(sub["smiles"].dropna().tolist(), sub.loc[sub["smiles"].notna(), "key"].tolist()):
                if s not in smi_to_key:
                    smi_to_key[s] = str(k)
                if s not in timstof_smis:
                    timstof_smis.add(s)
                    extra_vendor += 1
                if ds in ORBITRAP_DATASETS:
                    orbitrap_smis.add(s)

    rows_smi: list[str] = []
    rows_key: list[str] = []
    rows_inst: list[str] = []
    rows_energy: list[float] = []

    for s in sorted(timstof_smis):
        rows_smi.append(s)
        rows_key.append(smi_to_key[s])
        rows_inst.append("timsTOF")
        rows_energy.append(35.0)
    for s in sorted(orbitrap_smis):
        rows_smi.append(s)
        rows_key.append(smi_to_key[s])
        rows_inst.append("Orbitrap")
        rows_energy.append(35.0)

    table = pa.table(
        {
            "smiles": pa.array(rows_smi, pa.string()),
            "molecule_key": pa.array(rows_key, pa.string()),
            "energy": pa.array(rows_energy, pa.float32()),
            "instrument": pa.array(rows_inst, pa.string()),
        }
    )
    manifest_path = out_dir / "manifest.parquet"
    pq.write_table(table, manifest_path, compression="zstd")
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": str(manifest_path),
        "total_jobs": table.num_rows,
        "timstof_smiles": len(timstof_smis),
        "orbitrap_smiles": len(orbitrap_smis),
        "extra_vendor_shortlist_smiles": extra_vendor,
        "per_dataset": per_ds,
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / "manifest_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[Track 1] Wrote {table.num_rows:,} simulation jobs ({len(timstof_smis):,} timsTOF + {len(orbitrap_smis):,} Orbitrap) -> {manifest_path} ({rec['seconds']} s)")
    return rec


def build_track2_manifest(out_dir: Path, processes: int = 16) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    src = INPUTS / "glacier" / "structures.parquet"
    t = pq.read_table(src, columns=["molecule_key", "smiles", "exact_mass"])
    keys = t.column("molecule_key").to_pylist()
    smis = t.column("smiles").to_pylist()
    masses = t.column("exact_mass").to_pylist()

    # Check held-out list hygiene
    held_out_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    held_out = {x.strip() for x in held_out_path.read_text().splitlines() if x.strip()} if held_out_path.exists() else set()

    chunk_size = 8192
    chunks = [smis[i : i + chunk_size] for i in range(0, len(smis), chunk_size)]
    with get_context("spawn").Pool(processes) as pool:
        masks = pool.map(_neutral_chunk, chunks)
    flat_mask = [b for sub in masks for b in sub]

    keep_k, keep_s, keep_m = [], [], []
    n_charged = 0
    n_held_out = 0
    for k, s, m, ok in zip(keys, smis, masses, flat_mask):
        if k in held_out:
            n_held_out += 1
            continue
        if not ok:
            n_charged += 1
            continue
        keep_k.append(k)
        keep_s.append(s)
        keep_m.append(m)

    out_t = pa.table(
        {
            "molecule_key": pa.array(keep_k, pa.string()),
            "smiles": pa.array(keep_s, pa.string()),
            "exact_mass": pa.array(keep_m, pa.float64()),
        }
    )
    out_path = out_dir / "structures_neutral.parquet"
    pq.write_table(out_t, out_path, compression="zstd")
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(src),
        "input_structures": len(keys),
        "dropped_charged_or_invalid": n_charged,
        "dropped_held_out": n_held_out,
        "kept_neutral_structures": out_t.num_rows,
        "total_simulations_3_energies": out_t.num_rows * 3,
        "energies_ev": [20.0, 40.0, 60.0],
        "instrument": "timsTOF",
        "merge_weights_enveda": [0.507, 0.331, 0.162],
        "out": str(out_path),
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / "structures_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[Track 2] Wrote {out_t.num_rows:,} neutral structures ({n_charged:,} charged dropped, {n_held_out} held-out dropped) -> {out_path} ({rec['seconds']} s)")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "timstof_downstream"))
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--only-track1", action="store_true")
    args = ap.parse_args()
    base = Path(args.out)
    build_track1_manifest(base / "track1")
    if not args.only_track1:
        build_track2_manifest(base / "track2", processes=args.processes)


if __name__ == "__main__":
    main()
