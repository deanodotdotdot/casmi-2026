"""Phase 0 of exp-w5-conformer-bde (Deep Research idea #28): the cost and the feasibility of the 3D features. CPU only.

Writes pipeline/results/track3_conformer_bde/phase0_cost.json. No model is read; no CASMI file is opened.

  1. Time conformer_bde.featurize (canonical stereo-free SMILES, ETKDGv3 with a time limit, MMFF94s, the features) on
     fixed random samples: the shared pack's real molecules, its simulated molecules, its pool decoys, and the dev04
     cube's candidates (natural-product datasets and GNPS timsTOF stress, folds 0 to 4). Per sample: median, 95th and
     99th percentile, maximum, mean, the share of each status, the heavy-atom count.
  2. Count the molecules that need the features: the pack's structures, the cube's distinct stereo-free structures
     (every development row, and the shortlist rows only), and the production count (the first 100 candidates of the
     placeholder test's 400 molecules, as recorded in pipeline/results/flare/README.md: 36,525 distinct SMILES).
  3. Project the wall time on this box (the measured parallel throughput) and on Kaggle's 4 CPUs.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/phase0_cost.py --processes 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import conformer_bde as C  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402

RESULTS = ROOT / "pipeline" / "results" / "track3_conformer_bde"
PACK = INPUTS / "track3_train_pack_glacier_v1" / "train_pack"
SEED = 20261202
PRODUCTION_TOP100_DISTINCT = 36_525  # pipeline/results/flare/README.md: distinct top-100 SMILES of the placeholder test.parquet
KAGGLE_CPUS = 4  # pipeline/deploy/README.md: Kaggle's 4 CPUs


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summary(sec: np.ndarray, status: np.ndarray, heavy: np.ndarray) -> dict:
    ms = 1000.0 * np.asarray(sec, np.float64)
    return {"n": int(len(ms)), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "p99_ms": round(float(np.percentile(ms, 99)), 1), "max_ms": round(float(ms.max()), 1), "mean_ms": round(float(ms.mean()), 1),
            "over_2s": int((ms > 2000).sum()), "status": C.status_counts(status),
            "features_used_share": round(float(C.features_ok(status).mean()), 4),
            "heavy_atoms_median": float(np.median(heavy)), "heavy_atoms_p95": float(np.percentile(heavy, 95))}


def heavy_atoms(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(m.GetNumHeavyAtoms() if m is not None else 0)
    return np.asarray(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--n", type=int, default=500, help="molecules per sample (the cube's natural-product sample is twice this)")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    t_all = time.time()
    mols = pq.read_table(PACK / "molecules.parquet", columns=["struct_id", "smiles", "is_simulated", "el_class"]).to_pandas()
    structs = pq.read_table(PACK / "structures.parquet", columns=["struct_id", "smiles"]).to_pandas()
    mol_sids = set(mols.struct_id.tolist())
    decoys = structs[~structs.struct_id.isin(mol_sids)]
    man = json.loads((DEV04_CUBE / "manifest.json").read_text())
    DC.assert_no_casmi(man["datasets"])
    cm = pq.read_table(DEV04_CUBE / "molecules.parquet", columns=["molecule_id", "dataset", "fold"]).to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "smiles", "in_shortlist"]).to_pandas()
    base = base.merge(cm[["molecule_id", "fold"]], on="molecule_id", how="left")
    dev = base[base.fold.astype(str) != "external_check"]
    np_rows = dev[dev.dataset.isin(DC.NP_DATASETS)]
    gnps_rows = dev[dev.dataset == "gnps_timstof_stress"]

    def pick(series: pd.Series, n: int) -> list[str]:
        v = series.drop_duplicates().to_numpy()
        return [str(x) for x in v[rng.permutation(len(v))[:n]]]

    samples = {
        "pack_real": pick(mols.loc[~mols.is_simulated, "smiles"], a.n),
        "pack_real_cho": pick(mols.loc[~mols.is_simulated & (mols.el_class == "CHO"), "smiles"], a.n),
        "pack_simulated": pick(mols.loc[mols.is_simulated, "smiles"], a.n),
        "pack_pool_decoys": pick(decoys.smiles, a.n),
        "cube_np_candidates": pick(np_rows.smiles, 2 * a.n),
        "cube_gnps_candidates": pick(gnps_rows.smiles, a.n),
    }
    rec: dict = {"experiment": "exp-w5-conformer-bde", "what": "Phase 0: cost and feasibility of the 3D features", "feature_version": C.FEATURE_VERSION,
                 "feature_spec_sha256": C.feature_spec_digest(), "n_features": C.N_FEATURES, "seed": SEED, "processes": a.processes,
                 "settings": {"etkdg": "ETKDGv3, seed 20261202, one thread, timeout 4 s per attempt, second attempt with random coordinates",
                              "mmff": f"MMFF94s, at most {C.MMFF_MAX_ITERS} steps", "max_heavy": C.MAX_HEAVY, "stereo": "removed before embedding"},
                 "samples": {}, "load_before": os.getloadavg()}
    all_sec, all_st = [], []
    for name, smi in samples.items():
        t0 = time.time()
        r = C.featurize_many(smi, processes=a.processes, chunk=16)
        wall = time.time() - t0
        s = summary(r["seconds"], r["status"], heavy_atoms(smi))
        s["wall_s"] = round(wall, 1)
        s["throughput_per_s"] = round(len(smi) / wall, 2)
        rec["samples"][name] = s
        all_sec.append(r["seconds"])
        all_st.append(r["status"])
        log(f"{name}: {s}")
    # the throughput of the parallel runs (wall-clock, including the start of the workers)
    n_tot = sum(v["n"] for v in rec["samples"].values())
    wall_tot = sum(v["wall_s"] for v in rec["samples"].values())
    cpu_tot = float(np.concatenate(all_sec).sum())
    rec["parallel"] = {"molecules": n_tot, "wall_s": round(wall_tot, 1), "cpu_s_in_featurize": round(cpu_tot, 1),
                       "throughput_per_s": round(n_tot / wall_tot, 2), "efficiency": round(cpu_tot / (wall_tot * a.processes), 3)}

    # counts of the molecules that need the features
    log("counting distinct stereo-free structures of the cube (folds 0 to 4)")
    t0 = time.time()
    uniq_all = dev.smiles.astype(str).unique()
    can = {s: C.canonical_2d(s) for s in uniq_all}
    short = set(dev.loc[dev.in_shortlist.astype(bool), "smiles"].astype(str))
    can_all = {c for c in can.values() if c}
    can_short = {can[s] for s in short if can[s]}
    counts = {
        "pack_molecules": int(len(mols)), "pack_real_molecules": int((~mols.is_simulated).sum()),
        "pack_structures": int(len(structs)), "pack_pool_decoys_not_molecules": int(len(decoys)),
        "cube_dev_rows": int(len(dev)), "cube_dev_rows_shortlist": int(dev.in_shortlist.sum()),
        "cube_dev_distinct_smiles": int(len(uniq_all)), "cube_dev_distinct_stereo_free": int(len(can_all)),
        "cube_dev_shortlist_distinct_stereo_free": int(len(can_short)),
        "production_top100_distinct_smiles_placeholder_test": PRODUCTION_TOP100_DISTINCT,
        "seconds_to_count": round(time.time() - t0, 1),
    }
    rec["counts"] = counts
    # projections: mean seconds of a molecule of each kind, the measured parallel efficiency
    eff = rec["parallel"]["efficiency"]
    mean_pack = np.mean([rec["samples"][k]["mean_ms"] for k in ("pack_real", "pack_simulated", "pack_pool_decoys")]) / 1000.0
    mean_cube = (2 * rec["samples"]["cube_np_candidates"]["mean_ms"] + rec["samples"]["cube_gnps_candidates"]["mean_ms"]) / 3000.0
    mean_np = rec["samples"]["cube_np_candidates"]["mean_ms"] / 1000.0

    def hours(n: int, mean_s: float, cores: int, efficiency: float) -> float:
        return round(n * mean_s / (cores * efficiency) / 3600.0, 2)

    rec["projection"] = {
        "basis": "molecules x mean seconds per molecule / (cores x the measured parallel efficiency)",
        "mean_s": {"pack": round(float(mean_pack), 4), "cube": round(float(mean_cube), 4), "cube_np": round(float(mean_np), 4)},
        "this_box_8_cores_hours": {
            "pack_all_structures": hours(counts["pack_structures"], mean_pack, 8, eff),
            "cube_dev_all_rows": hours(counts["cube_dev_distinct_stereo_free"], mean_cube, 8, eff),
            "cube_dev_shortlist": hours(counts["cube_dev_shortlist_distinct_stereo_free"], mean_cube, 8, eff),
        },
        "kaggle_4_cpus_minutes_production_top100": round(PRODUCTION_TOP100_DISTINCT * mean_np / (KAGGLE_CPUS * eff) / 60.0, 1),
        "kaggle_4_cpus_minutes_production_top25": round(PRODUCTION_TOP100_DISTINCT / 4 * mean_np / (KAGGLE_CPUS * eff) / 60.0, 1),
        "note": "Kaggle's CPUs were not measured here; the archive measured 86 ms per GLACIER simulation there against about the same on this box (pipeline/results/simulated_feature/README.md)",
    }
    rec["load_after"] = os.getloadavg()
    rec["seconds"] = round(time.time() - t_all, 1)
    rec["casmi_files_read"] = 0
    rec["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (RESULTS / "phase0_cost.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(json.dumps({k: rec[k] for k in ("parallel", "counts", "projection")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
