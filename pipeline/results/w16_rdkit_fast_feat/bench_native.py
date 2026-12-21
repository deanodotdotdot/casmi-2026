"""Phase 3 end-to-end benchmark: baseline Python/RDKit vs native C++20+OpenMP (`pipeline.fast_chem`).

Measures exact 1-core, 4-core (Kaggle-matched), and 8-core (local) wall time, throughput (mol/s),
speedups vs 1-core and 4-core baselines, and peak RSS on the exact same 5,000 real dev04 SMILES
used in `baseline_profile.json`.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.fast_chem import (
    batch_anacross_chem,
    batch_compact_graphs,
    batch_competition_keys,
    batch_ens4_fingerprints,
    batch_featurize_all,
    batch_fp5286,
)
from pipeline.results.w16_rdkit_fast_feat.bench_baseline import load_dev04_smiles


def _time_fn(fn, n: int) -> dict[str, float]:
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    return {
        "seconds": round(dt, 4),
        "ms_per_mol": round(1000.0 * dt / n, 4),
        "mol_per_s": round(n / dt, 1),
        "seconds_for_10k": round(10.0 * 1000.0 * dt / n, 2),
    }


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    out_dir = Path(__file__).resolve().parent
    base = json.loads((out_dir / "baseline_profile.json").read_text())

    print(f"Loading {n_samples} unique real dev04 SMILES (seed=42, matching baseline)...")
    smis = load_dev04_smiles(n_samples=n_samples, seed=42)
    # Warm up thread-local catalogs/patterns on 16 molecules
    _ = batch_featurize_all(smis[:16], n_threads=8)

    native: dict[str, dict[str, Any]] = {}
    for nt in (1, 4, 8):
        key = f"{nt}c"
        print(f"Benchmarking native C++20+OpenMP at {nt} thread(s)...")
        native[key] = {
            "graph": _time_fn(lambda: batch_compact_graphs(smis, n_threads=nt), len(smis)),
            "ens4": _time_fn(lambda: batch_ens4_fingerprints(smis, n_threads=nt), len(smis)),
            "fp5286": _time_fn(lambda: batch_fp5286(smis, n_threads=nt), len(smis)),
            "anacross": _time_fn(lambda: batch_anacross_chem(smis, n_threads=nt), len(smis)),
            "compkey": _time_fn(lambda: batch_competition_keys(smis, n_threads=nt), len(smis)),
            "scoring_stack": _time_fn(
                lambda: batch_featurize_all(smis, include_compkey=False, n_threads=nt), len(smis)
            ),
            "combined_0494_stack": _time_fn(
                lambda: batch_featurize_all(smis, include_compkey=True, n_threads=nt), len(smis)
            ),
        }
        for comp, m in native[key].items():
            print(f"  [{key}] {comp:22s}: {m['ms_per_mol']:7.3f} ms/mol ({m['mol_per_s']:8.1f} mol/s)")

    base_1c = {
        "graph": base["single_core"]["graph"]["direct_ms_per_mol"],
        "ens4": base["single_core"]["ens4"]["ms_per_mol"],
        "fp5286": base["single_core"]["fp5286"]["ms_per_mol"],
        "anacross": base["single_core"]["anacross"]["ms_per_mol"],
        "compkey": base["single_core"]["compkey"]["direct_ms_per_mol"],
        "scoring_stack": (
            base["single_core"]["graph"]["direct_ms_per_mol"]
            + base["single_core"]["ens4"]["ms_per_mol"]
            + base["single_core"]["fp5286"]["ms_per_mol"]
            + base["single_core"]["anacross"]["ms_per_mol"]
        ),
        "combined_0494_stack": base["single_core"]["combined_0494_stack"]["ms_per_mol"],
    }
    base_4c = {
        "graph": base["four_core_mp"]["graph"]["ms_per_mol"],
        "ens4": base["four_core_mp"]["ens4"]["ms_per_mol"],
        "fp5286": base["four_core_mp"]["fp5286"]["ms_per_mol"],
        "anacross": base["four_core_mp"]["anacross"]["ms_per_mol"],
        "compkey": base["four_core_mp"]["compkey"]["ms_per_mol"],
        "scoring_stack": (
            base["four_core_mp"]["graph"]["ms_per_mol"]
            + base["four_core_mp"]["ens4"]["ms_per_mol"]
            + base["four_core_mp"]["fp5286"]["ms_per_mol"]
            + base["four_core_mp"]["anacross"]["ms_per_mol"]
        ),
        "combined_0494_stack": base["four_core_mp"]["combined"]["ms_per_mol"],
    }

    speedups: dict[str, dict[str, dict[str, float]]] = {}
    for comp in base_1c:
        speedups[comp] = {
            "vs_baseline_1c": {
                "native_1c": round(base_1c[comp] / native["1c"][comp]["ms_per_mol"], 2),
                "native_4c": round(base_1c[comp] / native["4c"][comp]["ms_per_mol"], 2),
                "native_8c": round(base_1c[comp] / native["8c"][comp]["ms_per_mol"], 2),
            },
            "vs_baseline_4c_mp": {
                "native_4c": round(base_4c[comp] / native["4c"][comp]["ms_per_mol"], 2),
                "native_8c": round(base_4c[comp] / native["8c"][comp]["ms_per_mol"], 2),
            },
        }

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    result = {
        "n_smiles": len(smis),
        "baseline_1c_ms_per_mol": {k: round(v, 4) for k, v in base_1c.items()},
        "baseline_4c_mp_ms_per_mol": {k: round(v, 4) for k, v in base_4c.items()},
        "native": native,
        "speedups": speedups,
        "peak_rss_mb": rss_mb,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(f"\nPeak RSS: {rss_mb} MB")
    print("Speedups (vs 1-core baseline):")
    for comp, sp in speedups.items():
        s = sp["vs_baseline_1c"]
        s4 = sp["vs_baseline_4c_mp"]
        print(
            f"  {comp:22s}: 1c={s['native_1c']:5.2f}x  4c={s['native_4c']:5.2f}x  8c={s['native_8c']:5.2f}x"
            f"  (4c vs 4c-MP={s4['native_4c']:4.2f}x)"
        )
    print(f"Wrote {out_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
