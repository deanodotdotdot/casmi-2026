"""End-to-end CPU featurization benchmark for the 5 wired production scorers on real `dev04` SMILES.

Strictly enforces read-time predicates (`is_dev04 == True`, `fold in {"0","1","2","3","4"}`,
ZERO CASMI / sealed_1_3 / external_check reads). Measures before (`MASS_SPEC_DISABLE_FAST_CHEM=1`)
vs after (`pipeline/fast_chem` enabled, Kaggle-matched 4 threads) across all 5 production scorers
and `structures.batch_competition_keys`, plus bit-exact parity verification on the same batch.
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

import numpy as np
import pyarrow.parquet as pq
from rdkit import RDLogger

from pipeline import fast_chem
from pipeline.flare import scorer as flare_scorer
from pipeline.formula_to_isomer import structures
from pipeline.glacier import timstof as glacier_timstof
from pipeline.isomer_rank import fingerprint as ens4_fp
from pipeline.orth_anacross import common as anacross_common
from pipeline.paths import INPUTS
from pipeline.subformula_ranker import fp_targets as w13c1_fp

RDLogger.DisableLog("rdApp.*")
ALLOWED_FOLDS = ["0", "1", "2", "3", "4"]


def load_dev04_smiles(n_samples: int = 1000, seed: int = 42) -> list[str]:
    mol_path = INPUTS / "dev04_cube" / "molecules.parquet"
    cand_path = INPUTS / "dev04_cube" / "base_candidates.parquet"
    mol_tbl = pq.read_table(
        mol_path,
        columns=["molecule_id", "fold", "is_dev04"],
        filters=[("is_dev04", "==", True), ("fold", "in", ALLOWED_FOLDS)],
    )
    allowed_mids = set(mol_tbl["molecule_id"].to_pylist())
    assert len(allowed_mids) > 0, "No dev04 molecules found"

    cand_tbl = pq.read_table(cand_path, columns=["molecule_id", "smiles"])
    mids = cand_tbl["molecule_id"].to_pylist()
    smis = cand_tbl["smiles"].to_pylist()
    uniq: list[str] = []
    seen: set[str] = set()
    for m, s in zip(mids, smis):
        if m in allowed_mids and isinstance(s, str) and s and s not in seen:
            seen.add(s)
            uniq.append(s)
    rng = np.random.default_rng(seed)
    if len(uniq) > n_samples:
        idx = rng.choice(len(uniq), size=n_samples, replace=False)
        return [uniq[int(i)] for i in sorted(idx)]
    return uniq


def _time_fn(fn) -> tuple[float, Any]:
    t0 = time.perf_counter()
    res = fn()
    return time.perf_counter() - t0, res


def main() -> None:
    n_samples = int(os.environ.get("BENCH_N", "1000"))
    n_threads = int(os.environ.get("BENCH_THREADS", "4"))
    os.environ["OMP_NUM_THREADS"] = str(n_threads)

    smiles = load_dev04_smiles(n_samples=n_samples, seed=42)
    # Canonical simulable subset for GLACIER v2 (as simulated.py always passes canonical simulable SMILES)
    glacier_canons = [c for s in smiles if (c := glacier_timstof.simulable_smiles(s)) is not None][: min(500, len(smiles))]
    compkey_smiles = smiles[: min(400, len(smiles))]

    # Warm up native library load
    assert fast_chem.is_available(), "fast_chem native library must be available"
    fast_chem.load_native()

    results: dict[str, Any] = {
        "n_smiles": len(smiles),
        "n_glacier_canons": len(glacier_canons),
        "n_compkey_smiles": len(compkey_smiles),
        "n_threads": n_threads,
        "native_so": str(fast_chem.find_native_path()),
        "scorers": {},
    }

    # 1. GLACIER v2 (`features_of_batch`)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, g_py = _time_fn(lambda: glacier_timstof.features_of_batch(glacier_canons, canonicalized=True))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, g_fc = _time_fn(lambda: glacier_timstof.features_of_batch(glacier_canons, n_threads=n_threads, canonicalized=True))
    g_mismatches = sum(
        1 for a, b in zip(g_fc, g_py)
        if (not np.array_equal(a["g"]["x"][:, :75].numpy(), b["g"]["x"][:, :75].numpy()))
        or (not np.array_equal(a["g"]["attn_edge_type"].numpy(), b["g"]["attn_edge_type"].numpy()))
        or (not np.array_equal(a["g"]["edge_input"].numpy(), b["g"]["edge_input"].numpy()))
    )
    results["scorers"]["glacier_v2"] = {
        "n": len(glacier_canons),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_s": round(t_fc, 4),
        "speedup": round(t_py / max(t_fc, 1e-9), 2),
        "mismatches": g_mismatches,
    }

    # 2. FLARE v1/v2 (`featurize_unique_smiles`)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, fl_py = _time_fn(lambda: flare_scorer.featurize_unique_smiles(smiles, processes=1))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, fl_fc = _time_fn(lambda: flare_scorer.featurize_unique_smiles(smiles, processes=n_threads))
    fl_mismatches = sum(
        1 for a, b in zip(fl_fc, fl_py)
        if (a is None) != (b is None)
        or (a is not None and (not np.array_equal(a["degree"], b["degree"]) or not np.array_equal(a["path_edge_idx"], b["path_edge_idx"])))
    )
    results["scorers"]["flare_v1_v2"] = {
        "n": len(smiles),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_s": round(t_fc, 4),
        "speedup": round(t_py / max(t_fc, 1e-9), 2),
        "mismatches": fl_mismatches,
    }

    # 3. W13-C1 (`fp5286` + compact graphs)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, w_py = _time_fn(lambda: w13c1_fp.compute_fp_5286_batch(smiles))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, w_fc = _time_fn(lambda: w13c1_fp.compute_fp_5286_batch(smiles, n_threads=n_threads))
    w_mismatches = int(np.any(w_fc != w_py, axis=1).sum())
    results["scorers"]["w13c1_fp5286"] = {
        "n": len(smiles),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_s": round(t_fc, 4),
        "speedup": round(t_py / max(t_fc, 1e-9), 2),
        "mismatches": w_mismatches,
    }

    # 4. F7-AnaCross (`parallel_chem` with `include_smiles=False` for relative table & `True` for candidates)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, a_py = _time_fn(lambda: anacross_common.parallel_chem(smiles, processes=1))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, a_fc = _time_fn(lambda: anacross_common.parallel_chem(smiles, processes=n_threads, include_smiles=True))
    t_fc_rel, _ = _time_fn(lambda: anacross_common.parallel_chem(smiles, processes=n_threads, include_smiles=False))
    a_mismatches = sum(
        1 for a, b in zip(a_fc, a_py)
        if (a is None) != (b is None)
        or (a is not None and (a["ik14"] != b["ik14"] or a["mass"] != b["mass"] or not np.array_equal(a["fp2"], b["fp2"])))
    )
    results["scorers"]["f7_anacross"] = {
        "n": len(smiles),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_cand_s": round(t_fc, 4),
        "fast_chem_4c_rel_s": round(t_fc_rel, 4),
        "speedup_cand": round(t_py / max(t_fc, 1e-9), 2),
        "speedup_rel": round(t_py / max(t_fc_rel, 1e-9), 2),
        "mismatches": a_mismatches,
    }

    # 5. ens4 (`fingerprint.fingerprints`)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, e_py = _time_fn(lambda: ens4_fp.fingerprints(smiles, processes=1))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, e_fc = _time_fn(lambda: ens4_fp.fingerprints(smiles, processes=n_threads))
    e_mismatches = 0 if (np.array_equal(e_fc.idx, e_py.idx) and np.array_equal(e_fc.cnt, e_py.cnt) and np.array_equal(e_fc.offsets, e_py.offsets)) else 1
    results["scorers"]["ens4_fp"] = {
        "n": len(smiles),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_s": round(t_fc, 4),
        "speedup": round(t_py / max(t_fc, 1e-9), 2),
        "mismatches": e_mismatches,
    }

    # 6. competition_key (`structures.batch_competition_keys`)
    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    t_py, ck_py = _time_fn(lambda: structures.batch_competition_keys(compkey_smiles))
    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
    t_fc, ck_fc = _time_fn(lambda: structures.batch_competition_keys(compkey_smiles, n_threads=n_threads))
    ck_mismatches = sum(1 for a, b in zip(ck_fc, ck_py) if a != b)
    results["scorers"]["competition_key"] = {
        "n": len(compkey_smiles),
        "py_1c_s": round(t_py, 4),
        "fast_chem_4c_s": round(t_fc, 4),
        "speedup": round(t_py / max(t_fc, 1e-9), 2),
        "mismatches": ck_mismatches,
    }

    results["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out_path = Path(__file__).resolve().parent / "benchmark_wired.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
