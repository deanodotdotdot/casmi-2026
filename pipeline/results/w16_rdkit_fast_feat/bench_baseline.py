"""Phase 1 baseline CPU RDKit featurization benchmark on real dev04 candidate SMILES.

Strictly enforces read-time predicates (`is_dev04 == True`, `fold in {"0","1","2","3","4"}`,
ZERO CASMI / sealed_1_3 / external_check). Measures single-core (1 thread) and Kaggle-matched
(4-process) wall time and sub-component breakdown for every hot RDKit path in the 0.494 stack.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path even under `python -I`
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdPartialCharges
from rdkit.Chem.EState import EStateIndices
from rdkit.Chem.MolStandardize import rdMolStandardize

from pipeline.flare.graph_data import (
    _parse_simulable_mol,
    _shortest_path_and_edges,
    featurize_compact_graph,
    get_tree_processor,
    random_walk_pe_np,
)
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank.fingerprint import fingerprint as ens4_fingerprint
from pipeline.orth_anacross.common import chem_record as anacross_chem_record
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.fp_targets import compute_fp_5286

RDLogger.DisableLog("rdApp.*")

ALLOWED_FOLDS = ["0", "1", "2", "3", "4"]


def load_dev04_smiles(n_samples: int = 5000, seed: int = 42) -> list[str]:
    """Sample unique real candidate SMILES strictly from dev04 (folds 0-4, is_dev04=True)."""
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
        idx.sort()
        uniq = [uniq[int(i)] for i in idx]
    return uniq


def _bench_1c_parse(smiles: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ok = 0
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ok += 1
    dt = time.perf_counter() - t0
    return {"seconds": dt, "ms_per_mol": 1000.0 * dt / len(smiles), "mol_per_s": len(smiles) / dt, "ok": ok}


def _bench_1c_graph_breakdown(smiles: list[str]) -> dict[str, Any]:
    """Detailed sub-component timing of featurize_compact_graph (GLACIER v2 / FLARE / W13-C1)."""
    # Warm up Numba JIT on 2 molecules
    for s in smiles[:2]:
        featurize_compact_graph(s)

    tp = get_tree_processor(multi_hop_max_dist=10)
    t_parse = 0.0
    t_sssr = 0.0
    t_atom = 0.0
    t_gasteiger = 0.0
    t_estate = 0.0
    t_rwpe = 0.0
    t_bond = 0.0
    t_sp = 0.0
    ok = 0

    t_all0 = time.perf_counter()
    for s in smiles:
        t0 = time.perf_counter()
        mol = _parse_simulable_mol(s, strip_stereo=False)
        t1 = time.perf_counter()
        t_parse += t1 - t0
        if mol is None:
            continue
        num_atoms = mol.GetNumAtoms()
        if num_atoms < 3 or num_atoms > 100 or mol.GetNumBonds() < 1:
            continue

        t0 = time.perf_counter()
        sssr = Chem.GetSymmSSSR(mol)
        atom_ring_counts = [0] * num_atoms
        atom_ring_sizes = [set() for _ in range(num_atoms)]
        bond_ring_counts = {}
        bond_ring_sizes = {}
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            key = (a1, a2) if a1 <= a2 else (a2, a1)
            bond_ring_counts[key] = 0
            bond_ring_sizes[key] = set()
        for ring in sssr:
            ring_atoms = list(ring)
            r_len = len(ring_atoms)
            for a in ring_atoms:
                atom_ring_counts[a] += 1
                atom_ring_sizes[a].add(r_len)
            for k in range(r_len):
                a1, a2 = ring_atoms[k], ring_atoms[(k + 1) % r_len]
                key = (a1, a2) if a1 <= a2 else (a2, a1)
                if key in bond_ring_counts:
                    bond_ring_counts[key] += 1
                    bond_ring_sizes[key].add(r_len)
        t1 = time.perf_counter()
        t_sssr += t1 - t0

        # Measure Gasteiger & EState explicitly
        tg0 = time.perf_counter()
        rdPartialCharges.ComputeGasteigerCharges(mol)
        tg1 = time.perf_counter()
        t_gasteiger += tg1 - tg0

        te0 = time.perf_counter()
        _ = EStateIndices(mol)
        te1 = time.perf_counter()
        t_estate += te1 - te0

        t0 = time.perf_counter()
        node_features, degrees_arr = tp._atom_feature_matrix(mol, num_atoms, atom_ring_counts, atom_ring_sizes)
        t1 = time.perf_counter()
        t_atom += t1 - t0

        t0 = time.perf_counter()
        _ = random_walk_pe_np(mol, tp.pe_embed_k)
        t1 = time.perf_counter()
        t_rwpe += t1 - t0

        t0 = time.perf_counter()
        begin_idx, end_idx, bond_feats = tp._bond_feature_arrays(mol, bond_ring_counts, bond_ring_sizes)
        t1 = time.perf_counter()
        t_bond += t1 - t0

        t0 = time.perf_counter()
        _ = _shortest_path_and_edges(num_atoms, begin_idx, end_idx, 10, 1024)
        t1 = time.perf_counter()
        t_sp += t1 - t0
        ok += 1

    dt_all = time.perf_counter() - t_all0
    # Also time unmodified featurize_compact_graph directly
    tf0 = time.perf_counter()
    ok_direct = 0
    for s in smiles:
        if featurize_compact_graph(s) is not None:
            ok_direct += 1
    dt_direct = time.perf_counter() - tf0
    n = len(smiles)
    return {
        "direct_seconds": dt_direct,
        "direct_ms_per_mol": 1000.0 * dt_direct / n,
        "direct_mol_per_s": n / dt_direct,
        "ok": ok_direct,
        "breakdown_ms_per_mol": {
            "parse_simulable_mol": 1000.0 * t_parse / n,
            "sssr_and_rings": 1000.0 * t_sssr / n,
            "gasteiger_charges": 1000.0 * t_gasteiger / n,
            "estate_indices": 1000.0 * t_estate / n,
            "atom_feature_matrix_incl_estate": 1000.0 * t_atom / n,
            "random_walk_pe": 1000.0 * t_rwpe / n,
            "bond_feature_arrays": 1000.0 * t_bond / n,
            "shortest_path_numba": 1000.0 * t_sp / n,
        },
        "breakdown_total_seconds": dt_all,
    }


def _bench_1c_ens4(smiles: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ok = 0
    for s in smiles:
        if ens4_fingerprint(s) is not None:
            ok += 1
    dt = time.perf_counter() - t0
    return {"seconds": dt, "ms_per_mol": 1000.0 * dt / len(smiles), "mol_per_s": len(smiles) / dt, "ok": ok}


def _bench_1c_fp5286(smiles: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    for s in smiles:
        _ = compute_fp_5286(s)
    dt = time.perf_counter() - t0
    return {"seconds": dt, "ms_per_mol": 1000.0 * dt / len(smiles), "mol_per_s": len(smiles) / dt}


def _bench_1c_anacross(smiles: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ok = 0
    for s in smiles:
        if anacross_chem_record(s) is not None:
            ok += 1
    dt = time.perf_counter() - t0
    return {"seconds": dt, "ms_per_mol": 1000.0 * dt / len(smiles), "mol_per_s": len(smiles) / dt, "ok": ok}


def _bench_1c_compkey(smiles: list[str]) -> dict[str, Any]:
    # Also break down TautomerEnumerator vs MolToInchiKey
    te = rdMolStandardize.TautomerEnumerator()
    t_parse = 0.0
    t_taut = 0.0
    t_inchi = 0.0
    n_changed_by_taut = 0
    t0_all = time.perf_counter()
    ok = 0
    for s in smiles:
        t0 = time.perf_counter()
        mol = Chem.MolFromSmiles(s)
        t1 = time.perf_counter()
        t_parse += t1 - t0
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        t0 = time.perf_counter()
        try:
            canon = te.Canonicalize(mol)
            t1 = time.perf_counter()
            t_taut += t1 - t0
            t0 = time.perf_counter()
            k = Chem.MolToInchiKey(canon)[:14] or None
            t1 = time.perf_counter()
            t_inchi += t1 - t0
            if k is not None:
                ok += 1
        except Exception:
            t1 = time.perf_counter()
            t_taut += t1 - t0
            k = Chem.MolToInchiKey(mol)[:14] or None
            if k is not None:
                ok += 1
    dt_all = time.perf_counter() - t0_all

    # Direct competition_key call
    t0 = time.perf_counter()
    for s in smiles:
        _ = competition_key(s)
    dt_direct = time.perf_counter() - t0
    n = len(smiles)
    return {
        "direct_seconds": dt_direct,
        "direct_ms_per_mol": 1000.0 * dt_direct / n,
        "direct_mol_per_s": n / dt_direct,
        "ok": ok,
        "breakdown_ms_per_mol": {
            "parse": 1000.0 * t_parse / n,
            "tautomer_canonicalize": 1000.0 * t_taut / n,
            "mol_to_inchikey": 1000.0 * t_inchi / n,
        },
        "breakdown_total_seconds": dt_all,
    }


def _worker_combined(chunk: list[str]) -> int:
    ok = 0
    for s in chunk:
        ens4_fingerprint(s)
        featurize_compact_graph(s)
        compute_fp_5286(s)
        anacross_chem_record(s)
        competition_key(s)
        ok += 1
    return ok


def _worker_task(args: tuple[str, list[str]]) -> int:
    mode, chunk = args
    ok = 0
    if mode == "graph":
        for s in chunk:
            if featurize_compact_graph(s) is not None:
                ok += 1
    elif mode == "ens4":
        for s in chunk:
            if ens4_fingerprint(s) is not None:
                ok += 1
    elif mode == "fp5286":
        for s in chunk:
            compute_fp_5286(s)
            ok += 1
    elif mode == "anacross":
        for s in chunk:
            if anacross_chem_record(s) is not None:
                ok += 1
    elif mode == "compkey":
        for s in chunk:
            if competition_key(s) is not None:
                ok += 1
    elif mode == "combined":
        return _worker_combined(chunk)
    return ok


def _bench_mp(smiles: list[str], mode: str, n_procs: int = 4) -> dict[str, Any]:
    chunks = [smiles[i :: n_procs] for i in range(n_procs)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        res = list(ex.map(_worker_task, [(mode, c) for c in chunks]))
    dt = time.perf_counter() - t0
    return {"seconds": dt, "ms_per_mol": 1000.0 * dt / len(smiles), "mol_per_s": len(smiles) / dt, "ok": sum(res)}


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    print(f"Loading {n_samples} unique real dev04 candidate SMILES (folds 0-4, is_dev04=True)...")
    smiles = load_dev04_smiles(n_samples=n_samples, seed=42)
    print(f"Loaded {len(smiles)} unique SMILES.")

    res: dict[str, Any] = {
        "n_smiles": len(smiles),
        "single_core": {},
        "four_core_mp": {},
    }

    print("Running 1-core benchmarks...")
    res["single_core"]["parse"] = _bench_1c_parse(smiles)
    print(f"  [1c] SMILES parse:         {res['single_core']['parse']['ms_per_mol']:.3f} ms/mol ({res['single_core']['parse']['mol_per_s']:.0f} mol/s)")

    res["single_core"]["graph"] = _bench_1c_graph_breakdown(smiles)
    print(f"  [1c] Graph (GLACIER/FLARE):{res['single_core']['graph']['direct_ms_per_mol']:.3f} ms/mol ({res['single_core']['graph']['direct_mol_per_s']:.0f} mol/s)")
    for k, v in res["single_core"]["graph"]["breakdown_ms_per_mol"].items():
        print(f"         - {k:32s}: {v:.3f} ms/mol")

    res["single_core"]["ens4"] = _bench_1c_ens4(smiles)
    print(f"  [1c] ens4 Morgan-4096 cnt: {res['single_core']['ens4']['ms_per_mol']:.3f} ms/mol ({res['single_core']['ens4']['mol_per_s']:.0f} mol/s)")

    res["single_core"]["fp5286"] = _bench_1c_fp5286(smiles)
    print(f"  [1c] W13-C1 fp5286:        {res['single_core']['fp5286']['ms_per_mol']:.3f} ms/mol ({res['single_core']['fp5286']['mol_per_s']:.0f} mol/s)")

    res["single_core"]["anacross"] = _bench_1c_anacross(smiles)
    print(f"  [1c] F7-AnaCross chem_rec: {res['single_core']['anacross']['ms_per_mol']:.3f} ms/mol ({res['single_core']['anacross']['mol_per_s']:.0f} mol/s)")

    res["single_core"]["compkey"] = _bench_1c_compkey(smiles)
    print(f"  [1c] competition_key:      {res['single_core']['compkey']['direct_ms_per_mol']:.3f} ms/mol ({res['single_core']['compkey']['direct_mol_per_s']:.0f} mol/s)")
    for k, v in res["single_core"]["compkey"]["breakdown_ms_per_mol"].items():
        print(f"         - {k:32s}: {v:.3f} ms/mol")

    comb_1c_ms = (
        res["single_core"]["graph"]["direct_ms_per_mol"]
        + res["single_core"]["ens4"]["ms_per_mol"]
        + res["single_core"]["fp5286"]["ms_per_mol"]
        + res["single_core"]["anacross"]["ms_per_mol"]
        + res["single_core"]["compkey"]["direct_ms_per_mol"]
    )
    res["single_core"]["combined_0494_stack"] = {
        "ms_per_mol": comb_1c_ms,
        "mol_per_s": 1000.0 / comb_1c_ms,
        "seconds_for_10k": 10.0 * comb_1c_ms,
    }
    print(f"  [1c] COMBINED 0.494 stack: {comb_1c_ms:.3f} ms/mol ({1000.0 / comb_1c_ms:.1f} mol/s, {10.0 * comb_1c_ms:.1f} s / 10k)")

    print("\nRunning 4-core Kaggle-matched MP benchmarks...")
    for mode in ("graph", "ens4", "fp5286", "anacross", "compkey", "combined"):
        r4 = _bench_mp(smiles, mode, n_procs=4)
        res["four_core_mp"][mode] = r4
        print(f"  [4c] {mode:22s}: {r4['ms_per_mol']:.3f} ms/mol ({r4['mol_per_s']:.1f} mol/s, {r4['seconds']:.2f} s)")

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    res["peak_rss_mb"] = rss_mb
    print(f"\nPeak RSS: {rss_mb:.1f} MB")

    out_path = Path(__file__).resolve().parent / "baseline_profile.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
