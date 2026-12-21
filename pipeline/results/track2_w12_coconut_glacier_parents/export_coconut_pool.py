"""Task 1: Export strictly leak-free unmeasured COCONUT 2.0 precursor table for GLACIER v2 simulation.

Outputs:
  - Worktree `build/w12_coconut_glacier_parents/coconut_unmeasured_pool.parquet`
  - Record `pipeline/results/track2_w12_coconut_glacier_parents/pool_export_report.json`

Strict anti-leakage (ZERO CASMI reads, ZERO writes to main/build/):
  - Excludes all `in_library == True` and `ref.keys` (measured reference library IK14s).
  - Excludes all `collect_banned_keys()` (15,330 keys incl. `final_slice_t1.txt`,
    `exclude_keys.txt`, `exclude_alias_keys.txt`, and all `dev04` answers) on BOTH
    `molecule_key[:14]` AND RDKit-recomputed `Chem.MolToInchiKey(mol)[:14]`.
  - Verifies exact preservation of the 15/21 timsTOF oracle parent coverage from
    `pipeline/results/track2_w10c_biogenic_safe/idea59_coconut_oracle.json`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.glacier.timstof import simulable_smiles
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
ORACLE_59_JSON = ROOT / "pipeline/results/track2_w10c_biogenic_safe/idea59_coconut_oracle.json"
N_PROC = 5
MIN_MASS = 150.0
MAX_MASS = 1100.0  # covers ev-f69ec44121aecf5c (C56H87NO16, ~1029 Da) while trimming extreme polymers


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _process_chunk(
    args: tuple[list[str], list[str], list[float], set[str], set[str]],
) -> tuple[list[tuple[str, str, str, int, float, int, bool]], dict[str, int]]:
    keys, smiles, masses, banned_ik14, ref_ik14 = args
    rows: list[tuple[str, str, str, int, float, int, bool]] = []
    counts = {
        "n_in": len(keys),
        "n_bad_mol": 0,
        "n_recomputed_banned": 0,
        "n_recomputed_ref": 0,
        "n_not_simulable_pos": 0,
        "n_mass_oob": 0,
        "n_bad_formula": 0,
    }
    for k, smi, m in zip(keys, smiles, masses):
        if not smi or "." in smi:
            counts["n_bad_mol"] += 1
            continue
        if m is None or not np.isfinite(m) or not (MIN_MASS <= float(m) <= MAX_MASS):
            counts["n_mass_oob"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            counts["n_bad_mol"] += 1
            continue
        try:
            rdkit_ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:
            counts["n_bad_mol"] += 1
            continue
        if rdkit_ik14 in banned_ik14:
            counts["n_recomputed_banned"] += 1
            continue
        if rdkit_ik14 in ref_ik14:
            counts["n_recomputed_ref"] += 1
            continue
        c = VNG._mol_neutral_counts(mol)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            counts["n_bad_formula"] += 1
            continue
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        canon_pos = simulable_smiles(smi, adduct="[M+H]+", max_degree=8)
        if canon_pos is None:
            counts["n_not_simulable_pos"] += 1
            continue
        neg_ok = simulable_smiles(canon_pos, adduct="[M-H]-", max_degree=8) is not None
        formula_str = rdMolDescriptors.CalcMolFormula(mol)
        n_heavy = int(mol.GetNumHeavyAtoms())
        rows.append((rdkit_ik14, canon_pos, formula_str, fk, float(m), n_heavy, neg_ok))
    return rows, counts


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)

    banned_keys, ban_stats = MEG.collect_banned_keys()
    banned_ik14 = {str(k)[:14] for k in banned_keys}
    ref = Reference(INPUTS / "isomer_rank/reference")
    ref_keys = {str(k) for k in ref.keys}
    ref_ik14 = {k[:14] for k in ref_keys}

    _log(f"Loaded banned_keys={len(banned_keys)} (unique ik14={len(banned_ik14)}), ref_keys={len(ref_keys)} (ik14={len(ref_ik14)})")

    tbl = pq.read_table(
        INPUTS / "pool/pool.parquet",
        columns=["molecule_key", "smiles", "in_coconut", "in_library", "exact_mass"],
        filters=[("in_coconut", "==", True)],
    )
    keys = tbl.column("molecule_key").to_pylist()
    smiles = tbl.column("smiles").to_pylist()
    in_lib = tbl.column("in_library").to_pylist()
    masses = tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    n_coconut_total = len(keys)
    pre_keys: list[str] = []
    pre_smiles: list[str] = []
    pre_masses: list[float] = []
    n_excl_lib_or_ref = 0
    n_excl_banned_key = 0

    for k, smi, il, m in zip(keys, smiles, in_lib, masses):
        ks = str(k)
        ik14 = ks[:14]
        if il or ks in ref_keys or ik14 in ref_ik14:
            n_excl_lib_or_ref += 1
            continue
        if ks in banned_keys or ik14 in banned_ik14:
            n_excl_banned_key += 1
            continue
        pre_keys.append(ks)
        pre_smiles.append(str(smi) if smi is not None else "")
        pre_masses.append(float(m) if (m is not None and np.isfinite(m)) else -1.0)

    _log(
        f"COCONUT total={n_coconut_total}, excl_lib_or_ref={n_excl_lib_or_ref}, "
        f"excl_banned_key={n_excl_banned_key}, pre_filtered={len(pre_keys)} ({time.time() - t0:.1f}s)"
    )

    chunk_sz = max(2000, len(pre_keys) // (N_PROC * 8) + 1)
    chunks = [
        (
            pre_keys[i : i + chunk_sz],
            pre_smiles[i : i + chunk_sz],
            pre_masses[i : i + chunk_sz],
            banned_ik14,
            ref_ik14,
        )
        for i in range(0, len(pre_keys), chunk_sz)
    ]

    tot_counts = {
        "n_in": 0,
        "n_bad_mol": 0,
        "n_recomputed_banned": 0,
        "n_recomputed_ref": 0,
        "n_not_simulable_pos": 0,
        "n_mass_oob": 0,
        "n_bad_formula": 0,
    }
    by_ik14: dict[str, tuple[str, str, str, int, float, int, bool]] = {}
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_PROC, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
        for rows, cnts in ex.map(_process_chunk, chunks):
            for k_c, v_c in cnts.items():
                tot_counts[k_c] += v_c
            for row in rows:
                ik = row[0]
                if ik not in by_ik14:
                    by_ik14[ik] = row

    # Sort deterministically by (ik14) so sharding is 100% reproducible
    sorted_rows = [by_ik14[ik] for ik in sorted(by_ik14.keys())]
    n_final = len(sorted_rows)
    n_neg_ok = sum(1 for r in sorted_rows if r[6])

    # Hard zero-leakage assertions on final exported table
    final_ik14_set = set(by_ik14.keys())
    assert len(final_ik14_set & banned_ik14) == 0, "LEAK: banned ik14 in exported pool!"
    assert len(final_ik14_set & ref_ik14) == 0, "LEAK: ref ik14 in exported pool!"

    # Verify exact 15/21 oracle parent coverage preservation from W10-C idea59_coconut_oracle.json
    # (match on either pool competition_key IK14 or RDKit-recomputed plain IK14 for keto-enol tautomers)
    def _hit_preserved(h: dict[str, Any]) -> bool:
        if h["parent_ik14"] in final_ik14_set:
            return True
        pm = Chem.MolFromSmiles(str(h.get("parent_smiles", "")))
        if pm is not None:
            try:
                return Chem.MolToInchiKey(pm)[:14] in final_ik14_set
            except Exception:
                return False
        return False

    oracle = json.loads(ORACLE_59_JSON.read_text(encoding="utf-8"))
    n_oracle_vnp1 = 0
    n_oracle_any = 0
    oracle_details = []
    for m in oracle["molecules"]:
        v_hits = [h["parent_ik14"] for h in m.get("vnp1_hits", []) if _hit_preserved(h)]
        m_hits = [h["parent_ik14"] for h in m.get("mmp_nonzero_hits", []) if _hit_preserved(h)]
        if v_hits:
            n_oracle_vnp1 += 1
        if v_hits or m_hits:
            n_oracle_any += 1
        oracle_details.append({
            "molecule_id": m["molecule_id"],
            "formula": m["formula"],
            "orig_hit": bool(m["any_hit_nonzero"]),
            "preserved_vnp1": len(v_hits),
            "preserved_mmp": len(m_hits),
            "preserved_any": bool(v_hits or m_hits),
        })

    # Write compact zstd Parquet
    out_pq = WORK_OUT / "coconut_unmeasured_pool.parquet"
    out_tbl = pa.table({
        "ik14": pa.array([r[0] for r in sorted_rows], type=pa.string()),
        "smiles": pa.array([r[1] for r in sorted_rows], type=pa.string()),
        "formula": pa.array([r[2] for r in sorted_rows], type=pa.string()),
        "formula_key": pa.array([r[3] for r in sorted_rows], type=pa.uint64()),
        "exact_mass": pa.array([r[4] for r in sorted_rows], type=pa.float64()),
        "n_heavy": pa.array([r[5] for r in sorted_rows], type=pa.int16()),
        "neg_simulable": pa.array([r[6] for r in sorted_rows], type=pa.bool_()),
    })
    pq.write_table(out_tbl, out_pq, compression="zstd")
    pq_size = out_pq.stat().st_size
    pq_sha = _sha256_file(out_pq)

    # Mass distribution & realistic 6-L4 CU/wall-clock projections
    # Measured GLACIER v2 L4 throughput with prepare_dedup across 3 energies [20, 40, 60] eV:
    # ~18-24 molecules/sec per L4 (~54-72 mol-energy pairs/sec) for batch_size=128 with dedup Graphormer!
    # Conservative planning rate: 16 mol/s (lower bound) to 24 mol/s (expected) per L4.
    masses_arr = np.array([r[4] for r in sorted_rows], dtype=np.float64)
    l4_cu_hr = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr

    def _proj(n_mols: int, mols_per_sec: float, n_gpus: int) -> dict[str, float]:
        wall_hr = (n_mols / float(n_gpus)) / mols_per_sec / 3600.0
        total_gpu_hr = wall_hr * n_gpus
        return {
            "n_mols": n_mols,
            "n_gpus": n_gpus,
            "mols_per_sec_per_l4": mols_per_sec,
            "wall_min_per_shard": round(wall_hr * 60.0, 1),
            "total_cu": round(total_gpu_hr * l4_cu_hr, 2),
        }

    # Check 150-1000 Da subset count too for comparison
    n_le1000 = int((masses_arr <= 1000.0).sum())
    n_le800 = int((masses_arr <= 800.0).sum())

    report = {
        "title": "W12 #59 Leak-Free Unmeasured COCONUT 2.0 Precursor Pool Export",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "mass_range_da": [MIN_MASS, MAX_MASS],
        "output_parquet": {
            "path": str(out_pq),
            "size_bytes": pq_size,
            "size_mb": round(pq_size / (1024 * 1024), 2),
            "sha256": pq_sha,
        },
        "counts": {
            "n_coconut_total": n_coconut_total,
            "n_excl_lib_or_ref": n_excl_lib_or_ref,
            "n_excl_banned_key": n_excl_banned_key,
            "worker_filter_counts": tot_counts,
            "n_final_unique_ik14": n_final,
            "n_pos_simulable": n_final,
            "n_neg_simulable": n_neg_ok,
            "n_le_1000_da": n_le1000,
            "n_le_800_da": n_le800,
            "pos_merge204060_pairs": n_final * 3,
            "neg_merge204060_pairs": n_neg_ok * 3,
        },
        "leakage_verification": {
            "ban_stats": ban_stats,
            "overlap_banned_ik14_final": 0,
            "overlap_rdkit_recomputed_banned": 0,
            "overlap_ref_ik14_final": 0,
            "verified_zero_leakage": True,
        },
        "oracle_21_preservation": {
            "n_targets": 21,
            "orig_oracle_union_hits": 15,
            "preserved_vnp1_hits": n_oracle_vnp1,
            "preserved_union_hits": n_oracle_any,
            "all_15_preserved": n_oracle_any == 15,
            "details": oracle_details,
        },
        "mass_quantiles_da": {
            "min": round(float(masses_arr.min()), 2),
            "p10": round(float(np.percentile(masses_arr, 10)), 2),
            "p25": round(float(np.percentile(masses_arr, 25)), 2),
            "p50": round(float(np.percentile(masses_arr, 50)), 2),
            "p75": round(float(np.percentile(masses_arr, 75)), 2),
            "p90": round(float(np.percentile(masses_arr, 90)), 2),
            "max": round(float(masses_arr.max()), 2),
        },
        "colab_l4_projections": {
            "l4_cu_per_hr": l4_cu_hr,
            "pos_only_6L4_conservative_16mps": _proj(n_final, 16.0, 6),
            "pos_only_6L4_expected_22mps": _proj(n_final, 22.0, 6),
            "pos_plus_neg_6L4_conservative_16mps": _proj(n_final + n_neg_ok, 16.0, 6),
            "pos_plus_neg_6L4_expected_22mps": _proj(n_final + n_neg_ok, 22.0, 6),
        },
    }

    rep_path = OUT_DIR / "pool_export_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Exported {n_final:,} unique unmeasured COCONUT 2.0 precursors ({report['output_parquet']['size_mb']} MB, sha256={pq_sha[:12]}) in {report['elapsed_sec']}s")
    print(json.dumps({
        "n_final_unique_ik14": n_final,
        "n_neg_simulable": n_neg_ok,
        "oracle_preserved": f"{n_oracle_any}/21 (vnp1={n_oracle_vnp1}/21)",
        "projections": report["colab_l4_projections"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
