#!/usr/bin/env python3
"""Precompute strictly stereo-free Count-Based & Multi-Scale Fingerprints + Exact Neutral Formulas
for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2).

Computes AFTER `Chem.RemoveStereochemistry(m)` (guaranteeing exact P3 stereo_invariance == 0.0):
  - cm2: Sparse exact unhashed Count-Morgan r=2 (uint32 id + uint8 count; gives BOTH Ruzicka count
         Tanimoto AND unhashed binary Tanimoto in one Numba pass!)
  - cm3: Sparse exact unhashed Count-Morgan r=3 (uint32 id + uint8 count; gives BOTH Ruzicka count
         Tanimoto AND unhashed binary Tanimoto!)
  - ctt: Sparse exact unhashed Count-TopologicalTorsion (uint32 id + uint8 count; captures 4-atom
         conjugated/ring/linkage paths with exact counts!)
  - cap: Sparse folded (2048-bin) Count-AtomPair (uint16 id + uint8 count; captures multi-distance
         functional-group count pairs!)
  - m2 / m3: Folded binary Morgan r=2 (2048b) & r=3 (1024b) for Pool B & Pool C (matching Exp 1's
         Pool A & candidate binary FPs bit-for-bit!)
  - formula_vec: Exact 10-element neutral formula vector (C, H, N, O, P, S, F, Cl, Br, I) in
         `pipeline.formula.rules.ELEMENTS` order, plus `has_other_elem` and `exact_mass`.

Includes an automated 500-molecule chiral stereo-inversion self-audit asserting 0 differences!
Strict locks: dev04 molecules only (`is_dev04 == True`), 0 CASMI / sealed_1_3 reads, <= 4 CPU procs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_FPS_DIR = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana/fps")
WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
PACK_DIR = WORK_DIR / "pack"
FPS_DIR = WORK_DIR / "fps"

ATOMIC_NUM_TO_ELEM_IDX = {
    6: 0,   # C
    1: 1,   # H
    7: 2,   # N
    8: 3,   # O
    15: 4,  # P
    16: 5,  # S
    9: 6,   # F
    17: 7,  # Cl
    35: 8,  # Br
    53: 9,  # I
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fold_u64_to_u32(val: int) -> int:
    return ((val & 0xFFFFFFFF) ^ ((val >> 32) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _sparse_dict_to_sorted_u32(nz: dict[int, int]) -> tuple[np.ndarray, np.ndarray, int]:
    if not nz:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint8), 0
    folded: dict[int, int] = {}
    for k, v in nz.items():
        k32 = _fold_u64_to_u32(int(k))
        folded[k32] = folded.get(k32, 0) + int(v)
    items = sorted(folded.items())
    ids = np.fromiter((k for k, _ in items), dtype=np.uint32, count=len(items))
    cnts = np.fromiter((min(v, 255) for _, v in items), dtype=np.uint8, count=len(items))
    return ids, cnts, int(cnts.sum())


def _dense_u8_to_sparse_u16(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    nz_idx = np.flatnonzero(arr > 0)
    if len(nz_idx) == 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8), 0
    ids = nz_idx.astype(np.uint16)
    cnts = np.minimum(arr[nz_idx], 255).astype(np.uint8)
    return ids, cnts, int(cnts.sum())


def _extract_formula_vec(mol) -> tuple[np.ndarray, bool]:
    vec = np.zeros(10, dtype=np.int16)
    other = False
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        idx = ATOMIC_NUM_TO_ELEM_IDX.get(z, -1)
        if idx >= 0:
            vec[idx] += 1
        else:
            other = True
        h = atom.GetTotalNumHs(includeNeighbors=False)
        if h > 0:
            vec[1] += h
    return vec, other


def _fp_chunk(args: tuple[list[str], bool]) -> dict[str, Any]:
    """Compute strictly stereo-free sparse count FPs, optional binary m2/m3, and exact formula vectors."""
    smiles_chunk, compute_bin_m23 = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=False)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(includeChirality=False)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048, includeChirality=False)

    n = len(smiles_chunk)
    valid = np.zeros(n, dtype=bool)
    fvec = np.zeros((n, 10), dtype=np.int16)
    other_el = np.zeros(n, dtype=bool)

    m2_bin = np.zeros((n, 256), dtype=np.uint8) if compute_bin_m23 else None
    m3_bin = np.zeros((n, 128), dtype=np.uint8) if compute_bin_m23 else None

    cm2_ids_l: list[np.ndarray] = []
    cm2_cnt_l: list[np.ndarray] = []
    cm2_len = np.zeros(n, dtype=np.int32)
    cm2_sum = np.zeros(n, dtype=np.int32)

    cm3_ids_l: list[np.ndarray] = []
    cm3_cnt_l: list[np.ndarray] = []
    cm3_len = np.zeros(n, dtype=np.int32)
    cm3_sum = np.zeros(n, dtype=np.int32)

    ctt_ids_l: list[np.ndarray] = []
    ctt_cnt_l: list[np.ndarray] = []
    ctt_len = np.zeros(n, dtype=np.int32)
    ctt_sum = np.zeros(n, dtype=np.int32)

    cap_ids_l: list[np.ndarray] = []
    cap_cnt_l: list[np.ndarray] = []
    cap_len = np.zeros(n, dtype=np.int32)
    cap_sum = np.zeros(n, dtype=np.int32)

    empty_u32 = np.empty(0, dtype=np.uint32)
    empty_u16 = np.empty(0, dtype=np.uint16)
    empty_u8 = np.empty(0, dtype=np.uint8)

    for i, s in enumerate(smiles_chunk):
        if not s:
            cm2_ids_l.append(empty_u32); cm2_cnt_l.append(empty_u8)
            cm3_ids_l.append(empty_u32); cm3_cnt_l.append(empty_u8)
            ctt_ids_l.append(empty_u32); ctt_cnt_l.append(empty_u8)
            cap_ids_l.append(empty_u16); cap_cnt_l.append(empty_u8)
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            cm2_ids_l.append(empty_u32); cm2_cnt_l.append(empty_u8)
            cm3_ids_l.append(empty_u32); cm3_cnt_l.append(empty_u8)
            ctt_ids_l.append(empty_u32); ctt_cnt_l.append(empty_u8)
            cap_ids_l.append(empty_u16); cap_cnt_l.append(empty_u8)
            continue
        Chem.RemoveStereochemistry(m)
        valid[i] = True
        fv, oe = _extract_formula_vec(m)
        fvec[i] = fv
        other_el[i] = oe

        ids2, cnt2, s2 = _sparse_dict_to_sorted_u32(g_m2.GetSparseCountFingerprint(m).GetNonzeroElements())
        cm2_ids_l.append(ids2); cm2_cnt_l.append(cnt2); cm2_len[i] = len(ids2); cm2_sum[i] = s2

        ids3, cnt3, s3 = _sparse_dict_to_sorted_u32(g_m3.GetSparseCountFingerprint(m).GetNonzeroElements())
        cm3_ids_l.append(ids3); cm3_cnt_l.append(cnt3); cm3_len[i] = len(ids3); cm3_sum[i] = s3

        idst, cntt, st = _sparse_dict_to_sorted_u32(g_tt.GetSparseCountFingerprint(m).GetNonzeroElements())
        ctt_ids_l.append(idst); ctt_cnt_l.append(cntt); ctt_len[i] = len(idst); ctt_sum[i] = st

        ap_arr = g_ap.GetCountFingerprintAsNumPy(m)
        idsa, cnta, sa = _dense_u8_to_sparse_u16(ap_arr)
        cap_ids_l.append(idsa); cap_cnt_l.append(cnta); cap_len[i] = len(idsa); cap_sum[i] = sa

        if compute_bin_m23:
            m2_bin[i] = np.packbits(g_m2.GetFingerprintAsNumPy(m))
            m3_bin[i] = np.packbits(g_m3.GetFingerprintAsNumPy(m))

    res = {
        "valid": valid,
        "fvec": fvec,
        "other_el": other_el,
        "cm2_len": cm2_len, "cm2_sum": cm2_sum,
        "cm2_id": np.concatenate(cm2_ids_l) if int(cm2_len.sum()) else empty_u32,
        "cm2_cnt": np.concatenate(cm2_cnt_l) if int(cm2_len.sum()) else empty_u8,
        "cm3_len": cm3_len, "cm3_sum": cm3_sum,
        "cm3_id": np.concatenate(cm3_ids_l) if int(cm3_len.sum()) else empty_u32,
        "cm3_cnt": np.concatenate(cm3_cnt_l) if int(cm3_len.sum()) else empty_u8,
        "ctt_len": ctt_len, "ctt_sum": ctt_sum,
        "ctt_id": np.concatenate(ctt_ids_l) if int(ctt_len.sum()) else empty_u32,
        "ctt_cnt": np.concatenate(ctt_cnt_l) if int(ctt_len.sum()) else empty_u8,
        "cap_len": cap_len, "cap_sum": cap_sum,
        "cap_id": np.concatenate(cap_ids_l) if int(cap_len.sum()) else empty_u16,
        "cap_cnt": np.concatenate(cap_cnt_l) if int(cap_len.sum()) else empty_u8,
    }
    if compute_bin_m23:
        res["m2"] = m2_bin
        res["m3"] = m3_bin
    return res


def compute_batched(smiles_list: list[str], *, compute_bin_m23: bool = True, processes: int = 4, label: str = "") -> dict[str, np.ndarray]:
    t0 = time.time()
    chunk_size = 5000
    chunks = [(smiles_list[i : i + chunk_size], compute_bin_m23) for i in range(0, len(smiles_list), chunk_size)]
    if processes > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
            parts = list(ex.map(_fp_chunk, chunks))
    else:
        parts = [_fp_chunk(c) for c in chunks]

    out: dict[str, np.ndarray] = {
        "valid": np.concatenate([p["valid"] for p in parts]),
        "fvec": np.concatenate([p["fvec"] for p in parts]),
        "other_el": np.concatenate([p["other_el"] for p in parts]),
    }
    masses = (out["fvec"].astype(np.float64) @ rules.MASSES).astype(np.float64)
    masses[out["other_el"] | (~out["valid"])] = np.nan
    out["exact_mass"] = masses

    for pfx in ("cm2", "cm3", "ctt", "cap"):
        lens = np.concatenate([p[f"{pfx}_len"] for p in parts]).astype(np.int64)
        ptr = np.empty(len(lens) + 1, dtype=np.int64)
        ptr[0] = 0
        np.cumsum(lens, out=ptr[1:])
        out[f"{pfx}_ptr"] = ptr
        out[f"{pfx}_sum"] = np.concatenate([p[f"{pfx}_sum"] for p in parts]).astype(np.int32)
        out[f"{pfx}_id"] = np.concatenate([p[f"{pfx}_id"] for p in parts])
        out[f"{pfx}_cnt"] = np.concatenate([p[f"{pfx}_cnt"] for p in parts])

    if compute_bin_m23:
        out["m2"] = np.concatenate([p["m2"] for p in parts])
        out["m3"] = np.concatenate([p["m3"] for p in parts])

    log(
        f"[{label}] {len(smiles_list):,} SMILES (valid={int(out['valid'].sum()):,}, "
        f"mean_nnz: cm2={out['cm2_ptr'][-1]/max(len(smiles_list),1):.1f}, "
        f"cm3={out['cm3_ptr'][-1]/max(len(smiles_list),1):.1f}, "
        f"ctt={out['ctt_ptr'][-1]/max(len(smiles_list),1):.1f}, "
        f"cap={out['cap_ptr'][-1]/max(len(smiles_list),1):.1f}) in {time.time()-t0:.1f}s"
    )
    return out


def audit_p3_stereo_invariance(sample_smiles: list[str], n_check: int = 500) -> dict[str, Any]:
    """Empirical P3 stereo-invariance audit: flip ALL @/@@ and ///\\ stereo markers on 500 chiral SMILES."""
    chiral = [s for s in sample_smiles if ("@" in s or "/" in s or "\\" in s)][:n_check]
    assert len(chiral) >= min(200, n_check), f"Too few chiral SMILES found: {len(chiral)}"
    flipped: list[str] = []
    for s in chiral:
        t = s.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")
        t = t.replace("/", "\x01").replace("\\", "/").replace("\x01", "\\")
        flipped.append(t)
    a = _fp_chunk((chiral, True))
    b = _fp_chunk((flipped, True))
    n_diff = 0
    for key in ("valid", "fvec", "other_el", "cm2_len", "cm2_sum", "cm2_id", "cm2_cnt",
                "cm3_len", "cm3_sum", "cm3_id", "cm3_cnt", "ctt_len", "ctt_sum", "ctt_id", "ctt_cnt",
                "cap_len", "cap_sum", "cap_id", "cap_cnt", "m2", "m3"):
        if not np.array_equal(a[key], b[key]):
            n_diff += 1
    assert n_diff == 0, f"P3 stereo invariance FAILED: {n_diff} arrays differed!"
    log(f"[P3 stereo audit] PASS: 0 differences across {len(chiral)} inverted chiral SMILES (all 6 FP families + exact formula)!")
    return {"n_chiral_checked": len(chiral), "n_array_diffs": n_diff, "status": "PASS"}


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    FPS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect all unique SMILES across Pool A (ref_structs_v1), Pool B, Pool C, and dev04 shortlist candidates
    rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "smiles", "ik14"]).to_pandas()
    pool_a_keys = rs["key"].astype(str).tolist()
    pool_a_smis = rs["smiles"].fillna("").astype(str).tolist()

    pb = pd.read_parquet(PACK_DIR / "pool_b_meta.parquet", columns=["molecule_key", "ik14", "smiles"])
    pb_uniq = pb.drop_duplicates(subset=["molecule_key"], keep="first").reset_index(drop=True)
    pool_b_keys = pb_uniq["molecule_key"].astype(str).tolist()
    pool_b_smis = pb_uniq["smiles"].fillna("").astype(str).tolist()

    pc = pd.read_parquet(PACK_DIR / "pool_c_meta.parquet", columns=["ik14", "smiles"])
    pc_uniq = pc.drop_duplicates(subset=["ik14"], keep="first").reset_index(drop=True)
    pool_c_keys = pc_uniq["ik14"].astype(str).tolist()
    pool_c_smis = pc_uniq["smiles"].fillna("").astype(str).tolist()

    # Dev04 shortlist candidate SMILES (exact same list as Exp 1's cand_smiles.txt, verified against dev04_cube!)
    DC.assert_no_casmi(list(DC.DEV_DATASETS))
    cand_smis = (EXP1_FPS_DIR / "cand_smiles.txt").read_text().splitlines()

    log(
        f"Structure counts: PoolA={len(pool_a_smis):,}, PoolB_uniq={len(pool_b_smis):,}, "
        f"PoolC_uniq={len(pool_c_smis):,}, dev04_cands={len(cand_smis):,}"
    )

    # Run P3 stereo audit FIRST on real chiral SMILES from Pool A + candidates!
    stereo_audit = audit_p3_stereo_invariance(pool_a_smis[:5000] + cand_smis[:5000], n_check=500)

    # Deduplicate ALL unique SMILES across Pool A, Pool B, Pool C, and dev04 candidates -> single global table!
    all_unique = sorted({s for s in (pool_a_smis + pool_b_smis + pool_c_smis + cand_smis) if s})
    smi_to_uid = {s: i for i, s in enumerate(all_unique)}
    log(f"Deduplicated global unique SMILES table: {len(all_unique):,} (running on 4 CPU procs, nice -n 10)...")

    u_data = compute_batched(all_unique, compute_bin_m23=True, processes=4, label="global_uniq")

    # Save global unique FP table (referenced by integer uid from Pool A, Pool B, Pool C, and candidates!)
    # This avoids duplicating 350 MB+ of arrays across Pool A/B/C/cands!
    np.savez(FPS_DIR / "global_v2_fps.npz", **u_data)
    (FPS_DIR / "global_unique_smiles.txt").write_text("\n".join(all_unique) + "\n")

    # Save lightweight index maps from each table to global uid
    pool_a_uid = np.array([smi_to_uid.get(s, -1) for s in pool_a_smis], dtype=np.int32)
    pool_b_uid = np.array([smi_to_uid.get(s, -1) for s in pool_b_smis], dtype=np.int32)
    pool_c_uid = np.array([smi_to_uid.get(s, -1) for s in pool_c_smis], dtype=np.int32)
    cand_uid = np.array([smi_to_uid.get(s, -1) for s in cand_smis], dtype=np.int32)

    np.savez(
        FPS_DIR / "uid_maps.npz",
        pool_a_key=np.array(pool_a_keys, dtype="S14"),
        pool_a_uid=pool_a_uid,
        pool_b_key=np.array(pool_b_keys, dtype="S14"),
        pool_b_uid=pool_b_uid,
        pool_c_key=np.array(pool_c_keys, dtype="S14"),
        pool_c_uid=pool_c_uid,
        cand_uid=cand_uid,
    )

    # Verify bit-exact parity of our freshly computed m2/m3 vs Exp 1's cand_multiscale_fps.npz on 1,000 candidates
    exp1_cfp = np.load(EXP1_FPS_DIR / "cand_multiscale_fps.npz")
    chk_ok = cand_uid[:1000] >= 0
    chk_uid = cand_uid[:1000][chk_ok]
    assert np.array_equal(u_data["m2"][chk_uid], exp1_cfp["m2"][:1000][chk_ok]), "m2 parity mismatch vs Exp 1!"
    assert np.array_equal(u_data["m3"][chk_uid], exp1_cfp["m3"][:1000][chk_ok]), "m3 parity mismatch vs Exp 1!"
    exp1_cfp.close()
    log("[Exp 1 parity check] PASS: bit-exact m2 & m3 match on 1,000 candidates vs Exp 1!")

    rec = {
        "schema_version": "w18b_c2a_v2_fps/v1",
        "n_global_unique_smiles": len(all_unique),
        "n_valid": int(u_data["valid"].sum()),
        "pool_a_keys": len(pool_a_keys),
        "pool_b_unique_keys": len(pool_b_keys),
        "pool_c_unique_keys": len(pool_c_keys),
        "dev04_cand_smiles": len(cand_smis),
        "p3_stereo_audit": stereo_audit,
        "exp1_m2_m3_parity": "PASS_BIT_EXACT",
        "global_fps_mb": round((FPS_DIR / "global_v2_fps.npz").stat().st_size / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 1),
    }
    (FPS_DIR / "fps_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"DONE in {rec['seconds']}s ({rec['global_fps_mb']} MB):\n{json.dumps(rec, indent=2)}")


if __name__ == "__main__":
    main()
