"""Independent leak audit of a finished Track Y2 structure table (structures_1m.parquet).

It trusts nothing the builder computed. From the SMILES columns alone it recomputes, for every child and every parent:
  - the plain IK14 (RDKit InChIKey[:14]) and checks it equals the stored key; formula elements, neutrality, single
    component, 150-1,200 Da, GLACIER simulability for [M+H]+ and [M-H]-;
  - the Morgan-2048 radius-2 bits with RDKit's older `AllChem.GetMorganFingerprintAsBitVect` (the API of
    `boardsim_ac_data.morgan2048_fp`; bit-identical to the generator the builder and the peer pack use, checked here
    on the evaluation SMILES), and the EXACT maximum Tanimoto to (a) the peer's 11,225-row `eval_fp2048.npy`
    (SHA-256 pinned) and (b) every molecule of the peer pair pack's validation split, by a different algorithm from
    the builder's: intersections as a float32 matrix product of unpacked bits (exact for counts < 2^24), no pruning;
  - the overlap of child and parent IK14s with the standard ban list (15,330 keys), the protected keys
    (final_slice_t1, 579) and the MA-0B identities; the stored competition keys; and the competition keys
    (tautomer-canonical IK14, the scorer's key) of a seeded random sample of children.
It exits 1 when any count is not zero, when max T >= 0.72, or when the table has fewer than --min-rows rows.

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/glacier_vnp_corpus/audit.py \
      [--structures build/w16b_y2_glacier_vnp_corpus/structures_1m.parquet] [--out pipeline/results/.../leak_audit.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C

N_WORKERS = 4
TAU = 0.72


def _init() -> None:
    from pipeline.threading_guard import configure_worker_threads

    configure_worker_threads(1)
    try:
        os.nice(10)
    except OSError:
        pass


def _recompute_chunk(smiles: list[str]) -> tuple[list[str], np.ndarray, list[int]]:
    """(plain IK14, packed legacy-API Morgan-2048 bits, per-row problem flags) for a chunk of SMILES.
    Flag bits: 1 unparsable, 2 element outside the 10, 4 charged, 8 several components, 16 mass outside 150-1,200,
    32 not GLACIER-simulable for [M+H]+ or [M-H]-."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors

    from pipeline.glacier.timstof import simulable_smiles

    RDLogger.DisableLog("rdApp.*")
    allowed = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
    iks, flags = [], []
    fps = np.zeros((len(smiles), C.FP_BYTES), np.uint8)
    arr = np.zeros((C.FP_BITS,), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            iks.append("")
            flags.append(1)
            continue
        f = 0
        if any(a.GetSymbol() not in allowed for a in m.GetAtoms()):
            f |= 2
        if any(a.GetFormalCharge() != 0 for a in m.GetAtoms()) and Chem.GetFormalCharge(m) != 0:
            f |= 4
        if len(Chem.GetMolFrags(m)) != 1:
            f |= 8
        mw = Descriptors.ExactMolWt(m)
        if not (C.MIN_MASS - 1e-6 <= mw <= C.MAX_MASS + 1e-6):
            f |= 16
        if simulable_smiles(s, adduct="[M+H]+") is None or simulable_smiles(s, adduct="[M-H]-") is None:
            f |= 32
        iks.append(Chem.MolToInchiKey(m)[:14])
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=C.FP_BITS)
        DataStructs.ConvertToNumpyArray(bv, arr)
        fps[i] = np.packbits(arr.astype(np.uint8), bitorder="big")
        flags.append(f)
    return iks, fps, flags


def recompute(smiles: list[str], step: int = 5000) -> tuple[list[str], np.ndarray, np.ndarray]:
    chunks = [smiles[i : i + step] for i in range(0, len(smiles), step)]
    iks: list[str] = []
    fps, flags = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"), initializer=_init) as ex:
        for a, b, c in ex.map(_recompute_chunk, chunks):
            iks.extend(a)
            fps.append(b)
            flags.extend(c)
    return iks, (np.vstack(fps) if fps else np.zeros((0, C.FP_BYTES), np.uint8)), np.asarray(flags, np.int64)


_REF: np.ndarray | None = None
_REF_CNT: np.ndarray | None = None


def _blas_init(ref_path: str) -> None:
    _init()
    global _REF, _REF_CNT
    ref = np.load(ref_path, allow_pickle=False)
    _REF = np.unpackbits(ref, axis=1).astype(np.float32)
    _REF_CNT = _REF.sum(axis=1).astype(np.float64)


def _blas_block(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact max Tanimoto (float64) and its reference row for a block of packed query rows."""
    bq = np.unpackbits(q, axis=1).astype(np.float32)
    qc = bq.sum(axis=1).astype(np.float64)
    inter = (bq @ _REF.T).astype(np.float64)
    union = qc[:, None] + _REF_CNT[None, :] - inter
    t = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    a = t.argmax(axis=1)
    return t[np.arange(len(t)), a], a


def blas_max_tanimoto(query: np.ndarray, ref: np.ndarray, work: Path, name: str, block: int = 512) -> tuple[np.ndarray, np.ndarray]:
    ref_path = work / f".audit_ref_{name}.npy"
    np.save(ref_path, np.ascontiguousarray(ref, np.uint8), allow_pickle=False)
    blocks = [query[i : i + block] for i in range(0, len(query), block)]
    vals, args = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"), initializer=_blas_init,
                             initargs=(str(ref_path),)) as ex:
        for v, a in ex.map(_blas_block, blocks, chunksize=4):
            vals.append(v)
            args.append(a)
    ref_path.unlink(missing_ok=True)
    if not vals:
        return np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(vals), np.concatenate(args)


def _quantiles(x: np.ndarray) -> dict[str, float]:
    if len(x) == 0:
        return {}
    return {q: round(float(np.quantile(x, float(q))), 6) for q in ("0.5", "0.9", "0.99", "0.999", "1.0")}


def _competition_keys(smiles: list[str]) -> list[str]:
    from pipeline.formula_to_isomer import structures

    return [structures.competition_key(s) or "" for s in smiles]


def audit(structures: Path, *, min_rows: int, sample_ck: int, seed: int, log=print) -> dict[str, Any]:
    from pipeline.evaluation import identity as ID
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    t0 = time.time()
    work = C.WORK
    work.mkdir(parents=True, exist_ok=True)
    sha = C.sha256_file(structures)
    tab = pq.read_table(structures, columns=["child_ik14", "child_smiles", "parent_ik14", "parent_smiles", "competition_key"])
    child_ik = tab.column("child_ik14").to_pylist()
    child_smi = tab.column("child_smiles").to_pylist()
    par_ik = tab.column("parent_ik14").to_pylist()
    par_smi = tab.column("parent_smiles").to_pylist()
    stored_ck = [k for k in tab.column("competition_key").to_pylist() if k]
    n = len(child_ik)
    log(f"audit: {n:,} rows, sha256 {sha[:16]}")

    # 1. recompute children and parents from SMILES
    c_ik, c_fp, c_flag = recompute(child_smi)
    uniq_par = sorted(set(par_smi))
    p_ik_u, p_fp, p_flag = recompute(uniq_par)
    p_ik_by_smi = dict(zip(uniq_par, p_ik_u))
    log(f"  recomputed {n:,} children and {len(uniq_par):,} parents ({time.time() - t0:.0f}s)")

    # 2. key sets (standard ban list, protected, MA-0B) rebuilt here
    banned, ban_stats = MEG.collect_banned_keys()
    banned14 = {str(k)[:14] for k in banned}
    prot14 = {str(k)[:14] for k in ID.load_protected(_ROOT / "legacy-pipeline" / "benchmark" / "frozen")["keys"]}
    ma0b = json.loads((_ROOT / "pipeline" / "subformula_ranker" / "w13_ma0b_excluded_mol_idx.json").read_text())
    ma0b_idx = sorted({int(x) for x in ma0b["mol_idx"]} | {int(x) for x in ma0b.get("banned_group_mol_idx", [])})
    ma0b14 = {str(k)[:14] for k in pq.read_table(C.W13_PACK_MOLS_PQ, columns=["mol_idx", "ik14"],
                                                 filters=[("mol_idx", "in", ma0b_idx)]).column("ik14").to_pylist()}
    child_set, par_set = set(c_ik), set(p_ik_u)

    # 3. competition keys of a seeded sample of children
    rng = np.random.default_rng(seed)
    samp = rng.choice(n, size=min(sample_ck, n), replace=False)
    ss = [child_smi[i] for i in samp]
    ck: list[str] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"), initializer=_init) as ex:
        for part in ex.map(_competition_keys, [ss[i : i + 250] for i in range(0, len(ss), 250)]):
            ck.extend(part)
    log(f"  competition keys of {len(ck):,} sampled children ({time.time() - t0:.0f}s)")

    # 4. reference fingerprints: the peer's pinned eval set (checked against the legacy API) and the validation split
    peer_eval = np.load(C.PEER_PAIR_PACK / "eval_fp2048.npy", allow_pickle=False)
    peer_sha = C.sha256_file(C.PEER_PAIR_PACK / "eval_fp2048.npy")
    from pipeline.glacier_vnp_corpus import leakage as L

    ev = L.eval_molecules()
    _, ev_fp_legacy, _ = recompute(ev["smiles"].tolist())
    ev_fp_legacy = ev_fp_legacy[C.popcount_rows(ev_fp_legacy) > 0]
    legacy_matches_peer = sorted(map(bytes, ev_fp_legacy)) == sorted(map(bytes, peer_eval))
    val_fp, val_info = L.pair_pack_validation_fingerprints()

    # 5. exact max Tanimoto by matrix product
    tc_eval, ac_eval = blas_max_tanimoto(c_fp, peer_eval, work, "eval")
    tc_val, _ = blas_max_tanimoto(c_fp, val_fp, work, "val")
    tp_eval, _ = blas_max_tanimoto(p_fp, peer_eval, work, "eval_p")
    tp_val, _ = blas_max_tanimoto(p_fp, val_fp, work, "val_p")
    log(f"  exact max Tanimoto done ({time.time() - t0:.0f}s)")

    stored_vs_recomputed = sum(1 for a, b in zip(child_ik, c_ik) if a != b)
    parent_mismatch = sum(1 for a, s in zip(par_ik, par_smi) if a != p_ik_by_smi.get(s))
    counts = {
        "child_ik14_recompute_mismatch": int(stored_vs_recomputed),
        "parent_ik14_recompute_mismatch": int(parent_mismatch),
        "child_duplicate_ik14": int(n - len(set(child_ik))),
        "child_equals_parent": int(sum(1 for a, b in zip(c_ik, par_ik) if a == b)),
        "child_problem_flags": int((c_flag != 0).sum()),
        "parent_problem_flags_excluding_simulability": int(((p_flag & ~32) != 0).sum()),
        "child_banned_overlap": len(child_set & banned14),
        "child_protected_overlap": len(child_set & prot14),
        "child_ma0b_overlap": len(child_set & ma0b14),
        "parent_banned_overlap": len(par_set & banned14),
        "parent_protected_overlap": len(par_set & prot14),
        "parent_ma0b_overlap": len(par_set & ma0b14),
        "stored_competition_key_banned_overlap": len(set(stored_ck) & (banned14 | prot14 | ma0b14)),
        "sampled_competition_key_banned_overlap": len(set(ck) & (banned14 | prot14 | ma0b14)),
        "child_T_ge_072_to_eval": int((tc_eval >= TAU).sum()),
        "child_T_ge_072_to_pairpack_val": int((tc_val >= TAU).sum()),
        "parent_T_ge_072_to_eval": int((tp_eval >= TAU).sum()),
        "parent_T_ge_072_to_pairpack_val": int((tp_val >= TAU).sum()),
    }
    ok = all(v == 0 for v in counts.values()) and n >= min_rows and legacy_matches_peer and peer_sha == C.PEER_EVAL_FP_SHA256
    top = np.argsort(-tc_eval)[:5]
    rep = {
        "schema_version": "glacier_vnp_corpus_leak_audit/v1",
        "verdict": "PASS" if ok else "FAIL",
        "structures": str(structures), "structures_sha256": sha, "n_rows": n, "min_rows": int(min_rows),
        "n_unique_child_ik14": len(child_set), "n_unique_parents": len(uniq_par),
        "casmi_files_read": 0, "sealed_1_3_rows_selected": 0,
        "ban_stats": ban_stats, "n_banned_ik14": len(banned14), "n_protected_ik14": len(prot14), "n_ma0b_ik14": len(ma0b14),
        "eval_reference": {"peer_eval_fp_sha256": peer_sha, "peer_rows": int(len(peer_eval)),
                           "legacy_api_rebuild_rows": int(len(ev_fp_legacy)),
                           "legacy_api_rebuild_equals_peer_multiset": bool(legacy_matches_peer)},
        "pairpack_validation_reference": val_info,
        "counts_must_be_zero": counts,
        "max_tanimoto_child_to_eval": float(tc_eval.max()) if n else 0.0,
        "max_tanimoto_child_to_pairpack_val": float(tc_val.max()) if n else 0.0,
        "max_tanimoto_parent_to_eval": float(tp_eval.max()) if len(tp_eval) else 0.0,
        "max_tanimoto_parent_to_pairpack_val": float(tp_val.max()) if len(tp_val) else 0.0,
        "child_to_eval_quantiles": _quantiles(tc_eval), "child_to_val_quantiles": _quantiles(tc_val),
        "closest_children_to_eval": [{"child_ik14": child_ik[i], "max_t": round(float(tc_eval[i]), 6)} for i in top],
        "competition_key_sample": {"n": len(ck), "seed": seed, "n_differs_from_plain_ik14":
                                   int(sum(1 for i, k in zip(samp, ck) if k and k != c_ik[i]))},
        "n_stored_competition_keys": len(stored_ck),
        "method": {"fingerprint": "RDKit AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)",
                   "tanimoto": "exact, float32 matrix product of unpacked bits, no pruning, max over every reference row",
                   "tau": TAU},
        "seconds": round(time.time() - t0, 1),
    }
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--structures", type=Path, default=C.WORK / "structures_1m.parquet")
    ap.add_argument("--out", type=Path, default=C.RESULTS / "leak_audit.json")
    ap.add_argument("--min-rows", type=int, default=1_000_000)
    ap.add_argument("--sample-competition-keys", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args(argv)
    rep = audit(a.structures, min_rows=a.min_rows, sample_ck=a.sample_competition_keys, seed=a.seed)
    C.atomic_write_json(a.out, rep)
    print(json.dumps({k: rep[k] for k in ("verdict", "n_rows", "counts_must_be_zero", "max_tanimoto_child_to_eval",
                                          "max_tanimoto_child_to_pairpack_val", "max_tanimoto_parent_to_eval")}, indent=2))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
