#!/usr/bin/env python3
"""Hard-negative balanced same-formula isomer slate builder for AtomPeak-IsoCross v1 (0 CU, CPU only).

For every molecule in the verified `w18b` IK14-disjoint training pack (`260,440` molecules:
`247,583` train + `12,857` val), samples up to `15` distinct same-formula isomer decoys
(`K <= 16` per slate) from `$INPUTS/formula_to_isomer/index` (built from `pool/pool.parquet`).

Strict guarantees:
  1. ZERO CASMI reads, ZERO `sealed_1_3` reads.
  2. Exact `15,953`-key ban union (`final_slice_t1.txt` + `exclude_keys.txt` + `exclude_alias_keys.txt`
     + `tier1.json` + `alias_keys_t1.json` + all 4 `dev04` answers' `metric_key` & `plain_ik14`)
     PLUS all `12,857` `val` keys (`plain_ik14` & `competition_key`) excluded from ALL decoys.
     Every selected decoy is verified under BOTH `index.key` (competition key) AND fresh RDKit
     stereo-free `MolToInchiKey[:14]`, asserting `0` overlap globally.
  3. CRITICAL ANTI-EXPOSURE-BIAS BALANCE: targets `8` Annotated/COCONUT (`biological | in_coconut`)
     + `7` PubChem-only same-formula decoys per slate (mixing high-Tanimoto hard close isomers
     with diverse same-formula isomers), never PubChem-only alone!
  4. Computes exact pairwise Morgan-2048 (radius=2) Tanimoto similarity between each decoy and the
     true molecule (for Soft-Tanimoto KL targets during training).
  5. Strips stereochemistry (`Chem.RemoveStereochemistry`, `isomericSmiles=False`) on ALL stored
     molecules (`0` stereo markers `@`, `/`, `\\`) so `P3 stereo_diff == 0.0` by construction.
  6. Saves compact `build/w19b_atompeak_isocross/isomer_slates.npz` strictly with `allow_pickle=False`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.atompeak_isocross.dataset import pack_smiles_pool  # noqa: E402
from pipeline.atompeak_isocross.featurize import MAX_ATOMS, strip_stereo  # noqa: E402
from pipeline.evaluation import identity as ID  # noqa: E402
from pipeline.formula_to_isomer import structures  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_PACK_DIR = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/pack")
DEFAULT_OUT_DIR = OUT / "w19b_atompeak_isocross"
DEFAULT_MANIFEST_COPY = ROOT / "pipeline" / "results" / "w19b_atompeak_isocross" / "slates_manifest.json"

DEV_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
EXPECTED_BAN_CANONICAL = 15330
EXPECTED_BAN_FULL = 15953
N_DECOYS_TARGET = 15
N_ANNOT_TARGET = 8
N_PUB_TARGET = 7


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_path(path: Path) -> Path:
    s = str(path).lower()
    if "casmi" in s or "sealed_1_3" in s:
        raise PermissionError(f"STRICT LOCK: refused reading forbidden path {path}")
    return path


def _build_full_ban_union(opened: list[dict[str, Any]]) -> tuple[set[str], dict[str, Any]]:
    """Build the exact 15,953-key ban union (zero CASMI, zero sealed_1_3)."""
    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    for fname in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "exclude_keys.txt", "exclude_alias_keys.txt"):
        p = _guard_path(frozen / fname)
        opened.append({"path": str(p), "role": "ban_source", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})

    banned, st = collect_banned_keys(ROOT, include_dev04=False)
    prot = ID.load_protected(frozen)
    assert set(prot["keys"]) <= banned, "protected final_slice_t1 keys missing from banned set"

    metric: set[str] = set()
    plain: set[str] = set()
    for ds, h in DEV_DATASETS.items():
        p = _guard_path(INPUTS / "evaluation" / ds / h / "answers.parquet")
        opened.append({"path": str(p), "role": "dev04_ban_answers", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        a = pq.read_table(p, columns=["metric_key", "plain_ik14"]).to_pandas()
        metric |= set(a["metric_key"].dropna().astype(str))
        plain |= set(a["plain_ik14"].dropna().astype(str))

    canonical = banned | metric
    full_ban = canonical | plain
    assert len(canonical) == EXPECTED_BAN_CANONICAL, f"Expected {EXPECTED_BAN_CANONICAL}, got {len(canonical)}"
    assert len(full_ban) == EXPECTED_BAN_FULL, f"Expected {EXPECTED_BAN_FULL}, got {len(full_ban)}"
    ban_14 = {k[:14] for k in full_ban if len(k) >= 14}
    stats = {
        **st,
        "protected_keys": prot["n_keys"],
        "dev04_metric_keys": len(metric),
        "canonical_total": len(canonical),
        "applied_full_ban_keys": len(full_ban),
        "applied_full_ban_14": len(ban_14),
        "casmi_files_read": 0,
    }
    return ban_14, stats


# ----------------------------------------------------------------------------- parallel helpers


def _pack_meta_chunk(smiles_chunk: list[str]) -> list[tuple[int, int, float, str | None]]:
    """Compute `(formula_key, n_atoms, exact_mass, comp_key_or_none)` for pack molecules."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[int, int, float, str | None]] = []
    for s in smiles_chunk:
        f = structures.neutral_form(s)
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((0, 0, 0.0, None))
            continue
        na = mol.GetNumAtoms()
        mass = float(Descriptors.ExactMolWt(mol))
        fk = int(f.formula_key) if f.drop is None else 0
        out.append((fk, na, mass, None))
    return out


def _comp_key_chunk(smiles_chunk: list[str]) -> list[str | None]:
    return [structures.competition_key(s) for s in smiles_chunk]


# Worker globals (initialized once per worker process via memory-mapped Index)
_W_IDX: Index | None = None
_W_DECOY_BAN: set[str] | None = None
_W_MORGAN_GEN: Any = None
_W_SEED: int = 20261212


def _init_slate_worker(index_dir: str, decoy_ban_14: set[str], seed: int) -> None:
    global _W_IDX, _W_DECOY_BAN, _W_MORGAN_GEN, _W_SEED
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _W_IDX = Index(Path(index_dir))
    _W_DECOY_BAN = decoy_ban_14
    _W_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _W_SEED = int(seed)


def _sample_side_indices(
    arr: np.ndarray,
    want: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(arr) <= want:
        return arr
    return rng.choice(arr, size=want, replace=False)


def _process_formula_chunk(
    tasks: list[tuple[int, list[tuple[int, str, str]]]],
) -> list[tuple[int, list[tuple[str, str, str, float, int]]]]:
    """Worker: for each `(formula_key, [(mol_idx, canon_smiles, plain_ik14), ...])`, sample up to 15
    balanced annotated+PubChem hard/diverse same-formula isomer decoys per molecule.

    Returns list of `(mol_idx, [(decoy_canon_smiles, decoy_comp_key, decoy_plain_ik14, tanimoto, is_bio), ...])`.
    """
    from rdkit import Chem, DataStructs

    assert _W_IDX is not None and _W_DECOY_BAN is not None and _W_MORGAN_GEN is not None
    idx = _W_IDX
    ban14 = _W_DECOY_BAN
    mgen = _W_MORGAN_GEN

    results: list[tuple[int, list[tuple[str, str, str, float, int]]]] = []

    for fk, mol_entries in tasks:
        M = len(mol_entries)
        a, b = idx.span(fk)
        if b <= a:
            for mid, _, _ in mol_entries:
                results.append((mid, []))
            continue

        tbl = idx.table.slice(a, b - a)
        keys_raw = tbl.column("key").to_pylist()
        smiles_raw = tbl.column("smiles").to_pylist()
        bio_arr = tbl.column("biological").to_numpy(zero_copy_only=False).astype(np.bool_)
        coco_arr = tbl.column("in_coconut").to_numpy(zero_copy_only=False).astype(np.bool_)

        # Filter banned competition keys BEFORE RDKit
        keep_coco: list[int] = []
        keep_bio_other: list[int] = []
        keep_pub: list[int] = []
        for i, k in enumerate(keys_raw):
            if not k or k[:14] in ban14:
                continue
            if coco_arr[i]:
                keep_coco.append(i)
            elif bio_arr[i]:
                keep_bio_other.append(i)
            else:
                keep_pub.append(i)

        if not (keep_coco or keep_bio_other or keep_pub):
            for mid, _, _ in mol_entries:
                results.append((mid, []))
            continue

        rng = np.random.default_rng((_W_SEED ^ (int(fk) & 0xFFFFFFFF)) & 0xFFFFFFFF)
        pool_per_side = min(max(56, 8 * M), 256)

        # Balanced Annotated/COCONUT pool (preferring COCONUT + broader biological equally)
        arr_coco = np.asarray(keep_coco, dtype=np.int64)
        arr_bio_o = np.asarray(keep_bio_other, dtype=np.int64)
        n_coco_want = min(len(arr_coco), max(pool_per_side // 2, pool_per_side - len(arr_bio_o)))
        n_bio_o_want = min(len(arr_bio_o), pool_per_side - n_coco_want)
        sel_annot = np.concatenate([
            _sample_side_indices(arr_coco, n_coco_want, rng),
            _sample_side_indices(arr_bio_o, n_bio_o_want, rng),
        ])

        arr_pub = np.asarray(keep_pub, dtype=np.int64)
        # If one side is short, give extra budget to the other side so small formulas still get full 15 decoys
        pub_want = pool_per_side + max(0, pool_per_side - len(sel_annot))
        sel_pub = _sample_side_indices(arr_pub, min(len(arr_pub), pub_want), rng)
        if len(sel_pub) < pool_per_side and (len(arr_coco) + len(arr_bio_o)) > len(sel_annot):
            extra = pool_per_side - len(sel_pub)
            all_annot = np.concatenate([arr_coco, arr_bio_o])
            sel_annot = _sample_side_indices(all_annot, min(len(all_annot), pool_per_side + extra), rng)

        cand_rows = np.concatenate([sel_annot, sel_pub])
        cand_is_annot = np.concatenate([
            np.ones(len(sel_annot), dtype=np.int8),
            np.zeros(len(sel_pub), dtype=np.int8),
        ])

        # Parse candidate pool once per formula -> stereo-stripped canonical SMILES + Morgan-2048 FP
        pool_smiles: list[str] = []
        pool_ckeys: list[str] = []
        pool_bio: list[int] = []
        pool_fps: list[Any] = []
        pool_mols: list[Any] = []
        seen_canon: set[str] = set()
        seen_ckey: set[str] = set()

        for row_i, is_bio_i in zip(cand_rows.tolist(), cand_is_annot.tolist()):
            ck = keys_raw[row_i][:14]
            if ck in seen_ckey:
                continue
            raw_s = smiles_raw[row_i]
            canon_s = strip_stereo(raw_s)
            if canon_s is None or canon_s in seen_canon:
                continue
            m = Chem.MolFromSmiles(canon_s)
            if m is None:
                continue
            na = m.GetNumAtoms()
            if na < 2 or na > MAX_ATOMS:
                continue
            fp = mgen.GetFingerprint(m)
            seen_canon.add(canon_s)
            seen_ckey.add(ck)
            pool_smiles.append(canon_s)
            pool_ckeys.append(ck)
            pool_bio.append(int(is_bio_i))
            pool_fps.append(fp)
            pool_mols.append(m)

        if not pool_fps:
            for mid, _, _ in mol_entries:
                results.append((mid, []))
            continue

        pool_bio_arr = np.asarray(pool_bio, dtype=np.int8)
        # Lazy per-formula cache of fresh RDKit plain InChIKey[:14] (computed only for picked candidates!)
        plain_ik_cache: dict[int, str] = {}

        def _get_plain_ik14(ci: int) -> str:
            hit = plain_ik_cache.get(ci)
            if hit is not None:
                return hit
            try:
                ik = (Chem.MolToInchiKey(pool_mols[ci]) or "")[:14]
            except Exception:
                ik = ""
            plain_ik_cache[ci] = ik
            return ik

        for mid, m_canon, m_ik14 in mol_entries:
            qm = Chem.MolFromSmiles(m_canon)
            if qm is None or qm.GetNumAtoms() > MAX_ATOMS:
                results.append((mid, []))
                continue
            qfp = mgen.GetFingerprint(qm)
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, pool_fps), dtype=np.float32)

            # Eligible indices excluding self by canonical SMILES and competition key
            elig_annot: list[int] = []
            elig_pub: list[int] = []
            for ci in range(len(pool_fps)):
                if pool_smiles[ci] == m_canon or pool_ckeys[ci] == m_ik14:
                    continue
                if pool_bio_arr[ci] == 1:
                    elig_annot.append(ci)
                else:
                    elig_pub.append(ci)

            picked: list[tuple[str, str, str, float, int]] = []
            used_iks: set[str] = {m_ik14}
            used_ci: set[int] = set()

            def _try_add(ci: int) -> bool:
                if ci in used_ci:
                    return False
                pik = _get_plain_ik14(ci)
                if not pik or pik in ban14 or pik in used_iks:
                    return False
                ck = pool_ckeys[ci]
                if ck in used_iks:
                    return False
                used_ci.add(ci)
                used_iks.add(pik)
                used_iks.add(ck)
                picked.append((pool_smiles[ci], ck, pik, float(sims[ci]), int(pool_bio_arr[ci])))
                return True

            def _pick_from_side(elig: list[int], target_n: int) -> None:
                if target_n <= 0 or not elig:
                    return
                elig_arr = np.asarray(elig, dtype=np.int64)
                s_vals = sims[elig_arr]
                # Order descending by Tanimoto for hard close-isomer selection (excluding identical-FP 1.0 dupes first)
                hard_order = elig_arr[np.argsort(-s_vals, kind="mergesort")]
                n_hard = target_n // 2
                added = 0
                for ci in hard_order.tolist():
                    if added >= n_hard:
                        break
                    if sims[ci] >= 0.9999 and pool_smiles[ci] == m_canon:
                        continue
                    if _try_add(ci):
                        added += 1
                # Fill remaining slots from diverse shuffled remainder of this side
                rem = [ci for ci in elig if ci not in used_ci]
                if rem:
                    rng.shuffle(rem)
                    for ci in rem:
                        if added >= target_n:
                            break
                        if _try_add(ci):
                            added += 1

            # Primary balanced targets: 8 Annotated/COCONUT + 7 PubChem-only
            _pick_from_side(elig_annot, N_ANNOT_TARGET)
            _pick_from_side(elig_pub, N_PUB_TARGET)

            # Backfill from whichever side still has unused isomers up to 15 decoys
            if len(picked) < N_DECOYS_TARGET:
                rem_all = [ci for ci in (elig_annot + elig_pub) if ci not in used_ci]
                if rem_all:
                    rng.shuffle(rem_all)
                    for ci in rem_all:
                        if len(picked) >= N_DECOYS_TARGET:
                            break
                        _try_add(ci)

            results.append((mid, picked))

    return results


# ----------------------------------------------------------------------------- main builder


def build_isomer_slates(
    pack_dir: Path,
    out_dir: Path,
    *,
    index_dir: Path | None = None,
    n_proc: int = 10,
    seed: int = 20261212,
    manifest_copy_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    pack_dir = _guard_path(Path(pack_dir))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_dir = Path(index_dir) if index_dir is not None else (INPUTS / "formula_to_isomer" / "index")
    opened: list[dict[str, Any]] = []

    _log("1/5 Building exact 15,953-key ban union (0 CASMI reads, 0 sealed_1_3 reads)...")
    ban_14, ban_stats = _build_full_ban_union(opened)

    mol_pq = _guard_path(pack_dir / "molecules.parquet")
    opened.append({"path": str(mol_pq), "role": "pack_molecules", "bytes": mol_pq.stat().st_size, "sha256": _sha256_file(mol_pq)})
    df = pq.read_table(mol_pq, columns=["mol_idx", "canonical_smiles", "ik14", "mol_mass", "is_val"]).to_pandas()
    df = df.sort_values("mol_idx").reset_index(drop=True)
    n_pack = len(df)
    assert np.array_equal(df["mol_idx"].to_numpy(dtype=np.int64), np.arange(n_pack)), "mol_idx not contiguous 0..N-1"

    pack_smiles = df["canonical_smiles"].astype(str).tolist()
    pack_ik14 = df["ik14"].astype(str).tolist()
    pack_is_val = df["is_val"].to_numpy(dtype=np.bool_)

    # Verify pack itself has 0 overlap with ban and 0 train/val overlap
    tr_iks = set(df.loc[~pack_is_val, "ik14"].astype(str))
    va_iks = set(df.loc[pack_is_val, "ik14"].astype(str))
    assert len((tr_iks | va_iks) & ban_14) == 0, "pack molecules overlap ban set!"
    assert len(tr_iks & va_iks) == 0, "pack train/val IK14 overlap!"

    # Also compute competition_keys of all val molecules so NO val key leaks as a decoy under tautomer canonicalization
    _log(f"2/5 Computing val competition keys ({len(va_iks):,} val mols) and pack formula keys ({n_pack:,} mols) on {n_proc} workers...")
    val_smiles = df.loc[pack_is_val, "canonical_smiles"].astype(str).tolist()
    val_chunks = [val_smiles[i : i + 1000] for i in range(0, len(val_smiles), 1000)]
    val_ckeys: set[str] = set()
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for part in ex.map(_comp_key_chunk, val_chunks):
            for k in part:
                if k:
                    val_ckeys.add(k[:14])
    decoy_ban_14 = ban_14 | va_iks | val_ckeys
    _log(f"  decoy_ban_14 total={len(decoy_ban_14):,} (full_ban_14={len(ban_14):,}, val_ik14={len(va_iks):,}, val_ckeys={len(val_ckeys):,})")

    # Compute formula keys, n_atoms, exact mass for all pack molecules
    f_chunks = [pack_smiles[i : i + 5000] for i in range(0, n_pack, 5000)]
    meta_rows: list[tuple[int, int, float, str | None]] = []
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for part in ex.map(_pack_meta_chunk, f_chunks):
            meta_rows.extend(part)

    mol_fk = np.array([r[0] for r in meta_rows], dtype=np.uint64)
    mol_n_atoms = np.array([r[1] for r in meta_rows], dtype=np.uint16)
    mol_mass = np.array([r[2] for r in meta_rows], dtype=np.float32)

    # Group pack molecules by formula_key
    fk_groups: dict[int, list[tuple[int, str, str]]] = {}
    n_no_fk = 0
    n_over_atoms = 0
    for mid in range(n_pack):
        fk = int(mol_fk[mid])
        na = int(mol_n_atoms[mid])
        if fk == 0:
            n_no_fk += 1
            continue
        if na < 2 or na > MAX_ATOMS:
            n_over_atoms += 1
            continue
        fk_groups.setdefault(fk, []).append((mid, pack_smiles[mid], pack_ik14[mid][:14]))

    # Sort formula groups heaviest-first for balanced multi-process scheduling
    fk_items = sorted(fk_groups.items(), key=lambda kv: -len(kv[1]))
    _log(
        f"3/5 Sampling up to {N_DECOYS_TARGET} balanced decoys/mol across {len(fk_items):,} unique formulas "
        f"(dropped no_fk={n_no_fk}, n_atoms>{MAX_ATOMS}={n_over_atoms}) on {n_proc} workers..."
    )

    chunk_sz = 128
    task_chunks = [fk_items[i : i + chunk_sz] for i in range(0, len(fk_items), chunk_sz)]
    raw_slates: list[list[tuple[str, str, str, float, int]]] = [[] for _ in range(n_pack)]

    t_s = time.time()
    done_chunks = 0
    with ProcessPoolExecutor(
        max_workers=n_proc,
        initializer=_init_slate_worker,
        initargs=(str(idx_dir), decoy_ban_14, seed),
    ) as ex:
        for part in ex.map(_process_formula_chunk, task_chunks):
            for mid, decs in part:
                raw_slates[mid] = decs
            done_chunks += 1
            if done_chunks % 50 == 0 or done_chunks == len(task_chunks):
                _log(f"  processed {done_chunks}/{len(task_chunks)} formula chunks ({time.time() - t_s:.1f}s)")

    _log("4/5 Deduplicating unified stereo-free SMILES pool and running strict zero-leakage assertions...")
    # Unified SMILES pool: 0..n_pack-1 = pack molecules, n_pack.. = unique decoys
    smiles_list: list[str] = list(pack_smiles)
    decoy_smi_to_id: dict[str, int] = {s: i for i, s in enumerate(pack_smiles)}

    K_MAX = N_DECOYS_TARGET + 1  # 16
    slate_mol_ids = np.full((n_pack, K_MAX), -1, dtype=np.int32)
    slate_tanimoto = np.zeros((n_pack, K_MAX), dtype=np.float32)
    slate_valid = np.zeros((n_pack, K_MAX), dtype=np.bool_)
    slate_is_bio = np.full((n_pack, K_MAX), -1, dtype=np.int8)
    slate_k = np.zeros(n_pack, dtype=np.uint8)

    all_decoy_ckeys: set[str] = set()
    all_decoy_piks: set[str] = set()
    n_annot_dec = 0
    n_pub_dec = 0
    n_self_hits = 0
    n_stereo_chars = 0
    tan_values: list[float] = []

    # Check zero stereo markers on pack molecules
    for s in pack_smiles:
        if "@" in s or "/" in s or "\\" in s:
            n_stereo_chars += 1

    for mid in range(n_pack):
        na = int(mol_n_atoms[mid])
        if na < 2 or na > MAX_ATOMS:
            continue
        slate_mol_ids[mid, 0] = mid
        slate_tanimoto[mid, 0] = 1.0
        slate_valid[mid, 0] = True
        slate_is_bio[mid, 0] = 1  # true molecule
        k_cur = 1

        self_ik = pack_ik14[mid][:14]
        for d_smi, d_ck, d_pik, d_tan, d_bio in raw_slates[mid]:
            if k_cur >= K_MAX:
                break
            if d_ck == self_ik or d_pik == self_ik or d_smi == pack_smiles[mid]:
                n_self_hits += 1
                continue
            if "@" in d_smi or "/" in d_smi or "\\" in d_smi:
                n_stereo_chars += 1
            all_decoy_ckeys.add(d_ck)
            all_decoy_piks.add(d_pik)
            did = decoy_smi_to_id.get(d_smi)
            if did is None:
                did = len(smiles_list)
                decoy_smi_to_id[d_smi] = did
                smiles_list.append(d_smi)
            slate_mol_ids[mid, k_cur] = did
            slate_tanimoto[mid, k_cur] = d_tan
            slate_valid[mid, k_cur] = True
            slate_is_bio[mid, k_cur] = d_bio
            if d_bio == 1:
                n_annot_dec += 1
            else:
                n_pub_dec += 1
            tan_values.append(d_tan)
            k_cur += 1
        slate_k[mid] = k_cur

    # HARD ZERO-LEAKAGE & STEREO ASSERTIONS
    overlap_ban_ck = len(all_decoy_ckeys & ban_14)
    overlap_ban_pik = len(all_decoy_piks & ban_14)
    overlap_val_ck = len(all_decoy_ckeys & (va_iks | val_ckeys))
    overlap_val_pik = len(all_decoy_piks & (va_iks | val_ckeys))
    assert overlap_ban_ck == 0, f"LEAKAGE: {overlap_ban_ck} decoy competition keys hit full_ban!"
    assert overlap_ban_pik == 0, f"LEAKAGE: {overlap_ban_pik} decoy RDKit plain ik14s hit full_ban!"
    assert overlap_val_ck == 0, f"LEAKAGE: {overlap_val_ck} decoy competition keys hit val keys!"
    assert overlap_val_pik == 0, f"LEAKAGE: {overlap_val_pik} decoy RDKit plain ik14s hit val keys!"
    assert n_self_hits == 0, f"Found {n_self_hits} self-matches in decoys!"
    assert n_stereo_chars == 0, f"Found {n_stereo_chars} SMILES with stereo markers!"

    _log(f"5/5 Packing {len(smiles_list):,} unique stereo-free SMILES and writing allow_pickle=False NPZ...")
    smi_bytes, smi_ptr = pack_smiles_pool(smiles_list)

    npz_path = out_dir / "isomer_slates.npz"
    tmp_npz = out_dir / "isomer_slates.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        slate_mol_ids=slate_mol_ids,
        slate_tanimoto=slate_tanimoto,
        slate_valid=slate_valid,
        slate_is_bio=slate_is_bio,
        slate_k=slate_k,
        mol_mass=mol_mass,
        mol_n_atoms=mol_n_atoms,
        mol_is_val=pack_is_val,
        mol_smiles_bytes=smi_bytes,
        mol_smiles_ptr=smi_ptr,
    )
    tmp_npz.replace(npz_path)

    # Verify reload strictly with allow_pickle=False
    chk = np.load(npz_path, allow_pickle=False)
    assert set(chk.files) >= {"slate_mol_ids", "slate_tanimoto", "slate_valid", "slate_k", "mol_smiles_bytes", "mol_smiles_ptr"}
    chk.close()

    tan_arr = np.asarray(tan_values, dtype=np.float32) if tan_values else np.zeros(1, dtype=np.float32)
    tot_dec = max(n_annot_dec + n_pub_dec, 1)
    tr_mask = ~pack_is_val
    va_mask = pack_is_val

    manifest = {
        "schema_version": "atompeak_isocross_slates/v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 2),
        "seed": seed,
        "allow_pickle": False,
        "anti_leakage": {
            **ban_stats,
            "val_plain_ik14": len(va_iks),
            "val_comp_keys": len(val_ckeys),
            "decoy_ban_union_14": len(decoy_ban_14),
            "decoy_overlap_full_ban_comp_key": overlap_ban_ck,
            "decoy_overlap_full_ban_rdkit_ik14": overlap_ban_pik,
            "decoy_overlap_val_comp_key": overlap_val_ck,
            "decoy_overlap_val_rdkit_ik14": overlap_val_pik,
            "decoy_self_hits": n_self_hits,
            "stereo_marker_smiles": n_stereo_chars,
            "casmi_files_read": 0,
        },
        "counts": {
            "pack_molecules": int(n_pack),
            "train_molecules": int(tr_mask.sum()),
            "val_molecules": int(va_mask.sum()),
            "train_slates_k_ge_2": int((slate_k[tr_mask] >= 2).sum()),
            "val_slates_k_ge_2": int((slate_k[va_mask] >= 2).sum()),
            "train_slates_full_16": int((slate_k[tr_mask] == K_MAX).sum()),
            "val_slates_full_16": int((slate_k[va_mask] == K_MAX).sum()),
            "mean_k_all": round(float(slate_k.mean()), 3),
            "mean_k_ge_2": round(float(slate_k[slate_k >= 2].mean()), 3),
            "unique_smiles_total": int(len(smiles_list)),
            "unique_decoy_smiles_added": int(len(smiles_list) - n_pack),
            "unique_formulas_queried": int(len(fk_items)),
            "total_decoy_slots": int(n_annot_dec + n_pub_dec),
            "annotated_coconut_decoys": int(n_annot_dec),
            "pubchem_only_decoys": int(n_pub_dec),
            "annotated_decoy_share": round(n_annot_dec / tot_dec, 4),
            "pubchem_only_decoy_share": round(n_pub_dec / tot_dec, 4),
        },
        "tanimoto_stats": {
            "mean": round(float(tan_arr.mean()), 4),
            "p10": round(float(np.quantile(tan_arr, 0.10)), 4),
            "p25": round(float(np.quantile(tan_arr, 0.25)), 4),
            "p50": round(float(np.quantile(tan_arr, 0.50)), 4),
            "p75": round(float(np.quantile(tan_arr, 0.75)), 4),
            "p90": round(float(np.quantile(tan_arr, 0.90)), 4),
            "p95": round(float(np.quantile(tan_arr, 0.95)), 4),
        },
        "output": {
            "path": str(npz_path),
            "bytes": int(npz_path.stat().st_size),
            "mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256_file(npz_path),
        },
        "opened_paths": opened,
    }
    man_path = out_dir / "isomer_slates_manifest.json"
    man_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    man_path.write_text(man_text, encoding="utf-8")
    if manifest_copy_path is not None:
        manifest_copy_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_copy_path.write_text(man_text, encoding="utf-8")

    _log(
        f"DONE in {manifest['build_seconds']}s | {npz_path} ({manifest['output']['mb']} MiB) | "
        f"train K>=2={manifest['counts']['train_slates_k_ge_2']:,} (K=16: {manifest['counts']['train_slates_full_16']:,}) | "
        f"val K>=2={manifest['counts']['val_slates_k_ge_2']:,} | "
        f"annot={manifest['counts']['annotated_decoy_share']:.1%} pub={manifest['counts']['pubchem_only_decoy_share']:.1%} | "
        f"tan_p50={manifest['tanimoto_stats']['p50']:.3f} p90={manifest['tanimoto_stats']['p90']:.3f}"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build hard-negative balanced same-formula isomer slates (0 CU).")
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--index", type=Path, default=None)
    ap.add_argument("--n-proc", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--manifest-copy", type=Path, default=DEFAULT_MANIFEST_COPY)
    args = ap.parse_args(argv)
    build_isomer_slates(
        args.pack,
        args.out,
        index_dir=args.index,
        n_proc=min(max(1, args.n_proc), 12),
        seed=args.seed,
        manifest_copy_path=args.manifest_copy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
