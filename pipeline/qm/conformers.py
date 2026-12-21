"""Shared stereo-stripped 3D conformer generation & `dev04` top-25 shortlist cache (`qm_conformers/v1`).

Reusable across `QM-01`, `QM-02`, and `QM-03` so the same stereo-stripped `dev04` top-25
shortlist SMILES are embedded once and shared read-only.

Mandatory guardrails:
  1. Stereo-annotation firewall: every SMILES is canonicalized with
     `Chem.RemoveStereochemistry(mol)` BEFORE `ETKDGv3` 3D embedding (`randomSeed=20261204`).
  2. Strict per-molecule `3.0 s` timeout guard around `ETKDGv3 + MMFF94s`.
     Failures are recorded with `ok=False` (downstream callers impute neutral `0.0` + `qm_missing=1`).
  3. Zero CASMI access: `extract_dev04_top25_smiles` enforces `DEV_DATASETS` and excludes
     `fold == "external_check"`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from pipeline.qm import ALLOWED_ELEMENTS_Z

RDLogger.DisableLog("rdApp.*")

CONFORMER_SCHEMA_VERSION = "qm_conformers/v1"
DEFAULT_RANDOM_SEED = 20261204
DEFAULT_MAX_ATTEMPTS = 15
DEFAULT_MMFF_MAX_ITERS = 80
DEFAULT_TIMEOUT_S = 3.0

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)


def assert_no_casmi_datasets(datasets: Sequence[str]) -> None:
    """Hard CASMI lock: refuse any dataset outside `DEV_DATASETS` or containing 'casmi'."""
    for ds in datasets:
        s = str(ds)
        if "casmi" in s.lower() or s not in DEV_DATASETS:
            raise PermissionError(
                f"STRICT CASMI LOCK: dataset {s!r} is not in DEV_DATASETS {DEV_DATASETS}"
            )


def strip_stereo_smiles(smiles: str) -> str | None:
    """Parse `smiles`, remove all stereochemistry, and return canonical stereo-free SMILES.

    Returns `None` if `smiles` cannot be parsed by RDKit.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)


def mol_is_aimnet_supported(mol: Chem.Mol) -> bool:
    """Return True iff every atom in `mol` has atomic number supported by `AIMNet2`."""
    if mol is None or mol.GetNumAtoms() == 0:
        return False
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in ALLOWED_ELEMENTS_Z:
            return False
    return True


@dataclass(frozen=True)
class ConformerResult:
    """Result of stereo-stripped 3D conformer generation for one molecule."""

    canonical_smiles: str
    ok: bool
    timed_out: bool
    error: str
    numbers: np.ndarray  # int16 (N_atoms,)
    coords: np.ndarray  # float32 (N_atoms, 3) in Angstroms
    charge: int
    mmff_energy: float
    elapsed_s: float


def _embed_and_minimize_mol(
    mol_no_stereo: Chem.Mol,
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    mmff_max_iters: int = DEFAULT_MMFF_MAX_ITERS,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Internal RDKit ETKDGv3 + MMFF94s embedding on an already stereo-stripped mol."""
    mol_h = Chem.AddHs(mol_no_stereo)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    params.numThreads = 1
    params.maxIterations = int(max_attempts)
    params.useRandomCoords = False

    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        params_rand = AllChem.ETKDGv3()
        params_rand.randomSeed = int(random_seed)
        params_rand.numThreads = 1
        params_rand.maxIterations = int(max_attempts)
        params_rand.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params_rand)

    if cid < 0:
        raise RuntimeError("ETKDGv3 embedding failed")

    mmff_energy = float("nan")
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=int(mmff_max_iters))
                mmff_energy = float(ff.CalcEnergy())
        elif AllChem.UFFHasAllMoleculeParams(mol_h):
            ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=int(mmff_max_iters))
                mmff_energy = float(ff.CalcEnergy())
    except Exception:
        # Keep embedded 3D coordinates even if force-field minimization fails on an unusual valence
        pass

    conf = mol_h.GetConformer(cid)
    n_atoms = mol_h.GetNumAtoms()
    numbers = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int16)
    coords = np.zeros((n_atoms, 3), dtype=np.float32)
    for i in range(n_atoms):
        pos = conf.GetAtomPosition(i)
        coords[i, 0] = pos.x
        coords[i, 1] = pos.y
        coords[i, 2] = pos.z

    charge = int(Chem.GetFormalCharge(mol_h))
    return numbers, coords, charge, mmff_energy


class _EmbedTimeoutError(TimeoutError):
    pass


def _embed_with_sigalrm(
    mol_no_stereo: Chem.Mol,
    *,
    random_seed: int,
    max_attempts: int,
    mmff_max_iters: int,
    timeout_s: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run `_embed_and_minimize_mol` with a POSIX `SIGALRM` hard timeout when in main thread."""
    def _handler(_signum: int, _frame: Any) -> None:
        raise _EmbedTimeoutError(f"conformer generation exceeded {timeout_s:.2f}s timeout")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    try:
        return _embed_and_minimize_mol(
            mol_no_stereo,
            random_seed=random_seed,
            max_attempts=max_attempts,
            mmff_max_iters=mmff_max_iters,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def _embed_in_subprocess(
    canonical_smiles: str,
    *,
    random_seed: int,
    max_attempts: int,
    mmff_max_iters: int,
    timeout_s: float,
) -> tuple[bool, bool, str, np.ndarray, np.ndarray, int, float]:
    """Fallback strict timeout via spawned child process when `SIGALRM` is unavailable (non-main thread)."""
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    q: Any = ctx.Queue(maxsize=1)

    def _worker(smi: str, seed: int, attempts: int, iters: int, out_q: Any) -> None:
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                out_q.put((False, "parse_failed", None, None, 0, float("nan")))
                return
            Chem.RemoveStereochemistry(m)
            nums, xyz, chg, e = _embed_and_minimize_mol(
                m, random_seed=seed, max_attempts=attempts, mmff_max_iters=iters
            )
            out_q.put((True, "", nums, xyz, chg, e))
        except Exception as exc:
            out_q.put((False, str(exc), None, None, 0, float("nan")))

    proc = ctx.Process(
        target=_worker,
        args=(canonical_smiles, random_seed, max_attempts, mmff_max_iters, q),
    )
    proc.start()
    proc.join(timeout=float(timeout_s))
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        return (
            False,
            True,
            f"conformer generation exceeded {timeout_s:.2f}s timeout",
            np.empty(0, dtype=np.int16),
            np.empty((0, 3), dtype=np.float32),
            0,
            float("nan"),
        )
    try:
        ok, err, nums, xyz, chg, e = q.get_nowait()
    except queue.Empty:
        return (
            False,
            False,
            f"worker exited with code {proc.exitcode}",
            np.empty(0, dtype=np.int16),
            np.empty((0, 3), dtype=np.float32),
            0,
            float("nan"),
        )
    if not ok or nums is None or xyz is None:
        return (
            False,
            False,
            str(err),
            np.empty(0, dtype=np.int16),
            np.empty((0, 3), dtype=np.float32),
            0,
            float("nan"),
        )
    return True, False, "", nums, xyz, int(chg), float(e)


def generate_stereo_stripped_conformer(
    smiles: str,
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    mmff_max_iters: int = DEFAULT_MMFF_MAX_ITERS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    require_aimnet_elements: bool = True,
    hard_timeout: bool = False,
) -> ConformerResult:
    """Generate one stereo-stripped 3D `ETKDGv3 + MMFF94s` conformer with a strict timeout guard.

    Guarantees exact stereo-invariance: two stereoisomers (`@`/`@@`, `E`/`Z`) produce identical
    `canonical_smiles`, `numbers`, `coords`, and `mmff_energy`.

    When `hard_timeout=True`, runs RDKit embedding in an isolated child process so C++ calls
    that release the GIL are forcibly terminated if they exceed `timeout_s`.
    """
    t0 = time.perf_counter()
    can = strip_stereo_smiles(smiles)
    if can is None:
        return ConformerResult(
            canonical_smiles="",
            ok=False,
            timed_out=False,
            error="invalid_smiles",
            numbers=np.empty(0, dtype=np.int16),
            coords=np.empty((0, 3), dtype=np.float32),
            charge=0,
            mmff_energy=float("nan"),
            elapsed_s=time.perf_counter() - t0,
        )

    mol = Chem.MolFromSmiles(can)
    if mol is None:
        return ConformerResult(
            canonical_smiles=can,
            ok=False,
            timed_out=False,
            error="canonical_reparse_failed",
            numbers=np.empty(0, dtype=np.int16),
            coords=np.empty((0, 3), dtype=np.float32),
            charge=0,
            mmff_energy=float("nan"),
            elapsed_s=time.perf_counter() - t0,
        )
    Chem.RemoveStereochemistry(mol)

    if require_aimnet_elements and not mol_is_aimnet_supported(mol):
        return ConformerResult(
            canonical_smiles=can,
            ok=False,
            timed_out=False,
            error="unsupported_element",
            numbers=np.empty(0, dtype=np.int16),
            coords=np.empty((0, 3), dtype=np.float32),
            charge=int(Chem.GetFormalCharge(mol)),
            mmff_energy=float("nan"),
            elapsed_s=time.perf_counter() - t0,
        )

    if timeout_s <= 0.0:
        return ConformerResult(
            canonical_smiles=can,
            ok=False,
            timed_out=True,
            error=f"conformer generation exceeded {timeout_s:.2f}s timeout",
            numbers=np.empty(0, dtype=np.int16),
            coords=np.empty((0, 3), dtype=np.float32),
            charge=int(Chem.GetFormalCharge(mol)),
            mmff_energy=float("nan"),
            elapsed_s=time.perf_counter() - t0,
        )

    use_sigalrm = (not hard_timeout) and hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    if use_sigalrm:
        try:
            nums, xyz, chg, e = _embed_with_sigalrm(
                mol,
                random_seed=random_seed,
                max_attempts=max_attempts,
                mmff_max_iters=mmff_max_iters,
                timeout_s=timeout_s,
            )
            return ConformerResult(
                canonical_smiles=can,
                ok=True,
                timed_out=False,
                error="",
                numbers=nums,
                coords=xyz,
                charge=chg,
                mmff_energy=e,
                elapsed_s=time.perf_counter() - t0,
            )
        except ValueError:
            # signal only works in main thread -> fall back to subprocess guard
            pass
        except _EmbedTimeoutError as exc:
            return ConformerResult(
                canonical_smiles=can,
                ok=False,
                timed_out=True,
                error=str(exc),
                numbers=np.empty(0, dtype=np.int16),
                coords=np.empty((0, 3), dtype=np.float32),
                charge=int(Chem.GetFormalCharge(mol)),
                mmff_energy=float("nan"),
                elapsed_s=time.perf_counter() - t0,
            )
        except Exception as exc:
            return ConformerResult(
                canonical_smiles=can,
                ok=False,
                timed_out=False,
                error=str(exc),
                numbers=np.empty(0, dtype=np.int16),
                coords=np.empty((0, 3), dtype=np.float32),
                charge=int(Chem.GetFormalCharge(mol)),
                mmff_energy=float("nan"),
                elapsed_s=time.perf_counter() - t0,
            )

    ok, timed_out, err, nums, xyz, chg, e = _embed_in_subprocess(
        can,
        random_seed=random_seed,
        max_attempts=max_attempts,
        mmff_max_iters=mmff_max_iters,
        timeout_s=timeout_s,
    )
    return ConformerResult(
        canonical_smiles=can,
        ok=ok,
        timed_out=timed_out,
        error=err,
        numbers=nums,
        coords=xyz,
        charge=chg,
        mmff_energy=e,
        elapsed_s=time.perf_counter() - t0,
    )


def _watchdog_worker_loop(
    in_q: Any,
    out_q: Any,
    seed: int,
    max_attempts: int,
    mmff_iters: int,
    req_el: bool,
) -> None:
    """Persistent worker process: embeds one molecule at a time so supervisor can hard-kill on hang."""
    os.environ["OMP_NUM_THREADS"] = "1"
    while True:
        smi = in_q.get()
        if smi is None:
            break
        res = generate_stereo_stripped_conformer(
            smi,
            random_seed=seed,
            max_attempts=max_attempts,
            mmff_max_iters=mmff_iters,
            timeout_s=30.0,  # supervisor enforces strict per-molecule wall-clock timeout
            require_aimnet_elements=req_el,
            hard_timeout=False,
        )
        out_q.put(res)


def _run_with_hard_worker_timeout(
    uniq: list[str],
    *,
    random_seed: int,
    max_attempts: int,
    mmff_max_iters: int,
    timeout_s: float,
    require_aimnet_elements: bool,
    n_workers: int,
) -> list[ConformerResult]:
    """Run `uniq` across `n_workers` persistent processes with strict per-molecule hard kill."""
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")

    def _spawn() -> tuple[Any, Any, Any]:
        iq = ctx.Queue(maxsize=1)
        oq = ctx.Queue(maxsize=1)
        p = ctx.Process(
            target=_watchdog_worker_loop,
            args=(iq, oq, random_seed, max_attempts, mmff_max_iters, require_aimnet_elements),
        )
        p.start()
        return p, iq, oq

    workers = [_spawn() for _ in range(n_workers)]
    active: list[tuple[str, float] | None] = [None] * n_workers
    next_idx = 0
    results: list[ConformerResult] = []

    def _dispatch(slot: int) -> None:
        nonlocal next_idx
        if next_idx < len(uniq):
            smi = uniq[next_idx]
            next_idx += 1
            workers[slot][1].put(smi)
            active[slot] = (smi, time.monotonic())
        else:
            active[slot] = None

    for slot in range(n_workers):
        _dispatch(slot)

    try:
        while any(a is not None for a in active):
            progressed = False
            now = time.monotonic()
            for slot in range(n_workers):
                st = active[slot]
                if st is None:
                    continue
                smi, t_start = st
                p, iq, oq = workers[slot]
                try:
                    res = oq.get_nowait()
                    results.append(res)
                    _dispatch(slot)
                    progressed = True
                    continue
                except queue.Empty:
                    pass
                if (now - t_start) > float(timeout_s):
                    # Hard-kill hung C++ RDKit worker and respawn clean process
                    if p.is_alive():
                        p.kill()
                    p.join(timeout=1.0)
                    results.append(
                        ConformerResult(
                            canonical_smiles=smi,
                            ok=False,
                            timed_out=True,
                            error=f"conformer generation exceeded {timeout_s:.2f}s hard timeout",
                            numbers=np.empty(0, dtype=np.int16),
                            coords=np.empty((0, 3), dtype=np.float32),
                            charge=0,
                            mmff_energy=float("nan"),
                            elapsed_s=now - t_start,
                        )
                    )
                    workers[slot] = _spawn()
                    _dispatch(slot)
                    progressed = True
            if not progressed:
                time.sleep(0.005)
    finally:
        for p, iq, _ in workers:
            if p.is_alive():
                try:
                    iq.put_nowait(None)
                except Exception:
                    pass
                p.join(timeout=1.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=1.0)

    results.sort(key=lambda r: r.canonical_smiles)
    return results


def generate_conformers_batch(
    smiles_list: Iterable[str],
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    mmff_max_iters: int = DEFAULT_MMFF_MAX_ITERS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    require_aimnet_elements: bool = True,
    n_workers: int = 1,
) -> list[ConformerResult]:
    """Deduplicate by stereo-stripped canonical SMILES and embed with hard per-molecule timeout."""
    seen: set[str] = set()
    uniq: list[str] = []
    for raw in smiles_list:
        can = strip_stereo_smiles(raw)
        if can and can not in seen:
            seen.add(can)
            uniq.append(can)
    uniq.sort()

    if not uniq:
        return []
    n_workers = max(1, int(n_workers))
    if n_workers == 1 and len(uniq) <= 4:
        return [
            generate_stereo_stripped_conformer(
                s,
                random_seed=random_seed,
                max_attempts=max_attempts,
                mmff_max_iters=mmff_max_iters,
                timeout_s=timeout_s,
                require_aimnet_elements=require_aimnet_elements,
                hard_timeout=True,
            )
            for s in uniq
        ]

    return _run_with_hard_worker_timeout(
        uniq,
        random_seed=random_seed,
        max_attempts=max_attempts,
        mmff_max_iters=mmff_max_iters,
        timeout_s=timeout_s,
        require_aimnet_elements=require_aimnet_elements,
        n_workers=min(n_workers, len(uniq)),
    )


def save_conformer_cache(
    results: Sequence[ConformerResult],
    out_parquet: Path,
    *,
    meta_json: Path | None = None,
    scope: str = "custom",
) -> Path:
    """Save compact reusable stereo-stripped 3D conformer cache as zstd parquet.

    Schema (reusable by `QM-01`, `QM-02`, `QM-03`):
      - `canonical_smiles`: string (stereo-stripped canonical SMILES)
      - `ok`: bool
      - `timed_out`: bool
      - `error`: string
      - `n_atoms`: int32
      - `charge`: int8
      - `mmff_energy`: float32
      - `numbers_bytes`: binary (`int16` little-endian, length `n_atoms * 2`)
      - `coords_bytes`: binary (`float32` little-endian, length `n_atoms * 3 * 4`)
    """
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        nums = np.asarray(r.numbers, dtype="<i2")
        xyz = np.asarray(r.coords, dtype="<f4")
        rows.append(
            {
                "canonical_smiles": r.canonical_smiles,
                "ok": bool(r.ok),
                "timed_out": bool(r.timed_out),
                "error": str(r.error),
                "n_atoms": int(len(nums)),
                "charge": int(r.charge),
                "mmff_energy": float(r.mmff_energy),
                "numbers_bytes": nums.tobytes(),
                "coords_bytes": xyz.tobytes(),
            }
        )
    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    tmp = out_parquet.with_suffix(out_parquet.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out_parquet)

    if meta_json is not None:
        meta_json = Path(meta_json)
        meta_json.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with out_parquet.open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        n_ok = int(sum(1 for r in results if r.ok))
        n_to = int(sum(1 for r in results if r.timed_out))
        meta = {
            "schema_version": CONFORMER_SCHEMA_VERSION,
            "scope": scope,
            "n_total": len(results),
            "n_ok": n_ok,
            "n_timed_out": n_to,
            "n_failed": len(results) - n_ok,
            "parquet_path": str(out_parquet),
            "parquet_sha256": h.hexdigest(),
            "random_seed": DEFAULT_RANDOM_SEED,
        }
        meta_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_parquet


def load_conformer_cache(parquet_path: Path) -> dict[str, ConformerResult]:
    """Load reusable stereo-stripped 3D conformer cache into `{canonical_smiles: ConformerResult}`."""
    df = pd.read_parquet(parquet_path)
    out: dict[str, ConformerResult] = {}
    for row in df.itertuples(index=False):
        n_atoms = int(row.n_atoms)
        if n_atoms > 0 and row.ok:
            nums = np.frombuffer(row.numbers_bytes, dtype="<i2").astype(np.int16, copy=True)
            xyz = (
                np.frombuffer(row.coords_bytes, dtype="<f4")
                .reshape(n_atoms, 3)
                .astype(np.float32, copy=True)
            )
        else:
            nums = np.empty(0, dtype=np.int16)
            xyz = np.empty((0, 3), dtype=np.float32)
        out[str(row.canonical_smiles)] = ConformerResult(
            canonical_smiles=str(row.canonical_smiles),
            ok=bool(row.ok),
            timed_out=bool(row.timed_out),
            error=str(row.error),
            numbers=nums,
            coords=xyz,
            charge=int(row.charge),
            mmff_energy=float(row.mmff_energy),
            elapsed_s=0.0,
        )
    return out


def extract_dev04_top25_smiles(
    molecules: pd.DataFrame,
    candidates: pd.DataFrame,
    scores: np.ndarray,
    *,
    scope: str = "fast_kill",
    top_k: int = 25,
    element_classes: np.ndarray | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Extract unique stereo-stripped top-K shortlist SMILES from `dev04_cube` tables.

    Args:
        molecules: `dev04_cube/molecules.parquet` DataFrame.
        candidates: `dev04_cube/base_candidates.parquet` DataFrame aligned with `scores`.
        scores: 1D float array of base ranking scores (e.g. `wave_d_s4_t1a_v2_t1c` `nolib`).
        scope:
          - `"fast_kill"`: `enveda_natural_products` + `timsbench_plant_standards` + `np_cho`
            (`~28k` unique stereo-stripped SMILES).
          - `"full_dev04"`: all 4 `DEV_DATASETS` (`is_dev04 == True`, `fold != "external_check"`).
        top_k: shortlist depth (default `25`).
        element_classes: optional per-molecule element class array aligned to `molecules`.

    Returns:
        `(unique_canonical_smiles, shortlist_df)` where `shortlist_df` holds
        `["dataset", "molecule_id", "key", "orig_row", "smiles", "canonical_smiles", "rank_base"]`.
    """
    if scope not in ("fast_kill", "full_dev04"):
        raise ValueError(f"scope must be 'fast_kill' or 'full_dev04', got {scope!r}")

    assert_no_casmi_datasets(molecules["dataset"].astype(str).unique().tolist())
    assert_no_casmi_datasets(candidates["dataset"].astype(str).unique().tolist())

    if len(candidates) != len(scores):
        raise ValueError(f"candidates ({len(candidates)}) and scores ({len(scores)}) length mismatch")

    mol_mask = molecules["is_dev04"].astype(bool).to_numpy(copy=True)
    if "fold" in molecules.columns:
        mol_mask &= molecules["fold"].astype(str).to_numpy() != "external_check"

    if scope == "fast_kill":
        ds_arr = molecules["dataset"].astype(str).to_numpy()
        is_enveda_or_tims = np.isin(
            ds_arr, ("enveda_natural_products", "timsbench_plant_standards")
        )
        is_np = np.isin(
            ds_arr,
            (
                "enveda_natural_products",
                "timsbench_plant_standards",
                "public_natural_products",
            ),
        )
        if element_classes is not None:
            is_cho = np.asarray(element_classes, dtype=object) == "CHO"
        elif "element_class" in molecules.columns:
            is_cho = molecules["element_class"].astype(str).to_numpy() == "CHO"
        else:
            is_cho = np.zeros(len(molecules), dtype=bool)
        mol_mask &= is_enveda_or_tims | (is_np & is_cho)

    selected_mols = set(
        zip(
            molecules.loc[mol_mask, "dataset"].astype(str),
            molecules.loc[mol_mask, "molecule_id"].astype(str),
        )
    )

    cand_ds = candidates["dataset"].astype(str).to_numpy()
    cand_mid = candidates["molecule_id"].astype(str).to_numpy()
    in_scope = np.array([(d, m) in selected_mols for d, m in zip(cand_ds, cand_mid)], dtype=bool)

    sub = candidates.loc[in_scope, ["dataset", "molecule_id", "key", "orig_row", "smiles"]].copy()
    sub["_score"] = np.asarray(scores, dtype=np.float64)[in_scope]

    # Stable descending sort by score within each (dataset, molecule_id)
    sub = sub.sort_values(
        by=["dataset", "molecule_id", "_score"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    sub["rank_base"] = sub.groupby(["dataset", "molecule_id"], sort=False).cumcount() + 1
    sub = sub.loc[sub["rank_base"] <= int(top_k)].drop(columns=["_score"]).reset_index(drop=True)

    raw_smiles = sub["smiles"].astype(str).tolist()
    cache_strip: dict[str, str] = {}
    canon_list: list[str] = []
    for s in raw_smiles:
        if s not in cache_strip:
            c = strip_stereo_smiles(s)
            cache_strip[s] = c if c is not None else ""
        canon_list.append(cache_strip[s])
    sub["canonical_smiles"] = canon_list

    uniq = sorted({c for c in canon_list if c})
    return uniq, sub
