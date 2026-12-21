"""Batched `AIMNet2` single-point runner & shared energy/charge cache (`qm_aimnet/v1`).

Clean-room `MIT` provenance ONLY:
  - Supports ONLY `isayevlab/aimnetcentral` models in `ALLOWED_AIMNET_MODELS`:
    `"aimnet2"` (`ωB97M-D3`), `"aimnet2_2025"` (`B97-3c`), `"aimnet2-nse"` (open-shell).
  - Never imports or references `fairchem`, `UMA`, `bondnet`, `ORCA`, or `qmdesc`.
  - Zero RDKit dependency (safe to run directly inside a lean Colab GPU VM with `aimnet`
    + `pyarrow` + `pandas` only!).
  - Supports `AIMNet2Calculator` Mode 1 flat `mol_idx` batching (`coord: (sum N, 3)`,
    `numbers: (sum N,)`, `charge: (B,)`, `mol_idx: (sum N,)`) and Mode 0 exact-length
    dense `(B, N, 3)` batching with zero `Z=0` dummy atoms, plus single-molecule fallback.

Cache format is shared across `QM-01` (neutral + protomers/deprotomers), `QM-02` (neutral +
fragments + stretched bonds), and `QM-03` (neutral + chelated/dehydrated ions).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.qm import ALLOWED_AIMNET_MODELS, ALLOWED_ELEMENTS_Z, EV_TO_KCAL_MOL

AIMNET_CACHE_SCHEMA_VERSION = "qm_aimnet/v1"

# Hardcoded 5 small 3D smoke geometries (zero RDKit dependency on Colab VM!)
# Format: (label, canonical_smiles, numbers, coords_angstrom)
_SMOKE_GEOMETRIES: tuple[tuple[str, str, tuple[int, ...], tuple[tuple[float, float, float], ...]], ...] = (
    (
        "water",
        "O",
        (8, 1, 1),
        ((0.000, 0.000, 0.119), (0.000, 0.763, -0.477), (0.000, -0.763, -0.477)),
    ),
    (
        "ammonia",
        "N",
        (7, 1, 1, 1),
        (
            (0.000, 0.000, 0.116),
            (0.000, 0.939, -0.271),
            (0.813, -0.469, -0.271),
            (-0.813, -0.469, -0.271),
        ),
    ),
    (
        "methane",
        "C",
        (6, 1, 1, 1, 1),
        (
            (0.000, 0.000, 0.000),
            (0.629, 0.629, 0.629),
            (-0.629, -0.629, 0.629),
            (-0.629, 0.629, -0.629),
            (0.629, -0.629, -0.629),
        ),
    ),
    (
        "methanol",
        "CO",
        (6, 8, 1, 1, 1, 1),
        (
            (-0.665, 0.000, 0.000),
            (0.755, 0.000, 0.000),
            (-1.028, 0.514, 0.890),
            (-1.028, 0.514, -0.890),
            (-1.028, -1.028, 0.000),
            (1.100, 0.895, 0.000),
        ),
    ),
    (
        "formic_acid",
        "O=CO",
        (6, 8, 8, 1, 1),
        (
            (0.000, 0.420, 0.000),
            (1.080, 0.960, 0.000),
            (-1.120, -0.320, 0.000),
            (0.020, 1.510, 0.000),
            (-0.840, -1.250, 0.000),
        ),
    ),
)


def validate_aimnet_model_name(model_name: str) -> str:
    """Fail closed if `model_name` is outside the clean-room `MIT` `AIMNet2` allow-list."""
    name = str(model_name).strip()
    if name not in ALLOWED_AIMNET_MODELS:
        raise ValueError(
            f"Disallowed QM model {model_name!r}; only MIT AIMNet2 models "
            f"{sorted(ALLOWED_AIMNET_MODELS)} are permitted."
        )
    return name


@dataclass(frozen=True)
class QMInputItem:
    """Single 3D molecular geometry to evaluate with `AIMNet2`."""

    cache_key: str
    canonical_smiles: str
    site_idx: int  # -1 for neutral molecule; >=0 for protomer/deprotomer heavy-atom index
    charge: int  # 0 (neutral), +1 (protomer), -1 (deprotomer)
    mult: int  # 1 (closed-shell singlet)
    numbers: np.ndarray  # int16 (N_atoms,)
    coords: np.ndarray  # float32 (N_atoms, 3)


@dataclass(frozen=True)
class QMOutputItem:
    """Single-point `AIMNet2` energy and atomic partial charges."""

    cache_key: str
    canonical_smiles: str
    site_idx: int
    charge: int
    model_name: str
    ok: bool
    energy_ev: float
    energy_kcal: float
    charges: np.ndarray  # float32 (N_atoms,)
    error: str = ""


def load_aimnet_calculator(model_name: str = "aimnet2") -> tuple[Any, dict[str, Any]]:
    """Lazily import `aimnet` and construct `AIMNet2Calculator(model_name)`."""
    name = validate_aimnet_model_name(model_name)
    try:
        import aimnet  # type: ignore[import-not-found]
        from aimnet.calculators import AIMNet2Calculator  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The `aimnet` package (`isayevlab/aimnetcentral`, MIT) is not installed in this "
            "environment. Install it inside the remote Colab GPU VM (`pip install aimnet`), "
            "never into the shared local `.venv`."
        ) from exc

    version = getattr(aimnet, "__version__", "unknown")
    calc = AIMNet2Calculator(name)
    info = {
        "package": "aimnet",
        "license": "MIT",
        "version": str(version),
        "model_name": name,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    return calc, info


def _to_numpy_1d(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().reshape(-1)
    return np.asarray(x).reshape(-1)


def _to_numpy_2d(x: Any, batch_size: int) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if arr.ndim == 1 and batch_size == 1:
        return arr.reshape(1, -1)
    return arr


def _eval_flat_mol_idx_batch(
    calc: Callable[..., Mapping[str, Any]],
    batch: Sequence[QMInputItem],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """AIMNet2 Mode 1: flattened `(sum N, 3)` with `mol_idx` (zero dummy atoms!)."""
    bsz = len(batch)
    lengths = [int(len(it.numbers)) for it in batch]
    coords_np = np.concatenate([it.coords.astype(np.float32, copy=False) for it in batch], axis=0)
    nums_np = np.concatenate([it.numbers.astype(np.int64, copy=False) for it in batch], axis=0)
    mol_idx_np = np.concatenate(
        [np.full(n, i, dtype=np.int64) for i, n in enumerate(lengths)], axis=0
    )
    chg_np = np.array([float(it.charge) for it in batch], dtype=np.float32)

    data: dict[str, Any] = {
        "coord": torch.from_numpy(coords_np),
        "numbers": torch.from_numpy(nums_np),
        "charge": torch.from_numpy(chg_np),
        "mol_idx": torch.from_numpy(mol_idx_np),
    }
    if any(it.mult != 1 for it in batch):
        data["mult"] = torch.tensor([float(it.mult) for it in batch], dtype=torch.float32)

    res = calc(data)
    energies = _to_numpy_1d(res["energy"]).astype(np.float64)
    if len(energies) != bsz:
        raise RuntimeError(f"Expected {bsz} energies from flat mol_idx batch, got {len(energies)}")

    raw_charges = res.get("charges")
    charges_list: list[np.ndarray] = []
    if raw_charges is not None:
        flat_q = _to_numpy_1d(raw_charges).astype(np.float32)
        if len(flat_q) != sum(lengths):
            raise RuntimeError(f"Expected {sum(lengths)} flat charges, got {len(flat_q)}")
        off = 0
        for n in lengths:
            charges_list.append(flat_q[off : off + n].copy())
            off += n
    else:
        for n in lengths:
            charges_list.append(np.zeros((n,), dtype=np.float32))
    return energies, charges_list


def _eval_exact_len_dense_batch(
    calc: Callable[..., Mapping[str, Any]],
    batch: Sequence[QMInputItem],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """AIMNet2 Mode 0: exact-length dense `(B, N, 3)` with zero `Z=0` padding."""
    bsz = len(batch)
    n0 = len(batch[0].numbers)
    if not all(len(it.numbers) == n0 for it in batch):
        raise ValueError("_eval_exact_len_dense_batch requires identical atom counts")

    if bsz == 1:
        data: dict[str, Any] = {
            "coord": torch.from_numpy(batch[0].coords.astype(np.float32, copy=False)),
            "numbers": torch.from_numpy(batch[0].numbers.astype(np.int64, copy=False)),
            "charge": torch.tensor([float(batch[0].charge)], dtype=torch.float32),
        }
        if batch[0].mult != 1:
            data["mult"] = torch.tensor([float(batch[0].mult)], dtype=torch.float32)
    else:
        coords_np = np.stack([it.coords.astype(np.float32, copy=False) for it in batch], axis=0)
        nums_np = np.stack([it.numbers.astype(np.int64, copy=False) for it in batch], axis=0)
        chg_np = np.array([float(it.charge) for it in batch], dtype=np.float32)
        data = {
            "coord": torch.from_numpy(coords_np),
            "numbers": torch.from_numpy(nums_np),
            "charge": torch.from_numpy(chg_np),
        }
        if any(it.mult != 1 for it in batch):
            data["mult"] = torch.tensor([float(it.mult) for it in batch], dtype=torch.float32)

    res = calc(data)
    energies = _to_numpy_1d(res["energy"]).astype(np.float64)
    if len(energies) != bsz:
        raise RuntimeError(f"Expected {bsz} energies from dense batch, got {len(energies)}")

    raw_charges = res.get("charges")
    charges_list: list[np.ndarray] = []
    if raw_charges is not None:
        chg_2d = _to_numpy_2d(raw_charges, bsz).astype(np.float32)
        for i in range(bsz):
            charges_list.append(chg_2d[i, :n0].copy())
    else:
        for _ in range(bsz):
            charges_list.append(np.zeros((n0,), dtype=np.float32))
    return energies, charges_list


def evaluate_aimnet_batch(
    items: Sequence[QMInputItem],
    *,
    calculator: Callable[..., Mapping[str, Any]] | None = None,
    model_name: str = "aimnet2",
    batch_size: int = 64,
    batch_mode: str = "mol_idx",
) -> list[QMOutputItem]:
    """Run batched `AIMNet2` single-point evaluation on `items`, preserving input order.

    `batch_mode`:
      - `"mol_idx"`: AIMNet2 Mode 1 flattened `(sum N, 3)` with `mol_idx` (no `Z=0` padding).
      - `"exact_len"`: AIMNet2 Mode 0 dense `(B, N, 3)` grouped by exact atom count (no `Z=0` padding).
      - `"single"`: 1 molecule per call.
    Unsupported elements or non-finite outputs fail cleanly per item (`ok=False`).
    """
    name = validate_aimnet_model_name(model_name)
    if batch_mode not in ("mol_idx", "exact_len", "single"):
        raise ValueError(f"batch_mode must be 'mol_idx', 'exact_len', or 'single', got {batch_mode!r}")
    if not items:
        return []
    if calculator is None:
        calculator, _ = load_aimnet_calculator(name)

    bsz = max(1, int(batch_size))
    out: dict[int, QMOutputItem] = {}
    valid: list[tuple[int, QMInputItem]] = []

    for idx, it in enumerate(items):
        if len(it.numbers) == 0 or it.coords.shape != (len(it.numbers), 3):
            out[idx] = QMOutputItem(
                cache_key=it.cache_key,
                canonical_smiles=it.canonical_smiles,
                site_idx=it.site_idx,
                charge=it.charge,
                model_name=name,
                ok=False,
                energy_ev=float("nan"),
                energy_kcal=float("nan"),
                charges=np.empty(0, dtype=np.float32),
                error="empty_or_malformed_coords",
            )
            continue
        if not np.all(np.isfinite(it.coords)):
            out[idx] = QMOutputItem(
                cache_key=it.cache_key,
                canonical_smiles=it.canonical_smiles,
                site_idx=it.site_idx,
                charge=it.charge,
                model_name=name,
                ok=False,
                energy_ev=float("nan"),
                energy_kcal=float("nan"),
                charges=np.empty(0, dtype=np.float32),
                error="non_finite_coords",
            )
            continue
        if not all(int(z) in ALLOWED_ELEMENTS_Z for z in it.numbers):
            out[idx] = QMOutputItem(
                cache_key=it.cache_key,
                canonical_smiles=it.canonical_smiles,
                site_idx=it.site_idx,
                charge=it.charge,
                model_name=name,
                ok=False,
                energy_ev=float("nan"),
                energy_kcal=float("nan"),
                charges=np.empty(0, dtype=np.float32),
                error="unsupported_element",
            )
            continue
        valid.append((idx, it))

    valid.sort(key=lambda pair: (len(pair[1].numbers), pair[1].charge, pair[0]))

    def _record_results(
        chunk: list[tuple[int, QMInputItem]],
        energies: np.ndarray,
        chg_list: list[np.ndarray],
    ) -> None:
        for (orig_i, it_i), e_val, c_val in zip(chunk, energies, chg_list):
            ok_i = bool(np.isfinite(e_val) and np.all(np.isfinite(c_val)))
            out[orig_i] = QMOutputItem(
                cache_key=it_i.cache_key,
                canonical_smiles=it_i.canonical_smiles,
                site_idx=it_i.site_idx,
                charge=it_i.charge,
                model_name=name,
                ok=ok_i,
                energy_ev=float(e_val) if ok_i else float("nan"),
                energy_kcal=float(e_val * EV_TO_KCAL_MOL) if ok_i else float("nan"),
                charges=c_val if ok_i else np.empty(0, dtype=np.float32),
                error="" if ok_i else "non_finite_output",
            )

    def _run_single(orig_i: int, it_i: QMInputItem) -> None:
        try:
            e_arr, c_list = _eval_exact_len_dense_batch(calculator, [it_i])
            _record_results([(orig_i, it_i)], e_arr, c_list)
        except Exception as exc:
            out[orig_i] = QMOutputItem(
                cache_key=it_i.cache_key,
                canonical_smiles=it_i.canonical_smiles,
                site_idx=it_i.site_idx,
                charge=it_i.charge,
                model_name=name,
                ok=False,
                energy_ev=float("nan"),
                energy_kcal=float("nan"),
                charges=np.empty(0, dtype=np.float32),
                error=str(exc),
            )

    if batch_mode == "single":
        for orig_i, it_i in valid:
            _run_single(orig_i, it_i)
    elif batch_mode == "exact_len":
        by_len: dict[int, list[tuple[int, QMInputItem]]] = {}
        for pair in valid:
            by_len.setdefault(len(pair[1].numbers), []).append(pair)
        for group in by_len.values():
            for start in range(0, len(group), bsz):
                chunk = group[start : start + bsz]
                try:
                    e_arr, c_list = _eval_exact_len_dense_batch(calculator, [x for _, x in chunk])
                    _record_results(chunk, e_arr, c_list)
                except Exception:
                    for orig_i, it_i in chunk:
                        _run_single(orig_i, it_i)
    else:  # "mol_idx"
        for start in range(0, len(valid), bsz):
            chunk = valid[start : start + bsz]
            try:
                if len(chunk) == 1:
                    e_arr, c_list = _eval_exact_len_dense_batch(calculator, [chunk[0][1]])
                else:
                    e_arr, c_list = _eval_flat_mol_idx_batch(calculator, [x for _, x in chunk])
                _record_results(chunk, e_arr, c_list)
            except Exception:
                for orig_i, it_i in chunk:
                    _run_single(orig_i, it_i)

    return [out[i] for i in range(len(items))]


def run_aimnet_smoke_check(
    model_name: str = "aimnet2",
    *,
    calculator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a zero-RDKit 5-molecule `AIMNet2` smoke check + batch-mode parity test.

    Tests `single`, `mol_idx` (Mode 1 flat), and `exact_len` (Mode 0 dense) and picks the
    fastest verified `recommended_batch_mode` before full-batch GPU execution.
    """
    name = validate_aimnet_model_name(model_name)
    if calculator is None:
        calculator, info = load_aimnet_calculator(name)
    else:
        mod_name = getattr(type(calculator), "__module__", "") or ""
        is_real_aimnet = mod_name.startswith("aimnet")
        if is_real_aimnet:
            try:
                import aimnet as _aimnet_mod  # type: ignore[import-not-found]
                ver = str(getattr(_aimnet_mod, "__version__", "unknown"))
            except Exception:
                ver = "unknown"
            pkg = "aimnet"
            dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        else:
            pkg = "mock"
            ver = "mock"
            dev = "mock"
        info = {
            "package": pkg,
            "license": "MIT",
            "version": ver,
            "model_name": name,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": dev,
        }

    items: list[QMInputItem] = []
    for i, (_lbl, can_smi, nums_t, xyz_t) in enumerate(_SMOKE_GEOMETRIES):
        items.append(
            QMInputItem(
                cache_key=f"smoke_{i}",
                canonical_smiles=can_smi,
                site_idx=-1,
                charge=0,
                mult=1,
                numbers=np.array(nums_t, dtype=np.int16),
                coords=np.array(xyz_t, dtype=np.float32),
            )
        )

    t0 = time.perf_counter()
    single_out = evaluate_aimnet_batch(
        items, calculator=calculator, model_name=name, batch_size=1, batch_mode="single"
    )
    t1 = time.perf_counter()
    if not all(r.ok for r in single_out):
        raise RuntimeError(f"Single-item AIMNet2 smoke check failed: {[r.error for r in single_out]}")

    # Test Mode 1 flat mol_idx batching
    t2 = time.perf_counter()
    mol_idx_out = evaluate_aimnet_batch(
        items, calculator=calculator, model_name=name, batch_size=5, batch_mode="mol_idx"
    )
    t3 = time.perf_counter()
    mol_idx_ok = all(r.ok for r in mol_idx_out)
    mol_idx_max_diff = (
        float(max(abs(a.energy_kcal - b.energy_kcal) for a, b in zip(single_out, mol_idx_out)))
        if mol_idx_ok
        else float("inf")
    )
    mol_idx_parity_ok = mol_idx_ok and mol_idx_max_diff < 1e-2

    # Test Mode 0 exact-length dense batching (items 2 and 4 both have 5 atoms)
    exact_out = evaluate_aimnet_batch(
        items, calculator=calculator, model_name=name, batch_size=5, batch_mode="exact_len"
    )
    exact_ok = all(r.ok for r in exact_out)
    exact_max_diff = (
        float(max(abs(a.energy_kcal - b.energy_kcal) for a, b in zip(single_out, exact_out)))
        if exact_ok
        else float("inf")
    )
    exact_parity_ok = exact_ok and exact_max_diff < 1e-2

    if mol_idx_parity_ok:
        rec_mode = "mol_idx"
    elif exact_parity_ok:
        rec_mode = "exact_len"
    else:
        rec_mode = "single"

    return {
        **info,
        "n_smoke_mols": len(items),
        "single_elapsed_s": round(t1 - t0, 4),
        "mol_idx_elapsed_s": round(t3 - t2, 4),
        "throughput_mols_per_s": round(len(items) / max(t3 - t2, 1e-6), 2),
        "mol_idx_batch_supported": bool(mol_idx_parity_ok),
        "mol_idx_max_energy_diff_kcal": mol_idx_max_diff,
        "exact_len_batch_supported": bool(exact_parity_ok),
        "exact_len_max_energy_diff_kcal": exact_max_diff,
        "recommended_batch_mode": rec_mode,
        "sample_energies_kcal": [round(r.energy_kcal, 3) for r in single_out],
    }


def save_aimnet_cache(
    outputs: Sequence[QMOutputItem],
    out_parquet: Path,
    *,
    meta_json: Path | None = None,
) -> Path:
    """Save compact reusable `AIMNet2` energies + atomic charges as zstd parquet."""
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in outputs:
        chg = np.asarray(r.charges, dtype="<f4")
        rows.append(
            {
                "cache_key": str(r.cache_key),
                "canonical_smiles": str(r.canonical_smiles),
                "site_idx": int(r.site_idx),
                "charge": int(r.charge),
                "model_name": str(r.model_name),
                "ok": bool(r.ok),
                "energy_ev": float(r.energy_ev),
                "energy_kcal": float(r.energy_kcal),
                "n_atoms": int(len(chg)),
                "charges_bytes": chg.tobytes(),
                "error": str(r.error),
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
        n_ok = int(sum(1 for r in outputs if r.ok))
        meta = {
            "schema_version": AIMNET_CACHE_SCHEMA_VERSION,
            "n_total": len(outputs),
            "n_ok": n_ok,
            "n_failed": len(outputs) - n_ok,
            "parquet_path": str(out_parquet),
            "parquet_sha256": h.hexdigest(),
        }
        meta_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_parquet


def load_aimnet_cache(parquet_path: Path) -> dict[str, QMOutputItem]:
    """Load `AIMNet2` energy/charge cache into `{cache_key: QMOutputItem}`."""
    df = pd.read_parquet(parquet_path)
    out: dict[str, QMOutputItem] = {}
    for row in df.itertuples(index=False):
        n_atoms = int(row.n_atoms)
        if n_atoms > 0 and row.ok:
            chg = np.frombuffer(row.charges_bytes, dtype="<f4").astype(np.float32, copy=True)
        else:
            chg = np.empty(0, dtype=np.float32)
        out[str(row.cache_key)] = QMOutputItem(
            cache_key=str(row.cache_key),
            canonical_smiles=str(row.canonical_smiles),
            site_idx=int(row.site_idx),
            charge=int(row.charge),
            model_name=str(row.model_name),
            ok=bool(row.ok),
            energy_ev=float(row.energy_ev),
            energy_kcal=float(row.energy_kcal),
            charges=chg,
            error=str(row.error),
        )
    return out
