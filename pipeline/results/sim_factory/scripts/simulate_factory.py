"""Multi-polarity timsTOF simulation factory for Ranker-v2 (`exp-sim-factory`).

Generates compact, leak-free, `TRACK2_SCHEMA` simulated timsTOF spectra across all neutral
annotated non-library structures for three adducts:
  1. `[M+H]+`        via `s3_arm3` (positive Wave 1 champion)
  2. `[M-H]-`        via `s2_neg`  (negative Wave 1 champion)
  3. `[M+CH2O2-H]-`  via `s2_neg`  (negative Wave 1 champion)

Key guarantees:
  - Strict zero-leakage hygiene against `exclude_keys.txt`, `exclude_alias_keys.txt`,
    `final_slice_t1.txt`, all six evaluation datasets (`metric_key` & `plain_ik14`), and
    `combined.parquet` library molecules.
  - Chemistry & CUDA safety guards (`normalize_smiles`, `<= 100` heavy atoms, heavy-atom
    degree `< 8` for GLACIER's `degree_encoder`, and `total_hs >= 1` for negative adducts).
  - Molecule-grouped batching (`[20, 40, 60 eV]` together) and molecule-interleaved
    `--gpu-procs` so `features_of()` runs strictly once per molecule with zero duplication.
  - Non-TF32 fp32 (`allow_tf32 = False`) for exact `0.99995+` GPU-CPU parity and automatic
    `< 24 GiB` host-RAM guard clamping `gpu_procs=1, workers<=2` on low-RAM Colab T4 VMs.
  - Immediate post-merge integrity verification (row counts, disjointness, NaN/Inf, base peak,
    energy-progression cosines) and shard cleanup.

Subcommands:
  prepare         Build leak-free, pre-audited `structures_factory.parquet`.
  shard           Simulate one micro-shard for a given checkpoint and canonical adduct.
  merge-dataset   Verify and merge all shards of one adduct dataset (+ optional shard delete).
  finalize        Build deduplicated `simulated_molecules.parquet` and `factory_manifest.json`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from clean.adducts import ADDUCTS, polarity, precursor_mz  # noqa: E402
from clean.peaks import clean_peaks  # noqa: E402
from pipeline.glacier import STORE_TOP, merge_rows, strongest  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    SUPPORTED_ADDUCTS,
    features_of,
    load_checkpoint,
    prepare,
    to_device,
)
from pipeline.paths import INPUTS, lock  # noqa: E402

MAIN = INPUTS.parent

ENVEDA_MERGE_WEIGHTS = (0.507, 0.331, 0.162)  # 20, 40, 60 eV
TRACK2_ENERGIES = (20.0, 40.0, 60.0)
TRACK2_N_PEAKS = 100
TRACK2_SCHEMA = pa.schema(
    [
        ("molecule_key", pa.string()),
        ("adduct", pa.string()),
        ("instrument_class", pa.string()),
        ("collision_energy_ev", pa.list_(pa.float64())),
        ("precursor_mz", pa.float64()),
        ("ms2_mzs", pa.list_(pa.float32())),
        ("ms2_normalized_intensities", pa.list_(pa.float32())),
        ("variant", pa.string()),
    ]
)
FACTORY_STRUCTURES_SCHEMA = pa.schema(
    [
        ("molecule_key", pa.string()),
        ("smiles", pa.string()),
        ("exact_mass", pa.float64()),
        ("glacier_smiles", pa.string()),
        ("heavy_atoms", pa.int32()),
        ("total_hs", pa.int32()),
    ]
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def check_host_ram_guard(gpu_procs: int, workers: int, device: str) -> tuple[int, int]:
    if device.startswith("cuda") and torch.cuda.is_available():
        host_ram_gb = 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                for line in mf:
                    if line.startswith("MemTotal:"):
                        host_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                        break
        except OSError:
            host_ram_gb = 0.0
        if 0.0 < host_ram_gb < 24.0:
            new_gp = min(gpu_procs, 1)
            new_w = min(workers, 2)
            if new_gp != gpu_procs or new_w != workers:
                log(
                    f"Host RAM is {host_ram_gb:.1f} GiB (< 24 GiB, e.g. Colab T4): "
                    f"clamping gpu_procs {gpu_procs} -> {new_gp} and workers {workers} -> {new_w}"
                )
            return new_gp, new_w
    return gpu_procs, workers


# ------------------------------------------------------------------------------------------------ Hygiene & Prepare


def _read_non_comment_lines(path: Path) -> set[str]:
    out: set[str] = set()
    for line in path.read_text().splitlines():
        tok = line.split("#", 1)[0].strip()
        if tok:
            out.add(tok)
    return out


def collect_exclusion_keys(
    frozen_dir: Path | None = None,
    eval_root: Path | None = None,
    library_path: Path | None = None,
    placeholder_path: Path | None = None,
    include_library: bool = True,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Return `(exact_banned, ik14_banned, per_source_counts)` covering:
    - frozen `exclude_keys.txt` and `exclude_alias_keys.txt` (with `#` comments stripped),
    - `final_slice_t1.txt` properly resolved via `pipeline.evaluation.identity.load_protected`,
    - all 6 evaluation datasets (`metric_key` & `plain_ik14`) + global `identity_registry.parquet`,
    - `placeholder_answers.parquet` (normalized `molecule_key`, `inchikey14`, and organizer canonical IK14),
    - and optionally `combined.parquet` library molecules (BOTH `molecule_key` AND `inchikey14`).
    """
    from clean.chem import normalize as chem_normalize
    from pipeline.evaluation import catalog
    from pipeline.evaluation.identity import load_protected
    from pipeline.evaluation.organizer_identity import canonicalize_smiles_to_ik14

    frozen_dir = frozen_dir or (MAIN / "legacy-pipeline" / "benchmark" / "frozen")
    library_path = library_path or (INPUTS / "clean" / "combined.parquet")
    placeholder_path = placeholder_path or (INPUTS / "predict" / "placeholder_answers.parquet")

    exact_banned: set[str] = set()
    ik14_banned: set[str] = set()
    source_counts: dict[str, int] = {}

    for fn in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        fp = frozen_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"missing frozen exclusion file: {fp}")
        vals = _read_non_comment_lines(fp)
        source_counts[fn] = len(vals)
        exact_banned.update(vals)
        ik14_banned.update(v[:14] for v in vals)

    # Resolve final_slice_t1.txt (contains b1_* IDs, NOT raw InChIKey prefixes) to all protected primary + alias keys
    prot = load_protected(frozen_dir)
    prot_keys = {str(k).strip() for k in prot.get("keys", set()) if isinstance(k, str) and str(k).strip()}
    source_counts["final_slice_t1.txt"] = len(prot_keys)
    exact_banned.update(prot_keys)
    ik14_banned.update(k[:14] for k in prot_keys)

    # All 6 evaluation datasets (CASMI 2022 transfer, CASMI 2017, Enveda NP, TIMS Bench, Public NP, GNPS timsTOF stress)
    root = eval_root if eval_root is not None else catalog.BUILD
    ix = catalog.index(root)
    for ds_id in sorted(ix["datasets"]):
        ans = catalog.answers(ds_id, root)
        vals: set[str] = set()
        for col in ("metric_key", "plain_ik14"):
            if col in ans.columns:
                vals.update(str(v).strip() for v in ans[col].dropna().tolist() if str(v).strip())
        source_counts[f"eval:{ds_id}"] = len(vals)
        exact_banned.update(vals)
        ik14_banned.update(v[:14] for v in vals)

    # Global identity registry (connects tautomer/isotope/alias components across all evaluation & protected groups)
    global_dir = Path(ix["global_dir"]) if ix.get("global_dir") else None
    if global_dir is not None:
        id_reg_p = global_dir / "identity_registry.parquet"
        if id_reg_p.is_file():
            reg_keys = {
                str(k).strip()
                for k in pq.read_table(id_reg_p, columns=["key"]).column("key").to_pylist()
                if isinstance(k, str) and str(k).strip()
            }
            source_counts["identity_registry.parquet"] = len(reg_keys)
            exact_banned.update(reg_keys)
            ik14_banned.update(k[:14] for k in reg_keys)

    # Placeholder test answers (all canonicalizations)
    if placeholder_path is not None and placeholder_path.is_file():
        ph_tbl = pq.read_table(placeholder_path, columns=["smiles"])
        ph_keys: set[str] = set()
        for s in ph_tbl.column("smiles").to_pylist():
            if not isinstance(s, str) or not s.strip():
                continue
            n = chem_normalize(s)
            if n is not None:
                if n.get("molecule_key"):
                    ph_keys.add(str(n["molecule_key"])[:14])
                if n.get("inchikey14"):
                    ph_keys.add(str(n["inchikey14"])[:14])
            try:
                oik = canonicalize_smiles_to_ik14(s)
                if oik:
                    ph_keys.add(str(oik)[:14])
            except Exception:  # noqa: BLE001
                pass
        source_counts["placeholder_answers.parquet"] = len(ph_keys)
        exact_banned.update(ph_keys)
        ik14_banned.update(k[:14] for k in ph_keys)

    if include_library:
        if not library_path.is_file():
            raise FileNotFoundError(f"missing cleaned library table: {library_path}")
        lib_cols = [c for c in ("molecule_key", "inchikey14") if c in pq.read_schema(library_path).names]
        lib_tbl = pq.read_table(library_path, columns=lib_cols)
        lib_keys: set[str] = set()
        for col in lib_cols:
            lib_keys.update(str(k).strip() for k in lib_tbl.column(col).to_pylist() if isinstance(k, str) and str(k).strip())
        source_counts["combined.parquet"] = len(lib_keys)
        exact_banned.update(lib_keys)
        ik14_banned.update(k[:14] for k in lib_keys)

    return exact_banned, ik14_banned, source_counts


def _inspect_smiles_chunk(smis: list[str]) -> list[tuple[str | None, int, int, str, tuple[str, ...]]]:
    """Validate and canonicalize SMILES for GLACIER & strict zero-leakage identity matching.

    Returns `(glacier_smiles, heavy_atoms, total_hs, status, canon_ik14s)`.
    Rejects non-neutral, isotope-labeled, `<3`-atom, `>100`-atom, `0`-bond, heavy-degree `>=8`, and unkekulizable
    structures BEFORE GPU execution, and emits all canonical IK14 keys (`clean.chem.normalize` + competition
    `organizer_identity.canonicalize_smiles_to_ik14`) so tautomer/alias leaks cannot bypass key filtering.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    out: list[tuple[str | None, int, int, str, tuple[str, ...]]] = []
    for s in smis:
        m_raw = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if m_raw is None:
            out.append((None, 0, 0, "norm_none", ()))
            continue
        if Chem.GetFormalCharge(m_raw) != 0:
            out.append((None, 0, 0, "charged", ()))
            continue
        if any(a.GetIsotope() != 0 for a in m_raw.GetAtoms()):
            out.append((None, 0, 0, "isotope", ()))
            continue
        gs = normalize_smiles(s)
        if gs is None:
            out.append((None, 0, 0, "norm_none", ()))
            continue
        m = Chem.MolFromSmiles(gs)
        if m is None or m.GetNumAtoms() == 0:
            out.append((None, 0, 0, "parse_fail", ()))
            continue
        if Chem.GetFormalCharge(m) != 0:
            out.append((None, 0, 0, "charged", ()))
            continue
        if m.GetNumAtoms() > 100:
            out.append((None, 0, 0, "gt100", ()))
            continue
        hm = Chem.RemoveHs(m)
        if hm is None or hm.GetNumAtoms() == 0:
            out.append((None, 0, 0, "parse_fail", ()))
            continue
        if hm.GetNumAtoms() < 3:
            out.append((None, 0, 0, "lt3", ()))
            continue
        if hm.GetNumBonds() < 1:
            out.append((None, 0, 0, "no_bonds", ()))
            continue
        # Guard GLACIER's degree_encoder (nn.Embedding(8, 256)): heavy degree >= 8 causes fatal CUDA_ERROR_ASSERT.
        if any(
            (a.GetTotalDegree() - a.GetTotalNumHs()) >= 8 or (a.GetTotalDegree() - a.GetTotalNumHs()) < 0
            for a in hm.GetAtoms()
        ):
            out.append((None, 0, 0, "deg_ge8", ()))
            continue
        try:
            Chem.Kekulize(Chem.Mol(hm), clearAromaticFlags=True)
        except Exception:  # noqa: BLE001
            out.append((None, 0, 0, "kekulize_fail", ()))
            continue

        # Single-pass plain + tautomer-canonical IK14 (matches both clean.chem.normalize and organizer_identity
        # on single-component neutral molecules without running TautomerEnumerator twice).
        c_keys: set[str] = set()
        try:
            m_ns = Chem.Mol(m_raw)
            Chem.RemoveStereochemistry(m_ns)
            pik = Chem.MolToInchiKey(m_ns)
            if pik:
                c_keys.add(pik[:14])
            cmol = te.Canonicalize(m_ns)
            cik = Chem.MolToInchiKey(cmol)
            if cik:
                c_keys.add(cik[:14])
        except Exception:  # noqa: BLE001
            pass

        tot_h = int(sum(a.GetTotalNumHs() for a in hm.GetAtoms()))
        out.append((gs, int(hm.GetNumAtoms()), tot_h, "ok", tuple(sorted(c_keys))))
    return out


def inspect_smiles_many(smis: list[str], workers: int = 8) -> list[tuple[str | None, int, int, str, tuple[str, ...]]]:
    if len(smis) < 2000 or workers <= 1:
        return _inspect_smiles_chunk(smis)
    chunk = 2000 if len(smis) >= 20_000 else max(500, (len(smis) + workers * 4 - 1) // (workers * 4))
    parts = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
    out: list[tuple[str | None, int, int, str, tuple[str, ...]]] = []
    t0 = time.time()
    next_log = 100_000
    with mp.get_context("spawn").Pool(workers) as pool:
        for sub in pool.imap(_inspect_smiles_chunk, parts):
            out.extend(sub)
            if len(smis) >= 20_000 and len(out) >= next_log:
                dt = max(time.time() - t0, 1e-6)
                log(f"  [inspect] {len(out):,}/{len(smis):,} ({len(out)/dt:,.0f} mol/s, {dt:.1f}s)")
                next_log += 100_000
    return out


def prepare_factory_structures(
    src_path: Path,
    out_path: Path,
    *,
    processes: int = 12,
    frozen_dir: Path | None = None,
    eval_root: Path | None = None,
    library_path: Path | None = None,
    placeholder_path: Path | None = None,
    acquire_lock: bool = True,
) -> dict:
    """Filter `structures_neutral.parquet` for zero leakage + GLACIER/CUDA safety and precompute metadata."""
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_lock = lock(out_path.parent) if acquire_lock else nullcontext()
    with ctx_lock:
        tbl = pq.read_table(src_path, columns=["molecule_key", "smiles", "exact_mass"])
        keys = tbl.column("molecule_key").to_pylist()
        smis = tbl.column("smiles").to_pylist()
        masses = tbl.column("exact_mass").to_pylist()
        n_in = len(keys)

        exact_banned, ik14_banned, source_counts = collect_exclusion_keys(
            frozen_dir=frozen_dir,
            eval_root=eval_root,
            library_path=library_path,
            placeholder_path=placeholder_path,
            include_library=True,
        )

        # First filter leakage & duplicates cheaply before RDKit
        seen: set[str] = set()
        cand_k, cand_s, cand_m = [], [], []
        dropped_leak = 0
        dropped_leak_canon = 0
        dropped_dup = 0
        dropped_mass = 0
        for k, s, m in zip(keys, smis, masses):
            if k in exact_banned or k[:14] in ik14_banned:
                dropped_leak += 1
                continue
            if k in seen:
                dropped_dup += 1
                continue
            if m is None or not np.isfinite(float(m)) or float(m) <= 2.0:
                dropped_mass += 1
                continue
            seen.add(k)
            cand_k.append(k)
            cand_s.append(s)
            cand_m.append(float(m))

        inspected = inspect_smiles_many(cand_s, workers=max(1, min(processes, os.cpu_count() or 4)))
        status_counts: dict[str, int] = {}
        out_k, out_s, out_m, out_gs, out_ha, out_hs = [], [], [], [], [], []
        out_canon_keys: set[str] = set()
        n_zero_h = 0
        for k, s, m, (gs, ha, hs, st, c_keys) in zip(cand_k, cand_s, cand_m, inspected):
            status_counts[st] = status_counts.get(st, 0) + 1
            if st != "ok" or gs is None:
                continue
            if any((ck in exact_banned or ck[:14] in ik14_banned) for ck in c_keys):
                dropped_leak_canon += 1
                continue
            if hs == 0:
                n_zero_h += 1
            out_k.append(k)
            out_s.append(s)
            out_m.append(m)
            out_gs.append(gs)
            out_ha.append(ha)
            out_hs.append(hs)
            out_canon_keys.update(c_keys)

        # Hard zero-leakage assertion on output (raw keys AND canonicalized tautomer/metric IK14s)
        out_key_set = set(out_k)
        out_ik14_set = {k[:14] for k in out_k} | out_canon_keys
        if out_key_set & exact_banned or out_ik14_set & ik14_banned:
            raise AssertionError("Leakage check failed after filtering!")

        out_tbl = pa.table(
            {
                "molecule_key": pa.array(out_k, pa.string()),
                "smiles": pa.array(out_s, pa.string()),
                "exact_mass": pa.array(out_m, pa.float64()),
                "glacier_smiles": pa.array(out_gs, pa.string()),
                "heavy_atoms": pa.array(out_ha, pa.int32()),
                "total_hs": pa.array(out_hs, pa.int32()),
            },
            schema=FACTORY_STRUCTURES_SCHEMA,
        )
        tmp = out_path.with_suffix(".parquet.tmp")
        pq.write_table(out_tbl, tmp, compression="zstd")
        tmp.replace(out_path)

        rec = {
            "what": "Cleaned, leak-free, CUDA-safe neutral annotated structures for exp-sim-factory",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": str(src_path),
            "out": str(out_path),
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "counts": {
                "input_rows": n_in,
                "dropped_leak_or_library": dropped_leak + dropped_leak_canon,
                "dropped_leak_raw_key": dropped_leak,
                "dropped_leak_canonical_smiles": dropped_leak_canon,
                "dropped_duplicate_key": dropped_dup,
                "dropped_invalid_mass": dropped_mass,
                "chemistry_status": status_counts,
                "kept_total": len(out_k),
                "kept_with_h_ge_1": len(out_k) - n_zero_h,
                "kept_zero_h_pos_only": n_zero_h,
            },
            "exclusion_sources": source_counts,
            "zero_leakage_verified": True,
            "seconds": round(time.time() - t0, 2),
        }
        rec_path = out_path.with_name("prepare_record.json")
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")
        log(
            f"Prepared {len(out_k):,} structures (dropped {dropped_leak + dropped_leak_canon:,} leak/lib "
            f"[{dropped_leak:,} raw + {dropped_leak_canon:,} canon], "
            f"{status_counts.get('norm_none', 0)} norm_none, {status_counts.get('isotope', 0)} isotope, "
            f"{status_counts.get('deg_ge8', 0)} deg>=8, {status_counts.get('lt3', 0)} <3 atoms; "
            f"{n_zero_h:,} zero-H kept for [M+H]+ only) -> {out_path} ({rec['seconds']}s)"
        )
        return rec


# ------------------------------------------------------------------------------------------------ GPU Simulator


class _MolEnergyBatchDataset(Dataset):
    """Molecule-grouped size-sorted dataset: computes `features_of(gsmi)` strictly ONCE per molecule
    and emits all `len(energies)` collision energies in the same padded batch."""

    def __init__(
        self,
        mols: list[tuple[int, str, int]],
        adduct: str,
        energies: tuple[float, ...],
        instrument: str,
        base_batch_spectra: int,
        inten_instruments: tuple[str, ...],
    ):
        self.mols = mols
        self.adduct = str(adduct)
        self.energies = tuple(float(e) for e in energies)
        self.instrument = str(instrument)
        self.inten_instruments = tuple(inten_instruments)
        n_e = len(self.energies)
        mol_bs_small = max(1, base_batch_spectra // n_e)
        mol_bs_med = min(mol_bs_small, max(1, (base_batch_spectra // 2) // n_e))
        mol_bs_big = min(mol_bs_med, max(1, (base_batch_spectra // 4) // n_e))

        self.batches: list[list[int]] = []
        n = len(mols)
        i = 0
        while i < n:
            ha = int(mols[i][2])
            bs = mol_bs_small if ha <= 60 else mol_bs_med if ha <= 75 else mol_bs_big
            j = min(n, i + bs)
            while j > i + 1 and int(mols[j - 1][2]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(list(range(i, j)))
            i = j
        self._threads_set = False

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> dict:
        if not self._threads_set:
            torch.set_num_threads(1)
            self._threads_set = True
        rows = self.batches[idx]
        n_e = len(self.energies)
        orig_ids: list[int] = []
        feats: list[dict] = []
        en: list[float] = []
        for r in rows:
            mol_i, gsmi, _ = self.mols[r]
            f = features_of(gsmi, compact_edge_input=True)
            base = int(mol_i) * n_e
            for ei, ev in enumerate(self.energies):
                orig_ids.append(base + ei)
                feats.append(f)
                en.append(ev)
        total = len(orig_ids)
        batch = prepare(
            feats,
            en,
            [self.adduct] * total,
            [self.instrument] * total,
            self.inten_instruments,
        )
        return {"orig_ids": orig_ids, "batch": batch}


@torch.no_grad()
def _run_gpu_mol_subset(
    ckpt: str,
    mols: list[tuple[int, str, int]],
    adduct: str,
    energies: tuple[float, ...],
    instrument: str,
    device: str,
    batch_size: int,
    workers: int,
    keep_top: int,
    out_npz: Path,
    worker_id: int = 0,
) -> dict:
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    net = load_checkpoint(ckpt, threads=4 if device == "cpu" else None, device=device)
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size
    ds = _MolEnergyBatchDataset(mols, adduct, energies, instrument, batch_size, net.inten_instruments)
    loader = DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=2 if workers else None,
        persistent_workers=False,
    )

    n_jobs = len(mols) * len(energies)
    orig_ids = np.empty(n_jobs, dtype=np.int64)
    peaks_merged = np.zeros(n_jobs, dtype=np.int32)
    offsets = np.zeros(n_jobs + 1, dtype=np.int64)
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []

    pos = 0
    total_peaks = 0
    t0 = time.time()
    last_log = t0

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in loader:
            ids = item["orig_ids"]
            dev_batch = to_device(item["batch"], device)
            prop = net.proposals(dev_batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(dev_batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64, copy=False)
            i_np = i_t.detach().cpu().numpy().astype(np.float64, copy=False)
            c_np = counts_t.detach().cpu().numpy()

            for b_idx, oi in enumerate(ids):
                k = int(c_np[b_idx]) * per
                mz, it = merge_rows(m_np[b_idx, :k], i_np[b_idx, :k], upper, nbins)
                orig_ids[pos] = oi
                peaks_merged[pos] = int(len(mz))
                if keep_top > 0 and len(mz) > keep_top:
                    if keep_top == STORE_TOP:
                        mz, it = strongest(mz, it)
                    else:
                        top_idx = np.sort(np.argpartition(it, -keep_top)[-keep_top:])
                        mz, it = mz[top_idx], it[top_idx]
                mz32 = mz.astype(np.float32, copy=False)
                it32 = it.astype(np.float32, copy=False)
                mz_chunks.append(mz32)
                it_chunks.append(it32)
                total_peaks += len(mz32)
                pos += 1
                offsets[pos] = total_peaks

            now = time.time()
            if now - last_log >= 30.0 or pos == n_jobs:
                el = now - t0
                log(
                    f"  [gpu{worker_id}] simulated {pos:,} / {n_jobs:,} "
                    f"({pos / max(el, 1e-6):.1f} sims/s, elapsed {el:.1f} s)"
                )
                last_log = now

    elapsed = time.time() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if is_cuda else 0.0
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"

    all_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    all_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    np.savez(out_npz, orig_ids=orig_ids, peaks_merged=peaks_merged, offsets=offsets, mz=all_mz, intensity=all_it)
    return {
        "worker_id": worker_id,
        "device": device,
        "gpu_name": gpu_name,
        "molecules": len(mols),
        "simulations": n_jobs,
        "seconds": round(elapsed, 2),
        "simulations_per_second": round(n_jobs / max(elapsed, 1e-6), 2),
        "peak_vram_mb": peak_vram,
        "total_peaks": int(total_peaks),
    }


def _mp_worker_entry(args_tuple, res_q) -> None:
    try:
        timing = _run_gpu_mol_subset(*args_tuple)
        res_q.put((True, timing))
    except Exception as e:  # noqa: BLE001
        import traceback

        res_q.put((False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


def run_parallel_gpu_mols(
    ckpt: str,
    mols: list[tuple[int, str, int]],
    adduct: str,
    energies: tuple[float, ...],
    instrument: str,
    device: str,
    batch_size: int,
    workers: int,
    gpu_procs: int,
    keep_top: int,
    scratch_dir: Path,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, int]], dict]:
    """Run size-sorted molecules across `gpu_procs` non-daemonic spawn processes, interleaving by molecule."""
    gpu_procs, workers = check_host_ram_guard(gpu_procs, workers, device)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if gpu_procs <= 1 or len(mols) < 40 or not device.startswith("cuda"):
        npz = scratch_dir / "_sim_w0.npz"
        timing = _run_gpu_mol_subset(
            ckpt, mols, adduct, energies, instrument, device, batch_size, workers, keep_top, npz, worker_id=0
        )
        npz_paths = [npz]
        timings = [timing]
    else:
        slices = [mols[w::gpu_procs] for w in range(gpu_procs)]
        ctx = mp.get_context("spawn")
        res_q = ctx.Queue()
        procs = []
        npz_paths = []
        for w, sl in enumerate(slices):
            npz = scratch_dir / f"_sim_w{w}.npz"
            npz_paths.append(npz)
            p = ctx.Process(
                target=_mp_worker_entry,
                args=((ckpt, sl, adduct, energies, instrument, device, batch_size, workers, keep_top, npz, w), res_q),
                daemon=False,
            )
            p.start()
            procs.append(p)
        timings = []
        errors = []
        received = 0
        try:
            while received < len(procs):
                try:
                    ok, payload = res_q.get(timeout=5.0)
                    received += 1
                    if ok:
                        timings.append(payload)
                    else:
                        errors.append(payload)
                except queue.Empty:
                    dead_bad = [(i, p.exitcode) for i, p in enumerate(procs) if not p.is_alive() and p.exitcode not in (None, 0)]
                    if dead_bad:
                        errors.append(f"GPU worker process died unexpectedly (e.g. OOM/SIGKILL): {dead_bad}")
                        break
                    if all(not p.is_alive() for p in procs) and res_q.empty():
                        errors.append(f"All GPU workers exited before posting results ({received}/{len(procs)} received)")
                        break
        finally:
            if errors:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
            for p in procs:
                p.join(timeout=15.0)
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if errors or bad:
            raise RuntimeError(f"GPU worker(s) failed (exitcodes={bad}): {errors}")

    wall = time.time() - t0
    out: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    for npz in npz_paths:
        z = np.load(npz)
        oids = z["orig_ids"]
        pm = z["peaks_merged"]
        off = z["offsets"]
        mz = z["mz"]
        it = z["intensity"]
        for i in range(len(oids)):
            out[int(oids[i])] = (mz[off[i] : off[i + 1]], it[off[i] : off[i + 1]], int(pm[i]))
        npz.unlink(missing_ok=True)

    n_sims = len(mols) * len(energies)
    summary = {
        "device": device,
        "gpu_name": timings[0]["gpu_name"] if timings else "cpu",
        "gpu_procs": len(timings),
        "molecules": len(mols),
        "simulations": n_sims,
        "seconds": round(wall, 2),
        "simulations_per_second": round(n_sims / max(wall, 1e-6), 2),
        "peak_vram_mb": round(sum(t["peak_vram_mb"] for t in timings), 1),
        "workers": timings,
    }
    return out, summary


# ------------------------------------------------------------------------------------------------ Cleaning & Shards


def _weighted_summed(
    sims: list[tuple[np.ndarray, np.ndarray]], weights: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Enveda base-peak-intensity-weighted sum across energies in 0.01 Da bins."""
    mzs = []
    its = []
    for (mz, it), w in zip(sims, weights):
        if len(mz) == 0:
            continue
        mx = float(it.max())
        if mx <= 0.0:
            continue
        mzs.append(mz.astype(np.float64, copy=False))
        its.append((it.astype(np.float64, copy=False) / mx) * float(w))
    if not mzs:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mz_all = np.concatenate(mzs)
    it_all = np.concatenate(its)
    b = np.floor(mz_all * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it_all, b))
    b, mz_all, it_all = b[o], mz_all[o], it_all[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz_all[first], np.add.reduceat(it_all, np.flatnonzero(first))


def _clean_ranker_peaks(mz: np.ndarray, it: np.ndarray, pmz: float) -> tuple[np.ndarray, np.ndarray] | None:
    c = clean_peaks(mz, it, pmz)
    if c is None:
        return None
    cmz, cit = c[0], c[1]
    if len(cmz) > TRACK2_N_PEAKS:
        keep = np.sort(np.argsort(cit)[-TRACK2_N_PEAKS:])
        cmz, cit = cmz[keep], cit[keep]
    return cmz.astype(np.float32), cit.astype(np.float32)


def _clean_chunk_worker(args_pair: tuple[str, list]) -> tuple[list, list, dict]:
    adduct, chunk_items = args_pair
    is_neg = polarity(adduct) == "negative"
    rows = []
    mols = []
    counts = {
        "kept": 0,
        "skipped_zero_h": 0,
        "not_simulated": 0,
        "emptied": 0,
        "intact_ion_at_20": 0,
    }
    for key, smi, mass, flag, raw3 in chunk_items:
        if flag == "zero_h":
            counts["skipped_zero_h"] += 1
            continue
        if raw3 is None or any(len(r[0]) == 0 for r in raw3):
            counts["not_simulated"] += 1
            continue
        pmz = float(precursor_mz(float(mass), adduct))
        # Intact molecular ion predicted by GLACIER: [M+H]+ for positive, [M-H]- for all negative adducts.
        # In negative mode, clip raw simulated peaks to `<= [M-H]- + 0.05 Da` (matching s2_neg's exact `neg_full_cut`
        # training boundary) so unsupervised `[M]-.` radical-anion peaks at `[M-H]- + 1.0078 Da` are excluded.
        intact_mz = float(precursor_mz(float(mass), "[M-H]-")) if is_neg else pmz
        if is_neg:
            neg_cut = intact_mz + 0.05
            raw3_use = []
            for rmz, rit in raw3:
                keep_m = rmz <= neg_cut
                raw3_use.append((rmz[keep_m], rit[keep_m]))
            if any(len(r[0]) == 0 for r in raw3_use):
                counts["emptied"] += 1
                continue
        else:
            raw3_use = raw3
        merged = _weighted_summed(raw3_use, ENVEDA_MERGE_WEIGHTS)
        variants = [
            ("20", [20.0], raw3_use[0]),
            ("40", [40.0], raw3_use[1]),
            ("60", [60.0], raw3_use[2]),
            ("sum", [20.0, 40.0, 60.0], merged),
        ]
        cleaned = [(v, ev, _clean_ranker_peaks(r[0], r[1], pmz)) for v, ev, r in variants]
        if any(pk is None for _, _, pk in cleaned):
            counts["emptied"] += 1
            continue
        counts["kept"] += 1
        if float(np.abs(raw3_use[0][0].astype(np.float64) - intact_mz).min()) <= 0.02:
            counts["intact_ion_at_20"] += 1
        mols.append((key, smi, float(mass)))
        for v, ev, (cmz, cit) in cleaned:
            rows.append((key, adduct, "timsTOF", ev, pmz, cmz, cit, v))
    return rows, mols, counts


def cmd_shard(args: argparse.Namespace) -> None:
    adduct = str(args.adduct)
    if adduct not in ADDUCTS or adduct not in SUPPORTED_ADDUCTS:
        raise ValueError(f"unsupported canonical adduct {adduct!r}")
    require_h = args.require_h if args.require_h is not None else (polarity(adduct) == "negative")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ckpt_sha = sha256_file(Path(args.ckpt))

    pf = pq.ParquetFile(args.structures)
    cols = pf.schema_arrow.names
    read_cols = [c for c in ("molecule_key", "smiles", "exact_mass", "glacier_smiles", "heavy_atoms", "total_hs") if c in cols]
    t = pq.read_table(args.structures, columns=read_cols)
    n_all = t.num_rows
    idx = np.arange(args.shard_idx, n_all, args.num_shards, dtype=np.int64)
    if args.limit and args.limit > 0:
        idx = idx[: int(args.limit)]
    sub = t.take(pa.array(idx))
    keys = sub.column("molecule_key").to_pylist()
    smis = sub.column("smiles").to_pylist()
    masses = sub.column("exact_mass").to_pylist()
    n_mol = len(keys)

    if "glacier_smiles" in read_cols and "heavy_atoms" in read_cols and "total_hs" in read_cols:
        gsmis = sub.column("glacier_smiles").to_pylist()
        has_list = sub.column("heavy_atoms").to_pylist()
        hs_list = sub.column("total_hs").to_pylist()
    else:
        inspected = inspect_smiles_many(smis, workers=max(1, min(8, os.cpu_count() or 4)))
        gsmis = [x[0] for x in inspected]
        has_list = [x[1] for x in inspected]
        hs_list = [x[2] for x in inspected]

    valid_mols: list[tuple[int, str, int]] = []
    mol_flags: list[str] = ["ok"] * n_mol
    for i, (gs, ha, hs) in enumerate(zip(gsmis, has_list, hs_list)):
        if gs is None or int(ha) <= 0:
            mol_flags[i] = "invalid"
            continue
        if require_h and int(hs) <= 0:
            mol_flags[i] = "zero_h"
            continue
        valid_mols.append((i, str(gs), int(ha)))

    # Sort molecules by (heavy_atoms, glacier_smiles, i) for tight Graphormer padding
    valid_mols.sort(key=lambda x: (x[2], x[1], x[0]))
    log(
        f"Factory shard [{adduct}] {args.shard_idx}/{args.num_shards}: "
        f"{len(valid_mols):,}/{n_mol:,} valid mols x 3 energies = {len(valid_mols) * 3:,} sims "
        f"(ckpt={ckpt_sha[:12]}..., require_h={require_h})"
    )

    sims, sim_timing = run_parallel_gpu_mols(
        args.ckpt,
        valid_mols,
        adduct=adduct,
        energies=TRACK2_ENERGIES,
        instrument="timsTOF",
        device=args.device,
        batch_size=args.batch,
        workers=args.workers,
        gpu_procs=args.gpu_procs,
        keep_top=STORE_TOP,
        scratch_dir=out_dir / "_tmp",
    )
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    log(f"Factory shard [{adduct}] {args.shard_idx} GPU complete: {sim_timing['simulations_per_second']} sims/s in {sim_timing['seconds']}s")

    t_clean = time.time()
    items = []
    for i in range(n_mol):
        fl = mol_flags[i]
        if fl != "ok":
            items.append((keys[i], smis[i], masses[i], fl, None))
            continue
        s0 = sims.get(i * 3)
        s1 = sims.get(i * 3 + 1)
        s2 = sims.get(i * 3 + 2)
        if s0 is None or s1 is None or s2 is None:
            items.append((keys[i], smis[i], masses[i], "missing", None))
        else:
            items.append((keys[i], smis[i], masses[i], "ok", [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1])]))
    del sims

    n_cpu = max(1, min(args.clean_workers, os.cpu_count() or 4))
    chunk_sz = max(500, (len(items) + n_cpu * 4 - 1) // (n_cpu * 4))
    chunks = [(adduct, items[a : a + chunk_sz]) for a in range(0, len(items), chunk_sz)]
    if n_cpu > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=n_cpu, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_clean_chunk_worker, chunks))
    else:
        results = [_clean_chunk_worker(c) for c in chunks]

    all_rows = [r for rows, _, _ in results for r in rows]
    all_mols = [m for _, mols, _ in results for m in mols]
    tot = {
        k: sum(c[k] for _, _, c in results)
        for k in ("kept", "skipped_zero_h", "not_simulated", "emptied", "intact_ion_at_20")
    }

    spec_tbl = pa.table(
        {name: pa.array([r[j] for r in all_rows], TRACK2_SCHEMA.field(name).type) for j, name in enumerate(TRACK2_SCHEMA.names)},
        schema=TRACK2_SCHEMA,
    )
    mol_tbl = pa.table(
        {
            "molecule_key": pa.array([m[0] for m in all_mols], pa.string()),
            "smiles": pa.array([m[1] for m in all_mols], pa.string()),
            "exact_mass": pa.array([m[2] for m in all_mols], pa.float64()),
        }
    )
    spec_path = out_dir / f"simulated_shard_{args.shard_idx}.parquet"
    mol_path = out_dir / f"molecules_shard_{args.shard_idx}.parquet"
    pq.write_table(spec_tbl, spec_path, compression="zstd")
    pq.write_table(mol_tbl, mol_path, compression="zstd")

    rec = {
        "what": f"Factory sharded timsTOF ranker simulated table ({adduct}, 20/40/60 eV + Enveda merge)",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "adduct": adduct,
        "require_h": bool(require_h),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": ckpt_sha,
        "energies_ev": list(TRACK2_ENERGIES),
        "merge_weights_enveda": list(ENVEDA_MERGE_WEIGHTS),
        "instrument_class": "timsTOF",
        "counts": {"input_structures": n_mol, **tot, "spectra_rows": spec_tbl.num_rows},
        "simulation_timing": sim_timing,
        "clean_seconds": round(time.time() - t_clean, 2),
        "total_seconds": round(time.time() - t0, 2),
        "files": {
            spec_path.name: {"bytes": spec_path.stat().st_size, "sha256": sha256_file(spec_path)},
            mol_path.name: {"bytes": mol_path.stat().st_size, "sha256": sha256_file(mol_path)},
        },
    }
    (out_dir / "shard_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(
        f"Factory shard [{adduct}] {args.shard_idx} done: kept={tot['kept']:,}/{n_mol:,} "
        f"({spec_tbl.num_rows:,} spectra, {spec_path.stat().st_size / 1e6:.1f} MB) in {rec['total_seconds']}s"
    )


# ------------------------------------------------------------------------------------------------ Verification & Merge


def _matched_cosine_01da(mz1: np.ndarray, it1: np.ndarray, mz2: np.ndarray, it2: np.ndarray, tol: float = 0.01) -> float:
    """Fast sqrt-intensity matched cosine within `tol` Da (sorted ascending m/z)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    w1 = np.sqrt(np.maximum(it1.astype(np.float64), 0.0))
    w2 = np.sqrt(np.maximum(it2.astype(np.float64), 0.0))
    n1, n2 = float(np.linalg.norm(w1)), float(np.linalg.norm(w2))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    i = j = 0
    dot = 0.0
    l1, l2 = len(mz1), len(mz2)
    while i < l1 and j < l2:
        d = float(mz1[i]) - float(mz2[j])
        if abs(d) <= tol:
            dot += float(w1[i]) * float(w2[j])
            i += 1
            j += 1
        elif d < 0.0:
            i += 1
        else:
            j += 1
    return min(1.0, dot / (n1 * n2))


def verify_merged_dataset(spec_path: Path, expected_adduct: str, expected_molecules: int, sample_mols: int = 4000) -> dict:
    """Streaming integrity & scientific sanity check over a merged `TRACK2_SCHEMA` parquet."""
    t0 = time.time()
    pf = pq.ParquetFile(spec_path)
    total_rows = pf.metadata.num_rows
    if total_rows != 4 * expected_molecules:
        raise ValueError(f"{spec_path}: expected {4 * expected_molecules:,} rows, got {total_rows:,}")

    seen_pairs: set[tuple[str, str]] = set()
    variant_counts: dict[str, int] = {}
    peak_counts_by_v: dict[str, list[int]] = {"20": [], "40": [], "60": [], "sum": []}
    bad_nan = 0
    bad_empty = 0
    bad_base = 0
    bad_adduct = 0
    bad_inst = 0
    pmz_min = float("inf")
    pmz_max = float("-inf")
    pmz_samples: list[float] = []

    # Sample energy progression from the first `sample_mols` molecules
    sample_specs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    sample_order: list[str] = []

    for batch in pf.iter_batches(batch_size=100_000):
        keys = batch.column("molecule_key").to_pylist()
        adducts = batch.column("adduct").to_pylist()
        insts = batch.column("instrument_class").to_pylist()
        variants = batch.column("variant").to_pylist()
        pmz = batch.column("precursor_mz").to_numpy(zero_copy_only=False)
        mz_col = batch.column("ms2_mzs")
        it_col = batch.column("ms2_normalized_intensities")

        if not np.isfinite(pmz).all():
            bad_nan += int((~np.isfinite(pmz)).sum())
        if len(pmz):
            pmz_min = min(pmz_min, float(pmz.min()))
            pmz_max = max(pmz_max, float(pmz.max()))
            if len(pmz_samples) < 50_000:
                pmz_samples.extend(pmz[::4].tolist())

        # Vectorized NaN/Inf check on flattened m/z and intensity arrays
        flat_mz = mz_col.values.to_numpy(zero_copy_only=False)
        flat_it = it_col.values.to_numpy(zero_copy_only=False)
        if not np.isfinite(flat_mz).all() or (flat_mz <= 0).any():
            bad_nan += int((~np.isfinite(flat_mz) | (flat_mz <= 0)).sum())
        if not np.isfinite(flat_it).all() or (flat_it <= 0).any():
            bad_nan += int((~np.isfinite(flat_it) | (flat_it <= 0)).sum())

        offs = mz_col.offsets.to_numpy(zero_copy_only=False)
        it_offs = it_col.offsets.to_numpy(zero_copy_only=False)
        if not np.array_equal(offs, it_offs):
            raise ValueError(f"{spec_path}: ms2_mzs and ms2_normalized_intensities have mismatched row lengths")
        lens = np.diff(offs)
        if (lens <= 0).any():
            bad_empty += int((lens <= 0).sum())

        # Base peak check via reduceat on non-empty rows
        non_empty = np.flatnonzero(lens > 0)
        if len(non_empty):
            maxes = np.maximum.reduceat(flat_it, offs[non_empty])
            bad_base += int((np.abs(maxes - 1.0) > 1e-4).sum())

        for idx_r, (k, a, inst, v) in enumerate(zip(keys, adducts, insts, variants)):
            if a != expected_adduct:
                bad_adduct += 1
            if inst != "timsTOF":
                bad_inst += 1
            pair = (k, v)
            if pair in seen_pairs:
                raise ValueError(f"{spec_path}: duplicate (molecule_key, variant) = {pair}")
            seen_pairs.add(pair)
            variant_counts[v] = variant_counts.get(v, 0) + 1
            if v in peak_counts_by_v:
                peak_counts_by_v[v].append(int(lens[idx_r]))

            if v in ("20", "40", "60") and (k in sample_specs or len(sample_order) < sample_mols):
                if k not in sample_specs:
                    sample_specs[k] = {}
                    sample_order.append(k)
                a0, a1 = int(offs[idx_r]), int(offs[idx_r + 1])
                sample_specs[k][v] = (flat_mz[a0:a1].copy(), flat_it[a0:a1].copy())

    if bad_nan or bad_empty or bad_base or bad_adduct or bad_inst:
        raise ValueError(
            f"{spec_path}: integrity failed: nan_or_nonpos={bad_nan}, empty={bad_empty}, "
            f"bad_base_peak={bad_base}, bad_adduct={bad_adduct}, bad_inst={bad_inst}"
        )
    if set(variant_counts.keys()) != {"20", "40", "60", "sum"} or any(c != expected_molecules for c in variant_counts.values()):
        raise ValueError(f"{spec_path}: unbalanced variants {variant_counts} vs expected {expected_molecules}")

    c20_40, c40_60, c20_60 = [], [], []
    for k in sample_order:
        d = sample_specs[k]
        if "20" in d and "40" in d and "60" in d:
            c20_40.append(_matched_cosine_01da(*d["20"], *d["40"]))
            c40_60.append(_matched_cosine_01da(*d["40"], *d["60"]))
            c20_60.append(_matched_cosine_01da(*d["20"], *d["60"]))

    peak_stats = {}
    for v, arr_list in peak_counts_by_v.items():
        arr = np.asarray(arr_list, dtype=np.int32)
        peak_stats[v] = {
            "median": float(np.median(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    sanity = {
        "rows": total_rows,
        "unique_molecules": expected_molecules,
        "variant_counts": variant_counts,
        "zero_duplicates": True,
        "zero_nan_or_inf": True,
        "zero_empty_spectra": True,
        "all_base_peaks_eq_1": True,
        "precursor_mz_range": [round(pmz_min, 4), round(float(np.median(pmz_samples)), 4) if pmz_samples else 0.0, round(pmz_max, 4)],
        "peak_count_by_variant": peak_stats,
        "energy_progression_sample_n": len(c20_40),
        "median_cos_20_40": round(float(np.median(c20_40)), 4) if c20_40 else None,
        "median_cos_40_60": round(float(np.median(c40_60)), 4) if c40_60 else None,
        "median_cos_20_60": round(float(np.median(c20_60)), 4) if c20_60 else None,
        "verify_seconds": round(time.time() - t0, 2),
    }
    log(
        f"Verified {spec_path.name}: {total_rows:,} rows, 0 dup/NaN/empty, "
        f"median peaks (20/40/60/sum)={[peak_stats[v]['median'] for v in ('20', '40', '60', 'sum')]}, "
        f"energy cos (20-40/40-60/20-60)=({sanity['median_cos_20_40']}/{sanity['median_cos_40_60']}/{sanity['median_cos_20_60']})"
    )
    return sanity


def merge_dataset(
    shard_dirs: list[Path],
    out_dir: Path,
    name: str,
    expected_ckpt_sha: str | None = None,
    delete_shards: bool = False,
    acquire_lock: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_lock = lock(out_dir) if acquire_lock else nullcontext()
    with ctx_lock:
        recs = [json.loads((d / "shard_record.json").read_text()) for d in shard_dirs]
        recs_with_dirs = sorted(zip(recs, shard_dirs), key=lambda x: int(x[0]["shard_idx"]))
        recs = [r for r, _ in recs_with_dirs]
        shard_dirs = [d for _, d in recs_with_dirs]

        num_shards_set = {int(r["num_shards"]) for r in recs}
        if len(num_shards_set) != 1 or len(recs) != next(iter(num_shards_set)):
            raise ValueError(f"Incomplete shards for {name}: got {len(recs)}, num_shards={num_shards_set}")
        expected_idxs = list(range(len(recs)))
        got_idxs = [int(r["shard_idx"]) for r in recs]
        if got_idxs != expected_idxs:
            raise ValueError(f"Non-contiguous shard indices for {name}: {got_idxs}")

        shas = {r["checkpoint_sha256"] for r in recs}
        if len(shas) != 1:
            raise ValueError(f"Mismatched checkpoint SHA-256 across shards: {shas}")
        ckpt_sha = next(iter(shas))
        if expected_ckpt_sha and ckpt_sha != expected_ckpt_sha:
            raise ValueError(f"Checkpoint SHA-256 mismatch: got {ckpt_sha}, expected {expected_ckpt_sha}")

        adducts = {r["adduct"] for r in recs}
        if len(adducts) != 1:
            raise ValueError(f"Mismatched adducts across shards: {adducts}")
        adduct = next(iter(adducts))

        spec_out = out_dir / f"{name}.parquet"
        mol_out = out_dir / f"{name}_molecules.parquet"
        spec_tmp = spec_out.with_suffix(".parquet.tmp")
        mol_tmp = mol_out.with_suffix(".parquet.tmp")

        writer = pq.ParquetWriter(spec_tmp, TRACK2_SCHEMA, compression="zstd")
        mol_tables = []
        seen_keys: set[str] = set()
        total_rows = 0
        try:
            for sd, r in zip(shard_dirs, recs):
                si = int(r["shard_idx"])
                mp_file = sd / f"molecules_shard_{si}.parquet"
                sp_file = sd / f"simulated_shard_{si}.parquet"
                rec_files = r.get("files") or {}
                for fp in (mp_file, sp_file):
                    exp_sha = rec_files.get(fp.name, {}).get("sha256")
                    if exp_sha and sha256_file(fp) != exp_sha:
                        raise ValueError(f"Shard file SHA-256 mismatch for {fp}: expected {exp_sha}")
                mt = pq.read_table(mp_file)
                ks = mt.column("molecule_key").to_pylist()
                if len(seen_keys & set(ks)) > 0:
                    raise ValueError(f"Duplicate molecule_key in shard {si}")
                seen_keys.update(ks)
                mol_tables.append(mt)
                st = pq.read_table(sp_file)
                writer.write_table(st)
                total_rows += st.num_rows
        finally:
            writer.close()

        all_mols = pa.concat_tables(mol_tables)
        pq.write_table(all_mols, mol_tmp, compression="zstd")
        spec_tmp.replace(spec_out)
        mol_tmp.replace(mol_out)

        sanity = verify_merged_dataset(spec_out, expected_adduct=adduct, expected_molecules=all_mols.num_rows)

        tot = {
            k: sum(int(r["counts"].get(k, 0)) for r in recs)
            for k in ("input_structures", "kept", "skipped_zero_h", "not_simulated", "emptied", "intact_ion_at_20")
        }
        total_gpu_sec = sum(float(r["simulation_timing"]["seconds"]) for r in recs)
        total_sims = sum(int(r["simulation_timing"]["simulations"]) for r in recs)
        summary = {
            "what": f"Merged timsTOF Ranker-v2 simulated table ({name}, {adduct}, 20/40/60 eV + Enveda merge)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "name": name,
            "adduct": adduct,
            "checkpoint_sha256": ckpt_sha,
            "energies_ev": list(TRACK2_ENERGIES),
            "merge_weights_enveda": list(ENVEDA_MERGE_WEIGHTS),
            "instrument_class": "timsTOF",
            "num_shards": len(recs),
            "counts": {**tot, "molecules": all_mols.num_rows, "spectra_rows": total_rows},
            "empty_or_failed_rate": round(
                (tot["not_simulated"] + tot["emptied"]) / max(tot["input_structures"] - tot["skipped_zero_h"], 1), 6
            ),
            "aggregate_gpu_seconds": round(total_gpu_sec, 2),
            "aggregate_simulations": total_sims,
            "mean_gpu_sims_per_second": round(total_sims / max(total_gpu_sec, 1e-6), 2),
            "sanity": sanity,
            "files": {
                spec_out.name: {"bytes": spec_out.stat().st_size, "sha256": sha256_file(spec_out)},
                mol_out.name: {"bytes": mol_out.stat().st_size, "sha256": sha256_file(mol_out)},
            },
            "shard_records": recs,
        }
        (out_dir / f"{name}_record.json").write_text(json.dumps(summary, indent=2) + "\n")
        log(
            f"Merged {name} ({adduct}): {all_mols.num_rows:,} mols, {total_rows:,} spectra "
            f"({spec_out.stat().st_size / 1e6:.1f} MB) -> {spec_out}"
        )

        if delete_shards:
            parent_dirs = {d.parent for d in shard_dirs}
            for d in shard_dirs:
                shutil.rmtree(d, ignore_errors=True)
            for pd_dir in parent_dirs:
                try:
                    if pd_dir.exists() and not any(pd_dir.iterdir()):
                        pd_dir.rmdir()
                except OSError:
                    pass
            log(f"Deleted {len(shard_dirs)} shard directories for {name} after verified merge.")
        return summary


def finalize_factory(
    out_dir: Path,
    dataset_names: dict[str, str],
    cu_info: dict | None = None,
    cleanup_per_dataset_molecules: bool = True,
    processes: int = 12,
    acquire_lock: bool = True,
    _preaudited_keys: set[str] | None = None,
) -> dict:
    """Build single deduplicated `simulated_molecules.parquet` with per-adduct flags and `factory_manifest.json`."""
    t0 = time.time()
    ctx_lock = lock(out_dir) if acquire_lock else nullcontext()
    with ctx_lock:
        records: dict[str, dict] = {}
        mol_meta: dict[str, tuple[str, float]] = {}
        key_order: list[str] = []
        present: dict[str, set[str]] = {}

        for ds_key, name in dataset_names.items():
            rec_p = out_dir / f"{name}_record.json"
            if not rec_p.is_file():
                raise FileNotFoundError(f"missing merged dataset record: {rec_p}")
            rec = json.loads(rec_p.read_text())
            records[ds_key] = rec
            mol_p = out_dir / f"{name}_molecules.parquet"
            if mol_p.is_file():
                mt = pq.read_table(mol_p, columns=["molecule_key", "smiles", "exact_mass"])
                ks = mt.column("molecule_key").to_pylist()
                sm = mt.column("smiles").to_pylist()
                ms = mt.column("exact_mass").to_pylist()
                present[ds_key] = set(ks)
                for k, s, m in zip(ks, sm, ms):
                    if k not in mol_meta:
                        mol_meta[k] = (s, float(m))
                        key_order.append(k)
            else:
                st = pq.read_table(out_dir / f"{name}.parquet", columns=["molecule_key"])
                present[ds_key] = set(st.column("molecule_key").to_pylist())

        # If reusing already-cleaned per-dataset molecules, load existing simulated_molecules.parquet metadata
        shared_mol_path = out_dir / "simulated_molecules.parquet"
        if not key_order and shared_mol_path.is_file():
            mt = pq.read_table(shared_mol_path, columns=["molecule_key", "smiles", "exact_mass"])
            all_present = set().union(*present.values()) if present else set()
            for k, s, m in zip(
                mt.column("molecule_key").to_pylist(),
                mt.column("smiles").to_pylist(),
                mt.column("exact_mass").to_pylist(),
            ):
                if k in all_present:
                    mol_meta[k] = (s, float(m))
                    key_order.append(k)
        if not key_order:
            raise RuntimeError(
                f"{out_dir}: cannot finalize empty molecule table (no per-dataset *_molecules.parquet or simulated_molecules.parquet found)"
            )

        # Verify strict zero leakage on final shared molecule table (raw keys + canonicalized SMILES + no isotopes)
        exact_banned, ik14_banned, _ = collect_exclusion_keys(include_library=True)
        key_set = set(key_order)
        ik14_set = {k[:14] for k in key_order}
        if key_set & exact_banned or ik14_set & ik14_banned:
            raise AssertionError("Final simulated_molecules.parquet failed raw-key zero-leakage check!")
        if _preaudited_keys is not None:
            if not key_set <= _preaudited_keys:
                raise AssertionError("Final simulated_molecules.parquet contains keys outside pre-audited set!")
        else:
            inspected = inspect_smiles_many([mol_meta[k][0] for k in key_order], workers=max(1, min(processes, os.cpu_count() or 4)))
            bad_chem = [k for k, (_, _, _, st, _) in zip(key_order, inspected) if st != "ok"]
            if bad_chem:
                raise AssertionError(f"Final simulated_molecules.parquet failed chemistry/isotope guard ({len(bad_chem)} rows, e.g. {bad_chem[:5]})!")
            canon_hit = [
                k for k, (_, _, _, _, c_keys) in zip(key_order, inspected)
                if any(ck in exact_banned or ck[:14] in ik14_banned for ck in c_keys)
            ]
            if canon_hit:
                raise AssertionError(f"Final simulated_molecules.parquet failed canonical-SMILES zero-leakage check ({len(canon_hit)} rows, e.g. {canon_hit[:5]})!")

        cols = {
            "molecule_key": pa.array(key_order, pa.string()),
            "smiles": pa.array([mol_meta[k][0] for k in key_order], pa.string()),
            "exact_mass": pa.array([mol_meta[k][1] for k in key_order], pa.float64()),
            "has_pos_mh": pa.array([k in present.get("pos_mh", set()) for k in key_order], pa.bool_()),
            "has_neg_mh": pa.array([k in present.get("neg_mh", set()) for k in key_order], pa.bool_()),
            "has_neg_formate": pa.array([k in present.get("neg_formate", set()) for k in key_order], pa.bool_()),
        }
        tmp_mol = shared_mol_path.with_suffix(".parquet.tmp")
        pq.write_table(pa.table(cols), tmp_mol, compression="zstd")
        tmp_mol.replace(shared_mol_path)

        if cleanup_per_dataset_molecules:
            for name in dataset_names.values():
                p = out_dir / f"{name}_molecules.parquet"
                if p.exists():
                    p.unlink()

        prep_path = out_dir / "prepare_record.json"
        prep_rec = json.loads(prep_path.read_text()) if prep_path.is_file() else None

        datasets_manifest = {}
        total_spectra = 0
        total_bytes = shared_mol_path.stat().st_size
        for ds_key, name in dataset_names.items():
            r = records[ds_key]
            sp = out_dir / f"{name}.parquet"
            sz = sp.stat().st_size
            total_bytes += sz
            total_spectra += int(r["counts"]["spectra_rows"])
            datasets_manifest[ds_key] = {
                "name": name,
                "path": str(sp.resolve()),
                "adduct": r["adduct"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "molecules": int(r["counts"]["molecules"]),
                "spectra_rows": int(r["counts"]["spectra_rows"]),
                "bytes": sz,
                "sha256": r["files"][sp.name]["sha256"],
                "counts": r["counts"],
                "empty_or_failed_rate": r["empty_or_failed_rate"],
                "mean_gpu_sims_per_second": r["mean_gpu_sims_per_second"],
                "aggregate_gpu_seconds": r["aggregate_gpu_seconds"],
                "sanity": r["sanity"],
            }

        manifest = {
            "what": "Multi-Polarity Champion timsTOF Simulation Factory for Ranker-v2 (exp-sim-factory)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "instrument_class": "timsTOF",
            "energies_ev": list(TRACK2_ENERGIES),
            "merge_weights_enveda": list(ENVEDA_MERGE_WEIGHTS),
            "schema": [f"{f.name}: {f.type}" for f in TRACK2_SCHEMA],
            "molecules_table": {
                "path": str(shared_mol_path.resolve()),
                "rows": len(key_order),
                "bytes": shared_mol_path.stat().st_size,
                "sha256": sha256_file(shared_mol_path),
                "has_pos_mh": len(present.get("pos_mh", set())),
                "has_neg_mh": len(present.get("neg_mh", set())),
                "has_neg_formate": len(present.get("neg_formate", set())),
                "has_all_three": len(
                    present.get("pos_mh", set()) & present.get("neg_mh", set()) & present.get("neg_formate", set())
                ),
            },
            "datasets": datasets_manifest,
            "totals": {
                "unique_molecules": len(key_order),
                "total_spectra_rows": total_spectra,
                "total_parquet_bytes": total_bytes,
                "total_parquet_gb": round(total_bytes / (1024.0**3), 3),
            },
            "prepare_summary": prep_rec["counts"] if prep_rec else None,
            "zero_leakage_verified": True,
            "colab_usage": cu_info,
            "finalize_seconds": round(time.time() - t0, 2),
        }
        man_path = out_dir / "factory_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        log(
            f"Finalized factory manifest: {len(key_order):,} molecules, {total_spectra:,} spectra, "
            f"{manifest['totals']['total_parquet_gb']:.3f} GiB -> {man_path}"
        )
        return manifest


def scrub_factory(
    out_dir: Path,
    dataset_names: dict[str, str],
    *,
    processes: int = 16,
    clip_neg_m_radical: bool = True,
    acquire_lock: bool = True,
) -> dict:
    """Remediate an already-built factory directory in-place:
    1. Removes any molecule failing the full zero-leakage union (raw key + `clean.chem.normalize` +
       `organizer_identity.canonicalize_smiles_to_ik14` against `final_slice_t1.txt`, `identity_registry.parquet`,
       `placeholder_answers.parquet`, all 6 eval sets, and `combined.parquet` `molecule_key`+`inchikey14`) or
       chemistry/isotope guards (`isotope`, `<3` heavy atoms, `charged`, `deg_ge8`, `kekulize_fail`).
    2. When `clip_neg_m_radical=True`, removes unsupervised `[M]-.` peaks (`mz > [M-H]- + 0.05 Da`) from negative
       datasets and renormalizes base peak to `1.0` when needed.
    3. Re-runs `verify_merged_dataset` on every dataset and `finalize_factory` (updating records & manifest SHA-256s).
    """
    t0 = time.time()
    ctx_lock = lock(out_dir) if acquire_lock else nullcontext()
    with ctx_lock:
        shared_mol_path = out_dir / "simulated_molecules.parquet"
        if not shared_mol_path.is_file():
            raise FileNotFoundError(f"missing {shared_mol_path}")
        mt = pq.read_table(shared_mol_path, columns=["molecule_key", "smiles", "exact_mass"])
        all_keys = mt.column("molecule_key").to_pylist()
        all_smis = mt.column("smiles").to_pylist()
        all_masses = mt.column("exact_mass").to_pylist()

        exact_banned, ik14_banned, source_counts = collect_exclusion_keys(include_library=True)
        inspected = inspect_smiles_many(all_smis, workers=max(1, min(processes, os.cpu_count() or 4)))

        keep_keys: list[str] = []
        keep_set: set[str] = set()
        mass_by_key: dict[str, float] = {}
        drop_reasons: dict[str, int] = {}
        for k, s, m, (_, _, _, st, c_keys) in zip(all_keys, all_smis, all_masses, inspected):
            if k in exact_banned or k[:14] in ik14_banned:
                drop_reasons["raw_key_banned"] = drop_reasons.get("raw_key_banned", 0) + 1
                continue
            if st != "ok":
                drop_reasons[f"chem:{st}"] = drop_reasons.get(f"chem:{st}", 0) + 1
                continue
            if any(ck in exact_banned or ck[:14] in ik14_banned for ck in c_keys):
                drop_reasons["canon_smiles_banned"] = drop_reasons.get("canon_smiles_banned", 0) + 1
                continue
            keep_keys.append(k)
            keep_set.add(k)
            mass_by_key[k] = float(m)

        log(
            f"Scrub audit on {len(all_keys):,} molecules: keeping {len(keep_keys):,}, "
            f"dropping {len(all_keys) - len(keep_keys):,} ({drop_reasons})"
        )

        # Rewrite each merged dataset parquet cleanly
        ds_scrub_stats: dict[str, dict] = {}
        for ds_key, name in dataset_names.items():
            sp = out_dir / f"{name}.parquet"
            rec_p = out_dir / f"{name}_record.json"
            rec = json.loads(rec_p.read_text())
            adduct = str(rec["adduct"])
            is_neg = polarity(adduct) == "negative"
            do_clip = is_neg and clip_neg_m_radical

            # First pass (only if clipping): find any molecule where clipping would empty a variant
            pf = pq.ParquetFile(sp)
            emptied_mols: set[str] = set()
            if do_clip:
                for batch in pf.iter_batches(batch_size=200_000, columns=["molecule_key", "ms2_mzs"]):
                    ks = batch.column("molecule_key").to_pylist()
                    mz_col = batch.column("ms2_mzs")
                    flat_mz = mz_col.values.to_numpy(zero_copy_only=False)
                    offs = mz_col.offsets.to_numpy(zero_copy_only=False)
                    for i, k in enumerate(ks):
                        if k not in keep_set:
                            continue
                        a0, a1 = int(offs[i]), int(offs[i + 1])
                        cut = float(precursor_mz(mass_by_key[k], "[M-H]-")) + 0.05
                        if not (flat_mz[a0:a1] <= cut).any():
                            emptied_mols.add(k)

            valid_ds_keys = keep_set - emptied_mols
            sp_tmp = sp.with_suffix(".parquet.tmp")
            writer = pq.ParquetWriter(sp_tmp, TRACK2_SCHEMA, compression="zstd")
            rows_in = 0
            rows_out = 0
            rows_clipped = 0
            peaks_clipped = 0
            mols_kept_ds: set[str] = set()
            try:
                for batch in pf.iter_batches(batch_size=100_000):
                    rows_in += batch.num_rows
                    ks = batch.column("molecule_key").to_pylist()
                    keep_mask = np.fromiter((k in valid_ds_keys for k in ks), dtype=bool, count=len(ks))
                    if not keep_mask.any():
                        continue
                    sub_b = batch.filter(pa.array(keep_mask)) if not keep_mask.all() else batch
                    sub_ks = sub_b.column("molecule_key").to_pylist()
                    mols_kept_ds.update(sub_ks)
                    if not do_clip:
                        writer.write_table(pa.Table.from_batches([sub_b], schema=TRACK2_SCHEMA))
                        rows_out += sub_b.num_rows
                    else:
                        mz_col = sub_b.column("ms2_mzs")
                        it_col = sub_b.column("ms2_normalized_intensities")
                        flat_mz = mz_col.values.to_numpy(zero_copy_only=False)
                        flat_it = it_col.values.to_numpy(zero_copy_only=False)
                        offs = mz_col.offsets.to_numpy(zero_copy_only=False)
                        new_mzs: list[np.ndarray] = []
                        new_its: list[np.ndarray] = []
                        for i, k in enumerate(sub_ks):
                            a0, a1 = int(offs[i]), int(offs[i + 1])
                            rmz = flat_mz[a0:a1]
                            rit = flat_it[a0:a1]
                            cut = float(precursor_mz(mass_by_key[k], "[M-H]-")) + 0.05
                            if rmz[-1] <= cut:
                                new_mzs.append(rmz)
                                new_its.append(rit)
                            else:
                                m_ok = rmz <= cut
                                cmz = rmz[m_ok]
                                cit = rit[m_ok]
                                mx = float(cit.max())
                                if abs(mx - 1.0) > 1e-6 and mx > 0.0:
                                    cit = (cit.astype(np.float64) / mx).astype(np.float32)
                                new_mzs.append(cmz)
                                new_its.append(cit)
                                rows_clipped += 1
                                peaks_clipped += int((~m_ok).sum())
                        out_tbl = pa.table(
                            {
                                "molecule_key": sub_b.column("molecule_key"),
                                "adduct": sub_b.column("adduct"),
                                "instrument_class": sub_b.column("instrument_class"),
                                "collision_energy_ev": sub_b.column("collision_energy_ev"),
                                "precursor_mz": sub_b.column("precursor_mz"),
                                "ms2_mzs": pa.array(new_mzs, pa.list_(pa.float32())),
                                "ms2_normalized_intensities": pa.array(new_its, pa.list_(pa.float32())),
                                "variant": sub_b.column("variant"),
                            },
                            schema=TRACK2_SCHEMA,
                        )
                        writer.write_table(out_tbl)
                        rows_out += out_tbl.num_rows
            finally:
                writer.close()

            sp_tmp.replace(sp)
            sanity = verify_merged_dataset(sp, expected_adduct=adduct, expected_molecules=len(mols_kept_ds))
            rec["counts"]["molecules"] = len(mols_kept_ds)
            rec["counts"]["spectra_rows"] = rows_out
            rec["sanity"] = sanity
            rec["files"][sp.name] = {"bytes": sp.stat().st_size, "sha256": sha256_file(sp)}
            rec["scrub_summary"] = {
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rows_in": rows_in,
                "rows_out": rows_out,
                "rows_dropped": rows_in - rows_out,
                "emptied_by_neg_clip": len(emptied_mols),
                "rows_clipped_neg_m_radical": rows_clipped,
                "peaks_clipped_neg_m_radical": peaks_clipped,
            }
            rec_p.write_text(json.dumps(rec, indent=2) + "\n")
            ds_scrub_stats[ds_key] = rec["scrub_summary"]
            log(f"Scrubbed {name}: {rows_in:,} -> {rows_out:,} rows, clipped {rows_clipped:,} neg [M]-. rows ({peaks_clipped:,} peaks)")

        # Rewrite simulated_molecules.parquet to kept keys only, then run full finalize_factory() with strict audit
        old_man_p = out_dir / "factory_manifest.json"
        old_cu = json.loads(old_man_p.read_text()).get("colab_usage") if old_man_p.is_file() else None
        keep_mask_m = pa.array([k in keep_set for k in all_keys])
        mt_kept = mt.filter(keep_mask_m)
        tmp_m = shared_mol_path.with_suffix(".parquet.tmp")
        pq.write_table(mt_kept, tmp_m, compression="zstd")
        tmp_m.replace(shared_mol_path)

        manifest = finalize_factory(
            out_dir,
            dataset_names,
            cu_info=old_cu,
            cleanup_per_dataset_molecules=True,
            processes=processes,
            acquire_lock=False,
            _preaudited_keys=keep_set,
        )
        manifest["scrub_remediation"] = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "input_molecules": len(all_keys),
            "kept_molecules": len(keep_keys),
            "dropped_molecules": len(all_keys) - len(keep_keys),
            "drop_reasons": drop_reasons,
            "exclusion_sources": source_counts,
            "datasets": ds_scrub_stats,
            "seconds": round(time.time() - t0, 2),
        }
        (out_dir / "factory_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--src", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--processes", type=int, default=12)

    p_sh = sub.add_parser("shard")
    p_sh.add_argument("--structures", required=True)
    p_sh.add_argument("--ckpt", required=True)
    p_sh.add_argument("--adduct", required=True)
    p_sh.add_argument("--out", required=True)
    p_sh.add_argument("--shard-idx", type=int, default=0)
    p_sh.add_argument("--num-shards", type=int, default=16)
    p_sh.add_argument("--limit", type=int, default=0)
    p_sh.add_argument("--device", default="cuda")
    p_sh.add_argument("--batch", type=int, default=72)
    p_sh.add_argument("--workers", type=int, default=4)
    p_sh.add_argument("--gpu-procs", type=int, default=2)
    p_sh.add_argument("--clean-workers", type=int, default=8)
    p_sh.add_argument("--require-h", action=argparse.BooleanOptionalAction, default=None)

    p_mg = sub.add_parser("merge-dataset")
    p_mg.add_argument("--shards", nargs="+", required=True)
    p_mg.add_argument("--out", required=True)
    p_mg.add_argument("--name", required=True)
    p_mg.add_argument("--expected-ckpt-sha", default="")
    p_mg.add_argument("--delete-shards", action="store_true")

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--out", required=True)
    p_fin.add_argument("--pos-name", default="simulated_s3_arm3_pos_mh")
    p_fin.add_argument("--neg-mh-name", default="simulated_s2_neg_mh")
    p_fin.add_argument("--neg-formate-name", default="simulated_s2_neg_formate")
    p_fin.add_argument("--processes", type=int, default=12)
    p_fin.add_argument("--keep-per-dataset-molecules", action="store_true")

    p_sc = sub.add_parser("scrub")
    p_sc.add_argument("--out", required=True)
    p_sc.add_argument("--pos-name", default="simulated_s3_arm3_pos_mh")
    p_sc.add_argument("--neg-mh-name", default="simulated_s2_neg_mh")
    p_sc.add_argument("--neg-formate-name", default="simulated_s2_neg_formate")
    p_sc.add_argument("--processes", type=int, default=16)
    p_sc.add_argument("--no-clip-neg-m-radical", dest="clip_neg_m_radical", action="store_false", default=True)

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_factory_structures(Path(args.src), Path(args.out), processes=args.processes)
    elif args.cmd == "shard":
        cmd_shard(args)
    elif args.cmd == "merge-dataset":
        merge_dataset(
            [Path(p) for p in args.shards],
            Path(args.out),
            args.name,
            expected_ckpt_sha=args.expected_ckpt_sha or None,
            delete_shards=args.delete_shards,
        )
    elif args.cmd == "finalize":
        finalize_factory(
            Path(args.out),
            {
                "pos_mh": args.pos_name,
                "neg_mh": args.neg_mh_name,
                "neg_formate": args.neg_formate_name,
            },
            cleanup_per_dataset_molecules=not args.keep_per_dataset_molecules,
            processes=args.processes,
        )
    elif args.cmd == "scrub":
        scrub_factory(
            Path(args.out),
            {
                "pos_mh": args.pos_name,
                "neg_mh": args.neg_mh_name,
                "neg_formate": args.neg_formate_name,
            },
            processes=args.processes,
            clip_neg_m_radical=args.clip_neg_m_radical,
        )


if __name__ == "__main__":
    main()
