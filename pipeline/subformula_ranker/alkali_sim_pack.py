"""ICEBERG 2.1 timsTOF Alkali & Dehydration Synthetic Pack Generator (`w14_t25_iceberg_alkali_pack`).

Simulates leak-free COCONUT 2.0 `[M+Na]+`, `[M+K]+`, and `[M-H2O+H]+` spectra via
`ICEBERG 2.1 timsTOF` (`merge204060`, `strip_stereo=False` preserved on all molecule metadata),
styled with legacy `PG-01 real_mix` templates (`w13_unified_timstof_pack/real_spectra.parquet`,
which already contains ~54.3% real `e180` timsTOF spectra) and verified with `PG-02`
adduct-calibrated subformula dropout (`46%` `[M+Na]+`, `54%` `[M+K]+`, `20%` `[M-H2O+H]+`).

Strict invariants:
  - ZERO CASMI file reads, ZERO `sealed_1_3` reads, ZERO `.joblib`/pickle, ZERO `pipeline.results.*` imports.
  - Strict dual-key (`IK14` + `competition_key`) ban-set assertions failing loudly if any ban file is missing.
  - Exact `SPECTRA_SCHEMA` output (`alkali_dehyd_sim_spectra.parquet`) matching `w13_unified_timstof_pack`.
  - `strip_stereo = False` on all molecule checks and saved SMILES.
  - `CUWatchdog` starts at script start with `cu_cap <= 5.0 CU` at `2.73 CU/hr` (Colab `1x L4`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.flare.graph_data import check_simulable_smiles
from pipeline.iceberg import _chem as C
from pipeline.iceberg import _graph as G
from pipeline.iceberg._model import (
    MERGE_NUM_BINS,
    STORE_TOP,
    UPPER_LIMIT,
    load_checkpoint,
    merge_rows,
    strongest,
)
from pipeline.iceberg import scorer as iceberg_scorer
from pipeline.isomer_rank import simulated as sim_mod
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.sim_augment import (
    RealSpectrumTemplate,
    RealTemplateBank,
    SimAugmentConfig,
    augment_sim_with_real_template,
    extract_real_template,
)
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_MASS_SHIFTS,
    TokenizerConfig,
    apply_sim_subformula_dropout,
    tokenize_spectrum,
)

# ---------------------------------------------------------------------------
# Locked constants & exact SPECTRA_SCHEMA (matches w13_unified_timstof_pack)
# ---------------------------------------------------------------------------

TARGET_ADDUCTS: tuple[str, ...] = ("[M+Na]+", "[M+K]+", "[M-H2O+H]+")
MERGE204060_ENERGIES: tuple[float, ...] = (20.0, 40.0, 60.0)
MERGE204060_WEIGHTS: tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
ICEBERG_INSTRUMENT: str = "timsTOF"
ICEBERG_MAX_NODES: int = 100
ICEBERG_DAG_ENERGY: float = 35.0
SOURCE_KIND_ALKALI_SIM: str = "iceberg21_timstof_alkali_pg01"

PG02_ADDUCT_SUBFORMULA_DROPOUT: dict[str, float] = {
    "[M+Na]+": 0.46,
    "[M+K]+": 0.54,
    "[M-H2O+H]+": 0.20,
}

DEFAULT_ICEBERG_CKPT: Path = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
L4_CU_PER_HR: float = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr
DEFAULT_CU_CAP: float = 5.0
DEFAULT_PHASE2_CU_BUDGET: float = 5.5
SESSION_OVERHEAD_ALLOWANCE_SEC: int = 900
MIN_SEGMENT_WALL_SEC: int = 300
KILL_GATE_MIN_NA_ACC: float = 0.55
KILL_GATE_MAX_L4_CU: float = 6.0

# Exact Arrow schema matching w13_unified_timstof_pack/{real,sim}_spectra.parquet
SPECTRA_SCHEMA: pa.Schema = pa.schema([
    ("mol_idx", pa.int32()),
    ("ik14", pa.string()),
    ("formula_key", pa.uint64()),
    ("formula_str", pa.string()),
    ("polarity", pa.string()),
    ("adduct", pa.string()),
    ("precursor_mz", pa.float32()),
    ("ce_ev", pa.float32()),
    ("is_stepped_ce", pa.bool_()),
    ("is_e180", pa.bool_()),
    ("is_real_timstof_non_e180", pa.bool_()),
    ("source_kind", pa.string()),
    ("mz", pa.list_(pa.float32())),
    ("inten", pa.list_(pa.float32())),
    ("num_peaks", pa.int16()),
])


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CU Watchdog (starts at script start, hard cap <= 5.0 CU on 1x L4)
# ---------------------------------------------------------------------------


class CUWatchdogExceeded(RuntimeError):
    """Raised when elapsed or projected Colab CU exceeds the configured cap."""


@dataclass
class CUWatchdog:
    """Tracks elapsed and projected Colab compute units from script start."""

    cu_cap: float = DEFAULT_CU_CAP
    cu_per_hr: float = L4_CU_PER_HR
    min_done_for_projection: int = 200
    projection_margin: float = 1.15
    start_monotonic: float = 0.0

    def __post_init__(self) -> None:
        if self.cu_cap <= 0.0:
            raise ValueError(f"cu_cap must be > 0, got {self.cu_cap}")
        if self.cu_per_hr <= 0.0:
            raise ValueError(f"cu_per_hr must be > 0, got {self.cu_per_hr}")
        if self.start_monotonic <= 0.0:
            self.start_monotonic = time.monotonic()

    def elapsed_seconds(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        return max(0.0, t - self.start_monotonic)

    def elapsed_cu(self, now: float | None = None) -> float:
        return (self.elapsed_seconds(now) / 3600.0) * self.cu_per_hr

    def projected_cu(self, done: int, total: int, now: float | None = None) -> float:
        if done <= 0 or total <= 0:
            return self.elapsed_cu(now)
        el = self.elapsed_seconds(now)
        est_total_sec = el * (float(total) / float(done))
        return (est_total_sec / 3600.0) * self.cu_per_hr

    def check(self, done: int, total: int, now: float | None = None) -> dict[str, float]:
        el_s = self.elapsed_seconds(now)
        el_cu = self.elapsed_cu(now)
        proj_cu = self.projected_cu(done, total, now)
        status = {
            "elapsed_seconds": round(el_s, 2),
            "elapsed_cu": round(el_cu, 4),
            "projected_cu": round(proj_cu, 4),
            "cu_cap": float(self.cu_cap),
            "cu_per_hr": float(self.cu_per_hr),
            "done": int(done),
            "total": int(total),
        }
        if el_cu >= self.cu_cap:
            raise CUWatchdogExceeded(
                f"CUWatchdog hard cap exceeded: elapsed_cu={el_cu:.3f} >= cu_cap={self.cu_cap:.3f}"
            )
        if done >= self.min_done_for_projection and proj_cu > self.cu_cap * self.projection_margin:
            raise CUWatchdogExceeded(
                f"CUWatchdog projection exceeded: projected_cu={proj_cu:.3f} > "
                f"{self.projection_margin:.2f}x cap ({self.cu_cap * self.projection_margin:.3f}) "
                f"at {done}/{total}"
            )
        return status


# ---------------------------------------------------------------------------
# Strict dual-key (IK14 + competition_key) anti-leakage guard
# ---------------------------------------------------------------------------


def load_strict_banned_keys(
    *,
    repo_root: Path | None = None,
    banned_keys_file: Path | None = None,
    expected_count: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[set[str], set[str], dict[str, int | str]]:
    """Load banned full competition keys and IK14s, failing loudly if any required file is missing.

    Returns `(banned_full, banned_ik14, stats)` with `stats["casmi_files_read"] == 0`.
    """
    if banned_keys_file is not None:
        p = Path(banned_keys_file)
        if not p.is_file():
            raise FileNotFoundError(f"Required banned-keys file is missing: {p}")
        actual_sha = file_sha256(p)
        if expected_sha256 is not None and actual_sha != str(expected_sha256):
            raise ValueError(
                f"Banned-keys file SHA-256 mismatch for {p}: actual={actual_sha} != expected={expected_sha256}"
            )
        banned_full: set[str] = set()
        banned_ik14: set[str] = set()
        for raw in p.read_text(encoding="utf-8").splitlines():
            tok = raw.strip()
            if not tok or tok.startswith("#"):
                continue
            banned_full.add(tok)
            if len(tok) >= 14:
                banned_ik14.add(tok[:14])
        if not banned_full or not banned_ik14:
            raise ValueError(f"Banned-keys file {p} is empty (0 valid keys)")
        if expected_count is not None and len(banned_full) != int(expected_count):
            raise ValueError(
                f"Banned-keys count mismatch for {p}: actual={len(banned_full)} != expected={int(expected_count)}"
            )
        return banned_full, banned_ik14, {
            "casmi_files_read": 0,
            "banned_full_count": len(banned_full),
            "banned_ik14_count": len(banned_ik14),
            "sha256": actual_sha,
            "source_file": 1,
        }

    root = Path(repo_root) if repo_root is not None else ROOT
    frozen_dir = root / "legacy-pipeline" / "benchmark" / "frozen"
    required_files = [
        frozen_dir / "final_slice_t1.txt",
        frozen_dir / "exclude_keys.txt",
        frozen_dir / "exclude_alias_keys.txt",
    ]
    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Required anti-leakage ban file is missing: {req}")

    from pipeline.evaluation import dev04_cube as DC
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

    cube_dir = DC.resolve_cube_dir()
    if not (cube_dir / "base_candidates.parquet").is_file():
        raise FileNotFoundError(
            f"Required dev04_cube base_candidates.parquet is missing: {cube_dir / 'base_candidates.parquet'}"
        )

    banned_full, stats = collect_banned_keys(repo_root=root)
    if int(stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated: casmi_files_read={stats.get('casmi_files_read')}")
    if not banned_full:
        raise RuntimeError("collect_banned_keys() returned an empty ban set")
    banned_ik14 = {str(k).strip()[:14] for k in banned_full if isinstance(k, str) and len(k.strip()) >= 14}
    out_stats = {k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))}
    out_stats["casmi_files_read"] = 0
    out_stats["banned_full_count"] = len(banned_full)
    out_stats["banned_ik14_count"] = len(banned_ik14)
    return banned_full, banned_ik14, out_stats


def export_dual_ban_file(out_path: Path, *, repo_root: Path | None = None) -> dict[str, int]:
    """Export union of full competition keys + IK14 keys to a plain-text file for safe Colab upload."""
    banned_full, banned_ik14, stats = load_strict_banned_keys(repo_root=repo_root)
    all_tokens = sorted(banned_full | banned_ik14)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(all_tokens) + "\n", encoding="utf-8")
    tmp.replace(p)
    stats["exported_tokens"] = len(all_tokens)
    stats["sha256"] = file_sha256(p)
    return stats


def assert_zero_dual_key_leakage(
    smiles_list: Sequence[str],
    ik14_list: Sequence[str],
    banned_full: set[str],
    banned_ik14: set[str],
    *,
    check_competition_key: bool = True,
) -> dict[str, int]:
    """Verify ZERO overlap on stored IK14, RDKit IK14, and full `competition_key(smiles)`.

    Raises `RuntimeError` immediately on any leak. Never strips stereochemistry from inputs.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    if len(smiles_list) != len(ik14_list):
        raise ValueError(f"smiles_list ({len(smiles_list)}) != ik14_list ({len(ik14_list)})")

    comp_key_fn = None
    if check_competition_key:
        from pipeline.formula_to_isomer import structures as _structures

        comp_key_fn = _structures.competition_key

    ik14_hits = 0
    rdkit_ik14_hits = 0
    comp_key_hits = 0
    checked = 0
    for smi, ik in zip(smiles_list, ik14_list):
        checked += 1
        ik_s = str(ik).strip()[:14]
        if ik_s in banned_ik14 or str(ik).strip() in banned_full:
            ik14_hits += 1
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            rk = MolToInchiKey(mol)
            if rk:
                if rk[:14] in banned_ik14 or rk in banned_full:
                    rdkit_ik14_hits += 1
        if comp_key_fn is not None:
            ck = comp_key_fn(str(smi))
            if ck:
                if ck in banned_full or ck[:14] in banned_ik14:
                    comp_key_hits += 1

    total_leaks = ik14_hits + rdkit_ik14_hits + comp_key_hits
    if total_leaks > 0:
        raise RuntimeError(
            f"ANTI-LEAKAGE VIOLATION: ik14_hits={ik14_hits}, rdkit_ik14_hits={rdkit_ik14_hits}, "
            f"comp_key_hits={comp_key_hits} across {checked} molecules"
        )
    return {
        "checked": checked,
        "ik14_hits": 0,
        "rdkit_ik14_hits": 0,
        "competition_key_hits": 0,
    }


# ---------------------------------------------------------------------------
# Legacy PG-01 real_mix template bank loader (54.3% real e180 timsTOF)
# ---------------------------------------------------------------------------


def load_legacy_pg01_real_mix_templates(
    real_spectra_path: Path,
    *,
    max_per_adduct: int = 8000,
    seed: int = 20261205,
    cfg: SimAugmentConfig = SimAugmentConfig(),
) -> dict[str, RealTemplateBank]:
    """Load legacy PG-01 `real_mix` template banks from `w13_unified_timstof_pack/real_spectra.parquet`.

    Builds:
      - `"global_real_mix"`: stratified sample across all real spectra (~54.3% `e180` timsTOF).
      - Per-adduct banks for `TARGET_ADDUCTS` (`[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`), preserving
        natural `e180` vs non-`e180` mix (and falling back to `"global_real_mix"` if an adduct
        has `< 50` real spectra).
    """
    p = Path(real_spectra_path)
    if not p.is_file():
        raise FileNotFoundError(f"real_spectra.parquet not found: {p}")

    rng = np.random.default_rng(seed)
    tbl = pq.read_table(
        p,
        columns=["adduct", "precursor_mz", "ce_ev", "is_stepped_ce", "is_e180", "mz", "inten"],
    )
    adducts = tbl["adduct"].to_numpy(zero_copy_only=False)
    prec_mzs = tbl["precursor_mz"].to_numpy(zero_copy_only=False)
    ce_evs = tbl["ce_ev"].to_numpy(zero_copy_only=False)
    stepped = tbl["is_stepped_ce"].to_numpy(zero_copy_only=False)
    n_total = len(adducts)

    from pipeline.subformula_ranker.data import flatten_arrow_list_column

    def _extract_indices(indices: np.ndarray) -> RealTemplateBank:
        if len(indices) == 0:
            return RealTemplateBank.default_fallback(seed=seed)
        idx_sorted = np.sort(np.asarray(indices, dtype=np.int64))
        mask = np.zeros(n_total, dtype=np.bool_)
        mask[idx_sorted] = True
        mz_vals, mz_offs = flatten_arrow_list_column(tbl["mz"], keep_mask=mask)
        it_vals, it_offs = flatten_arrow_list_column(tbl["inten"], keep_mask=mask)
        sub_pmz = prec_mzs[idx_sorted]
        sub_ce = ce_evs[idx_sorted]
        sub_stp = stepped[idx_sorted]
        tpls: list[RealSpectrumTemplate] = []
        for k in range(len(idx_sorted)):
            m = mz_vals[mz_offs[k] : mz_offs[k + 1]]
            it = it_vals[it_offs[k] : it_offs[k + 1]]
            if len(m) == 0 or len(it) == 0:
                continue
            tpl = extract_real_template(
                m,
                it,
                float(sub_pmz[k]),
                float(sub_ce[k]),
                bool(sub_stp[k]),
                cfg=cfg,
            )
            tpls.append(tpl)
        if not tpls:
            return RealTemplateBank.default_fallback(seed=seed)
        return RealTemplateBank(tpls)

    banks: dict[str, RealTemplateBank] = {}
    # Global legacy real_mix (~54.3% e180 timsTOF)
    g_n = min(int(max_per_adduct), n_total)
    g_idx = rng.choice(n_total, size=g_n, replace=False) if n_total > g_n else np.arange(n_total)
    banks["global_real_mix"] = _extract_indices(g_idx)

    for ad in TARGET_ADDUCTS:
        mask = adducts == ad
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) < 50:
            banks[ad] = banks["global_real_mix"]
        else:
            k = min(int(max_per_adduct), len(cand_idx))
            sel = rng.choice(cand_idx, size=k, replace=False) if len(cand_idx) > k else cand_idx
            banks[ad] = _extract_indices(sel)
    return banks


def save_template_bank_npz(bank: RealTemplateBank, out_path: Path, *, source_sha256: str = "") -> dict[str, Any]:
    """Serialize a `RealTemplateBank` to a compact pickle-free `.npz` for fast Colab upload."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = len(bank.templates)
    offsets = np.zeros(n + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    prec_ratios = np.empty(n, dtype=np.float32)
    ce_evs = np.empty(n, dtype=np.float32)
    stepped = np.empty(n, dtype=np.bool_)
    cur = 0
    for i, tpl in enumerate(bank.templates):
        arr = np.asarray(tpl.sorted_inten, dtype=np.float32)
        chunks.append(arr)
        cur += len(arr)
        offsets[i + 1] = cur
        prec_ratios[i] = float(tpl.prec_ratio)
        ce_evs[i] = float(tpl.ce_ev)
        stepped[i] = bool(tpl.is_stepped_ce)
    values = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        values=values,
        offsets=offsets,
        prec_ratios=prec_ratios,
        ce_evs=ce_evs,
        is_stepped_ce=stepped,
    )
    tmp.replace(p)
    return {
        "out_path": str(p),
        "n_templates": int(n),
        "bytes": int(p.stat().st_size),
        "sha256": file_sha256(p),
        "source_real_spectra_sha256": str(source_sha256),
    }


def load_template_bank_npz(path: Path) -> RealTemplateBank:
    """Load a pickle-free `RealTemplateBank` `.npz` saved by `save_template_bank_npz`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Template bank NPZ not found: {p}")
    z = np.load(p, allow_pickle=False)
    values = z["values"].astype(np.float32, copy=False)
    offsets = z["offsets"].astype(np.int64, copy=False)
    prec_ratios = z["prec_ratios"].astype(np.float32, copy=False)
    ce_evs = z["ce_evs"].astype(np.float32, copy=False)
    stepped = z["is_stepped_ce"].astype(np.bool_, copy=False)
    tpls: list[RealSpectrumTemplate] = []
    for i in range(len(prec_ratios)):
        tpls.append(
            RealSpectrumTemplate(
                sorted_inten=values[offsets[i] : offsets[i + 1]].copy(),
                prec_ratio=float(prec_ratios[i]),
                ce_ev=float(ce_evs[i]),
                is_stepped_ce=bool(stepped[i]),
            )
        )
    return RealTemplateBank(tpls)


# ---------------------------------------------------------------------------
# ICEBERG 2.1 timsTOF merge204060 simulation engine (CPU / CUDA)
# ---------------------------------------------------------------------------


def _merge204060_from_preds(preds_3e: Sequence[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge 3 ICEBERG energy predictions (20, 40, 60 eV) in 0.01 Da bins matching `merge204060`."""
    parts: list[tuple[np.ndarray, np.ndarray, float]] = []
    for pr, wt in zip(preds_3e, MERGE204060_WEIGHTS):
        mz_m, it_m = merge_rows(pr["rows_mz"], pr["rows_intensity"], UPPER_LIMIT, MERGE_NUM_BINS)
        mz_top, it_top = strongest(mz_m, it_m, STORE_TOP)
        parts.append((mz_top, it_top, float(wt)))
    mz_merged, it_merged = sim_mod.merge_energy_spectra(parts)
    if len(mz_merged) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    mx = float(it_merged.max())
    if np.isfinite(mx) and mx > 0.0:
        it_merged = it_merged / mx
    order = np.argsort(mz_merged, kind="stable")
    return mz_merged[order].astype(np.float32, copy=False), it_merged[order].astype(np.float32, copy=False)


def _simulate_chunk_on_device(
    model: Any,
    device: str,
    smiles_list: Sequence[str],
    adducts: Sequence[str],
    *,
    batch_size: int = 16,
    max_nodes: int = ICEBERG_MAX_NODES,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Simulate `(smiles, adduct)` pairs under ICEBERG 2.1 timsTOF `merge204060` (FP32, autocast off)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    canon_map: dict[str, str | None] = {}
    canon_info: dict[str, dict[str, Any]] = {}
    canon_graph: dict[str, G.BatchedGraph] = {}
    for s in smiles_list:
        if s in canon_map:
            continue
        c = C.simulable_smiles(s)
        canon_map[s] = c
        if c is not None and c not in canon_info:
            inf = C.mol_atom_info(c)
            gr = G.featurize_mol_graph(
                inf, add_hs=model.gen.add_hs, embed_elem_group=model.gen.embed_elem_group
            )
            canon_info[c] = inf
            canon_graph[c] = gr

    unique_canons = sorted(canon_info.keys(), key=lambda c: (canon_info[c]["natoms"], c))
    canon_out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for ad in adducts:
        C.normalize_iceberg_adduct(ad)
        pos = 0
        while pos < len(unique_canons):
            # Size-tiered batching to avoid padding waste & OOM
            c0 = unique_canons[pos]
            nat0 = canon_info[c0]["natoms"]
            bs = max(1, int(batch_size))
            if nat0 > 65:
                bs = max(1, bs // 4)
            elif nat0 > 45:
                bs = max(2, bs // 2)
            chunk = unique_canons[pos : pos + bs]
            pos += len(chunk)

            infos_b = [canon_info[c] for c in chunk]
            graphs_b = [canon_graph[c] for c in chunk]
            adds_b = [ad] * len(chunk)
            insts_b = [ICEBERG_INSTRUMENT] * len(chunk)
            evs_b = [list(MERGE204060_ENERGIES)] * len(chunk)
            try:
                with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
                    grouped = model.predict_multi_energy_shared_dag(
                        infos_b,
                        adds_b,
                        insts_b,
                        evs_b,
                        dag_energy=ICEBERG_DAG_ENERGY,
                        max_nodes=max_nodes,
                        device=dev,
                        root_graphs_cpu=graphs_b,
                    )
                for c, preds_3e in zip(chunk, grouped):
                    canon_out[(c, ad)] = _merge204060_from_preds(preds_3e)
            except Exception:  # noqa: BLE001 - single-SMILES fallback
                if is_cuda:
                    torch.cuda.empty_cache()
                for c in chunk:
                    try:
                        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
                            pr_g = model.predict_multi_energy_shared_dag(
                                [canon_info[c]],
                                [ad],
                                [ICEBERG_INSTRUMENT],
                                [list(MERGE204060_ENERGIES)],
                                dag_energy=ICEBERG_DAG_ENERGY,
                                max_nodes=max_nodes,
                                device=dev,
                                root_graphs_cpu=[canon_graph[c]],
                            )[0]
                        canon_out[(c, ad)] = _merge204060_from_preds(pr_g)
                    except Exception:  # noqa: BLE001
                        if is_cuda:
                            torch.cuda.empty_cache()
                        canon_out[(c, ad)] = (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))

    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for s in smiles_list:
        c = canon_map.get(s)
        for ad in adducts:
            if c is None:
                out[(s, ad)] = (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
            else:
                out[(s, ad)] = canon_out.get((c, ad), (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)))
    return out


_WORKER_MODEL: Any = None


def _init_cpu_sim_worker(ckpt_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    global _WORKER_MODEL
    _WORKER_MODEL = load_checkpoint(ckpt_str, threads=1, device="cpu").eval()


def _run_cpu_sim_worker(args: tuple[list[str], list[str], int, int]) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    smis, adducts, batch_size, max_nodes = args
    return _simulate_chunk_on_device(
        _WORKER_MODEL,
        "cpu",
        smis,
        adducts,
        batch_size=batch_size,
        max_nodes=max_nodes,
    )


def simulate_alkali_batch(
    smiles_list: Sequence[str],
    adducts: Sequence[str] = TARGET_ADDUCTS,
    *,
    checkpoint: Path = DEFAULT_ICEBERG_CKPT,
    device: str = "auto",
    processes: int = 2,
    batch_size: int | None = None,
    max_nodes: int = ICEBERG_MAX_NODES,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Simulate unique `smiles_list x adducts` with ICEBERG 2.1 timsTOF `merge204060`."""
    uniq = list(dict.fromkeys(str(s) for s in smiles_list))
    if not uniq or not adducts:
        return {}
    devs = iceberg_scorer.resolve_devices(device)
    is_gpu = devs[0].startswith("cuda")
    bs = int(batch_size) if batch_size is not None else (32 if is_gpu else 8)

    if is_gpu or int(processes) <= 1 or len(uniq) < 16:
        dev = devs[0]
        if not is_gpu:
            torch.set_num_threads(1)
        model = load_checkpoint(checkpoint, threads=1, device=dev).eval()
        try:
            return _simulate_chunk_on_device(
                model, dev, uniq, list(adducts), batch_size=bs, max_nodes=max_nodes
            )
        finally:
            del model
            if is_gpu:
                torch.cuda.empty_cache()

    n_workers = min(int(processes), max(1, len(uniq) // 8))
    chunk_size = max(8, min(64, math.ceil(len(uniq) / (n_workers * 4))))
    tasks = [
        (uniq[i : i + chunk_size], list(adducts), bs, int(max_nodes))
        for i in range(0, len(uniq), chunk_size)
    ]
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_cpu_sim_worker,
        initargs=(str(checkpoint),),
    ) as ex:
        for part in ex.map(_run_cpu_sim_worker, tasks):
            out.update(part)
    return out


# ---------------------------------------------------------------------------
# Sharded SPECTRA_SCHEMA pack generator (Phase 2 Colab 1x L4 & CPU dry-run)
# ---------------------------------------------------------------------------


def _build_spectra_table_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    """Build an Arrow Table strictly conforming to `SPECTRA_SCHEMA`."""
    if not rows:
        return pa.Table.from_pydict({f.name: [] for f in SPECTRA_SCHEMA}, schema=SPECTRA_SCHEMA)
    cols = {
        "mol_idx": pa.array([int(r["mol_idx"]) for r in rows], type=pa.int32()),
        "ik14": pa.array([str(r["ik14"]) for r in rows], type=pa.string()),
        "formula_key": pa.array([int(r["formula_key"]) for r in rows], type=pa.uint64()),
        "formula_str": pa.array([str(r["formula_str"]) for r in rows], type=pa.string()),
        "polarity": pa.array([str(r["polarity"]) for r in rows], type=pa.string()),
        "adduct": pa.array([str(r["adduct"]) for r in rows], type=pa.string()),
        "precursor_mz": pa.array([np.float32(r["precursor_mz"]) for r in rows], type=pa.float32()),
        "ce_ev": pa.array([np.float32(r["ce_ev"]) for r in rows], type=pa.float32()),
        "is_stepped_ce": pa.array([bool(r["is_stepped_ce"]) for r in rows], type=pa.bool_()),
        "is_e180": pa.array([False] * len(rows), type=pa.bool_()),
        "is_real_timstof_non_e180": pa.array([False] * len(rows), type=pa.bool_()),
        "source_kind": pa.array([str(r["source_kind"]) for r in rows], type=pa.string()),
        "mz": pa.array([np.asarray(r["mz"], dtype=np.float32) for r in rows], type=pa.list_(pa.float32())),
        "inten": pa.array([np.asarray(r["inten"], dtype=np.float32) for r in rows], type=pa.list_(pa.float32())),
        "num_peaks": pa.array([np.int16(len(r["mz"])) for r in rows], type=pa.int16()),
    }
    tbl = pa.table(cols, schema=SPECTRA_SCHEMA)
    assert tbl.schema == SPECTRA_SCHEMA
    return tbl


_PRESELECT_BANNED_FULL: set[str] = set()
_PRESELECT_BANNED_IK14: set[str] = set()


def _init_preselect_worker(banned_full: set[str], banned_ik14: set[str]) -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    global _PRESELECT_BANNED_FULL, _PRESELECT_BANNED_IK14
    _PRESELECT_BANNED_FULL = banned_full
    _PRESELECT_BANNED_IK14 = banned_ik14


def _check_preselect_chunk(
    chunk: list[tuple[int, str, str]],
) -> tuple[list[tuple[int, str]], dict[str, int]]:
    """Worker check for simulability (strip_stereo=False) + dual-key ban skip (never crashes on collisions)."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey
    from pipeline.formula_to_isomer import structures as _structures

    kept: list[tuple[int, str]] = []
    counts = {
        "unsim_w13": 0,
        "unsim_iceberg": 0,
        "skip_ik14": 0,
        "skip_rdkit_ik14": 0,
        "skip_competition_key": 0,
    }
    for row_idx, smi, ik in chunk:
        ik14 = str(ik).strip()[:14]
        if ik14 in _PRESELECT_BANNED_IK14 or str(ik).strip() in _PRESELECT_BANNED_FULL:
            counts["skip_ik14"] += 1
            continue
        if check_simulable_smiles(smi, strip_stereo=False) is None:
            counts["unsim_w13"] += 1
            continue
        if C.simulable_smiles(smi) is None:
            counts["unsim_iceberg"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            counts["unsim_w13"] += 1
            continue
        rk = MolToInchiKey(mol)
        if rk and (rk[:14] in _PRESELECT_BANNED_IK14 or rk in _PRESELECT_BANNED_FULL):
            counts["skip_rdkit_ik14"] += 1
            continue
        ck = _structures.competition_key(smi)
        if not ck:
            counts["unsim_w13"] += 1
            continue
        if ck in _PRESELECT_BANNED_FULL or ck[:14] in _PRESELECT_BANNED_IK14:
            counts["skip_competition_key"] += 1
            continue
        kept.append((row_idx, ck))
    return kept, counts


def preselect_coconut_molecules(
    molecules_parquet: Path,
    banned_full: set[str],
    banned_ik14: set[str],
    *,
    n_molecules: int = 80000,
    seed: int = 20261205,
    processes: int = 2,
    out_parquet: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pre-select `n_molecules` leak-free COCONUT 2.0 molecules locally (skipping any dual-key collision).

    Strictly preserves `strip_stereo=False`, computes `competition_key` for every selected molecule,
    skips any `ik14` / RDKit `ik14` / `competition_key` tautomer collision cleanly without crashing,
    and optionally writes `alkali_dehyd_sim_molecules.parquet`.
    """
    t0 = time.monotonic()
    df = pq.read_table(
        molecules_parquet,
        columns=["mol_idx", "ik14", "smiles", "formula_key", "formula_str", "exact_mass", "in_coconut", "has_stereo_tokens"],
    ).to_pandas()
    df = df[df["in_coconut"] == True].copy()  # noqa: E712
    n_coconut_total = len(df)
    df = df[~df["ik14"].astype(str).str.slice(0, 14).isin(banned_ik14)].copy()
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    totals = {
        "unsim_w13": 0,
        "unsim_iceberg": 0,
        "skip_ik14": 0,
        "skip_rdkit_ik14": 0,
        "skip_competition_key": 0,
    }
    selected_indices: list[int] = []
    selected_cks: list[str] = []

    # Process in bounded batches so we stop as soon as we have `n_molecules`
    batch_sz = max(2000, min(20000, int(n_molecules) + 4000))
    chunk_sz = 1000
    cursor = 0
    smis_all = df["smiles"].astype(str).tolist()
    iks_all = df["ik14"].astype(str).tolist()
    n_avail = len(df)

    if int(processes) <= 1 or n_molecules < 500:
        _init_preselect_worker(banned_full, banned_ik14)
        while len(selected_indices) < int(n_molecules) and cursor < n_avail:
            end = min(n_avail, cursor + chunk_sz)
            chunk = [(i, smis_all[i], iks_all[i]) for i in range(cursor, end)]
            cursor = end
            kept, cnt = _check_preselect_chunk(chunk)
            for k, v in cnt.items():
                totals[k] += v
            for r_i, ck in kept:
                selected_indices.append(r_i)
                selected_cks.append(ck)
                if len(selected_indices) >= int(n_molecules):
                    break
    else:
        with ProcessPoolExecutor(
            max_workers=int(processes),
            initializer=_init_preselect_worker,
            initargs=(banned_full, banned_ik14),
        ) as ex:
            while len(selected_indices) < int(n_molecules) and cursor < n_avail:
                end = min(n_avail, cursor + batch_sz)
                chunks = [
                    [(i, smis_all[i], iks_all[i]) for i in range(c0, min(end, c0 + chunk_sz))]
                    for c0 in range(cursor, end, chunk_sz)
                ]
                cursor = end
                for kept, cnt in ex.map(_check_preselect_chunk, chunks):
                    for k, v in cnt.items():
                        totals[k] += v
                    for r_i, ck in kept:
                        selected_indices.append(r_i)
                        selected_cks.append(ck)
                        if len(selected_indices) >= int(n_molecules):
                            break
                    if len(selected_indices) >= int(n_molecules):
                        break

    sel = df.iloc[selected_indices].copy().reset_index(drop=True)
    sel["competition_key"] = selected_cks
    # Final fast dual-key assertion on selected columns (0 overlaps guaranteed)
    ik_overlap = int(sel["ik14"].astype(str).str.slice(0, 14).isin(banned_ik14).sum())
    ck_overlap = int(
        (sel["competition_key"].astype(str).isin(banned_full) | sel["competition_key"].astype(str).str.slice(0, 14).isin(banned_ik14)).sum()
    )
    if ik_overlap > 0 or ck_overlap > 0:
        raise RuntimeError(f"Preselect final leakage check failed: ik_overlap={ik_overlap}, ck_overlap={ck_overlap}")

    out_meta: dict[str, Any] = {}
    if out_parquet is not None:
        op = Path(out_parquet)
        op.parent.mkdir(parents=True, exist_ok=True)
        cols_save = ["mol_idx", "ik14", "smiles", "formula_key", "formula_str", "exact_mass", "competition_key", "has_stereo_tokens"]
        tmp = op.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pandas(sel[cols_save], preserve_index=False), tmp, compression="zstd")
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        tmp.replace(op)
        out_meta = {
            "out_parquet": str(op),
            "out_bytes": int(op.stat().st_size),
            "out_sha256": file_sha256(op),
        }

    info = {
        "n_coconut_total": int(n_coconut_total),
        "n_scanned": int(cursor),
        "n_selected": int(len(sel)),
        "skipped_counts": totals,
        "stereo_preserved_count": int(sel["has_stereo_tokens"].sum()),
        "stereo_preserved_fraction": round(float(sel["has_stereo_tokens"].mean()) if len(sel) else 0.0, 4),
        "strip_stereo": False,
        "final_ik14_overlap": 0,
        "final_competition_key_overlap": 0,
        "wall_seconds": round(time.monotonic() - t0, 2),
        **out_meta,
    }
    return sel, info


def select_leak_free_coconut_molecules(
    molecules_parquet: Path,
    banned_full: set[str],
    banned_ik14: set[str],
    *,
    n_molecules: int = 80000,
    seed: int = 20261205,
    check_competition_key: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select `n_molecules` leak-free COCONUT 2.0 molecules (`strip_stereo=False`, dual-key verified)."""
    if check_competition_key:
        return preselect_coconut_molecules(
            molecules_parquet,
            banned_full,
            banned_ik14,
            n_molecules=n_molecules,
            seed=seed,
            processes=1,
        )
    df = pq.read_table(
        molecules_parquet,
        columns=["mol_idx", "ik14", "smiles", "formula_key", "formula_str", "exact_mass", "in_coconut", "has_stereo_tokens"],
    ).to_pandas()
    df = df[df["in_coconut"] == True].copy()  # noqa: E712
    n_coconut_total = len(df)
    df = df[~df["ik14"].astype(str).str.slice(0, 14).isin(banned_ik14)].copy()
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    kept_rows: list[int] = []
    for idx, smi in enumerate(df["smiles"].tolist()):
        if check_simulable_smiles(smi, strip_stereo=False) is None:
            continue
        if C.simulable_smiles(smi) is None:
            continue
        kept_rows.append(idx)
        if len(kept_rows) >= int(n_molecules):
            break
    sel = df.iloc[kept_rows].reset_index(drop=True)
    leak_stats = assert_zero_dual_key_leakage(
        sel["smiles"].tolist(),
        sel["ik14"].tolist(),
        banned_full,
        banned_ik14,
        check_competition_key=False,
    )
    return sel, {
        "n_coconut_total": int(n_coconut_total),
        "n_selected": int(len(sel)),
        "strip_stereo": False,
        "leak_check": leak_stats,
    }


def generate_sharded_pack(
    selected_mols: pd.DataFrame,
    out_dir: Path,
    template_banks: Mapping[str, RealTemplateBank],
    *,
    adducts: Sequence[str] = TARGET_ADDUCTS,
    checkpoint: Path = DEFAULT_ICEBERG_CKPT,
    device: str = "auto",
    processes: int = 2,
    batch_size: int | None = None,
    shard_size: int = 2000,
    seed: int = 20261205,
    cu_cap: float = DEFAULT_CU_CAP,
    cu_per_hr: float = L4_CU_PER_HR,
    sim_aug_cfg: SimAugmentConfig = SimAugmentConfig(),
    watchdog: CUWatchdog | None = None,
    verify_pg02_dropout: bool = True,
    max_wall_seconds: float | None = None,
) -> dict[str, Any]:
    """Generate `alkali_dehyd_sim_spectra.parquet` with shard checkpointing, resume, and CUWatchdog."""
    wd = watchdog if watchdog is not None else CUWatchdog(cu_cap=cu_cap, cu_per_hr=cu_per_hr)
    out_path = Path(out_dir)
    if INPUTS.resolve() != OUT.resolve() and out_path.resolve().is_relative_to(INPUTS.resolve()):
        raise PermissionError(f"Refusing to write inside shared read-only INPUTS: {out_path}")
    shards_dir = out_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    n_mols = len(selected_mols)
    n_shards = max(1, math.ceil(n_mols / max(1, int(shard_size))))
    shard_paths: list[Path] = []
    mols_simulated_here = 0
    resumed_shards = 0
    completed_shards = 0
    paused_by_wall_limit = False
    total_empty = 0
    total_nan = 0
    t_sim_start = time.monotonic()

    pg02_cfg = TokenizerConfig()
    pg02_stats: dict[str, list[float]] = {ad: [] for ad in adducts}
    pg02_pre_stats: dict[str, list[float]] = {ad: [] for ad in adducts}

    for sh_idx in range(n_shards):
        lo = sh_idx * int(shard_size)
        hi = min(n_mols, lo + int(shard_size))
        sub = selected_mols.iloc[lo:hi].reset_index(drop=True)
        sh_path = shards_dir / f"shard_{sh_idx:04d}.parquet"
        shard_paths.append(sh_path)

        # Resume check: skip valid completed shard
        if sh_path.is_file():
            try:
                pf = pq.ParquetFile(sh_path)
                if pf.schema_arrow == SPECTRA_SCHEMA and pf.metadata.num_rows > 0:
                    resumed_shards += 1
                    completed_shards += 1
                    continue
            except Exception:  # noqa: BLE001
                sh_path.unlink(missing_ok=True)

        if max_wall_seconds is not None and wd.elapsed_seconds() >= float(max_wall_seconds):
            paused_by_wall_limit = True
            print(
                f"[T25] Pausing cleanly before shard {sh_idx + 1}/{n_shards} at "
                f"{wd.elapsed_seconds():.1f}s >= max_wall_seconds={max_wall_seconds}",
                flush=True,
            )
            break

        wd.check(lo, n_mols)
        smis = sub["smiles"].tolist()
        raw_sims = simulate_alkali_batch(
            smis,
            adducts=adducts,
            checkpoint=checkpoint,
            device=device,
            processes=processes,
            batch_size=batch_size,
        )
        mols_simulated_here += len(smis)

        rng = np.random.default_rng(int(seed) + sh_idx * 10007)
        rows: list[dict[str, Any]] = []
        for row_i in range(len(sub)):
            smi = str(sub.at[row_i, "smiles"])
            mol_idx = int(sub.at[row_i, "mol_idx"])
            ik14 = str(sub.at[row_i, "ik14"])
            fkey = int(sub.at[row_i, "formula_key"])
            fstr = str(sub.at[row_i, "formula_str"])
            exact_mass = float(sub.at[row_i, "exact_mass"])

            for ad in adducts:
                mz_raw, it_raw = raw_sims[(smi, ad)]
                if len(mz_raw) == 0:
                    total_empty += 1
                    continue
                if not (np.all(np.isfinite(mz_raw)) and np.all(np.isfinite(it_raw))):
                    total_nan += 1
                    continue
                prec_mz = exact_mass + float(ADDUCT_MASS_SHIFTS[ad])
                # Use legacy PG-01 real_mix (~54.3% real e180 timsTOF) rather than sparse per-adduct GNPS templates
                bank = template_banks.get("global_real_mix") or template_banks[ad]
                tpl = bank.sample(rng)
                aug_mz, aug_it, aug_ce, aug_stp = augment_sim_with_real_template(
                    mz_raw,
                    it_raw,
                    prec_mz,
                    40.0,
                    True,
                    tpl,
                    rng=rng,
                    cfg=sim_aug_cfg,
                )
                if len(aug_mz) == 0 or not (np.all(np.isfinite(aug_mz)) and np.all(np.isfinite(aug_it))):
                    total_empty += 1
                    continue

                if verify_pg02_dropout and len(pg02_stats[ad]) < 200:
                    tok = tokenize_spectrum(aug_mz, aug_it, prec_mz, fstr, ad, cfg=pg02_cfg)
                    pmask = tok["peak_mask"]
                    if np.any(pmask):
                        inten_p = tok["peak_rel_inten"][pmask]
                        tic = float(inten_p.sum())
                        if tic > 0.0:
                            un_pre = float(inten_p[tok["assigned_flag"][pmask] < 0.5].sum()) / tic
                            pg02_pre_stats[ad].append(un_pre)
                            dp = float(PG02_ADDUCT_SUBFORMULA_DROPOUT.get(ad, 0.20))
                            tok_d = apply_sim_subformula_dropout(tok, drop_prob=dp, rng=rng, inplace=False)
                            un_post = float(inten_p[tok_d["assigned_flag"][pmask] < 0.5].sum()) / tic
                            pg02_stats[ad].append(un_post)

                rows.append({
                    "mol_idx": mol_idx,
                    "ik14": ik14,
                    "formula_key": fkey,
                    "formula_str": fstr,
                    "polarity": "+" if ad.endswith("+") else "-",
                    "adduct": ad,
                    "precursor_mz": prec_mz,
                    "ce_ev": aug_ce,
                    "is_stepped_ce": aug_stp,
                    "source_kind": SOURCE_KIND_ALKALI_SIM,
                    "mz": aug_mz,
                    "inten": aug_it,
                })

        sh_tbl = _build_spectra_table_from_rows(rows)
        tmp_p = sh_path.with_suffix(".parquet.tmp")
        pq.write_table(sh_tbl, tmp_p, compression="zstd")
        with tmp_p.open("rb") as fh:
            os.fsync(fh.fileno())
        tmp_p.replace(sh_path)
        completed_shards += 1
        wd_st = wd.check(hi, n_mols)
        print(
            f"[T25] shard {sh_idx + 1}/{n_shards} ({hi}/{n_mols} mols, {len(rows)} rows) "
            f"elapsed={wd_st['elapsed_seconds']:.1f}s cu={wd_st['elapsed_cu']:.3f} proj={wd_st['projected_cu']:.3f}",
            flush=True,
        )

    sim_wall_sec = max(1e-6, time.monotonic() - t_sim_start)
    all_shards_done = (completed_shards == n_shards) and not paused_by_wall_limit

    # Concatenate all shards into final `alkali_dehyd_sim_spectra.parquet` when all shards are complete
    final_path = out_path / "alkali_dehyd_sim_spectra.parquet"
    total_rows = 0
    adduct_counts: dict[str, int] = {ad: 0 for ad in adducts}
    out_bytes = 0
    out_sha = ""
    if all_shards_done:
        tmp_final = final_path.with_suffix(".parquet.tmp")
        final_schema = SPECTRA_SCHEMA.with_metadata({
            b"already_styled": b"true",
            b"styling_template_bank": b"legacy_pg01_real_mix",
            b"source_kind": SOURCE_KIND_ALKALI_SIM.encode("utf-8"),
            b"pg02_adduct_dropout_json": json.dumps(PG02_ADDUCT_SUBFORMULA_DROPOUT, sort_keys=True).encode("utf-8"),
        })
        with pq.ParquetWriter(tmp_final, final_schema, compression="zstd") as writer:
            for sp in shard_paths:
                tbl = pq.read_table(sp)
                if tbl.schema.remove_metadata() != SPECTRA_SCHEMA:
                    raise RuntimeError(f"Shard schema mismatch in {sp}")
                writer.write_table(tbl.replace_schema_metadata(final_schema.metadata))
                total_rows += tbl.num_rows
                for ad in adducts:
                    adduct_counts[ad] += int(np.sum(tbl["adduct"].to_numpy(zero_copy_only=False) == ad))
        with tmp_final.open("rb") as fh:
            os.fsync(fh.fileno())
        tmp_final.replace(final_path)
        out_bytes = int(final_path.stat().st_size)
        out_sha = file_sha256(final_path)

    mols_per_sec = float(mols_simulated_here) / sim_wall_sec if mols_simulated_here > 0 else 0.0
    spectra_per_sec = float(mols_simulated_here * len(adducts)) / sim_wall_sec if mols_simulated_here > 0 else 0.0

    pg02_summary = {}
    for ad in adducts:
        pre = pg02_pre_stats[ad]
        post = pg02_stats[ad]
        pg02_summary[ad] = {
            "drop_prob": float(PG02_ADDUCT_SUBFORMULA_DROPOUT.get(ad, 0.20)),
            "n_checked": len(post),
            "unassigned_tic_pre_dropout": round(float(np.mean(pre)), 4) if pre else None,
            "unassigned_tic_post_dropout": round(float(np.mean(post)), 4) if post else None,
        }

    return {
        "status": "complete" if all_shards_done else "partial_resume_ready",
        "already_styled": True,
        "styling_template_bank": "legacy_pg01_real_mix",
        "pg02_adduct_subformula_dropout": dict(PG02_ADDUCT_SUBFORMULA_DROPOUT),
        "out_parquet": str(final_path) if all_shards_done else None,
        "out_bytes": out_bytes,
        "out_sha256": out_sha,
        "schema_matches_w13": True,
        "n_molecules_input": int(n_mols),
        "n_molecules_simulated_here": int(mols_simulated_here),
        "resumed_shards": int(resumed_shards),
        "completed_shards": int(completed_shards),
        "n_shards": int(n_shards),
        "paused_by_wall_limit": bool(paused_by_wall_limit),
        "total_rows": int(total_rows),
        "adduct_counts": adduct_counts,
        "empty_count": int(total_empty),
        "nan_count": int(total_nan),
        "sim_wall_seconds": round(sim_wall_sec, 2),
        "mols_per_sec": round(mols_per_sec, 4),
        "spectra_per_sec": round(spectra_per_sec, 4),
        "pg02_dropout_audit": pg02_summary,
        "watchdog_final": wd.check(completed_shards * int(shard_size) if not all_shards_done else n_mols, n_mols),
    }


# ---------------------------------------------------------------------------
# Phase 1 0-CU Kill Gate: dev04 folds 0-4 close-isomer picking accuracy
# ---------------------------------------------------------------------------


def _morgan_fp_bits(smiles: str) -> Any:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return gen.GetFingerprint(mol)


def evaluate_dev04_close_isomer_kill_gate(
    *,
    checkpoint: Path = DEFAULT_ICEBERG_CKPT,
    template_banks: Mapping[str, RealTemplateBank],
    adducts: Sequence[str] = TARGET_ADDUCTS,
    processes: int = 2,
    seed: int = 20261205,
    sim_aug_cfg: SimAugmentConfig = SimAugmentConfig(),
) -> dict[str, Any]:
    """Evaluate exact pairwise close-isomer picking accuracy on real dev04 folds 0-4 spectra.

    Strictly enforces:
      - `DEV_DATASETS` ONLY (`assert_no_casmi`), `fold != "external_check"`, 0 CASMI reads, 0 `sealed_1_3` reads.
      - For every molecule with a real target-adduct spectrum, a truth answer (`is_answer=True`), and
        >= 1 same-formula shortlist rival (`is_answer=False`, `in_shortlist=True`, same `formula_key`),
        selects the hardest same-formula shortlist rival (maximum Morgan r=2 Tanimoto to truth) and
        measures pairwise picking accuracy (`score(truth) > score(rival)`, ties = 0.5) under:
          1. Raw `ICEBERG 2.1 timsTOF (merge204060)` (`hybrid`, `cosine`, `entropy`)
          2. Styled (`PG-01 real_mix` template augmentation)
    """
    from rdkit import DataStructs, RDLogger
    from clean.adducts import norm_adduct
    from pipeline.evaluation.dev04_cube import DEV_DATASETS, assert_no_casmi, resolve_cube_dir

    RDLogger.DisableLog("rdApp.*")
    assert_no_casmi(DEV_DATASETS)

    t0 = time.monotonic()
    cube_dir = resolve_cube_dir()
    mols_df = pq.read_table(
        cube_dir / "molecules.parquet",
        columns=["dataset", "molecule_id", "fold", "adducts_csv"],
    ).to_pandas()
    m04 = mols_df[mols_df["fold"].astype(str) != "external_check"].copy()
    valid_dm = set(zip(m04["dataset"].astype(str), m04["molecule_id"].astype(str)))

    # Load real target-adduct spectra from DEV_DATASETS ONLY (zero CASMI, zero external_check)
    real_specs: dict[tuple[str, str, str], list[tuple[float, np.ndarray, np.ndarray, float]]] = {}
    for ds in DEV_DATASETS:
        assert_no_casmi([ds])
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        if not sp_path.is_file():
            continue
        tbl = pq.read_table(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        )
        for mid, raw_a, pmz, mzs, its in zip(
            tbl["molecule_id"].to_pylist(),
            tbl["adduct"].to_pylist(),
            tbl["precursor_mz"].to_pylist(),
            tbl["ms2_mzs"].to_pylist(),
            tbl["ms2_normalized_intensities"].to_pylist(),
        ):
            mid_s = str(mid)
            if (ds, mid_s) not in valid_dm:
                continue
            ad = norm_adduct(raw_a)
            if ad not in adducts:
                continue
            pk = iceberg_scorer.peaks_of_iceberg(mzs, its, pmz, ad)
            if pk is None:
                continue
            cut, mmz, mw = pk
            real_specs.setdefault((ds, mid_s, ad), []).append((cut, mmz, mw, float(pmz)))

    needed_dm = {(ds, mid) for (ds, mid, _ad) in real_specs.keys()}
    bc = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "smiles", "formula_key", "in_shortlist", "is_answer"],
    ).to_pandas()
    dm_index = pd.MultiIndex.from_arrays([bc["dataset"].astype(str), bc["molecule_id"].astype(str)])
    bc = bc[dm_index.isin(needed_dm)].copy()

    # Build (truth_smiles, hardest_rival_smiles, tanimoto) per (ds, mid, ad)
    pairs: list[dict[str, Any]] = []
    fp_cache: dict[str, Any] = {}

    def _get_fp(s: str) -> Any:
        if s not in fp_cache:
            fp_cache[s] = _morgan_fp_bits(s)
        return fp_cache[s]

    grouped_bc = {k: g for k, g in bc.groupby(["dataset", "molecule_id"], sort=False)}
    for (ds, mid, ad), spec_list in sorted(real_specs.items()):
        g = grouped_bc.get((ds, mid))
        if g is None:
            continue
        ans_rows = g[g["is_answer"] == True]  # noqa: E712
        if ans_rows.empty:
            continue
        truth_row = ans_rows.iloc[0]
        truth_smi = str(truth_row["smiles"])
        truth_fk = int(truth_row["formula_key"])
        if C.simulable_smiles(truth_smi) is None:
            continue
        truth_fp = _get_fp(truth_smi)
        if truth_fp is None:
            continue

        rivals = g[(g["is_answer"] == False) & (g["in_shortlist"] == True) & (g["formula_key"] == truth_fk)]  # noqa: E712
        if rivals.empty:
            continue

        best_rival_smi: str | None = None
        best_tan = -1.0
        for rsmi in rivals["smiles"].astype(str).tolist():
            if rsmi == truth_smi:
                continue
            if C.simulable_smiles(rsmi) is None:
                continue
            rfp = _get_fp(rsmi)
            if rfp is None:
                continue
            tan = float(DataStructs.TanimotoSimilarity(truth_fp, rfp))
            if tan > best_tan:
                best_tan = tan
                best_rival_smi = rsmi

        if best_rival_smi is None:
            continue
        pairs.append({
            "dataset": ds,
            "molecule_id": mid,
            "adduct": ad,
            "truth_smiles": truth_smi,
            "rival_smiles": best_rival_smi,
            "tanimoto": best_tan,
            "n_specs": len(spec_list),
            "specs": spec_list,
        })

    # Simulate unique (smiles, adduct) needed per adduct
    by_adduct_smis: dict[str, list[str]] = {ad: [] for ad in adducts}
    for p in pairs:
        by_adduct_smis[p["adduct"]].append(p["truth_smiles"])
        by_adduct_smis[p["adduct"]].append(p["rival_smiles"])

    t_sim0 = time.monotonic()
    sims_raw: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for ad in adducts:
        uniq_s = list(dict.fromkeys(by_adduct_smis[ad]))
        if uniq_s:
            part = simulate_alkali_batch(
                uniq_s,
                adducts=[ad],
                checkpoint=checkpoint,
                device="cpu",
                processes=processes,
            )
            sims_raw.update(part)
    sim_sec = max(1e-6, time.monotonic() - t_sim0)

    # Score raw and PG-01 styled pairwise picking accuracy
    rng = np.random.default_rng(seed)

    def _score_pair_spec(
        specs: list[tuple[float, np.ndarray, np.ndarray, float]],
        smz: np.ndarray,
        sit: np.ndarray,
        metric: str,
    ) -> float:
        if len(smz) == 0:
            return float("nan")
        smz64 = np.asarray(smz, dtype=np.float64)
        sit64 = np.asarray(sit, dtype=np.float64)
        vals = [
            sim_mod.spectrum_similarity(cut, mmz, mw, smz64, sit64, metric=metric, entropy_weight=0.5)
            for (cut, mmz, mw, _pmz) in specs
        ]
        return float(np.mean(vals)) if vals else float("nan")

    def _summarize(records: list[dict[str, Any]], score_key_t: str, score_key_r: str) -> dict[str, Any]:
        if not records:
            return {"n": 0, "acc": None, "wins": 0, "losses": 0, "ties": 0, "mean_margin": None}
        wins = 0
        losses = 0
        ties = 0
        margins: list[float] = []
        for r in records:
            st = r[score_key_t]
            sr = r[score_key_r]
            if not (np.isfinite(st) and np.isfinite(sr)):
                continue
            margins.append(float(st - sr))
            if st > sr + 1e-12:
                wins += 1
            elif sr > st + 1e-12:
                losses += 1
            else:
                ties += 1
        n_valid = wins + losses + ties
        acc = (wins + 0.5 * ties) / n_valid if n_valid > 0 else None
        return {
            "n": n_valid,
            "acc": round(float(acc), 4) if acc is not None else None,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "mean_margin": round(float(np.mean(margins)), 5) if margins else None,
        }

    eval_rows: list[dict[str, Any]] = []
    n_nan = 0
    n_empty = 0
    for p in pairs:
        ad = p["adduct"]
        tmz, tit = sims_raw[(p["truth_smiles"], ad)]
        rmz, rit = sims_raw[(p["rival_smiles"], ad)]
        if len(tmz) == 0 or len(rmz) == 0:
            n_empty += 1
            continue
        if not (np.all(np.isfinite(tmz)) and np.all(np.isfinite(tit)) and np.all(np.isfinite(rmz)) and np.all(np.isfinite(rit))):
            n_nan += 1
            continue

        # Raw ICEBERG 2.1 timsTOF scores
        raw_t_hyb = _score_pair_spec(p["specs"], tmz, tit, "hybrid")
        raw_r_hyb = _score_pair_spec(p["specs"], rmz, rit, "hybrid")
        raw_t_cos = _score_pair_spec(p["specs"], tmz, tit, "cosine")
        raw_r_cos = _score_pair_spec(p["specs"], rmz, rit, "cosine")
        raw_t_ent = _score_pair_spec(p["specs"], tmz, tit, "entropy")
        raw_r_ent = _score_pair_spec(p["specs"], rmz, rit, "entropy")

        # Styled with legacy PG-01 real_mix (same global_real_mix template bank as generator!)
        bank = template_banks.get("global_real_mix") or template_banks[ad]
        tpl = bank.sample(rng)
        pmz0 = float(p["specs"][0][3])
        stmz, stit, _, _ = augment_sim_with_real_template(tmz, tit, pmz0, 40.0, True, tpl, rng=rng, cfg=sim_aug_cfg)
        srmz, srit, _, _ = augment_sim_with_real_template(rmz, rit, pmz0, 40.0, True, tpl, rng=rng, cfg=sim_aug_cfg)
        sty_t_hyb = _score_pair_spec(p["specs"], stmz, stit, "hybrid")
        sty_r_hyb = _score_pair_spec(p["specs"], srmz, srit, "hybrid")

        eval_rows.append({
            "dataset": p["dataset"],
            "molecule_id": p["molecule_id"],
            "adduct": ad,
            "tanimoto": round(float(p["tanimoto"]), 4),
            "raw_t_hyb": raw_t_hyb,
            "raw_r_hyb": raw_r_hyb,
            "raw_t_cos": raw_t_cos,
            "raw_r_cos": raw_r_cos,
            "raw_t_ent": raw_t_ent,
            "raw_r_ent": raw_r_ent,
            "sty_t_hyb": sty_t_hyb,
            "sty_r_hyb": sty_r_hyb,
        })

    by_adduct: dict[str, Any] = {}
    for ad in adducts:
        sub_all = [r for r in eval_rows if r["adduct"] == ad]
        sub_close = [r for r in sub_all if r["tanimoto"] >= 0.45]
        by_ds = {}
        for ds in DEV_DATASETS:
            ds_r = [r for r in sub_all if r["dataset"] == ds]
            if ds_r:
                by_ds[ds] = {
                    "raw_hybrid": _summarize(ds_r, "raw_t_hyb", "raw_r_hyb"),
                    "styled_hybrid": _summarize(ds_r, "sty_t_hyb", "sty_r_hyb"),
                }
        by_adduct[ad] = {
            "all_hardest_rivals": {
                "raw_hybrid": _summarize(sub_all, "raw_t_hyb", "raw_r_hyb"),
                "raw_cosine": _summarize(sub_all, "raw_t_cos", "raw_r_cos"),
                "raw_entropy": _summarize(sub_all, "raw_t_ent", "raw_r_ent"),
                "styled_hybrid": _summarize(sub_all, "sty_t_hyb", "sty_r_hyb"),
            },
            "close_isomers_tan_ge_045": {
                "raw_hybrid": _summarize(sub_close, "raw_t_hyb", "raw_r_hyb"),
                "styled_hybrid": _summarize(sub_close, "sty_t_hyb", "sty_r_hyb"),
            },
            "by_dataset": by_ds,
            "median_rival_tanimoto": round(float(np.median([r["tanimoto"] for r in sub_all])), 4) if sub_all else None,
        }

    return {
        "strict_dev04_folds_0_4_only": True,
        "external_check_rows": 0,
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "total_pairs_evaluated": len(eval_rows),
        "empty_pairs_skipped": int(n_empty),
        "nan_pairs_skipped": int(n_nan),
        "unique_sim_pairs": int(len(sims_raw)),
        "sim_wall_seconds": round(sim_sec, 2),
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "by_adduct": by_adduct,
    }


def project_l4_cost(
    cpu_mols_per_sec: float,
    *,
    target_mols: int = 80000,
    n_adducts: int = 3,
    l4_speedup_conservative: float = 35.0,
    l4_speedup_expected: float = 50.0,
    l4_spectra_per_sec_measured_ref: float = 55.0,
    cu_per_hr: float = L4_CU_PER_HR,
) -> dict[str, Any]:
    """Project Colab 1x L4 wall time and CU for `target_mols x n_adducts` (`240,000` rows)."""
    total_spectra = int(target_mols) * int(n_adducts)
    cpu_spec_per_sec = float(cpu_mols_per_sec) * float(n_adducts)

    # Reference based on colab_plan_dev04.json (110 single-energy smi/s on L4 -> ~55 shared-DAG 3-energy spec/s)
    l4_spec_s_ref = float(l4_spectra_per_sec_measured_ref)
    l4_hrs_ref = total_spectra / (l4_spec_s_ref * 3600.0)
    l4_cu_ref = l4_hrs_ref * cu_per_hr

    l4_spec_s_cons = max(1e-6, cpu_spec_per_sec * l4_speedup_conservative)
    l4_hrs_cons = total_spectra / (l4_spec_s_cons * 3600.0)
    l4_cu_cons = l4_hrs_cons * cu_per_hr

    l4_spec_s_exp = max(1e-6, cpu_spec_per_sec * l4_speedup_expected)
    l4_hrs_exp = total_spectra / (l4_spec_s_exp * 3600.0)
    l4_cu_exp = l4_hrs_exp * cu_per_hr

    return {
        "target_molecules": int(target_mols),
        "n_adducts": int(n_adducts),
        "target_spectra": int(total_spectra),
        "cu_per_hr": float(cu_per_hr),
        "cpu_mols_per_sec_3adducts": round(float(cpu_mols_per_sec), 4),
        "cpu_spectra_per_sec": round(cpu_spec_per_sec, 4),
        "l4_ref_55_spec_per_sec": {
            "wall_hours": round(l4_hrs_ref, 3),
            "wall_minutes": round(l4_hrs_ref * 60.0, 1),
            "est_cu": round(l4_cu_ref, 3),
        },
        "l4_expected_from_cpu": {
            "speedup_vs_cpu": float(l4_speedup_expected),
            "est_spectra_per_sec": round(l4_spec_s_exp, 2),
            "wall_hours": round(l4_hrs_exp, 3),
            "wall_minutes": round(l4_hrs_exp * 60.0, 1),
            "est_cu": round(l4_cu_exp, 3),
        },
        "l4_conservative_from_cpu": {
            "speedup_vs_cpu": float(l4_speedup_conservative),
            "est_spectra_per_sec": round(l4_spec_s_cons, 2),
            "wall_hours": round(l4_hrs_cons, 3),
            "wall_minutes": round(l4_hrs_cons * 60.0, 1),
            "est_cu": round(l4_cu_cons, 3),
        },
    }


# ---------------------------------------------------------------------------
# Phase 2 Colab 1x L4 launcher (ONLY invoked after coordinator approval!)
# ---------------------------------------------------------------------------


def build_t25_code_tarball(bundle_path: Path, *, root: Path = ROOT) -> Path:
    """Build self-contained Colab code tarball including `pipeline/subformula_ranker`."""
    from pipeline import colab_client as CC

    inc_dirs = tuple(dict.fromkeys((*CC.BUNDLE_INCLUDE_DIRS, "pipeline/subformula_ranker")))
    return CC.build_code_tarball(bundle_path, root=root, include_dirs=inc_dirs)


def read_cumulative_ledger_cu(ledger_path: Path) -> float:
    """Sum per-session CU across `cu_ledger.jsonl`.

    - Skips failed allocations (`allocated_gpu is None` with `spent_cu == 0`).
    - Uses `max(spent_cu, elapsed_s * rate / 3600)` so lagging/rounded `spent_cu` never undercounts.
    - When `spent_cu > 1.5 * (elapsed_s * rate / 3600)` (shared-account multi-VM concurrency where
      account-wide balance delta includes concurrent A100/L4 jobs), attributes this session's own
      `elapsed_s * rate / 3600` (with 1.10x billing margin) so concurrent swarm VMs do not block resume.
    """
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0
    total = 0.0
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        gpu_raw = row.get("allocated_gpu")
        val = row.get("spent_cu")
        spent_val = float(val) if isinstance(val, (int, float)) and np.isfinite(val) and val > 0.0 else 0.0
        if gpu_raw is None and spent_val == 0.0:
            continue
        el_s = row.get("elapsed_s")
        el_val = 0.0
        if isinstance(el_s, (int, float)) and np.isfinite(el_s) and el_s > 0.0:
            gpu = str(gpu_raw or "L4")
            rate = float(APPROX_CU_PER_HR.get(gpu, L4_CU_PER_HR))
            el_val = (float(el_s) / 3600.0) * rate
        if el_val > 0.0 and spent_val > el_val * 1.5:
            total += el_val * 1.10
        else:
            total += max(spent_val, el_val)
    return round(total, 4)


def _pack_local_shards(shards_dir: Path, tar_path: Path) -> int:
    """Pack existing valid local `shard_*.parquet` files into a tar.gz for Colab resume."""
    import tarfile

    shards = sorted(shards_dir.glob("shard_*.parquet"))
    if not shards:
        return 0
    tmp = tar_path.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp, "w:gz") as tf:
        for sp in shards:
            tf.add(sp, arcname=sp.name)
    tmp.replace(tar_path)
    return len(shards)


def _extract_remote_shards(tar_path: Path, shards_dir: Path) -> int:
    """Safely extract downloaded `shards_out.tar.gz` into `shards_dir`."""
    import tarfile

    if not tar_path.is_file():
        return 0
    shards_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name.startswith("shard_") or not name.endswith(".parquet"):
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            dst = shards_dir / name
            tmp = dst.with_suffix(".parquet.tmp")
            tmp.write_bytes(src.read())
            tmp.replace(dst)
            count += 1
    return count


def launch_colab_phase2(
    *,
    session: str,
    out_dir: Path,
    preselected_molecules: Path,
    templates_npz: Path,
    n_molecules: int = 80000,
    shard_size: int = 2000,
    cu_cap: float = DEFAULT_PHASE2_CU_BUDGET,
    max_segment_wall_seconds: int = 2400,
    max_segments: int = 3,
    seed: int = 20261205,
    checkpoint: Path = DEFAULT_ICEBERG_CKPT,
    colab_module: Any = None,
) -> dict[str, Any]:
    """Multi-session Colab `1x L4` Phase 2 launcher with shard download, resume, and `<= 5.5 CU` ledger cap.

    Guarantees:
      1. Fails loudly before allocating any VM if `checkpoint`, `preselected_molecules`, or `templates_npz` is missing.
      2. Sizes each segment dynamically from remaining `cu_ledger.jsonl` budget (`max(spent_cu, elapsed_s*rate/3600)`):
         `seg_wall = min(max_segment_wall_seconds, int((cap - cum_cu) / L4_CU_PER_HR * 3600 - 900))`,
         refusing to launch if `seg_wall < 300` (with 900s overhead allowance for allocation/transfers/rdkit/grace).
      3. Clears stale `generate_report.json` before starting each new segment.
      4. Uploads `code.tar.gz` (explicitly including `pipeline/subformula_ranker/`), `banned_dual_keys.txt`
         (with expected count & SHA-256 checks), compact preselected molecules parquet, templates NPZ, checkpoint,
         and any previously completed local shards for resume.
      5. Installs `rdkit` on Colab if absent.
      6. Inside `with ColabSession(...)`, catches `poll_remote_job` errors and ALWAYS archives & downloads
         completed `out/shards/*`, `generate_report.json`, and (if complete) `alkali_dehyd_sim_spectra.parquet`
         BEFORE `ColabSession.__exit__` runs `colab stop -s <session>` and appends to `cu_ledger.jsonl`.
    """
    if colab_module is None:
        from pipeline import colab_client as CC
    else:
        CC = colab_module

    eff_cap = min(float(cu_cap), DEFAULT_PHASE2_CU_BUDGET)
    wd = CUWatchdog(cu_cap=eff_cap, cu_per_hr=L4_CU_PER_HR)
    for req_p in (checkpoint, preselected_molecules, templates_npz):
        if not Path(req_p).is_file():
            raise FileNotFoundError(f"Required Phase 2 input missing: {req_p}")

    out_dir = Path(out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "cu_ledger.jsonl"

    ban_file = out_dir / "banned_dual_keys.txt"
    ban_stats = export_dual_ban_file(ban_file)
    ban_count = int(ban_stats["exported_tokens"])
    ban_sha = str(ban_stats["sha256"])

    code_tar = build_t25_code_tarball(out_dir / "code.tar.gz", root=ROOT)
    remote_dir = "/content/t25_alkali"

    segment_history: list[dict[str, Any]] = []
    final_status = "incomplete"

    for seg_idx in range(1, int(max_segments) + 1):
        cum_cu = read_cumulative_ledger_cu(ledger_path)
        rem_cu = eff_cap - cum_cu
        seg_wall = min(
            int(max_segment_wall_seconds),
            int((rem_cu / L4_CU_PER_HR) * 3600.0 - float(SESSION_OVERHEAD_ALLOWANCE_SEC)),
        )
        if seg_wall < MIN_SEGMENT_WALL_SEC:
            raise CUWatchdogExceeded(
                f"Persistent CU ledger budget nearly exhausted before segment {seg_idx}: "
                f"cum_cu={cum_cu:.3f}, cap={eff_cap:.3f}, remaining={rem_cu:.3f} CU -> "
                f"computed seg_wall={seg_wall}s < {MIN_SEGMENT_WALL_SEC}s minimum"
            )
        poll_timeout = min(3200, seg_wall + 300)

        # Clear stale generate_report.json before starting a new segment
        rep_path = out_dir / "generate_report.json"
        if rep_path.is_file():
            rep_path.unlink()

        seg_session = f"{session}-s{seg_idx}"
        poll_err: Exception | None = None
        poll_res: dict[str, Any] = {}
        resume_tar = out_dir / f"resume_shards_s{seg_idx}.tar.gz"
        n_uploaded_shards = _pack_local_shards(shards_dir, resume_tar)

        with CC.ColabSession(
            seg_session,
            out_dir,
            gpus=("L4",),
            ledger_path=ledger_path,
            ledger_extra={"task": "w14_t25_iceberg_alkali_pack", "segment": seg_idx, "n_molecules": int(n_molecules)},
        ) as sess:
            cfg = sess.config_path
            CC.exec_python(
                seg_session,
                f"import os; os.makedirs('{remote_dir}', exist_ok=True)",
                cfg,
                remote_timeout=60,
                local_timeout=90,
            )
            CC.upload_file_chunked(seg_session, code_tar, f"{remote_dir}/code.tar.gz", cfg)
            CC.upload_file_chunked(seg_session, ban_file, f"{remote_dir}/banned_dual_keys.txt", cfg)
            CC.upload_file_chunked(seg_session, checkpoint, f"{remote_dir}/iceberg_timstof_inten_best.pt", cfg)
            CC.upload_file_chunked(seg_session, Path(preselected_molecules), f"{remote_dir}/alkali_dehyd_sim_molecules.parquet", cfg)
            CC.upload_file_chunked(seg_session, Path(templates_npz), f"{remote_dir}/pg01_real_mix_templates.npz", cfg)
            if n_uploaded_shards > 0:
                CC.upload_file_chunked(seg_session, resume_tar, f"{remote_dir}/resume_shards.tar.gz", cfg)

            setup_py = (
                "import importlib.util, os, subprocess, sys, tarfile\n"
                f"os.makedirs('{remote_dir}/repo', exist_ok=True)\n"
                f"os.makedirs('{remote_dir}/out/shards', exist_ok=True)\n"
                f"with tarfile.open('{remote_dir}/code.tar.gz', 'r:gz') as tf: tf.extractall('{remote_dir}/repo')\n"
                f"if os.path.isfile('{remote_dir}/resume_shards.tar.gz'):\n"
                f"    with tarfile.open('{remote_dir}/resume_shards.tar.gz', 'r:gz') as tf: tf.extractall('{remote_dir}/out/shards')\n"
                "if importlib.util.find_spec('rdkit') is None:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)\n"
                "print('SETUP_OK', flush=True)\n"
            )
            CC.exec_python(seg_session, setup_py, cfg, remote_timeout=180, local_timeout=210)

            remote_cmd = (
                f"cd {remote_dir}/repo && python3 -u -I pipeline/subformula_ranker/alkali_sim_pack.py "
                f"--mode generate --device cuda:0 "
                f"--preselected-molecules {remote_dir}/alkali_dehyd_sim_molecules.parquet "
                f"--templates-npz {remote_dir}/pg01_real_mix_templates.npz "
                f"--banned-keys-file {remote_dir}/banned_dual_keys.txt "
                f"--expected-banned-count {ban_count} "
                f"--expected-banned-sha256 {ban_sha} "
                f"--checkpoint {remote_dir}/iceberg_timstof_inten_best.pt "
                f"--out-dir {remote_dir}/out "
                f"--n-molecules {int(n_molecules)} --shard-size {int(shard_size)} "
                f"--max-wall-seconds {int(seg_wall)} "
                f"--cu-cap {max(0.25, rem_cu):.2f} --seed {int(seed)}"
            )
            CC.launch_detached_job(seg_session, remote_cmd, cfg, job_prefix=f"{remote_dir}/job")
            try:
                poll_res = CC.poll_remote_job(
                    seg_session,
                    cfg,
                    job_prefix=f"{remote_dir}/job",
                    timeout_seconds=poll_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                poll_err = exc
            finally:
                # ALWAYS archive & rescue completed shards + report BEFORE VM stops
                pack_py = (
                    "import glob, os, tarfile\n"
                    f"shs = sorted(glob.glob('{remote_dir}/out/shards/shard_*.parquet'))\n"
                    "if shs:\n"
                    f"    with tarfile.open('{remote_dir}/shards_out.tar.gz', 'w:gz') as tf:\n"
                    "        for p in shs: tf.add(p, arcname=os.path.basename(p))\n"
                    "print('PACKED_SHARDS', len(shs), flush=True)\n"
                )
                try:
                    CC.exec_python(seg_session, pack_py, cfg, remote_timeout=120, local_timeout=150)
                except Exception:  # noqa: BLE001
                    pass
                shards_dl = out_dir / f"shards_out_s{seg_idx}.tar.gz"
                for rem_p, loc_p in (
                    (f"{remote_dir}/shards_out.tar.gz", shards_dl),
                    (f"{remote_dir}/out/generate_report.json", rep_path),
                    (f"{remote_dir}/out/alkali_dehyd_sim_spectra.parquet", out_dir / "alkali_dehyd_sim_spectra.parquet"),
                ):
                    try:
                        CC.download_file_chunked(seg_session, rem_p, loc_p, cfg)
                    except Exception:  # noqa: BLE001
                        pass
                _extract_remote_shards(shards_dl, shards_dir)

        seg_report_status = "unknown"
        if rep_path.is_file():
            try:
                rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
                seg_report_status = str(rep_data.get("generation", {}).get("status", "unknown"))
            except Exception:  # noqa: BLE001
                seg_report_status = "unreadable"

        n_local_shards_now = len(list(shards_dir.glob("shard_*.parquet")))
        segment_history.append({
            "segment": seg_idx,
            "session": seg_session,
            "seg_wall_seconds": seg_wall,
            "poll_timeout_seconds": poll_timeout,
            "uploaded_shards": n_uploaded_shards,
            "local_shards_after": n_local_shards_now,
            "report_status": seg_report_status,
            "poll_error": str(poll_err) if poll_err is not None else None,
            "poll_result": poll_res,
        })

        if seg_report_status == "complete" and (out_dir / "alkali_dehyd_sim_spectra.parquet").is_file():
            final_status = "complete"
            break
        if seg_report_status == "partial_resume_ready":
            final_status = "partial_resume_ready"
            continue
        if poll_err is not None:
            if n_local_shards_now > n_uploaded_shards:
                final_status = "partial_after_poll_error"
                continue
            raise poll_err

    if final_status != "complete":
        raise RuntimeError(
            f"Phase 2 generation did not complete within {max_segments} segments (status={final_status})"
        )

    return {
        "session": session,
        "status": final_status,
        "out_dir": str(out_dir),
        "ban_stats": ban_stats,
        "segments": segment_history,
        "cumulative_cu_ledger": read_cumulative_ledger_cu(ledger_path),
        "watchdog_final": wd.check(n_molecules, n_molecules),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    wd = CUWatchdog(cu_cap=DEFAULT_CU_CAP, cu_per_hr=L4_CU_PER_HR)
    ap = argparse.ArgumentParser(description="T25 ICEBERG 2.1 timsTOF Alkali & Dehydration Pack")
    ap.add_argument(
        "--mode",
        choices=("dev04-killgate", "preselect", "pilot", "generate", "export-bans", "colab-launch"),
        required=True,
    )
    ap.add_argument("--session", type=str, default="w14-t25-alkali")
    ap.add_argument("--max-cu-budget", type=float, default=DEFAULT_PHASE2_CU_BUDGET)
    ap.add_argument("--max-segments", type=int, default=3)
    ap.add_argument("--molecules-parquet", type=Path, default=DEFAULT_PACK_DIR / "molecules.parquet")
    ap.add_argument("--preselected-molecules", type=Path, default=None)
    ap.add_argument("--real-spectra-parquet", type=Path, default=DEFAULT_PACK_DIR / "real_spectra.parquet")
    ap.add_argument("--templates-npz", type=Path, default=None)
    ap.add_argument("--banned-keys-file", type=Path, default=None)
    ap.add_argument("--expected-banned-count", type=int, default=None)
    ap.add_argument("--expected-banned-sha256", type=str, default=None)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_ICEBERG_CKPT)
    ap.add_argument("--out-dir", type=Path, default=OUT / "w14_t25_iceberg_alkali_pack")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-molecules", type=int, default=1000)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--max-templates-per-adduct", type=int, default=4000)
    ap.add_argument("--skip-competition-key", action="store_true")
    args = ap.parse_args(argv)

    wd = CUWatchdog(cu_cap=float(args.cu_cap), cu_per_hr=L4_CU_PER_HR, start_monotonic=wd.start_monotonic)

    if args.mode == "export-bans":
        out_p = args.out_dir / "banned_dual_keys.txt"
        stats = export_dual_ban_file(out_p)
        print(json.dumps({"out_path": str(out_p), "stats": stats}, indent=2))
        return 0

    if args.mode == "colab-launch":
        presel_p = args.preselected_molecules or (args.out_dir / "alkali_dehyd_sim_molecules.parquet")
        tpl_p = args.templates_npz or (args.out_dir / "pg01_real_mix_templates.npz")
        res = launch_colab_phase2(
            session=str(args.session),
            out_dir=args.out_dir,
            preselected_molecules=presel_p,
            templates_npz=tpl_p,
            n_molecules=int(args.n_molecules),
            shard_size=int(args.shard_size),
            cu_cap=float(args.max_cu_budget),
            max_segment_wall_seconds=int(args.max_wall_seconds) if args.max_wall_seconds else 2400,
            max_segments=int(args.max_segments),
            seed=int(args.seed),
            checkpoint=args.checkpoint,
        )
        out_j = args.out_json or (args.out_dir / "colab_launch_report.json")
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.mode == "preselect":
        banned_full, banned_ik14, ban_stats = load_strict_banned_keys(
            banned_keys_file=args.banned_keys_file,
            expected_count=args.expected_banned_count,
            expected_sha256=args.expected_banned_sha256,
        )
        out_mol_p = args.out_dir / "alkali_dehyd_sim_molecules.parquet"
        _sel, sel_info = preselect_coconut_molecules(
            args.molecules_parquet,
            banned_full,
            banned_ik14,
            n_molecules=int(args.n_molecules),
            seed=int(args.seed),
            processes=int(args.processes),
            out_parquet=out_mol_p,
        )
        banks = load_legacy_pg01_real_mix_templates(
            args.real_spectra_parquet,
            max_per_adduct=int(args.max_templates_per_adduct),
            seed=int(args.seed),
        )
        tpl_info = save_template_bank_npz(
            banks["global_real_mix"],
            args.out_dir / "pg01_real_mix_templates.npz",
            source_sha256=file_sha256(args.real_spectra_parquet),
        )
        manifest = {
            "schema_version": "w14_t25_preselect_manifest/v1",
            "generated_utc": _utc_now(),
            "casmi_files_read": 0,
            "sealed_1_3_read": 0,
            "strip_stereo": False,
            "inputs": {
                "molecules_parquet": str(args.molecules_parquet),
                "molecules_parquet_sha256": file_sha256(args.molecules_parquet),
                "real_spectra_parquet": str(args.real_spectra_parquet),
                "real_spectra_parquet_sha256": file_sha256(args.real_spectra_parquet),
            },
            "ban_stats": ban_stats,
            "preselect": sel_info,
            "templates": tpl_info,
        }
        out_j = args.out_json or (args.out_dir / "preselect_manifest.json")
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0

    if args.templates_npz is not None:
        g_bank = load_template_bank_npz(args.templates_npz)
        banks = {"global_real_mix": g_bank, **{ad: g_bank for ad in TARGET_ADDUCTS}}
    else:
        banks = load_legacy_pg01_real_mix_templates(
            args.real_spectra_parquet,
            max_per_adduct=int(args.max_templates_per_adduct),
            seed=int(args.seed),
        )

    if args.mode == "dev04-killgate":
        report = evaluate_dev04_close_isomer_kill_gate(
            checkpoint=args.checkpoint,
            template_banks=banks,
            processes=int(args.processes),
            seed=int(args.seed),
        )
        out_j = args.out_json or (args.out_dir / "dev04_killgate_report.json")
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    banned_full, banned_ik14, ban_stats = load_strict_banned_keys(
        banned_keys_file=args.banned_keys_file,
        expected_count=args.expected_banned_count,
        expected_sha256=args.expected_banned_sha256,
    )
    if args.preselected_molecules is not None:
        sel = pq.read_table(args.preselected_molecules).to_pandas()
        if int(args.n_molecules) < len(sel):
            sel = sel.iloc[: int(args.n_molecules)].reset_index(drop=True)
        ik_ov = int(sel["ik14"].astype(str).str.slice(0, 14).isin(banned_ik14).sum())
        ck_ov = int(
            (sel["competition_key"].astype(str).isin(banned_full) | sel["competition_key"].astype(str).str.slice(0, 14).isin(banned_ik14)).sum()
        )
        if ik_ov > 0 or ck_ov > 0:
            raise RuntimeError(f"Preselected molecules failed dual-key ban verification: ik_ov={ik_ov}, ck_ov={ck_ov}")
        sel_info = {
            "preselected_parquet": str(args.preselected_molecules),
            "preselected_sha256": file_sha256(args.preselected_molecules),
            "n_selected": int(len(sel)),
            "strip_stereo": False,
            "final_ik14_overlap": 0,
            "final_competition_key_overlap": 0,
        }
    else:
        sel, sel_info = select_leak_free_coconut_molecules(
            args.molecules_parquet,
            banned_full,
            banned_ik14,
            n_molecules=int(args.n_molecules),
            seed=int(args.seed),
            check_competition_key=not bool(args.skip_competition_key),
        )
    gen_info = generate_sharded_pack(
        sel,
        args.out_dir,
        banks,
        checkpoint=args.checkpoint,
        device=str(args.device),
        processes=int(args.processes),
        batch_size=args.batch_size,
        shard_size=int(args.shard_size),
        seed=int(args.seed),
        cu_cap=float(args.cu_cap),
        watchdog=wd,
        max_wall_seconds=args.max_wall_seconds,
    )
    l4_proj = project_l4_cost(gen_info["mols_per_sec"])
    report = {
        "schema_version": "w14_t25_alkali_sim_pack/v1",
        "mode": args.mode,
        "generated_utc": _utc_now(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "strip_stereo": False,
        "already_styled": True,
        "styling_template_bank": "legacy_pg01_real_mix",
        "pg02_adduct_subformula_dropout": dict(PG02_ADDUCT_SUBFORMULA_DROPOUT),
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "ban_stats": ban_stats,
        "selection": sel_info,
        "generation": gen_info,
        "l4_projection": l4_proj,
    }
    out_j = args.out_json or (args.out_dir / f"{args.mode}_report.json")
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
