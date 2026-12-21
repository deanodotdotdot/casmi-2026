"""W1-A v2 Remote Runner: 2-Round Wider Multi-Verifier Exact-Formula Search + Full 0.494 4-Verifier Rerank.

Runs on Colab L4/A100 (`2x T4`-ready) OR local CPU smoke.

Phases:
  0. Native C++20/OpenMP auto-build hook (`fast_chem.native_available()`; fail-safe pure-Python fallback),
     `ReadGuard` enforcement (emitting `v2_remote_read_guard.json`), strict `plan.json` (`contains_answers: false`),
     fail-closed exclusion/hide file checks, and deterministic `run_fingerprint` computation for safe resume.
  1. 2-Round wider exact-formula search (`r0=250`, `parents=32` [top-24 + 8 diverse T<0.75], `round_budget=350`,
     multi-verifier guide `fast_3verif` using frozen `0.494` weights = `ens4 + GLACIER v2 + FLARE v2 + W13-C1 h1_frac=0.25`).
     Stores per-checkpoint raw cosines (`cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B`), checkpoints each
     query atomically with its `run_fingerprint`, clears all per-query caches (`RSS < 5 GB`), and writes
     `search_all_scored.parquet`.
  2. Full `0.494` 4-verifier final rerank on Round 0-2 survivors:
     - Re-computes `ens4` (`combine_checkpoint_cosines(..., mode="zscore_mean")`) over the COMPLETE final
       Round 0-2 pool per query (zero round-by-round drift!).
     - `FLARE v1` (`flare_v1_last.pt`, `adduct_weights="legacy"`)
     - 2-seed `F7-AnaCross` (`anacross_seed1.pt` + `anacross_seed2.pt`, strict 4-way `T < 0.72` relative exclusion)
     - Frozen `0.494` stack (`combiner_v2` + `W13-C1 h1_frac=0.25` + `F7-AnaCross w=0.25`, `stdR == 1.0`, `0%` prior shrinkage)
     - Fail-closed zero-collision parity slice verifying `ens4`, `FLARE v2`, `FLARE v1`, and `W13-C1` against
       shipped production scorers (any NaN, missing row, or tolerance breach fails completion!).
     - Records SHA-256 of every output artifact in `status.json` for local download verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import tarfile
import time
from typing import Any
import uuid

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search.remote_search import PersistentGlacierV2Scorer  # noqa: E402
from pipeline.glacier_search import v2_engine as E  # noqa: E402
from pipeline.tier1_fast.scorer import select_union_75_25  # noqa: E402

ENS4_COL_NAMES: tuple[str, ...] = tuple(name for name, _ in C.ENS4_CKPTS)
ENS4_PARITY_TOL: float = 1e-4
H1_PARITY_TOL: float = 1e-4
W13_H2_PARITY_TOL: float = 1e-3
FLARE_PARITY_TOL: float = 2e-3

WIDTH_PRESETS: dict[str, dict[str, int]] = {
    "default": {"r0_keep": 250, "r1_keep": 350, "r2_keep": 350, "parents_per_round": 32, "parents_top": 24},
    "wide": {"r0_keep": 350, "r1_keep": 500, "r2_keep": 500, "parents_per_round": 48, "parents_top": 36},
    "w2000": {"r0_keep": 400, "r1_keep": 800, "r2_keep": 800, "parents_per_round": 64, "parents_top": 48},
    "ultra": {"r0_keep": 450, "r1_keep": 700, "r2_keep": 700, "parents_per_round": 64, "parents_top": 48},
}
ALLOWED_GUIDE_MODES: tuple[str, ...] = ("fast_3verif", "glacier_h2", "custom")


def resolve_width_config(a: argparse.Namespace) -> dict[str, int]:
    """Resolve effective `(r0_keep, r1_keep, r2_keep, parents_per_round, parents_top)` from preset + explicit flags."""
    preset_name = getattr(a, "width_preset", None) or "default"
    if preset_name not in WIDTH_PRESETS:
        raise ValueError(f"Unknown width_preset {preset_name!r}; expected one of {sorted(WIDTH_PRESETS)}")
    base = dict(WIDTH_PRESETS[preset_name])
    if getattr(a, "r0_keep", None) is not None:
        base["r0_keep"] = int(a.r0_keep)
    elif getattr(a, "r0_budget", None) is not None:
        base["r0_keep"] = int(a.r0_budget)
    if getattr(a, "round_budget", None) is not None:
        base["r1_keep"] = int(a.round_budget)
        base["r2_keep"] = int(a.round_budget)
    if getattr(a, "r1_keep", None) is not None:
        base["r1_keep"] = int(a.r1_keep)
    if getattr(a, "r2_keep", None) is not None:
        base["r2_keep"] = int(a.r2_keep)
    if getattr(a, "parents_per_round", None) is not None:
        base["parents_per_round"] = int(a.parents_per_round)
    if getattr(a, "parents_top", None) is not None:
        base["parents_top"] = int(a.parents_top)
    else:
        base["parents_top"] = min(base["parents_top"], base["parents_per_round"])
    return base

FINGERPRINT_SKIP_DIRS: frozenset[str] = frozenset({"results", "tests", "docs", "__pycache__"})
ALLOWED_RESUME_CODE_OVERRIDE_FILES: frozenset[str] = frozenset(
    {
        "pipeline/glacier_search/v2_remote.py",
        "pipeline/glacier_search/launch_colab_v2.py",
    }
)
REQUIRED_PHASE1_QUERY_COLS: tuple[str, ...] = (
    "query_id",
    "dataset",
    "molecule_id",
    "is_blind_control",
    "key",
    "smiles",
    "formula",
    "formula_key",
    "round_found",
    "operator",
    "parent_key",
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "ens4",
    "w13c1_h1_bce",
    "glacier_v2",
    "flare_v2",
    "w13c1_h2",
    "guide_score",
)
FINITE_PHASE1_SCORE_COLS: tuple[str, ...] = (
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "ens4",
    "w13c1_h1_bce",
    "glacier_v2",
    "flare_v2",
    "w13c1_h2",
    "guide_score",
)


def _collect_production_code_files(code_root: Path) -> list[str]:
    """Return sorted relative paths of ALL production `pipeline/**/*.py` files (excluding results/tests/docs)."""
    pipe_dir = Path(code_root) / "pipeline"
    if not pipe_dir.is_dir():
        return []
    rels: list[str] = []
    for p in sorted(pipe_dir.rglob("*.py")):
        rel_parts = p.relative_to(pipe_dir).parts
        if any(part in FINGERPRINT_SKIP_DIRS for part in rel_parts):
            continue
        rels.append(str(p.relative_to(code_root)))
    return rels


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _rows_identity_sha256(df: pd.DataFrame) -> str:
    """Deterministic SHA-256 over `(query_id, key, smiles)` rows to guard Phase-2 caches against row drift."""
    h = hashlib.sha256()
    if len(df) == 0:
        return h.hexdigest()
    for q, k, s in zip(df["query_id"].astype(int), df["key"].astype(str), df["smiles"].astype(str)):
        h.update(f"{q}\t{k}\t{s}\n".encode("utf-8"))
    return h.hexdigest()


def _collect_pack_file_hashes(pack: Path, *, skip_anacross: bool) -> dict[str, str | None]:
    pack_files: list[str] = [
        "plan.json",
        "queries.parquet",
        "excluded_keys.parquet",
        "seeds_round0.parquet",
        "protected_keys.txt",
    ]
    if pack.is_dir():
        for sp_file in sorted(pack.glob("spectra*.parquet")):
            if sp_file.name not in pack_files:
                pack_files.append(sp_file.name)
        plan_p = pack / "plan.json"
        if plan_p.is_file():
            try:
                pl_obj = json.loads(plan_p.read_text())
                for key_map in ("spectra3_files", "spectra16_files"):
                    mapping = pl_obj.get(key_map)
                    if isinstance(mapping, dict):
                        for rel_f in mapping.values():
                            if rel_f and str(rel_f) not in pack_files:
                                pack_files.append(str(rel_f))
            except Exception:  # noqa: BLE001
                pass
    if not skip_anacross:
        pack_files.extend(["anacross_excluded_ref_keys.parquet", "anacross_hides.parquet"])
    file_hashes: dict[str, str | None] = {}
    for fn in sorted(set(pack_files)):
        p = pack / fn
        file_hashes[fn] = C.sha256_file(p) if p.is_file() else None
    return file_hashes


def phase1_options_dict(
    *,
    rounds: int,
    r0_budget: int,
    parents_per_round: int,
    parents_top: int,
    diversity_tanimoto: float,
    round_budget: int,
    r1_keep: int | None = None,
    r2_keep: int | None = None,
    guide_mode: str,
    guide_w13_weight: float,
    guide_weights: dict[str, float] | None,
    max_products_per_parent: int,
    crossover_parents: int,
    max_crossover_products: int,
    crossover_budget_s: float,
) -> dict[str, Any]:
    return {
        "rounds": int(rounds),
        "r0_budget": int(r0_budget),
        "parents_per_round": int(parents_per_round),
        "parents_top": int(parents_top),
        "diversity_tanimoto": float(diversity_tanimoto),
        "round_budget": int(round_budget),
        "r1_keep": int(r1_keep) if r1_keep is not None else int(round_budget),
        "r2_keep": int(r2_keep) if r2_keep is not None else int(round_budget),
        "guide_mode": str(guide_mode),
        "guide_w13_weight": float(guide_w13_weight),
        "guide_weights": {k: float(v) for k, v in sorted(guide_weights.items())} if guide_weights else None,
        "max_products_per_parent": int(max_products_per_parent),
        "crossover_parents": int(crossover_parents),
        "max_crossover_products": int(max_crossover_products),
        "crossover_budget_s": float(crossover_budget_s),
    }


def compute_phase1_contract_sha256(
    pack: Path,
    *,
    p1_options: dict[str, Any],
    skip_anacross: bool,
    combiner_path: Path | None = None,
    code_root: Path | None = None,
) -> str:
    """Deterministic SHA-256 binding Phase-1 inputs (`pack_files`, `combiner_v2.json`) and ALL Phase-1 options."""
    c_root = Path(code_root) if code_root is not None else ROOT
    comb_p = combiner_path if combiner_path is not None else (c_root / "pipeline/results/combiner_v2/combiner_v2.json")
    payload = {
        "schema": "w16_w1a_v2_phase1_contract/v1",
        "pack_files": _collect_pack_file_hashes(pack, skip_anacross=skip_anacross),
        "combiner_v2_sha256": C.sha256_file(comb_p) if comb_p.is_file() else None,
        "phase1_options": p1_options,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def compute_run_fingerprint(
    pack: Path,
    *,
    rounds: int,
    r0_budget: int,
    parents_per_round: int,
    parents_top: int,
    diversity_tanimoto: float,
    round_budget: int,
    r1_keep: int | None = None,
    r2_keep: int | None = None,
    guide_mode: str,
    guide_w13_weight: float,
    guide_weights: dict[str, float] | None,
    max_products_per_parent: int,
    crossover_parents: int,
    max_crossover_products: int,
    crossover_budget_s: float,
    rerank_top_k: int,
    skip_anacross: bool,
    combiner_path: Path | None = None,
    code_root: Path | None = None,
    code_sha_overrides: dict[str, str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint covering ALL pack/plan files, combiner_v2.json, ALL production
    `pipeline/**/*.py` modules (excluding results/tests/docs), and all CLI options."""
    file_hashes = _collect_pack_file_hashes(pack, skip_anacross=skip_anacross)

    c_root = Path(code_root) if code_root is not None else ROOT
    code_hashes: dict[str, str | None] = {}
    for rel in _collect_production_code_files(c_root):
        p = c_root / rel
        code_hashes[rel] = C.sha256_file(p) if p.is_file() else None
    if code_sha_overrides:
        for rel, sha in code_sha_overrides.items():
            if rel not in ALLOWED_RESUME_CODE_OVERRIDE_FILES:
                raise ValueError(
                    f"Refusing code_sha_overrides for non-whitelisted file {rel!r}; "
                    f"allowed: {sorted(ALLOWED_RESUME_CODE_OVERRIDE_FILES)}"
                )
            valid_sha = _validate_sha256_hex(sha, flag_name=f"code_sha_overrides[{rel!r}]")
            assert valid_sha is not None
            if rel in code_hashes:
                code_hashes[rel] = valid_sha
    comb_p = combiner_path if combiner_path is not None else (c_root / "pipeline/results/combiner_v2/combiner_v2.json")
    code_hashes["pipeline/results/combiner_v2/combiner_v2.json"] = C.sha256_file(comb_p) if comb_p.is_file() else None

    p1_opts = phase1_options_dict(
        rounds=rounds,
        r0_budget=r0_budget,
        parents_per_round=parents_per_round,
        parents_top=parents_top,
        diversity_tanimoto=diversity_tanimoto,
        round_budget=round_budget,
        r1_keep=r1_keep,
        r2_keep=r2_keep,
        guide_mode=guide_mode,
        guide_w13_weight=guide_w13_weight,
        guide_weights=guide_weights,
        max_products_per_parent=max_products_per_parent,
        crossover_parents=crossover_parents,
        max_crossover_products=max_crossover_products,
        crossover_budget_s=crossover_budget_s,
    )
    payload = {
        "schema": "w16_w1a_v2_run_fingerprint/v3",
        "pack_files": file_hashes,
        "code_files": code_hashes,
        "options": {
            **p1_opts,
            "rerank_top_k": int(rerank_top_k),
            "skip_anacross": bool(skip_anacross),
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_sha256_hex(val: str | None, *, flag_name: str = "--resume-phase1-fingerprint") -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", s):
        raise ValueError(f"{flag_name} must be a 64-char hex SHA-256 string, got {val!r}")
    return s


def _meta_matches(
    meta_path: Path,
    expected_fp: str,
    expected_rows_sha: str | None = None,
    *,
    accepted_fps: frozenset[str] | set[str] | None = None,
) -> bool:
    if not meta_path.is_file():
        return False
    try:
        m = json.loads(meta_path.read_text())
    except Exception:  # noqa: BLE001
        return False
    valid_fps = accepted_fps if accepted_fps is not None else {expected_fp}
    if m.get("run_fingerprint") not in valid_fps:
        return False
    if expected_rows_sha is not None and m.get("rows_sha256") != expected_rows_sha:
        return False
    return True


def validate_resumed_query_checkpoint(
    pq_path: Path,
    meta_path: Path,
    *,
    expected_qid: int,
    expected_dataset: str | None = None,
    expected_molecule_id: str | None = None,
    accepted_fps: frozenset[str] | set[str],
    manifest_files: dict[str, Any] | None = None,
    strict_manifest: bool = False,
) -> pd.DataFrame:
    """Fail-closed validation & load of a resumed Phase-1 `q_<id>.parquet` + `.meta.json` checkpoint."""
    if not pq_path.is_file() or not meta_path.is_file():
        raise RuntimeError(f"Missing resumed checkpoint files: {pq_path} / {meta_path}")

    rel_pq = f"queries/{pq_path.name}"
    rel_meta = f"queries/{meta_path.name}"
    ent_pq: dict[str, Any] | None = None
    ent_meta: dict[str, Any] | None = None
    if manifest_files is not None:
        ent_pq = manifest_files.get(rel_pq)
        ent_meta = manifest_files.get(rel_meta)
        if strict_manifest and (ent_pq is None or ent_meta is None):
            raise RuntimeError(f"Fail-closed: {rel_pq} or {rel_meta} missing from verified resume_manifest.json")
        if ent_pq is not None:
            got_pq_sha = C.sha256_file(pq_path)
            got_pq_sz = int(pq_path.stat().st_size)
            exp_pq_sz = ent_pq.get("bytes")
            if got_pq_sha != ent_pq.get("sha256") or type(exp_pq_sz) is not int or got_pq_sz != exp_pq_sz:
                raise RuntimeError(
                    f"Fail-closed: {rel_pq} checksum/size mismatch (got sha={got_pq_sha[:12]} bytes={got_pq_sz}, "
                    f"expected sha={str(ent_pq.get('sha256'))[:12]} bytes={exp_pq_sz!r})"
                )
        if ent_meta is not None:
            got_m_sha = C.sha256_file(meta_path)
            got_m_sz = int(meta_path.stat().st_size)
            exp_m_sz = ent_meta.get("bytes")
            if got_m_sha != ent_meta.get("sha256") or type(exp_m_sz) is not int or got_m_sz != exp_m_sz:
                raise RuntimeError(
                    f"Fail-closed: {rel_meta} checksum/size mismatch (got sha={got_m_sha[:12]} bytes={got_m_sz}, "
                    f"expected sha={str(ent_meta.get('sha256'))[:12]} bytes={exp_m_sz!r})"
                )

    try:
        meta = json.loads(meta_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Fail-closed: unreadable checkpoint metadata {meta_path}: {exc}") from exc

    if meta.get("run_fingerprint") not in accepted_fps:
        raise RuntimeError(
            f"Fail-closed: {meta_path.name} run_fingerprint={meta.get('run_fingerprint')!r} not in accepted set"
        )
    raw_mq = meta.get("query_id")
    if type(raw_mq) is not int or raw_mq != int(expected_qid):
        raise RuntimeError(
            f"Fail-closed: {meta_path.name} exact-int query_id={raw_mq!r} ({type(raw_mq).__name__}) != expected {expected_qid}"
        )
    raw_nr = meta.get("n_rows")
    if type(raw_nr) is not int or raw_nr < 0:
        raise RuntimeError(
            f"Fail-closed: {meta_path.name} missing/non-int n_rows={raw_nr!r} ({type(raw_nr).__name__})"
        )
    meta_n_rows = raw_nr
    if meta.get("parquet_sha256") and C.sha256_file(pq_path) != str(meta["parquet_sha256"]):
        raise RuntimeError(f"Fail-closed: {pq_path.name} SHA-256 does not match meta['parquet_sha256']")

    df = pd.read_parquet(pq_path)
    missing_cols = [c for c in REQUIRED_PHASE1_QUERY_COLS if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"Fail-closed: {pq_path.name} missing required Phase-1 columns: {missing_cols}")
    if len(df) != meta_n_rows:
        raise RuntimeError(f"Fail-closed: {pq_path.name} has {len(df)} rows != meta['n_rows']={meta_n_rows}")
    if ent_pq is not None:
        eq_id = ent_pq.get("query_id")
        eq_nr = ent_pq.get("n_rows")
        if type(eq_id) is not int or eq_id != int(expected_qid) or type(eq_nr) is not int or eq_nr != len(df):
            raise RuntimeError(f"Fail-closed: {pq_path.name} does not match manifest exact-int query_id/n_rows")

    # Strict column dtype checks BEFORE any value comparison or numeric conversion (rejects float/string query_id, etc.)
    for icol in ("query_id", "round_found"):
        dt = df[icol].dtype
        if not pd.api.types.is_integer_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            raise RuntimeError(f"Fail-closed: {pq_path.name} column {icol!r} must be integer dtype, got {dt}")
    if not pd.api.types.is_bool_dtype(df["is_blind_control"].dtype):
        raise RuntimeError(
            f"Fail-closed: {pq_path.name} column 'is_blind_control' must be bool dtype, got {df['is_blind_control'].dtype}"
        )
    fk_dt = df["formula_key"].dtype
    if pd.api.types.is_bool_dtype(fk_dt) or not (
        pd.api.types.is_integer_dtype(fk_dt) or pd.api.types.is_string_dtype(fk_dt) or pd.api.types.is_object_dtype(fk_dt)
    ):
        raise RuntimeError(f"Fail-closed: {pq_path.name} column 'formula_key' must be integer or string dtype, got {fk_dt}")
    for scol in ("dataset", "molecule_id", "key", "smiles", "formula", "operator", "parent_key"):
        dt = df[scol].dtype
        if not (pd.api.types.is_string_dtype(dt) or pd.api.types.is_object_dtype(dt)):
            raise RuntimeError(f"Fail-closed: {pq_path.name} column {scol!r} must be string dtype, got {dt}")
    for fcol in FINITE_PHASE1_SCORE_COLS:
        dt = df[fcol].dtype
        if not pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            raise RuntimeError(f"Fail-closed: {pq_path.name} score column {fcol!r} must be numeric dtype, got {dt}")

    if len(df) > 0:
        if df["query_id"].isna().any():
            raise RuntimeError(f"Fail-closed: {pq_path.name} contains null query_id values")
        qids_col = df["query_id"].to_numpy()
        if not np.all(qids_col == int(expected_qid)):
            bad_qids = sorted(set(int(x) for x in qids_col[qids_col != int(expected_qid)][:5]))
            raise RuntimeError(
                f"Fail-closed: {pq_path.name} contains wrong query_id values {bad_qids} (expected {expected_qid})"
            )
        if expected_dataset is not None:
            if df["dataset"].isna().any() or not all(isinstance(v, str) and v == str(expected_dataset) for v in df["dataset"]):
                raise RuntimeError(f"Fail-closed: {pq_path.name} dataset column does not match {expected_dataset!r}")
        if expected_molecule_id is not None:
            if df["molecule_id"].isna().any() or not all(
                isinstance(v, str) and v == str(expected_molecule_id) for v in df["molecule_id"]
            ):
                raise RuntimeError(f"Fail-closed: {pq_path.name} molecule_id column does not match {expected_molecule_id!r}")
        if df["smiles"].isna().any() or df["key"].isna().any():
            raise RuntimeError(f"Fail-closed: {pq_path.name} contains null smiles or key")
        for col in FINITE_PHASE1_SCORE_COLS:
            arr = df[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                n_bad = int((~np.isfinite(arr)).sum())
                raise RuntimeError(f"Fail-closed: {pq_path.name} has {n_bad} non-finite values in score column {col!r}")
    return df


def build_resume_manifest(
    resume_dir: Path,
    pack: Path,
    *,
    resume_phase1_fingerprint: str,
    p1_options: dict[str, Any],
    fingerprint_kwargs: dict[str, Any],
    code_sha_overrides: dict[str, str],
    combiner_path: Path | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    """Build & cryptographically verify a `resume_manifest.json` binding every saved Phase-1 query file and contract."""
    rp1_fp = _validate_sha256_hex(resume_phase1_fingerprint)
    if not rp1_fp:
        raise ValueError("resume_phase1_fingerprint is required to build a resume manifest")
    if not code_sha_overrides:
        raise ValueError("code_sha_overrides must be non-empty when building a cross-commit resume manifest")
    for rel, sha in code_sha_overrides.items():
        if rel not in ALLOWED_RESUME_CODE_OVERRIDE_FILES:
            raise ValueError(f"Disallowed code override {rel!r}")
        _validate_sha256_hex(sha, flag_name=f"code_sha_overrides[{rel!r}]")

    # Cryptographically prove that current pack + combiner + all non-whitelisted production code + all CLI options
    # reproduce the exact historical fingerprint when ONLY the whitelisted orchestration files are substituted!
    recomputed_fp = compute_run_fingerprint(
        pack,
        **fingerprint_kwargs,
        combiner_path=combiner_path,
        code_root=code_root,
        code_sha_overrides=code_sha_overrides,
    )
    if recomputed_fp != rp1_fp:
        raise RuntimeError(
            f"Fail-closed Phase-1 resume contract mismatch: recomputed historical fingerprint {recomputed_fp} "
            f"!= --resume-phase1-fingerprint {rp1_fp} (pack, models, non-whitelisted code, or Phase-1 options differ!)"
        )

    p1_contract_sha = compute_phase1_contract_sha256(
        pack,
        p1_options=p1_options,
        skip_anacross=bool(fingerprint_kwargs["skip_anacross"]),
        combiner_path=combiner_path,
        code_root=code_root,
    )

    q_res_dir = Path(resume_dir) / "queries"
    if not q_res_dir.is_dir():
        raise FileNotFoundError(f"Missing queries/ directory in {resume_dir}")
    queries_df = pd.read_parquet(Path(pack) / "queries.parquet")
    q_info = {
        int(r.query_id): (str(r.dataset), str(r.molecule_id))
        for r in queries_df.itertuples(index=False)
    }

    files: dict[str, Any] = {}
    pqs = sorted(q_res_dir.glob("q_*.parquet"))
    if not pqs:
        raise RuntimeError(f"No q_*.parquet files found in {q_res_dir}")
    for pq_p in pqs:
        m_qid = re.fullmatch(r"q_(\d+)\.parquet", pq_p.name)
        if not m_qid:
            raise RuntimeError(f"Unexpected filename in resume queries dir: {pq_p.name}")
        qid = int(m_qid.group(1))
        if qid not in q_info:
            raise RuntimeError(f"Resumed query_id={qid} ({pq_p.name}) not present in pack queries.parquet")
        meta_p = pq_p.with_suffix(".meta.json")
        ds_exp, mid_exp = q_info[qid]
        df = validate_resumed_query_checkpoint(
            pq_p,
            meta_p,
            expected_qid=qid,
            expected_dataset=ds_exp,
            expected_molecule_id=mid_exp,
            accepted_fps={rp1_fp},
        )
        files[f"queries/{pq_p.name}"] = {
            "sha256": C.sha256_file(pq_p),
            "bytes": int(pq_p.stat().st_size),
            "query_id": qid,
            "n_rows": int(len(df)),
        }
        files[f"queries/{meta_p.name}"] = {
            "sha256": C.sha256_file(meta_p),
            "bytes": int(meta_p.stat().st_size),
            "query_id": qid,
            "n_rows": int(len(df)),
            "run_fingerprint": rp1_fp,
        }

    return {
        "schema": "w16_w1a_v2_resume_manifest/v1",
        "resume_phase1_fingerprint": rp1_fp,
        "phase1_contract_sha256": p1_contract_sha,
        "phase1_options": p1_options,
        "code_sha_overrides": dict(sorted(code_sha_overrides.items())),
        "n_queries": len(pqs),
        "n_total_rows": int(sum(v["n_rows"] for k, v in files.items() if k.endswith(".parquet"))),
        "files": files,
    }


def verify_resume_manifest(
    manifest_path: Path,
    *,
    pack: Path,
    expected_resume_fp: str,
    expected_p1_options: dict[str, Any],
    expected_p1_contract_sha: str,
    fingerprint_kwargs: dict[str, Any],
    combiner_path: Path | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of `resume_manifest.json` before permitting `--resume-phase1-fingerprint`."""
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Fail-closed: --resume-phase1-fingerprint requires a verified resume manifest at {manifest_path}"
        )
    try:
        man = json.loads(manifest_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Fail-closed: unreadable resume manifest {manifest_path}: {exc}") from exc
    if man.get("schema") != "w16_w1a_v2_resume_manifest/v1":
        raise RuntimeError(f"Fail-closed: invalid resume manifest schema {man.get('schema')!r}")
    if man.get("resume_phase1_fingerprint") != expected_resume_fp:
        raise RuntimeError(
            f"Fail-closed: resume manifest fingerprint {man.get('resume_phase1_fingerprint')!r} != {expected_resume_fp!r}"
        )
    if man.get("phase1_options") != expected_p1_options:
        raise RuntimeError(
            f"Fail-closed: Phase-1 options mismatch between manifest and current run! "
            f"manifest={man.get('phase1_options')} vs current={expected_p1_options}"
        )
    if man.get("phase1_contract_sha256") != expected_p1_contract_sha:
        raise RuntimeError(
            f"Fail-closed: phase1_contract_sha256 mismatch "
            f"(manifest={man.get('phase1_contract_sha256')} vs current={expected_p1_contract_sha})"
        )
    overrides = man.get("code_sha_overrides")
    if not isinstance(overrides, dict) or not overrides:
        raise RuntimeError("Fail-closed: resume manifest missing non-empty code_sha_overrides")
    recomputed_fp = compute_run_fingerprint(
        pack,
        **fingerprint_kwargs,
        combiner_path=combiner_path,
        code_root=code_root,
        code_sha_overrides=overrides,
    )
    if recomputed_fp != expected_resume_fp:
        raise RuntimeError(
            f"Fail-closed: recomputed historical fingerprint {recomputed_fp} != {expected_resume_fp} "
            "(pack, models, non-whitelisted code, or CLI options do not match!)"
        )
    files = man.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("Fail-closed: resume manifest contains no verified files")
    return man


def _write_partial_snapshot(out_dir: Path, partial_tgz: Path | None, *, label: str) -> Path | None:
    """Atomically write an `out_partial.tgz` snapshot of `out_dir` (excluding `*.tmp`) so completed phases are never lost."""
    if partial_tgz is None:
        return None
    dst = Path(partial_tgz)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    t0 = time.perf_counter()

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if ti.name.endswith(".tmp") else ti

    try:
        with tarfile.open(tmp, "w:gz") as tf:
            tf.add(out_dir, arcname=out_dir.name, filter=_filter)
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        raise
    mb = dst.stat().st_size / (1024.0 * 1024.0)
    C.log(f"[Snapshot] wrote {dst} ({mb:.1f} MB) after {label} ({time.perf_counter() - t0:.1f}s)")
    return dst


def _write_meta(meta_path: Path, run_fp: str, extra: dict[str, Any] | None = None) -> None:
    obj: dict[str, Any] = {"run_fingerprint": run_fp}
    if extra:
        obj.update(extra)
    E.atomic_dump_json(meta_path, obj)


def _verify_inputs(pack: Path, inputs_dir: Path, rg: E.ReadGuard, *, skip_anacross: bool = False) -> dict[str, Any]:
    plan = json.loads(rg.check(pack / "plan.json", kind="pack_plan").read_text())
    if plan.get("contains_answers") is not False:
        raise RuntimeError("Refusing pack without contains_answers: false")
    for item in plan.get("file_table", []):
        rel = str(item["rel"])
        if skip_anacross and (rel.startswith("orth_anacross/") or rel.startswith("isomer_rank/reference/")):
            continue
        p = rg.check(inputs_dir / rel, kind="model_or_ref")
        if not p.is_file():
            raise FileNotFoundError(f"Missing model/reference file: {p}")
        if int(p.stat().st_size) != int(item["bytes"]):
            raise RuntimeError(f"Size mismatch for {p}: got {p.stat().st_size}, expected {item['bytes']}")
        if item.get("sha256") and C.sha256_file(p) != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {p}")
    return plan


def _empty_phase1_query_df() -> pd.DataFrame:
    """Construct an empty 0-row Phase-1 query DataFrame with explicit typed columns so parquet round-trips cleanly."""
    return pd.DataFrame(
        {
            "query_id": pd.Series([], dtype="int64"),
            "dataset": pd.Series([], dtype="string"),
            "molecule_id": pd.Series([], dtype="string"),
            "is_blind_control": pd.Series([], dtype="bool"),
            "key": pd.Series([], dtype="string"),
            "smiles": pd.Series([], dtype="string"),
            "formula": pd.Series([], dtype="string"),
            "formula_key": pd.Series([], dtype="int64"),
            "round_found": pd.Series([], dtype="int64"),
            "operator": pd.Series([], dtype="string"),
            "parent_key": pd.Series([], dtype="string"),
            **{c: pd.Series([], dtype="float64") for c in ENS4_COL_NAMES},
            "ens4": pd.Series([], dtype="float64"),
            "w13c1_h1_bce": pd.Series([], dtype="float64"),
            "glacier_v2": pd.Series([], dtype="float64"),
            "flare_v2": pd.Series([], dtype="float64"),
            "w13c1_h2": pd.Series([], dtype="float64"),
            "guide_score": pd.Series([], dtype="float64"),
        }
    )


def run_one_query_v2(
    q_row: dict[str, Any],
    seeds_df: pd.DataFrame,
    excluded_keys: set[str],
    protected_keys: set[str],
    specs16: list[dict[str, Any]],
    tier1_engine: E.V2Tier1Engine,
    glacier_scorer: PersistentGlacierV2Scorer,
    flare_v2_scorer: E.PersistentFlareScorer,
    w13_scorer: Any,
    *,
    combiner_v2_cfg: dict[str, Any],
    n_rounds: int = 2,
    r0_budget: int = 250,
    parents_per_round: int = 32,
    parents_top: int = 24,
    diversity_tanimoto: float = 0.75,
    round_budget: int = 350,
    round_budgets: dict[int, int] | None = None,
    guide_mode: str = "fast_3verif",
    guide_w13_weight: float = 0.015,
    guide_custom_weights: dict[str, float] | None = None,
    max_products_per_parent: int = 300,
    crossover_parents: int = 28,
    max_crossover_products: int = 300,
    crossover_budget_s: float = 0.30,
    q_progress_tag: str = "",
    mp_pool: E.PreCudaSpawnPool | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run Round 0..`n_rounds` multi-verifier search for ONE query and return `(df, timings)`."""
    from pipeline.isomer_rank import scorers

    qid = int(q_row["query_id"])
    ds = str(q_row["dataset"])
    mid = str(q_row["molecule_id"])
    is_blind = bool(q_row["is_blind_control"])
    qkey = f"{ds}:{mid}"

    timings: dict[str, float] = {
        "tier1_mutate_s": 0.0,
        "tier1_xover_s": 0.0,
        "tier1_score_s": 0.0,
        "tier1_ck_s": 0.0,
        "glacier_v2_s": 0.0,
        "flare_v2_s": 0.0,
        "w13c1_s": 0.0,
    }
    cols = [
        "query_id",
        "dataset",
        "molecule_id",
        "is_blind_control",
        "key",
        "smiles",
        "formula",
        "formula_key",
        "round_found",
        "operator",
        "parent_key",
        *ENS4_COL_NAMES,
        "ens4",
        "w13c1_h1_bce",
        "glacier_v2",
        "flare_v2",
        "w13c1_h2",
        "guide_score",
    ]
    if len(seeds_df) == 0:
        return _empty_phase1_query_df(), timings

    pool_records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_smiles: set[str] = set()

    def _score_tier2_and_append(
        sel_cands: list[tuple[str, str, str, int, str, str]],
        sel_e: np.ndarray,
        sel_e_parts: list[np.ndarray],
        sel_h1: np.ndarray,
        round_idx: int,
    ) -> int:
        if not sel_cands:
            return 0
        sel_smis = [c[0] for c in sel_cands]

        t_gl = time.perf_counter()
        with E.glacier_mp_featurize_context(mp_pool, log=C.log):
            gl_vals = glacier_scorer.score_query(qkey, sel_smis)
        timings["glacier_v2_s"] += time.perf_counter() - t_gl

        t_f2 = time.perf_counter()
        f2_vals = flare_v2_scorer.score_query(qkey, sel_smis)
        timings["flare_v2_s"] += time.perf_counter() - t_f2

        t_w13 = time.perf_counter()
        if specs16:
            E.prepopulate_w13c1_cache(w13_scorer, sel_smis, mp_pool, log=C.log)
            w13_out = w13_scorer.score_shortlist(
                mol_short=np.zeros(len(sel_smis), dtype=np.int64),
                smiles_short=sel_smis,
                mol_spectra={0: specs16},
                n_mol=1,
                per_candidate_formula=True,
                infer_missing_adduct=True,
            )
            h2_vals = np.asarray(w13_out["h2"], dtype=np.float64)
        else:
            h2_vals = np.full(len(sel_smis), np.nan, dtype=np.float64)
        timings["w13c1_s"] += time.perf_counter() - t_w13

        for j, (smi, ck, form, fk, op, pkey) in enumerate(sel_cands):
            seen_keys.add(ck)
            seen_smiles.add(smi)
            rec: dict[str, Any] = {
                "query_id": qid,
                "dataset": ds,
                "molecule_id": mid,
                "is_blind_control": is_blind,
                "key": ck,
                "smiles": smi,
                "formula": form,
                "formula_key": int(fk),
                "round_found": int(round_idx),
                "operator": op,
                "parent_key": pkey,
                "ens4": float(sel_e[j]) if np.isfinite(sel_e[j]) else np.nan,
                "w13c1_h1_bce": float(sel_h1[j]) if np.isfinite(sel_h1[j]) else np.nan,
                "glacier_v2": float(gl_vals[j]) if np.isfinite(gl_vals[j]) else np.nan,
                "flare_v2": float(f2_vals[j]) if np.isfinite(f2_vals[j]) else np.nan,
                "w13c1_h2": float(h2_vals[j]) if np.isfinite(h2_vals[j]) else np.nan,
                "guide_score": np.nan,
            }
            for k_idx, col_nm in enumerate(ENS4_COL_NAMES):
                v = float(sel_e_parts[k_idx][j])
                rec[col_nm] = v if np.isfinite(v) else np.nan
            pool_records.append(rec)
        return len(sel_cands)

    def _pool_ens4_recalibrated() -> np.ndarray:
        n_p = len(pool_records)
        if n_p == 0:
            return np.zeros(0, dtype=np.float64)
        parts = [np.array([rec[c] for rec in pool_records], dtype=np.float64) for c in ENS4_COL_NAMES]
        return np.asarray(
            scorers.combine_checkpoint_cosines(parts, np.zeros(n_p, dtype=np.int64), mode="zscore_mean"),
            dtype=np.float64,
        )

    # Round 0: Blind Round-0 seeds
    t_r0 = time.perf_counter()
    r0_cands = [
        (str(r.smiles), str(r.key), str(r.formula), int(r.formula_key), f"seed:{r.seed_source}", "")
        for r in seeds_df.itertuples(index=False)
        if str(r.key) not in excluded_keys and str(r.key) not in protected_keys
    ]
    if r0_cands:
        smis0 = [c[0] for c in r0_cands]
        forms0 = [c[2] for c in r0_cands]
        t_s0 = time.perf_counter()
        e0, h10, e0_parts = tier1_engine.score_smiles_batch(qkey, specs16, smis0, forms0, return_per_ranker=True)
        timings["tier1_score_s"] += time.perf_counter() - t_s0
        keep0 = select_union_75_25(e0, h10, top_k=int(r0_budget), ens4_frac=0.75)["selected"]
        sel0 = [r0_cands[int(i)] for i in keep0]
        _score_tier2_and_append(sel0, e0[keep0], [p[keep0] for p in e0_parts], h10[keep0], round_idx=0)
        bgl0 = max((rec["glacier_v2"] for rec in pool_records if np.isfinite(rec["glacier_v2"])), default=float("nan"))
        C.log(
            f"    {q_progress_tag} q={qid} R0: seeds={len(r0_cands)} kept={len(sel0)} "
            f"best_gl={bgl0:.4f} rss={_rss_mb():.0f}MB ({time.perf_counter() - t_r0:.1f}s)"
        )

    if not pool_records:
        return _empty_phase1_query_df(), timings

    # Rounds 1..n_rounds
    for r_idx in range(1, int(n_rounds) + 1):
        t_r = time.perf_counter()
        ens4_all = _pool_ens4_recalibrated()
        gl_all = np.array([rec["glacier_v2"] for rec in pool_records], dtype=np.float64)
        f2_all = np.array([rec["flare_v2"] for rec in pool_records], dtype=np.float64)
        h2_all = np.array([rec["w13c1_h2"] for rec in pool_records], dtype=np.float64)
        h1_all = np.array([rec["w13c1_h1_bce"] for rec in pool_records], dtype=np.float64)

        g_all = E.compute_guide_score(
            ens4_all,
            gl_all,
            f2_all,
            h2_all,
            h1_all,
            guide_mode=guide_mode,
            combiner_v2_cfg=combiner_v2_cfg,
            w13_guide_weight=guide_w13_weight,
            h1_frac=0.25,
            custom_weights=guide_custom_weights,
        )
        parent_idxs = E.select_diverse_parents(
            pool_records,
            g_all,
            n_total=int(parents_per_round),
            n_top=int(parents_top),
            diversity_tanimoto=float(diversity_tanimoto),
        )
        parents = [pool_records[i] for i in parent_idxs]

        eff_round_budget = int(round_budgets.get(r_idx, round_budget)) if round_budgets else int(round_budget)
        round_res = tier1_engine.generate_and_select_round(
            qkey,
            specs16,
            parents,
            seen_smiles=seen_smiles,
            seen_keys=seen_keys,
            excluded_keys=excluded_keys,
            protected_keys=protected_keys,
            round_budget=eff_round_budget,
            max_products_per_parent=int(max_products_per_parent),
            crossover_parents=min(int(crossover_parents), len(parents)),
            max_crossover_products=int(max_crossover_products),
            crossover_budget_s=float(crossover_budget_s),
            ens4_frac=0.75,
        )
        st = round_res["stats"]
        for k in ("tier1_mutate_s", "tier1_xover_s", "tier1_score_s", "tier1_ck_s"):
            timings[k] += float(st[k])

        if not round_res["selected"]:
            break
        _score_tier2_and_append(
            round_res["selected"], round_res["ens4"], round_res["ens4_parts"], round_res["h1_bce"], round_idx=r_idx
        )
        bgl_r = max((rec["glacier_v2"] for rec in pool_records if np.isfinite(rec["glacier_v2"])), default=float("nan"))
        C.log(
            f"    {q_progress_tag} q={qid} R{r_idx}: parents={len(parents)} raw_u={st['n_raw_unary']} "
            f"raw_xo={st['n_raw_xover']} uniq={st['n_uniq_new']} ck={st['n_ck_checked']} kept={st['n_selected']} "
            f"best_gl={bgl_r:.4f} rss={_rss_mb():.0f}MB ({time.perf_counter() - t_r:.1f}s)"
        )

    df = pd.DataFrame(pool_records, columns=cols)
    # Recalibrate `ens4` across the complete Round 0..n_rounds pool for this query (zero round-by-round drift!)
    df["ens4"] = _pool_ens4_recalibrated()
    df["guide_score"] = E.compute_guide_score(
        df["ens4"].to_numpy(dtype=np.float64),
        df["glacier_v2"].to_numpy(dtype=np.float64),
        df["flare_v2"].to_numpy(dtype=np.float64),
        df["w13c1_h2"].to_numpy(dtype=np.float64),
        df["w13c1_h1_bce"].to_numpy(dtype=np.float64),
        guide_mode=guide_mode,
        combiner_v2_cfg=combiner_v2_cfg,
        w13_guide_weight=guide_w13_weight,
        h1_frac=0.25,
        custom_weights=guide_custom_weights,
    )
    return df, timings


def _run_flare_v1_phase2(
    all_df: pd.DataFrame,
    pack: Path,
    plan: dict[str, Any],
    inputs_dir: Path,
    out_dir: Path,
    *,
    run_fp: str,
    rows_sha: str,
    device: str,
    threads: int,
    mp_pool: E.PreCudaSpawnPool | None = None,
) -> tuple[np.ndarray, float]:
    """Score all Round 0-2 survivors with `FLARE v1` (`flare_v1_last.pt`, `adduct_weights='legacy'`)."""
    cache_path = out_dir / "flare_v1_scores.parquet"
    meta_path = out_dir / "flare_v1_scores.meta.json"
    if cache_path.is_file() and _meta_matches(meta_path, run_fp, rows_sha):
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(all_df):
            C.log(f"Phase 2 FLARE v1: resuming verified cache {cache_path} ({len(cached)} rows)")
            return cached["flare_v1"].to_numpy(dtype=np.float64), 0.0

    t0 = time.perf_counter()
    C.log(f"Phase 2 FLARE v1: starting ({len(all_df):,} rows, mp_fallback={mp_pool.max_workers if mp_pool else 0})...")
    f1 = E.PersistentFlareScorer(
        inputs_dir / E.FLARE_V1_REL,
        adduct_weights_table="legacy",
        device=device,
        threads=threads,
        mp_pool=mp_pool,
    )
    try:
        for ds, g in all_df.groupby("dataset", sort=True):
            ds_s = str(ds)
            mids = sorted(set(g["molecule_id"].astype(str)))
            sp3 = pack / plan["spectra3_files"][ds_s]
            f1.precompute_query_spectra(ds_s, sp3, mids)

        out = np.full(len(all_df), np.nan, dtype=np.float64)
        for qid, g in all_df.groupby("query_id", sort=True):
            ds_s = str(g["dataset"].iloc[0])
            mid_s = str(g["molecule_id"].iloc[0])
            qkey = f"{ds_s}:{mid_s}"
            idx = g.index.to_numpy(dtype=np.int64)
            out[idx] = f1.score_query(qkey, g["smiles"].astype(str).tolist())
            f1.clear_per_query_cache()
    finally:
        f1.close()
        gc.collect()

    elapsed = time.perf_counter() - t0
    tmp = cache_path.with_suffix(".tmp")
    pd.DataFrame({"flare_v1": out}).to_parquet(tmp, index=False)
    os.replace(tmp, cache_path)
    _write_meta(meta_path, run_fp, {"rows_sha256": rows_sha, "n_rows": int(len(out))})
    C.log(f"Phase 2 FLARE v1 done: {len(out):,} rows ({int(np.isfinite(out).sum()):,} finite) in {elapsed:.1f}s")
    return out, elapsed


def _run_anacross_phase2(
    all_df: pd.DataFrame,
    pack: Path,
    plan: dict[str, Any],
    inputs_dir: Path,
    out_dir: Path,
    rg: E.ReadGuard,
    *,
    run_fp: str,
    rows_sha: str,
    device: str,
    threads: int,
    processes: int = 1,
    mp_pool: E.PreCudaSpawnPool | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Run 2-seed `F7-AnaCross` with fail-closed strict 4-way `T < 0.72` excluded ref keys (ZERO fork)."""
    cache_path = out_dir / "anacross_scores.parquet"
    meta_path = out_dir / "anacross_scores.meta.json"
    if cache_path.is_file() and _meta_matches(meta_path, run_fp, rows_sha):
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(all_df):
            C.log(f"Phase 2 F7-AnaCross: resuming verified cache {cache_path} ({len(cached)} rows)")
            return (
                cached["anacross_pot"].to_numpy(dtype=np.float64),
                cached["anacross_covered"].to_numpy(dtype=bool),
                0.0,
                {"resumed": True},
            )

    from pipeline.isomer_rank.reference import Reference
    from pipeline.orth_anacross import common as AC
    from pipeline.orth_anacross.contexts import Builder, potentials
    from pipeline.orth_anacross import prod_scorer as AP
    from pipeline.orth_anacross import scoring as SC

    t0 = time.perf_counter()
    ref_dir = inputs_dir / "isomer_rank" / "reference"
    ref_structs_path = rg.check(inputs_dir / E.ANACROSS_REF_STRUCTS_REL, kind="anacross_ref_structs")
    ref_meta_path = rg.check(inputs_dir / E.ANACROSS_REF_META_REL, kind="anacross_ref_meta")
    ckpts = [
        rg.check(inputs_dir / E.ANACROSS_SEED1_REL, kind="anacross_ckpt"),
        rg.check(inputs_dir / E.ANACROSS_SEED2_REL, kind="anacross_ckpt"),
    ]

    # Fail-closed leakage enforcement: exclusion & hide metadata MUST exist and be non-empty!
    excl_ref_path = rg.check(pack / "anacross_excluded_ref_keys.parquet", kind="anacross_excl")
    if not excl_ref_path.is_file():
        raise FileNotFoundError(f"Fail-closed: missing required {excl_ref_path}")
    ex_df = pd.read_parquet(excl_ref_path)
    if len(ex_df) == 0:
        raise RuntimeError(f"Fail-closed: {excl_ref_path} is empty (refusing unmasked AnaCross run)")
    excl_ref_by_q: dict[int, set[str]] = {}
    for r in ex_df.itertuples(index=False):
        excl_ref_by_q.setdefault(int(r.query_id), set()).add(str(r.name))

    hides_path = rg.check(pack / "anacross_hides.parquet", kind="anacross_hides")
    if not hides_path.is_file():
        raise FileNotFoundError(f"Fail-closed: missing required {hides_path}")
    hd_df = pd.read_parquet(hides_path)
    hides_by_q: dict[int, np.ndarray] = {}
    for qid, g in hd_df.groupby("query_id", sort=False):
        hides_by_q[int(qid)] = g["ref_pos"].to_numpy(dtype=np.int64)

    cache: dict[str, Any] = {}
    reference = Reference(ref_dir)
    ref_side = AP.load_reference_side(cache, reference, ref_structs_path, ref_meta_path, log=C.log)
    rs = ref_side["rs"]

    qspecs_of: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, g in all_df.groupby("dataset", sort=True):
        ds_s = str(ds)
        mids = sorted(set(g["molecule_id"].astype(str)))
        sp3 = rg.check(pack / plan["spectra3_files"][ds_s], kind="spectra3")
        cache.pop("query_key", None)
        for m, recs in AP.read_query_spectra(cache, sp3, mids).items():
            qspecs_of[(ds_s, m)] = recs

    from pipeline import fast_chem as fc

    uniq_smis = sorted(set(all_df["smiles"].astype(str)))
    if not fc.is_available() and mp_pool is not None:
        C.log(f"Phase 2 F7-AnaCross: featurizing {len(uniq_smis):,} unique SMILES via pre-CUDA spawn pool ({mp_pool.max_workers} workers)...")
        cand_chem = mp_pool.featurize_anacross_chem(uniq_smis, log=C.log)
        cache["cand_chem"] = cand_chem
    else:
        cand_chem = AP.candidate_chemistry(cache, uniq_smis, processes=1)
    rec_of: dict[str, dict[str, Any]] = {}
    for s in uniq_smis:
        r = cand_chem.get(s)
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = AC.ChemTable([rec_of[s] for s in node_smiles])

    def _node(s: str) -> int:
        r = cand_chem.get(str(s))
        return node_of[r["smiles"]] if r is not None else -1

    row_node = np.array([_node(s) for s in all_df["smiles"].astype(str)], dtype=np.int64)

    builder_threads = max(1, int(processes))
    B = Builder(rs, ref_side["rsp"], ref_side["ref_kidx"], ref_side["allowed"], nc, node_smiles, builder_threads)
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    ctx_rows: dict[int, list[int]] = {}
    empty_h = np.zeros(0, dtype=np.int64)

    q_groups = list(all_df.groupby("query_id", sort=True))
    n_q = len(q_groups)
    t_ctx0 = time.perf_counter()
    C.log(
        f"Phase 2 F7-AnaCross: building contexts for {n_q} queries "
        f"(builder_threads={builder_threads}, unique_nodes={len(node_smiles):,})..."
    )

    for q_idx, (qid, g) in enumerate(q_groups, 1):
        qid_i = int(qid)
        if qid_i not in excl_ref_by_q or not excl_ref_by_q[qid_i]:
            raise RuntimeError(f"Fail-closed: query_id={qid_i} missing from anacross_excluded_ref_keys.parquet")
        ds_s = str(g["dataset"].iloc[0])
        mid_s = str(g["molecule_id"].iloc[0])
        specs = qspecs_of.get((ds_s, mid_s), [])
        if not specs:
            continue
        if (ds_s, mid_s) not in spec_ids:
            spec_ids[(ds_s, mid_s)] = list(range(len(qspecs), len(qspecs) + len(specs)))
            qspecs.extend(specs)
        g_idx = g.index.to_numpy(dtype=np.int64)
        g_nodes = row_node[g_idx]
        excl = (
            set(excl_ref_by_q[qid_i])
            | set(g["key"].astype(str))
            | {str(nc.ik14[n]) for n in g_nodes if n >= 0 and nc.ik14[n]}
        )
        excl_f = frozenset(x for x in excl if x)
        hidden = hides_by_q.get(qid_i, empty_h)
        fks = g["formula_key"].astype(str).to_numpy()
        for f in sorted(set(fks.tolist())):
            mask_f = (fks == f) & (g_nodes >= 0)
            nn = sorted(set(g_nodes[mask_f].tolist()))
            if len(nn) < 2:
                continue
            ci = B.add_context(
                C.CONDITION,
                nn,
                excl_f,
                hidden,
                [spec_ids[(ds_s, mid_s)]],
                {"query_id": qid_i, "formula_key": f},
            )
            ctx_rows[ci] = g_idx[mask_f].tolist()
        if q_idx % 10 == 0 or q_idx == n_q:
            C.log(
                f"[AnaCross ctx {q_idx}/{n_q}] contexts={len(B.contexts)} jobs={len(B.jobs)} "
                f"rel_rows={len(B.rel_rows)} elapsed={time.perf_counter() - t_ctx0:.1f}s"
            )

    pot = np.zeros(len(all_df), dtype=np.float64)
    covered = np.zeros(len(all_df), dtype=bool)
    n_jobs = len(B.jobs)
    n_ctxs = len(B.contexts)
    if n_jobs > 0 and n_ctxs > 0:
        # Pre-populate any uncached ref_side['rel_chem'] rows via PreCudaSpawnPool (ZERO post-CUDA fork() in B.stores!)
        rs_rows = sorted({t[0] for t in B.rel_rows})
        todo_rows = [r for r in rs_rows if r not in ref_side["rel_chem"]]
        if todo_rows and not fc.is_available() and mp_pool is not None:
            todo_smis = rs.smiles[todo_rows].astype(str).tolist()
            uniq_todo = sorted(set(todo_smis))
            C.log(
                f"Phase 2 F7-AnaCross: pre-populating {len(todo_rows):,} uncached rel_chem rows "
                f"({len(uniq_todo):,} unique SMILES) via pre-CUDA spawn pool ({mp_pool.max_workers} workers)..."
            )
            rel_map = mp_pool.featurize_anacross_chem(uniq_todo, log=C.log)
            for r_idx, smi in zip(todo_rows, todo_smis):
                ref_side["rel_chem"][r_idx] = rel_map.get(smi)
        # Defense-in-depth: never let B.stores() spawn a post-CUDA ProcessPoolExecutor!
        B.n_proc = 1
        C.log(f"Phase 2 F7-AnaCross: packing stores (rel_structs={len(rs_rows):,}, jobs={n_jobs:,})...")
        st, _ = B.stores(qspecs, chem_cache=ref_side["rel_chem"])
        uq, uc, ju = B.unit_arrays()
        dev = torch.device(device)
        zs = []
        for s_i, ck in enumerate(ckpts, 1):
            C.log(f"[AnaCross score seed {s_i}/{len(ckpts)}] scoring {n_jobs:,} jobs on {device}...")
            model = SC.load_model(ck, dev)
            try:
                z_k = SC.score_bundle(model, st, uq, uc, ju, dev, log=lambda *_: None)
                zs.append(z_k)
            finally:
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        z_ens, _, _ = SC.ensemble_z(zs, n_real_jobs=n_jobs)
        pots = potentials(B, z_ens, list(ctx_rows.keys()))
        for ci, r_list in ctx_rows.items():
            ph = pots[ci][0]
            if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= 1e-12:
                continue
            pos = {n: i for i, n in enumerate(B.contexts[ci]["nodes"])}
            for r in r_list:
                n = int(row_node[r])
                if n >= 0 and n in pos:
                    pot[r] = float(ph[pos[n]])
                    covered[r] = True

    elapsed = time.perf_counter() - t0
    tmp = cache_path.with_suffix(".tmp")
    pd.DataFrame({"anacross_pot": pot, "anacross_covered": covered}).to_parquet(tmp, index=False)
    os.replace(tmp, cache_path)
    _write_meta(meta_path, run_fp, {"rows_sha256": rows_sha, "n_rows": int(len(pot))})
    meta = {
        "n_contexts": int(n_ctxs),
        "n_jobs": int(n_jobs),
        "rows_covered": int(covered.sum()),
        "coverage_rate": round(float(covered.mean()), 4) if len(covered) else 0.0,
        "seconds": round(elapsed, 2),
    }
    C.log(f"Phase 2 F7-AnaCross done: {json.dumps(meta)}")
    return pot, covered, elapsed, meta


def evaluate_parity_channel(got: np.ndarray, ref: np.ndarray, *, tol: float = 2e-3) -> dict[str, Any]:
    """Fail-closed parity check for one channel: rejects ANY NaN/non-finite value or tolerance breach."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    n = int(len(g))
    if n == 0 or len(r) != n:
        return {
            "n_rows": n,
            "n_finite": 0,
            "n_nonfinite": n,
            "max_abs_diff": None,
            "median_abs_diff": None,
            "tol": float(tol),
            "pass": False,
        }
    ok = np.isfinite(g) & np.isfinite(r)
    n_fin = int(ok.sum())
    n_nonfin = int(n - n_fin)
    if n_fin == 0:
        return {
            "n_rows": n,
            "n_finite": 0,
            "n_nonfinite": n_nonfin,
            "max_abs_diff": None,
            "median_abs_diff": None,
            "tol": float(tol),
            "pass": False,
        }
    d = np.abs(g[ok] - r[ok])
    mx = float(np.max(d))
    passed = bool(n_nonfin == 0 and mx <= float(tol))
    return {
        "n_rows": n,
        "n_finite": n_fin,
        "n_nonfinite": n_nonfin,
        "max_abs_diff": round(mx, 7),
        "median_abs_diff": round(float(np.median(d)), 7),
        "tol": float(tol),
        "pass": passed,
    }


def _run_parity_slice(
    all_df: pd.DataFrame,
    pack: Path,
    plan: dict[str, Any],
    inputs_dir: Path,
    *,
    device: str,
    threads: int,
    parity_n: int = 200,
) -> tuple[dict[str, Any], float]:
    """Fail-closed zero-collision parity check verifying `ens4`, `FLARE v2`, `FLARE v1`, and `W13-C1`."""
    t0 = time.perf_counter()
    if len(all_df) == 0 or parity_n <= 0:
        return {"checked": False, "n_rows": 0, "all_pass": True}, 0.0

    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.flare import scorer as FS
    from pipeline.isomer_rank import contrastive as CON
    from pipeline.isomer_rank import fingerprint as FP
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    rng = np.random.default_rng(C.DEFAULT_SEED)
    ds_pick = "enveda_natural_products" if "enveda_natural_products" in set(all_df["dataset"]) else str(all_df["dataset"].iloc[0])
    sub_ds = all_df[all_df["dataset"] == ds_pick].reset_index(drop=True)
    n_take = min(int(parity_n), len(sub_ds))
    pick_idx = np.sort(rng.choice(len(sub_ds), size=n_take, replace=False))
    sl = sub_ds.iloc[pick_idx].reset_index(drop=True)

    mids = sorted(set(sl["molecule_id"].astype(str)))
    mid_to_i = {m: i for i, m in enumerate(mids)}
    mol_arr = np.array([mid_to_i[m] for m in sl["molecule_id"].astype(str)], dtype=np.int64)
    short_arr = np.arange(len(sl), dtype=np.int64)
    smis_sl = sl["smiles"].astype(str).tolist()
    sp3 = pack / plan["spectra3_files"][ds_pick]
    sp16 = pack / plan["spectra16_files"][ds_pick]
    spec = read_spectra(sp3, mids, ranker_columns=True)

    # 1. FLARE v2 & FLARE v1 vs shipped `flare.scorer.score_shortlist`
    ref_f2 = FS.score_shortlist(
        inputs_dir / E.FLARE_V2_REL,
        mol_arr,
        short_arr,
        smis_sl,
        spec,
        len(mids),
        adduct_weights_table="formate_equal",
        device=device,
        threads=threads,
        processes=1,
        cache_dir=False,
        log=lambda *_: None,
    )["flare_score"]
    ref_f1 = FS.score_shortlist(
        inputs_dir / E.FLARE_V1_REL,
        mol_arr,
        short_arr,
        smis_sl,
        spec,
        len(mids),
        adduct_weights_table="legacy",
        device=device,
        threads=threads,
        processes=1,
        cache_dir=False,
        log=lambda *_: None,
    )["flare_score"]

    # 2. Per-checkpoint raw `ens4` cosines vs shipped `contrastive.Ranker`
    has_peaks = np.diff(spec["off"]) > 0
    smol = np.asarray(spec["mol"], dtype=np.int64)
    w_all = CON.adduct_weights(spec["adduct"], None)
    q_in = CON.query_inputs(spec)
    from pipeline import fast_chem as fc

    if fc.is_available():
        lens_s, idx_s, cnt_s = fc.batch_ens4_fingerprints(smis_sl, n_threads=threads)
        sp_fps = FP.Sparse(lens_s, idx_s, cnt_s)
    else:
        with FP.Workers(1, strip_stereo=False) as w:
            sp_fps = w.submit(smis_sl).get()
    dense_sl = sp_fps.dense(0, len(smis_sl))

    ens4_tol = ENS4_PARITY_TOL
    ens4_checks: dict[str, dict[str, Any]] = {}
    for col_nm, rel in C.ENS4_CKPTS:
        rk = CON.Ranker(inputs_dir / rel, device=device, threads=threads, log=lambda *_: None)
        try:
            q_emb = np.asarray(rk.embed_spectra(*q_in), dtype=np.float32)
            s_emb = np.asarray(rk.embed_dense(dense_sl), dtype=np.float32)
        finally:
            del rk
        finite_q = np.isfinite(q_emb).all(axis=1) if len(q_emb) else np.zeros(0, bool)
        ref_cos = np.full(len(sl), np.nan, dtype=np.float64)
        for local_m in range(len(mids)):
            row_i = np.flatnonzero(mol_arr == local_m)
            sp_i = np.flatnonzero(smol == local_m)
            if not len(row_i) or not len(sp_i):
                continue
            use = CON.used_spectra(has_peaks[sp_i], finite_q[sp_i])
            if not len(use):
                continue
            sp_u = sp_i[use]
            sims = (q_emb[sp_u] @ s_emb[row_i].T).astype(np.float64)
            ref_cos[row_i] = CON.weighted_mean(sims, w_all[sp_u], capped=False)
        ens4_checks[col_nm] = evaluate_parity_channel(sl[col_nm].to_numpy(dtype=np.float64), ref_cos, tol=ens4_tol)

    # 3. W13-C1 h2 & h1_bce vs shipped `SubformulaRankerScorer`
    sp16_map = load_query_spectra(sp16, mids)
    mol_sp16 = {i: sp16_map.get(m, []) for i, m in enumerate(mids)}
    w13 = SubformulaRankerScorer(inputs_dir / C.W13C1_CKPT_REL, device=device, use_amp=(device == "cuda"), spec_batch_size=16)
    try:
        w13_ref = w13.score_shortlist(
            mol_short=mol_arr,
            smiles_short=smis_sl,
            mol_spectra=mol_sp16,
            n_mol=len(mids),
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
    finally:
        del w13

    f2_st = evaluate_parity_channel(sl["flare_v2"].to_numpy(dtype=np.float64), np.asarray(ref_f2, dtype=np.float64), tol=FLARE_PARITY_TOL)
    f1_st = evaluate_parity_channel(sl["flare_v1"].to_numpy(dtype=np.float64), np.asarray(ref_f1, dtype=np.float64), tol=FLARE_PARITY_TOL)
    h2_st = evaluate_parity_channel(sl["w13c1_h2"].to_numpy(dtype=np.float64), np.asarray(w13_ref["h2"], dtype=np.float64), tol=W13_H2_PARITY_TOL)
    h1_st = evaluate_parity_channel(sl["w13c1_h1_bce"].to_numpy(dtype=np.float64), np.asarray(w13_ref["h1_bce"], dtype=np.float64), tol=H1_PARITY_TOL)

    all_ok = bool(
        f2_st["pass"]
        and f1_st["pass"]
        and h2_st["pass"]
        and h1_st["pass"]
        and all(v["pass"] for v in ens4_checks.values())
    )
    elapsed = time.perf_counter() - t0
    rep = {
        "checked": True,
        "dataset": ds_pick,
        "n_rows": int(len(sl)),
        "ens4_per_ckpt": ens4_checks,
        "flare_v2": f2_st,
        "flare_v1": f1_st,
        "w13c1_h2": h2_st,
        "w13c1_h1_bce": h1_st,
        "all_pass": all_ok,
        "seconds": round(elapsed, 2),
    }
    C.log(
        f"Parity slice ({len(sl)} rows): ens4_max={max((v['max_abs_diff'] or 0.0) for v in ens4_checks.values())} "
        f"flare_v2={f2_st['max_abs_diff']} flare_v1={f1_st['max_abs_diff']} "
        f"w13_h2={h2_st['max_abs_diff']} w13_h1={h1_st['max_abs_diff']} all_pass={all_ok}"
    )
    return rep, elapsed


def run_v2_search(a: argparse.Namespace) -> dict[str, Any]:
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.isomer_rank import scorers
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    t0 = time.perf_counter()
    pack = Path(a.pack)
    inputs_dir = Path(a.inputs)
    out_dir = Path(a.out)
    q_out_dir = out_dir / "queries"
    q_out_dir.mkdir(parents=True, exist_ok=True)

    rg = E.ReadGuard(allow_protected_file=False)

    # Parse & validate guide mode + custom guide weights up front (fail closed! NO silent full_0494 alias!)
    if str(a.guide_mode) not in ALLOWED_GUIDE_MODES:
        raise ValueError(
            f"Unsupported --guide-mode {a.guide_mode!r}; allowed: {ALLOWED_GUIDE_MODES} "
            "(full 0.494 4-verifier rerank always runs in Phase 2)."
        )
    raw_gw = a.guide_weights if a.guide_weights is not None else a.guide_custom_weights
    guide_custom = E.parse_guide_weights(raw_gw)
    eff_guide_mode = str(a.guide_mode)
    if eff_guide_mode == "custom" and not guide_custom:
        raise ValueError("--guide-mode custom requires --guide-weights")

    wcfg = resolve_width_config(a)
    r0_keep = wcfg["r0_keep"]
    r1_keep = wcfg["r1_keep"]
    r2_keep = wcfg["r2_keep"]
    parents_per_round = wcfg["parents_per_round"]
    parents_top = wcfg["parents_top"]

    # 0. Native C++20/OpenMP auto-build hook BEFORE any torch.cuda initialization!
    native_info = E.ensure_native_fast_chem(auto_build=not bool(a.no_auto_build_native), log=C.log)
    need_mp_fallback = not (native_info["native_available"] and native_info["tier1_native"])
    req_procs = getattr(a, "processes", None)
    eff_processes = int(req_procs) if req_procs is not None else (4 if a.device == "cpu" else 10)
    mp_pool: E.PreCudaSpawnPool | None = None
    mp_pool_created_before_cuda = False
    if need_mp_fallback and eff_processes > 1:
        # MUST be spawned BEFORE any torch.cuda / CUDA context initialization!
        mp_pool = E.PreCudaSpawnPool(max_workers=eff_processes)
        mp_pool_created_before_cuda = True
        C.log(f"Pre-CUDA spawn fallback pool created: workers={mp_pool.max_workers} (native_available={native_info['native_available']})")

    try:
        return _run_v2_search_body(
            a,
            rg=rg,
            native_info=native_info,
            mp_pool=mp_pool,
            mp_pool_created_before_cuda=mp_pool_created_before_cuda,
            eff_processes=eff_processes,
            eff_guide_mode=eff_guide_mode,
            guide_custom=guide_custom,
            r0_keep=r0_keep,
            r1_keep=r1_keep,
            r2_keep=r2_keep,
            parents_per_round=parents_per_round,
            parents_top=parents_top,
            t0=t0,
        )
    finally:
        if mp_pool is not None:
            mp_pool.close()


def _run_v2_search_body(
    a: argparse.Namespace,
    *,
    rg: E.ReadGuard,
    native_info: dict[str, Any],
    mp_pool: E.PreCudaSpawnPool | None,
    mp_pool_created_before_cuda: bool,
    eff_processes: int,
    eff_guide_mode: str,
    guide_custom: dict[str, float] | None,
    r0_keep: int,
    r1_keep: int,
    r2_keep: int,
    parents_per_round: int,
    parents_top: int,
    t0: float,
) -> dict[str, Any]:
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.isomer_rank import scorers
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    pack = Path(a.pack)
    inputs_dir = Path(a.inputs)
    out_dir = Path(a.out)
    q_out_dir = out_dir / "queries"

    plan = _verify_inputs(pack, inputs_dir, rg, skip_anacross=bool(a.skip_anacross))

    excl_path = rg.check(pack / "excluded_keys.parquet", kind="excluded_keys")
    prot_path = rg.check(pack / "protected_keys.txt", kind="protected_keys")
    if not excl_path.is_file() or not prot_path.is_file():
        raise FileNotFoundError(f"Fail-closed: missing {excl_path} or {prot_path}")

    excl_df = pd.read_parquet(excl_path)
    protected_keys = {line.strip() for line in prot_path.read_text().splitlines() if line.strip()}
    if len(excl_df) == 0 or len(protected_keys) == 0:
        raise RuntimeError("Fail-closed: excluded_keys.parquet or protected_keys.txt is empty")

    if not a.skip_anacross:
        for req_name in ("anacross_excluded_ref_keys.parquet", "anacross_hides.parquet"):
            rp = rg.check(pack / req_name, kind="anacross_meta")
            if not rp.is_file():
                raise FileNotFoundError(f"Fail-closed: missing required AnaCross file {rp}")

    p1_options = phase1_options_dict(
        rounds=a.rounds,
        r0_budget=r0_keep,
        parents_per_round=parents_per_round,
        parents_top=parents_top,
        diversity_tanimoto=a.diversity_tanimoto,
        round_budget=r1_keep,
        r1_keep=r1_keep,
        r2_keep=r2_keep,
        guide_mode=eff_guide_mode,
        guide_w13_weight=a.guide_w13_weight,
        guide_weights=guide_custom,
        max_products_per_parent=a.max_products_per_parent,
        crossover_parents=a.crossover_parents,
        max_crossover_products=a.max_crossover_products,
        crossover_budget_s=a.crossover_budget_s,
    )
    fp_kwargs: dict[str, Any] = {
        **p1_options,
        "rerank_top_k": a.rerank_top_k,
        "skip_anacross": bool(a.skip_anacross),
    }
    run_fp = compute_run_fingerprint(pack, **fp_kwargs)
    p1_contract_sha = compute_phase1_contract_sha256(
        pack, p1_options=p1_options, skip_anacross=bool(a.skip_anacross)
    )

    resume_p1_fp = _validate_sha256_hex(getattr(a, "resume_phase1_fingerprint", None))
    resume_manifest: dict[str, Any] | None = None
    if resume_p1_fp:
        man_path = (
            Path(a.resume_manifest)
            if getattr(a, "resume_manifest", None) is not None
            else (out_dir / "resume_manifest.json")
        )
        resume_manifest = verify_resume_manifest(
            man_path,
            pack=pack,
            expected_resume_fp=resume_p1_fp,
            expected_p1_options=p1_options,
            expected_p1_contract_sha=p1_contract_sha,
            fingerprint_kwargs=fp_kwargs,
        )
        C.log(
            f"Verified resume_manifest.json ({resume_manifest['n_queries']} queries, "
            f"{resume_manifest['n_total_rows']:,} rows, contract={p1_contract_sha[:12]})"
        )
    phase1_accepted_fps = frozenset({run_fp, resume_p1_fp}) if resume_p1_fp else frozenset({run_fp})
    manifest_files = resume_manifest["files"] if resume_manifest is not None else None
    partial_tgz = Path(a.partial_tgz) if getattr(a, "partial_tgz", None) else None

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    threads = max(1, min(int(a.threads), C.MAX_CPU_WORKERS))
    if device == "cpu":
        torch.set_num_threads(threads)

    combiner_v2_cfg, _ = scv2.load_config(rg.check(E.COMBINER_V2_PATH, kind="combiner_v2"))

    C.log(
        f"Starting W1-A v2 search | device={device} | threads={threads} | processes={eff_processes} "
        f"| native={native_info['native_available']} "
        f"| mp_fallback_workers={mp_pool.max_workers if mp_pool else 0} | rounds={a.rounds} "
        f"| widths=({r0_keep},{r1_keep},{r2_keep}) | parents={parents_per_round} (top={parents_top}, T<{a.diversity_tanimoto}) "
        f"| guide={a.guide_mode} | fp={run_fp[:12]}"
        + (f" | resume_p1_fp={resume_p1_fp[:12]}" if resume_p1_fp else "")
    )

    queries_df = pd.read_parquet(rg.check(pack / "queries.parquet", kind="queries"))
    if a.limit_queries and int(a.limit_queries) > 0:
        queries_df = queries_df.iloc[: int(a.limit_queries)].reset_index(drop=True)
    seeds_df = pd.read_parquet(rg.check(pack / "seeds_round0.parquet", kind="seeds_round0"))
    excl_by_q: dict[int, set[str]] = {}
    for r in excl_df.itertuples(index=False):
        excl_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    t_load = time.perf_counter()
    w13_scorer = SubformulaRankerScorer(
        inputs_dir / C.W13C1_CKPT_REL,
        device=device,
        use_amp=(device == "cuda"),
        spec_batch_size=16,
    )
    tier1_engine = E.V2Tier1Engine(inputs_dir, w13_scorer, device=device, threads=threads, mp_pool=mp_pool)
    glacier_scorer = PersistentGlacierV2Scorer(inputs_dir, device=device, batch_size=a.glacier_batch_size, threads=threads)
    flare_v2_scorer = E.PersistentFlareScorer(
        inputs_dir / E.FLARE_V2_REL,
        adduct_weights_table="formate_equal",
        device=device,
        threads=threads,
        mp_pool=mp_pool,
    )

    stage_times: dict[str, float] = {
        "load_s": 0.0,
        "tier1_mutate_s": 0.0,
        "tier1_xover_s": 0.0,
        "tier1_score_s": 0.0,
        "tier1_ck_s": 0.0,
        "glacier_v2_s": 0.0,
        "flare_v2_s": 0.0,
        "w13c1_s": 0.0,
        "flare_v1_s": 0.0,
        "anacross_s": 0.0,
        "parity_s": 0.0,
    }

    done_frames: list[pd.DataFrame] = []
    n_total = len(queries_df)
    n_done = 0
    n_resumed = 0
    stopped_early = False
    glacier_sims_run = 0

    try:
        specs16_by_qkey: dict[str, list[dict[str, Any]]] = {}
        for ds, g in queries_df.groupby("dataset", sort=True):
            ds_s = str(ds)
            mids = sorted(set(g["molecule_id"].astype(str)))
            sp3 = rg.check(pack / plan["spectra3_files"][ds_s], kind="spectra3")
            sp16 = rg.check(pack / plan["spectra16_files"][ds_s], kind="spectra16")
            tier1_engine.precompute_ens4_queries(ds_s, sp3, mids)
            glacier_scorer.load_routed_spectra(ds_s, sp3, mids)
            flare_v2_scorer.precompute_query_spectra(ds_s, sp3, mids)
            sp16_map = load_query_spectra(sp16, mids)
            for mid in mids:
                specs16_by_qkey[f"{ds_s}:{mid}"] = sp16_map.get(mid, [])
        stage_times["load_s"] = time.perf_counter() - t_load
        C.log(f"Loaded Phase-1 models & spectra in {stage_times['load_s']:.1f}s (rss={_rss_mb():.0f}MB)")

        deadline = (t0 + float(a.budget_seconds)) if a.budget_seconds and a.budget_seconds > 0 else None
        for row in queries_df.to_dict("records"):
            qid = int(row["query_id"])
            dst = q_out_dir / f"q_{qid}.parquet"
            dst_meta = q_out_dir / f"q_{qid}.meta.json"
            if dst.is_file() and _meta_matches(dst_meta, run_fp, accepted_fps=phase1_accepted_fps):
                meta_fp = json.loads(dst_meta.read_text()).get("run_fingerprint")
                use_strict_manifest = bool(resume_p1_fp and meta_fp == resume_p1_fp)
                resumed_df = validate_resumed_query_checkpoint(
                    dst,
                    dst_meta,
                    expected_qid=qid,
                    expected_dataset=str(row["dataset"]),
                    expected_molecule_id=str(row["molecule_id"]),
                    accepted_fps=phase1_accepted_fps,
                    manifest_files=manifest_files if use_strict_manifest else None,
                    strict_manifest=use_strict_manifest,
                )
                done_frames.append(resumed_df)
                n_done += 1
                n_resumed += 1
                continue
            if dst.is_file():
                C.log(f"  Invalidating stale checkpoint for q={qid} (run_fingerprint mismatch); recomputing.")
            if deadline is not None and time.perf_counter() > deadline:
                C.log(f"Watchdog deadline reached after {n_done}/{n_total} queries; stopping cleanly.")
                stopped_early = True
                break

            tq = time.perf_counter()
            q_seeds = seeds_df[seeds_df["query_id"] == qid].reset_index(drop=True)
            qkey = f"{row['dataset']}:{row['molecule_id']}"
            tag = f"[{n_done + 1}/{n_total}]"
            try:
                q_df, q_times = run_one_query_v2(
                    row,
                    q_seeds,
                    excl_by_q.get(qid, set()),
                    protected_keys,
                    specs16_by_qkey.get(qkey, []),
                    tier1_engine,
                    glacier_scorer,
                    flare_v2_scorer,
                    w13_scorer,
                    combiner_v2_cfg=combiner_v2_cfg,
                    n_rounds=a.rounds,
                    r0_budget=r0_keep,
                    parents_per_round=parents_per_round,
                    parents_top=parents_top,
                    diversity_tanimoto=a.diversity_tanimoto,
                    round_budget=r1_keep,
                    round_budgets={1: r1_keep, 2: r2_keep},
                    guide_mode=eff_guide_mode,
                    guide_w13_weight=a.guide_w13_weight,
                    guide_custom_weights=guide_custom,
                    max_products_per_parent=a.max_products_per_parent,
                    crossover_parents=a.crossover_parents,
                    max_crossover_products=a.max_crossover_products,
                    crossover_budget_s=a.crossover_budget_s,
                    q_progress_tag=tag,
                    mp_pool=mp_pool,
                )
            finally:
                E.clear_v2_per_query_caches(glacier_scorer, flare_v2_scorer, w13_scorer)

            for k, v in q_times.items():
                stage_times[k] += float(v)

            tmp = dst.with_suffix(".tmp")
            q_df.to_parquet(tmp, index=False)
            os.replace(tmp, dst)
            _write_meta(
                dst_meta,
                run_fp,
                {
                    "query_id": qid,
                    "n_rows": int(len(q_df)),
                    "parquet_sha256": C.sha256_file(dst),
                    "phase1_contract_sha256": p1_contract_sha,
                    "phase1_options": p1_options,
                },
            )
            done_frames.append(q_df)
            n_done += 1
            best_gl = (
                float(np.nanmax(q_df["glacier_v2"]))
                if len(q_df) and np.any(np.isfinite(q_df["glacier_v2"]))
                else float("nan")
            )
            C.log(
                f"  [{n_done}/{n_total}] q={qid} ({row['dataset']}:{row['molecule_id']}) "
                f"rows={len(q_df)} best_gl={best_gl:.4f} rss={_rss_mb():.0f}MB ({time.perf_counter() - tq:.1f}s)"
            )
            if n_done % 10 == 0 or n_done == n_total:
                C.log(
                    f"[Search {n_done}/{n_total}] elapsed={time.perf_counter() - t0:.1f}s "
                    f"total_rows={sum(len(df_i) for df_i in done_frames)} rss={_rss_mb():.0f}MB"
                )
        glacier_sims_run = int(glacier_scorer.n_sims_run)
    finally:
        flare_v2_scorer.close()
        del tier1_engine, glacier_scorer, w13_scorer
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    search_df = pd.concat(done_frames, ignore_index=True) if done_frames else pd.DataFrame()
    search_path = out_dir / "search_all_scored.parquet"
    tmp_s = search_path.with_suffix(".tmp")
    search_df.to_parquet(tmp_s, index=False)
    os.replace(tmp_s, search_path)
    _write_meta(out_dir / "search_all_scored.meta.json", run_fp, {"n_rows": int(len(search_df))})
    _write_partial_snapshot(out_dir, partial_tgz, label=f"Phase 1 ({n_done}/{n_total} queries)")

    # Phase 2: Full 0.494 4-verifier final rerank
    anacross_meta: dict[str, Any] = {"skipped": True}
    stack_telemetry: dict[str, Any] = {}
    parity_report: dict[str, Any] = {"checked": False, "all_pass": True}
    parity_failed = False

    if not stopped_early and len(search_df):
        if a.rerank_top_k and int(a.rerank_top_k) > 0:
            search_df = (
                search_df.sort_values(["query_id", "guide_score"], ascending=[True, False], kind="mergesort")
                .groupby("query_id", sort=False)
                .head(int(a.rerank_top_k))
                .reset_index(drop=True)
            )
        rows_sha = _rows_identity_sha256(search_df)

        # Final-pool `ens4` recalibration across all Round 0-2 survivors per query (zero round-by-round drift!)
        qids_unique = sorted(set(search_df["query_id"].astype(int)))
        qid_to_m = {q: i for i, q in enumerate(qids_unique)}
        mol_codes = np.array([qid_to_m[int(q)] for q in search_df["query_id"]], dtype=np.int64)
        if all(c in search_df.columns for c in ENS4_COL_NAMES):
            parts_final = [search_df[c].to_numpy(dtype=np.float64) for c in ENS4_COL_NAMES]
            search_df["ens4"] = np.asarray(
                scorers.combine_checkpoint_cosines(parts_final, mol_codes, mode="zscore_mean"),
                dtype=np.float64,
            )

        f1_vals, t_f1 = _run_flare_v1_phase2(
            search_df,
            pack,
            plan,
            inputs_dir,
            out_dir,
            run_fp=run_fp,
            rows_sha=rows_sha,
            device=device,
            threads=threads,
            mp_pool=mp_pool,
        )
        stage_times["flare_v1_s"] = t_f1
        search_df["flare_v1"] = f1_vals
        _write_partial_snapshot(out_dir, partial_tgz, label="Phase 2 FLARE v1")

        if not a.skip_anacross:
            ana_pot, ana_cov, t_ana, anacross_meta = _run_anacross_phase2(
                search_df,
                pack,
                plan,
                inputs_dir,
                out_dir,
                rg,
                run_fp=run_fp,
                rows_sha=rows_sha,
                device=device,
                threads=threads,
                processes=eff_processes,
                mp_pool=mp_pool,
            )
            stage_times["anacross_s"] = t_ana
            search_df["anacross_pot"] = ana_pot
            search_df["anacross_covered"] = ana_cov
        else:
            search_df["anacross_pot"] = 0.0
            search_df["anacross_covered"] = False

        st_out = E.compute_0494_stack_scores(
            mol_codes,
            len(qids_unique),
            ens4=search_df["ens4"].to_numpy(dtype=np.float64),
            glacier_v2=search_df["glacier_v2"].to_numpy(dtype=np.float64),
            flare_v1=search_df["flare_v1"].to_numpy(dtype=np.float64),
            flare_v2=search_df["flare_v2"].to_numpy(dtype=np.float64),
            w13_h2=search_df["w13c1_h2"].to_numpy(dtype=np.float64),
            w13_h1_bce=search_df["w13c1_h1_bce"].to_numpy(dtype=np.float64),
            anacross_pot=search_df["anacross_pot"].to_numpy(dtype=np.float64),
            anacross_covered=search_df["anacross_covered"].to_numpy(dtype=bool),
            combiner_v2_cfg=combiner_v2_cfg,
            w13_weight=0.015,
            w13_h1_frac=0.25,
            anacross_weight=0.0 if a.skip_anacross else 0.25,
        )
        search_df["sp_cv2"] = st_out["sp_cv2"]
        search_df["score_0492"] = st_out["score_0492"]
        search_df["score_0494"] = st_out["score_0494"]
        stack_telemetry = {
            "w13_stats": st_out["w13_stats"],
            "anacross_stats": st_out["anacross_stats"],
        }

        if a.parity_n and int(a.parity_n) > 0:
            parity_report, t_par = _run_parity_slice(
                search_df, pack, plan, inputs_dir, device=device, threads=threads, parity_n=int(a.parity_n)
            )
            stage_times["parity_s"] = t_par
            E.atomic_dump_json(out_dir / "parity_check.json", parity_report)
            if not parity_report.get("all_pass", False):
                parity_failed = True
                C.log("ERROR: Parity check FAILED! Blocking completion.")

    if not stopped_early and (n_total == 0 or (n_done > 0 and len(search_df) == 0)):
        err_code = "empty_cohort_zero_queries" if n_total == 0 else "empty_output_for_processed_queries"
        parity_report = {"checked": True, "n_rows": 0, "all_pass": False, "error": err_code}
        parity_failed = True
        E.atomic_dump_json(out_dir / "parity_check.json", parity_report)
        C.log(f"ERROR: {err_code}; failing closed (complete=False, all_pass=False).")

    out_parquet = out_dir / "all_scored_v2.parquet"
    tmp_all = out_parquet.with_suffix(".tmp")
    search_df.to_parquet(tmp_all, index=False)
    os.replace(tmp_all, out_parquet)

    rg_path = out_dir / "v2_remote_read_guard.json"
    rg.save(rg_path)

    output_sha256: dict[str, str] = {}
    for fname in ("all_scored_v2.parquet", "search_all_scored.parquet", "parity_check.json", "v2_remote_read_guard.json"):
        p = out_dir / fname
        if p.is_file():
            output_sha256[fname] = C.sha256_file(p)

    wall_s = time.perf_counter() - t0
    search_plus_rerank_s = wall_s - stage_times["load_s"] - stage_times["parity_s"]
    s_per_q = search_plus_rerank_s / max(1, n_done)
    kaggle_2x_t4_proj = {
        "n_molecules": 400,
        "observed_device": device,
        "observed_s_per_query_excl_load_parity": round(s_per_q, 3),
        "projected_2x_t4_minutes": round(400.0 * s_per_q * (1.6 / 2.0) / 60.0, 1) if device == "cuda" else None,
        "projected_2x_t4_factor_vs_obs": 0.8 if device == "cuda" else None,
    }

    run_id = str(getattr(a, "run_id", None) or f"v2_{int(time.time())}_{os.getpid()}")
    complete = bool(n_total > 0 and n_done == n_total and not stopped_early and not parity_failed and len(search_df) > 0)
    status = {
        "schema": "w16_w1a_v2_search_status/v1",
        "run_id": run_id,
        "complete": complete,
        "parity_failed": bool(parity_failed),
        "run_fingerprint": run_fp,
        "resume_phase1_fingerprint": resume_p1_fp,
        "anacross_builder_threads": max(1, int(eff_processes)),
        "device": device,
        "native_fast_chem": native_info,
        "mp_fallback_workers": int(mp_pool.max_workers) if mp_pool is not None else 0,
        "mp_pool_created_before_cuda": bool(mp_pool_created_before_cuda),
        "mp_worker_probe": list(mp_pool.worker_probe) if mp_pool is not None else [],
        "config": {
            "rounds": int(a.rounds),
            "r0_budget": int(r0_keep),
            "r1_keep": int(r1_keep),
            "r2_keep": int(r2_keep),
            "parents_per_round": int(parents_per_round),
            "parents_top": int(parents_top),
            "diversity_tanimoto": float(a.diversity_tanimoto),
            "round_budget": int(r1_keep),
            "guide_mode": str(a.guide_mode),
            "guide_w13_weight": float(a.guide_w13_weight),
            "guide_weights": guide_custom,
            "rerank_top_k": int(a.rerank_top_k),
            "skip_anacross": bool(a.skip_anacross),
        },
        "done_queries": int(n_done),
        "resumed_queries": int(n_resumed),
        "total_queries": int(n_total),
        "total_scored_rows": int(len(search_df)),
        "glacier_sims_run": int(glacier_sims_run),
        "stage_times_s": {k: round(float(v), 3) for k, v in stage_times.items()},
        "wall_seconds": round(wall_s, 2),
        "s_per_query": round(wall_s / max(1, n_done), 2),
        "ms_per_scored_row": round(1000.0 * wall_s / max(1, len(search_df)), 3),
        "peak_rss_mb": round(_rss_mb(), 1),
        "anacross_meta": anacross_meta,
        "stack_telemetry": stack_telemetry,
        "parity_check": parity_report,
        "output_sha256": output_sha256,
        "read_guard_file": "v2_remote_read_guard.json",
        "kaggle_2x_t4_projection": kaggle_2x_t4_proj,
    }
    E.atomic_dump_json(out_dir / "status.json", status)
    C.log(
        f"Finished W1-A v2 search: complete={status['complete']} parity_failed={parity_failed} "
        f"rows={status['total_scored_rows']} wall={status['wall_seconds']}s rss={status['peak_rss_mb']}MB"
    )
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=None, help="Pre-CUDA spawn fallback worker count when native fast_chem is unavailable (default 10 on CUDA, 4 on CPU)")
    ap.add_argument("--glacier-batch-size", type=int, default=64)
    ap.add_argument("--width-preset", default="default", choices=sorted(WIDTH_PRESETS))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--r0-budget", type=int, default=None)
    ap.add_argument("--r0-keep", type=int, default=None, help="Alias for --r0-budget")
    ap.add_argument("--r1-keep", type=int, default=None, help="Round-1 finalist budget (overrides --round-budget)")
    ap.add_argument("--r2-keep", type=int, default=None, help="Round-2 finalist budget (overrides --round-budget)")
    ap.add_argument("--parents-per-round", type=int, default=None)
    ap.add_argument("--parents-top", type=int, default=None)
    ap.add_argument("--diversity-tanimoto", type=float, default=0.75)
    ap.add_argument("--round-budget", type=int, default=None)
    ap.add_argument("--guide-mode", default="fast_3verif", choices=list(ALLOWED_GUIDE_MODES))
    ap.add_argument("--guide-w13-weight", type=float, default=0.015)
    ap.add_argument("--guide-weights", default=None, help="JSON dict or k=v,k=v weights when --guide-mode custom")
    ap.add_argument("--guide-custom-weights", default=None, help="Alias for --guide-weights")
    ap.add_argument("--max-products-per-parent", type=int, default=300)
    ap.add_argument("--crossover-parents", type=int, default=28)
    ap.add_argument("--max-crossover-products", type=int, default=300)
    ap.add_argument("--crossover-budget-s", type=float, default=0.30)
    ap.add_argument("--rerank-top-k", type=int, default=0, help="0 = rerank all Round 0-2 rows")
    ap.add_argument("--parity-n", type=int, default=200)
    ap.add_argument("--skip-anacross", action="store_true")
    ap.add_argument("--no-auto-build-native", action="store_true")
    ap.add_argument("--limit-queries", type=int, default=0)
    ap.add_argument("--budget-seconds", type=int, default=0)
    ap.add_argument("--resume-phase1-fingerprint", default=None, help="Optional 64-hex SHA-256 of a compatible prior Phase-1 checkpoint run (requires verified resume_manifest.json)")
    ap.add_argument("--resume-manifest", type=Path, default=None, help="Optional explicit path to resume_manifest.json (defaults to <out>/resume_manifest.json)")
    ap.add_argument("--partial-tgz", type=Path, default=None, help="Optional path for immediate atomic out_partial.tgz snapshots after Phase 1 and FLARE v1")
    ap.add_argument("--run-id", default=None, help="Optional unique run identifier verified by launcher after download")
    a = ap.parse_args(argv)
    st = run_v2_search(a)
    if st.get("parity_failed"):
        return 3
    return 0 if st["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
