"""Two-phase checkpointed GPU/CPU scorer for `w16-haystack-10k`.

Self-contained remote entry point (ZERO imports from `pipeline.results.*` or `legacy-pipeline/`):
  - Runs strictly inside `ReadGuard`, writing `out/remote_10k_read_guard.json` (`w16_haystack_10k_read_guard/v2`).
  - Computes a deterministic `run_fingerprint` SHA-256 over pack inputs, CLI options, and core scorer code;
    every stage checkpoint writes companion `*.meta.json` (`run_fingerprint`, `n_rows`, `keys_sha256`) and
    refuses stale/mismatched caches on resume.
  - **Phase 1 (Fast Funnel on ALL rows + blind + parity):**
      1. `ens4` via `Tier1FastScorer` (`bf16`/`fp16` on CUDA, `fp32` on CPU)
      2. `W13-C1 v2` via `SubformulaRankerScorer` (`use_amp=True` on CUDA, `mol_batch_size=256`, `spec_batch_size=128`)
      3. `FLARE v2` via `flare.scorer.score_shortlist` (`flare_v2_ema.pt`)
  - **Phase 2 (Full 0.494 4-Verifier on selected rows):**
      - Label-free selection (truth NEVER privileged; `contains_answers: false`):
          * ALL rows for `full_10k_eval == True` (25-query unfiltered calibration slice)
          * ALL rows for `blind__*` (20-query spectrum-blind control)
          * Union of Top-`2,000` by `fast_funnel_score` U Top-`500` by `ens4` for all other queries
          * ALL `reach_spectral` parity rows
      - Checkpointed stages:
          1. `glacier.parquet`: `GLACIER v2` (`batch_size=64`) + `ICEBERG` backfill where NaN
          2. `flare_v1.parquet`: `FLARE v1` (`flare_v1_last.pt`)
          3. `anacross.parquet`: production `orth_anacross.prod_scorer.score_jobs(..., use_amp=False)`
             on ALL main AND ALL 20 blind queries (strict 4-way tautomer-safe `T < 0.72` exclusions!)
  - **Strict Fail-Closed Parity Gate:** verifies ALL 6 required channels (`ens4_mean`, `w13c1_h2`,
    `w13c1_h1_bce`, `flare_v1`, `flare_v2`, `glacier_v2`) + `anacross` coverage, checking row completeness,
    `max_abs_diff`, Pearson `r >= 0.999`, and sign agreement. Raises `RuntimeError` (nonzero exit) on failure!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.haystack_10k import FAST_FUNNEL_WEIGHTS, W13C1_H1_FRAC, ReadGuard  # noqa: E402

ENS4_COLS: tuple[str, ...] = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
ENS4_FILES: tuple[str, ...] = (
    "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "isomer_rank/ranker/sim67.pt",
    "isomer_rank/ranker/final30B.pt",
)
_EXCLUDED_FP_PREFIXES: tuple[str, ...] = (
    "pipeline/results/",
    "pipeline/tests/",
    "pipeline/docs/",
    "pipeline/evaluation/sources/",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _keys_digest(df: pd.DataFrame) -> str:
    """Order-insensitive SHA-256 over `(dataset, molecule_id, key, parity_kind)` rows."""
    h = hashlib.sha256()
    if len(df) == 0:
        return h.hexdigest()
    pk = df["parity_kind"].astype(str) if "parity_kind" in df.columns else pd.Series([""] * len(df))
    tuples = sorted(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["key"].astype(str), pk))
    for d, m, k, p in tuples:
        h.update(f"{d}\t{m}\t{k}\t{p}\n".encode())
    return h.hexdigest()


def compute_run_fingerprint(
    pack_dir: Path,
    cli_opts: Mapping[str, Any],
    *,
    inputs_root: Path | None = None,
    code_root: Path = ROOT,
) -> str:
    """Deterministic SHA-256 covering ALL pack files (manifest, plan, spectra, anacross_ref),
    ALL production `.py` files under `pipeline/` + `combiner_v2.json`, CLI options, and
    checkpoint/input files under `inputs_root` (Round-2 Finding #2)."""
    h = hashlib.sha256()
    h.update(json.dumps(dict(sorted(cli_opts.items())), sort_keys=True, default=str).encode())

    # 1. Every file inside pack_dir (manifest, plan, spectra/*.parquet, anacross_ref/* including ref_structs/reference/ref_meta)
    for p in sorted(f for f in Path(pack_dir).rglob("*") if f.is_file()):
        rel = p.relative_to(pack_dir).as_posix()
        h.update(f"PACK:{rel}:{_sha256_file(p)}\n".encode())

    # 2. Every production .py file under code_root/pipeline/ (excluding results/, tests/, docs/) + combiner_v2.json
    pipe_dir = Path(code_root) / "pipeline"
    if pipe_dir.is_dir():
        for p in sorted(pipe_dir.rglob("*.py")):
            rel = p.relative_to(code_root).as_posix()
            if rel.startswith(_EXCLUDED_FP_PREFIXES):
                continue
            h.update(f"CODE:{rel}:{_sha256_file(p)}\n".encode())
    comb = Path(code_root) / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
    if comb.is_file():
        h.update(f"CONFIG:combiner_v2.json:{_sha256_file(comb)}\n".encode())

    # 3. Inputs/checkpoints referenced by plan.json (or present in inputs_root)
    if inputs_root is not None and Path(inputs_root).is_dir():
        plan_path = Path(pack_dir) / "plan.json"
        listed_rels: list[str] = []
        if plan_path.is_file():
            try:
                plan_data = json.loads(plan_path.read_text())
                listed_rels = [str(f["rel"]) for f in plan_data.get("files", []) if isinstance(f, dict) and f.get("rel")]
            except Exception:
                listed_rels = []
        if listed_rels:
            for rel in sorted(set(listed_rels)):
                ip = Path(inputs_root) / rel
                if ip.is_file():
                    h.update(f"INPUT:{rel}:{_sha256_file(ip)}\n".encode())
        else:
            for ip in sorted(f for f in Path(inputs_root).rglob("*") if f.is_file()):
                rel = ip.relative_to(inputs_root).as_posix()
                h.update(f"INPUT:{rel}:{_sha256_file(ip)}\n".encode())
    return h.hexdigest()


def _write_checkpoint(df: pd.DataFrame, dst: Path, *, run_fp: str, meta_extra: Mapping[str, Any] | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)
    meta = {
        "run_fingerprint": run_fp,
        "n_rows": int(len(df)),
        "keys_sha256": _keys_digest(df),
        **(dict(meta_extra) if meta_extra else {}),
    }
    meta_path = dst.with_suffix(".meta.json")
    tmp_m = meta_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_m, meta_path)


def compute_input_pack_fingerprint(pack_dir: Path, inputs_root: Path | None = None) -> str:
    """Deterministic SHA-256 covering ALL pack files (`manifest.parquet`, `plan.json`, `spectra/*.parquet`,
    `anacross_ref/*`) AND all model checkpoint files under `inputs_root`."""
    h = hashlib.sha256()
    for p in sorted(f for f in Path(pack_dir).rglob("*") if f.is_file()):
        rel = p.relative_to(pack_dir).as_posix()
        h.update(f"PACK:{rel}:{_sha256_file(p)}\n".encode())
    if inputs_root is not None and Path(inputs_root).is_dir():
        plan_path = Path(pack_dir) / "plan.json"
        listed_rels: list[str] = []
        if plan_path.is_file():
            try:
                plan_data = json.loads(plan_path.read_text())
                listed_rels = [str(f["rel"]) for f in plan_data.get("files", []) if isinstance(f, dict) and f.get("rel")]
            except Exception:
                listed_rels = []
        if listed_rels:
            for rel in sorted(set(listed_rels)):
                ip = Path(inputs_root) / rel
                if ip.is_file():
                    h.update(f"INPUT:{rel}:{_sha256_file(ip)}\n".encode())
        else:
            for ip in sorted(f for f in Path(inputs_root).rglob("*") if f.is_file()):
                rel = ip.relative_to(inputs_root).as_posix()
                h.update(f"INPUT:{rel}:{_sha256_file(ip)}\n".encode())
    return h.hexdigest()


def build_resume_manifest(
    out_dir: Path,
    *,
    prior_fp: str,
    pack_dir: Path,
    inputs_root: Path | None,
    cli_opts: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a verifiable `resume_manifest.json` recording `prior_run_fingerprint`,
    `input_pack_fingerprint`, exact `cli_opts`, and SHA-256 + column schema + row count for every
    resumable parquet checkpoint under `out_dir`."""
    files_map: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(out_dir).rglob("*.parquet")):
        if "_glacier_cache" in p.parts:
            continue
        rel = p.relative_to(out_dir).as_posix()
        schema = pq.read_schema(p)
        meta_p = pq.read_metadata(p)
        files_map[rel] = {
            "sha256": _sha256_file(p),
            "n_rows": int(meta_p.num_rows),
            "columns": list(schema.names),
        }
    manifest = {
        "schema": "w16_haystack_10k_resume_manifest/v1",
        "prior_run_fingerprint": str(prior_fp),
        "input_pack_fingerprint": compute_input_pack_fingerprint(pack_dir, inputs_root),
        "cli_opts": {str(k): v for k, v in sorted(cli_opts.items())},
        "files": files_map,
    }
    (Path(out_dir) / "resume_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_resume_manifest(
    out_dir: Path,
    prior_fp: str,
    *,
    expected_input_fp: str,
    expected_cli_opts: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of `resume_manifest.json` before accepting `--resume-prior-fingerprint`."""
    mp = Path(out_dir) / "resume_manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"--resume-prior-fingerprint requires {mp} to validate pack/settings/SHA-256")
    manifest = json.loads(mp.read_text())
    if manifest.get("prior_run_fingerprint") != prior_fp:
        raise RuntimeError(
            f"resume_manifest prior_run_fingerprint mismatch: {manifest.get('prior_run_fingerprint')} != {prior_fp}"
        )
    if manifest.get("input_pack_fingerprint") != expected_input_fp:
        raise RuntimeError(
            f"resume_manifest input_pack_fingerprint mismatch (pack or checkpoints changed!): "
            f"{manifest.get('input_pack_fingerprint')} != {expected_input_fp}"
        )
    want_opts = {str(k): v for k, v in sorted(expected_cli_opts.items())}
    got_opts = {str(k): v for k, v in sorted((manifest.get("cli_opts") or {}).items())}
    if got_opts != want_opts:
        raise RuntimeError(f"resume_manifest cli_opts mismatch (settings changed!): {got_opts} != {want_opts}")
    return manifest


def checkpoint_valid(
    dst: Path,
    *,
    expected_fp: str,
    accepted_fps: set[str] | frozenset[str] | None = None,
    expected_rows: int | None = None,
    expected_keys_sha256: str | None = None,
    resume_manifest: Mapping[str, Any] | None = None,
    out_root: Path | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Verify companion `*.meta.json` AND actual parquet contents on disk against `expected_fp`
    (or explicit `accepted_fps`), row count, and key digest. When reusing a prior-fingerprint
    checkpoint, also enforces exact SHA-256 + column schema + row count from `resume_manifest`."""
    meta_path = dst.with_suffix(".meta.json")
    if not dst.is_file() or not meta_path.is_file():
        return False, None
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return False, None
    valid_fps = set(accepted_fps) if accepted_fps is not None else {expected_fp}
    valid_fps.add(expected_fp)
    fp_got = meta.get("run_fingerprint")
    if fp_got not in valid_fps:
        return False, meta
    if expected_rows is not None and int(meta.get("n_rows", -1)) != int(expected_rows):
        return False, meta
    if expected_keys_sha256 is not None and meta.get("keys_sha256") != expected_keys_sha256:
        return False, meta
    # If reusing via prior fingerprint, require exact SHA-256 + schema + row count in resume_manifest!
    prior_entry: Mapping[str, Any] | None = None
    if fp_got != expected_fp:
        if resume_manifest is None or out_root is None:
            return False, meta
        try:
            rel = dst.resolve().relative_to(Path(out_root).resolve()).as_posix()
        except ValueError:
            return False, meta
        prior_entry = (resume_manifest.get("files") or {}).get(rel)
        if not isinstance(prior_entry, Mapping):
            return False, meta
        if _sha256_file(dst) != prior_entry.get("sha256"):
            return False, meta
    # Read actual parquet contents and recompute row count + keys_sha256 (+ schema check if prior)
    try:
        df = pd.read_parquet(dst)
    except Exception:
        return False, meta
    actual_rows = int(len(df))
    actual_keys_sha = _keys_digest(df)
    if actual_rows != int(meta.get("n_rows", -1)) or actual_keys_sha != meta.get("keys_sha256"):
        return False, meta
    if expected_rows is not None and actual_rows != int(expected_rows):
        return False, meta
    if expected_keys_sha256 is not None and actual_keys_sha != expected_keys_sha256:
        return False, meta
    if prior_entry is not None:
        if actual_rows != int(prior_entry.get("n_rows", -1)):
            return False, meta
        if list(df.columns) != list(prior_entry.get("columns", [])):
            return False, meta
    return True, meta


def write_partial_snapshot(out_dir: Path, *, label: str) -> None:
    """Atomically snapshot `out_dir` to `<out_dir.parent>/out_partial.tgz` (excluding `_glacier_cache`
    and `*.tmp`) using a unique PID+UUID temp file + `flock` coordination so it never collides with
    the launcher's background sync loop."""
    import fcntl
    import tarfile
    import uuid

    lock_path = out_dir.parent / ".out_partial.lock"
    dst = out_dir.parent / "out_partial.tgz"
    tmp = out_dir.parent / f"out_partial.{os.getpid()}.{uuid.uuid4().hex[:8]}.tgz.tmp"
    t0 = time.time()
    try:
        with open(lock_path, "wb") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                with tarfile.open(tmp, "w:gz") as tf:
                    for p in sorted(out_dir.rglob("*")):
                        if not p.is_file():
                            continue
                        rel = p.relative_to(out_dir).as_posix()
                        if "_glacier_cache" in p.parts or rel.endswith(".tmp"):
                            continue
                        tf.add(p, arcname=f"out/{rel}")
                os.replace(tmp, dst)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        _log(f"  [snapshot {label}] wrote {dst.name} ({dst.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s)")
    except Exception as exc:
        _log(f"  [snapshot {label}] warning: {exc}")
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return out
    mu = float(np.mean(vals[fin]))
    sd = float(np.std(vals[fin]))
    if sd <= 1e-12:
        return out
    out[fin] = (vals[fin] - mu) / sd
    return out


def compute_fast_funnel_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-query `w13c1_shipped` (`0.75*z(h2) + 0.25*z(h1)`) and `fast_funnel_score`
    (`0.25*z(ens4) + 0.45*z(flare_v2) + 0.30*z(w13c1_shipped)`), strictly label-free, 0 fitted weights."""
    out = df.copy()
    n = len(out)
    w13_ship = np.full(n, np.nan, dtype=np.float64)
    funnel = np.full(n, np.nan, dtype=np.float64)

    non_par = out["parity_kind"].astype(str) == ""
    ens4 = pd.to_numeric(out["ens4"], errors="coerce").to_numpy(dtype=np.float64)
    fl2 = pd.to_numeric(out["flare_v2"], errors="coerce").to_numpy(dtype=np.float64)
    h2 = pd.to_numeric(out["w13c1_h2"], errors="coerce").to_numpy(dtype=np.float64)
    h1 = pd.to_numeric(out["w13c1_h1_bce"], errors="coerce").to_numpy(dtype=np.float64)

    w_e = FAST_FUNNEL_WEIGHTS["ens4"]
    w_f = FAST_FUNNEL_WEIGHTS["flare_v2"]
    w_w = FAST_FUNNEL_WEIGHTS["w13c1_shipped"]

    sub_idx = np.flatnonzero(non_par)
    if len(sub_idx):
        groups = out.iloc[sub_idx].groupby(["dataset", "molecule_id"], sort=False).indices
        for local_ix in groups.values():
            ix = sub_idx[np.asarray(local_ix, dtype=np.int64)]
            z_e = _zscore_1d(ens4[ix])
            z_f = _zscore_1d(fl2[ix])
            z_h2 = _zscore_1d(h2[ix])
            z_h1 = _zscore_1d(h1[ix])
            ws = (1.0 - W13C1_H1_FRAC) * z_h2 + W13C1_H1_FRAC * z_h1
            w13_ship[ix] = ws
            z_ws = _zscore_1d(ws)
            funnel[ix] = w_e * z_e + w_f * z_f + w_w * z_ws

    out["w13c1_shipped"] = w13_ship
    out["fast_funnel_score"] = funnel
    return out


def select_phase2_mask(
    phase1: pd.DataFrame,
    *,
    top_funnel: int = 2000,
    top_ens4: int = 500,
) -> np.ndarray:
    """Strictly label-free Phase-2 selection mask (truth is NEVER privileged!).
      - `parity_kind == 'reach_spectral'` -> True
      - `parity_kind == 'known_w13c1'` -> False
      - `full_10k_eval == True` -> True (ALL 10,000 rows for 25 calibration queries)
      - `molecule_id.startswith('blind__')` -> True (ALL rows for 20 blind queries)
      - All other queries -> Top-`top_funnel` by `fast_funnel_score` U Top-`top_ens4` by `ens4`
        (deterministic tie-break by ascending `key`).
    """
    n = len(phase1)
    mask = np.zeros(n, dtype=bool)
    pk = phase1["parity_kind"].astype(str).to_numpy()
    mask[pk == "reach_spectral"] = True

    non_par = pk == ""
    full_eval = phase1["full_10k_eval"].astype(bool).to_numpy()
    is_blind = phase1["molecule_id"].astype(str).str.startswith("blind__").to_numpy()

    mask[non_par & (full_eval | is_blind)] = True

    rem_idx = np.flatnonzero(non_par & (~full_eval) & (~is_blind))
    if len(rem_idx):
        ff = pd.to_numeric(phase1["fast_funnel_score"], errors="coerce").to_numpy(dtype=np.float64)
        e4 = pd.to_numeric(phase1["ens4"], errors="coerce").to_numpy(dtype=np.float64)
        keys = phase1["key"].astype(str).to_numpy()

        groups = phase1.iloc[rem_idx].groupby(["dataset", "molecule_id"], sort=False).indices
        for local_ix in groups.values():
            ix = rem_idx[np.asarray(local_ix, dtype=np.int64)]
            k_q = keys[ix]
            ff_q = np.where(np.isfinite(ff[ix]), ff[ix], -np.inf)
            e4_q = np.where(np.isfinite(e4[ix]), e4[ix], -np.inf)

            ord_f = np.lexsort((k_q, -ff_q))[: min(top_funnel, len(ix))]
            ord_e = np.lexsort((k_q, -e4_q))[: min(top_ens4, len(ix))]
            mask[ix[ord_f]] = True
            mask[ix[ord_e]] = True

    return mask


# -------------------------------------------------------------------------------------- Strict Fail-Closed Parity Gate
def _check_channel_parity(
    got: np.ndarray,
    ref: np.ndarray,
    *,
    n_expected: int,
    max_abs_tol: float | None = None,
    dist_rule: Mapping[str, float] | None = None,
    min_pearson: float = 0.999,
    min_sign_agree: float = 0.99,
) -> dict[str, Any]:
    """Fail-closed parity check for one channel: completeness, finiteness, max_abs/dist, Pearson r, sign agreement."""
    fin = np.isfinite(got) & np.isfinite(ref)
    n_fin = int(fin.sum())
    n_got = int(len(got))
    rec: dict[str, Any] = {
        "n_expected": int(n_expected),
        "n_matched": n_got,
        "n_finite": n_fin,
        "passed": False,
        "reasons": [],
    }
    if n_expected <= 0:
        rec["reasons"].append("zero_expected_rows")
        return rec
    if n_got != n_expected or n_fin != n_expected:
        rec["reasons"].append(f"incomplete_or_nan: finite={n_fin}/{n_expected}")
        return rec

    g = got[fin].astype(np.float64)
    r = ref[fin].astype(np.float64)
    diff = np.abs(g - r)
    rec["max_abs"] = float(np.max(diff))
    rec["median_abs"] = float(np.median(diff))
    rec["p95_abs"] = float(np.quantile(diff, 0.95))

    # Pearson r
    if float(np.std(r)) > 1e-12 and float(np.std(g)) > 1e-12:
        pr = float(np.corrcoef(g, r)[0, 1])
    elif np.allclose(g, r, atol=1e-12):
        pr = 1.0
    else:
        pr = 0.0
    rec["pearson_r"] = pr
    if not np.isfinite(pr) or pr < min_pearson:
        rec["reasons"].append(f"pearson_r={pr:.6f} < {min_pearson}")

    # Sign agreement on non-tiny reference values (|ref| >= 1e-3) catches small sign-flipped scores!
    sig = np.abs(r) >= 1e-3
    if sig.any():
        agree = float(np.mean(np.sign(g[sig]) == np.sign(r[sig])))
        rec["sign_agreement"] = agree
        if agree < min_sign_agree:
            rec["reasons"].append(f"sign_agreement={agree:.4f} < {min_sign_agree}")
    else:
        rec["sign_agreement"] = 1.0

    if dist_rule is not None:
        rec["rule"] = dict(dist_rule)
        if rec["median_abs"] > dist_rule["median"]:
            rec["reasons"].append(f"median_abs={rec['median_abs']:.6g} > {dist_rule['median']}")
        if rec["p95_abs"] > dist_rule["p95"]:
            rec["reasons"].append(f"p95_abs={rec['p95_abs']:.6g} > {dist_rule['p95']}")
        if rec["max_abs"] > dist_rule["max"]:
            rec["reasons"].append(f"max_abs={rec['max_abs']:.6g} > {dist_rule['max']}")
    elif max_abs_tol is not None:
        rec["max_abs_tol"] = float(max_abs_tol)
        if rec["max_abs"] > max_abs_tol:
            rec["reasons"].append(f"max_abs={rec['max_abs']:.6g} > {max_abs_tol}")

    rec["passed"] = len(rec["reasons"]) == 0
    return rec


def expected_anacross_frame(p2_df: pd.DataFrame) -> pd.DataFrame:
    """Return the exact non-parity Phase-2 rows belonging to queries with >= 2 candidates
    (minimum required to form an F7-AnaCross slate; excludes 0-decoy qid=639)."""
    if len(p2_df) == 0:
        return p2_df.iloc[:0].copy()
    non_par = p2_df[p2_df["parity_kind"].astype(str) == ""] if "parity_kind" in p2_df.columns else p2_df
    if len(non_par) == 0:
        return non_par.copy()
    counts = non_par.groupby(["dataset", "molecule_id"])["key"].transform("size")
    return non_par[counts >= 2].reset_index(drop=True)


def strict_parity_report(
    manifest: pd.DataFrame,
    phase1: pd.DataFrame | None,
    glacier: pd.DataFrame | None,
    flare_v1: pd.DataFrame | None,
    anacross: pd.DataFrame | None,
    *,
    expected_anacross: pd.DataFrame | None = None,
    is_cuda: bool = False,
) -> dict[str, Any]:
    """Fail-closed parity gate over ALL 6 required channels (`ens4_mean`, `w13c1_h2`, `w13c1_h1_bce`,
    `flare_v1`, `flare_v2`, `glacier_v2`) PLUS `anacross` finite coverage (Finding #3)."""
    k4 = ["dataset", "molecule_id", "key", "smiles"]
    channels: dict[str, Any] = {}

    kn_man = manifest[manifest["parity_kind"].astype(str) == "known_w13c1"]
    rs_man = manifest[manifest["parity_kind"].astype(str) == "reach_spectral"]
    n_kn = int(len(kn_man))
    n_rs = int(len(rs_man))

    # 1-2. W13-C1 channels (w13c1_h2, w13c1_h1_bce)
    # Note: w13c1_h1_bce is an unnormalized summed BCE logit spanning [-488, +180] (std ~ 130);
    # on CUDA (L4 TF32/bf16 vs A100/CPU reference) a ~0.2% relative drift is ~1.6 absolute, so
    # scale-normalize its CUDA tolerance to 0.02 * std(ref) while still enforcing r >= 0.9999 & sign_agreement == 1.0.
    w13_h2_tol = 2.5e-3 if is_cuda else 1e-3
    if phase1 is not None and len(phase1):
        p1_kn = phase1[phase1["parity_kind"].astype(str) == "known_w13c1"].drop_duplicates(k4)
        m_kn = kn_man.merge(p1_kn[k4 + ["w13c1_h2", "w13c1_h1_bce"]], on=k4, how="left")
        ref_h1 = (
            pd.to_numeric(m_kn["ref_w13c1_h1_bce"], errors="coerce").to_numpy(np.float64)
            if "ref_w13c1_h1_bce" in m_kn.columns
            else np.full(len(m_kn), np.nan)
        )
        ref_h1_fin = ref_h1[np.isfinite(ref_h1)]
        ref_h1_std = float(np.std(ref_h1_fin)) if len(ref_h1_fin) > 1 else 0.0
        h1_tol = max(1e-3, 0.02 * ref_h1_std) if is_cuda else 1e-4
        channels["w13c1_h2"] = _check_channel_parity(
            pd.to_numeric(m_kn["w13c1_h2"], errors="coerce").to_numpy(np.float64),
            pd.to_numeric(m_kn["ref_w13c1_h2"], errors="coerce").to_numpy(np.float64) if "ref_w13c1_h2" in m_kn.columns else np.full(len(m_kn), np.nan),
            n_expected=n_kn,
            max_abs_tol=w13_h2_tol,
            min_pearson=0.9999 if is_cuda else 0.999,
            min_sign_agree=1.0,
        )
        channels["w13c1_h1_bce"] = _check_channel_parity(
            pd.to_numeric(m_kn["w13c1_h1_bce"], errors="coerce").to_numpy(np.float64),
            ref_h1,
            n_expected=n_kn,
            max_abs_tol=h1_tol,
            min_pearson=0.9999 if is_cuda else 0.999,
            min_sign_agree=1.0,
        )
    else:
        channels["w13c1_h2"] = {"n_expected": n_kn, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["phase1_missing"]}
        channels["w13c1_h1_bce"] = {"n_expected": n_kn, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["phase1_missing"]}

    # 3. ens4_mean + 4. flare_v2 (from phase1)
    ens4_tol = 1e-3 if is_cuda else 1e-4
    if phase1 is not None and len(phase1):
        p1_rs = phase1[phase1["parity_kind"].astype(str) == "reach_spectral"].drop_duplicates(k4).copy()
        if all(c in p1_rs.columns for c in ENS4_COLS):
            p1_rs["ens4_mean"] = np.mean(np.stack([pd.to_numeric(p1_rs[c], errors="coerce").to_numpy(np.float64) for c in ENS4_COLS], axis=0), axis=0)
        else:
            p1_rs["ens4_mean"] = np.nan
        m_rs1 = rs_man.merge(p1_rs[k4 + ["ens4_mean", "flare_v2"]], on=k4, how="left")
        channels["ens4_mean"] = _check_channel_parity(
            pd.to_numeric(m_rs1["ens4_mean"], errors="coerce").to_numpy(np.float64),
            pd.to_numeric(m_rs1["ref_ens4_mean"], errors="coerce").to_numpy(np.float64) if "ref_ens4_mean" in m_rs1.columns else np.full(len(m_rs1), np.nan),
            n_expected=n_rs,
            max_abs_tol=ens4_tol,
            min_sign_agree=1.0,
        )
        channels["flare_v2"] = _check_channel_parity(
            pd.to_numeric(m_rs1["flare_v2"], errors="coerce").to_numpy(np.float64),
            pd.to_numeric(m_rs1["ref_flare_v2"], errors="coerce").to_numpy(np.float64) if "ref_flare_v2" in m_rs1.columns else np.full(len(m_rs1), np.nan),
            n_expected=n_rs,
            max_abs_tol=2e-3,
            min_sign_agree=1.0,
        )
    else:
        channels["ens4_mean"] = {"n_expected": n_rs, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["phase1_missing"]}
        channels["flare_v2"] = {"n_expected": n_rs, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["phase1_missing"]}

    # 5. flare_v1
    if flare_v1 is not None and len(flare_v1):
        f1_rs = flare_v1[flare_v1["parity_kind"].astype(str) == "reach_spectral"].drop_duplicates(k4)
        m_f1 = rs_man.merge(f1_rs[k4 + ["flare_v1"]], on=k4, how="left")
        channels["flare_v1"] = _check_channel_parity(
            pd.to_numeric(m_f1["flare_v1"], errors="coerce").to_numpy(np.float64),
            pd.to_numeric(m_f1["ref_flare_v1"], errors="coerce").to_numpy(np.float64) if "ref_flare_v1" in m_f1.columns else np.full(len(m_f1), np.nan),
            n_expected=n_rs,
            max_abs_tol=2e-3,
            min_sign_agree=1.0,
        )
    else:
        channels["flare_v1"] = {"n_expected": n_rs, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["flare_v1_missing"]}

    # 6. glacier_v2
    if glacier is not None and len(glacier):
        gl_rs = glacier[glacier["parity_kind"].astype(str) == "reach_spectral"].drop_duplicates(k4)
        m_gl = rs_man.merge(gl_rs[k4 + ["glacier_v2"]], on=k4, how="left")
        channels["glacier_v2"] = _check_channel_parity(
            pd.to_numeric(m_gl["glacier_v2"], errors="coerce").to_numpy(np.float64),
            pd.to_numeric(m_gl["ref_glacier_v2"], errors="coerce").to_numpy(np.float64) if "ref_glacier_v2" in m_gl.columns else np.full(len(m_gl), np.nan),
            n_expected=n_rs,
            dist_rule={"median": 5e-4 if is_cuda else 1e-4, "p95": 2e-3, "max": 1e-2},
            min_pearson=0.9999 if is_cuda else 0.999,
            min_sign_agree=1.0,
        )
    else:
        channels["glacier_v2"] = {"n_expected": n_rs, "n_matched": 0, "n_finite": 0, "passed": False, "reasons": ["glacier_missing"]}

    # 7. AnaCross complete (dataset, molecule_id, key) coverage & 100% finiteness check (Round-2 Finding #1)
    if anacross is not None and len(anacross) and "anacross_pot" in anacross.columns:
        pot_vals = pd.to_numeric(anacross["anacross_pot"], errors="coerce").to_numpy(np.float64)
        fin_mask = np.isfinite(pot_vals)
        is_blind_a = anacross["molecule_id"].astype(str).str.startswith("blind__").to_numpy()
        n_main_rows = int((~is_blind_a).sum())
        n_main_fin = int((fin_mask & (~is_blind_a)).sum())
        n_main_nan = n_main_rows - n_main_fin
        n_blind_rows = int(is_blind_a.sum())
        n_blind_fin = int((fin_mask & is_blind_a).sum())
        n_blind_nan = n_blind_rows - n_blind_fin

        has_blind_in_man = bool(manifest["molecule_id"].astype(str).str.startswith("blind__").any())
        ana_reasons: list[str] = []
        if n_main_fin == 0:
            ana_reasons.append("zero_finite_main_anacross_rows")
        if n_main_nan > 0:
            ana_reasons.append(f"nonfinite_main_anacross_rows={n_main_nan}")
        if has_blind_in_man and n_blind_fin == 0:
            ana_reasons.append("zero_finite_blind_anacross_rows")
        if n_blind_nan > 0:
            ana_reasons.append(f"nonfinite_blind_anacross_rows={n_blind_nan}")

        missing_main = 0
        missing_blind = 0
        if expected_anacross is not None and len(expected_anacross):
            exp_df = expected_anacross_frame(expected_anacross)
            got_fin_keys = set(
                zip(
                    anacross.loc[fin_mask, "dataset"].astype(str),
                    anacross.loc[fin_mask, "molecule_id"].astype(str),
                    anacross.loc[fin_mask, "key"].astype(str),
                )
            )
            exp_blind_mask = exp_df["molecule_id"].astype(str).str.startswith("blind__").to_numpy()
            exp_main_keys = set(
                zip(
                    exp_df.loc[~exp_blind_mask, "dataset"].astype(str),
                    exp_df.loc[~exp_blind_mask, "molecule_id"].astype(str),
                    exp_df.loc[~exp_blind_mask, "key"].astype(str),
                )
            )
            exp_blind_keys = set(
                zip(
                    exp_df.loc[exp_blind_mask, "dataset"].astype(str),
                    exp_df.loc[exp_blind_mask, "molecule_id"].astype(str),
                    exp_df.loc[exp_blind_mask, "key"].astype(str),
                )
            )
            missing_main = len(exp_main_keys - got_fin_keys)
            missing_blind = len(exp_blind_keys - got_fin_keys)
            if missing_main > 0:
                ana_reasons.append(f"missing_main_anacross_keys={missing_main}")
            if missing_blind > 0:
                ana_reasons.append(f"missing_blind_anacross_keys={missing_blind}")

        channels["anacross"] = {
            "n_rows": int(len(anacross)),
            "n_main_finite": n_main_fin,
            "n_main_nan": n_main_nan,
            "n_blind_finite": n_blind_fin,
            "n_blind_nan": n_blind_nan,
            "missing_main_keys": int(missing_main),
            "missing_blind_keys": int(missing_blind),
            "passed": len(ana_reasons) == 0,
            "reasons": ana_reasons,
        }
    else:
        channels["anacross"] = {
            "n_rows": 0,
            "n_main_finite": 0,
            "n_main_nan": 0,
            "n_blind_finite": 0,
            "n_blind_nan": 0,
            "missing_main_keys": 0,
            "missing_blind_keys": 0,
            "passed": False,
            "reasons": ["anacross_missing"],
        }

    required = ("ens4_mean", "w13c1_h2", "w13c1_h1_bce", "flare_v1", "flare_v2", "glacier_v2", "anacross")
    passed = all(channels.get(ch, {}).get("passed") is True for ch in required)
    return {"channels": channels, "required": list(required), "passed": bool(passed)}


# -------------------------------------------------------------------------------------- Pre-CUDA spawn MP workers
def _worker_init_rdkit() -> None:
    """Silence RDKit logs and cap BLAS/OMP threads inside spawn featurization workers."""
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _worker_ens4_fp_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Python fallback for `ens4` CSR fingerprints (0.0 bit-identical to `fast_chem.batch_tier1_featurize`)."""
    from pipeline.isomer_rank.fingerprint import fingerprint as ens4_fp

    n = len(smis)
    lens = np.full(n, -1, dtype=np.int32)
    idx_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    for i, s in enumerate(smis):
        if isinstance(s, str) and s:
            efp = ens4_fp(s)
            if efp is not None:
                lens[i] = len(efp[0])
                idx_parts.append(efp[0])
                cnt_parts.append(efp[1])
    e_idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.uint16)
    e_cnt = np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, dtype=np.uint16)
    return lens, e_idx, e_cnt


def _worker_w13_feat_chunk(smis: list[str]) -> list[tuple[str, dict[str, Any] | None, np.ndarray | None]]:
    """Exact Python fallback for W13-C1 compact graph + packed fp5286 (0.0 bit-identical to `SubformulaRankerScorer`)."""
    from pipeline.flare.graph_data import featurize_compact_graph
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    from pipeline.subformula_ranker.scorer import _pack_fp5286

    out: list[tuple[str, dict[str, Any] | None, np.ndarray | None]] = []
    for smi in smis:
        if not smi:
            out.append((smi, None, None))
            continue
        g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
        if g is None:
            out.append((smi, None, None))
            continue
        out.append((smi, g, _pack_fp5286(compute_fp_5286(smi))))
    return out


def featurize_ens4_mp(
    uniq_list: list[str],
    *,
    feat_pool: ProcessPoolExecutor | None = None,
    n_threads: int = 4,
    subchunk: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Featurize unique SMILES for `ens4`: native C++20/OpenMP when available, else pre-CUDA spawn MP pool."""
    from pipeline import fast_chem

    if not uniq_list:
        return np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)
    if fast_chem.has_tier1_native() and os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", "") != "1":
        feat = fast_chem.batch_tier1_featurize(uniq_list, include_compkey=False, n_threads=n_threads)
        return feat["ens4"]
    if feat_pool is None or len(uniq_list) < subchunk:
        return _worker_ens4_fp_chunk(uniq_list)
    tasks = [uniq_list[i : i + subchunk] for i in range(0, len(uniq_list), subchunk)]
    parts = list(feat_pool.map(_worker_ens4_fp_chunk, tasks))
    lens = np.concatenate([p[0] for p in parts])
    idx = np.concatenate([p[1] for p in parts]) if any(len(p[1]) for p in parts) else np.zeros(0, np.uint16)
    cnt = np.concatenate([p[2] for p in parts]) if any(len(p[2]) for p in parts) else np.zeros(0, np.uint16)
    return lens, idx, cnt


def prepopulate_w13c1_cache_mp(
    w13_scorer: Any,
    uniq_smis: Sequence[str],
    *,
    feat_pool: ProcessPoolExecutor | None = None,
    subchunk: int = 512,
) -> None:
    """When native `fast_chem` is unavailable (e.g., Colab Python 3.13 / rdkit 2026.09), featurize
    unique SMILES across the pre-CUDA `spawn` MP pool and encode them into `w13_scorer._smi_cache`
    in GPU/CPU batches, eliminating 1-core RDKit bottlenecks with exact parity."""
    from pipeline import fast_chem
    from pipeline.amp_utils import amp_context, is_bit_exact
    from pipeline.flare.graph_data import collate_compact_graphs, move_graph_batch
    from pipeline.gpu_accel import LengthBucketPlanner

    if fast_chem.is_available() and os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", "") != "1":
        return
    missing = [s for s in dict.fromkeys(uniq_smis) if s not in w13_scorer._smi_cache]
    if not missing:
        return

    if feat_pool is not None and len(missing) >= subchunk:
        tasks = [missing[i : i + subchunk] for i in range(0, len(missing), subchunk)]
        results = [item for part in feat_pool.map(_worker_w13_feat_chunk, tasks) for item in part]
    else:
        results = _worker_w13_feat_chunk(missing)

    valid_smis: list[str] = []
    valid_graphs: list[dict[str, Any]] = []
    valid_fps: list[np.ndarray] = []
    for smi, g, fp_packed in results:
        if g is None or fp_packed is None:
            w13_scorer._smi_cache[smi] = None
        else:
            valid_smis.append(smi)
            valid_graphs.append(g)
            valid_fps.append(fp_packed)
    if not valid_graphs:
        return

    use_bucket = w13_scorer.length_bucket and (not is_bit_exact(w13_scorer.bit_exact))
    if use_bucket:
        planner = LengthBucketPlanner(
            lengths=[int(g["num_atoms"]) for g in valid_graphs],
            batch_size=w13_scorer.mol_batch_size,
            tie_breakers=valid_smis,
        )
        batches = planner.batches
    else:
        batches = [
            list(range(i, min(i + w13_scorer.mol_batch_size, len(valid_graphs))))
            for i in range(0, len(valid_graphs), w13_scorer.mol_batch_size)
        ]

    with torch.inference_mode(), amp_context(
        w13_scorer.device, use_amp=(w13_scorer.amp_dtype is not None), bit_exact=w13_scorer.bit_exact
    ):
        for b_idx in batches:
            gb = move_graph_batch(collate_compact_graphs([valid_graphs[k] for k in b_idx]), w13_scorer.device)
            enc = w13_scorer.model.encode_molecules(gb)
            atom_toks = enc["atom_tokens"].to(torch.float16).cpu().numpy()
            atom_mask = enc["atom_mask"].cpu().numpy()
            g_vecs = enc["global_vec"].to(torch.float16).cpu().numpy()
            for j, orig_k in enumerate(b_idx):
                n_atoms = int(atom_mask[j].sum())
                w13_scorer._smi_cache[valid_smis[orig_k]] = (
                    np.ascontiguousarray(atom_toks[j, :n_atoms]),
                    np.ascontiguousarray(g_vecs[j]),
                    valid_fps[orig_k],
                )


def partition_phase1_chunks(man: pd.DataFrame, *, chunk_queries: int = 10) -> list[np.ndarray]:
    """Partition manifest row indices into deterministic `chunk_queries`-query chunks strictly by
    `(dataset, molecule_id)` so main and parity rows of the SAME `(dataset, molecule_id)` NEVER
    split across chunks (0 split queries!). Blind queries (`blind__*`) are placed in the final chunk(s)."""
    if len(man) == 0:
        return []
    groups = man.groupby(["dataset", "molecule_id"], sort=False).indices
    main_q = sorted(k for k in groups if not str(k[1]).startswith("blind__"))
    blind_q = sorted(k for k in groups if str(k[1]).startswith("blind__"))

    step = max(1, int(chunk_queries))
    chunks: list[np.ndarray] = []
    for i in range(0, len(main_q), step):
        batch_q = main_q[i : i + step]
        ix = np.concatenate([np.asarray(groups[qk], dtype=np.int64) for qk in batch_q])
        ix.sort()
        chunks.append(ix)
    if blind_q:
        ix_b = np.concatenate([np.asarray(groups[qk], dtype=np.int64) for qk in blind_q])
        ix_b.sort()
        chunks.append(ix_b)
    return chunks


def recompute_full_ens4_and_funnel(p1: pd.DataFrame) -> pd.DataFrame:
    """Recompute `ens4` (`combine_checkpoint_cosines(..., mode='zscore_mean')` per dataset) and
    `fast_funnel_score` once over the full concatenated `p1` DataFrame so chunked vs unchunked
    scoring is 0.0 bit-identical."""
    from pipeline.isomer_rank import scorers

    out = p1.copy()
    ens4_full = np.full(len(out), np.nan, dtype=np.float64)
    for _ds, g_idx in out.groupby("dataset", sort=True).indices.items():
        ix = np.asarray(g_idx, dtype=np.int64)
        sub_mids = out["molecule_id"].iloc[ix].astype(str).to_numpy()
        mols = sorted(set(sub_mids.tolist()))
        mol_to_i = {m: i for i, m in enumerate(mols)}
        mol_arr = np.array([mol_to_i[m] for m in sub_mids], dtype=np.int64)
        parts_ds = [pd.to_numeric(out[c].iloc[ix], errors="coerce").to_numpy(dtype=np.float64) for c in ENS4_COLS]
        ens4_full[ix] = scorers.combine_checkpoint_cosines(parts_ds, mol_arr, mode="zscore_mean")
    out["ens4"] = ens4_full
    return compute_fast_funnel_columns(out)


# -------------------------------------------------------------------------------------- Phase 1 scorers
def score_ens4_fast(
    df: pd.DataFrame,
    spectra3_of: Mapping[str, Path],
    inputs_root: Path,
    *,
    device: str,
    n_threads: int = 4,
    feat_pool: ProcessPoolExecutor | None = None,
    t1_scorer: Any | None = None,
    precomputed_q_embs: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score `ens4` (4 checkpoints + combined `ens4`) via `Tier1FastScorer` (fast bf16/fp16 on CUDA, fp32 on CPU)."""
    from pipeline.isomer_rank import contrastive, scorers
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.tier1_fast.scorer import Tier1FastScorer

    t0 = time.time()
    rk_paths = [inputs_root / rel for rel in ENS4_FILES]
    is_cuda = device.startswith("cuda")
    cuda_prec = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if is_cuda else "fp32"

    own_t1 = t1_scorer is None
    if own_t1:
        t1_scorer = Tier1FastScorer(
            rk_paths,
            device=device,
            bit_exact=False,
            cuda_precision=cuda_prec,
            n_threads=n_threads,
            torch_threads=n_threads if not is_cuda else None,
        )

    n_rows = len(df)
    cos_cols = {c: np.full(n_rows, np.nan, dtype=np.float64) for c in ENS4_COLS}
    ens4_out = np.full(n_rows, np.nan, dtype=np.float64)

    t_feat = time.time()
    uniq_smis, inv_smi = np.unique(df["smiles"].astype(str).to_numpy(dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    lens, idx, cnt = featurize_ens4_mp(uniq_list, feat_pool=feat_pool, n_threads=n_threads)
    feat_s = time.time() - t_feat

    t_emb = time.time()
    embs = t1_scorer.embed_ens4_from_sparse(lens, idx, cnt)
    emb_s = time.time() - t_emb

    t_cos = time.time()
    rk_models = None if precomputed_q_embs is not None else [contrastive.Ranker(p, device=device, threads=n_threads) for p in rk_paths]
    for ds, g_idx in df.groupby("dataset", sort=True).indices.items():
        ds_s = str(ds)
        ix = np.asarray(g_idx, dtype=np.int64)
        sub_mids = df["molecule_id"].iloc[ix].astype(str).to_numpy()
        mols = sorted(set(sub_mids.tolist()))
        mol_to_i = {m: i for i, m in enumerate(mols)}
        n_mol = len(mols)

        if precomputed_q_embs is not None and ds_s in precomputed_q_embs:
            q_info = precomputed_q_embs[ds_s]
            all_mol_to_i = q_info["mol_to_i"]
            spec_of_all = q_info["spec_of"]
            w_all = q_info["w_all"]
            q_embs = q_info["q_embs"]
            used_list_all = q_info["used_list"]
            spec_of = [spec_of_all[all_mol_to_i[m]] for m in mols]
            used_list = [[used_list_all[k_r][all_mol_to_i[m]] for m in mols] for k_r in range(len(ENS4_COLS))]
        else:
            assert rk_models is not None
            spec_rk = read_spectra(Path(spectra3_of[ds_s]), mols, ranker_columns=True)
            smol = np.asarray(spec_rk["mol"], np.int64)
            has_peaks = np.diff(spec_rk["off"]) > 0
            s_ord = np.argsort(smol, kind="stable")
            per = np.bincount(smol, minlength=n_mol)
            first = np.r_[0, np.cumsum(per)]
            spec_of = [s_ord[first[m] : first[m + 1]] for m in range(n_mol)]
            w_all = contrastive.adduct_weights(spec_rk["adduct"], "formate_equal")
            q_embs = []
            used_list = []
            for r in rk_models:
                q = np.asarray(r.embed_spectra(*contrastive.query_inputs(spec_rk)), np.float32)
                fin = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)
                q_embs.append(q)
                used_list.append([contrastive.used_spectra(has_peaks[sp], fin[sp]) for sp in spec_of])

        mol_arr = np.array([mol_to_i[m] for m in sub_mids], dtype=np.int64)
        for m_i in range(n_mol):
            m_pos = np.flatnonzero(mol_arr == m_i)
            if len(m_pos) == 0:
                continue
            rows_m = ix[m_pos]
            smi_codes = inv_smi[rows_m]
            sp = spec_of[m_i]
            if len(sp) == 0:
                continue
            for k_r, col in enumerate(ENS4_COLS):
                u = used_list[k_r][m_i]
                if not u.any():
                    continue
                sp_u = sp[u]
                qm = q_embs[k_r][sp_u]
                em = embs[k_r][smi_codes]
                sims = qm @ em.T
                cos_cols[col][rows_m] = contrastive.weighted_mean(sims, w_all[sp_u], capped=False)

        parts_ds = [cos_cols[c][ix] for c in ENS4_COLS]
        ens4_out[ix] = scorers.combine_checkpoint_cosines(parts_ds, mol_arr, mode="zscore_mean")

    if rk_models is not None:
        del rk_models
    if own_t1:
        del t1_scorer
    del embs
    if is_cuda:
        torch.cuda.empty_cache()

    cos_s = time.time() - t_cos
    total_s = time.time() - t0
    res = pd.DataFrame({**cos_cols, "ens4": ens4_out})
    stats = {
        "rows": int(n_rows),
        "unique_smiles": int(len(uniq_list)),
        "cuda_precision": cuda_prec,
        "featurize_s": round(feat_s, 2),
        "embed_s": round(emb_s, 2),
        "cosine_s": round(cos_s, 2),
        "total_s": round(total_s, 2),
        "mols_per_s": round(n_rows / max(total_s, 1e-6), 1),
    }
    _log(f"    ens4: {n_rows:,} rows ({len(uniq_list):,} uniq SMILES) in {total_s:.1f}s (feat={feat_s:.1f}s, emb={emb_s:.1f}s, cos={cos_s:.1f}s)")
    return res, stats


def precompute_ens4_query_embs(
    man: pd.DataFrame,
    spectra3_of: Mapping[str, Path],
    inputs_root: Path,
    *,
    device: str,
    n_threads: int = 4,
) -> dict[str, dict[str, Any]]:
    """Encode all query spectra ONCE across the 4 `ens4` ranker checkpoints."""
    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.stage import read_spectra

    rk_paths = [inputs_root / rel for rel in ENS4_FILES]
    rk_models = [contrastive.Ranker(p, device=device, threads=n_threads) for p in rk_paths]
    out: dict[str, dict[str, Any]] = {}
    for ds, g in man.groupby("dataset", sort=True):
        ds_s = str(ds)
        mols = sorted(set(g["molecule_id"].astype(str).tolist()))
        mol_to_i = {m: i for i, m in enumerate(mols)}
        n_mol = len(mols)
        spec_rk = read_spectra(Path(spectra3_of[ds_s]), mols, ranker_columns=True)
        smol = np.asarray(spec_rk["mol"], np.int64)
        has_peaks = np.diff(spec_rk["off"]) > 0
        s_ord = np.argsort(smol, kind="stable")
        per = np.bincount(smol, minlength=n_mol)
        first = np.r_[0, np.cumsum(per)]
        spec_of = [s_ord[first[m] : first[m + 1]] for m in range(n_mol)]
        w_all = contrastive.adduct_weights(spec_rk["adduct"], "formate_equal")
        q_embs = []
        used_list = []
        for r in rk_models:
            q = np.asarray(r.embed_spectra(*contrastive.query_inputs(spec_rk)), np.float32)
            fin = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)
            q_embs.append(q)
            used_list.append([contrastive.used_spectra(has_peaks[sp], fin[sp]) for sp in spec_of])
        out[ds_s] = {
            "mol_to_i": mol_to_i,
            "spec_of": spec_of,
            "w_all": w_all,
            "q_embs": q_embs,
            "used_list": used_list,
        }
    del rk_models
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def score_w13c1_fast(
    df: pd.DataFrame,
    spectra16_of: Mapping[str, Path],
    ckpt: Path,
    *,
    device: str,
    chunk_mols: int = 25,
    feat_pool: ProcessPoolExecutor | None = None,
    scorer: Any | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score `W13-C1 v2` (`w13c1_h2`, `w13c1_h1_bce`) with accelerated `use_amp=True` on CUDA and
    pre-CUDA `spawn` MP featurization fallback when native `fast_chem` is unavailable."""
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    t0 = time.time()
    is_cuda = device.startswith("cuda")
    own_scorer = scorer is None
    if own_scorer:
        scorer = SubformulaRankerScorer(
            ckpt,
            device=device,
            mol_batch_size=256,
            spec_batch_size=128,
            use_amp=is_cuda,
        )

    # Pre-populate cache via spawn MP when native fast_chem is unavailable
    prepopulate_w13c1_cache_mp(scorer, df["smiles"].astype(str).tolist(), feat_pool=feat_pool)

    h2_out = np.full(len(df), np.nan, dtype=np.float64)
    h1_out = np.full(len(df), np.nan, dtype=np.float64)

    for ds, g_idx in df.groupby("dataset", sort=True).indices.items():
        ix_ds = np.asarray(g_idx, dtype=np.int64)
        sub = df.iloc[ix_ds]
        mids = sorted(set(sub["molecule_id"].astype(str).tolist()))
        for i in range(0, len(mids), chunk_mols):
            part_m = mids[i : i + chunk_mols]
            part_m_set = set(part_m)
            local_mask = sub["molecule_id"].astype(str).isin(part_m_set).to_numpy()
            ix_chunk = ix_ds[local_mask]
            part = df.iloc[ix_chunk]
            spectra = load_query_spectra(Path(spectra16_of[str(ds)]), part_m)
            mi = {m: j for j, m in enumerate(part_m)}
            sc = scorer.score_shortlist(
                mol_short=part["molecule_id"].astype(str).map(mi).to_numpy(np.int64),
                smiles_short=part["smiles"].astype(str).tolist(),
                mol_spectra={mi[m]: spectra.get(m, []) for m in part_m},
                n_mol=len(part_m),
                per_candidate_formula=True,
                infer_missing_adduct=True,
            )
            h2_out[ix_chunk] = sc["h2"]
            h1_out[ix_chunk] = sc["h1_bce"]

    if own_scorer:
        del scorer
        if is_cuda:
            torch.cuda.empty_cache()

    total_s = time.time() - t0
    stats = {
        "rows": int(len(df)),
        "use_amp": bool(is_cuda),
        "total_s": round(total_s, 2),
        "mols_per_s": round(len(df) / max(total_s, 1e-6), 1),
    }
    _log(f"    W13-C1 v2: {len(df):,} rows in {total_s:.1f}s ({stats['mols_per_s']:.0f} mols/s)")
    return pd.DataFrame({"w13c1_h2": h2_out, "w13c1_h1_bce": h1_out}), stats


def score_flare_fast(
    df: pd.DataFrame,
    spectra3_of: Mapping[str, Path],
    ckpt: Path,
    *,
    adduct_weights_table: str,
    device: str,
    n_threads: int = 4,
    label: str = "flare_v2",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score FLARE v1 or v2 via production `flare.scorer.score_shortlist` (AMP + length-bucketed on CUDA)."""
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    out = np.full(len(df), np.nan, dtype=np.float64)
    for ds, g_idx in df.groupby("dataset", sort=True).indices.items():
        ix = np.asarray(g_idx, dtype=np.int64)
        sub = df.iloc[ix]
        mols = sorted(set(sub["molecule_id"].astype(str).tolist()))
        mol_to_i = {m: i for i, m in enumerate(mols)}
        vmol = sub["molecule_id"].astype(str).map(mol_to_i).to_numpy(np.int64)
        vsmiles = sub["smiles"].astype(str).tolist()
        spec_rk = read_spectra(Path(spectra3_of[str(ds)]), mols, ranker_columns=True)
        fl_out = flare_scorer.score_shortlist(
            ckpt,
            vmol,
            np.arange(len(sub), dtype=np.int64),
            vsmiles,
            spec_rk,
            len(mols),
            adduct_weights_table=adduct_weights_table,
            pooling="weighted-mean",
            flare_mode="combined",
            device=device,
            processes=n_threads,
            mol_batch_size=256,
            spec_batch_size=256,
            cache_dir=False,
            log=lambda *_: None,
        )
        out[ix] = np.asarray(fl_out["flare_score"], dtype=np.float64)

    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    total_s = time.time() - t0
    stats = {
        "rows": int(len(df)),
        "total_s": round(total_s, 2),
        "mols_per_s": round(len(df) / max(total_s, 1e-6), 1),
    }
    _log(f"  {label}: {len(df):,} rows in {total_s:.1f}s ({stats['mols_per_s']:.0f} mols/s)")
    return out, stats


# -------------------------------------------------------------------------------------- Phase 2 scorers
def score_glacier_and_iceberg(
    df: pd.DataFrame,
    spectra3_of: Mapping[str, Path],
    inputs_root: Path,
    out_dir: Path,
    *,
    run_fp: str,
    accepted_fps: set[str] | frozenset[str] | None = None,
    resume_manifest: Mapping[str, Any] | None = None,
    out_root: Path | None = None,
    chunk: int = 8000,
    n_threads: int = 4,
    deadline: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score `GLACIER v2` (`batch_size=64`, pos/neg routed) + `ICEBERG` backfill where NaN, fingerprint-checked & resumable."""
    from pipeline.iceberg import scorer as iceberg_scorer
    from pipeline.isomer_rank import combiner, scorers
    from pipeline.isomer_rank.virtual_np_stage import ENS4_WEIGHT_SET

    t0 = time.time()
    valid_fps = set(accepted_fps) if accepted_fps is not None else {run_fp}
    valid_fps.add(run_fp)
    fp_marker = out_dir / "run_fingerprint.txt"
    if out_dir.exists() and (not fp_marker.is_file() or fp_marker.read_text().strip() not in valid_fps):
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_marker.write_text(run_fp + "\n")

    w_ship = combiner.resolve(ENS4_WEIGHT_SET)
    cache_root = out_dir / "_glacier_cache"

    frames: list[pd.DataFrame] = []
    todo = df.sort_values(["dataset", "molecule_id", "key"]).reset_index(drop=True)
    for ds, g in todo.groupby("dataset", sort=True):
        mols = sorted(set(g["molecule_id"].astype(str).tolist()))
        mol_to_i = {m: i for i, m in enumerate(mols)}
        for ci, s0 in enumerate(range(0, len(g), chunk)):
            part = g.iloc[s0 : s0 + chunk].reset_index(drop=True)
            dst = out_dir / f"glacier_{ds}_{ci:04d}.parquet"
            ok_c, _ = checkpoint_valid(
                dst,
                expected_fp=run_fp,
                accepted_fps=valid_fps,
                expected_rows=len(part),
                expected_keys_sha256=_keys_digest(part),
                resume_manifest=resume_manifest,
                out_root=out_root,
            )
            if ok_c:
                _log(f"  Phase 2a glacier {ds} chunk {ci}: resumed ({len(part):,} rows)")
                frames.append(pd.read_parquet(dst))
                continue
            if deadline is not None and time.time() > deadline:
                _log(f"  watchdog: deadline reached before glacier chunk {ds} {ci}; stopping cleanly")
                return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), {"complete": False}
            _log(f"  Phase 2a glacier {ds} chunk {ci}: starting {len(part):,} rows ({n_threads} procs)...")
            vsmiles = part["smiles"].astype(str).tolist()
            vkeys = part["key"].astype(str).tolist()
            vmol = part["molecule_id"].astype(str).map(mol_to_i).to_numpy(np.int64)
            n_v = len(part)
            short_all = np.arange(n_v, dtype=np.int64)

            with tempfile.TemporaryDirectory(prefix="h10k_gl_") as tmpd:
                cand_dir = Path(tmpd)
                pq.write_table(
                    pa.table({"smiles": pa.array(vsmiles, pa.string()), "key": pa.array(vkeys, pa.string())}),
                    cand_dir / "candidates.parquet",
                )
                gl_sc, _ = scorers.glacier_routed(
                    w_ship,
                    cand_dir,
                    Path(spectra3_of[str(ds)]),
                    mols,
                    vmol,
                    short_all,
                    short_all,
                    simulations=None,
                    glacier=None,
                    processes=n_threads,
                    log=lambda *_: None,
                    cache=cache_root / "mh35",
                    pos_checkpoint=inputs_root / "glacier" / "s3_arm3_v2.pt",
                    pos_instrument="timsTOF",
                    pos_cache=cache_root / "pos",
                    pos_mode="mh",
                    neg_checkpoint=inputs_root / "glacier" / "s3_neg_v2.pt",
                    neg_instrument="timsTOF",
                    neg_cache=cache_root / "neg",
                    neg_mode="adduct_energy",
                    neg_null_energy="35ev",
                    energy_match=True,
                    null_energy="merge204060",
                    metric="hybrid",
                    metric_scope="all",
                    entropy_weight=0.5,
                    batch_size=64,
                )
            gl_sc = np.asarray(gl_sc, dtype=np.float64)
            ib_sc = np.full(n_v, np.nan, dtype=np.float64)
            if (~np.isfinite(gl_sc)).any():
                ib_sc, _ = iceberg_scorer.score_shortlist(
                    inputs_root / "iceberg" / "iceberg_timstof_inten_best.pt",
                    Path(spectra3_of[str(ds)]),
                    mols,
                    vmol,
                    short_all,
                    vsmiles,
                    mode="backfill",
                    glacier_scores=gl_sc,
                    instrument="timsTOF",
                    metric="hybrid",
                    entropy_weight=0.5,
                    energy_match=True,
                    null_energy="merge204060",
                    max_nodes=100,
                    cache=cache_root / "iceberg",
                    processes=n_threads,
                    log=lambda *_: None,
                )
                ib_sc = np.asarray(ib_sc, dtype=np.float64)

            res_chunk = pd.DataFrame(
                {
                    "dataset": str(ds),
                    "molecule_id": part["molecule_id"].astype(str),
                    "key": part["key"].astype(str),
                    "smiles": part["smiles"].astype(str),
                    "parity_kind": part["parity_kind"].astype(str),
                    "glacier_v2": gl_sc,
                    "iceberg_bf": ib_sc,
                }
            )
            _write_checkpoint(res_chunk, dst, run_fp=run_fp)
            frames.append(res_chunk)
            _log(f"  Phase 2a glacier {ds} chunk {ci}: {len(res_chunk):,} rows (finite={int(np.isfinite(gl_sc).sum())})")

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    total_s = time.time() - t0
    stats = {
        "rows": int(len(out)),
        "complete": True,
        "total_s": round(total_s, 2),
        "mols_per_s": round(len(out) / max(total_s, 1e-6), 1),
    }
    _log(f"  Phase 2a GLACIER v2 + ICEBERG total: {len(out):,} rows in {total_s:.1f}s ({stats['mols_per_s']:.1f} mols/s)")
    return out, stats


def compute_anacross_chem_spawn(
    smiles: Sequence[str],
    *,
    feat_pool: ProcessPoolExecutor | None = None,
    n_threads: int = 4,
    chunk_size: int = 2000,
    log_every: int = 20000,
    label: str = "cand_chem",
    include_smiles: bool = True,
) -> list[dict[str, Any] | None]:
    """Compute `orth_anacross` chemistry records WITHOUT ever calling `OA_C.parallel_chem` or post-CUDA `fork()`.

    Calls `fast_chem.batch_anacross_chem` directly when native is available; on ANY native absence or
    failure, falls back strictly to the already-spawned pre-CUDA `feat_pool` (or in-process `OA_C.chem_chunk`
    when `feat_pool is None`), NEVER instantiating a new `ProcessPoolExecutor` after CUDA init.
    """
    from pipeline import fast_chem
    from pipeline.orth_anacross import common as OA_C

    smis = list(smiles)
    n = len(smis)
    if n == 0:
        return []
    t0 = time.time()
    if fast_chem.is_available() and os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", "") != "1":
        try:
            nt = fast_chem.default_n_threads(n_threads if int(n_threads) > 1 else None)
            tbl = fast_chem.batch_anacross_chem(smis, n_threads=nt)
            ok = tbl["ok"]
            mass = tbl["mass"]
            elem = tbl["elem"]
            fp1 = tbl["fp1"]
            fp2 = tbl["fp2"]
            fp3 = tbl["fp3"]
            fpm = tbl["fpm"]
            ik14 = tbl["ik14"]
            out_nat: list[dict[str, Any] | None] = [None] * n
            for i, smi in enumerate(smis):
                if not ok[i]:
                    continue
                s_clean = OA_C.strip_smiles(smi) if include_smiles else str(smi)
                if s_clean is None:
                    continue
                out_nat[i] = {
                    "smiles": s_clean,
                    "ik14": ik14[i],
                    "mass": float(mass[i]),
                    "fp1": fp1[i],
                    "fp2": fp2[i],
                    "fp3": fp3[i],
                    "fpm": fpm[i],
                    "elem": elem[i],
                }
            _log(f"  [AnaCross {label}] native fast_chem: {n:,} SMILES in {time.time() - t0:.1f}s")
            return out_nat
        except Exception as exc:
            _log(f"  [AnaCross {label}] native batch_anacross_chem failed ({exc}); falling back to pre-CUDA spawn pool")

    chunks = [smis[i : i + chunk_size] for i in range(0, n, chunk_size)]
    out: list[dict[str, Any] | None] = []
    wave_chunks = max(1, log_every // max(1, chunk_size))
    for w0 in range(0, len(chunks), wave_chunks):
        wave = chunks[w0 : w0 + wave_chunks]
        if feat_pool is not None and len(wave) > 1:
            parts = list(feat_pool.map(OA_C.chem_chunk, wave))
        else:
            parts = [OA_C.chem_chunk(c) for c in wave]
        for p in parts:
            out.extend(p)
        _log(f"  [AnaCross {label}] {len(out):,}/{n:,} SMILES ({time.time() - t0:.1f}s)")
    return out


def score_anacross_dynamic(
    df: pd.DataFrame,
    spectra3_of: Mapping[str, Path],
    ref_dir: Path,
    ckpts: Sequence[Path],
    *,
    device: str,
    n_threads: int = 4,
    feat_pool: ProcessPoolExecutor | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run production accelerated 2-seed F7-AnaCross (`prod_scorer.score_jobs(..., use_amp=False)`)
    on ALL non-parity Phase-2 rows — BOTH main queries AND ALL 20 blind queries — using the compact
    pruned reference bundle (`ref_dir`), strict 4-way tautomer-safe `T < 0.72` exclusions, and
    ZERO post-CUDA `fork()` (routing both `cand_chem` and `rel_chem` through pre-CUDA `feat_pool`)."""
    from pipeline.isomer_rank.reference import Reference
    from pipeline.orth_anacross import common as OA_C
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross.contexts import Builder, potentials

    t0 = time.time()
    todo = df[df["parity_kind"].astype(str) == ""].copy()
    if len(todo) == 0:
        return pd.DataFrame(columns=["dataset", "molecule_id", "key", "anacross_pot"]), {"rows_in": 0, "rows_scored": 0, "total_s": 0.0}

    ref = Reference(ref_dir / "reference")
    cache: dict[str, Any] = {}
    ref_side = PS.load_reference_side(
        cache,
        ref,
        ref_dir / "ref_structs_v1.parquet",
        ref_dir / "ref_meta.npz",
        log=_log,
    )
    excluded_ref_keys: dict[str, list[str]] = json.loads((ref_dir / "excluded_ref_keys.json").read_text())
    hides_map: dict[str, list[int]] = json.loads((ref_dir / "hides.json").read_text())

    qspecs_of: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, g in todo.groupby("dataset", sort=True):
        mids = sorted(set(g["molecule_id"].astype(str).tolist()))
        cache.pop("query_key", None)
        for m, recs in PS.read_query_spectra(cache, Path(spectra3_of[str(ds)]), mids).items():
            qspecs_of[(str(ds), str(m))] = recs

    # 1. Candidate chemistry via pre-CUDA spawn pool (ZERO post-CUDA fork()!)
    t_chem = time.time()
    uniq_smis = sorted(set(todo["smiles"].astype(str).tolist()))
    recs_list = compute_anacross_chem_spawn(uniq_smis, feat_pool=feat_pool, n_threads=n_threads, label="cand_chem")
    cand_chem = dict(zip(uniq_smis, recs_list))
    rec_of: dict[str, dict[str, Any]] = {}
    for s in uniq_smis:
        r = cand_chem.get(s)
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = OA_C.ChemTable([rec_of[s] for s in node_smiles])
    chem_s = time.time() - t_chem

    def _node(s: str) -> int:
        r = cand_chem.get(str(s))
        return node_of[r["smiles"]] if r is not None else -1

    # 2. Build contexts with flushed progress logs every 10 queries
    t_ctx = time.time()
    B = Builder(ref_side["rs"], ref_side["rsp"], ref_side["ref_kidx"], ref_side["allowed"], nc, node_smiles, n_threads)
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    empty = np.zeros(0, dtype=np.int64)

    q_groups = list(todo.groupby(["dataset", "molecule_id"], sort=True))
    n_q_groups = len(q_groups)
    for q_idx, ((ds, mid), g) in enumerate(q_groups, 1):
        ds_s, mid_s = str(ds), str(mid)
        specs = qspecs_of.get((ds_s, mid_s), [])
        if not specs:
            continue
        if (ds_s, mid_s) not in spec_ids:
            spec_ids[(ds_s, mid_s)] = list(range(len(qspecs), len(qspecs) + len(specs)))
            qspecs += specs
        nodes = np.array([_node(s) for s in g["smiles"].astype(str)], dtype=np.int64)
        dm_key = f"{ds_s}:{mid_s}"
        if dm_key not in excluded_ref_keys:
            raise RuntimeError(f"Missing strict 4-way T<0.72 AnaCross exclusion entry for {dm_key}")
        excl_names = set(excluded_ref_keys[dm_key])
        excl_names |= set(g["key"].astype(str).tolist())
        excl_names |= {nc.ik14[n] for n in nodes if n >= 0 and nc.ik14[n]}
        excl = frozenset(x for x in excl_names if x)
        hidden = np.array(hides_map.get(dm_key, []), dtype=np.int64) if dm_key in hides_map else empty

        fks = g["formula_key"].astype(str).to_numpy()
        for f in sorted(set(fks.tolist())):
            nn = sorted(set(nodes[(fks == f) & (nodes >= 0)].tolist()))
            if len(nn) < 2:
                continue
            B.add_context(
                "B_tier3b",
                nn,
                excl,
                hidden,
                [spec_ids[(ds_s, mid_s)]],
                {"dataset": ds_s, "molecule_id": mid_s, "formula_key": f},
            )
        if q_idx == 1 or q_idx % 10 == 0 or q_idx == n_q_groups:
            _log(
                f"  [AnaCross ctx {q_idx}/{n_q_groups}] {dm_key} ({len(g):,} rows, "
                f"contexts={len(B.contexts)}, jobs={len(B.jobs):,}, {time.time() - t_ctx:.1f}s)"
            )

    if not B.contexts or not B.jobs:
        return pd.DataFrame(columns=["dataset", "molecule_id", "key", "anacross_pot"]), {
            "rows_in": int(len(todo)),
            "rows_scored": 0,
            "contexts": 0,
            "total_s": round(time.time() - t0, 2),
        }

    # 3. Pre-populate ALL uncached rel_chem rows via pre-CUDA spawn pool so B.stores() NEVER calls fork()!
    rs_rows = sorted({t[0] for t in B.rel_rows})
    todo_rs = [r for r in rs_rows if r not in ref_side["rel_chem"]]
    if todo_rs:
        rel_smis = [str(ref_side["rs"].smiles[r]) for r in todo_rs]
        rel_recs = compute_anacross_chem_spawn(rel_smis, feat_pool=feat_pool, n_threads=n_threads, label="rel_chem")
        ref_side["rel_chem"].update(zip(todo_rs, rel_recs))

    st, _sinfo = B.stores(qspecs, chem_cache=ref_side["rel_chem"])
    uq, uc, ju = B.unit_arrays()
    n_real = len(B.jobs)
    ctx_s = time.time() - t_ctx
    _log(f"  [AnaCross GPU] scoring {len(B.contexts)} contexts, {n_real:,} jobs, {len(uq):,} units (use_amp=False)...")

    # Production accelerated 2-seed F7-AnaCross (`use_amp=False`, validated FP32+TF32, Stage-2 slate FP32!)
    t_gpu = time.time()
    loaded_ckpts = PS.load_checkpoints(cache, [str(p) for p in ckpts], log=_log)
    z_ens, score_info = PS.score_jobs(loaded_ckpts, st, uq, uc, ju, device=device, use_amp=False)
    pots = potentials(B, z_ens, list(range(len(B.contexts))))
    gpu_s = time.time() - t_gpu

    rows_out: list[dict[str, Any]] = []
    by_dm = {(str(d), str(m)): g for (d, m), g in todo.groupby(["dataset", "molecule_id"], sort=False)}
    for ci, c in enumerate(B.contexts):
        ph = pots[ci][0]
        if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= 1e-12:
            continue
        pos = {int(n): i for i, n in enumerate(c["nodes"])}
        g = by_dm.get((c["dataset"], c["molecule_id"]))
        if g is None:
            continue
        for k, s, fk in zip(g["key"].astype(str), g["smiles"].astype(str), g["formula_key"].astype(str)):
            n_idx = _node(s)
            if fk == c["formula_key"] and n_idx in pos:
                rows_out.append(
                    {
                        "dataset": c["dataset"],
                        "molecule_id": c["molecule_id"],
                        "key": k,
                        "anacross_pot": float(ph[pos[n_idx]]),
                    }
                )

    out_df = pd.DataFrame(rows_out, columns=["dataset", "molecule_id", "key", "anacross_pot"])
    n_blind_scored = int(out_df["molecule_id"].astype(str).str.startswith("blind__").sum()) if len(out_df) else 0
    total_s = time.time() - t0
    stats = {
        "rows_in": int(len(todo)),
        "rows_scored": int(len(out_df)),
        "blind_rows_scored": n_blind_scored,
        "contexts": int(len(B.contexts)),
        "jobs": int(n_real),
        "units": int(len(uq)),
        "use_amp": False,
        "score_jobs_info": score_info,
        "chem_s": round(chem_s, 2),
        "ctx_s": round(ctx_s, 2),
        "gpu_s": round(gpu_s, 2),
        "total_s": round(total_s, 2),
        "mols_per_s": round(len(todo) / max(total_s, 1e-6), 1),
    }
    _log(
        f"  Phase 2c F7-AnaCross (prod_scorer use_amp=False): {len(out_df):,}/{len(todo):,} rows "
        f"(blind={n_blind_scored:,}, {len(B.contexts)} contexts, {n_real:,} jobs) in {total_s:.1f}s"
    )
    return out_df, stats


def remote_main(argv: Sequence[str] | None = None) -> int:
    from pipeline.c3_placer import gpu_score as G

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--top-funnel", type=int, default=2000)
    ap.add_argument("--top-ens4", type=int, default=500)
    ap.add_argument("--phase1-chunk-queries", type=int, default=10)
    ap.add_argument("--glacier-chunk", type=int, default=8000)
    ap.add_argument("--budget-seconds", type=float, default=0.0)
    ap.add_argument(
        "--resume-prior-fingerprint",
        default="",
        help="optional explicit prior run_fingerprint accepted for reusing verified Phase-1/GLACIER checkpoints",
    )
    a = ap.parse_args(argv)

    os.environ["MASS_SPEC_INPUTS"] = str(a.inputs)
    t0 = time.time()
    deadline = (t0 + a.budget_seconds) if a.budget_seconds > 0 else None
    dev_str = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev_str.startswith("cuda")
    n_threads = max(1, int(a.processes))
    if not is_cuda:
        torch.set_num_threads(n_threads)

    from pipeline import fast_chem

    native_ok = bool(fast_chem.native_available()) and os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", "") != "1"
    _log(
        f"remote_10k starting: device={dev_str}, processes={n_threads}, "
        f"fast_chem.native_available={native_ok}, phase1_chunk_queries={a.phase1_chunk_queries}"
    )

    a.out.mkdir(parents=True, exist_ok=True)
    guard_path = a.out / "remote_10k_read_guard.json"

    # Spawn ONE persistent pre-CUDA MP pool BEFORE initializing CUDA when native fast_chem is unavailable
    feat_pool: ProcessPoolExecutor | None = None
    if not native_ok and n_threads > 1:
        _log(f"Pre-spawning {n_threads}-worker 'spawn' RDKit featurization pool (pre-CUDA)...")
        feat_pool = ProcessPoolExecutor(
            max_workers=n_threads,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init_rdkit,
        )

    try:
        with ReadGuard(guard_path) as _guard:
            plan = json.loads((a.pack / "plan.json").read_text())
            _log("Verifying uploaded model checkpoints SHA-256...")
            G.verify_files(a.inputs, plan["files"])
            man = pd.read_parquet(a.pack / "manifest.parquet")
            _log(f"Loaded manifest ({len(man):,} rows); computing run_fingerprint...")

            cli_opts = {
                "device": dev_str,
                "top_funnel": int(a.top_funnel),
                "top_ens4": int(a.top_ens4),
                "phase1_chunk_queries": int(a.phase1_chunk_queries),
                "glacier_chunk": int(a.glacier_chunk),
            }
            run_fp = compute_run_fingerprint(a.pack, cli_opts, inputs_root=a.inputs)
            accepted_fps: set[str] = {run_fp}
            resume_manifest: dict[str, Any] | None = None
            prior_fp = str(a.resume_prior_fingerprint).strip()
            if prior_fp:
                cur_input_fp = compute_input_pack_fingerprint(a.pack, a.inputs)
                resume_manifest = validate_resume_manifest(
                    a.out,
                    prior_fp,
                    expected_input_fp=cur_input_fp,
                    expected_cli_opts=cli_opts,
                )
                accepted_fps.add(prior_fp)
                _log(f"Validated resume_manifest.json for prior_fp={prior_fp[:16]}... ({len(resume_manifest['files'])} files)")
            man_keys_sha = _keys_digest(man)
            _log(f"run_fingerprint={run_fp[:16]}... (computed in {time.time() - t0:.1f}s, accepted_fps={len(accepted_fps)})")

            spectra3 = {d: a.pack / p for d, p in plan["spectra3"].items()}
            spectra16 = {d: a.pack / p for d, p in plan["spectra16"].items()}

            status: dict[str, Any] = {
                "schema": "w16_haystack_10k_remote_status/v2",
                "run_fingerprint": run_fp,
                "device": dev_str,
                "fast_chem_native": native_ok,
                "manifest_rows": int(len(man)),
                "top_funnel": int(a.top_funnel),
                "top_ens4": int(a.top_ens4),
                "phase1_chunk_queries": int(a.phase1_chunk_queries),
                "timings": {},
                "started": time.time(),
            }

            # ---------------- PHASE 1: 10-Query Chunked Fast Funnel on ALL rows ----------------
            p1_path = a.out / "phase1_fast_funnel.parquet"
            p1_meta_path = a.out / "phase1_timings.json"
            p1_ok, _ = checkpoint_valid(
                p1_path,
                expected_fp=run_fp,
                accepted_fps=accepted_fps,
                expected_rows=len(man),
                expected_keys_sha256=man_keys_sha,
                resume_manifest=resume_manifest,
                out_root=a.out,
            )
            if p1_ok and p1_meta_path.is_file():
                _log(f"Resuming (fingerprint & parquet contents verified): loaded {p1_path.name}")
                p1 = pd.read_parquet(p1_path)
                status["timings"]["phase1"] = json.loads(p1_meta_path.read_text())
            else:
                if p1_path.is_file():
                    _log("Stale Phase-1 checkpoint detected (fingerprint/key mismatch); recomputing cleanly.")
                t_p1 = time.time()
                p1_chunks_dir = a.out / "phase1_chunks"
                p1_fp_marker = p1_chunks_dir / "run_fingerprint.txt"
                if p1_chunks_dir.exists() and (not p1_fp_marker.is_file() or p1_fp_marker.read_text().strip() not in accepted_fps):
                    shutil.rmtree(p1_chunks_dir)
                p1_chunks_dir.mkdir(parents=True, exist_ok=True)
                p1_fp_marker.write_text(run_fp + "\n")

                chunk_indices = partition_phase1_chunks(man, chunk_queries=a.phase1_chunk_queries)
                n_chunks = len(chunk_indices)
                _log(f"Phase 1: {len(man):,} rows partitioned into {n_chunks} chunks (~{a.phase1_chunk_queries} queries/chunk)")

                # Load Phase-1 models ONCE outside the chunk loop
                from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
                from pipeline.tier1_fast.scorer import Tier1FastScorer

                rk_paths = [a.inputs / rel for rel in ENS4_FILES]
                cuda_prec = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if is_cuda else "fp32"
                _log("Phase 1: loading Tier1FastScorer (ens4), pre-encoding query spectra, and loading W13-C1 v2...")
                t1_scorer = Tier1FastScorer(
                    rk_paths,
                    device=dev_str,
                    bit_exact=False,
                    cuda_precision=cuda_prec,
                    n_threads=n_threads,
                    torch_threads=n_threads if not is_cuda else None,
                )
                pre_q_embs = precompute_ens4_query_embs(man, spectra3, a.inputs, device=dev_str, n_threads=n_threads)
                w13_scorer = SubformulaRankerScorer(
                    a.inputs / G.W13C1_FILE,
                    device=dev_str,
                    mol_batch_size=256,
                    spec_batch_size=128,
                    use_amp=is_cuda,
                )

                chunk_frames: list[tuple[np.ndarray, pd.DataFrame]] = []
                tot_ens4_s = 0.0
                tot_w13_s = 0.0
                tot_fl2_s = 0.0

                for ci, ix in enumerate(chunk_indices):
                    sub_man = man.iloc[ix].reset_index(drop=True)
                    cdst = p1_chunks_dir / f"chunk_{ci:03d}.parquet"
                    cok, _ = checkpoint_valid(
                        cdst,
                        expected_fp=run_fp,
                        accepted_fps=accepted_fps,
                        expected_rows=len(sub_man),
                        expected_keys_sha256=_keys_digest(sub_man),
                        resume_manifest=resume_manifest,
                        out_root=a.out,
                    )
                    if cok:
                        _log(f"  Phase 1 chunk {ci + 1}/{n_chunks}: resumed ({len(sub_man):,} rows)")
                        chunk_frames.append((ix, pd.read_parquet(cdst)))
                        continue
                    if deadline is not None and time.time() > deadline:
                        _log(f"  watchdog: deadline reached before Phase 1 chunk {ci + 1}/{n_chunks}; stopping cleanly")
                        break

                    tc = time.time()
                    _log(
                        f"  Phase 1 chunk {ci + 1}/{n_chunks}: starting {len(sub_man):,} rows "
                        f"({sub_man['smiles'].nunique():,} uniq SMILES)..."
                    )
                    ens4_df, st_e = score_ens4_fast(
                        sub_man,
                        spectra3,
                        a.inputs,
                        device=dev_str,
                        n_threads=n_threads,
                        feat_pool=feat_pool,
                        t1_scorer=t1_scorer,
                        precomputed_q_embs=pre_q_embs,
                    )
                    w13_df, st_w = score_w13c1_fast(
                        sub_man,
                        spectra16,
                        a.inputs / G.W13C1_FILE,
                        device=dev_str,
                        feat_pool=feat_pool,
                        scorer=w13_scorer,
                    )
                    w13_scorer._smi_cache.clear()
                    fl2_sc, st_f = score_flare_fast(
                        sub_man,
                        spectra3,
                        a.inputs / "flare" / "flare_v2_ema.pt",
                        adduct_weights_table="formate_equal",
                        device=dev_str,
                        n_threads=n_threads,
                        label=f"    FLARE v2 (chunk {ci + 1}/{n_chunks})",
                    )
                    ch_p1 = pd.concat(
                        [
                            sub_man[["dataset", "molecule_id", "key", "smiles", "formula_key", "full_10k_eval", "parity_kind"]].reset_index(drop=True),
                            ens4_df.reset_index(drop=True),
                            w13_df.reset_index(drop=True),
                            pd.DataFrame({"flare_v2": fl2_sc}),
                        ],
                        axis=1,
                    )
                    ch_p1 = compute_fast_funnel_columns(ch_p1)
                    _write_checkpoint(ch_p1, cdst, run_fp=run_fp)
                    chunk_frames.append((ix, ch_p1))
                    tot_ens4_s += st_e["total_s"]
                    tot_w13_s += st_w["total_s"]
                    tot_fl2_s += st_f["total_s"]
                    if is_cuda:
                        torch.cuda.empty_cache()
                    _log(
                        f"  Phase 1 chunk {ci + 1}/{n_chunks} DONE in {time.time() - tc:.1f}s "
                        f"({len(ch_p1) / max(time.time() - tc, 1e-6):.0f} mols/s)"
                    )

                del t1_scorer, pre_q_embs, w13_scorer
                if is_cuda:
                    torch.cuda.empty_cache()

                if len(chunk_frames) == n_chunks:
                    # Restore exact manifest row order and recompute full ens4 + fast_funnel once for 0.0 chunked-vs-unchunked parity
                    all_ix = np.concatenate([ix for ix, _ in chunk_frames])
                    all_df = pd.concat([df_c for _, df_c in chunk_frames], ignore_index=True)
                    inv_ord = np.argsort(all_ix, kind="stable")
                    p1 = recompute_full_ens4_and_funnel(all_df.iloc[inv_ord].reset_index(drop=True))
                    _write_checkpoint(p1, p1_path, run_fp=run_fp)
                    p1_total_s = round(time.time() - t_p1, 2)
                    p1_timings = {
                        "n_chunks": n_chunks,
                        "ens4": {"rows": int(len(p1)), "total_s": round(tot_ens4_s, 2), "mols_per_s": round(len(p1) / max(tot_ens4_s, 1e-6), 1)},
                        "w13c1": {"rows": int(len(p1)), "total_s": round(tot_w13_s, 2), "mols_per_s": round(len(p1) / max(tot_w13_s, 1e-6), 1)},
                        "flare_v2": {"rows": int(len(p1)), "total_s": round(tot_fl2_s, 2), "mols_per_s": round(len(p1) / max(tot_fl2_s, 1e-6), 1)},
                        "phase1_total_s": p1_total_s,
                    }
                    p1_meta_path.write_text(json.dumps(p1_timings, indent=2) + "\n")
                    status["timings"]["phase1"] = p1_timings
                    _log(f"Checkpointed full Phase 1 ({len(p1):,} rows) in {p1_total_s}s")
                else:
                    p1 = pd.DataFrame()
                    status["timings"]["phase1"] = {"complete": False, "chunks_done": len(chunk_frames), "n_chunks": n_chunks}

            if len(p1) == 0:
                status["seconds"] = round(time.time() - t0, 1)
                status["complete"] = False
                status["parity"] = {"passed": False, "reasons": ["phase1_incomplete"]}
                (a.out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
                return 0

            # ---------------- PHASE 2: Selection + Full 0.494 4-Verifier ----------------
            p2_mask = select_phase2_mask(p1, top_funnel=a.top_funnel, top_ens4=a.top_ens4)
            p2 = p1.loc[p2_mask].reset_index(drop=True)
            p2_sel_df = p2[["dataset", "molecule_id", "key", "smiles", "formula_key", "full_10k_eval", "parity_kind"]]
            p2_keys_sha = _keys_digest(p2_sel_df)
            _write_checkpoint(p2_sel_df, a.out / "phase2_selected.parquet", run_fp=run_fp)
            status["phase2_rows"] = int(len(p2))
            _log(f"Selected {len(p2):,} / {len(p1):,} rows for Phase 2 (label-free)")

            # Phase 2a: GLACIER v2 + ICEBERG backfill
            gl_path = a.out / "glacier.parquet"
            gl_ok, _ = checkpoint_valid(
                gl_path,
                expected_fp=run_fp,
                accepted_fps=accepted_fps,
                expected_rows=len(p2),
                expected_keys_sha256=p2_keys_sha,
                resume_manifest=resume_manifest,
                out_root=a.out,
            )
            if gl_ok:
                _log(f"Resuming (fingerprint & parquet contents verified): loaded {gl_path.name}")
                gl_df = pd.read_parquet(gl_path)
                st_gl = {"resumed": True, "rows": int(len(gl_df)), "complete": True}
            else:
                gl_df, st_gl = score_glacier_and_iceberg(
                    p2,
                    spectra3,
                    a.inputs,
                    a.out / "glacier_chunks",
                    run_fp=run_fp,
                    accepted_fps=accepted_fps,
                    resume_manifest=resume_manifest,
                    out_root=a.out,
                    chunk=a.glacier_chunk,
                    n_threads=n_threads,
                    deadline=deadline,
                )
                if st_gl.get("complete"):
                    _write_checkpoint(gl_df, gl_path, run_fp=run_fp)
                    write_partial_snapshot(a.out, label="post_glacier")
            status["timings"]["glacier"] = st_gl

            # Phase 2b: FLARE v1
            fl1_path = a.out / "flare_v1.parquet"
            fl1_ok, _ = checkpoint_valid(
                fl1_path,
                expected_fp=run_fp,
                accepted_fps=accepted_fps,
                expected_rows=len(p2),
                expected_keys_sha256=p2_keys_sha,
                resume_manifest=resume_manifest,
                out_root=a.out,
            )
            if fl1_ok:
                _log(f"Resuming (fingerprint & parquet contents verified): loaded {fl1_path.name}")
                fl1_df = pd.read_parquet(fl1_path)
                st_fl1 = {"resumed": True, "rows": int(len(fl1_df))}
            elif deadline is None or time.time() <= deadline:
                _log(f"Phase 2b FLARE v1: starting {len(p2):,} rows ({n_threads} procs)...")
                fl1_sc, st_fl1 = score_flare_fast(
                    p2,
                    spectra3,
                    a.inputs / "flare" / "flare_v1_last.pt",
                    adduct_weights_table="legacy",
                    device=dev_str,
                    n_threads=n_threads,
                    label="Phase 2b FLARE v1",
                )
                fl1_df = pd.DataFrame(
                    {
                        "dataset": p2["dataset"].astype(str),
                        "molecule_id": p2["molecule_id"].astype(str),
                        "key": p2["key"].astype(str),
                        "smiles": p2["smiles"].astype(str),
                        "parity_kind": p2["parity_kind"].astype(str),
                        "flare_v1": fl1_sc,
                    }
                )
                _write_checkpoint(fl1_df, fl1_path, run_fp=run_fp)
                write_partial_snapshot(a.out, label="post_flare_v1")
            else:
                fl1_df = pd.DataFrame()
                st_fl1 = {"complete": False}
            status["timings"]["flare_v1"] = st_fl1

            # Phase 2c: Production 2-seed F7-AnaCross (ALL main + ALL 20 blind queries, ZERO post-CUDA fork()!)
            ana_path = a.out / "anacross.parquet"
            exp_ana_df = expected_anacross_frame(p2_sel_df)
            ana_ok, _ = checkpoint_valid(
                ana_path,
                expected_fp=run_fp,
                accepted_fps=accepted_fps,
                expected_rows=len(exp_ana_df),
                expected_keys_sha256=_keys_digest(exp_ana_df),
                resume_manifest=resume_manifest,
                out_root=a.out,
            )
            if ana_ok:
                _log(f"Resuming (fingerprint & parquet contents verified): loaded {ana_path.name}")
                ana_df = pd.read_parquet(ana_path)
                st_ana = {"resumed": True, "rows_scored": int(len(ana_df))}
            elif deadline is None or time.time() <= deadline:
                _log(f"Phase 2c F7-AnaCross: starting {len(exp_ana_df):,} expected rows ({n_threads} procs, pre-CUDA spawn pool)...")
                ana_df, st_ana = score_anacross_dynamic(
                    p2,
                    spectra3,
                    a.pack / plan["anacross_ref_dir"],
                    [a.inputs / rel for rel in G.ANACROSS_FILES],
                    device=dev_str,
                    n_threads=n_threads,
                    feat_pool=feat_pool,
                )
                _write_checkpoint(ana_df, ana_path, run_fp=run_fp)
            else:
                ana_df = pd.DataFrame()
                st_ana = {"complete": False}
            status["timings"]["anacross"] = st_ana

            # Strict Fail-Closed Parity Gate (ALL 6 channels + complete main & blind AnaCross coverage!)
            parity = strict_parity_report(man, p1, gl_df, fl1_df, ana_df, expected_anacross=p2_sel_df, is_cuda=is_cuda)
            status["parity"] = parity
            status["seconds"] = round(time.time() - t0, 1)
            status["complete"] = bool(
                (deadline is None or time.time() <= deadline)
                and p1_path.is_file()
                and gl_path.is_file()
                and fl1_path.is_file()
                and ana_path.is_file()
            )
            status["read_guard_receipt"] = guard_path.name
            (a.out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            _log(f"FINISHED remote_10k in {status['seconds']}s | complete={status['complete']} | parity_passed={parity['passed']}")
    finally:
        if feat_pool is not None:
            feat_pool.shutdown(wait=True)

    if status["complete"] and not parity["passed"]:
        raise RuntimeError(f"STRICT PARITY GATE FAILED (fail-closed): {json.dumps(parity)}")
    return 0


if __name__ == "__main__":
    sys.exit(remote_main())
