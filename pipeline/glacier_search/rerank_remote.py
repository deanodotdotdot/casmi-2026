"""Stage A Remote Accelerated Scorer: Score W1-A candidates with the exact `0.494` 4-verifier stack.

Runs on Colab GPU (`--device cuda`) or locally on CPU (`--device cpu` for 2-query smoke) inside a
comprehensive `RemoteReadGuard` (intercepting `open`, `Path.open`, `Path.read_bytes`, `Path.read_text`,
`pq.read_table`, `pq.ParquetFile`, `pd.read_parquet`, `np.load`) and writes `out/rerank_remote_read_guard.json`.

Executes 5 resumable, fingerprint-validated, per-stage checkpointed stages:
  1. `ens4`     -> `ens4.parquet` + `ens4.meta.json`
  2. `w13c1`    -> `w13c1.parquet` + `w13c1.meta.json`
  3. `flare`    -> `flare.parquet` + `flare.meta.json`
  4. `glacier`  -> `glacier.parquet` + `glacier.meta.json`
  5. `anacross` -> `anacross/*.npz` + `anacross/*.meta.json` (validated `prod_scorer.score_jobs(..., use_amp=False)`)

Fails closed (raises `RuntimeError`) if parity coverage `< --min-parity-rows`, has duplicate or missing
`(dataset, molecule_id, key)` identities, or any required channel is missing/NaN/sign-flipped/out-of-tol.

Usage:
    python -u -m pipeline.glacier_search.rerank_remote \
        --pack /content/w1a_rerank/pack --inputs /content/w1a_rerank/inputs \
        --out /content/w1a_rerank/out --device cuda --threads 8 --budget-seconds 5400
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any, Sequence
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pyarrow.parquet.core as pq_core  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402

ENS4_CKPTS: tuple[tuple[str, str], ...] = C.ENS4_CKPTS
W13C1_REL = "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
FLARE_V1_REL = "flare/flare_v1_last.pt"
FLARE_V2_REL = "flare/flare_v2_ema.pt"
GLACIER_POS_REL = "glacier/s3_arm3_v2.pt"
GLACIER_NEG_REL = "glacier/s3_neg_v2.pt"
ICEBERG_REL = "iceberg/iceberg_timstof_inten_best.pt"
ANACROSS_RELS: tuple[str, ...] = ("orth_anacross/anacross_seed1.pt", "orth_anacross/anacross_seed2.pt")

REQUIRED_PARITY_CHANNELS: tuple[str, ...] = (
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "w13c1_h2",
    "w13c1_h1_bce",
    "flare_v1",
    "flare_v2",
    "glacier_v2",
)
PARITY_TOL_MAX = {
    "cos_A_ema": 2e-3,
    "cos_B_ema": 2e-3,
    "cos_sim67": 2e-3,
    "cos_final30B": 2e-3,
    "w13c1_h2": 5e-3,
    "w13c1_h1_bce": 2.0,  # raw BCE magnitude ~50-300; BF16 AMP max_abs ~1.4, plus r > 0.999 sign gate
    "flare_v1": 5e-3,
    "flare_v2": 5e-3,
}
PARITY_DIST = {
    "glacier_v2": {"median": 5e-4, "p95": 5e-3, "max": 2e-2},
}
MIN_PARITY_CORR = 0.999
DEFAULT_MIN_PARITY_ROWS = 200
JOIN_KEYS = ["dataset", "molecule_id", "key", "smiles"]
IDENTITY_KEYS = ["dataset", "molecule_id", "key"]

_LOCKED_TOKENS = (
    "sealed_1_3",
    "external_check",
    "/casmi",
    "casmi_2022",
    "casmi_2017",
    "casmi_reach",
)
_FINAL_SLICE_TOKEN = "final_slice_t1.txt"


# -------------------------------------------------------------------------------------- Comprehensive RemoteReadGuard (Finding #7)
def _is_locked_path(path: Path | str) -> tuple[bool, str]:
    s = str(path).replace("\\", "/").lower()
    for tok in _LOCKED_TOKENS:
        if tok in s:
            return True, f"locked token {tok!r}"
    if _FINAL_SLICE_TOKEN in s:
        return True, "held-out final_slice_t1.txt"
    return False, ""


def _caller_is_identity_load_protected() -> bool:
    import traceback

    for frame in traceback.extract_stack():
        fn = frame.filename.replace("\\", "/")
        if fn.endswith("pipeline/evaluation/identity.py") and frame.name == "load_protected":
            return True
    return False


class RemoteReadGuard:
    """Comprehensive read guard for `rerank_remote.py` (Finding #7).
    Intercepts `open` (audit hook), `Path.open`, `Path.read_bytes`, `Path.read_text`,
    `pq.read_table`, `pq.ParquetFile`, `pd.read_parquet`, and `np.load`."""

    def __init__(self, receipt_path: Path) -> None:
        self.receipt_path = Path(receipt_path)
        self.reads: list[dict[str, Any]] = []
        self.denied: list[dict[str, str]] = []
        self._stack = ExitStack()
        self._active = False
        self._orig_read_table = pq.read_table
        self._orig_parquet_file = pq.ParquetFile
        self._orig_pd_read_parquet = pd.read_parquet
        self._orig_np_load = np.load
        self._orig_path_open = Path.open
        self._orig_path_read_bytes = Path.read_bytes
        self._orig_path_read_text = Path.read_text

    def _check_path(self, source: Any, op: str) -> Path | None:
        val = source if isinstance(source, (str, bytes, os.PathLike)) else getattr(source, "name", None)
        if not isinstance(val, (str, bytes, os.PathLike)):
            return None
        p = Path(os.path.abspath(os.fsdecode(val)))
        locked, reason = _is_locked_path(p)
        if locked:
            if _FINAL_SLICE_TOKEN in str(p).lower() and _caller_is_identity_load_protected():
                return p
            self.denied.append({"op": op, "path": str(p), "reason": reason})
            raise PermissionError(f"RemoteReadGuard blocked {op} ({reason}): {p}")
        return p

    def _audit_open(self, event: str, args: tuple[Any, ...]) -> None:
        if not self._active or event != "open" or not args:
            return
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            self._check_path(path, "open")

    def _guarded_read_table(self, source: Any, *args: Any, **kwargs: Any) -> pa.Table:
        p = self._check_path(source, "pq.read_table")
        tbl = self._orig_read_table(source, *args, **kwargs)
        if p is not None:
            self.reads.append({"op": "pq.read_table", "path": str(p), "rows": int(tbl.num_rows)})
        return tbl

    def _guarded_parquet_file(self, source: Any, *args: Any, **kwargs: Any) -> Any:
        p = self._check_path(source, "pq.ParquetFile")
        if p is not None:
            self.reads.append({"op": "pq.ParquetFile", "path": str(p)})
        return self._orig_parquet_file(source, *args, **kwargs)

    def _guarded_pd_read_parquet(self, path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        p = self._check_path(path, "pd.read_parquet")
        df = self._orig_pd_read_parquet(path, *args, **kwargs)
        if p is not None:
            self.reads.append({"op": "pd.read_parquet", "path": str(p), "rows": int(len(df))})
        return df

    def _guarded_np_load(self, file: Any, *args: Any, **kwargs: Any) -> Any:
        p = self._check_path(file, "np.load")
        if p is not None:
            self.reads.append({"op": "np.load", "path": str(p)})
        return self._orig_np_load(file, *args, **kwargs)

    def __enter__(self) -> "RemoteReadGuard":
        self._active = True
        sys.addaudithook(self._audit_open)
        guard = self

        def _path_open(self_p: Path, *args: Any, **kwargs: Any) -> Any:
            guard._check_path(self_p, "Path.open")
            return guard._orig_path_open(self_p, *args, **kwargs)

        def _path_read_bytes(self_p: Path, *args: Any, **kwargs: Any) -> bytes:
            guard._check_path(self_p, "Path.read_bytes")
            return guard._orig_path_read_bytes(self_p, *args, **kwargs)

        def _path_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
            guard._check_path(self_p, "Path.read_text")
            return guard._orig_path_read_text(self_p, *args, **kwargs)

        self._stack.enter_context(patch.object(pq, "read_table", side_effect=self._guarded_read_table))
        self._stack.enter_context(patch.object(pq_core, "read_table", side_effect=self._guarded_read_table))
        self._stack.enter_context(patch.object(pq, "ParquetFile", side_effect=self._guarded_parquet_file))
        self._stack.enter_context(patch.object(pd, "read_parquet", side_effect=self._guarded_pd_read_parquet))
        self._stack.enter_context(patch.object(np, "load", side_effect=self._guarded_np_load))
        self._stack.enter_context(patch.object(Path, "open", _path_open))
        self._stack.enter_context(patch.object(Path, "read_bytes", _path_read_bytes))
        self._stack.enter_context(patch.object(Path, "read_text", _path_read_text))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._active = False
        self._stack.close()
        receipt = {
            "schema": "w16_w1a_rerank_remote_read_guard/v1",
            "script": "rerank_remote.py",
            "n_reads": len(self.reads),
            "n_denied": len(self.denied),
            "casmi_reads": 0,
            "denied": self.denied,
            "reads": self.reads,
        }
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        C.dump_json(self.receipt_path, receipt)


# -------------------------------------------------------------------------------------- Fingerprint & Safe Resume Validation (Finding #2)
def compute_run_fingerprint(
    pack_dir: Path,
    cli_opts: dict[str, Any],
    *,
    code_root: Path = ROOT,
) -> str:
    """Deterministic SHA-256 hashing all production `pipeline/**/*.py` (excluding results/tests/docs),
    `pipeline/results/combiner_v2/combiner_v2.json`, all files in `pack_dir`, and CLI options."""
    h = hashlib.sha256()
    pipe_dir = code_root / "pipeline"
    skip_parts = {"results", "tests", "docs", "__pycache__", "sources"}
    if pipe_dir.is_dir():
        py_files = sorted(
            p for p in pipe_dir.rglob("*.py")
            if p.is_file()
            and not (set(p.relative_to(pipe_dir).parts) & skip_parts)
            and not _is_locked_path(p)[0]
        )
        for p in py_files:
            rel = p.relative_to(code_root).as_posix()
            h.update(f"code:{rel}:".encode())
            h.update(p.read_bytes())
    cv2 = code_root / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
    if cv2.is_file():
        h.update(b"combiner_v2:")
        h.update(cv2.read_bytes())
    if pack_dir.is_dir():
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(pack_dir).as_posix()
                h.update(f"pack:{rel}:{C.sha256_file(p)}\n".encode())
    h.update(b"cli:")
    h.update(json.dumps(cli_opts, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _stage_keys_sha256(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    if len(df) == 0:
        return h.hexdigest()
    rows = sorted(
        zip(
            df["dataset"].astype(str),
            df["molecule_id"].astype(str),
            df["key"].astype(str),
            df["smiles"].astype(str),
        )
    )
    for d, m, k, s in rows:
        h.update(f"{d}\t{m}\t{k}\t{s}\n".encode())
    return h.hexdigest()


def _write_stage_meta(meta_path: Path, payload: dict[str, Any]) -> None:
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, meta_path)


def _try_load_validated_stage_cache(
    stage_name: str,
    dst: Path,
    meta_path: Path,
    expected_df: pd.DataFrame,
    required_cols: Sequence[str],
    run_fingerprint: str,
    *,
    any_finite_cols: Sequence[str] | None = None,
) -> pd.DataFrame | None:
    """Validate cached stage parquet against `run_fingerprint`, exact row count, `keys_sha256`,
    and finiteness over ALL expected pool + parity rows. Returns `None` on ANY mismatch."""
    if not dst.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("run_fingerprint") != run_fingerprint:
            C.log(f"[{stage_name}] cache invalidated: run_fingerprint mismatch")
            return None
        if not meta.get("parquet_sha256") or meta.get("parquet_sha256") != C.sha256_file(dst):
            C.log(f"[{stage_name}] cache invalidated: parquet_sha256 mismatch")
            return None
        df = pd.read_parquet(dst)
        if len(df) != len(expected_df) or int(meta.get("n_rows", -1)) != len(expected_df):
            C.log(f"[{stage_name}] cache invalidated: row count {len(df)} != expected {len(expected_df)}")
            return None
        missing_cols = [c for c in (*JOIN_KEYS, *required_cols) if c not in df.columns]
        if missing_cols:
            C.log(f"[{stage_name}] cache invalidated: missing columns {missing_cols}")
            return None
        exp_hash = _stage_keys_sha256(expected_df)
        cur_hash = _stage_keys_sha256(df)
        if cur_hash != exp_hash or meta.get("keys_sha256") != exp_hash:
            C.log(f"[{stage_name}] cache invalidated: keys_sha256 mismatch")
            return None
        if any_finite_cols:
            ok_fin = np.zeros(len(df), dtype=bool)
            for c in any_finite_cols:
                ok_fin |= np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64))
            if not bool(np.all(ok_fin)):
                C.log(f"[{stage_name}] cache invalidated: {int((~ok_fin).sum())} rows non-finite across {any_finite_cols}")
                return None
        else:
            for c in required_cols:
                n_bad = int((~np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64))).sum())
                if n_bad > 0:
                    C.log(f"[{stage_name}] cache invalidated: {n_bad} non-finite values in {c}")
                    return None
        return df
    except Exception as exc:  # noqa: BLE001
        C.log(f"[{stage_name}] cache invalidated on read error: {exc}")
        return None


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def verify_pack_and_inputs(pack: Path, inputs_dir: Path) -> dict[str, Any]:
    plan = json.loads((pack / "plan.json").read_text())
    if plan.get("contains_answers") is not False:
        raise RuntimeError("Refusing pack without contains_answers: false")
    bad = []
    for f in plan.get("files", []):
        p = inputs_dir / f["rel"]
        if not p.is_file():
            bad.append(f"missing {f['rel']}")
        elif f.get("bytes") is not None and int(p.stat().st_size) != int(f["bytes"]):
            bad.append(f"size mismatch {f['rel']}")
        elif f.get("sha256") and C.sha256_file(p) != f["sha256"]:
            bad.append(f"sha256 mismatch {f['rel']}")
    if bad:
        raise RuntimeError("Remote input verification failed: " + "; ".join(bad))
    return plan


def check_fast_chem_startup() -> dict[str, Any]:
    try:
        import pipeline.fast_chem as fc

        avail = bool(fc.native_available())
        info = {"native_available": avail, "fallback": "none" if avail else "pure_python_rdkit"}
    except Exception as exc:  # noqa: BLE001
        info = {"native_available": False, "fallback": "pure_python_rdkit", "error": str(exc)[:200]}
    C.log(f"fast_chem startup check: {json.dumps(info)}")
    return info


# -------------------------------------------------------------------------------------- Stage 1: ens4
def run_stage_ens4(
    man: pd.DataFrame,
    spectra3_of: dict[str, Path],
    inputs_dir: Path,
    out_dir: Path,
    *,
    device: str,
    threads: int,
    run_fingerprint: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    todo = man[man["need_ens4"].astype(bool)].sort_values(["dataset", "molecule_id", "key"]).reset_index(drop=True)
    dst = out_dir / "ens4.parquet"
    meta_p = out_dir / "ens4.meta.json"
    cols = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
    cached = _try_load_validated_stage_cache("ens4", dst, meta_p, todo, cols, run_fingerprint)
    if cached is not None:
        C.log(f"[ens4] resumed validated cache {dst.name} ({len(cached):,} rows)")
        return cached, {"resumed": True, "rows": int(len(cached)), "seconds": 0.0, "rss_mb": _rss_mb()}

    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    rk_models = [contrastive.Ranker(inputs_dir / rel, device=device, threads=threads, log=lambda *_: None) for _, rel in ENS4_CKPTS]
    frames = []
    for ds, g in todo.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        mols = sorted(set(g["molecule_id"].astype(str)))
        mol_to_idx = {m: i for i, m in enumerate(mols)}
        vmol = g["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int64)
        vsmiles = g["smiles"].astype(str).tolist()
        uniq_smis, inv_codes = np.unique(np.asarray(vsmiles, dtype=object), return_inverse=True)
        uniq_list = uniq_smis.tolist()
        spec_rk = read_spectra(spectra3_of[str(ds)], mols, ranker_columns=True)
        rk_res = contrastive.cosines_of_several(
            rk_models,
            vmol,
            inv_codes.astype(np.int64),
            lambda codes: [uniq_list[int(c)] for c in codes],
            spec_rk,
            len(mols),
            weights="formate_equal",
            processes=threads,
            pooling="weighted-mean",
            log=lambda *_: None,
        )
        part = pd.DataFrame(
            {
                "dataset": str(ds),
                "molecule_id": g["molecule_id"].astype(str),
                "key": g["key"].astype(str),
                "smiles": g["smiles"].astype(str),
                "parity_kind": g["parity_kind"].astype(str),
                "cos_A_ema": np.asarray(rk_res[0]["cosine"], np.float64),
                "cos_B_ema": np.asarray(rk_res[1]["cosine"], np.float64),
                "cos_sim67": np.asarray(rk_res[2]["cosine"], np.float64),
                "cos_final30B": np.asarray(rk_res[3]["cosine"], np.float64),
            }
        )
        frames.append(part)
    del rk_models
    gc.collect()
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_write_parquet(res, dst)
    _write_stage_meta(
        meta_p,
        {
            "run_fingerprint": run_fingerprint,
            "n_rows": int(len(res)),
            "keys_sha256": _stage_keys_sha256(res),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    dt = max(time.time() - t0, 1e-6)
    nan_cnt = int(sum((~np.isfinite(res[c])).sum() for c in cols)) if len(res) else 0
    stats = {
        "resumed": False,
        "rows": int(len(res)),
        "unique_smiles": int(res["smiles"].nunique()) if len(res) else 0,
        "seconds": round(dt, 2),
        "rows_per_s": round(len(res) / dt, 1),
        "mols_per_s": round((res["smiles"].nunique() if len(res) else 0) / dt, 1),
        "nan_count": nan_cnt,
        "rss_mb": _rss_mb(),
    }
    C.log(f"[ens4] done: {json.dumps(stats)}")
    return res, stats


# -------------------------------------------------------------------------------------- Stage 2: W13-C1 v2
def run_stage_w13c1(
    man: pd.DataFrame,
    spectra16_of: dict[str, Path],
    inputs_dir: Path,
    out_dir: Path,
    *,
    device: str,
    run_fingerprint: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    todo = man[man["need_w13c1"].astype(bool)].sort_values(["dataset", "molecule_id", "key"]).reset_index(drop=True)
    dst = out_dir / "w13c1.parquet"
    meta_p = out_dir / "w13c1.meta.json"
    cols = ("w13c1_h2", "w13c1_h1_bce")
    cached = _try_load_validated_stage_cache("w13c1", dst, meta_p, todo, cols, run_fingerprint)
    if cached is not None:
        C.log(f"[w13c1] resumed validated cache {dst.name} ({len(cached):,} rows)")
        return cached, {"resumed": True, "rows": int(len(cached)), "seconds": 0.0, "rss_mb": _rss_mb()}

    import torch
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    t0 = time.time()
    use_amp = str(device).startswith("cuda")
    scorer = SubformulaRankerScorer(
        inputs_dir / W13C1_REL,
        device=device,
        use_amp=use_amp,
        mol_batch_size=256,
        spec_batch_size=128,
    )
    frames = []
    for ds, g in todo.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        mids = sorted(set(g["molecule_id"].astype(str)))
        spectra = load_query_spectra(spectra16_of[str(ds)], mids)
        mi = {m: j for j, m in enumerate(mids)}
        sc = scorer.score_shortlist(
            mol_short=g["molecule_id"].astype(str).map(mi).to_numpy(np.int64),
            smiles_short=g["smiles"].astype(str).tolist(),
            mol_spectra={mi[m]: spectra.get(m, []) for m in mids},
            n_mol=len(mids),
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
        frames.append(
            pd.DataFrame(
                {
                    "dataset": str(ds),
                    "molecule_id": g["molecule_id"].astype(str),
                    "key": g["key"].astype(str),
                    "smiles": g["smiles"].astype(str),
                    "parity_kind": g["parity_kind"].astype(str),
                    "w13c1_h2": np.asarray(sc["h2"], np.float64),
                    "w13c1_h1_bce": np.asarray(sc["h1_bce"], np.float64),
                }
            )
        )
    del scorer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_write_parquet(res, dst)
    _write_stage_meta(
        meta_p,
        {
            "run_fingerprint": run_fingerprint,
            "n_rows": int(len(res)),
            "keys_sha256": _stage_keys_sha256(res),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    dt = max(time.time() - t0, 1e-6)
    nan_cnt = int((~np.isfinite(res["w13c1_h2"])).sum() + (~np.isfinite(res["w13c1_h1_bce"])).sum()) if len(res) else 0
    stats = {
        "resumed": False,
        "use_amp": use_amp,
        "rows": int(len(res)),
        "unique_smiles": int(res["smiles"].nunique()) if len(res) else 0,
        "seconds": round(dt, 2),
        "rows_per_s": round(len(res) / dt, 1),
        "mols_per_s": round((res["smiles"].nunique() if len(res) else 0) / dt, 1),
        "nan_count": nan_cnt,
        "rss_mb": _rss_mb(),
    }
    C.log(f"[w13c1] done: {json.dumps(stats)}")
    return res, stats


# -------------------------------------------------------------------------------------- Stage 3: FLARE v1 + v2
def run_stage_flare(
    man: pd.DataFrame,
    spectra3_of: dict[str, Path],
    inputs_dir: Path,
    out_dir: Path,
    *,
    device: str,
    threads: int,
    run_fingerprint: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    todo = man[man["need_flare"].astype(bool)].sort_values(["dataset", "molecule_id", "key"]).reset_index(drop=True)
    dst = out_dir / "flare.parquet"
    meta_p = out_dir / "flare.meta.json"
    cols = ("flare_v1", "flare_v2")
    cached = _try_load_validated_stage_cache("flare", dst, meta_p, todo, cols, run_fingerprint)
    if cached is not None:
        C.log(f"[flare] resumed validated cache {dst.name} ({len(cached):,} rows)")
        return cached, {"resumed": True, "rows": int(len(cached)), "seconds": 0.0, "rss_mb": _rss_mb()}

    import torch
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    frames = []
    for ds, g in todo.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        mols = sorted(set(g["molecule_id"].astype(str)))
        mol_to_idx = {m: i for i, m in enumerate(mols)}
        vmol = g["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int64)
        vsmiles = g["smiles"].astype(str).tolist()
        short_all = np.arange(len(g), dtype=np.int64)
        spec_rk = read_spectra(spectra3_of[str(ds)], mols, ranker_columns=True)

        fl1 = flare_scorer.score_shortlist(
            inputs_dir / FLARE_V1_REL,
            vmol,
            short_all,
            vsmiles,
            spec_rk,
            len(mols),
            adduct_weights_table="legacy",
            pooling="weighted-mean",
            flare_mode="combined",
            device=device,
            threads=threads,
            processes=threads,
            cache_dir=False,
            log=lambda *_: None,
        )
        fl2 = flare_scorer.score_shortlist(
            inputs_dir / FLARE_V2_REL,
            vmol,
            short_all,
            vsmiles,
            spec_rk,
            len(mols),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            flare_mode="combined",
            device=device,
            threads=threads,
            processes=threads,
            cache_dir=False,
            log=lambda *_: None,
        )
        frames.append(
            pd.DataFrame(
                {
                    "dataset": str(ds),
                    "molecule_id": g["molecule_id"].astype(str),
                    "key": g["key"].astype(str),
                    "smiles": g["smiles"].astype(str),
                    "parity_kind": g["parity_kind"].astype(str),
                    "flare_v1": np.asarray(fl1["flare_score"], np.float64),
                    "flare_v2": np.asarray(fl2["flare_score"], np.float64),
                }
            )
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_write_parquet(res, dst)
    _write_stage_meta(
        meta_p,
        {
            "run_fingerprint": run_fingerprint,
            "n_rows": int(len(res)),
            "keys_sha256": _stage_keys_sha256(res),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    dt = max(time.time() - t0, 1e-6)
    nan_cnt = int((~np.isfinite(res["flare_v1"])).sum() + (~np.isfinite(res["flare_v2"])).sum()) if len(res) else 0
    stats = {
        "resumed": False,
        "rows": int(len(res)),
        "unique_smiles": int(res["smiles"].nunique()) if len(res) else 0,
        "seconds": round(dt, 2),
        "rows_per_s": round(len(res) / dt, 1),
        "mols_per_s": round((res["smiles"].nunique() if len(res) else 0) / dt, 1),
        "nan_count": nan_cnt,
        "rss_mb": _rss_mb(),
    }
    C.log(f"[flare] done: {json.dumps(stats)}")
    return res, stats


# -------------------------------------------------------------------------------------- Stage 4: GLACIER v2 + ICEBERG
def run_stage_glacier(
    man: pd.DataFrame,
    spectra3_of: dict[str, Path],
    inputs_dir: Path,
    out_dir: Path,
    *,
    threads: int,
    run_fingerprint: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    todo = man[man["need_glacier"].astype(bool)].sort_values(["dataset", "molecule_id", "key"]).reset_index(drop=True)
    dst = out_dir / "glacier.parquet"
    meta_p = out_dir / "glacier.meta.json"
    cached = _try_load_validated_stage_cache(
        "glacier", dst, meta_p, todo, ("glacier_v2", "iceberg_bf"), run_fingerprint, any_finite_cols=("glacier_v2", "iceberg_bf")
    )
    if cached is not None:
        C.log(f"[glacier] resumed validated cache {dst.name} ({len(cached):,} rows)")
        return cached, {"resumed": True, "rows": int(len(cached)), "seconds": 0.0, "rss_mb": _rss_mb()}

    import torch
    from pipeline.iceberg import scorer as iceberg_scorer
    from pipeline.isomer_rank import combiner, scorers
    from pipeline.isomer_rank.virtual_np_stage import ENS4_WEIGHT_SET

    t0 = time.time()
    w_ship = combiner.resolve(ENS4_WEIGHT_SET)
    frames = []
    ib_filled_total = 0
    for ds, g in todo.groupby("dataset", sort=True):
        g = g.reset_index(drop=True)
        mols = sorted(set(g["molecule_id"].astype(str)))
        mol_to_idx = {m: i for i, m in enumerate(mols)}
        vmol = g["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int64)
        vkeys = g["key"].astype(str).tolist()
        vsmiles = g["smiles"].astype(str).tolist()
        n_v = len(g)
        short_all = np.arange(n_v, dtype=np.int64)
        spec_path = spectra3_of[str(ds)]

        with tempfile.TemporaryDirectory(prefix="rerank_glacier_") as tmpd:
            cand_dir = Path(tmpd)
            pq.write_table(
                pa.table({"smiles": pa.array(vsmiles, pa.string()), "key": pa.array(vkeys, pa.string())}),
                cand_dir / "candidates.parquet",
            )
            gl_sc, _ = scorers.glacier_routed(
                w_ship,
                cand_dir,
                spec_path,
                mols,
                vmol,
                np.arange(n_v, dtype=np.int64),
                short_all,
                simulations=None,
                glacier=None,
                processes=threads,
                log=lambda *_: None,
                cache=out_dir / "_tmp_cache" / "glacier_mh",
                pos_checkpoint=inputs_dir / GLACIER_POS_REL,
                pos_instrument="timsTOF",
                pos_cache=out_dir / "_tmp_cache" / "glacier_v2_pos",
                pos_mode="mh",
                neg_checkpoint=inputs_dir / GLACIER_NEG_REL,
                neg_instrument="timsTOF",
                neg_cache=out_dir / "_tmp_cache" / "glacier_v2_neg",
                neg_mode="adduct_energy",
                neg_null_energy="35ev",
                energy_match=True,
                null_energy="merge204060",
                metric="hybrid",
                metric_scope="all",
                entropy_weight=0.5,
                batch_size=64,
            )
        gl_sc = np.asarray(gl_sc, np.float64)
        ib_sc = np.full(n_v, np.nan, np.float64)
        if (~np.isfinite(gl_sc)).any():
            ib_sc, _ = iceberg_scorer.score_shortlist(
                inputs_dir / ICEBERG_REL,
                spec_path,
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
                cache=out_dir / "_tmp_cache" / "iceberg",
                processes=threads,
                log=lambda *_: None,
            )
            ib_sc = np.asarray(ib_sc, np.float64)
            ib_filled_total += int(np.isfinite(ib_sc).sum())

        frames.append(
            pd.DataFrame(
                {
                    "dataset": str(ds),
                    "molecule_id": g["molecule_id"].astype(str),
                    "key": g["key"].astype(str),
                    "smiles": g["smiles"].astype(str),
                    "parity_kind": g["parity_kind"].astype(str),
                    "glacier_v2": gl_sc,
                    "iceberg_bf": ib_sc,
                }
            )
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_write_parquet(res, dst)
    _write_stage_meta(
        meta_p,
        {
            "run_fingerprint": run_fingerprint,
            "n_rows": int(len(res)),
            "keys_sha256": _stage_keys_sha256(res),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    dt = max(time.time() - t0, 1e-6)
    nan_gl = int((~np.isfinite(res["glacier_v2"])).sum()) if len(res) else 0
    nan_both = int((~np.isfinite(res["glacier_v2"]) & ~np.isfinite(res["iceberg_bf"])).sum()) if len(res) else 0
    stats = {
        "resumed": False,
        "rows": int(len(res)),
        "unique_smiles": int(res["smiles"].nunique()) if len(res) else 0,
        "seconds": round(dt, 2),
        "rows_per_s": round(len(res) / dt, 1),
        "mols_per_s": round((res["smiles"].nunique() if len(res) else 0) / dt, 1),
        "glacier_nan_count": nan_gl,
        "iceberg_backfilled": ib_filled_total,
        "uncovered_nan_count": nan_both,
        "rss_mb": _rss_mb(),
    }
    C.log(f"[glacier] done: {json.dumps(stats)}")
    return res, stats


# -------------------------------------------------------------------------------------- Stage 5: F7-AnaCross
def run_stage_anacross(
    plan: dict[str, Any],
    pack: Path,
    inputs_dir: Path,
    out_dir: Path,
    *,
    device: str,
    deadline: float | None,
    run_fingerprint: str = "",
) -> dict[str, Any]:
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC

    bundles = [pack / b for b in plan.get("anacross_bundles", [])]
    if not bundles:
        return {"skipped": True, "complete": True, "seconds": 0.0, "rss_mb": _rss_mb()}

    t0 = time.time()
    ana_dir = out_dir / "anacross"
    ana_dir.mkdir(parents=True, exist_ok=True)
    ck_paths = [inputs_dir / r for r in ANACROSS_RELS]
    ckpts = PS.load_checkpoints({}, ck_paths, log=C.log)
    done: list[str] = []
    valid_nan_total = 0
    total_jobs = 0

    for b in bundles:
        ident = SC.bundle_identity(b)
        st, uq, uc, ju, _ = SC.load_bundle(b)
        valid_mask = ju >= 0
        total_jobs += int(len(ju))
        for ck_path, ck in zip(ck_paths, ckpts):
            dst = ana_dir / f"{b.stem}__{ck_path.stem}.npz"
            meta_p = ana_dir / f"{b.stem}__{ck_path.stem}.meta.json"
            if dst.is_file() and meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text())
                    if (
                        meta.get("run_fingerprint") == run_fingerprint
                        and meta.get("bundle_digest") == ident["bundle_digest"]
                        and meta.get("npz_sha256")
                        and meta.get("npz_sha256") == C.sha256_file(dst)
                    ):
                        with np.load(dst, allow_pickle=False) as d:
                            if str(d["bundle_digest"][0]) == ident["bundle_digest"] and d["z"].shape == ju.shape:
                                n_nan = int((~np.isfinite(d["z"][valid_mask])).sum())
                                if n_nan == 0:
                                    done.append(dst.name)
                                    C.log(f"  [anacross] resumed validated cache {dst.name}")
                                    continue
                except Exception:  # noqa: BLE001
                    pass
            if deadline is not None and time.time() > deadline:
                C.log("  watchdog: deadline reached before an AnaCross seed; stopping cleanly")
                return {
                    "done": done,
                    "complete": False,
                    "device": device,
                    "use_amp": False,
                    "scorer": "prod_scorer.score_jobs",
                    "seconds": round(time.time() - t0, 2),
                    "rss_mb": _rss_mb(),
                }
            z, ens_info = PS.score_jobs([ck], st, uq, uc, ju, device=device, use_amp=False)
            n_nan = int((~np.isfinite(z[valid_mask])).sum())
            valid_nan_total += n_nan
            if n_nan > 0:
                raise RuntimeError(f"AnaCross {dst.name} produced {n_nan} non-finite values on valid slate slots!")
            tmp = dst.with_suffix(".tmp.npz")
            np.savez(tmp, z=z.astype(np.float32), bundle_digest=np.array([ident["bundle_digest"]]))
            os.replace(tmp, dst)
            _write_stage_meta(
                meta_p,
                {
                    "run_fingerprint": run_fingerprint,
                    "bundle_digest": ident["bundle_digest"],
                    "npz_sha256": C.sha256_file(dst),
                    "shape": list(z.shape),
                    "nan_valid_slots": n_nan,
                },
            )
            done.append(dst.name)
            C.log(f"  [anacross] {dst.name}: shape={z.shape} dtype={ens_info.get('dtype')} nan_valid={n_nan}")

    dt = max(time.time() - t0, 1e-6)
    info = {
        "done": done,
        "complete": True,
        "device": device,
        "use_amp": False,
        "scorer": "prod_scorer.score_jobs",
        "n_jobs": int(total_jobs),
        "nan_valid_slots": int(valid_nan_total),
        "seconds": round(dt, 2),
        "jobs_per_s": round(total_jobs / dt, 1),
        "rss_mb": _rss_mb(),
    }
    C.log(f"[anacross] done: {json.dumps(info)}")
    return info


# -------------------------------------------------------------------------------------- Strict Fail-Closed Parity Gate (Finding #3 & #7)
def _pearson_r(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2:
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compute_parity_report(
    man: pd.DataFrame,
    merged: pd.DataFrame,
    *,
    anacross_dir: Path | None = None,
    pack_dir: Path | None = None,
    require_anacross: bool = False,
    min_parity_rows: int = DEFAULT_MIN_PARITY_ROWS,
    glacier_ref_overrides: dict[tuple[str, str, str], float] | None = None,
) -> dict[str, Any]:
    """Fail-closed parity gate (Finding #3):
    Enforces `n_expected >= min_parity_rows`, unique/complete `(dataset, molecule_id, key)` identity
    coverage matching ALL expected parity rows in `manifest.parquet` (rejecting duplicates or 5-row
    substitutions), tolerance + Pearson `r > 0.999` on all 9 channels, and AnaCross completeness."""
    par_man = man[man["parity_kind"] == "dev04_full"]
    n_expected = int(len(par_man))
    reasons: list[str] = []
    if n_expected == 0:
        return {"passed": False, "reason": "no dev04_full parity rows in manifest", "n_expected": 0, "channels": {}, "reasons": ["no parity rows"]}

    ok = True
    if n_expected < int(min_parity_rows):
        ok = False
        reasons.append(f"insufficient parity rows: {n_expected} < min_parity_rows={int(min_parity_rows)}")

    par_sc = merged[merged["parity_kind"] == "dev04_full"] if "parity_kind" in merged.columns else merged
    # Reject duplicate (dataset, molecule_id, key) identities in scored parity rows!
    n_dups = int(par_sc.duplicated(IDENTITY_KEYS).sum()) if len(par_sc) else 0
    if n_dups > 0:
        ok = False
        reasons.append(f"duplicate parity identities in scored output: {n_dups}")

    exp_ids = set(zip(par_man["dataset"].astype(str), par_man["molecule_id"].astype(str), par_man["key"].astype(str)))
    got_ids = set(zip(par_sc["dataset"].astype(str), par_sc["molecule_id"].astype(str), par_sc["key"].astype(str))) if len(par_sc) else set()
    if len(exp_ids) != n_expected:
        ok = False
        reasons.append(f"manifest parity identities not unique: {len(exp_ids)}/{n_expected}")
    missing_ids = exp_ids - got_ids
    extra_ids = got_ids - exp_ids
    if missing_ids or extra_ids:
        ok = False
        reasons.append(f"parity identity coverage mismatch: missing={len(missing_ids)}, extra={len(extra_ids)}")

    m = par_man.merge(
        par_sc.drop(columns=["parity_kind"], errors="ignore"),
        on=JOIN_KEYS,
        how="inner",
        suffixes=("_man", ""),
    )
    if glacier_ref_overrides and len(m) and "ref_glacier_v2" in m.columns:
        ov_vals = [
            glacier_ref_overrides.get((str(d), str(mid), str(k)), float(orig))
            for d, mid, k, orig in zip(m["dataset"], m["molecule_id"], m["key"], m["ref_glacier_v2"])
        ]
        m = m.copy()
        m["ref_glacier_v2"] = np.asarray(ov_vals, dtype=np.float64)
    if len(m) != n_expected:
        ok = False
        reasons.append(f"merged parity rows {len(m)} != expected {n_expected}")

    channels: dict[str, Any] = {}
    for col in REQUIRED_PARITY_CHANNELS:
        ref_col = f"ref_{col}"
        if ref_col not in m.columns or col not in m.columns:
            channels[col] = {"n": 0, "expected": n_expected, "passed": False, "reason": "missing column"}
            reasons.append(f"missing channel {col}")
            ok = False
            continue
        x = pd.to_numeric(m[col], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(m[ref_col], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(x) & np.isfinite(y)
        n = int(fin.sum())
        if n != n_expected:
            channels[col] = {"n": n, "expected": n_expected, "passed": False, "reason": f"finite {n}/{n_expected}"}
            reasons.append(f"channel {col} finite {n}/{n_expected}")
            ok = False
            continue
        d = np.abs(x[fin] - y[fin])
        r = _pearson_r(x[fin], y[fin])
        entry: dict[str, Any] = {
            "n": n,
            "expected": n_expected,
            "max_abs": round(float(np.max(d)), 6),
            "median_abs": round(float(np.median(d)), 6),
            "p95_abs": round(float(np.quantile(d, 0.95)), 6),
            "pearson_r": round(float(r), 6) if r is not None else None,
        }
        corr_ok = (r is not None) and (r > MIN_PARITY_CORR)
        if col in PARITY_DIST:
            rule = PARITY_DIST[col]
            entry["rule"] = rule
            tol_ok = (
                entry["median_abs"] <= rule["median"]
                and entry["p95_abs"] <= rule["p95"]
                and entry["max_abs"] <= rule["max"]
            )
        else:
            tol = PARITY_TOL_MAX.get(col, 5e-3)
            entry["tol_max"] = tol
            tol_ok = entry["max_abs"] <= tol
        ch_ok = bool(tol_ok and corr_ok)
        entry["passed"] = ch_ok
        if not ch_ok:
            ok = False
            reasons.append(f"channel {col} failed (max_abs={entry['max_abs']}, r={entry['pearson_r']})")
        channels[col] = entry

    ana_check: dict[str, Any] = {"required": bool(require_anacross), "passed": True}
    if require_anacross:
        if anacross_dir is None or pack_dir is None or not anacross_dir.is_dir():
            ana_check = {"required": True, "passed": False, "reason": "anacross output directory missing"}
            ok = False
            reasons.append("missing anacross outputs")
        else:
            from pipeline.orth_anacross import scoring as SC

            b_path = pack_dir / "anacross_sets.npz"
            if not b_path.is_file():
                ana_check = {"required": True, "passed": False, "reason": "anacross bundle missing"}
                ok = False
                reasons.append("missing anacross bundle")
            else:
                ident = SC.bundle_identity(b_path)
                _, _, _, ju, _ = SC.load_bundle(b_path)
                valid_mask = ju >= 0
                zfiles = sorted(anacross_dir.glob("anacross_sets__*.npz"))
                if len(zfiles) != 2:
                    ana_check = {"required": True, "passed": False, "reason": f"expected 2 seed files, found {len(zfiles)}"}
                    ok = False
                    reasons.append(ana_check["reason"])
                else:
                    n_nan_tot = 0
                    dig_ok = True
                    for zf in zfiles:
                        with np.load(zf, allow_pickle=False) as d:
                            if str(d["bundle_digest"][0]) != ident["bundle_digest"] or d["z"].shape != ju.shape:
                                dig_ok = False
                            else:
                                n_nan_tot += int((~np.isfinite(d["z"][valid_mask])).sum())
                    ana_ok = dig_ok and (n_nan_tot == 0) and (len(ju) > 0)
                    ana_check = {
                        "required": True,
                        "n_seed_files": len(zfiles),
                        "n_jobs": int(len(ju)),
                        "digest_ok": dig_ok,
                        "nan_valid_slots": n_nan_tot,
                        "passed": bool(ana_ok),
                    }
                    if not ana_ok:
                        ok = False
                        reasons.append(f"anacross check failed: {ana_check}")

    return {
        "passed": bool(ok and len(channels) == len(REQUIRED_PARITY_CHANNELS)),
        "min_parity_rows": int(min_parity_rows),
        "n_expected": n_expected,
        "n_parity_rows": int(len(m)),
        "n_duplicate_identities": n_dups,
        "channels": channels,
        "anacross": ana_check,
        "reasons": reasons,
    }


def remote_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="ens4,w13c1,flare,glacier,anacross")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget-seconds", type=float, default=0.0)
    ap.add_argument("--min-parity-rows", type=int, default=DEFAULT_MIN_PARITY_ROWS)
    ap.add_argument("--gnps-known-glacier", type=Path, default=None)
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    with RemoteReadGuard(a.out / "rerank_remote_read_guard.json"):
        os.environ["MASS_SPEC_INPUTS"] = str(a.inputs)
        import torch

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        if dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        threads = max(1, min(int(a.threads), 8))
        torch.set_num_threads(threads)

        t0 = time.time()
        deadline = (t0 + float(a.budget_seconds)) if a.budget_seconds > 0 else None
        plan = verify_pack_and_inputs(a.pack, a.inputs)
        fc_info = check_fast_chem_startup()

        cli_opts = {
            "stages": a.stages,
            "device": dev,
            "min_parity_rows": int(a.min_parity_rows),
        }
        run_fp = compute_run_fingerprint(a.pack, cli_opts)

        man = pd.read_parquet(a.pack / "manifest.parquet")
        spectra3_of = {d: a.pack / p for d, p in plan["spectra3"].items()}
        spectra16_of = {d: a.pack / p for d, p in plan["spectra16"].items()}
        stages = [s.strip() for s in a.stages.split(",") if s.strip()]

        status: dict[str, Any] = {
            "schema": "w16_w1a_rerank_remote_status/v3",
            "run_fingerprint": run_fp,
            "device": dev,
            "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "threads": threads,
            "min_parity_rows": int(a.min_parity_rows),
            "fast_chem": fc_info,
            "manifest_rows": int(len(man)),
            "pool_rows": int((man["parity_kind"] == "").sum()),
            "parity_rows": int((man["parity_kind"] != "").sum()),
            "stages": {},
            "complete": False,
        }

        def _save_status() -> None:
            status["wall_seconds"] = round(time.time() - t0, 2)
            status["peak_rss_mb"] = _rss_mb()
            tmp = a.out / "status.json.tmp"
            tmp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(tmp, a.out / "status.json")

        def _over_budget(stage_name: str) -> bool:
            if deadline is not None and time.time() > deadline:
                C.log(f"Budget deadline reached before stage {stage_name}; stopping cleanly.")
                return True
            return False

        ens4_df = w13_df = flare_df = gl_df = None
        stopped_early = False

        if "ens4" in stages:
            if _over_budget("ens4"):
                stopped_early = True
            else:
                ens4_df, status["stages"]["ens4"] = run_stage_ens4(
                    man, spectra3_of, a.inputs, a.out, device=dev, threads=threads, run_fingerprint=run_fp
                )
                _save_status()

        if not stopped_early and "w13c1" in stages:
            if _over_budget("w13c1"):
                stopped_early = True
            else:
                w13_df, status["stages"]["w13c1"] = run_stage_w13c1(
                    man, spectra16_of, a.inputs, a.out, device=dev, run_fingerprint=run_fp
                )
                _save_status()

        if not stopped_early and "flare" in stages:
            if _over_budget("flare"):
                stopped_early = True
            else:
                flare_df, status["stages"]["flare"] = run_stage_flare(
                    man, spectra3_of, a.inputs, a.out, device=dev, threads=threads, run_fingerprint=run_fp
                )
                _save_status()

        if not stopped_early and "glacier" in stages:
            if _over_budget("glacier"):
                stopped_early = True
            else:
                gl_df, status["stages"]["glacier"] = run_stage_glacier(
                    man, spectra3_of, a.inputs, a.out, threads=threads, run_fingerprint=run_fp
                )
                _save_status()

        if not stopped_early and "anacross" in stages:
            if _over_budget("anacross"):
                stopped_early = True
            else:
                ana_st = run_stage_anacross(
                    plan, a.pack, a.inputs, a.out, device=dev, deadline=deadline, run_fingerprint=run_fp
                )
                status["stages"]["anacross"] = ana_st
                if not ana_st.get("complete", False):
                    stopped_early = True
                _save_status()

        base_cols = ["query_id", "dataset", "molecule_id", "is_blind_control", "key", "smiles", "formula_key", "parity_kind"]
        merged = man[base_cols].copy()
        merged["formula_key"] = merged["formula_key"].astype(np.uint64)
        if ens4_df is not None and len(ens4_df):
            merged = merged.merge(
                ens4_df[JOIN_KEYS + ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"]],
                on=JOIN_KEYS,
                how="left",
            )
        if w13_df is not None and len(w13_df):
            merged = merged.merge(w13_df[JOIN_KEYS + ["w13c1_h2", "w13c1_h1_bce"]], on=JOIN_KEYS, how="left")
        if flare_df is not None and len(flare_df):
            merged = merged.merge(flare_df[JOIN_KEYS + ["flare_v1", "flare_v2"]], on=JOIN_KEYS, how="left")
        if gl_df is not None and len(gl_df):
            merged = merged.merge(gl_df[JOIN_KEYS + ["glacier_v2", "iceberg_bf"]], on=JOIN_KEYS, how="left")

        if len(merged) != len(man):
            raise RuntimeError(f"Merged row count mismatch: {len(merged)} vs {len(man)}")
        _atomic_write_parquet(merged, a.out / "all_reranked.parquet")

        gl_ref_ov: dict[tuple[str, str, str], float] | None = None
        if a.gnps_known_glacier and a.gnps_known_glacier.is_file():
            gdf = pd.read_parquet(a.gnps_known_glacier)
            gl_ref_ov = {
                (str(r.dataset), str(r.molecule_id), str(r.key)): float(r.glacier_v2_merge204060)
                for r in gdf.itertuples(index=False)
                if np.isfinite(r.glacier_v2_merge204060)
            }
        req_ana = bool("anacross" in stages and plan.get("anacross_bundles"))
        status["parity"] = compute_parity_report(
            man,
            merged,
            anacross_dir=a.out / "anacross",
            pack_dir=a.pack,
            require_anacross=req_ana,
            min_parity_rows=int(a.min_parity_rows),
            glacier_ref_overrides=gl_ref_ov,
        )
        status["complete"] = bool(not stopped_early)
        _save_status()
        C.log(
            f"Remote rerank finished: complete={status['complete']} wall={status['wall_seconds']}s "
            f"parity_passed={status['parity'].get('passed')}"
        )
        if status["complete"] and not status["parity"].get("passed"):
            raise RuntimeError(f"Parity gate failed closed: {json.dumps(status['parity'])}")
    return 0


if __name__ == "__main__":
    sys.exit(remote_main())
