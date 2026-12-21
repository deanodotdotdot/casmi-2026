"""Stage-1 Colab `1x L4` (`~0.5 CU`) runner for `QM-01` + shared `dev04` top-25 `AIMNet2` cache.

IMPORTANT (`AGENTS.md` Two-Role Rule):
  - Stage 0 runs `--prepare-only` / `--dry-run` ONLY (`0 CU`, zero Colab calls).
  - `--run-colab` is coordinator-only AFTER fresh read-only reviewer `PASS`.
  - Clean-room `MIT` `aimnet` (`isayevlab/aimnetcentral`) ONLY; installed inside the remote
    Colab VM, NEVER into local `.venv`.

Workflow:
  1. Extract unique stereo-stripped top-25 shortlist SMILES from `dev04_cube` (`--scope fast_kill`
     or `--scope full_dev04`, zero CASMI access) and determine per-SMILES required polarities
     (`has_pos_query`, `has_neg_query`) directly from `molecules.parquet`.
  2. Locally embed neutral 3D conformers (reusable by `QM-01`, `QM-02`, `QM-03`) with hard
     `3.0 s` worker-process timeout, then build neutral-anchored `+1`/`-1` ion geometries in
     parallel across `n_workers` (`OMP_NUM_THREADS=1`, short local `MMFF94s` relax `maxIters=40`,
     zero conformer-mismatch noise).
  3. On Colab `1x L4` (`--run-colab`, zero RDKit dependency inside remote VM):
     - Install `aimnet pyarrow pandas` cleanly inside the remote VM.
     - Run zero-RDKit 5-molecule `run_aimnet_smoke_check()` first (verifies version, MIT license,
       GPU device, throughput, and Mode 1 `mol_idx` / Mode 0 `exact_len` parity).
     - Evaluate all geometries using `recommended_batch_mode` and download
       `aimnet_cache_<scope>_<model>.parquet` back with SHA-256 verification.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import colab_client as CC
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.paths import OUT
from pipeline.qm.aimnet_runner import validate_aimnet_model_name
from pipeline.qm.conformers import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MMFF_MAX_ITERS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TIMEOUT_S,
    ConformerResult,
    extract_dev04_top25_smiles,
    generate_conformers_batch,
    load_conformer_cache,
    save_conformer_cache,
)
from pipeline.qm.mobile_proton import build_qm01_inputs_for_smiles
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

WORK_BUILD = OUT / "qm01_mobile_proton"

REMOTE_WORKER_SCRIPT = r'''"""Remote Colab GPU worker for QM-01 AIMNet2 single-point evaluation (zero RDKit)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/content/qm_code")

from pipeline.qm.aimnet_runner import (
    QMInputItem,
    evaluate_aimnet_batch,
    load_aimnet_calculator,
    run_aimnet_smoke_check,
    save_aimnet_cache,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-parquet", required=True)
    ap.add_argument("--out-parquet", required=True)
    ap.add_argument("--smoke-json", required=True)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    print(f"[qm01-remote] Loading MIT AIMNet2 model={args.model}", flush=True)
    calc, _ = load_aimnet_calculator(args.model)
    smoke = run_aimnet_smoke_check(args.model, calculator=calc)
    Path(args.smoke_json).write_text(json.dumps(smoke, indent=2, sort_keys=True) + "\n")
    print("[qm01-remote] Smoke check:", json.dumps(smoke), flush=True)

    df = pd.read_parquet(args.inputs_parquet)
    print(f"[qm01-remote] Loaded {len(df)} geometries from {args.inputs_parquet}", flush=True)

    items = []
    for row in df.itertuples(index=False):
        n = int(row.n_atoms)
        nums = np.frombuffer(row.numbers_bytes, dtype="<i2").astype(np.int16, copy=True)
        xyz = np.frombuffer(row.coords_bytes, dtype="<f4").reshape(n, 3).astype(np.float32, copy=True)
        items.append(
            QMInputItem(
                cache_key=str(row.cache_key),
                canonical_smiles=str(row.canonical_smiles),
                site_idx=int(row.site_idx),
                charge=int(row.charge),
                mult=int(row.mult),
                numbers=nums,
                coords=xyz,
            )
        )

    batch_mode = str(smoke.get("recommended_batch_mode", "exact_len"))
    print(f"[qm01-remote] Evaluating with batch_mode={batch_mode}, batch_size={args.batch_size}", flush=True)
    t0 = time.perf_counter()
    outputs = evaluate_aimnet_batch(
        items,
        calculator=calc,
        model_name=args.model,
        batch_size=int(args.batch_size),
        batch_mode=batch_mode,
    )
    dt = time.perf_counter() - t0
    n_ok = sum(1 for r in outputs if r.ok)
    print(
        f"[qm01-remote] Finished {n_ok}/{len(outputs)} geometries in {dt:.1f}s "
        f"({len(outputs)/max(dt, 1e-6):.1f} geom/s)",
        flush=True,
    )
    save_aimnet_cache(
        outputs,
        Path(args.out_parquet),
        meta_json=Path(args.out_parquet).with_suffix(".meta.json"),
    )


if __name__ == "__main__":
    main()
'''


def _extract_base_nolib_scores(cube_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load `dev04_cube` and extract `wave_d_s4_t1a_v2_t1c` `nolib` scores (zero CASMI)."""
    _manifest, molecules, base, channels = DC.load_cube(cube_dir)
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    nolib_by_ds: dict[str, np.ndarray] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if str(ctx["mode"]) == "nolib":
            nolib_by_ds[str(ds)] = tot.copy()
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("nolib",),
        hook=_capture,
        cube_dir=cube_dir,
    )

    scores = np.zeros(len(base), dtype=np.float64)
    for ds, arr in nolib_by_ds.items():
        mask = base["dataset"].astype(str).to_numpy() == ds
        scores[mask] = arr
    return molecules, base, scores


def build_qm_code_tarball(out_tar: Path) -> Path:
    """Package lean zero-RDKit `pipeline/qm` runner files into a compact tarball for Colab."""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files = [
        ROOT / "pipeline" / "__init__.py",
        ROOT / "pipeline" / "qm" / "__init__.py",
        ROOT / "pipeline" / "qm" / "aimnet_runner.py",
    ]
    with tarfile.open(out_tar, "w:gz") as tf:
        for p in files:
            rel = p.relative_to(ROOT)
            tf.add(p, arcname=str(rel))
    return out_tar


def _ion_worker_chunk(
    args: tuple[list[tuple[str, ConformerResult | None, bool, bool]], int, int],
) -> list[dict[str, Any]]:
    chunk, max_sites, ion_relax_iters = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rows: list[dict[str, Any]] = []
    for smi, n_conf, need_pos, need_neg in chunk:
        items = build_qm01_inputs_for_smiles(
            smi,
            include_pos=need_pos,
            include_neg=need_neg,
            max_sites=max_sites,
            neutral_conformer=n_conf,
            ion_relax_iters=ion_relax_iters,
        )
        for it in items:
            rows.append(
                {
                    "cache_key": it.cache_key,
                    "canonical_smiles": it.canonical_smiles,
                    "site_idx": int(it.site_idx),
                    "charge": int(it.charge),
                    "mult": int(it.mult),
                    "n_atoms": int(len(it.numbers)),
                    "numbers_bytes": np.asarray(it.numbers, dtype="<i2").tobytes(),
                    "coords_bytes": np.asarray(it.coords, dtype="<f4").tobytes(),
                }
            )
    return rows


def _infer_required_polarities(
    molecules: pd.DataFrame,
    shortlist_df: pd.DataFrame,
) -> dict[str, tuple[bool, bool]]:
    """Map each `canonical_smiles` to `(need_pos, need_neg)` from its querying `dev04` molecules."""
    pos_col = "has_pos_query" if "has_pos_query" in molecules.columns else "has_pos"
    neg_col = "has_neg_query" if "has_neg_query" in molecules.columns else "has_neg"
    mol_pol: dict[tuple[str, str], tuple[bool, bool]] = {}
    for r in molecules[["dataset", "molecule_id", pos_col, neg_col]].itertuples(index=False):
        mol_pol[(str(r[0]), str(r[1]))] = (bool(r[2]), bool(r[3]))

    need: dict[str, list[bool]] = {}
    for r in shortlist_df[["dataset", "molecule_id", "canonical_smiles"]].itertuples(index=False):
        can = str(r[2])
        if not can:
            continue
        hp, hn = mol_pol.get((str(r[0]), str(r[1])), (True, True))
        if can not in need:
            need[can] = [hp, hn]
        else:
            need[can][0] = need[can][0] or hp
            need[can][1] = need[can][1] or hn
    return {k: (v[0], v[1]) for k, v in need.items()}


def prepare_local_geometries(
    *,
    scope: str = "fast_kill",
    top_k: int = 25,
    max_sites: int = 10,
    ion_relax_iters: int = 40,
    max_smiles: int | None = None,
    n_workers: int = 4,
    out_dir: Path = WORK_BUILD,
    cube_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare shared stereo-stripped neutral conformers + polarity-filtered neutral-anchored ions (`0 CU`)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cube = DC.resolve_cube_dir(cube_dir)
    molecules, base, nolib_scores = _extract_base_nolib_scores(resolved_cube)
    elem_classes = DC.molecule_element_classes(molecules)

    uniq_smiles, shortlist_df = extract_dev04_top25_smiles(
        molecules,
        base,
        nolib_scores,
        scope=scope,
        top_k=top_k,
        element_classes=elem_classes,
    )
    total_scope_smiles = len(uniq_smiles)
    pol_map = _infer_required_polarities(molecules, shortlist_df)
    if max_smiles is not None and max_smiles > 0:
        uniq_smiles = uniq_smiles[: int(max_smiles)]

    shortlist_path = out_dir / f"shortlist_{scope}_top{top_k}.parquet"
    shortlist_df.to_parquet(shortlist_path, index=False, compression="zstd")

    t_neutral0 = time.perf_counter()
    neutral_cache_path = out_dir / f"neutral_conformers_{scope}_top{top_k}.parquet"
    if neutral_cache_path.is_file():
        neutral_map = load_conformer_cache(neutral_cache_path)
    else:
        neutral_map = {}

    missing_neutral = [s for s in uniq_smiles if s not in neutral_map]
    if missing_neutral:
        new_confs = generate_conformers_batch(
            missing_neutral,
            random_seed=DEFAULT_RANDOM_SEED,
            max_attempts=DEFAULT_MAX_ATTEMPTS,
            mmff_max_iters=DEFAULT_MMFF_MAX_ITERS,
            timeout_s=DEFAULT_TIMEOUT_S,
            n_workers=n_workers,
        )
        for c in new_confs:
            neutral_map[c.canonical_smiles] = c
        save_conformer_cache(
            [neutral_map[s] for s in uniq_smiles if s in neutral_map],
            neutral_cache_path,
            meta_json=neutral_cache_path.with_suffix(".meta.json"),
            scope=scope,
        )
    t_neutral1 = time.perf_counter()

    # Build polarity-filtered, neutral-anchored (+1/-1) QMInputItems in parallel
    t_ion0 = time.perf_counter()
    work_items = [
        (smi, neutral_map.get(smi), *pol_map.get(smi, (True, True)))
        for smi in uniq_smiles
    ]
    nw = max(1, int(n_workers))
    qm_rows: list[dict[str, Any]] = []
    if nw == 1 or len(work_items) < 8:
        qm_rows = _ion_worker_chunk((work_items, max_sites, ion_relax_iters))
    else:
        chunk_size = max(4, (len(work_items) + nw * 4 - 1) // (nw * 4))
        chunks = [
            (work_items[i : i + chunk_size], max_sites, ion_relax_iters)
            for i in range(0, len(work_items), chunk_size)
        ]
        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        with ctx.Pool(processes=min(nw, len(chunks))) as pool:
            for part in pool.map(_ion_worker_chunk, chunks):
                qm_rows.extend(part)
    t_ion1 = time.perf_counter()

    inputs_parquet = out_dir / f"qm01_inputs_{scope}_top{top_k}.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(qm_rows), preserve_index=False),
        inputs_parquet,
        compression="zstd",
    )

    n_ok_neutral = sum(1 for s in uniq_smiles if s in neutral_map and neutral_map[s].ok)
    neutral_s = t_neutral1 - t_neutral0
    ion_s = t_ion1 - t_ion0
    per_smi_s = (neutral_s + ion_s) / max(len(uniq_smiles), 1)
    summary = {
        "scope": scope,
        "top_k": int(top_k),
        "n_workers": int(nw),
        "total_scope_smiles": int(total_scope_smiles),
        "n_unique_smiles": len(uniq_smiles),
        "n_neutral_ok": int(n_ok_neutral),
        "n_qm_geometries": len(qm_rows),
        "geometries_per_smiles": round(len(qm_rows) / max(len(uniq_smiles), 1), 2),
        "neutral_embed_s": round(neutral_s, 2),
        "ion_relax_s": round(ion_s, 2),
        "total_prep_s": round(time.perf_counter() - t0, 2),
        "projected_full_scope_min_at_current_workers": round(
            (per_smi_s * total_scope_smiles) / 60.0, 1
        ),
        "shortlist_parquet": str(shortlist_path),
        "neutral_conformer_cache": str(neutral_cache_path),
        "qm_inputs_parquet": str(inputs_parquet),
    }
    (out_dir / f"prepare_summary_{scope}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_colab_aimnet(
    *,
    inputs_parquet: Path,
    out_parquet: Path,
    model_name: str = "aimnet2",
    gpu: str = "L4",
    fallback_gpu: str = "T4",
    timeout_seconds: int = 1800,
    max_cu_budget: float = 1.5,
    batch_size: int = 64,
    session_name: str = "qm01-aimnet2-l4",
    dry_run: bool = True,
    session_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute batched `AIMNet2` evaluation on Colab `1x L4` (or validate budget in `--dry-run`)."""
    model = validate_aimnet_model_name(model_name)
    budget = CC.compute_cu_budget_check(
        gpu=gpu,
        fallback_gpu=fallback_gpu,
        timeout_seconds=timeout_seconds,
        max_cu_budget=max_cu_budget,
    )
    if not budget["within_budget"]:
        raise RuntimeError(f"Colab CU budget check FAILED: {budget}")

    if dry_run:
        return {
            "dry_run": True,
            "model": model,
            "inputs_parquet": str(inputs_parquet),
            "out_parquet": str(out_parquet),
            "budget_check": budget,
            "session_name": session_name,
        }

    if not inputs_parquet.is_file():
        raise FileNotFoundError(f"Missing inputs parquet: {inputs_parquet}")

    gpus_tuple = tuple(budget["candidate_gpus"])
    out_dir = out_parquet.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    factory = session_factory if session_factory is not None else CC.ColabSession

    with tempfile.TemporaryDirectory(prefix="qm01_colab_") as tmpd:
        tmp = Path(tmpd)
        code_tar = build_qm_code_tarball(tmp / "qm_code.tar.gz")
        worker_py = tmp / "remote_qm01_worker.py"
        worker_py.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

        with factory(
            session_name,
            out_dir,
            gpus=gpus_tuple,
            ledger_path=out_dir / "colab_cu_ledger.jsonl",
        ) as sess:
            # 1. Upload lean zero-RDKit code tarball + worker + inputs parquet
            sess.upload_file_chunked(code_tar, "/content/qm_code.tar.gz")
            sess.upload_file_chunked(worker_py, "/content/remote_qm01_worker.py")
            sess.upload_file_chunked(inputs_parquet, "/content/qm01_inputs.parquet")

            # 2. Extract code & install clean-room MIT `aimnet` inside remote VM only
            setup_cmd = (
                "mkdir -p /content/qm_code && tar -xzf /content/qm_code.tar.gz -C /content/qm_code && "
                "pip install -q aimnet pyarrow pandas"
            )
            sess.exec_python(
                f"import subprocess; subprocess.run({setup_cmd!r}, shell=True, check=True)",
                remote_timeout=300,
                local_timeout=360,
            )

            # 3. Launch detached GPU job & poll
            remote_out = "/content/qm01_aimnet_out.parquet"
            remote_smoke = "/content/qm01_smoke.json"
            job_prefix = "/content/job/qm01_aimnet"
            job_cmd = (
                f"python3 /content/remote_qm01_worker.py "
                f"--inputs-parquet /content/qm01_inputs.parquet "
                f"--out-parquet {remote_out} "
                f"--smoke-json {remote_smoke} "
                f"--model {model} "
                f"--batch-size {int(batch_size)}"
            )
            sess.launch_detached(job_cmd, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=int(timeout_seconds),
                stall_timeout_seconds=600,
            )
            if poll_res.get("rc") != 0:
                raise RuntimeError(f"Remote QM-01 job failed: {poll_res}")

            # 4. Download results with SHA-256 verification
            sess.download_file_chunked(remote_out, out_parquet)
            smoke_local = out_parquet.with_suffix(".smoke.json")
            sess.download_file_chunked(remote_smoke, smoke_local)

    return {
        "dry_run": False,
        "model": model,
        "out_parquet": str(out_parquet),
        "out_sha256": CC.sha256_file(out_parquet) if out_parquet.is_file() else "",
        "budget_check": budget,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-01 local prep & Stage-1 Colab AIMNet2 runner")
    ap.add_argument("--scope", choices=("fast_kill", "full_dev04"), default="fast_kill")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--max-sites", type=int, default=10)
    ap.add_argument("--ion-relax-iters", type=int, default=40)
    ap.add_argument("--max-smiles", type=int, default=None)
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--prepare-only", action="store_true", help="Only build local 3D geometries (0 CU)")
    ap.add_argument("--dry-run", action="store_true", help="Check CU budget without launching Colab")
    ap.add_argument("--run-colab", action="store_true", help="Coordinator-only: allocate Colab GPU")
    ap.add_argument("--out-dir", type=Path, default=WORK_BUILD)
    args = ap.parse_args()

    if args.prepare_only:
        summary = prepare_local_geometries(
            scope=args.scope,
            top_k=args.top_k,
            max_sites=args.max_sites,
            ion_relax_iters=args.ion_relax_iters,
            max_smiles=args.max_smiles,
            n_workers=args.n_workers,
            out_dir=args.out_dir,
        )
        print(json.dumps(summary, indent=2))
        return

    inputs_parquet = args.out_dir / f"qm01_inputs_{args.scope}_top{args.top_k}.parquet"
    out_parquet = args.out_dir / f"aimnet_cache_{args.scope}_{args.model}.parquet"

    if args.dry_run or not args.run_colab:
        res = run_colab_aimnet(
            inputs_parquet=inputs_parquet,
            out_parquet=out_parquet,
            model_name=args.model,
            dry_run=True,
        )
        print(json.dumps(res, indent=2))
        return

    res = run_colab_aimnet(
        inputs_parquet=inputs_parquet,
        out_parquet=out_parquet,
        model_name=args.model,
        dry_run=False,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
