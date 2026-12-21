"""Multi-adduct GLACIER v2 50k COCONUT 2.0 pilot simulator (`colab_sim_50k_g2.py`).

Simulates 50,000 leak-free non-reference COCONUT 2.0 structures across 4 adducts:
  - Positive (`s3_arm3_v2.pt`): `[M+H]+`, `[M-H2O+H]+`
  - Negative (`s3_neg_v2.pt`):  `[M-H]-`, `[M+CH2O2-H]-`
at collision energies `20 / 40 / 60 eV` (deterministic per-(molecule, adduct) assignment in `cycle` mode ->
200,000 spectra in ~10-15 min / ~0.5 CU on Colab L4; or all 3 energies in `all` mode).

Modes:
  - `--mode plan`:  0-CU dry-run printing shard plan and projected worst-case CU budget.
  - `--mode local`: Run locally on CPU or GPU (used for 0-CU 8-molecule CPU smoke test).
  - `--mode worker`: Worker entry point invoked inside the Colab L4 VM.
  - `--mode colab`: Coordinator-only Colab L4 orchestrator via `pipeline/colab_client.py`
                    (enforces `colab usage > 1,000 CU`, `<= 2` active sessions, CU budget cap,
                    chunked SHA-256 transfers, detached execution, and guaranteed `colab stop`).

Timing & CU Auto-Abort Guard (Section 4 of `swarm_coordinator_prompt.md`):
  - After `--timing-batches` batches (default 100), computes `sec_per_batch`, projected total wall-clock
    time, and projected CU using `pipeline.colab_client.APPROX_CU_PER_HR[gpu]` (`L4 = 2.73 CU/hr`).
  - Raises `BudgetExceededError` (exit code 2) if projected CU > `--max-cu-budget` or projected wall time
    > `--max-wall-seconds`.

Output schema (per shard parquet):
  `molecule_key, smiles, formula_key, element_class, adduct, precursor_mz, collision_energy_ev,
   instrument_type ("simulated_timsTOF"), ms2_mzs, ms2_normalized_intensities, num_peaks, split`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[3] if len(_THIS.parents) >= 4 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline import colab_client as CC  # noqa: E402
from pipeline.glacier import timstof as gl_ts  # noqa: E402
from pipeline.isomer_rank.featurise import N_PEAKS, SIMULATED_INSTRUMENT_TOKEN  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

# Graveyard #48b (`w8d-alkali-adduct-routing-03dec`): NEVER use native adduct_energy on `s3_arm3_v2.pt`
# (which hurt MRR 0.4218 -> 0.3666). Positive uses `[M+H]+` ONLY (2 distinct energies per mol = 50% share);
# Negative (`s3_neg_v2.pt`) uses native `[M-H]-` (25%) and `[M+CH2O2-H]-` (25%) matching production `neg_mode`.
POS_ADDUCTS: tuple[str, ...] = ("[M+H]+",)
NEG_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M+CH2O2-H]-")
ALL_ADDUCTS: tuple[str, ...] = POS_ADDUCTS + NEG_ADDUCTS
DEFAULT_ENERGIES: tuple[float, ...] = (20.0, 40.0, 60.0)
MAX_SIM_PEAKS = N_PEAKS  # 100 peaks (bit-identical to preprocess_spectrum, ~13x smaller RAM & parquet)

DEFAULT_MANIFEST = OUT / "track3_w9a_g2pack_pilot" / "manifest" / "coconut_50k_manifest.parquet"
DEFAULT_OUT_DIR = OUT / "track3_w9a_g2pack_pilot" / "sim_50k_g2"
DEFAULT_POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"


class BudgetExceededError(RuntimeError):
    """Raised when step-N timing projection exceeds max CU or wall-clock budget."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def precursor_mz_for_adduct(exact_mass: float, adduct: str) -> float:
    charge, mult, delta = ADDUCTS[adduct]
    return float((mult * float(exact_mass) + float(delta)) / abs(int(charge)))


def deterministic_energies_for(
    molecule_key: str,
    adduct: str,
    energies: tuple[float, ...] = DEFAULT_ENERGIES,
    *,
    count: int = 1,
) -> list[float]:
    h = hashlib.blake2b(f"{molecule_key}|{adduct}".encode("utf-8"), digest_size=4).digest()
    start = int.from_bytes(h, "little") % len(energies)
    n = max(1, min(int(count), len(energies)))
    return [float(energies[(start + k) % len(energies)]) for k in range(n)]


def prune_top_k_peaks(mz: np.ndarray, it: np.ndarray, k: int = MAX_SIM_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    """Keep top-`k` most intense peaks in ascending m/z order, normalized to base peak = 1.0 (float32).

    Bit-identical to `preprocess_spectrum` peak selection while cutting RAM and parquet size ~13x.
    """
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    if len(mz_a) > k:
        keep = np.sort(np.argsort(it_a)[-k:])
        mz_a, it_a = mz_a[keep], it_a[keep]
    mx = float(it_a.max()) if len(it_a) else 0.0
    if mx > 0.0:
        it_a = it_a / mx
    return mz_a.astype(np.float32), it_a.astype(np.float32)


def check_batch_budget(
    *,
    completed_batches: int,
    total_batches: int,
    elapsed_s: float,
    gpu: str,
    max_cu_budget: float,
    max_wall_seconds: float,
) -> dict[str, Any]:
    """Compute projected wall-clock & CU after `completed_batches` and raise `BudgetExceededError` if over cap."""
    if completed_batches <= 0 or total_batches <= 0:
        raise ValueError("completed_batches and total_batches must be positive")
    sec_per_batch = float(elapsed_s) / float(completed_batches)
    projected_total_s = sec_per_batch * float(total_batches)
    cu_per_hr = float(CC.APPROX_CU_PER_HR.get(str(gpu).upper(), CC.APPROX_CU_PER_HR["L4"]))
    projected_cu = (projected_total_s / 3600.0) * cu_per_hr
    info = {
        "completed_batches": int(completed_batches),
        "total_batches": int(total_batches),
        "elapsed_s": round(float(elapsed_s), 2),
        "sec_per_batch": round(sec_per_batch, 4),
        "projected_total_s": round(projected_total_s, 1),
        "projected_total_min": round(projected_total_s / 60.0, 2),
        "gpu": str(gpu),
        "cu_per_hr": cu_per_hr,
        "projected_cu": round(projected_cu, 4),
        "max_cu_budget": float(max_cu_budget),
        "max_wall_seconds": float(max_wall_seconds),
    }
    if projected_cu > float(max_cu_budget) or projected_total_s > float(max_wall_seconds):
        raise BudgetExceededError(
            f"GLACIER v2 sim budget guard ABORT after {completed_batches}/{total_batches} batches: "
            f"projected {projected_cu:.3f} CU ({projected_total_s/60.0:.1f} min) exceeds cap "
            f"({max_cu_budget:.2f} CU / {max_wall_seconds/60.0:.1f} min). Info: {info}"
        )
    return info


def expand_jobs(
    manifest_df: pd.DataFrame,
    *,
    adducts: tuple[str, ...] = ALL_ADDUCTS,
    energies: tuple[float, ...] = DEFAULT_ENERGIES,
    energy_mode: str = "cycle",
) -> pd.DataFrame:
    """Expand molecule manifest into `(molecule_key, adduct, collision_energy_ev)` simulation rows."""
    if energy_mode not in ("cycle", "all"):
        raise ValueError(f"energy_mode must be 'cycle' or 'all', got {energy_mode!r}")
    rows: list[dict[str, Any]] = []
    for r in manifest_df.itertuples(index=False):
        mk = str(r.molecule_key)
        smi = str(r.smiles)
        fkey = np.uint64(r.formula_key)
        el = str(r.element_class)
        em = float(r.exact_mass)
        sp = str(getattr(r, "split", "train"))
        for add in adducts:
            pmz = precursor_mz_for_adduct(em, add)
            if energy_mode == "all":
                e_list = list(energies)
            else:
                # 2 energies for [M+H]+ (50% pos share), 1 each for [M-H]- (25%) and [M+CH2O2-H]- (25%) -> 4 spectra/mol
                cnt = 2 if add == "[M+H]+" else 1
                e_list = deterministic_energies_for(mk, add, energies, count=cnt)
            for ev in e_list:
                rows.append({
                    "molecule_key": mk,
                    "smiles": smi,
                    "formula_key": fkey,
                    "element_class": el,
                    "adduct": add,
                    "precursor_mz": pmz,
                    "collision_energy_ev": float(ev),
                    "split": sp,
                })
    return pd.DataFrame(rows)


def simulate_shard(
    manifest_path: Path,
    out_dir: Path,
    *,
    pos_ckpt: Path = DEFAULT_POS_CKPT,
    neg_ckpt: Path = DEFAULT_NEG_CKPT,
    shard_idx: int = 0,
    num_shards: int = 1,
    max_molecules: int = 0,
    batch_size: int = 128,
    device: str = "auto",
    threads: int = 1,
    energy_mode: str = "cycle",
    timing_batches: int = 100,
    gpu_label: str = "L4",
    max_cu_budget: float = 1.5,
    max_wall_seconds: float = 3000.0,
    resume: bool = True,
) -> dict[str, Any]:
    """Run GLACIER v2 multi-adduct simulation for one shard and write compressed parquet atomically."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, int(threads)))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"sim_shard_{shard_idx:03d}_of_{num_shards:03d}.parquet"
    meta_path = out_dir / f"sim_shard_{shard_idx:03d}_of_{num_shards:03d}.meta.json"

    if resume and shard_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") == "ok" and meta.get("sha256") == CC.sha256_file(shard_path):
            log(f"Shard {shard_idx}/{num_shards} already complete and verified: {shard_path}")
            return meta

    df = pq.read_table(manifest_path).to_pandas()
    if max_molecules > 0:
        df = df.iloc[: int(max_molecules)].reset_index(drop=True)
    if num_shards > 1:
        df = df.iloc[shard_idx::num_shards].reset_index(drop=True)

    jobs_df = expand_jobs(df, adducts=ALL_ADDUCTS, energies=DEFAULT_ENERGIES, energy_mode=energy_mode)
    total_batches = sum(
        int(math.ceil(len(jobs_df.loc[jobs_df["adduct"] == a]) / max(1, int(batch_size))))
        for a in ALL_ADDUCTS
    )
    log(
        f"Simulating shard {shard_idx}/{num_shards}: {len(df):,} mols -> {len(jobs_df):,} spectra "
        f"({total_batches} batches, batch_size={batch_size}, device={device}, energy_mode={energy_mode})"
    )

    t0 = time.time()
    completed_batches = 0
    budget_check_result: dict[str, Any] | None = None
    out_rows: list[dict[str, Any]] = []
    n_ok = 0
    n_failed = 0
    flush_every_batches = 20
    log_every_batches = 25

    sim_schema = pa.schema([
        ("molecule_key", pa.string()),
        ("smiles", pa.string()),
        ("formula_key", pa.uint64()),
        ("element_class", pa.string()),
        ("adduct", pa.string()),
        ("precursor_mz", pa.float64()),
        ("collision_energy_ev", pa.float64()),
        ("instrument_type", pa.string()),
        ("ms2_mzs", pa.list_(pa.float32())),
        ("ms2_normalized_intensities", pa.list_(pa.float32())),
        ("num_peaks", pa.int64()),
        ("split", pa.string()),
    ])

    tmp_path = shard_path.with_name(f".{shard_path.name}.tmp.{os.getpid()}")
    writer: pq.ParquetWriter | None = None

    def _flush_rows() -> None:
        nonlocal writer
        if not out_rows:
            return
        tbl = pa.Table.from_pylist(out_rows, schema=sim_schema)
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, sim_schema, compression="zstd")
        writer.write_table(tbl)
        out_rows.clear()

    try:
        for ckpt_path, adduct_group in ((pos_ckpt, POS_ADDUCTS), (neg_ckpt, NEG_ADDUCTS)):
            sub_group = jobs_df.loc[jobs_df["adduct"].isin(adduct_group)]
            if len(sub_group) == 0:
                continue
            log(f"  Loading {ckpt_path.name} on {device} for {adduct_group}...")
            model = gl_ts.load_checkpoint(ckpt_path, threads=threads if device == "cpu" else None, device=device)
            for add in adduct_group:
                sub = jobs_df.loc[jobs_df["adduct"] == add].reset_index(drop=True)
                if len(sub) == 0:
                    continue
                n_sub = len(sub)
                for b0 in range(0, n_sub, int(batch_size)):
                    b1 = min(n_sub, b0 + int(batch_size))
                    sl = sub.iloc[b0:b1]
                    sims = gl_ts.simulate_timstof(
                        model,
                        sl["smiles"].tolist(),
                        sl["collision_energy_ev"].tolist(),
                        adduct=add,
                        instrument="timsTOF",
                        batch_size=int(batch_size),
                        device=device,
                    )
                    for row, sim in zip(sl.itertuples(index=False), sims):
                        if sim is None or len(sim.mz) == 0:
                            n_failed += 1
                            continue
                        mz, it = prune_top_k_peaks(sim.mz, sim.intensity, k=MAX_SIM_PEAKS)
                        out_rows.append({
                            "molecule_key": str(row.molecule_key),
                            "smiles": str(row.smiles),  # verbatim stereo-preserving SMILES (strip_stereo=False)
                            "formula_key": int(row.formula_key),
                            "element_class": str(row.element_class),
                            "adduct": str(add),
                            "precursor_mz": float(row.precursor_mz),
                            "collision_energy_ev": float(row.collision_energy_ev),
                            "instrument_type": SIMULATED_INSTRUMENT_TOKEN,  # ALWAYS "simulated_timsTOF" (ID 7)
                            "ms2_mzs": mz.tolist(),
                            "ms2_normalized_intensities": it.tolist(),
                            "num_peaks": int(len(mz)),
                            "split": str(row.split),
                        })
                        n_ok += 1
                    completed_batches += 1
                    if completed_batches % flush_every_batches == 0:
                        _flush_rows()
                    if completed_batches % log_every_batches == 0:
                        log(
                            f"  [Progress @ batch {completed_batches}/{total_batches}] "
                            f"adduct={add} ok={n_ok:,} failed={n_failed:,} elapsed={time.time() - t0:.1f}s"
                        )
                    if completed_batches == int(timing_batches) or (
                        timing_batches > total_batches and completed_batches == total_batches
                    ):
                        budget_check_result = check_batch_budget(
                            completed_batches=completed_batches,
                            total_batches=total_batches,
                            elapsed_s=time.time() - t0,
                            gpu=gpu_label,
                            max_cu_budget=max_cu_budget,
                            max_wall_seconds=max_wall_seconds,
                        )
                        log(
                            f"  [Timing @ batch {completed_batches}/{total_batches}] "
                            f"elapsed={budget_check_result['elapsed_s']}s, "
                            f"projected={budget_check_result['projected_total_min']} min / "
                            f"{budget_check_result['projected_cu']:.3f} CU (cap {max_cu_budget:.2f} CU)"
                        )
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

        _flush_rows()
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, sim_schema, compression="zstd")
            writer.write_table(pa.Table.from_pylist([], schema=sim_schema))
        writer.close()
        writer = None
        os.replace(tmp_path, shard_path)
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        tmp_path.unlink(missing_ok=True)
        raise

    elapsed = round(time.time() - t0, 2)
    meta = {
        "schema_version": "w9a_g2pack_sim_shard/v1",
        "status": "ok",
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "n_molecules": int(len(df)),
        "n_jobs": int(len(jobs_df)),
        "n_ok": int(n_ok),
        "n_failed": int(n_failed),
        "device": device,
        "energy_mode": energy_mode,
        "instrument_type": SIMULATED_INSTRUMENT_TOKEN,
        "strip_stereo": False,
        "elapsed_s": elapsed,
        "budget_check": budget_check_result,
        "path": str(shard_path),
        "sha256": CC.sha256_file(shard_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"Finished shard {shard_idx}/{num_shards}: {n_ok:,}/{len(jobs_df):,} ok in {elapsed}s -> {shard_path}")
    return meta


def run_colab(args: argparse.Namespace) -> int:
    """Coordinator-only Colab L4 orchestrator using `pipeline/colab_client.py`."""
    CC.enforce_cu_budget(args.gpu, args.fallback_gpu or None, args.timeout_seconds, args.max_cu_budget)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [args.gpu] + ([g.strip() for g in str(args.fallback_gpu).split(",") if g.strip()] if args.fallback_gpu else [])
    rel_self = "pipeline/results/track3_w9a_g2pack_pilot/colab_sim_50k_g2.py"
    with tempfile.TemporaryDirectory(prefix="w9a_g2_sim_") as tmp:
        tmp_dir = Path(tmp)
        code_tgz = tmp_dir / "code_bundle.tar.gz"
        CC.build_code_tarball(
            code_tgz,
            include_files=tuple(CC.BUNDLE_INCLUDE_FILES) + (rel_self,),
        )

        with CC.ColabSession(
            args.session,
            args.out_dir,
            gpus=gpu_list,
            allow_low_cu=args.allow_low_cu,
        ) as sess:
            actual_gpu = sess.allocated_gpu or args.gpu
            log(f"Allocated Colab session {sess.session} on {actual_gpu}")
            CC.upload_file_chunked(sess.session, code_tgz, "/content/code_bundle.tar.gz", sess.config_path)
            CC.upload_file_chunked(sess.session, args.manifest, "/content/coconut_50k_manifest.parquet", sess.config_path)
            CC.upload_file_chunked(sess.session, args.pos_ckpt, "/content/s3_arm3_v2.pt", sess.config_path)
            CC.upload_file_chunked(sess.session, args.neg_ckpt, "/content/s3_neg_v2.pt", sess.config_path)

            setup_py = (
                "import importlib.util, os, subprocess, sys, tarfile\n"
                "os.makedirs('/content/work', exist_ok=True)\n"
                "with tarfile.open('/content/code_bundle.tar.gz', 'r:gz') as tf:\n"
                "    tf.extractall('/content/work')\n"
                "if importlib.util.find_spec('rdkit') is None:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)\n"
                "print('SETUP_OK', flush=True)\n"
            )
            CC.exec_python(sess.session, setup_py, sess.config_path, remote_timeout=180, local_timeout=210)

            remote_cmd = (
                "cd /content/work && "
                "python3 -u -I /content/work/pipeline/results/track3_w9a_g2pack_pilot/colab_sim_50k_g2.py "
                "--mode worker "
                "--manifest /content/coconut_50k_manifest.parquet "
                "--pos-ckpt /content/s3_arm3_v2.pt "
                "--neg-ckpt /content/s3_neg_v2.pt "
                "--out-dir /content/sim_out "
                f"--shard-idx {int(args.shard_idx)} --num-shards {int(args.num_shards)} "
                f"--batch-size {int(args.batch_size)} --device cuda "
                f"--energy-mode {args.energy_mode} --timing-batches {int(args.timing_batches)} "
                f"--gpu {actual_gpu} --max-cu-budget {float(args.max_cu_budget)} "
                f"--max-wall-seconds {float(args.timeout_seconds)}"
            )
            job_prefix = "/content/sim_job/run"
            CC.launch_detached_job(
                sess.session, remote_cmd, sess.config_path, job_prefix=job_prefix
            )
            CC.poll_remote_job(
                sess.session,
                sess.config_path,
                job_prefix=job_prefix,
                timeout_seconds=args.timeout_seconds,
                stall_timeout_seconds=600,
            )

            shard_name = f"sim_shard_{args.shard_idx:03d}_of_{args.num_shards:03d}.parquet"
            meta_name = f"sim_shard_{args.shard_idx:03d}_of_{args.num_shards:03d}.meta.json"
            CC.download_file_chunked(
                sess.session, f"/content/sim_out/{shard_name}", args.out_dir / shard_name, sess.config_path
            )
            CC.download_file_chunked(
                sess.session, f"/content/sim_out/{meta_name}", args.out_dir / meta_name, sess.config_path
            )
    log("Colab simulation finished and downloaded cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-adduct GLACIER v2 50k COCONUT pilot simulator.")
    ap.add_argument("--mode", choices=("plan", "local", "worker", "colab"), default="plan")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--pos-ckpt", type=Path, default=DEFAULT_POS_CKPT)
    ap.add_argument("--neg-ckpt", type=Path, default=DEFAULT_NEG_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-molecules", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--energy-mode", choices=("cycle", "all"), default="cycle")
    ap.add_argument("--timing-batches", type=int, default=100)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="")
    ap.add_argument("--session", default="w9a-g2-sim")
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--max-cu-budget", type=float, default=1.5)
    ap.add_argument("--max-wall-seconds", type=float, default=1800.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    if args.mode == "plan":
        chk = CC.compute_cu_budget_check(args.gpu, args.fallback_gpu or None, args.timeout_seconds, args.max_cu_budget)
        n_mols = pq.ParquetFile(args.manifest).metadata.num_rows if args.manifest.is_file() else 50_000
        if args.max_molecules > 0:
            n_mols = min(n_mols, args.max_molecules)
        mult = 4 if args.energy_mode == "cycle" else 9
        plan = {
            "mode": "plan",
            "manifest": str(args.manifest),
            "n_molecules": n_mols,
            "n_spectra_total": n_mols * mult,
            "adducts": list(ALL_ADDUCTS),
            "energies_ev": list(DEFAULT_ENERGIES),
            "energy_mode": args.energy_mode,
            "num_shards": args.num_shards,
            "batch_size": args.batch_size,
            "cu_budget_check": chk,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode in ("local", "worker"):
        try:
            simulate_shard(
                args.manifest,
                args.out_dir,
                pos_ckpt=args.pos_ckpt,
                neg_ckpt=args.neg_ckpt,
                shard_idx=args.shard_idx,
                num_shards=args.num_shards,
                max_molecules=args.max_molecules,
                batch_size=args.batch_size,
                device=args.device,
                threads=args.threads,
                energy_mode=args.energy_mode,
                timing_batches=args.timing_batches,
                gpu_label=args.gpu,
                max_cu_budget=args.max_cu_budget,
                max_wall_seconds=args.max_wall_seconds,
                resume=not args.no_resume,
            )
            return 0
        except BudgetExceededError as exc:
            log(f"ERROR: {exc}")
            return 2

    return run_colab(args)


if __name__ == "__main__":
    raise SystemExit(main())
