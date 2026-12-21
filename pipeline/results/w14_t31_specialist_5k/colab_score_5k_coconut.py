"""Colab 1x L4 Multi-Session Stage-2 Scoring Launcher for Wave 14-4 Task Card T31.

COORDINATOR-ONLY GPU EXECUTION:
  - Implementer runs ONLY `--dry-run` (0 CU, zero Colab API calls) during Phase 1.
  - Only the coordinator executes without `--dry-run` AFTER fresh Opus 5.5 pre-GPU `PASS`.

Safety & Resume Guarantees:
  1. Uses `APPROX_CU_PER_HR["L4"] = 2.73 CU/hr` from `pipeline.colab_client`.
  2. Persistent cross-segment `cu_ledger.jsonl` counting
     `max(spent_cu, elapsed_s * rate / 3600.0)` per segment with hard total cap `<= 6.5 CU`
     (`HARD_MAX_TOTAL_CU = 6.5`).
  3. Dynamic per-segment wall-clock cap `seg_wall` computed from remaining CU budget
     (always bounded in `[180, 3000]`s, `< 1 hr` WebSocket rotation).
  4. Shard-based multi-session resume: skips shards whose local `scores.parquet` +
     `scores.record.json` already exist and pass SHA-256 verification.
  5. Downloads all completed remote shards in `finally:` BEFORE `ColabSession.__exit__`
     executes `colab stop -s <session>` so zero completed GPU work is ever lost on timeout/error.
  6. Dependency-injected `session_cls` for full mocked-`ColabSession` unit testing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

SCHEMA_VERSION = "t31_colab_score_5k_launcher/v1"
L4_CU_RATE: float = float(CC.APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr
HARD_MAX_TOTAL_CU: float = 6.5
DEFAULT_MAX_SEG_WALL_S: int = 2700
MIN_SEG_WALL_S: int = 600
WALL_SAFETY_MARGIN_S: int = 420  # covers 180s poll grace + shard downloads + colab stop
MIN_SHARD_START_REMAINING_S: float = 600.0
SHARD_START_HEADROOM_MULT: float = 1.15

REMOTE_WORK = "/content/t31_score_5k"
REMOTE_CODE = f"{REMOTE_WORK}/code"
REMOTE_SHARDS = f"{REMOTE_WORK}/shards"
REMOTE_OUT = f"{REMOTE_WORK}/out"
REMOTE_CKPTS = f"{REMOTE_WORK}/ckpts"

DEFAULT_SCORERS = "ens4,glacier_v2,flare_v1,flare_v2"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Persistent Cross-Segment CU Ledger & Dynamic seg_wall
# ---------------------------------------------------------------------------

def entry_effective_cu(entry: Mapping[str, Any], default_rate: float = L4_CU_RATE) -> float:
    """Compute conservative CU for one ledger entry: `max(spent_cu, elapsed_s * rate / 3600)`."""
    gpu = str(entry.get("allocated_gpu") or "L4").strip().upper()
    rate = float(CC.APPROX_CU_PER_HR.get(gpu, default_rate))
    raw_spent = entry.get("spent_cu")
    spent = float(raw_spent) if (raw_spent is not None and math.isfinite(float(raw_spent))) else 0.0
    spent = max(0.0, spent)
    raw_elapsed = entry.get("elapsed_s")
    elapsed = float(raw_elapsed) if (raw_elapsed is not None and math.isfinite(float(raw_elapsed))) else 0.0
    elapsed = max(0.0, elapsed)
    est_from_wall = (elapsed * rate) / 3600.0
    return float(max(spent, est_from_wall))


def read_cumulative_ledger_cu(ledger_path: Path, default_rate: float = L4_CU_RATE) -> tuple[float, int]:
    """Sum `max(spent_cu, elapsed_s * rate / 3600)` across all rows in `cu_ledger.jsonl`."""
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0, 0
    total = 0.0
    n_rows = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        total += entry_effective_cu(rec, default_rate=default_rate)
        n_rows += 1
    return round(total, 6), n_rows


def compute_dynamic_seg_wall(
    *,
    cumulative_cu: float,
    max_total_cu: float = HARD_MAX_TOTAL_CU,
    gpu: str = "L4",
    max_seg_wall_s: int = DEFAULT_MAX_SEG_WALL_S,
    min_seg_wall_s: int = MIN_SEG_WALL_S,
    safety_margin_s: int = WALL_SAFETY_MARGIN_S,
) -> dict[str, Any]:
    """Compute remaining CU and dynamic per-segment wall-clock limit (`seg_wall`).

    Enforces hard cap `max_total_cu <= HARD_MAX_TOTAL_CU (4.5 CU)` and `seg_wall <= 3000s`.
    """
    cap = float(max_total_cu)
    if not math.isfinite(cap) or cap <= 0.0 or cap > HARD_MAX_TOTAL_CU + 1e-9:
        raise ValueError(
            f"HARD CU CAP VIOLATION: max_total_cu={cap} must be in (0, {HARD_MAX_TOTAL_CU}]"
        )
    gpu_u = str(gpu or "L4").strip().upper()
    rate = float(CC.APPROX_CU_PER_HR.get(gpu_u, L4_CU_RATE))
    rem_cu = max(0.0, cap - float(cumulative_cu))
    raw_wall_s = int(math.floor((rem_cu / rate) * 3600.0)) - int(safety_margin_s)
    capped_wall_s = min(int(max_seg_wall_s), 3000, raw_wall_s)
    can_launch = bool(rem_cu > 0.0 and capped_wall_s >= int(min_seg_wall_s))
    return {
        "gpu": gpu_u,
        "cu_rate_per_hr": rate,
        "cumulative_cu": round(float(cumulative_cu), 4),
        "max_total_cu": round(cap, 4),
        "remaining_cu": round(rem_cu, 4),
        "seg_wall": int(max(0, capped_wall_s)),
        "can_launch": can_launch,
    }


# ---------------------------------------------------------------------------
# Shard Discovery & Resume Verification
# ---------------------------------------------------------------------------

def discover_shards(shards_dir: Path) -> list[dict[str, Any]]:
    """Discover ordered shard candidate parquets (`shard_XXXX.parquet`) under `shards_dir`."""
    sdir = Path(shards_dir)
    if not sdir.is_dir():
        return []
    files = sorted(sdir.glob("shard_*.parquet"))
    out = []
    for p in files:
        sid = p.stem
        out.append({
            "shard_id": sid,
            "candidates_path": p,
            "bytes": p.stat().st_size,
        })
    return out


def is_shard_completed_and_valid(out_dir: Path, shard_id: str) -> bool:
    """Return True iff `<out_dir>/scored_shards/<shard_id>/scores.parquet` + `scores.record.json` exist & SHA-match."""
    sdir = Path(out_dir) / "scored_shards" / shard_id
    pq_path = sdir / "scores.parquet"
    rec_path = sdir / "scores.record.json"
    if not pq_path.is_file() or not rec_path.is_file():
        return False
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        expected_sha = (
            (rec.get("output") or {}).get("scores_sha256")
            or rec.get("scores_parquet_sha256")
            or (rec.get("artifacts") or {}).get("scores_parquet_sha256")
        )
        if expected_sha and expected_sha != CC.sha256_file(pq_path):
            return False
        return pq_path.stat().st_size > 0
    except Exception:
        return False


def download_completed_remote_shards(
    sess: Any,
    remote_shard_ids: Sequence[str],
    out_dir: Path,
    *,
    already_downloaded: set[str] | None = None,
) -> list[str]:
    """Download any completed remote shard outputs (`scores.parquet` + `scores.record.json`) before VM stop."""
    downloaded: list[str] = []
    done_set = already_downloaded if already_downloaded is not None else set()
    for sid in remote_shard_ids:
        if sid in done_set:
            continue
        # Check whether remote shard finished cleanly
        chk_py = (
            "from pathlib import Path\n"
            f"p = Path({f'{REMOTE_OUT}/{sid}/scores.parquet'!r})\n"
            f"r = Path({f'{REMOTE_OUT}/{sid}/scores.record.json'!r})\n"
            "print('READY' if (p.is_file() and r.is_file() and p.stat().st_size > 0) else 'MISSING')\n"
        )
        res = sess.exec_python(chk_py, remote_timeout=30, local_timeout=45, retries=2, check=False)
        if "READY" not in (res.stdout or ""):
            continue
        local_dir = Path(out_dir) / "scored_shards" / sid
        local_dir.mkdir(parents=True, exist_ok=True)
        sess.download_file_chunked(f"{REMOTE_OUT}/{sid}/scores.parquet", local_dir / "scores.parquet")
        sess.download_file_chunked(f"{REMOTE_OUT}/{sid}/scores.record.json", local_dir / "scores.record.json")
        if is_shard_completed_and_valid(out_dir, sid):
            downloaded.append(sid)
            done_set.add(sid)
            log(f"Downloaded & verified shard {sid} -> {local_dir}")
    return downloaded


def build_remote_shard_args(
    shard_id: str,
    *,
    scorers: str = DEFAULT_SCORERS,
    profile: str = "wave_d_s4",
    remote_checkpoints: Mapping[str, str] | None = None,
) -> list[str]:
    """Return exact CLI argument list for `colab_batch_score.py --mode local --device cuda`."""
    args = [
        "--mode",
        "local",
        "--device",
        "cuda",
        "--profile",
        profile,
        "--scorers",
        scorers,
        "--no-local-stores",
        "--spectra",
        f"{REMOTE_WORK}/spectra.parquet",
        "--candidates",
        f"{REMOTE_SHARDS}/{shard_id}.parquet",
        "--out",
        f"{REMOTE_OUT}/{shard_id}",
    ]
    rck = remote_checkpoints or {}
    rk_keys = sorted(k for k in rck if k.startswith("ens4_"))
    if rk_keys:
        args.extend(["--ranker-ckpts", ",".join(rck[k] for k in rk_keys)])
    if "glacier_v2_pos" in rck:
        args.extend(["--glacier-pos-ckpt", rck["glacier_v2_pos"]])
    if "glacier_v2_neg" in rck:
        args.extend(["--glacier-neg-ckpt", rck["glacier_v2_neg"]])
    if "flare_v1" in rck:
        args.extend(["--flare-v1-ckpt", rck["flare_v1"]])
    if "flare_v2" in rck:
        args.extend(["--flare-v2-ckpt", rck["flare_v2"]])
    if "iceberg" in rck:
        args.extend(["--iceberg-ckpt", rck["iceberg"]])
    return args


def build_remote_shard_cmd(
    shard_id: str,
    *,
    scorers: str = DEFAULT_SCORERS,
    profile: str = "wave_d_s4",
    remote_checkpoints: Mapping[str, str] | None = None,
) -> str:
    """Build remote `colab_batch_score.py --mode local --device cuda` command for one shard."""
    cmd = [
        "python3",
        "-u",
        "-I",
        f"{REMOTE_CODE}/pipeline/isomer_rank/colab_batch_score.py",
        *build_remote_shard_args(
            shard_id,
            scorers=scorers,
            profile=profile,
            remote_checkpoints=remote_checkpoints,
        ),
    ]
    return " ".join(shlex.quote(c) for c in cmd)


# ---------------------------------------------------------------------------
# Main Multi-Session Orchestrator (Dry-Run + Mockable Live Colab Execution)
# ---------------------------------------------------------------------------

def run_launcher(
    *,
    work_dir: Path,
    session_prefix: str = "t31-coco5k-l4",
    gpu: str = "L4",
    scorers: str = DEFAULT_SCORERS,
    max_total_cu: float = HARD_MAX_TOTAL_CU,
    max_seg_wall_s: int = DEFAULT_MAX_SEG_WALL_S,
    max_segments: int = 3,
    dry_run: bool = False,
    session_cls: Any = CC.ColabSession,
    build_tarball_fn: Callable[[Path], Path] | None = None,
) -> dict[str, Any]:
    """Execute or dry-run the multi-session Colab 1x L4 Stage-2 scoring launcher."""
    wdir = Path(work_dir)
    shards_dir = wdir / "stage2_shards"
    spectra_path = wdir / "spectra.parquet"
    ledger_path = wdir / "cu_ledger.jsonl"

    parsed_scorers = CBS.parse_scorers(scorers)
    shards = discover_shards(shards_dir)
    if not shards:
        raise FileNotFoundError(f"No shard_*.parquet files found under {shards_dir}")
    if not spectra_path.is_file():
        raise FileNotFoundError(f"spectra.parquet not found at {spectra_path}")

    # Enforce hard CASMI lock on paths
    CBS.enforce_casmi_lock(spectra_path=spectra_path, candidates_path=shards_dir)

    assets = CBS.resolve_stack_assets(profile_name="wave_d_s4", scorers_sel=parsed_scorers)
    remote_ckpts = dict(assets["remote_checkpoints"])
    local_ckpts = dict(assets["checkpoints"])

    completed_before = [s["shard_id"] for s in shards if is_shard_completed_and_valid(wdir, s["shard_id"])]
    pending = [s for s in shards if s["shard_id"] not in set(completed_before)]
    cum_cu, n_ledger_rows = read_cumulative_ledger_cu(ledger_path)
    budget_plan = compute_dynamic_seg_wall(
        cumulative_cu=cum_cu,
        max_total_cu=max_total_cu,
        gpu=gpu,
        max_seg_wall_s=max_seg_wall_s,
    )

    if dry_run:
        with tempfile.TemporaryDirectory(prefix="t31_dryrun_") as td:
            tar_p = Path(td) / "code.tar.gz"
            if build_tarball_fn is not None:
                built = build_tarball_fn(tar_p)
            else:
                built = CC.build_code_tarball(tar_p, root=ROOT)
            tar_bytes = built.stat().st_size
            tar_sha = CC.sha256_file(built)
        plan = {
            "schema_version": SCHEMA_VERSION,
            "mode": "dry_run",
            "gpu": gpu,
            "cu_rate_per_hr": L4_CU_RATE,
            "scorers": list(parsed_scorers),
            "n_checkpoints": len(local_ckpts),
            "checkpoints_total_bytes": int(sum(Path(p).stat().st_size for p in local_ckpts.values())),
            "n_total_shards": len(shards),
            "n_completed_shards": len(completed_before),
            "n_pending_shards": len(pending),
            "spectra_bytes": spectra_path.stat().st_size,
            "code_tarball_bytes": tar_bytes,
            "code_tarball_sha256": tar_sha,
            "ledger_path": str(ledger_path),
            "ledger_entries": n_ledger_rows,
            "budget_plan": budget_plan,
            "sample_remote_cmd": (
                build_remote_shard_cmd(pending[0]["shard_id"], scorers=scorers, remote_checkpoints=remote_ckpts)
                if pending
                else None
            ),
        }
        log(f"DRY-RUN PASS: {json.dumps(plan, indent=2)}")
        return plan

    if not pending:
        log(f"All {len(shards)} shards already completed and SHA-verified. 0 CU spent.")
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": "resume_complete",
            "n_total_shards": len(shards),
            "n_completed_shards": len(completed_before),
            "n_pending_shards": 0,
            "cumulative_cu": cum_cu,
            "segments_run": 0,
        }

    segments_run = 0
    downloaded_all: set[str] = set(completed_before)
    seg_records: list[dict[str, Any]] = []

    for seg_idx in range(1, int(max_segments) + 1):
        pending = [s for s in shards if s["shard_id"] not in downloaded_all]
        if not pending:
            break

        cum_cu, _ = read_cumulative_ledger_cu(ledger_path)
        bp = compute_dynamic_seg_wall(
            cumulative_cu=cum_cu,
            max_total_cu=max_total_cu,
            gpu=gpu,
            max_seg_wall_s=max_seg_wall_s,
        )
        if not bp["can_launch"]:
            raise RuntimeError(
                f"HARD CU CAP REACHED: cumulative_cu={bp['cumulative_cu']:.3f} / "
                f"max_total_cu={bp['max_total_cu']:.3f} (remaining={bp['remaining_cu']:.3f}, "
                f"seg_wall={bp['seg_wall']}s < {MIN_SEG_WALL_S}s). Refusing to allocate segment {seg_idx}."
            )

        seg_wall = int(bp["seg_wall"])
        seg_session = f"{session_prefix}-seg{seg_idx}"
        log(
            f"Launching segment {seg_idx} (-s {seg_session}, gpu={gpu}, seg_wall={seg_wall}s, "
            f"cum_cu={bp['cumulative_cu']:.3f}/{bp['max_total_cu']:.3f}, pending_shards={len(pending)})"
        )

        segments_run += 1
        attempted_in_seg: list[str] = []
        downloaded_in_seg: list[str] = []
        t_seg_start = time.monotonic()

        with tempfile.TemporaryDirectory(prefix=f"t31_seg{seg_idx}_") as td:
            tar_p = Path(td) / "code.tar.gz"
            if build_tarball_fn is not None:
                built_tar = build_tarball_fn(tar_p)
            else:
                built_tar = CC.build_code_tarball(tar_p, root=ROOT)

            with session_cls(
                seg_session,
                wdir,
                gpus=(gpu,),
                ledger_path=ledger_path,
                ledger_extra={
                    "experiment": "w14_t31_specialist_5k",
                    "segment": seg_idx,
                    "seg_wall_s": seg_wall,
                },
            ) as sess:
                try:
                    # Setup remote dirs, ensure packages, & unpack code + spectra + checkpoints
                    remote_dirs = sorted({
                        REMOTE_CODE,
                        REMOTE_SHARDS,
                        REMOTE_OUT,
                        *[str(Path(rp).parent) for rp in remote_ckpts.values()],
                    })
                    sess.exec_python(
                        (
                            "import importlib, os, subprocess, sys\n"
                            f"for d in {remote_dirs!r}: os.makedirs(d, exist_ok=True)\n"
                            "need = []\n"
                            "for mod, pkg in [('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')]:\n"
                            "    try: importlib.import_module(mod)\n"
                            "    except ImportError: need.append(pkg)\n"
                            "if need:\n"
                            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', *need])\n"
                        ),
                        remote_timeout=240,
                        local_timeout=300,
                    )
                    sess.upload_file_chunked(built_tar, f"{REMOTE_WORK}/code.tar.gz")
                    sess.exec_python(
                        f"import tarfile\nwith tarfile.open({f'{REMOTE_WORK}/code.tar.gz'!r}, 'r:gz') as tf: tf.extractall({REMOTE_CODE!r})\n",
                        remote_timeout=60,
                        local_timeout=90,
                    )
                    sess.upload_file_chunked(spectra_path, f"{REMOTE_WORK}/spectra.parquet")
                    uploaded_ckpts: set[str] = set()
                    for role_key, cp in local_ckpts.items():
                        rp = remote_ckpts[role_key]
                        if rp in uploaded_ckpts:
                            continue
                        sess.upload_file_chunked(
                            cp,
                            rp,
                            reassembly_remote_timeout=180,
                            reassembly_local_timeout=210,
                        )
                        uploaded_ckpts.add(rp)

                    # Score pending shards sequentially; only start a new shard if
                    # remaining session time >= max(600s, prev_shard_s * 1.15) so no shard is killed mid-flight.
                    prev_shard_s = 0.0
                    for sh in pending:
                        elapsed_seg = time.monotonic() - t_seg_start
                        rem_wall = seg_wall - elapsed_seg
                        needed_wall = max(MIN_SHARD_START_REMAINING_S, prev_shard_s * SHARD_START_HEADROOM_MULT)
                        if rem_wall < needed_wall:
                            log(
                                f"Segment {seg_idx} remaining wall {rem_wall:.0f}s < required {needed_wall:.0f}s "
                                f"(prev_shard_s={prev_shard_s:.0f}s); stopping cleanly before next shard."
                            )
                            break
                        sid = sh["shard_id"]
                        t_sh_start = time.monotonic()
                        sess.upload_file_chunked(sh["candidates_path"], f"{REMOTE_SHARDS}/{sid}.parquet")
                        attempted_in_seg.append(sid)
                        cmd = build_remote_shard_cmd(sid, scorers=scorers, remote_checkpoints=remote_ckpts)
                        job_prefix = f"{REMOTE_OUT}/{sid}/job"
                        sess.launch_detached(cmd, job_prefix=job_prefix)
                        poll_res = sess.poll_remote_job(
                            job_prefix=job_prefix,
                            timeout_seconds=max(60, min(CC.MAX_TIMEOUT_SECONDS, int(rem_wall))),
                        )
                        # Download immediately upon shard completion
                        dl = download_completed_remote_shards(sess, [sid], wdir, already_downloaded=downloaded_all)
                        downloaded_in_seg.extend(dl)
                        wall_sh = time.monotonic() - t_sh_start
                        poll_el = float((poll_res or {}).get("elapsed_s", 0.0)) if isinstance(poll_res, Mapping) else 0.0
                        prev_shard_s = max(wall_sh, poll_el)
                finally:
                    # ALWAYS download any completed shards BEFORE ColabSession.__exit__ stops the VM!
                    if attempted_in_seg:
                        extra_dl = download_completed_remote_shards(
                            sess,
                            attempted_in_seg,
                            wdir,
                            already_downloaded=downloaded_all,
                        )
                        downloaded_in_seg.extend(extra_dl)

        cum_after, _ = read_cumulative_ledger_cu(ledger_path)
        seg_records.append({
            "segment": seg_idx,
            "session": seg_session,
            "seg_wall_s": seg_wall,
            "attempted_shards": attempted_in_seg,
            "downloaded_shards": downloaded_in_seg,
            "cumulative_cu_after": cum_after,
        })

    final_cum_cu, final_rows = read_cumulative_ledger_cu(ledger_path)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "colab",
        "n_total_shards": len(shards),
        "n_completed_shards": len(downloaded_all),
        "n_pending_shards": len(shards) - len(downloaded_all),
        "segments_run": segments_run,
        "cumulative_cu": final_cum_cu,
        "ledger_entries": final_rows,
        "segments": seg_records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab 1x L4 Stage-2 scoring launcher for T31 5,000-molecule COCONUT corpus")
    ap.add_argument("--work-dir", type=Path, default=OUT / "w14_t31_specialist_5k")
    ap.add_argument("--session-prefix", default="t31-coco5k-l4")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--scorers", default=DEFAULT_SCORERS)
    ap.add_argument("--max-total-cu", type=float, default=HARD_MAX_TOTAL_CU)
    ap.add_argument("--max-seg-wall", type=int, default=DEFAULT_MAX_SEG_WALL_S)
    ap.add_argument("--max-segments", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="0-CU dry run: validate shards, code tarball, and CU budget")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_launcher(
        work_dir=args.work_dir,
        session_prefix=args.session_prefix,
        gpu=args.gpu,
        scorers=args.scorers,
        max_total_cu=args.max_total_cu,
        max_seg_wall_s=args.max_seg_wall,
        max_segments=args.max_segments,
        dry_run=bool(args.dry_run),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
