"""Sharded Colab launcher for the Track Y2 corpus simulation. CPU-reviewable; `plan` and `--dry-run` spend nothing.

  plan    write the shard inputs and print / save the plan: shard rows, SHA-256s, remote commands, and the CU and
          wall-clock projection per GPU type from a measured throughput (--mols-per-sec, e.g. from the smoke)
  smoke   one session, the first --smoke-n rows (default 1,000) of shard 0, both polarities, hard timeout 900 s
          (worst case 4.5 CU on H100); then run `merge.py parity` locally on the first 48 rows
  full    one session for one --shard-idx of --num-shards (run one launcher process per shard, at most 3 at once)

Inside a session, --gpu-procs simulator processes (default 3) share the GPU, each on an interleaved part of the
shard (labels `<label>_p<k>`), so one process's CPU work (featurization, peak post-processing) overlaps another's
forward pass. Each process writes its own tar; a relaunch skips each process's downloaded chunks.

A real allocation needs `--confirm-gpu-spend` (the coordinator's switch) AND `--review-record FILE` whose text holds
"PASS" and this checkout's HEAD commit (short or full). Every guard of `pipeline.colab_job.run_colab_job` applies:
named session (`-s`), isolated `--config`, GPUs tried in --gpus order (default H100 -> A100 -> L4), worst-case CU of
every candidate GPU (timeout x rate) <= --max-cu-budget, cumulative ledger cap (--cu-cap), the 150 CU balance floor,
at most 6 active sessions, stall watchdog, artifacts and the remote log downloaded inside the session even on failure,
`colab stop -s <session>` in a `finally`, and a detached shell watchdog started right after allocation that runs
`colab stop -s <session>` after timeout + teardown or as soon as this launcher exits or dies. The remote simulator is wrapped in `timeout` and has its own chunk-0
CU projection and wall-clock guard; it appends finished chunks to its tar after every chunk, so a timeout still
returns them, and a relaunch passes the downloaded chunks as --skip-chunks.

  .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py plan --num-shards 3 --mols-per-sec 40
  .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py smoke --dry-run
  .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py smoke --confirm-gpu-spend --review-record REVIEW.md
  .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py full --shard-idx 0 --num-shards 3 --mols-per-sec 40 \
        --confirm-gpu-spend --review-record REVIEW.md
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.colab_client import APPROX_CU_PER_HR, MIN_CU_BALANCE_GUARD, ColabSession, build_stop_cmd
from pipeline.glacier.simulate_coconut_parents import select_shard_indices
from pipeline.glacier_vnp_corpus import common as C

SESSION_PREFIX = "w16b-y2-vnp"
GPUS = ("H100", "A100", "L4")
REMOTE = "/content/job"
SMOKE_N = 1000
SMOKE_TIMEOUT_S = 900
SMOKE_SIM_TIMEOUT_S = 300  # the 1-GPU throughput run itself: at most 5 min
SETUP_S = 600  # allocation wait + code + 2 x 70 MB checkpoints + shard input upload + environment check
TEARDOWN_S = 420  # minimum time for the tar and log download after the simulation
BYTES_PER_MOLECULE = 5_400  # tar bytes per molecule, both polarities (smoke on L4: 5,345,280 bytes for 1,000)
MIN_DOWNLOAD_BYTES_PER_S = 2_000_000  # below the slowest chunked download in this repository's Colab logs (2.3 MB/s)
SAFETY = 1.25
DEFAULT_CU_CAP = 100.0
DEFAULT_NUM_SHARDS = 3
DEFAULT_GPU_PROCS = 3
SMOKE_CHUNK = 100
FULL_CHUNK = 2000


def head_commit() -> str:
    return subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def watchdog_process(stop_cmd: list[str], seconds: float) -> subprocess.Popen:
    """An independent OS process that runs `stop_cmd` when `seconds` pass, when its stdin closes (this launcher ended
    or died) or when it is signalled. The VM is released even if the launcher is killed."""
    stop = "timeout 30 " + shlex.join(stop_cmd)
    script = "trap " + shlex.quote(stop) + " EXIT; trap 'exit 124' TERM INT HUP; cat >/dev/null"
    return subprocess.Popen(["timeout", "--signal=TERM", "--kill-after=60", str(int(seconds)), "bash", "-c", script],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def close_watchdog(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def watchdog_session(seconds: float) -> type:
    """A ColabSession that starts `watchdog_process(colab stop -s <session>)` right after allocation."""

    class WatchdogSession(ColabSession):
        def __enter__(self):
            super().__enter__()
            self._watchdog = watchdog_process(build_stop_cmd(self.session, self.config_path), seconds)
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            try:
                return super().__exit__(exc_type, exc_val, exc_tb)
            finally:
                close_watchdog(getattr(self, "_watchdog", None))

    return WatchdogSession


def require_review(record: Path | None, confirm: bool) -> str:
    """Refuse a real allocation unless the coordinator confirmed spend and a reviewer PASS names this commit."""
    if not confirm:
        raise SystemExit("refused: a real allocation needs --confirm-gpu-spend (coordinator approval)")
    if record is None or not Path(record).is_file():
        raise SystemExit("refused: --review-record FILE with the reviewer's PASS is required")
    text = Path(record).read_text(encoding="utf-8", errors="replace")
    head = head_commit()
    if "PASS" not in text or not (head in text or head[:8] in text):
        raise SystemExit(f"refused: {record} must contain 'PASS' and HEAD {head[:8]}")
    return head


def shard_input(structures: Path, shard_idx: int, num_shards: int, smoke_n: int | None, out_dir: Path) -> tuple[Path, int, str]:
    """The rows of one shard (row, child_ik14, child_smiles), written locally; returns (path, rows, SHA-256)."""
    t = pq.read_table(structures, columns=["row", "child_ik14", "child_smiles"])
    idx = select_shard_indices(t.num_rows, shard_idx, num_shards)
    if smoke_n is not None:
        idx = idx[: int(smoke_n)]
    sub = t.take(pa.array(idx))
    out_dir.mkdir(parents=True, exist_ok=True)
    label = shard_label(shard_idx, num_shards, smoke_n)
    path = out_dir / f"{label}.input.parquet"
    pq.write_table(sub, path, compression="zstd")
    return path, int(sub.num_rows), C.sha256_file(path)


def shard_label(shard_idx: int, num_shards: int, smoke_n: int | None) -> str:
    return f"smoke{smoke_n}" if smoke_n is not None else f"shard_{shard_idx:02d}_of_{num_shards:02d}"


def proc_labels(label: str, gpu_procs: int) -> list[str]:
    return [f"{label}_p{k}" for k in range(int(gpu_procs))]


def done_chunks(sim_dir: Path, label: str) -> list[int]:
    """Chunk ids already downloaded for this exact label (`<label>.tar` and `<label>.part*.tar` here)."""
    ids: set[int] = set()
    tars = [t for t in sim_dir.glob(f"{label}*.tar") if t.name == f"{label}.tar" or t.name.startswith(f"{label}.part")]
    for tar in tars:
        try:
            with tarfile.open(tar, "r") as tf:
                for n in tf.getnames():
                    if n.startswith("chunk_") and n.endswith(".parquet"):
                        ids.add(int(n[6:10]))
        except tarfile.TarError:
            continue
    return sorted(ids)


def teardown_seconds(n_rows: int) -> int:
    """Time to allow after the simulation for downloading the shard's tars: 2 minutes plus the tar bytes at 2 MB/s,
    never below TEARDOWN_S (a 350,000-row shard: about 1.9 GB, 1,065 s)."""
    return int(max(TEARDOWN_S, 120 + n_rows * BYTES_PER_MOLECULE / MIN_DOWNLOAD_BYTES_PER_S))


def projection(n_rows: int, mols_per_sec: float, gpu: str) -> dict[str, float]:
    """Wall-clock and CU of one shard on one GPU type at a measured throughput (molecules/s, both polarities)."""
    run_s = n_rows / max(1e-9, mols_per_sec)
    total_s = run_s * SAFETY + SETUP_S + teardown_seconds(n_rows)
    rate = float(APPROX_CU_PER_HR[gpu])
    return {"gpu": gpu, "cu_per_hr": rate, "run_min": round(run_s / 60, 1), "timeout_s": int(math.ceil(total_s / 60) * 60),
            "expected_cu": round((run_s + SETUP_S) / 3600 * rate, 2), "worst_case_cu": round(math.ceil(total_s / 60) * 60 / 3600 * rate, 2)}


def segment_budget(timeout_s: int, gpus: list[str]) -> float:
    """The session's CU budget: its hard timeout at the costliest allowed GPU, rounded UP to 0.01 CU (rounding to the
    nearest would put the budget below the Colab guard's worst case, which then refuses the allocation)."""
    worst = timeout_s / 3600 * max(float(APPROX_CU_PER_HR[g]) for g in gpus)
    return math.ceil(round(worst * 100, 6)) / 100


def remaining_rows(n_rows: int, procs: int, skips: list[list[int]], chunk: int) -> int:
    """Rows a (re)launch still has to simulate: process k works on rows k::procs of the shard input in chunks of
    `chunk`; its downloaded chunks (`skips[k]`) are not simulated again."""
    total = 0
    for k, skip in enumerate(skips):
        nk = len(select_shard_indices(n_rows, k, procs))
        done = sum(max(0, min(nk, (c + 1) * chunk) - c * chunk) for c in set(int(x) for x in skip))
        total += nk - min(nk, done)
    return total


def code_tarball(label: str) -> str:
    """The remote code-bundle path of one session. `run_colab_job` builds the local bundle under the same file name in
    the shared `sim/full/`, so parallel shard launchers need distinct names."""
    return f"/content/job_code_{label}.tar.gz"


def remote_setup_script(tarball: str = "/content/job_code.tar.gz") -> str:
    return (
        "import importlib, os, pathlib, subprocess, sys, tarfile\n"
        f"dst = pathlib.Path('/content/code'); dst.mkdir(parents=True, exist_ok=True)\n"
        f"os.makedirs('{REMOTE}/out', exist_ok=True)\n"
        f"with tarfile.open({tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall(dst)\n"
        "need = []\n"
        "for mod, pkg in [('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')]:\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        need.append(pkg)\n"
        "if need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', *need])\n"
        "import torch\n"
        "print('REMOTE_ENV_OK', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', flush=True)\n"
    )


def remote_command(label: str, input_sha: str, sim_timeout_s: int, *, smoke_n: int | None, skips: list[list[int]],
                   max_total_cu: float, code_dir: str = "/content/code") -> str:
    """`len(skips)` simulator processes on one GPU, process k on rows k::P of the shard input, each under its own
    `timeout`. It is one subshell, so the runner's `; rc=$?` after it still runs; the subshell's status is non-zero
    when any process fails (3 when the code folder is missing)."""
    procs = len(skips)
    parts = []
    for k, (lab, skip) in enumerate(zip(proc_labels(label, procs), skips)):
        args = [
            "python", "-I", "pipeline/glacier_vnp_corpus/simulate.py",
            "--structures", f"{REMOTE}/{label}.input.parquet", "--out-dir", f"{REMOTE}/out", "--label", lab,
            "--shard-idx", str(k), "--num-shards", str(procs), "--parallel-on-gpu",
            "--pos-ckpt", f"{REMOTE}/s3_arm3_v2.pt", "--neg-ckpt", f"{REMOTE}/s3_neg_v2.pt", "--polarities", "pos,neg",
            "--device", "cuda", "--gpu-type", "auto", "--batch-size", "96",
            "--chunk-size", str(SMOKE_CHUNK if smoke_n is not None else FULL_CHUNK),
            # stop cleanly before `timeout` kills it: a 100-row smoke chunk needs seconds, a 2,000-row chunk minutes
            "--max-shard-minutes", f"{max(1.0, sim_timeout_s / 60.0 - (0.5 if smoke_n is not None else 3.0)):.1f}",
            "--max-total-cu", f"{max_total_cu:.2f}",
            "--expect-sha256", input_sha,
        ]
        if smoke_n is not None:
            args += ["--smoke-n", str(int(smoke_n))]
        if skip:
            args += ["--skip-chunks", ",".join(str(c) for c in skip)]
        parts.append(f"timeout --signal=TERM --kill-after=60 {int(sim_timeout_s)} " + " ".join(shlex.quote(a) for a in args)
                     + " & pids=\"$pids $!\"")
    return (f"( cd {shlex.quote(code_dir)} || exit 3; pids=''; " + "; ".join(parts)
            + "; rc=0; for p in $pids; do wait $p || rc=$?; done; exit $rc )")


def throughput(sim_dir: Path, label: str, gpu_procs: int) -> dict[str, Any]:
    """Aggregate molecules/s of the session's processes from their manifests: over all computed chunks (wall-based:
    total molecules / the slowest process's compute time) and at steady state (each process without its first chunk,
    rates summed)."""
    mans = []
    for lab in proc_labels(label, gpu_procs):
        p = sim_dir / f"{lab}.manifest.json"
        if p.is_file():
            mans.append(json.loads(p.read_text()))
    if not mans:
        return {"n_manifests": 0}
    n = sum(int(m.get("n_computed", 0)) for m in mans)
    wall = max(float(m.get("compute_sec", 0.0)) for m in mans)
    steady = 0.0
    for m in mans:
        ch = m.get("chunks_computed") or []
        rows, sec = sum(c[1] for c in ch[1:]), sum(c[2] for c in ch[1:])
        steady += rows / sec if sec > 0 else 0.0
    return {"n_manifests": len(mans), "n_computed": n, "slowest_compute_sec": round(wall, 1),
            "mols_per_sec_wall": round(n / wall, 3) if wall > 0 else 0.0, "mols_per_sec_steady": round(steady, 3),
            "statuses": [m.get("status") for m in mans], "gpu_name": mans[0].get("gpu_name"),
            "n_ok_computed": sum(int(m.get("n_ok_computed", 0)) for m in mans)}


def check_inputs(structures: Path) -> dict[str, Any]:
    """SHA-256 of every input before any allocation (a bad input cannot spend compute units)."""
    pos, neg = C.sha256_file(C.POS_CKPT), C.sha256_file(C.NEG_CKPT)
    if pos != C.POS_CKPT_SHA256 or neg != C.NEG_CKPT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 mismatch: pos {pos[:12]} neg {neg[:12]}")
    man_path = C.WORK / "build_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    want = man.get("files", {}).get(structures.name, {}).get("sha256")
    got = C.sha256_file(structures)
    if want and want != got:
        raise SystemExit(f"{structures} SHA-256 {got[:12]} differs from the build manifest's {want[:12]}")
    audit = C.RESULTS / "leak_audit.json"
    if audit.is_file():
        a = json.loads(audit.read_text())
        if a.get("structures_sha256") != got or a.get("verdict") != "PASS":
            raise SystemExit("the leak audit does not PASS on this structure table")
    else:
        raise SystemExit("no leak audit record: run audit.py first")
    return {"structures_sha256": got, "pos_ckpt_sha256": pos, "neg_ckpt_sha256": neg}


def run(args, *, smoke: bool) -> dict[str, Any]:
    from pipeline.colab_job import run_colab_job

    structures = Path(args.structures)
    inputs = check_inputs(structures)
    sim_dir = C.WORK / "sim" / ("smoke" if smoke else "full")
    smoke_n = int(args.smoke_n) if smoke else None
    shard_idx, num_shards = (0, 1) if smoke else (int(args.shard_idx), int(args.num_shards))
    label = shard_label(shard_idx, num_shards, smoke_n)
    path, n_rows, sha = shard_input(structures, shard_idx, num_shards, smoke_n, sim_dir)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    procs = int(args.gpu_procs)
    if not 1 <= procs <= 8:
        raise SystemExit("--gpu-procs must be 1 to 8")
    labs = proc_labels(label, procs)
    skips = [done_chunks(sim_dir, lab) for lab in labs]
    if smoke:
        todo = n_rows
        timeout_s, sim_timeout_s = SMOKE_TIMEOUT_S, SMOKE_SIM_TIMEOUT_S
        budget = segment_budget(timeout_s, gpus)
        watchdog_cu = budget
    else:
        if not args.mols_per_sec:
            raise SystemExit("full mode needs --mols-per-sec (the smoke's measured throughput on the slowest allowed GPU)")
        todo = remaining_rows(n_rows, procs, skips, FULL_CHUNK)
        if todo == 0:
            raise SystemExit(f"nothing to do: every chunk of {label} is already downloaded")
        proj = projection(todo, float(args.mols_per_sec), gpus[0])  # a resumed shard asks only for its remaining rows
        timeout_s = int(min(14400, proj["timeout_s"]))
        sim_timeout_s = int(timeout_s - SETUP_S - teardown_seconds(todo) // 2)
        budget = segment_budget(timeout_s, gpus)
        watchdog_cu = round(float(args.cu_cap) / max(1, int(args.max_parallel)), 2)  # this shard's share of the cap
        if budget > watchdog_cu:
            raise SystemExit(f"refused: worst case {budget} CU for this shard exceeds cap {args.cu_cap} / {args.max_parallel} "
                             f"parallel shards; lower --gpus or raise the cap with coordinator approval")
    # the simulator aborts after its first chunk only if its remaining rows project over `watchdog_cu`; a shard that
    # needs more than one session stops at its wall-clock guard and resumes on relaunch
    cmd = remote_command(label, sha, sim_timeout_s, smoke_n=smoke_n, skips=skips, max_total_cu=watchdog_cu)
    tarball = code_tarball(label)
    plan = {"mode": "smoke" if smoke else "full", "label": label, "gpu_procs": procs, "rows": n_rows,
            "rows_to_simulate": int(todo), "input": str(path), "input_sha256": sha, "inputs": inputs, "gpus": gpus,
            "timeout_s": timeout_s, "sim_timeout_s": sim_timeout_s, "max_cu_budget": budget,
            "simulator_abort_cu": watchdog_cu, "code_tarball": tarball, "skip_chunks": dict(zip(labs, skips)),
            "remote_cmd": cmd, "dry_run": bool(args.dry_run)}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.dry_run:
        plan["reviewed_commit"] = require_review(args.review_record, bool(args.confirm_gpu_spend))
        stamp = int(time.time())
        for lab in labs:  # keep earlier chunks under a new name; the download must not overwrite them (merge dedups)
            for f in sim_dir.glob(f"{lab}.tar"):
                f.rename(sim_dir / f"{lab}.part{stamp}.tar")
    session = f"{SESSION_PREFIX}-{label.replace('_', '-')}"[:40]
    res = run_colab_job(
        session=session, remote_cmd=cmd, out_dir=sim_dir, gpu=gpus[0], fallback_gpu=gpus[1:] or None,
        timeout_seconds=timeout_s, stall_timeout_seconds=900, max_cu_budget=budget,
        hard_cumulative_cu_cap=float(args.cu_cap), min_cu=MIN_CU_BALANCE_GUARD, max_active_sessions=6,
        job_prefix=f"{REMOTE}/run_{label}", remote_tarball_path=tarball,
        extra_include_dirs=("pipeline/glacier_vnp_corpus",),
        remote_setup_script=remote_setup_script(tarball),
        upload_files=[(path, f"{REMOTE}/{label}.input.parquet"), (C.POS_CKPT, f"{REMOTE}/s3_arm3_v2.pt"),
                      (C.NEG_CKPT, f"{REMOTE}/s3_neg_v2.pt")],
        download_artifacts=[(f"{REMOTE}/out/{lab}{ext}", sim_dir / f"{lab}{ext}") for lab in labs
                            for ext in (".tar", ".manifest.json")],
        session_factory=watchdog_session(timeout_s + teardown_seconds(todo)),
        dry_run=bool(args.dry_run),
    )
    plan["result"] = {k: v for k, v in res.items() if k not in ("budget_check",)}
    if not args.dry_run:
        plan["throughput"] = throughput(sim_dir, label, procs)
    C.atomic_write_json(sim_dir / f"{label}.launch.json", plan)
    if smoke and not args.dry_run:
        from pipeline.glacier_vnp_corpus import merge as M

        plan["parity"] = M.parity(sim_dir, path, 48, sim_dir / "parity.json")
        C.atomic_write_json(sim_dir / f"{label}.launch.json", plan)
    return plan


def plan_all(args) -> dict[str, Any]:
    structures = Path(args.structures)
    n = pq.ParquetFile(structures).metadata.num_rows
    shards = []
    for i in range(int(args.num_shards)):
        rows = len(select_shard_indices(n, i, int(args.num_shards)))
        shards.append({"shard": i, "rows": rows,
                       "by_gpu": {g: projection(rows, float(args.mols_per_sec), g) for g in GPUS} if args.mols_per_sec else None})
    tot = {g: round(sum(s["by_gpu"][g]["expected_cu"] for s in shards), 2) for g in GPUS} if args.mols_per_sec else None
    worst = {g: round(sum(s["by_gpu"][g]["worst_case_cu"] for s in shards), 2) for g in GPUS} if args.mols_per_sec else None
    out = {"structures": str(structures), "rows": n, "num_shards": int(args.num_shards), "mols_per_sec": args.mols_per_sec,
           "shards": shards, "expected_cu_total_by_gpu": tot, "worst_case_cu_total_by_gpu": worst,
           "cu_per_hr": {g: APPROX_CU_PER_HR[g] for g in GPUS}}
    print(json.dumps(out, indent=2))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["plan", "smoke", "full"])
    ap.add_argument("--structures", type=Path, default=C.WORK / "structures_1m.parquet")
    ap.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--smoke-n", type=int, default=SMOKE_N)
    ap.add_argument("--mols-per-sec", type=float, default=None, help="measured molecules/s (both polarities) per GPU")
    ap.add_argument("--gpus", default=",".join(GPUS), help="ordered allocation preference, e.g. H100,A100,L4 or L4")
    ap.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP, help="cumulative CU cap over every segment")
    ap.add_argument("--max-parallel", type=int, default=DEFAULT_NUM_SHARDS, help="shards running at once (budget split)")
    ap.add_argument("--gpu-procs", type=int, default=DEFAULT_GPU_PROCS, help="simulator processes sharing each GPU")
    ap.add_argument("--confirm-gpu-spend", action="store_true")
    ap.add_argument("--review-record", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.mode == "plan":
        plan_all(a)
        return 0
    run(a, smoke=(a.mode == "smoke"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
