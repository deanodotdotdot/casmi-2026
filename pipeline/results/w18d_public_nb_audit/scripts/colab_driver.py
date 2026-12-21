"""Isolated Colab GPU driver for Wave 18D public-notebook head-to-head audit.

Strict Colab hygiene:
  - Session name fixed to `w18d-public-nb-audit`
  - Isolated session config at `build/w18d_public_nb_audit/colab/sessions.json`
  - Detached remote job execution + heartbeat polling (safe past 60-min WebSocket rotation)
  - Never touches any peer Colab session
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SESSION = "w18d-public-nb-audit"
COLAB_CFG = Path("build/w18d_public_nb_audit/colab/sessions.json")
BUNDLE_TAR = Path("build/w18d_public_nb_audit/colab/upload_bundle.tar.gz")
EVAL_SETS = Path("build/w18d_public_nb_audit/eval_sets")
SCRIPTS_DIR = Path("pipeline/results/w18d_public_nb_audit/scripts")
PUB_NB = Path(
    "build/w18d_public_nb_audit/pulled/cosmorin_how-to-reach-silver-casmi26-0-532-reproduction/"
    "how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
)
LOCAL_PREDS = Path("build/w18d_public_nb_audit/preds")


def log(msg: str) -> None:
    print(f"[driver {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def colab_cmd(args: list[str], timeout: float = 120.0, check: bool = True) -> subprocess.CompletedProcess:
    COLAB_CFG.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["colab", "--config", str(COLAB_CFG)] + args
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if check and res.returncode != 0:
        raise RuntimeError(f"colab failed (rc={res.returncode}): {' '.join(cmd)}\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return res


def build_upload_bundle(only_evals: list[str] | None = None) -> Path:
    BUNDLE_TAR.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE_TAR, "w:gz") as tf:
        if only_evals:
            for ds in only_evals:
                tf.add(EVAL_SETS / ds, arcname=f"eval_sets/{ds}")
        else:
            tf.add(EVAL_SETS, arcname="eval_sets")
        tf.add(PUB_NB, arcname="public_0532.ipynb")
        for fn in ("remote_bootstrap.py", "remote_leakage_audit.py", "remote_run_ours.py", "remote_run_public0532.py"):
            tf.add(SCRIPTS_DIR / fn, arcname=fn)
    log(f"Built {BUNDLE_TAR} ({BUNDLE_TAR.stat().st_size / 1e6:.1f} MB)")
    return BUNDLE_TAR


def _is_dead_session_error(msg: str) -> bool:
    low = msg.lower()
    return any(
        tok in low
        for tok in (
            "session not found",
            "no active session",
            "no sessions",
            "not found on server",
            "404",
            "401",
            "runtime expired",
            "invalid session",
        )
    )


def start_vm(gpu_order: list[str]) -> str:
    # Check if already started
    cur = colab_cmd(["sessions"], check=False)
    if SESSION in (cur.stdout or ""):
        log(f"Session {SESSION} already active in {COLAB_CFG}")
        return "reused"
    for gpu in gpu_order:
        log(f"Requesting Colab {gpu} session '{SESSION}'...")
        args = ["new", "-s", SESSION, "--gpu", gpu]
        if gpu in ("A100", "T4"):
            args.append("--high-mem")
        try:
            res = colab_cmd(args, timeout=120.0, check=False)
            if res.returncode == 0:
                log(f"Allocated {gpu}: {res.stdout.strip()}")
                return gpu
            log(f"Allocation for {gpu} declined: {(res.stderr or res.stdout).strip()[:240]}")
        except subprocess.TimeoutExpired:
            log(f"Allocation for {gpu} timed out after 120s; trying next GPU...")
    raise RuntimeError(f"Could not allocate any GPU from {gpu_order}")


def colab_exec(code: str, timeout: float = 120.0, check: bool = True, retries: int = 3) -> subprocess.CompletedProcess:
    COLAB_CFG.parent.mkdir(parents=True, exist_ok=True)
    tmp_py = COLAB_CFG.parent / f"_tmp_exec_{os.getpid()}.py"
    tmp_py.write_text(code)
    last_exc = None
    try:
        for attempt in range(retries):
            try:
                return colab_cmd(
                    ["exec", "-s", SESSION, "--timeout", str(int(timeout)), "-f", str(tmp_py)],
                    timeout=timeout + 30.0,
                    check=check,
                )
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                last_exc = exc
                if _is_dead_session_error(str(exc)):
                    raise
                if attempt + 1 < retries:
                    time.sleep(5 * (attempt + 1))
        raise last_exc
    finally:
        tmp_py.unlink(missing_ok=True)


def upload_assets(only_evals: list[str] | None = None) -> None:
    build_upload_bundle(only_evals=only_evals)
    log("Uploading bundle & Kaggle credentials...")
    colab_cmd(["upload", "-s", SESSION, str(BUNDLE_TAR), "/content/upload_bundle.tar.gz"], timeout=300.0)
    creds = Path.home() / ".kaggle" / "credentials.json"
    assert creds.is_file(), f"Missing {creds}"
    colab_cmd(["upload", "-s", SESSION, str(creds), "/content/kaggle_credentials.json"], timeout=60.0)
    setup_py = """
import os, shutil, tarfile
os.makedirs('/root/.kaggle', exist_ok=True)
os.makedirs('/root/.config/kaggle', exist_ok=True)
if os.path.exists('/content/kaggle_credentials.json'):
    shutil.move('/content/kaggle_credentials.json', '/root/.kaggle/credentials.json')
    os.chmod('/root/.kaggle/credentials.json', 0o600)
    shutil.copy2('/root/.kaggle/credentials.json', '/root/.config/kaggle/credentials.json')
    os.chmod('/root/.config/kaggle/credentials.json', 0o600)
if os.path.exists('/content/upload_bundle.tar.gz'):
    with tarfile.open('/content/upload_bundle.tar.gz', 'r:gz') as tf:
        tf.extractall('/content')
    os.remove('/content/upload_bundle.tar.gz')
print('UPLOAD_UNPACK_OK', sorted(os.listdir('/content')))
"""
    res = colab_exec(setup_py, timeout=120.0)
    log(res.stdout.strip())


def upload_scripts_only() -> None:
    for fn in ("remote_bootstrap.py", "remote_leakage_audit.py", "remote_run_ours.py", "remote_run_public0532.py"):
        colab_cmd(["upload", "-s", SESSION, str(SCRIPTS_DIR / fn), f"/content/{fn}"], timeout=60.0)
    log("Updated remote scripts on VM")


def poll_remote_bg(job_name: str, poll_s: int = 30, max_seconds: int = 10800, start_offset: int = 0) -> int:
    log_path = f"/content/logs/{job_name}.log"
    rc_path = f"/content/logs/{job_name}.rc"
    pid_path = f"/content/logs/{job_name}.pid"
    t0 = time.time()
    last_offset = start_offset
    consec_errors = 0
    dead_proc_polls = 0
    while True:
        time.sleep(poll_s)
        poll_py = f"""
import os, subprocess
rc = open({rc_path!r}).read().strip() if os.path.exists({rc_path!r}) else ''
pid = open({pid_path!r}).read().strip() if os.path.exists({pid_path!r}) else ''
alive = False
if pid.isdigit():
    alive = os.path.exists(f'/proc/{{pid}}')
sz = os.path.getsize({log_path!r}) if os.path.exists({log_path!r}) else 0
chunk = ''
if sz > {last_offset}:
    with open({log_path!r}, 'rb') as f:
        f.seek({last_offset})
        chunk = f.read(min(sz - {last_offset}, 16384)).decode('utf-8', errors='replace')
gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], text=True, capture_output=True).stdout.strip()
print(f'STATUS|rc={{rc}}|alive={{alive}}|sz={{sz}}|gpu={{gpu}}')
if chunk:
    print('---LOG---')
    print(chunk, end='')
"""
        try:
            r = colab_exec(poll_py, timeout=60.0)
            consec_errors = 0
        except Exception as e:
            err_s = str(e)
            consec_errors += 1
            if _is_dead_session_error(err_s):
                raise RuntimeError(f"[{job_name}] Fatal dead Colab session: {err_s[:300]}") from e
            log(f"[{job_name}] Transient poll error {consec_errors}/5 (retrying): {err_s[:200]}")
            if consec_errors >= 5:
                raise RuntimeError(f"[{job_name}] Aborting after {consec_errors} consecutive poll failures: {err_s[:300]}") from e
            continue
        out = r.stdout
        header = out.splitlines()[0] if out.splitlines() else ""
        parts = dict(kv.split("=", 1) for kv in header.split("|")[1:] if "=" in kv)
        if "---LOG---\n" in out:
            chunk = out.split("---LOG---\n", 1)[1]
            for line in chunk.splitlines():
                print(f"  | {line}", flush=True)
        if parts.get("sz", "").isdigit():
            last_offset = int(parts["sz"])
        rc_str = parts.get("rc", "")
        if rc_str != "":
            rc = int(rc_str)
            log(f"[{job_name}] FINISHED rc={rc} in {(time.time()-t0)/60:.1f} min | gpu={parts.get('gpu')}")
            return rc
        if parts.get("alive") == "False":
            dead_proc_polls += 1
            if dead_proc_polls >= 3:
                raise RuntimeError(f"[{job_name}] Background process exited without writing rc file after 3 polls")
        else:
            dead_proc_polls = 0
        if time.time() - t0 > max_seconds:
            raise TimeoutError(f"Job {job_name} exceeded {max_seconds}s")
        if int(time.time() - t0) % (poll_s * 3) < poll_s:
            log(f"[{job_name}] alive={parts.get('alive')} elapsed={(time.time()-t0)/60:.1f}m gpu={parts.get('gpu')}")


def run_remote_bg(job_name: str, shell_cmd: str, poll_s: int = 30, max_seconds: int = 10800) -> int:
    """Launch a detached background job on Colab and poll its log & exit status safely."""
    log_path = f"/content/logs/{job_name}.log"
    rc_path = f"/content/logs/{job_name}.rc"
    pid_path = f"/content/logs/{job_name}.pid"
    wrapper_script = (
        "#!/usr/bin/env bash\n"
        "set -o pipefail\n"
        "export PYTHONUNBUFFERED=1\n"
        f"{{ {shell_cmd}; }} > {log_path} 2>&1\n"
        f"echo $? > {rc_path}\n"
    )
    launch_py = f"""
import os, subprocess, pathlib
pathlib.Path('/content/logs').mkdir(parents=True, exist_ok=True)
for p in ({rc_path!r}, {pid_path!r}):
    if os.path.exists(p): os.remove(p)
wp = '/content/logs/{job_name}.sh'
open(wp, 'w').write({wrapper_script!r})
os.chmod(wp, 0o755)
p = subprocess.Popen(['nohup', 'bash', wp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
open({pid_path!r}, 'w').write(str(p.pid))
print('LAUNCHED_PID', p.pid)
"""
    res = colab_exec(launch_py, timeout=60.0)
    log(f"[{job_name}] {res.stdout.strip()}")
    return poll_remote_bg(job_name, poll_s=poll_s, max_seconds=max_seconds, start_offset=0)


def sync_outputs(tag: str = "sync", only_rel: str | None = None) -> None:
    LOCAL_PREDS.mkdir(parents=True, exist_ok=True)
    remote_tar = f"/content/sync_{tag}.tar.gz"
    if only_rel:
        pack_py = f"""
import os, tarfile
src = '/content/' + {only_rel!r}.lstrip('/')
with tarfile.open({remote_tar!r}, 'w:gz') as tf:
    if os.path.exists(src):
        tf.add(src, arcname={only_rel!r}.lstrip('/'))
print('PACKED_BYTES', os.path.getsize({remote_tar!r}))
"""
    else:
        pack_py = f"""
import os, tarfile
with tarfile.open({remote_tar!r}, 'w:gz') as tf:
    for d in ('/content/results', '/content/preds'):
        if os.path.exists(d):
            tf.add(d, arcname=os.path.basename(d))
print('PACKED_BYTES', os.path.getsize({remote_tar!r}))
"""
    res = colab_exec(pack_py, timeout=180.0)
    log(res.stdout.strip())
    local_tar = LOCAL_PREDS / f"sync_{tag}.tar.gz"
    colab_cmd(["download", "-s", SESSION, remote_tar, str(local_tar)], timeout=300.0)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(LOCAL_PREDS)
    local_tar.unlink(missing_ok=True)
    try:
        colab_exec(f"import os\nif os.path.exists({remote_tar!r}): os.remove({remote_tar!r})\n", timeout=30.0, check=False, retries=1)
    except Exception:
        pass
    log(f"Synced outputs into {LOCAL_PREDS} (tag={tag}, only_rel={only_rel})")


def stop_vm() -> None:
    # Wipe remote kaggle creds first if session alive
    try:
        colab_exec(
            "import os\nfor p in ('/root/.kaggle/credentials.json','/root/.config/kaggle/credentials.json'):\n    if os.path.exists(p): os.remove(p)\n",
            timeout=20.0,
            check=False,
            retries=1,
        )
    except Exception as exc:
        log(f"Skipping remote creds wipe (session likely inactive): {str(exc)[:160]}")
    res = colab_cmd(["stop", "-s", SESSION], timeout=60.0, check=False)
    log(f"stop rc={res.returncode}: {(res.stdout or res.stderr).strip()}")
    s = colab_cmd(["sessions"], timeout=30.0, check=False)
    log("colab sessions:\n" + (s.stdout or s.stderr).strip())
    u = subprocess.run(["colab", "usage"], text=True, capture_output=True, timeout=30)
    log("colab usage:\n" + u.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_start = sub.add_parser("start")
    p_start.add_argument("--gpus", default="A100,L4,T4")
    p_start.add_argument("--only-evals", default="", help="Optional comma-separated eval_sets subdirs to bundle")
    sub.add_parser("upload-scripts")
    p_run = sub.add_parser("run-bg")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--shell", required=True)
    p_run.add_argument("--poll", type=int, default=30)
    p_run.add_argument("--max-s", type=int, default=10800)
    p_att = sub.add_parser("attach")
    p_att.add_argument("--name", required=True)
    p_att.add_argument("--poll", type=int, default=40)
    p_att.add_argument("--max-s", type=int, default=10800)
    p_sync = sub.add_parser("sync")
    p_sync.add_argument("--tag", default="latest")
    sub.add_parser("stop")
    args = ap.parse_args()

    if args.cmd == "start":
        start_vm([x.strip() for x in args.gpus.split(",") if x.strip()])
        only_ev = [x.strip() for x in args.only_evals.split(",") if x.strip()] or None
        upload_assets(only_evals=only_ev)
    elif args.cmd == "upload-scripts":
        upload_scripts_only()
    elif args.cmd == "run-bg":
        rc = run_remote_bg(args.name, args.shell, poll_s=args.poll, max_seconds=args.max_s)
        sys.exit(rc)
    elif args.cmd == "attach":
        rc = poll_remote_bg(args.name, poll_s=args.poll, max_seconds=args.max_s, start_offset=0)
        sys.exit(rc)
    elif args.cmd == "sync":
        sync_outputs(args.tag)
    elif args.cmd == "stop":
        stop_vm()


if __name__ == "__main__":
    main()
