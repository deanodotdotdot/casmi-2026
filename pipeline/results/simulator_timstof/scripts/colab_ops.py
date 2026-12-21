"""Safe, non-interactive Google Colab GPU launcher & lifecycle manager for simulator-timstof.

Enforces every operational safety rule in AGENTS.md and `colab skill`:
- Always isolates session state via `--config build/simulator_timstof/colab/sessions.json`.
- Always passes an explicit non-private session name (`-s <name>`).
- Always checks `colab usage` and `colab sessions` before starting AND after stopping.
- Never runs interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`).
- Always sets explicit `--timeout` on remote commands and prints flushed progress.
- Always downloads checkpoints, logs, and compact score tables back to this box BEFORE `colab stop -s <name>`,
  and always guarantees `colab stop -s <name>` inside `finally:`.
- Supports `plan` (read-only dry run: builds minimal code tarball and prints exact upload sizes and commands
  without touching Colab or spending compute units).

Usage:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/colab_ops.py plan
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/colab_ops.py stage0 --gpu L4
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/colab_ops.py stage1-train --name arm1 --gpu L4 --steps 15000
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

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
COLAB_CONFIG = C.COLAB_DIR / "sessions.json"


def session_config(session: str) -> Path:
    """Isolated per-session colab --config file so concurrent sessions never collide on sessions.json."""
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return C.COLAB_DIR / f"sessions_{safe}.json"

CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/simulator_timstof/scripts",
)


def _colab_cmd(*args: str, config: Path = COLAB_CONFIG) -> list[str]:
    return [str(COLAB_BIN), "--config", str(config), *args]


def run_colab(
    *args: str,
    timeout: float = 300.0,
    idle_timeout: float | None = None,
    check: bool = True,
    stream: bool = False,
    config: Path = COLAB_CONFIG,
) -> subprocess.CompletedProcess:
    cmd = _colab_cmd(*args, config=config)
    C.log(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    if not stream:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        if res.stdout:
            print(res.stdout.rstrip(), flush=True)
        if res.stderr:
            print(res.stderr.rstrip(), file=sys.stderr, flush=True)
        if check and res.returncode != 0:
            raise RuntimeError(f"colab command failed ({res.returncode}): {' '.join(args)}")
        return res

    # Live-streaming mode with select-based deadline + idle-timeout enforcement
    # (prevents hangs if google-colab-cli's WebSocket thread stalls without closing stdout)
    import select

    t0 = time.monotonic()
    t_last = t0
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    chunks: list[str] = []
    assert p.stdout is not None
    fd = p.stdout.fileno()
    os.set_blocking(fd, False)
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout:
                p.kill()
                p.wait()
                raise subprocess.TimeoutExpired(cmd, timeout)
            if idle_timeout is not None and now - t_last > idle_timeout:
                p.kill()
                p.wait()
                raise subprocess.TimeoutExpired(cmd, idle_timeout)
            rlist, _, _ = select.select([fd], [], [], 1.0)
            if rlist:
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    data = b""
                if data:
                    text = data.decode("utf-8", errors="replace")
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    chunks.append(text)
                    t_last = time.monotonic()
                else:
                    # EOF on stdout
                    break
            elif p.poll() is not None:
                # Process exited; drain any remaining bytes
                try:
                    while True:
                        data = os.read(fd, 65536)
                        if not data:
                            break
                        text = data.decode("utf-8", errors="replace")
                        sys.stdout.write(text)
                        sys.stdout.flush()
                        chunks.append(text)
                except BlockingIOError:
                    pass
                break
        rc = p.wait(timeout=max(5.0, timeout - (time.monotonic() - t0)))
    except Exception:
        p.kill()
        p.wait()
        raise
    res = subprocess.CompletedProcess(cmd, rc, stdout="".join(chunks), stderr="")
    if check and rc != 0:
        raise RuntimeError(f"colab command failed ({rc}): {' '.join(args)}")
    return res


def check_status(config: Path = COLAB_CONFIG) -> None:
    run_colab("usage", timeout=60.0, config=config)
    run_colab("sessions", timeout=60.0, config=config)


def exec_with_retry(
    session: str,
    script_path: Path,
    remote_timeout: int = 90,
    local_timeout: float = 120.0,
    retries: int = 3,
    sentinel: str | None = None,
    stream: bool = False,
    restart_on_fail: bool = False,
    config: Path = COLAB_CONFIG,
) -> subprocess.CompletedProcess:
    """Run `colab exec` with retries so transient Colab WebSocket handshake stalls do not kill a GPU VM."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            res = run_colab(
                "exec", "-s", session, "-f", str(script_path),
                "--timeout", str(remote_timeout),
                timeout=local_timeout,
                stream=stream,
                config=config,
            )
            if sentinel is not None and sentinel not in res.stdout:
                raise RuntimeError(f"missing sentinel {sentinel!r} in exec output for {script_path.name}")
            return res
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            last_err = e
            C.log(f"  exec attempt {attempt}/{retries} failed for {script_path.name}: {e}")
            if attempt < retries:
                if restart_on_fail and attempt >= 2:
                    run_colab("restart-kernel", "-s", session, timeout=60.0, check=False, config=config)
                time.sleep(3 * attempt)
    raise RuntimeError(f"exec failed after {retries} attempts for {script_path.name}: {last_err}")


def allocate_session(
    session: str,
    gpu: str,
    high_mem: bool = False,
    fallback_gpu: str | None = None,
    retries: int = 2,
    config: Path = COLAB_CONFIG,
) -> str:
    """Allocate a Colab GPU session with retry on transient 503 Service Unavailable and optional fallback GPU."""
    extra = [g.strip() for g in (fallback_gpu or "").split(",") if g.strip()]
    gpu_order = [gpu] + [g for g in extra if g != gpu]
    last_err: Exception | None = None
    for g in gpu_order:
        for attempt in range(1, retries + 1):
            new_args = ["new", "-s", session, "--gpu", g]
            if high_mem:
                new_args.append("--high-mem")
            try:
                run_colab(*new_args, timeout=360.0, config=config)
                return g
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                C.log(f"  session allocation attempt {attempt}/{retries} for {g} failed: {e}")
                if attempt < retries:
                    time.sleep(20 * attempt)
    raise RuntimeError(f"failed to allocate Colab session {session} on {gpu_order}: {last_err}")


def run_remote_bg(
    session: str,
    job_name: str,
    cmd_list: list[str],
    pre_python: str = "",
    poll_sec: int = 45,
    max_seconds: float = 14400.0,
    max_idle_seconds: float = 1200.0,
    config: Path = COLAB_CONFIG,
) -> None:
    """Launch a long-running remote command detached so Colab's ~60-min WebSocket rotation never kills it."""
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    runner_path = f"/content/_bg_{job_name}.py"

    start_py = f"""
import os, subprocess, sys
{pre_python}
for p in ({log_path!r}, {rc_path!r}, {pid_path!r}):
    if os.path.exists(p):
        os.remove(p)
cmd = {cmd_list!r}
cmd[0] = sys.executable
runner = '''import os, subprocess, sys
cmd = ''' + repr(cmd) + '''
with open({log_path!r}, 'wb') as out:
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
    with open({pid_path!r}, 'w') as pf:
        pf.write(str(p.pid))
    rc = p.wait()
with open({rc_path!r}, 'w') as rf:
    rf.write(str(rc))
'''
with open({runner_path!r}, 'w') as f:
    f.write(runner)
subprocess.Popen([sys.executable, {runner_path!r}], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('BG_STARTED', flush=True)
"""
    sf = C.COLAB_DIR / f"_bgstart_{session}_{job_name}.py"
    sf.write_text(start_py)
    try:
        exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=config,
        )
    finally:
        if sf.exists():
            sf.unlink()

    t0 = time.monotonic()
    t_progress = t0
    offset = 0
    consecutive_poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"remote background job {job_name} exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"remote background job {job_name} produced no log output for {max_idle_seconds}s")

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk = ''
new_off = off
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    if sz > off:
        with open(log_p, 'rb') as f:
            f.seek(off)
            raw = f.read(min(sz - off, 512 * 1024))
        new_off = off + len(raw)
        chunk = raw.decode('utf-8', errors='replace')
done = os.path.exists(rc_p)
rc = int(open(rc_p).read().strip()) if done else None
alive = True
if not done and os.path.exists(pid_p):
    try:
        pid = int(open(pid_p).read().strip())
        os.kill(pid, 0)
    except Exception:
        import time as _t
        _t.sleep(1.0)
        done = os.path.exists(rc_p)
        rc = int(open(rc_p).read().strip()) if done else None
        alive = done
gpu_stat = ''
if not done and not chunk:
    try:
        gpu_stat = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
            text=True, timeout=5
        ).strip()
    except Exception:
        gpu_stat = ''
if chunk:
    print(chunk, end='', flush=True)
print('\\nBG_POLL:' + json.dumps({{'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}}), flush=True)
"""
        pf = C.COLAB_DIR / f"_bgpoll_{session}_{job_name}.py"
        pf.write_text(poll_py)
        try:
            res = exec_with_retry(
                session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                sentinel="BG_POLL:", restart_on_fail=False, config=config,
            )
            consecutive_poll_errs = 0
        except Exception as e:
            consecutive_poll_errs += 1
            C.log(f"  poll warning ({consecutive_poll_errs}/5) for {job_name}: {e}")
            if consecutive_poll_errs >= 5:
                raise RuntimeError(f"lost contact with remote job {job_name} after 5 consecutive poll failures: {e}")
            continue
        finally:
            if pf.exists():
                pf.unlink()

        import json
        meta = None
        for line in res.stdout.splitlines():
            if line.startswith("BG_POLL:"):
                meta = json.loads(line[len("BG_POLL:") :])
        if meta is None:
            continue
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            t_progress = time.monotonic()
        elif meta.get("gpu") and (time.monotonic() - t_progress) >= 90.0:
            C.log(f"  [{session}/{job_name}] heartbeat: alive={meta['alive']}, idle={int(time.monotonic() - t_progress)}s, gpu=({meta['gpu']})")
        if meta["done"]:
            if meta["rc"] != 0:
                raise RuntimeError(f"remote background job {job_name} exited with code {meta['rc']}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"remote background job {job_name} process died without writing rc")


def build_code_tarball(out_path: Path) -> Path:
    """Package minimal code tree needed on Colab (no build/, no data/, no legacy-pipeline/)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for bundle: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.rename(out_path)
    return out_path


def build_data_tarball(src_dir: Path, files: list[str], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.tmp")
    # Uncompressed tar (parquet/npy already compressed or fast to stream)
    with tarfile.open(tmp, "w") as tf:
        for name in files:
            p = src_dir / name
            if not p.exists():
                raise FileNotFoundError(f"missing data file for bundle: {p}")
            tf.add(p, arcname=name)
    tmp.rename(out_path)
    return out_path


def upload_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_mb: int = 20,
    retries: int = 3,
    config: Path = COLAB_CONFIG,
) -> None:
    """Upload any file reliably over Colab's Jupyter proxy by splitting files > `chunk_mb` MB into chunks + SHA-256 check."""
    local_path = Path(local_path)
    size = local_path.stat().st_size
    limit = chunk_mb * 1024 * 1024
    expected_sha = C.sha256_file(local_path)

    def _upload_one(src: Path, dst: str) -> None:
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                run_colab("upload", "-s", session, str(src), dst, timeout=300.0, config=config)
                return
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                C.log(f"  upload attempt {attempt}/{retries} failed for {dst}: {e}")
                if attempt < retries:
                    time.sleep(3 * attempt)
        raise RuntimeError(f"upload failed after {retries} attempts for {dst}: {last_err}")

    if size <= limit:
        _upload_one(local_path, remote_path)
        return

    n_chunks = (size + limit - 1) // limit
    C.log(f"Chunked upload {local_path.name} ({size / 1e6:.1f} MB) -> {remote_path} in {n_chunks} chunks of <={chunk_mb} MB...")
    remote_parts = []
    with open(local_path, "rb") as f:
        for idx in range(n_chunks):
            data = f.read(limit)
            tmp_local = C.COLAB_DIR / f"_up_{session}_{idx:03d}.part"
            tmp_remote = f"{remote_path}.part{idx:03d}"
            tmp_local.write_bytes(data)
            try:
                _upload_one(tmp_local, tmp_remote)
            finally:
                if tmp_local.exists():
                    tmp_local.unlink()
            remote_parts.append(tmp_remote)

    reassemble_py = f"""
import hashlib, os
parts = {remote_parts!r}
dst = {remote_path!r}
expected = {expected_sha!r}
os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)
def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
if os.path.exists(dst) and _sha(dst) == expected:
    got = expected
else:
    h = hashlib.sha256()
    tmp = dst + '.joining'
    with open(tmp, 'wb') as out:
        for p in parts:
            with open(p, 'rb') as inp:
                for buf in iter(lambda: inp.read(1 << 22), b''):
                    out.write(buf)
                    h.update(buf)
    got = h.hexdigest()
    assert got == expected, f'SHA-256 mismatch for {{dst}}: {{got}} != {{expected}}'
    os.replace(tmp, dst)
for p in parts:
    if os.path.exists(p):
        os.remove(p)
print(f'Verified {{dst}} ({{os.path.getsize(dst):,}} bytes, sha256={{got[:12]}}...)', flush=True)
"""
    sf = C.COLAB_DIR / f"_join_{session}.py"
    sf.write_text(reassemble_py)
    try:
        exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel=f"Verified {remote_path}", restart_on_fail=True, config=config,
        )
    finally:
        if sf.exists():
            sf.unlink()


def download_chunked(
    session: str,
    remote_path: str,
    local_path: Path,
    chunk_mb: int = 20,
    retries: int = 3,
    config: Path = COLAB_CONFIG,
) -> None:
    """Download a file reliably from Colab (splitting on remote if > `chunk_mb` MB + SHA-256 verification)."""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    limit = chunk_mb * 1024 * 1024

    def _download_one(src: str, dst: Path) -> None:
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                run_colab("download", "-s", session, src, str(dst), timeout=300.0, config=config)
                return
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                C.log(f"  download attempt {attempt}/{retries} failed for {src}: {e}")
                if attempt < retries:
                    time.sleep(3 * attempt)
        raise RuntimeError(f"download failed after {retries} attempts for {src}: {last_err}")

    # Inspect remote file size & SHA-256, splitting if > limit
    prep_py = f"""
import hashlib, json, os
src = {remote_path!r}
limit = {limit}
size = os.path.getsize(src)
h = hashlib.sha256()
parts = []
with open(src, 'rb') as f:
    if size <= limit:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    else:
        idx = 0
        while True:
            chunk = f.read(limit)
            if not chunk:
                break
            h.update(chunk)
            p = f'{{src}}.dlpart{{idx:03d}}'
            with open(p, 'wb') as pf:
                pf.write(chunk)
            parts.append(p)
            idx += 1
print('DL_META:' + json.dumps({{'size': size, 'sha256': h.hexdigest(), 'parts': parts}}), flush=True)
"""
    sf = C.COLAB_DIR / f"_dlprep_{session}.py"
    sf.write_text(prep_py)
    try:
        res = exec_with_retry(
            session, sf, remote_timeout=90, local_timeout=120.0, retries=3,
            sentinel="DL_META:", restart_on_fail=True, config=config,
        )
    finally:
        if sf.exists():
            sf.unlink()

    import json
    meta = None
    for line in res.stdout.splitlines():
        if line.startswith("DL_META:"):
            meta = json.loads(line[len("DL_META:") :])
    if meta is None:
        raise RuntimeError(f"failed to read remote metadata for {remote_path}")

    if not meta["parts"]:
        tmp_out = local_path.with_suffix(local_path.suffix + ".tmp")
        try:
            _download_one(remote_path, tmp_out)
            got = C.sha256_file(tmp_out)
            if got != meta["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch downloading {remote_path}: {got} != {meta['sha256']}")
            tmp_out.rename(local_path)
            return
        except Exception:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    else:
        tmp_out = local_path.with_suffix(local_path.suffix + ".tmp")
        with open(tmp_out, "wb") as out:
            for idx, rpart in enumerate(meta["parts"]):
                lpart = C.COLAB_DIR / f"_dl_{session}_{idx:03d}.part"
                try:
                    _download_one(rpart, lpart)
                    out.write(lpart.read_bytes())
                finally:
                    if lpart.exists():
                        lpart.unlink()
        got = C.sha256_file(tmp_out)
        if got != meta["sha256"]:
            tmp_out.unlink()
            raise RuntimeError(f"SHA-256 mismatch downloading {remote_path}: {got} != {meta['sha256']}")
        tmp_out.rename(local_path)
        clean_py = f"import os\nfor p in {meta['parts']!r}:\n    if os.path.exists(p): os.remove(p)\n"
        cf = C.COLAB_DIR / f"_dlclean_{session}.py"
        cf.write_text(clean_py)
        try:
            run_colab("exec", "-s", session, "-f", str(cf), "--timeout", "45", timeout=60.0, check=False, config=config)
        except subprocess.TimeoutExpired:
            C.log(f"  warning: remote cleanup timed out for {remote_path} (continuing)")
        finally:
            if cf.exists():
                cf.unlink()


def build_trial_table_tarball(table_dir: Path, out_path: Path, n_rows: int = 10000, seed: int = 0) -> Path:
    """Create a compact (~6 MB) stratified slice of the Stage 0 training table (incl. all >70 heavy-atom molecules)
    for the 50-step GPU timing & profiling trial so Stage 0 doesn't need to upload the full 417 MB training table."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = pd.read_parquet(table_dir / "spectra.parquet")
    peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
    peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
    offsets = np.load(table_dir / "offsets.npy")

    rng = np.random.default_rng(seed)
    tr_idx = np.flatnonzero((df["split"] == "train").to_numpy())
    va_idx = np.flatnonzero((df["split"] == "val").to_numpy())
    heavy_idx = tr_idx[df["heavy_atoms"].to_numpy()[tr_idx] > 70]
    rest_idx = tr_idx[df["heavy_atoms"].to_numpy()[tr_idx] <= 70]
    take_rest = min(max(0, n_rows - len(heavy_idx)), len(rest_idx))
    pick_tr = np.concatenate([heavy_idx, rng.choice(rest_idx, size=take_rest, replace=False)])
    pick_va = rng.choice(va_idx, size=min(200, len(va_idx)), replace=False)
    pick = np.sort(np.concatenate([pick_tr, pick_va]))

    sub_df = df.iloc[pick].reset_index(drop=True)
    mz_parts = [np.asarray(peaks_mz[offsets[i] : offsets[i + 1]], dtype=np.float64) for i in pick]
    it_parts = [np.asarray(peaks_it[offsets[i] : offsets[i + 1]], dtype=np.float32) for i in pick]
    sub_off = np.zeros(len(pick) + 1, dtype=np.int64)
    for j, arr in enumerate(mz_parts):
        sub_off[j + 1] = sub_off[j] + len(arr)

    tmp_dir = C.COLAB_DIR / "_trial_table_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        pq.write_table(pa.Table.from_pandas(sub_df, preserve_index=False), tmp_dir / "spectra.parquet", compression="zstd")
        np.save(tmp_dir / "peaks_mz.npy", np.concatenate(mz_parts))
        np.save(tmp_dir / "peaks_it.npy", np.concatenate(it_parts))
        np.save(tmp_dir / "offsets.npy", sub_off)
        return build_data_tarball(tmp_dir, ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"], out_path)
    finally:
        import shutil
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


STREAM_HELPER = """
def _stream_cmd(cmd):
    import subprocess, sys
    print('>>> ' + ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f'command exited with code {rc}: {cmd}')
"""


def ensure_remote_env(session: str, config: Path, retries: int = 3) -> None:
    """Install minimal missing packages on Colab (rdkit, numba, pyarrow) and unpack code."""
    setup_py = STREAM_HELPER + r"""
import importlib, os, sys, tarfile
os.makedirs('/content/work', exist_ok=True)
with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/work')
need = []
for mod, pkg in [('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')]:
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    print('Installing:', need, flush=True)
    _stream_cmd([
        sys.executable, '-m', 'pip', 'install',
        '--no-cache-dir', '--disable-pip-version-check', '--progress-bar', 'off',
        '--timeout', '60', '--retries', '3', *need,
    ])
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', flush=True)
"""
    script_file = C.COLAB_DIR / f"_setup_{session}.py"
    script_file.write_text(setup_py)
    last_err: Exception | None = None
    try:
        for attempt in range(1, retries + 1):
            try:
                res = run_colab(
                    "exec", "-s", session, "-f", str(script_file),
                    "--timeout", "180", timeout=360.0, idle_timeout=180.0, stream=True, config=config,
                )
                if "PyTorch:" not in res.stdout:
                    raise RuntimeError("remote environment setup failed (missing PyTorch sentinel)")
                return
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                C.log(f"ensure_remote_env attempt {attempt}/{retries} failed: {e}")
                if attempt < retries:
                    run_colab("restart-kernel", "-s", session, timeout=60.0, check=False, config=config)
                    time.sleep(5)
        raise RuntimeError(f"ensure_remote_env failed after {retries} attempts: {last_err}")
    finally:
        if script_file.exists():
            script_file.unlink()


def cmd_plan(args) -> None:
    """Dry run: verify colab status, build minimal code bundle, report exact upload sizes without allocating any VM."""
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_code_tarball(C.COLAB_DIR / "code.tar.gz")
    C.log(f"Code bundle: {code_tar} ({code_tar.stat().st_size / 1e6:.2f} MB)")
    for label, p in (
        ("glacier_msg.ckpt", C.GLACIER_CKPT),
        ("table/spectra.parquet", C.TABLE_DIR / "spectra.parquet"),
        ("table/peaks_mz.npy", C.TABLE_DIR / "peaks_mz.npy"),
        ("table/peaks_it.npy", C.TABLE_DIR / "peaks_it.npy"),
        ("table/offsets.npy", C.TABLE_DIR / "offsets.npy"),
        ("gate/sim_manifest.parquet", C.GATE_DIR / "sim_manifest.parquet"),
        ("gate/spectra_mh.parquet", C.GATE_DIR / "spectra_mh.parquet"),
        ("gate/rivals_index.parquet", C.GATE_DIR / "rivals_index.parquet"),
        ("gate/molecules.parquet", C.GATE_DIR / "molecules.parquet"),
    ):
        if p.exists():
            C.log(f"  upload candidate {label:32s}: {p.stat().st_size / 1e6:8.2f} MB")
        else:
            C.log(f"  upload candidate {label:32s}: (not yet built)")
    check_status(COLAB_CONFIG)


def cmd_stage0(args) -> None:
    """Run Stage 0 timing trial + ~900k baseline gate simulations on one Colab GPU session, download outputs, stop VM."""
    session = args.session
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_trial = C.STAGE0_DIR / "trial"
    out_base = C.STAGE0_DIR / "baseline"
    out_trial.mkdir(parents=True, exist_ok=True)
    out_base.mkdir(parents=True, exist_ok=True)

    with lock(C.STAGE0_DIR):
        code_tar = build_code_tarball(C.COLAB_DIR / "code.tar.gz")
        gate_files = [
            "molecules.parquet", "spectra_mh.parquet", "spectra_proxy.parquet",
            "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet",
        ]
        gate_tar = build_data_tarball(C.GATE_DIR, gate_files, C.COLAB_DIR / "gate_bundle.tar")
        # Compact 10,000-row stratified trial slice (~6 MB, keeping all >70 heavy-atom molecules) for the 50-step profiling trial
        table_tar = build_trial_table_tarball(C.TABLE_DIR, C.COLAB_DIR / "trial_table_bundle.tar", n_rows=10000)

        started = False
        scratch_files: list[Path] = []
        try:
            check_status(COLAB_CONFIG)
            allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=COLAB_CONFIG)
            started = True

            upload_chunked(session, code_tar, "/content/code.tar.gz", config=COLAB_CONFIG)
            ensure_remote_env(session, COLAB_CONFIG)
            upload_chunked(session, C.GLACIER_CKPT, "/content/glacier_msg.ckpt", config=COLAB_CONFIG)
            upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=COLAB_CONFIG)
            upload_chunked(session, table_tar, "/content/table_bundle.tar", config=COLAB_CONFIG)

            # 1. Unpack & run Stage 0 GPU training timing & profiling trial (streamed to IOPub), download profile.json immediately!
            trial_script = STREAM_HELPER + f"""
import os, sys, tarfile
for src, dst in [('/content/gate_bundle.tar', '/content/gate'), ('/content/table_bundle.tar', '/content/table')]:
    os.makedirs(dst, exist_ok=True)
    with tarfile.open(src, 'r') as tf:
        tf.extractall(dst)
os.makedirs('/content/out_trial', exist_ok=True)
os.makedirs('/content/out_base', exist_ok=True)
_stream_cmd([
    sys.executable, '-I', '/content/work/pipeline/results/simulator_timstof/scripts/train.py',
    '--name', 'trial', '--table', '/content/table', '--out-root', '/content/out_trial',
    '--release-ckpt', '/content/glacier_msg.ckpt',
    '--batch', '{args.train_batch}', '--workers', '{args.workers}',
    '--device', 'cuda', '--profile', '--profile-warmup', '10', '--profile-steps', '40',
])
print('STAGE0_TRIAL_DONE', flush=True)
"""
            sf_trial = C.COLAB_DIR / f"_run_{session}_trial.py"
            sf_trial.write_text(trial_script)
            scratch_files.append(sf_trial)
            res_trial = run_colab("exec", "-s", session, "-f", str(sf_trial), "--timeout", "1800", timeout=2400.0, stream=True)
            if "STAGE0_TRIAL_DONE" not in res_trial.stdout:
                raise RuntimeError("Stage 0 profiling trial failed on Colab (missing STAGE0_TRIAL_DONE sentinel)")
            download_chunked(session, "/content/out_trial/trial/profile.json", out_trial / "profile.json", config=COLAB_CONFIG)

            # 2. Stage 0 baseline gate simulations + Step 4 fixed-fragment diagnostics (streamed to IOPub!)
            sim_script = STREAM_HELPER + f"""
import sys
_stream_cmd([
    sys.executable, '-I', '/content/work/pipeline/results/simulator_timstof/scripts/simulate_gpu.py',
    'simulate', '--ckpt', '/content/glacier_msg.ckpt', '--mode', 'baseline',
    '--gate', '/content/gate', '--out', '/content/out_base',
    '--device', 'cuda', '--batch', '{args.sim_batch}', '--workers', '{args.workers}',
    '--score-workers', '{args.score_workers}', '--stage0-diagnostics',
])
print('STAGE0_SIM_DONE', flush=True)
"""
            sf_sim = C.COLAB_DIR / f"_run_{session}_sim.py"
            sf_sim.write_text(sim_script)
            scratch_files.append(sf_sim)
            res_sim = run_colab("exec", "-s", session, "-f", str(sf_sim), "--timeout", "1800", timeout=14400.0, stream=True)
            if "STAGE0_SIM_DONE" not in res_sim.stdout:
                raise RuntimeError("Stage 0 baseline simulations failed on Colab (missing STAGE0_SIM_DONE sentinel)")

            # Download compact outputs BEFORE stopping VM!
            for fname in ("scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json"):
                download_chunked(session, f"/content/out_base/{fname}", out_base / fname, config=COLAB_CONFIG)
        finally:
            if started:
                try:
                    run_colab("stop", "-s", session, timeout=180.0, check=False, config=COLAB_CONFIG)
                finally:
                    check_status(COLAB_CONFIG)
            for tmp_p in (gate_tar, table_tar, *scratch_files):
                if tmp_p.exists():
                    tmp_p.unlink()


def cmd_stage1_train(args) -> None:
    """Train one Stage 1 arm on Colab GPU with incremental checkpoint & log download after each validation block."""
    session = args.session or f"sim-s1-{args.name}"
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    run_local = C.STAGE1_DIR / args.name
    run_local.mkdir(parents=True, exist_ok=True)

    with lock(run_local):
        code_tar = build_code_tarball(C.COLAB_DIR / "code.tar.gz")
        table_files = ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"]
        table_tar = build_data_tarball(C.TABLE_DIR, table_files, C.COLAB_DIR / "table_bundle.tar")

        started = False
        scratch_files: list[Path] = []
        try:
            check_status(COLAB_CONFIG)
            allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=COLAB_CONFIG)
            started = True

            upload_chunked(session, code_tar, "/content/code.tar.gz", config=COLAB_CONFIG)
            ensure_remote_env(session, COLAB_CONFIG)
            upload_chunked(session, C.GLACIER_CKPT, "/content/glacier_msg.ckpt", config=COLAB_CONFIG)
            upload_chunked(session, table_tar, "/content/table_bundle.tar", config=COLAB_CONFIG)

            # Unpack training table once
            unpack_py = (
                f"import os, tarfile\n"
                f"os.makedirs('/content/table', exist_ok=True)\n"
                f"os.makedirs('/content/runs/{args.name}', exist_ok=True)\n"
                f"tarfile.open('/content/table_bundle.tar').extractall('/content/table')\n"
                f"print('UNPACKED', flush=True)\n"
            )
            uf = C.COLAB_DIR / f"_unpack_{session}.py"
            uf.write_text(unpack_py)
            scratch_files.append(uf)
            exec_with_retry(
                session, uf, remote_timeout=180, local_timeout=210.0, retries=3,
                sentinel="UNPACKED", restart_on_fail=True, config=COLAB_CONFIG,
            )

            losses_args = ["--losses", *args.losses] if args.losses else []
            extra_flags = []
            if args.own_encoder:
                extra_flags.append("--own-encoder")
            if args.cut_precursor:
                extra_flags.append("--cut-precursor")

            sync_every = args.sync_every if args.sync_every > 0 else args.steps
            chunk_targets = list(range(sync_every, args.steps + 1, sync_every))
            if not chunk_targets or chunk_targets[-1] != args.steps:
                chunk_targets.append(args.steps)

            resumed_from_local = False
            if args.resume_local and (run_local / "train_state.pt").exists():
                import torch
                st = torch.load(run_local / "train_state.pt", map_location="cpu", weights_only=False)
                resume_step = int(st["step"])
                C.log(f"Resuming {args.name} from local step {resume_step} (best_val={float(st['best_val_metric']):.6f})...")
                for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt"):
                    lp = run_local / fname
                    if lp.exists():
                        upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=COLAB_CONFIG)
                chunk_targets = [t for t in chunk_targets if t > resume_step]
                resumed_from_local = True
                if not chunk_targets:
                    C.log(f"{args.name} already completed step {resume_step} >= {args.steps}; nothing to train.")
                    return

            for idx, target_step in enumerate(chunk_targets):
                resume_flags = ["--resume", f"/content/runs/{args.name}"] if (idx > 0 or resumed_from_local) else []
                cmd_list = [
                    "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/train.py",
                    "--name", args.name, "--table", "/content/table", "--out-root", "/content/runs",
                    "--release-ckpt", "/content/glacier_msg.ckpt",
                    "--steps", str(args.steps), "--stop-step", str(target_step), "--batch", str(args.batch),
                    "--lr", str(args.lr), "--encoder-lr", str(args.encoder_lr), "--gate-lr", str(args.gate_lr),
                    "--weight-decay", str(args.weight_decay), "--warmup", str(args.warmup),
                    "--timstof-share", str(args.timstof_share), "--cho-weight", str(args.cho_weight),
                    "--np-weight", str(args.np_weight), "--workers", str(args.workers),
                    "--eval-every", str(args.eval_every), "--device", "cuda", "--seed", str(args.seed),
                    *losses_args, *extra_flags, *resume_flags,
                ]
                run_remote_bg(
                    session, f"s1_{args.name}_{target_step}", cmd_list,
                    poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=COLAB_CONFIG,
                )
                # Sync best/last checkpoints, optimizer state, and full validation log back to this box
                for fname in ("best.pt", "last.pt", "train_state.pt", "log.jsonl", "config.json"):
                    download_chunked(session, f"/content/runs/{args.name}/{fname}", run_local / fname, config=COLAB_CONFIG)
                C.log(f"Synced {args.name} through step {target_step} (best.pt, last.pt, train_state.pt, log.jsonl).")
        finally:
            if started:
                try:
                    run_colab("stop", "-s", session, timeout=180.0, check=False, config=COLAB_CONFIG)
                finally:
                    check_status(COLAB_CONFIG)
            for tmp_p in (table_tar, *scratch_files):
                if tmp_p.exists():
                    tmp_p.unlink()


def cmd_stage2_train(args) -> None:
    """Train a Stage 2 joint fragment+intensity model on Colab GPU with detached execution, periodic syncs, and automatic VM recovery."""
    session = args.session or f"sim-s2-{args.name}"
    cfg = session_config(session)
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    run_local = C.BUILD / "stage2" / args.name
    run_local.mkdir(parents=True, exist_ok=True)

    with lock(run_local):
        code_tar = build_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
        table_files = ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"]
        table_tar = build_data_tarball(C.TABLE_DIR, table_files, C.COLAB_DIR / f"table_{session}.tar")
        init_ckpt = Path(args.init).resolve()
        labels_pq = Path(args.labels).resolve()
        if not init_ckpt.exists():
            raise FileNotFoundError(f"missing --init checkpoint: {init_ckpt}")
        if not labels_pq.exists():
            raise FileNotFoundError(f"missing --labels parquet: {labels_pq}")

        sync_every = args.sync_every if args.sync_every > 0 else args.steps
        all_targets = list(range(sync_every, args.steps + 1, sync_every))
        if not all_targets or all_targets[-1] != args.steps:
            all_targets.append(args.steps)

        try:
            for vm_attempt in range(1, args.max_vm_retries + 2):
                # Determine remaining steps from local train_state.pt (supports both --resume-local and automatic VM recovery)
                resumed_from_local = False
                chunk_targets = list(all_targets)
                if (args.resume_local or vm_attempt > 1) and (run_local / "train_state.pt").exists():
                    import torch
                    st = torch.load(run_local / "train_state.pt", map_location="cpu", weights_only=False)
                    resume_step = int(st["step"])
                    chunk_targets = [t for t in all_targets if t > resume_step]
                    resumed_from_local = True
                    C.log(
                        f"Stage 2 {args.name} (VM attempt {vm_attempt}): resuming from local step {resume_step} "
                        f"(best_bal={float(st.get('best_balanced', float('nan'))):.6f}, remaining={chunk_targets})"
                    )
                    if not chunk_targets:
                        C.log(f"Stage 2 {args.name} already completed step {resume_step} >= {args.steps}.")
                        return

                started = False
                scratch_files: list[Path] = []
                should_retry = False
                reuse_live = bool(getattr(args, "reuse_session", False)) and vm_attempt == 1 and cfg.exists()
                try:
                    check_status(cfg)
                    if reuse_live:
                        C.log(f"Reusing live Colab session {session} (hot-patching code.tar.gz and resuming without re-uploading 417 MB table)...")
                        started = True
                        kill_py = (
                            "import os, signal, subprocess, time\n"
                            "subprocess.run(['pkill', '-f', 'stage2_train.py'], check=False)\n"
                            "subprocess.run(['pkill', '-f', '_bg_s2_'], check=False)\n"
                            "time.sleep(2.0)\n"
                            "print('KILLED_OLD_BG', flush=True)\n"
                        )
                        kf = C.COLAB_DIR / f"_killbg_{session}.py"
                        kf.write_text(kill_py)
                        scratch_files.append(kf)
                        exec_with_retry(
                            session, kf, remote_timeout=60, local_timeout=90.0, retries=3,
                            sentinel="KILLED_OLD_BG", restart_on_fail=False, config=cfg,
                        )
                        upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                        patch_py = (
                            "import tarfile\n"
                            "with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:\n"
                            "    tf.extractall('/content/work')\n"
                            "print('CODE_PATCHED', flush=True)\n"
                        )
                        pf = C.COLAB_DIR / f"_patch_{session}.py"
                        pf.write_text(patch_py)
                        scratch_files.append(pf)
                        exec_with_retry(
                            session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                            sentinel="CODE_PATCHED", restart_on_fail=False, config=cfg,
                        )
                        if resumed_from_local:
                            # Ensure local synced state is present on remote (keeps any newer remote step if ahead)
                            chk_py = (
                                f"import os, torch\n"
                                f"p = '/content/runs/{args.name}/train_state.pt'\n"
                                f"st = int(torch.load(p, map_location='cpu', weights_only=False)['step']) if os.path.exists(p) else -1\n"
                                f"print('REMOTE_STEP:' + str(st), flush=True)\n"
                            )
                            cf = C.COLAB_DIR / f"_rstep_{session}.py"
                            cf.write_text(chk_py)
                            scratch_files.append(cf)
                            res_st = exec_with_retry(
                                session, cf, remote_timeout=60, local_timeout=90.0, retries=3,
                                sentinel="REMOTE_STEP:", restart_on_fail=False, config=cfg,
                            )
                            rstep = -1
                            for ln in res_st.stdout.splitlines():
                                if ln.startswith("REMOTE_STEP:"):
                                    rstep = int(ln.split(":", 1)[1].strip())
                            C.log(f"Remote session {session} already at step {rstep} (local synced={resume_step}).")
                            if rstep > resume_step:
                                chunk_targets = [t for t in all_targets if t > rstep]
                            elif rstep < resume_step:
                                for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt", "best_overall.pt"):
                                    lp = run_local / fname
                                    if lp.exists():
                                        upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=cfg)
                    else:
                        allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
                        started = True

                        upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                        ensure_remote_env(session, cfg)
                        upload_chunked(session, init_ckpt, "/content/init_teacher.pt", config=cfg)
                        upload_chunked(session, labels_pq, "/content/stage2_labels.parquet", config=cfg)
                        upload_chunked(session, table_tar, "/content/table_bundle.tar", config=cfg)

                        unpack_py = (
                            f"import os, tarfile\n"
                            f"os.makedirs('/content/table', exist_ok=True)\n"
                            f"os.makedirs('/content/runs/{args.name}', exist_ok=True)\n"
                            f"tarfile.open('/content/table_bundle.tar').extractall('/content/table')\n"
                            f"print('UNPACKED', flush=True)\n"
                        )
                        uf = C.COLAB_DIR / f"_unpack_{session}.py"
                        uf.write_text(unpack_py)
                        scratch_files.append(uf)
                        exec_with_retry(
                            session, uf, remote_timeout=180, local_timeout=210.0, retries=3,
                            sentinel="UNPACKED", restart_on_fail=True, config=cfg,
                        )

                        if resumed_from_local:
                            for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt", "best_overall.pt"):
                                lp = run_local / fname
                                if lp.exists():
                                    upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=cfg)

                    extra_flags = []
                    if args.cut_precursor:
                        extra_flags.append("--cut-precursor")
                    if args.freeze_frag_encoder:
                        extra_flags.append("--freeze-frag-encoder")
                    if args.no_mol_union:
                        extra_flags.append("--no-mol-union")

                    for idx, target_step in enumerate(chunk_targets):
                        resume_flags = ["--resume", f"/content/runs/{args.name}"] if (idx > 0 or resumed_from_local) else []
                        cmd_list = [
                            "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/stage2_train.py",
                            "--name", args.name,
                            "--table", "/content/table",
                            "--labels", "/content/stage2_labels.parquet",
                            "--out-root", "/content/runs",
                            "--init", "/content/init_teacher.pt",
                            "--teacher-ckpt", "/content/init_teacher.pt",
                            "--steps", str(args.steps),
                            "--stop-step", str(target_step),
                            "--batch", str(args.batch),
                            "--frag-enc-lr", str(args.frag_enc_lr),
                            "--frag-dec-lr", str(args.frag_dec_lr),
                            "--inten-enc-lr", str(args.inten_enc_lr),
                            "--inten-dec-lr", str(args.inten_dec_lr),
                            "--gate-lr", str(args.gate_lr),
                            "--frag-weight", str(args.frag_weight),
                            "--distill-weight", str(args.distill_weight),
                            "--weight-decay", str(args.weight_decay),
                            "--warmup", str(args.warmup),
                            "--timstof-share", str(args.timstof_share),
                            "--cho-weight", str(args.cho_weight),
                            "--large-weight", str(args.large_weight),
                            "--np-weight", str(args.np_weight),
                            "--workers", str(args.workers),
                            "--eval-every", str(args.eval_every),
                            "--device", "cuda",
                            "--seed", str(args.seed),
                            *extra_flags, *resume_flags,
                        ]
                        run_remote_bg(
                            session, f"s2_{args.name}_{target_step}", cmd_list,
                            poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=cfg,
                        )
                        for fname in ("best.pt", "best_overall.pt", "last.pt", "train_state.pt", "log.jsonl", "config.json"):
                            download_chunked(session, f"/content/runs/{args.name}/{fname}", run_local / fname, config=cfg)
                        C.log(f"Synced Stage 2 {args.name} through step {target_step}.")
                    return
                except Exception as e:
                    C.log(f"Stage 2 {args.name} VM attempt {vm_attempt}/{args.max_vm_retries + 1} failed: {e}")
                    if vm_attempt > args.max_vm_retries:
                        raise
                    should_retry = True
                finally:
                    if started:
                        try:
                            run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                        finally:
                            check_status(cfg)
                    for tmp_p in scratch_files:
                        if tmp_p.exists():
                            tmp_p.unlink()
                if should_retry:
                    C.log("Stopped broken VM; automatically recovering on a fresh Colab VM in 20s...")
                    time.sleep(20)
        finally:
            for tmp_p in (code_tar, table_tar):
                if tmp_p.exists():
                    tmp_p.unlink()


def cmd_eval_sharded(args) -> None:
    """Parallel multi-VM formula-sharded Gate evaluation with per-shard resumability, intra-GPU workers, and automatic merge."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import json

    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt).resolve()
    ckpt_sha = C.sha256_file(ckpt_path)
    num_shards = int(args.num_shards)

    with lock(out_dir):
        code_tar = build_code_tarball(C.COLAB_DIR / f"code_eval_{args.name}.tar.gz")
        gate_files = [
            "molecules.parquet", "spectra_mh.parquet", "spectra_proxy.parquet",
            "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet",
        ]
        gate_tar = build_data_tarball(C.GATE_DIR, gate_files, C.COLAB_DIR / f"gate_eval_{args.name}.tar")

        shard_dirs = [out_dir / f"shard_{k}" for k in range(num_shards)]

        def _shard_complete(k: int) -> bool:
            rp = shard_dirs[k] / "sim_record.json"
            if not rp.exists():
                return False
            try:
                r = json.loads(rp.read_text())
                return (
                    r.get("checkpoint_sha256") == ckpt_sha
                    and int(r.get("shard_id", -1)) == k
                    and int(r.get("num_shards", -1)) == num_shards
                    and all((shard_dirs[k] / f).exists() for f in (
                        "scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet",
                        "parity_gpu.parquet", "answer_sims.parquet",
                    ))
                )
            except Exception:
                return False

        def _run_one_shard(k: int) -> None:
            if _shard_complete(k):
                C.log(f"Shard {k}/{num_shards} already complete on disk (matching SHA-256); skipping.")
                return
            sdir = shard_dirs[k]
            sdir.mkdir(parents=True, exist_ok=True)
            session = f"sim-ev-{args.name[:12]}-s{k}"
            cfg = session_config(session)
            for attempt in range(1, 3):
                started = False
                try:
                    allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
                    started = True
                    upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                    ensure_remote_env(session, cfg)
                    upload_chunked(session, ckpt_path, "/content/candidate.pt", config=cfg)
                    upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=cfg)
                    pre_py = (
                        "import os, tarfile\n"
                        "os.makedirs('/content/gate', exist_ok=True)\n"
                        "tarfile.open('/content/gate_bundle.tar').extractall('/content/gate')\n"
                        "os.makedirs('/content/out_eval', exist_ok=True)\n"
                    )
                    eval_cmd = [
                        "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/simulate_gpu.py",
                        "simulate", "--ckpt", "/content/candidate.pt", "--mode", "candidate",
                        "--gate", "/content/gate", "--out", "/content/out_eval",
                        "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                        "--score-workers", str(args.score_workers),
                        "--gpu-procs", str(args.gpu_procs),
                        "--shard-id", str(k), "--num-shards", str(num_shards),
                    ]
                    run_remote_bg(
                        session, f"ev_{args.name}_s{k}", eval_cmd, pre_python=pre_py,
                        poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=cfg,
                    )
                    for fname in (
                        "scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet",
                        "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json",
                    ):
                        download_chunked(session, f"/content/out_eval/{fname}", sdir / fname, config=cfg)
                    C.log(f"Shard {k}/{num_shards} finished and downloaded to {sdir}.")
                    return
                except Exception as e:
                    C.log(f"Shard {k}/{num_shards} attempt {attempt}/2 failed: {e}")
                    if attempt >= 2:
                        raise
                    time.sleep(20)
                finally:
                    if started:
                        try:
                            run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                        finally:
                            check_status(cfg)

        try:
            check_status(COLAB_CONFIG)
            max_par = max(1, min(int(args.max_parallel), num_shards))
            C.log(f"Launching {num_shards}-shard parallel Gate evaluation for {args.name} (max_parallel={max_par}, gpu_procs={args.gpu_procs})...")
            with ThreadPoolExecutor(max_workers=max_par) as ex:
                futs = {ex.submit(_run_one_shard, k): k for k in range(num_shards)}
                for fut in as_completed(futs):
                    k = futs[fut]
                    fut.result()  # re-raise any shard failure
            check_status(COLAB_CONFIG)
        finally:
            for tmp_p in (code_tar, gate_tar):
                if tmp_p.exists():
                    tmp_p.unlink()

    # Merge all completed shards locally AFTER releasing out_dir lock (merge-shards acquires lock(out_dir) itself)
    merge_cmd = [
        sys.executable, "-I", str(Path(__file__).resolve().parent / "simulate_gpu.py"),
        "merge-shards", "--shards", *[str(d) for d in shard_dirs], "--out", str(out_dir),
    ]
    C.log(f"Merging {num_shards} shards locally...")
    res = subprocess.run(merge_cmd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.rstrip(), flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"merge-shards failed ({res.returncode}): {res.stderr}")


def cmd_stage1_eval(args) -> None:
    """Run candidate gate simulations on Colab GPU for a trained Stage 1 checkpoint, download scores, stop VM."""
    session = args.session or f"sim-eval-{args.name}"
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        code_tar = build_code_tarball(C.COLAB_DIR / "code.tar.gz")
        gate_files = [
            "molecules.parquet", "spectra_mh.parquet", "spectra_proxy.parquet",
            "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet",
        ]
        gate_tar = build_data_tarball(C.GATE_DIR, gate_files, C.COLAB_DIR / "gate_bundle.tar")

        started = False
        scratch_files: list[Path] = []
        try:
            check_status(COLAB_CONFIG)
            allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=COLAB_CONFIG)
            started = True

            upload_chunked(session, code_tar, "/content/code.tar.gz", config=COLAB_CONFIG)
            ensure_remote_env(session, COLAB_CONFIG)
            upload_chunked(session, Path(args.ckpt), "/content/candidate.pt", config=COLAB_CONFIG)
            upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=COLAB_CONFIG)

            pre_py = (
                "import os, tarfile\n"
                "os.makedirs('/content/gate', exist_ok=True)\n"
                "tarfile.open('/content/gate_bundle.tar').extractall('/content/gate')\n"
                "os.makedirs('/content/out_eval', exist_ok=True)\n"
            )
            eval_cmd = [
                "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/simulate_gpu.py",
                "simulate", "--ckpt", "/content/candidate.pt", "--mode", "candidate",
                "--gate", "/content/gate", "--out", "/content/out_eval",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers),
            ]
            run_remote_bg(
                session, f"eval_{args.name}", eval_cmd, pre_python=pre_py,
                poll_sec=45, max_seconds=14400.0, max_idle_seconds=1200.0, config=COLAB_CONFIG,
            )

            for fname in ("scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json"):
                download_chunked(session, f"/content/out_eval/{fname}", out_dir / fname, config=COLAB_CONFIG)
        finally:
            if started:
                try:
                    run_colab("stop", "-s", session, timeout=180.0, check=False, config=COLAB_CONFIG)
                finally:
                    check_status(COLAB_CONFIG)
            for tmp_p in (gate_tar, *scratch_files):
                if tmp_p.exists():
                    tmp_p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")

    s0 = sub.add_parser("stage0")
    s0.add_argument("--session", default="sim-stage0")
    s0.add_argument("--gpu", default="L4")
    s0.add_argument("--fallback-gpu", default=None)
    s0.add_argument("--high-mem", action="store_true")
    s0.add_argument("--train-batch", type=int, default=32)
    s0.add_argument("--sim-batch", type=int, default=64)
    s0.add_argument("--workers", type=int, default=4)
    s0.add_argument("--score-workers", type=int, default=8)

    s1 = sub.add_parser("stage1-train")
    s1.add_argument("--name", required=True)
    s1.add_argument("--session", default=None)
    s1.add_argument("--gpu", default="L4")
    s1.add_argument("--fallback-gpu", default=None)
    s1.add_argument("--high-mem", action="store_true")
    s1.add_argument("--losses", nargs="*", default=[])
    s1.add_argument("--own-encoder", action="store_true")
    s1.add_argument("--cut-precursor", action="store_true")
    s1.add_argument("--steps", type=int, default=15000)
    s1.add_argument("--batch", type=int, default=32)
    s1.add_argument("--lr", type=float, default=1e-4)
    s1.add_argument("--encoder-lr", type=float, default=3e-5)
    s1.add_argument("--gate-lr", type=float, default=5e-2)
    s1.add_argument("--weight-decay", type=float, default=1e-4)
    s1.add_argument("--warmup", type=int, default=500)
    s1.add_argument("--timstof-share", type=float, default=0.35)
    s1.add_argument("--cho-weight", type=float, default=4.0)
    s1.add_argument("--np-weight", type=float, default=1.5)
    s1.add_argument("--eval-every", type=int, default=1000)
    s1.add_argument("--sync-every", type=int, default=15000, help="steps between remote->local checkpoint syncs (0 = end only)")
    s1.add_argument("--workers", type=int, default=4)
    s1.add_argument("--seed", type=int, default=0)
    s1.add_argument("--resume-local", action="store_true", help="resume from local train_state.pt/last.pt in build/simulator_timstof/stage1/<name>/")

    e1 = sub.add_parser("stage1-eval")
    e1.add_argument("--name", required=True)
    e1.add_argument("--ckpt", required=True)
    e1.add_argument("--out", required=True)
    e1.add_argument("--session", default=None)
    e1.add_argument("--gpu", default="L4")
    e1.add_argument("--fallback-gpu", default=None)
    e1.add_argument("--high-mem", action="store_true")
    e1.add_argument("--sim-batch", type=int, default=64)
    e1.add_argument("--workers", type=int, default=4)
    e1.add_argument("--score-workers", type=int, default=8)

    s2 = sub.add_parser("stage2-train")
    s2.add_argument("--name", required=True)
    s2.add_argument("--init", required=True)
    s2.add_argument("--labels", default=str(C.BUILD / "stage2" / "labels" / "labels.parquet"))
    s2.add_argument("--session", default=None)
    s2.add_argument("--gpu", default="L4")
    s2.add_argument("--fallback-gpu", default="A100,T4")
    s2.add_argument("--high-mem", action="store_true")
    s2.add_argument("--cut-precursor", action="store_true")
    s2.add_argument("--freeze-frag-encoder", action="store_true")
    s2.add_argument("--no-mol-union", action="store_true")
    s2.add_argument("--steps", type=int, default=20000)
    s2.add_argument("--batch", type=int, default=32)
    s2.add_argument("--frag-enc-lr", type=float, default=1e-5)
    s2.add_argument("--frag-dec-lr", type=float, default=3e-5)
    s2.add_argument("--inten-enc-lr", type=float, default=1e-5)
    s2.add_argument("--inten-dec-lr", type=float, default=3e-5)
    s2.add_argument("--gate-lr", type=float, default=2e-3)
    s2.add_argument("--frag-weight", type=float, default=0.1)
    s2.add_argument("--distill-weight", type=float, default=0.25)
    s2.add_argument("--weight-decay", type=float, default=1e-4)
    s2.add_argument("--warmup", type=int, default=500)
    s2.add_argument("--timstof-share", type=float, default=0.35)
    s2.add_argument("--cho-weight", type=float, default=5.0)
    s2.add_argument("--large-weight", type=float, default=2.0)
    s2.add_argument("--np-weight", type=float, default=1.5)
    s2.add_argument("--eval-every", type=int, default=1000)
    s2.add_argument("--sync-every", type=int, default=5000)
    s2.add_argument("--max-vm-retries", type=int, default=2)
    s2.add_argument("--workers", type=int, default=4)
    s2.add_argument("--seed", type=int, default=0)
    s2.add_argument("--resume-local", action="store_true")
    s2.add_argument("--reuse-session", action="store_true", help="hot-patch code and resume on an already-live Colab session without re-uploading data")

    es = sub.add_parser("eval-sharded")
    es.add_argument("--name", required=True)
    es.add_argument("--ckpt", required=True)
    es.add_argument("--out", required=True)
    es.add_argument("--num-shards", type=int, default=3)
    es.add_argument("--max-parallel", type=int, default=3)
    es.add_argument("--gpu", default="L4")
    es.add_argument("--fallback-gpu", default="A100,T4")
    es.add_argument("--high-mem", action="store_true")
    es.add_argument("--sim-batch", type=int, default=64)
    es.add_argument("--workers", type=int, default=4)
    es.add_argument("--score-workers", type=int, default=8)
    es.add_argument("--gpu-procs", type=int, default=2)

    args = ap.parse_args()
    {
        "plan": cmd_plan,
        "stage0": cmd_stage0,
        "stage1-train": cmd_stage1_train,
        "stage1-eval": cmd_stage1_eval,
        "stage2-train": cmd_stage2_train,
        "eval-sharded": cmd_eval_sharded,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
