"""A process-tree memory watchdog for a local run (rankers/casmidiag/memory_watchdog.py copied for branch rankers-gate, with
a second limit on the watched tree alone, `--tree-limit-gb`, so that a job meant to stay light is stopped before it
becomes a heavy one; AGENTS.md "Memory on the laptop").

Waits for the pid file, then every `--interval` seconds (a sleep, never a busy loop) sums the resident set of the
watched process's tree and of every python process on the machine, counts the tree's python processes, and appends a
line to the log. If the python total exceeds `--limit-gb`, or the tree holds more than `--max-python` python processes,
it kills the tree (TERM, then KILL after 10 s) and exits 2. Exits 0 when the watched process is gone. ps only; no psutil.

    .venv/bin/python -I rankers/poolprior/memory_watchdog.py --pid-file build/kaggle/dry_run_pid \
        --log build/kaggle/dry_run_memory.log --limit-gb 24 --max-python 8 --interval 20
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def snapshot() -> list[tuple[int, int, int, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3:
            continue
        pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        rows.append((pid, ppid, rss, parts[3] if len(parts) > 3 else ""))
    return rows


def tree_of(rows, root: int) -> set[int]:
    children = {}
    for pid, ppid, _, _ in rows:
        children.setdefault(ppid, []).append(pid)
    seen, stack = set(), [root]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(children.get(p, []))
    return seen


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_tree(rows, root: int, log) -> None:
    pids = sorted(tree_of(rows, root), reverse=True)
    for sig, name in ((signal.SIGTERM, "TERM"), (signal.SIGKILL, "KILL")):
        for p in pids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        log(f"sent {name} to {len(pids)} processes of the tree")
        time.sleep(10)
        if not any(alive(p) for p in pids):
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--limit-gb", type=float, default=24.0)
    ap.add_argument("--tree-limit-gb", type=float, default=None, help="also kill the tree when its own resident set exceeds this")
    ap.add_argument("--max-python", type=int, default=8)
    ap.add_argument("--interval", type=float, default=20.0)
    ap.add_argument("--wait-pid-file", type=float, default=600.0, help="seconds to wait for the pid file")
    a = ap.parse_args()
    logf = open(a.log, "a")

    def log(msg: str) -> None:
        logf.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\t{msg}\n")
        logf.flush()

    pid_file = Path(a.pid_file)
    waited = 0.0
    while not pid_file.exists() or not pid_file.read_text().strip():
        time.sleep(5)
        waited += 5
        if waited > a.wait_pid_file:
            log("no pid file; giving up")
            return 1
    root = int(pid_file.read_text().strip())
    log(f"watching pid {root}: limit {a.limit_gb} GB of python resident set (the tree: {a.tree_limit_gb}), at most {a.max_python} python processes in the tree, every {a.interval:.0f} s")
    peak_tree = peak_python = 0.0
    while alive(root):
        rows = snapshot()
        tree = tree_of(rows, root)
        tree_rss = sum(r[2] for r in rows if r[0] in tree) / 1048576
        py_rows = [r for r in rows if "python" in r[3].lower()]
        py_rss = sum(r[2] for r in py_rows) / 1048576
        py_in_tree = sum(1 for r in py_rows if r[0] in tree)
        peak_tree, peak_python = max(peak_tree, tree_rss), max(peak_python, py_rss)
        biggest = max((r for r in rows if r[0] in tree), key=lambda r: r[2], default=None)
        log(f"tree {tree_rss:.2f} GB ({len(tree)} procs, {py_in_tree} python); all python {py_rss:.2f} GB; "
            f"biggest {biggest[2] / 1048576:.2f} GB pid {biggest[0]}" if biggest else f"tree gone")
        if py_rss > a.limit_gb or py_in_tree > a.max_python or (a.tree_limit_gb is not None and tree_rss > a.tree_limit_gb):
            log(f"LIMIT: python {py_rss:.2f} GB (limit {a.limit_gb}), tree {tree_rss:.2f} GB (limit {a.tree_limit_gb}), "
                f"python in tree {py_in_tree} (max {a.max_python}); killing the tree")
            kill_tree(rows, root, log)
            log(f"peak tree {peak_tree:.2f} GB, peak python {peak_python:.2f} GB; exit 2")
            return 2
        time.sleep(a.interval)
    log(f"watched process gone; peak tree {peak_tree:.2f} GB, peak python {peak_python:.2f} GB; exit 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
