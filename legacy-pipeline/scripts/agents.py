"""Start, list and stop coding agents on lab worktrees, each pinned to its own share of the CPUs.

  .venv/bin/python scripts/agents.py start NAME --agent claude --cpus 8 --prompt task.md [-- AGENT ARGS...]
  .venv/bin/python scripts/agents.py list
  .venv/bin/python scripts/agents.py stop NAME

`start` needs the worktree that `lab new NAME ...` created (branch lab/NAME). It runs the agent in a tmux session
`agent-NAME` inside that worktree under `taskset`, so every default that counts CPUs (`--processes`, GLACIER's
workers, torch threads) uses the agent's share instead of the whole machine. `--cpus N` takes the N lowest CPUs that
no live agent holds; `--cpus 0-7,16-23` names them. The prompt file is appended to a short preamble naming the
worktree, the assignment and the policy. Arguments after `--` go to the agent unchanged (for an unattended agent,
e.g. `-- --dangerously-skip-permissions` for claude or `-- --dangerously-bypass-approvals-and-sandbox` for codex).
The session's output is appended to `build/lab/agent.log` in the worktree and the launch to `build/lab/agent.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS = {"claude": "claude", "codex": "codex"}
PREAMBLE = """You are an independent agent in the lab worktree {worktree} (assignment {name}: build/lab/assignment.json).
Read POLICY.md and docs/agents/independent.md first. You are pinned to {count} CPUs ({cpus}); the scripts' defaults
already use exactly those, so do not pass smaller process or thread counts. Your task follows.

"""


def run(*cmd: str, check: bool = True) -> str:
    return subprocess.run(cmd, check=check, capture_output=True, text=True).stdout


def worktrees() -> dict[str, Path]:
    """lab NAME -> worktree path, from `git worktree list` (branches lab/NAME)."""
    out, path = {}, None
    for line in run("git", "-C", str(ROOT), "worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            path = Path(line.split(" ", 1)[1])
        elif line.startswith("branch refs/heads/lab/") and path is not None:
            out[line.rsplit("/", 1)[1]] = path
    return out


def live_sessions() -> set[str]:
    return set(run("tmux", "list-sessions", "-F", "#{session_name}", check=False).split())


def parse_cpus(spec: str) -> list[int]:
    cpus = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus += range(int(lo), int(hi or lo) + 1)
    return sorted(set(cpus))


def held() -> dict[str, list[int]]:
    """CPUs of the agents whose tmux session is still alive."""
    live, out = live_sessions(), {}
    for name, path in worktrees().items():
        rec = path / "build/lab/agent.json"
        if rec.exists() and f"agent-{name}" in live:
            out[name] = json.loads(rec.read_text())["cpus"]
    return out


def start(a) -> None:
    trees = worktrees()
    if a.name not in trees:
        sys.exit(f"no worktree for lab/{a.name}: create it with `lab new {a.name} ...` first")
    session = f"agent-{a.name}"
    if session in live_sessions():
        sys.exit(f"{session} is already running")
    usable = sorted(os.sched_getaffinity(0))
    taken = {c for cpus in held().values() for c in cpus}
    if a.cpus.isdigit():
        free = [c for c in usable if c not in taken]
        if len(free) < int(a.cpus):
            sys.exit(f"{a.cpus} CPUs asked, {len(free)} not held by a live agent: {held()}")
        cpus = free[:int(a.cpus)]
    else:
        cpus = parse_cpus(a.cpus)
    worktree = trees[a.name]
    prompt = PREAMBLE.format(worktree=worktree, name=a.name, count=len(cpus), cpus=",".join(map(str, cpus))) + Path(a.prompt).read_text()
    (worktree / "build/lab").mkdir(parents=True, exist_ok=True)
    spec = ",".join(map(str, cpus))
    threads = str(len(cpus))
    env = {"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}
    command = (["env"] + [f"{k}={v}" for k, v in env.items()] + ["taskset", "-c", spec, AGENTS[a.agent]] + a.agent_args + [prompt])
    run("tmux", "new-session", "-d", "-s", session, "-c", str(worktree), shlex.join(command))
    run("tmux", "pipe-pane", "-o", "-t", session, f"cat >> {shlex.quote(str(worktree / 'build/lab/agent.log'))}")
    (worktree / "build/lab/agent.json").write_text(json.dumps(
        {"name": a.name, "agent": a.agent, "cpus": cpus, "args": a.agent_args, "prompt": str(Path(a.prompt).resolve()),
         "session": session, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    print(f"{session}: {a.agent} in {worktree} on CPUs {spec}; attach with `tmux attach -t {session}`")


def list_agents(_a) -> None:
    live = live_sessions()
    for name, path in sorted(worktrees().items()):
        rec = path / "build/lab/agent.json"
        if rec.exists():
            r = json.loads(rec.read_text())
            state = "running" if r["session"] in live else "stopped"
            print(f"{name:24s} {r['agent']:7s} {state:8s} cpus {','.join(map(str, r['cpus']))}  {path}")


def stop(a) -> None:
    session = f"agent-{a.name}"
    if session not in live_sessions():
        sys.exit(f"{session} is not running")
    run("tmux", "kill-session", "-t", session)
    print(f"stopped {session}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("start")
    s.add_argument("name")
    s.add_argument("--agent", choices=sorted(AGENTS), required=True)
    s.add_argument("--cpus", required=True, help="a count (the lowest free CPUs) or a list such as 0-7,16-23")
    s.add_argument("--prompt", required=True, help="a file with the task")
    s.add_argument("agent_args", nargs=argparse.REMAINDER, help="after --: passed to the agent")
    sub.add_parser("list")
    t = sub.add_parser("stop")
    t.add_argument("name")
    a = ap.parse_args()
    if a.command == "start":
        a.agent_args = a.agent_args[1:] if a.agent_args[:1] == ["--"] else a.agent_args
    {"start": start, "list": list_agents, "stop": stop}[a.command](a)


if __name__ == "__main__":
    main()
