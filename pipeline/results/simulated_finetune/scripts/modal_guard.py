"""Launch the experiment's training runs on Modal and keep their cost under the limit.

The user's limits: 20 dollars in all for the simulated-spectra experiment (12 November 2026), and 20 dollars in all
for the isomer experiment (`--experiment isomers`, 12 November 2026, pipeline/docs/isomer-synthetic-data.md); above
its limit, every app of the experiment stops. Each experiment has its own app name, ledger and limit.

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/modal_guard.py launch --name sim50 --overrides '{...}' [--smoke]
  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/modal_guard.py --experiment isomers launch --name isoA --overrides '{...}'
  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/modal_guard.py status
  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/modal_guard.py watch      # until no run is left; stops them at the limit
  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/modal_guard.py stop       # stop every app of the experiment now

Three bounds, each enough on its own:

1. Every training function has a hard time limit (TIMEOUT_S) and a small reservation, so two full runs cannot cost
   more than 2 x TIMEOUT_S x RATE, about 16.3 dollars, whatever happens.
2. `launch` refuses a run whose worst case (its time limit at RATE) would take the experiment over the limit.
3. `watch` reads the spend twice a minute, as the larger of Modal's own billing report for the experiment's apps and
   an estimate from the clock (each launched run's seconds at RATE, an upper bound: the price of the dearer A100), and
   stops every app of the experiment when it reaches STOP_AT.

A run is launched from the training working copy (/home/dean/mass-spec-simulated: the archive's trainer at 2879d1e with
the simulated-spectra change) with `modal run --detach`, as a process of its own, so neither this session nor the
launching shell has to stay alive. Its app is named APP, which is how the billing report and `stop` find it. The
ledger (build/simulated_finetune/modal/ledger.json) holds what was launched and when.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORKCOPY = Path("/home/dean/mass-spec-simulated")
MODAL = str(Path(sys.executable).parent / "modal")  # beside the interpreter, so a worktree without its own .venv finds it
STATE = ROOT / "build" / "simulated_finetune" / "modal"
LEDGER = STATE / "ledger.json"
APP = "mass-spec-ranker-simulated"
LIMIT, STOP_AT = 20.0, 18.5  # dollars: the user's limit; where `watch` stops everything
TIMEOUT_S, SMOKE_TIMEOUT_S, CPU, MEMORY_MB = 9360, 1200, 8, 32 * 1024
# Modal's prices on 12 November 2026 (modal.com/pricing): A100 80 GB 0.000694 $/s (the 40 GB card is 0.000583),
# 0.0000131 $/s per core, 0.00000222 $/s per GiB
RATE = 0.000694 + CPU * 0.0000131 + (MEMORY_MB / 1024) * 0.00000222  # dollars per second of a training function
# the experiments: their state directory, app name, limit, stop point and memory reservation. The isomer runs load
# twice as many simulated molecules, so they reserve 48 GiB
EXPERIMENTS = {"simulated": {"state": STATE, "app": APP, "limit": LIMIT, "stop_at": STOP_AT, "memory_mb": MEMORY_MB},
               "isomers": {"state": ROOT / "build" / "isomer_finetune" / "modal", "app": "mass-spec-ranker-isomers", "limit": 20.0, "stop_at": 18.5,
                           "memory_mb": 48 * 1024}}


def configure(name: str) -> None:
    """Point the module's settings at one experiment."""
    global STATE, LEDGER, APP, LIMIT, STOP_AT, MEMORY_MB, RATE
    e = EXPERIMENTS[name]
    STATE, APP, LIMIT, STOP_AT, MEMORY_MB = e["state"], e["app"], e["limit"], e["stop_at"], e["memory_mb"]
    LEDGER = STATE / "ledger.json"
    RATE = 0.000694 + CPU * 0.0000131 + (MEMORY_MB / 1024) * 0.00000222


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "guard.log", "a") as f:
        f.write(line + "\n")


def modal(*args: str, timeout: int = 120) -> str:
    return subprocess.run([MODAL, *args], capture_output=True, text=True, timeout=timeout).stdout


def ledger() -> list[dict]:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else []


def save_ledger(rows: list[dict]) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(rows, indent=1) + "\n")


def apps() -> list[dict]:
    """The experiment's apps as Modal lists them: id, state, with the keys lower-cased."""
    try:
        rows = json.loads(modal("app", "list", "--json") or "[]")
    except Exception:  # noqa: BLE001
        return []
    out = []
    for r in rows:
        r = {str(k).lower().replace(" ", "_"): v for k, v in r.items()}
        if r.get("description") == APP or r.get("name") == APP:
            out.append({"id": r.get("app_id") or r.get("id"), "state": str(r.get("state", "")), "created": r.get("created_at"), "stopped": r.get("stopped_at")})
    return out


def running(a: dict) -> bool:
    return "stopped" not in a["state"].lower() and not a.get("stopped")


def billed() -> float | None:
    """Modal's own figure for the experiment's apps since the first launch's day (it lags by up to an hour)."""
    rows = ledger()
    if not rows:
        return 0.0
    start = time.strftime("%Y-%m-%d", time.gmtime(min(r["started"] for r in rows)))
    try:
        rep = json.loads(modal("billing", "report", "--start", start, "--resolution", "h", "--json") or "[]")
    except Exception:  # noqa: BLE001
        return None
    return float(sum(float(r["cost"]) for r in rep if r.get("description") == APP))


def run_cost(r: dict, now: float, to_limit: bool = False) -> float:
    """One run's cost: Modal's final bill when `reconcile` recorded it, else its seconds at RATE (until it was seen
    finished, or until now; or, with `to_limit`, until its time limit when it has not finished)."""
    if r.get("billed_final") is not None:
        return float(r["billed_final"])
    if r.get("ended"):
        return (r["ended"] - r["started"]) * RATE
    return r["timeout_s"] * RATE if to_limit else (min(now, r["started"] + r["timeout_s"]) - r["started"]) * RATE


def estimate(now: float | None = None) -> float:
    """The clock's upper bound: every launched run's cost by run_cost, the unfinished ones until now."""
    now = now or time.time()
    return float(sum(run_cost(r, now) for r in ledger()))


def worst_case() -> float:
    """What the launched runs can cost at most: the finished ones as recorded, the others to their time limits."""
    return float(sum(run_cost(r, time.time(), to_limit=True) for r in ledger()))


def cmd_reconcile(args, quiet: bool = False) -> None:
    """Record Modal's bill for every finished run whose last hour the billing report already covers (the report lags by
    up to an hour; an hour is reported once it is complete), so the estimates use the bill instead of the clock."""
    rows = ledger()
    start = time.strftime("%Y-%m-%d", time.gmtime(min(r["started"] for r in rows)))
    rep = json.loads(modal("billing", "report", "--start", start, "--resolution", "h", "--json") or "[]")
    for r in rows:
        if not r.get("ended") or r.get("billed_final") is not None or not r.get("app_id"):
            continue
        mine = [x for x in rep if x.get("object_id") == r["app_id"]]
        end_hour = time.strftime("%Y-%m-%dT%H:00:00", time.gmtime(r["ended"]))
        if any(x["interval_start"] >= end_hour for x in mine):
            r["billed_final"] = round(sum(float(x["cost"]) for x in mine), 4)
            log(f"reconciled {r['name']}: billed {r['billed_final']:.2f} dollars (the clock said {(r['ended'] - r['started']) * RATE:.2f})")
        elif not quiet:
            log(f"{r['name']}: the bill does not cover its last hour ({end_hour} UTC) yet")
    save_ledger(rows)


def refresh() -> list[dict]:
    """Mark the ledger's runs whose app is no longer running as ended (once), and return Modal's list."""
    listed = apps()
    live = {a["id"] for a in listed if running(a)}
    rows, changed = ledger(), False
    for r in rows:
        if not r.get("ended") and r.get("app_id") and r["app_id"] not in live and time.time() - r["started"] > 90:
            r["ended"], changed = time.time(), True
    if changed:
        save_ledger(rows)
    return listed


def stop_all(why: str) -> None:
    for a in apps():
        if running(a):
            log(f"stopping {a['id']} ({why})")
            modal("app", "stop", "--yes", a["id"])
    refresh()


def cmd_launch(args) -> None:
    refresh()
    timeout = SMOKE_TIMEOUT_S if args.smoke else (args.timeout or TIMEOUT_S)
    after = worst_case() + timeout * RATE
    if after > LIMIT:
        raise SystemExit(f"refused: this run's worst case would bring the experiment to {after:.2f} dollars, over the limit of {LIMIT:.0f}")
    overrides = json.loads(args.overrides)
    overrides.setdefault("run_name", args.name)
    STATE.mkdir(parents=True, exist_ok=True)
    out = STATE / f"{args.name}.log"
    env = {**os.environ, "RANKER_APP": APP, "RANKER_TIMEOUT_S": str(timeout), "RANKER_CPU": str(CPU), "RANKER_MEMORY_MB": str(MEMORY_MB)}
    cmd = [MODAL, "run", "--detach", "ranker/modal_app.py", "--preset", args.preset, "--overrides", json.dumps(overrides)] + (["--smoke"] if args.smoke else [])
    with open(out, "w") as f:
        p = subprocess.Popen(cmd, cwd=WORKCOPY, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    started, app_id = time.time(), None
    for _ in range(90):  # the app's id appears in the client's first lines
        time.sleep(2)
        m = re.search(r"ap-[A-Za-z0-9]+", out.read_text())
        if m:
            app_id = m.group(0)
            break
        if p.poll() is not None:
            break
    rows = ledger()
    rows.append({"name": args.name, "preset": args.preset, "smoke": bool(args.smoke), "overrides": overrides, "started": started, "timeout_s": timeout,
                 "app_id": app_id, "pid": p.pid, "log": str(out), "rate_per_hour": round(RATE * 3600, 3)})
    save_ledger(rows)
    log(f"launched {args.name}{' (smoke)' if args.smoke else ''}: app {app_id}, time limit {timeout} s, worst case {timeout * RATE:.2f} dollars; "
        f"the experiment's worst case is now {worst_case():.2f} of {LIMIT:.0f}")
    if app_id is None:
        log(f"WARNING: no app id found in {out}; check it")


def status() -> dict:
    listed = refresh()
    b, e = billed(), estimate()
    doc = {"billed": None if b is None else round(b, 2), "estimate_upper_bound": round(e, 2), "worst_case": round(worst_case(), 2), "limit": LIMIT, "stop_at": STOP_AT,
           "running": [a["id"] for a in listed if running(a)],
           "runs": [{"name": r["name"], "smoke": r["smoke"], "app": r.get("app_id"), "minutes": round(((r.get("ended") or time.time()) - r["started"]) / 60, 1),
                     "ended": bool(r.get("ended"))} for r in ledger()]}
    return doc


def cmd_status(args) -> None:
    print(json.dumps(status(), indent=1))


def cmd_watch(args) -> None:
    log(f"watching: stop at {STOP_AT:.2f} dollars (limit {LIMIT:.0f}); rate {RATE * 3600:.2f} dollars per hour per run")
    last = 0.0
    while True:
        s = status()
        spend = max(s["billed"] or 0.0, s["estimate_upper_bound"])
        if spend >= STOP_AT:
            stop_all(f"spend {spend:.2f} dollars reached {STOP_AT:.2f}")
            log(f"STOPPED EVERYTHING: billed {s['billed']}, clock estimate {s['estimate_upper_bound']:.2f}")
            return
        if time.time() - last >= 600:
            try:
                cmd_reconcile(None, quiet=True)  # finished runs' final bills replace their clock estimates as they arrive
            except Exception as e:  # noqa: BLE001
                log(f"reconcile failed: {e}")
            log(f"billed {s['billed']}, clock estimate {s['estimate_upper_bound']:.2f}, worst case {s['worst_case']:.2f}; running: {s['running']}")
            last = time.time()
        # a detached app can linger after its function returned (the client waits for its last logs): stop it then
        for r in ledger():
            if not r.get("ended") and r.get("app_id") in s["running"] and Path(r["log"]).exists() and "App completed" in Path(r["log"]).read_text():
                log(f"{r['name']} has completed: stopping its app {r['app_id']}")
                modal("app", "stop", "--yes", r["app_id"])
        if not s["running"] and all(r["ended"] for r in s["runs"]):
            log(f"no run left: billed {s['billed']}, clock estimate {s['estimate_upper_bound']:.2f}")
            return
        time.sleep(30)


def cmd_stop(args) -> None:
    stop_all("asked")
    print(json.dumps(status(), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="simulated")
    sub = ap.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--name", required=True)
    la.add_argument("--preset", default="E2")
    la.add_argument("--overrides", default="{}")
    la.add_argument("--smoke", action="store_true")
    la.add_argument("--timeout", type=int, default=None, help=f"the function's time limit in seconds (default {TIMEOUT_S})")
    for name in ("status", "watch", "stop", "reconcile"):
        sub.add_parser(name)
    args = ap.parse_args()
    configure(args.experiment)
    {"launch": cmd_launch, "status": cmd_status, "watch": cmd_watch, "stop": cmd_stop, "reconcile": cmd_reconcile}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
