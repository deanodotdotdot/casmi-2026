"""One Kaggle operator at a time (rankers/README.md): the agents share one kernel (mass-spec-submit), one code dataset
(mass-spec-code) and the build/kaggle directory that deploy/kaggle.py writes, so everything from `build-code` to
`record` runs under this lock. The lock is a directory in the shared build/ (mkdir is atomic), with its holder's note.

  .venv/bin/python -I rankers/kaggle_lock.py acquire --owner ranker-mist --purpose "S5 + mist, one submission"
  .venv/bin/python -I rankers/kaggle_lock.py wait --owner ranker-mist --purpose "..." [--timeout-hours 12]
  .venv/bin/python -I rankers/kaggle_lock.py status
  .venv/bin/python -I rankers/kaggle_lock.py release --owner ranker-mist

`acquire` exits 1 when another owner holds the lock; `wait` polls every minute until it can take it. Never remove a
lock you do not hold: if a holder looks dead (its note is many hours old and nothing is running), say so in your report
and leave it."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "build" / "rankers" / "kaggle.lock"


def holder() -> dict | None:
    note = LOCK / "holder.json"
    if not LOCK.exists():
        return None
    try:
        return json.loads(note.read_text())
    except (OSError, json.JSONDecodeError):
        return {"owner": "?", "note": "the lock exists without a readable holder.json"}


def acquire(owner: str, purpose: str) -> bool:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        LOCK.mkdir()
    except FileExistsError:
        h = holder() or {}
        if h.get("owner") == owner:
            print(f"already held by {owner} since {h.get('acquired')}")
            return True
        print(f"held by {h.get('owner')} since {h.get('acquired')}: {h.get('purpose')}")
        return False
    (LOCK / "holder.json").write_text(json.dumps({"owner": owner, "purpose": purpose, "pid": os.getppid(), "cwd": os.getcwd(),
                                                  "acquired": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=1) + "\n")
    print(f"acquired by {owner}")
    return True


def release(owner: str) -> bool:
    h = holder()
    if h is None:
        print("not held")
        return True
    if h.get("owner") != owner:
        print(f"held by {h.get('owner')}, not {owner}: not released", file=sys.stderr)
        return False
    (LOCK / "holder.json").unlink(missing_ok=True)
    LOCK.rmdir()
    print(f"released by {owner}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("acquire", "wait", "release"):
        p = sub.add_parser(name)
        p.add_argument("--owner", required=True)
        if name != "release":
            p.add_argument("--purpose", default="")
        if name == "wait":
            p.add_argument("--timeout-hours", type=float, default=12.0)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "status":
        print(json.dumps(holder(), indent=1) if holder() else "free")
    elif a.cmd == "acquire":
        sys.exit(0 if acquire(a.owner, a.purpose) else 1)
    elif a.cmd == "release":
        sys.exit(0 if release(a.owner) else 1)
    else:
        t0 = time.time()
        while not acquire(a.owner, a.purpose):
            if time.time() - t0 > a.timeout_hours * 3600:
                sys.exit(1)
            time.sleep(60)


if __name__ == "__main__":
    main()
