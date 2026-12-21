#!/usr/bin/env python3
"""Lightweight, zero-dependency multi-agent swarm coordination & live status CLI.

Stores live coordination state OUTSIDE the repository and OUTSIDE `main/build/` (default:
`<parent-of-main>/mass-spec-swarm/`, overridable via `MASS_SPEC_SWARM_DIR`), so worktrees never
write into the main checkout's `build/` and never create git merge conflicts on status files.

Version-controlled failed-experiment lessons are read from `pipeline/docs/graveyard.jsonl`.

Usage:
  .venv/bin/python scripts/swarm_status.py                     # live overview + box health
  .venv/bin/python scripts/swarm_status.py --track track1      # compact track context card
  .venv/bin/python scripts/swarm_status.py claim --branch NAME --track track1 --hypothesis "..." --owns "a.py,b.py"
  .venv/bin/python scripts/swarm_status.py heartbeat --branch NAME --status running --note "dev04 eval"
  .venv/bin/python scripts/swarm_status.py release --branch NAME --status merged
  .venv/bin/python scripts/swarm_status.py log-run --branch NAME --track track1 --verdict KEEP --summary "NP04 +0.006"
  .venv/bin/python scripts/swarm_status.py worktree-audit      # read-only: which worktrees are safe to remove
  .venv/bin/python scripts/swarm_status.py cpu-budget [--json] # recommended per-worker CPU core budget
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import posixpath
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_TRACKS = ("track1", "track2", "track3", "infra", "research", "other")
VALID_STATUSES = ("running", "review", "blocked", "idle")
VALID_RELEASE_STATUSES = ("done", "merged", "abandoned")
VALID_VERDICTS = ("KEEP", "DROP", "INCONCLUSIVE", "ERROR")
STALE_HEARTBEAT_SECONDS = 2 * 3600

CHAMPION_SUMMARY = (
    "Unified Reach v2 on order stack (0.491 public, sub 59258970, profile wave_d_s4_t1a_v2_t1c_reach_v2; "
    "cube baseline 0.486 wave_d_s4_t1a) | Targets: 0.512 public / 0.527 gold / 0.569 #1"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not slug:
        raise ValueError(f"invalid branch/name: {name!r}")
    return slug


def resolve_main_repo(cwd: Path | None = None) -> Path:
    start = Path(cwd) if cwd is not None else Path(__file__).resolve().parent.parent
    try:
        common = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(start), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        p = Path(common)
        return p.parent if p.name == ".git" else p
    except Exception:
        return Path(__file__).resolve().parent.parent


def resolve_swarm_dir(main_repo: Path) -> Path:
    override = os.environ.get("MASS_SPEC_SWARM_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (main_repo.parent / "mass-spec-swarm").resolve()


def _lock_path(swarm_dir: Path) -> Path:
    swarm_dir.mkdir(parents=True, exist_ok=True)
    return swarm_dir / ".swarm.lock"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _pid_alive(pid: int | None, host: str | None) -> bool | None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if host and host != socket.gethostname():
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _load_claims(swarm_dir: Path) -> list[dict[str, Any]]:
    cdir = swarm_dir / "claims"
    if not cdir.is_dir():
        return []
    claims: list[dict[str, Any]] = []
    now = time.time()
    for p in sorted(cdir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        hb_ts = _parse_utc(rec.get("heartbeat_utc") or rec.get("started_utc"))
        age_s = (now - hb_ts) if hb_ts is not None else None
        alive = _pid_alive(rec.get("pid"), rec.get("host"))
        stale = bool((alive is False) or (age_s is not None and age_s > STALE_HEARTBEAT_SECONDS))
        rec["_file"] = str(p)
        rec["_age_s"] = age_s
        rec["_pid_alive"] = alive
        rec["_stale"] = stale
        claims.append(rec)
    return claims


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _normalize_owns(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    cleaned: list[str] = []
    for x in items:
        s = str(x).strip().replace("\\", "/")
        if not s:
            continue
        norm = posixpath.normpath(s).strip("/")
        if norm and norm != "." and norm not in cleaned:
            cleaned.append(norm)
    return cleaned


def _paths_overlap(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def find_ownership_overlaps(branch: str, owns: list[str], existing: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    overlaps: list[tuple[str, str, str]] = []
    if not owns:
        return overlaps
    for rec in existing:
        other = str(rec.get("branch", ""))
        if not other or other == branch or rec.get("_stale"):
            continue
        for mine in owns:
            for theirs in _normalize_owns(rec.get("owns")):
                if _paths_overlap(mine, theirs):
                    overlaps.append((other, mine, theirs))
    return overlaps


def _box_health(main_repo: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(main_repo.parent)
    free_gb = round(usage.free / (1024**3), 1)
    total_gb = round(usage.total / (1024**3), 1)
    used_pct = round(100.0 * (usage.total - usage.free) / usage.total, 1) if usage.total else 0.0
    mem_avail_gb = None
    swap_free_gb = None
    swap_total_gb = None
    swap_used_gb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        kv = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    kv[parts[0][:-1]] = int(parts[1])
                except ValueError:
                    pass
        if "MemAvailable" in kv:
            mem_avail_gb = round(kv["MemAvailable"] / (1024**2), 1)
        if "SwapFree" in kv:
            swap_free_gb = round(kv["SwapFree"] / (1024**2), 2)
        if "SwapTotal" in kv:
            swap_total_gb = round(kv["SwapTotal"] / (1024**2), 2)
        if "SwapTotal" in kv and "SwapFree" in kv:
            swap_used_gb = round(max(0, kv["SwapTotal"] - kv["SwapFree"]) / (1024**2), 2)
    try:
        load1 = round(os.getloadavg()[0], 2)
    except OSError:
        load1 = None
    try:
        wt_out = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(main_repo), "worktree", "list", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        n_worktrees = sum(1 for ln in wt_out.splitlines() if ln.startswith("worktree "))
    except Exception:
        n_worktrees = None
    return {
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
        "disk_used_pct": used_pct,
        "mem_avail_gb": mem_avail_gb,
        "swap_free_gb": swap_free_gb,
        "swap_total_gb": swap_total_gb,
        "swap_used_gb": swap_used_gb,
        "load_1m": load1,
        "n_worktrees": n_worktrees,
    }


def _read_claim_dict(claim_file: Path) -> dict[str, Any]:
    rec = json.loads(claim_file.read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        raise ValueError(f"claim file is not a JSON object: {claim_file}")
    return rec


def cmd_claim(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    try:
        slug = _safe_slug(args.branch)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    owns = _normalize_owns(args.owns)
    claim_file = swarm_dir / "claims" / f"{slug}.json"
    now = _utc_now()
    rec = {
        "branch": args.branch,
        "track": args.track,
        "hypothesis": args.hypothesis.strip(),
        "owns": owns,
        "worktree": args.worktree or "",
        "colab_session": args.colab_session or "",
        "status": args.status,
        # Only store a PID when explicitly supplied for a long-lived worker process;
        # short-lived CLI/shell PIDs would immediately look dead and mark the claim stale.
        "pid": args.pid,
        "host": socket.gethostname(),
        "started_utc": now,
        "heartbeat_utc": now,
        "note": args.note or "",
    }
    with _lock_path(swarm_dir).open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        existing = _load_claims(swarm_dir)
        if claim_file.exists():
            cur_match = next((c for c in existing if Path(str(c.get("_file", ""))) == claim_file), None)
            if (
                cur_match is not None
                and str(cur_match.get("branch", "")) != args.branch
                and not cur_match.get("_stale")
            ):
                print(
                    f"ERROR: claim slug collision: {claim_file} belongs to active branch "
                    f"{cur_match.get('branch')!r} (refusing to overwrite for {args.branch!r})",
                    file=sys.stderr,
                )
                return 2
            if not args.force:
                print(f"ERROR: active claim already exists for branch {args.branch!r}: {claim_file} (use --force to overwrite)", file=sys.stderr)
                return 2
        overlaps = find_ownership_overlaps(args.branch, owns, existing)
        _atomic_write_json(claim_file, rec)
    print(f"claimed {args.branch} ({args.track}) -> {claim_file}")
    for other, mine, theirs in overlaps:
        print(f"WARNING: ownership overlap with active branch {other!r}: {mine!r} <-> {theirs!r}", file=sys.stderr)
    return 0


def cmd_heartbeat(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    try:
        slug = _safe_slug(args.branch)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    claim_file = swarm_dir / "claims" / f"{slug}.json"
    overlaps: list[tuple[str, str, str]] = []
    with _lock_path(swarm_dir).open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if not claim_file.is_file():
            print(f"ERROR: no active claim for branch {args.branch!r}: {claim_file}", file=sys.stderr)
            return 2
        try:
            rec = _read_claim_dict(claim_file)
        except Exception as exc:
            print(f"ERROR: corrupt claim file {claim_file}: {exc}", file=sys.stderr)
            return 2
        rec["heartbeat_utc"] = _utc_now()
        if args.status:
            rec["status"] = args.status
        if args.note is not None:
            rec["note"] = args.note
        if args.colab_session is not None:
            rec["colab_session"] = args.colab_session
        if args.owns is not None:
            new_owns = _normalize_owns(args.owns)
            rec["owns"] = new_owns
            overlaps = find_ownership_overlaps(args.branch, new_owns, _load_claims(swarm_dir))
        if args.pid is not None:
            rec["pid"] = args.pid
        elif _pid_alive(rec.get("pid"), rec.get("host")) is False:
            # Clear dead legacy PID so an explicit fresh heartbeat un-stales the claim.
            rec["pid"] = None
        rec["host"] = socket.gethostname()
        _atomic_write_json(claim_file, rec)
    print(f"heartbeat {args.branch}: status={rec.get('status', '?')} at {rec['heartbeat_utc']}")
    for other, mine, theirs in overlaps:
        print(f"WARNING: ownership overlap with active branch {other!r}: {mine!r} <-> {theirs!r}", file=sys.stderr)
    return 0


def cmd_release(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    try:
        slug = _safe_slug(args.branch)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    claim_file = swarm_dir / "claims" / f"{slug}.json"
    archive_dir = swarm_dir / "claims_archive"
    now = _utc_now()
    with _lock_path(swarm_dir).open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if not claim_file.is_file():
            print(f"no active claim for {args.branch} (already released)")
            return 0
        try:
            rec = _read_claim_dict(claim_file)
        except Exception as exc:
            print(f"ERROR: corrupt claim file {claim_file}: {exc}", file=sys.stderr)
            return 2
        rec["status"] = args.status
        rec["released_utc"] = now
        if args.note:
            rec["note"] = args.note
        stamp = now.replace(":", "").replace("-", "")
        dest = archive_dir / f"{slug}_{stamp}.json"
        _atomic_write_json(dest, rec)
        claim_file.unlink()
    print(f"released {args.branch} ({args.status}) -> {dest}")
    return 0


def cmd_log_run(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    metrics: dict[str, Any] = {}
    if args.metrics_json:
        try:
            parsed = json.loads(args.metrics_json)
            if not isinstance(parsed, dict):
                raise ValueError("metrics-json must be a JSON object")
            metrics = parsed
        except Exception as exc:
            print(f"ERROR: invalid --metrics-json: {exc}", file=sys.stderr)
            return 2
    entry = {
        "timestamp_utc": _utc_now(),
        "branch": args.branch,
        "commit": args.commit or "",
        "track": args.track,
        "profile": args.profile or "",
        "verdict": args.verdict,
        "summary": args.summary.strip(),
        "metrics": metrics,
        "artifact": args.artifact or "",
    }
    runs_path = swarm_dir / "runs.jsonl"
    with _lock_path(swarm_dir).open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        runs_path.parent.mkdir(parents=True, exist_ok=True)
        with runs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    print(f"logged {args.verdict} run for {args.branch} -> {runs_path}")
    return 0


def _has_build_files(worktree: Path) -> bool:
    """True when the worktree's `build/` holds at least one file. git ignores `build/`, so `git status` reads a
    worktree as clean while its only products (score tables, checkpoints, an experiment's summary) sit there."""
    build = worktree / "build"
    if build.is_symlink() or not build.is_dir():
        return False
    for _root, _dirs, files in os.walk(build):
        if files:
            return True
    return False


HARMLESS_IGNORED = (".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints", ".DS_Store")


def _ignored_outputs(worktree: Path) -> list[str]:
    """The files and folders outside `build/` that git ignores in the worktree, less the caches that hold no work
    (`HARMLESS_IGNORED`). `.gitignore` ignores `*.pt`, `*.pth` and the raw files under `data/` anywhere in the tree, so a
    checkpoint saved beside the code is as invisible to `git status` as a file in `build/`."""
    try:
        out = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(worktree), "status", "--porcelain", "--ignored=matching"], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return []
    found = []
    for line in out.splitlines():
        if not line.startswith("!! "):
            continue
        rel = line[3:].strip().strip('"')
        parts = Path(rel).parts
        if not parts or parts[0] == "build" or any(part in HARMLESS_IGNORED for part in parts) or rel.endswith(".pyc"):
            continue
        found.append(rel)
    return found


def _read_by_main(main_repo: Path, worktree: Path) -> list[str]:
    """Why the main checkout still reads files in `worktree`, as short reasons; empty when nothing shows it does.

    Two signs are checked: the installed dev04 cube was built from a file in the worktree (its manifest records each
    channel's source), and a tracked code file or input list of main (`.py` or `.json` under `pipeline/` or `scripts/`,
    outside `results/`, `tests/` and `docs/`) names the worktree's folder. A false alarm keeps a worktree that could
    go; a miss would delete a file that main reads, so the check errs toward keeping.

    Not checked: a record under `pipeline/results/` that names the worktree (most such paths are provenance, not
    inputs), a symbolic link in main's `build/` that points into the worktree (forbidden: such a link lets a run write into main's inputs), and
    another checkout's `MASS_SPEC_INPUTS`."""
    pattern = re.escape(worktree.name) + r"([^A-Za-z0-9_-]|$)"
    reasons: list[str] = []
    try:
        channels = json.loads((main_repo / "build" / "dev04_cube" / "manifest.json").read_text(encoding="utf-8")).get("channels", {})
    except (OSError, ValueError):
        channels = {}
    for cname in sorted(channels):
        info = channels[cname]
        if isinstance(info, dict) and re.search(pattern, str(info.get("source", ""))):
            reasons.append(f"the dev04 cube's channel {cname} was built from it")
    try:
        res = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(main_repo), "grep", "-l", "-E", pattern, "--", "pipeline", "scripts"],
            capture_output=True,
            text=True,
        )
        named_in = res.stdout.splitlines() if res.returncode == 0 else []
    except OSError:
        named_in = []
    for rel in sorted(named_in):
        parts = Path(rel).parts
        if Path(rel).suffix in (".py", ".json") and not {"results", "tests", "docs"} & set(parts):
            reasons.append(f"named in {rel}")
    return reasons


def audit_worktrees(main_repo: Path, swarm_dir: Path | None = None) -> list[dict[str, Any]]:
    wt_out = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(main_repo), "worktree", "list", "--porcelain"],
        text=True,
    )
    wts: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in wt_out.splitlines() + [""]:
        if not line.strip():
            if cur:
                wts.append(cur)
                cur = {}
        elif line.startswith("worktree "):
            cur["path"] = Path(line[9:])
        elif line.startswith("HEAD "):
            cur["head"] = line[5:13]
        elif line.startswith("branch "):
            cur["branch"] = line[7:].replace("refs/heads/", "")
        elif line == "detached":
            cur["branch"] = "(detached)"
    merged_out = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(main_repo), "branch", "--merged", "main"],
        text=True,
    )
    merged = {b.strip().lstrip("*+ ") for b in merged_out.splitlines() if b.strip()}
    main_head = subprocess.check_output(["git", "--no-optional-locks", "-C", str(main_repo), "rev-parse", "main"], text=True).strip()[:8]
    active_claimed_branches: set[str] = set()
    if swarm_dir is not None:
        for c in _load_claims(swarm_dir):
            if not c.get("_stale") and c.get("branch"):
                active_claimed_branches.add(str(c["branch"]))

    rows: list[dict[str, Any]] = []
    for w in wts:
        p: Path = w["path"]
        if p.resolve() == main_repo.resolve():
            continue
        branch = w.get("branch", "?")
        head = w.get("head", "")
        is_merged = branch in merged
        is_active_claim = branch in active_claimed_branches
        at_main_head = bool(head and head == main_head)
        try:
            st = subprocess.check_output(["git", "--no-optional-locks", "-C", str(p), "status", "--porcelain"], text=True).strip()
            dirty = len(st.splitlines()) if st else 0
        except Exception:
            dirty = -1
        try:
            mb = int(subprocess.check_output(["du", "-sm", str(p)], text=True).split()[0])
        except Exception:
            mb = -1
        try:
            cdate = subprocess.check_output(["git", "--no-optional-locks", "-C", str(p), "log", "-1", "--format=%cs"], text=True).strip()
        except Exception:
            cdate = "?"
        has_build = _has_build_files(p)
        ignored = _ignored_outputs(p)
        try:
            build_mb = int(subprocess.check_output(["du", "-sm", str(p / "build")], text=True, stderr=subprocess.DEVNULL).split()[0]) if has_build else 0
        except Exception:
            build_mb = -1
        read_by = _read_by_main(main_repo, p)
        # Only `merged_clean` and `fresh_at_main` are safe to remove. git does not track `build/` or the files that
        # `.gitignore` names (`*.pt`, ...), so a worktree that is clean in git is not clean while it holds such files,
        # and it must stay while main reads from it.
        has_outputs = has_build or bool(ignored)
        if is_active_claim:
            category = "active_claimed"
        elif read_by:
            category = "read_by_main"
        elif at_main_head and dirty == 0 and not has_outputs:
            category = "fresh_at_main"
        elif is_merged and dirty == 0 and not has_outputs:
            category = "merged_clean"
        elif is_merged and dirty == 0:
            category = "merged_has_outputs"
        elif is_merged:
            category = "merged_dirty"
        elif dirty == 0:
            category = "unmerged_clean"
        else:
            category = "unmerged_dirty"
        rows.append(
            {
                "branch": branch,
                "path": str(p),
                "size_mb": mb,
                "merged": is_merged,
                "active_claim": is_active_claim,
                "at_main_head": at_main_head,
                "dirty_files": dirty,
                "commit_date": cdate,
                "category": category,
                "build_mb": build_mb,
                "has_build_files": has_build,
                "ignored_outputs": ignored,
                "read_by_main": read_by,
            }
        )
    rows.sort(key=lambda r: (-r["size_mb"], r["branch"]))
    return rows


def cmd_worktree_audit(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    rows = audit_worktrees(main_repo, swarm_dir=swarm_dir)
    reclaimable_mb = sum(max(r["size_mb"], 0) for r in rows if r["category"] == "merged_clean")
    total_mb = sum(max(r["size_mb"], 0) for r in rows)
    if args.json:
        print(json.dumps({"total_mb": total_mb, "merged_clean_mb": reclaimable_mb, "worktrees": rows}, indent=2))
        return 0
    print(
        f"Worktree Audit (READ-ONLY) — {len(rows)} non-main worktrees, "
        f"{total_mb / 1024:.1f} GB total ({reclaimable_mb / 1024:.1f} GB merged, clean and with no build outputs)"
    )
    print(f"{'SizeMB':>7s}  {'BuildMB':>7s}  {'Category':<18s}  {'Dirty':>5s}  {'CommitDate':>10s}  Branch")
    for r in rows:
        print(f"{r['size_mb']:7d}  {r['build_mb']:7d}  {r['category']:<18s}  {r['dirty_files']:5d}  {r['commit_date']:>10s}  {r['branch']}")
    categories = {r["category"] for r in rows}
    if "read_by_main" in categories:
        print("\nread_by_main: the main checkout reads files in this worktree. Do not remove it until they are installed in main's build/.")
        for r in rows:
            if r["category"] == "read_by_main":
                print(f"  {r['branch']}: " + "; ".join(r["read_by_main"]))
    if "merged_has_outputs" in categories:
        print(
            "\nmerged_has_outputs: git is clean, but the worktree holds files that git does not track (build/, or ignored files"
            "\nsuch as *.pt). Before you remove it, check that the experiment's record is on main and that main reads none of them."
        )
        for r in rows:
            if r["category"] == "merged_has_outputs" and r["ignored_outputs"]:
                shown = ", ".join(r["ignored_outputs"][:5]) + (" ..." if len(r["ignored_outputs"]) > 5 else "")
                print(f"  {r['branch']}: outside build/: {shown}")
    if "active_claimed" in categories:
        print("\nactive_claimed: the branch has a live claim, so it is not judged here. Release the claim, then run the audit again.")
    return 0


def _compute_cpu_budget(
    swarm_dir: Path,
    *,
    active_workers: int | None = None,
    reserve_cores: int = 4,
    min_cores: int = 2,
    max_cores: int | None = None,
) -> dict[str, Any]:
    """Compute live per-worker CPU budget (delegating to `pipeline.threading_guard` when available,
    with an identical zero-dependency stdlib fallback for standalone script copies)."""
    repo_root = Path(__file__).resolve().parent.parent
    tg_file = repo_root / "pipeline" / "threading_guard.py"
    if tg_file.is_file():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        try:
            from pipeline.threading_guard import compute_core_budget as _tg_budget

            return _tg_budget(
                active_workers=active_workers,
                reserve_cores=reserve_cores,
                min_cores=min_cores,
                max_cores=max_cores,
                swarm_state_dir=swarm_dir,
            )
        except Exception:
            pass

    if isinstance(reserve_cores, bool) or reserve_cores < 0:
        raise ValueError(f"reserve_cores must be a non-negative integer, got {reserve_cores!r}")
    if isinstance(min_cores, bool) or min_cores < 1:
        raise ValueError(f"min_cores must be a positive integer, got {min_cores!r}")
    if max_cores is not None and (isinstance(max_cores, bool) or max_cores < 1):
        raise ValueError(f"max_cores must be a positive integer, got {max_cores!r}")
    if active_workers is not None and (isinstance(active_workers, bool) or active_workers < 1):
        raise ValueError(f"active_workers must be a positive integer, got {active_workers!r}")

    if hasattr(os, "sched_getaffinity"):
        try:
            nproc = max(1, len(os.sched_getaffinity(0)))
        except OSError:
            nproc = max(1, int(os.cpu_count() or 1))
    else:
        nproc = max(1, int(os.cpu_count() or 1))

    if active_workers is not None:
        active_claims = int(active_workers)
    else:
        active_claims = sum(1 for c in _load_claims(swarm_dir) if not c.get("_stale"))

    effective_workers = max(1, active_claims)
    usable_cores = max(1, nproc - int(reserve_cores))
    floor_cores = min(int(min_cores), nproc)
    budget = min(nproc, max(floor_cores, usable_cores // effective_workers))

    env_override: int | None = None
    raw_env = os.environ.get("SWARM_MAX_CORES", "").strip()
    if raw_env:
        try:
            ev = int(raw_env)
            if ev >= 1:
                env_override = ev
        except ValueError:
            env_override = None
    if env_override is not None:
        budget = min(nproc, max(1, env_override))
    if max_cores is not None:
        budget = min(budget, int(max_cores))
    budget = max(1, int(budget))
    return {
        "nproc": nproc,
        "reserve_cores": int(reserve_cores),
        "usable_cores": usable_cores,
        "active_claims": active_claims,
        "effective_workers": effective_workers,
        "budget_cores": budget,
        "processes": budget,
        "threads_per_proc": 1,
        "omp_num_threads": 1,
        "nice": 10,
        "recommended_prefix": "nice -n 10",
        "env_override": env_override,
        "swarm_state_dir": str(swarm_dir),
    }


def _recommended_test_workers(
    budget_cores: int,
    mem_avail_gb: float | None,
    *,
    max_test_workers: int = 8,
    gb_per_worker: float = 4.0,
) -> int:
    """Compute safe parallel pytest-xdist worker count bounded by both per-worker CPU budget and live RAM."""
    cpu_cap = max(1, int(budget_cores) // 2)
    cap = min(cpu_cap, max(1, int(max_test_workers)))
    if mem_avail_gb is not None:
        ram_cap = max(1, int(float(mem_avail_gb) // float(gb_per_worker)))
        cap = min(cap, ram_cap)
    return max(1, int(cap))


def cmd_cpu_budget(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    try:
        budget = _compute_cpu_budget(
            swarm_dir,
            active_workers=args.active_workers,
            reserve_cores=args.reserve_cores,
            min_cores=args.min_cores,
            max_cores=args.max_cores,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    health = _box_health(main_repo)
    test_workers = _recommended_test_workers(budget["budget_cores"], health.get("mem_avail_gb"))
    budget = {
        **budget,
        "disk_free_gb": health["disk_free_gb"],
        "mem_avail_gb": health["mem_avail_gb"],
        "swap_used_gb": health["swap_used_gb"],
        "recommended_test_workers": test_workers,
    }
    if args.json:
        print(json.dumps(budget, indent=2))
        return 0
    ov_txt = f" (SWARM_MAX_CORES={budget['env_override']})" if budget["env_override"] is not None else ""
    print(
        f"CPU budget: {budget['budget_cores']} cores/worker{ov_txt} "
        f"(nproc={budget['nproc']}, reserve={budget['reserve_cores']}, active_claims={budget['active_claims']})"
    )
    print(
        f"Recommended: processes={budget['processes']}, threads_per_proc={budget['threads_per_proc']}, "
        f"OMP_NUM_THREADS={budget['omp_num_threads']} inside MP workers, nice={budget['nice']} (`{budget['recommended_prefix']}`)"
    )
    print(
        f"Resources:   RAM avail {budget['mem_avail_gb']} GB (swap used {budget['swap_used_gb']} GB) | "
        f"disk free {budget['disk_free_gb']} GB | recommended test workers={budget['recommended_test_workers']}"
    )
    return 0


def _fmt_age(age_s: float | None) -> str:
    if age_s is None:
        return "?"
    if age_s < 60:
        return f"{int(age_s)}s"
    if age_s < 3600:
        return f"{int(age_s // 60)}m"
    return f"{age_s / 3600:.1f}h"


def cmd_show(args: argparse.Namespace, main_repo: Path, swarm_dir: Path) -> int:
    if args.limit < 0:
        print(f"ERROR: --limit must be >= 0, got {args.limit}", file=sys.stderr)
        return 2
    track_filter = None if args.track in (None, "all") else args.track
    claims = _load_claims(swarm_dir)
    if track_filter:
        claims_shown = [c for c in claims if c.get("track") == track_filter]
    else:
        claims_shown = claims
    runs = _load_jsonl(swarm_dir / "runs.jsonl")
    if track_filter:
        runs = [r for r in runs if r.get("track") == track_filter]
    runs_recent = [] if args.limit == 0 else list(reversed(runs[-args.limit:]))
    graveyard_path = Path(__file__).resolve().parent.parent / "pipeline" / "docs" / "graveyard.jsonl"
    if not graveyard_path.is_file():
        graveyard_path = main_repo / "pipeline" / "docs" / "graveyard.jsonl"
    graveyard = _load_jsonl(graveyard_path)
    if track_filter:
        graveyard = [g for g in graveyard if g.get("track") == track_filter]
    health = _box_health(main_repo)
    cpu_budget = _compute_cpu_budget(swarm_dir)
    cpu_budget = {
        **cpu_budget,
        "disk_free_gb": health["disk_free_gb"],
        "mem_avail_gb": health["mem_avail_gb"],
        "swap_used_gb": health["swap_used_gb"],
        "recommended_test_workers": _recommended_test_workers(cpu_budget["budget_cores"], health.get("mem_avail_gb")),
    }

    # Detect pairwise ownership overlaps among active non-stale claims (keep every overlapping path pair)
    overlaps: list[tuple[str, str, str, str]] = []
    seen_overlaps: set[tuple[str, str, str, str]] = set()
    for c in claims:
        if c.get("_stale"):
            continue
        b = str(c.get("branch", ""))
        for other, mine, theirs in find_ownership_overlaps(b, _normalize_owns(c.get("owns")), claims):
            key = (b, other, mine, theirs) if b <= other else (other, b, theirs, mine)
            if key not in seen_overlaps:
                seen_overlaps.add(key)
                overlaps.append(key)

    if args.json:
        payload = {
            "champion": CHAMPION_SUMMARY,
            "swarm_dir": str(swarm_dir),
            "track_filter": track_filter or "all",
            "health": health,
            "cpu_budget": cpu_budget,
            "active_claims": [
                {k: v for k, v in c.items() if not k.startswith("_")}
                | {"stale": c["_stale"], "pid_alive": c["_pid_alive"]}
                for c in claims_shown
            ],
            "overlaps": [{"branch_a": a, "branch_b": b, "path_a": pa, "path_b": pb} for a, b, pa, pb in overlaps],
            "recent_runs": runs_recent,
            "graveyard": graveyard,
        }
        print(json.dumps(payload, indent=2))
        return 0

    hdr = f"=== MASS-SPEC SWARM STATUS (track={track_filter or 'all'}) ==="
    print(hdr)
    print(f"Champion: {CHAMPION_SUMMARY}")
    disk_warn = " [LOW DISK!]" if health["disk_free_gb"] < 25.0 else ""
    ram_warn = " [LOW RAM!]" if health["mem_avail_gb"] is not None and health["mem_avail_gb"] < 8.0 else ""
    swap_txt = f" (swap {health['swap_used_gb']}/{health['swap_total_gb']} GB)" if health.get("swap_used_gb") is not None else ""
    print(
        f"Box:      disk {health['disk_free_gb']} / {health['disk_total_gb']} GB free ({health['disk_used_pct']}% used){disk_warn} | "
        f"RAM avail {health['mem_avail_gb']} GB{swap_txt}{ram_warn} | load1m {health['load_1m']} | worktrees {health['n_worktrees']}"
    )
    ov_txt = f" [SWARM_MAX_CORES={cpu_budget['env_override']}]" if cpu_budget["env_override"] is not None else ""
    print(
        f"CPU:      budget {cpu_budget['budget_cores']} cores/worker{ov_txt} "
        f"({cpu_budget['nproc']} total, reserve {cpu_budget['reserve_cores']}, {cpu_budget['active_claims']} active claims) | "
        f"test workers {cpu_budget['recommended_test_workers']} | nice -n {cpu_budget['nice']} | OMP_NUM_THREADS={cpu_budget['omp_num_threads']} in MP workers"
    )
    print(f"State:    {swarm_dir}")

    print(f"\nActive claims ({len(claims_shown)} shown, {len(claims)} total):")
    if not claims_shown:
        print("  (none)")
    else:
        for c in claims_shown:
            flag = " [STALE]" if c["_stale"] else ""
            owns_s = ",".join(_normalize_owns(c.get("owns"))) or "-"
            colab_s = f" colab={c['colab_session']}" if c.get("colab_session") else ""
            hyp = str(c.get("hypothesis", ""))[:72]
            branch_lbl = c.get("branch", "?")
            print(f"  - {branch_lbl} [{c.get('track','?')}/{c.get('status','?')}{flag}] hb={_fmt_age(c['_age_s'])}{colab_s} owns={owns_s}")
            if hyp:
                print(f"      {hyp}")
    if overlaps:
        print("\nOwnership overlap warnings:")
        for a, b, pa, pb in overlaps:
            print(f"  ! {a} ({pa}) <-> {b} ({pb})")

    print(f"\nRecent judged runs (last {len(runs_recent)}):")
    if not runs_recent:
        print("  (none logged yet — use `scripts/swarm_status.py log-run ...`)")
    else:
        for r in runs_recent:
            print(f"  - [{r.get('verdict','?')}] {r.get('timestamp_utc','')} {r.get('branch','?')} ({r.get('track','?')}): {r.get('summary','')}")

    print(f"\nGraveyard / ruled-out dead ends ({len(graveyard)}):")
    for g in graveyard:
        print(f"  - [{g.get('track','?')}] {g.get('id','?')}: {g.get('rule','')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-agent swarm status, claims, run ledger, and worktree audit.")
    p.add_argument("--track", choices=("all", *VALID_TRACKS), default="all", help="Filter show output by track")
    p.add_argument("--limit", type=int, default=10, help="Max recent runs to display")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    sub = p.add_subparsers(dest="cmd")

    # Use argparse.SUPPRESS on subparser duplicates so flags passed before OR after the subcommand both take effect.
    ps = sub.add_parser("show", help="Show live swarm dashboard (default)")
    ps.add_argument("--track", choices=("all", *VALID_TRACKS), default=argparse.SUPPRESS)
    ps.add_argument("--limit", type=int, default=argparse.SUPPRESS)
    ps.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    pc = sub.add_parser("claim", help="Register an active experiment claim")
    pc.add_argument("--branch", required=True)
    pc.add_argument("--track", choices=VALID_TRACKS, default="other")
    pc.add_argument("--hypothesis", default="")
    pc.add_argument("--owns", default="", help="Comma-separated owned paths/modules")
    pc.add_argument("--worktree", default="")
    pc.add_argument("--colab-session", default="")
    pc.add_argument("--status", choices=VALID_STATUSES, default="running")
    pc.add_argument("--pid", type=int, default=None, help="Optional long-lived worker PID (omit for short-lived shells)")
    pc.add_argument("--note", default="")
    pc.add_argument("--force", action="store_true")

    ph = sub.add_parser("heartbeat", help="Update heartbeat/status on an active claim")
    ph.add_argument("--branch", required=True)
    ph.add_argument("--status", choices=VALID_STATUSES, default=None)
    ph.add_argument("--note", default=None)
    ph.add_argument("--colab-session", default=None)
    ph.add_argument("--owns", default=None)
    ph.add_argument("--pid", type=int, default=None)

    pr = sub.add_parser("release", help="Release an active claim into claims_archive/")
    pr.add_argument("--branch", required=True)
    pr.add_argument("--status", choices=VALID_RELEASE_STATUSES, default="done")
    pr.add_argument("--note", default="")

    pl = sub.add_parser("log-run", help="Append a judged experiment result to runs.jsonl")
    pl.add_argument("--branch", required=True)
    pl.add_argument("--commit", default="")
    pl.add_argument("--track", choices=VALID_TRACKS, default="other")
    pl.add_argument("--profile", default="")
    pl.add_argument("--verdict", choices=VALID_VERDICTS, required=True)
    pl.add_argument("--summary", required=True)
    pl.add_argument("--metrics-json", default="")
    pl.add_argument("--artifact", default="")

    pa = sub.add_parser("worktree-audit", help="Read-only audit of all git worktrees")
    pa.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    pb = sub.add_parser("cpu-budget", help="Report recommended per-worker CPU core budget and thread caps")
    pb.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    pb.add_argument("--active-workers", type=int, default=None, help="Override active worker count (default: live non-stale claims)")
    pb.add_argument("--reserve-cores", type=int, default=4, help="System reserve cores (default: 4)")
    pb.add_argument("--min-cores", type=int, default=2, help="Minimum cores per worker (default: 2)")
    pb.add_argument("--max-cores", type=int, default=None, help="Optional hard cap on cores per worker")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    main_repo = resolve_main_repo()
    swarm_dir = resolve_swarm_dir(main_repo)
    cmd = args.cmd or "show"
    if cmd == "show":
        return cmd_show(args, main_repo, swarm_dir)
    if cmd == "claim":
        return cmd_claim(args, main_repo, swarm_dir)
    if cmd == "heartbeat":
        return cmd_heartbeat(args, main_repo, swarm_dir)
    if cmd == "release":
        return cmd_release(args, main_repo, swarm_dir)
    if cmd == "log-run":
        return cmd_log_run(args, main_repo, swarm_dir)
    if cmd == "worktree-audit":
        return cmd_worktree_audit(args, main_repo, swarm_dir)
    if cmd == "cpu-budget":
        return cmd_cpu_budget(args, main_repo, swarm_dir)
    parser.error(f"unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
