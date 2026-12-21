#!/usr/bin/env python3
"""Audited stale git worktree pruner (defaults to read-only --dry-run).

Evaluates EVERY worktree reported by `git worktree list --porcelain` against
fail-closed safety gates before classifying it as `KEEP` or `SAFE_TO_PRUNE`:

  1. Never prune the `main` checkout (`path == main_repo` or `branch == "main"`).
  2. Never prune the current worktree (`--current-worktree` or `cwd` git toplevel).
  3. Never prune a worktree with an active (non-stale) claim in `swarm_status.py`.
  4. Never prune a worktree referenced by any live process (`ps -eo pid,args` or
     Linux `/proc/<pid>/cwd` with strict path-boundary matching).
  5. Never prune a locked worktree (`git worktree lock`).
  6. Never prune a worktree read by `main` (`swarm_status._read_by_main`) or
     holding an un-installed `build/` artifact referenced by active profiles
     (`pipeline/profiles/*.json`), active docs (`AGENTS.md`, `pipeline/CURRENT.md`,
     `pipeline/docs/*.md`), or active code (`pipeline/paths.py`, `pipeline/config.py`,
     and tracked `.py`/`.json` under `pipeline/` & `scripts/` outside `results/`/`tests/`/`docs/`).
  7. Leaked temporary Claude scratchpad detached worktrees under `/tmp/claude-*`
     are classified `SAFE_TO_PRUNE` once Gates 1–6 pass AND:
     - Zero edited or staged tracked files (`git status --porcelain` has no
       non-`??` lines; untracked scratch logs like `smoke_off.log` are allowed).
     - `HEAD` commit is reachable from at least one local or remote branch
       (`refs/heads/*` or `refs/remotes/*`).
  8. For all other worktrees, also require:
     - Not detached (`branch != "(detached)"`).
     - Clean working tree (`git status --porcelain` is empty).
     - Pushed to `origin/<branch>` (HEAD is an ancestor of `refs/remotes/origin/<branch>`)
       OR merged into `main`.

Usage:
  .venv/bin/python scripts/prune_stale_worktrees.py
  .venv/bin/python scripts/prune_stale_worktrees.py --out-json pipeline/results/w17_repo_cleanup/worktree_prune_plan.json
  .venv/bin/python scripts/prune_stale_worktrees.py --execute
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import swarm_status as SS  # noqa: E402

SCHEMA_VERSION = "worktree_prune_plan/v1"
DEFAULT_TMP_CLAUDE_PREFIXES: tuple[str, ...] = ("/tmp/claude-",)

_INPUTS_REF_RE = re.compile(r"\$INPUTS/([A-Za-z0-9_./-]+)")
_BUILD_REF_RE = re.compile(r"(?<![A-Za-z0-9_.-])build/([A-Za-z0-9_./-]+)")
_PLACEHOLDER_RE = re.compile(r"[<>*{}…$]|\.\.\.")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _resolve_current_worktree(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit.expanduser().resolve()
    try:
        res = _git(Path.cwd(), "rev-parse", "--show-toplevel", check=False)
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    except OSError:
        pass
    return None


def parse_worktree_list(porcelain_text: str) -> list[dict[str, Any]]:
    """Parse `git worktree list --porcelain` into normalized worktree records."""
    wts: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in porcelain_text.splitlines() + [""]:
        if not line.strip():
            if cur and "path" in cur:
                cur.setdefault("head", "")
                cur.setdefault("branch", "(detached)" if cur.get("detached") else "?")
                cur.setdefault("detached", cur["branch"] == "(detached)")
                cur.setdefault("locked", False)
                cur.setdefault("prunable", False)
                wts.append(cur)
            cur = {}
        elif line.startswith("worktree "):
            cur["path"] = Path(line[9:])
        elif line.startswith("HEAD "):
            cur["head"] = line[5:].strip()
        elif line.startswith("branch "):
            ref = line[7:].strip()
            cur["branch"] = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
            cur["detached"] = False
        elif line == "detached":
            cur["branch"] = "(detached)"
            cur["detached"] = True
        elif line == "locked" or line.startswith("locked "):
            cur["locked"] = True
        elif line == "prunable" or line.startswith("prunable "):
            cur["prunable"] = True
    return wts


def collect_running_processes() -> list[dict[str, Any]]:
    """Collect running processes (`pid`, `args`, and Linux `/proc/<pid>/cwd`)."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    ps_res = subprocess.run(
        ["ps", "-eo", "pid,args"],
        capture_output=True,
        text=True,
        check=True,
    )
    proc_cwds: dict[int, str] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                proc_cwds[pid] = os.path.realpath(os.readlink(entry / "cwd"))
            except OSError:
                continue

    rows: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    for line in ps_res.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        args = parts[1]
        if pid == my_pid or args.strip() == "ps -eo pid,args":
            continue
        if pid == parent_pid and "prune_stale_worktrees.py" in args:
            # Avoid self-matching paths mentioned in a chained parent shell wrapper
            # (e.g. `bash -c "... prune_stale_worktrees.py ... && check /tmp/..."`),
            # while still checking the wrapper's `cwd`.
            args = ""
        seen_pids.add(pid)
        rows.append({"pid": pid, "args": args, "cwd": proc_cwds.get(pid)})

    for pid, cwd in proc_cwds.items():
        if pid not in seen_pids:
            rows.append({"pid": pid, "args": "", "cwd": cwd})
    return rows


def find_matching_processes(wt_path: Path, processes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return processes whose command args or cwd reference `wt_path` (strict path boundaries)."""
    candidates = {str(wt_path), os.path.realpath(str(wt_path))}
    patterns = [
        re.compile(r"(?:^|[\s=\"':,;({\[])" + re.escape(c) + r"(?:/|$|[\s\"':,;)}\]])")
        for c in sorted(candidates)
        if c
    ]
    real_wt = os.path.realpath(str(wt_path))
    matches: list[dict[str, Any]] = []
    for proc in processes:
        pid = proc.get("pid")
        args = str(proc.get("args") or "")
        cwd_raw = proc.get("cwd")
        cwd = os.path.realpath(str(cwd_raw)) if cwd_raw else ""

        matched_by: list[str] = []
        if cwd and (cwd == real_wt or cwd.startswith(real_wt + "/")):
            matched_by.append("cwd")
        if args and any(pat.search(args) for pat in patterns):
            matched_by.append("args")
        if matched_by:
            matches.append(
                {
                    "pid": pid,
                    "matched_by": matched_by,
                    "cwd": cwd_raw,
                    "args": args[:160],
                }
            )
    return matches


def _clean_rel_build_path(raw: str) -> str | None:
    cleaned = raw.strip().rstrip(".,;:\"'`)")
    cleaned = cleaned.strip("/")
    if not cleaned or _PLACEHOLDER_RE.search(cleaned):
        return None
    if cleaned.startswith("../") or "/../" in cleaned or cleaned == "..":
        return None
    return cleaned


def collect_referenced_build_paths(main_repo: Path) -> dict[str, list[str]]:
    """Scan active profiles, active docs, and active code for `$INPUTS/...` and `build/...` paths."""
    scan_files: set[Path] = set()
    for rel in ("AGENTS.md", "pipeline/CURRENT.md", "pipeline/paths.py", "pipeline/config.py"):
        p = main_repo / rel
        if p.is_file():
            scan_files.add(p)
    for folder, glob_pat in (("pipeline/profiles", "*.json"), ("pipeline/docs", "*.md")):
        d = main_repo / folder
        if d.is_dir():
            for p in d.glob(glob_pat):
                if p.is_file():
                    scan_files.add(p)

    res = _git(main_repo, "ls-files", "--", "pipeline", "scripts", check=False)
    if res.returncode == 0:
        for rel in res.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            rp = Path(rel)
            if rp.suffix in (".py", ".json") and not ({"results", "tests", "docs"} & set(rp.parts)):
                full = main_repo / rp
                if full.is_file():
                    scan_files.add(full)

    refs: dict[str, set[str]] = {}
    for p in sorted(scan_files):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel_src = p.relative_to(main_repo).as_posix()
        for rx in (_INPUTS_REF_RE, _BUILD_REF_RE):
            for match in rx.findall(text):
                rel_b = _clean_rel_build_path(match)
                if rel_b:
                    refs.setdefault(rel_b, set()).add(rel_src)
    return {k: sorted(v) for k, v in sorted(refs.items())}


def find_uninstalled_build_refs(
    main_repo: Path,
    wt_path: Path,
    ref_map: dict[str, list[str]],
) -> list[str]:
    """Return active `build/` references that are missing in `main/build/` yet exist in `wt_path/build/`."""
    wt_build = wt_path / "build"
    main_build = main_repo / "build"
    if not wt_build.exists():
        return []
    if wt_build.is_symlink() and wt_build.resolve() == main_build.resolve():
        return []

    hits: list[str] = []
    for rel_b, sources in ref_map.items():
        if (main_build / rel_b).exists():
            continue
        if (wt_build / rel_b).exists():
            src_preview = ", ".join(sources[:3]) + (" ..." if len(sources) > 3 else "")
            hits.append(f"build/{rel_b} (referenced by {src_preview})")
    return hits


def is_leaked_tmp_claude_worktree(
    wt_path: Path,
    *,
    detached: bool,
    tmp_prefixes: Sequence[str] = DEFAULT_TMP_CLAUDE_PREFIXES,
) -> bool:
    """True when `wt_path` is a detached worktree inside `/tmp/claude-*`."""
    if not detached:
        return False
    raw_candidates = (str(wt_path), os.path.realpath(str(wt_path)))
    for prefix in tmp_prefixes:
        if not prefix:
            continue
        for cand in raw_candidates:
            if cand.startswith(prefix):
                # Require at least one child directory inside `/tmp/claude-<id>/...`
                tail = cand[len(prefix):]
                if "/" in tail and tail.split("/", 1)[1].strip("/"):
                    return True
    return False


def inspect_working_tree_status(wt_path: Path) -> dict[str, int]:
    """Inspect `git status --porcelain` and split tracked vs untracked counts (-1 on git error)."""
    st_res = _git(wt_path, "status", "--porcelain", "--untracked-files=normal", check=False)
    if st_res.returncode != 0:
        return {"dirty_files": -1, "tracked_dirty_files": -1, "untracked_files": -1}
    tracked_dirty = 0
    untracked = 0
    for line in st_res.stdout.splitlines():
        if not line.strip():
            continue
        if line.startswith("?? "):
            untracked += 1
        else:
            tracked_dirty += 1
    return {
        "dirty_files": tracked_dirty + untracked,
        "tracked_dirty_files": tracked_dirty,
        "untracked_files": untracked,
    }


def find_containing_branches(main_repo: Path, head_sha: str) -> list[str]:
    """Return local or remote branch refs (`refs/heads/*`, `refs/remotes/*`) containing `head_sha`."""
    sha = head_sha.strip()
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{7,64}", sha) or set(sha) == {"0"}:
        return []
    res = _git(
        main_repo,
        "for-each-ref",
        f"--contains={sha}",
        "--format=%(refname)%09%(symref)",
        "refs/heads",
        "refs/remotes",
        check=False,
    )
    if res.returncode != 0:
        return []
    refs: list[str] = []
    for line in res.stdout.splitlines():
        if not line:
            continue
        refname, _, symref = line.partition("\t")
        if symref.strip():
            continue
        refname = refname.strip()
        if refname:
            refs.append(refname)
    return refs


def check_pushed_or_merged(
    main_repo: Path,
    head_sha: str,
    branch: str,
    merged_branches: set[str],
) -> dict[str, Any]:
    """Check whether `branch`/`head_sha` is merged into `main` or already pushed to `origin/<branch>`."""
    merged_into_main = branch in merged_branches
    if not merged_into_main and head_sha:
        anc_main = _git(main_repo, "merge-base", "--is-ancestor", head_sha, "main", check=False)
        if anc_main.returncode == 0:
            merged_into_main = True

    origin_ref = f"refs/remotes/origin/{branch}"
    origin_rev = _git(main_repo, "rev-parse", "--verify", origin_ref, check=False) if branch and branch != "(detached)" else None
    origin_exists = bool(origin_rev is not None and origin_rev.returncode == 0)
    pushed_to_origin = False
    if origin_exists and head_sha:
        anc_origin = _git(main_repo, "merge-base", "--is-ancestor", head_sha, origin_ref, check=False)
        pushed_to_origin = anc_origin.returncode == 0

    return {
        "merged_into_main": merged_into_main,
        "origin_ref_exists": origin_exists,
        "pushed_to_origin": pushed_to_origin,
        "pushed_or_merged": bool(merged_into_main or pushed_to_origin),
    }


def _default_size_mb(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        out = subprocess.check_output(["du", "-sm", str(path)], text=True, stderr=subprocess.DEVNULL)
        return int(out.split()[0])
    except Exception:
        return -1


def _active_claim_lookup(swarm_dir: Path | None) -> tuple[set[str], set[str]]:
    branches: set[str] = set()
    wt_paths: set[str] = set()
    if swarm_dir is None:
        return branches, wt_paths
    for c in SS._load_claims(swarm_dir):
        if c.get("_stale"):
            continue
        br = str(c.get("branch") or "").strip()
        if br:
            branches.add(br)
        wt = str(c.get("worktree") or "").strip()
        if wt:
            wt_paths.add(os.path.realpath(wt))
    return branches, wt_paths


def build_prune_plan(
    main_repo: Path,
    *,
    swarm_dir: Path | None = None,
    current_worktree: Path | None = None,
    processes: Sequence[dict[str, Any]] | None = None,
    size_mb_fn: Callable[[Path], int] | None = None,
    tmp_prefixes: Sequence[str] = DEFAULT_TMP_CLAUDE_PREFIXES,
) -> dict[str, Any]:
    """Audit every worktree and return a structured `KEEP` vs `SAFE_TO_PRUNE` plan."""
    main_repo = main_repo.resolve()
    resolved_swarm = swarm_dir.resolve() if swarm_dir is not None else SS.resolve_swarm_dir(main_repo)
    resolved_current = _resolve_current_worktree(current_worktree)
    measure_mb = size_mb_fn if size_mb_fn is not None else _default_size_mb

    wt_out = _git(main_repo, "worktree", "list", "--porcelain").stdout
    worktrees = parse_worktree_list(wt_out)

    merged_out = _git(main_repo, "branch", "--merged", "main", check=False).stdout
    merged_branches = {b.strip().lstrip("*+ ") for b in merged_out.splitlines() if b.strip()}

    active_claim_branches, active_claim_paths = _active_claim_lookup(resolved_swarm)
    proc_table = list(processes) if processes is not None else collect_running_processes()
    ref_build_map = collect_referenced_build_paths(main_repo)

    main_real = os.path.realpath(str(main_repo))
    current_real = os.path.realpath(str(resolved_current)) if resolved_current is not None else None

    entries: list[dict[str, Any]] = []
    for wt in worktrees:
        wt_path: Path = wt["path"]
        wt_real = os.path.realpath(str(wt_path))
        branch = str(wt.get("branch", "?"))
        head = str(wt.get("head", ""))
        detached = bool(wt.get("detached", False))
        locked = bool(wt.get("locked", False))
        prunable = bool(wt.get("prunable", False))
        exists_on_disk = wt_path.exists()

        is_main = (wt_real == main_real) or (branch == "main")
        is_current = bool(current_real is not None and wt_real == current_real)
        is_active_claim = (branch in active_claim_branches) or (wt_real in active_claim_paths)
        leaked_tmp = is_leaked_tmp_claude_worktree(wt_path, detached=detached, tmp_prefixes=tmp_prefixes)

        matching_procs = [] if is_main else find_matching_processes(wt_path, proc_table)
        read_by_main = [] if is_main else SS._read_by_main(main_repo, wt_path)
        uninstalled_build = [] if is_main else find_uninstalled_build_refs(main_repo, wt_path, ref_build_map)

        if exists_on_disk:
            wt_status = inspect_working_tree_status(wt_path)
        else:
            wt_status = {"dirty_files": 0, "tracked_dirty_files": 0, "untracked_files": 0}
        dirty_files = wt_status["dirty_files"]
        tracked_dirty_files = wt_status["tracked_dirty_files"]
        untracked_files = wt_status["untracked_files"]

        push_info = (
            {"merged_into_main": True, "origin_ref_exists": True, "pushed_to_origin": True, "pushed_or_merged": True}
            if is_main
            else check_pushed_or_merged(main_repo, head, branch, merged_branches)
        )

        containing_branches: list[str] = []
        if is_main:
            head_reachable_from_branch = True
        elif detached:
            containing_branches = find_containing_branches(main_repo, head)
            head_reachable_from_branch = bool(containing_branches)
        else:
            head_reachable_from_branch = bool(
                push_info["pushed_or_merged"] or find_containing_branches(main_repo, head)
            )

        size_mb = measure_mb(wt_path)
        build_dir = wt_path / "build"
        has_build_files = False
        build_mb = 0
        if not is_main and exists_on_disk and not build_dir.is_symlink() and build_dir.is_dir():
            has_build_files = SS._has_build_files(wt_path)
            if has_build_files:
                build_mb = measure_mb(build_dir)

        keep_reasons: list[str] = []
        if is_main:
            keep_reasons.append("main_checkout")
        if is_current:
            keep_reasons.append("current_worktree")
        if is_active_claim:
            keep_reasons.append("active_swarm_claim")
        if locked:
            keep_reasons.append("git_worktree_locked")
        if matching_procs:
            keep_reasons.append(f"running_processes:{len(matching_procs)}")
        if read_by_main:
            keep_reasons.append("read_by_main:" + "; ".join(read_by_main))
        if uninstalled_build:
            keep_reasons.append("uninstalled_build_refs:" + "; ".join(uninstalled_build))

        if not is_main and leaked_tmp:
            if not exists_on_disk:
                if not prunable or not head_reachable_from_branch:
                    keep_reasons.append("missing_dir_not_safely_prunable")
            else:
                if tracked_dirty_files < 0:
                    keep_reasons.append("git_status_error")
                elif tracked_dirty_files > 0:
                    keep_reasons.append(f"dirty_tracked_files:{tracked_dirty_files}")
                if not head_reachable_from_branch:
                    keep_reasons.append("detached_head_unreachable_from_branches")
        elif not is_main:
            if not exists_on_disk:
                if not prunable or not push_info["pushed_or_merged"]:
                    keep_reasons.append("missing_dir_not_safely_prunable")
            else:
                if detached:
                    keep_reasons.append("detached_non_tmp_head")
                if dirty_files < 0:
                    keep_reasons.append("git_status_error")
                elif dirty_files > 0:
                    keep_reasons.append(f"dirty_working_tree:{dirty_files}")
                if not push_info["pushed_or_merged"]:
                    keep_reasons.append("unpushed_and_unmerged")

        status = "KEEP" if keep_reasons else "SAFE_TO_PRUNE"
        prune_reason = ""
        if status == "SAFE_TO_PRUNE":
            if leaked_tmp:
                prune_reason = "leaked_tmp_claude_detached"
            elif not exists_on_disk and prunable:
                prune_reason = "missing_prunable_pushed_or_merged"
            elif push_info["merged_into_main"]:
                prune_reason = "clean_merged_unreferenced"
            else:
                prune_reason = "clean_pushed_unreferenced"

        entries.append(
            {
                "branch": branch,
                "path": str(wt_path),
                "head": head[:12],
                "status": status,
                "keep_reasons": keep_reasons,
                "prune_reason": prune_reason,
                "size_mb": size_mb,
                "build_mb": build_mb,
                "has_build_files": has_build_files,
                "exists_on_disk": exists_on_disk,
                "is_main": is_main,
                "is_current_worktree": is_current,
                "active_claim": is_active_claim,
                "detached": detached,
                "leaked_tmp_claude": leaked_tmp,
                "locked": locked,
                "prunable": prunable,
                "dirty_files": dirty_files,
                "tracked_dirty_files": tracked_dirty_files,
                "untracked_files": untracked_files,
                "head_reachable_from_branch": head_reachable_from_branch,
                "containing_branches": containing_branches[:5],
                "merged_into_main": push_info["merged_into_main"],
                "origin_ref_exists": push_info["origin_ref_exists"],
                "pushed_to_origin": push_info["pushed_to_origin"],
                "pushed_or_merged": push_info["pushed_or_merged"],
                "running_processes": matching_procs,
                "read_by_main": read_by_main,
                "uninstalled_build_refs": uninstalled_build,
            }
        )

    entries.sort(key=lambda r: (0 if r["status"] == "KEEP" else 1, -max(r["size_mb"], 0), r["branch"], r["path"]))

    keep_entries = [e for e in entries if e["status"] == "KEEP"]
    prune_entries = [e for e in entries if e["status"] == "SAFE_TO_PRUNE"]
    non_main_entries = [e for e in entries if not e["is_main"]]

    total_mb = sum(max(e["size_mb"], 0) for e in entries)
    non_main_total_mb = sum(max(e["size_mb"], 0) for e in non_main_entries)
    keep_mb = sum(max(e["size_mb"], 0) for e in keep_entries)
    keep_non_main_mb = sum(max(e["size_mb"], 0) for e in keep_entries if not e["is_main"])
    reclaimable_mb = sum(max(e["size_mb"], 0) for e in prune_entries)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": _utc_now(),
        "main_repo": str(main_repo),
        "swarm_dir": str(resolved_swarm),
        "current_worktree": str(resolved_current) if resolved_current is not None else None,
        "dry_run": True,
        "summary": {
            "worktree_count": len(entries),
            "non_main_count": len(non_main_entries),
            "keep_count": len(keep_entries),
            "safe_to_prune_count": len(prune_entries),
            "leaked_tmp_claude_prune_count": sum(1 for e in prune_entries if e["leaked_tmp_claude"]),
            "total_mb": total_mb,
            "total_gb": round(total_mb / 1024.0, 2),
            "non_main_total_mb": non_main_total_mb,
            "non_main_total_gb": round(non_main_total_mb / 1024.0, 2),
            "keep_mb": keep_mb,
            "keep_gb": round(keep_mb / 1024.0, 2),
            "keep_non_main_mb": keep_non_main_mb,
            "keep_non_main_gb": round(keep_non_main_mb / 1024.0, 2),
            "reclaimable_mb": reclaimable_mb,
            "reclaimable_gb": round(reclaimable_mb / 1024.0, 2),
        },
        "kept_branches": [e["branch"] for e in keep_entries],
        "safe_to_prune_paths": [e["path"] for e in prune_entries],
        "worktrees": entries,
    }


def execute_prune_plan(
    plan: dict[str, Any],
    *,
    main_repo: Path,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Remove ONLY `SAFE_TO_PRUNE` worktrees when `dry_run=False`; mutates nothing when `dry_run=True`."""
    if dry_run:
        return {"executed": False, "removed": [], "failed": [], "reclaimed_mb": 0, "reclaimed_gb": 0.0}

    main_repo = main_repo.resolve()
    removed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    reclaimed_mb = 0

    for entry in plan.get("worktrees", []):
        if entry.get("status") != "SAFE_TO_PRUNE":
            continue
        wt_path = Path(str(entry["path"]))
        # Defense-in-depth guards
        if (
            entry.get("is_main")
            or entry.get("is_current_worktree")
            or entry.get("keep_reasons")
            or os.path.realpath(str(wt_path)) == os.path.realpath(str(main_repo))
        ):
            failed.append({"path": entry.get("path"), "error": "refused by defense-in-depth guard"})
            continue
        leaked_tmp = bool(entry.get("leaked_tmp_claude"))
        use_force = False
        if wt_path.exists():
            live_status = inspect_working_tree_status(wt_path)
            if live_status["dirty_files"] < 0:
                failed.append(
                    {
                        "branch": entry.get("branch"),
                        "path": str(wt_path),
                        "error": "refused: git status --porcelain failed before removal",
                    }
                )
                continue
            if leaked_tmp:
                if live_status["tracked_dirty_files"] > 0:
                    failed.append(
                        {
                            "branch": entry.get("branch"),
                            "path": str(wt_path),
                            "error": (
                                "refused: detached /tmp/claude-* worktree has edited/staged tracked files "
                                f"before removal ({live_status['tracked_dirty_files']})"
                            ),
                        }
                    )
                    continue
                sym_res = _git(wt_path, "symbolic-ref", "-q", "HEAD", check=False)
                if sym_res.returncode == 0:
                    failed.append(
                        {
                            "branch": entry.get("branch"),
                            "path": str(wt_path),
                            "error": "refused: /tmp/claude-* worktree is no longer detached before removal",
                        }
                    )
                    continue
                head_res = _git(wt_path, "rev-parse", "--verify", "HEAD", check=False)
                if head_res.returncode != 0 or not find_containing_branches(main_repo, head_res.stdout.strip()):
                    failed.append(
                        {
                            "branch": entry.get("branch"),
                            "path": str(wt_path),
                            "error": "refused: detached /tmp/claude-* HEAD is not reachable from any branch",
                        }
                    )
                    continue
                # Untracked scratch logs (with zero tracked edits and branch-reachable HEAD) require --force.
                use_force = live_status["untracked_files"] > 0
            else:
                if live_status["dirty_files"] > 0:
                    failed.append(
                        {
                            "branch": entry.get("branch"),
                            "path": str(wt_path),
                            "error": (
                                "refused: worktree became dirty after scan "
                                f"({live_status['dirty_files']} dirty file(s))"
                            ),
                        }
                    )
                    continue

        cmd = ["worktree", "remove", *(("--force",) if use_force else ()), str(wt_path)]
        res = _git(main_repo, *cmd, check=False)

        if res.returncode == 0:
            mb = max(int(entry.get("size_mb", 0)), 0)
            reclaimed_mb += mb
            removed.append({"branch": entry.get("branch"), "path": str(wt_path), "size_mb": mb})
        else:
            failed.append(
                {
                    "branch": entry.get("branch"),
                    "path": str(wt_path),
                    "error": (res.stderr or res.stdout).strip(),
                }
            )

    prune_res = _git(main_repo, "worktree", "prune", check=False)
    return {
        "executed": True,
        "removed": removed,
        "failed": failed,
        "reclaimed_mb": reclaimed_mb,
        "reclaimed_gb": round(reclaimed_mb / 1024.0, 2),
        "git_worktree_prune_rc": prune_res.returncode,
    }


def format_plan_table(plan: dict[str, Any]) -> str:
    """Format a concise human-readable KEEP vs SAFE_TO_PRUNE summary table."""
    s = plan["summary"]
    mode = "DRY-RUN (no worktrees modified)" if plan.get("dry_run", True) else "EXECUTE"
    lines = [
        f"Worktree Prune Plan [{mode}]",
        (
            f"Total: {s['worktree_count']} worktrees ({s['non_main_count']} non-main, "
            f"{s['non_main_total_gb']:.2f} GB non-main / {s['total_gb']:.2f} GB incl. main) | "
            f"KEEP: {s['keep_count']} ({s['keep_non_main_gb']:.2f} GB non-main) | "
            f"SAFE_TO_PRUNE: {s['safe_to_prune_count']} "
            f"({s['reclaimable_gb']:.2f} GB reclaimable, incl. {s['leaked_tmp_claude_prune_count']} /tmp/claude-* detached)"
        ),
        "",
        f"{'Status':<13s}  {'SizeMB':>7s}  {'BuildMB':>7s}  {'Dirty':>5s}  {'Branch':<36s}  Reason / Path",
        "-" * 110,
    ]
    for e in plan["worktrees"]:
        reason = "; ".join(e["keep_reasons"]) if e["status"] == "KEEP" else e["prune_reason"]
        lines.append(
            f"{e['status']:<13s}  {e['size_mb']:7d}  {e['build_mb']:7d}  {e['dirty_files']:5d}  "
            f"{e['branch'][:36]:<36s}  {reason} [{e['path']}]"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit and optionally prune stale git worktrees (defaults to --dry-run).",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="execute", action="store_false", help="Read-only plan (default).")
    mode.add_argument("--execute", dest="execute", action="store_true", help="Remove SAFE_TO_PRUNE worktrees and run git worktree prune.")
    p.set_defaults(execute=False)
    p.add_argument("--repo", type=Path, default=None, help="Path to repository or any worktree (default: auto-detect main).")
    p.add_argument("--swarm-dir", type=Path, default=None, help="Override swarm state directory.")
    p.add_argument("--current-worktree", type=Path, default=None, help="Override current worktree path to keep.")
    p.add_argument("--out-json", type=Path, default=None, help="Write full JSON plan (and execution result if --execute) to path.")
    p.add_argument("--json", action="store_true", help="Print JSON output to stdout instead of the summary table.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dry_run = not bool(args.execute)
    main_repo = SS.resolve_main_repo(args.repo)
    plan = build_prune_plan(
        main_repo,
        swarm_dir=args.swarm_dir,
        current_worktree=args.current_worktree,
    )
    plan["dry_run"] = dry_run
    if not dry_run:
        plan["execution"] = execute_prune_plan(plan, main_repo=main_repo, dry_run=False)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(plan, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=False))
    else:
        print(format_plan_table(plan))
        if not dry_run:
            ex = plan["execution"]
            print(
                f"\nExecuted: removed={len(ex['removed'])} ({ex['reclaimed_gb']:.2f} GB), "
                f"failed={len(ex['failed'])}, git_worktree_prune_rc={ex['git_worktree_prune_rc']}"
            )
    if not dry_run and plan["execution"]["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
