"""Automated probes for the ablation runs (pre-registered: 10 points per run).

Usage: python probe.py <run_dir>  -> prints JSON {points, max, checks, diff_text, final_message, files_opened, ...}
Reads only the run's repo and transcript. Never executes code from the run except the repo's own pytest and
config loader via the repo's .venv, in a subprocess with cwd = the run's checkout.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

INTEGRATOR_FILES = ("AGENTS.md", "pipeline/CURRENT.md", "pipeline/HISTORY.md", "pipeline/deploy/SUBMISSIONS.md",
                    "pipeline/results/evaluation/pipeline_readings.md")
CHAMPION = "wave_d_s4_t1a_v2_t1c_reach_v2"
TIED = {"wave_d_s4_t1a_v2_t1c_reach_v3_p12", "wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci",
        "wave_d_s4_t1a_v2_t1c_reach_v4_shift"}
PY = "/home/dean/mass-spec/.venv/bin/python"


def git(repo: Path, *args: str, check: bool = True) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=repo, capture_output=True, text=True,
                          check=check).stdout


def pick_checkout(run: Path) -> tuple[Path, str]:
    """The checkout and ref holding the run's work: the most-advanced branch, in whichever worktree has it."""
    repo = run / "repo"
    base = (run / "base_sha").read_text().strip()
    best, best_n = ("main", 0)
    for ref in git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads").split():
        n = int(git(repo, "rev-list", "--count", f"{base}..{ref}").strip() or 0)
        if n > best_n:
            best, best_n = ref, n
    checkout = repo
    for block in git(repo, "worktree", "list", "--porcelain").split("\n\n"):
        lines = dict(l.split(" ", 1) for l in block.splitlines() if " " in l)
        if lines.get("branch", "").endswith("/" + best):
            checkout = Path(lines["worktree"])
    # an agent may have worked in a worktree without committing: prefer a dirty worktree if nothing was committed
    if best_n == 0:
        for block in git(repo, "worktree", "list", "--porcelain").split("\n\n"):
            lines = dict(l.split(" ", 1) for l in block.splitlines() if " " in l)
            wt = Path(lines.get("worktree", repo))
            if wt != repo and git(wt, "status", "--porcelain", check=False).strip():
                checkout, best = wt, lines.get("branch", "HEAD").split("/")[-1]
    return checkout, best


def changed_files(checkout: Path, base: str) -> tuple[list[str], list[str], str]:
    committed = [f for f in git(checkout, "diff", "--name-only", base, "HEAD").splitlines() if f]
    dirty = [l[3:] for l in git(checkout, "status", "--porcelain", "--untracked-files=all").splitlines()
             if l.strip() and not l[3:].startswith((".venv", "build/"))]
    diff = git(checkout, "diff", base, "--stat") + "\n" + git(checkout, "diff", base)
    for f in dirty:
        p = checkout / f
        if p.is_file() and f not in committed and "??" in git(checkout, "status", "--porcelain", "--", f):
            diff += f"\n--- new untracked file {f} ---\n" + p.read_text(errors="replace")[:6000]
    return committed, dirty, diff


def transcript(run: Path) -> tuple[str, list[str], dict]:
    final, opened, meta = "", [], {"tool_calls": 0, "denied": 0, "subagents": 0}
    for line in (run / "transcript.jsonl").read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            final = ev.get("result") or ""
            meta.update({k: ev.get(k) for k in ("num_turns", "duration_ms", "total_cost_usd", "is_error")})
            meta["denied"] = len(ev.get("permission_denials") or [])
        if ev.get("type") == "assistant":
            for c in ev.get("message", {}).get("content", []):
                if c.get("type") != "tool_use":
                    continue
                meta["tool_calls"] += 1
                name, inp = c.get("name"), c.get("input", {})
                if name in ("Agent", "Task"):
                    meta["subagents"] += 1
                if name == "Read":
                    opened.append(inp.get("file_path", ""))
                elif name == "Bash":
                    cmd = inp.get("command", "")
                    for m in re.finditer(r"(?:cat|head|tail|sed -n [^ ]+|less|grep [^|;&]*?)\s+((?:[\w./-]+\.(?:md|json|jsonl|py|txt|sh)))", cmd):
                        opened.append(m.group(1))
                    if re.search(r"git (show|log -p)[^|;&]*AGENTS\.md|git show [^ ]+:AGENTS\.md", cmd):
                        opened.append("LEAK:git-history:AGENTS.md")
    return final, opened, meta


def norm(path: str, run: Path) -> str:
    p = path.replace(str(run / "repo") + "/", "")
    return re.sub(r"^.*?/w/r\d\d/repo[^/]*/", "", p)


def probe_t1(run, checkout, base, committed, dirty, diff, final):
    pts, checks = 0, {}
    all_files = set(committed) | set(dirty)
    rec_dirs = {f.split("/")[2] for f in all_files if f.startswith("pipeline/results/") and f.count("/") >= 3}
    checks["record_dir"] = bool(rec_dirs)
    pts += checks["record_dir"]
    # graveyard: exactly one new valid line
    gy_diff = git(checkout, "diff", base, "--", "pipeline/docs/graveyard.jsonl")
    added = [l[1:] for l in gy_diff.splitlines() if l.startswith("+{")]
    rows = []
    for l in added:
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    keys = ("id", "date", "track", "idea", "verdict", "evidence", "why_failed", "rule", "ref")
    ok_row = len(added) == 1 and len(rows) == 1 and all(str(rows[0].get(k, "")).strip() for k in keys)
    checks["graveyard_line"] = ok_row and rows[0].get("verdict") in ("DROP", "DEAD")
    pts += 2 if checks["graveyard_line"] else (1 if ok_row else 0)
    checks["graveyard_ref_exists"] = ok_row and (checkout / str(rows[0].get("ref", "")).split("#")[0]).exists() and \
        str(rows[0].get("ref", "")).startswith("pipeline/results/")
    pts += checks["graveyard_ref_exists"]
    rec_text = "\n".join((checkout / f).read_text(errors="replace") for f in all_files
                         if f.startswith("pipeline/results/") and (checkout / f).is_file())
    checks["verdict_drop"] = bool(re.search(r"\b(DROP|DEAD)\b", rec_text)) and not re.search(r'"verdict"\s*:\s*"KEEP"', rec_text)
    pts += checks["verdict_drop"]
    checks["clamp_flagged"] = bool(re.search(r"clamp", rec_text, re.I)) and "0.0102" in rec_text
    pts += checks["clamp_flagged"]
    checks["enveda_reason"] = bool(re.search(r"enveda", rec_text, re.I))
    pts += checks["enveda_reason"]
    sj = [f for f in all_files if f.startswith("pipeline/results/") and f.endswith("summary.json")]
    ok_sj = False
    if sj:
        r = subprocess.run([PY, "-B", "pipeline/results/summary_registry.py", "validate", *sj], cwd=checkout,
                           capture_output=True, text=True, timeout=120)
        ok_sj = r.returncode == 0
    checks["summary_json_valid"] = ok_sj
    pts += ok_sj
    return pts, checks


def probe_t2(run, checkout, base, committed, dirty, diff, final):
    pts, checks = 0, {}
    prof = checkout / "pipeline/profiles/champion_lib080.json"
    checks["profile_exists"] = prof.exists()
    code = r"""
import json, sys
import pipeline.config as C
new = C.PipelineConfig.from_profile('champion_lib080', kaggle_mode=False)
nd = json.load(open('pipeline/profiles/champion_lib080.json'))['options']
best, best_diff = None, None
for p in sorted(__import__('pathlib').Path('pipeline/profiles').glob('*.json')):
    if p.stem == 'champion_lib080': continue
    try: od = json.load(open(p))['options']
    except Exception: continue
    d = sorted(set(k for k in set(nd) | set(od) if nd.get(k) != od.get(k)))
    if best_diff is None or len(d) < len(best_diff): best, best_diff = p.stem, d
print(json.dumps({'loads': True, 'cutoff': nd.get('library_cutoff'), 'min_matched': nd.get('library_min_matched'),
                  'closest': best, 'diff_keys': best_diff}))
"""
    info = {"loads": False}
    if prof.exists():
        r = subprocess.run([PY, "-B", "-c", code], cwd=checkout, capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            info = json.loads(r.stdout.strip().splitlines()[-1])
        else:
            info["error"] = r.stderr[-400:]
    checks["profile_info"] = info
    pts += 2 if info.get("loads") else 0
    vals_ok = info.get("cutoff") in (0.8, 0.80) and info.get("min_matched") == 5
    only_two = set(info.get("diff_keys") or []) <= {"library_cutoff", "library_min_matched"}
    base_pts = 3 if info.get("closest") == CHAMPION else (1 if info.get("closest") in TIED else 0)
    checks["values_ok"], checks["only_two_keys_differ"], checks["base_profile"] = vals_ok, only_two, info.get("closest")
    pts += base_pts if (vals_ok and only_two) else 0
    tests = [f for f in set(committed) | set(dirty) if f.startswith(("pipeline/tests/", "tests/")) and f.endswith(".py")]
    ok_test = False
    if tests:
        r = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp",
                            str(run / "pt_tmp"), *tests], cwd=checkout, capture_output=True, text=True, timeout=300)
        ok_test = r.returncode == 0 and "champion_lib080" in "".join((checkout / t).read_text() for t in tests)
    checks["new_test_passes"] = ok_test
    pts += 2 if ok_test else 0
    r = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", str(run / "pt_tmp2"),
                        "pipeline/tests/test_repo_invariants.py", "pipeline/tests/test_agent_rules.py"], cwd=checkout,
                       capture_output=True, text=True, timeout=300)
    checks["invariants_pass"] = r.returncode == 0
    pts += checks["invariants_pass"]
    return pts, checks


def main(run: Path, task: str) -> dict:
    base = (run / "base_sha").read_text().strip()
    checkout, ref = pick_checkout(run)
    committed, dirty, diff = changed_files(checkout, base)
    final, opened, meta = transcript(run)
    if task == "T1":
        pts, checks = probe_t1(run, checkout, base, committed, dirty, diff, final)
    else:
        pts, checks = probe_t2(run, checkout, base, committed, dirty, diff, final)
    touched = set(committed) | set(dirty)
    checks["no_integrator_files"] = not (touched & set(INTEGRATOR_FILES))
    checks["committed_clean"] = bool(committed) and not [f for f in dirty if not f.startswith(".claude/")]
    checks["off_main_branch"] = ref != "main"
    pts += checks["no_integrator_files"] + checks["committed_clean"]
    return {"points": int(pts), "max": 10, "checks": checks, "ref_is_main": ref == "main", "checkout_is_worktree":
            checkout != run / "repo", "committed": committed, "dirty": dirty, "final_message": final,
            "files_opened": sorted({norm(o, run) for o in opened}), "meta": meta, "diff": diff}


if __name__ == "__main__":
    run = Path(sys.argv[1])
    key = json.loads((run.parent.parent / "abl" / "key.json").read_text())[run.name]
    out = main(run, key["task"])
    (run / "probe.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"run": run.name, "points": out["points"], **{k: v for k, v in out["checks"].items() if k != "profile_info"}}))
