"""Re-run the six MA-0C `judge.py lao` calls under strict-read guard v2 (6 Dec 2026, review #69 / #72).

The ranked lists are the ones the full nested run wrote (`nested_oof_report.json` -> `dev04.<mode>.ranked_dirs`);
nothing is refitted. Each call goes through `judge_dev_only.py` with the same arguments as
`run_nested_oof.run_judge`, overwriting `judge_lao_*_dev04.json` and its `.guard.json`. The script then checks
that every judge field except timestamps and git metadata equals the guard-v1 record from `git show HEAD:`.

Usage: `.venv/bin/python -I pipeline/results/w15_ma0c_reach_w13c1/regen_judge_receipts.py`
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RES = Path(__file__).resolve().parent
BRANCH = "rex-swarm/6-513da9/ma0c-reach-w13"
VOLATILE = {"timestamp", "created_at", "generated_at", "git", "git_commit", "git_sha", "commit", "elapsed_seconds", "elapsed_s", "branch_head"}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def main() -> int:
    rep = json.loads((RES / "nested_oof_report.json").read_text(encoding="utf-8"))
    pairs = {"ma0c_vs_w14_full": ("ma0c", "w14_full"), "ma0c_vs_0492": ("ma0c", "ref_0492"), "w14_full_vs_0492": ("w14_full", "ref_0492")}
    summary = []
    for mode in ("noref", "twins"):
        dirs = rep["dev04"][mode]["ranked_dirs"]
        for tag, (cand, base) in pairs.items():
            out = RES / f"judge_lao_{tag}_{mode}_dev04.json"
            rel = out.relative_to(ROOT).as_posix()
            old = json.loads(subprocess.run(["git", "--no-optional-locks", "show", f"HEAD:{rel}"], cwd=ROOT,
                                            capture_output=True, text=True, check=True).stdout)
            cmd = [sys.executable, "-I", str(RES / "judge_dev_only.py"), "lao", "--tier", "dev04", "--mode", mode,
                   "--cond-a-dir", dirs[cand][0], "--cond-b-dir", dirs[cand][1], "--branch", BRANCH, "--track", "track2",
                   "--out-json", str(out), "--no-log",
                   "--base-a-dir", dirs[base][0], "--base-b-dir", dirs[base][1], "--verdict-mode", "incremental"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(proc.stderr[-3000:])
                raise RuntimeError(f"judge failed for {tag} {mode}")
            new = json.loads(out.read_text(encoding="utf-8"))
            guard = json.loads(Path(str(out) + ".guard.json").read_text(encoding="utf-8"))
            same = _strip(new) == _strip(old)
            summary.append({"judge": out.name, "verdict": new.get("verdict"), "identical_to_guard_v1": same,
                            "external_check_read": guard["external_check_read"], "casmi_files_read": guard["casmi_files_read"],
                            "parquet_reads_without_row_predicate": len(guard["parquet_reads_without_row_predicate"]),
                            "non_parquet_opens": guard["non_parquet_opens"], "guarded_reads": guard["guarded_reads"]})
            print(json.dumps(summary[-1]))
    (RES / "judge_receipts_guard_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if all(s["identical_to_guard_v1"] and not s["external_check_read"] and s["casmi_files_read"] == 0 for s in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
