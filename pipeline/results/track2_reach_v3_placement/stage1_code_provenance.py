"""Show that the Stage-1 runs used the code of the reviewed commit (pre-run review, condition 5).

The four Stage-1 runs started at 16:34 to 16:37 (local time, 2 December 2026), before the first commit of the
branch (67ac8db4, 16:44) and before the reviewed commit (991469ee). This script compares, with git and `ast`:

1. every module-level definition of `build_reach_pool.py` at 67ac8db4 and at 991469ee (the run used the 67ac8db4
   text: the file was last written at 16:32:24, before the runs, and next at 19:33; see the README);
2. `deep_reach_wide.py` at 67ac8db4, at 991469ee and on disk (last written at 16:33:48, before the runs);
3. the files the branch changes against `main`, against the `pipeline` modules Stage-1 imports.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/stage1_code_provenance.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
RUN_COMMIT = "67ac8db4"
REVIEWED = "991469ee"
BRP = "pipeline/results/track2_reach_v3_placement/build_reach_pool.py"
DRW = "pipeline/isomer_rank/deep_reach_wide.py"
STAGE1_ENTRY = ("run_stage1", "_seeds_from_df", "_raw_rows", "_filter_seeds_with_ens4", "gen_path", "_log",
                "WIDE_CFG", "UNIFIED_CFG", "UNIFIED_RECALL_SWEEP", "POOL_FILES", "MODES", "CACHE_DIR", "STAGE1_DIR")


def _git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=WT, check=True, capture_output=True, text=True).stdout


def _defs(src: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out[f"import:{ast.dump(node)}"] = ast.dump(node)
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    a, b = _defs(_git("show", f"{RUN_COMMIT}:{BRP}")), _defs(_git("show", f"{REVIEWED}:{BRP}"))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    drw_run, drw_rev = _git("show", f"{RUN_COMMIT}:{DRW}"), _git("show", f"{REVIEWED}:{DRW}")
    drw_disk = (WT / DRW).read_text(encoding="utf-8")
    branch_files = sorted(_git("diff", "--name-only", f"main...{REVIEWED}").split())
    branch_pipeline_modules = [f for f in branch_files if f.startswith("pipeline/") and f.endswith(".py")
                               and not f.startswith("pipeline/tests/") and not f.startswith("pipeline/results/")]
    imported_by_stage1 = sorted({
        n.module for src in (_git("show", f"{REVIEWED}:{BRP}"), drw_rev) for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("pipeline")
    })
    rec = {
        "run_commit": RUN_COMMIT, "reviewed_commit": REVIEWED,
        "build_reach_pool": {
            "changed_definitions": changed, "added_definitions": added, "removed_definitions": removed,
            "stage1_entry_points_unchanged": all(k in a and k in b and a[k] == b[k] for k in STAGE1_ENTRY),
            "stage1_entry_points": list(STAGE1_ENTRY),
        },
        "deep_reach_wide": {
            "sha256_run_commit": _sha(drw_run), "sha256_reviewed": _sha(drw_rev), "sha256_disk": _sha(drw_disk),
            "identical": _sha(drw_run) == _sha(drw_rev) == _sha(drw_disk),
        },
        "branch_changed_pipeline_modules": branch_pipeline_modules,
        "pipeline_modules_imported_by_stage1": imported_by_stage1,
        "note": ("build_reach_pool imports deep_reach_stage only inside run_export_tables (not Stage-1); "
                 "local_isomer_reranker is imported by neither file"),
    }
    out = HERE / "stage1_code_provenance.json"
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("build_reach_pool", "deep_reach_wide")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
