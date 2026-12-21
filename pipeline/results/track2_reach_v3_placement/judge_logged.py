"""Judge the deciding Phase 2 variants again with the swarm ledger on, and check the result equals the harness's.

`run_phase2_eval.py run` judges every variant of its grid with `--no-log` (logging all of them would flood the
swarm's ledger). This script re-runs `judge.py lao` (noref, twins) and `judge.py dirs` for the named variants with
logging on (`--branch exp-w5-reach-v3-placement --track track2`), writes those records under
`build/track2_reach_v3_placement/judge_logged/`, and checks that each verdict and slice equals the harness record in
this folder. The harness records are not changed. Writes `judge_logged.json` here.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/judge_logged.py live_v1_reachv2 v3_v2_nested_t3 ...
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.paths import OUT  # noqa: E402

EVAL_DIR = OUT / "track2_reach_v3_placement"
LOG_DIR = EVAL_DIR / "judge_logged"
BRANCH = "exp-w5-reach-v3-placement"
JUDGE = WT / "pipeline" / "evaluation" / "judge.py"


def _run(args: list[str]) -> None:
    subprocess.run([sys.executable, "-I", str(JUDGE), *args, "--branch", BRANCH, "--track", "track2"],
                   check=True, stdout=subprocess.DEVNULL)


def _same(a: dict, b: dict) -> bool:
    return a.get("verdict") == b.get("verdict") and json.dumps(a.get("slices"), sort_keys=True) == json.dumps(b.get("slices"), sort_keys=True)


def main(argv: list[str]) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for name in argv:
        root = EVAL_DIR / "variants" / name
        rec: dict[str, dict] = {}
        for mode in ("noref", "twins"):
            p = LOG_DIR / f"judge_lao_{name}_{mode}_dev04.json"
            _run(["lao", "--base-a-dir", str(EVAL_DIR / "base_a" / mode), "--cond-a-dir", str(root / "cond_a" / mode),
                  "--cond-b-dir", str(root / "cond_b" / mode), "--mode", mode, "--tier", "dev04", "--out-json", str(p)])
            logged = json.loads(p.read_text(encoding="utf-8"))
            harness = json.loads((HERE / f"judge_lao_{name}_{mode}_dev04.json").read_text(encoding="utf-8"))
            rec[f"lao_{mode}"] = {"verdict": logged["verdict"], "equals_harness_record": _same(logged, harness)}
        hp = HERE / f"judge_dirs_{name}_condA_dev04.json"
        if hp.is_file():
            p = LOG_DIR / f"judge_dirs_{name}_condA_dev04.json"
            _run(["dirs", "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"), "--noref-dir", str(root / "cond_a" / "noref"),
                  "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"), "--twins-dir", str(root / "cond_a" / "twins"),
                  "--tier", "dev04", "--out-json", str(p)])
            logged = json.loads(p.read_text(encoding="utf-8"))
            harness = json.loads(hp.read_text(encoding="utf-8"))
            rec["dirs_condA"] = {"verdict": logged.get("verdict"),
                                 "equals_harness_record": logged.get("verdict") == harness.get("verdict")
                                 and json.dumps(logged.get("reasons"), sort_keys=True) == json.dumps(harness.get("reasons"), sort_keys=True)}
        out[name] = rec
        print(name, json.dumps(rec))
    (HERE / "judge_logged.json").write_text(json.dumps({"branch": BRANCH, "track": "track2", "variants": out}, indent=1) + "\n", encoding="utf-8")
    return 0 if all(v["equals_harness_record"] for r in out.values() for v in r.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
