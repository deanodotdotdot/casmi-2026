"""Check that every existing profile resolves to the same options on this branch as on `main`.

Runs `pipeline/config.py` of the main checkout (read-only: `python -B -I`, nothing is written there) and of this
worktree on every profile of `main`, in local mode (`to_stage_kwargs(include_defaults=True)`, every option with its
default) and in Kaggle mode (`to_stack_options()`, the notebook's non-default options). The four new tier options must be
None on the branch; every other option must be equal (paths compared after the inputs folder is replaced by `$INPUTS` and the checkout root by `$ROOT`).
Writes `profile_parity_main.json` here.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/profile_parity_main.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
MAIN = Path("/home/dean/mass-spec")
TIER_KEYS = ("deep_reach_specialist_tier3_prob", "deep_reach_specialist_tier3_margin",
             "deep_reach_specialist_tier2_prob", "deep_reach_specialist_tier2_margin")

DUMP = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import pipeline.config as CFG
root = sys.argv[1]
out = {}
for name in json.loads(sys.argv[2]):
    loc = CFG.PipelineConfig.from_profile(name).to_stage_kwargs(include_defaults=True)
    try:
        kag = CFG.PipelineConfig.from_profile(name, kaggle_mode=True).to_stack_options()
    except Exception as exc:
        kag = {"_error": type(exc).__name__ + ": " + str(exc).replace(root, "$ROOT")}
    from pipeline.paths import INPUTS
    norm = lambda d: json.loads(json.dumps(d, default=str).replace(str(INPUTS), "$INPUTS").replace(root, "$ROOT"))
    out[name] = {"local": norm(loc), "kaggle": norm(kag)}
print(json.dumps(out))
"""


def _dump(checkout: Path, names: list[str]) -> dict:
    r = subprocess.run([sys.executable, "-B", "-I", "-c", DUMP, str(checkout), json.dumps(names)],
                       cwd=checkout, check=True, capture_output=True, text=True)
    return json.loads(r.stdout)


def main() -> int:
    names = sorted(p.stem for p in (MAIN / "pipeline" / "profiles").glob("*.json"))
    on_main, on_branch = _dump(MAIN, names), _dump(WT, names)
    res: dict[str, dict] = {}
    for n in names:
        b_loc = dict(on_branch[n]["local"])
        tiers = {k: b_loc.pop(k, "absent") for k in TIER_KEYS}
        diff_loc = sorted(k for k in set(b_loc) | set(on_main[n]["local"]) if b_loc.get(k) != on_main[n]["local"].get(k))
        diff_kag = sorted(k for k in set(on_branch[n]["kaggle"]) | set(on_main[n]["kaggle"])
                          if on_branch[n]["kaggle"].get(k) != on_main[n]["kaggle"].get(k))
        res[n] = {"tier_options_on_branch": tiers, "local_differences": diff_loc, "kaggle_differences": diff_kag,
                  "n_local_options": len(b_loc), "n_kaggle_options": len(on_branch[n]["kaggle"])}
    ok = all(not r["local_differences"] and not r["kaggle_differences"]
             and all(v is None for v in r["tier_options_on_branch"].values()) for r in res.values())
    out = {"main_checkout": str(MAIN), "profiles": len(names), "all_identical": ok, "per_profile": res}
    (HERE / "profile_parity_main.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(names)} profiles of main; identical on the branch (tier options None): {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
