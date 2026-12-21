"""gap-ablate: eight single-family ablations of the champion's columns on the quick screen (6 November 2026).

Each family is one `rankers/quickscreen.py fit --drop <columns>` (no blocks, the base arm's 720 rounds, 8 threads) and
one `read`, run one after another (the thread count is a numeric, so nothing runs beside a fit). The families are
fixed by the manager's brief; the column names come from the base arm's fit.json. Outputs go to
build/quickscreen/ablate_<family>/ in this worktree; a finished family (screen.json exists) is never rerun.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_ablate/run.py [--stop-after EPOCH]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BASE = INPUT / "build/quickscreen/base"
OUT = ROOT / "build/quickscreen"
ORDER = ("documentation", "tier", "ranker", "mass_window", "fragments", "glacier", "analogue", "poolstruct")
EXPECTED = {"documentation": 4, "tier": 2, "ranker": 6, "mass_window": 3, "fragments": 26, "glacier": 7,
            "analogue": 12, "poolstruct": 22}
ALWAYS = ("order_score", "s4_rank", "lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "lib_n_rows",
          "lib_rank", "lib_above_cutoff", "n_spectra", "positive_share")


def families(features: list[str]) -> dict[str, list[str]]:
    """The brief's eight families, in the base arm's feature order; every column belongs to one family or to ALWAYS."""
    named = {"documentation": ["pop", "pop_pmid", "pop_patent", "n_taxa"], "tier": ["tier_b", "tier_factor"],
             "ranker": ["ranker_score", "ranker_z", "ranker_max", "ranker_min", "ranker_wmean", "window_margin"],
             "mass_window": ["mass_error_ppm", "window_size", "formula_group"]}
    prefixes = {"fragments": ("frag_", "frag2_"), "glacier": ("glacier_",), "analogue": ("analogue_",),
                "poolstruct": ("poolstruct_",)}
    out = {}
    for name in ORDER:
        cols = [f for f in features if (f in named[name] if name in named else f.startswith(prefixes[name]))]
        if len(cols) != EXPECTED[name] or (name in named and set(cols) != set(named[name])):
            raise SystemExit(f"{name}: {len(cols)} columns in the base arm, the brief names {EXPECTED[name]}")
        out[name] = cols
    used = [c for cols in out.values() for c in cols]
    if len(used) != len(set(used)) or set(features) - set(used) != set(ALWAYS):
        raise SystemExit("the families and the always-kept columns do not partition the base arm's features")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stop-after", type=float, default=0.0, help="do not start a family after this epoch time (the time box)")
    a = ap.parse_args()
    features = json.loads((BASE / "fit.json").read_text())["features"]
    fams = families(features)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablate_families.json").write_text(json.dumps(fams, indent=1) + "\n")
    tool = [sys.executable, "-I", str(ROOT / "rankers/quickscreen.py")]
    env = {**os.environ, "MASS_SPEC_INPUT_ROOT": str(INPUT)}
    for name in ORDER:
        out = OUT / f"ablate_{name}"
        if (out / "screen.json").exists():
            print(f"{name}: already read, skipped", flush=True)
            continue
        if a.stop_after and time.time() > a.stop_after:
            print(f"{name}: not started, the time box is used up", flush=True)
            break
        t0 = time.time()
        with open(OUT / f"ablate_{name}.log", "a") as logf:
            if not (out / "model.json").exists():
                if out.exists():
                    raise SystemExit(f"{out} exists without a model: an interrupted fit; move it aside by hand")
                subprocess.run(tool + ["fit", "--out", str(out), "--drop", *fams[name]], check=True, env=env,
                               stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
            subprocess.run(tool + ["read", "--out", str(out)], check=True, env=env, stdout=logf,
                           stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"{name}: {len(fams[name])} columns dropped, fitted and read in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
