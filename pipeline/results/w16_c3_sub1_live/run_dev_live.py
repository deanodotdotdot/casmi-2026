"""Run the live ranking stage with the placer on `make_dev_subset.py`'s trees (CPU, 0 CU), one tree at a time.

Per tree (condition x dataset): a copy of the bundle config with `debug_dir` set (the episode tables for
`parity.py`), then `pipeline/isomer_rank/stage.py --profile <profile> --set c3_placer_config=<copy> --hide
hide_noref.parquet`. The deep-reach list (the base) and the placer's list come from the same run: the debug tables
hold the base (`base_json`) and the final list (`final_json`) of every episode, and the stage writes the final list.
Wall time and peak RSS per tree go to `<tree>/run.json`.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_c3_sub1_live/run_dev_live.py --tag p8 \
        [--config pipeline/results/w16_c3_sub1_live/c3_placer_sub1_reach.json] [--suffix reach]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p8")
    ap.add_argument("--profile", default="w16_sub1_c3_placer")
    ap.add_argument("--config", default=str(HERE / "c3_placer_sub1_reach.json"))
    ap.add_argument("--suffix", default="reach")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated condition/dataset trees")
    a = ap.parse_args(argv)
    root = OUT / "w16_c3_sub1_live" / f"dev_{a.tag}"
    man = json.loads((root / "manifest.json").read_text())
    base_cfg = json.loads(Path(a.config).read_text())
    cfg_dir = Path(a.config).resolve().parent
    for tree in man["trees"]:
        if a.only and tree not in a.only.split(","):
            continue
        d = root / tree
        dbg = d / f"debug_{a.suffix}" if a.suffix != "reach" else d / "debug"
        cfg = dict(base_cfg)
        cfg["debug_dir"] = str(dbg)
        # Relative file names stay resolvable: the copy names the checkpoint by the same $INPUTS path or absolute.
        if not str(cfg["checkpoint"]).startswith(("$INPUTS/", "$ROOT/", "/")):
            cfg["checkpoint"] = str(cfg_dir / cfg["checkpoint"])
        gens = {k: dict(v) for k, v in (cfg.get("generators") or {}).items()}
        for g in gens.values():
            if g.get("enabled"):
                g["emulate_file"] = str(d / "emulate.json")  # parity runs only: the offline condition's exclusions
                for k, v in list(g.items()):
                    if k.endswith("_file") and not str(v).startswith(("$INPUTS/", "$ROOT/", "/")):
                        g[k] = str(cfg_dir / v)
        cfg["generators"] = gens
        cfg["emulate_file"] = str(d / "emulate.json")  # parity runs only (AnaCross relatives, two-hop parents)
        if (d / "spectra_up16.parquet").is_file():
            cfg["w13c1_spectra_file"] = str(d / "spectra_up16.parquet")
        cp = d / f"c3_config_{a.suffix}.json"
        cp.write_text(json.dumps(cfg, indent=1) + "\n")
        out = d / f"isomer_rank_{a.suffix}"
        cmd = [sys.executable, "-I", str(ROOT / "pipeline/isomer_rank/stage.py"), "--candidates", str(d / "formula_to_isomer"),
               "--spectra", str(d / "spectra.parquet"), "--out", str(out), "--hide", str(d / "hide_noref.parquet"),
               "--profile", a.profile, "--set", f"c3_placer_config={cp}", "--processes", str(a.processes)]
        t0 = time.time()
        with open(d / f"run_{a.suffix}.log", "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        rec = {"tree": tree, "returncode": rc, "seconds": round(time.time() - t0, 1),
               "peak_rss_gb_children_max": round(ru.ru_maxrss / 2**20, 2), "cmd": cmd}
        (d / f"run_{a.suffix}.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("tree", "returncode", "seconds", "peak_rss_gb_children_max")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
