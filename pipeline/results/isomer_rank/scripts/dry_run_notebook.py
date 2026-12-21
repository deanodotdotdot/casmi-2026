"""A dry run of the Kaggle notebook for one set of weights on the whole public test file, as the notebook would run it
from code.zip (branch ship-obtainable, 18 November 2026; after dry_run_subset.py of branch submit-combined).

It runs pipeline/deploy/notebook.py itself (its WEIGHTS line set as kaggle_upload.py notebook sets it) in a fresh
interpreter pinned to --cpus (4, Kaggle's count), with:
  - the code from build/kaggle/code/code.zip, extracted by the notebook's own main into a fresh directory (whose
    pipeline/paths.py then finds no build/: no GLACIER store, no cache, no default table, as on Kaggle),
  - the checkpoints and GLACIER's checkpoint found in build/kaggle/ranker/ (as kaggle_upload.py prepare --weights
    assembled it) and copied by the notebook's own logic into one directory,
  - npobt's table found in a stand-in input directory OUTSIDE the checkout's build/ (--input-dir; a copy of
    build/kaggle/obtainable/coconut_obtainable.parquet), for a set with npobt,
  - RDKit from the cp312 wheel of the ranker directory, installed offline into a fresh directory, first on the path,
  - PIPELINE_LOCAL_SIMULATIONS=off: GLACIER simulates every shortlisted structure, as on Kaggle.
The stand-ins for the datasets under /kaggle/input are one directory each; the notebook's `find` looks in them. Then
the submission's own check with RDKit parsing, and the file's SHA-256 against --compare (another run's submission.csv).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/dry_run_notebook.py SET --input-dir DIR [--compare CSV]
      # first: pipeline/deploy/kaggle_upload.py prepare --weights SET; writes build/dryrun_notebook/ and
      # pipeline/results/isomer_rank/dry_run_notebook_<SET>.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--input-dir", required=True, help="a directory outside build/ for the stand-in datasets of the test file and npobt's table")
ap.add_argument("--cpus", default="0,1,2,3")
ap.add_argument("--compare", default=None, help="another run's submission.csv, compared byte for byte")
a = ap.parse_args()

WT = Path(__file__).resolve().parents[4]  # this checkout
sys.path.insert(0, str(WT))
from pipeline import paths  # noqa: E402

MAIN = paths.main_checkout() or WT  # data/ is the main checkout's
INPUTS = paths.INPUTS
DR = WT / "build" / "dryrun_notebook"
if DR.exists():
    shutil.rmtree(DR)
DR.mkdir(parents=True)
os.environ["PIPELINE_LOCAL_SIMULATIONS"] = "off"
os.environ.pop("PIPELINE_SIMULATION_CACHE", None)
sys.path.insert(0, str(WT / "pipeline" / "deploy"))
import kaggle_upload  # noqa: E402

inp = Path(a.input_dir).resolve()
if inp.is_relative_to(WT / "build") or inp.is_relative_to(INPUTS.resolve()):
    sys.exit(f"--input-dir {inp} must be outside the checkouts' build/")
competition, obtainable = inp / "competition", inp / "obtainable"
for d in (competition, obtainable):
    d.mkdir(parents=True, exist_ok=True)
shutil.copyfile(MAIN / "data" / "competition" / "test.parquet", competition / "test.parquet")
dirs = [competition, INPUTS / "formula_to_isomer" / "index", INPUTS / "isomer_rank" / "reference", kaggle_upload.CODE, kaggle_upload.RANKER_DATASET,
        INPUTS / "isomer_rank" / "analogue"]
if kaggle_upload.notebook_set(a.weights).get("npobt"):
    shutil.copyfile(kaggle_upload.OBTAINABLE_DATASET / "coconut_obtainable.parquet", obtainable / "coconut_obtainable.parquet")
    dirs.append(obtainable)
print("stand-ins for /kaggle/input:\n  " + "\n  ".join(map(str, dirs)), flush=True)

src = DR / "notebook_cell.py"  # the notebook's source with its WEIGHTS line, as kaggle_upload.py notebook writes it
src.write_text(kaggle_upload.notebook_source(a.weights))
print([line for line in src.read_text().splitlines() if line.startswith("WEIGHTS = ")][0], flush=True)

rdkit_dir = Path(tempfile.mkdtemp(prefix="rdkit-wheel-", dir=DR))
subprocess.run(["/usr/bin/python3", "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", "--find-links", str(kaggle_upload.RANKER_DATASET),
                "--target", str(rdkit_dir), "--python-version", "3.12", "--only-binary=:all:", "--platform", "manylinux_2_28_x86_64",
                f"rdkit=={kaggle_upload.RDKIT_VERSION}"], check=True)

DRIVER = r'''
import json, os, shutil, sys, types, importlib.util
from pathlib import Path
src_file, rdkit_dir, cpus, out_root, dirs_json = sys.argv[1:6]
os.sched_setaffinity(0, [int(x) for x in cpus.split(",")])
sys.path.insert(0, rdkit_dir)
nb = types.ModuleType("kaggle_notebook")
nb.__file__ = src_file
exec(compile(open(src_file).read(), src_file, "exec"), nb.__dict__)
dirs = [Path(d) for d in json.loads(dirs_json)]  # stand-ins for the datasets under /kaggle/input, one directory each
nb.find = lambda name: sorted(d / name for d in dirs if (d / name).exists())
out_root = Path(out_root)
nb.WORK, nb.OUT, nb.CODE = out_root / "working", out_root / "tmp_pipeline", out_root / "working" / "code"
nb.WORK.mkdir(parents=True, exist_ok=True)
def to_tmp(src, name):
    if src.is_file():
        (out_root / "tmp" / name).mkdir(parents=True, exist_ok=True)
        dst = Path(shutil.copyfile(src, out_root / "tmp" / name / src.name))
        print(f"copied {src.name} to {dst}", flush=True)
        return dst
    print(f"the {name} read in place at {src} (the dry run copies no directory)", flush=True)
    return src
nb.to_tmp = to_tmp
nb.main()
rec = json.load(open(out_root / "tmp_pipeline" / "isomer_rank" / "record.json"))
info = {"rdkit_found_at": importlib.util.find_spec("rdkit").origin, "pipeline_from": sys.modules["pipeline"].__file__,
        "ranker_arg_dir": sorted(p.name for p in (out_root / "tmp" / "ranker").iterdir()),
        "natural_product_flags": rec["config"].get("natural_product_flags")}
assert info["rdkit_found_at"].startswith(rdkit_dir), info
assert info["pipeline_from"].startswith(str(nb.CODE)), info
json.dump(info, open(out_root / "working" / "dry_run_info.json", "w"), indent=1)
print(info, flush=True)
'''
t0 = time.time()
r = subprocess.run([str(WT / ".venv" / "bin" / "python"), "-I", "-c", DRIVER, str(src), str(rdkit_dir), a.cpus, str(DR), json.dumps([str(d) for d in dirs])],
                   stdout=open(DR / "notebook.log", "w"), stderr=subprocess.STDOUT, cwd=str(DR))
wall = time.time() - t0
print(f"notebook run exit {r.returncode}, wall {wall:.0f} s", flush=True)
if r.returncode:
    sys.exit(f"the run failed: see {DR / 'notebook.log'}")

from pipeline import submission  # noqa: E402

out = DR / "tmp_pipeline"
s = submission.guesses(out / "isomer_rank")
submission.check(s, competition / "test.parquet", True)  # the submission's own check, every guess parsed in RDKit
csv = DR / "working" / "submission.csv"
rec = json.loads((out / "isomer_rank" / "record.json").read_text())
sim = rec["config"].get("simulated") or {}
res = {"weights": a.weights, "how": "notebook.py from code.zip, 4 pinned CPUs, no GLACIER store or cache, the stand-in datasets: " + ", ".join(map(str, dirs)),
       "molecules": len(s), "wall_s": round(wall, 1), "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
       "fallback": int((s.smiles == submission.FALLBACK).sum()), "checked_with_rdkit": True, "weights_set": rec["config"]["weights_set"],
       "timing_s": rec["timing_s"], "glacier": {"structures": sim.get("structures"), "from_the_stores": sim.get("from_the_stores"),
                                                              **{k: (sim.get("simulation") or {}).get(k) for k in ("simulated_here", "raised", "empty")}},
       "natural_product_flags": rec["config"].get("natural_product_flags"), "code_json_commit": json.loads((kaggle_upload.CODE / "code.json").read_text())["git_commit"],
       "info": json.loads((DR / "working" / "dry_run_info.json").read_text()), "working": sorted(p.name for p in (DR / "working").iterdir() if p.is_file())}
if a.compare:
    other = Path(a.compare).read_bytes()
    res["compare"] = {"file": a.compare, "sha256": hashlib.sha256(other).hexdigest(), "equal": other == csv.read_bytes()}
(DR / "dry_run_notebook.json").write_text(json.dumps(res, indent=1) + "\n")
(WT / "pipeline" / "results" / "isomer_rank" / f"dry_run_notebook_{a.weights}.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
