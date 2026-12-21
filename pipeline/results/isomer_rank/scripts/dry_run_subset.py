"""A short dry run of the Kaggle notebook for one set of weights, on a subset of the public test file's molecules.

It runs pipeline/deploy/notebook.py itself (its WEIGHTS line set as kaggle_upload.py notebook sets it) in a fresh
interpreter pinned to 4 CPUs, with:
  - the code from build/kaggle/code/code.zip (extracted by the notebook's own main into a fresh directory),
  - the checkpoints and GLACIER's checkpoint found in build/kaggle/ranker/ (as kaggle_upload.py prepare --weights
    assembled it) and copied by the notebook's own logic into one directory,
  - RDKit from the cp312 wheel of that directory, installed offline into a fresh directory, first on the path,
  - PIPELINE_LOCAL_SIMULATIONS=off: no store of this box, no cache; GLACIER simulates every structure, as on Kaggle.
In parallel, the same subset from the checkout (pipeline/submission.py) on 4 other CPUs. Then the submission's own check
with RDKit parsing, and the two files compared. Written for the submission of 17 November 2026 (branch submit-combined),
whose set names three checkpoints, which dry_run.py does not handle; its full dry run would have taken over 40 minutes.
The system Python is 3.14 on this box now, so the cp312 wheel is installed with pip's --python-version 3.12.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/dry_run_subset.py SET [--every 20]
      # first: pipeline/deploy/kaggle_upload.py prepare --weights SET; writes build/dryrun_subset/ and
      # pipeline/results/isomer_rank/dry_run_subset_<SET>.json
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
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--zip-cpus", default="0,1,2,3")
ap.add_argument("--checkout-cpus", default="4,5,6,7")
a = ap.parse_args()

WT = Path(__file__).resolve().parents[4]  # this checkout
sys.path.insert(0, str(WT))
from pipeline import paths  # noqa: E402

MAIN = paths.main_checkout() or WT  # data/ is the main checkout's
INPUTS = paths.INPUTS
DR = WT / "build" / "dryrun_subset"
if DR.exists():
    shutil.rmtree(DR)
(DR / "input").mkdir(parents=True)
os.environ["PIPELINE_LOCAL_SIMULATIONS"] = "off"
os.environ.pop("PIPELINE_SIMULATION_CACHE", None)
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "pipeline" / "deploy"))
import kaggle_upload  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# the subset: every Nth molecule of the sorted ids
t = pq.read_table(MAIN / "data" / "competition" / "test.parquet")
ids = sorted(set(t.column("molecule_id").to_pylist()))
keep = ids[:: a.every]
sub = t.filter(pc.is_in(t.column("molecule_id"), value_set=__import__("pyarrow").array(keep)))
test = DR / "input" / "test.parquet"
pq.write_table(sub, test)
print(f"subset: {len(keep)} molecules of {len(ids)}, {sub.num_rows} spectra of {t.num_rows}", flush=True)

# the notebook's source with its WEIGHTS line, as kaggle_upload.py notebook writes it
src = DR / "notebook_cell.py"
src.write_text(kaggle_upload.notebook_source(a.weights))
weights_line = [line for line in src.read_text().splitlines() if line.startswith("WEIGHTS = ")][0]
print(weights_line, flush=True)

# RDKit from the cp312 wheel of the assembled ranker directory, installed offline into a fresh directory
rdkit_dir = Path(tempfile.mkdtemp(prefix="rdkit-wheel-", dir=DR))
t0 = time.time()
subprocess.run(["/usr/bin/python3", "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", "--find-links", str(kaggle_upload.RANKER_DATASET),
                "--target", str(rdkit_dir), "--python-version", "3.12", "--only-binary=:all:", "--platform", "manylinux_2_28_x86_64",
                f"rdkit=={kaggle_upload.RDKIT_VERSION}"], check=True)
print(f"rdkit installed from the ranker directory's wheel in {time.time() - t0:.1f} s", flush=True)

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
info = {"rdkit_found_at": importlib.util.find_spec("rdkit").origin, "pipeline_from": sys.modules["pipeline"].__file__,
        "ranker_arg_dir": sorted(p.name for p in (out_root / "tmp" / "ranker").iterdir())}
assert info["rdkit_found_at"].startswith(rdkit_dir), info
assert info["pipeline_from"].startswith(str(nb.CODE)), info
json.dump(info, open(out_root / "working" / "dry_run_info.json", "w"), indent=1)
print(info, flush=True)
'''
dirs = [DR / "input", INPUTS / "formula_to_isomer" / "index", INPUTS / "isomer_rank" / "reference", kaggle_upload.CODE,
        kaggle_upload.RANKER_DATASET, INPUTS / "isomer_rank" / "analogue"]
zip_out = DR / "codezip"
zip_out.mkdir()
checkout_out = DR / "checkout"
t0 = time.time()
pz = subprocess.Popen([str(WT / ".venv" / "bin" / "python"), "-I", "-c", DRIVER, str(src), str(rdkit_dir), a.zip_cpus, str(zip_out), json.dumps([str(d) for d in dirs])],
                      stdout=open(DR / "codezip.log", "w"), stderr=subprocess.STDOUT, cwd=str(DR))
pc_ = subprocess.Popen(["taskset", "-c", a.checkout_cpus, str(WT / ".venv" / "bin" / "python"), "-I", str(WT / "pipeline" / "submission.py"), "--spectra", str(test),
                        "--out", str(checkout_out), "--weights", a.weights, "--ranker", str(kaggle_upload.RANKER_DATASET),
                        "--glacier", str(kaggle_upload.RANKER_DATASET / "glacier_msg.ckpt"), "--processes", "4"],
                       stdout=open(DR / "checkout.log", "w"), stderr=subprocess.STDOUT, cwd=str(WT))
rz, rc = pz.wait(), pc_.wait()
wall = time.time() - t0
print(f"code.zip run exit {rz}, checkout run exit {rc}, wall {wall:.0f} s", flush=True)
if rz or rc:
    sys.exit("a run failed: see " + str(DR))

from pipeline import submission  # noqa: E402

res = {"weights": a.weights, "molecules": len(keep), "spectra": sub.num_rows, "wall_s": round(wall, 1)}
for label, out in (("codezip", zip_out / "tmp_pipeline"), ("checkout", checkout_out)):
    s = submission.guesses(out / "isomer_rank")
    submission.check(s, test, True)  # the submission's own check, every guess parsed in RDKit
    csv = out / "submission.csv"
    rec = json.loads((out / "isomer_rank" / "record.json").read_text())
    sp = rec["config"].get("spectral") or {}
    res[label] = {"sha256": hashlib.sha256(csv.read_bytes()).hexdigest(), "rows": len(csv.read_text().splitlines()) - 1,
                  "fallback": int((s.smiles == submission.FALLBACK).sum()), "weights_set": rec["config"]["weights_set"],
                  "timing_s": rec["timing_s"], "spectral_counts": sp.get("counts"), "checked_with_rdkit": True}
res["equal"] = res["codezip"]["sha256"] == res["checkout"]["sha256"]
res["codezip"]["working"] = sorted(p.name for p in (zip_out / "working").iterdir() if p.is_file())
res["codezip"]["info"] = json.loads((zip_out / "working" / "dry_run_info.json").read_text())
res["code_json_commit"] = json.loads((kaggle_upload.CODE / "code.json").read_text())["git_commit"]
(DR / "dry_run_subset.json").write_text(json.dumps(res, indent=1) + "\n")
(WT / "pipeline" / "results" / "isomer_rank" / f"dry_run_subset_{a.weights}.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
