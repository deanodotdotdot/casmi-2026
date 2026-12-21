"""A local dry run of the whole submission on the competition's public test file, twice: from the checkout, and from the
layout the Kaggle notebook runs (code.zip as pipeline/deploy/kaggle_upload.py builds it, extracted to a fresh
directory) in a fresh interpreter. The two submission.csv files must be equal. Nothing is uploaded.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/dry_run.py [--weights NAME] [--cpus 0,1,2,3]
        [--spectra data/competition/test.parquet] [--out build/submission] [--zip-out build/submission_codezip]

The set formula-only: the code.zip run has RDKit, scipy and torch blocked. A set with the ranker (the default,
ranker-glacier, among them): both runs are pinned to the given CPUs (os.sched_setaffinity, as `taskset` does; 4 torch threads and 4 fingerprint processes, Kaggle's
4 CPUs), the code.zip run has scipy blocked (unless the set holds GLACIER's term, which needs it) and takes RDKit from the wheel the notebook would install
(build/kaggle/wheels/, installed into a fresh directory by pipeline/deploy/notebook.py's install_rdkit with the system
Python's pip, offline; this Python is 3.12, so the cp312 wheel), first on its path, and the checkpoint (and GLACIER's,
for a set with its term) from build/kaggle/ranker/ (kaggle_upload.py prepare), in both runs; the submission's own check does not parse the guesses with RDKit,
as in the notebook.

Both runs simulate every structure GLACIER's term needs, as the notebook does: PIPELINE_LOCAL_SIMULATIONS=off for this
process and the code.zip run, so that neither reads this box's stores of simulations or its cache, nor appends to it
(pipeline/isomer_rank/simulated.py).

Writes pipeline/results/isomer_rank/dry_run.json (formula-only) or dry_run_<set>.json (dry_run_tier1.json is the dated
record of the ranker of 11 November 2026): per run, the seconds of each stage (their records), the wall time, the
molecules, the fallback guesses, the ranking stage's counts (and with the ranker its spectral term's counts and
seconds), where RDKit was imported from, and whether the two files are equal.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

from pipeline.isomer_rank import RESULTS  # noqa: E402

STAGES = ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank")
BLOCKED = """
import json, os, sys, time
code, test, out, index, reference, weights, ranker, cpus, rdkit_dir, glacier = sys.argv[1:11]
if cpus:
    os.sched_setaffinity(0, [int(x) for x in cpus.split(",")])
blocked = ("rdkit", "scipy", "torch") if not ranker else (() if glacier else ("scipy",))
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, code)
if rdkit_dir:
    sys.path.insert(0, rdkit_dir)
from pipeline import submission
assert submission.__file__.startswith(code), submission.__file__
submission.run(test, out, index=index, reference=reference, weights=weights, ranker=ranker or None, parse_guesses=False, glacier=glacier or None)
loaded = [m for m in sys.modules if m.split(".")[0] in blocked]
assert not loaded, loaded
info = {"blocked": list(blocked), "rdkit_in_the_main_process": "rdkit" in sys.modules}
if ranker:
    import importlib.util
    info["rdkit_found_at"] = importlib.util.find_spec("rdkit").origin
    assert info["rdkit_found_at"].startswith(rdkit_dir), info
json.dump(info, open(os.path.join(out, "dry_run_info.json"), "w"))
"""


def summary(out: Path, wall: float) -> dict:
    recs = {s: json.loads((out / s / "record.json").read_text()) for s in STAGES}
    csv = out / "submission.csv"
    rows = csv.read_text().splitlines()[1:]
    r = recs["isomer_rank"]
    res = {"out": str(out), "wall_s": round(wall, 1), "stage_s": {s: recs[s]["timing_s"]["total"] for s in STAGES},
           "isomer_rank_s": {k: v for k, v in r["timing_s"].items()}, "weights_set": r["config"]["weights_set"], "molecules": len(rows),
           "fallback_guesses": sum(1 for x in rows if x.split(",", 1)[1] == "CCO"),
           "ranking": {k: r["counts"][k] for k in ("candidates", "candidates_with_reference", "candidates_promoted", "molecules_with_a_promoted_candidate", "spectra")},
           "submission_sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}
    if r["config"]["spectral"]:
        sp = r["config"]["spectral"]
        res["spectral"] = {"counts": sp.get("counts"), "timing_s": sp.get("timing_s"), "ranker_sha256": sp.get("ranker_sha256"),
                           "threads": (sp.get("ranker") or {}).get("threads"), "rows_without_cosine": sp.get("rows_without_cosine")}
    info = out / "dry_run_info.json"
    if info.exists():
        res["process"] = json.loads(info.read_text())
    return res


def main() -> None:
    os.environ["PIPELINE_LOCAL_SIMULATIONS"] = "off"  # as the notebook: no store of this box, no cache (the code.zip run inherits it)
    os.environ.pop("PIPELINE_SIMULATION_CACHE", None)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default=None, help="the set of weights (default: the stage's shipped default)")
    ap.add_argument("--cpus", default="0,1,2,3", help="a set with the ranker: the CPUs both runs are pinned to")
    ap.add_argument("--spectra", default=str(ROOT / "data" / "competition" / "test.parquet"))
    ap.add_argument("--out", default=str(ROOT / "build" / "submission"))
    ap.add_argument("--zip-out", default=str(ROOT / "build" / "submission_codezip"))
    ap.add_argument("--index", default=str(ROOT / "build" / "formula_to_isomer" / "index"))
    ap.add_argument("--reference", default=str(ROOT / "build" / "isomer_rank" / "reference"))
    a = ap.parse_args()
    from pipeline import submission
    from pipeline.isomer_rank import combiner, weights
    sys.path.insert(0, str(ROOT / "pipeline" / "deploy"))
    import kaggle_upload
    name = weights.DEFAULT if a.weights is None else a.weights
    w = combiner.resolve(name)
    uses_ranker, glacier = bool(w.get("b")), bool(w.get("c"))
    cpus = a.cpus if uses_ranker else ""
    ranker, rdkit_dir, glacier_ckpt = "", "", ""
    if uses_ranker:
        ranker = str(kaggle_upload.ranker_dir() / kaggle_upload.checkpoint_name())  # build/kaggle/ranker/, as uploaded; nothing is uploaded
        if glacier:  # GLACIER's checkpoint from the same dataset, as the notebook finds it (the code.zip run has no build/ of its own)
            glacier_ckpt = str(kaggle_upload.RANKER_DATASET / "glacier_msg.ckpt")
        spec = importlib.util.spec_from_file_location("kaggle_notebook", ROOT / "pipeline" / "deploy" / "notebook.py")
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        rdkit_dir = tempfile.mkdtemp(prefix="rdkit-wheel-")
        t = time.time()
        cmd = nb.install_rdkit(kaggle_upload.WHEELS, python="/usr/bin/python3", target=rdkit_dir)
        install = {"command": " ".join(cmd), "seconds": round(time.time() - t, 1), "wheel_python": "cp312 (/usr/bin/python3 and this .venv are 3.12)"}

    t0 = time.time()
    if cpus:
        os.sched_setaffinity(0, [int(x) for x in cpus.split(",")])
    submission.run(a.spectra, a.out, index=a.index, reference=a.reference, weights=name, ranker=ranker or None, parse_guesses=False,
                   glacier=glacier_ckpt or None)
    checkout = summary(Path(a.out), time.time() - t0)

    code = kaggle_upload.code_dir()  # build/kaggle/code/code.zip; nothing is uploaded
    work = Path(tempfile.mkdtemp(prefix="codezip-"))
    zipfile.ZipFile(code / "code.zip").extractall(work)
    shutil.rmtree(a.zip_out, ignore_errors=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", "-c", BLOCKED, str(work), a.spectra, a.zip_out, a.index, a.reference, name, ranker, cpus, rdkit_dir, glacier_ckpt],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:] + r.stderr[-3000:])
    zipped = summary(Path(a.zip_out), time.time() - t0)
    zipped["code_json"] = json.loads((code / "code.json").read_text())["git_commit"]
    zipped["fresh_numba_cache"] = True  # a new directory: numba compiles every function once
    shutil.rmtree(work, ignore_errors=True)
    record = {"what": f"the submission on the public test file with the set {name}, from the checkout and from code.zip "
                      + ("with RDKit, scipy and torch blocked" if not uses_ranker else
                         f"with {'nothing' if glacier else 'scipy'} blocked and RDKit from the wheel, both on CPUs {cpus}"),
              "spectra": a.spectra, "weights_set": name, "checkout": checkout, "code_zip": zipped, "equal": checkout["submission_sha256"] == zipped["submission_sha256"]}
    if uses_ranker:
        record["rdkit_install"] = install
        record["ranker_dataset"] = json.loads((kaggle_upload.RANKER_DATASET / "ranker_manifest.json").read_text())
        shutil.rmtree(rdkit_dir, ignore_errors=True)
    (RESULTS / ("dry_run.json" if not uses_ranker else f"dry_run_{name}.json")).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: (v["stage_s"], v["wall_s"]) if isinstance(v, dict) and "stage_s" in v else v for k, v in record.items() if k != "ranker_dataset"}, indent=1))
    if not record["equal"]:
        sys.exit("the two submissions differ")


if __name__ == "__main__":
    main()
