"""Before and after the change that ships npobt's table (branch ship-obtainable): what kaggle_upload.py and notebook.py
generate locally for a set, under the code of commit BEFORE (exp-combined's head) and of this checkout. Nothing is
uploaded and no `kaggle` command runs: the user in the dataset references is the placeholder USER.

For each set it compares the notebook's source (the cell kaggle_upload.notebook_source writes), the datasets attached
(attached(notebook_set)), the kernel metadata push_notebook would write (without its id), the further checkpoints the
ranker dataset ships, the notebook's inputs (notebook.inputs) and the arguments the notebook's main hands to
submission.run in a stand-in /kaggle/input (submission.run replaced by a stub that records them).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ship_obtainable_check.py [--before bcb31daf] SET ...
      # writes pipeline/results/isomer_rank/ship_obtainable_check.json
"""
import argparse
import difflib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
ap = argparse.ArgumentParser()
ap.add_argument("sets", nargs="+")
ap.add_argument("--before", default="bcb31daf")
a = ap.parse_args()

from pipeline import submission  # noqa: E402
from pipeline.isomer_rank import combiner as CB  # noqa: E402

FILES = ("pipeline/deploy/kaggle_upload.py", "pipeline/deploy/notebook.py")
tmp = Path(tempfile.mkdtemp(prefix="ship-obtainable-check-"))
old_root = tmp / "before"
for f in FILES:
    (old_root / f).parent.mkdir(parents=True, exist_ok=True)
    (old_root / f).write_text(subprocess.run(["git", "show", f"{a.before}:{f}"], cwd=WT, capture_output=True, text=True, check=True).stdout)
ws = old_root / "pipeline" / "isomer_rank" / "weight_sets"
shutil.copytree(WT / "pipeline" / "isomer_rank" / "weight_sets", ws)
same_sets = subprocess.run(["git", "diff", "--quiet", a.before, "--", "pipeline/isomer_rank/weight_sets", "pipeline/paths.py"], cwd=WT).returncode == 0


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def notebook_call(nb, weights: str) -> dict:
    """The keyword arguments nb.main hands to submission.run for `weights`, every input it looks for found."""
    d = Path(tempfile.mkdtemp(dir=tmp))
    names = ["test.parquet", "index.arrow", "peak_mz.npy", "pipeline/run.py", "sim67.pt", "sim50.pt", "final30.pt", "glacier_msg.ckpt",
             "structures.parquet", "embeddings.npy", "coconut_obtainable.parquet", CB.resolve(weights).get("ranker_file") or "final30.pt"]
    found = {}
    for n in names:
        f = d / "input" / ("ranker" if n.endswith((".pt", ".ckpt")) else n.replace("/", "_")) / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        found[n] = f
    nb.find = lambda name: [found[name]] if name in found else []
    nb.to_tmp = lambda src, name: src
    nb.install_rdkit = lambda wheels: []
    nb.WORK, nb.OUT, nb.CODE = d / "working", d / "out", d / "working" / "code"
    nb.WORK.mkdir()
    nb.WEIGHTS = weights
    calls = []

    def run(test, out, **kw):
        calls.append({"test": str(test).replace(str(d), "<input>"), **{k: (str(v).replace(str(d), "<input>") if isinstance(v, Path) else v) for k, v in kw.items()}})
        for stage in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
            (Path(out) / stage).mkdir(parents=True, exist_ok=True)
            (Path(out) / stage / "record.json").write_text("{}")
        (Path(out) / "submission.csv").write_text("")
        return Path(out) / "submission.csv"
    real = submission.run
    submission.run = run
    try:
        nb.main()
    finally:
        submission.run = real
    return calls[0]


def generated(root: Path, tag: str, weights: str) -> dict:
    K = load(root / "pipeline" / "deploy" / "kaggle_upload.py", f"kaggle_upload_{tag}")
    nb = load(root / "pipeline" / "deploy" / "notebook.py", f"notebook_{tag}")
    sources = [f"USER/{K.DATASETS[n]}" for n in K.attached(K.notebook_set(weights))]
    meta = {"title": K.NOTEBOOK_SLUG, "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "dataset_sources": sources,
            "competition_sources": [K.COMPETITION], "kernel_sources": [], "model_sources": []}  # push_notebook's, without the id
    return {"source": K.notebook_source(weights), "attached": K.attached(K.notebook_set(weights)), "kernel_metadata": meta,
            "further_checkpoints": K.further_checkpoints(weights), "inputs": nb.inputs(CB.resolve(weights)), "call": notebook_call(nb, weights)}


out = {"before": a.before, "after": subprocess.run(["git", "rev-parse", "HEAD"], cwd=WT, capture_output=True, text=True).stdout.strip(),
       "weight_sets_and_paths_unchanged": same_sets, "sets": {}}
for s in a.sets:
    b, n = generated(old_root, "before", s), generated(WT, "after", s)
    diff = [line for line in difflib.unified_diff(b["source"].splitlines(), n["source"].splitlines(), lineterm="", n=0) if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    out["sets"][s] = {
        "attached_equal": b["attached"] == n["attached"], "attached": n["attached"],
        "kernel_metadata_equal": b["kernel_metadata"] == n["kernel_metadata"],
        "further_checkpoints_equal": b["further_checkpoints"] == n["further_checkpoints"],
        "inputs_before": b["inputs"], "inputs_after": n["inputs"],
        "inputs_equal_but_the_new_key": {k: v for k, v in n["inputs"].items() if k != "obtainable"} == b["inputs"],
        "call_to_submission_run_equal": b["call"] == n["call"], "call": n["call"],
        "source_lines_changed": diff,
        "source_weights_line_equal": [x for x in b["source"].splitlines() if x.startswith("WEIGHTS = ")] == [x for x in n["source"].splitlines() if x.startswith("WEIGHTS = ")]}
record = WT / "pipeline" / "results" / "isomer_rank" / "ship_obtainable_check.json"
record.write_text(json.dumps(out, indent=1, default=str) + "\n")
print(f"wrote {record}")
shutil.rmtree(tmp)
