"""What kaggle_upload.py and notebook.py generate locally for the class-weight set against step C's set (branch
exp-class-weights, from refit_ship_check.py, 18 November 2026): the datasets attached, the kernel metadata push_notebook would write (without its
id; also under --variant class-weights), the further checkpoints of the ranker dataset, the notebook's inputs, the keyword
arguments the notebook's main hands to submission.run in a stand-in /kaggle/input, and the notebook's source. Nothing
is uploaded and no `kaggle` command runs; the user in the dataset references is the placeholder USER.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights_ship_check.py   # writes pipeline/results/isomer_rank/class_weights_ship_check.json
"""
import difflib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
import sys

WT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WT))
from pipeline import submission  # noqa: E402
from pipeline.isomer_rank import combiner as CB  # noqa: E402

VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c"  # step C's set: the reference
REFIT = VENDOR + "-class-weights"  # the class-weight set
tmp = Path(tempfile.mkdtemp(prefix="class-weights-ship-check-"))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def notebook_call(nb, weights: str) -> dict:
    """ship_obtainable_check.py's: the keyword arguments nb.main hands to submission.run, every input it looks for found."""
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


def generated(weights: str, variant: str | None) -> dict:
    K = load(WT / "pipeline" / "deploy" / "kaggle_upload.py", f"kaggle_upload_{len(str(variant))}_{len(weights)}")
    K.use_variant(variant)
    nb = load(WT / "pipeline" / "deploy" / "notebook.py", f"notebook_{len(weights)}")
    sources = [f"USER/{K.DATASETS[n]}" for n in K.attached(K.notebook_set(weights))]
    meta = {"title": K.NOTEBOOK_SLUG, "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "dataset_sources": sources,
            "competition_sources": [K.COMPETITION], "kernel_sources": [], "model_sources": []}  # push_notebook's, without the id
    return {"source": K.notebook_source(weights), "attached": K.attached(K.notebook_set(weights)), "kernel_metadata": meta,
            "further_checkpoints": K.further_checkpoints(weights), "inputs": nb.inputs(CB.resolve(weights)), "call": notebook_call(nb, weights)}


v, r = generated(VENDOR, None), generated(REFIT, None)
rv = generated(REFIT, "class-weights")
diff = [line for line in difflib.unified_diff(v["source"].splitlines(), r["source"].splitlines(), lineterm="", n=0) if line[:1] in "+-" and line[:3] not in ("+++", "---")]
call_v = {k: (val.replace(VENDOR, "<SET>") if isinstance(val, str) else val) for k, val in v["call"].items()}
call_r = {k: (val.replace(REFIT, "<SET>") if isinstance(val, str) else val) for k, val in r["call"].items()}
out = {"step_c": VENDOR, "class_weights": REFIT,
       "attached_equal": v["attached"] == r["attached"], "attached": r["attached"],
       "kernel_metadata_equal": v["kernel_metadata"] == r["kernel_metadata"],
       "kernel_metadata_under_variant_class_weights": rv["kernel_metadata"],
       "further_checkpoints_equal": v["further_checkpoints"] == r["further_checkpoints"], "further_checkpoints": r["further_checkpoints"],
       "inputs_equal": v["inputs"] == r["inputs"], "inputs": r["inputs"],
       "call_to_submission_run_equal_but_the_set_name": call_v == call_r, "call_step_c": v["call"], "call_class_weights": r["call"],
       "call_differences": {k: [v["call"].get(k), r["call"].get(k)] for k in set(v["call"]) | set(r["call"]) if v["call"].get(k) != r["call"].get(k)},
       "source_lines_changed": diff}
record = WT / "pipeline" / "results" / "isomer_rank" / "class_weights_ship_check.json"
record.write_text(json.dumps(out, indent=1, default=str) + "\n")
print(json.dumps({k: out[k] for k in ("attached_equal", "attached", "kernel_metadata_equal", "further_checkpoints_equal", "inputs_equal",
                                      "call_to_submission_run_equal_but_the_set_name", "call_differences", "source_lines_changed")}, indent=1, default=str))
print(json.dumps(out["kernel_metadata_under_variant_class_weights"]["dataset_sources"]), out["kernel_metadata_under_variant_class_weights"]["title"])
shutil.rmtree(tmp)
