"""The Kaggle kernel: run predict.run offline on the competition's test.parquet and write submission.csv.

`python -m deploy.kaggle build|push --method M` wraps this file into a one-cell notebook with METHOD set. On
Kaggle the inputs are the competition files under /kaggle/input/competitions/<competition>/ and the private
dataset built by deploy.kaggle: library.parquet, pool.parquet (tiers A and B), pool_A.parquet (the ranker's tier-A
cache), ranker.pt and pool_A_embeddings.npy / _keys.parquet (the merge methods' ranker), code.zip (the predict,
clean, ranker and pool packages), an RDKit wheel per Python version and manifest.json. When the small second dataset
(`mass-spec-code`, found by its code_manifest.json) is attached, the code (with merge_rerank's model JSON),
merge_params.json and pool_counts.parquet (the PubMed and patent counts of merge_prior and merge_rerank, and the n_taxa of
merge_rerank) come from it instead, so that code changes do not re-upload the big one. The
data files are copied to local disk first (reading through the input mount took 50 minutes in kernel version 2),
outside the working directory so that they are not saved with the output. torch comes from Kaggle's image, with one
thread per CPU. `KAGGLE_ROOT` overrides /kaggle for the local dry run.

The run a push starts sees the public placeholder test (its sha256 is PLACEHOLDER_SHA256, data/competition/SOURCE.md)
and predicts only PLACEHOLDER_SUBSET, the 40 molecules of the local subset check (`rankers/perf/serve.py subset --n 40
--seed 0`), in minutes instead of hours; the other molecules get the one-guess fallback row so that submission.csv
keeps the full format, and placeholder_subset.json in the output names the predicted ones. Any other test file, such as
the hidden test of the scoring rerun, is predicted in full: a file this check fails to recognise costs time, never a
truncated submission. `deploy.kaggle push|dry-run --full-placeholder` predicts the whole placeholder.
"""
from __future__ import annotations

import glob
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

METHOD = "__METHOD__"
PLACEHOLDER_RUN = "subset"  # "full" with deploy.kaggle's --full-placeholder
PLACEHOLDER_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
PLACEHOLDER_SUBSET = (  # numpy default_rng(0).choice of 40 of the placeholder's 400 molecules (rankers/perf/serve.py subset)
    "m_006153", "m_0318b5", "m_050bf1", "m_070985", "m_074e83", "m_0f05e7", "m_13152b", "m_156305", "m_27df2d", "m_2ac2ed",
    "m_3f8028", "m_43e809", "m_471696", "m_4b86b5", "m_65a7ff", "m_75100f", "m_8071e1", "m_80b537", "m_83e861", "m_8d75c7",
    "m_91512a", "m_921c43", "m_997dbc", "m_9b95d4", "m_a12514", "m_a5509a", "m_b084eb", "m_bbb21f", "m_c1b10a", "m_c89ffd",
    "m_c9c302", "m_ce56d4", "m_d07b86", "m_dc5eb2", "m_dc7be7", "m_e1f9f4", "m_e2993b", "m_e993ec", "m_ed201b", "m_ff32bb",
)
PAD_GUESS = "C"  # predict.submission.FALLBACK_GUESS: a certain miss for the molecules the subset run does not predict
SUBSET_RECORD = "placeholder_subset.json"
MERGE_PREFIX = "merge"  # every merge method (predict.methods.MERGE_METHODS: the variants of merge_params.json) starts with it
ROOT = Path(os.environ.get("KAGGLE_ROOT", "/kaggle"))
WORK = ROOT / "working"
LOCAL = ROOT / "tmp" if "KAGGLE_ROOT" in os.environ else Path("/tmp/mass-spec-data")  # local disk, not saved with the output
T0 = time.time()


def log(msg: str) -> None:
    """Print with the seconds since the kernel started."""
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def find_dir(marker: str, required: bool = True) -> Path | None:
    """The one input directory (anywhere under ROOT/input) that contains the file `marker`; None when there is none
    and it is not `required`."""
    pattern = str(ROOT / "input")
    hits = sorted(glob.glob(f"{pattern}/**/{marker}", recursive=True))
    if not hits and not required:
        return None
    assert len(hits) == 1, f"expected exactly one {marker} under {pattern}, found {hits}"
    return Path(hits[0]).parent


def file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def placeholder_subset(test: Path) -> list[str] | None:
    """The molecules to predict when `test` is the public placeholder and PLACEHOLDER_RUN is "subset"; None for a
    full run (any other file, or --full-placeholder)."""
    digest = file_sha256(test)
    if digest != PLACEHOLDER_SHA256:
        log(f"test.parquet sha256 {digest}: not the placeholder; predicting every molecule")
        return None
    if PLACEHOLDER_RUN != "subset":
        log("test.parquet is the placeholder; predicting every molecule (--full-placeholder)")
        return None
    log(f"test.parquet is the placeholder; predicting its {len(PLACEHOLDER_SUBSET)}-molecule subset only")
    return list(PLACEHOLDER_SUBSET)


def write_subset(test: Path, molecules: list[str], dst: Path) -> Path:
    """test.parquet's rows of `molecules`, written to `dst`."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(test)
    table = table.filter(pc.is_in(table["molecule_id"], value_set=pa.array(molecules, table.schema.field("molecule_id").type)))
    found = set(table.column("molecule_id").to_pylist())
    assert found == set(molecules), f"the placeholder lacks {sorted(set(molecules) - found)}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    log(f"subset {dst}: {table.num_rows} spectra of {len(found)} molecules")
    return dst


def pad_submission(out: Path, ids: list[str], molecules: list[str]) -> None:
    """Append PAD_GUESS rows for the test molecules the subset run did not predict, and record which were predicted."""
    import pandas as pd
    predicted = pd.read_csv(out, dtype=str)["molecule_id"]
    assert set(predicted) == set(molecules), f"the subset run wrote {len(predicted)} rows for {len(molecules)} molecules"
    pad = [m for m in dict.fromkeys(str(i) for i in ids) if m not in set(molecules)]
    text = out.read_text()
    out.write_text(text + ("" if text.endswith("\n") else "\n") + "".join(f"{m},{PAD_GUESS}\n" for m in pad))
    (out.parent / SUBSET_RECORD).write_text(json.dumps(
        {"test_sha256": PLACEHOLDER_SHA256, "predicted": sorted(molecules), "padded": len(pad), "pad_guess": PAD_GUESS}, indent=1) + "\n")
    log(f"padded {len(pad)} molecules with {PAD_GUESS!r}; {SUBSET_RECORD} names the {len(molecules)} predicted")


def pip_install(*args: str) -> None:
    """pip without the network: the wheels are in the dataset."""
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", *args]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True)


def cpu_summary() -> str:
    """The machine the stage timings ran on (results/rankers/perf/README.md: the Kaggle-to-laptop ratio): the CPU model,
    logical CPUs and physical cores from /proc/cpuinfo (Linux), and torch's BLAS and threading backends."""
    model, cores = platform.processor() or "unknown", None
    if os.path.exists("/proc/cpuinfo"):
        text = Path("/proc/cpuinfo").read_text()
        names = [ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith("model name")]
        model = names[0] if names else model
        pairs = {(blk.get("physical id"), blk.get("core id")) for blk in
                 ({k.strip(): v.strip() for k, _, v in (ln.partition(":") for ln in b.splitlines())} for b in text.split("\n\n") if b.strip())}
        cores = len(pairs) if pairs and all(c is not None for _, c in pairs) else None
    out = f"cpu {model}, {os.cpu_count()} logical cpus" + (f", {cores} physical cores" if cores else "")
    if importlib.util.find_spec("torch") is not None:
        import torch
        show = torch.__config__.show()
        blas = next((part.split("=", 1)[1] for part in show.replace(",", " ").split() if part.startswith("BLAS_INFO=")), "?")
        out += f"; torch BLAS {blas}, {torch.get_num_threads()} intra-op threads, mkldnn {torch.backends.mkldnn.is_available()}, cuda {torch.cuda.is_available()}"
    return out


def main() -> None:
    """Install RDKit if the image lacks it, unpack the code, run the method, check the output."""
    log(f"python {platform.python_version()} on {platform.platform()}, {os.cpu_count()} cpus, method {METHOD}")
    for name in ("numpy", "pandas", "pyarrow", "scipy", "numba", "rdkit", "torch"):
        log(f"{name} {importlib.import_module(name).__version__ if importlib.util.find_spec(name) else 'missing'}")
    log(cpu_summary())
    for dist in ("xgboost", "scikit-learn"):  # logged from the package metadata, never imported: merge_rerank reads its trees with numpy,
        try:  # and xgboost's OpenMP runtime is kept out of the process that imported torch (two runtimes crashed a test run on macOS)
            log(f"{dist} {importlib.metadata.version(dist)} (not imported)")
        except importlib.metadata.PackageNotFoundError:
            log(f"{dist} missing")
    dataset = find_dir("manifest.json")
    code_ds = find_dir("code_manifest.json", required=False)  # the small second dataset: code, parameters, pool counts
    competition = find_dir("test.parquet")
    manifest = json.loads((dataset / "manifest.json").read_text())
    log(f"dataset {dataset} (built {manifest['built']}, commit {manifest['git_commit']}); competition files {competition}")
    test = competition / "test.parquet"
    subset = placeholder_subset(test)  # before the copies, so that a start-up failure shows in the first minutes
    if code_ds is not None:
        code_manifest = json.loads((code_ds / "code_manifest.json").read_text())
        log(f"code dataset {code_ds} (built {code_manifest['built']}, commit {code_manifest['git_commit']}): {sorted(p.name for p in code_ds.iterdir())}")
    if importlib.util.find_spec("rdkit") is None:
        pip_install("--find-links", str(dataset), "rdkit")
        log("rdkit " + importlib.import_module("rdkit").__version__)

    code = WORK / "code"  # in the writable working directory, so the compiled matching loop can cache next to its source
    shutil.rmtree(code, ignore_errors=True)
    source = code_ds if code_ds is not None else dataset
    if (source / "code.zip").exists():  # the local dry run; Kaggle extracts archives on upload and keeps the tree
        with zipfile.ZipFile(source / "code.zip") as z:
            z.extractall(code)
    else:
        shutil.copytree(source / "code", code)
    log(f"code: {sorted(p.name for p in code.iterdir())}")
    merge = METHOD.startswith(MERGE_PREFIX)
    names = ["library.parquet", "pool.parquet"] + (["pool_A.parquet", "ranker.pt", "pool_A_embeddings.npy", "pool_A_embeddings_keys.parquet"] if merge else [])
    small = ["pool_counts.parquet"] if merge and code_ds is not None and (code_ds / "pool_counts.parquet").exists() else []
    origin = {**{n: dataset for n in names}, **{n: code_ds for n in small}}
    names += small
    need = sum((origin[n] / n).stat().st_size for n in names)
    LOCAL.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(LOCAL).free
    data = LOCAL if free > need + 2e9 else WORK / "data"  # local copies: reading through the input mount took 50 minutes in kernel version 2
    log(f"copying {need / 1e9:,.2f} GB to {data} ({free / 1e9:,.1f} GB free there)")
    data.mkdir(parents=True, exist_ok=True)
    for name in names:
        t = time.time()
        shutil.copyfile(origin[name] / name, data / name)
        log(f"copied {name} ({(data / name).stat().st_size / 1e6:,.0f} MB) in {time.time() - t:.0f} s")
    out, timing = WORK / "submission.csv", WORK / "timing.json"
    spectra = test if subset is None else write_subset(test, subset, LOCAL / "test_subset.parquet")
    cmd = [sys.executable, "-m", "predict.run", "--spectra", str(spectra), "--library", str(data / "library.parquet"),
           "--pool", str(data / "pool.parquet"), "--method", METHOD, "--out", str(out), "--timing-json", str(timing)]
    if merge:
        cpus = str(os.cpu_count() or 1)
        cmd += ["--checkpoint", str(data / "ranker.pt"), "--pool-embeddings", str(data / "pool_A_embeddings"), "--pool-cache-dir", str(data),
                "--processes", cpus, "--threads", cpus]
        if code_ds is not None:  # the parameters and the counts of the code dataset
            cmd += ["--merge-params", str(code_ds / "merge_params.json")] + (["--pool-counts", str(data / "pool_counts.parquet")] if small else [])
    log(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(code), env={**os.environ, "PYTHONPATH": str(code)})
    finally:
        if data == WORK / "data":  # never save the copies with the output
            shutil.rmtree(data, ignore_errors=True)

    import pandas as pd
    import pyarrow.parquet as pq
    ids = pq.read_table(test, columns=["molecule_id"]).column("molecule_id").to_pylist()
    predicted = pd.read_csv(out, dtype=str)
    n_guesses = predicted["smiles"].str.count(";") + 1
    if subset is not None:
        pad_submission(out, ids, subset)
    sub = pd.read_csv(out, dtype=str)
    expected = {str(i) for i in ids}
    assert set(sub["molecule_id"]) == expected and sub["molecule_id"].is_unique, \
        f"submission has {len(sub)} rows for {len(expected)} test molecules"
    log(f"wrote {out}: {len(sub)} molecules ({len(predicted)} predicted), {n_guesses.min()}-{n_guesses.max()} guesses each "
        f"(mean {n_guesses.mean():.1f})")
    print(sub.head(3).to_string(max_colwidth=80))
    print(json.dumps(json.loads(timing.read_text()), indent=1))
    log("done")


main()
