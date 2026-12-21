"""Package the prediction path for Kaggle and submit it: `python -m deploy.kaggle <command>`.

Commands, in order of use:
  build        build/kaggle/dataset: library.parquet (the cleaned library's search columns), pool.parquet (tiers A and
               B, the file's row groups and statistics kept), pool_A.parquet (the ranker's tier-A cache), ranker.pt and
               the precomputed tier-A embeddings (pool_A_embeddings.npy, pool_A_embeddings_keys.parquet) for the merge
               methods, code.zip (the predict, clean, ranker and pool packages and predict/merge_params.json), RDKit
               wheels, manifest.json; build/kaggle/kernel: the one-cell notebook for `--method` (default
               cosine_padded) and kernel-metadata.json
  build-code   build/kaggle/code_dataset, the small second dataset (`mass-spec-code`): code.zip (with merge_rerank's model
               JSON), merge_params.json, pool_counts.parquet (the pool's PubMed and patent counts for merge_prior and
               merge_rerank, and its n_taxa for merge_rerank) and code_manifest.json. The
               kernel attaches it next to the big dataset and takes the code, the parameters and the counts from it,
               so that a change to the code or the parameters uploads a few MB instead of 6.4 GB
  dry-run      run the generated notebook locally in a fresh venv against a /kaggle-shaped tree (build/kaggle/dry_run)
               for the kernel's method or each of `--methods`, and score its output on the placeholder's answer key when
               build/predict/placeholder_answers.parquet exists (results/kaggle/dry_run.json keeps each method's record)
  upload       create the private dataset, or push a new version, and wait until Kaggle has processed it (`--code`:
               the code dataset)
  push         regenerate the kernel for `--method`, push it (runs on Kaggle, internet off), wait, download its output
  output       download the latest run's log and submission.csv to build/kaggle/output and check them
  submit       submit the last pushed kernel version to the competition (`-m` message; `--wait` for the score)
  submissions  list the submissions and their scores (saved to results/kaggle/submissions.csv)
  record       copy the last run's log, submission, timing and manifest to results/kaggle/v<kernel version>/

Needs the Kaggle CLI (`uv tool install kaggle`, then `kaggle auth login`) and the competition rules accepted
on the website. Everything created is private."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from predict import CHECKPOINT, LIBRARY, POOL, POOL_EMBEDDINGS, RANKER_CACHE  # noqa: E402
from predict.methods import METHODS  # noqa: E402
from predict.search import LIBRARY_COLUMNS  # noqa: E402

OUT = REPO / "build" / "kaggle"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COMPETITION_DIR = REPO / "data" / "competition"
TEST_PARQUET = COMPETITION_DIR / "test.parquet"
PLACEHOLDER_ANSWERS = REPO / "build" / "predict" / "placeholder_answers.parquet"
RECORDS = REPO / "results" / "kaggle"
DATASET_SLUG = "mass-spec-pipeline"
CODE_DATASET_SLUG = "mass-spec-code"  # the small second dataset: code, parameters, pool counts
CODE_DATASET = OUT / "code_dataset"
CODE_MARKER = "code_manifest.json"  # the notebook finds the code dataset by this file (the big one has manifest.json)
KERNEL_SLUG = "mass-spec-submit"
CODE_PACKAGES = ("predict", "clean", "ranker", "pool")  # shipped as code.zip; the notebook imports predict.run from it
CODE_EXCLUDE = ("ranker/modal_app.py", "ranker/compare_runs.py", "ranker/polarity_control.py", "ranker/check_backbone.py",  # Modal or the benchmark
                "pool/build.py", "pool/coverage.py", "pool/pubchem.py", "pool/sources.py")  # the pool's build: the reader is pool/windows.py
CODE_DATA = ("predict/merge_params.json", "predict/rerank_model.json", "predict/rerank_model.xgb.json")  # the parameters, merge_rerank's trees (ours, read with numpy; XGBoost's own for the fallback)
POOL_COLUMNS = ["molecule_key", "smiles", "exact_mass", "tier"]  # what pool/windows.py and the ranker's tier-A cache read
POOL_DATASET_TIERS = "AB"  # the merge's tier-B path reads the whole pool through the windowed reader
RANKER_FILES = {"ranker.pt": CHECKPOINT, "pool_A_embeddings.npy": Path(f"{POOL_EMBEDDINGS}.npy"),
                "pool_A_embeddings_keys.parquet": Path(f"{POOL_EMBEDDINGS}_keys.parquet"), "pool_A.parquet": RANKER_CACHE / "pool_A.parquet"}
RDKIT_PYTHONS = ("3.11", "3.12", "3.13")  # Kaggle's Python version is not fixed; one wheel each
RUNTIME_DEPS = ("numpy", "pandas", "pyarrow", "scipy", "numba", "rdkit==2026.3.3", "torch==2.11.0")  # the dry run's venv: Kaggle's image (torch 2.11.0 in v1's log)
MAX_GUESSES = 25
DRY_RUN_RECORD = REPO / "results" / "kaggle" / "dry_run.json"


def sh(*args: str, capture: bool = False, check: bool = True, **kw) -> subprocess.CompletedProcess:
    """Run a command, echoing it; `capture` returns its text output."""
    print("$ " + " ".join(args), flush=True)
    return subprocess.run(args, check=check, text=True, capture_output=capture, **kw)


def kaggle_user() -> str:
    """The logged-in Kaggle username (`KAGGLE_USERNAME` overrides)."""
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    m = re.search(r"username:\s*(\S+)", sh("kaggle", "config", "view", capture=True).stdout)
    assert m, "no Kaggle username: run `kaggle auth login` or set KAGGLE_USERNAME"
    return m.group(1)


def validate_submission(path: Path) -> int:
    """Apply the scorer's format rules to a submission CSV; return the number of molecules or raise."""
    df = pd.read_csv(path, dtype=str)
    assert {"molecule_id", "smiles"} <= set(df.columns), "submission needs molecule_id and smiles columns"
    assert len(df) and not df["molecule_id"].isna().any() and not df["smiles"].isna().any(), "NaN or empty submission"
    assert df["molecule_id"].is_unique, "duplicate molecule_id"
    counts = df["smiles"].map(lambda s: len([g for g in s.split(";") if g.strip()]))
    assert counts.between(1, MAX_GUESSES).all(), f"guess lists must have 1-{MAX_GUESSES} entries"
    return len(df)


def pa_strings(values: list[str]):
    import pyarrow as pa
    return pa.array(values, pa.string())


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link `dst` to `src` (same volume, no extra space), falling back to a copy."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_parquet_subset(src: Path, dst: Path, columns: list[str], tiers: str | None = None) -> int:
    """Copy the named columns of a parquet file without pandas metadata (any pandas version reads it), keeping only
    the rows whose `tier` is in `tiers` when given; rows written."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(src, columns=columns).replace_schema_metadata(None)
    if tiers and "tier" in table.column_names:
        table = table.filter(pc.is_in(table.column("tier"), value_set=pa_strings(list(tiers))))
    pq.write_table(table, dst, compression="zstd")
    print(f"  {dst.name}: {table.num_rows:,} rows, columns {table.column_names}, {dst.stat().st_size / 1e6:,.0f} MB")
    return table.num_rows


def write_pool_subset(src: Path, dst: Path, columns: list[str], tiers: str) -> dict:
    """The named columns of the mass-sorted pool, row group by row group, keeping the rows whose tier is in `tiers`:
    the file's order, its row groups (one output group per input group) and min/max statistics are kept, which
    pool/windows.py's reader depends on. Returns the counts, after checking the written file."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    f = pq.ParquetFile(src)
    schema = f.schema_arrow
    out_schema = pa_schema([schema.field(c) for c in columns])
    rows, prev_max = 0, -float("inf")
    with pq.ParquetWriter(dst, out_schema, compression="zstd", write_statistics=True) as w:
        for i in range(f.num_row_groups):
            rg = f.read_row_group(i, columns=columns + ([] if "tier" in columns else ["tier"]))
            if set(tiers) != set(pc.unique(rg.column("tier")).to_pylist()):
                rg = rg.filter(pc.is_in(rg.column("tier"), value_set=pa_strings(list(tiers))))
            rg = rg.select(columns).replace_schema_metadata(None)
            w.write_table(rg, row_group_size=max(rg.num_rows, 1))
            rows += rg.num_rows
    g = pq.ParquetFile(dst)
    mass = columns.index("exact_mass")
    stats = [g.metadata.row_group(i).column(mass).statistics for i in range(g.metadata.num_row_groups)]
    assert g.metadata.num_rows == rows and all(st is not None and st.has_min_max for st in stats), "the pool subset lost its statistics"
    for st in stats:
        assert float(st.min) >= prev_max, "the pool subset is not in mass order"
        prev_max = float(st.max)
    print(f"  {dst.name}: {rows:,} rows in {g.metadata.num_row_groups} row groups (source {f.num_row_groups}), columns {columns}, {dst.stat().st_size / 1e6:,.0f} MB")
    return {"rows": rows, "row_groups": g.metadata.num_row_groups, "source_row_groups": f.num_row_groups}


def pa_schema(fields):
    import pyarrow as pa
    return pa.schema(fields)


def code_files() -> list[str]:
    """What code.zip holds, paths relative to the repository root: the .py files of CODE_PACKAGES and their
    subpackages (minus CODE_EXCLUDE), CODE_DATA, every re-ranker model JSON (predict/rerank_model*.json: one per
    re-rank variant), the extra scorers' small data files (predict/scorers/**/*.json and *.txt) and the class-3 channel's
    (predict/class3/*.json: its edit table and models)."""
    files = sorted(str(p.relative_to(REPO)) for pkg in CODE_PACKAGES for p in (REPO / pkg).rglob("*.py")
                   if "__pycache__" not in p.parts and str(p.relative_to(REPO)) not in CODE_EXCLUDE)
    data = set(CODE_DATA) | {str(p.relative_to(REPO)) for p in (REPO / "predict").glob("rerank_model*.json")}
    data |= {str(p.relative_to(REPO)) for p in (REPO / "predict" / "scorers").rglob("*") if p.is_file() and p.suffix in (".json", ".txt")}
    data |= {str(p.relative_to(REPO)) for p in (REPO / "predict" / "class3").glob("*.json")}  # the class-3 channel's edit table and models
    return files + sorted(data)


def variant_kaggle(method: str) -> dict:
    """The method's Kaggle needs from predict/merge_params.json (variants.<method>.kaggle): `datasets`, a list of
    {"slug": <the user's dataset>, "local": <its directory, relative to the repository, for the dry run>}, attached
    next to the two pipeline datasets; `gpu`, true to run the kernel on a GPU; `pip`, packages that Kaggle's image
    already has and the method imports, installed into the dry run's venv only (anything the image lacks must ship as
    a wheel in the method's dataset, since the kernel has no internet). Empty for every other method."""
    params = json.loads((REPO / "predict" / "merge_params.json").read_text())
    return params["variants"].get(method, {}).get("kaggle", {})


def write_code_zip(dst: Path) -> list[str]:
    """code.zip with code_files()."""
    files = code_files()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(REPO / f, f)
    return files


PLACEHOLDER_RUN_LINE = 'PLACEHOLDER_RUN = "subset"'
SUBSET_RECORD = "placeholder_subset.json"  # deploy/notebook.py's record of a subset run's predicted molecules


def notebook_source(method: str, full_placeholder: bool = False) -> str:
    """deploy/notebook.py with the method baked in; with `full_placeholder`, a run on the placeholder predicts all of
    it rather than its 40-molecule subset (the hidden test is always predicted in full)."""
    source = (REPO / "deploy" / "notebook.py").read_text()
    assert 'METHOD = "__METHOD__"' in source, "deploy/notebook.py lost its METHOD placeholder"
    assert PLACEHOLDER_RUN_LINE in source, "deploy/notebook.py lost its PLACEHOLDER_RUN line"
    assert method in METHODS, f"unknown method {method!r}; one of {METHODS}"
    source = source.replace('METHOD = "__METHOD__"', f'METHOD = "{method}"')
    return source.replace(PLACEHOLDER_RUN_LINE, 'PLACEHOLDER_RUN = "full"') if full_placeholder else source


def write_kernel(kernel_dir: Path, user: str, method: str, full_placeholder: bool = False) -> None:
    """notebook.ipynb (one code cell), the same source as notebook.py for the dry run, and kernel-metadata.json."""
    kernel_dir.mkdir(parents=True, exist_ok=True)
    source = notebook_source(method, full_placeholder)
    (kernel_dir / "notebook.py").write_text(source)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (kernel_dir / "notebook.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    extra = variant_kaggle(method)
    meta = {"id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": bool(extra.get("gpu", False)), "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [f"{user}/{DATASET_SLUG}"] + ([f"{user}/{CODE_DATASET_SLUG}"] if (CODE_DATASET / CODE_MARKER).exists() else [])
            + [f"{user}/{d['slug']}" for d in extra.get("datasets", [])],
            "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": []}
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    (kernel_dir / "method.txt").write_text(method + "\n")
    print(f"kernel {kernel_dir}: method {method}")


def git_commit() -> str:
    commit = sh("git", "rev-parse", "--short", "HEAD", capture=True, cwd=REPO).stdout.strip()
    dirty = bool(sh("git", "status", "--porcelain", "--untracked-files=no", capture=True, cwd=REPO).stdout.strip())  # changes to tracked files
    return commit + ("-dirty" if dirty else "")


def build(args) -> None:
    """Assemble build/kaggle/dataset and build/kaggle/kernel."""
    user = kaggle_user()
    ds, wheels = OUT / "dataset", OUT / "wheels"
    ds.mkdir(parents=True, exist_ok=True)
    wheels.mkdir(parents=True, exist_ok=True)
    for old in ds.iterdir():
        old.unlink()
    for py in RDKIT_PYTHONS:  # downloaded once, kept in build/kaggle/wheels
        if not list(wheels.glob(f"rdkit-*-cp{py.replace('.', '')}-*manylinux*_x86_64.whl")):
            sh("uvx", "--from", "pip", "pip", "download", "rdkit==2026.3.3", "--only-binary=:all:", "--no-deps",
               "--python-version", py, "--platform", "manylinux_2_28_x86_64", "-d", str(wheels), "-q")
    for w in wheels.glob("rdkit-*.whl"):
        link_or_copy(w, ds / w.name)
    assert LIBRARY.exists() and POOL.exists(), f"missing {LIBRARY} or {POOL}: run the cleaning and pool/build.py first"
    for name, src in RANKER_FILES.items():
        assert src.exists(), f"missing {src}: the merge methods need the ranker's checkpoint, its tier-A embeddings and the tier-A cache"
    free = shutil.disk_usage(ds).free
    print(f"free disk {free / 1e9:,.1f} GB")
    assert free > 8e9, "the dataset needs about 4 GB of new files (the rest are hard links): free some disk first"
    pool_info = write_pool_subset(POOL, ds / "pool.parquet", POOL_COLUMNS, POOL_DATASET_TIERS)
    rows = {"library.parquet": write_parquet_subset(LIBRARY, ds / "library.parquet", LIBRARY_COLUMNS), "pool.parquet": pool_info["rows"]}
    for name, src in RANKER_FILES.items():  # hard links: the checkpoint and the embeddings are large and unchanged
        link_or_copy(src, ds / name)
    code = write_code_zip(ds / "code.zip")
    import pyarrow.parquet as pq
    emb_meta = {k.decode(): v.decode() for k, v in (pq.read_schema(ds / "pool_A_embeddings_keys.parquet").metadata or {}).items()}
    manifest = {"built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
                "competition": COMPETITION, "library": str(LIBRARY.relative_to(REPO)), "pool": str(POOL.relative_to(REPO)), "pool_tiers": POOL_DATASET_TIERS,
                "pool_row_groups": pool_info["row_groups"], "rows": rows, "ranker": {name: str(src.relative_to(REPO)) for name, src in RANKER_FILES.items()},
                "ranker_structure_digest": emb_meta.get("structure_digest"), "code": code, "methods": METHODS,
                "rdkit_wheels": sorted(w.name for w in ds.glob("rdkit-*.whl")),
                "bytes": {p.name: p.stat().st_size for p in sorted(ds.iterdir())}}
    (ds / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "mass-spec pipeline", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    write_kernel(OUT / "kernel", user, args.method)
    total = sum(manifest["bytes"].values())
    print(f"dataset {ds}: {len(manifest['bytes'])} files, {total / 1e6:,.0f} MB")


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_code(args) -> None:
    """build/kaggle/code_dataset: code.zip, merge_params.json, pool_counts.parquet (molecule_key, pmid_count, patent_count
    and n_taxa of the pool's tiers A and B, the keys with a count above 0), code_manifest.json, dataset-metadata.json."""
    from predict.merge import PoolCounts
    user = kaggle_user()
    ds = CODE_DATASET
    ds.mkdir(parents=True, exist_ok=True)
    for old in ds.iterdir():
        old.unlink()
    code = write_code_zip(ds / "code.zip")
    shutil.copy2(REPO / "predict" / "merge_params.json", ds / "merge_params.json")
    counts = PoolCounts.read(POOL, POOL_DATASET_TIERS, log=print)
    counts.write(ds / "pool_counts.parquet")
    manifest = {"built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(), "code": code,
                "merge_params_sha256": sha256(ds / "merge_params.json"), "pool": str(POOL.relative_to(REPO)), "pool_tiers": POOL_DATASET_TIERS,
                "pool_counts_keys": len(counts), "pool_counts_columns": ["molecule_key", "pmid_count", "patent_count"] + (["n_taxa"] if counts.taxa is not None else []),
                "rerank_model_sha256": sha256(REPO / "predict" / "rerank_model.json"), "rerank_models_sha256": {p.name: sha256(p) for p in sorted((REPO / "predict").glob("rerank_model*.json"))},
                "methods": METHODS, "big_dataset": f"{user}/{DATASET_SLUG}",
                "bytes": {p.name: p.stat().st_size for p in sorted(ds.iterdir())}}
    (ds / CODE_MARKER).write_text(json.dumps(manifest, indent=1) + "\n")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "mass-spec code", "id": f"{user}/{CODE_DATASET_SLUG}", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    print(f"code dataset {ds}: " + ", ".join(f"{k} {v / 1e6:,.2f} MB" for k, v in manifest["bytes"].items()) + f"; {len(counts):,} keys with counts")
    write_kernel(OUT / "kernel", user, args.method)


def predicted_molecules(output_dir: Path) -> list[str] | None:
    """The molecules a subset run predicted (the notebook's placeholder_subset.json); None for a full run."""
    record = output_dir / SUBSET_RECORD
    return json.loads(record.read_text())["predicted"] if record.exists() else None


def score_placeholder(submission: Path, molecules: list[str] | None = None) -> dict | None:
    """MRR of a submission on the placeholder test against its recovered answer key (scripts/placeholder_answers.py),
    over `molecules` only when given (a subset run's predicted molecules; the rest are padding)."""
    if not PLACEHOLDER_ANSWERS.exists():
        return None
    from benchmark.scorer import read_submission, score
    answers = pd.read_parquet(PLACEHOLDER_ANSWERS)
    if molecules is not None:
        answers = answers[answers["molecule_id"].astype(str).isin(set(molecules))]
        assert len(answers) == len(molecules), f"{len(molecules) - len(answers)} predicted molecules have no placeholder answer"
    s, _ = score(read_submission(submission), answers, slices=())
    return {k: s[k] for k in ("n", "mrr", "hit@1", "hit@25")}


def dry_run(args) -> None:
    """Run the generated notebook locally the way Kaggle would: fresh venv, /kaggle-shaped tree, no project install.
    With `--methods`, once per method (the kernel's own notebook is left as it was)."""
    root = OUT / "dry_run"
    venv = root / "venv"
    py = venv / "bin" / "python"
    if not py.exists():
        sh("uv", "venv", "--seed", "--python", args.python, str(venv), "-q")
    methods = args.methods or [(OUT / "kernel" / "method.txt").read_text().strip()]
    extra_deps = [d for m in methods for d in variant_kaggle(m).get("pip", [])]  # what Kaggle's image has and a method needs (rankers/README.md)
    sh("uv", "pip", "install", "--python", str(py), "-q", *RUNTIME_DEPS, *extra_deps)  # a no-op when present; adds what a new method needs
    records = json.loads(DRY_RUN_RECORD.read_text()) if DRY_RUN_RECORD.exists() else {}
    for method in methods:
        records[method] = dry_run_one(py, root, method, args.full_placeholder)
        DRY_RUN_RECORD.parent.mkdir(parents=True, exist_ok=True)
        DRY_RUN_RECORD.write_text(json.dumps(records, indent=1) + "\n")
        check = records[method].get("placeholder_check")
        assert check is None or check["pass"], f"{method}: {check}"  # after the record is kept


def dry_run_one(py: Path, root: Path, method: str, full_placeholder: bool = False) -> dict:
    """One method through a copy of the kernel's notebook against a fresh /kaggle-shaped tree; its record."""
    kroot = root / "kaggle"
    shutil.rmtree(kroot, ignore_errors=True)
    comp = kroot / "input" / "competitions" / COMPETITION
    comp.mkdir(parents=True)
    (comp / "test.parquet").symlink_to(TEST_PARQUET)
    (kroot / "input" / "datasets").mkdir()
    (kroot / "input" / "datasets" / DATASET_SLUG).symlink_to(OUT / "dataset", target_is_directory=True)
    if (CODE_DATASET / CODE_MARKER).exists():
        (kroot / "input" / "datasets" / CODE_DATASET_SLUG).symlink_to(CODE_DATASET, target_is_directory=True)
    for d in variant_kaggle(method).get("datasets", []):  # the method's own datasets (an extra scorer's weights), from their local copies
        local = REPO / d["local"]
        assert local.is_dir(), f"{method}: the local copy of dataset {d['slug']} is missing: {local}"
        (kroot / "input" / "datasets" / d["slug"]).symlink_to(local.resolve(), target_is_directory=True)
    (kroot / "working").mkdir()
    nb = root / f"notebook_{method}.py"
    nb.write_text(notebook_source(method, full_placeholder))
    t0 = time.time()
    sh(str(py), str(nb), env={**os.environ, "KAGGLE_ROOT": str(kroot)})
    seconds = round(time.time() - t0, 1)
    sub = kroot / "working" / "submission.csv"
    n = validate_submission(sub)
    print(f"dry run ({method}) wrote a valid submission for {n} molecules in {seconds} s")
    timing = json.loads((kroot / "working" / "timing.json").read_text())
    record = {"ran": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(), "dataset_built": json.loads((OUT / "dataset" / "manifest.json").read_text())["built"],
              "code_dataset_built": json.loads((CODE_DATASET / CODE_MARKER).read_text())["built"] if (CODE_DATASET / CODE_MARKER).exists() else None,
              "pool_counts": timing.get("pool_counts"),
              "molecules": n, "kernel_s": seconds, "predict_total_s": timing.get("total_s"), "stages_s": timing.get("stages_s"),
              "ranker_stages_s": timing.get("ranker_stages_s"), "ranker_counts": timing.get("ranker_counts"), "fallback_molecules": timing.get("fallback_molecules"),
              "guesses_min_mean_max": [timing.get("guesses_min"), timing.get("guesses_mean"), timing.get("guesses_max")]}
    molecules = predicted_molecules(kroot / "working")
    record["placeholder_run"] = "full" if molecules is None else f"subset of {len(molecules)}"
    s = score_placeholder(sub, molecules)
    if s is not None:
        print(f"on the placeholder's answer key ({record['placeholder_run']}): {s}")
        record["placeholder"] = {k: round(float(v), 4) if isinstance(v, float) else v for k, v in s.items()}
        if method == "merge_nolib":  # no library: the placeholder's answers are not promoted; every molecule must still get a valid row
            record["placeholder_check"] = {"rule": "a row for every molecule", "pass": n == pd.read_parquet(TEST_PARQUET, columns=["molecule_id"])["molecule_id"].nunique()}
        else:  # every placeholder spectrum is in the library at cosine 1.0, above the cutoff (merge_rerank: docs/merges/merge_reranker.md, item 5)
            rule, ok = ("MRR at or above 0.99", s["mrr"] >= 0.99) if method.startswith("merge_rerank") else ("MRR above 0.99", s["mrr"] > 0.99)
            record["placeholder_check"] = {"rule": rule + ": the placeholder's spectra are in the library at cosine 1.0", "pass": bool(ok)}
    return record


def dataset_status(ref: str) -> dict | None:
    """Kaggle's JSON status of a dataset, or None when it does not exist."""
    r = sh("kaggle", "datasets", "status", ref, "--format", "json", capture=True, check=False)
    if r.returncode != 0:  # Kaggle answers 403, not 404, for a dataset that does not exist
        if re.search(r"not found|404|403|forbidden|does not exist", (r.stdout + r.stderr).lower()):
            return None
        raise RuntimeError(r.stdout + r.stderr)
    return json.loads(r.stdout)


def upload(args) -> None:
    """Create the dataset (`--code`: the code dataset; `--dir` with `--slug`: a method's own dataset, e.g. an extra
    scorer's weights) or add a version; wait until it is ready for kernels."""
    if args.dir:
        assert args.slug, "--dir needs --slug"
        ds, ref, marker = Path(args.dir).resolve(), f"{kaggle_user()}/{args.slug}", None
        meta = ds / "dataset-metadata.json"
        if not meta.exists():
            meta.write_text(json.dumps({"title": args.slug, "id": ref, "licenses": [{"name": "other"}]}, indent=1) + "\n")
    elif args.code:
        ds, ref, marker = CODE_DATASET, f"{kaggle_user()}/{CODE_DATASET_SLUG}", CODE_MARKER
    else:
        ds, ref, marker = OUT / "dataset", f"{kaggle_user()}/{DATASET_SLUG}", "manifest.json"
    t0 = time.time()
    if marker is None:
        message = args.message or f"uploaded from {git_commit()}"
    else:
        manifest = json.loads((ds / marker).read_text())
        message = args.message or f"built {manifest['built']} from {manifest['git_commit']}"
    before = dataset_status(ref)
    if before is None:
        sh("kaggle", "datasets", "create", "-p", str(ds), "--keep-tabular", "--dir-mode", "skip")
        wanted = 1
    else:  # Kaggle processes a new version asynchronously: the status stays "ready" for the old version meanwhile
        sh("kaggle", "datasets", "version", "-p", str(ds), "--keep-tabular", "--dir-mode", "skip", "-m", message)
        wanted = int(before.get("current_version_number", 0)) + 1
    for _ in range(180):
        status = dataset_status(ref) or {}
        print(f"dataset {ref}: {status} (waiting for version {wanted})", flush=True)
        if str(status.get("status", "")).lower() == "ready" and int(status.get("current_version_number", 0)) >= wanted:
            print(f"dataset {ref} version {wanted} ready, {time.time() - t0:.0f} s after the upload started")
            return
        time.sleep(20)
    raise TimeoutError(f"dataset {ref} version {wanted} not ready after 60 min")


def push(args) -> None:
    """Regenerate the kernel for the method, push it, record the version, wait for the run, download its output."""
    user = kaggle_user()
    write_kernel(OUT / "kernel", user, args.method, args.full_placeholder)
    r = sh("kaggle", "kernels", "push", "-p", str(OUT / "kernel"), capture=True)
    print(r.stdout + r.stderr)
    m = re.search(r"version (\d+)", r.stdout + r.stderr, flags=re.I)
    (OUT / "kernel" / "last_push.json").write_text(json.dumps(
        {"version": int(m.group(1)) if m else None, "method": args.method, "placeholder_run": "full" if args.full_placeholder else "subset",
         "pushed": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}) + "\n")
    ref = f"{user}/{KERNEL_SLUG}"
    for _ in range(360):
        status = sh("kaggle", "kernels", "status", ref, capture=True).stdout.strip()
        print(f"{dt.datetime.now():%H:%M:%S} {status}", flush=True)
        low = status.lower()
        if "complete" in low or "error" in low or "cancel" in low:
            break
        time.sleep(30)
    output(args)


def output(args) -> None:
    """Download the latest run's files and log; print the log and validate submission.csv."""
    ref, out = f"{kaggle_user()}/{KERNEL_SLUG}", OUT / "output"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    sh("kaggle", "kernels", "output", ref, "-p", str(out), "--force")
    for log in sorted(out.glob("*.log")):  # a JSON list of {"stream_name", "time", "data"} records, or plain text
        print(f"--- {log.name}")
        text = log.read_text()
        try:
            records = json.loads(text)
        except json.JSONDecodeError:
            records = []
        if isinstance(records, list) and records and all(isinstance(r, dict) for r in records):
            print("".join(str(r.get("data", "")) for r in records))
        else:
            print(text)
    sub = out / "submission.csv"
    if sub.exists():
        print(f"submission.csv: {validate_submission(sub)} molecules, valid format")
        molecules = predicted_molecules(out)
        s = score_placeholder(sub, molecules)
        if s is not None:
            scope = "" if molecules is None else f" (the {len(molecules)} predicted molecules; the others are padding)"
            print(f"on the placeholder's answer key{scope}: {s}")
    else:
        print("no submission.csv in the output", file=sys.stderr)


def last_push() -> dict:
    last = OUT / "kernel" / "last_push.json"
    assert last.exists(), "no kernel version: run `push` first"
    return json.loads(last.read_text())


def submit(args) -> None:
    """Submit the kernel version to the competition."""
    version = args.version or last_push()["version"]
    assert version, "no kernel version: pass --version or run `push` first"
    cmd = ["kaggle", "competitions", "submit", COMPETITION, "-k", f"{kaggle_user()}/{KERNEL_SLUG}", "-v", str(version),
           "-f", "submission.csv", "-m", args.message]
    if args.wait:
        cmd += ["--wait", str(args.wait)]
    sh(*cmd)
    submissions(args)


def submissions(args) -> None:
    """List the competition submissions and their scores; the list is also saved to results/kaggle/submissions.csv."""
    r = sh("kaggle", "competitions", "submissions", COMPETITION, "--csv", capture=True)
    print(r.stdout)
    if r.stdout.startswith("ref,"):
        (RECORDS / "submissions.csv").write_text(r.stdout if r.stdout.endswith("\n") else r.stdout + "\n")


def record(args) -> None:
    """results/kaggle/v<version>/: the run's log (notebook output only), submission.csv, timing.json, manifest.json."""
    push_info = last_push()
    version = args.version or push_info["version"]
    out, dst = OUT / "output", RECORDS / f"v{version}"
    dst.mkdir(parents=True, exist_ok=True)
    logs = sorted(out.glob("*.log"))
    assert logs and (out / "submission.csv").exists(), "run `output` first"
    text = logs[0].read_text()
    try:
        records = json.loads(text)
        text = "".join(str(r.get("data", "")) for r in records if isinstance(r, dict))
    except json.JSONDecodeError:
        pass
    (dst / "log.txt").write_text(text)
    shutil.copy2(out / "submission.csv", dst / "submission.csv")
    for name in ("timing.json", SUBSET_RECORD):
        if (out / name).exists():
            shutil.copy2(out / name, dst / name)
    shutil.copy2(OUT / "dataset" / "manifest.json", dst / "manifest.json")
    if (CODE_DATASET / CODE_MARKER).exists():
        shutil.copy2(CODE_DATASET / CODE_MARKER, dst / CODE_MARKER)
    (dst / "push.json").write_text(json.dumps(push_info, indent=1) + "\n")
    print(f"recorded kernel version {version} ({push_info.get('method')}) in {dst}")


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.split("\n")[2:]))
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--method", choices=METHODS, default="cosine_padded")
    p.set_defaults(func=build)
    p = sub.add_parser("build-code")
    p.add_argument("--method", choices=METHODS, default="merge_prior")
    p.set_defaults(func=build_code)
    p = sub.add_parser("dry-run")
    p.add_argument("--python", default="3.13", help="Python for the fresh venv (default 3.13, as on Kaggle)")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=None, help="run each method's notebook (default: the built kernel's method)")
    p.add_argument("--full-placeholder", action="store_true", help="predict the whole placeholder, not its 40-molecule subset")
    p.set_defaults(func=dry_run)
    p = sub.add_parser("upload")
    p.add_argument("-m", "--message", default=None)
    p.add_argument("--code", action="store_true", help="upload the code dataset (build-code) instead of the big one")
    p.add_argument("--dir", default=None, help="upload this directory as the dataset --slug (a method's own dataset, e.g. an extra scorer's weights)")
    p.add_argument("--slug", default=None, help="with --dir: the dataset's slug (owned by the logged-in user)")
    p.set_defaults(func=upload)
    p = sub.add_parser("push")
    p.add_argument("--method", choices=METHODS, default="cosine_padded")
    p.add_argument("--full-placeholder", action="store_true",
                   help="the run predicts the whole placeholder (hours), not its 40-molecule subset; the hidden test is always predicted in full")
    p.set_defaults(func=push)
    sub.add_parser("output").set_defaults(func=output)
    p = sub.add_parser("submit")
    p.add_argument("-m", "--message", required=True)
    p.add_argument("--version", type=int, default=None, help="kernel version (default: the last push)")
    p.add_argument("--wait", type=int, default=None, metavar="SECONDS", help="wait for the score, up to SECONDS")
    p.set_defaults(func=submit)
    sub.add_parser("submissions").set_defaults(func=submissions)
    p = sub.add_parser("record")
    p.add_argument("--version", type=int, default=None, help="kernel version (default: the last push)")
    p.set_defaults(func=record)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
