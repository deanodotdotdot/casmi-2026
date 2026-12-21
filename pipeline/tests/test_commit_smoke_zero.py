"""Tests for fast `--commit-smoke-n 0` (`COMMIT_SMOKE_N = 0`) instant Kaggle commit mode.

Verifies:
  1. `kaggle_upload.commit_smoke_value(0)` and `notebook.commit_smoke_count(0)` accept `0`,
     while still rejecting negative integers and booleans.
  2. `kaggle_upload.notebook_source(..., commit_smoke_n=0)` patches `COMMIT_SMOKE_N = 0` cleanly
     and CLI `notebook --commit-smoke-n 0` writes the patched `notebook.ipynb`.
  3. When `KAGGLE_IS_COMPETITION_RERUN` is unset / `"0"` / `"false"` and `COMMIT_SMOKE_N = 0`:
     - `notebook.main()` still validates `stack_options()` / profile wiring first (so config typos fail fast!).
     - Skips inference (`submission.run` is NEVER called) and multi-GB `to_tmp` copies.
     - Writes a valid schema-checked dummy `submission.csv` (`CCO` for every `molecule_id` in test order)
       that passes `submission.check(..., parse=True)`.
     - Emits `record_commit_smoke_zero.json` in `WORK`.
  4. When `KAGGLE_IS_COMPETITION_RERUN` is `"1"` (competition rerun) and `COMMIT_SMOKE_N = 0`:
     - ALWAYS bypasses commit-smoke-0 and runs the full real pipeline untouched!
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from pipeline import submission as SUBMISSION
from pipeline.formula import rules as R
from pipeline.formula_to_isomer import index as X

ROOT = Path(__file__).resolve().parents[2]
QUIET = {"log": lambda *a: None}


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tiny_index(tmp_path: Path) -> Path:
    rows = [
        ("CC(=O)O", "B", 176, 10, 5, 0, {"in_norman"}),
        ("COC=O", "B", 7865, 1, 0, 0, set()),
        ("OCC=O", "B", 756, 0, 0, 0, set()),
    ]
    recs = [
        {
            "molecule_key": "LISTKEY",
            "smiles": s,
            "exact_mass": float(i),
            "tier": tier,
            "cid": cid,
            "pmid_count": p,
            "patent_count": q,
            "n_taxa": n,
            **{f: f in flags for f in X.FLAGS},
        }
        for i, (s, tier, cid, p, q, n, flags) in enumerate(rows)
    ]
    schema = pa.schema([
        ("molecule_key", pa.large_string()),
        ("smiles", pa.large_string()),
        ("exact_mass", pa.float64()),
        ("tier", pa.string()),
        ("cid", pa.int64()),
        ("pmid_count", pa.int32()),
        ("patent_count", pa.int32()),
        ("n_taxa", pa.int32()),
        *[(f, pa.bool_()) for f in X.FLAGS],
    ])
    lst = tmp_path / "list.parquet"
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), lst)
    idx_dir = tmp_path / "index"
    X.build(lst, idx_dir, processes=1, chunk_rows=4, **QUIET)
    return idx_dir


def _write_tiny_test_spectra(path: Path) -> Path:
    specs = [
        ("mol_001", "C2H4O2", "[M+H]+", "positive"),
        ("mol_002", "C2H4O2", "[M-H]-", "negative"),
        ("mol_003", "C2H4O2", "[M+H]+", "positive"),
        ("mol_003", "C2H4O2", "[M-H]-", "negative"),
        ("mol_004", "C2H4O2", "[M+CH2O2-H]-", "negative"),
    ]
    rows = []
    for i, (mid, form, adduct, mode) in enumerate(specs):
        mass = float(R.mass_of(R.parse_formula(form)[None, :])[0])
        pmz = round(precursor_mz(mass, adduct), 4)
        rows.append({
            "molecule_id": mid,
            "spectrum_id": f"s{i}",
            "ms2_mzs": [round(pmz * 0.5, 4), round(pmz * 0.75, 4)],
            "ms2_normalized_intensities": [1.0, 0.5],
            "adduct": adduct,
            "ionization_mode": mode,
            "precursor_mz": pmz,
        })
    pq.write_table(
        pa.Table.from_pylist(
            rows,
            schema=pa.schema([
                ("molecule_id", pa.large_string()),
                ("spectrum_id", pa.large_string()),
                ("ms2_mzs", pa.list_(pa.float64())),
                ("ms2_normalized_intensities", pa.list_(pa.float64())),
                ("adduct", pa.large_string()),
                ("ionization_mode", pa.large_string()),
                ("precursor_mz", pa.float64()),
            ]),
        ),
        path,
    )
    return path


def test_commit_smoke_zero_validation_and_notebook_source(tmp_path: Path, monkeypatch) -> None:
    nb = _load_module("csz_nb_val", "pipeline/deploy/notebook.py")
    ku = _load_module("csz_ku_val", "pipeline/deploy/kaggle_upload.py")

    assert nb.commit_smoke_count(None) is None
    assert nb.commit_smoke_count(0) == 0
    assert nb.commit_smoke_count(16) == 16
    assert ku.commit_smoke_value(None) is None
    assert ku.commit_smoke_value(0) == 0
    assert ku.commit_smoke_value(16) == 16

    for bad in (-1, -100, True, False, 1.5, "0"):
        with pytest.raises(SystemExit):
            nb.commit_smoke_count(bad)
        with pytest.raises(SystemExit):
            ku.commit_smoke_value(bad)

    patched = ku.notebook_source("formula-only", commit_smoke_n=0)
    assert "\nCOMMIT_SMOKE_N = 0  # set by kaggle_upload.py notebook --commit-smoke-n" in patched
    ns: dict = {}
    exec(compile(patched, "patched_zero_nb.py", "exec"), ns)
    assert ns["COMMIT_SMOKE_N"] == 0 and ns["WEIGHTS"] == "formula-only"

    # CLI `notebook --commit-smoke-n 0`
    monkeypatch.setattr(ku, "NOTEBOOK", tmp_path / "nb_out")
    monkeypatch.setattr(ku, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(ku, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "notebook", "--weights", "formula-only", "--commit-smoke-n", "0"])
    ku.main()
    nb_src = json.loads((tmp_path / "nb_out" / "notebook.ipynb").read_text())["cells"][0]["source"]
    assert "COMMIT_SMOKE_N = 0  # set by kaggle_upload.py notebook --commit-smoke-n" in nb_src


@pytest.mark.slow
def test_commit_smoke_zero_fast_commit_vs_competition_rerun(tmp_path: Path, monkeypatch, capsys) -> None:
    """COMMIT_SMOKE_N=0 skips inference on commit runs, validates stack_options, writes valid CCO CSV + record;
    on KAGGLE_IS_COMPETITION_RERUN=1 it bypasses commit-smoke-0 and runs the full real pipeline."""
    nb = _load_module("csz_nb_e2e", "pipeline/deploy/notebook.py")
    idx_dir = _write_tiny_index(tmp_path)
    test_path = _write_tiny_test_spectra(tmp_path / "test.parquet")
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    (ref_dir / "peak_mz.npy").write_bytes(b"stub")

    def _setup(tag: str, env_val: str | None, *, bad_stack: bool = False):
        work = tmp_path / tag / "work"
        out = tmp_path / tag / "out"
        work.mkdir(parents=True, exist_ok=True)
        files = {
            "test.parquet": test_path,
            "index.arrow": idx_dir / "index.arrow",
            "peak_mz.npy": ref_dir / "peak_mz.npy",
            "pipeline/run.py": ROOT / "pipeline" / "run.py",
        }
        monkeypatch.setattr(nb, "find", lambda n: [files[n]] if n in files else [])
        monkeypatch.setattr(nb, "to_tmp", lambda src, name: src)
        monkeypatch.setattr(nb, "WORK", work)
        monkeypatch.setattr(nb, "OUT", out)
        monkeypatch.setattr(nb, "CODE", work / "code")
        monkeypatch.setattr(nb, "WEIGHTS", "formula-only")
        monkeypatch.setattr(nb, "COMMIT_SMOKE_N", 0)
        monkeypatch.setattr(nb, "LIBRARY_MODE", "not_a_real_mode" if bad_stack else "legacy")
        monkeypatch.setattr(nb.shutil, "copytree", lambda src, dst, dirs_exist_ok=True: dst)
        if env_val is None:
            monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
        else:
            monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", env_val)
        return work, out

    # 1. Config typo fails fast EVEN in commit-smoke-0 mode
    _setup("bad_cfg", "0", bad_stack=True)
    with pytest.raises((SystemExit, ValueError)):
        nb.main()

    # 2. Commit run (KAGGLE_IS_COMPETITION_RERUN="0"): skips submission.run, writes valid CCO CSV + record_commit_smoke_zero.json
    orig_sub_run = SUBMISSION.run
    work_zero, _ = _setup("commit_zero", "0", bad_stack=False)

    def _forbid_run(*args, **kwargs):
        raise AssertionError("submission.run must NOT be called in COMMIT_SMOKE_N=0 commit mode")

    monkeypatch.setattr(SUBMISSION, "run", _forbid_run)
    capsys.readouterr()
    nb.main()
    stdout_zero = capsys.readouterr().out
    assert "commit smoke zero mode:" in stdout_zero

    sub_df = pd.read_csv(work_zero / "submission.csv", dtype=str, keep_default_na=False)
    SUBMISSION.check(sub_df, test_path, parse=True)
    assert sub_df["molecule_id"].tolist() == ["mol_001", "mol_002", "mol_003", "mol_004"]
    assert sub_df["smiles"].tolist() == ["CCO"] * 4

    rec_path = work_zero / "record_commit_smoke_zero.json"
    assert rec_path.is_file()
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["mode"] == "commit_smoke_zero"
    assert rec["commit_smoke_n"] == 0
    assert rec["competition_rerun"] is False
    assert rec["n_molecules"] == 4
    assert rec["fallback_smiles"] == "CCO"
    assert rec["weights"] == "formula-only"

    # 3. Competition rerun (KAGGLE_IS_COMPETITION_RERUN="1"): ALWAYS runs full real pipeline untouched!
    work_rerun, _ = _setup("rerun", "1", bad_stack=False)
    seen_mols: list[int] = []

    def _wrapped_run(spectra, out_dir, **kw):
        t_in = pq.read_table(spectra, columns=["molecule_id"])
        seen_mols.append(len(set(t_in.column("molecule_id").to_pylist())))
        kw["reference"] = None
        kw["processes"] = 1
        return orig_sub_run(spectra, out_dir, **kw)

    monkeypatch.setattr(SUBMISSION, "run", _wrapped_run)
    capsys.readouterr()
    nb.main()
    stdout_rerun = capsys.readouterr().out
    assert "competition rerun detected: running full test set" in stdout_rerun
    assert seen_mols == [4]
    assert not (work_rerun / "record_commit_smoke_zero.json").exists()
    for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
        assert (work_rerun / f"record_{st}.json").is_file()
    sub_rerun = pd.read_csv(work_rerun / "submission.csv", dtype=str, keep_default_na=False)
    SUBMISSION.check(sub_rerun, test_path, parse=True)
    # Real predictions from tiny index (C2H4O2 has 3 isomers joined by ';'), NOT 'CCO' placeholder
    assert len(sub_rerun.set_index("molecule_id").loc["mol_001", "smiles"].split(";")) == 3
