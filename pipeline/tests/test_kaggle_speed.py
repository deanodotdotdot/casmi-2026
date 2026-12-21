"""Unit and end-to-end tests for the two Kaggle speedup upgrades:
1. KAGGLE_IS_COMPETITION_RERUN fast commit smoke mode (`COMMIT_SMOKE_N` / `--commit-smoke-n`).
2. Bit-exact row-aligned precomputed `index_np_score.npy` builder, O(1) lookup in `formula_to_isomer/stage.py`,
   priority #1 zero-compute pickup in `structure_prior.resolve_np_scores()`, CLI/runner threading, and Kaggle
   bundling/auto-discovery.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from pipeline import run as PIPELINE_RUN
from pipeline import submission as SUBMISSION
from pipeline.formula import rules as R
from pipeline.formula_rank import stage as FR
from pipeline.formula_to_isomer import index as X
from pipeline.formula_to_isomer import stage as F2I
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import build_index_np_score as BUILD_NP
from pipeline.isomer_rank import structure_prior as SP

ROOT = Path(__file__).resolve().parents[2]
QUIET = {"log": lambda *a: None}


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_notebook(name: str = "kaggle_speed_notebook"):
    return _load_module(name, "pipeline/deploy/notebook.py")


def _load_kaggle_upload(name: str = "kaggle_speed_upload"):
    return _load_module(name, "pipeline/deploy/kaggle_upload.py")


def _fkey(formula: str) -> int:
    return int(R.pack_keys(R.parse_formula(formula))[0])


def _write_tiny_index(tmp_path: Path) -> Path:
    rows = [
        ("CC(=O)O", "B", 176, 10, 5, 0, {"in_norman"}),
        ("CC(=O)[O-]", "A", -1, 0, 0, 3, {"in_coconut"}),
        ("COC=O", "B", 7865, 1, 0, 0, set()),
        ("OCC=O", "B", 756, 0, 0, 0, set()),
        ("Oc1ccccn1", "B", 8871, 3, 0, 0, set()),
        ("C[N+](C)(C)C", "B", 14798, 0, 0, 0, set()),
        ("CCN(C)C", "B", 11723, 0, 0, 0, set()),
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


def _write_scores(path: Path, rows, molecules) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    mid = np.array([r[0] for r in rows], object)
    fk = np.array([_fkey(r[1]) for r in rows], np.uint64)
    llr = np.array([r[2] for r in rows], np.float64)
    o = FR.order(mid, llr, fk)
    cols = {"molecule_id": pa.array(mid[o].tolist(), pa.string()), "formula_key": pa.array(fk[o], pa.uint64())}
    for s in FR.SCHEMA.names[2:]:
        cols[s] = pa.array(llr[o] if s == "llr" else np.full(len(o), np.nan), pa.float64())
    pq.write_table(pa.table(cols, schema=FR.SCHEMA), path / "scores.parquet")
    mols = [
        {
            "molecule_id": m,
            "n_formulas": nf,
            "n_scored": int((mid == m).sum()),
            "n_unscored": int(np.isnan(llr[mid == m]).sum()),
            "n_spectra": 1,
            "n_spectra_usable": u,
            "seconds": 0.0,
        }
        for m, nf, u in molecules
    ]
    pq.write_table(pa.Table.from_pylist(mols, schema=FR.MOLECULE_SCHEMA), path / "molecules.parquet")
    record = {
        "stage": "formula_rank",
        "contract": FR.CONTRACT,
        "config": {"restricted": False},
        "input": {"restrict_to": None, "restrict_to_sha256": None},
    }
    (path / "record.json").write_text(json.dumps(record))
    return path


def _write_multi_adduct_spectra(path: Path) -> Path:
    """Create a 10-molecule raw spectra file covering [M+H]+-only, [M-H]- -only, [M+CH2O2-H]-, dual-mode, and [M+Na]+."""
    specs = [
        ("m_pos_1", "C2H4O2", "[M+H]+", "positive"),
        ("m_pos_2", "C4H11N", "[M+H]+", "positive"),
        ("m_pos_3", "C5H5NO", "[M+H]+", "positive"),
        ("m_neg_1", "C2H4O2", "[M-H]-", "negative"),
        ("m_neg_2", "C5H5NO", "[M-H]-", "negative"),
        ("m_form_1", "C2H4O2", "[M+CH2O2-H]-", "negative"),
        ("m_form_2", "C4H11N", "[M+CH2O2-H]-", "negative"),
        ("m_form_2", "C4H11N", "[M+H]+", "positive"),
        ("m_dual_1", "C2H4O2", "[M+H]+", "positive"),
        ("m_dual_1", "C2H4O2", "[M-H]-", "negative"),
        ("m_dual_2", "C5H5NO", "[M+H]+", "positive"),
        ("m_dual_2", "C5H5NO", "[M-H]-", "negative"),
        ("m_na_1", "C2H4O2", "[M+Na]+", "positive"),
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


# ============================================================================== 1. Feature 1: KAGGLE_IS_COMPETITION_RERUN


def test_is_competition_rerun_env_parsing() -> None:
    nb = _load_notebook()
    for off in (None, "", "   ", "0", " 0 ", "false", "FALSE", "False"):
        env = {} if off is None else {"KAGGLE_IS_COMPETITION_RERUN": off}
        assert nb.is_competition_rerun(env) is False, f"expected False for {off!r}"
    for on in ("1", "true", "TRUE", "yes", "anything"):
        assert nb.is_competition_rerun({"KAGGLE_IS_COMPETITION_RERUN": on}) is True, f"expected True for {on!r}"


def test_select_smoke_molecules_stratified_deterministic_and_real_test(tmp_path: Path) -> None:
    nb = _load_notebook()
    spec = _write_multi_adduct_spectra(tmp_path / "test.parquet")

    # n=4 must hit all 4 core strata: [M+H]+-only, [M-H]- -only, [M+CH2O2-H]-, dual-mode
    sel4, all_mols = nb.select_smoke_molecules(spec, 4)
    assert len(all_mols) == 10 and len(sel4) == 4
    assert set(sel4) == {"m_pos_1", "m_neg_1", "m_form_1", "m_dual_1"}
    # Preserves test.parquet order
    assert sel4 == [m for m in all_mols if m in set(sel4)]

    # Deterministic even after shuffling input rows!
    t = pq.read_table(spec)
    perm = pa.array(np.arange(t.num_rows)[::-1])
    rev_spec = tmp_path / "test_rev.parquet"
    pq.write_table(t.take(perm), rev_spec)
    sel4_rev, _ = nb.select_smoke_molecules(rev_spec, 4)
    assert set(sel4_rev) == set(sel4)

    # n >= total_mols returns every molecule unchanged
    sel_all, all2 = nb.select_smoke_molecules(spec, 50)
    assert sel_all == all2 == all_mols

    # Check on real competition test.parquet when available
    real_test = ROOT / "data" / "competition" / "test.parquet"
    if real_test.is_file():
        sel16, all_real = nb.select_smoke_molecules(real_test, 16)
        assert len(all_real) == 400 and len(sel16) == 16 and len(set(sel16)) == 16
        assert sel16 == nb.select_smoke_molecules(real_test, 16)[0]
        df = pq.read_table(real_test, columns=["molecule_id", "adduct", "ionization_mode"]).to_pandas()
        sub = df[df["molecule_id"].isin(sel16)]
        per = sub.groupby("molecule_id").agg(
            ads=("adduct", set),
            modes=("ionization_mode", set),
        )
        assert any(a == {"[M+H]+"} for a in per["ads"])
        assert any(a == {"[M-H]-"} for a in per["ads"])
        assert any("[M+CH2O2-H]-" in a for a in per["ads"])
        assert any(m == {"positive", "negative"} for m in per["modes"])


def test_notebook_commit_smoke_mode_vs_rerun_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    """Real end-to-end notebook.main() (formula-only, real submission.run) tests:
    - commit mode (unset / '0' / 'false'): runs N stratified molecules, pads M-N rows, passes submission.check(..., parse=True)
    - competition rerun ('1'): bypasses smoke mode and runs full test set with zero padded rows."""
    pytest.importorskip("rdkit")
    nb = _load_notebook("nb_e2e_smoke")
    idx_dir = _write_tiny_index(tmp_path)
    test_path = _write_multi_adduct_spectra(tmp_path / "test.parquet")
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    (ref_dir / "peak_mz.npy").write_bytes(b"stub")

    # Run 1: Commit run (KAGGLE_IS_COMPETITION_RERUN="0") with COMMIT_SMOKE_N=4
    def run_case(tag: str, env_val: str | None, smoke_n: int | None):
        work = tmp_path / tag / "work"
        out = tmp_path / tag / "out"
        smoke_p = tmp_path / tag / "smoke_test.parquet"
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
        monkeypatch.setattr(nb, "SMOKE_TEST", smoke_p)
        monkeypatch.setattr(nb, "WEIGHTS", "formula-only")
        monkeypatch.setattr(nb, "COMMIT_SMOKE_N", smoke_n)
        # Skip copying whole repo tree into CODE; repo is already on sys.path
        monkeypatch.setattr(nb.shutil, "copytree", lambda src, dst, dirs_exist_ok=True: dst)
        # Run without library reference (formula-only with stub peak_mz.npy)
        orig_sub_run = SUBMISSION.run
        seen_spectra_rows: list[int] = []

        def wrapped_sub_run(spectra, out_dir, **kw):
            t_in = pq.read_table(spectra, columns=["molecule_id"])
            seen_spectra_rows.append(len(set(t_in.column("molecule_id").to_pylist())))
            kw["reference"] = None
            kw["processes"] = 1
            return orig_sub_run(spectra, out_dir, **kw)

        monkeypatch.setattr(SUBMISSION, "run", wrapped_sub_run)
        if env_val is None:
            monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
        else:
            monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", env_val)
        capsys.readouterr()
        nb.main()
        stdout = capsys.readouterr().out
        sub_df = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
        SUBMISSION.check(sub_df, test_path, parse=True)
        for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
            assert (work / f"record_{st}.json").is_file()
        return sub_df, seen_spectra_rows, stdout, smoke_p

    # Commit run with env unset, "0", and "false"
    sub_unset, seen_unset, log_unset, smoke_p = run_case("commit_unset", None, 4)
    assert seen_unset == [4] and smoke_p.is_file()
    assert "commit smoke mode: ran 4/10 molecules" in log_unset
    assert "padded remaining 6 placeholder rows" in log_unset
    all_mols = list(dict.fromkeys(pq.read_table(test_path, columns=["molecule_id"]).column("molecule_id").to_pylist()))
    assert sub_unset["molecule_id"].tolist() == all_mols
    # Selected molecules got real index predictions (e.g. m_pos_1 C2H4O2 has 3 isomers joined by ';')
    by_m = dict(zip(sub_unset["molecule_id"], sub_unset["smiles"]))
    assert len(by_m["m_pos_1"].split(";")) == 3
    assert by_m["m_pos_2"] == SUBMISSION.FALLBACK  # padded placeholder

    sub_zero, seen_zero, _, _ = run_case("commit_zero", "0", 4)
    assert seen_zero == [4] and sub_zero.equals(sub_unset)

    sub_false, seen_false, _, _ = run_case("commit_false", "false", 4)
    assert seen_false == [4] and sub_false.equals(sub_unset)

    # Competition rerun ("1"): bypasses smoke mode and runs all 10 molecules
    sub_rerun, seen_rerun, log_rerun, smoke_p_rerun = run_case("rerun", "1", 4)
    assert seen_rerun == [10] and not smoke_p_rerun.exists()
    assert "competition rerun detected: running full test set" in log_rerun
    by_r = dict(zip(sub_rerun["molecule_id"], sub_rerun["smiles"]))
    assert len(by_r["m_pos_2"].split(";")) == 2  # C4H11N real predictions, NOT padded!
    assert len(by_r["m_pos_1"].split(";")) == 3


def test_kaggle_upload_commit_smoke_patching_and_legacy_byte_identity(tmp_path: Path, monkeypatch) -> None:
    K = _load_kaggle_upload()
    raw_nb = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()

    # Legacy default byte-identity
    assert K.notebook_source(None) == raw_nb
    assert K.notebook_source(None, commit_smoke_n=None) == raw_nb
    assert K.notebook_source("formula-only") == K.notebook_source("formula-only", commit_smoke_n=None)

    # Patching COMMIT_SMOKE_N
    patched = K.notebook_source("formula-only", commit_smoke_n=16)
    assert "\nCOMMIT_SMOKE_N = 16  # set by kaggle_upload.py notebook --commit-smoke-n" in patched
    ns: dict = {}
    exec(compile(patched, "patched_smoke_nb.py", "exec"), ns)
    assert ns["COMMIT_SMOKE_N"] == 16 and ns["WEIGHTS"] == "formula-only"

    # Invalid values refused cleanly (0 is valid as instant config-validated commit mode)
    for bad in (-1, -5, True):
        with pytest.raises(SystemExit):
            K.commit_smoke_value(bad)
        with pytest.raises(SystemExit):
            K.notebook_source("formula-only", commit_smoke_n=bad)

    # CLI `notebook --commit-smoke-n 12` writes patched notebook.ipynb
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb_out")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "notebook", "--weights", "formula-only", "--commit-smoke-n", "12"])
    K.main()
    nb_src = json.loads((tmp_path / "nb_out" / "notebook.ipynb").read_text())["cells"][0]["source"]
    assert "COMMIT_SMOKE_N = 12  # set by kaggle_upload.py notebook --commit-smoke-n" in nb_src

    # Import hygiene preserved (stdlib-only pipeline.paths and pipeline.config only)
    ku_src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+pipeline\b(?!\.(?:paths|config)\b)", ku_src, re.M)


# ============================================================================== 2. Feature 2: index_np_score.npy


def test_build_index_np_score_and_formula_to_isomer_lookup(tmp_path: Path, monkeypatch) -> None:
    """Builder produces bit-exact float32 index_np_score.npy + record; formula_to_isomer attaches np_score in O(1)
    (explicit and auto-detected), refuses row/record mismatches, and structure_prior.resolve_np_scores() uses it as
    priority #1 with zero RDKit computation."""
    pytest.importorskip("rdkit")
    idx_dir = _write_tiny_index(tmp_path)
    idx = Index(idx_dir)
    npy_path = tmp_path / "np_out" / "index_np_score.npy"

    # 1. Build (1 process and 2 processes) + verify bit-exact float32 parity
    rec1 = BUILD_NP.build(idx_dir, npy_path, processes=1, chunk_rows=2, **QUIET)
    rec2 = BUILD_NP.build(idx_dir, tmp_path / "np_out2" / "index_np_score.npy", processes=2, chunk_rows=2, **QUIET)
    arr1 = np.load(npy_path)
    arr2 = np.load(tmp_path / "np_out2" / "index_np_score.npy")
    assert arr1.dtype == np.float32 and len(arr1) == idx.table.num_rows
    assert np.array_equal(arr1, arr2, equal_nan=True)
    assert rec1["npy_sha256"] == rec2["npy_sha256"]
    for req_key in (
        "source_index_path",
        "source_index_rows",
        "source_index_bytes",
        "source_index_record_sha256",
        "source_formula_keys_sha256",
        "npy_sha256",
        "dtype",
        "n_finite",
        "n_nan",
        "min",
        "max",
        "mean",
        "seconds",
    ):
        assert req_key in rec1, f"missing {req_key}"
    assert rec1["source_index_rows"] == idx.table.num_rows and rec1["dtype"] == "float32"
    assert BUILD_NP.record_path(npy_path).is_file()

    v = BUILD_NP.verify_sample(idx_dir, npy_path, n_sample=idx.table.num_rows, processes=1, **QUIET)
    assert v["bit_exact_f32"] is True and v["max_abs_diff_f32"] == 0.0 and v["max_abs_diff_f64"] <= 1e-6

    # Empty index.arrow edge case
    empty_arrow = tmp_path / "empty.arrow"
    with pa.OSFile(str(empty_arrow), "wb") as sink:
        with ipc.new_file(sink, pa.schema([("smiles", pa.large_string())])):
            pass
    rec_empty = BUILD_NP.build(empty_arrow, tmp_path / "empty_np.npy", processes=1, **QUIET)
    assert rec_empty["source_index_rows"] == 0 and rec_empty["n_finite"] == 0 and rec_empty["mean"] is None

    # 2. formula_to_isomer explicit index_np_score attaches float32 np_score column
    scores_dir = _write_scores(
        tmp_path / "scores",
        [("m1", "C2H4O2", 5.0), ("m1", "C4H11N", 3.0), ("m2", "C5H5NO", 1.0)],
        [("m1", 2, 1), ("m2", 1, 1)],
    )
    out_plain = tmp_path / "f2i_plain"
    out_np = tmp_path / "f2i_np"
    F2I.run(scores_dir, out_plain, idx, rule="top", top=5, **QUIET)
    rec_np = F2I.run(scores_dir, out_np, idx, rule="top", top=5, index_np_score=npy_path, **QUIET)

    t_plain = pq.read_table(out_plain / "candidates.parquet")
    t_np = pq.read_table(out_np / "candidates.parquet")
    assert "np_score" not in t_plain.schema.names
    assert t_np.schema.equals(F2I.CANDIDATE_SCHEMA_WITH_NP)
    assert rec_np["index"]["index_np_score"]["record_checked"] is True
    assert "np_score" in rec_np["timing_s"]

    # Every non-np_score column is identical, and np_score matches on-the-fly RDKit bit-exact in float32
    for col_name in t_plain.schema.names:
        assert t_np.column(col_name).equals(t_plain.column(col_name))
    smis = t_np.column("smiles").to_pylist()
    truth_f64 = SP.columns(smis, processes=1, sa=False)[:, 0]
    got_f32 = t_np.column("np_score").to_numpy()
    assert np.array_equal(got_f32, truth_f64.astype(np.float32), equal_nan=True)

    # 3. Auto-detection when index_np_score.npy sits beside index.arrow + opt-out with False
    beside = idx_dir / "index_np_score.npy"
    beside.write_bytes(npy_path.read_bytes())
    BUILD_NP.record_path(beside).write_bytes(BUILD_NP.record_path(npy_path).read_bytes())
    F2I.run(scores_dir, tmp_path / "f2i_auto", idx_dir, rule="top", top=5, **QUIET)
    assert "np_score" in pq.read_schema(tmp_path / "f2i_auto" / "candidates.parquet").names
    F2I.run(scores_dir, tmp_path / "f2i_off", idx_dir, rule="top", top=5, index_np_score=False, **QUIET)
    assert "np_score" not in pq.read_schema(tmp_path / "f2i_off" / "candidates.parquet").names
    beside.unlink()
    BUILD_NP.record_path(beside).unlink()

    # 4. Strict mismatch refusal: row count, non-float32 dtype/ndim/npz, missing file/record, bad/incomplete record, tampered npy
    bad_len = tmp_path / "bad_len.npy"
    np.save(bad_len, np.zeros(idx.table.num_rows + 1, dtype=np.float32))
    with pytest.raises(ValueError, match="row count mismatch"):
        F2I.run(scores_dir, tmp_path / "f2i_bad1", idx, index_np_score=bad_len, **QUIET)

    for tag, bad_arr in (
        ("int32", np.zeros(idx.table.num_rows, dtype=np.int32)),
        ("float64", np.zeros(idx.table.num_rows, dtype=np.float64)),
        ("float16", np.zeros(idx.table.num_rows, dtype=np.float16)),
        ("2d", np.zeros((idx.table.num_rows, 1), dtype=np.float32)),
    ):
        bad_dt = tmp_path / f"bad_{tag}.npy"
        np.save(bad_dt, bad_arr)
        with pytest.raises(ValueError, match="1D float32"):
            F2I.run(scores_dir, tmp_path / f"f2i_bad_{tag}", idx, index_np_score=bad_dt, **QUIET)

    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, a=arr1)
    with pytest.raises(ValueError, match="1D float32"):
        F2I.run(scores_dir, tmp_path / "f2i_bad_npz", idx, index_np_score=bad_npz, **QUIET)

    with pytest.raises(FileNotFoundError):
        F2I.run(scores_dir, tmp_path / "f2i_bad3", idx, index_np_score=tmp_path / "missing.npy", **QUIET)

    with pytest.raises(ValueError, match="index_np_score"):
        F2I.run(scores_dir, tmp_path / "f2i_bad_true", idx, index_np_score=True, **QUIET)

    # Missing companion .record.json must fail closed (never silently skip alignment hashes)
    bare_npy = tmp_path / "bare_no_rec.npy"
    bare_npy.write_bytes(npy_path.read_bytes())
    with pytest.raises(FileNotFoundError, match="companion record file is missing"):
        F2I.run(scores_dir, tmp_path / "f2i_bare", idx, index_np_score=bare_npy, **QUIET)

    # Tampered/corrupted records: wrong index_record_sha, formula_keys_sha (even with keys_sha=None!), formula_starts_sha,
    # source_index_bytes, npy_sha256, or missing required fields
    orig_rec = json.loads(BUILD_NP.record_path(npy_path).read_text())
    for field, bad_val, match in (
        ("source_index_record_sha256", "0" * 64, "source_index_record_sha256"),
        ("source_index_record_sha256", None, "source_index_record_sha256"),
        ("source_formula_keys_sha256", "0" * 64, "source_formula_keys_sha256"),
        ("source_formula_keys_sha256", None, "source_formula_keys_sha256"),
        ("source_formula_starts_sha256", "0" * 64, "source_formula_starts_sha256"),
        ("source_index_bytes", 123, "source_index_bytes"),
        ("npy_sha256", "0" * 64, "npy_sha256"),
        ("npy_bytes", 999999, "npy_bytes"),
    ):
        cand_npy = tmp_path / f"bad_{field}_{bad_val}.npy"
        cand_npy.write_bytes(npy_path.read_bytes())
        mut = dict(orig_rec)
        mut[field] = bad_val
        BUILD_NP.record_path(cand_npy).write_text(json.dumps(mut))
        with pytest.raises(ValueError, match=match):
            F2I.load_index_np_score(cand_npy, idx, keys_sha=None)

    # 5. NaN preservation through candidates.parquet & priority #1 zero-RDKit pickup in resolve_np_scores
    arr_with_nan = arr1.copy()
    arr_with_nan[0] = np.nan
    nan_npy = tmp_path / "with_nan.npy"
    np.save(nan_npy, arr_with_nan)
    nan_rec = dict(orig_rec)
    nan_rec["npy_sha256"] = BUILD_NP.sha256(nan_npy)
    nan_rec["npy_bytes"] = nan_npy.stat().st_size
    BUILD_NP.record_path(nan_npy).write_text(json.dumps(nan_rec))
    F2I.run(scores_dir, tmp_path / "f2i_nan", idx, rule="top", top=5, index_np_score=nan_npy, **QUIET)

    called_rdkit = []
    monkeypatch.setattr(SP, "columns", lambda *a, **kw: (called_rdkit.append(1), np.zeros((0, 2)))[1])
    rows = np.arange(t_np.num_rows, dtype=np.int64)
    vals, info = SP.resolve_np_scores(
        out_np / "candidates.parquet",
        rows,
        keys=t_np.column("key").to_pylist(),
        np_scores=tmp_path / "never_even_opened.parquet",
        processes=1,
        smiles_loader=lambda idx_: (_ for _ in ()).throw(AssertionError("smiles_loader should not be called")),
    )
    assert info["source"] == "candidates_column" and info["computed_rdkit"] == 0 and info["from_precomputed"] == len(rows)
    assert called_rdkit == []
    assert np.allclose(vals, truth_f64, atol=1e-6, equal_nan=True)

    vals_nan, _ = SP.resolve_np_scores(tmp_path / "f2i_nan" / "candidates.parquet", rows, processes=1)
    assert np.isnan(vals_nan[0]) and np.isfinite(vals_nan[1:]).all()


def test_cli_pipeline_and_kaggle_bundling_index_np_score(tmp_path: Path, monkeypatch) -> None:
    """Verify --index-np-score CLI forwarding in run.py/submission.py, kaggle_upload.py bundling & manifest hashing,
    and notebook.py auto-discovery (with companion record copied to /tmp and duplicate refusal)."""
    # 1. run.py and submission.py CLI forwarding
    got_run: dict = {}
    monkeypatch.setattr(PIPELINE_RUN, "run", lambda *a, **kw: got_run.update(kw) or {})
    monkeypatch.setattr(
        sys, "argv",
        ["run.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--spectra-state", "raw", "--index-np-score", "/tmp/idx_np.npy"],
    )
    PIPELINE_RUN.main()
    assert got_run["index_np_score"] == "/tmp/idx_np.npy"

    got_sub: dict = {}
    monkeypatch.setattr(SUBMISSION, "run", lambda *a, **kw: got_sub.update(kw) or Path("/tmp/o/submission.csv"))
    monkeypatch.setattr(
        sys, "argv",
        ["submission.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--index-np-score", "/tmp/idx_np.npy"],
    )
    SUBMISSION.main()
    assert got_sub["index_np_score"] == "/tmp/idx_np.npy"

    # 2. kaggle_upload.py ranker_dir bundles index_np_score.npy + companion .record.json into ranker_manifest.json
    K = _load_kaggle_upload("ku_index_np")
    rsrc = tmp_path / "ranker_src"
    rsrc.mkdir()
    ckpt_name = K.checkpoint_name()
    ckpt = rsrc / ckpt_name
    ckpt.write_bytes(b"ckpt")
    (rsrc / K.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": K.sha256(ckpt)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"whl")
    ins_src = tmp_path / "src_np" / "index_np_score.npy"
    ins_src.parent.mkdir()
    np.save(ins_src, np.array([1.0, -0.5], dtype=np.float32))
    ins_rec = ins_src.with_name("index_np_score.record.json")
    ins_rec.write_text(json.dumps({"source_index_rows": 2, "npy_sha256": K.sha256(ins_src)}) + "\n")

    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "ranker_out")
    monkeypatch.setattr(K, "glacier_files", lambda: {})
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "cafebabe")

    out = K.ranker_dir(weights="ranker", index_np_score_file=ins_src)
    manifest = json.loads((out / "ranker_manifest.json").read_text())
    assert "index_np_score.npy" in manifest["files"] and "index_np_score.record.json" in manifest["files"]
    assert manifest["files"]["index_np_score.npy"]["sha256"] == K.sha256(ins_src)
    assert manifest["files"]["index_np_score.record.json"]["sha256"] == K.sha256(ins_rec)
    assert not (out / "index_np_score.npy").is_symlink()

    # Missing file and reserved name collision checks
    with pytest.raises(SystemExit, match="missing"):
        K.ranker_dir(weights="ranker", index_np_score_file=tmp_path / "nope.npy")
    with pytest.raises(SystemExit, match="reserved"):
        K.parse_file_spec(f"{ins_src}:index_np_score.npy", "glacier_pos.pt", "--glacier-pos-file")

    # CLI prepare --index-np-score-file forwards cleanly
    monkeypatch.setattr(K, "CODE", tmp_path / "code_out")
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "prepare", "--weights", "ranker", "--index-np-score-file", str(ins_src)])
    K.main()
    assert (tmp_path / "ranker_out" / "index_np_score.npy").is_file()

    # 3. notebook.py auto-discovers index_np_score.npy, copies companion .record.json to /tmp, refuses duplicates
    nb = _load_notebook("nb_index_np")
    in_root = tmp_path / "kaggle_in"
    for rel in ("comp/test.parquet", "idx/index.arrow", "ref/peak_mz.npy", "code/pipeline/run.py"):
        p = in_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    rk_np = in_root / "ranker" / "index_np_score.npy"
    rk_np.parent.mkdir(parents=True, exist_ok=True)
    rk_np.write_bytes(ins_src.read_bytes())
    (rk_np.parent / "index_np_score.record.json").write_bytes(ins_rec.read_bytes())

    files = {
        "test.parquet": in_root / "comp" / "test.parquet",
        "index.arrow": in_root / "idx" / "index.arrow",
        "peak_mz.npy": in_root / "ref" / "peak_mz.npy",
        "pipeline/run.py": in_root / "code" / "pipeline" / "run.py",
        "index_np_score.npy": rk_np,
    }
    tmp_copy_root = tmp_path / "fake_tmp"

    def fake_to_tmp(src: Path, name: str) -> Path:
        if src.is_file():
            dst_dir = tmp_copy_root / name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            dst.write_bytes(src.read_bytes())
            return dst
        return src

    work = tmp_path / "nb_work"
    work.mkdir()
    monkeypatch.setattr(nb, "find", lambda n: [files[n]] if n in files else [])
    monkeypatch.setattr(nb, "to_tmp", fake_to_tmp)
    monkeypatch.setattr(nb, "WORK", work)
    monkeypatch.setattr(nb, "OUT", tmp_path / "nb_out")
    monkeypatch.setattr(nb, "CODE", work / "code")
    monkeypatch.setattr(nb, "WEIGHTS", "formula-only")
    monkeypatch.setattr(nb.shutil, "copytree", lambda src, dst, dirs_exist_ok=True: dst)

    sub_kw: list[dict] = []

    def fake_sub(test, out_dir, **kw):
        sub_kw.append(kw)
        for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
            (Path(out_dir) / st).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / st / "record.json").write_text("{}")
        (Path(out_dir) / "submission.csv").write_text("molecule_id,smiles\n")
        return Path(out_dir) / "submission.csv"

    monkeypatch.setattr(SUBMISSION, "run", fake_sub)
    nb.main()
    passed_np = sub_kw[-1]["index_np_score"]
    assert passed_np == tmp_copy_root / "index_np_score" / "index_np_score.npy"
    assert (passed_np.parent / "index_np_score.record.json").is_file()

    # Duplicate index_np_score.npy stops cleanly
    monkeypatch.setattr(nb, "find", lambda n: [rk_np, rk_np] if n == "index_np_score.npy" else ([files[n]] if n in files else []))
    with pytest.raises(SystemExit, match="at most one index_np_score.npy"):
        nb.main()


@pytest.mark.slow
def test_adversarial_review_edge_cases_smoke_and_index_np_score(tmp_path: Path, monkeypatch) -> None:
    """Adversarial regression suite covering:
    - is_competition_rerun None/whitespace handling
    - select_smoke_molecules edge cases (single polarity, missing columns, interleaved duplicate IDs, invalid n)
    - pad_smoke_submission safety (int IDs, duplicate/unexpected/missing selected refusal)
    - kaggle_upload combined --commit-smoke-n + --variant + Wave 1 flags, plus ranker_dir record & SHA enforcement
    - notebook.main fail-fast on bad COMMIT_SMOKE_N, stale /tmp record cleanup, co-located index_np_score.npy
    - CLI --no-index-np-score forwarding in stage.py, run.py, submission.py
    - build_index_np_score.verify_sample empty-index and mismatch checks
    - formula-only end-to-end with rdkit/torch/scipy blocked when index_np_score.npy sits beside index.arrow"""
    pytest.importorskip("rdkit")
    nb = _load_notebook("nb_adv")

    # 1. is_competition_rerun edge cases
    assert nb.is_competition_rerun({"KAGGLE_IS_COMPETITION_RERUN": None}) is False
    for on in (" 1 ", " True ", "YES", "yes"):
        assert nb.is_competition_rerun({"KAGGLE_IS_COMPETITION_RERUN": on}) is True

    # 2. select_smoke_molecules: single-polarity, missing adduct/mode columns, interleaved duplicates, invalid n
    for bad_n in (0, -3, True, False):
        with pytest.raises(ValueError, match="positive integer"):
            nb.select_smoke_molecules(tmp_path / "unused.parquet", bad_n)

    no_meta = tmp_path / "no_meta.parquet"
    pq.write_table(
        pa.table({"molecule_id": pa.array(["m_b", "m_a", "m_b", "m_c", "m_a", "m_d"], pa.large_string())}),
        no_meta,
    )
    sel_nm, all_nm = nb.select_smoke_molecules(no_meta, 2)
    assert all_nm == ["m_b", "m_a", "m_c", "m_d"]
    assert len(sel_nm) == 2 and set(sel_nm) == {"m_a", "m_b"}
    assert sel_nm == ["m_b", "m_a"]  # exact test.parquet first-appearance order preserved

    single_pol = tmp_path / "single_pol.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["p3", "p1", "p2", "p4"], pa.large_string()),
            "adduct": pa.array(["[M+H]+"] * 4, pa.large_string()),
            "ionization_mode": pa.array(["positive"] * 4, pa.large_string()),
        }),
        single_pol,
    )
    sel_sp, all_sp = nb.select_smoke_molecules(single_pol, 2)
    assert all_sp == ["p3", "p1", "p2", "p4"] and set(sel_sp) == {"p1", "p2"} and sel_sp == ["p1", "p2"]

    # 3. pad_smoke_submission safety checks
    int_csv = tmp_path / "int_smoke.csv"
    pd.DataFrame({"molecule_id": ["10", "30"], "smiles": ["CCN", "CCC"]}).to_csv(int_csv, index=False)
    padded_int = nb.pad_smoke_submission(int_csv, [10, 20, 30], fallback="CCO", expected_selected=[10, 30])
    assert padded_int["molecule_id"].tolist() == [10, 20, 30]
    assert padded_int["smiles"].tolist() == ["CCN", "CCO", "CCC"]

    with pytest.raises(ValueError, match="missing predictions"):
        nb.pad_smoke_submission(int_csv, [10, 20, 30], fallback="CCO", expected_selected=[10, 20])

    dup_csv = tmp_path / "dup_smoke.csv"
    pd.DataFrame({"molecule_id": ["m1", "m1"], "smiles": ["CCO", "CCN"]}).to_csv(dup_csv, index=False)
    with pytest.raises(ValueError, match="duplicate molecule_id"):
        nb.pad_smoke_submission(dup_csv, ["m1", "m2"])

    extra_csv = tmp_path / "extra_smoke.csv"
    pd.DataFrame({"molecule_id": ["m_unknown"], "smiles": ["CCO"]}).to_csv(extra_csv, index=False)
    with pytest.raises(ValueError, match="unexpected molecule_id"):
        nb.pad_smoke_submission(extra_csv, ["m1", "m2"])

    # 4. kaggle_upload: combined --commit-smoke-n + --variant + Wave 1 flags, plus ranker_dir record & SHA checks
    K = _load_kaggle_upload("ku_adv")
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb_combo")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    monkeypatch.setattr(
        sys, "argv",
        [
            "kaggle_upload.py", "notebook", "--variant", "fast-test", "--weights", "ranker-glacier",
            "--gpu", "--commit-smoke-n", "12", "--share", "0.2", "--shuffle-seed", "7",
            "--set", "glacier_pos=s3_arm3.pt", "--set", "glacier_neg=s2_neg.pt", "--set", "library_mode=fragment_max",
        ],
    )
    K.main()
    meta = json.loads((tmp_path / "nb_combo" / "kernel-metadata.json").read_text())
    assert meta["id"] == "alice/mass-spec-pipeline-submit-fast-test" and meta["enable_gpu"] is True
    assert "alice/mass-spec-ranker-fast-test" in meta["dataset_sources"]
    nb_src = json.loads((tmp_path / "nb_combo" / "notebook.ipynb").read_text())["cells"][0]["source"]
    ns: dict = {}
    exec(compile(nb_src, "combo_nb.py", "exec"), ns)
    assert ns["COMMIT_SMOKE_N"] == 12 and ns["WEIGHTS"] == "ranker-glacier" and ns["SHARE"] == 0.2 and ns["SHUFFLE_SEED"] == 7
    assert ns["GLACIER_POS"] == "s3_arm3.pt" and ns["GLACIER_NEG"] == "s2_neg.pt" and ns["LIBRARY_MODE"] == "fragment_max"

    # ranker_dir refuses missing companion .record.json and mismatched npy_sha256
    rsrc = tmp_path / "rsrc_adv"
    rsrc.mkdir()
    ckpt_name = K.checkpoint_name()
    ckpt = rsrc / ckpt_name
    ckpt.write_bytes(b"ckpt")
    (rsrc / K.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": K.sha256(ckpt)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"whl")
    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "rout_adv")
    monkeypatch.setattr(K, "glacier_files", lambda: {})
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "cafebabe")

    bare_ins = tmp_path / "bare_ins" / "index_np_score.npy"
    bare_ins.parent.mkdir()
    np.save(bare_ins, np.array([1.0], dtype=np.float32))
    with pytest.raises(SystemExit, match="record.json is missing"):
        K.ranker_dir(weights="ranker", index_np_score_file=bare_ins)

    (bare_ins.parent / "index_np_score.record.json").write_text(json.dumps({"npy_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="does not match its record"):
        K.ranker_dir(weights="ranker", index_np_score_file=bare_ins)

    # 5. notebook.main: fail-fast on invalid COMMIT_SMOKE_N, stale /tmp record cleanup, co-located index_np_score.npy
    nb2 = _load_notebook("nb_adv2")
    monkeypatch.setattr(nb2, "WEIGHTS", "formula-only")
    monkeypatch.setattr(nb2, "COMMIT_SMOKE_N", -1)
    monkeypatch.setattr(
        nb2,
        "find",
        lambda n: (
            [] if n == "code.zip"
            else ([ROOT / "pipeline" / "run.py"] if n == "pipeline/run.py"
                  else (_ for _ in ()).throw(AssertionError(f"should fail fast before find({n!r})")))
        ),
    )
    monkeypatch.setattr(nb2, "CODE", tmp_path / "ff_code")
    monkeypatch.setattr(nb2.shutil, "copytree", lambda src, dst, dirs_exist_ok=True: dst)
    with pytest.raises(SystemExit, match="COMMIT_SMOKE_N"):
        nb2.main()

    # Co-located index_np_score.npy inside index/ avoids double copy; stale /tmp record cleaned when absent
    nb3 = _load_notebook("nb_adv3")
    in_root = tmp_path / "kin3"
    for rel in ("comp/test.parquet", "idx/index.arrow", "idx/index_np_score.npy", "ref/peak_mz.npy", "code/pipeline/run.py"):
        p = in_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    files3 = {
        "test.parquet": in_root / "comp" / "test.parquet",
        "index.arrow": in_root / "idx" / "index.arrow",
        "index_np_score.npy": in_root / "idx" / "index_np_score.npy",
        "peak_mz.npy": in_root / "ref" / "peak_mz.npy",
        "pipeline/run.py": in_root / "code" / "pipeline" / "run.py",
    }
    copied_tags: list[str] = []
    fake_tmp3 = tmp_path / "ftmp3"

    def fake_to_tmp3(src: Path, name: str) -> Path:
        copied_tags.append(name)
        dst = fake_tmp3 / name
        if src.is_file():
            dst.mkdir(parents=True, exist_ok=True)
            out_f = dst / src.name
            out_f.write_bytes(src.read_bytes())
            return out_f
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                (dst / f.name).write_bytes(f.read_bytes())
        return dst

    work3 = tmp_path / "work3"
    work3.mkdir()
    monkeypatch.setattr(nb3, "find", lambda n: [files3[n]] if n in files3 else [])
    monkeypatch.setattr(nb3, "to_tmp", fake_to_tmp3)
    monkeypatch.setattr(nb3, "WORK", work3)
    monkeypatch.setattr(nb3, "OUT", tmp_path / "out3")
    monkeypatch.setattr(nb3, "CODE", work3 / "code")
    monkeypatch.setattr(nb3, "WEIGHTS", "formula-only")
    monkeypatch.setattr(nb3.shutil, "copytree", lambda src, dst, dirs_exist_ok=True: dst)
    sub_kw3: list[dict] = []

    def fake_sub3(test, out_dir, **kw):
        sub_kw3.append(kw)
        for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
            (Path(out_dir) / st).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / st / "record.json").write_text("{}")
        (Path(out_dir) / "submission.csv").write_text("molecule_id,smiles\n")
        return Path(out_dir) / "submission.csv"

    monkeypatch.setattr(SUBMISSION, "run", fake_sub3)
    nb3.main()
    assert "index_np_score" not in copied_tags  # not copied separately when co-located in index/
    assert sub_kw3[-1]["index_np_score"] == fake_tmp3 / "index" / "index_np_score.npy"

    # Stale /tmp/index_np_score/index_np_score.record.json unlinked when separate source has no companion record
    sep_np = in_root / "rk_only" / "index_np_score.npy"
    sep_np.parent.mkdir(parents=True, exist_ok=True)
    sep_np.write_bytes(b"y")
    stale_rec = fake_tmp3 / "index_np_score" / "index_np_score.record.json"
    stale_rec.parent.mkdir(parents=True, exist_ok=True)
    stale_rec.write_text('{"stale": true}')
    files3["index_np_score.npy"] = sep_np
    nb3.main()
    assert not stale_rec.exists()

    # 6. CLI --no-index-np-score forwarding in stage.py, run.py, submission.py
    got_f2i: dict = {}
    monkeypatch.setattr(F2I, "run", lambda *a, **kw: got_f2i.update(kw) or {})
    monkeypatch.setattr(sys, "argv", ["stage.py", "--scores", "/tmp/sc", "--out", "/tmp/o", "--no-index-np-score"])
    F2I.main()
    assert got_f2i["index_np_score"] is False

    got_run2: dict = {}
    monkeypatch.setattr(PIPELINE_RUN, "run", lambda *a, **kw: got_run2.update(kw) or {})
    monkeypatch.setattr(sys, "argv", ["run.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--spectra-state", "raw", "--no-index-np-score"])
    PIPELINE_RUN.main()
    assert got_run2["index_np_score"] is False

    got_sub2: dict = {}
    monkeypatch.setattr(SUBMISSION, "run", lambda *a, **kw: got_sub2.update(kw) or Path("/tmp/o/submission.csv"))
    monkeypatch.setattr(sys, "argv", ["submission.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--no-index-np-score"])
    SUBMISSION.main()
    assert got_sub2["index_np_score"] is False

    # 7. build_index_np_score.verify_sample on empty index (CLI + API) & mismatch refusal
    empty_arrow = tmp_path / "empty_v.arrow"
    with pa.OSFile(str(empty_arrow), "wb") as sink:
        with ipc.new_file(sink, pa.schema([("smiles", pa.large_string())])):
            pass
    empty_npy = tmp_path / "empty_v.npy"
    r_empty = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline/isomer_rank/build_index_np_score.py"),
         "--index", str(empty_arrow), "--out", str(empty_npy), "--processes", "0", "--verify", "5"],
        capture_output=True, text=True,
    )
    assert r_empty.returncode == 0, r_empty.stderr
    assert json.loads(BUILD_NP.record_path(empty_npy).read_text())["verification"]["bit_exact_f32"] is True

    wrong_len_npy = tmp_path / "wrong_len_v.npy"
    np.save(wrong_len_npy, np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="row count mismatch"):
        BUILD_NP.verify_sample(empty_arrow, wrong_len_npy, n_sample=2, **QUIET)

    wrong_dt_npy = tmp_path / "wrong_dt_v.npy"
    np.save(wrong_dt_npy, np.zeros(0, dtype=np.float64))
    with pytest.raises(ValueError, match="1D float32"):
        BUILD_NP.verify_sample(empty_arrow, wrong_dt_npy, n_sample=2, **QUIET)

    # 8. Blocked rdkit/scipy/torch end-to-end works cleanly when index_np_score.npy is auto-detected beside index.arrow
    blk_dir = tmp_path / "blk"
    blk_dir.mkdir()
    idx_dir = _write_tiny_index(blk_dir)
    BUILD_NP.build(idx_dir, idx_dir / "index_np_score.npy", processes=1, **QUIET)
    spec = _write_multi_adduct_spectra(blk_dir / "test.parquet")
    block_code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("rdkit", "scipy", "torch"):
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
import pyarrow.parquet as pq
from pipeline import submission
csv = submission.run(sys.argv[2], sys.argv[3], index=sys.argv[4], processes=1, reference=None, log=lambda *a: None, weights="formula-only")
assert "np_score" in pq.read_schema(sys.argv[3] + "/formula_to_isomer/candidates.parquet").names
assert not [m for m in sys.modules if m.split(".")[0] in ("rdkit", "scipy", "torch")]
print("ok")
"""
    r_blk = subprocess.run(
        [sys.executable, "-I", "-c", block_code, str(ROOT), str(spec), str(tmp_path / "blk" / "out"), str(idx_dir)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert r_blk.returncode == 0 and r_blk.stdout.strip().endswith("ok"), r_blk.stderr[-2000:]
