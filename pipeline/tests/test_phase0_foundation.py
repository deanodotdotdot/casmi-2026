"""Phase 0 Foundation Fixes tests:
1. Kaggle GPU enablement (--gpu) and batched non-TF32 CUDA inference (contrastive + GLACIER, single & multi-GPU, spawn safety).
2. Precomputed NP_Score column/sidecar lookup + streaming builder CLI, and opt-in canonical neutral tautomer SMILES standardization.
3. Precursor-stripped, coverage-aware library matching (fragment cosine, Li et al. 2021 weighted entropy, library_mode).
4. Stratified shortlist (rows_stratified) and consistent pre-shortlist priors (npflag_before_shortlist).
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

from pipeline.formula_to_isomer import structures as ST
from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import cosine as COS
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import shortlist as SL
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import structure_prior as SP
from pipeline.isomer_rank import weights as W

ROOT = Path(__file__).resolve().parents[2]
QUIET = {"log": lambda *a: None}


def _load_notebook():
    spec = importlib.util.spec_from_file_location("phase0_kaggle_notebook", ROOT / "pipeline" / "deploy" / "notebook.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    return nb


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location("phase0_kaggle_upload", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    ku = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ku)
    return ku


# ============================================================================== 1. Kaggle GPU & Batched CUDA Inference


def test_kaggle_upload_gpu_flag_cli_and_np_scores(tmp_path, monkeypatch):
    """push_notebook defaults enable_gpu to False, enables it with gpu=True, and optionally attaches np_scores_dataset;
    ranker_dir optionally bundles np_scores.parquet; CLI parses --gpu, --np-scores, --np-scores-dataset cleanly."""
    import re
    K = _load_kaggle_upload()
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")

    def fake_sh(*args, check=True):
        if args[:3] == ("kaggle", "kernels", "status"):
            return subprocess.CompletedProcess(args, 0, stdout="complete\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(K, "sh", fake_sh)
    K.push_notebook(1, weights="formula-only")
    meta_cpu = json.loads((tmp_path / "nb" / "kernel-metadata.json").read_text())
    assert meta_cpu["enable_gpu"] is False
    assert meta_cpu["dataset_sources"] == ["alice/mass-spec-isomer-index", "alice/mass-spec-reference-spectra", "alice/mass-spec-pipeline-code"]

    K.push_notebook(1, weights="formula-only", gpu=True, np_scores_dataset="mass-spec-np-scores")
    meta_gpu = json.loads((tmp_path / "nb" / "kernel-metadata.json").read_text())
    assert meta_gpu["enable_gpu"] is True
    assert meta_gpu["dataset_sources"][-1] == "alice/mass-spec-np-scores"

    K.push_notebook(1, weights="formula-only", gpu=True, np_scores_dataset="bob/custom-np-scores")
    meta_custom = json.loads((tmp_path / "nb" / "kernel-metadata.json").read_text())
    assert meta_custom["dataset_sources"][-1] == "bob/custom-np-scores"

    # CLI parsing for notebook --gpu --np-scores-dataset and prepare --np-scores
    seen = {}
    monkeypatch.setattr(K, "push_notebook", lambda wait, w, seed, share, gpu=False, np_scores_dataset=None: seen.update(
        {"gpu": gpu, "np_scores_dataset": np_scores_dataset, "weights": w}))
    monkeypatch.setattr(sys, "argv", ["kaggle_upload.py", "notebook", "--weights", "formula-only", "--gpu", "--np-scores-dataset", "my-np"])
    K.main()
    assert seen == {"gpu": True, "np_scores_dataset": "my-np", "weights": "formula-only"}

    # ranker_dir with np_scores bundles a real copy into build/kaggle/ranker and manifests it
    rdir = tmp_path / "ranker_src"
    rdir.mkdir()
    ckpt_name = K.checkpoint_name()
    ckpt = rdir / ckpt_name
    ckpt.write_bytes(b"ckpt-bytes")
    rec_name = K.record_name(ckpt_name)
    (rdir / rec_name).write_text(json.dumps({"copy": {"sha256": K.sha256(ckpt)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"wheel")
    np_file = tmp_path / "my_np_scores.parquet"
    np_file.write_bytes(b"np-bytes")
    monkeypatch.setattr(K, "RANKER", rdir)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "ranker_out")
    monkeypatch.setattr(K, "glacier_files", lambda: {})
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    out = K.ranker_dir(weights="ranker", np_scores=np_file)
    copied = out / "np_scores.parquet"
    assert copied.is_file() and not copied.is_symlink() and copied.read_bytes() == b"np-bytes"
    manifest = json.loads((out / "ranker_manifest.json").read_text())
    assert "np_scores.parquet" in manifest["files"]
    with pytest.raises(SystemExit, match="missing"):
        K.ranker_dir(weights="ranker", np_scores=tmp_path / "nonexistent.parquet")
    # kaggle_upload imports nothing from pipeline except stdlib-only pipeline.paths and pipeline.config
    src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+pipeline\b(?!\.(?:paths|config)\b)", src, re.M)


def test_notebook_gpu_detection_and_np_scores_discovery(tmp_path, monkeypatch, capsys):
    """detect_gpus is safe without torch (or with broken torch stub), logs GPUs on ranker sets, skips torch under
    formula-only, and discovers optional np_scores.parquet under /kaggle/input."""
    import importlib.util as iu
    from pipeline import submission
    nb = _load_notebook()

    # Safe when torch is absent or find_spec raises ValueError
    orig_find_spec = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda name, *a, **k: None if name == "torch" else orig_find_spec(name, *a, **k))
    assert nb.detect_gpus() == []
    monkeypatch.setattr(iu, "find_spec", lambda name, *a, **k: (_ for _ in ()).throw(ValueError("broken")) if name == "torch" else orig_find_spec(name, *a, **k))
    assert nb.detect_gpus() == []
    monkeypatch.setattr(iu, "find_spec", orig_find_spec)

    # Mocked 2x T4 CUDA detection
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"Tesla T4 #{i}")
    assert nb.detect_gpus() == ["Tesla T4 #0", "Tesla T4 #1"]

    # Helper to run nb.main with fake /kaggle/input
    def run_nb(weights_name, file_names, detect_return):
        detect_calls = []
        monkeypatch.setattr(nb, "detect_gpus", lambda: (detect_calls.append(1), detect_return)[1])
        files = {}
        for name in file_names:
            p = tmp_path / weights_name / "in" / name.replace("/", "_") / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
            files[name] = p
        monkeypatch.setattr(nb, "find", lambda n: [files[n]] if n in files else [])
        monkeypatch.setattr(nb, "to_tmp", lambda src, name: src)
        monkeypatch.setattr(nb, "install_rdkit", lambda wheels: [])
        work = tmp_path / weights_name / "work"
        work.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(nb, "WORK", work)
        monkeypatch.setattr(nb, "OUT", tmp_path / weights_name / "out")
        monkeypatch.setattr(nb, "CODE", work / "code")
        sub_calls = []

        def fake_sub(test, out, **kw):
            sub_calls.append(kw)
            for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
                (Path(out) / st).mkdir(parents=True, exist_ok=True)
                (Path(out) / st / "record.json").write_text("{}")
            (Path(out) / "submission.csv").write_text("molecule_id,smiles\n")
            return Path(out) / "submission.csv"

        monkeypatch.setattr(submission, "run", fake_sub)
        monkeypatch.setattr(nb, "WEIGHTS", weights_name)
        nb.main()
        return detect_calls, sub_calls, files

    # 1. formula-only never calls detect_gpus, forwards np_scores.parquet when present
    dcalls, scalls, files = run_nb("formula-only", ("test.parquet", "index.arrow", "peak_mz.npy", "pipeline/run.py", "np_scores.parquet"), ["Tesla T4 #0"])
    assert dcalls == [] and scalls[-1]["np_scores"] == files["np_scores.parquet"]

    # 2. ranker set calls detect_gpus and logs CUDA GPUs cleanly
    ckpt_file = W.COMBINER["ranker"].get("ranker_file") or "final30.pt"
    capsys.readouterr()
    dcalls_r, scalls_r, _ = run_nb("ranker", ("test.parquet", "index.arrow", "peak_mz.npy", "pipeline/run.py", ckpt_file), ["Tesla T4 #0", "Tesla T4 #1"])
    out_text = capsys.readouterr().out
    assert dcalls_r == [1] and "CUDA GPUs (2): Tesla T4 #0, Tesla T4 #1" in out_text and "np_scores" not in scalls_r[-1]

    # 3. Duplicate np_scores.parquet stops cleanly
    monkeypatch.setattr(nb, "find", lambda n: [files["np_scores.parquet"], files["np_scores.parquet"]] if n == "np_scores.parquet" else ([files[n]] if n in files else []))
    monkeypatch.setattr(nb, "WEIGHTS", "formula-only")
    with pytest.raises(SystemExit, match="at most one np_scores.parquet"):
        nb.main()


def test_contrastive_device_resolution_and_mocked_cuda_parity(tmp_path, monkeypatch):
    """Ranker device='auto' selects CPU when CUDA unavailable, raises on explicit cuda without GPU, and executes the
    full CUDA fp32 non-TF32 batched encoding path (including mid-loop GPU flushes) with exact parity against CPU."""
    import torch
    from pipeline.isomer_rank import contrastive as C
    from pipeline.isomer_rank.model import DEFAULT_ARGS, DreamsBackbone, FingerprintEncoder, PairModel, SpectrumEncoder

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert C.resolve_device("auto") == "cpu"
    assert C.resolve_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        C.resolve_device("cuda")

    torch.manual_seed(0)
    args = {**DEFAULT_ARGS, "d_fourier": 28, "d_peak": 4, "n_layers": 1, "n_heads": 2, "ff_fourier_depth": 1, "ff_fourier_d": 16}
    bb = DreamsBackbone(args)
    enc = SpectrumEncoder(bb, fourier_periods=(2000.0,), condition_mode="additive", use_instrument_token=False)
    struct = FingerprintEncoder(in_dim=4096, hidden=2048, out_dim=bb.d_model)
    pm = PairModel(enc, struct, args, mixed_precision=True)
    ckpt = tmp_path / "tiny.pt"
    torch.save({"state_dict": pm.state_dict(), "backbone_args": args, "fourier_periods": [2000.0],
                "condition_mode": "additive", "use_instrument_token": False, "structure_encoder": "fingerprint",
                "config": {"mixed_precision": True, "run_name": "tiny"}}, ckpt)

    r_cpu = C.Ranker(ckpt, threads=2, device="cpu", **QUIET)
    assert r_cpu.device == "cpu" and r_cpu.info()["device"] == "cpu" and "CPU" in r_cpu.info()["precision"]

    rng = np.random.default_rng(7)
    mzs = [np.array([50.1, 100.2, 150.3]), np.array([75.0, 120.5]), np.array([60.0, 110.0]), np.array([80.0, 140.0]), np.array([90.0])]
    its = [np.array([0.3, 1.0, 0.5]), np.array([1.0, 0.4]), np.array([0.7, 0.9]), np.array([0.2, 1.0]), np.array([1.0])]
    precs = [200.1, 180.2, 210.0, 190.0, 160.0]
    adds = ["[M+H]+", "[M-H]-", "[M+H]+", "[M+NH4]+", "[M+H]+"]
    insts = ["timsTOF", "QTOF", "Orbitrap", None, "timsTOF"]
    eners = [[20.0, 40.0], [35.0], [10.0], None, [60.0]]
    dense = rng.uniform(0, 1, (10, 4096)).astype(np.float32)

    q_cpu = r_cpu.embed_spectra(mzs, its, precs, adds, insts, eners, batch_size=2)
    s_cpu = r_cpu.embed_dense(dense, batch_size=3)

    orig_load = PairModel.load
    orig_tensor_to = torch.Tensor.to

    def fake_to(self, *a, **kw):
        if a and isinstance(a[0], (str, torch.device)) and str(a[0]).startswith("cuda"):
            return orig_tensor_to(self, "cpu", *a[1:], **{k: v for k, v in kw.items() if k != "non_blocking"})
        return orig_tensor_to(self, *a, **kw)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Mock Tesla T4")
    monkeypatch.setattr(PairModel, "load", classmethod(lambda cls, path, device="cpu": orig_load(path, "cpu")))
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    # Trigger mid-loop flush branches directly with small flush thresholds
    monkeypatch.setattr(C, "CUDA_SPECTRA_FLUSH", 2)
    monkeypatch.setattr(C, "CUDA_STRUCTURE_FLUSH", 4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    r_gpu = C.Ranker(ckpt, threads=2, device="auto", **QUIET)
    assert r_gpu.device == "cuda" and r_gpu._is_cuda is True
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert "TF32 off" in r_gpu.info()["precision"]

    q_gpu = r_gpu.embed_spectra(mzs, its, precs, adds, insts, eners, batch_size=2)
    s_gpu = r_gpu.embed_dense(dense, batch_size=3)
    assert np.array_equal(q_gpu, q_cpu)
    assert np.array_equal(s_gpu, s_cpu)
    assert r_gpu.embed_spectra([], [], [], [], [], []).shape == (0, bb.d_model)
    assert r_gpu.embed_dense(np.zeros((0, 4096), np.float32)).shape == (0, bb.d_model)


def test_simulated_gpu_bucketing_fallback_and_multi_gpu_dispatch(tmp_path, monkeypatch):
    """_size_buckets respects small base_batch and isolates heavy-atom ranges; _simulate_gpu_buckets falls back per
    structure on batch error; single-GPU, multi-GPU (with set_device + clean close/join + max_raised_share), and
    CUDA-safe spawn cosines work cleanly."""
    pytest.importorskip("rdkit")
    import torch
    import pipeline.glacier as G

    # 1. Size bucketing invariants (normal AND small base_batch=1, 2)
    items = [(i, f"mol_{i}", ha) for i, ha in enumerate([10, 55, 60, 61, 70, 75, 76, 85, 95] * 5)]
    buckets = SIM._size_buckets(items, base_batch=8)
    assert sorted(x for b in buckets for x in b) == sorted(items)
    for b in buckets:
        has = [x[2] for x in b]
        if min(has) <= 60:
            assert max(has) <= 60 and len(b) <= 8
        elif min(has) <= 75:
            assert max(has) <= 75 and len(b) <= 4
        else:
            assert len(b) <= 2
    for tiny_bs in (1, 2):
        tb = SIM._size_buckets(items, base_batch=tiny_bs)
        assert sorted(x for b in tb for x in b) == sorted(items)
        assert all(len(b) <= tiny_bs for b in tb)

    # 2. Single-structure fallback when a bad SMILES breaks a batch
    class _Sim:
        def __init__(self, s):
            self.smiles = s
            self.mz = np.array([50.0, 100.0])
            self.intensity = np.array([0.8, 0.4])

    def fake_sim(model, smis, energies, adduct, instrument, batch_size=1, device="cpu"):
        if "CCN" in smis:
            raise RuntimeError("boom on CCN")
        return [_Sim(s) for s in smis]

    monkeypatch.setattr(G, "simulate", fake_sim)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    rows = SIM._simulate_gpu_buckets(None, ["CCO", "CCN", "CCCO", "not a smiles"], device="cuda:0", batch_size=32)
    by_s = {r[0]: r for r in rows}
    assert len(by_s["CCO"][2]) == 2 and by_s["CCO"][5] == ""
    assert len(by_s["CCCO"][2]) == 2 and by_s["CCCO"][5] == ""
    assert len(by_s["not a smiles"][2]) == 0 and by_s["not a smiles"][5] == ""
    assert len(by_s["CCN"][2]) == 0 and "RuntimeError: boom on CCN" in by_s["CCN"][5]

    # 3. Explicit cuda without GPU raises
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ckpt = tmp_path / "g.ckpt"
    torch.save({"state_dict": {}}, ckpt)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        SIM.simulate_missing(["CCO"], ckpt, None, device="cuda", **QUIET)

    # 4. Single-GPU path & _simulate_gpu_shard (verifies set_device, TF32 off, max_raised_share, and timsTOF GPU dispatch)
    set_devs = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: set_devs.append(d))
    monkeypatch.setattr(G, "load", lambda path, threads=4, device="cpu": object())
    made1, c1 = SIM.simulate_missing(["CCO", "CCCO"], ckpt, None, device="auto", batch_size=8, **QUIET)
    assert c1["device"] == "cuda" and c1["gpus"] == 1 and set_devs == ["cuda:0"] and sorted(made1) == ["CCCO", "CCO"]
    shard_rows = SIM._simulate_gpu_shard((str(ckpt), "cuda:1", ["CCO"], 8, 2))
    assert set_devs[-1] == "cuda:1" and len(shard_rows) == 1 and shard_rows[0][0] == "CCO"
    with pytest.raises(RuntimeError, match="raised"):
        SIM.simulate_missing(["CCN"], ckpt, None, device="auto", batch_size=8, **QUIET)

    # 4b. TrainableGLACIER timsTOF checkpoint dispatches through load_checkpoint + simulate_timstof on GPU
    import pipeline.glacier.timstof as TS
    ts_ckpt = tmp_path / "s2_arm3.pt"
    torch.save({"checkpoint_kind": "glacier_timstof_v1", "state_dict": {}}, ts_ckpt)
    ts_calls = []
    monkeypatch.setattr(TS, "load_checkpoint", lambda path, threads=None, device="cpu": ("ts_model", device))
    monkeypatch.setattr(TS, "simulate_timstof", lambda model, smis, energies, adduct, instrument, batch_size=1, device="cpu": (
        ts_calls.append((model, list(smis), adduct, list(energies), instrument, device)) or [_Sim(s) for s in smis]
    ))
    made_ts, c_ts = SIM.simulate_missing(["CCO", "CCCO"], ts_ckpt, None, device="auto", batch_size=8, instrument="timsTOF", **QUIET)
    assert c_ts["device"] == "cuda" and sorted(made_ts) == ["CCCO", "CCO"]
    assert ts_calls and ts_calls[-1][0] == ("ts_model", "cuda:0") and ts_calls[-1][4] == "timsTOF"

    # 5. Multi-GPU sharding dispatch (mocked 2x T4, verifies pool.close() + pool.join())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(SIM, "MULTI_GPU_MIN_STRUCTURES", 2)
    seen_shards = []
    pool_lifecycle = []

    class _FakePool:
        def __init__(self, n):
            self.n = n

        def map(self, fn, args_list):
            seen_shards.extend(args_list)
            return [[(s, s, np.array([50.0]), np.array([1.0]), 1, "") for s in a[2]] for a in args_list]

        def close(self):
            pool_lifecycle.append("close")

        def join(self):
            pool_lifecycle.append("join")

    class _FakeCtx:
        def Pool(self, n):
            return _FakePool(n)

    monkeypatch.setattr(SIM.mp, "get_context", lambda name: _FakeCtx())
    smis = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
    made, counts = SIM.simulate_missing(smis, ckpt, None, device="auto", batch_size=16, cache=tmp_path / "cache", **QUIET)
    assert counts["device"] == "cuda" and counts["gpus"] == 2 and counts["batch_size"] == 16
    assert [a[1] for a in seen_shards] == ["cuda:0", "cuda:1"]
    assert pool_lifecycle == ["close", "join"]
    assert sorted(made) == sorted(smis) and counts["cached"] == 4

    # 6. simulated.cosines avoids fork() when CUDA is initialized (uses spawn path)
    monkeypatch.undo()
    sp = SIM.comparable(np.array([60.0, 90.0]), np.array([0.5, 1.0]), 200.0, "[M+H]+")
    spectra = {0: [sp]}
    sims = {"CCO": (np.array([60.0, 90.0]), np.array([0.5, 1.0]))}
    n_rows = 2005
    mol_arr = np.zeros(n_rows, np.int64)
    sm_arr = np.array(["CCO"] * n_rows, object)
    want_cos = SIM.cosines(mol_arr, sm_arr, spectra, sims, processes=1)
    monkeypatch.setattr(SIM, "_cuda_initialized", lambda: True)
    got_cos = SIM.cosines(mol_arr, sm_arr, spectra, sims, processes=2)
    assert np.allclose(got_cos, want_cos, atol=1e-12)


# ============================================================================== 2. Precomputed NP_Score & SMILES Standardization


@pytest.mark.slow
def test_precomputed_np_score_column_and_sidecar_exact_parity(tmp_path, monkeypatch):
    """NP_Score resolves identically from (1) candidates.parquet np_score column, (2) smiles-keyed or key-keyed
    np_scores.parquet sidecar (computing RDKit only for missing rows; null!=null; list-returning smiles_loader), and
    (3) RDKit fallback; streaming build_sidecar supports parquet, .arrow, empty .arrow, and leading null SMILES."""
    pytest.importorskip("rdkit")
    smis = ["CCO", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OC[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O", "not a smiles", "CC(=O)O"]
    keys = [ST.competition_key(s) or f"INVALID{i:07d}" for i, s in enumerate(smis)]
    truth = SP.columns(smis, processes=1, sa=False)[:, 0]

    cand_no_col = tmp_path / "candidates_plain.parquet"
    pq.write_table(pa.table({"key": keys, "smiles": smis}), cand_no_col)

    cand_with_col = tmp_path / "candidates_with_np.parquet"
    pq.write_table(pa.table({"key": keys, "smiles": smis, "np_score": pa.array(truth, pa.float32())}), cand_with_col)

    # .arrow IPC file with multiple batches + empty .arrow IPC file
    idx_arrow = tmp_path / "index.arrow"
    arr_tbl = pa.table({"key": pa.array(keys, pa.large_string()), "smiles": pa.array(smis, pa.large_string())})
    with pa.OSFile(str(idx_arrow), "wb") as sink:
        with ipc.new_file(sink, arr_tbl.schema) as writer:
            writer.write_table(arr_tbl.slice(0, 2))
            writer.write_table(arr_tbl.slice(2, 3))

    empty_arrow = tmp_path / "empty.arrow"
    with pa.OSFile(str(empty_arrow), "wb") as sink:
        with ipc.new_file(sink, arr_tbl.schema) as writer:
            pass  # 0 record batches!
    empty_out = tmp_path / "empty_np.parquet"
    info_empty = SP.build_sidecar(empty_arrow, empty_out, processes=1, by="key", dtype="float32", **QUIET)
    assert info_empty["rows"] == 0 and pq.read_table(empty_out).num_rows == 0

    # by="key" with leading null/empty SMILES still captures subsequent valid SMILES for that key
    lead_null = tmp_path / "lead_null.parquet"
    pq.write_table(pa.table({"key": [keys[0], keys[0], "ONLYNULL000001"], "smiles": [None, "CCO", None]}), lead_null)
    lead_out = tmp_path / "lead_null_np.parquet"
    info_ln = SP.build_sidecar(lead_null, lead_out, processes=1, by="key", dtype="float32", chunk_rows=2, **QUIET)
    ln_df = pd.read_parquet(lead_out).set_index("key")
    assert info_ln["rows"] == 2 and ln_df.loc[keys[0], "np_score"] == pytest.approx(truth[0], abs=1e-6)
    assert np.isnan(ln_df.loc["ONLYNULL000001", "np_score"])

    # Build sidecars (smiles-keyed float32 from parquet, key-keyed float16 from .arrow, small chunk_rows to test streaming)
    sc_smiles = tmp_path / "np_smiles.parquet"
    info_s = SP.build_sidecar(cand_no_col, sc_smiles, processes=1, by="smiles", dtype="float32", chunk_rows=2, **QUIET)
    assert info_s["rows"] == 5 and info_s["without_a_value"] == 1

    sc_key = tmp_path / "np_key.parquet"
    info_k = SP.build_sidecar(idx_arrow, sc_key, processes=1, by="key", dtype="float16", chunk_rows=2, **QUIET)
    assert info_k["rows"] == 5 and info_k["dtype"] == "float16"

    # Null keys/SMILES in sidecar NEVER match null query rows; duplicate keys take first valid entry
    null_sc = tmp_path / "null_sidecar.parquet"
    pq.write_table(pa.table({"smiles": pa.array([None, "CCO", "CCO", "CC(=O)O"], pa.large_string()),
                             "np_score": pa.array([99.0, 1.25, 9.99, None], pa.float32())}), null_sc)
    nv, nf, _ = SP.lookup_sidecar(null_sc, smiles=[None, "CCO", "CC(=O)O", "MISSING"])
    assert nf.tolist() == [False, True, True, False]
    assert np.isnan(nv[0]) and nv[1] == pytest.approx(1.25) and np.isnan(nv[2]) and np.isnan(nv[3])

    rows = np.arange(len(smis))
    # List-returning smiles_loader (must work cleanly without TypeError!)
    list_loader = lambda idx: [smis[i] for i in idx]  # noqa: E731

    # (1) Column inside candidates.parquet: zero RDKit calls
    rdkit_calls = []
    orig_cols = SP.columns

    def spy_cols(s, *a, **k):
        rdkit_calls.append(list(s))
        return orig_cols(s, *a, **k)

    monkeypatch.setattr(SP, "columns", spy_cols)
    v_col, src_col = SP.resolve_np_scores(cand_with_col, rows, keys=keys, processes=1, smiles_loader=list_loader)
    assert src_col["source"] == "candidates_column" and src_col["computed_rdkit"] == 0 and rdkit_calls == []
    assert np.allclose(v_col, truth, equal_nan=True, atol=1e-6)

    # (2a) Full sidecar by smiles: zero RDKit calls (even matched NaN stays matched!)
    v_sc, src_sc = SP.resolve_np_scores(cand_no_col, rows, keys=keys, np_scores=sc_smiles, processes=1, smiles_loader=list_loader)
    assert src_sc["source"] == "sidecar" and src_sc["matched_by"] == "smiles" and src_sc["computed_rdkit"] == 0 and rdkit_calls == []
    assert np.allclose(v_sc, truth, equal_nan=True, atol=1e-6)

    # (2b) Partial sidecar by smiles with list_loader: ONLY missing SMILES hit RDKit
    partial_sm = tmp_path / "np_smiles_partial.parquet"
    pq.write_table(pq.read_table(sc_smiles).slice(0, 4), partial_sm)
    v_ps, src_ps = SP.resolve_np_scores(cand_no_col, rows, keys=keys, np_scores=partial_sm, processes=1, smiles_loader=list_loader)
    assert src_ps["from_precomputed"] == 4 and src_ps["computed_rdkit"] == 1 and rdkit_calls == [["CC(=O)O"]]
    assert np.allclose(v_ps, truth, equal_nan=True, atol=1e-6)

    # (2c) Partial sidecar by key: ONLY missing SMILES hit RDKit
    rdkit_calls.clear()
    partial_key = tmp_path / "np_key_partial.parquet"
    pq.write_table(pq.read_table(sc_key).slice(0, 4), partial_key)
    v_pk, src_pk = SP.resolve_np_scores(cand_no_col, rows, keys=keys, np_scores=partial_key, processes=1, smiles_loader=list_loader)
    assert src_pk["source"] == "sidecar" and src_pk["matched_by"] == "key"
    assert src_pk["from_precomputed"] == 4 and src_pk["computed_rdkit"] == 1 and rdkit_calls == [["CC(=O)O"]]
    assert np.allclose(v_pk, truth, equal_nan=True, atol=1e-2)  # float16 tolerance

    # (3) Fallback to RDKit when neither column nor sidecar present
    rdkit_calls.clear()
    v_fb, src_fb = SP.resolve_np_scores(cand_no_col, rows, keys=keys, np_scores=None, processes=1, smiles_loader=list_loader)
    assert src_fb["source"] == "rdkit" and src_fb["computed_rdkit"] == 5 and len(rdkit_calls) == 1
    assert np.array_equal(v_fb, truth, equal_nan=True)

    # CLI build-sidecar check
    cli_out = tmp_path / "cli_np.parquet"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "pipeline/isomer_rank/structure_prior.py"),
                        "build-sidecar", "--source", str(cand_no_col), "--out", str(cli_out), "--by", "key", "--processes", "1"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and cli_out.is_file(), r.stderr


def test_standardize_smiles_keto_enol_and_carboxylate_anions(monkeypatch):
    """standardize_smiles resolves emodin keto/enol tautomers (F39) and fusidic acid carboxylate anion (F40),
    is re-exported from structure_prior, safely falls back on invalid inputs, and works with multi-process spawn."""
    pytest.importorskip("rdkit")
    assert ST.standardize_smiles is SP.standardize_smiles

    # Emodin keto vs enol/quinoid tautomers (F39)
    emodin_keto = "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O"
    emodin_enol1 = "C=C1C=C(O)C2=C(C1)C(=O)C1=C(C(=O)C=C(O)C1)C2=O"
    emodin_enol2 = "C=C1C=C(O)C2=C(C1)C(=O)C1=C(C2=O)C(O)=CC(=O)C1"
    assert ST.standardize_smiles(emodin_keto) == ST.standardize_smiles(emodin_enol1) == ST.standardize_smiles(emodin_enol2) == emodin_keto

    # Fusidic acid neutral vs carboxylate anion (F40)
    fusidic_acid = r"CC(C)=CCC/C(=C1\CC[C@]2(C)[C@H](C[C@@H](O)[C@H]3[C@@]4(C)CC[C@H](O)[C@@H](C)[C@H]4CC[C@]23C)[C@@H]1OC(C)=O)C(=O)O"
    fusidic_anion = r"CC(C)=CCC/C(=C1\CC[C@]2(C)[C@H](C[C@@H](O)[C@H]3[C@@]4(C)CC[C@H](O)[C@@H](C)[C@H]4CC[C@]23C)[C@@H]1OC(C)=O)C(=O)[O-]"
    assert ST.standardize_smiles(fusidic_acid) == ST.standardize_smiles(fusidic_anion)

    # Simple acid/anion, ketone/enol, permanent quaternary ammonium
    assert ST.standardize_smiles("CC(=O)O") == ST.standardize_smiles("CC(=O)[O-]")
    assert ST.standardize_smiles("CC(=O)C") == ST.standardize_smiles("CC(O)=C")
    assert ST.standardize_smiles("C[N+](C)(C)C") == "C[N+](C)(C)C"

    # Safe fallback on invalid / empty / non-string
    assert ST.standardize_smiles("not a smiles") == "not a smiles"
    assert ST.standardize_smiles("") == ""
    assert ST.standardize_smiles(None) is None

    # Opt-in standardize=True in structure_prior (single-process and multi-process spawn)
    np_acid = SP.one(fusidic_acid, sa=False, standardize=True)[0]
    np_anion = SP.one(fusidic_anion, sa=False, standardize=True)[0]
    assert np_acid == pytest.approx(np_anion, abs=1e-12)
    monkeypatch.setattr(SP, "CHUNK", 1)
    mp_vals = SP.columns([fusidic_acid, fusidic_anion, emodin_keto, emodin_enol1], processes=2, sa=False, standardize=True)[:, 0]
    assert mp_vals[0] == pytest.approx(mp_vals[1], abs=1e-12)
    assert mp_vals[2] == pytest.approx(mp_vals[3], abs=1e-12)


# ============================================================================== 3. Precursor-Stripped & Entropy Library Matching


@pytest.mark.slow
def test_fragment_cosine_and_matched_peaks_edge_cases():
    """Intact precursor peaks stripped cleanly; zero/NaN/+inf intensities, NaN precursor, below_precursor<=0/NaN,
    min_precursor cross-adduct stripping, and huge unnormalized intensities in pair_matched_peaks handled safely."""
    # Two spectra sharing ONLY intact precursor at 300.15
    am = np.array([100.05, 150.10, 300.15])
    ai = np.array([0.05, 0.05, 1.0])
    bm = np.array([120.05, 180.10, 300.15])
    bi = np.array([0.05, 0.05, 1.0])
    assert COS.cosine(am, ai, bm, bi) > 0.85
    assert COS.fragment_cosine(am, ai, 300.15, bm, bi, 300.15) == 0.0

    # Shared fragments below precursor + precursor peak
    cm = np.array([100.05, 150.10, 299.00, 300.15])
    ci = np.array([0.4, 0.8, 0.5, 1.0])
    dm = np.array([100.055, 150.095, 299.50, 300.15])
    di = np.array([0.2, 0.9, 0.6, 1.0])
    want = COS.cosine(cm[:2], ci[:2], dm[:2], di[:2])
    assert COS.fragment_cosine(cm, ci, 300.15, dm, di, 300.15) == pytest.approx(want, abs=1e-12)

    # Zero, negative, NaN intensities never crash with ZeroDivisionError or return NaN
    assert COS.fragment_cosine([100.0], [0.0], 200.0, [100.0], [1.0], 200.0) == 0.0
    assert COS.fragment_cosine([100.0], [np.nan], 200.0, [100.0], [1.0], 200.0) == 0.0
    assert COS.fragment_cosine([100.0], [-1.0], 200.0, [100.0], [1.0], 200.0) == 0.0
    # NaN precursor or below_precursor <= 0 / NaN keeps all peaks
    full_cos = COS.cosine(cm, ci, dm, di)
    assert COS.fragment_cosine(cm, ci, np.nan, dm, di, np.nan) == pytest.approx(full_cos, abs=1e-12)
    assert COS.fragment_cosine(cm, ci, 300.15, dm, di, 300.15, below_precursor=0.0) == pytest.approx(full_cos, abs=1e-12)
    assert COS.fragment_cosine(cm, ci, 300.15, dm, di, 300.15, below_precursor=np.nan) == pytest.approx(full_cos, abs=1e-12)

    # Batch pair_cosines + pair_matched_peaks (including min_precursor and huge intensities 1e200 without overflow!)
    qmz = np.concatenate([am, cm, np.array([100.0, 283.1, 300.1, 317.13])])
    qit = np.concatenate([ai, ci, np.array([1e200, 1e200, 1.0, 1.0])])
    qoff = np.array([0, 3, 7, 11], np.int64)
    qprec = np.array([300.15, 300.15, 317.13])
    rmz = np.concatenate([bm, dm, np.array([100.0, 283.1, 300.1])])
    rit = np.concatenate([bi, di, np.array([1e200, 1e200, 1.0])])
    roff = np.array([0, 3, 7, 10], np.int64)
    rprec = np.array([300.15, 300.15, 300.1])
    got = COS.fragment_pair_cosines([0, 1], [0, 1], qmz, qit, qoff, qprec, rmz, rit, roff, rprec)
    assert got.tolist() == pytest.approx([0.0, want], abs=1e-12)
    mp = COS.pair_matched_peaks([0, 1, 2], [0, 1, 2], qmz, qit, qoff, qprec, rmz, rit, roff, rprec, min_precursor=True)
    assert mp.tolist() == [0, 2, 2]
    cross_min = COS.fragment_pair_cosines([2], [2], qmz, np.where(qit > 10, 0.5, qit), qoff, qprec,
                                          rmz, np.where(rit > 10, 0.5, rit), roff, rprec, min_precursor=True)
    cross_own = COS.fragment_pair_cosines([2], [2], qmz, np.where(qit > 10, 0.5, qit), qoff, qprec,
                                          rmz, np.where(rit > 10, 0.5, rit), roff, rprec, min_precursor=False)
    assert cross_min[0] == pytest.approx(1.0, abs=1e-12) and cross_own[0] < 0.75


def _ref_li2021_entropy_sim(am, ai, ap, bm, bi, bp, tol=0.01, below=1.5):
    """Independent pure-Python reference implementation of Li et al. (Nature Methods 2021) weighted entropy similarity."""
    am, ai = np.asarray(am, float), np.asarray(ai, float)
    bm, bi = np.asarray(bm, float), np.asarray(bi, float)
    if np.isfinite(ap) and ap > 0 and np.isfinite(below) and below > 0:
        k = am <= ap - below
        am, ai = am[k], ai[k]
    if np.isfinite(bp) and bp > 0 and np.isfinite(below) and below > 0:
        k = bm <= bp - below
        bm, bi = bm[k], bi[k]
    if len(am) == 0 or len(bm) == 0:
        return 0.0

    def weight(x):
        p = x / x.sum()
        pos = p > 0
        s = -float(np.sum(p[pos] * np.log(p[pos])))
        if s < 3.0:
            w = 0.25 + 0.25 * s
            p = np.where(pos, p ** w, 0.0)
            p = p / p.sum()
        return p

    pa, pb = weight(ai), weight(bi)
    sa = -float(np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
    sb = -float(np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
    cands = []
    for i, ma in enumerate(am):
        for j, mb in enumerate(bm):
            if abs(ma - mb) <= tol and pa[i] > 0 and pb[j] > 0:
                ab = pa[i] + pb[j]
                g = ab * math.log(ab) - pa[i] * math.log(pa[i]) - pb[j] * math.log(pb[j])
                cands.append((g, i, j))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    ua, ub = set(), set()
    mix_terms = []
    for _, i, j in cands:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            mix_terms.append(0.5 * (pa[i] + pb[j]))
    for i in range(len(pa)):
        if i not in ua and pa[i] > 0:
            mix_terms.append(0.5 * pa[i])
    for j in range(len(pb)):
        if j not in ub and pb[j] > 0:
            mix_terms.append(0.5 * pb[j])
    sab = -sum(v * math.log(v) for v in mix_terms if v > 0)
    return 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)


def test_weighted_entropy_similarity_exact_li_2021_math():
    """pair_entropy_similarities matches exact Li et al. (Nature Methods 2021) formula for low-entropy (S<3),
    high-entropy (S>=3), identical, disjoint, symmetric, precursor-stripped, extreme dynamic range, and inf/zero inputs."""
    am = np.array([70.05, 110.07, 145.09, 250.15])
    ai = np.array([0.05, 0.20, 1.00, 1.00])
    bm = np.array([70.052, 110.068, 160.10, 250.15])
    bi = np.array([0.08, 0.30, 0.90, 1.00])
    got = COS.entropy_similarity(am, ai, 250.15, bm, bi, 250.15)
    want = _ref_li2021_entropy_sim(am, ai, 250.15, bm, bi, 250.15)
    assert got == pytest.approx(want, abs=1e-12)
    assert COS.entropy_similarity(bm, bi, 250.15, am, ai, 250.15) == pytest.approx(got, abs=1e-12)
    assert COS.entropy_similarity(am, ai, 250.15, am, ai, 250.15) == pytest.approx(1.0, abs=1e-12)
    assert COS.entropy_similarity(am, ai, 250.15, am + 5.0, ai, 255.15) == 0.0

    # High-entropy spectra (25 nearly uniform peaks -> S = ln(25) > 3 -> no power reweighting)
    hm_a = np.linspace(50.0, 290.0, 25)
    hi_a = np.linspace(0.8, 1.0, 25)
    hm_b = hm_a.copy()
    hm_b[-5:] += 3.0
    hi_b = np.linspace(1.0, 0.7, 25)
    got_h = COS.entropy_similarity(hm_a, hi_a, 350.0, hm_b, hi_b, 350.0)
    want_h = _ref_li2021_entropy_sim(hm_a, hi_a, 350.0, hm_b, hi_b, 350.0)
    assert got_h == pytest.approx(want_h, abs=1e-12)

    # Extreme dynamic range underflow (v/total -> 0.0) MUST NOT corrupt S to NaN!
    base = COS.entropy_similarity([100.0, 120.0], [1e5, 1e4], 200.0, [100.0, 120.0], [1e5, 5e3], 200.0)
    with_tiny = COS.entropy_similarity([100.0, 120.0, 130.0], [1e5, 1e4, 1e-320], 200.0, [100.0, 120.0], [1e5, 5e3], 200.0)
    assert with_tiny == pytest.approx(base, abs=1e-12)

    # Non-finite (+inf / NaN) and all-zero intensities return finite 0.0 (never NaN)
    assert COS.entropy_similarity([100.0], [np.inf], 200.0, [100.0], [1.0], 200.0) == 0.0
    assert COS.entropy_similarity([100.0], [0.0], 200.0, [100.0], [1.0], 200.0) == 0.0
    assert COS.entropy_similarity([100.0], [np.nan], 200.0, [100.0], [1.0], 200.0) == 0.0

    # Batch wrapper matches scalar
    qmz = np.concatenate([am, hm_a])
    qit = np.concatenate([ai, hi_a])
    qoff = np.array([0, len(am), len(am) + len(hm_a)], np.int64)
    qprec = np.array([250.15, 350.0])
    rmz = np.concatenate([bm, hm_b])
    rit = np.concatenate([bi, hi_b])
    roff = np.array([0, len(bm), len(bm) + len(hm_b)], np.int64)
    rprec = np.array([250.15, 350.0])
    batch = COS.pair_entropy_similarities([0, 1], [0, 1], qmz, qit, qoff, qprec, rmz, rit, roff, rprec)
    assert batch.tolist() == pytest.approx([want, want_h], abs=1e-12)


@pytest.mark.slow
def test_library_modes_legacy_fragment_max_continuous_and_tie_band(tmp_path):
    """Test legacy, fragment_max (cosine, entropy, hybrid), continuous, 1-peak shrinkage, all three cross-adduct
    fallbacks ([M+NH4]+/[M-H2O+H]+ -> [M+H]+, [M+CH2O2-H]- -> [M-H]-), hide/visible masking on cross-adduct pairs,
    and top-anchored library_tie_band at sim==1.0 and 0.95."""
    pytest.importorskip("rdkit")
    k0, k1, k2, k3 = (ST.competition_key(s) for s in ("CCO", "CC(=O)O", "COC=O", "OCC=O"))
    rows = [
        {"molecule_key": k0, "normalized_smiles": "CCO", "adduct": "[M+H]+", "observation_key": "OBS00000000000000001",
         "precursor_mz": 200.1, "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.2]},
        {"molecule_key": k0, "normalized_smiles": "CCO", "adduct": "[M-H]-", "observation_key": "OBS00000000000000002",
         "precursor_mz": 198.1, "ms2_mzs": [58.0, 78.0, 98.0], "ms2_normalized_intensities": [0.5, 0.7, 1.0]},
        {"molecule_key": k1, "normalized_smiles": "CC(=O)O", "adduct": "[M+H]+", "observation_key": "OBS00000000000000003",
         "precursor_mz": 200.1, "ms2_mzs": [71.0, 91.0, 200.1], "ms2_normalized_intensities": [0.05, 0.05, 1.0]},
        {"molecule_key": k2, "normalized_smiles": "COC=O", "adduct": "[M+H]+", "observation_key": "OBS00000000000000004",
         "precursor_mz": 200.1, "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.2]},
        # k3 shares ONLY ONE peak (100.0) with query to test coverage-aware 1-peak shrinkage!
        {"molecule_key": k3, "normalized_smiles": "OCC=O", "adduct": "[M+H]+", "observation_key": "OBS00000000000000005",
         "precursor_mz": 200.1, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
    ]
    tbl = tmp_path / "ref.parquet"
    pd.DataFrame(rows).to_parquet(tbl, index=False)
    ref_dir = tmp_path / "ref"
    REF.build(tbl, ref_dir, key_check=0, processes=1, **QUIET)
    ref = REF.Reference(ref_dir)

    qmzs = [np.array([60.0, 80.0, 100.0, 200.1]), np.array([200.1]),
            np.array([60.0, 80.0, 100.0, 200.1, 217.13]), np.array([58.0, 78.0, 98.0])]
    qits = [np.array([0.4, 0.8, 1.0, 1.0]), np.array([1.0]),
            np.array([0.4, 0.8, 1.0, 0.9, 1.0]), np.array([0.5, 0.7, 1.0])]
    spec = {"mol": np.array([0, 0, 0, 0], np.int64), "adduct": ["[M+H]+", "[M+H]+", "[M+NH4]+", "[M-H]-"],
            "off": np.r_[0, np.cumsum([len(x) for x in qmzs])].astype(np.int64),
            "mz": np.concatenate(qmzs), "it": np.concatenate(qits),
            "precursor_mz": np.array([200.1, 200.1, 217.13, 198.1])}
    mol = np.array([0, 0, 0, 0], np.int64)
    ki = ref.key_index([k0, k1, k2, k3])

    # Legacy mode: precursor inflation on c1 & averaging dilution on c2
    lib_leg, _, _ = IR.library_cosines(ref, mol, ki, spec, None, **QUIET)
    assert lib_leg[1] > 0.5 and lib_leg[2] < 0.75

    # fragment_max mode (entropy, cosine, hybrid) + 1-peak shrinkage verified on k3!
    lib_fm, n_sp, n_add, info_fm = IR.library_matches(ref, mol, ki, spec, None, metric="entropy", cross_adduct=True, min_matched_peaks=2, **QUIET)
    lib_fm_m1, _, _, _ = IR.library_matches(ref, mol, ki, spec, None, metric="entropy", cross_adduct=True, min_matched_peaks=1, **QUIET)
    lib_hyb, _, _, _ = IR.library_matches(ref, mol, ki, spec, None, metric="hybrid", cross_adduct=True, min_matched_peaks=2, **QUIET)
    assert lib_fm[0] == pytest.approx(1.0, abs=1e-12) and lib_fm[1] == 0.0 and lib_fm[2] == pytest.approx(1.0, abs=1e-12)
    assert lib_fm[3] == pytest.approx(0.5 * lib_fm_m1[3], abs=1e-12)  # exact 1/2 shrinkage for 1 matched peak!
    assert lib_hyb[0] == pytest.approx(1.0, abs=1e-12) and lib_hyb[1] == 0.0
    assert n_add[0] == 3 and n_add[2] == 2 and info_fm["counts"]["cross_adduct_reference_pairs"] > 0

    # All three cross-adduct fallbacks: [M+NH4]+ -> [M+H]+, [M-H2O+H]+ -> [M+H]+, [M+CH2O2-H]- -> [M-H]-
    for q_add, q_mz, q_it, q_p in (
        ("[M+NH4]+", np.array([60.0, 80.0, 100.0, 200.1, 217.13]), np.array([0.4, 0.8, 1.0, 0.9, 1.0]), 217.13),
        ("[M-H2O+H]+", np.array([60.0, 80.0, 100.0, 182.09]), np.array([0.4, 0.8, 1.0, 1.0]), 182.09),
        ("[M+CH2O2-H]-", np.array([58.0, 78.0, 98.0, 198.1, 244.1]), np.array([0.5, 0.7, 1.0, 0.8, 1.0]), 244.1),
    ):
        sp_one = {"mol": np.array([0], np.int64), "adduct": [q_add], "off": np.array([0, len(q_mz)], np.int64),
                  "mz": q_mz, "it": q_it, "precursor_mz": np.array([q_p])}
        lib_on, _, _, _ = IR.library_matches(ref, mol[:1], ki[:1], sp_one, None, metric="cosine", cross_adduct=True, **QUIET)
        lib_off, _, _, _ = IR.library_matches(ref, mol[:1], ki[:1], sp_one, None, metric="cosine", cross_adduct=False, **QUIET)
        assert lib_on[0] == pytest.approx(1.0, abs=1e-12) and np.isnan(lib_off[0]), q_add

    # hide and visible masking apply to cross-adduct reference spectra too (and raw reference_pairs counted before hiding)
    sp_nh4 = {"mol": np.array([0], np.int64), "adduct": ["[M+NH4]+"], "off": np.array([0, 5], np.int64),
              "mz": qmzs[2], "it": qits[2], "precursor_mz": np.array([217.13])}
    obs0_row = int(ref.spectra_of_observation_keys(["OBS00000000000000001"])[0])
    lib_hid, _, _, info_hid = IR.library_matches(ref, mol[:1], ki[:1], sp_nh4, hidden=np.array([obs0_row]), metric="cosine", cross_adduct=True, **QUIET)
    assert np.isnan(lib_hid[0]) and info_hid["counts"]["reference_pairs"] == 1 and info_hid["counts"]["reference_pairs_hidden"] == 1
    vis = np.ones(ref.n, bool)
    vis[obs0_row] = False
    lib_vis, _, _, info_vis = IR.library_matches(ref, mol[:1], ki[:1], sp_nh4, None, visible=vis, metric="cosine", cross_adduct=True, **QUIET)
    assert np.isnan(lib_vis[0]) and info_vis["counts"]["reference_pairs_hidden_from_every_molecule"] == 1

    # Top-anchored library_tie_band: sim==1.0 ties with 0.999 and 0.96 under band=0.05; 0.951 ties with 0.95; invalid rejected
    scores_vec = np.array([1.0, 5.0, 3.0, 9.0])
    fr = np.array([1, 1, 1, 1])
    perm_top, prom = SC.order(mol, scores_vec, fr, np.array([1.000, 0.999, 0.940, 0.500]), cutoff=0.7, library_tie_band=0.05)
    assert perm_top.tolist() == [1, 0, 2, 3] and prom.tolist() == [True, True, True, False]  # 0.999 beats 1.000 via score(5.0 > 1.0), both beat 0.940!
    perm_95, _ = SC.order(mol[:2], np.array([1.0, 5.0]), fr[:2], np.array([0.951, 0.950]), cutoff=0.7, library_tie_band=0.05)
    assert perm_95.tolist() == [1, 0]
    for bad_band in (-0.01, np.nan, np.inf):
        with pytest.raises(ValueError, match="library_tie_band"):
            SC.order(mol, scores_vec, fr, np.array([0.9, 0.8, 0.7, 0.5]), library_tie_band=bad_band)

    # Continuous library bonus exact math
    bonus = SC.continuous_library_bonus(np.array([0.85, 0.40, 0.85, np.nan]), n_adducts=np.array([2, 2, 1, 0]),
                                        lib_weight=20.0, lib_floor=0.45, multi_adduct_bonus=2.5)
    assert bonus.tolist() == pytest.approx([20.0 * 0.40 + 2.5, 0.0, 20.0 * 0.40, 0.0], abs=1e-12)


# ============================================================================== 4. Stratified Shortlist & Pre-Shortlist Priors


def test_rows_stratified_invariants_and_tie_breaking():
    """rows_stratified selects all annotated (up to max_annotated) + top n_pubchem PubChem-only per molecule,
    sorted ascending, with deterministic tie-breaking, and handles unsorted/gapped mol and all_annotated=False."""
    mol = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2])
    ann = np.array([True, False, True, False, True, False, False, False, False, True, True])
    sc = np.array([0.1, 3.0, 0.2, 2.0, 0.3, 2.0, 1.0, 0.5, 0.9, 1.0, 2.0])
    fr = np.array([2, 1, 1, 3, 1, 1, 1, 1, 1, 2, 1])

    assert SL.rows_stratified(mol, sc, fr, ann, n_pubchem=2, all_annotated=True, max_annotated=None).tolist() == [0, 1, 2, 4, 5, 7, 8, 9, 10]
    assert SL.rows_stratified(mol, sc, fr, ann, n_pubchem=1, all_annotated=True, max_annotated=1).tolist() == [1, 4, 8, 10]
    assert SL.rows_stratified(mol, sc, fr, ann, n_pubchem=0).tolist() == [0, 2, 4, 9, 10]
    assert SL.rows_stratified(mol, sc, fr, ann, n_pubchem=1, max_annotated=0).tolist() == [1, 8]
    assert SL.rows_stratified(mol, sc, fr, ann, n_pubchem=1, all_annotated=False, max_annotated=None).tolist() == [1, 8]
    assert SL.rows_stratified(mol[:0], sc[:0], fr[:0], ann[:0], n_pubchem=5).tolist() == []

    # Unsorted and gapped molecule codes (5 and 2 interleaved)
    gmol = np.array([5, 2, 5, 2, 5])
    gann = np.array([False, True, False, False, True])
    gsc = np.array([1.0, 0.1, 3.0, 2.0, 0.5])
    gfr = np.ones(5, int)
    assert SL.rows_stratified(gmol, gsc, gfr, gann, n_pubchem=1).tolist() == [1, 2, 3, 4]

    with pytest.raises(ValueError):
        SL.rows_stratified(mol, sc, fr, ann, n_pubchem=-1)
    with pytest.raises(ValueError):
        SL.rows_stratified(mol, sc, fr, ann, max_annotated=-1)


def test_combiner_validation_and_empty_shortlist_safety(monkeypatch):
    """combiner.configure rejects invalid stratified/npflag combinations (CLI and weight-set JSON alike);
    downstream shortlist scorers handle an empty shortlist cleanly without IndexError."""
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import embedding_term as ET
    from pipeline.isomer_rank import fragment_term as FT

    # Every shipped weight set defaults to shortlist_strategy='top'
    for name in CB.names():
        cfg = CB.configure(name, ["m1"], SC.Q, **QUIET)
        assert cfg.shortlist_strategy == SL.TOP
        assert cfg.describe()["shortlist_strategy"] == (SL.TOP if cfg.shortlist is not None else None)

    # Validation errors on combiner.configure
    with pytest.raises(ValueError, match="npflag or npobt"):
        CB.configure("ranker", ["m1"], SC.Q, npflag_before_shortlist=True, **QUIET)
    with pytest.raises(ValueError, match="shortlist scorer"):
        CB.configure("formula-only", ["m1"], SC.Q, shortlist_strategy="stratified", **QUIET)
    with pytest.raises(ValueError, match="shortlist_strategy='stratified'"):
        CB.configure("ranker-glacier", ["m1"], SC.Q, shortlist_pubchem=50, **QUIET)
    # Weight-set JSON declaring stratified on formula-only (without shortlist scorers) must ALSO be rejected!
    bad_sets = {**W.COMBINER, "bad-strat": {**W.COMBINER["formula-only"], "shortlist_strategy": "stratified"}}
    monkeypatch.setattr(W, "COMBINER", bad_sets)
    with pytest.raises(ValueError, match="shortlist scorer"):
        CB.configure("bad-strat", ["m1"], SC.Q, **QUIET)

    # Empty shortlist safety in fragment_term, analogue_term, embedding_term
    mol = np.array([0, 0], np.int64)
    empty = np.zeros(0, np.int64)
    fk = np.array([1, 1], np.uint64)
    f, lo, finfo = FT.terms(mol, empty, np.zeros(0), fk, lambda r: [], lambda m: [], **QUIET)
    assert f.tolist() == [0.0, 0.0] and lo.tolist() == [0.0, 0.0] and finfo["molecules"] == 0
    a, ainfo = AT.terms(mol, empty, np.zeros(0), fk, np.array(["A", "B"]), lambda r: [], lambda m: None, ["m1"],
                        index=None, structures=None, **QUIET)
    assert a.tolist() == [0.0, 0.0] and ainfo["molecules"] == 0

    class _FakeLib:
        E = np.zeros((0, 4), np.float32)

        def describe(self):
            return {}

    e, einfo = ET.terms(mol, empty, np.zeros(0), fk, np.array(["A", "B"]), lambda r: [], {}, ["m1"],
                        library=_FakeLib(), structures=None, **QUIET)
    assert e.tolist() == [0.0, 0.0] and einfo["molecules"] == 0


def test_shipped_weight_sets_backward_compat_and_stratified_stage(tmp_path, monkeypatch):
    """stage.run produces bit-for-bit identical ranked.parquet under defaults, rejects invalid library_tie_band
    combinations, and executes stratified shortlist (including empty shortlist), npflag_before_shortlist, library_mode,
    and precomputed np_scores end-to-end with exact expected prior values."""
    pytest.importorskip("rdkit")
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    spec_path = tmp_path / "spectra.parquet"
    smis = ["CCO", "CC(=O)O", "COC=O", "OCC=O"]
    keys = [ST.competition_key(s) for s in smis]
    pd.DataFrame([{"molecule_id": "m1", "spectrum_id": "s0", "adduct": "[M+H]+", "precursor_mz": 200.1,
                   "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 1.0]}]).to_parquet(spec_path, index=False)
    cand_rows = []
    for i, (k, s, is_coc, is_hm) in enumerate(zip(keys, smis, [True, False, False, False], [False, True, False, False])):
        row = {"molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
               "formula_llr": float(-0.1 * i), "key": k, "smiles": s, "pmid_count": np.int32(1), "patent_count": np.int32(0),
               "n_taxa": np.int32(0), **{f: False for f in SC.ANNOTATION_FLAGS}}
        row["in_coconut"] = is_coc
        row["hmdb"] = is_hm
        cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    ref_tbl = tmp_path / "ref_tbl.parquet"
    pd.DataFrame([
        {"molecule_key": keys[0], "normalized_smiles": smis[0], "adduct": "[M+H]+", "observation_key": "OBS00000000000000011",
         "precursor_mz": 200.1, "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.2]},
        {"molecule_key": keys[1], "normalized_smiles": smis[1], "adduct": "[M+H]+", "observation_key": "OBS00000000000000012",
         "precursor_mz": 200.1, "ms2_mzs": [71.0, 91.0, 200.1], "ms2_normalized_intensities": [0.05, 0.05, 1.0]},
    ]).to_parquet(ref_tbl, index=False)
    ref_dir = tmp_path / "ref"
    REF.build(ref_tbl, ref_dir, key_check=0, processes=1, **QUIET)

    # Default legacy run is deterministic & bit-for-bit reproducible
    rec1 = IR.run(cand_dir, spec_path, tmp_path / "leg1", reference=ref_dir, weights="formula-only", processes=1, **QUIET)
    rec2 = IR.run(cand_dir, spec_path, tmp_path / "leg2", reference=ref_dir, weights="formula-only", processes=1, **QUIET)
    assert (tmp_path / "leg1" / "ranked.parquet").read_bytes() == (tmp_path / "leg2" / "ranked.parquet").read_bytes()
    assert rec1["config"]["library"]["mode"] == "legacy"

    # library_tie_band > 0 rejected outside fragment_max
    with pytest.raises(ValueError, match="fragment_max"):
        IR.run(cand_dir, spec_path, tmp_path / "bad_band", reference=ref_dir, weights="formula-only", processes=1,
               library_mode="legacy", library_tie_band=0.05, **QUIET)
    with pytest.raises(ValueError, match="fragment_max"):
        IR.run(cand_dir, spec_path, tmp_path / "bad_band2", reference=ref_dir, weights="formula-only", processes=1,
               library_mode="continuous", library_tie_band=0.05, **QUIET)

    # fragment_max and continuous modes end-to-end
    rec_fm = IR.run(cand_dir, spec_path, tmp_path / "fm", reference=ref_dir, weights="formula-only", processes=1,
                    library_mode="fragment_max", library_metric="entropy", library_tie_band=0.02, **QUIET)
    df_fm = pd.read_parquet(tmp_path / "fm" / "ranked.parquet")
    assert rec_fm["config"]["library"]["mode"] == "fragment_max" and rec_fm["config"]["library"]["library_tie_band"] == 0.02
    assert df_fm.iloc[0]["key"] == keys[0] and bool(df_fm.iloc[0]["promoted"]) is True
    assert df_fm[df_fm["key"] == keys[1]].iloc[0]["library_cosine"] == 0.0

    rec_cont = IR.run(cand_dir, spec_path, tmp_path / "cont", reference=ref_dir, weights="formula-only", processes=1,
                      library_mode="continuous", library_metric="entropy", **QUIET)
    df_cont = pd.read_parquet(tmp_path / "cont" / "ranked.parquet")
    assert rec_cont["config"]["library"]["mode"] == "continuous" and "library_tie_band" not in rec_cont["config"]["library"]
    assert "no hard cutoff promotion" in rec_cont["config"]["order"]
    assert df_cont.iloc[0]["key"] == keys[0] and (~df_cont["promoted"]).all()

    # Stratified shortlist + npflag_before_shortlist + precomputed np_scores sidecar on a synthetic set with np_annotated, npflag, np
    base_r = W.COMBINER["ranker"]
    test_sets = dict(W.COMBINER)
    test_sets["phase0-test"] = {
        "extends": "ranker", "shortlist": 1, "np": 0.5, "np_annotated": 0.5, "np_pubchem_only": 1.0,
        "np_before_shortlist": True, "npflag": 4.0, "npflag_before_shortlist": False,
        "fitted_on": {k: base_r[k] for k in CB.FITTED_ON},
    }
    monkeypatch.setattr(W, "COMBINER", test_sets)
    from pipeline.isomer_rank import scorers as SR
    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])
    # Row 1 (hmdb, non-npflag) has higher cosine (0.55 vs 0.50) so shortlist=1 picks row 1 when npflag_before_shortlist=False,
    # and picks row 0 (coconut, npflag=+4.0) when npflag_before_shortlist=True!
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.array([0.50, 0.55, 0.10, 0.05]), np.array([False]),
        {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))

    sidecar = tmp_path / "np_scores.parquet"
    SP.build_sidecar(cand_dir / "candidates.parquet", sidecar, processes=1, by="smiles", **QUIET)
    np_vals = SP.columns(smis, 1, sa=False)[:, 0]

    rec_after = IR.run(cand_dir, spec_path, tmp_path / "npf_after", reference=None, weights="phase0-test",
                       processes=1, np_scores=sidecar, npflag_before_shortlist=False, **QUIET)
    rec_before = IR.run(cand_dir, spec_path, tmp_path / "npf_before", reference=None, weights="phase0-test",
                        processes=1, np_scores=sidecar, npflag_before_shortlist=True, **QUIET)
    assert rec_after["config"]["natural_product_flags"]["before_shortlist"] is False
    assert rec_before["config"]["natural_product_flags"]["before_shortlist"] is True
    assert rec_before["config"]["natural_product_likeness_share"]["np_source"]["source"] == "sidecar"
    assert rec_before["config"]["natural_product_likeness_share"]["np_source"]["computed_rdkit"] == 0
    # Exact prior delta check: shortlist=1 moved from row 1 to row 0, so prior[k0] gained +0.5*np[0] and prior[k1] lost -0.5*np[1]!
    d_after = pd.read_parquet(tmp_path / "npf_after" / "ranked.parquet").set_index("key")
    d_before = pd.read_parquet(tmp_path / "npf_before" / "ranked.parquet").set_index("key")
    assert (d_before.loc[keys[0], "prior"] - d_after.loc[keys[0], "prior"]) == pytest.approx(0.5 * np_vals[0], abs=1e-6)
    assert (d_before.loc[keys[1], "prior"] - d_after.loc[keys[1], "prior"]) == pytest.approx(-0.5 * np_vals[1], abs=1e-6)

    # Stratified shortlist (all 2 annotated + top 1 PubChem-only = 3 shortlisted rows; and empty shortlist 0+0 runs cleanly!)
    rec_strat = IR.run(cand_dir, spec_path, tmp_path / "strat", reference=None, weights="phase0-test",
                       processes=1, np_scores=sidecar, shortlist_strategy="stratified", shortlist_pubchem=1, **QUIET)
    assert rec_strat["config"]["configuration"]["shortlist_strategy"] == "stratified"
    assert rec_strat["config"]["configuration"]["shortlist_pubchem"] == 1
    assert rec_strat["config"]["natural_product_likeness"]["rows"] == 3
    rec_empty = IR.run(cand_dir, spec_path, tmp_path / "strat_empty", reference=None, weights="phase0-test",
                       processes=1, np_scores=sidecar, shortlist_strategy="stratified", shortlist_pubchem=0,
                       shortlist_max_annotated=0, **QUIET)
    assert rec_empty["config"]["natural_product_likeness"]["rows"] == 0
