"""Track Y2 (GLACIER biosynthetic-derivative corpus): enumeration, leak filter, audit, simulator, merge and launcher.

Fast tests use synthetic inputs and fakes; tests that load the GLACIER checkpoints or read the ban lists and the peer
evaluation pack are marked slow and skip when those inputs are absent."""
from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.glacier_vnp_corpus import audit as A
from pipeline.glacier_vnp_corpus import common as C
from pipeline.glacier_vnp_corpus import derivatives as D
from pipeline.glacier_vnp_corpus import launch as LA
from pipeline.glacier_vnp_corpus import merge as M
from pipeline.glacier_vnp_corpus import simulate as S

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
PARENTS = [
    "COc1cc(/C=C/C(=O)O)ccc1O",  # ferulic acid
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",  # apigenin
    "CC(C)=CCc1c(O)cc(O)c2c1OC(c1ccc(O)cc1)CC2=O",  # 8-prenylnaringenin
    "OC[C@H]1O[C@@H](Oc2ccccc2C=O)[C@H](O)[C@@H](O)[C@@H]1O",  # helicin
]
HAVE_MMP = C.MMP_LIB_JSON.is_file()
HAVE_CKPTS = C.POS_CKPT.is_file() and C.NEG_CKPT.is_file()
HAVE_PEER = (C.PEER_PAIR_PACK / "eval_fp2048.npy").is_file() and C.PEER_BOARD_MANIFEST.is_file()


# ------------------------------------------------------------------------------------------------ max Tanimoto

def _brute(q: np.ndarray, e: np.ndarray) -> np.ndarray:
    bq = np.unpackbits(q, axis=1).astype(np.int64)
    be = np.unpackbits(e, axis=1).astype(np.int64)
    inter = bq @ be.T
    union = bq.sum(1)[:, None] + be.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _random_fps(rng, n: int, density: float) -> np.ndarray:
    return np.packbits((rng.random((n, C.FP_BITS)) < density).astype(np.uint8), axis=1, bitorder="big")


def test_max_tanimoto_is_exact_against_brute_force() -> None:
    rng = np.random.default_rng(0)
    e = _random_fps(rng, 300, 0.03)
    q = np.vstack([_random_fps(rng, 200, 0.03), e[:20]])  # identical rows must give 1.0
    flips = e[20:40].copy()
    flips[:, :2] ^= 0b11000000  # near-duplicates around the threshold
    q = np.vstack([q, flips])
    t = _brute(q, e)
    v, a = C.max_tanimoto(q, e)
    np.testing.assert_allclose(v, t.max(1), atol=1e-6)
    np.testing.assert_allclose(t[np.arange(len(q)), a], t.max(1), atol=1e-6)
    for tau in (0.3, 0.72, 0.9):
        np.testing.assert_array_equal(C.congener_mask(q, e, tau), t.max(1) >= tau - 1e-9)


def test_audit_matrix_product_agrees_with_builder_kernel() -> None:
    rng = np.random.default_rng(1)
    e = _random_fps(rng, 150, 0.05)
    q = np.vstack([_random_fps(rng, 100, 0.05), e[:10]])
    A._REF = np.unpackbits(e, axis=1).astype(np.float32)
    A._REF_CNT = A._REF.sum(axis=1).astype(np.float64)
    try:
        v_audit, _ = A._blas_block(q)
    finally:
        A._REF = A._REF_CNT = None
    v_build, _ = C.max_tanimoto(q, e)
    np.testing.assert_allclose(v_audit, v_build, atol=1e-6)
    assert (v_audit[-10:] == 1.0).all()


def test_legacy_fingerprint_api_matches_the_builder_bits() -> None:
    smis = PARENTS + ["CCO", "c1ccccc1", "OC(=O)CCC(N)C(=O)O"]
    _, legacy, flags = A._recompute_chunk(smis)
    np.testing.assert_array_equal(legacy, C._fp_chunk(smis))


def test_audit_flags_bad_structures() -> None:
    iks, _, flags = A._recompute_chunk(["not_a_smiles", "C[Si](C)(C)OC1CCCCC1CCCCCCCCCCCC", "CC(=O)[O-].[Na+]",
                                        "CCO", "C" * 120, PARENTS[1]])
    assert flags[0] & 1 and flags[1] & 2 and flags[2] & 8 and flags[3] & 16 and flags[4] & 16
    assert flags[5] == 0 and iks[5] == "KZNIFHPLKGYRTM"


# ------------------------------------------------------------------------------------------------ enumeration

def test_family_order_is_a_seeded_permutation() -> None:
    fams = list(D.FAMILY_ORDER)
    assert D.family_order(fams, None) == fams
    a = D.family_order(fams, "CCO")
    assert sorted(a) == sorted(fams) and a == D.family_order(fams, "CCO")
    firsts = {D.family_order(fams, f"parent{i}")[0] for i in range(200)}
    assert len(firsts) >= 8  # different parents lead with different families


def test_rank_round_robin_alternates_families() -> None:
    cands = [{"child_smiles": f"C{i}", "family": "rxn:methylation", "support": float(i)} for i in range(3)]
    cands += [{"child_smiles": f"N{i}", "family": "mmp:r_swap", "support": float(10 - i)} for i in range(3)]
    out = D.rank_round_robin(cands)
    assert [c["family"] for c in out[:4]] == ["mmp:r_swap", "rxn:methylation"] * 2
    assert [c["support"] for c in out if c["family"] == "rxn:methylation"] == [0.0, 1.0, 2.0]  # priority ascending
    assert [c["support"] for c in out if c["family"] == "mmp:r_swap"] == [10.0, 9.0, 8.0]  # count descending


def test_parent_canonicalization_removes_explicit_hydrogens() -> None:
    """A deuterated COCONUT entry keeps its hydrogens as graph atoms after the isotope reset. The stored parent SMILES,
    its fingerprint (the one the T >= 0.72 parent filter uses) and the enumerator's parent must be the plain molecule.
    (The first full build stored `[H]` SMILES for 22 such parents; 5 of them were evaluation or validation congeners.)"""
    from rdkit import Chem

    from pipeline.glacier_vnp_corpus import build as B

    cases = {
        "[2H]C([2H])(CCCCCC)C([2H])([2H])C(=O)OCC": "CCCCCCCCC(=O)OCC",  # ethyl nonanoate-d4
        "[2H]C(=C)CCCCCCCCCCC": "C=CCCCCCCCCCCC",  # 1-tridecene-d1
        "[2H]c1c([2H])c([2H])c2c(c1[2H])-c1c([2H])c([2H])c([2H])c3c([2H])c([2H])c([2H])c-2c13": "c1ccc2c(c1)-c1cccc3cccc-2c13",
        "[H][C@@](C)(O)CCc1ccc(O)cc1": "CC(O)CCc1ccc(O)cc1",  # stereo hydrogen
    }
    rows = B._canon_parent_chunk((list(cases), list(cases)))
    assert [r[0] for r in rows] == list(cases)
    for (_, ik, smi, _, _, _, fp), plain in zip(rows, cases.values()):
        want = Chem.MolToSmiles(Chem.MolFromSmiles(plain), isomericSmiles=False)
        assert smi == want and "[H]" not in smi
        assert fp == C._fp_chunk([plain])[0].tobytes()
        assert ik == Chem.MolToInchiKey(Chem.MolFromSmiles(plain))[:14]
        mol, again = D.canonical_parent(smi)
        assert again == smi and Chem.MolToSmiles(D.prepare_parent(smi), isomericSmiles=False) == smi  # fixed point
    assert D.prepare_parent("[2H]C([2H])([2H])Oc1ccccc1O").GetNumAtoms() == 9  # no hydrogen atoms left in the graph


@pytest.mark.skipif(not HAVE_MMP, reason="COCONUT MMP library not installed")
def test_enumerate_parent_children_conserve_formula_and_are_unique() -> None:
    from rdkit import Chem

    from pipeline.formula import rules

    mmp = D.MMPIndex.from_json(C.MMP_LIB_JSON)
    opts = D.EnumOptions(k_max=6)
    for smi in PARENTS:
        kids, st = D.enumerate_parent(smi, mmp, opts)
        assert 0 < len(kids) <= 6 and st["kept"] == len(kids)
        again, _ = D.enumerate_parent(smi, mmp, opts)
        assert [k["child_ik14"] for k in kids] == [k["child_ik14"] for k in again]  # deterministic
        pmol = D.prepare_parent(smi)
        pc_ = D.neutral_counts(pmol)
        iks = [k["child_ik14"] for k in kids]
        assert len(set(iks)) == len(iks) and kids[0]["parent_ik14"] not in iks
        for r, k in enumerate(kids):
            m = Chem.MolFromSmiles(k["child_smiles"])
            cc = D.neutral_counts(m)
            np.testing.assert_array_equal(cc, pc_ + np.asarray(k["delta"]))  # formula = parent + transform delta
            assert Chem.MolToInchiKey(m)[:14] == k["child_ik14"]
            assert abs(float(cc @ rules.MASSES) - k["exact_mass"]) < 1e-6 and C.MIN_MASS <= k["exact_mass"] <= C.MAX_MASS
            assert k["source_type"] == ("curated_rxn" if k["family"].startswith("rxn:") else "coconut_mmp")
            assert 0.0 < k["tanimoto_to_parent"] < 1.0 and k["accept_rank"] == r
            assert len(k["fp"]) == C.FP_BYTES


# ------------------------------------------------------------------------------------------------ simulator

def test_top_k_normalized_keeps_strongest_sorted_with_base_peak_one() -> None:
    mz = np.array([300.0, 100.0, 200.0, 150.0])
    it = np.array([1.0, 8.0, 4.0, 2.0])
    a, b = S.top_k_normalized(mz, it, 2)
    np.testing.assert_allclose(a, [100.0, 200.0])
    np.testing.assert_allclose(b, [1.0, 0.5])


def test_simulate_isolates_a_molecule_that_runs_out_of_gpu_memory(monkeypatch) -> None:
    from types import SimpleNamespace

    import torch

    from pipeline.glacier.timstof import features_of, simulable_smiles

    model = SimpleNamespace(root_module=SimpleNamespace(graph_node_feature=SimpleNamespace(
        degree_encoder=SimpleNamespace(num_embeddings=10))))
    bad_n = features_of(simulable_smiles(PARENTS[1], adduct="[M+H]+", max_degree=10))["masses"].shape[0]
    calls = []

    def fake_forward(m, feats, adduct, device):
        calls.append(len(feats))
        if len(feats) > 1 or feats[0]["masses"].shape[0] == bad_n:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        rec = S._empty()
        rec["mz_stepped"], rec["in_stepped"] = np.array([10.0], np.float32), np.array([1.0], np.float32)
        return [rec]

    monkeypatch.setattr(S, "_forward", fake_forward)
    res, ok = S.simulate_smiles({"pos": model, "neg": model}, [PARENTS[0], PARENTS[1], PARENTS[2]], batch_size=96)
    assert ok.tolist() == [True, False, True] and calls[0] == 3  # one batch, then one molecule at a time
    assert len(res["neg"][1]["mz_stepped"]) == 0 and len(res["pos"][2]["mz_stepped"]) == 1


def _structures(tmp: Path, n: int) -> Path:
    p = tmp / "structures.parquet"
    pq.write_table(pa.table({"row": np.arange(n, dtype=np.int64), "child_ik14": [f"IK{i:012d}" for i in range(n)],
                             "child_smiles": ["CCO"] * n}), p)
    return p


class _FakeModel:
    def eval(self):
        return self


def _fake_sim(models, smiles, *, device="cpu", batch_size=96):
    rec = {f"{k}_{int(e)}": np.array([50.0, 60.0], np.float32) if k == "mz" else np.array([1.0, 0.5], np.float32)
           for e in S.ENERGIES for k in ("mz", "in")}
    rec.update({"mz_stepped": np.array([50.0], np.float32), "in_stepped": np.array([1.0], np.float32)})
    return {p: [dict(rec) for _ in smiles] for p in models}, np.ones(len(smiles), bool)


@pytest.fixture()
def fake_glacier(monkeypatch):
    monkeypatch.setattr(S, "load_checkpoint", lambda *a, **k: _FakeModel())
    monkeypatch.setattr(S, "simulate_smiles", _fake_sim)


def test_run_shard_strides_skips_and_tars(tmp_path: Path, fake_glacier) -> None:
    st = _structures(tmp_path, 25)
    out = tmp_path / "out"
    man = S.run_shard(structures=st, out_dir=out, shard_idx=1, num_shards=3, pos_ckpt=Path("p"), neg_ckpt=Path("n"),
                      chunk_size=3, device="cpu", gpu_type="L4", skip_chunks=[1], expect_sha256=C.sha256_file(st))
    assert man["status"] == "complete" and man["n_shard_rows"] == 8 and man["n_chunks"] == 3
    assert man["n_computed"] == 5 and man["n_done"] == 8  # chunk 1 (3 rows) skipped
    with tarfile.open(out / "shard_01_of_03.tar") as tf:
        assert sorted(tf.getnames()) == ["chunk_0000.parquet", "chunk_0002.parquet"]
    t = pq.read_table(out / "shard_01_of_03" / "chunk_0000.parquet")
    assert t.schema == S.OUT_SCHEMA and t.num_rows == 6  # 3 molecules x 2 polarities
    assert sorted(set(t.column("row").to_pylist())) == [1, 4, 7]


def test_run_shard_refuses_a_changed_input(tmp_path: Path, fake_glacier) -> None:
    st = _structures(tmp_path, 4)
    with pytest.raises(ValueError, match="SHA-256"):
        S.run_shard(structures=st, out_dir=tmp_path / "o", pos_ckpt=Path("p"), neg_ckpt=Path("n"), device="cpu",
                    expect_sha256="0" * 64)


def test_run_shard_watchdog_aborts_over_budget_but_not_in_smoke(tmp_path: Path, fake_glacier) -> None:
    st = _structures(tmp_path, 30)
    kw = dict(structures=st, pos_ckpt=Path("p"), neg_ckpt=Path("n"), chunk_size=5, device="cpu", gpu_type="H100",
              max_total_cu=0.0)
    man = S.run_shard(out_dir=tmp_path / "a", **kw)
    assert man["status"] == "aborted_budget" and man["n_computed"] == 5
    smoke = S.run_shard(out_dir=tmp_path / "b", smoke_n=10, label="smoke10", **kw)
    assert smoke["status"] == "complete" and smoke["n_computed"] == 10
    assert (tmp_path / "b" / "smoke10.tar").is_file() and (tmp_path / "b" / "smoke10.manifest.json").is_file()


def test_run_shard_watchdog_projects_only_the_remaining_rows(tmp_path: Path, fake_glacier) -> None:
    st = _structures(tmp_path, 30)
    man = S.run_shard(structures=st, out_dir=tmp_path / "o", pos_ckpt=Path("p"), neg_ckpt=Path("n"), chunk_size=5,
                      device="cpu", gpu_type="L4", skip_chunks=[0, 1, 2, 3], max_total_cu=50.0)
    assert man["status"] == "complete" and man["n_remaining_at_start"] == 10 and man["n_computed"] == 10
    assert man["watchdog"]["projected_rows"] == 10


def test_run_shard_longer_than_one_session_banks_chunks_instead_of_aborting(tmp_path: Path, fake_glacier) -> None:
    """A shard whose projection is over the session's minutes (but under the CU cap) must not abort after chunk 0:
    the wall-clock guard stops it after banking its chunks, and a relaunch with those chunks skipped finishes it."""
    st = _structures(tmp_path, 30)
    kw = dict(structures=st, out_dir=tmp_path / "o", pos_ckpt=Path("p"), neg_ckpt=Path("n"), chunk_size=5,
              device="cpu", gpu_type="L4", max_total_cu=50.0)
    first = S.run_shard(max_shard_minutes=1e-9, **kw)
    assert first["status"] == "aborted_wallclock" and first["n_computed"] == 5
    assert first["watchdog"]["projected_over_session_minutes"] is True
    with tarfile.open(tmp_path / "o" / "shard_00_of_01.tar") as tf:
        assert tf.getnames() == ["chunk_0000.parquet"]
    second = S.run_shard(skip_chunks=[0], **kw)
    assert second["status"] == "complete" and second["n_computed"] == 25 and second["watchdog"]["projected_rows"] == 25


# ------------------------------------------------------------------------------------------------ merge

def test_merge_streams_dedups_and_hashes(tmp_path: Path, fake_glacier, monkeypatch) -> None:
    st = _structures(tmp_path, 20)
    run, sim = tmp_path / "run", tmp_path / "sim"
    sim.mkdir()
    for i in range(2):
        S.run_shard(structures=st, out_dir=run, shard_idx=i, num_shards=2, pos_ckpt=Path("p"), neg_ckpt=Path("n"),
                    chunk_size=4, device="cpu")
        (run / f"shard_{i:02d}_of_02.tar").rename(sim / f"shard_{i:02d}_of_02.tar")  # the downloaded tars
    # a relaunch that re-delivers shard 0's first chunk must not duplicate rows
    (sim / "shard_00_of_02.tar").rename(sim / "shard_00_of_02.part1.tar")
    S.run_shard(structures=st, out_dir=tmp_path / "again", shard_idx=0, num_shards=2, pos_ckpt=Path("p"),
                neg_ckpt=Path("n"), chunk_size=4, device="cpu", smoke_n=4, label="shard_00_of_02")
    (tmp_path / "again" / "shard_00_of_02.tar").rename(sim / "shard_00_of_02.tar")
    monkeypatch.setattr(M, "ROWS_PER_FILE", 7)
    info = M.merge(sim, st, tmp_path / "spectra", log=lambda *_: None)
    assert info["n_duplicate_rows_dropped"] == 8 and info["n_child_ik14_mismatch"] == 0
    for p in ("pos", "neg"):
        assert info["polarities"][p]["rows"] == 20 and info["polarities"][p]["coverage_of_structures"] == 1.0
        assert info["polarities"][p]["n_nan_intensities"] == 0
    total = 0
    for name, f in info["files"].items():
        assert C.sha256_file(tmp_path / "spectra" / name) == f["sha256"]
        total += f["rows"]
    assert total == 40


def test_parity_passes_on_identical_spectra_and_fails_on_drift(tmp_path: Path, fake_glacier, monkeypatch) -> None:
    import pipeline.glacier.timstof as T

    monkeypatch.setattr(T, "load_checkpoint", lambda *a, **k: _FakeModel())
    st = _structures(tmp_path, 12)
    sim = tmp_path / "sim"
    S.run_shard(structures=st, out_dir=tmp_path / "run", pos_ckpt=Path("p"), neg_ckpt=Path("n"), chunk_size=5,
                device="cpu", smoke_n=10, label="smoke10")
    sim.mkdir()
    (tmp_path / "run" / "smoke10.tar").rename(sim / "smoke10.tar")
    rep = M.parity(sim, st, 8, tmp_path / "parity.json", log=lambda *_: None)
    assert rep["verdict"] == "PASS" and rep["n_molecules"] == 8 and rep["n_spectra"] == 64 and rep["ok_mismatch"] == 0
    # a second smoke run keeps the first tar as `.part<time>.tar`: parity must not see duplicate rows
    (sim / "smoke10.tar").rename(sim / "smoke10.part1.tar")
    S.run_shard(structures=st, out_dir=tmp_path / "run2", pos_ckpt=Path("p"), neg_ckpt=Path("n"), chunk_size=5,
                device="cpu", smoke_n=10, label="smoke10")
    (tmp_path / "run2" / "smoke10.tar").rename(sim / "smoke10.tar")
    rep = M.parity(sim, st, 8, tmp_path / "parity_rerun.json", log=lambda *_: None)
    assert rep["verdict"] == "PASS" and rep["n_spectra"] == 64

    def drift(models, smiles, **kw):
        res, ok = _fake_sim(models, smiles)
        res["neg"][0]["in_stepped"] = np.array([0.0], np.float32) + 0.0
        res["neg"][0]["mz_stepped"] = np.array([75.0], np.float32)
        return res, ok

    monkeypatch.setattr(S, "simulate_smiles", drift)
    rep = M.parity(sim, st, 8, tmp_path / "parity2.json", log=lambda *_: None)
    assert rep["verdict"] == "FAIL" and rep["cosine_min"] == 0.0


def test_merge_rejects_unsafe_tar_members(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    bad = tmp_path / "x.txt"
    bad.write_text("x")
    with tarfile.open(sim / "evil.tar", "w") as tf:
        tf.add(bad, arcname="../chunk_0000.parquet")
    with pytest.raises(ValueError, match="unexpected tar member"):
        M.extract_tars(sim)


def test_binned_cosine() -> None:
    assert M._binned_cosine([100.0, 200.0], [1.0, 0.5], [100.0, 200.0], [1.0, 0.5]) == pytest.approx(1.0)
    assert M._binned_cosine([100.0], [1.0], [300.0], [1.0]) == 0.0
    assert M._binned_cosine([], [], [], []) == 1.0


# ------------------------------------------------------------------------------------------------ launcher

def test_launch_refuses_without_approval_and_review(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="confirm-gpu-spend"):
        LA.require_review(None, False)
    with pytest.raises(SystemExit, match="review-record"):
        LA.require_review(tmp_path / "none.md", True)
    rec = tmp_path / "review.md"
    rec.write_text("verdict: PASS on deadbeef\n")
    with pytest.raises(SystemExit, match="HEAD"):
        LA.require_review(rec, True)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec.write_text(f"verdict: PASS on {head[:8]}\n")
    assert LA.require_review(rec, True) == head


def test_watchdog_stops_when_the_launcher_ends_or_time_runs_out(tmp_path: Path) -> None:
    ended, timed = tmp_path / "ended", tmp_path / "timed"
    proc = LA.watchdog_process(["touch", str(ended)], 120)
    LA.close_watchdog(proc)  # the launcher finished or died: stdin closes, the stop command runs at once
    assert ended.is_file()
    proc = LA.watchdog_process(["touch", str(timed)], 1)  # the launcher hangs: the timeout fires
    proc.wait(timeout=30)
    assert timed.is_file()
    cls = LA.watchdog_session(60)
    assert issubclass(cls, LA.ColabSession)


def test_launch_shards_partition_rows_and_resume(tmp_path: Path) -> None:
    st = _structures(tmp_path, 31)
    seen = []
    for i in range(3):
        p, n, sha = LA.shard_input(st, i, 3, None, tmp_path / "in")
        seen += pq.read_table(p).column("row").to_pylist()
        assert sha == C.sha256_file(p)
    assert sorted(seen) == list(range(31))
    p, n, _ = LA.shard_input(st, 0, 1, 5, tmp_path / "in")
    assert n == 5 and p.name == "smoke5.input.parquet"
    f = tmp_path / "chunk_0003.parquet"
    f.write_bytes(b"x")
    with tarfile.open(tmp_path / "shard_00_of_03.part1.tar", "w") as tf:
        tf.add(f, arcname=f.name)
    assert LA.done_chunks(tmp_path, "shard_00_of_03") == [3]


def test_launch_projection_and_remote_command() -> None:
    pr = LA.projection(350_000, 40.0, "L4")
    assert pr["run_min"] == pytest.approx(350_000 / 40 / 60, abs=0.1)
    assert pr["worst_case_cu"] >= pr["expected_cu"] > 0 and pr["timeout_s"] % 60 == 0
    # the download allowance grows with the shard's tar size (about 1.9 GB for 350,000 rows), never below 420 s
    assert LA.teardown_seconds(1_000) == LA.TEARDOWN_S and LA.teardown_seconds(350_000) == 1065
    assert pr["timeout_s"] >= 350_000 / 40 * LA.SAFETY + LA.SETUP_S + 1065
    cmd = LA.remote_command("shard_00_of_03", "ab" * 32, 9000, smoke_n=None, skips=[[0, 2], [], [1]], max_total_cu=30.0)
    assert cmd.startswith("( cd /content/code || exit 3; ") and cmd.endswith("exit $rc )")
    assert cmd.count("timeout --signal=TERM --kill-after=60 9000 python -I ") == 3 and cmd.count("--parallel-on-gpu") == 3
    assert "--expect-sha256 " + "ab" * 32 in cmd and "--skip-chunks 0,2" in cmd and "--skip-chunks 1" in cmd
    assert "--label shard_00_of_03_p2" in cmd and "--shard-idx 2 --num-shards 3" in cmd and "--smoke-n" not in cmd
    smoke = LA.remote_command("smoke1000", "0" * 64, 600, smoke_n=1000, skips=[[]], max_total_cu=4.5)
    assert "--smoke-n 1000" in smoke and "--chunk-size 100" in smoke


@pytest.mark.parametrize("fail_idx, want_rc", [(None, 0), ("1", 7)])
def test_remote_command_runs_every_process_and_reports_failure(tmp_path: Path, fail_idx, want_rc) -> None:
    """Run the real command string in bash with a stand-in `python`, inside the runner's own wrapper."""
    import os

    shim = tmp_path / "bin"
    shim.mkdir()
    calls = tmp_path / "calls.txt"
    (shim / "python").write_text("#!/bin/bash\n"
                                 f"echo \"$*\" >> {calls}\n"
                                 f"[[ \"$*\" == *\"--shard-idx {fail_idx} \"* ]] && exit 7\n"
                                 "exit 0\n")
    (shim / "python").chmod(0o755)
    cmd = LA.remote_command("shard_00_of_03", "0" * 64, 60, smoke_n=None, skips=[[], [], []], max_total_cu=5.0,
                            code_dir=str(tmp_path))
    wrapped = f"{cmd} > {tmp_path / 'run.log'} 2>&1; rc=$?; printf '%s\\n' \"$rc\" > {tmp_path / 'run.rc'}"
    env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}")
    subprocess.run(["bash", "-c", wrapped], env=env, check=True, timeout=60)
    assert (tmp_path / "run.rc").read_text().strip() == str(want_rc)
    lines = calls.read_text().splitlines()
    assert sorted(ln.split("--shard-idx ")[1].split()[0] for ln in lines) == ["0", "1", "2"]
    missing = LA.remote_command("x", "0" * 64, 60, smoke_n=None, skips=[[]], max_total_cu=1.0, code_dir=str(tmp_path / "no"))
    r = subprocess.run(["bash", "-c", f"{missing} > /dev/null 2>&1; echo $?"], capture_output=True, text=True, timeout=30)
    assert r.stdout.strip() == "3"


def test_remaining_rows_counts_each_process_minus_its_downloaded_chunks() -> None:
    # 25 rows over 3 processes: 9, 8, 8 rows; chunks of 4
    assert LA.remaining_rows(25, 3, [[], [], []], 4) == 25
    assert LA.remaining_rows(25, 3, [[0, 2], [1], []], 4) == 4 + 4 + 8  # p0: 9 - 4 - 1; p1: 8 - 4; p2: 8
    assert LA.remaining_rows(25, 3, [[0, 1, 2], [0, 1], [0, 1]], 4) == 0


def test_throughput_aggregates_processes(tmp_path: Path) -> None:
    for k, (n, sec) in enumerate([(300, 30.0), (300, 40.0)]):
        (tmp_path / f"smoke1000_p{k}.manifest.json").write_text(LA.json.dumps({
            "n_computed": n, "compute_sec": sec, "n_ok_computed": n, "status": "complete", "gpu_name": "NVIDIA L4",
            "chunks_computed": [[0, 100, sec - 20.0], [1, 100, 10.0], [2, 100, 10.0]]}))
    t = LA.throughput(tmp_path, "smoke1000", 2)
    assert t["n_computed"] == 600 and t["mols_per_sec_wall"] == pytest.approx(600 / 40.0)
    assert t["mols_per_sec_steady"] == pytest.approx(20.0)  # two processes at 200 rows / 20 s each


def test_launch_smoke_dry_run_spends_nothing(tmp_path: Path, monkeypatch) -> None:
    st = _structures(tmp_path, 50)
    monkeypatch.setattr(C, "WORK", tmp_path / "work")
    monkeypatch.setattr(LA, "check_inputs", lambda s: {"structures_sha256": C.sha256_file(s)})

    def no_session(*a, **k):
        raise AssertionError("a dry run must not open a Colab session")

    import pipeline.colab_job as CJ

    monkeypatch.setattr(CJ, "ColabSession", no_session)
    plan = LA.run(LA.build_parser().parse_args(["smoke", "--dry-run", "--structures", str(st), "--smoke-n", "10"]),
                  smoke=True)
    assert plan["rows"] == 10 and plan["timeout_s"] == LA.SMOKE_TIMEOUT_S and plan["max_cu_budget"] == 4.5
    assert plan["result"]["dry_run"] is True and plan["result"]["gpus"] == ["H100", "A100", "L4"]
    assert "--smoke-n 10" in plan["remote_cmd"] and plan["gpu_procs"] == 3


def test_segment_budget_always_passes_the_colab_guard() -> None:
    """The first full-shard dry run (L4, 7,320 s, worst case 5.551 CU) was refused because the budget was rounded to
    5.55; the budget must never fall below the guard's worst case for any timeout and GPU list."""
    from pipeline.colab_client import enforce_cu_budget

    assert LA.segment_budget(7320, ["L4"]) == 5.56 and LA.segment_budget(900, ["H100", "A100", "L4"]) == 4.5
    for gpus in (["L4"], ["A100", "L4"], ["H100", "A100", "L4"]):
        for t in range(60, 14401, 60):
            b = LA.segment_budget(t, gpus)
            enforce_cu_budget(gpus[0], gpus[1:] or None, t, b, allow_long_timeout=t > 3300)


def test_launch_full_dry_run_on_l4(tmp_path: Path, monkeypatch) -> None:
    st = _structures(tmp_path, 60)
    monkeypatch.setattr(C, "WORK", tmp_path / "work")
    monkeypatch.setattr(LA, "check_inputs", lambda s: {"structures_sha256": C.sha256_file(s)})
    args = ["full", "--dry-run", "--structures", str(st), "--shard-idx", "1", "--num-shards", "3", "--mols-per-sec", "0.003",
            "--gpus", "L4"]
    plan = LA.run(LA.build_parser().parse_args(args), smoke=False)  # 20 rows at 0.003/s: a 2-hour, 5.5-CU L4 session
    assert plan["rows"] == 20 and plan["result"]["dry_run"] is True and plan["result"]["gpus"] == ["L4"]
    assert plan["max_cu_budget"] >= plan["timeout_s"] / 3600 * 2.73 and plan["timeout_s"] > 3600
    assert plan["rows_to_simulate"] == 20 and plan["simulator_abort_cu"] == 33.33
    assert "--max-total-cu 33.33" in plan["remote_cmd"] and "--max-shard-minutes" in plan["remote_cmd"]
    # parallel shard launchers share sim/full: each session needs its own code bundle (local and remote)
    other = LA.run(LA.build_parser().parse_args(["full", "--dry-run", "--structures", str(st), "--shard-idx", "2",
                                                 "--num-shards", "3", "--mols-per-sec", "0.003", "--gpus", "L4"]),
                   smoke=False)
    assert plan["code_tarball"] == "/content/job_code_shard_01_of_03.tar.gz"
    assert other["code_tarball"] == "/content/job_code_shard_02_of_03.tar.gz"
    assert plan["result"]["tarball_path"] != other["result"]["tarball_path"]
    assert all(Path(p["result"]["tarball_path"]).is_file() for p in (plan, other))
    assert "job_code_shard_01_of_03.tar.gz" in LA.remote_setup_script(plan["code_tarball"])
    with pytest.raises(SystemExit, match="refused"):
        LA.run(LA.build_parser().parse_args(args[:-2] + ["--gpus", "H100,A100,L4"]), smoke=False)


# ------------------------------------------------------------------------------------------------ real inputs (slow)

@pytest.mark.slow
@pytest.mark.skipif(not HAVE_CKPTS, reason="GLACIER v2 checkpoints not installed")
def test_simulate_real_checkpoints_both_polarities(tmp_path: Path) -> None:
    from pipeline.glacier.timstof import load_checkpoint

    models = {p: load_checkpoint(C.POS_CKPT if p == "pos" else C.NEG_CKPT, threads=1, device="cpu") for p in ("pos", "neg")}
    for m in models.values():
        m.eval()
    res, ok = S.simulate_smiles(models, PARENTS[:2], device="cpu", batch_size=12)
    assert ok.all()
    for p in ("pos", "neg"):
        for rec in res[p]:
            assert 0 < len(rec["mz_stepped"]) <= S.TOP_K_STEPPED and float(rec["in_stepped"].max()) == pytest.approx(1.0)
            for e in S.ENERGIES:
                assert len(rec[f"mz_{int(e)}"]) <= S.TOP_K_ENERGY and np.all(np.diff(rec[f"mz_{int(e)}"]) > 0)


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_PEER, reason="peer evaluation pack not present")
def test_eval_fingerprints_match_the_pinned_peer_pack() -> None:
    from pipeline.glacier_vnp_corpus import leakage as L

    fp, info = L.eval_fingerprints()
    assert info["peer_eval_fp_sha256"] == C.PEER_EVAL_FP_SHA256 and info["exact_multiset_match"] is True
    assert len(fp) == info["union_unique_rows"] == info["peer_unique_rows"] and info["peer_rows"] == C.PEER_EVAL_FP_ROWS


@pytest.mark.slow
def test_ban_sets_cover_standard_protected_and_ma0b() -> None:
    from pipeline.glacier_vnp_corpus import leakage as L

    b = L.ban_sets()
    assert b["protected_ik14"] <= b["all_ik14"] and b["ma0b_ik14"] <= b["all_ik14"] and b["banned_ik14"] <= b["all_ik14"]
    assert len(b["protected_ik14"]) == 579 and len(b["banned_ik14"]) >= 15_330
