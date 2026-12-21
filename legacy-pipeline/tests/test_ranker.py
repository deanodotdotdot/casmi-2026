"""The class-2 ranker on synthetic data (no DreaMS checkpoint): preprocessing, fingerprints, pool windows and the
curriculum, the InfoNCE loss against hand-computed values, the model's step-0 equivalence with the unmodified
backbone and its freezing regimes, one training step of the smoke configuration, and the scoring path."""
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from clean.adducts import precursor_mz
from ranker import DREAMS_CHECKPOINT, LIBRARY
from ranker import data as D
from ranker.backbone import DreamsBackbone, backbone_args, parameter_count, pretrained_backbone
from ranker.loss import Temperature, info_nce
from ranker.model import SpectrumEncoder, apply_regime, build_model, make_structure_encoder
from ranker.negatives import Curriculum, PoolArrays, TierBFingerprints, TierBSampler, Windows, draw_negatives, load_pool
from ranker.score import (blind_control_of, blind_gains, combine_scores, linked_answer_ids, rank_candidates, rank_queries, submissions_from_ranks, subset_scores,
                          visible_library_keys, wrong_guess_share)
from ranker.structures import FP_BITS, FingerprintSet, densify, ensure_fingerprints, exact_mass, fingerprint
from ranker.train import Config, make_config, train

TINY = {"d_fourier": 24, "d_peak": 8, "n_layers": 2, "n_heads": 4, "fourier_strategy": "voronov_et_al", "fourier_num_freqs": 8, "fourier_trainable": False,
        "ff_fourier_depth": 2, "ff_fourier_d": 16, "ff_peak_depth": 1, "dropout": 0.0, "att_dropout": 0.0, "ff_dropout": 0.0, "residual_dropout": 0.0}
TINY_LIN = {**TINY, "fourier_strategy": "lin_float_int", "fourier_num_freqs": None}  # DreaMS's own Fourier layout (5,997 frequencies, periods down to 0.2 mDa)


def tiny_backbone(seed=0):
    torch.manual_seed(seed)
    return DreamsBackbone(backbone_args(TINY))


def random_batch(n=4, n_peaks=12, seed=0, max_mz=900.0):
    rng = np.random.default_rng(seed)
    specs, prec = [], []
    for i in range(n):
        k = rng.integers(3, n_peaks)
        mz = np.sort(rng.uniform(50, max_mz - 10, k))
        it = rng.uniform(0.05, 1.0, k)
        p = max_mz - rng.uniform(0, 5)
        specs.append(D.preprocess_spectrum(mz, it, p, n_peaks))
        prec.append(p)
    spec = torch.from_numpy(np.stack(specs))
    return D.Batch(spec, torch.tensor(rng.integers(0, D.VOCAB_SIZES["adduct"], n)), torch.tensor(rng.integers(0, D.VOCAB_SIZES["instrument"], n)),
                   torch.from_numpy(np.stack([D.energy_multihot([float(e)]) for e in rng.uniform(0, 100, n)]).astype(np.float32)))


# --- preprocessing and conditions -----------------------------------------------------------------------------


def test_preprocess_top_peaks_precursor_and_padding():
    mz = np.arange(100.0, 100.0 + 150)
    it = np.linspace(0.01, 1.0, 150)
    out = D.preprocess_spectrum(mz, it, 500.5)
    assert out.shape == (D.N_PEAKS + 1, 2) and out.dtype == np.float32
    assert out[0, 0] == pytest.approx(500.5) and out[0, 1] == pytest.approx(D.PRECURSOR_INTENSITY)
    kept = out[1:, 0]
    assert len(kept) == 100 and np.all(np.diff(kept) > 0) and kept[0] == pytest.approx(150.0)  # the 100 most intense, ascending m/z
    assert out[1:, 1].max() == pytest.approx(1.0)
    short = D.preprocess_spectrum([200.0, 300.0], [0.5, 0.25], 400.0)
    assert short[1, 1] == pytest.approx(1.0) and short[2, 1] == pytest.approx(0.5)  # relative to the base peak
    assert np.all(short[3:] == 0)  # zero rows as padding
    empty = D.preprocess_spectrum([], [], 400.0)
    assert empty[0, 0] == 400.0 and np.all(empty[1:] == 0)


def test_condition_ids_and_energy_multihot():
    assert D.adduct_id("[M+H]+") == 0 and D.adduct_id("[M+XYZ]+") == D.UNKNOWN_ID["adduct"] and D.adduct_id(None) == D.UNKNOWN_ID["adduct"]
    assert D.instrument_id("timsTOF") == 0 and D.instrument_id("LC-ESI-QTOF") == D.INSTRUMENT_VOCAB.index("QTOF")
    assert D.instrument_id("unknown") == D.UNKNOWN_ID["instrument"] and D.instrument_id(None) == D.UNKNOWN_ID["instrument"]
    e = D.energy_multihot([20.0, 40.0, 60.0])
    assert e.sum() == 3 and e[4] == 1 and e[8] == 1 and e[12] == 1 and e[D.ENERGY_UNKNOWN] == 0
    assert D.energy_multihot([]).tolist() == D.energy_multihot(None).tolist() and D.energy_multihot(None)[D.ENERGY_UNKNOWN] == 1
    assert D.energy_multihot([999.0])[D.N_ENERGY_BINS - 1] == 1 and D.energy_multihot([float("nan")])[D.ENERGY_UNKNOWN] == 1


def test_condition_dropout_extremes():
    rng = np.random.default_rng(0)
    a, i = np.array([0, 1, 2]), np.array([0, 1, 2])
    e = np.stack([D.energy_multihot([20.0]), D.energy_multihot([40.0, 60.0]), D.energy_multihot(None)])
    a1, i1, e1 = D.drop_conditions(a, i, e, 1.0, rng)
    assert np.all(a1 == D.UNKNOWN_ID["adduct"]) and np.all(i1 == D.UNKNOWN_ID["instrument"])
    assert np.all(e1.sum(1) == 1) and np.all(e1[:, D.ENERGY_UNKNOWN] == 1)
    a0, i0, e0 = D.drop_conditions(a, i, e, 0.0, rng)
    assert np.array_equal(a0, a) and np.array_equal(i0, i) and np.array_equal(e0, e)
    assert np.array_equal(a, [0, 1, 2])  # inputs untouched
    # the energy has its own rate: adduct and instrument untouched at p 0, every energy unknown at p_energy 1, and the reverse
    a2, i2, e2 = D.drop_conditions(a, i, e, 0.0, rng, p_energy=1.0)
    assert np.array_equal(a2, a) and np.array_equal(i2, i) and np.all(e2[:, D.ENERGY_UNKNOWN] == 1) and np.all(e2.sum(1) == 1)
    a3, i3, e3 = D.drop_conditions(a, i, e, 1.0, rng, p_energy=0.0)
    assert np.all(a3 == D.UNKNOWN_ID["adduct"]) and np.array_equal(e3, e)
    big = np.zeros(4000, np.int64)
    _, _, eb = D.drop_conditions(big, big, np.stack([D.energy_multihot([20.0])] * 4000), 0.1, rng, p_energy=0.5)
    assert 0.45 < eb[:, D.ENERGY_UNKNOWN].mean() < 0.55
    # the scoring control forces the energy and the instrument to unknown and keeps the adduct
    b = D.Batch(torch.zeros(3, 2, 2), torch.from_numpy(a), torch.from_numpy(i), torch.from_numpy(e.astype(np.float32)))
    u = b.tokens_unknown()
    assert torch.equal(u.adduct, b.adduct) and torch.all(u.instrument == D.UNKNOWN_ID["instrument"]) and torch.all(u.energy[:, D.ENERGY_UNKNOWN] == 1)
    assert torch.all(u.energy.sum(1) == 1) and torch.equal(b.energy.sum(1), torch.tensor([1.0, 2.0, 1.0]))  # the original is untouched
    assert torch.equal(b.tokens_unknown(energy=False, instrument=False).energy, b.energy)


def test_molecule_split_is_deterministic_and_excludes():
    keys = [f"K{i:03d}" for i in range(50)]
    train, val = D.molecule_split(keys + keys, {"K001", "K002"}, 5, 10)
    train2, val2 = D.molecule_split(list(reversed(keys)), {"K001", "K002"}, 5, 10)
    assert train == train2 and val == val2 and len(val) == 5 and len(train) == 10
    assert not (set(train) | set(val)) & {"K001", "K002"} and not set(train) & set(val)


# --- structures ----------------------------------------------------------------------------------------------


def test_fingerprint_round_trip_and_failure(tmp_path):
    fp = fingerprint("CCO")
    assert fp is not None and fp[0].dtype == np.uint16 and np.all(fp[0] < FP_BITS) and np.all(np.diff(fp[0]) > 0)
    dense = densify(*fp)
    assert dense.shape == (FP_BITS,) and dense.max() > 0 and np.allclose(dense[fp[0]], np.log1p(fp[1]))
    assert fingerprint("not a smiles") is None and exact_mass("not a smiles") is None
    s = FingerprintSet.compute(["a", "bad", "b"], ["CCO", "not a smiles", "c1ccccc1"])
    assert s.keys == ["a", "b"] and s.failures == ["bad"] and s.mass[1] == pytest.approx(78.04695, abs=1e-4)
    s.write(tmp_path / "fp.parquet")
    r = FingerprintSet.read(tmp_path / "fp.parquet")
    assert r.keys == s.keys and r.failures == ["bad"] and np.array_equal(r.dense(["a", "b"]), s.dense(["a", "b"]))
    grown = ensure_fingerprints(tmp_path / "fp.parquet", ["a", "c", "bad"], ["CCO", "CCN", "not a smiles"], log=lambda m: None)
    assert grown.keys == ["a", "b", "c"] and grown.failures == ["bad"] and FingerprintSet.read(tmp_path / "fp.parquet").keys == ["a", "b", "c"]
    assert torch.equal(grown.tensor(["c"]), torch.from_numpy(densify(*fingerprint("CCN"))[None]))


ONE_PARSE_SMILES = ["CCO", "c1ccccc1", "[13CH3]C(=O)O", "C[C@H](N)C(=O)O", "O=C([O-])c1ccccc1.[Na+]", "[NH4+]", "C1=CC=CN1",
                    "OC1=CC=CC=C1C(=O)O", "[2H]C([2H])([2H])Cl", "CC(=O)Oc1ccccc1C(=O)O", "C[Si](C)(C)OC", "BrC1=CC=C(I)C=C1", "not a smiles",
                    "", "C#N", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "c1ccc2c(c1)[nH]c1ccccc12", "[Fe+2]", "CC(C)(C)c1ccc(O)cc1"]


@pytest.mark.parametrize("smiles", ONE_PARSE_SMILES)
def test_fp_and_mass_parses_once_with_the_same_values(smiles):
    """_fp_and_mass (one parse) gives exactly fingerprint(s) and exact_mass(s), the two parses of before."""
    from ranker.structures import _fp_and_mass
    idx, cnt, mass = _fp_and_mass(smiles)
    fp = fingerprint(smiles)
    if fp is None:
        assert idx is None and cnt is None and mass is None
        return
    assert np.array_equal(idx, fp[0]) and idx.dtype == fp[0].dtype and np.array_equal(cnt, fp[1]) and cnt.dtype == fp[1].dtype
    assert mass == exact_mass(smiles) and isinstance(mass, float)


def test_dense_rows_reordered_repeated_and_empty():
    fps = FingerprintSet(["a", "empty", "b"], np.array([0, 2, 2, 5]), np.array([0, 4095, 2, 100, 200], np.uint16),
                         np.array([1, 65535, 2, 3, 4], np.uint16), np.zeros(3))
    positions = [2, 0, 2, 1]
    want = np.stack([densify(*fps.sparse(i)) for i in positions])
    np.testing.assert_array_equal(fps.dense_rows(positions), want)
    assert fps.dense_rows([]).shape == (0, FP_BITS)
    np.testing.assert_array_equal(fps.dense_rows([1, 1]), np.zeros((2, FP_BITS), np.float32))


@pytest.mark.parametrize("n", [0, 1, 5, 6])
def test_structure_embedding_batches_preserve_values(n):
    from ranker.embed import embed_structures
    model = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None,
                        mixed_precision=False).eval()
    fps = FingerprintSet.compute(["a", "b"], ["CCO", "CCN"])
    keys = ["b", "a", "b", "b", "a", "a"][:n]
    with torch.no_grad():
        batches = [model.encode_structures(fps.tensor(keys[i:i + 2])).numpy() for i in range(0, n, 2)]
    want = np.concatenate(batches) if batches else np.zeros((0, model.spectrum_encoder.d_model), np.float32)
    np.testing.assert_array_equal(embed_structures(model, fps, iter(keys), batch_size=2), want)


# --- negatives -----------------------------------------------------------------------------------------------


def make_pool_table(rows):
    t = pa.table({"molecule_key": [r[0] for r in rows], "smiles": [r[1] for r in rows], "exact_mass": [r[2] for r in rows]})
    return t.take(pa.compute.sort_indices(t, sort_keys=[("exact_mass", "ascending")]))


def test_windows_exclude_self_and_benchmark_and_curriculum():
    pool = PoolArrays(make_pool_table([("SELF", "CCCO", 300.0), ("ISO1", "CC(C)O", 300.0005), ("BENCH", "CCOC", 300.0003), ("ISO2", "COCC", 299.9996),
                                       ("FAR", "CCCCO", 300.6)]))
    w = Windows.build(pool, np.array([300.0]), ["SELF"], {"BENCH"}, ppm=5.0)
    assert len(w) == 1 and set(pool.keys[w.rows_of(0)]) == {"SELF", "ISO1", "BENCH", "ISO2"}
    assert set(pool.keys[w.negatives_of(0)]) == {"ISO1", "ISO2"}  # self and the benchmark key are out of the negatives
    assert w.is_self.sum() == 1
    # dropping rows (no fingerprint) keeps every molecule's window, empty ones included, the last one too
    w3 = Windows.build(pool, np.array([300.0, 300.6, 900.0]), ["SELF", "FAR", "NONE"], {"BENCH"}, ppm=5.0)
    sub = w3.subset(pool.keys[w3.rows] != "ISO1")
    assert sub.sizes().tolist() == [3, 1, 0] and set(pool.keys[sub.rows_of(0)]) == {"SELF", "BENCH", "ISO2"} and sub.flags_of(1)[0].tolist() == [True]
    assert w3.subset(np.zeros(len(w3.rows), bool)).sizes().tolist() == [0, 0, 0]
    c = Curriculum(k=16, final_share=0.1, total_steps=100)
    assert c.start_step == 90 and not c.active(89) and c.active(90) and c.active(99)
    assert c.pending(90) and not c.pending(91) and not Curriculum(k=0, total_steps=100).pending(0)  # early stopping waits for the first hard-negative step
    rng = np.random.default_rng(0)
    picked = c.sample(w, [0], rng)
    assert len(picked) == 2 and set(pool.keys[picked]) == {"ISO1", "ISO2"}  # K respects a small window
    assert set(pool.keys[c.sample(w, [0], rng, pool.keys, {"SELF", "ISO1"})]) == {"ISO2"}  # another batch molecule is never a shared negative
    c2 = Curriculum(k=1, final_share=1.0, total_steps=10)
    assert c2.active(0) and len(c2.sample(w, [0], rng)) == 1
    assert len(Curriculum(k=0).sample(w, [0], rng)) == 0 and not Curriculum(k=0, total_steps=10).active(9)


def test_hard_negatives_split_by_library_membership():
    rows = [("SELF", "CCCCCO", 300.0)] + [(f"LIB{i}", f"C{'C' * i}O", 300.0 + i * 1e-5) for i in range(6)] + [(f"OTH{i}", f"C{'C' * i}N", 300.0 - i * 1e-5) for i in range(6)]
    pool = PoolArrays(make_pool_table(rows))
    library = {"SELF"} | {f"LIB{i}" for i in range(6)}
    w = Windows.build(pool, np.array([300.0]), ["SELF"], set(), ppm=5.0, library_keys=library)
    lib, oth = w.negatives_split(0)
    assert set(pool.keys[lib]) == {f"LIB{i}" for i in range(6)} and set(pool.keys[oth]) == {f"OTH{i}" for i in range(6)}  # self is in neither
    assert w.subset(pool.keys[w.rows] != "LIB0").negatives_split(0)[0].size == 5  # the flags follow a subset
    c = Curriculum(k=4, final_share=1.0, total_steps=1, library_share=0.5)
    assert c.split_counts(6, 6) == (2, 2) and c.split_counts(0, 6) == (0, 4) and c.split_counts(6, 0) == (4, 0)  # each half falls back to the other
    assert c.split_counts(1, 6) == (1, 3) and c.split_counts(6, 1) == (3, 1) and c.split_counts(1, 1) == (1, 1) and c.split_counts(0, 0) == (0, 0)
    assert Curriculum(k=16, library_share=1.0).split_counts(20, 20) == (16, 0) and Curriculum(k=16, library_share=0.0).split_counts(20, 20) == (0, 16)
    rng = np.random.default_rng(0)
    draws = [set(pool.keys[c.sample(w, [0], rng)]) for _ in range(20)]
    assert all(len(d) == 4 and sum(k.startswith("LIB") for k in d) == 2 for d in draws) and len(set(map(frozenset, draws))) > 1  # 2 + 2, varying
    # the batch's own keys leave both halves; a window with no library negatives draws everything from the others
    assert all(k.startswith("OTH") for k in pool.keys[c.sample(w, [0], rng, pool.keys, {f"LIB{i}" for i in range(6)})])
    assert len(c.sample(w, [0], rng, pool.keys, {f"LIB{i}" for i in range(6)} | {f"OTH{i}" for i in range(6)})) == 0
    unflagged = Windows.build(pool, np.array([300.0]), ["SELF"], set(), ppm=5.0)  # no library keys: everything counts as "other"
    assert unflagged.negatives_split(0)[0].size == 0 and len(c.sample(unflagged, [0], rng)) == 4


def test_load_pool_filters_tiers_and_caches(tmp_path):
    t = pa.table({"molecule_key": ["a", "b", "c"], "smiles": ["C", "CC", "CCC"], "exact_mass": [16.0, 30.0, 44.0], "tier": ["A", "B", "A"]})
    pq.write_table(t, tmp_path / "pool.parquet")
    a = load_pool(tmp_path / "pool.parquet", "A", tmp_path, log=lambda m: None)
    assert a.column("molecule_key").to_pylist() == ["a", "c"] and (tmp_path / "pool_A.parquet").exists()
    assert load_pool(tmp_path / "pool.parquet", "A", tmp_path).num_rows == 2  # from the cache
    assert load_pool(tmp_path / "pool.parquet", "AB", tmp_path, log=lambda m: None).num_rows == 3


def tiered_pool(path, rows, row_group_size=None):
    """A pool parquet with a tier column from (key, smiles, mass, tier) rows, sorted by mass as build/pool's is."""
    t = pa.table({"molecule_key": pa.array([r[0] for r in rows], pa.large_string()), "smiles": pa.array([r[1] for r in rows], pa.large_string()),
                  "exact_mass": [r[2] for r in rows], "tier": [r[3] for r in rows]})
    pq.write_table(t.take(pa.compute.sort_indices(t, sort_keys=[("exact_mass", "ascending")])), path, row_group_size=row_group_size)


def test_tier_b_sampler_draws_tier_b_rows_in_the_window(tmp_path):
    """docs/rankers/ranker_tierb_negatives.md: only tier-B rows within the ppm range, up to n per molecule, never a benchmark key
    or a batch key, uniform over the rows that pass, and the same draws under the same seed."""
    m = 300.0
    rows = ([(f"B{i:02d}", "C" * (i + 1), m + (i - 10) * 1e-4, "B") for i in range(20)]  # 20 tier-B rows within 0.001 Da (3.3 ppm)
            + [("BENCHB", "CCO", m + 2e-4, "B"), ("BATCHB", "CCN", m - 2e-4, "B")]  # two tier-B rows that must never be drawn
            + [(f"A{i}", "CC", m + i * 1e-4, "A") for i in range(5)]  # tier-A rows inside the window: never drawn here
            + [("FAR_LO", "C", m * (1 - 6.0 * 1e-6), "B"), ("FAR_HI", "C", m * (1 + 5.0 * 1e-6), "B"), ("EDGE_LO", "C", m * (1 - 5.0 * 1e-6), "B")]  # [lo, hi)
            + [("OTHER", "CCCC", 500.0, "B")])
    tiered_pool(tmp_path / "pool.parquet", rows, row_group_size=7)  # several row groups
    s = TierBSampler.load(tmp_path / "pool.parquet", {"BENCHB", "A0"}, log=lambda msg: None)
    keys = s.keys.to_pylist()
    assert s.n == 26 and not any(k.startswith("A") for k in keys) and (np.diff(s.mass) >= 0).all() and isinstance(s.keys, pa.Array)  # one chunk
    assert keys[int(np.flatnonzero(s.is_benchmark)[0])] == "BENCHB" and s.is_benchmark.sum() == 1
    lo, hi = s.window_bounds([m])
    assert set(keys[lo[0]:hi[0]]) == {f"B{i:02d}" for i in range(20)} | {"BENCHB", "BATCHB", "EDGE_LO"}
    eligible = {f"B{i:02d}" for i in range(20)} | {"EDGE_LO"}
    seen = {}
    for seed in range(400):
        drawn, c = s.sample([m], 8, np.random.default_rng(seed), batch_keys={"BATCHB", "KEY_ELSEWHERE"})
        got = s.keys_at(drawn[0])
        assert len(got) == 8 == len(set(got)) and set(got) <= eligible and c["drawn"] == 8 and c["short"] == 0 and c["windows_without_tier_b"] == 0
        assert all(m * (1 - 5e-6) <= s.mass[r] < m * (1 + 5e-6) for r in drawn[0])
        for k in got:
            seen[k] = seen.get(k, 0) + 1
    expected = 400 * 8 / len(eligible)  # 152 per row; a binomial sd of about 11
    assert set(seen) == eligible and all(abs(v - expected) < 50 for v in seen.values())  # uniform over the rows that pass
    # n larger than the window: every row that passes, once; a window without tier-B rows and n = 0 draw nothing
    drawn, c = s.sample([m, 400.0, 500.0], 30, np.random.default_rng(0), batch_keys={"BATCHB"})
    assert set(s.keys_at(drawn[0])) == eligible and len(drawn[1]) == 0 and s.keys_at(drawn[2]) == ["OTHER"]
    assert c == {"molecules": 3, "drawn": 22, "windows_without_tier_b": 1, "short": 2, "excluded": 2}  # short: 21 of 30 at m, 1 of 30 at 500
    assert s.sample([m], 0, np.random.default_rng(0))[0][0].size == 0
    # deterministic under the seed, different under another
    a = [s.sample([m, 500.0], 4, np.random.default_rng(7), {"BATCHB"})[0] for _ in range(2)]
    assert all(np.array_equal(x, y) for x, y in zip(a[0], a[1]))
    assert any(not np.array_equal(s.sample([m], 4, np.random.default_rng(seed))[0][0], a[0][0]) for seed in range(8, 12))
    pq.write_table(pa.table({"molecule_key": ["x"], "smiles": ["C"], "exact_mass": [16.0]}), tmp_path / "untiered.parquet")
    with pytest.raises(ValueError, match="tier column"):
        TierBSampler.load(tmp_path / "untiered.parquet", log=None)


def test_draw_negatives_hands_a_missing_tier_b_share_back_to_tier_a(tmp_path):
    """With n_tier_b of the K from tier B, the tier-A draw takes the rest; a window with fewer tier-B rows (or none)
    hands the shortfall back; without the sampler the tier-A draw is exactly the old one."""
    lib = [(f"LIB{i}", "C" * (i + 1) + "O", 300.0 + i * 1e-5, "A") for i in range(10)]
    oth = [(f"OTH{i}", "C" * (i + 1) + "N", 300.0 - i * 1e-5, "A") for i in range(10)]
    selfs = [("SELF1", "CCCCCO", 300.0, "A"), ("SELF2", "CCCCCN", 600.0, "A"), ("SELF3", "CCCCCC", 900.0, "A")]
    lib2 = [(f"LIB2_{i}", "C" * (i + 1) + "S", 600.0 + i * 1e-5, "A") for i in range(10)]
    tier_b = [(f"B{i}", "C" * (i + 2), 300.0 + (i - 5) * 1e-5, "B") for i in range(10)] + [("B600", "CCCC", 600.0 + 1e-4, "B")]  # 10 at 300, 1 at 600, 0 at 900
    lib3 = [(f"LIB3_{i}", "C" * (i + 1) + "Cl", 900.0 + i * 1e-5, "A") for i in range(10)]
    tiered_pool(tmp_path / "pool.parquet", lib + oth + selfs + lib2 + tier_b + lib3)
    pool = PoolArrays(load_pool(tmp_path / "pool.parquet", "A", tmp_path, log=lambda msg: None))
    library = {k for k, *_ in lib + lib2 + lib3} | {"SELF1", "SELF2", "SELF3"}
    w = Windows.build(pool, np.array([300.0, 600.0, 900.0]), ["SELF1", "SELF2", "SELF3"], set(), ppm=5.0, library_keys=library)
    s = TierBSampler.load(tmp_path / "pool.parquet", set(), log=None)
    c = Curriculum(k=8, final_share=1.0, total_steps=1, library_share=0.5)
    a_rows, b_rows, counts = draw_negatives(c, w, [0, 1, 2], np.random.default_rng(0), pool.keys, {"SELF1", "SELF2", "SELF3"}, s, [300.0, 600.0, 900.0], 4)
    a_keys, b_keys = list(pool.keys[a_rows]), s.keys_at(b_rows)
    assert sum(k.startswith("B") and k != "B600" for k in b_keys) == 4 and "B600" in b_keys and len(b_keys) == 5  # 4 at 300 Da, the only one at 600
    assert sum(k.startswith(("LIB", "OTH")) and not k.startswith(("LIB2", "LIB3")) for k in a_keys) == 4  # 8 - 4 from tier A at 300 Da
    assert sum(k.startswith("LIB2") for k in a_keys) == 7 and sum(k.startswith("LIB3") for k in a_keys) == 8  # 8 - 1 and the whole K handed back
    assert counts == {"molecules": 3, "drawn": 5, "windows_without_tier_b": 1, "short": 1, "excluded": 0}  # short: 1 of 4 at 600 Da
    # the library/other split applies to the tier-A remainder: 2 + 2 at 300 Da
    assert sum(k.startswith("LIB") and not k.startswith(("LIB2", "LIB3")) for k in a_keys) == 2
    # without a sampler (or with n_tier_b 0): the old draw, row for row under the same seed
    old = c.sample(w, [0, 1, 2], np.random.default_rng(3), pool.keys, {"SELF1"})
    for args in ((None, None, 0), (s, [300.0, 600.0, 900.0], 0)):
        new_a, new_b, cnt = draw_negatives(c, w, [0, 1, 2], np.random.default_rng(3), pool.keys, {"SELF1"}, *args)
        assert np.array_equal(old, new_a) and new_b.size == 0 and cnt is None
    assert c.split_counts(10, 10, 4) == (2, 2) and c.split_counts(10, 10) == (4, 4) and len(c.sample(w, [0], np.random.default_rng(0), ks=[0])) == 0


def test_tier_b_fingerprints_match_the_cached_sets_and_count_hits(tmp_path):
    smiles = ["C" * n + "O" for n in range(1, 70)] + ["not a smiles"]
    rows = [(f"K{i:03d}", s, 100.0 + i, "B") for i, s in enumerate(smiles)]
    tiered_pool(tmp_path / "pool.parquet", rows)
    s = TierBSampler.load(tmp_path / "pool.parquet", log=None)
    ref = FingerprintSet.compute([r[0] for r in rows], smiles)
    fps = TierBFingerprints(s, processes=1)
    first = fps.features(np.arange(5))
    assert torch.equal(first, ref.tensor([f"K{i:03d}" for i in range(5)]))
    out = fps.features(np.arange(3, 70))  # 3 and 4 from the cache, the unparseable row left out
    assert out.shape == (66, FP_BITS) and torch.equal(out, ref.tensor([f"K{i:03d}" for i in range(3, 69)]))
    c = fps.reset_counts()
    assert (c["rows"], c["hits"], c["computed"], c["failures"], c["cache_size"]) == (72, 2, 70, 1, 70) and c["hit_rate"] == pytest.approx(2 / 72)
    assert fps.reset_counts()["rows"] == 0
    pooled = TierBFingerprints(s, processes=2)  # the spawned workers give the same vectors
    try:
        assert torch.equal(pooled.features(np.arange(70)), torch.cat([first[:3], out]))
    finally:
        pooled.close()


# --- loss ----------------------------------------------------------------------------------------------------


def test_info_nce_hand_computed():
    spec = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), dim=-1)
    struct = torch.nn.functional.normalize(torch.tensor([[1.0, 0.1], [0.1, 1.0], [1.0, 0.9]]), dim=-1)
    tau = 0.5
    logits = (spec @ struct.T / tau).numpy()
    expected = 0.0
    for i in range(3):
        row, col = logits[i], logits[:, i]
        expected += 0.5 * ((math.log(np.exp(row).sum()) - row[i]) + (math.log(np.exp(col).sum()) - col[i]))
    expected /= 3
    assert info_nce(spec, struct, tau).item() == pytest.approx(expected, rel=1e-5)
    neg = torch.nn.functional.normalize(torch.tensor([[0.0, 1.0], [-1.0, 0.0]]), dim=-1)
    nl = (spec @ neg.T / tau).numpy()
    expected_neg = 0.0
    for i in range(3):
        row = np.concatenate([logits[i], nl[i]])
        col = logits[:, i]
        expected_neg += 0.5 * ((math.log(np.exp(row).sum()) - row[i]) + (math.log(np.exp(col).sum()) - col[i]))
    expected_neg /= 3
    assert info_nce(spec, struct, tau, neg).item() == pytest.approx(expected_neg, rel=1e-5)
    assert info_nce(spec, struct, tau, neg).item() > info_nce(spec, struct, tau).item()
    t = Temperature(0.05, learn=False)
    assert t.value == pytest.approx(0.05) and not t.log_t.requires_grad and Temperature(0.05, learn=True).log_t.requires_grad


# --- model ---------------------------------------------------------------------------------------------------


def test_backbone_shapes_and_step0_equivalence():
    bb = tiny_backbone().eval()
    batch = random_batch()
    with torch.no_grad():
        ref = torch.nn.functional.normalize(bb(batch.spec)[:, 0], dim=-1)
        assert bb(batch.spec).shape == (4, 13, 32)
        # the Fourier extension's zero columns and the additive condition path leave the output unchanged at step 0
        enc = SpectrumEncoder(bb, (2000.0, 4000.0), "additive").eval()
        out = enc(batch)
        assert out.shape == (4, 32) and torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)
        assert torch.equal(out, ref)
        assert enc.fourier_ext.proj.weight.abs().sum() == 0 and all(t.weight.abs().sum() == 0 for t in enc.tokens.tables())
        assert [1 / b for b in enc.fourier_ext.b[0].tolist()] == pytest.approx([2000.0, 4000.0], rel=1e-6)
        # the condition tokens are inserted after the precursor: at step 0 every condition gives the same output
        tok = SpectrumEncoder(bb, (2000.0, 4000.0), "tokens").eval()
        out_tok = tok(batch)
        other = D.Batch(batch.spec, torch.full_like(batch.adduct, D.UNKNOWN_ID["adduct"]), torch.full_like(batch.instrument, D.UNKNOWN_ID["instrument"]),
                        torch.from_numpy(np.stack([D.energy_multihot(None)] * 4).astype(np.float32)))
        assert out_tok.shape == (4, 32) and torch.allclose(out_tok.norm(dim=-1), torch.ones(4), atol=1e-5) and torch.equal(tok(other), out_tok)
        # once a table is non-zero the conditions matter, through the token
        tok.tokens.adduct.weight.data.normal_()
        assert not torch.equal(tok(other), tok(batch))
        # the instrument token is off by default (two tokens, no table); the flag brings it back as a third token
        assert tok.n_tokens == 2 and tok.tokens.instrument is None and not tok.tokens.use_instrument
        with_inst = SpectrumEncoder(bb, (2000.0, 4000.0), "tokens", use_instrument_token=True).eval()
        assert with_inst.n_tokens == 3 and with_inst.tokens.instrument.weight.shape == (D.VOCAB_SIZES["instrument"], 32)
        assert with_inst.tokens(batch.adduct, batch.instrument, batch.energy).shape == (4, 3, 32) and tok.tokens(batch.adduct, batch.instrument, batch.energy).shape == (4, 2, 32)
        with_inst.tokens.instrument.weight.data.normal_()
        changed = D.Batch(batch.spec, batch.adduct, (batch.instrument + 1) % D.VOCAB_SIZES["instrument"], batch.energy)
        assert not torch.equal(with_inst(changed), with_inst(batch))  # the instrument matters only through its token
        tok.tokens.adduct.weight.data.zero_()
        assert torch.equal(tok(changed), tok(batch))
        # the Fourier extension's columns, once non-zero, change the output through the m/z path
        enc.fourier_ext.proj.weight.data.normal_()
        assert not torch.equal(enc(batch), ref)
    assert parameter_count(bb) == sum(p.numel() for n, p in bb.named_parameters() if n != "fourier_enc.Fourier frequencies")


def test_additive_conditioning_is_the_default_and_carries_every_condition(tmp_path):
    """The default condition mode adds the condition vectors into the precursor row: exact at step 0, the backbone's own
    sequence length, and the adduct, energy, instrument flag, energy dropout and tokens-unknown control all act."""
    from ranker.model import DEFAULT_CONDITION_MODE, PairModel
    bb = tiny_backbone().eval()
    batch = random_batch()
    assert DEFAULT_CONDITION_MODE == "additive" and SpectrumEncoder(bb).condition_mode == "additive" and Config().condition_mode == "additive"
    assert make_config("E4").condition_mode == "additive" and make_config("E0", smoke=True).condition_mode == "additive"
    model = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None, mixed_precision=False)
    assert model.spectrum_encoder.condition_mode == "additive"
    # the transformer sees the backbone's own rows (13: precursor + 12 peaks) in additive mode; the token mode inserts the two token rows
    seen = []
    hook = bb.transformer_encoder.register_forward_hook(lambda m, args, out: seen.append(tuple(args[0].shape)))
    with torch.no_grad():
        ref = torch.nn.functional.normalize(bb(batch.spec)[:, 0], dim=-1)
        enc = SpectrumEncoder(bb).eval()
        assert torch.equal(enc(batch), ref)  # exact at step 0, with the default two tokens and the Fourier extension
        SpectrumEncoder(bb, (2000.0, 4000.0), "tokens").eval()(batch)
        assert seen == [(4, 13, 32), (4, 13, 32), (4, 15, 32)]
        hook.remove()
        unknown_all = D.Batch(batch.spec, torch.full_like(batch.adduct, D.UNKNOWN_ID["adduct"]), torch.full_like(batch.instrument, D.UNKNOWN_ID["instrument"]),
                              torch.from_numpy(np.stack([D.energy_multihot(None)] * 4).astype(np.float32)))
        assert torch.equal(enc(unknown_all), ref)
        # the adduct enters through its table; the energy through its (every row has a known energy), so the tokens-unknown control changes
        # every row once the energy table is non-zero and nothing before
        assert torch.equal(enc(batch.tokens_unknown()), enc(batch))
        enc.tokens.adduct.weight.data.normal_()
        assert not torch.equal(enc(batch), enc(unknown_all)) and torch.equal(enc(batch.tokens_unknown()), enc(batch))
        enc.tokens.energy.weight.data.normal_()
        assert not torch.allclose(enc(batch.tokens_unknown()), enc(batch)) and torch.equal(enc(batch.tokens_unknown(energy=False)), enc(batch))
        # the energy dropout (data.drop_conditions at p_energy 1) and the scoring control are the same batch, so the same output
        a, i, e = D.drop_conditions(batch.adduct.numpy(), batch.instrument.numpy(), batch.energy.numpy(), 0.0, np.random.default_rng(0), p_energy=1.0)
        dropped = D.Batch(batch.spec, torch.from_numpy(a), torch.from_numpy(i), torch.from_numpy(e.astype(np.float32)))
        assert torch.equal(enc(dropped), enc(batch.tokens_unknown(instrument=False)))
        # the instrument matters only with the flag, and only through its table
        changed = D.Batch(batch.spec, batch.adduct, (batch.instrument + 1) % D.VOCAB_SIZES["instrument"], batch.energy)
        assert torch.equal(enc(changed), enc(batch)) and enc.tokens.instrument is None
        with_inst = SpectrumEncoder(bb, use_instrument_token=True).eval()
        assert with_inst.condition_mode == "additive" and with_inst.n_tokens == 3 and torch.equal(with_inst(batch), ref)
        with_inst.tokens.instrument.weight.data.normal_()
        assert not torch.equal(with_inst(changed), with_inst(batch)) and not torch.equal(with_inst(batch.tokens_unknown()), with_inst(batch))
    # the mode round-trips through a checkpoint
    model.save(tmp_path / "m.pt", {"mixed_precision": False})
    loaded, rec = PairModel.load(tmp_path / "m.pt")
    assert rec["condition_mode"] == "additive" and loaded.spectrum_encoder.condition_mode == "additive"
    with torch.no_grad():
        assert torch.equal(loaded.encode_spectra(batch), model.eval().encode_spectra(batch))


def bf16_cosines(encoder, batch):
    """(fp32 output, cosine per row between the CPU bf16-autocast output and the fp32 one)."""
    with torch.no_grad():
        ref = encoder(batch)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = encoder(batch)
    assert out.dtype == torch.float32
    return ref, (out * ref).sum(-1)


def test_bf16_autocast_keeps_the_mz_front_end_in_float32():
    """bfloat16 cannot resolve 2π·m/z (about 1.3 Da steps at 500 Da), so the Fourier encoding, ff_fourier and ff_peak
    run in float32 inside autocast; only the transformer follows it. The stand-in uses DreaMS's own Fourier layout."""
    torch.manual_seed(0)
    bb = DreamsBackbone(backbone_args(TINY_LIN)).eval()
    batch = random_batch(8, 40)
    mz = batch.spec[..., [0]][batch.spec[..., 0] > 0]
    with torch.no_grad():
        raw32 = bb.fourier_enc(mz)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw16 = bb.fourier_enc(mz)  # the raw Fourier features under autocast: noise
            x, sums = bb.front_end(batch.spec)  # the front end inside autocast: float32 regardless
            assert x.dtype == torch.float32 and sums.dtype == torch.float32
    assert raw16.dtype == torch.bfloat16 and torch.nn.functional.cosine_similarity(raw32, raw16.float(), dim=-1).mean() < 0.5
    for mode in ("tokens", "additive"):
        ref, cos = bf16_cosines(SpectrumEncoder(bb, (2000.0, 4000.0), mode).eval(), batch)
        assert cos.min() > 0.99, (mode, cos)
    # the transformer does run under autocast: its linear layers see the surrounding dtype
    seen = []
    h = bb.transformer_encoder.ffs[0].in_proj.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        SpectrumEncoder(bb, (2000.0, 4000.0), "tokens").eval()(batch)
    h.remove()
    assert seen == [torch.bfloat16]


@pytest.mark.skipif(not (Path(DREAMS_CHECKPOINT).exists() and Path(LIBRARY).exists()), reason="needs the DreaMS checkpoint and the cleaned library")
def test_bf16_autocast_matches_fp32_on_the_real_checkpoint():
    bb, _ = pretrained_backbone(DREAMS_CHECKPOINT)
    bb.eval()
    t = pa.Table.from_batches([next(pq.ParquetFile(LIBRARY).iter_batches(batch_size=32, columns=D.LIBRARY_COLUMNS))])
    keys = t.column("molecule_key").to_pylist()
    store = D.SpectrumStore.from_arrow(t, {k: i for i, k in enumerate(dict.fromkeys(keys))})
    batch = store.batch(np.arange(store.n))
    ref, cos = bf16_cosines(SpectrumEncoder(bb, (2000.0, 4000.0), "tokens").eval(), batch)
    assert ref.shape == (32, 1024) and cos.mean() > 0.99 and cos.min() > 0.99, cos


def test_freezing_regimes():
    bb = tiny_backbone()
    enc = SpectrumEncoder(bb, (2000.0, 4000.0), "tokens")
    c = apply_regime(enc, "frozen")
    assert c["backbone_trainable"] == 0 and all(not p.requires_grad for p in bb.parameters())
    assert all(p.requires_grad for p in enc.tokens.parameters()) and enc.fourier_ext.proj.weight.requires_grad and not enc.fourier_ext.b.requires_grad
    c = apply_regime(enc, "lower_frozen")
    te = bb.transformer_encoder
    assert not any(p.requires_grad for p in list(bb.ff_fourier.parameters()) + list(bb.ff_peak.parameters()) + list(te.atts[0].parameters()) + list(te.ffs[0].parameters()))
    assert all(p.requires_grad for p in list(te.atts[1].parameters()) + list(te.ffs[1].parameters()) + list(te.scales[-1].parameters()))
    assert not any(p.requires_grad for p in list(te.scales[0].parameters()) + list(te.scales[1].parameters()))
    assert 0 < c["backbone_trainable"] < c["backbone_total"]
    c = apply_regime(enc, "all")
    assert c["backbone_trainable"] == parameter_count(bb) - bb.fourier_enc.b.numel() and not bb.fourier_enc.b.requires_grad
    with pytest.raises(ValueError):
        apply_regime(enc, "nope")
    with pytest.raises(NotImplementedError):
        make_structure_encoder("graph")


# --- a synthetic library, pool and benchmark ------------------------------------------------------------------

SMILES = ["C" * n + "O" for n in range(3, 23)] + ["C" * n + "N" for n in range(3, 23)] + ["C" * n + "C(=O)O" for n in range(2, 12)]  # 50 molecules


def isomer(smiles: str) -> str:
    """A constitutional isomer of a synthetic molecule (a methyl branch), so every pool window holds a negative."""
    if smiles.endswith("C(=O)O"):
        n = len(smiles) - len("C(=O)O")
        return "CC(C)" + "C" * (n - 3) + "C(=O)O" if n >= 3 else "CC(=O)OC"  # n == 2: methyl acetate for propanoic acid
    tail = smiles[-1]
    n = len(smiles) - 1
    return "CC(" + tail + ")" + "C" * (n - 2)


def synthetic_library(path, keys, smiles, n_spectra=3, seed=0, enveda180=(), polarity_of=None):
    """A library of `n_spectra` random spectra per molecule; the molecules in `enveda180` get ingest_lib "enveda-180". The
    adducts cycle over both polarities, except for the keys of `polarity_of` ({key: "positive" | "negative"}), whose
    spectra all carry adducts of that polarity."""
    rng = np.random.default_rng(seed)
    rows = {c: [] for c in ["ingest_lib", "normalized_smiles", "molecule_key", "observation_key", "adduct", "instrument_class", "collision_energy_ev",
                            "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ionization_mode"]}
    for k, s in zip(keys, smiles):
        mass = exact_mass(s)
        for j in range(n_spectra):
            adduct = ["[M+H]+", "[M+Na]+", "[M-H]-"][j % 3]
            if polarity_of and k in polarity_of:
                adduct = (["[M+H]+", "[M+Na]+", "[M+NH4]+"] if polarity_of[k] == "positive" else ["[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-"])[j % 3]
            n = int(rng.integers(3, 20))
            mz = np.sort(rng.uniform(50, mass, n))
            it = rng.uniform(0.01, 1.0, n)
            it /= it.max()
            rows["ingest_lib"].append("enveda-180" if k in enveda180 else "synthetic"); rows["normalized_smiles"].append(s); rows["molecule_key"].append(k)
            rows["observation_key"].append(f"{k}_{j}")
            rows["adduct"].append(adduct); rows["instrument_class"].append(["timsTOF", "Orbitrap", "unknown"][j % 3])
            rows["collision_energy_ev"].append([20.0, 40.0] if j % 2 else None); rows["precursor_mz"].append(precursor_mz(mass, adduct))
            rows["ms2_mzs"].append(mz.tolist()); rows["ms2_normalized_intensities"].append(it.tolist()); rows["ionization_mode"].append("positive" if adduct.endswith("+") else "negative")
    t = pa.table(rows)
    t = t.set_column(t.schema.get_field_index("collision_energy_ev"), "collision_energy_ev", pa.array(rows["collision_energy_ev"], pa.list_(pa.float64())))
    pq.write_table(t, path, row_group_size=37)


def synthetic_pool(path, keys, smiles, extra):
    rows = [(k, s, exact_mass(s), "A") for k, s in zip(keys, smiles)] + [(k, s, exact_mass(s), tier) for k, s, tier in extra]
    t = pa.table({"molecule_key": [r[0] for r in rows], "smiles": [r[1] for r in rows], "exact_mass": [r[2] for r in rows], "tier": [r[3] for r in rows]})
    pq.write_table(t.take(pa.compute.sort_indices(t, sort_keys=[("exact_mass", "ascending")])), path)


E180_KEYS = {f"KEY{i:03d}" for i in range(30, 38)} | {"KEY001", "KEY014"}  # ten enveda-180-only molecules, two of them in the hash-chosen validation set


@pytest.fixture
def synthetic(tmp_path):
    keys = [f"KEY{i:03d}" for i in range(len(SMILES))]
    synthetic_library(tmp_path / "combined.parquet", keys, SMILES, enveda180=E180_KEYS)
    extra = [(f"ISO{i:03d}", isomer(s), "A") for i, s in enumerate(SMILES)] + [("ISO_B2", "CC(C)CO", "B"), ("BENCH_X", "CCCCCO", "A"), ("DECOY", "c1ccccc1", "A")]
    synthetic_pool(tmp_path / "pool.parquet", keys, SMILES, extra)
    (tmp_path / "exclude.txt").write_text("BENCH_X\nKEY049\n")
    return tmp_path, keys


def smoke_config(tmp_path, preset="E2", **overrides):
    values = {"backbone_init": "scratch", "backbone_args_override": TINY, "n_train_molecules": 40, "n_val_molecules": 8, "epochs": 1, "batch_size": 8, "device": "cpu",
              "processes": 1, "max_steps_per_epoch": 1, "log_every": 1, "library": str(tmp_path / "combined.parquet"), "pool": str(tmp_path / "pool.parquet"),
              "exclude_keys": str(tmp_path / "exclude.txt"), "fingerprints_dir": str(tmp_path / "fp"), "checkpoints_dir": str(tmp_path / "ckpt"),
              "results_dir": str(tmp_path / "results"), "pool_cache_dir": str(tmp_path), "dreams_checkpoint": "/nonexistent.ckpt", "curriculum_final_share": 1.0}
    values.update(overrides)
    return make_config(preset, smoke=True, **values)


def test_train_smoke_one_step_writes_record(synthetic):
    tmp_path, keys = synthetic
    cfg = smoke_config(tmp_path, "E2", synthetic_cap=0.1)
    assert cfg.smoke and cfg.hard_negatives and cfg.regime == "all" and cfg.name() == "E2_smoke"
    record = train(cfg, log=lambda m: None)
    assert record["data"]["train_molecules"] == 40 and record["data"]["val_molecules"] == 8 and record["data"]["spectra"] == 48 * 3
    assert len(record["epochs"]) == 1 and record["epochs"][0]["steps"] == 1 and record["epochs"][0]["negatives_used"] > 0
    val = record["epochs"][0]["val"]
    assert record["epochs"][0]["loss"] > 0 and 0.0 <= val["mrr@25"] <= 1.0 and val["n"] == 8
    written = json.loads((tmp_path / "results" / "E2_smoke.json").read_text())
    assert written["best"]["epoch"] == 1 and written["config"]["preset"] == "E2" and (tmp_path / "ckpt" / "E2_smoke" / "best.pt").exists()
    # the enveda-180 molecules are counted, capped per epoch, and validated as their own group; selection follows the rest
    d = record["data"]
    n_syn, n_rest = d["enveda180_train_molecules"], 40 - d["enveda180_train_molecules"]
    assert n_syn + d["enveda180_val_molecules"] == len(E180_KEYS) and d["enveda180_train_spectra"] == 3 * n_syn and d["train_spectra"] == 120
    assert d["epoch_enveda180_molecules"] == min(n_syn, math.floor(0.1 / 0.9 * n_rest)) < n_syn and d["epoch_molecules"] == n_rest + d["epoch_enveda180_molecules"]
    assert val["groups"]["rest"]["n"] + val["groups"]["enveda180"]["n"] == 8 and val["groups"]["enveda180"]["n"] == d["enveda180_val_molecules"] > 0
    assert written["best"]["selection"] == "rest" and written["best"]["mrr@25"] == val["groups"]["rest"]["mrr@25"]
    assert val["mrr@25"] == pytest.approx((val["groups"]["rest"]["mrr@25"] * val["groups"]["rest"]["n"] + val["groups"]["enveda180"]["mrr@25"] * val["groups"]["enveda180"]["n"]) / 8)
    # the benchmark keys (KEY049 is a library molecule, BENCH_X a pool row) never train, validate or serve as negatives
    from ranker.train import Data
    data = Data(cfg, lambda m: None)
    assert "KEY049" in keys and not {"KEY049", "BENCH_X"} & set(data.molecules) and "KEY049" not in {data.molecules[m] for m in data.store.molecule}
    negatives = {data.pool.keys[r] for i in range(data.n_train) for r in data.windows.negatives_of(i)}
    assert negatives and not {"KEY049", "BENCH_X"} & negatives and "BENCH_X" in set(data.pool.keys[data.windows.rows])  # in a window, never a negative
    assert {data.molecules[i] for i in np.flatnonzero(data.synthetic)} == E180_KEYS - {"KEY049"} or "KEY049" not in E180_KEYS
    # E0 on the same data: frozen regime, no negatives, no warm-up
    rec0 = train(smoke_config(tmp_path, "E0", run_name="e0"), log=lambda m: None)
    assert rec0["regime_counts"]["backbone_trainable"] == 0 and rec0["epochs"][0]["negatives_used"] == 0 and "regime_counts_after_warmup" not in rec0


def tier_b_isomer(smiles: str) -> str:
    """Another constitutional isomer of a synthetic molecule, unlike `isomer`'s: a methyl ether, an N-methyl amine or
    an ethyl ester, so every window also holds a tier-B row."""
    if smiles.endswith("C(=O)O"):
        n = len(smiles) - len("C(=O)O")
        return "C" * (n - 2) + "C(=O)OCC"
    return "C" + smiles[-1] + "C" * (len(smiles) - 2)


def test_tier_b_negatives_config_and_one_training_step(synthetic):
    """negative_pool_tiers "AB" with negative_tier_b_share 0.5: the fields round-trip through the record, a training
    step draws tier-B rows (each window here holds one, so the rest of the K goes back to tier A) and records the
    counts; the default path's record has no tier-B entry; inconsistent settings raise before anything loads."""
    from ranker.train import Data, parse_overrides
    tmp_path, keys = synthetic
    extra = ([(f"ISO{i:03d}", isomer(s), "A") for i, s in enumerate(SMILES)] + [(f"TB{i:03d}", tier_b_isomer(s), "B") for i, s in enumerate(SMILES)]
             + [("BENCH_X", "CCCCCO", "A"), ("BENCH_B", "CC(C)CCO", "B")])
    assert all(abs(exact_mass(tier_b_isomer(s)) - exact_mass(s)) < 1e-9 and tier_b_isomer(s) != isomer(s) for s in SMILES)
    synthetic_pool(tmp_path / "pool.parquet", keys, SMILES, extra)
    (tmp_path / "exclude.txt").write_text("BENCH_X\nKEY049\nBENCH_B\n")
    cfg = smoke_config(tmp_path, "E2", run_name="tierb", negative_pool_tiers="AB", negative_tier_b_share=0.5, negative_tier_b_processes=1)
    assert cfg.tier_b_negatives() == 8 and Config(**asdict(cfg)) == cfg
    assert parse_overrides(["negative_pool_tiers=AB", "negative_tier_b_share=0.5", "negative_tier_b_processes=4"]) == {
        "negative_pool_tiers": "AB", "negative_tier_b_share": 0.5, "negative_tier_b_processes": 4}
    record = train(cfg, log=lambda m: None)
    assert record["config"]["negative_pool_tiers"] == "AB" and record["config"]["negative_tier_b_share"] == 0.5
    written = json.loads((tmp_path / "results" / "tierb.json").read_text())
    assert written["config"]["negative_pool_tiers"] == "AB" and written["negatives"] == record["negatives"]
    d = record["data"]["tier_b"]
    assert (d["rows"], d["benchmark_rows"], d["library_rows"], d["train_windows_without_tier_b"]) == (51, 1, 0, 0)
    e = record["epochs"][0]
    t = e["tier_b"]
    assert (t["molecules"], t["drawn"], t["windows_without_tier_b"], t["short"], t["k"]) == (8, 8, 0, 8, 16)  # one tier-B row per window, 7 back to tier A
    assert t["negatives_tier_b"] == 8 and t["negatives_tier_a"] > 0 and e["negatives_used"] == t["negatives_tier_a"] + t["negatives_tier_b"]
    assert t["share_of_k"] == pytest.approx(8 / (16 * 8)) and t["curriculum_steps"] == 1 and t["curriculum_step_s"] > 0
    assert (t["fingerprints"]["rows"], t["fingerprints"]["hits"], t["fingerprints"]["computed"], t["fingerprints"]["failures"]) == (8, 0, 8, 0)
    n = record["negatives"]
    assert n["path"] == "on_the_fly" and n["tier_b_per_positive"] == 8 and n["tier_a_per_positive"] == 8 and n["drawn"] == 8 and n["share_of_k"] == pytest.approx(1 / 16)
    assert n["fingerprints"]["computed"] == 8 and n["curriculum_steps"] == 1
    data = Data(cfg, lambda m: None)
    assert data.tier_b.keys_at(np.flatnonzero(data.tier_b.is_benchmark)) == ["BENCH_B"]
    # the default path: no tier-B sampler, no tier-B entry in the record
    rec0 = train(smoke_config(tmp_path, "E2", run_name="tiera"), log=lambda m: None)
    assert "negatives" not in rec0 and "tier_b" not in rec0["epochs"][0] and "tier_b" not in rec0["data"] and rec0["epochs"][0]["negatives_used"] > 0
    assert Data(smoke_config(tmp_path, "E2"), lambda m: None).tier_b is None
    for bad in ({"negative_pool_tiers": "AB"}, {"negative_tier_b_share": 0.5}, {"negative_pool_tiers": "B", "negative_tier_b_share": 0.5},
                {"negative_pool_tiers": "AB", "negative_tier_b_share": 1.5}):
        with pytest.raises(ValueError):
            train(smoke_config(tmp_path, "E2", run_name="bad", **bad), log=lambda m: None)
    with pytest.raises(ValueError, match="curriculum"):
        train(smoke_config(tmp_path, "E1", run_name="bad", negative_pool_tiers="AB", negative_tier_b_share=0.5), log=lambda m: None)


def test_sampler_caps_synthetic_molecules():
    rows = [np.array([i]) for i in range(100)]
    synthetic = np.arange(100) >= 20  # 80 synthetic, 20 rest
    s = D.MoleculeSampler(rows, 8, np.random.default_rng(0), synthetic=synthetic, synthetic_cap=0.3)
    assert s.n_synthetic_kept == math.floor(0.3 / 0.7 * 20) == 8 and s.n_epoch == 28 and s.batches_per_epoch() == 4
    seen = []
    for _ in range(3):
        mols = np.concatenate([m for m, _ in s.epoch()])
        assert len(mols) == 28 and len(set(mols.tolist())) == 28 and set(mols[mols < 20].tolist()) == set(range(20))  # every rest molecule once
        syn = sorted(mols[mols >= 20].tolist())
        assert len(syn) == 8 and all(synthetic[m] for m in syn)
        seen.append(tuple(syn))
    assert len(set(seen)) > 1  # a fresh subset each epoch
    assert D.MoleculeSampler(rows, 8, np.random.default_rng(0), synthetic=synthetic, synthetic_cap=1.0).n_epoch == 100  # no cap
    assert D.MoleculeSampler(rows, 8, np.random.default_rng(0), synthetic=np.ones(100, bool), synthetic_cap=0.3).n_epoch == 100  # nothing to balance against
    assert D.MoleculeSampler(rows, 8, np.random.default_rng(0)).n_epoch == 100
    from ranker.train import selection_metric
    assert selection_metric({"mrr@25": 0.5, "groups": {"rest": {"n": 3, "mrr@25": 0.2}, "enveda180": {"n": 5, "mrr@25": 0.7}}}) == (0.2, "rest")
    assert selection_metric({"mrr@25": 0.5, "groups": {"rest": {"n": 0, "mrr@25": 0.0}, "enveda180": {"n": 8, "mrr@25": 0.5}}}) == (0.5, "overall")


def test_batch_modes_cut_near_isobar_batches():
    n, b = 1000, 32
    rng = np.random.default_rng(0)
    masses = rng.uniform(150, 1200, n)
    rows = [np.array([i]) for i in range(n)]
    synthetic = rng.random(n) < 0.5
    spreads = {}
    for mode in D.MoleculeSampler.MODES:
        s = D.MoleculeSampler(rows, b, np.random.default_rng(1), masses, synthetic, 0.3, mode)
        for _ in range(2):
            batches = [m for m, _ in s.epoch()]
            mols = np.concatenate(batches)
            assert len(batches) == s.batches_per_epoch() and len(mols) == s.n_epoch and len(set(mols.tolist())) == s.n_epoch  # every molecule once
            assert all(len(m) > 0 and len(m) <= b for m in batches)
            spreads[mode] = np.median([np.ptp(masses[m]) for m in batches if len(m) == b])
    assert spreads["mass"] < spreads["random"] / 20 and spreads["mass"] < spreads["mixed"] < spreads["random"]  # a few Da against hundreds
    # mass mode: every full batch but the one that wraps is contiguous in mass order; the offset changes between epochs
    s = D.MoleculeSampler(rows, b, np.random.default_rng(2), masses, batch_mode="mass")
    order = np.argsort(masses)
    pos = np.empty(n, int)
    pos[order] = np.arange(n)
    firsts = set()
    for _ in range(4):
        batches = [m for m, _ in s.epoch()]
        wrapped = [m for m in batches if np.ptp(pos[m]) > b]
        assert len(wrapped) == 1 and all(np.ptp(pos[m]) == len(m) - 1 for m in batches if m is not wrapped[0])
        firsts.add(int(pos[batches[0][0]]) % b if len(batches[0]) == b else -1)
    assert len(firsts) > 1
    with pytest.raises(ValueError):
        D.MoleculeSampler(rows, b, rng, batch_mode="mass")  # needs masses
    with pytest.raises(ValueError):
        D.MoleculeSampler(rows, b, rng, masses, batch_mode="sorted")


POLARITY_OF = {**{f"KEY{i:03d}": "positive" for i in range(20)}, **{f"KEY{i:03d}": "negative" for i in range(20, 25)}}  # 20 positive-only, 5 negative-only, 25 both


@pytest.fixture
def synthetic_polarity(tmp_path):
    """The synthetic library with positive-only and negative-only molecules (POLARITY_OF), the same pool and exclusions."""
    keys = [f"KEY{i:03d}" for i in range(len(SMILES))]
    synthetic_library(tmp_path / "combined.parquet", keys, SMILES, enveda180=E180_KEYS, polarity_of=POLARITY_OF)
    extra = [(f"ISO{i:03d}", isomer(s), "A") for i, s in enumerate(SMILES)] + [("BENCH_X", "CCCCCO", "A")]
    synthetic_pool(tmp_path / "pool.parquet", keys, SMILES, extra)
    (tmp_path / "exclude.txt").write_text("BENCH_X\nKEY049\n")
    return tmp_path, keys


def test_match_polarity_molecules_subsamples_the_positive_only_ones(synthetic_polarity):
    """E6: with N training molecules that have a negative-mode spectrum, B with both polarities and P positive-only, a
    seeded random N - B of the positive-only ones stay and the rest leave training; every other preset is untouched."""
    from ranker.train import PRESETS, Data, match_polarity_molecules
    # the function on a hand-made polarity table: N = 4 (2 both, 2 negative-only), P = 5, so 2 positive-only stay, in the original order
    pol = {"n1": (True, False), "n2": (True, False), "b1": (True, True), "b2": (True, True), **{f"p{i}": (False, True) for i in range(5)}, "x": (False, False)}
    keys = ["p0", "n1", "b1", "p1", "x", "p2", "n2", "b2", "p3", "p4"]
    kept, c = match_polarity_molecules(keys, pol, {"p0", "p1", "n1"}, seed=0)
    assert (c["negative_molecules"], c["both_molecules"], c["positive_only_molecules"], c["positive_only_kept"], c["positive_only_dropped"]) == (4, 2, 5, 2, 3)
    assert c["no_polarity_molecules"] == 1 and c["train_molecules_before"] == 10 and c["train_molecules_after"] == 7 == len(kept) and c["seed"] == 0
    assert [k for k in kept if not k.startswith("p")] == ["n1", "b1", "x", "n2", "b2"] and kept == [k for k in keys if k in set(kept)]  # the order is preserved
    assert sum(k.startswith("p") for k in kept) == 2 and c["enveda180"]["negative_molecules"] == 1 and c["enveda180"]["positive_only_molecules"] == 2
    assert c["enveda180"]["positive_only_kept"] + c["enveda180"]["positive_only_dropped"] == 2 and c["enveda180"]["train_molecules_before"] == 3
    assert match_polarity_molecules(keys, pol, set(), seed=0)[0] == kept and match_polarity_molecules(keys, pol, set(), seed=0)[0] == kept  # deterministic at a seed
    assert {match_polarity_molecules(keys, pol, set(), seed=s)[0][0] for s in range(20)} == {"p0", "n1"}  # another seed, another draw
    assert match_polarity_molecules(["n1", "b1", "p0"], pol, set(), 0)[1]["positive_only_kept"] == 1 and match_polarity_molecules(["b1", "p0"], pol, set(), 0)[0] == ["b1"]
    few, c2 = match_polarity_molecules(["n1", "n2", "p0"], pol, set(), 0)
    assert few == ["n1", "n2", "p0"] and c2["positive_only_kept"] == 1 and c2["positive_only_dropped"] == 0  # fewer positive-only than N - B: all stay
    with pytest.raises(ValueError, match="negative-mode"):
        match_polarity_molecules(["p0", "p1"], pol, set(), 0)
    # the preset: E2 with the flag, nothing else
    e2, e6 = asdict(make_config("E2")), asdict(make_config("E6"))
    assert {k for k in e2 if e2[k] != e6[k]} == {"preset", "match_polarity_molecules"} and e6["match_polarity_molecules"] and PRESETS["E6"]["hard_negatives"]
    # on the synthetic library: the split's training keys, their polarities from the adducts, and the counts in Data
    tmp_path, keys = synthetic_polarity
    cfg = smoke_config(tmp_path, "E6")
    assert cfg.match_polarity_molecules and cfg.name() == "E6_smoke"
    train_keys, val_keys = D.molecule_split(keys, {"KEY049"}, cfg.n_val_molecules, cfg.n_train_molecules)
    polarities = D.molecule_polarities(tmp_path / "combined.parquet", log=lambda m: None)
    assert all(polarities[k] == {"positive": (False, True), "negative": (True, False)}.get(POLARITY_OF.get(k), (True, True)) for k in keys)
    n_neg = sum(POLARITY_OF.get(k) != "positive" for k in train_keys)
    n_both = sum(k not in POLARITY_OF for k in train_keys)
    n_pos = sum(POLARITY_OF.get(k) == "positive" for k in train_keys)
    assert n_neg > n_both > 0 and n_pos > n_neg - n_both > 0
    data = Data(cfg, lambda m: None)
    c = data.source_counts["polarity_match"]
    assert (c["negative_molecules"], c["both_molecules"], c["positive_only_molecules"], c["positive_only_kept"]) == (n_neg, n_both, n_pos, n_neg - n_both)
    assert c["positive_only_dropped"] == n_pos - (n_neg - n_both) and data.n_train == c["train_molecules_after"] == 2 * n_neg - n_both and data.n_val == 8
    train_now = data.molecules[:data.n_train]
    assert data.molecules[data.n_train:] == val_keys and set(train_now) < set(train_keys)  # the validation set is untouched
    assert sum(POLARITY_OF.get(k) == "positive" for k in train_now) == n_neg - n_both and all(k in train_now for k in train_keys if POLARITY_OF.get(k) != "positive")
    assert {data.molecules[m] for m in data.store.molecule} == set(data.molecules) and all(len(r) == 3 for r in data.rows)  # every spectrum of every kept molecule
    assert c["enveda180"]["train_molecules_after"] == int(data.synthetic[:data.n_train].sum())
    assert Data(smoke_config(tmp_path, "E6"), lambda m: None).molecules == data.molecules  # the same seed, the same draw
    assert Data(smoke_config(tmp_path, "E6", seed=1), lambda m: None).molecules != data.molecules and Data(smoke_config(tmp_path, "E6", seed=1), lambda m: None).n_train == data.n_train
    # off: E2's molecules, in E2's order, and no polarity entry in the counts
    off = Data(smoke_config(tmp_path, "E2"), lambda m: None)
    assert off.molecules == train_keys + val_keys and "polarity_match" not in off.source_counts and off.molecules == Data(smoke_config(tmp_path, "E6", match_polarity_molecules=False), lambda m: None).molecules
    # one training step with the flag: the record carries the counts and the sampler sees the reduced set
    record = train(cfg, log=lambda m: None)
    assert record["data"]["polarity_match"] == c and record["data"]["train_molecules"] == data.n_train and record["config"]["match_polarity_molecules"]
    assert record["data"]["epoch_molecules"] <= data.n_train and record["epochs"][0]["val"]["n"] == 8
    rec2 = train(smoke_config(tmp_path, "E2"), log=lambda m: None)
    assert "polarity_match" not in rec2["data"] and rec2["data"]["train_molecules"] == 40


def test_curriculum_restarts_the_learning_rate_and_the_selection(synthetic):
    from ranker.model import cosine_decay, curriculum_restart
    total, start = 1000, 900
    f = lambda s: curriculum_restart(s, total, start, 0.3, 20)  # noqa: E731
    assert f(0) == 1.0 and f(899) == cosine_decay(899, total) < 0.03  # the cosine tail before the curriculum
    assert f(900) == pytest.approx(0.3 / 20) and f(919) == pytest.approx(0.3) and f(920) == pytest.approx(0.3)  # the restart's warm-up
    assert f(960) == pytest.approx(0.3 * cosine_decay(40, 80)) and f(999) < 1e-3 and all(f(s) <= f(s - 1) + 1e-12 for s in range(921, 1000))  # cosine to the end
    assert curriculum_restart(905, total, start, 0.3, 0) == pytest.approx(0.3 * cosine_decay(5, 100))  # no warm-up
    # a 3-epoch run with one step per epoch and the curriculum in the last third: best.pt comes from epoch 3 whatever
    # the validation said earlier, and the learning rate restarts there
    tmp_path, _ = synthetic
    cfg = smoke_config(tmp_path, "E2", run_name="restart", epochs=3, curriculum_final_share=1 / 3, patience=1)
    record = train(cfg, log=lambda m: None)
    assert [e["steps"] for e in record["epochs"]] == [1, 2, 3] and [e["negatives_used"] > 0 for e in record["epochs"]] == [False, False, True]
    assert record["best"]["epoch"] == 3 and record["best"]["selected_from_epoch"] == 3
    assert record["epochs"][1]["lr_mult"] == pytest.approx(cosine_decay(1, 3)) and record["epochs"][2]["lr_mult"] == pytest.approx(0.3)  # warm-up clamped to 1 step
    from ranker.model import PairModel
    assert PairModel.load(tmp_path / "ckpt" / "restart" / "best.pt")[1]["extra"]["epoch"] == 3
    # without the curriculum the selection is open from epoch 1 and the schedule is the plain cosine
    rec0 = train(smoke_config(tmp_path, "E0", run_name="plain", epochs=2), log=lambda m: None)
    assert rec0["best"]["selected_from_epoch"] == 1 and rec0["epochs"][1]["lr_mult"] == pytest.approx(cosine_decay(1, 2))


def test_parse_overrides_and_presets():
    from ranker.train import PRESETS, parse_overrides
    assert set(PRESETS) == {"E0", "E0b", "E0c", "E1", "E2", "E3", "E4", "E6"}
    assert PRESETS["E4"]["backbone_init"] == "scratch" and PRESETS["E2"]["hard_negatives"] and PRESETS["E0b"]["regime"] == "lower_frozen"
    assert PRESETS["E6"] == {**PRESETS["E2"], "match_polarity_molecules": True} and not Config().match_polarity_molecules
    o = parse_overrides(["epochs=3", "lr_new=0.01", "hard_negatives=true", "n_train_molecules=None", "fourier_periods=[1500.0]", "regime=all"])
    assert o == {"epochs": 3, "lr_new": 0.01, "hard_negatives": True, "n_train_molecules": None, "fourier_periods": [1500.0], "regime": "all"}
    with pytest.raises(ValueError):
        parse_overrides(["nope=1"])
    assert make_config("E0", smoke=True).batch_size == 32 and make_config("E0").batch_size == 256
    with pytest.raises(NotImplementedError):
        build_model("/nonexistent.ckpt", "graph", "scratch", backbone_args_override=TINY, log=lambda m: None)
    # learning-rate groups: DreaMS weights at the pretrained rate; a from-scratch backbone (E4) in its own group at the scratch rate
    from ranker.train import parameter_groups
    model = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None)
    backbone = {id(p) for p in model.spectrum_encoder.backbone.parameters()}
    g4 = parameter_groups(model, make_config("E4"))
    assert [(g["name"], g["lr"]) for g in g4] == [("scratch", 1e-4), ("new", 1e-3)] and {id(p) for p in g4[0]["params"]} == backbone and not backbone & {id(p) for p in g4[1]["params"]}
    g0 = parameter_groups(model, make_config("E0"))
    assert [(g["name"], g["lr"]) for g in g0] == [("pretrained", 1e-5), ("new", 1e-3)] and {id(p) for p in g0[0]["params"]} == backbone
    assert not backbone & {id(p) for p in g0[1]["params"]} and len({id(p) for g in g0 for p in g["params"]}) == sum(len(g["params"]) for g in g0)
    assert g0[1]["params"] == g4[1]["params"]  # the same new parameters either way


def test_scratch_backbone_trains_at_its_own_rate_under_a_linear_warmup(synthetic):
    """E4: the from-scratch backbone is its own optimiser group at lr_scratch with a linear warm-up that multiplies the
    run's schedule; after it the group follows the same cosine and curriculum restart as the others. E4 is E2 at
    matched compute."""
    from ranker.model import cosine_decay, curriculum_restart, linear_warmup
    from ranker.train import PRESETS, SCRATCH_WARMUP_MAX_SHARE, group_learning_rates, scratch_warmup_steps
    e2, e4 = asdict(make_config("E2")), asdict(make_config("E4"))
    assert {k for k in e2 if e2[k] != e4[k]} == {"preset", "backbone_init"} and e4["backbone_init"] == "scratch"  # the same epochs, batch, negatives and regime
    assert PRESETS["E4"] == {**PRESETS["E2"], "backbone_init": "scratch"} and e4["epochs"] == 20 and e4["batch_size"] == 256
    cfg = make_config("E4")
    assert cfg.lr_scratch == 1e-4 and cfg.scratch_warmup_steps == 5000 and SCRATCH_WARMUP_MAX_SHARE == 0.1
    # the warm-up: 5,000 steps when the run is long enough, a tenth of the run otherwise, at least one; none for DreaMS weights
    assert scratch_warmup_steps(cfg, 100_000) == 5000 and scratch_warmup_steps(cfg, 10_000) == 1000 and scratch_warmup_steps(cfg, 60) == 6 and scratch_warmup_steps(cfg, 3) == 1
    assert scratch_warmup_steps(make_config("E2"), 100_000) == 0
    assert linear_warmup(0, 4) == 0.25 and linear_warmup(3, 4) == 1.0 and linear_warmup(4, 4) == 1.0 and linear_warmup(0, 0) == 1.0
    # the values: during the warm-up the scratch group ramps linearly under the run's multiplier while the other groups do not;
    # after it every group follows the same multiplier (the cosine, then the curriculum restart)
    total, warm = 1000, 100
    for step in (0, 49, 99, 100, 500, 999):
        mult = cosine_decay(step, total)
        r = group_learning_rates(cfg, step, mult, warm)
        assert r["new"] == pytest.approx(1e-3 * mult) and r["pretrained"] == pytest.approx(1e-5 * mult)
        assert r["scratch"] == pytest.approx(1e-4 * mult * min(1.0, (step + 1) / warm))
    assert group_learning_rates(cfg, 0, 1.0, warm)["scratch"] == pytest.approx(1e-6)
    assert group_learning_rates(cfg, 99, cosine_decay(99, total), warm)["scratch"] == pytest.approx(1e-4 * cosine_decay(99, total))
    restart = curriculum_restart(900, total, 900, 0.3, 20)
    assert group_learning_rates(cfg, 900, restart, warm)["scratch"] == pytest.approx(1e-4 * restart) and group_learning_rates(cfg, 900, restart)["scratch"] == pytest.approx(1e-4 * restart)
    # a synthetic E4 run of 20 epochs with 2 steps each (40 steps, so the warm-up clamps to 4; the curriculum from step 20): the groups, the
    # clamp in the record, and the rates recorded at each epoch's last step
    tmp_path, _ = synthetic
    cfg = smoke_config(tmp_path, "E4", run_name="e4", epochs=20, max_steps_per_epoch=2, curriculum_final_share=0.5, patience=100)
    assert cfg.backbone_init == "scratch" and cfg.hard_negatives and cfg.regime == "all"
    record = train(cfg, log=lambda m: None)
    s = record["schedule"]
    assert s["total_steps"] == 40 and s["steps_per_epoch"] == 2 and s["scratch_warmup_steps"] == 4 and s["curriculum_start_step"] == 20 and s["lr"] == {"scratch": 1e-4, "new": 1e-3}
    assert "regime_counts_after_warmup" not in record and record["regime_counts"]["backbone_trainable"] > 0  # no frozen epoch for a from-scratch backbone
    lrs = [e["lr"] for e in record["epochs"]]
    assert len(lrs) == 20 and all(set(lr) == {"scratch", "new"} for lr in lrs)
    assert lrs[0]["scratch"] == pytest.approx(1e-4 * cosine_decay(1, 40) * 0.5) and lrs[0]["new"] == pytest.approx(1e-3 * cosine_decay(1, 40))  # step 1: half-way up
    assert lrs[1]["scratch"] == pytest.approx(1e-4 * cosine_decay(3, 40)) and lrs[4]["scratch"] == pytest.approx(1e-4 * cosine_decay(9, 40))  # warmed up: the plain cosine
    cw = min(200, max(1, (40 - 20) // 2))
    assert lrs[10]["scratch"] == pytest.approx(1e-4 * curriculum_restart(21, 40, 20, 0.3, cw)) and lrs[19]["new"] == pytest.approx(1e-3 * curriculum_restart(39, 40, 20, 0.3, cw))
    assert record["epochs"][10]["negatives_used"] > 0 and record["epochs"][9]["negatives_used"] == 0


# --- scoring -------------------------------------------------------------------------------------------------


def test_instrument_token_flag_round_trips_through_checkpoints(tmp_path):
    from ranker.model import PairModel
    for flag in (False, True):
        torch.manual_seed(0)
        m = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None, use_instrument_token=flag, mixed_precision=False)
        names = {n for n, _ in m.named_parameters()}
        assert ("spectrum_encoder.tokens.instrument.weight" in names) == flag and m.spectrum_encoder.n_tokens == (3 if flag else 2) and not m.mixed_precision
        m.save(tmp_path / f"m{int(flag)}.pt", {"mixed_precision": False})
        loaded, rec = PairModel.load(tmp_path / f"m{int(flag)}.pt")
        assert rec["use_instrument_token"] is flag and loaded.spectrum_encoder.n_tokens == m.spectrum_encoder.n_tokens and not loaded.mixed_precision
        batch = random_batch()
        with torch.no_grad():
            assert torch.equal(loaded.encode_spectra(batch), m.eval().encode_spectra(batch))
    # a checkpoint without the key (the first pull request's) loads with the instrument table it was saved with
    ckpt = torch.load(tmp_path / "m1.pt", weights_only=True)
    del ckpt["use_instrument_token"]
    torch.save(ckpt, tmp_path / "old.pt")
    assert PairModel.load(tmp_path / "old.pt")[0].spectrum_encoder.n_tokens == 3


def test_wrong_guess_share():
    ranked = {"m1": ["ANS1", "E1", "X", "E2", "X2", "E3", "E4"], "m2": ["E5", "ANS2"], "m3": ["ANS3"], "m4": ["X"]}
    answer = {"m1": "ANS1", "m2": "ANS2", "m3": "ANS3", "m4": "ANS4"}
    slices = {"m1": "np", "m2": "gnps", "m3": "np", "m4": "gnps"}
    e180 = {"E1", "E2", "E3", "E4", "E5"}
    s = wrong_guess_share(ranked, answer, slices, e180)
    # m1: the first five wrong guesses E1 X E2 X2 E3 -> 0.6; m2: E5 -> 1.0; m3: no wrong guess, skipped; m4: X -> 0.0
    assert s["slices"] == {"gnps": {"share": 0.5, "n": 2}, "np": {"share": pytest.approx(0.6), "n": 1}}
    assert s["overall"]["n"] == 3 and s["overall"]["share"] == pytest.approx((0.6 + 1.0 + 0.0) / 3)
    assert wrong_guess_share({"m3": ["ANS3"]}, answer, slices, e180) == {"overall": {"share": None, "n": 0}, "slices": {}}


def test_linked_subset_and_visible_library(tmp_path):
    # the biology-linked subset: any pool flag other than in_coconut and in_library, tier-A rows, cached as ids
    t = pa.table({"molecule_key": ["A", "B", "C", "D"], "tier": ["A", "A", "A", "B"], "in_coconut": [True, True, False, False], "in_library": [True, True, True, False],
                  "in_taxonomy": [True, False, False, True], "hmdb": [False, False, True, False]})
    pq.write_table(t, tmp_path / "pool.parquet")
    answers = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4", "m5"], "molecule_key": ["A", "B", "C", "D", "Z"]})
    ids = linked_answer_ids(answers, tmp_path / "pool.parquet", tmp_path / "linked.txt", log=lambda m: None)
    assert ids == {"m1", "m3"} and (tmp_path / "linked.txt").read_text() == "m1\nm3\n"  # B: membership flags only; D: tier B; Z: not in the pool
    assert linked_answer_ids(answers, "/nonexistent.parquet", tmp_path / "linked.txt") == {"m1", "m3"}  # from the cache
    per = pd.DataFrame({"molecule_id": ["m1", "m2", "m3"], "rank": [1, 0, 3], "rr": [1.0, 0.0, 1 / 3]})
    s = subset_scores(per, {"m1", "m3", "m9"})
    assert s["n"] == 2 and s["mrr"] == pytest.approx(2 / 3) and s["hit@1"] == 0.5 and s["hit@25"] == 1.0 and len(s["mrr_ci95"]) == 2
    assert subset_scores(per, set()) == {"n": 0}
    # the visible library under class 2: every molecule with a row, except the tier's hidden answers
    from benchmark.conditions import molecule_keys
    hidden = sorted(molecule_keys(1))[0]
    lib = pa.table({"molecule_key": [hidden, hidden, "OTHER", "ALSO"], "observation_key": ["o1", "o2", "o3", "o4"]})
    pq.write_table(lib, tmp_path / "lib.parquet")
    vis = visible_library_keys(1, "class2", tmp_path / "lib.parquet", tmp_path, log=lambda m: None)
    assert vis == {"OTHER", "ALSO"} and (tmp_path / "visible_library_t1_class2.txt").exists()
    assert visible_library_keys(1, "class2", "/nonexistent.parquet", tmp_path) == {"OTHER", "ALSO"}  # from the cache
    assert hidden in visible_library_keys(1, "class1", tmp_path / "lib.parquet", tmp_path, log=lambda m: None)  # class 1 hides only its query spectra


def test_gain_over_blind_is_a_paired_difference_on_the_same_molecules():
    per = lambda rr, ids=("m1", "m2", "m3", "m4"): pd.DataFrame({"molecule_id": list(ids), "rank": [1 if r == 1.0 else 0 for r in rr], "rr": list(rr)})  # noqa: E731
    tables = {"max": per([1.0, 0.0, 0.5, 0.2]), "spectrum_blind": per([0.5, 0.0, 0.5, 0.0]), "library_first": per([1.0, 1.0, 1.0, 1.0]),
              "max_tokens_unknown": per([0.5, 0.0, 0.5], ("m1", "m2", "m3")), "max_drop_visible": per([1.0, 1.0, 1.0, 1.0])}
    gains = blind_gains(tables, linked={"m1", "m4"})
    # the anchors get no gain; a drop row waits for the blind control on its own windows
    assert set(gains) == {"max", "max_tokens_unknown"} and blind_control_of("library_first") is None and blind_control_of("spectrum_blind") is None
    assert blind_control_of("max_drop_visible") == "spectrum_blind_drop_visible" and blind_control_of("mean_tokens_unknown") == "spectrum_blind"
    g = gains["max"]
    assert g["control"] == "spectrum_blind" and g["overall"]["n"] == 4 and g["overall"]["difference"] == pytest.approx((0.5 + 0.0 + 0.0 + 0.2) / 4)
    assert g["overall"]["ci95"][0] <= g["overall"]["difference"] <= g["overall"]["ci95"][1] and 0.0 <= g["overall"]["share_positive"] <= 1.0
    assert g["linked_subset"]["n"] == 2 and g["linked_subset"]["difference"] == pytest.approx((0.5 + 0.2) / 2)
    # the pairing is over the molecules both tables hold: a row missing m4 is compared on three
    u = gains["max_tokens_unknown"]
    assert u["overall"]["n"] == 3 and u["overall"]["difference"] == pytest.approx(0.0) and u["linked_subset"]["n"] == 1 and u["overall"]["ci95"] == [0.0, 0.0]
    tables["spectrum_blind_drop_visible"] = per([1.0, 0.5, 1.0, 0.5])
    d = blind_gains(tables, linked=set())["max_drop_visible"]
    assert d["control"] == "spectrum_blind_drop_visible" and d["overall"]["difference"] == pytest.approx(0.25) and d["linked_subset"]["n"] == 0


def test_pool_embeddings_tied_to_their_checkpoint(tmp_path):
    from ranker.embed import PoolEmbeddings, structure_digest, write_pool_embeddings
    torch.manual_seed(0)
    a = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None)
    torch.manual_seed(1)
    b = build_model("/nonexistent.ckpt", "fingerprint", "scratch", backbone_args_override=TINY, log=lambda m: None)
    assert structure_digest(a) != structure_digest(b)
    write_pool_embeddings(tmp_path / "emb", ["k1", "k2"], np.ones((2, 32), np.float16), structure_digest(a), "a.pt")
    vec, ok = PoolEmbeddings.read(tmp_path / "emb", structure_digest(a)).get(["k2", "nope"])
    assert ok.tolist() == [True, False] and vec.shape == (1, 32) and vec.dtype == np.float32
    with pytest.raises(ValueError, match="a.pt"):
        PoolEmbeddings.read(tmp_path / "emb", structure_digest(b))


def test_combine_and_rank():
    sims = np.array([[0.9, 0.2, 0.5], [0.1, 0.8, 0.5]])  # two spectra, three candidates
    assert combine_scores(sims, "max").tolist() == [0.9, 0.8, 0.5] and combine_scores(sims, "mean").tolist() == pytest.approx([0.5, 0.5, 0.5])
    keys = np.array(["a", "b", "c"], dtype=object)
    assert rank_candidates(sims, keys, "max") == ["a", "b", "c"]
    assert rank_candidates(sims, keys, "mean") == ["a", "b", "c"]  # ties keep the stable order
    sims2 = np.array([[0.9, 0.2, 0.6], [0.1, 0.8, 0.6]])
    assert rank_candidates(sims2, keys, "max")[0] == "a" and rank_candidates(sims2, keys, "mean")[0] == "c"  # max and mean differ when they should
    assert rank_candidates(sims, keys, "max", limit=2) == ["a", "b"] and rank_candidates(sims, np.array([], dtype=object), "max") == []
    with pytest.raises(ValueError):
        combine_scores(sims, "median")


def test_rank_queries_end_to_end(synthetic):
    tmp_path, keys = synthetic
    cfg = smoke_config(tmp_path, "E0", run_name="score_me")
    train(cfg, log=lambda m: None)
    from ranker.model import PairModel
    model, record = PairModel.load(tmp_path / "ckpt" / "score_me" / "best.pt")
    assert record["config"]["run_name"] == "score_me" and record["extra"]["epoch"] == 1
    pool = PoolArrays(load_pool(tmp_path / "pool.parquet", "A", tmp_path, log=lambda m: None))
    rng = np.random.default_rng(1)
    queries = {}
    for mid, key in zip(["m1", "m2", "m3", "m4", "m5"], keys[:5]):
        mass = exact_mass(SMILES[keys.index(key)])
        specs = []
        for j in range(2):
            n = int(rng.integers(3, 10))
            specs.append({"mz": np.sort(rng.uniform(50, mass, n)), "it": rng.uniform(0.1, 1.0, n), "precursor": precursor_mz(mass, "[M+H]+"), "adduct": "[M+H]+",
                          "instrument": "timsTOF", "energies": [20.0] if j else None})
        queries[mid] = specs
    queries["m6"] = [{"mz": np.array([100.0]), "it": np.array([1.0]), "precursor": 5000.0, "adduct": "[M+H]+", "instrument": "timsTOF", "energies": None}]  # empty window
    library = set(keys)  # the synthetic library's molecules; the ISO* pool rows are outside it
    answer_key = {"m1": "KEY000", "m2": "KEY001", "m3": "NOT_IN_THE_POOL", "m4": keys[3], "m5": keys[4], "m6": "KEY000"}
    ranked, counts = rank_queries(model, queries, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, tmp_path / "fp" / "scoring.parquet", "cpu", 1, log=lambda m: None,
                                  library_keys=library, drop_keys={"ISO000"}, answer_key=answer_key)
    assert counts["molecules"] == 6 and counts["spectra"] == 11 and counts["empty_windows"] == 1 and counts["dropped_visible_candidates"] == 1
    assert counts["answer_in_window"] == 4 and counts["answer_in_window_after_drop"] == 4  # m3's answer is in no window, m6's window is empty
    assert set(ranked) == {"max", "mean", "max_tokens_unknown", "mean_tokens_unknown", "library_first", "spectrum_blind", "max_drop_visible", "mean_drop_visible",
                           "spectrum_blind_drop_visible"}
    assert all(set(r) == set(queries) for r in ranked.values())
    # the anchors rank the same windows: library members first, the blind control in one spectrum-free order; the drop removes ISO000 only,
    # from the model rows and from the blind control alike
    for m in queries:
        assert set(ranked["library_first"][m]) == set(ranked["max"][m]) == set(ranked["spectrum_blind"][m])
        lib_flags = [k in library for k in ranked["library_first"][m]]
        assert lib_flags == sorted(lib_flags, reverse=True)
        assert ranked["max_drop_visible"][m] == [k for k in ranked["max"][m] if k != "ISO000"]
        assert ranked["spectrum_blind_drop_visible"][m] == [k for k in ranked["spectrum_blind"][m] if k != "ISO000"]
    assert ranked["library_first"]["m1"] == ["KEY000", "ISO000"] and ranked["max_drop_visible"]["m1"] == ["KEY000"] and ranked["spectrum_blind_drop_visible"]["m1"] == ["KEY000"]
    ranked_again, counts_again = rank_queries(model, queries, pool, ("max",), {"BENCH_X"}, 5.0, None, tmp_path / "fp" / "scoring.parquet", "cpu", 1, log=lambda m: None,
                                              library_keys=library, drop_keys={"KEY000"}, answer_key=answer_key)
    assert ranked_again["library_first"] == ranked["library_first"] and ranked_again["spectrum_blind"] == ranked["spectrum_blind"]  # seed 0: deterministic
    assert counts_again["answer_in_window"] == 4 and counts_again["answer_in_window_after_drop"] == 3 and ranked_again["max_drop_visible"]["m1"] == ["ISO000"]  # m1's answer dropped
    assert "answer_in_window" not in rank_queries(model, {"m1": queries["m1"]}, pool, ("max",), set(), 5.0, None, tmp_path / "fp" / "scoring.parquet", "cpu", 1, log=lambda m: None)[1]
    assert ranked["max"]["m6"] == [] and all(len(v) <= 25 for v in ranked["max"].values())
    assert "BENCH_X" not in sum(ranked["max"].values(), [])
    # m1 is propanol (KEY000, 60.058 Da): its window holds itself and the isomer ISO000; the ranking lists both, in some order
    assert set(ranked["max"]["m1"]) == {"KEY000", "ISO000"} and set(ranked["mean"]["m1"]) == {"KEY000", "ISO000"}
    # the tokens-unknown rows rank the same windows; with a non-zero energy table they differ for the queries with a known energy
    assert all(set(ranked["max_tokens_unknown"][m]) == set(ranked["max"][m]) for m in queries)
    model.spectrum_encoder.tokens.energy.weight.data.normal_()
    from ranker.score import embed_queries
    specs = [s for m in ["m1", "m2"] for s in queries[m]]
    given, unknown = embed_queries(model, specs, "cpu"), embed_queries(model, specs, "cpu", tokens_unknown=True)
    known_energy = np.array([s["energies"] is not None for s in specs])
    assert known_energy.any() and not np.allclose(given[known_energy], unknown[known_energy]) and np.allclose(given[~known_energy], unknown[~known_energy])
    subs = submissions_from_ranks(ranked["max"], dict(zip(pool.keys, pool.smiles)))
    from predict.submission import FALLBACK_GUESS, validate_submission, write_submission
    df = write_submission(subs, tmp_path / "sub.csv")
    assert len(df) == 6 and df.molecule_id.is_unique and subs["m6"] == [FALLBACK_GUESS]
    parsed = validate_submission(pd.read_csv(tmp_path / "sub.csv", dtype=str))
    assert all(1 <= len(g) <= 25 for g in parsed.values())


def test_polarity_split_rows_and_scores(synthetic, monkeypatch):
    """--split-polarity: a spectrum's polarity is its adduct's charge sign; the `<combine>_<polarity>_only` rows hold only
    the molecules with spectra of both polarities, each ranked over that polarity's spectra alone on the same window;
    the split is scored as rank tables over that subset, with the paired differences."""
    import benchmark.scorer as SC
    from ranker.score import polarity_row, polarity_split_scores, rank_table
    monkeypatch.setattr(SC, "KEY_CACHE", synthetic[0] / "keys.parquet")
    assert D.adduct_polarity("[M+H]+") == "positive" and D.adduct_polarity("[M-H]-") == "negative" and D.adduct_polarity("[M+Cl]-") == "negative"
    assert D.adduct_polarity("[M+2H]2+") == "positive" and D.adduct_polarity("[M+XYZ]+") is None and D.adduct_polarity(None) is None
    assert polarity_row("max_positive_only") == ("max", "positive") and polarity_row("mean_negative_only") == ("mean", "negative")
    assert polarity_row("max") is None and polarity_row("max_tokens_unknown") is None and blind_control_of("mean_negative_only") is None
    tmp_path, keys = synthetic
    train(smoke_config(tmp_path, "E0", run_name="pol"), log=lambda m: None)
    from ranker.model import PairModel
    model, _ = PairModel.load(tmp_path / "ckpt" / "pol" / "best.pt")
    pool = PoolArrays(load_pool(tmp_path / "pool.parquet", "A", tmp_path, log=lambda m: None))
    rng = np.random.default_rng(2)

    def spectrum(mass, adduct):
        n = int(rng.integers(3, 10))
        return {"mz": np.sort(rng.uniform(50, mass, n)), "it": rng.uniform(0.1, 1.0, n), "precursor": precursor_mz(mass, adduct), "adduct": adduct, "instrument": "timsTOF", "energies": None}

    masses = [exact_mass(SMILES[keys.index(k)]) for k in keys[:3]]
    queries = {"m1": [spectrum(masses[0], a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+")],  # both polarities
               "m2": [spectrum(masses[1], a) for a in ("[M+H]+", "[M+Na]+")],  # positive only
               "m3": [spectrum(masses[2], "[M+Cl]-")],  # negative only
               "m4": [{"mz": np.array([100.0]), "it": np.array([1.0]), "precursor": 5000.0, "adduct": a, "instrument": "timsTOF", "energies": None} for a in ("[M+H]+", "[M-H]-")]}  # both, empty window
    fp = tmp_path / "fp" / "scoring.parquet"
    ranked, counts = rank_queries(model, queries, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, fp, "cpu", 1, log=lambda m: None, library_keys=set(keys), polarity_split=True)
    assert {f"{c}_{p}_only" for c in ("max", "mean") for p in ("positive", "negative")} < set(ranked) and set(ranked["max"]) == set(queries)
    assert all(set(ranked[r]) == {"m1", "m4"} for r in ranked if polarity_row(r) is not None)  # the both-mode molecules only
    assert counts["polarity_both_molecules"] == 2 and counts["polarity_both_spectra"] == {"positive": 3, "negative": 2}
    assert ranked["max_positive_only"]["m4"] == [] and ranked["max_negative_only"]["m4"] == [] and ranked["max"]["m4"] == []
    # each side ranks the same window over that polarity's spectra alone: the same answer as a run on those spectra only
    for side, adducts in (("positive", ("[M+H]+", "[M+Na]+")), ("negative", ("[M-H]-",))):
        alone, _ = rank_queries(model, {"m1": [s for s in queries["m1"] if s["adduct"] in adducts]}, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, fp, "cpu", 1, log=lambda m: None)
        assert ranked[f"max_{side}_only"]["m1"] == alone["max"]["m1"] and ranked[f"mean_{side}_only"]["m1"] == alone["mean"]["m1"]
        assert set(alone["max"]["m1"]) == set(ranked["max"]["m1"]) == {"KEY000", "ISO000"}
    assert not any(polarity_row(r) for r in rank_queries(model, queries, pool, ("max",), set(), 5.0, None, fp, "cpu", 1, log=lambda m: None)[0])  # off by default
    # the scores on hand-made rankings: positive alone, negative alone and all spectra over the both-mode molecules only, paired
    smiles_of = {"A": "CCO", "B": "CCCO", "C": "CCCCO", "D": "CCCCCO"}
    answers = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4"], "smiles": ["CCO", "CCCO", "CCCCO", "CCCCCO"], "molecule_key": ["A", "B", "C", "D"]})
    rows = {"max_positive_only": {"m1": ["A", "B"], "m2": ["B", "A"], "m3": ["C"]}, "max_negative_only": {"m1": ["B", "A"], "m2": ["A", "B"], "m3": []}}
    per_all = {"max": pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4"], "rank": [1, 2, 0, 1], "rr": [1.0, 0.5, 0.0, 1.0]})}
    s = polarity_split_scores(rows, per_all, answers, smiles_of, ("max", "mean"), processes=1)
    assert set(s) == {"max"} and s["max"]["n"] == 3 and s["max"]["per_molecule"]["molecule_id"] == ["m1", "m2", "m3"]  # m4 is not a both-mode molecule; no mean rows
    assert s["max"]["positive"]["mrr"] == pytest.approx(1.0) and s["max"]["positive"]["hit@1"] == 1.0 and s["max"]["positive"]["n"] == 3
    assert s["max"]["negative"]["mrr"] == pytest.approx(1 / 3) and s["max"]["negative"]["hit@1"] == 0.0 and s["max"]["negative"]["hit@25"] == pytest.approx(2 / 3)  # m3: the fallback guess
    assert s["max"]["all"]["mrr"] == pytest.approx(0.5) and s["max"]["all"]["hit@25"] == pytest.approx(2 / 3)
    p = s["max"]["paired"]
    assert p["positive_minus_negative"]["difference"] == pytest.approx(2 / 3) and p["positive_minus_negative"]["n"] == 3 and p["positive_minus_negative"]["share_positive"] == 1.0
    assert p["all_minus_positive"]["difference"] == pytest.approx(-0.5) and p["all_minus_negative"]["difference"] == pytest.approx(1 / 6)
    assert s["max"]["per_molecule"] == {"molecule_id": ["m1", "m2", "m3"], "positive": [1.0, 1.0, 1.0], "negative": [0.5, 0.5, 0.0], "all": [1.0, 0.5, 0.0]}
    assert rank_table(rows["max_negative_only"], answers, smiles_of, 1)["rr"].tolist() == [0.5, 0.5, 0.0, 0.0]  # a table over the answers given, m4 unsubmitted


def test_polarity_one_spectrum_rows_and_draws(synthetic):
    """--polarity-draws: the spectrum_alone row ranks each spectrum of a both-mode molecule alone on the same window (and
    only those molecules' spectra); the draw of one spectrum per polarity is seeded, deterministic, independent of the
    other molecules and picks one spectrum of each polarity; other draws pick other spectra."""
    from ranker.score import SINGLE_ROW, draw_spectra, single_id, subset_row
    assert subset_row(SINGLE_ROW) and subset_row("max_negative_only") and not subset_row("max") and blind_control_of(SINGLE_ROW) is None
    tmp_path, keys = synthetic
    train(smoke_config(tmp_path, "E0", run_name="one"), log=lambda m: None)
    from ranker.model import PairModel
    model, _ = PairModel.load(tmp_path / "ckpt" / "one" / "best.pt")
    pool = PoolArrays(load_pool(tmp_path / "pool.parquet", "A", tmp_path, log=lambda m: None))
    rng = np.random.default_rng(3)

    def spectrum(mass, adduct):
        n = int(rng.integers(3, 10))
        return {"mz": np.sort(rng.uniform(50, mass, n)), "it": rng.uniform(0.1, 1.0, n), "precursor": precursor_mz(mass, adduct), "adduct": adduct, "instrument": "timsTOF", "energies": None}

    masses = [exact_mass(SMILES[keys.index(k)]) for k in keys[:3]]
    queries = {"m1": [spectrum(masses[0], a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+Cl]-")],  # three positive, two negative
               "m2": [spectrum(masses[1], a) for a in ("[M+H]+", "[M+Na]+")],  # positive only
               "m3": [spectrum(masses[2], a) for a in ("[M-H]-", "[M+H]+", "[M+CH2O2-H]-")],  # one positive, two negative
               "m4": [{"mz": np.array([100.0]), "it": np.array([1.0]), "precursor": 5000.0, "adduct": a, "instrument": "timsTOF", "energies": None} for a in ("[M+H]+", "[M-H]-")]}  # both, empty window
    fp = tmp_path / "fp" / "scoring.parquet"
    with pytest.raises(ValueError):
        rank_queries(model, queries, pool, ("max",), set(), 5.0, None, fp, "cpu", 1, log=lambda m: None, single_spectra=True)  # needs the polarity split
    ranked, counts = rank_queries(model, queries, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, fp, "cpu", 1, log=lambda m: None, library_keys=set(keys),
                                  polarity_split=True, single_spectra=True)
    plain, _ = rank_queries(model, queries, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, fp, "cpu", 1, log=lambda m: None, library_keys=set(keys), polarity_split=True)
    assert set(plain) == set(ranked) - {SINGLE_ROW} and all(plain[r] == ranked[r] for r in plain)  # the other rows unchanged by the flag
    assert set(ranked[SINGLE_ROW]) == {single_id(m, j) for m in ("m1", "m3", "m4") for j in range(len(queries[m]))}  # every spectrum of the both-mode molecules
    assert ranked[SINGLE_ROW][single_id("m4", 0)] == [] and ranked[SINGLE_ROW][single_id("m4", 1)] == []
    for m in ("m1", "m3"):
        for j, s in enumerate(queries[m]):  # each spectrum alone: the same order as a run on that spectrum only, by max and by mean
            alone, _ = rank_queries(model, {m: [s]}, pool, ("max", "mean"), {"BENCH_X"}, 5.0, None, fp, "cpu", 1, log=lambda m: None)
            assert ranked[SINGLE_ROW][single_id(m, j)] == alone["max"][m] == alone["mean"][m]
    # m3 has one positive spectrum: its one-positive ranking is its positive-only row
    assert ranked[SINGLE_ROW][single_id("m3", 1)] == ranked["max_positive_only"]["m3"] == ranked["mean_positive_only"]["m3"]
    # the draw: one spectrum per polarity, seeded and deterministic, whatever the other molecules
    sides = {"positive": [0, 2, 3], "negative": [1, 4]}
    picks = [draw_spectra("m1", sides, d) for d in range(40)]
    assert picks == [draw_spectra("m1", sides, d) for d in range(40)]
    assert all(p["positive"] in sides["positive"] and p["negative"] in sides["negative"] for p in picks)
    assert {p["positive"] for p in picks} == {0, 2, 3} and {p["negative"] for p in picks} == {1, 4}  # other draws, other spectra
    assert draw_spectra("m3", {"positive": [1], "negative": [0, 2]}, 5)["positive"] == 1
    assert [draw_spectra("m1", sides, d) for d in range(40)] != [draw_spectra("m9", sides, d) for d in range(40)]  # another molecule, another sequence


def test_one_spectrum_scores_against_hand_computed_values():
    """The averaging over draws, the per-draw values, the every-spectrum limit, the adduct and peak breakdowns and the
    count control, on a hand-made per-spectrum table."""
    from ranker.score import draw_spectra, one_spectrum_scores
    # m1: positive spectra 0 (rank 1), 2 (rank 2), 3 (miss); negative 1 (rank 4), 4 (rank 1). m2: positive 0 (rank 1); negative 1 (miss), 2 (rank 2)
    spec = pd.DataFrame({"molecule_id": ["m1"] * 5 + ["m2"] * 3, "index": [0, 1, 2, 3, 4, 0, 1, 2],
                         "polarity": ["positive", "negative", "positive", "positive", "negative", "positive", "negative", "negative"],
                         "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+H]+", "[M+Cl]-", "[M+H]+", "[M-H]-", "[M+CH2O2-H]-"],
                         "n_peaks": [5, 12, 30, 150, 8, 60, 3, 25], "rank": [1, 4, 2, 0, 1, 1, 0, 2]})
    spec["rr"] = [1 / r if r else 0.0 for r in spec["rank"]]
    rr = {(m, i): v for m, i, v in zip(spec["molecule_id"], spec["index"], spec["rr"])}
    sides = {"m1": {"positive": [0, 2, 3], "negative": [1, 4]}, "m2": {"positive": [0], "negative": [1, 2]}}
    polarity = {"max": {"per_molecule": {"molecule_id": ["m1", "m2"], "positive": [1.0, 1.0], "negative": [1.0, 0.5], "all": [1.0, 1.0]},
                        "paired": {"positive_minus_negative": {"difference": 0.25}}}}
    draws = 6
    one = one_spectrum_scores(spec, polarity, draws)
    picks = {m: [draw_spectra(m, sides[m], d) for d in range(draws)] for m in sides}
    avg = {p: {m: np.mean([rr[(m, pk[p])] for pk in picks[m]]) for m in sides} for p in ("positive", "negative")}
    assert one["n"] == 2 and one["draws"] == draws and one["spectra"] == {"positive": 4, "negative": 4} and len(one["per_draw"]) == draws
    assert one["per_molecule"]["molecule_id"] == ["m1", "m2"]
    assert one["per_molecule"]["positive_one"] == pytest.approx([avg["positive"]["m1"], avg["positive"]["m2"]])
    assert one["per_molecule"]["negative_one"] == pytest.approx([avg["negative"]["m1"], avg["negative"]["m2"]])
    assert one["positive_one"]["mrr"] == pytest.approx(np.mean(list(avg["positive"].values()))) and one["positive_one"]["n"] == 2
    hit1 = np.mean([np.mean([spec.set_index(["molecule_id", "index"]).loc[(m, pk["negative"]), "rank"] == 1 for pk in picks[m]]) for m in sides])
    assert one["negative_one"]["hit@1"] == pytest.approx(hit1)
    gap = one["paired"]["positive_minus_negative"]
    assert gap["n"] == 2 and gap["difference"] == pytest.approx(np.mean([avg["positive"][m] - avg["negative"][m] for m in sides]))
    for d, x in enumerate(one["per_draw"]):  # each draw on its own, and their mean is the averaged gap
        assert x["draw"] == d and x["positive_one"]["mrr"] == pytest.approx(np.mean([rr[(m, picks[m][d]["positive"])] for m in sides]))
    assert one["per_draw_gap_spread"]["mean"] == pytest.approx(gap["difference"])
    assert one["per_draw_gap_spread"]["min"] <= gap["difference"] <= one["per_draw_gap_spread"]["max"]
    # every spectrum alone, averaged per molecule: m1 positive (1 + 0.5 + 0) / 3, negative (0.25 + 1) / 2; m2 positive 1, negative (0 + 0.5) / 2
    ev = one["every_spectrum"]
    assert ev["positive"]["mrr"] == pytest.approx((0.5 + 1.0) / 2) and ev["negative"]["mrr"] == pytest.approx((0.625 + 0.25) / 2)
    assert ev["paired"]["positive_minus_negative"]["difference"] == pytest.approx(((0.5 - 0.625) + (1.0 - 0.25)) / 2)
    assert ev["positive"]["hit@1"] == pytest.approx((1 / 3 + 1) / 2) and ev["negative"]["hit@25"] == pytest.approx((1 + 0.5) / 2)
    # by adduct: [M-H]- is in m1 (rr 0.25) and m2 (rr 0), against their every-spectrum positive 0.5 and 1.0; [M+H]+ in m1 (mean of 1 and 0) and m2 (1)
    a = one["by_adduct"]
    assert set(a) == {"[M+H]+", "[M+Na]+", "[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-"}
    assert a["[M-H]-"]["polarity"] == "negative" and a["[M-H]-"]["molecules"] == 2 and a["[M-H]-"]["spectra"] == 2 and a["[M-H]-"]["mrr"] == pytest.approx(0.125)
    assert a["[M-H]-"]["positive_every_mrr"] == pytest.approx(0.75) and a["[M-H]-"]["positive_minus_negative"]["difference"] == pytest.approx(0.625)
    assert a["[M+Cl]-"]["molecules"] == 1 and a["[M+Cl]-"]["mrr"] == 1.0 and a["[M+Cl]-"]["hit@1"] == 1.0 and a["[M+Cl]-"]["positive_minus_negative"]["difference"] == pytest.approx(-0.5)
    assert a["[M+H]+"]["spectra"] == 3 and a["[M+H]+"]["mrr"] == pytest.approx((0.5 + 1.0) / 2) and a["[M+H]+"]["negative_every_mrr"] == pytest.approx(0.4375)
    assert a["[M+H]+"]["positive_minus_negative"]["difference"] == pytest.approx(((0.5 - 0.625) + (1.0 - 0.25)) / 2)
    # by peaks: spectra, not molecules; positive 5, 30, 150, 60 peaks; negative 12, 8, 3, 25
    pk = one["by_peaks"]
    assert pk["positive"]["median_peaks"] == 45.0 and pk["negative"]["median_peaks"] == 10.0
    assert pk["positive"]["bins"]["1-9"] == {**pk["positive"]["bins"]["1-9"], "spectra": 1, "molecules": 1, "mrr": 1.0, "hit@1": 1.0}
    assert pk["positive"]["bins"][">=100"]["mrr"] == 0.0 and pk["positive"]["bins"]["10-19"] == {"spectra": 0, "molecules": 0}
    assert pk["negative"]["bins"]["1-9"]["spectra"] == 2 and pk["negative"]["bins"]["1-9"]["mrr"] == pytest.approx(0.5) and pk["negative"]["bins"]["1-9"]["molecules"] == 2
    # the count control: the all-spectra gap of the combine against the one-spectrum gap, per molecule
    cc = one["count_control"]["max"]
    assert cc["n"] == 2 and cc["all_gap"]["difference"] == pytest.approx(0.25) and cc["one_gap"]["difference"] == pytest.approx(gap["difference"])
    assert cc["all_gap_minus_one_gap"]["difference"] == pytest.approx(0.25 - gap["difference"])
    assert cc["share_of_gap_removed"] == pytest.approx(1 - gap["difference"] / 0.25)
    assert cc["negative_one_minus_negative_all"]["difference"] == pytest.approx(np.mean([avg["negative"]["m1"] - 1.0, avg["negative"]["m2"] - 0.5]))
    assert one["per_spectrum"]["rank"] == [1, 4, 2, 0, 1, 1, 0, 2] and set(one["per_spectrum"]) == {"molecule_id", "index", "polarity", "adduct", "n_peaks", "rank"}
    json.dumps(one)  # serialisable as written
    with pytest.raises(ValueError):
        one_spectrum_scores(spec[spec["polarity"] == "positive"], polarity, draws)  # a molecule without a negative spectrum
    with pytest.raises(ValueError):
        one_spectrum_scores(spec, polarity, 0)


def test_score_writes_the_one_spectrum_keys_and_leaves_the_rest(synthetic, monkeypatch):
    """score() end to end on a synthetic tier: with --polarity-draws the polarity JSON gains `one_spectrum` and the record
    `t1_class2_polarity_one_spectrum`; every other key, row and score file is what --split-polarity alone writes."""
    import benchmark.run as BR
    import benchmark.scorer as SC
    import ranker.score as S
    tmp_path, keys = synthetic
    train(smoke_config(tmp_path, "E0", run_name="wr"), log=lambda m: None)
    build, bench = tmp_path / "build", tmp_path / "bench"
    bench.mkdir()
    for name, value in (("BENCHMARK_BUILD", bench), ("BUILD", build), ("FINGERPRINTS", build / "fp"), ("LIBRARY", tmp_path / "combined.parquet"), ("RESULTS", tmp_path / "records")):
        monkeypatch.setattr(S, name, value)
    monkeypatch.setattr(BR, "RESULTS", tmp_path / "bench_results")
    monkeypatch.setattr(SC, "KEY_CACHE", tmp_path / "keys.parquet")
    rng = np.random.default_rng(4)
    rows = {c: [] for c in ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev"]}
    mols = {"q1": (0, ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+Cl]-")), "q2": (1, ("[M+H]+",)), "q3": (2, ("[M-H]-", "[M+H]+", "[M+CH2O2-H]-")), "q4": (3, ("[M-H]-",))}
    for mid, (i, adducts) in mols.items():
        mass = exact_mass(SMILES[i])
        for a in adducts:
            n = int(rng.integers(3, 10))
            for col, v in (("molecule_id", mid), ("adduct", a), ("precursor_mz", precursor_mz(mass, a)), ("ms2_mzs", np.sort(rng.uniform(50, mass, n)).tolist()),
                           ("ms2_normalized_intensities", rng.uniform(0.1, 1.0, n).tolist()), ("instrument_type", "timsTOF"), ("collision_energy_ev", None)):
                rows[col].append(v)
    t = pa.table(rows)
    t = t.set_column(t.schema.get_field_index("collision_energy_ev"), "collision_energy_ev", pa.array(rows["collision_energy_ev"], pa.list_(pa.float64())))
    pq.write_table(t, bench / "tier1_queries.parquet")
    answers = pd.DataFrame({"molecule_id": list(mols), "smiles": [SMILES[i] for i, _ in mols.values()], "molecule_key": [keys[i] for i, _ in mols.values()],
                            "slice": ["np", "np", "gnps", "gnps"], "ion_modes": ["negative+positive", "positive", "negative+positive", "negative"]})
    monkeypatch.setattr(BR, "answers", lambda tier: answers.copy())
    args = (1, "class2", tmp_path / "ckpt" / "wr" / "best.pt", ("max", "mean"), "A", tmp_path / "pool.parquet", None, "wr", "cpu", 1)
    with pytest.raises(ValueError):
        S.score(*args, log=lambda m: None, polarity_draws=3)  # the draws need the split
    S.score(*args, log=lambda m: None, split_polarity=True)
    polarity_path = BR.RESULTS / "ranker_wr_polarity@poolA_t1_class2.json"
    before = {"record": json.loads((tmp_path / "records" / "wr.json").read_text()), "polarity": json.loads(polarity_path.read_text()),
              "scores": {p.name: p.read_text() for p in sorted(BR.RESULTS.glob("*.scores.json"))}}
    rec = S.score(*args, log=lambda m: None, split_polarity=True, polarity_draws=3)
    after = {"record": json.loads((tmp_path / "records" / "wr.json").read_text()), "polarity": json.loads(polarity_path.read_text()),
             "scores": {p.name: p.read_text() for p in sorted(BR.RESULTS.glob("*.scores.json"))}}
    assert after["record"] == json.loads(json.dumps(rec, default=str))
    assert after["scores"] == before["scores"] and len(after["scores"]) == 6  # max, mean, their tokens-unknown rows, the two anchors; no spectrum_alone file
    assert set(after["polarity"]) == set(before["polarity"]) | {"one_spectrum"} and all(after["polarity"][k] == before["polarity"][k] for k in before["polarity"])
    b, a = before["record"]["benchmark"], after["record"]["benchmark"]
    assert set(a) == set(b) | {"t1_class2_polarity_one_spectrum"} and "t1_class2_spectrum_alone" not in a
    timing = ("embed_spectra_s", "embed_structures_s", "total_s")
    strip = lambda v: {**v, "counts": {k: c for k, c in v["counts"].items() if k not in timing}} if "counts" in v and isinstance(v["counts"], dict) and "molecules" in v["counts"] else v  # noqa: E731
    assert all(strip(a[k]) == strip(b[k]) for k in b)
    one, entry = after["polarity"]["one_spectrum"], a["t1_class2_polarity_one_spectrum"]
    assert one["n"] == 2 and one["draws"] == 3 and one["per_molecule"]["molecule_id"] == ["q1", "q3"] and one["spectra"] == {"positive": 3, "negative": 4}
    assert set(one["by_adduct"]) == {"[M+H]+", "[M+Na]+", "[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-"} and set(one["count_control"]) == {"max", "mean"}
    assert set(entry) == (set(one) - {"per_molecule", "per_spectrum"}) | {"checkpoint", "file"} and entry["file"] == str(polarity_path)
    assert all(entry[k] == one[k] for k in one if k not in ("per_molecule", "per_spectrum"))


def test_polarity_control_pairs_runs_on_the_same_drawn_spectra(tmp_path):
    """ranker/polarity_control.py: per run the all-spectra and one-spectrum gaps side by side; between runs the paired
    differences of the one-spectrum, every-spectrum and all-spectra rows and of the gaps, refused when the spectra differ."""
    from ranker.polarity_control import load, pair, run_summary
    from ranker.score import one_spectrum_scores
    base = pd.DataFrame({"molecule_id": ["m1"] * 4 + ["m2"] * 3, "index": [0, 1, 2, 3, 0, 1, 2],
                         "polarity": ["positive", "negative", "positive", "negative", "positive", "negative", "positive"],
                         "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+Cl]-", "[M+H]+", "[M-H]-", "[M+H]+"], "n_peaks": [5, 12, 30, 8, 60, 3, 25]})

    def doc(ranks, all_pos, all_neg):
        spec = base.assign(rank=ranks, rr=[1 / r if r else 0.0 for r in ranks])
        rows = {"max": {"n": 2, **{p: {"n": 2, "mrr": 0.5, "mrr_ci95": [0, 1], "hit@1": 0.5, "hit@25": 1.0} for p in ("positive", "negative", "all")},
                        "paired": {"positive_minus_negative": {"difference": float(np.mean(all_pos) - np.mean(all_neg))}},
                        "per_molecule": {"molecule_id": ["m1", "m2"], "positive": all_pos, "negative": all_neg, "all": all_pos}}}
        return {"counts": {"polarity_both_molecules": 2, "polarity_both_spectra": {"positive": 4, "negative": 3}}, "rows": rows,
                "one_spectrum": one_spectrum_scores(spec, rows, 4)}

    a, b = doc([1, 2, 1, 0, 1, 0, 3], [1.0, 1.0], [0.5, 0.5]), doc([2, 2, 1, 1, 1, 1, 1], [0.5, 1.0], [1.0, 0.5])
    s = run_summary(a)
    assert s["n"] == 2 and s["draws"] == 4 and len(s["one_spectrum"]["per_draw"]) == 4 and s["all_spectra"]["max"]["gap"]["difference"] == pytest.approx(0.5)
    assert s["one_spectrum"]["gap"] == a["one_spectrum"]["paired"]["positive_minus_negative"] and set(s["count_control"]) == {"max"}
    # the adduct head-to-heads: [M+H]+ (m1 rank 1; m2 ranks 1 and 3) against [M-H]- (m1 rank 2, m2 miss) and [M+Cl]- (m1 only, a miss); [M+Na]+ (m1 rank 1) against [M-H]-
    ap = s["adduct_pairs"]
    assert set(ap) == {"[M+H]+ vs [M-H]-", "[M+H]+ vs [M+Cl]-", "[M+Na]+ vs [M-H]-"}
    assert ap["[M+H]+ vs [M-H]-"]["molecules"] == 2 and ap["[M+H]+ vs [M-H]-"]["first_mrr"] == pytest.approx((1 + (1 + 1 / 3) / 2) / 2)
    assert ap["[M+H]+ vs [M-H]-"]["second_mrr"] == pytest.approx(0.25) and ap["[M+H]+ vs [M-H]-"]["first_minus_second"]["difference"] == pytest.approx((1 + (1 + 1 / 3) / 2) / 2 - 0.25)
    assert ap["[M+H]+ vs [M+Cl]-"]["molecules"] == 1 and ap["[M+H]+ vs [M+Cl]-"]["first_minus_second"]["difference"] == pytest.approx(1.0)
    assert ap["[M+Na]+ vs [M-H]-"]["molecules"] == 1 and ap["[M+Na]+ vs [M-H]-"]["first_minus_second"]["difference"] == pytest.approx(0.5)
    # the drawn spectrum's peak count: m1's positive spectra (5 and 30 peaks) weigh 1/2 each, m2's (60 and 25) 1/2 each; m1's negative ones (12 and 8) 1/2 each, m2's single one (3) 1
    dp = s["drawn_peaks"]
    assert dp["positive"]["bins"]["20-49"]["molecules"] == pytest.approx(1.0) and dp["positive"]["bins"]["20-49"]["spectra"] == 2
    assert dp["positive"]["bins"]["20-49"]["mrr"] == pytest.approx((0.5 * 1.0 + 0.5 * 1 / 3) / 1.0)  # m1's 30-peak spectrum (rank 1), m2's 25-peak one (rank 3)
    assert dp["positive"]["bins"]["1-9"] == {**dp["positive"]["bins"]["1-9"], "molecules": 0.5, "spectra": 1, "mrr": 1.0}
    assert dp["negative"]["bins"]["10-19"]["molecules"] == pytest.approx(0.5) and dp["negative"]["bins"]["10-19"]["mrr"] == pytest.approx(0.5)
    assert dp["negative"]["bins"]["1-9"]["molecules"] == pytest.approx(1.5) and dp["negative"]["bins"]["1-9"]["mrr"] == pytest.approx(0.0)
    assert dp["positive"]["draw_weighted_mrr"] == pytest.approx(s["every_spectrum"]["positive"]["mrr"]) and dp["positive"]["spectrum_weighted_mrr"] == pytest.approx((1 + 1 + 1 + 1 / 3) / 4)
    assert sum(b["molecules"] for b in dp["negative"]["bins"].values()) == pytest.approx(2.0)
    p = pair(a, b)
    pa, pb = a["one_spectrum"]["per_molecule"], b["one_spectrum"]["per_molecule"]
    assert p["n"] == 2 and p["same_spectra_and_draws"]
    assert p["negative_one"]["difference"] == pytest.approx(np.mean(np.subtract(pa["negative_one"], pb["negative_one"])))
    assert p["gap_one_change"]["difference"] == pytest.approx(np.mean(np.subtract(pa["positive_one"], pa["negative_one"]) - np.subtract(pb["positive_one"], pb["negative_one"])))
    assert p["positive_every"]["difference"] == pytest.approx(np.mean(np.subtract(pa["positive_every"], pb["positive_every"])))
    assert p["max_positive_all"]["difference"] == pytest.approx(0.25) and p["max_gap_all_change"]["difference"] == pytest.approx(0.5)  # gaps 0.5 and 0.5 against -0.5 and 0.5
    other = doc([1, 2, 1, 0, 1, 0, 3], [1.0, 1.0], [0.5, 0.5])
    other["one_spectrum"]["per_spectrum"]["adduct"][3] = "[M-H]-"
    with pytest.raises(ValueError):
        pair(a, other)  # not the same spectra
    (tmp_path / "ranker_X_polarity@poolA_t1_class2.json").write_text(json.dumps({"rows": {}}))
    with pytest.raises(ValueError):
        load("X", 1, results=tmp_path)  # scored without the draws


def test_actual_training_receipt_matches_sampled_and_checkpoint_cutoff(synthetic, monkeypatch):
    """A best checkpoint from epoch one must not inherit epoch two's gradients."""
    tmp_path, _ = synthetic
    import ranker.train as trainer
    original = trainer.validate
    calls = []
    def decreasing(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        result['groups']['rest']['mrr@25'] = 1.0 / len(calls)
        return result
    monkeypatch.setattr(trainer, 'validate', decreasing)
    cfg = smoke_config(tmp_path, 'E2', run_name='lineage', epochs=2, synthetic_cap=.1)
    record = train(cfg, log=lambda _: None)
    from benchmark.competition.lineage import load_receipt
    best = load_receipt(tmp_path / 'ckpt/lineage/best.pt.training.json', tmp_path / 'ckpt/lineage/best.pt')
    last = load_receipt(tmp_path / 'ckpt/lineage/last.pt.training.json', tmp_path / 'ckpt/lineage/last.pt')
    assert best['checkpoint_cutoff'] == {'epoch': 1, 'optimizer_steps': 1}
    assert last['checkpoint_cutoff'] == {'epoch': 2, 'optimizer_steps': 2}
    assert best['final_selection']['through_epoch'] == 2
    assert best['validation_spectrum_rows']['values'] == last['validation_spectrum_rows']['values']
    assert set(best['checkpoint_validation_through_cutoff']['validation_spectrum_rows']['values']) <= set(best['validation_spectrum_rows']['values'])
    assert 0 < best['components']['representation_positives']['count'] <= cfg.batch_size < best['positive_eligible_corpus']['count']
    assert set(best['components']['representation_positives']['values']) <= set(last['components']['representation_positives']['values'])
    assert best['negative_detail']['hard_draws'] == record['epochs'][0]['negatives_used']
    assert best['components']['model_selection']['count'] == cfg.n_val_molecules
    assert best['components']['pretrained_models']['status'] == 'not-used'
    assert best['components']['representation_positives']['exposure_kind'] == 'paired-spectrum-structure-supervision'
    assert record['final_selection_exposure']['through_epoch'] == 2


def test_clean_representation_split_filters_confirmation_from_validation_candidates(tmp_path):
    from benchmark.competition.splits import freeze
    from ranker.train import Data
    keys, smiles = ['train-a', 'train-b', 'dev', 'confirm'], ['c1ccccc1', 'c1ccoc1', 'C1CCCCC1', 'C1CCCC1']
    synthetic_library(tmp_path / 'combined.parquet', keys, smiles)
    synthetic_pool(tmp_path / 'pool.parquet', keys, smiles, [('unregistered', 'CCCCCC', 'A')])
    (tmp_path / 'exclude.txt').write_text('')
    members = [dict(molecule_id=k, smiles=s, source='synthetic-fixture', partition='train' if k.startswith('train') else 'development' if k == 'dev' else 'confirmation')
               for k, s in zip(keys, smiles)]
    (tmp_path / 'members.json').write_text(json.dumps(members))
    freeze(tmp_path / 'members.json', tmp_path / 'split.json', mode='family')
    cfg = smoke_config(tmp_path, 'E2', run_name='clean', split_manifest=str(tmp_path / 'split.json'),
                       n_train_molecules=None, n_val_molecules=1, ppm=1e6, batch_size=2)
    data = Data(cfg, lambda _: None)
    assert data.molecules == ['train-a', 'train-b', 'dev']
    used = set(data.pool.keys[data.windows.rows[data.windows.offsets[data.n_train]:]])
    assert 'dev' in used and not {'confirm', 'unregistered'} & used
    train(cfg, log=lambda _: None)
    from benchmark.competition.lineage import load_receipt
    receipt = load_receipt(tmp_path / 'ckpt/clean/best.pt.training.json')
    assert receipt['positive_eligible_corpus']['values'] == ['train-a', 'train-b']
    assert set(receipt['components']['representation_positives']['values']) <= {'train-a', 'train-b'}
    assert receipt['components']['representation_positives']['count'] > 0
    assert not {'confirm', 'unregistered'} & set(receipt['model_selection_candidates']['values'])
    assert not {'dev', 'confirm'} & set(receipt['components']['sampled_negatives']['values'])
