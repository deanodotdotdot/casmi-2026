"""The merge's window shift (predict/merge.py step 4, results/rankers/window/README.md): without a shift the windows are
the ones of before; with one, every window of a molecule is drawn around its consensus mass times (1 + shift 1e-6);
with_window's copies and the variant plumbing; benchmark/rerank_features.py's flags go together."""
import numpy as np
import pytest

from predict import merge as M
from tests.test_merge_method import MASSES, PARAMS, POOL_ROWS, FakeScorer, mol, spec, write_pool


def masses_of(side, keys):
    pool = {r[0]: r[2] for r in POOL_ROWS}
    return np.array([pool[k] for k in keys])


def test_no_shift_is_the_mass_itself(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    q = mol(FakeScorer(), [spec("[M+H]+", MASSES["KEY_A"])])
    plain = M.MergeRanker(FakeScorer(), PARAMS, "AB", tmp_path / "pool.parquet")
    zero = M.MergeRanker(FakeScorer(), PARAMS, "AB", tmp_path / "pool.parquet", window_shift_ppm=0.0)
    assert plain.centre(q) == q.mass == zero.centre(q) and plain.spec == zero.spec and "shift" not in str(plain.spec)
    for side in (plain, zero):
        side.prepare([q])
    for name in ("window", "fill"):
        a, b = getattr(plain, name)["m"], getattr(zero, name)["m"]
        assert list(a.keys) == list(b.keys) and a.scores == pytest.approx(b.scores) and list(a.tiers) == list(b.tiers)


def test_shift_moves_every_window(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    scorer = FakeScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    shift, ppm = 4.5, float(PARAMS["window_ppm"])
    side = M.MergeRanker(scorer, PARAMS, "AB", tmp_path / "pool.parquet", window_shift_ppm=shift)
    assert side.spec[-1] == ("shift", shift) and side.centre(q) == pytest.approx(q.mass * (1 + shift * 1e-6))
    side.prepare([q])
    w = side.window["m"]
    lo, hi = q.mass * (1 + (shift - ppm) * 1e-6), q.mass * (1 + (shift + ppm) * 1e-6)
    m = masses_of(side, w.keys)
    assert ((m >= lo) & (m < hi)).all()
    assert "KEY_F" in list(w.keys)  # +8.3 ppm of A: outside [-5, +5], inside [-0.5, +9.5]
    plain = M.MergeRanker(FakeScorer(), PARAMS, "AB", tmp_path / "pool.parquet")
    plain.prepare([q])
    assert "KEY_F" not in list(plain.window["m"].keys)
    assert side.window["m"].size > 0 and q.mass == mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])]).mass  # the features' mass is untouched


def test_with_window_copies_and_checks():
    out = M.with_window(PARAMS, "merge_rerank", {"window_ppm": 12.5, "fill_ppm": 12.5, "window_ppm_A": 12.5, "window_shift_ppm": -7.5})
    cfg = M.variant_config("merge_rerank", out)
    assert (out["window_ppm"], out["fill_ppm"], cfg["window_ppm_A"], cfg["window_shift_ppm"]) == (12.5, 12.5, 12.5, -7.5)
    assert PARAMS["window_ppm"] == 5.0 and "window_shift_ppm" not in M.variant_config("merge_rerank", PARAMS)  # a copy
    assert M.side_spec(cfg)[-1] == ("shift", -7.5) and M.side_spec(M.variant_config("merge_rerank", PARAMS))[-1] != ("shift", -7.5)
    assert M.window_shift(cfg) == -7.5 and M.window_shift({}) == 0.0
    same = M.with_window(PARAMS, "merge_rerank", {"window_shift_ppm": None})
    assert M.side_spec(M.variant_config("merge_rerank", same)) == M.side_spec(M.variant_config("merge_rerank", PARAMS))
    for bad in ({"window_ppm": 0.0}, {"window_ppm": 200.0}, {"window_shift_ppm": 500.0}, {"other": 1.0}, {"window_ppm": 20.0, "fill_ppm": 5.0}):
        with pytest.raises(ValueError):
            M.with_window(PARAMS, "merge_rerank", bad)


def test_for_variant_reads_the_shift(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    out = M.with_window(PARAMS, "merge_rerank", {"window_shift_ppm": -7.5})
    from tests.test_merge_method import counts_of
    side = M.MergeRanker.for_variant(FakeScorer(), out, "merge_rerank", tmp_path / "pool.parquet", pool_counts=counts_of())
    assert side.window_shift_ppm == -7.5 and side.spec[-1] == ("shift", -7.5)
    plain = M.MergeRanker.for_variant(FakeScorer(), PARAMS, "merge_rerank", tmp_path / "pool.parquet", pool_counts=counts_of())
    assert plain.window_shift_ppm == 0.0 and plain.spec == M.MergeRanker.for_variant(FakeScorer(), M.with_window(PARAMS, "merge_rerank", {}), "merge_rerank",
                                                                                      tmp_path / "pool.parquet", pool_counts=counts_of()).spec


def test_precursor_calibration_corrects_only_its_instrument_and_bands():
    block = {"instrument": "timsTOF", "bands": [[0, 300, 2.0], [300, 1e9, 1.0]], "by_adduct": {"[M+Na]+": [[0, 1e9, 0.5]]}}
    out = M.with_calibration(PARAMS, block)
    assert M.PRECURSOR_CALIBRATION not in PARAMS and out[M.PRECURSOR_CALIBRATION] == block and out[M.PRECURSOR_CALIBRATION] is not block
    assert M.with_calibration(out, None).get(M.PRECURSOR_CALIBRATION) is None
    cal = M.calibration_spec(block)
    assert M.calibrated_precursor(250.0, "timsTOF", "[M+H]+", cal) == pytest.approx(250.0 * (1 - 2e-6))
    assert M.calibrated_precursor(350.0, "timsTOF", "[M+H]+", cal) == pytest.approx(350.0 * (1 - 1e-6))
    assert M.calibrated_precursor(350.0, "timsTOF", "[M+Na]+", cal) == pytest.approx(350.0 * (1 - 0.5e-6))  # its own table
    assert M.calibrated_precursor(350.0, "Orbitrap", "[M+H]+", cal) == 350.0 and M.calibrated_precursor(350.0, None, "[M+H]+", cal) == 350.0
    assert M.calibrated_precursor(350.0, "timsTOF", "[M+H]+", None) == 350.0
    assert M.calibration_spec({"instrument": "timsTOF", "bands": [[0, 1e9, 1.0]]})[2] == {}
    scorer = FakeScorer()
    s = spec("[M+H]+", MASSES["KEY_A"])
    plain = M.molecule_query("m", [s], scorer.embed([s]), PARAMS)
    same = M.molecule_query("m", [s], scorer.embed([s]), M.with_calibration(PARAMS, None))
    shifted = M.molecule_query("m", [s], scorer.embed([s]), out)
    ppm = 2.0 if s["precursor"] < 300 else 1.0
    assert same.mass == plain.mass and shifted.mass == pytest.approx(plain.mass - s["precursor"] * ppm * 1e-6, abs=1e-9)
    other = M.molecule_query("m", [{**s, "instrument": "Orbitrap"}], scorer.embed([s]), out)
    assert other.mass == plain.mass
    for bad in ({"instrument": "timsTOF"}, {"instrument": "timsTOF", "bands": []}, {"instrument": "timsTOF", "bands": [[300, 200, 1.0]]},
                {"instrument": "timsTOF", "bands": [[0, 300, 500.0]]}, {"instrument": 1, "bands": [[0, 300, 1.0]]},
                {"instrument": "timsTOF", "bands": [[0, 300, 1.0]], "by_adduct": {"[M+Na]+": []}}, {"instrument": "timsTOF", "bands": [[0, 300, 1.0]], "x": 1}):
        with pytest.raises(ValueError):
            M.calibration_spec(bad)


def test_with_adduct_weights_copies_and_checks():
    out = M.with_adduct_weights(PARAMS, {"[M+Na]+": 0.6})
    assert out["adduct_weights"]["[M+Na]+"] == 0.6 and PARAMS["adduct_weights"]["[M+Na]+"] == 0.2
    assert {k: v for k, v in out["adduct_weights"].items() if k != "[M+Na]+"} == {k: v for k, v in PARAMS["adduct_weights"].items() if k != "[M+Na]+"}
    assert M.with_adduct_weights(PARAMS, None)["adduct_weights"] == PARAMS["adduct_weights"]
    assert list(M.adduct_weights(["[M+H]+", "[M+Na]+"], out)) == pytest.approx([1.0, 0.6])
    for bad in ({"[M+Fe]+": 0.5}, {"[M+Na]+": -1.0}, {"[M+Na]+": float("nan")}):
        with pytest.raises(ValueError):
            M.with_adduct_weights(PARAMS, bad)
