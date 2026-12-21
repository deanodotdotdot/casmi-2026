"""The prediction path on a hand-written library: the ranked lists of every method, the router's threshold, the
fill and the fallback, the raw-spectrum cleaning, and the end-to-end CLI writing a valid submission."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from predict import run as predict_run
from predict.methods import ANCHORS, THRESHOLD, Pool, guesses, rank, reference_counts
from predict.search import Library, cosine_exact, queries, similarities
from predict.submission import FALLBACK_GUESS, SubmissionError, read_submission, validate_submission

# three library molecules near 300 Da: A and B share a formula (isomers), C is 0.5 Da away
MASSES = {"KEY_A": 300.1000, "KEY_B": 300.1000, "KEY_C": 300.6000}
SMILES = {"KEY_A": "CCCCCCCCCCCCCCCCCCCO", "KEY_B": "CCCCCCCCCCCCCCCCCC(C)O", "KEY_C": "CCCCCCCCCCCCCCCCCCCC", "KEY_D": "CCCCCCCCCCCCCCCCCCCCO"}
PEAKS_A = (np.array([100.05, 150.10, 200.15, 250.20]), np.array([0.2, 1.0, 0.5, 0.3]))
PEAKS_B = (np.array([110.05, 160.10, 210.15, 260.20]), np.array([0.2, 1.0, 0.5, 0.3]))
PEAKS_C = (np.array([100.05, 150.10, 300.60]), np.array([1.0, 0.2, 0.1]))


def write_library(path):
    rows = [("KEY_A", "[M+H]+", precursor_mz(MASSES["KEY_A"], "[M+H]+"), *PEAKS_A),
            ("KEY_A", "[M+H]+", precursor_mz(MASSES["KEY_A"], "[M+H]+"), PEAKS_A[0], PEAKS_A[1] * np.array([1, 0.5, 1, 1])),
            ("KEY_B", "[M+H]+", precursor_mz(MASSES["KEY_B"], "[M+H]+"), *PEAKS_B),
            ("KEY_C", "[M+H]+", precursor_mz(MASSES["KEY_C"], "[M+H]+"), *PEAKS_C),
            ("KEY_C", "[M-H]-", precursor_mz(MASSES["KEY_C"], "[M-H]-"), *PEAKS_C)]
    t = pa.table({"molecule_key": [r[0] for r in rows], "observation_key": [f"o{i}" for i in range(len(rows))], "adduct": [r[1] for r in rows],
                  "precursor_mz": [r[2] for r in rows], "ms2_mzs": [list(r[3]) for r in rows], "ms2_normalized_intensities": [list(r[4]) for r in rows]})
    pq.write_table(t, path)


def write_pool(path):
    df = pd.DataFrame({"molecule_key": list(SMILES), "smiles": list(SMILES.values()),
                       "exact_mass": [MASSES["KEY_A"], MASSES["KEY_B"], MASSES["KEY_C"], MASSES["KEY_A"] + 0.0005]})  # D: in A's 5 ppm window, no spectra
    df.to_parquet(path)


@pytest.fixture
def setup(tmp_path):
    write_library(tmp_path / "lib.parquet"); write_pool(tmp_path / "pool.parquet")
    lib = Library(tmp_path / "lib.parquet")
    return tmp_path, lib, lib.index(), Pool.read(tmp_path / "pool.parquet"), reference_counts(lib)


def query(adduct, mass, peaks):
    return queries(["q"], [adduct], [precursor_mz(mass, adduct)], [peaks[0]], [peaks[1]])["q"]


def test_library_and_similarity(setup):
    _, lib, index, pool, ref_count = setup
    assert lib.n == 5 and lib.observation_key is not None and ref_count == {"KEY_A": 2, "KEY_B": 1, "KEY_C": 2}
    assert set(index) == {"[M+H]+", "[M-H]-"}
    specs = query("[M+H]+", MASSES["KEY_A"], PEAKS_A)
    a, mz, qv, qn, (qm, qi) = specs[0]
    rows = Library.window(index, a, mz, 10.0)
    assert set(lib.molecule_key[rows]) == {"KEY_A", "KEY_B"}  # C is 0.5 Da away
    sims = similarities(lib, rows, qv, qn, qm, qi)
    exact = [cosine_exact(qm, qi, *lib.peaks(r)) for r in rows]
    assert np.allclose(sims, exact) and max(sims) == pytest.approx(1.0)


def test_rank_lists(setup):
    _, lib, index, pool, ref_count = setup
    rng = np.random.default_rng(0)
    lists = rank(query("[M+H]+", MASSES["KEY_A"], PEAKS_A), lib, index, pool, ref_count, set(), rng)
    assert set(lists) == set(ANCHORS)
    assert lists["cosine_library"] == ["KEY_A", "KEY_B"] or lists["cosine_library"] == ["KEY_A"]  # B shares no peak: bound below the cut
    assert lists["precursor_count"][0] == "KEY_A"  # both match one spectrum; A has more references
    assert sorted(lists["formula_random"]) == ["KEY_A", "KEY_B", "KEY_D"]
    assert lists["cosine_padded"][0] == "KEY_A" and sorted(lists["cosine_padded"]) == ["KEY_A", "KEY_B", "KEY_D"]
    assert lists["router"] == lists["cosine_padded"]  # best cosine 1.0 >= THRESHOLD
    # forbidden keys never appear
    lists = rank(query("[M+H]+", MASSES["KEY_A"], PEAKS_A), lib, index, pool, ref_count, {"KEY_A"}, rng)
    assert "KEY_A" not in sum(lists.values(), [])


def test_reference_counts_follow_the_visible_rows(tmp_path):
    """The precursor_count tie-break counts only the references the condition leaves visible (benchmark/baselines.py
    passes the condition's mask): B has three spectra and A one, but two of B's are hidden, so A and B tie on one
    reference each and the key order puts A first, where the whole library's counts put B first."""
    rows = [("KEY_A", PEAKS_A), ("KEY_B", PEAKS_B), ("KEY_B", PEAKS_B), ("KEY_B", PEAKS_B)]
    t = pa.table({"molecule_key": [r[0] for r in rows], "observation_key": [f"o{i}" for i in range(4)], "adduct": ["[M+H]+"] * 4,
                  "precursor_mz": [precursor_mz(MASSES[r[0]], "[M+H]+") for r in rows], "ms2_mzs": [list(r[1][0]) for r in rows],
                  "ms2_normalized_intensities": [list(r[1][1]) for r in rows]})
    pq.write_table(t, tmp_path / "lib.parquet"); write_pool(tmp_path / "pool.parquet")
    lib, pool = Library(tmp_path / "lib.parquet"), Pool.read(tmp_path / "pool.parquet")
    visible = np.array([True, True, False, False])
    assert reference_counts(lib) == {"KEY_A": 1, "KEY_B": 3} and reference_counts(lib, visible) == {"KEY_A": 1, "KEY_B": 1}
    assert reference_counts(lib, np.ones(4, bool)) == reference_counts(lib)
    index = lib.index(visible)
    specs = query("[M+H]+", MASSES["KEY_A"], PEAKS_A)
    ranked = lambda counts: rank(specs, lib, index, pool, counts, set(), np.random.default_rng(0), want_cosine=False)["precursor_count"]  # noqa: E731
    assert ranked(reference_counts(lib)) == ["KEY_B", "KEY_A"]  # the leak: hidden references break the tie
    assert ranked(reference_counts(lib, visible)) == ["KEY_A", "KEY_B"]


def test_router_below_threshold(setup):
    _, lib, index, pool, ref_count = setup
    weak = (np.array([150.10, 400.0, 410.0, 420.0]), np.array([0.3, 1.0, 1.0, 1.0]))  # shares one minor peak with A
    lists = rank(query("[M+H]+", MASSES["KEY_A"], weak), lib, index, pool, ref_count, set(), np.random.default_rng(0))
    assert 0 < max(cosine_exact(weak[0], weak[1], *lib.peaks(r)) for r in range(lib.n)) < THRESHOLD
    assert lists["cosine_library"] and lists["router"][:3] == lists["formula_random"]  # formula first, then the weak hit is already in it
    assert lists["router"] != lists["cosine_padded"]


def test_no_window_and_guesses(setup):
    _, lib, index, pool, ref_count = setup
    lists = rank(query("[M+Na]+", MASSES["KEY_A"], PEAKS_A), lib, index, pool, ref_count, set(), np.random.default_rng(0))
    assert lists["cosine_library"] == [] and lists["router"] == lists["formula_random"] and lists["cosine_padded"] == lists["formula_random"]
    assert guesses([], pool.smiles_of) == [FALLBACK_GUESS]
    assert guesses(["KEY_A", "missing", "KEY_C"], pool.smiles_of) == [SMILES["KEY_A"], SMILES["KEY_C"]]
    assert len(guesses([f"k{i}" for i in range(40)], {f"k{i}": "C" for i in range(40)})) == 25


def test_cli_end_to_end(setup, monkeypatch, capsys):
    tmp_path, lib, *_ = setup
    raw = pa.table({"molecule_id": ["m1", "m1", "m2", "m3"], "spectrum_id": ["s1", "s2", "s3", "s4"],
                    "adduct": ["[M+H]+", "M+H", "[M-H]-", "[M+Fe]+"],  # m1: a synonym spelling; m3: not an adduct we know
                    "precursor_mz": [precursor_mz(MASSES["KEY_A"], "[M+H]+")] * 2 + [precursor_mz(MASSES["KEY_C"], "[M-H]-"), 500.0],
                    "ms2_mzs": [list(PEAKS_A[0]) + [320.0], list(PEAKS_A[0]), list(PEAKS_C[0]), [100.0]],  # 320 is above precursor + 2 Da
                    "ms2_normalized_intensities": [list(PEAKS_A[1] * 1000) + [5000.0], list(PEAKS_A[1]), list(PEAKS_C[1]), [1.0]]})
    pq.write_table(raw, tmp_path / "test.parquet")
    out = tmp_path / "sub.csv"
    for method in ("cosine_padded", "router"):
        rec = predict_run.predict(tmp_path / "test.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", method, out, log=lambda s: None)
        sub = validate_submission(read_submission(out))
        assert list(sub) == ["m1", "m2", "m3"] and rec["fallback_molecules"] == 1 and rec["n_molecules"] == 3
        assert sub["m1"][0] == SMILES["KEY_A"] and sub["m2"][0] == SMILES["KEY_C"] and sub["m3"] == [FALLBACK_GUESS]
    with pytest.raises(ValueError):
        predict_run.predict(tmp_path / "test.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", "nope", out)


def test_pool_tiers(tmp_path):
    df = pd.DataFrame({"molecule_key": ["K1", "K2", "K3"], "smiles": ["C", "CC", "CCC"], "exact_mass": [300.0, 300.0005, 300.001], "tier": ["A", "B", "A"]})
    df.to_parquet(tmp_path / "pool.parquet")
    assert sorted(Pool.read(tmp_path / "pool.parquet", "A").keys) == ["K1", "K3"]
    assert sorted(Pool.read(tmp_path / "pool.parquet", "AB").keys) == ["K1", "K2", "K3"]
    assert len(Pool.read(tmp_path / "pool.parquet").keys) == 3  # no filter
    df.drop(columns=["tier"]).to_parquet(tmp_path / "base.parquet")
    assert len(Pool.read(tmp_path / "base.parquet", "A").keys) == 3  # a pool without tiers is taken whole
    assert list(Pool.read(tmp_path / "pool.parquet", "AB").window(300.0005, 5.0)) == ["K1", "K2", "K3"]


def test_submission_rules():
    with pytest.raises(SubmissionError):
        validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [";".join(["C"] * 26)]}))
    assert validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": ["C; ;CC"]})) == {"a": ["C", "CC"]}
