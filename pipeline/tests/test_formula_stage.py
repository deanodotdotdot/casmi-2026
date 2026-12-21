"""The mass -> formula stage (pipeline/formula/: rules, decompose, stage, recall): the physical rules on known formulas, the
enumerator against an independent brute-force search and the committed research counts, the window arithmetic, the
per-molecule stage (union of per-spectrum windows, the adduct labels as given, the evidence columns), the packed formula
key, the CLI's three
outputs and their determinism, and the recall reading's miss attribution. pipeline/formula/enum.c has its own test
(pipeline/tests/test_formula_enum.py)."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from clean.adducts import ADDUCTS, precursor_mz
from pipeline.formula import decompose as D
from pipeline.formula import rules as R
from pipeline.formula import stage as S

ROOT = Path(__file__).resolve().parents[2]
RESEARCH_CSV = ROOT / "legacy-pipeline" / "research_notes" / "Candidate molecule pool generation" / "out" / "q7_formula_space.csv"
RUTIN, FAMOTIDINE, DIIODOTHYRONINE = "C27H30O16", "C8H15N7O2S2", "C15H13I2NO4"


def counts(formula: str) -> np.ndarray:
    c = R.parse_formula(formula)
    assert c is not None, formula
    return c


def mass(formula: str) -> float:
    return float(R.mass_of(counts(formula))[0])


# ----------------------------------------------------------------------------------------------------------- rules

def test_elements_masses_and_hill_strings():
    assert R.ELEMENTS == ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
    from predict.formula import MASS
    assert R.MASSES.tolist() == [MASS[e] for e in R.ELEMENTS]
    for f in (RUTIN, FAMOTIDINE, DIIODOTHYRONINE, "C14H22BrClO2", "CH4", "C6H6", "C2H6O"):
        assert R.formula_string(counts(f)) == f  # Hill order: C, H, then alphabetical; a count of one unwritten
    assert R.formula_strings(np.stack([counts(RUTIN), counts("CH4")])) == [RUTIN, "CH4"]


def test_parse_rejects_charge_isotopes_and_other_elements():
    for bad in ("C20H20NO5+", "C19H24NO3-", "C25H28N2O4Si", "C5H11AsO2", "[13C]H4", "", None, "C6H6x", "h2o"):
        assert R.parse_formula(bad) is None, bad


def test_physical_rules_on_known_cases():
    assert R.valid(counts("CH4"))[0] and R.valid(counts(RUTIN))[0] and R.valid(counts(FAMOTIDINE))[0] and R.valid(counts(DIIODOTHYRONINE))[0]
    assert R.failing_rule(np.stack([counts("CH3"), counts("C6H16"), counts("H2O"), counts("C6H6")])) == ["parity", "rdbe", "carbon", None]
    assert R.rdbe(counts("C6H6"))[0] == 4 and R.rdbe(counts("C6H14"))[0] == 0 and R.rdbe(counts("C6H16"))[0] == -1
    assert R.rdbe(counts("CH3"))[0] == 0.5 and not R.parity(counts("CH3"))[0]  # a radical: half-integer RDBE, odd parity
    assert R.mass_of(counts(RUTIN))[0] == pytest.approx(610.153387, abs=1e-5)


def test_formula_keys_pack_and_unpack():
    assert R.KEY_WIDTHS.sum() == 64 and R.KEY_SHIFTS[R.INDEX["C"]] == 57 and R.KEY_SHIFTS[R.INDEX["I"]] == 0
    c = np.stack([counts(RUTIN), counts(FAMOTIDINE), counts(DIIODOTHYRONINE), counts("CH4"), R.KEY_MAX])
    k = R.pack_keys(c)
    assert k.dtype == np.uint64 and len(np.unique(k)) == len(c) and (R.unpack_keys(k) == c).all()
    assert R.formula_strings(R.unpack_keys(k[:1])) == [RUTIN]
    assert R.pack_keys(counts("CH4"))[0] == (1 << 57) | (4 << 46)
    order = np.argsort(R.pack_keys(np.stack([counts("C2H6O"), counts("CH4"), counts("C2H4O2")])))
    assert order.tolist() == [1, 2, 0]  # by C, then H, then the other elements: CH4, C2H4O2, C2H6O
    with pytest.raises(ValueError):
        R.pack_keys(R.KEY_MAX + np.eye(len(R.ELEMENTS), dtype=np.int64)[R.INDEX["Br"]])  # a bromine count of 16 overflows its field
    with pytest.raises(ValueError):
        R.pack_keys(-counts("CH4"))
    assert len(R.pack_keys(np.zeros((0, len(R.ELEMENTS)), np.int64))) == 0


def test_every_formula_under_the_pool_mass_range_fits_the_key():
    """The widths hold the largest count any element can reach below pool.MASS_RANGE's top with at least one carbon."""
    from pipeline.formula import MASS_RANGE
    top = MASS_RANGE[1] - R.MASSES[R.INDEX["C"]]
    for e in R.ELEMENTS:
        if e != "C":
            assert int(top / R.MASSES[R.INDEX[e]]) <= R.KEY_MAX[R.INDEX[e]], e
    assert int(MASS_RANGE[1] / R.MASSES[R.INDEX["C"]]) <= R.KEY_MAX[R.INDEX["C"]]


def test_rdbe_implies_senior_with_maximal_valences():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 12, size=(5000, len(R.ELEMENTS)))
    c[:, R.INDEX["H"]] = rng.integers(0, 60, size=5000)
    v = R.valid(c)
    assert v.any() and R.senior_max(c)[v].all()


# ------------------------------------------------------------------------------------------------------- decompose

def brute_force(lo: float, hi: float, limits=None) -> np.ndarray:
    """Every formula in [lo, hi): the product over the heavy elements' ranges, then every hydrogen count the mass
    allows, kept by rules.valid. Independent of the enumerator's pruning and hydrogen solve."""
    lim = D.limits_for(limits)
    m = R.MASSES
    heavy = [i for i in range(len(R.ELEMENTS)) if i != R.INDEX["H"]]
    ranges = [range(0, min(int(lim[i]), int(hi / m[i])) + 1) for i in heavy]
    found = []
    for combo in itertools.product(*ranges):
        c = np.zeros(len(R.ELEMENTS), np.int64)
        c[heavy] = combo
        base = float(c @ m)
        if c[R.INDEX["C"]] < 1 or base >= hi:
            continue
        hs = np.arange(0, min(int(lim[R.INDEX["H"]]), int((hi - base) / m[R.INDEX["H"]])) + 1)
        for h in hs[(base + hs * m[R.INDEX["H"]] >= lo) & (base + hs * m[R.INDEX["H"]] < hi)]:
            cc = c.copy()
            cc[R.INDEX["H"]] = h
            if R.valid(cc)[0]:
                found.append(cc)
    out = np.array(found, np.int32).reshape(-1, len(R.ELEMENTS))
    return out[np.lexsort([out[:, i] for i in range(len(R.ELEMENTS) - 1, -1, -1)] + [out.astype(np.float64) @ m])]


def canon(a: np.ndarray) -> np.ndarray:
    return a[np.lexsort([a[:, i] for i in range(len(R.ELEMENTS) - 1, -1, -1)])]


@pytest.mark.parametrize("lo,hi,limits", [
    (120 * (1 - 5e-5), 120 * (1 + 5e-5), None),  # ten elements, a wide window
    (*D.window_of(180.0634, 10), "CHNOPS"),  # glucose's window without halogens
    (*D.window_of(200.0, 100), {"C": 15, "H": None, "N": 4, "O": 8, "S": 2, "Cl": 2, "Br": 1}),  # caps and a partial set
    (300.0, 300.02, {"C": 20, "H": None, "N": 4, "O": 6, "Cl": 2, "Br": 1}),
])
def test_enumerate_window_equals_brute_force(lo, hi, limits):
    e = D.enumerate_window(lo, hi, limits)
    b = brute_force(lo, hi, limits)
    assert e.shape == b.shape and (canon(e) == canon(b)).all()
    masses = e.astype(np.float64) @ R.MASSES
    assert ((masses >= lo) & (masses < hi)).all() and R.valid(e).all()
    assert D.count_window(lo, hi, limits) == len(e)
    assert len(np.unique(e, axis=0)) == len(e)  # each formula once


@pytest.mark.parametrize("mass,ppm,limits", [(180.0634, 10, None), (348.1838, 10, None), (610.1534, 20, None), (700.31, 10, None), (610.1534, 10, "CHNOPS"),
                                              (500.0, 30, {"C": 30, "H": None, "N": 6, "O": 12, "S": 2, "Cl": 2})])
def test_table_kernel_equals_the_search_tree_kernel(mass, ppm, limits):
    """The table kernel against the earlier search tree on windows up to 700 Da, where the tree is still quick."""
    lo, hi = D.window_of(mass, ppm)
    counts, masses = D.enumerate_window_masses(lo, hi, limits)
    ref = D.reference_window(lo, hi, limits)
    assert counts.shape == ref.shape and (canon(counts) == canon(ref)).all()
    assert np.allclose(masses, counts.astype(np.float64) @ R.MASSES, atol=1e-9) and ((masses >= lo) & (masses < hi)).all()
    assert D.count_window(lo, hi, limits) == len(counts)


def test_enumeration_order_is_fixed():
    lo, hi = D.window_of(500.2563, 10)
    a, b = D.enumerate_window(lo, hi), D.enumerate_window(lo, hi)
    assert (a == b).all() and len(a) == 548
    top = D.TABLE_MAX
    with pytest.raises(ValueError):
        D.enumerate_window(top - 1.0, top + 1.0)


def test_known_molecules_are_in_their_own_windows():
    for f in (RUTIN, FAMOTIDINE, DIIODOTHYRONINE):
        for ppm in (3.0, 10.0):
            e = D.enumerate_mass(mass(f) * (1 + 1.5e-6), ppm)  # a measurement 1.5 ppm high, as the instrument reads
            assert f in R.formula_strings(e)
    assert FAMOTIDINE not in R.formula_strings(D.enumerate_mass(mass(FAMOTIDINE), 10, "CHNO"))  # the limits exclude S


def test_windows_grow_with_ppm_and_are_half_open():
    m = mass(RUTIN)
    n = [D.count_window(*D.window_of(m, p)) for p in (3, 5, 10, 20)]
    assert n == sorted(n) and n[0] < n[-1]
    lo, hi = D.window_of(m, 5)
    e = D.enumerate_window(lo, hi)
    masses = e.astype(np.float64) @ R.MASSES
    assert masses.min() >= lo and masses.max() < hi
    assert D.count_window(lo, m) + D.count_window(m, hi) == len(e)  # [lo, m) and [m, hi) partition the window
    halves = np.concatenate([D.enumerate_window(lo, m), D.enumerate_window(m, hi)])
    assert (canon(halves) == canon(e)).all()  # slicing a window changes nothing but the order


def test_limits_for():
    assert (D.limits_for(None) == D.UNBOUNDED).all()
    six = D.limits_for("CHNOPS")
    assert [int(six[R.INDEX[e]]) for e in ("F", "Cl", "Br", "I")] == [0, 0, 0, 0] and six[R.INDEX["C"]] == D.UNBOUNDED
    d = D.limits_for({"C": 40, "H": None, "Cl": 2})
    assert d[R.INDEX["C"]] == 40 and d[R.INDEX["H"]] == D.UNBOUNDED and d[R.INDEX["Cl"]] == 2 and d[R.INDEX["O"]] == 0
    for bad in ("CHNOX", "chno", {"Xe": 1}, {"H": 10}):
        with pytest.raises(ValueError):
            D.limits_for(bad)
    with pytest.raises(ValueError):
        D.enumerate_window(300.0, 299.0)


def test_research_counts_within_the_tables_rounding():
    """The committed research counts under the same rules (column i_ground_valence_rdbe_ge0 of q7_formula_space.csv,
    +-5 ppm, |mass - centre| <= tol). The table records each centre to four decimals while the research kernel ran on the
    unrounded median, so the window's edges may sit up to 5e-5 Da away: the share of formulas within that of an edge is
    about 1e-4 / (2 tol); the assertion allows twice that, plus two formulas."""
    rows = [r for r in csv.DictReader(RESEARCH_CSV.open()) if r["centre"] == "coconut_median"]
    assert len(rows) == 7
    for r in rows:
        c, tol = float(r["centre_mass"]), float(r["tol_mDa"]) * 1e-3
        for limits, column in ((None, "i_ground_valence_rdbe_ge0"), ("CHNOPS", "i_ground_CHNOPS_only")):
            mine, theirs = D.count_window(c - tol, c + tol + 1e-9, limits), int(r[column])
            assert abs(mine - theirs) <= theirs * (1e-4 / tol) + 2, (r["M"], column, mine, theirs)


# ----------------------------------------------------------------------------------------------------------- stage

def test_neutral_mass_matches_the_serving_arithmetic():
    from predict.search import neutral_mass
    for a in ADDUCTS:
        assert S.neutral_mass(precursor_mz(400.123456, a), a) == pytest.approx(400.123456, abs=1e-9)
        assert S.neutral_mass(555.5, a) == pytest.approx(neutral_mass(555.5, a), abs=1e-12)


def test_enumerate_molecule_unions_the_spectra_windows():
    m = mass(RUTIN)
    pairs = [("[M+H]+", precursor_mz(m * (1 + 1e-6), "[M+H]+")), ("[M+Na]+", precursor_mz(m * (1 - 2e-6), "[M+Na]+")),
             ("[M+H]+", precursor_mz(m * (1 + 25e-6), "[M+H]+"))]  # two agreeing spectra and one 25 ppm high
    r = S.enumerate_molecule(pairs, 10.0)
    assert len(r.starts) == 2 and (r.ends > r.starts).all()  # the far spectrum's window does not overlap the others'
    assert r.consensus == pytest.approx(np.median(r.neutral))
    strings = R.formula_strings(r.counts)
    i = strings.index(RUTIN)
    assert r.n_spectra[i] == 2 and abs(r.ppm_nearest[i]) < 1.1 and abs(r.ppm[i]) < 1.1
    assert ((r.n_spectra >= 1) & (r.n_spectra <= 3)).all() and len(set(strings)) == len(strings)
    inside = [any(a <= x < b for a, b in zip(r.starts, r.ends)) for x in r.mass]
    assert all(inside)
    empty = S.enumerate_molecule([], 10.0)
    assert len(empty.mass) == 0 and len(empty.starts) == 0 and np.isnan(empty.consensus)


def test_decimals_and_half_widths():
    assert [S.decimals_of(x) for x in (184.167, 375.0709, 300.0, 266.12, 611.1234567)] == [3, 4, 0, 2, None]
    m = mass(RUTIN)
    assert S.decimals_of(precursor_mz(m, "[M+H]+")) is None  # a computed value: no rounding term
    assert S.half_width(precursor_mz(m, "[M+H]+"), "[M+H]+", 10.0) == pytest.approx(m * 1e-5)
    assert S.half_width(350.12, "[M+H]+", 10.0) == pytest.approx(S.neutral_mass(350.12, "[M+H]+") * 1e-5 + 0.005)  # two decimals: +-0.005 Da
    assert S.half_width(350.12, "[M+H]+", 10.0, precision=False) == pytest.approx(S.neutral_mass(350.12, "[M+H]+") * 1e-5)
    assert S.half_width(350.0, "[M+H]+", 10.0) == pytest.approx(S.neutral_mass(350.0, "[M+H]+") * 1e-5 + S.PRECISION_CAP_DA)  # no decimals: capped
    assert S.half_width(700.12, "[2M+H]+", 10.0) == pytest.approx(S.neutral_mass(700.12, "[2M+H]+") * 1e-5 + 0.005 / 2)  # a dimer: the m/z error is halved
    assert S.half_width(200.12, "[M+2H]2+", 10.0) == pytest.approx(S.neutral_mass(200.12, "[M+2H]2+") * 1e-5 + 0.005 * 2)


def test_molecule_precision_is_the_most_decimals_of_its_labels():
    """A float keeps no trailing zeros: 375.0700 reads as two decimals on its own, four beside a four-decimal label."""
    assert S.molecule_decimals([375.0709, 375.07]) == 4 and S.molecule_decimals([375.07]) == 2 and S.molecule_decimals([]) is None
    assert S.molecule_decimals([375.0709, 611.1234567]) is None  # a value beyond MAX_DECIMALS: a high-precision export, no term
    two = S.windows_of([("[M+H]+", 375.0709), ("[M+H]+", 375.07)])
    assert two.half.tolist() == pytest.approx([S.neutral_mass(375.0709, "[M+H]+") * 1e-5 + 0.00005, S.neutral_mass(375.07, "[M+H]+") * 1e-5 + 0.00005])
    one = S.windows_of([("[M+H]+", 375.07)])
    assert one.half[0] == pytest.approx(S.neutral_mass(375.07, "[M+H]+") * 1e-5 + 0.005)
    declared = S.windows_of([("[M+H]+", 375.07)], decimals=4)
    assert declared.half[0] == pytest.approx(S.neutral_mass(375.07, "[M+H]+") * 1e-5 + 0.00005)
    assert S.windows_of([("[M+H]+", 375.07)], decimals=9).half[0] == pytest.approx(S.neutral_mass(375.07, "[M+H]+") * 1e-5)  # beyond MAX_DECIMALS: no term
    assert S.half_width(375.07, "[M+H]+", 10.0, decimals=4) == pytest.approx(S.neutral_mass(375.07, "[M+H]+") * 1e-5 + 0.00005)


@pytest.mark.slow
def test_windows_are_clamped_to_the_enumerators_range():
    w = S.windows_of([("[M+H]+", 1261.0)], decimals=0)  # a neutral mass of 1,259.99 Da with a 50 mDa term straddles TABLE_MAX: cut there
    assert len(w.starts) == 1 and w.ends[0] == D.TABLE_MAX and w.starts[0] < w.ends[0]
    r = S.enumerate_molecule([("[M+H]+", 1261.0)], decimals=0)  # and the enumerator does not raise
    assert len(r.mass) > 0 and ((r.mass >= w.starts[0]) & (r.mass < w.ends[0])).all()
    beyond = S.enumerate_molecule([("[M-2H2O+H]+", 1240.0)], decimals=0)  # a neutral mass of 1,275 Da: no window, no formulas, no error
    assert len(beyond.starts) == 0 and len(beyond.mass) == 0


def test_merge_windows_with_unequal_widths():
    lo, hi = S.merge_windows([10.0, 10.5, 20.0, 19.9], [11.0, 12.0, 21.0, 20.0])
    assert lo.tolist() == [10.0, 19.9] and hi.tolist() == [12.0, 21.0]
    lo, hi = S.merge_windows([5.0, 1.0], [6.0, 2.0])
    assert lo.tolist() == [1.0, 5.0] and hi.tolist() == [2.0, 6.0]
    assert len(S.merge_windows([], [])[0]) == 0


def test_precision_term_recovers_a_rounded_label():
    """A two-decimal label 15 ppm off: inside the window with the term, outside without."""
    m = mass(RUTIN)
    label = round(precursor_mz(m, "[M+H]+") + 0.0093, 2)  # 611.17: the true m/z is 611.1607, the label rounds 15 ppm high
    assert S.decimals_of(label) == 2
    with_term = S.enumerate_molecule([("[M+H]+", label)], 10.0)
    plain = S.enumerate_molecule([("[M+H]+", label)], 10.0, precision=False)
    assert RUTIN in R.formula_strings(with_term.counts) and RUTIN not in R.formula_strings(plain.counts)
    assert with_term.half[0] > plain.half[0] and len(with_term.mass) > len(plain.mass)
    assert all(((x >= a) & (x < b)).any() for x, a, b in zip(with_term.mass, [with_term.starts] * len(with_term.mass), [with_term.ends] * len(with_term.mass)))


def write_spectra(path: Path) -> list[str]:
    m_r, m_f = mass(RUTIN), mass(FAMOTIDINE)
    rows = [("m1", "[M+H]+", precursor_mz(m_r * (1 + 2e-6), "[M+H]+")), ("m1", "[M+Na]+", precursor_mz(m_r, "[M+Na]+")),
            ("m2", "[M-H]-", precursor_mz(m_f * (1 - 1e-6), "[M-H]-")), ("m2", "[M+ACN+H]+", 400.0),  # a cluster ion: dropped
            ("m3", "[M+CH3COONa-H]-", 300.0),  # only an unusable spectrum: a summary row and no formulas
            ("m4", "[M+H]+", precursor_mz(m_r * (1 + 2e-6), "[M+H]+"))]  # excluded by --exclude below
    pd.DataFrame(rows, columns=["molecule_id", "adduct", "precursor_mz"]).assign(spectrum_id=lambda d: np.arange(len(d))).to_parquet(path, index=False)
    return ["m1", "m2", "m3"]


def test_run_writes_the_three_outputs_and_is_deterministic(tmp_path):
    spectra = tmp_path / "spectra.parquet"
    kept = write_spectra(spectra)
    (tmp_path / "exclude.txt").write_text("m4\n")
    rec = S.run(spectra, tmp_path / "out", ppm=10.0, exclude=tmp_path / "exclude.txt", processes=1, log=lambda *_: None)
    f = S.read_formulas(tmp_path / "out").to_pandas()
    mols = pd.read_parquet(tmp_path / "out" / "molecules.parquet").set_index("molecule_id")
    assert list(mols.index) == kept and mols.loc["m3", "n_formulas"] == 0 and mols.loc["m3", "n_spectra"] == 0 and mols.loc["m3", "n_dropped"] == 1
    assert mols.loc["m2", "n_dropped"] == 1 and mols.loc["m1", "n_spectra"] == 2 and len(mols.loc["m1", "window_lo"]) == 1
    assert mols.loc["m1", "n_parts"] == 1 and mols.loc["m3", "n_parts"] == 0 and len(S.part_files(tmp_path / "out")) == rec["counts"]["parts"] == 1
    assert list(f.columns) == S.COLUMNS and set(f.molecule_id) == {"m1", "m2"} and f.formula_key.dtype == np.uint64
    assert (R.pack_keys(f[list(R.ELEMENTS)].to_numpy()) == f.formula_key.to_numpy()).all()  # the key is the counts
    key = lambda formula: R.pack_keys(counts(formula))[0]  # noqa: E731
    assert key(RUTIN) in set(f[f.molecule_id == "m1"].formula_key) and key(FAMOTIDINE) in set(f[f.molecule_id == "m2"].formula_key)
    assert RUTIN in R.formula_strings(f[f.molecule_id == "m1"][list(R.ELEMENTS)].to_numpy())
    assert (f.groupby("molecule_id").size() == mols.n_formulas.loc[["m1", "m2"]]).all()
    assert (f.rdbe >= 0).all() and (f.n_spectra >= 1).all() and (f.ppm_nearest.abs() <= 10 + 1e-6).all()
    assert f.ppm.abs().max() > 10  # against the consensus mass a formula may sit beyond the half-width: the windows are per spectrum
    assert rec["counts"]["unknown_adduct"] == 2 and rec["counts"]["molecules_excluded"] == 1 and rec["counts"]["molecules"] == 3 and rec["counts"]["formulas"] == len(f)
    assert rec["config"]["ppm"] == 10.0 and rec["config"]["cap"] is None and rec["config"]["limits"]["C"] is None
    assert rec["config"]["precision_term"] is True and rec["config"]["precision_cap_da"] == S.PRECISION_CAP_DA
    assert mols.loc["m1", "half_widths_da"].tolist() == pytest.approx([mass(RUTIN) * 1e-5 * (1 + 2e-6), mass(RUTIN) * 1e-5])  # computed labels: no term
    plain = S.run(spectra, tmp_path / "plain", ppm=10.0, exclude={"m4"}, processes=1, log=lambda *_: None, precision=False)
    assert plain["config"]["precision_term"] is False and "plus half" not in plain["config"]["window"]
    pd.testing.assert_frame_equal(S.read_formulas(tmp_path / "plain").to_pandas(), f)  # no rounded label in this input: the same table
    declared = S.run(spectra, tmp_path / "declared", ppm=10.0, exclude={"m4"}, processes=1, log=lambda *_: None, precision_decimals=4)
    assert declared["config"]["precision_decimals"] == 4 and declared["config"]["precision_inference"] == "declared"
    assert rec["config"]["precision_decimals"] is None and rec["config"]["precision_inference"].startswith("per molecule")
    assert rec["counts"]["spectra"] == 5 and rec["counts"]["spectra_in_file"] == 6  # the excluded molecule's spectrum is not counted
    for bad in ({"ppm": 0.0}, {"chunk_rows": 0}, {"precision_decimals": -1}):
        with pytest.raises(ValueError):
            S.run(spectra, tmp_path / "bad", processes=1, log=lambda *_: None, **bad)
    schema = pq.read_schema(S.part_files(tmp_path / "out")[0])
    assert schema.equals(S.SCHEMA) and json.loads((tmp_path / "out" / "record.json").read_text())["counts"]["formulas"] == len(f)
    S.run(spectra, tmp_path / "again", ppm=10.0, exclude={"m4"}, processes=1, log=lambda *_: None)
    pd.testing.assert_frame_equal(S.read_formulas(tmp_path / "again").to_pandas(), f)


def rows_of(out) -> set:
    f = S.read_formulas(out, ["molecule_id", "formula_key"]).to_pandas()
    return set(zip(f.molecule_id, f.formula_key))


def test_run_with_processes_and_small_parts_matches_one_process(tmp_path):
    """Processes and part sizes change the layout, never the rows: one part on one process against many parts
    (every window cut into slices, molecules in their own parts) on two."""
    spectra = tmp_path / "spectra.parquet"
    write_spectra(spectra)
    one = S.run(spectra, tmp_path / "one", ppm=10.0, processes=1, log=lambda *_: None)
    many = S.run(spectra, tmp_path / "many", ppm=10.0, processes=2, chunk_rows=50, log=lambda *_: None)
    assert one["counts"]["parts"] == 1 and many["counts"]["parts"] > 10 and many["counts"]["formulas"] == one["counts"]["formulas"]
    assert rows_of(tmp_path / "many") == rows_of(tmp_path / "one")
    mols = pd.read_parquet(tmp_path / "many" / "molecules.parquet").set_index("molecule_id")
    assert mols.loc["m1", "n_parts"] > 1 and (mols.n_formulas == pd.read_parquet(tmp_path / "one" / "molecules.parquet").set_index("molecule_id").n_formulas).all()
    f = S.read_formulas(tmp_path / "many").to_pandas()
    assert (f.n_spectra >= 1).all() and (f.ppm_nearest.abs() <= 10 + 1e-6).all()  # the evidence columns do not depend on the slicing


def test_plan_parts_groups_small_and_slices_large():
    w_small = S.windows_of([("[M+H]+", precursor_mz(300.1, "[M+H]+"))])
    w_big = S.windows_of([("[M+H]+", precursor_mz(1100.4, "[M+H]+"))])
    assert S.estimate_rows(w_small.starts, w_small.ends) < 1000 < S.estimate_rows(w_big.starts, w_big.ends)
    plan = S.plan_parts({"a": w_small, "b": w_small, "z": w_big, "c": w_small}, chunk_rows=1_000_000)
    assert [m for part in plan[:1] for m, _ in part] == ["a", "b", "c"]  # the small ones grouped, in molecule_id order
    slices = [items for items in plan[1:]]
    assert all(len(items) == 1 and items[0][0] == "z" for items in slices) and len(slices) > 1
    edges = [(lo, hi) for items in slices for _, ws in items for lo, hi in ws]
    assert edges[0][0] == w_big.starts[0] and edges[-1][1] == w_big.ends[0] and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    assert S.plan_parts({"e": S.windows_of([])}) == []


def test_elements_option_drops_elements(tmp_path):
    spectra = tmp_path / "spectra.parquet"
    write_spectra(spectra)
    S.run(spectra, tmp_path / "out", ppm=10.0, elements="CHNO", processes=1, log=lambda *_: None)
    f = S.read_formulas(tmp_path / "out").to_pandas()
    strings = set(R.formula_strings(f[list(R.ELEMENTS)].to_numpy()))
    assert (f[["P", "S", "F", "Cl", "Br", "I"]] == 0).all().all() and FAMOTIDINE not in strings and RUTIN in strings


def test_spectra_outside_the_enumerators_range_are_dropped_and_counted(tmp_path):
    """A window beyond decompose.TABLE_MAX (a doubly charged label at a high m/z) or at or below zero (a precursor under
    its adduct's own mass) would make the enumerator raise and abort the run: the spectrum is dropped and counted, its
    molecule keeps its other spectra."""
    assert S.neutral_mass(700.3, "[M+2H]2+") > D.TABLE_MAX and S.neutral_mass(20.0, "[M+Cl]-") < 0
    assert not S.in_range(700.3, "[M+2H]2+") and not S.in_range(20.0, "[M+Cl]-") and S.in_range(precursor_mz(mass(RUTIN), "[M+H]+"), "[M+H]+")
    top = precursor_mz(D.TABLE_MAX, "[M+H]+")  # a neutral mass at the table's top: its window reaches past it
    assert not S.in_range(top, "[M+H]+") and S.in_range(precursor_mz(D.TABLE_MAX * (1 - 2e-5), "[M+H]+"), "[M+H]+")
    rows = [("x", "[M+H]+", precursor_mz(mass(RUTIN), "[M+H]+")), ("x", "[M+2H]2+", 700.3), ("x", "[M+Cl]-", 20.0), ("y", "[M+H]+", top)]
    spectra = tmp_path / "spectra.parquet"
    pd.DataFrame(rows, columns=["molecule_id", "adduct", "precursor_mz"]).to_parquet(spectra, index=False)
    rec = S.run(spectra, tmp_path / "out", processes=1, log=lambda *_: None)
    mols = pd.read_parquet(tmp_path / "out" / "molecules.parquet").set_index("molecule_id")
    assert rec["counts"]["out_of_range"] == 3 and rec["counts"]["molecules_without_spectra"] == 1
    assert mols.loc["x", "n_spectra"] == 1 and mols.loc["x", "n_dropped"] == 2 and mols.loc["y", "n_formulas"] == 0 and mols.loc["y", "n_dropped"] == 1
    f = S.read_formulas(tmp_path / "out").to_pandas()
    assert set(f.molecule_id) == {"x"} and R.pack_keys(counts(RUTIN))[0] in set(f.formula_key)


# ---------------------------------------------------------------------------------------------------------- recall

def test_recall_attributes_misses():
    from pipeline.formula.recall import cause_of
    assert cause_of("C20H20NO5+", None, float("nan"), [], [], 0.0) == "charged"
    assert cause_of("C25H28N2O4Si", None, float("nan"), [], [], 0.0) == "element set"
    assert cause_of("CH3", counts("CH3"), 0.0, [0.0, 100.0], [100.0, 200.0], 50.0) == "rule: parity"
    m = mass(RUTIN)
    assert cause_of(RUTIN, counts(RUTIN), m, [m - 1.0], [m - 0.5], m - 0.7) == "window"
    assert cause_of(RUTIN, counts(RUTIN), m, [m - 0.01], [m + 0.01], m) == "bug"


def test_recall_attributes_misses_to_the_runs_element_set():
    """A run with a smaller element set (its record's limits) misses a halogenated or sulfur answer by the element set,
    not by a bug in the enumerator; the default run's limits (all None) change nothing."""
    from pipeline.formula.recall import cause_of
    m = mass(FAMOTIDINE)
    chno = {e: (None if e in "CHNO" else 0) for e in R.ELEMENTS}
    assert cause_of(FAMOTIDINE, counts(FAMOTIDINE), m, [m - 0.01], [m + 0.01], m, chno) == "element set"
    assert cause_of(FAMOTIDINE, counts(FAMOTIDINE), m, [m - 0.01], [m + 0.01], m, {e: None for e in R.ELEMENTS}) == "bug"
    assert cause_of(FAMOTIDINE, counts(FAMOTIDINE), m, [m - 0.01], [m + 0.01], m, {**chno, "S": None, "C": 5}) == "limits"
    assert cause_of(FAMOTIDINE, counts(FAMOTIDINE), m, [m - 1.0], [m - 0.5], m, {e: None for e in R.ELEMENTS}) == "window"
