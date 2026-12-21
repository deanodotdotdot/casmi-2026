"""Unit tests of the seven conversions on hand-written records."""
import numpy as np
import pytest

from clean import adducts as A
from clean import energy as E
from clean import instruments as I
from clean.chem import normalize
from clean.peaks import clean_peaks, fingerprint, merge_close

CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
CAFFEINE_MASS = 194.080376


@pytest.mark.parametrize("raw, expected", [
    ("[M+H]+", "[M+H]+"), ("M+H", "[M+H]+"), (" [M+H] + ", "[M+H]+"), ("[M+H]1+", "[M+H]+"), ("[M+H]", "[M+H]+"), ("Caffeine [M+H]+", "[M+H]+"),
    ("[M+H4N]+", "[M+NH4]+"), ("[M+NH3+H]+", "[M+NH4]+"), ("M+NH4", "[M+NH4]+"),
    ("[M+FA-H]-", "[M+CH2O2-H]-"), ("M+FA-", "[M+CH2O2-H]-"), ("[M+HCOO]-", "[M+CH2O2-H]-"), ("[M+CHO2]-", "[M+CH2O2-H]-"), ("[M+HCOOH-H]-", "[M+CH2O2-H]-"),
    ("[M+CH3COO]-", "[M+C2H4O2-H]-"), ("[M+HAc-H]-", "[M+C2H4O2-H]-"), ("M+Cl-", "[M+Cl]-"), ("M+Cl", "[M+Cl]-"), ("M-H", "[M-H]-"), ("M-H-", "[M-H]-"),
    ("[M+H-H2O]+", "[M-H2O+H]+"), ("[M-HO]+", "[M-H2O+H]+"), ("M-H2O+H", "[M-H2O+H]+"), ("[M-H3O2]+", "[M-2H2O+H]+"), ("[M-H5O3]+", "[M-3H2O+H]+"),
    ("[M+2H]++", "[M+2H]2+"), ("[M+2H]+", "[M+2H]2+"), ("M+2H", "[M+2H]2+"), ("[M-2H]--", "[M-2H]2-"), ("[M-H2]2-", "[M-2H]2-"), ("[Cat]+", "[M]+"), ("M+", "[M]+"), ("[M]+*", "[M]+"),
    ("2M-2H+Na", "[2M+Na-2H]-"), ("[M+HNa]2+", "[M+H+Na]2+"), ("M+H+Na", "[M+H+Na]2+"), ("M+TFA-H", "[M+C2F3O2]-"), ("[M+C2HF3O2-H]-", "[M+C2F3O2]-"),
    ("2M+Na", "[2M+Na]+"), ("[2M+HCOO]-", "[2M+CH2O2-H]-"),
    # not an ion of the intact molecule
    ("[M+CH3COO]-/[M-CH3]-", None), ("[M+O+H]+", None), ("[M-NH3+H]+", None), ("[M+CH3COONa-H]-", None), ("[M+ACN+H]+", None), ("[M-CH3]-", None),
    ("[M+Na-H]+", None), ("[M-H2O]+", None), ("", None), (None, None), ("Unknown", None),
])
def test_norm_adduct(raw, expected):
    assert A.norm_adduct(raw) == expected


def test_precursor_arithmetic():
    assert A.precursor_mz(CAFFEINE_MASS, "[M+H]+") == pytest.approx(195.087652, abs=1e-5)
    assert A.precursor_mz(CAFFEINE_MASS, "[M+Na]+") == pytest.approx(217.069594, abs=1e-5)
    assert A.precursor_mz(CAFFEINE_MASS, "[M-H]-") == pytest.approx(193.073100, abs=1e-5)
    assert A.precursor_mz(CAFFEINE_MASS, "[2M+H]+") == pytest.approx(389.168028, abs=1e-5)
    assert A.precursor_mz(CAFFEINE_MASS, "[M+2H]2+") == pytest.approx(98.047464, abs=1e-5)
    assert A.precursor_mz(CAFFEINE_MASS, "[M+CH2O2-H]-") == pytest.approx(239.078579, abs=1e-5)
    assert abs(A.ppm_error(195.0877, CAFFEINE_MASS, "[M+H]+")) < 1
    assert A.ppm_error(195.0897, CAFFEINE_MASS, "[M+H]+") > 10
    assert A.polarity("[M+H]+") == "positive" and A.polarity("[M+Cl]-") == "negative" and A.charge("[M+2H]2+") == 2


def test_infer_adduct():
    assert A.infer_adduct(CAFFEINE_MASS, 195.0877, "positive") == "[M+H]+"
    assert A.infer_adduct(CAFFEINE_MASS, 195.0877, None) == "[M+H]+"
    assert A.infer_adduct(CAFFEINE_MASS, 217.0696, None) == "[M+Na]+"
    assert A.infer_adduct(CAFFEINE_MASS, 195.0877, "negative") is None
    assert A.infer_adduct(CAFFEINE_MASS, 300.0, None) is None


def test_normalize_structure():
    c = normalize(CAFFEINE)
    assert c["inchikey14"] == "RYYVLZVUVIJVGH" and c["molecule_key"] == "RYYVLZVUVIJVGH" and c["molecular_formula"] == "C8H10N4O2"
    assert c["exact_mass"] == pytest.approx(CAFFEINE_MASS, abs=1e-5) and c["formal_charge"] == 0 and c["n_fragments"] == 1
    salt = normalize("Cn1cnc2c1c(=O)n(C)c(=O)n2C.Cl")  # the counter-ion goes
    assert salt["normalized_smiles"] == c["normalized_smiles"] and salt["n_fragments"] == 2
    stereo = normalize("C[C@H](N)C(=O)O")  # stereo removed, same key as the flat SMILES
    assert "@" not in stereo["normalized_smiles"] and stereo["inchikey14"] == normalize("CC(N)C(=O)O")["inchikey14"]
    charged = normalize("C[N+](C)(C)CC(=O)[O-]")  # zwitterion: charges kept, net zero
    assert "+" in charged["normalized_smiles"] and charged["formal_charge"] == 0
    cation = normalize("C[N+](C)(C)C")
    assert cation["formal_charge"] == 1
    assert normalize("InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3")["inchikey14"] == "RYYVLZVUVIJVGH"
    assert normalize("not a smiles") is None and normalize("") is None and normalize(None) is None
    # keto-enol tautomers: standard InChI keeps them apart, the scorer's canonical tautomer merges them
    a, b = normalize("CC(=O)CC(=O)C"), normalize("CC(O)=CC(=O)C")
    assert a["inchikey14"] != b["inchikey14"] and a["molecule_key"] == b["molecule_key"]


def test_energy_rules():
    assert E.parse("40", "general", 400.0) == (None, "unknown")  # bare number: units unknown, no value (train's convention)
    assert E.parse("10 eV", "general", 400.0) == ([10.0], "eV")
    assert E.parse("45 V", "general", 400.0) == ([45.0], "V")
    assert E.parse("30%", "general", 500.0) == ([30.0], "NCE")
    assert E.parse("30 % (nominal)", "general", 428.23, 1) == ([25.7], "NCE")
    assert E.parse("10(NCE)", "general", 500.0) == ([10.0], "NCE")
    assert E.parse("Ramp 20%-70% (nominal)", "general", 341.1616) == ([13.6, 47.8], "NCE")
    assert E.parse("Ramp 20-40 V", "general", 341.0) == ([20.0, 40.0], "V")
    assert E.parse("15, 30, 45, 60, 70 or 90 (nominal)", "general", 300.0) == (None, "unknown")
    assert E.parse("0eV", "general", 300.0) == (None, "unknown")
    assert E.parse("3 kV", "general", 300.0) == (None, "unknown")
    assert E.parse("[20.0]", "ev", 300.0) == ([20.0], "eV")
    assert E.parse("[20.0, 40.0, 60.0]", "ev", 300.0) == ([20.0, 40.0, 60.0], "eV")
    assert E.parse("10 eV (absolute)", "ev", 300.0) == ([10.0], "eV")
    assert E.parse("[40.0]", "v", 300.0) == ([40.0], "V")
    assert E.parse("30.0", "nce", 308.09108) == ([18.5], "NCE")
    assert E.parse("NCE25", "nce", 500.0) == ([25.0], "NCE")
    assert E.parse("10 V", "vfnpl", 220.0) == ([10.0], "V") and E.parse("35HCD", "vfnpl", 500.0) == ([35.0], "NCE") and E.parse("35", "vfnpl", 500.0) == (None, "unknown")
    assert E.parse("[20.0]", "cembio", 343.0, 1, "ESI(-)-QTOF Agilent 6546") == ([20.0], "eV")
    assert E.parse("30", "cembio", 500.0, 1, "Thermo QExactive HF") == ([30.0], "NCE")
    assert E.parse("stepped HCD collision energy 20–40–60%", "cembio", 500.0, 1, "Orbitrap ID-X") == ([20.0, 40.0, 60.0], "NCE")
    assert E.parse(None, "general", 300.0) == (None, "unknown") and E.parse("40", "none", 300.0) == (None, "unknown")
    # charge factor, as train applies it
    assert E.nce_to_ev(30, 500, 1) == 30.0 and E.nce_to_ev(30, 500, 2) == 27.0 and E.nce_to_ev(30, 500, 3) == 25.5
    assert E.parse("15,30,45 (NCE)", "general", 148.0939, 2) == ([4.0, 8.0, 12.0], "NCE")
    assert E.bucket([13.6, 47.8]) == (15, 50) and E.bucket(None) == "unknown" and E.bucket([22.4]) == (20,)


def test_clean_peaks():
    mz = np.array([300.0, 100.0, 200.0, 150.0, 400.5, 100.0005, 120.0])
    it = np.array([10.0, 1000.0, 0.5, 50.0, 30.0, 5.0, 0.0])
    res = clean_peaks(mz, it, precursor_mz=398.0)
    mz2, it2, n_raw, disc = res
    assert n_raw == 7
    assert list(mz2) == sorted(mz2)
    assert it2.max() == 1.0
    assert 400.5 not in mz2  # above precursor + 2
    assert 200.0 not in mz2  # below 0.1 % of the base peak
    assert 120.0 not in mz2  # zero intensity
    assert abs(mz2[0] - 100.0) < 0.001 and len(mz2) == 3  # 100.0005 merged into the base peak (5 ppm)
    assert it2[0] == 1.0 and abs(disc - (0.5 + 30.0) / (10 + 1000 + 0.5 + 50 + 30 + 5)) < 1e-9
    # cap keeps the strongest
    big = clean_peaks(np.arange(1000, dtype=float) + 100, np.arange(1000, dtype=float) + 1, None)
    assert len(big[0]) == 300 and big[1].max() == 1.0 and big[0][0] == 800.0
    assert clean_peaks(np.array([]), np.array([]), None) is None
    assert clean_peaks(np.array([100.0]), np.array([0.0]), None) is None
    # merge: two resolved peaks inside a close run stay separate, a ragged profile run collapses
    m, i = merge_close(np.array([200.000, 200.002, 200.004, 200.006, 200.008]), np.array([10.0, 100.0, 2.0, 80.0, 5.0]), 20.0)
    assert len(m) == 2 and i.sum() == 197.0
    m, i = merge_close(np.array([200.000, 200.002, 200.004]), np.array([10.0, 100.0, 10.0]), 20.0)
    assert len(m) == 1 and abs(m[0] - 200.002) < 1e-6 and i[0] == 120.0
    assert fingerprint(np.array([100.0, 200.0]), np.array([1.0, 0.5])) == fingerprint(np.array([100.001, 200.004]), np.array([1.0, 0.504]))


def test_instruments():
    for text, cls in [("timsTOF", "timsTOF"), ("ToF", "timsTOF"), ("Orbitrap", "Orbitrap"), ("LC-ESI-ITFT", "Orbitrap"), ("ESI-QFT", "Orbitrap"), ("Q Exactive Plus", "Orbitrap"),
                      ("Orbitrap IQ-X (FSN50175), Thermo Scientific; LC-ESI-ITFT", "Orbitrap"), ("LC-ESI-QTOF", "QTOF"), ("qTof; ZENOTOF7600", "QTOF"), ("ESI-TOF; maXis HD", "QTOF"),
                      ("SCIEX ZenoTOF 7600 (qTof)", "QTOF"), ("LC-ESI-QQ", "QQQ"), ("Flow-injection QqQ/MS", "QQQ"), ("Quattro_QQQ:10eV", "QQQ"), ("LC-ESI-Q", "QQQ"),
                      ("Linear Ion Trap", "ion trap"), ("LC-ESI-IT", "ion trap"), ("QIT", "ion trap"), ("Thermo Finnigan LTQ", "ion trap"), ("DI-ESI-LTQ-FT-ICR", "FT-ICR"),
                      (None, "unknown"), ("", "unknown"), ("FAB-EBEB", "unknown")]:
        assert I.instrument_class(text) == cls, text
    assert I.instrument_class(None, "Orbitrap") == "Orbitrap"
    for text, excluded in [("EI-B", True), ("CI-B", True), ("GC-EI-TOF", True), ("GC-APCI-QTOF", True), ("APCI-ITFT", False), ("LC-APCI-QFT", False), ("LC-ESI-QFT", False),
                           ("FAB-EBEB", False), ("MALDI-TOFTOF", False), ("SI-BE", True), ("FD-B", True), (None, False)]:
        assert I.ionisation_excluded(text) == excluded, text
    assert I.activation("HCD", "Orbitrap") == ("HCD", None) and I.activation("CID", "Orbitrap") == ("CID", None)
    assert I.activation("CID", "ion trap") == ("CID", "ion_trap_cid") and I.activation(None, "ion trap") == ("CID", "ion_trap_cid")
    assert I.activation("CID", "Orbitrap", "Orbitrap IQ-X (FSN50175), Thermo Scientific; LC-ESI-ITFT") == ("CID", "ion_trap_cid")
    assert I.activation("HCD", "Orbitrap", "Orbitrap IQ-X; LC-ESI-ITFT") == ("HCD", None) and I.activation(None, "Orbitrap", "LC-ESI-ITFT") == ("HCD", None)
    assert I.activation(None, "timsTOF") == ("CID", None) and I.activation(None, "Orbitrap") == ("HCD", None) and I.activation(None, "unknown") == ("unknown", None)
    assert I.activation_excluded("EAD") and I.activation_excluded("UVPD") and not I.activation_excluded("HCD") and not I.activation_excluded(None)
