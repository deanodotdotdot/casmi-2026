"""predict/scorers/isdb.py and its index (results/rankers/isdb/README.md): the index build on a toy MGF (one-peak
predictions dropped, keys from SMILES or InChI, duplicates, the tier-A map through the metric key, the key cache's
check), the shipped index's manifest, the adduct handling (which spectra meet which prediction, below which cut), NaN
for every row the list holds as tier B (a retiered answer included), the within-list and within-formula ranks, and
order invariance."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import CL, HCOOH, NH4, PROTON
from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import isdb as I
from predict.scorers.glacier._scorer import cosine

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
KAEMPFEROL = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
LUTEOLIN = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O6, kaempferol's isomer
ETHANOL = "CCO"


def key(smiles: str) -> str:
    from benchmark.scorer import key_and_composition
    return key_and_composition(smiles)[0]


# ------------------------------------------------------------------------------------------------- the scorer, toy index

PEAKS = {  # metric key's toy predictions: polarity -> (mz, intensity)
    "Q": {1: ([153.018, 229.050, 257.045, 303.050], [40.0, 20.0, 30.0, 100.0]), -1: ([151.003, 178.998, 301.035], [100.0, 60.0, 50.0])},
    "K": {1: ([153.018, 213.055, 287.055], [80.0, 30.0, 100.0])},
    "L": {1: ([135.044, 153.018, 287.055], [50.0, 100.0, 70.0]), -1: ([133.029, 151.003, 285.040], [70.0, 40.0, 100.0])},
}
TIER_A = {"KEYQ": "Q", "KEYK": "K", "KEYL": "L"}  # candidate key -> metric key; KEYE (ethanol) has no prediction


def write_index(d) -> None:
    rows = [(k, p, mz, it) for k, v in PEAKS.items() for p, (mz, it) in v.items()]
    pq.write_table(pa.table({"metric_key": [r[0] for r in rows], "polarity": pa.array([r[1] for r in rows], pa.int8()),
                             "inchikey": ["X"] * len(rows), "precursor_mz": [0.0] * len(rows),
                             "mz": pa.array([r[2] for r in rows], pa.list_(pa.float32())), "intensity": pa.array([r[3] for r in rows], pa.list_(pa.float32()))}),
                   d / I.SPECTRA)
    pq.write_table(pa.table({"candidate_key": list(TIER_A), "metric_key": list(TIER_A.values())}), d / I.TIER_A)


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    write_index(tmp_path)
    monkeypatch.setattr(I, "LOCAL_DIR", tmp_path)
    s = I.IsdbScorer()
    s.prepare(Context("benchmark", processes=1, log=lambda m: None))
    return s


def spectra(*rows) -> pd.DataFrame:
    return pd.DataFrame([{"ms2_mzs": np.array(mz, float), "ms2_normalized_intensities": np.array(it, float), "precursor_mz": p, "adduct": a}
                         for mz, it, p, a in rows])


POS = ([153.0181, 229.0499, 257.0451, 287.0549, 303.0498], [0.4, 0.2, 0.3, 0.05, 1.0], 303.0499, "[M+H]+")  # quercetin-like [M+H]+
NEG_CL = ([151.0031, 178.9979, 285.0405, 301.0354], [1.0, 0.6, 0.1, 0.5], 301.0354 + CL + PROTON, "[M+Cl]-")
NA = ([153.018, 303.050], [1.0, 1.0], 325.0319, "[M+Na]+")


def test_contract():
    s = load("isdb")
    assert s.columns == ("isdb_cos", "isdb_cos_max", "isdb_cos_rank", "isdb_cos_gap", "isdb_cos_z", "isdb_cos_frank", "isdb_n")
    assert set(I.FAMILY) == {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"}
    assert {a for a, p in I.FAMILY.items() if p == 1} == {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"}


def test_adduct_cuts_and_polarity():
    mz, it = np.array([50.0, 100.0, 200.0, 290.0, 300.0]), np.array([0.001, 0.5, 1.0, 0.3, 0.2])
    cases = {"[M+H]+": (1, 300.0), "[M+NH4]+": (1, 300.0 - (NH4 - PROTON)), "[M-H2O+H]+": (1, 300.0), "[M-2H2O+H]+": (1, 300.0),
             "[M-H]-": (-1, 300.0), "[M+CH2O2-H]-": (-1, 300.0 - HCOOH), "[M+Cl]-": (-1, 300.0 - CL - PROTON), "[M-H2O-H]-": (-1, 300.0)}
    for a, (pol, ion) in cases.items():
        got = I.measured_of(mz, it, 300.0, a)
        assert got is not None and got[0] == pol and abs(got[1].cut - (ion - 1.5)) < 1e-9, a
        assert got[1].mz.max() <= got[1].cut and 50.0 not in got[1].mz  # below the cut; the 0.1 % peak under the floor
        assert abs(np.linalg.norm(got[1].w) - 1) < 1e-12
    for a in ("[M+Na]+", "[M+K]+", "[2M+H]+", "[M]+", None):
        assert I.measured_of(mz, it, 300.0, a) is None, a
    assert I.measured_of(mz, it, np.nan, "[M+H]+") is None and I.measured_of([], [], 300.0, "[M+H]+") is None


def test_scorer_adducts_and_values(scorer):
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    rows = spectra(POS, NEG_CL, NA)
    keys, smiles = ["KEYQ", "KEYK", "KEYL", "KEYE"], [QUERCETIN, KAEMPFEROL, LUTEOLIN, ETHANOL]
    m = MoleculeInput("m", rows, keys, smiles, tier_b=[0.0, 0.0, 0.0, 0.0])
    X = check_output(scorer, [m], scorer.score([m], ctx))["m"]
    c = {n: i for i, n in enumerate(I.COLUMNS)}
    pos, neg = I.measured_of(*POS), I.measured_of(*NEG_CL)
    exp = {}
    for k, mk in (("KEYQ", "Q"), ("KEYK", "K"), ("KEYL", "L")):
        v = [cosine(pos[1], np.array(PEAKS[mk][1][0], float), np.array(PEAKS[mk][1][1], float))]
        if -1 in PEAKS[mk]:  # the chloride spectrum meets the [M-H]- prediction below the [M-H]- ion
            v.append(cosine(neg[1], np.array(PEAKS[mk][-1][0], float), np.array(PEAKS[mk][-1][1], float)))
        exp[k] = v
    for i, k in enumerate(keys[:3]):
        assert abs(X[i, c["isdb_cos"]] - np.mean(exp[k])) < 1e-6 and abs(X[i, c["isdb_cos_max"]] - max(exp[k])) < 1e-6
        assert X[i, c["isdb_n"]] == len(exp[k])  # the [M+Na]+ spectrum is never compared
    assert X[0, c["isdb_n"]] == 2 and X[1, c["isdb_n"]] == 1 and X[0, c["isdb_cos"]] > 0.9  # the quercetin-like spectra meet Q's predictions
    assert np.isnan(X[3]).all()  # no prediction for ethanol's key
    # within the list: rank, gap and z over the valued rows; within the formula group (kaempferol and luteolin are C15H10O6)
    v = X[:3, c["isdb_cos"]]
    assert X[0, c["isdb_cos_rank"]] == 1 and X[0, c["isdb_cos_gap"]] == pytest.approx(v[0] - max(v[1:]))
    assert np.allclose(X[:3, c["isdb_cos_z"]], (v - v.mean()) / v.std())
    assert X[0, c["isdb_cos_frank"]] == 1  # alone in C15H10O7
    assert sorted(X[1:3, c["isdb_cos_frank"]].tolist()) == [1.0, 2.0] and X[1 + int(np.argmax(v[1:3])), c["isdb_cos_frank"]] == 1
    # only a [M+Na]+ spectrum: nothing comparable
    m2 = MoleculeInput("m2", spectra(NA), keys, smiles, tier_b=[0.0] * 4)
    assert np.isnan(scorer.score([m2], ctx)["m2"]).all()
    # a negative spectrum only: the candidates without an [M-H]- prediction get NaN
    m3 = MoleculeInput("m3", spectra(NEG_CL), keys, smiles, tier_b=[0.0] * 4)
    X3 = scorer.score([m3], ctx)["m3"]
    assert not np.isnan(X3[0, 0]) and np.isnan(X3[1]).all() and not np.isnan(X3[2, 0]) and X3[0, c["isdb_n"]] == 1


def test_tier_b_rows_get_nan(scorer):
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    rows = spectra(POS, NEG_CL)
    keys, smiles = ["KEYQ", "KEYQ", "KEYK", "KEYL"], [QUERCETIN, QUERCETIN, KAEMPFEROL, LUTEOLIN]
    m = MoleculeInput("m", rows, keys, smiles, tier_b=[1.0, 0.0, 0.0, np.nan])
    X = check_output(scorer, [m], scorer.score([m], ctx))["m"]
    assert np.isnan(X[0]).all()  # the same key held as tier B (a retiered answer): NaN in every column
    assert not np.isnan(X[1, 0]) and not np.isnan(X[2, 0])
    assert np.isnan(X[3]).all()  # an unknown tier: NaN
    # the tier-B copy does not count among the list's valued rows
    mA = MoleculeInput("m", rows, ["KEYQ", "KEYK"], [QUERCETIN, KAEMPFEROL], tier_b=[0.0, 0.0])
    XA = scorer.score([mA], ctx)["m"]
    np.testing.assert_array_equal(X[1:3], XA)
    # every row tier B: all NaN (a real tier-B list at serving)
    mb = MoleculeInput("m", rows, keys, smiles, tier_b=[1.0] * 4)
    assert np.isnan(scorer.score([mb], ctx)["m"]).all()
    with pytest.raises(ValueError):  # no tiers: the scorer refuses rather than guess
        scorer.score([MoleculeInput("m", rows, keys, smiles)], ctx)
    with pytest.raises(ValueError):
        scorer.score([MoleculeInput("m", rows, keys, smiles, tier_b=[0.0])], ctx)
    assert scorer.score([MoleculeInput("e", rows, [], [], tier_b=[])], ctx)["e"].shape == (0, len(I.COLUMNS))


def test_order_invariance(scorer):
    ctx = Context("benchmark", processes=1, log=lambda m: None)
    rows = spectra(POS, NEG_CL, NA)
    keys, smiles, tb = ["KEYQ", "KEYK", "KEYL", "KEYE", "KEYK"], [QUERCETIN, KAEMPFEROL, LUTEOLIN, ETHANOL, KAEMPFEROL], [0.0, 0.0, 0.0, 0.0, 1.0]
    X = scorer.score([MoleculeInput("m", rows, keys, smiles, tier_b=tb)], ctx)["m"]
    fresh = I.IsdbScorer()
    fresh.index = scorer.index
    for perm in ([4, 2, 0, 3, 1], [1, 0, 4, 3, 2]):
        m2 = MoleculeInput("m", rows, [keys[i] for i in perm], [smiles[i] for i in perm], tier_b=[tb[i] for i in perm])
        np.testing.assert_array_equal(fresh.score([m2], ctx)["m"], X[perm])
        np.testing.assert_array_equal(scorer.score([m2], ctx)["m"], X[perm])
    rows2 = rows.iloc[[2, 1, 0]].reset_index(drop=True)  # the spectra's order changes the mean only by rounding
    X2 = I.IsdbScorer()
    X2.index = scorer.index
    np.testing.assert_allclose(X2.score([MoleculeInput("m", rows2, keys, smiles, tier_b=tb)], ctx)["m"], X, rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------------------------------ the index

MGF = """BEGIN IONS
IONMODE={mode}
ADDUCT={adduct}
SMILES={smiles}
INCHI={inchi}
INCHIKEY={ik}
NUM_PEAKS={n}
PRECURSOR_MZ={prec}
{peaks}END IONS

"""


def mgf(mode, adduct, records) -> str:
    out = []
    for smiles, inchi, ik, peaks in records:
        out.append(MGF.format(mode=mode, adduct=adduct, smiles=smiles, inchi=inchi, ik=ik, n=len(peaks), prec=300.0,
                              peaks="".join(f"{mz} {it} \n" for mz, it in peaks)))
    return "".join(out)


def test_index_build(tmp_path, monkeypatch):
    from rankers.isdb import build_index as B
    q_inchi = "InChI=1S/C15H10O7/c16-7-4-10(19)12-11(5-7)22-15(14(21)13(12)20)6-1-2-8(17)9(18)3-6/h1-5,16-19,21H"
    pos = [(QUERCETIN, q_inchi, "REFJWTPEDVJJIY-UHFFFAOYSA-N", [(303.05, 100.0), (153.018, 40.0), (229.05, 20.0)]),  # unsorted peaks
           ("not a smiles", q_inchi, "REFJWTPEDVJJIY-UHFFFAOYSA-Y", [(303.05, 100.0), (257.045, 30.0)]),  # keyed by its InChI, a duplicate
           (KAEMPFEROL, "", "IYRMWMYZSQPJKC-UHFFFAOYSA-N", [(287.055, 100.0)]),  # one peak: CFM-ID's failure, dropped
           (ETHANOL, "", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", [(47.049, 100.0), (29.039, 10.0)]),
           ("not a smiles", "", "NOKEYNOKEYNOKE-UHFFFAOYSA-N", [(100.0, 1.0), (50.0, 1.0)])]  # no key at all: dropped
    neg = [(QUERCETIN, q_inchi, "REFJWTPEDVJJIY-UHFFFAOYSA-N", [(301.035, 100.0), (151.003, 50.0)])]
    d = tmp_path / "data"
    d.mkdir()
    (d / "pos.mgf").write_text(mgf("positive", "[M+H]+", pos))
    (d / "neg.mgf").write_text(mgf("negative", "[M-H]-", neg))
    out = tmp_path / "build"
    monkeypatch.setattr(B, "ROOT", tmp_path)
    monkeypatch.setattr(B, "FILES", {"pos": d / "pos.mgf", "neg": d / "neg.mgf"})
    monkeypatch.setattr(B, "OUT", out)
    monkeypatch.setattr(B, "DATASET", out / "kaggle_dataset")
    monkeypatch.setattr(B, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(B, "POOL", tmp_path / "pool.parquet")
    monkeypatch.setattr(B, "log", lambda s: None)
    monkeypatch.setattr(B, "git_commit", lambda: "test")
    # the tier-A rows: quercetin under its own key, a tautomer-free alias SMILES of quercetin (same metric key), kaempferol
    # (only a one-peak prediction), ethanol; and a tier-B quercetin row, which the map never holds
    q_alias = "Oc1cc(O)c2c(c1)oc(-c1ccc(O)c(O)c1)c(O)c2=O"
    pool = pd.DataFrame({"molecule_key": ["REFJWTPEDVJJIY", "QALIASQALIASQA", "IYRMWMYZSQPJKC", "LFQSCWFLJHTTHZ", "TIERBTIERBTIER"],
                         "smiles": [QUERCETIN, q_alias, KAEMPFEROL, ETHANOL, QUERCETIN + "."], "tier": ["A", "A", "A", "A", "B"]})
    pool.to_parquet(tmp_path / "pool.parquet", index=False)
    kc = tmp_path / "key_cache.parquet"
    pd.DataFrame({"smiles": [QUERCETIN], "key": [key(QUERCETIN)], "composition": ["C15O7"]}).to_parquet(kc, index=False)
    monkeypatch.setattr(B, "KEY_CACHE", kc)
    for w in ("pos", "neg"):
        doc = B.parse(w)
    assert doc["records"] == 1
    t = pq.read_table(out / "parsed_pos.parquet").to_pandas()
    assert t["n_peaks"].tolist() == [3, 2, 1, 2, 2] and t["mz"][0].tolist() == sorted(t["mz"][0].tolist())
    assert t["mz"][0].dtype == np.float32 and t["intensity"][0].tolist()[0] == pytest.approx(40.0)
    kd = B.keys(processes=1)
    assert kd["how"] == {"smiles": 3, "inchi": 1, "none": 1}
    td = B.tiera(processes=1, check=1)
    assert td["tier_a_rows"] == 4 and td["from_cache"] == 1 and td["computed"] == 3 and td["cache_check"]["sample"] == 1
    man = B.dataset()
    pp = man["per_polarity"]["pos"]
    assert pp["one_peak_dropped"] == 1 and pp["unkeyed_dropped"] == 1 and pp["keys_with_several_records"] == 1 and pp["of_which_peaks_differ"] == 1
    assert pp["distinct_metric_keys"] == 2  # quercetin, ethanol
    ta = pq.read_table(out / "kaggle_dataset" / B.TIER_A).to_pandas()
    assert dict(zip(ta["candidate_key"], ta["metric_key"])) == {"REFJWTPEDVJJIY": key(QUERCETIN), "QALIASQALIASQA": key(QUERCETIN),
                                                                "LFQSCWFLJHTTHZ": key(ETHANOL)}
    idx = I.Index(out / "kaggle_dataset" / B.SPECTRA, out / "kaggle_dataset" / B.TIER_A)
    mz, it = idx.spectrum(key(QUERCETIN), 1)
    assert mz.tolist() == pytest.approx([153.018, 229.05, 303.05]) and it.tolist() == pytest.approx([40.0, 20.0, 100.0])  # the smaller InChIKey kept
    assert idx.spectrum(key(QUERCETIN), -1) is not None and idx.spectrum(key(ETHANOL), -1) is None
    assert idx.spectrum(key(KAEMPFEROL), 1) is None
    assert man["tier_a"]["rows_mapped"] == 3 and man["files"][B.SPECTRA]["md5"]
    # a cached key that disagrees with a recomputation stops the build
    pd.DataFrame({"smiles": [QUERCETIN], "key": ["WRONGWRONGWRON"], "composition": ["C15O7"]}).to_parquet(kc, index=False)
    with pytest.raises(SystemExit):
        B.tiera(processes=1, check=1)


def test_shipped_index_matches_its_manifest():
    d = I.LOCAL_DIR
    if not (d / "isdb_manifest.json").exists():
        pytest.skip("the shipped index is not built (rankers/isdb/build_index.py)")
    import hashlib
    man = json.loads((d / "isdb_manifest.json").read_text())
    for name, f in man["files"].items():
        assert hashlib.md5((d / name).read_bytes()).hexdigest() == f["md5"], name
    idx = I.Index(d / I.SPECTRA, d / I.TIER_A)
    assert len(idx.row) == man["shipped"]["spectra_rows"] and len(idx.metric_key) == man["tier_a"]["rows_mapped"]
    assert all(k in {mk for mk, _ in idx.row} for k in list(idx.metric_key.values())[:1000])
    caffeine = key("Cn1c(=O)c2c(ncn2C)n(C)c1=O")  # in the LOTUS file under both polarities, on its own tier-A row
    assert idx.spectrum(caffeine, 1) is not None and idx.spectrum(caffeine, -1) is not None and idx.metric_key["RYYVLZVUVIJVGH"] == caffeine
    mz, _ = idx.spectrum(caffeine, 1)
    assert np.all(np.diff(mz) >= 0)
    assert idx.spectrum(key(QUERCETIN), 1) is None  # the LOTUS energy-summed file lacks quercetin (README, "The index")
