"""predict/scorers/fragbde.py: frag2's fragments reproduced exactly with their energies, the bond classes on known
bonds, the energy table's provenance fields, the weights, the reduction to frag2's columns when every weight is 1, and
the contract (order independence, NaN where nothing exists, no infinities)."""
import json

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from clean.adducts import PROTON
from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import frag2 as F2
from predict.scorers import fragbde as B

H = F2.H_ATOM
C, O = 12.0, 15.99491461957

SMILES = ["CCO", "CCCO", "OC1CC1", "C1CCCCC1", "CCOC(C)=O", "COc1cc(ccc1O)C=CC(=O)O", "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O",
          "C[C@@H]1O[C@@H](OC2=C(Oc3cc(O)cc(O)c3C2=O)c2ccc(O)c(O)c2)[C@H](O)[C@H](O)[C@H]1O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
          "COP(=O)(O)OCC[N+](C)(C)C", "CS(=O)(=O)c1ccc(Cl)cc1", "BrCc1ccccc1", "COOC", "C" * 70]


@pytest.mark.parametrize("smi", SMILES)
def test_fragments_and_kinds_are_frag2s(smi):
    a, b = F2.structure(smi), B.structure(smi)
    np.testing.assert_array_equal(a.frag, b.frag)
    np.testing.assert_array_equal(a.frag_kind, b.frag_kind)
    assert a.composition == b.composition
    assert len(b.f) == len(b.kw) == len(b.kws) == len(b.weak) == len(b.frag)
    assert np.all((b.f > 0) & (b.f <= 1)) and np.all(b.kw <= b.f + 1e-12) and np.all(b.kws <= b.kw + 1e-12)


def classes(smi):
    m = Chem.MolFromSmiles(smi)
    return [B.bond_class(b) for b in m.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()]


def test_bond_classes_by_hand():
    assert sorted(classes("CCOC(C)=O")) == sorted(["CC_alpha_heteroatom", "CO_alkyl_Oacyl", "CO_acyl_Oalkyl", "CC_alkyl_carboxyl"])
    assert classes("COc1ccccc1") == ["CO_alkyl_Oaryl", "CO_aryl_Oalkyl"]
    assert classes("CCc1ccccc1") == ["CC_benzylic", "CC_alkyl_aryl"]
    assert classes("C=CCC") == ["CC_alkyl_vinyl", "CC_allylic"]
    assert classes("CC(=O)c1ccccc1") == ["CC_alkyl_acyl", "CC_aryl_acyl"]
    assert classes("CNC(C)=O") == ["CN_alkyl", "CN_amide", "CC_alkyl_carboxyl"]
    assert classes("BrCc1ccccc1") == ["CBr_benzylic", "CC_alkyl_aryl"]
    assert classes("CS(C)(=O)=O") == ["CS_sulfone", "CS_sulfone"]
    assert classes("COS(=O)(=O)O") == ["CO_alkyl_Ohetero", "SO_sulfonic", "SO_sulfonic"]
    assert classes("C[N+](=O)[O-]") == ["CN_alkyl_nitro", None]  # the nitro group's terminal O: the default
    assert classes("CO[N+](=O)[O-]")[:2] == ["CO_alkyl_Ohetero", "ON_nitrite_nitrate"]
    assert classes("COOC") == ["CO_alkyl_Operoxy", "OO_dialkyl", "CO_alkyl_Operoxy"]
    assert classes("COP(=O)(O)O")[1:] == [None, None, None]
    assert "CO_acetal" in classes("OC[C@H]1O[C@@H](OC)[C@H](O)[C@@H](O)[C@@H]1O")


def test_energy_table_provenance():
    doc = json.loads(B.PARAMS_FILE.read_text())
    assert doc["units"] == "kJ/mol" and B.E_REF == 290.0 and B.E0 == 40.0
    for name, entry in doc["classes"].items():
        assert isinstance(entry["value"], float) and 150 < entry["value"] < 600 and entry["row"], name
    for smi in SMILES + ["CC#N", "c1ccc(cc1)-c1ccccc1", "CC(=O)OC(C)=O", "OC(=O)c1ccccc1", "CSC", "CSSC", "NN", "COC(=O)c1ccccc1",
                         "CC(=O)C(C)=O", "FC", "ClCC=C", "IC(C)=O", "OOC", "CS(C)=O", "CC(=O)Oc1ccccc1", "Oc1ccccc1Oc1ccccc1"]:
        for c in classes(smi):
            assert c is None or c in B.ENERGY, (smi, c)


def test_weights(monkeypatch):
    monkeypatch.setattr(B, "ENERGY_OVERRIDE", None)  # the physical table
    e = np.array([200.0, 290.0, 330.0, 700.0])
    n = np.array([1.0, 1.0, 1.0, 2.0])
    np.testing.assert_allclose(B.weight_mean(e, n), [1.0, 1.0, np.exp(-1.0), np.exp(-60 / 40)])
    np.testing.assert_allclose(B.weight_sum(e, n), [1.0, 1.0, np.exp(-1.0), np.exp(-120 / 40)])
    s = B.structure("CCOC(C)=O")  # four acyclic cuts: ethyl C-C 364.8, O-ethyl 380.3, acyl C-O 424.3, acetyl C-C 384.9
    assert s.min_e == 364.8 and s.n_bridge == 4
    assert s.weak.sum() > 0 and not s.weak.all()


def rows(spectra):
    return pd.DataFrame({"ms2_mzs": [s[0] for s in spectra], "ms2_normalized_intensities": [s[1] for s in spectra],
                         "precursor_mz": [s[2] for s in spectra], "adduct": [s[3] for s in spectra]})


SPECTRA = [([31.018, 41.039, 45.034, 56.062], [0.4, 1.0, 0.3, 0.6], 4 * C + 10 * H + O + PROTON, "[M+H]+"),
           ([29.04, 31.018, 57.07], [1.0, 0.5, 0.2], 4 * C + 10 * H + O + PROTON, "[M+H]+")]
ISOMERS = ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC", "CCCCN", "CC(C)(C)O"]


def test_unit_weights_reduce_to_frag2(monkeypatch):
    """With every weight 1 (E_REF above any energy) the counterparts are frag2's columns exactly."""
    monkeypatch.setattr(B, "E_REF", 1e9)
    spectra = F2.spectra_of(rows(SPECTRA))
    X2 = F2.molecule_features([F2.structure(s) for s in ISOMERS], spectra)
    XB = B.molecule_features([B.structure(s) for s in ISOMERS], spectra)
    for b in ("explained", "weighted", "disc", "llr"):
        np.testing.assert_allclose(XB[:, B.ALL_COLUMNS.index(f"fragbde_{b}")], X2[:, F2.COLUMNS.index(f"frag2_{b}")], equal_nan=True)
    np.testing.assert_allclose(XB[:, B.ALL_COLUMNS.index("fragbde_weighted_sum")], XB[:, B.ALL_COLUMNS.index("fragbde_weighted")])


def test_weights_lower_the_explained_share():
    spectra = F2.spectra_of(rows(SPECTRA))
    X2 = F2.molecule_features([F2.structure(s) for s in ISOMERS], spectra)
    XB = B.molecule_features([B.structure(s) for s in ISOMERS], spectra)
    e2, eb = X2[:, F2.COLUMNS.index("frag2_explained")], XB[:, B.ALL_COLUMNS.index("fragbde_explained")]
    assert np.all(eb <= e2 + 1e-12) and np.all((eb > 0) == (e2 > 0))


def test_scorer_contract_and_order_independence():
    s = load("fragbde")
    assert s.columns == B.COLUMNS and len(s.columns) == 10
    smiles = ISOMERS[:5] + ["not a smiles"]
    keys = [f"K{i}" for i in range(len(smiles))]
    m = MoleculeInput("m", rows(SPECTRA), keys, smiles)
    out = check_output(s, [m], s.score([m], Context("benchmark", processes=1, log=lambda x: None)))["m"]
    assert out.shape == (6, 10) and not np.isinf(out).any()
    col = {c: i for i, c in enumerate(s.columns)}
    assert np.isnan(out[5]).all()
    assert np.isnan(out[4, col["fragbde_disc"]]) and out[4, col["fragbde_weighted_rank"]] == 1 and np.isnan(out[4, col["fragbde_weighted_gap"]])
    perm = [3, 0, 5, 1, 4, 2]
    m2 = MoleculeInput("m", rows(SPECTRA), [keys[i] for i in perm], [smiles[i] for i in perm])
    out2 = s.score([m2], Context("benchmark", processes=1, log=lambda x: None))["m"]
    np.testing.assert_array_equal(np.nan_to_num(out2, nan=-7.0), np.nan_to_num(out[perm], nan=-7.0))
    empty = s.score([MoleculeInput("e", pd.DataFrame(), keys[:2], smiles[:2])], Context("benchmark", log=lambda x: None))["e"]
    assert empty.shape == (2, 10) and np.isnan(empty[:, col["fragbde_explained"]]).all()
    assert np.isfinite(empty[:, col["fragbde_min_e"]]).all()  # a structure-only column exists without spectra


def test_fitted_table_replaces_every_energy(monkeypatch):
    monkeypatch.setattr(B, "ENERGY_OVERRIDE", {"CC_alkyl": 300.0, "default": 400.0})
    e, cls = B.bond_energies(Chem.MolFromSmiles("CCCOC"))
    assert cls[0] == "CC_alkyl" and e[0] == 300.0
    assert all(v == 400.0 for v, c in zip(e, cls) if c != "CC_alkyl")  # classes the table lacks take its default


def test_served_energies_are_the_fitted_table():
    doc = json.loads(B.PARAMS_FILE.read_text())
    if "fitted" not in doc:
        pytest.skip("no fitted table yet")
    assert B.ENERGY_OVERRIDE == doc["fitted"]["energies"] and "default" in B.ENERGY_OVERRIDE
    assert set(B.ENERGY_OVERRIDE) - {"default"} <= set(B.ENERGY)
    assert load("fragbde").version == "2"


def test_stage2_blocks_are_the_serving_scorers_values(monkeypatch):
    """rankers/fragbde/tables.py computes a list exactly as FragbdeScorer.score serves it."""
    from rankers.fragbde import tables as T
    table = {"CC_alkyl": 330.0, "CN_amide": 292.0, "CO_alkyl_OH": 320.0, "default": 315.0}
    monkeypatch.setattr(B, "ENERGY_OVERRIDE", table)
    smiles = ISOMERS[:5] + ["CC(=O)NCCO", "not a smiles"]
    r = rows(SPECTRA)
    served = load("fragbde").__class__().score([MoleculeInput("m", r, [f"K{i}" for i in range(len(smiles))], smiles)],
                                               Context("serve", processes=1, log=lambda x: None))["m"]
    T._init({"t": table})
    T._CACHE.clear()
    got = T.features_for(smiles, F2.spectra_of(r), "t")
    np.testing.assert_array_equal(np.nan_to_num(got, nan=-7.0), np.nan_to_num(served, nan=-7.0))
