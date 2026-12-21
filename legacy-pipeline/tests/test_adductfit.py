"""adductfit (predict/scorers/adductfit.py): the SMARTS rules on probe molecules, the capability levels, the scorer's
contract (shape, NaN, independence of the keys' order), the group-relative columns, the likelihood fit and the stage-1
reader's measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import adductfit as A

THIRD = 1 / 3


def cap(smiles: str) -> dict:
    return dict(zip(A.ADDUCTS, A.capability(A.structure(smiles))))


def field(smiles: str, name: str) -> float:
    return A.structure(smiles).field(name)


@pytest.mark.parametrize("smiles,acid", [
    ("CC(=O)O", 3), ("CS(=O)(=O)O", 3), ("COS(=O)(=O)O", 3), ("COP(=O)(O)O", 3), ("Cc1nnn[nH]1", 3), ("Cc1nn[nH]n1", 3),
    ("CC(=O)NS(=O)(=O)C", 3), ("C[N+](C)(C)CC(=O)[O-]", 3),
    ("Oc1ccccc1", 2), ("CC(O)=CC(C)=O", 2), ("O=C1CCC(=O)N1", 2), ("O=c1cc[nH]c(=O)[nH]1", 2), ("CC(=O)CC(C)=O", 2),
    ("CC(=O)NO", 2), ("Sc1ccccc1", 2), ("Nc1ccc(cc1)S(N)(=O)=O", 2),
    ("CCO", 1), ("CC(=O)Nc1ccccc1", 1), ("c1c[nH]cn1", 1), ("C1COCCN1", 1),
    ("CC(=O)OC", 0), ("CCOCC", 0), ("CCN(CC)CC", 0), ("c1ccccc1", 0),
])
def test_acid_class(smiles, acid):
    assert field(smiles, "acid_class") == acid


@pytest.mark.parametrize("smiles,pa", [
    ("CCN(CC)CC", 3), ("C1COCCN1", 3), ("NC(N)=N", 3), ("CC(N)=N", 3), ("c1ccncc1", 3), ("c1c[nH]cn1", 3),
    ("[NH3+]CC(=O)[O-]", 3), ("C[N+](C)(C)CC(=O)[O-]", 3),
    ("CC(=O)Nc1ccccc1", 2), ("NC(=O)c1ccccc1", 2), ("CN(C)c1ccccc1", 2), ("CC(C)=NO", 2), ("[O-][n+]1ccccc1", 2), ("CS(C)=O", 2),
    ("O=c1cc[nH]c(=O)[nH]1", 2),
    ("CCOCC", 1), ("CC(=O)OC", 1), ("O=[N+]([O-])c1ccccc1", 1), ("c1ccc2[nH]ccc2c1", 1), ("CCO", 1),
    ("c1ccccc1", 0), ("C1CCCCC1", 0),
])
def test_proton_affinity_class(smiles, pa):
    assert field(smiles, "pa_class") == pa


def test_water_and_chelation_fields():
    assert field("CC(C)(C)O", "n_act") == 1 and field("OCc1ccccc1", "n_act") == 1 and field("CCCO", "n_act") == 0
    assert field("C=CCO", "n_act") == 1
    assert field("OCC(O)CO", "n_leave") == 3 and field("CC(O)C(=O)O", "n_leave") == 2 and field("COc1ccccc1", "n_leave") == 0
    assert field("OCCO", "o_pairs") == 1  # O-C-C-O: 3 bonds
    assert field("CC(=O)CC(C)=O", "o_pairs") == 1  # O=C-C-C=O: 4 bonds
    assert field("CC(=O)OC", "o_pairs") == 0  # an ester's oxygens are 2 bonds apart
    assert field("OCC1OC(O)C(O)C(O)C1O", "o_pairs") == 10
    assert field("CC(O)C(=O)O", "donors") == 1  # the alcohol; the acid's OH is not a neutral donor
    assert field("OCC1OC(O)C(O)C(O)C1O", "donors") == 5


def test_capability_levels():
    acid, ester = cap("CC(=O)O"), cap("CC(=O)OC")
    assert acid["[M-H]-"] == 1 and ester["[M-H]-"] == 0
    assert acid["[M+Cl]-"] == 0 and ester["[M+Cl]-"] == pytest.approx(THIRD)  # a strong acid deprotonates instead
    amine, amide = cap("CCCCN"), cap("CCCC(N)=O")
    assert amine["[M+H]+"] == 1 and amide["[M+H]+"] == pytest.approx(2 / 3)
    assert amine["[M+NH4]+"] == 0 and amide["[M+NH4]+"] == pytest.approx(THIRD)
    alcohol, ether = cap("CCCCO"), cap("CCOCC")
    assert alcohol["[M-H2O+H]+"] == pytest.approx(2 / 3) and ether["[M-H2O+H]+"] == pytest.approx(THIRD)
    assert cap("CC(C)(C)O")["[M-H2O+H]+"] == 1
    assert cap("c1ccccc1")["[M-H2O+H]+"] == 0 and cap("c1ccccc1")["[M+H]+"] == 0
    glc = cap("OCC1OC(O)C(O)C(O)C1O")
    assert glc["[M+Na]+"] == 1 and glc["[M+K]+"] == 1 and glc["[M+CH2O2-H]-"] == 1 and glc["[M+NH4]+"] == 1
    assert glc["[M-2H2O+H]+"] == pytest.approx(2 / 3)
    assert cap("NCCO")["[M+Na]+"] == 0  # one oxygen, no chelating pair, and a strong base
    assert cap("CCO")["[M+NH4]+"] == pytest.approx(2 / 3)
    lactic = cap("CC(O)C(=O)O")
    assert lactic["[M-H2O-H]-"] == pytest.approx(2 / 3) and lactic["[M+CH2O2-H]-"] == pytest.approx(THIRD)
    assert set(cap("C[N+](C)(C)CCO").values()) == {0.0}  # a permanent cation: every labelled adduct implausible
    assert np.isnan(A.capability(None)).all()


def _molecule(mid, smiles, adducts, keys=None):
    rows = pd.DataFrame({"molecule_id": mid, "spectrum_id": [f"s{i}" for i in range(len(adducts))], "adduct": adducts})
    keys = keys or [f"K{i}" for i in range(len(smiles))]
    return MoleculeInput(mid, rows, keys, list(smiles))


TABLE = {"flags": list(A.FLAGS),
         "adducts": {a: {"present": [0.1 * (i + 1)] * len(A.FLAGS), "absent": [-0.05] * len(A.FLAGS)} for i, a in enumerate(A.ADDUCTS)},
         "pooled": {"present": [0.2] * len(A.FLAGS), "absent": [0.0] * len(A.FLAGS)}}


def test_scorer_contract_and_order():
    s = load("adductfit")
    assert s is A.SCORER and len(s.columns) == len(A.COLUMNS) == 23
    smiles = ["CCCC(=O)O", "CCOC(C)=O", "CC(C)C(=O)O", "OCCCC=O", "c1ccncc1", "not a smiles"]
    m = _molecule("m1", smiles, ["[M-H]-", "[M-H]-", "[M+Na]+"])
    sc = A.AdductfitScorer(table=TABLE)
    out = check_output(sc, [m], sc.score([m], Context(mode="benchmark")))["m1"]
    col = {c: i for i, c in enumerate(A.COLUMNS)}
    assert np.isnan(out[5]).all()  # unparsable
    assert not np.isinf(out).any()
    assert np.isnan(out[:5, col["adductfit_cap_h"]]).all()  # [M+H]+ not observed
    assert out[0, col["adductfit_cap_mh"]] == 1 and out[1, col["adductfit_cap_mh"]] == 0
    assert out[0, col["adductfit_cap_min"]] == min(out[0, col["adductfit_cap_mh"]], out[0, col["adductfit_cap_na"]])
    # the C4O2 group: butyric acid, ethyl acetate, isobutyric acid, 4-hydroxybutanal
    assert out[0, col["adductfit_cap_min_rank"]] == 1 and out[1, col["adductfit_cap_min_rank"]] == 4
    assert out[1, col["adductfit_cap_min_gap"]] < 0 and out[0, col["adductfit_cap_min_gap"]] == 0
    assert np.isnan(out[4, col["adductfit_cap_min_gap"]])  # pyridine is alone in its group
    perm = [3, 0, 5, 1, 4, 2]
    m2 = _molecule("m1", [smiles[i] for i in perm], ["[M+Na]+", "[M-H]-"], [m.keys[i] for i in perm])
    out2 = sc.score([m2], Context(mode="benchmark"))["m1"]
    np.testing.assert_array_equal(out2, out[perm])


def test_no_adduct_and_llr():
    sc = A.AdductfitScorer(table=TABLE)
    m = _molecule("m", ["CCO", "COC"], [])
    out = sc.score([m], Context(mode="benchmark"))["m"]
    assert np.isnan(out).all()
    F = np.array([A.flags(A.structure("CCO"))])
    llr, spec = A.llr_terms(TABLE, F, ["[M+H]+", "[M+Na]+"])
    k = F.sum()
    expect = (0.1 + 0.5) * k - 0.05 * 2 * (len(A.FLAGS) - k)
    assert llr[0] == pytest.approx(expect) and spec[0] == pytest.approx(expect - 2 * 0.2 * k)
    assert np.isnan(A.llr_terms(None, F, ["[M+H]+"])[0]).all()


def test_group_relative():
    v = np.array([1.0, 3.0, 3.0, np.nan, 2.0, 5.0])
    comp = np.array(["a", "a", "a", "a", "b", "c"], dtype=object)
    R = A.group_relative(v, comp)
    np.testing.assert_array_equal(R[:, 0], [3, 1, 1, np.nan, 1, 1])
    np.testing.assert_allclose(R[:3, 2], [-2, 0, 0])
    assert np.isnan(R[4:, 2]).all() and np.isnan(R[3]).all()
    np.testing.assert_allclose(R[:3, 1], (v[:3] - v[:3].mean()) / v[:3].std())


def test_likelihood_fit_counts():
    from rankers.adductfit.likelihood import fit
    df = pd.DataFrame({"molecule_id": ["m"] * 3 + ["n"] * 2, "candidate_key": ["a", "b", "c", "d", "e"],
                       "composition": ["X"] * 5, "is_answer": [True, False, False, True, False]})
    F = {"a": np.ones(len(A.FLAGS)), "b": np.zeros(len(A.FLAGS)), "c": np.ones(len(A.FLAGS)),
         "d": np.zeros(len(A.FLAGS)), "e": np.ones(len(A.FLAGS))}
    t = fit(df, F, {"m": ["[M+H]+"], "n": ["[M+H]+", "[M-H]-"]}, prior=1.0)
    h = t["adducts"]["[M+H]+"]
    assert h["molecules"] == 2
    pa, pr = (1 + 1) / (2 + 2), (0.5 + 1 + 1) / (2 + 2)  # answers: 1 of 2 carry; rivals: 0.5 (m) + 1 (n)
    assert h["present"][0] == pytest.approx(np.log(pa / pr), abs=1e-5) and h["absent"][0] == pytest.approx(np.log((1 - pa) / (1 - pr)), abs=1e-5)
    assert t["adducts"]["[M-H]-"]["molecules"] == 1 and t["pooled"]["molecules"] == 2


def test_stage1_measures():
    from rankers.adductfit.stage1 import discriminating, pair_split, per_molecule_auc, prepare
    df = pd.DataFrame({
        "molecule_id": ["m"] * 4 + ["n"] * 3 + ["o"] * 2,
        "candidate_key": list("abcdefghi"),
        "composition": ["X", "X", "X", "Y", "X", "X", "X", "X", "Z"],
        "is_answer": [True, False, False, False, True, False, False, True, False],
        "v": [1.0, 0.0, 1.0, 9.0, np.nan, 1.0, np.nan, 2.0, 1.0],
        "r": [3.0, 2.0, 4.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
    })
    P = prepare(df)
    assert list(P.molecules) == ["m", "n"]  # o has no same-formula rival
    auc = per_molecule_auc(P, df["v"].to_numpy())
    assert auc["m"] == pytest.approx(0.75) and auc["n"] == pytest.approx(0.25)  # NaN answer: half against the NaN rival
    from rankers.frag2.explore import auc_within
    assert auc.mean() == pytest.approx(auc_within(df, "v"))
    d = discriminating(P, df["v"].to_numpy())
    assert d["m"] and d["n"]
    split = pair_split(P, df["v"].to_numpy(), df["r"].to_numpy())
    assert split["favours_answer"]["m"] == 1.0  # pair (a, b): v prefers a, and so does r
    assert split["tie"]["m"] == 0.0  # pair (a, c): v ties, r prefers c
    assert split["favours_rival"]["n"] == 0.0  # pair (e, f): NaN answer against 1.0; r prefers f


def test_table_rows_equal_serving_scores():
    """rankers/adductfit/tables.py's score_rows (the stage-2 blocks) gives what the serving scorer gives."""
    from rankers.adductfit.tables import score_rows
    smiles = {"a": "CCCC(=O)O", "b": "CCOC(C)=O", "c": "OCCCC=O", "d": "c1ccncc1", "e": "CCCCN", "f": "CCCC(N)=O"}
    cand = pd.DataFrame({"condition": ["class2"] * 4 + ["class1"] * 3 + ["class2"] * 2,
                         "molecule_id": ["m"] * 7 + ["n"] * 2,
                         "candidate_key": ["c", "a", "b", "d", "a", "b", "c", "e", "f"],
                         "position": [3, 1, 2, 4, 2, 1, 3, 1, 2]})
    queries = pd.DataFrame({"molecule_id": ["m", "m", "n"], "adduct": ["[M-H]-", "[M+Na]+", "[M+H]+"]})
    structs = {s: A.structure(s) for s in smiles.values()}
    out = score_rows(cand, queries, smiles, structs, lambda m: TABLE)
    sc = A.AdductfitScorer(table=TABLE)
    for (cond, mid), g in cand.sort_values(["condition", "molecule_id", "position"]).groupby(["condition", "molecule_id"], sort=False):
        keys = g["candidate_key"].tolist()
        m = MoleculeInput(mid, queries[queries["molecule_id"] == mid], keys, [smiles[k] for k in keys])
        want = sc.score([m], Context(mode="serve"))[mid].astype(np.float32)
        got = out[(out["condition"] == cond) & (out["molecule_id"] == mid)].set_index("candidate_key").loc[keys, list(A.COLUMNS)].to_numpy()
        np.testing.assert_array_equal(got, want)
