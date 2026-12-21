"""predict/scorers/stab.py and rankers/stab/pilot.py: the group columns by hand, order independence, the contract (NaN
outside multi-member groups and without energies, no infinities), the structure and formula label, the xtb output
parser, seeded conformers, that no external program runs unless it is named, and the pilot's AUC against
rankers/frag2/explore.py's auc_within. No test runs xtb."""
import numpy as np
import pandas as pd
import pytest

from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import stab as S

XTB_OUT = """
          -------------------------------------------------
          | TOTAL ENERGY              -42.123456789012 Eh   |
          | GRADIENT NORM               0.000412345678 Eh/α |
          | HOMO-LUMO GAP               4.123456789012 eV   |
          -------------------------------------------------
"""


def test_group_columns_by_hand():
    e = np.array([10.0, 13.0, 11.0, np.nan, 5.0, 7.0])
    lab = ["A", "A", "A", "A", "B", None]
    X = S.group_columns(e, lab)
    rel, rank, z, gap, n = X.T
    assert np.allclose(rel[:3], [0.0, 3.0, 1.0]) and np.isnan(rel[3])
    assert np.allclose(rank[:3], [1, 3, 2])
    zz = (np.array([10.0, 13.0, 11.0]) - 34 / 3) / np.std([10.0, 13.0, 11.0])
    assert np.allclose(z[:3], zz)
    assert np.allclose(gap[:3], [-1.0, 3.0, 1.0])
    assert np.allclose(n[:4], 4)  # failures count in the group's size
    assert np.isnan(X[4]).all() and np.isnan(X[5]).all()  # a singleton and a row without a label
    assert not np.isinf(X).any()


def test_group_columns_ties_and_too_few_energies():
    X = S.group_columns(np.array([2.0, 2.0, 5.0]), ["A"] * 3)
    assert np.allclose(X[:, 0], [0, 0, 3]) and np.allclose(X[:, 1], [1, 1, 3]) and np.allclose(X[:, 3], [0, 0, 3])
    X = S.group_columns(np.array([2.0, np.nan, np.nan]), ["A"] * 3)  # one finite member: no relative energy
    assert np.isnan(X[:, :4]).all() and np.allclose(X[:, 4], 3)
    X = S.group_columns(np.array([2.0, 2.0]), ["A"] * 2)
    assert np.isnan(X[:, 2]).all()  # no spread: no z


def test_group_columns_order_independent():
    rng = np.random.default_rng(0)
    e = rng.normal(size=12)
    e[3] = np.nan
    lab = list("AABBBACCAABD")
    X = S.group_columns(e, lab)
    p = rng.permutation(12)
    Xp = S.group_columns(e[p], [lab[i] for i in p])
    assert np.allclose(X[p], Xp, equal_nan=True)


def test_formula_label_and_structure():
    assert S.formula_label("C[N+](C)(C)C") == "C4H12N+"
    assert S.formula_label("CC(=O)O") == "C2H4O2" == S.formula_label("COC=O")
    assert S.formula_label("not a smiles") is None
    assert S.structure("CC(=O)O.[Na+]")[1] == "fragments"
    assert S.structure("C[Fr]")[1] == "element"
    assert S.structure("C" * (S.MAX_HEAVY + 1))[1] == "size"
    from rdkit import Chem
    mol, status = S.structure("OC1=CC=CCC1")  # an enol: canonicalised to a keto tautomer, as the metric key does
    keto, _ = S.structure("O=C1CC=CCC1")
    assert status == "ok" and mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3]=O"))
    assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(keto)


def test_parse_energy():
    assert S.parse_energy(XTB_OUT) == pytest.approx(-42.123456789012)
    assert S.parse_energy(XTB_OUT + XTB_OUT.replace("-42.1", "-43.1")) == pytest.approx(-43.123456789012)
    assert np.isnan(S.parse_energy("no energy here"))


def test_conformers_seeded_and_no_external_program(monkeypatch):
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    assert S.xtb_binary() is None  # never discovered
    mol, _ = S.structure("CCOC(=O)c1ccccc1O")
    a, oa, ff = S.conformers(mol)
    b, ob, _ = S.conformers(mol)
    assert ff == "mmff" and oa == ob
    assert np.allclose(a.GetConformer(oa[0]).GetPositions(), b.GetConformer(ob[0]).GetPositions())
    xyz = a.GetConformer(oa[0]).GetPositions()
    assert np.array_equal(S.connectivity(a, xyz), S.connectivity(a, xyz.copy()))
    r = S.structure_energy("CCOC(=O)c1ccccc1O", "sp", xtb=None)
    assert r["status"] == "no-xtb" and np.isnan(r["energy"]) and r["ff"] == "mmff"


def _molecule(n=6, mid="m"):
    smiles = ["CCO", "COC", "CCCO", "CC(C)O", "COCC", "c1ccccc1"][:n]
    return MoleculeInput(molecule_id=mid, rows=pd.DataFrame(), keys=[f"k{i}" for i in range(n)], smiles=smiles)


def test_scorer_contract_with_cached_energies(tmp_path, monkeypatch):
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    s = load("stab")
    assert s.columns == S.COLUMNS
    sc = S.StabScorer(cache=tmp_path / "none.jsonl")
    sc.energy.update({"CCO": 1.0, "COC": 8.0, "CCCO": 0.0, "CC(C)O": 1.5, "COCC": 4.0, "c1ccccc1": 0.0})
    m = _molecule()
    ctx = Context(mode="benchmark")
    sc.prepare(ctx)
    out = check_output(sc, [m], sc.score([m], ctx))["m"]
    assert np.allclose(out[:2, 0], [0.0, 7.0])  # C2H6O: ethanol below dimethyl ether
    assert np.allclose(out[2:5, 0], [0.0, 1.5, 4.0]) and np.allclose(out[2:5, 4], 3)
    assert np.isnan(out[5]).all()  # benzene is a singleton
    assert not np.isinf(out).any()
    # a scope of the first 3 keys: propanol alone in its group there
    out3 = sc.score([m], Context(mode="benchmark", extra={S.TOP_POSITIONS_KEY: 3}))["m"]
    assert np.allclose(out3[:2, 0], [0.0, 7.0]) and np.isnan(out3[2:]).all()
    # the keys' order does not change a candidate's values
    p = [5, 3, 0, 4, 1, 2]
    mp = MoleculeInput(molecule_id="m", rows=pd.DataFrame(), keys=[m.keys[i] for i in p], smiles=[m.smiles[i] for i in p])
    assert np.allclose(sc.score([mp], ctx)["m"], out[p], equal_nan=True)


def test_scorer_without_xtb_is_nan(tmp_path, monkeypatch):
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    sc = S.StabScorer(cache=tmp_path / "none.jsonl")
    logs = []
    ctx = Context(mode="benchmark", log=logs.append)
    sc.prepare(ctx)
    out = sc.score([_molecule()], ctx)["m"]
    assert np.isnan(out[:, :4]).all() and np.allclose(out[:5, 4], [2, 2, 3, 3, 3]) and logs


def test_cache_is_read_back(tmp_path):
    import json
    p = tmp_path / "e.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"smiles": "CCO", "energy": -1.0, "status": "ok", "signature": S.SIGNATURE},
        {"smiles": "COC", "energy": None, "status": "xtb", "signature": S.SIGNATURE},
        {"smiles": "CCCO", "energy": -2.0, "status": "ok", "signature": "another method"},
    ]) + "\n")
    sc = S.StabScorer(cache=p)
    sc.prepare(Context(mode="benchmark"))
    assert sc.energy["CCO"] == -1.0 and np.isnan(sc.energy["COC"]) and "CCCO" not in sc.energy


def test_pilot_auc_is_explore_auc_within():
    from rankers.frag2.explore import auc_within
    from rankers.stab import pilot
    rng = np.random.default_rng(1)
    rows = []
    for i in range(30):
        k = int(rng.integers(2, 7))
        v = rng.normal(size=k)
        v[rng.random(k) < 0.15] = np.nan
        ans = np.zeros(k, bool)
        ans[int(rng.integers(0, k))] = True
        rows += [{"molecule_id": f"m{i}", "composition": "X", "is_answer": a, "v": x} for a, x in zip(ans, v)]
    df = pd.DataFrame(rows)
    per = pilot.per_molecule_auc(df, "v")
    assert per.mean() == pytest.approx(auc_within(df, "v"))
    b1, b2 = pilot.boot(per), pilot.boot(per)
    assert b1 == b2 and b1["lo"] <= b1["auc"] <= b1["hi"]
    cp = pilot.complete_pairs_auc(df, "v")
    assert ((cp >= 0) & (cp <= 1)).all()


def test_rdkit_step_limit_timeout_and_crash(monkeypatch):
    """A structure whose RDKit step outlasts the limit is NaN with its own status, within about the limit; a child
    that dies is NaN too ("crash"); the normal path is unchanged (PREREGISTRATION.md, amendment 1)."""
    import os
    import time
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    r = S.structure_energy("CCOC(=O)c1ccccc1O", "sp", xtb=None)
    assert r["status"] == "no-xtb" and r["ff"] == "mmff" and np.isnan(r["energy"])
    assert r["ff"] == S._structure_energy("CCOC(=O)c1ccccc1O", "sp", None)["ff"]
    monkeypatch.setattr(S, "conformers", lambda mol: time.sleep(60))  # the forked child inherits the patch
    t = time.time()
    r = S.structure_energy("CCO", "sp", xtb=None, limit=1.0)
    assert r["status"] == "rdkit-timeout" and np.isnan(r["energy"]) and time.time() - t < 10
    monkeypatch.setattr(S, "conformers", lambda mol: os._exit(3))
    r = S.structure_energy("CCO", "sp", xtb=None, limit=10.0)
    assert r["status"] == "crash" and np.isnan(r["energy"])
    assert "rdkit-limit300s" in S.SIGNATURE and S.RDKIT_LIMIT == 300.0


def test_the_pilot_structure_that_stalled_the_first_run_times_out(monkeypatch):
    """Sorted pilot structure 271 (a trans-cyclooctene): ETKDG finds no conformer and its random-coordinate retry runs
    for many minutes (results/rankers/stab/rdkit_scan.json); under a limit it is NaN, "rdkit-timeout"."""
    import time
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    t = time.time()
    r = S.structure_energy("C1CCC(C1)CCCNC(=O)CCOCCOCCOCCOCCN(C(=O)OC2CCC/C=C/CC2)N", "opt", xtb=None, limit=2.0)
    assert r["status"] == "rdkit-timeout" and np.isnan(r["energy"]) and time.time() - t < 10


def test_compute_keeps_input_order_and_repeats(monkeypatch):
    monkeypatch.delenv(S.XTB_ENV, raising=False)
    recs = S.compute(["COC", "CCO", "COC", "x!"], 1, log=lambda *_: None)
    assert [r["smiles"] for r in recs] == ["COC", "CCO", "COC", "x!"]
    assert [r["status"] for r in recs] == ["no-xtb", "no-xtb", "no-xtb", "parse"]
    assert sorted(r["smiles"] for r in S.compute_iter(["CCO", "COC"], 1)) == ["CCO", "COC"]


def test_pilot_saves_records_as_they_finish(tmp_path):
    from rankers.stab import pilot
    out = tmp_path / "e.parquet"
    ok = {"smiles": "CCO", "energy": -7000.1, "status": "ok", "ff": "mmff", "tried": 1, "ok": 1, "geometry": "opt",
          "seconds_rdkit": 0.1, "conformer_status": ["ok"], "seconds": 1.2}
    late = {"smiles": "C", "energy": float("nan"), "status": "rdkit-timeout", "ff": None, "tried": 0, "ok": 0,
            "geometry": "opt", "seconds": 120.0}
    done = pilot.save_records(pd.DataFrame(columns=["smiles"]), [ok], out)
    assert pd.read_parquet(out)["smiles"].tolist() == ["CCO"]  # on disk before the slow one finishes
    done = pilot.save_records(done, [late], out)
    back = pd.read_parquet(out)
    assert back["smiles"].tolist() == ["C", "CCO"] and back["status"].tolist() == ["rdkit-timeout", "ok"]
    assert back["conformer_status"].tolist()[1] == "['ok']"
