"""rankers/class3pool: the conjugate families by SMARTS, the keying of one structure string (SMILES and InChI give the
same metric key) and the 5 ppm window count."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rankers.class3pool.probe import SMARTS, families, key_one, window_counts  # noqa: E402


def test_families_name_the_conjugates():
    from rdkit import Chem
    pats = {n: Chem.MolFromSmarts(s) for n, s in SMARTS.items()}
    assert all(p is not None for p in pats.values())
    cases = {"CC(CCC(=O)NCC(=O)O)C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C": "steroid amide of an amino acid",  # glycocholic acid
             "CC(CCC(=O)NCCS(=O)(=O)O)C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C": "steroid amide of an amino acid",  # taurocholic acid
             "CC(CCC(=O)NCCc1ccccc1)C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C": "steroid amide of another amine",  # cholyl phenethylamine
             "CC(CCC(=O)Oc1coc(CO)cc1=O)C1CCC2C1(CCC1C2C(O)CC2CC(O)CCC12C)C": "steroid ester",  # a bile-acid kojic ester
             "CC(CCC(=O)O)C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C": "steroid, other",  # cholic acid
             "CCCCCCCCCCCCCCCC(=O)OC(CC(=O)[O-])C[N+](C)(C)C": "acyl carnitine",
             "CCCCCCCCC=CCCCCCCCC(=O)NCC(=O)O": "N-acyl amino acid (fatty acyl)",
             "CCCCCC=CCC=CCC=CCC=CCCCC(=O)NCCO": "N-acyl amine (fatty acyl)",
             "CCCCCCCCCCCCCCCC(=O)OCC": "fatty-acid ester",
             "c1ccccc1O": "other"}
    for smi, fam in cases.items():
        assert families(Chem.MolFromSmiles(smi), pats)[1] == fam, smi


def test_key_one_smiles_and_inchi_agree():
    smi = "C[C@H](CCC(=O)Oc1coc(CO)cc1=O)[C@H]1CC[C@H]2[C@@H]3[C@@H](O)C[C@@H]4C[C@H](O)CC[C@]4(C)[C@H]3CC[C@]12C"
    a = key_one(("smiles", smi))
    from rdkit import Chem
    b = key_one(("inchi", Chem.MolToInchi(Chem.MolFromSmiles(smi))))
    assert a["metric_key"] == b["metric_key"] == "MNGIQNGXTZSTTD" and a["formula"] == "C30H44O7" and abs(a["exact_mass"] - 516.3087) < 1e-3
    assert key_one(("smiles", "not a smiles"))["metric_key"] is None


def test_window_counts_are_inclusive_at_5_ppm():
    m = np.array([99.9994, 99.99951, 100.0, 100.00049, 100.0006])
    assert window_counts(m, np.array([100.0])).tolist() == [3]
