"""The pure helpers of benchmark/class3_absent/ (the naturally-absent class-3 cohort) on synthetic inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmark.class3_absent import common as C


def mol(smiles):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles)


def test_chemistry_primary_classes():
    # glycocholic acid: a bile-acid amide conjugate is a steroid first
    assert C.chemistry(mol("CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C"))[1] == "bile acid or steroid"
    assert C.chemistry(mol("CCCCCCCCCCCCCCCC(=O)NCC(=O)O"))[1] == "N-acyl amino acid or amide conjugate"
    assert C.chemistry(mol("CC(N)C(=O)NC(C)C(=O)NC(C)C(=O)O"))[1] == "peptide"
    # a flavonoid O-glucoside
    hit, primary = C.chemistry(mol("OCC1OC(Oc2cc(O)c3c(c2)oc(-c2ccc(O)cc2)cc3=O)C(O)C(O)C1O"))
    assert primary == "glycoside" and "glycoside" in hit
    assert C.chemistry(mol("CN1CCCC1c1cccnc1"))[1] == "alkaloid N-heterocycle"  # nicotine
    assert C.chemistry(mol("CCCCCCCCCCCCCCCC(=O)O"))[1] == "lipid or fatty acyl"
    assert C.chemistry(mol("Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1"))[1] == "other"  # resveratrol


def test_generic_scaffold_and_blocks():
    a = C.generic_scaffold(mol("Oc1ccc(CC(=O)O)cc1"))
    b = C.generic_scaffold(mol("Nc1ccc(CCC)cc1"))
    assert a == b and a  # both a benzene ring, generic
    assert C.generic_scaffold(mol("CCCCO")) == ""
    assert C.block_of("KEY", "") == "acyclic:KEY"
    assert C.block_of("KEY", a) == a


def test_scaffold_split_is_blocked_seeded_and_near_share():
    rng = np.random.default_rng(0)
    keys = [f"K{i:05d}" for i in range(2000)]
    scafs = [f"S{int(x)}" if x < 300 else "" for x in rng.integers(0, 400, len(keys))]
    s1 = C.scaffold_split(keys, scafs)
    s2 = C.scaffold_split(list(reversed(keys)), list(reversed(scafs)))
    assert s1 == s2  # independent of input order
    by_block = {}
    for k, s in zip(keys, scafs):
        by_block.setdefault(C.block_of(k, s), set()).add(s1[k])
    assert all(len(v) == 1 for v in by_block.values())  # a block is never split
    share = np.mean([v == "dev" for v in s1.values()])
    assert 0.66 < share < 0.75
    assert C.scaffold_split(keys, scafs, seed="other") != s1


def test_choose_queries_tims_first_round_robin_and_cap():
    rows = pd.DataFrame({
        "observation_key": [f"o{i:02d}" for i in range(24)],
        "adduct": ["[M+H]+"] * 10 + ["[M+Na]+"] * 4 + ["[M-H]-"] * 4 + ["[M+H]+"] * 6,
        "instrument_class": ["timsTOF"] * 18 + ["Orbitrap"] * 6,
    })
    idx = C.choose_queries(rows, 16)
    assert len(idx) == 16
    got = rows.loc[idx]
    assert (got["instrument_class"] == "timsTOF").all()  # 18 timsTOF rows fill the 16 first
    assert list(got["adduct"][:3]) == ["[M+H]+", "[M+Na]+", "[M-H]-"]  # round robin in TEST_ADDUCTS order
    small = rows.iloc[[0, 1, 20, 21]]
    idx2 = C.choose_queries(small, 16)
    assert list(rows.loc[idx2, "instrument_class"]) == ["timsTOF", "timsTOF", "Orbitrap", "Orbitrap"]


def test_max_tanimoto_matches_rdkit():
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    smi = ["CCO", "CCCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "CCN"]
    packed = np.stack([C.packed_fp(C.destereo_mol(s)) for s in smi])
    w = C.as_words(packed)
    pop = np.bitwise_count(w).sum(axis=1, dtype=np.int32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q = gen.GetFingerprint(C.destereo_mol("CCCCO"))
    ref = DataStructs.BulkTanimotoSimilarity(q, [gen.GetFingerprint(C.destereo_mol(s)) for s in smi])
    qw = C.as_words(C.packed_fp(C.destereo_mol("CCCCO"))[None, :])[0]
    t, j = C.max_tanimoto(qw, w, pop)
    assert t == pytest.approx(max(ref)) and j == int(np.argmax(ref))
    excl = np.zeros(len(smi), bool)
    excl[j] = True
    t2, j2 = C.max_tanimoto(qw, w, pop, excl)
    assert j2 != j and t2 == pytest.approx(sorted(ref)[-2])
    assert np.isnan(C.max_tanimoto(qw, w, pop, np.ones(len(smi), bool))[0])


def test_stereo_is_removed_before_fingerprinting():
    a = C.packed_fp(C.destereo_mol("C[C@H](N)C(=O)O"))
    b = C.packed_fp(C.destereo_mol("CC(N)C(=O)O"))
    assert (a == b).all()


def test_bin_counts():
    d = C.bin_counts([0.1, 0.3, 0.69, 0.7, 0.85, 1.0, np.nan])
    assert d["bins"] == {"[0, 0.3)": 1, "[0.3, 0.5)": 1, "[0.5, 0.7)": 1, "[0.7, 0.85)": 1, "[0.85, 1.0]": 2}
    assert d["missing"] == 1 and d["n"] == 7


def test_cluster_bootstrap_clusters_not_molecules():
    v = np.r_[np.ones(50), np.zeros(50)]
    one_cluster_each = C.cluster_bootstrap(v, [f"m{i}" for i in range(100)], n=500)
    two_clusters = C.cluster_bootstrap(v, ["a"] * 50 + ["b"] * 50, n=500)
    assert one_cluster_each["mean"] == two_clusters["mean"] == 0.5
    w1 = one_cluster_each["ci95"][1] - one_cluster_each["ci95"][0]
    w2 = two_clusters["ci95"][1] - two_clusters["ci95"][0]
    assert w2 > w1  # two clusters carry far less information than 100 molecules
    assert C.cluster_bootstrap([], []) ["n"] == 0


def test_write_json_never_overwrites(tmp_path):
    p = tmp_path / "x.json"
    C.write_json(p, {"a": np.int64(1), "b": np.float64(np.nan)})
    with pytest.raises(FileExistsError):
        C.write_json(p, {"a": 2})
    assert p.read_text().strip().startswith("{")


def test_max_tanimoto_many_matches_the_numpy_version():
    rng = np.random.default_rng(1)
    L = (rng.random((500, 2048)) < 0.05).astype(np.uint8)
    Q = (rng.random((7, 2048)) < 0.05).astype(np.uint8)
    L[3] = Q[2]  # an exact copy
    Lw, Qw = C.as_words(np.packbits(L, axis=1)), C.as_words(np.packbits(Q, axis=1))
    pop = np.bitwise_count(Lw).sum(axis=1, dtype=np.int32)
    excl = np.zeros(len(L), bool)
    excl[10:20] = True
    best, arg = C.max_tanimoto_many(Qw, Lw, pop, excl)
    for i in range(len(Q)):
        t, j = C.max_tanimoto(Qw[i], Lw, pop, excl)
        assert best[i] == pytest.approx(t) and arg[i] == j
    assert best[2] == 1.0 and arg[2] == 3
    b2, a2 = C.max_tanimoto_many(Qw, Lw, pop, np.ones(len(L), bool))
    assert np.isnan(b2).all() and (a2 == -1).all()
