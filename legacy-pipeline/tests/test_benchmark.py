"""The scorer's rules, the hiding conditions and the query selection, on hand-written cases."""
import numpy as np
import pandas as pd
import pytest

from benchmark import build, conditions
from benchmark.scorer import SubmissionError, key_and_composition, paired_difference, rank_submission, score, split_guesses, validate_submission, write_submission

CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
THEOBROMINE = "Cn1cnc2c1c(=O)[nH]c(=O)n2C"  # same heavy-atom composition minus one carbon: C7N4O2 vs C8N4O2


def test_key_rules():
    key, comp = key_and_composition(CAFFEINE)
    assert key == "RYYVLZVUVIJVGH" and comp == "C8N4O2"
    assert key_and_composition("C[C@H](N)C(=O)O")[0] == key_and_composition("CC(N)C(=O)O")[0]  # stereo removed
    assert key_and_composition("CC(=O)CC(=O)C")[0] == key_and_composition("CC(O)=CC(=O)C")[0]  # tautomers share the key
    assert key_and_composition("not a smiles") == (None, None)


def test_metric_key_cache_reused_and_extended(tmp_path, monkeypatch):
    from benchmark import scorer
    path = tmp_path / "keys.parquet"
    ethanol = key_and_composition("CCO")
    pd.DataFrame({"smiles": ["CCO", "bad"], "key": [ethanol[0], None], "composition": [ethanol[1], None]}).to_parquet(path, index=False)
    monkeypatch.setattr(scorer, "KEY_CACHE", path)
    monkeypatch.setattr(scorer, "_KEY_CACHE_STATE", None)
    read = pd.read_parquet
    reads = []

    def counted_read(p):
        reads.append(p)
        return read(p)

    monkeypatch.setattr(scorer.pd, "read_parquet", counted_read)
    for smiles in (["CCO", "bad", "CCO", "", None], ["bad", "CCO"]):
        got = scorer.keys_and_compositions(smiles)
        assert set(got) == {"CCO", "bad"} and got["CCO"] == ethanol
        assert all(pd.isna(v) for v in got["bad"])  # pandas may read Parquet null strings as NaN
    assert len(reads) == 1
    propanol = key_and_composition("CCCO")
    assert scorer.keys_and_compositions(["CCCO"], processes=1) == {"CCCO": propanol}
    assert scorer.keys_and_compositions(["CCO", "CCCO"]) == {"CCO": ethanol, "CCCO": propanol}
    assert len(reads) == 1 and set(read(path)["smiles"]) == {"CCO", "bad", "CCCO"}
    scorer.clear_key_cache()
    assert scorer.keys_and_compositions(["CCCO"]) == {"CCCO": propanol} and len(reads) == 2


@pytest.mark.parametrize("change", ["rewrite", "replace", "delete", "path"])
def test_metric_key_cache_invalidates_on_file_changes(tmp_path, monkeypatch, change):
    import os
    from benchmark import scorer
    path = tmp_path / "keys.parquet"

    def write(p, key):
        pd.DataFrame({"smiles": ["CCO"], "key": [key], "composition": ["C2O1"]}).to_parquet(p, index=False)

    write(path, "ORIGINAL")
    monkeypatch.setattr(scorer, "KEY_CACHE", path)
    monkeypatch.setattr(scorer, "_KEY_CACHE_STATE", None)
    assert scorer.keys_and_compositions(["CCO"])["CCO"][0] == "ORIGINAL"
    stamp = path.stat()
    expected = ("REPLACED", "C2O1")
    if change == "delete":
        path.unlink()
        expected = key_and_composition("CCO")
    else:
        target = path if change == "rewrite" else tmp_path / "other.parquet"
        write(target, "REPLACED")
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))  # replacement/rewrite even with the same mtime
        if change == "replace":
            target.replace(path)
        elif change == "path":
            monkeypatch.setattr(scorer, "KEY_CACHE", target)
    assert scorer.keys_and_compositions(["CCO"], processes=1) == {"CCO": expected}


def test_submission_checks():
    assert split_guesses(" CCO ; ; CC ") == ["CCO", "CC"]
    with pytest.raises(SubmissionError):
        validate_submission(pd.DataFrame({"molecule_id": ["a", "a"], "smiles": ["C", "C"]}))
    with pytest.raises(SubmissionError):
        validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [";"]}))
    with pytest.raises(SubmissionError):
        validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [";".join(["C"] * 26)]}))
    with pytest.raises(SubmissionError):
        validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": [np.nan]}))
    assert validate_submission(pd.DataFrame({"molecule_id": ["a"], "smiles": ["C;CC"]})) == {"a": ["C", "CC"]}


def test_ranking(tmp_path):
    answers = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4"], "smiles": [CAFFEINE, CAFFEINE, f"{CAFFEINE};{THEOBROMINE}", CAFFEINE]})
    sub = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "zzz"],
                        "smiles": [f"CCO;bad smiles;{CAFFEINE}",                # rank 3: the unparseable guess still counts as a slot
                                   "C[C@H](N)C(=O)O;" + "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # rank 2
                                   THEOBROMINE,                                 # an accepted alternative answer, rank 1
                                   CAFFEINE]})                                  # unknown id: ignored; m4 missing: 0
    per = rank_submission(sub, answers, processes=1)
    assert per.set_index("molecule_id")["rank"].to_dict() == {"m1": 3, "m2": 2, "m3": 1, "m4": 0}
    assert per.set_index("molecule_id")["submitted"].to_dict()["m4"] is np.False_ or not per.set_index("molecule_id")["submitted"]["m4"]
    assert per.set_index("molecule_id")["formula_top1"].to_dict() == {"m1": False, "m2": False, "m3": True, "m4": False}
    s, per2 = score(sub, answers.assign(slice=["a", "a", "b", "b"]), slices=("slice",), processes=1)
    assert s["n"] == 4 and abs(s["mrr"] - (1 / 3 + 1 / 2 + 1 + 0) / 4) < 1e-9 and s["hit@1"] == 0.25 and s["hit@25"] == 0.75
    assert s["slices"]["slice"]["a"]["n"] == 2 and s["slices"]["slice"]["b"]["mrr"] == 0.5
    d = paired_difference(per, per)
    assert d["difference"] == 0.0 and d["n"] == 4
    path = tmp_path / "sub.csv"
    write_submission({"m1": [CAFFEINE, "CCO"]}, path)
    assert pd.read_csv(path).iloc[0]["smiles"] == f"{CAFFEINE};CCO"


def test_a_guess_inchi_cannot_take_is_a_miss(tmp_path, monkeypatch):
    """A guess RDKit parses but InChI cannot take (results/rankers/scope/README.md) is a miss that keeps its slot, as an
    unparseable one, instead of crashing the scorer."""
    import benchmark.scorer as BS
    monkeypatch.setattr(BS, "KEY_CACHE", tmp_path / "keys.parquet")  # never the shared cache
    si_cation = "CC1=CC(=C(C(=C1)C)[Si+]2C3=C(C4CCC3CC4)C5=C(C6CCC5CC6)C7=C2C8CCC7CC8)C"
    assert key_and_composition(si_cation) == (None, "C33Si1")
    answers = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": [CAFFEINE, CAFFEINE]})
    sub = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": [f"{si_cation};{CAFFEINE}", si_cation]})
    per = rank_submission(sub, answers, processes=1).set_index("molecule_id")
    assert per["rank"].to_dict() == {"m1": 2, "m2": 0} and per["n_valid"].to_dict() == {"m1": 1, "m2": 0}
    assert not per.loc["m2", "formula_top1"]


def test_conditions(monkeypatch):
    frozen = {"molecules": {"b1_x": {"molecule_key": "KEY_A", "query_observation_keys": ["q1", "q2"], "references_kept": {"1": ["r1"], "3": ["r1", "r2", "r3"], "10": ["r1", "r2", "r3"]}},
                            "b1_y": {"molecule_key": "KEY_B", "query_observation_keys": ["q3"], "references_kept": {"1": ["r4"], "3": ["r4"], "10": ["r4"]}}}}
    monkeypatch.setattr(conditions, "frozen", lambda tier: frozen)
    monkeypatch.setattr(conditions, "twin_observation_keys", lambda tier: frozenset())  # no twins here (test_twin_mask)
    monkeypatch.setattr(conditions, "alias_keys", lambda tier: frozenset())  # no aliases here (tests/test_hygiene.py)
    mk = ["KEY_A", "KEY_A", "KEY_A", "KEY_A", "KEY_A", "KEY_B", "KEY_B", "KEY_C"]
    ok = ["q1", "q2", "r1", "r2", "r3", "q3", "r4", "o1"]
    assert conditions.library_mask(mk, ok, 1, "class1").tolist() == [False, False, True, True, True, False, True, True]
    assert conditions.library_mask(mk, ok, 1, "class1_k1").tolist() == [False, False, True, False, False, False, True, True]
    assert conditions.library_mask(mk, ok, 1, "class2").tolist() == [False, False, False, False, False, False, False, True]
    assert conditions.library_mask(mk, ok, 1, "class3").tolist() == [False, False, False, False, False, False, False, True]
    assert conditions.hidden_candidate_keys(1, "class2") == set() and conditions.hidden_candidate_keys(1, "class3") == {"KEY_A", "KEY_B"}
    with pytest.raises(ValueError):
        conditions.library_mask(mk, ok, 1, "class9")


def test_twin_mask(monkeypatch, tmp_path):
    """A query spectrum's copy under another observation key and another instrument label (and a copy exported at
    another precision, within 1e-4) is hidden under every condition, a kept reference included; a different spectrum
    of the molecule, and the same peaks under another molecule, stay visible (benchmark/peak_hash.py, F2)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from benchmark import peak_hash
    q_mz, q_it = [100.1115, 150.2, 175.11145], [0.5, 1.0, 0.25]
    rows = [("q1", "KEY_A", "[M+H]+", "Orbitrap", q_mz, q_it),            # the query
            ("t1", "KEY_A", "[M+H]+", "QTOF", q_mz, q_it),                # its twin under another key and instrument label
            ("t2", "KEY_A", "[M+H]+", "Orbitrap", [100.11145, 150.20004, 175.1115], [0.50003, 1.0, 0.25]),  # another precision
            ("r1", "KEY_A", "[M+H]+", "Orbitrap", [90.0, 150.2, 175.1], [0.3, 1.0, 0.2]),               # a real reference
            ("r2", "KEY_A", "[M+H]+", "Orbitrap", q_mz[:2], q_it[:2]),    # fewer peaks: not a twin
            ("o1", "KEY_C", "[M+H]+", "Orbitrap", q_mz, q_it)]            # the same peaks under another molecule
    table = pa.table({"observation_key": [r[0] for r in rows], "molecule_key": [r[1] for r in rows], "adduct": [r[2] for r in rows],
                      "instrument_class": [r[3] for r in rows], "ms2_mzs": [r[4] for r in rows], "ms2_normalized_intensities": [r[5] for r in rows]})
    src = tmp_path / "combined.parquet"
    pq.write_table(table, src, row_group_size=2)
    frozen = {"molecules": {"b2_x": {"molecule_key": "KEY_A", "query_observation_keys": ["q1"], "references_kept": {"1": ["t1"], "3": ["t1", "t2", "r1"], "10": ["t1", "t2", "r1"]}}}}
    monkeypatch.setattr(conditions, "frozen", lambda tier: frozen if tier == 2 else {"molecules": {}})
    monkeypatch.setattr(peak_hash, "COMBINED", src)
    monkeypatch.setattr(peak_hash, "PATH", tmp_path / "peak_hash.parquet")
    monkeypatch.setattr(peak_hash, "TWINS", tmp_path / "peak_twins.parquet")
    for f in (peak_hash.hashes, peak_hash.twins, conditions.twin_observation_keys):
        f.cache_clear()
    h = peak_hash.build_hashes(processes=1, log=lambda m: None).set_index("observation_key")["peak_hash"]
    assert h["q1"] == h["t1"] == h["o1"] != h["t2"]  # t2 differs at 4 decimals (a rounding boundary) but is within 1e-4
    peak_hash.hashes.cache_clear()
    tw = peak_hash.build_twins(log=lambda m: None)
    t2 = tw[tw["tier"] == 2].set_index("twin_observation_key")
    assert sorted(t2.index) == ["t1", "t2"] and t2.loc["t1", "rule"] == "both" and t2.loc["t2", "rule"] == "tolerance"
    assert not t2.loc["t1", "same_instrument_class"] and t2.loc["t2", "same_instrument_class"]
    peak_hash.twins.cache_clear(); conditions.twin_observation_keys.cache_clear()
    assert conditions.twin_observation_keys(2) == {"t1", "t2"} and conditions.twin_observation_keys(1) == frozenset()
    mk, ok = [r[1] for r in rows], [r[0] for r in rows]
    assert conditions.library_mask(mk, ok, 2, "class1").tolist() == [False, False, False, True, True, True]
    assert conditions.library_mask(mk, ok, 2, "class1_k1").tolist() == [False, False, False, False, False, True]  # t1 is kept, and hidden
    assert conditions.library_mask(mk, ok, 2, "class1_k3").tolist() == [False, False, False, True, False, True]
    assert conditions.library_mask(mk, ok, 2, "class2").tolist() == [False, False, False, False, False, True]
    with pytest.raises(ValueError):  # a cache built from another table is refused
        pq.write_table(table.slice(0, 5), src)
        peak_hash.twins.cache_clear()
        peak_hash.twins()
    for f in (peak_hash.hashes, peak_hash.twins, conditions.twin_observation_keys):
        f.cache_clear()


def test_selection_helpers():
    rows = pd.DataFrame({"adduct": ["[M+H]+"] * 5 + ["[M+Na]+"] * 2 + ["[M-H]-"]}, index=range(8))
    picked = build.pick_spectra(rows, 4, np.random.default_rng(0))
    assert len(picked) == 4 and picked.adduct.nunique() == 3  # round-robin over adducts first
    assert build.pick_spectra(rows, 10, np.random.default_rng(0)).equals(rows)
    assert [build.refs_bucket(n) for n in (0, 1, 5, 6, 50, 51)] == ["0", "1-5", "1-5", "6-50", "6-50", ">50"]
    assert build.mass_bin(347.9) == "<348" and build.mass_bin(348.0) == ">=348"


def test_tier2_answers_follow_the_frozen_definition():
    """A library added after the freeze changes the fresh draw and a molecule's best query library; the answers must
    still be the frozen molecules with their frozen query libraries and query spectra (28 October 2026)."""
    smiles = {"KA": CAFFEINE, "KB": THEOBROMINE, "KC": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
              "NP1": "CC(=O)Oc1ccccc1C(=O)O", "NP2": "CCCCCCCCCCCCCCCCCCCCCCCCC(=O)O"}
    rows = [("KA", "libA", "Orbitrap", "a1"), ("KA", "libA", "Orbitrap", "a2"), ("KA", "libB", "QTOF", "b1"),
            ("KB", "libA", "Orbitrap", "a3"), ("KB", "libB", "QTOF", "b2"),
            ("KC", "libB", "QTOF", "c1"), ("KC", "libB", "QTOF", "c2"), ("KC", "libA", "Orbitrap", "a4"),
            ("NP1", "enveda-np-examples", "timsTOF", "e1"), ("NP2", "enveda-np-examples", "timsTOF", "e2"),
            ("KA", "libNew", "Orbitrap", "n1"), ("KA", "libNew", "Orbitrap", "n2"), ("KA", "libNew", "Orbitrap", "n3")]  # added after the freeze
    table = pd.DataFrame([{"molecule_key": k, "inchikey14": f"IK{k}", "normalized_smiles": smiles[k], "molecular_formula": "", "adduct": "[M+H]+",
                           "instrument_class": c, "ingest_lib": lib, "observation_key": o} for k, lib, c, o in rows])
    coconut = {f"IK{k}": smiles[k] for k in ("KA", "KB", "KC")}
    frozen = {"molecules": {"b2_a": {"molecule_key": "KA", "query_lib": "libA", "query_observation_keys": ["a1", "a2"]},
                            "b2_c": {"molecule_key": "KC", "query_lib": "libB", "query_observation_keys": ["c1", "c2"]}}}
    fresh, fq = build.tier2(table, np.random.default_rng(0), coconut, set())
    assert sorted(fresh.index) == ["KA", "KB", "KC"] and fresh.loc["KA", "query_lib"] == "libNew"  # the draw has moved
    assert set(fq[fq.molecule_key == "KA"].observation_key) == {"n1", "n2", "n3"}
    a, q = build.tier2(table, np.random.default_rng(0), coconut, set(), frozen)
    assert sorted(a.index) == ["KA", "KC"] and a.loc["KA", "query_lib"] == "libA" and a.loc["KC", "query_lib"] == "libB"
    assert set(q.observation_key) == {"a1", "a2", "c1", "c2"}
    assert a.loc["KA", "n_reference_spectra"] == 4 and a.loc["KA", "n_reference_libs"] == 2 and a.loc["KC", "n_reference_spectra"] == 1
