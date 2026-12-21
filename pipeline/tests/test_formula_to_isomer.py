"""The formula -> isomer stage (pipeline/formula_to_isomer/): the neutral-form rule and the isotope labels on known
molecules, the drop reasons, the competition key against the archived scorer's, the merge of entries that share a
competition key within a formula, an index built from a tiny list and read back (exact match only, an absent key
returns nothing, merged flags OR-ed, a resumed build equal to a fresh one); the cut over the formulas with a known
structure (the order, `top`, formulas without an entry passed over, formulas without a score unranked, short lists,
molecules without a usable spectrum or a formula), the posterior over a molecule's formulas, the confidence and the cut
by share (posterior.py), which is the stage's default, the candidates/v1 contract and the restriction check, formula keys
kept exactly above 2**63 and below float64's precision; and the whole pipeline (pipeline/run.py) end to end on a tiny
spectra file, each stage also run on its own."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from pipeline import run as P
from pipeline.formula import rules as R
from pipeline.formula import stage as FS
from pipeline.formula_rank import stage as FR
from pipeline.formula_to_isomer import index as X
from pipeline.formula_to_isomer import posterior as PO
from pipeline.formula_to_isomer import stage as S
from pipeline.formula_to_isomer import structures as T
from pipeline.formula_to_isomer.lookup import Index


def fkey(formula: str) -> int:
    return int(R.pack_keys(R.parse_formula(formula))[0])


def formula_of(key: int) -> str:
    return R.formula_string(R.unpack_keys([key]))


# ------------------------------------------------------------------------------------------------- the neutral form

@pytest.mark.parametrize("smiles, formula, charge", [
    ("CC(=O)[O-]", "C2H4O2", -1),                 # a carboxylate: one H added
    ("C[NH3+]", "CH5N", 1),                       # a protonated amine: one H removed
    ("C[N+](C)(C)C", "C4H11N", 1),                # a quaternary ammonium cation: its formula minus one H
    ("C[N+](C)(C)CC(=O)[O-]", "C5H11NO2", 0),     # a zwitterion: unchanged
    ("[O-]C(=O)CC([O-])=O", "C3H4O4", -2),        # a dianion: two H added
    ("CC(=O)O", "C2H4O2", 0),
])
def test_neutral_form_shifts_one_hydrogen_per_charge(smiles, formula, charge):
    f = T.neutral_form(smiles)
    assert f.drop is None and formula_of(f.formula_key) == formula and f.charge == charge
    assert not f.labelled and f.smiles == smiles  # the structure is not edited: the SMILES is stored as given


def test_isotope_labels_are_stripped_and_filed_under_the_unlabelled_formula():
    f = T.neutral_form("[13CH3]C(=O)O")
    assert f.drop is None and f.labelled and formula_of(f.formula_key) == "C2H4O2" and f.smiles == "CC(=O)O"
    d = T.neutral_form("[2H]C([2H])([2H])O")
    assert d.drop is None and d.labelled and formula_of(d.formula_key) == "CH4O" and "2H" not in d.smiles
    assert T.competition_key(d.smiles) == T.competition_key("CO")  # the stored SMILES is methanol again


@pytest.mark.parametrize("smiles, reason, rule", [
    ("C1CC", "unparsable", None),
    ("", "unparsable", None),
    ("CC.O", "several_components", None),
    ("c1ccccc1[Si](C)(C)C", "element_outside_the_ten", None),
    ("C[As](C)C", "element_outside_the_ten", None),
    ("O=[N+]=O", "negative_hydrogen", None),       # a cation without a hydrogen to remove
    ("BrC(Br)(Br)" + "C(Br)(Br)" * 6 + "C(Br)(Br)Br", "count_overflows_the_key", None),  # 18 bromines: the field holds 15
    ("[CH3]", "fails_the_rules", "parity"),         # a radical
    ("O", "fails_the_rules", "carbon"),
])
def test_neutral_form_drops(smiles, reason, rule):
    f = T.neutral_form(smiles)
    assert f.drop == reason and f.rule == rule and f.formula_key == 0


# ----------------------------------------------------------------------------------------------- the competition key

KEY_CASES = ["CC(=O)O", "CC(=O)[O-]", "C[N+](C)(C)C", "C[NH3+]", "C[N+](C)(C)CC(=O)[O-]", "Oc1ccccn1", "O=c1cccc[nH]1", "CC(O)=C", "CC(=O)C",
             "C[C@H](N)C(=O)O", "CC(N)C(=O)O", "[2H]C([2H])([2H])O", "C1CC", "",
             "OC1C(O)C(OC2=C(Oc3cc(O)cc(O)c3C2=O)c2ccc(O)c(O)c2)OC(COC2OC(C)C(O)C(O)C2O)C1O"]  # ... rutin


def test_competition_key_is_the_archived_scorers():
    from benchmark.scorer import key_and_composition
    for s in KEY_CASES:
        assert T.competition_key(s) == key_and_composition(s)[0], s
    assert T.competition_key("Oc1ccccn1") == T.competition_key("O=c1cccc[nH]1")  # a tautomer pair is one molecule
    assert T.competition_key("CC(O)=C") == T.competition_key("CC(=O)C")
    assert T.competition_key("C[C@H](N)C(=O)O") == T.competition_key("CC(N)C(=O)O")  # stereochemistry removed
    assert T.competition_key("CC(=O)[O-]") == T.competition_key("CC(=O)O")  # InChI's first block of a carboxylate is the acid's
    assert T.competition_key("C1CC") is None


# -------------------------------------------------------------------------------------------------------- the merge

def entries(rows: list[dict]) -> pa.Table:
    base = {"key": "AAAAAAAAAAAAAA", "smiles": "C", "biological": False, "cid": -1, "pmid_count": 0, "patent_count": 0, "n_taxa": 0,
            **{f: False for f in X.FLAGS}, "charge": 0, "labelled": False}
    return pa.Table.from_pylist([{**base, **r} for r in rows], schema=X.SCHEMA)


def test_merge_keeps_one_entry_per_key_within_a_formula():
    a, b = fkey("C2H4O2"), fkey("C3H6O")
    t = entries([
        {"formula_key": a, "key": "KEYONE", "smiles": "z", "cid": 50, "pmid_count": 9, "in_norman": True},
        {"formula_key": a, "key": "KEYONE", "smiles": "y", "biological": True, "cid": -1, "n_taxa": 4, "in_coconut": True, "charge": -1},
        {"formula_key": a, "key": "KEYTWO", "smiles": "b", "cid": 7, "patent_count": 3},
        {"formula_key": a, "key": "KEYTWO", "smiles": "a", "cid": 5, "patent_count": 3},          # same literature: the lowest cid
        {"formula_key": a, "key": "KEYTWO", "smiles": "c", "cid": -1, "patent_count": 4},         # more literature wins over a cid
        {"formula_key": b, "key": "KEYTHREE", "smiles": "x", "cid": -1},
        {"formula_key": b, "key": "KEYTHREE", "smiles": "w", "cid": -1},                          # all else equal: the SMILES
        {"formula_key": b, "key": "KEYONE", "smiles": "v", "cid": 2},                              # KEYONE under a second formula
    ])
    m, counts = X.merge(t)
    rows = m.to_pylist()
    assert [(r["formula_key"], r["key"], r["smiles"]) for r in rows] == [(a, "KEYONE", "y"), (a, "KEYTWO", "c"), (b, "KEYONE", "v"), (b, "KEYTHREE", "w")]
    one = rows[0]  # the biological entry is kept, the group's flags OR-ed and counts the maximum
    assert one["biological"] and one["cid"] == 50 and one["charge"] == -1 and one["in_coconut"] and one["in_norman"]  # the other entry's cid
    assert one["pmid_count"] == 9 and one["n_taxa"] == 4
    assert rows[1]["patent_count"] == 4 and rows[1]["cid"] == 5  # the kept entry has none: the group's lowest
    assert counts["entries_merged_away"] == 4 and counts["groups_with_several_entries"] == 3 and counts["entries_in_those_groups"] == 7
    assert counts["keys_under_two_or_more_formulas"] == 1 and counts["keys_under_two_or_more_formulas_examples"] == ["KEYONE"]
    assert counts["groups_whose_cid_is_another_entry's"] == 2
    m2, _ = X.merge(t.take(pa.array(np.arange(t.num_rows)[::-1])))  # the input order does not matter
    assert m2.equals(m)


# -------------------------------------------------------------------------------------------- an index of a tiny list

LIST = [  # (smiles, tier, cid, pmid_count, patent_count, n_taxa, flags set)
    ("CC(=O)O", "B", 176, 10, 5, 0, {"in_norman"}),
    ("CC(=O)[O-]", "A", -1, 0, 0, 3, {"in_coconut"}),     # acetate: acetic acid's key under C2H4O2, kept for being biological
    ("[13CH3]C(=O)O", "B", 99, 0, 0, 0, {"hmdb"}),        # labelled acetic acid: the same group
    ("COC=O", "B", 7865, 1, 0, 0, set()),                  # methyl formate: C2H4O2, another key
    ("OCC=O", "B", 756, 0, 0, 0, set()),                   # glycolaldehyde: C2H4O2, another key
    ("Oc1ccccn1", "B", 8871, 3, 0, 0, set()),              # 2-hydroxypyridine and 2-pyridone: one key
    ("O=c1cccc[nH]1", "B", 8872, 1, 0, 0, {"kegg"}),
    ("C[N+](C)(C)C", "B", 14798, 0, 0, 0, set()),          # filed under C4H11N
    ("CCN(C)C", "B", 11723, 0, 0, 0, set()),               # C4H11N, another key
    ("c1ccccc1[Si](C)(C)C", "B", 1, 0, 0, 0, set()),       # dropped: silicon
    ("C1CC", "B", 2, 0, 0, 0, set()),                      # dropped: unparsable
    ("CC.O", "B", 3, 0, 0, 0, set()),                      # dropped: several components
    ("O", "B", 962, 0, 0, 0, set()),                       # dropped: no carbon
]


def write_list(path, rows=LIST, row_group_size=None):
    recs = [{"molecule_key": "LISTKEY", "smiles": s, "exact_mass": float(i), "tier": tier, "cid": cid, "pmid_count": p, "patent_count": q,
             "n_taxa": n, **{f: f in flags for f in X.FLAGS}} for i, (s, tier, cid, p, q, n, flags) in enumerate(rows)]
    schema = pa.schema([("molecule_key", pa.large_string()), ("smiles", pa.large_string()), ("exact_mass", pa.float64()), ("tier", pa.string()),
                        ("cid", pa.int64()), ("pmid_count", pa.int32()), ("patent_count", pa.int32()), ("n_taxa", pa.int32()), *[(f, pa.bool_()) for f in X.FLAGS]])
    pq.write_table(pa.Table.from_pylist(recs, schema=schema), path, row_group_size=row_group_size)
    return path


@pytest.fixture(scope="module")
def tiny_index(tmp_path_factory):
    d = tmp_path_factory.mktemp("formula_to_isomer")
    lst = write_list(d / "list.parquet", row_group_size=5)
    rec = X.build(lst, d / "index", processes=1, chunk_rows=3, log=lambda *a: None)
    return d, lst, rec


def test_index_counts(tiny_index):
    _, _, rec = tiny_index
    c = rec["counts"]
    assert c["entries_read"] == 13 and c["dropped_total"] == 4 and c["filed"] == 9
    assert c["dropped"]["element_outside_the_ten"] == 1 and c["dropped"]["unparsable"] == 1 and c["dropped"]["several_components"] == 1
    assert c["dropped"]["fails_the_rules"] == 1 and c["fails_the_rules_by_rule"]["carbon"] == 1
    assert c["filed_with_shifted_charge"] == 2 and c["filed_with_labels_stripped"] == 1
    assert c["key_differs_from_list_key"] == 9  # the tiny list's molecule_key is a placeholder
    assert c["entries_merged_away"] == 3 and c["rows"] == 6 and c["formulas"] == 3 and c["keys_under_two_or_more_formulas"] == 0
    assert rec["timing"]["chunks"] == 5  # row groups of 5, 5 and 3 rows, chunks of 3: 2 + 2 + 1


def test_lookup_exact_match_and_merged_flags(tiny_index):
    d, _, _ = tiny_index
    idx = Index(d / "index")
    e = idx.entries(fkey("C2H4O2")).to_pylist()
    assert len(e) == 3 and all(r["formula_key"] == fkey("C2H4O2") for r in e)
    assert [r["key"] for r in e] == sorted(r["key"] for r in e)
    acid = [r for r in e if r["key"] == T.competition_key("CC(=O)O")][0]
    assert acid["smiles"] == "CC(=O)[O-]" and acid["biological"] and acid["charge"] == -1 and acid["cid"] == 99 and not acid["labelled"]
    assert acid["in_coconut"] and acid["in_norman"] and acid["hmdb"] and acid["pmid_count"] == 10 and acid["patent_count"] == 5 and acid["n_taxa"] == 3
    assert {r["smiles"] for r in e} == {"CC(=O)[O-]", "COC=O", "OCC=O"}
    amines = idx.entries(fkey("C4H11N")).to_pylist()
    assert {r["smiles"] for r in amines} == {"C[N+](C)(C)C", "CCN(C)C"} and {r["charge"] for r in amines} == {0, 1}
    for absent in ("C2H4O3", "C2H6O", "CH4", "C4H10N2"):  # formulas with no entry, some next to ones with entries
        assert idx.span(fkey(absent)) == (0, 0) and idx.entries(fkey(absent)).num_rows == 0
    assert idx.span(0) == (0, 0) and idx.span(np.iinfo(np.uint64).max) == (0, 0)
    assert idx.table.num_rows == 6


def test_tautomer_pair_is_one_row(tiny_index):
    d, _, _ = tiny_index
    e = Index(d / "index").entries(fkey("C5H5NO")).to_pylist()
    assert len(e) == 1 and e[0]["smiles"] == "Oc1ccccn1" and e[0]["cid"] == 8871 and e[0]["kegg"] and e[0]["pmid_count"] == 3


def test_a_resumed_build_equals_a_fresh_one(tiny_index, tmp_path):
    d, lst, rec = tiny_index
    fresh = Index(d / "index").table
    out = tmp_path / "index"
    X.build(lst, out, processes=2, chunk_rows=3, log=lambda *a: None)
    assert Index(out).table.equals(fresh)
    X.part_path(out, 1).unlink()
    (out / X.RECORD_FILE).unlink()
    again = X.build(lst, out, processes=1, chunk_rows=3, log=lambda *a: None)
    assert again["timing"]["chunks_filed_this_run"] == 1 and Index(out).table.equals(fresh)
    with pytest.raises(RuntimeError):
        X.build(lst, out, processes=1, chunk_rows=4, log=lambda *a: None)  # parts of another plan



# --------------------------------------------------------------------------------------------------------- the cut

def test_walk_takes_the_first_top_formulas_with_a_known_structure():
    codes = np.array([0, 0, 0, 0, 0, 1, 1, 2])
    known = np.array([False, True, False, True, True, False, True, False])
    taken, passed, rank = S.walk(codes, known, 2)
    assert taken.tolist() == [False, True, False, True, False, False, True, False]
    assert passed.tolist() == [True, False, True, False, False, True, False, True]
    assert rank[taken].tolist() == [1, 2, 1]
    taken, passed, rank = S.walk(codes, known, 1)  # the walk stops at the first formula with a known structure
    assert taken.tolist() == [False, True, False, False, False, False, True, False]
    assert passed.tolist() == [True, False, False, False, False, True, False, True]
    assert all(len(x) == 0 for x in S.walk(np.zeros(0, np.int64), np.zeros(0, bool), 3))


def write_scores(path: Path, rows, molecules, restrict_to=None) -> Path:
    """A scores/v1 directory: (molecule_id, formula, llr) rows and (molecule_id, n_formulas, n_spectra_usable)
    molecules; `restrict_to` a keys file the record says the scores were restricted to."""
    path.mkdir(parents=True, exist_ok=True)
    mid = np.array([r[0] for r in rows], object)
    fk = np.array([fkey(r[1]) for r in rows], np.uint64)
    llr = np.array([r[2] for r in rows], np.float64)
    o = FR.order(mid, llr, fk)
    cols = {"molecule_id": pa.array(mid[o].tolist(), pa.string()), "formula_key": pa.array(fk[o], pa.uint64())}
    for s in FR.SCHEMA.names[2:]:
        cols[s] = pa.array(llr[o] if s == "llr" else np.full(len(o), np.nan), pa.float64())
    pq.write_table(pa.table(cols, schema=FR.SCHEMA), path / "scores.parquet")
    mols = [{"molecule_id": m, "n_formulas": nf, "n_scored": int((mid == m).sum()), "n_unscored": int(np.isnan(llr[mid == m]).sum()),
             "n_spectra": 1, "n_spectra_usable": u, "seconds": 0.0} for m, nf, u in molecules]
    pq.write_table(pa.Table.from_pylist(mols, schema=FR.MOLECULE_SCHEMA), path / "molecules.parquet")
    record = {"stage": "formula_rank", "contract": FR.CONTRACT, "config": {"restricted": restrict_to is not None},
              "input": {"restrict_to": None if restrict_to is None else str(restrict_to),
                        "restrict_to_sha256": None if restrict_to is None else FR.sha256(restrict_to)}}
    (path / "record.json").write_text(json.dumps(record))
    return path


SCORES = [("a", "C3H6O", 9.0), ("a", "C4H11N", 5.0), ("a", "C2H4O2", 5.0), ("a", "CH4", 4.0), ("a", "C5H5NO", 3.0),  # a tie: the key decides
          ("b", "C5H5NO", 1.0), ("b", "CH4", 0.5),
          ("c", "C2H4O2", float("nan")),                       # no usable spectrum: nothing has a score
          ("e", "CH4", 2.0), ("e", "C3H6O", 1.0),              # scored, none with a known structure
          ("f", "C4H11N", 0.1), ("f", "C2H4O2", float("nan"))]  # a formula without a score is not ranked, entries or not
MOLECULES = [("a", 5, 1), ("b", 9, 1), ("c", 1, 0), ("d", 0, 0), ("e", 2, 1), ("f", 2, 1)]  # "d": no formula enumerated


def test_the_cut_end_to_end(tiny_index, tmp_path):
    d, _, _ = tiny_index
    idx = Index(d / "index")
    scores = write_scores(tmp_path / "scores", SCORES, MOLECULES)
    rec = S.run(scores, tmp_path / "out", idx, top=2, rule="top", log=lambda *a: None)
    c = pq.read_table(tmp_path / "out" / "candidates.parquet")
    assert c.schema.equals(S.CANDIDATE_SCHEMA)
    got = [(r["molecule_id"], formula_of(r["formula_key"]), r["formula_rank"], r["formula_llr"], r["smiles"]) for r in c.to_pylist()]
    want = ([("a", "C2H4O2", 1, 5.0, e["smiles"]) for e in idx.entries(fkey("C2H4O2")).to_pylist()]
            + [("a", "C4H11N", 2, 5.0, e["smiles"]) for e in idx.entries(fkey("C4H11N")).to_pylist()]
            + [("b", "C5H5NO", 1, 1.0, "Oc1ccccn1")] + [("f", "C4H11N", 1, 0.1, e["smiles"]) for e in idx.entries(fkey("C4H11N")).to_pylist()])
    assert got == want
    m = pq.read_table(tmp_path / "out" / "molecules.parquet")
    assert m.schema.equals(S.MOLECULE_SCHEMA)
    m = m.to_pandas().set_index("molecule_id")
    assert list(m.index) == ["a", "b", "c", "d", "e", "f"]
    assert m.status.to_dict() == {"a": "full", "b": "short", "c": "no_usable_spectrum", "d": "no_formula", "e": "none_known", "f": "short"}
    assert m.loc["a", ["n_scored", "n_passed_over", "n_taken", "n_candidates"]].tolist() == [5, 1, 2, 5]  # CH4 and C5H5NO are never reached
    assert m.loc["b", ["n_passed_over", "n_taken", "n_candidates"]].tolist() == [1, 1, 1]
    assert m.loc["e", ["n_scored", "n_passed_over", "n_taken"]].tolist() == [2, 2, 0]
    assert m.loc["f", ["n_scored", "n_unscored", "n_taken"]].tolist() == [2, 1, 1] and m.loc["c", ["n_scored", "n_unscored"]].tolist() == [1, 1]
    s = pq.read_table(scores / "molecules.parquet").to_pandas().set_index("molecule_id")  # the scorer's counts, as the scorer means them
    assert (m[["n_formulas", "n_scored", "n_unscored"]] == s.loc[m.index, ["n_formulas", "n_scored", "n_unscored"]]).all().all()
    k = rec["counts"]
    assert k["molecules_by_status"] == {"full": 1, "short": 2, "below_share": 0, "none_known": 1, "no_usable_spectrum": 1, "no_formula": 1}
    # the posterior and the confidence: a's formulas with an entry are C2H4O2 (3 structures, llr 5), C4H11N (2, llr 5) and C5H5NO (1, llr 3)
    low = np.exp(PO.A * (3.0 - 5.0))
    f = pq.read_table(tmp_path / "out" / "formulas.parquet")
    assert f.schema.equals(S.FORMULA_SCHEMA)
    got_f = [(r["molecule_id"], formula_of(r["formula_key"]), r["formula_rank"], r["formula_llr"], r["n_entries"]) for r in f.to_pylist()]
    assert got_f == [("a", "C2H4O2", 1, 5.0, 3), ("a", "C4H11N", 2, 5.0, 2), ("b", "C5H5NO", 1, 1.0, 1), ("f", "C4H11N", 1, 0.1, 2)]
    assert np.allclose(f.column("posterior").to_numpy(), [3 / (5 + low), 2 / (5 + low), 1.0, 1.0], rtol=1e-12)
    assert f.column("n_entries").to_numpy().sum() == c.num_rows  # a formula's entries are its candidates
    assert np.isclose(m.loc["a", "confidence"], 5 / (5 + low), rtol=1e-12) and m.loc["a", "n_beyond"] == 1  # C5H5NO, scored and with an entry, is beyond the cut
    assert m.confidence[["b", "f"]].tolist() == [1.0, 1.0] and m.n_beyond[["b", "c", "d", "e", "f"]].tolist() == [0, 0, 0, 0, 0]
    assert m.confidence[["c", "d", "e"]].tolist() == [0.0, 0.0, 0.0]  # nothing handed on
    assert rec["config"]["rule"] == "top" and rec["config"]["min_share"] is None and rec["config"]["posterior"]["a"] == PO.A
    assert k["formulas_beyond"] == 1 and rec["outputs"] == list(S.OUTPUTS)
    assert k["formulas_scored"] == len(SCORES) and k["formulas_unscored"] == 2
    assert k["formulas_taken"] == 4 and k["formulas_passed_over"] == 4 and k["candidates"] == c.num_rows == 8
    assert rec["contract"] == S.CONTRACT and rec["config"]["top"] == 2
    assert json.loads((tmp_path / "out" / "record.json").read_text())["counts"] == k
    one = S.run(scores, tmp_path / "one", idx, top=1, rule="top", log=lambda *a: None)
    assert one["counts"]["formulas_taken"] == 3 and one["counts"]["molecules_by_status"]["full"] == 3
    wide = S.run(scores, tmp_path / "wide", idx, rule="top", log=lambda *a: None)  # the fixed cut's own default, 20: a molecule with fewer is short, never padded
    assert wide["config"]["top"] == S.TOP == 20 and wide["counts"]["formulas_taken"] == 5 and wide["counts"]["molecules_by_status"]["full"] == 0
    with pytest.raises(ValueError):
        S.run(scores, tmp_path / "zero", idx, top=0, rule="top", log=lambda *a: None)


# ------------------------------------------------------------------------------- the posterior and the cut by share

def test_the_posterior_is_the_prior_times_the_evidence():
    code = np.array([0, 0, 0, 0, 1, 1, 2])
    llr = np.array([2.0, 1.5, 1.0, 0.5, 3.0, 3.0, 1.0])
    n = np.array([0, 4, 1, 10, 2, 6, 0])  # molecule 0's best formula has no structure; molecule 2 has none at all
    p = PO.posterior(code, llr, n, a=2.0)
    w = np.array([0, 4 * np.exp(0.0), 1 * np.exp(-1.0), 10 * np.exp(-2.0)])  # relative to the best formula with a structure (llr 1.5)
    assert np.allclose(p[:4], w / w.sum(), rtol=1e-12) and p[0] == 0.0
    assert np.allclose(p[4:6], [0.25, 0.75]) and p[6] == 0.0  # equal evidence: the prior alone, 2 structures against 6
    assert np.allclose([p[:4].sum(), p[4:6].sum()], 1.0)
    assert np.allclose(PO.posterior(code, llr + 100.0, n, a=2.0), p)  # only differences of llr within a molecule count
    s = PO.share(p, n)
    assert s[0] == 0.0 and s[6] == 0.0 and np.allclose(s[1:4], p[1:4] / n[1:4])
    assert (np.diff(s[1:4]) < 0).all()  # the share falls along the scorer's order, whatever the entry counts
    taken = np.array([False, True, True, False, True, False, False])
    assert np.allclose(PO.confidence(code, p, taken, 4), [p[1] + p[2], 0.25, 0.0, 0.0])  # a molecule without rows: 0
    assert len(PO.posterior(np.zeros(0, np.int64), np.zeros(0), np.zeros(0))) == 0


def test_walk_share_stops_at_the_first_formula_below_the_share():
    codes = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2])
    known = np.array([False, True, True, False, True, True, True, True, False])
    shares = np.array([0.0, 0.3, 0.2, 0.0, 0.01, 0.2, 0.001, 0.0005, 0.0])
    taken, passed, rank = S.walk_share(codes, known, shares, 10, 0.05)
    assert taken.tolist() == [False, True, True, False, False, False, True, False, False]  # molecule 1's first formula is handed on below the share
    assert passed.tolist() == [True, False, False, True, False, False, False, False, True]  # walked past before the stop; nothing after it is visited
    assert rank[taken].tolist() == [1, 2, 1]
    for top in (1, 2, 10):  # a threshold of 0 stops nowhere: the fixed cut
        assert all((x == y).all() for x, y in zip(S.walk_share(codes, known, shares, top, 0.0), S.walk(codes, known, top)))
    capped = S.walk_share(codes, known, shares, 1, 0.05)[0]  # `top` is still the most
    assert capped.tolist() == [False, True, False, False, False, False, True, False, False]
    assert all(len(x) == 0 for x in S.walk_share(np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0), 3, 0.1))


def test_the_cut_by_share_end_to_end(tiny_index, tmp_path):
    d, _, _ = tiny_index
    idx = Index(d / "index")
    scores = write_scores(tmp_path / "scores", SCORES, MOLECULES)
    low = np.exp(PO.A * (3.0 - 5.0))  # a's third formula with an entry, C5H5NO: one structure, 2 llr below the first
    share_c5 = low / (5 + low)
    rec = S.run(scores, tmp_path / "out", idx, rule="share", min_share=share_c5 * 1.01, log=lambda *a: None)
    m = pq.read_table(tmp_path / "out" / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert m.status.to_dict() == {"a": "below_share", "b": "short", "c": "no_usable_spectrum", "d": "no_formula", "e": "none_known", "f": "short"}
    assert m.loc["a", ["n_passed_over", "n_taken", "n_candidates", "n_beyond"]].tolist() == [2, 2, 5, 1]  # CH4 is walked past on the way to the stop
    assert np.isclose(m.loc["a", "confidence"], 5 / (5 + low), rtol=1e-12)
    assert rec["config"]["rule"] == "share" and rec["config"]["top"] == PO.TOP_SHARE and np.isclose(rec["config"]["min_share"], share_c5 * 1.01)
    assert rec["counts"]["molecules_by_status"]["below_share"] == 1 and rec["counts"]["formulas_taken"] == 4
    fixed = S.run(scores, tmp_path / "fixed", idx, top=2, rule="top", log=lambda *a: None)
    assert pq.read_table(tmp_path / "out" / "candidates.parquet").equals(pq.read_table(tmp_path / "fixed" / "candidates.parquet"))  # here the two cuts agree
    assert fixed["counts"]["candidates"] == rec["counts"]["candidates"] == 8
    # a threshold just under that share hands the third formula on: every scored formula with an entry, so the molecule is short
    S.run(scores, tmp_path / "deeper", idx, rule="share", min_share=share_c5 * 0.99, log=lambda *a: None)
    deeper = pq.read_table(tmp_path / "deeper" / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert deeper.loc["a", ["status", "n_taken", "n_candidates", "n_beyond"]].tolist() == ["short", 3, 6, 0] and np.isclose(deeper.loc["a", "confidence"], 1.0, rtol=1e-12)
    f = pq.read_table(tmp_path / "deeper" / "formulas.parquet").to_pandas()
    assert [formula_of(k) for k in f.formula_key[f.molecule_id == "a"]] == ["C2H4O2", "C4H11N", "C5H5NO"] and f.formula_rank[f.molecule_id == "a"].tolist() == [1, 2, 3]
    one = S.run(scores, tmp_path / "one", idx, top=1, rule="share", log=lambda *a: None)  # `top` caps the cut by share too
    assert one["counts"]["formulas_taken"] == 3 and one["counts"]["molecules_by_status"]["full"] == 3
    for bad in ({"rule": "mass"}, {"rule": "share", "min_share": 1.5}, {"rule": "share", "top": 0}):
        with pytest.raises(ValueError):
            S.run(scores, tmp_path / "bad", idx, log=lambda *a: None, **bad)


def test_the_default_cut_is_by_share(tiny_index, tmp_path):
    d, _, _ = tiny_index
    scores = write_scores(tmp_path / "scores", SCORES, MOLECULES)
    rec = S.run(scores, tmp_path / "out", Index(d / "index"), log=lambda *a: None)
    k = rec["config"]
    assert (k["rule"], k["top"], k["min_share"]) == ("share", PO.TOP_SHARE, PO.MIN_SHARE) and k["cut"] == S.CUT_SHARE
    named = S.run(scores, tmp_path / "named", Index(d / "index"), rule="share", log=lambda *a: None)
    assert pq.read_table(tmp_path / "out" / "candidates.parquet").equals(pq.read_table(tmp_path / "named" / "candidates.parquet"))
    # with the shipped threshold, molecule a's third formula (one structure, 2 llr below the first: a share of 1.35e-5) is below it
    m = pq.read_table(tmp_path / "out" / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert m.loc["a", ["status", "n_taken", "n_beyond"]].tolist() == ["below_share", 2, 1]
    fixed = S.run(scores, tmp_path / "fixed", Index(d / "index"), rule="top", log=lambda *a: None)
    assert fixed["config"]["cut"] == S.CUT and fixed["counts"]["formulas_taken"] == rec["counts"]["formulas_taken"] + 1


def test_the_shipped_posterior_is_the_fits():
    rec = json.loads((Path(S.__file__).resolve().parents[1] / "results" / "formula_to_isomer" / "posterior_cut.json").read_text())
    assert PO.A == rec["fit"]["A_shipped"] == round(rec["fit"]["A"], 1) and PO.MIN_SHARE == rec["min_share"]["shipped"]
    assert rec["folds"].startswith("0 to 4") and "posterior_cut.json" in PO.PROVENANCE
    assert PO.RULE == "share" and PO.TOP_SHARE == 100 and S.TOP == 20  # the default cut is by share; the fixed cut's default stays 20


def test_scores_restricted_to_another_list_are_refused(tiny_index, tmp_path):
    d, _, _ = tiny_index
    idx = Index(d / "index")
    other = tmp_path / "other_keys.npy"
    np.save(other, np.array(sorted([fkey("C2H4O2"), fkey("CH4")]), np.uint64))
    with pytest.raises(ValueError, match="restrict-to"):
        S.run(write_scores(tmp_path / "s1", SCORES, MOLECULES, restrict_to=other), tmp_path / "o1", idx, log=lambda *a: None)
    rec = S.run(write_scores(tmp_path / "s2", SCORES, MOLECULES, restrict_to=d / "index" / X.KEYS_FILE), tmp_path / "o2", idx, log=lambda *a: None)
    assert rec["input"]["scores_restricted"] and rec["index"]["formula_keys_sha256"] == FR.sha256(d / "index" / X.KEYS_FILE)


def test_a_scores_table_that_breaks_the_contract_is_refused(tiny_index, tmp_path):
    d, _, _ = tiny_index
    s = write_scores(tmp_path / "s", SCORES, MOLECULES)
    t = pq.read_table(s / "scores.parquet")
    pq.write_table(t.take(pa.array(np.arange(t.num_rows)[::-1])), s / "scores.parquet")  # out of order
    with pytest.raises(ValueError, match="order"):
        S.run(s, tmp_path / "o", Index(d / "index"), log=lambda *a: None)
    pq.write_table(pa.concat_tables([t, t.slice(0, 1)]).sort_by([("molecule_id", "ascending")]), s / "scores.parquet")  # a pair twice
    with pytest.raises(ValueError):
        S.run(s, tmp_path / "o", Index(d / "index"), log=lambda *a: None)
    (s / "record.json").unlink()
    with pytest.raises(FileNotFoundError):
        S.run(s, tmp_path / "o", Index(d / "index"), log=lambda *a: None)


def test_formula_keys_keep_every_bit(tmp_path):
    """The key is a uint64 with carbon in the top bits and iodine in the lowest: 64 carbons put it above 2**63 (an int64
    cast makes it negative), and formulas that differ only in bromine and iodine differ below float64's precision. The
    scorer's membership test, the cut's order, the lookup and the candidates keep such keys exactly."""
    big, low1, low2 = "C64H130", "CH2I2", "CH2BrI"
    assert fkey(big) >= 2 ** 63 and all(int(np.float64(fkey(f))) != fkey(f) for f in (low1, low2))
    lst = write_list(tmp_path / "list.parquet", [("C" * 64, "B", 1, 0, 0, 0, set()), ("ICI", "B", 2, 0, 0, 0, set()), ("BrCI", "B", 3, 0, 0, 0, set())])
    X.build(lst, tmp_path / "index", processes=1, chunk_rows=3, log=lambda *a: None)
    keys = np.load(tmp_path / "index" / X.KEYS_FILE)
    probe = np.array([fkey(big), fkey(low1), fkey(low2), fkey(low1) + 1, fkey(big) - 2 ** 63], np.uint64)
    assert FR.member(keys, probe).tolist() == [True, True, True, False, False]
    scores = write_scores(tmp_path / "scores", [("m", big, 1.0), ("m", low2, 1.0), ("m", low1, 1.0)], [("m", 3, 1)])
    S.run(scores, tmp_path / "out", Index(tmp_path / "index"), top=3, rule="top", log=lambda *a: None)
    c = pq.read_table(tmp_path / "out" / "candidates.parquet")
    assert c.schema.field("formula_key").type == pa.uint64()
    got = [(formula_of(k), r) for k, r in zip(c.column("formula_key").to_pylist(), c.column("formula_rank").to_pylist())]
    assert got == [(low1, 1), (low2, 2), (big, 3)]  # the tie broken by the key, compared unsigned


# --------------------------------------------------------------------------------------------- the pipeline, end to end

PROTON = 1.007276


def ion(formula: str) -> float:
    return float(R.mass_of(R.parse_formula(formula)[None, :])[0]) + PROTON


SPECTRA = [  # (molecule_id, formula, fragment ions as formulas of the neutral fragment)
    ("m1", "C2H4O2", ["C2H2O", "CH2O2"]),          # acetic acid: one formula, three known structures
    ("m2", "C4H11N", ["C3H7N", "CH3N"]),           # two known structures
    ("m3", "C5H5NO", None),                         # no peaks: no usable spectrum
    ("m4", "C8H10N4O2", ["C6H7N3O", "C5H5N3"]),     # caffeine: twelve formulas, none in the tiny index
    ("m5", "C5H5NO", ["C4H5N", "C5H3N"]),          # 2-pyridone: one known structure
    ("m6", "C2H4O2", ["C2H2O"]),                    # excluded
]


def write_spectra(path: Path) -> Path:
    rows = []
    for i, (m, f, frags) in enumerate(SPECTRA):
        mz = [ion(x) for x in frags] if frags else []
        rows.append({"molecule_id": m, "spectrum_id": f"s{i}", "ms2_mzs": mz, "ms2_normalized_intensities": [1.0 / (j + 1) for j in range(len(mz))],
                     "adduct": "[M+H]+", "precursor_mz": precursor_mz(float(R.mass_of(R.parse_formula(f)[None, :])[0]), "[M+H]+")})
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_the_pipeline_end_to_end(tiny_index, tmp_path):
    d, _, _ = tiny_index
    spectra = write_spectra(tmp_path / "spectra.parquet")
    (tmp_path / "exclude.txt").write_text("m6\n")
    out = tmp_path / "run"
    # the formula-only set: this test is of the stages before the ranking, and must pass in a checkout with no checkpoint
    recs = P.run(spectra, out, index=d / "index", exclude=tmp_path / "exclude.txt", processes=1, log=lambda *a: None,
                 spectra_state="cleaned", reference=None, weights="formula-only")
    assert recs["formula_to_isomer"]["config"]["rule"] == PO.RULE == "share" and recs["formula_to_isomer"]["config"]["top"] == PO.TOP_SHARE  # the stage's default cut
    assert list(recs) == ["spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"]
    assert recs["spectra"]["output"]["written"] is False  # a cleaned file is passed through, and every stage reads it
    assert recs["formula"]["input"]["spectra"] == str(spectra.resolve()) and recs["formula_to_isomer"]["input"]["spectra_sha256"] == FR.sha256(spectra)
    for stage in recs:
        assert json.loads((out / stage / "record.json").read_text())["stage"] == stage
    scores = FR.read_scores(out / "formula_rank").to_pandas()
    keys = np.load(d / "index" / X.KEYS_FILE)
    assert set(scores.formula_key) <= set(keys.tolist())  # only formulas with a known structure were scored
    assert recs["formula_rank"]["counts"]["formulas_left_out_by_restriction"] == recs["formula"]["counts"]["formulas"] - len(scores) > 0
    m = pd.read_parquet(out / "formula_to_isomer" / "molecules.parquet").set_index("molecule_id")
    assert m.status.to_dict() == {"m1": "short", "m2": "short", "m3": "no_usable_spectrum", "m4": "none_known", "m5": "short"}
    assert m.n_candidates.to_dict() == {"m1": 3, "m2": 2, "m3": 0, "m4": 0, "m5": 1} and m.loc["m4", "n_formulas"] == 12
    c = pq.read_table(out / "formula_to_isomer" / "candidates.parquet").to_pandas()
    assert set(c.molecule_id) == {"m1", "m2", "m5"} and (c.formula_rank == 1).all()
    assert set(c[c.molecule_id == "m1"].key) == {T.competition_key(s) for s in ("CC(=O)O", "COC=O", "OCC=O")}
    # each stage on its own, from the previous stage's directory, gives the same outputs
    FR.run(out / "formula", out / "spectra", tmp_path / "rank", restrict_to=d / "index" / X.KEYS_FILE, processes=1, log=lambda *a: None)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "rank" / "scores.parquet"), pd.read_parquet(out / "formula_rank" / "scores.parquet"))
    S.run(tmp_path / "rank", tmp_path / "iso", d / "index", log=lambda *a: None)
    for f in ("candidates.parquet", "formulas.parquet", "molecules.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "iso" / f), pd.read_parquet(out / "formula_to_isomer" / f))
    one = S.run(out / "formula_rank", tmp_path / "top1", d / "index", top=1, log=lambda *a: None)
    assert one["counts"]["molecules_by_status"]["full"] == 3
    # the runner hands the enumerator the declared precision (--precision-decimals, 4 for the competition's files)
    four = P.run(spectra, tmp_path / "four", index=d / "index", processes=1, log=lambda *a: None, precision_decimals=4, spectra_state="cleaned",
                 reference=None, cut="top", top=7, min_share=0.5, weights="formula-only")
    assert four["formula"]["config"]["precision_decimals"] == 4 and recs["formula"]["config"]["precision_decimals"] is None
    k = four["formula_to_isomer"]["config"]  # the runner hands the isomer stage its cut: here the fixed one, which has no share
    assert (k["rule"], k["top"], k["min_share"]) == ("top", 7, None)
    # the stages that run on the test read no answer
    for module in (FR, S, P):
        source = Path(module.__file__).read_text()
        assert "answers.parquet" not in source and "molecule_key" not in source and "is_answer" not in source


def test_the_scorer_refuses_another_spectra_file_than_the_enumerators(tmp_path):
    spectra = write_spectra(tmp_path / "spectra.parquet")
    FS.run(spectra, tmp_path / "formula", processes=1, log=lambda *a: None)
    record = json.loads((tmp_path / "formula" / "record.json").read_text())
    assert record["input"]["spectra_sha256"] == FR.sha256(spectra)
    (tmp_path / "copy.parquet").write_bytes(spectra.read_bytes())  # the same content under another name is the same file
    rank = FR.run(tmp_path / "formula", tmp_path / "copy.parquet", tmp_path / "rank", processes=1, log=lambda *a: None)
    assert rank["input"]["spectra_sha256"] == record["input"]["spectra_sha256"]
    pd.read_parquet(spectra).query("molecule_id != 'm2'").to_parquet(tmp_path / "fewer.parquet", index=False)
    with pytest.raises(ValueError, match="not the spectra file the formula stage read"):
        FR.run(tmp_path / "formula", tmp_path / "fewer.parquet", tmp_path / "rank2", processes=1, log=lambda *a: None)
    del record["input"]["spectra_sha256"]  # an enumerator output from before the hash was recorded
    (tmp_path / "formula" / "record.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="re-run pipeline/formula/stage.py"):
        FR.run(tmp_path / "formula", spectra, tmp_path / "rank3", processes=1, log=lambda *a: None)


def test_the_submission_has_a_row_per_molecule(tiny_index, tmp_path):
    """pipeline/submission.py: the first candidates in the ranking stage's order, the fallback guess without one, a row
    for every molecule of the spectra file."""
    from pipeline import submission
    d, _, _ = tiny_index
    spectra = write_spectra(tmp_path / "spectra.parquet")
    csv = submission.run(spectra, tmp_path / "run", index=d / "index", processes=1, log=lambda *a: None, reference=None,
                         weights="formula-only")  # no checkpoint needed: the test is of the submission file, not of the ranking
    s = pd.read_csv(csv).set_index("molecule_id").smiles
    c = pq.read_table(tmp_path / "run" / "isomer_rank" / "ranked.parquet").to_pandas()
    assert set(s.index) == set(pd.read_parquet(spectra).molecule_id) == {"m1", "m2", "m3", "m4", "m5", "m6"}
    assert s["m1"].split(";") == c[c.molecule_id == "m1"].sort_values("rank").smiles.tolist() and len(s["m1"].split(";")) == 3
    assert s["m3"] == s["m4"] == submission.FALLBACK  # no usable spectrum; no formula with a known structure
    assert submission.guesses(tmp_path / "run" / "isomer_rank", n=2).set_index("molecule_id").smiles["m1"].count(";") == 1
    with pytest.raises(ValueError):  # a row for every molecule of the spectra file, and no other
        submission.check(pd.read_csv(csv).iloc[1:], spectra)
