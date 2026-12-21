"""The structure columns of a candidate (pipeline/isomer_rank/structure_prior.py) and the set that weighs
natural-product-likeness, ranker-glacier-fragments-analogues-nplike: the two scores of known structures with RDKit's
Contrib models, the term on the shortlisted rows only, and the set written from its record with every other number the
default set's. The stage run with the term is tested in test_isomer_rank.py
(test_the_stage_adds_natural_product_likeness_to_the_prior_of_the_shortlist)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.isomer_rank import structure_prior as SP
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

ROOT = Path(__file__).resolve().parents[2]
NEW_SET = "ranker-glacier-fragments-analogues-nplike"
QUIET = {"log": lambda *a: None}


def test_np_and_sa_of_known_structures():
    """Ertl's NP-likeness and the SA score of three structures (RDKit 2026.3.3's Contrib models); a glycoside is more
    natural-product-like than ibuprofen; a SMILES RDKit cannot read gives NaN; columns() scores each distinct SMILES
    once and gives the same values on several processes."""
    pytest.importorskip("rdkit")
    want = {"CCO": (0.5975523317007333, 1.9802570386349831), "CC(C)Cc1ccc(cc1)C(C)C(=O)O": (0.13723498322440664, 2.1917554204925054),
            "OC[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O": (1.7518353831282165, 3.18342177267696)}
    for s, (np_, sa) in want.items():
        assert SP.one(s) == pytest.approx((np_, sa), abs=1e-9)
    assert np.isnan(SP.one("not a smiles")).all()
    smiles = list(want) * 3 + ["not a smiles"]
    one = SP.columns(smiles, 1)
    assert one.shape == (10, 2) and np.allclose(one[:9], np.array(list(want.values()) * 3)) and np.isnan(one[9]).all()
    old = SP.CHUNK
    try:
        SP.CHUNK = 1  # several worker tasks
        many = SP.columns(smiles, 2)
    finally:
        SP.CHUNK = old
    assert np.array_equal(np.isnan(many), np.isnan(one)) and np.allclose(np.nan_to_num(many), np.nan_to_num(one))


def test_the_term_is_on_the_shortlisted_rows_only():
    """w times the value on the shortlisted rows, 0 elsewhere; a NaN value takes its molecule's shortlisted mean (0 when
    none of them has one); a weight per molecule is read by the row's molecule."""
    mol = np.array([0, 0, 0, 1, 1, 2])
    short = np.array([0, 1, 3, 5])
    values = np.array([1.0, np.nan, 2.0, np.nan])
    assert SP.term(mol, short, values, 0.5).tolist() == [0.5, 0.5, 0.0, 1.0, 0.0, 0.0]
    assert SP.term(mol, short, values, np.array([1.0, 2.0, 3.0])).tolist() == [1.0, 1.0, 0.0, 4.0, 0.0, 0.0]
    assert SP.term(mol, short[:0], values[:0], 0.5).tolist() == [0.0] * 6


def test_the_nplike_set_is_the_default_set_and_its_record_s_weight():
    """The set holds the default set's block entry for entry (its weights, constants, centring and the ranker's weights
    it was fitted on) and np from the record's choice; it computes the default's scorers and np; the default set is
    unchanged and computes no np."""
    from pipeline.isomer_rank import combiner as CB
    rec = json.loads((ROOT / "pipeline/results/isomer_rank/structure_prior.json").read_text())
    block, base = W.COMBINER[NEW_SET], W.COMBINER[REFIT]
    assert W.DEFAULT == SHIPPED_DEFAULT and rec["default_set"] == REFIT
    assert {k: v for k, v in block.items() if k not in ("np", "provenance")} == {k: v for k, v in base.items() if k != "provenance"}
    assert block["np"] == rec["choice"]["np"] == round(rec["external"]["weights"][0], 4) and rec["choice"]["variant"] == "a_np/mix"
    cfg, default = CB.configure(NEW_SET, ["m1"], 1 / 3, **QUIET), CB.configure(REFIT, ["m1"], 1 / 3, **QUIET)
    assert cfg.scorers == default.scorers + ("np",) and cfg.weights["np"] == block["np"] and "np" not in default.scorers
    assert {k: v for k, v in cfg.weights.items() if k != "np"} == {k: v for k, v in default.weights.items() if k != "np"} and default.weights["np"] == 0.0
    assert (cfg.shortlist, cfg.centring, cfg.glacier, cfg.eps) == (default.shortlist, default.centring, default.glacier, default.eps)


def test_the_class_share_form_keeps_each_class_s_share():
    """structure_prior.share_spread in score.prior: each class's share divided in proportion to exp(w_class * NP), so
    that the class terms of a class sum to its share (2/3 and 1/3) whatever the weights; by hand on one molecule; a NaN
    value takes the molecule's mean; the spread of a class is the same up to one constant per molecule and class."""
    from pipeline.isomer_rank import score as S
    mol = np.array([0, 0, 0, 0, 1, 1])
    ann = np.array([True, True, False, False, True, False])
    v = np.array([2.0, 0.0, 1.0, np.nan, -1.0, 3.0])
    sp = SP.share_spread(mol, ann, v, 0.5, 2.0)
    filled = np.array([2.0, 0.0, 1.0, 1.0, -1.0, 3.0])  # molecule 0's mean of 2, 0 and 1
    x = np.where(ann, 0.5, 2.0) * filled
    for m, a_ in ((0, True), (0, False), (1, True), (1, False)):
        k = (mol == m) & (ann == a_)
        assert np.allclose(sp[k] / sp[k].sum(), np.exp(x[k]) / np.exp(x[k]).sum())
    p = S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2, spread=sp)
    for m in (0, 1):
        assert np.isclose(np.exp(p[(mol == m) & ann]).sum(), 2 / 3) and np.isclose(np.exp(p[(mol == m) & ~ann]).sum(), 1 / 3)
    k = (mol == 0) & ann
    assert np.allclose(p[k], np.log(2 / 3) + x[k] - np.log(np.exp(x[k]).sum()))
    flat = S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2)
    assert np.allclose(S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2, spread=SP.share_spread(mol, ann, v, 0.0, 0.0)), flat)


def test_a_set_with_the_class_share_form_and_a_weights_file_that_names_it(monkeypatch, tmp_path):
    """A set naming np_annotated and np_pubchem_only computes both scorers on the default's and records whether the form
    is read before the shortlist; a weights file may not name them (the form is a shipped set's)."""
    import pandas as pd

    from pipeline.isomer_rank import combiner as CB
    other = dict(W.COMBINER)
    other["share-test"] = {**{k: v for k, v in W.COMBINER[REFIT].items() if k != "provenance"}, "np_annotated": 0.5, "np_pubchem_only": 2.0,
                           "np_before_shortlist": True}
    monkeypatch.setattr(W, "COMBINER", other)
    cfg = CB.configure("share-test", ["m1"], 1 / 3, **QUIET)
    assert cfg.scorers == CB.configure(REFIT, ["m1"], 1 / 3, **QUIET).scorers + ("np_annotated", "np_pubchem_only")
    assert cfg.info["np_before_shortlist"] is True and (cfg.weights["np_annotated"], cfg.weights["np_pubchem_only"]) == (0.5, 2.0)
    pd.DataFrame({"molecule_id": ["m1"], "a": 1.0, "lambda": 0.1, "b": 2.0, "q": 1 / 3, "np_annotated": 0.5}).to_parquet(tmp_path / "w.parquet", index=False)
    with pytest.raises(ValueError, match="shipped set's"):
        CB.configure(tmp_path / "w.parquet", ["m1"], 1 / 3, **QUIET)


def test_the_class_share_sets_are_the_default_set_and_their_records_weights():
    """ranker-glacier-fragments-analogues-npshare (after the shortlist, the development fit's weights) and -npshare-before
    (the second follow-up's choice) hold the default set's block entry for entry and the class-share weights of their
    records; the stage computes the default's scorers and the two class-share scorers for them."""
    from pipeline.isomer_rank import combiner as CB
    base = {k: v for k, v in W.COMBINER[REFIT].items() if k != "provenance"}
    f1 = json.loads((ROOT / "pipeline/results/isomer_rank/structure_prior_followup.json").read_text())["development_and_guard"]["weights_all_folds"]
    ch = json.loads((ROOT / "pipeline/results/isomer_rank/structure_prior_followup2.json").read_text())["choice"]
    want = {"ranker-glacier-fragments-analogues-npshare": (f1["w_annotated"], f1["w_pubchem_only"], False),
            ch["set"]: (f1["w_annotated"] if ch["w_annotated"] == "fitted" else ch["w_annotated"], ch["w_pubchem_only"], ch["form"] == "C")}
    default = CB.configure(REFIT, ["m1"], 1 / 3, **QUIET)
    for name, (wa, wp, before) in want.items():
        block = W.COMBINER[name]
        assert {k: v for k, v in block.items() if k not in ("np_annotated", "np_pubchem_only", "np_before_shortlist", "provenance")} == base
        assert (block["np_annotated"], block["np_pubchem_only"], block["np_before_shortlist"]) == (wa, wp, before)
        cfg = CB.configure(name, ["m1"], 1 / 3, **QUIET)
        assert cfg.scorers == default.scorers + ("np_annotated", "np_pubchem_only") and cfg.info["np_before_shortlist"] is before
        assert {k: v for k, v in cfg.weights.items() if not k.startswith("np")} == {k: v for k, v in default.weights.items() if not k.startswith("np")}
