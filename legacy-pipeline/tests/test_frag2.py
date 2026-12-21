"""predict/scorers/frag2.py: the fragment enumeration with kinds (against predict/fragments.py and by hand), the
functional groups and sugar residues, the spectrum preparation, the matching weights, the group-relative columns and
the contract (order independence, NaN where nothing exists, no infinities)."""
import numpy as np
import pandas as pd
import pytest

from clean.adducts import NA, PROTON
from predict import fragments
from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import frag2 as F

H = F.H_ATOM
C, O = 12.0, 15.99491461957


@pytest.mark.parametrize("smi", ["CCO", "CCCO", "OC1CC1", "C1CCCCC1", "COc1cc(ccc1O)C=CC(=O)O",
                                 "C[C@@H]1O[C@@H](OC2=C(Oc3cc(O)cc(O)c3C2=O)c2ccc(O)c(O)c2)[C@H](O)[C@H](O)[C@H]1O"])
def test_fragments_are_predict_fragments_without_the_intact_structure(smi):
    s = F.structure(smi)
    old = fragments.fragment_masses(smi).astype(np.float32)
    intact = np.float32(sum(fragments._atom_mass(a) for a in __import__("rdkit.Chem", fromlist=["Chem"]).MolFromSmiles(smi).GetAtoms()))
    new = s.frag.astype(np.float32)
    assert set(new.tolist()) <= set(old.tolist())
    assert set(old.tolist()) - set(new.tolist()) <= {float(intact)}
    assert np.all(np.diff(s.frag) > 0) and len(s.frag_kind) == len(s.frag)


def test_kinds_by_hand():
    # CCCO: single cuts C2H5O, C2H5 (and CH3O from C2-C3), C3H7 are kind 1; C2H4 only comes from two acyclic cuts (kind 3)
    s = F.structure("CCCO")
    kind = dict(zip(np.round(s.frag, 3), s.frag_kind))
    assert kind[round(2 * C + 5 * H + O, 3)] == 1 and kind[round(C + 3 * H + O, 3)] == 1 and kind[round(3 * C + 7 * H, 3)] == 1
    assert kind[round(2 * C + 4 * H, 3)] == 3
    # cyclohexane: ring arcs come from pairs of ring cuts (kind 2)
    assert set(F.structure("C1CCCCC1").frag_kind.tolist()) == {2}
    # three single cuts; the CH3 and OH sides (below two heavy atoms) are unseen
    cl = F.structure("CCCO").cleave
    assert cl.shape == (3, 2) and np.isnan(cl).sum() == 2


def test_groups_and_sugars():
    g = dict(zip(F.GROUPS, F.structure("COc1cc(ccc1O)C=CC(=O)O").groups))  # ferulic acid
    assert g["cooh"] == 1 and g["ome_aromatic"] == 1 and g["methoxy"] == 1 and g["oh_aliphatic"] == 0
    assert dict(zip(F.GROUPS, F.structure("OCC1OC(Oc2ccccc2)C(O)C(O)C1O").groups))["hexose"] == 1  # phenyl glucoside
    assert dict(zip(F.GROUPS, F.structure("CC1OC(Oc2ccccc2)C(O)C(O)C1O").groups))["deoxyhexose"] == 1  # a rhamnoside
    assert dict(zip(F.GROUPS, F.structure("C1OC(Oc2ccccc2)C(O)C(O)C1O").groups))["pentose"] == 1  # a xyloside
    assert dict(zip(F.GROUPS, F.structure("OC(=O)C1OC(Oc2ccccc2)C(O)C(O)C1O").groups))["uronic"] == 1  # a glucuronide
    assert dict(zip(F.GROUPS, F.structure("OCC1OC(O)C(O)C(O)C1O").groups))["hexose"] == 0  # free glucose: no glycosidic bond
    assert F.structure("not a smiles") is None


def test_spectrum_preparation():
    mz = [50.0, 60.0, 70.0, 99.5, 101.0]
    it = [0.001, 0.5, 1.0, 0.9, 0.8]  # 50 below the floor; 99.5 and 101 in the precursor region
    sp = F.spectrum_of(mz, it, 100.0, "[M+Na]+")
    assert sp.mz.tolist() == [60.0, 70.0] and abs(sp.w.sum() - 1) < 1e-12 and sp.rel.max() == 1.0
    assert sp.carriers == (PROTON, NA) and sp.lo == 50.0
    assert F.spectrum_of(mz, it, 100.0, "[2M+H]+") is None and F.spectrum_of(mz, it, 100.0, "nonsense") is None
    assert F.spectrum_of([], [], 100.0, "[M+H]+") is None
    sp = F.spectrum_of(mz, it, 100.0, "[M+NH4]+")
    assert np.allclose(sp.refs, [100.0, 100.0 - F.NH3])


def test_matching_weights():
    # 1-propanol explains CH2OH+ (kind 1, no shift); 2-propanol only through CHOH (two acyclic cuts) plus a hydrogen
    ch2oh = C + 3 * H + O + PROTON
    sp = F.spectrum_of([ch2oh, 40.0], [1.0, 1.0], 61.07, "[M+H]+")
    structs = [F.structure("CCCO"), F.structure("CC(C)O")]
    E = F.explain_matrix(F._ion_table(structs, PROTON), 2, sp)
    assert E[0, 0] == 1.0 and E[1, 0] == pytest.approx(F.KIND_WEIGHT[3] * F.SHIFT_WEIGHT[1])
    assert E[:, 1].tolist() == [0.0, 0.0]


def test_group_relative():
    v = np.array([1.0, 3.0, 3.0, 2.0, np.nan, 5.0])
    gid = np.array([0, 0, 0, 0, 0, 1])
    r = F.group_relative(v, gid)
    assert r[:4, 0].tolist() == [4, 1, 1, 3] and np.isnan(r[4]).all()
    assert r[:4, 1].tolist() == [-2.0, 0.0, 0.0, -1.0]  # tied leaders have gap 0
    assert np.isnan(r[5, 1]) and r[5, 0] == 1 and np.isnan(r[5, 2])
    assert abs(r[:4, 2].mean()) < 1e-12


@pytest.mark.parametrize("smiles", [[], ["invalid"], ["CCO", "OCC", "COC", "CCN", "invalid", ""]])
def test_group_sizes_match_direct_count_without_spectra(smiles):
    structs = [F.structure(s) for s in smiles]
    values = F.molecule_features(structs, [])[:, F.COLUMNS.index("frag2_group_n")]
    expected = [sum(t is not None and t.composition == s.composition for t in structs) if s is not None else np.nan for s in structs]
    np.testing.assert_array_equal(values, expected)


def rows(spectra):
    return pd.DataFrame({"ms2_mzs": [s[0] for s in spectra], "ms2_normalized_intensities": [s[1] for s in spectra],
                         "precursor_mz": [s[2] for s in spectra], "adduct": [s[3] for s in spectra]})


def test_scorer_contract_and_order_independence():
    s = load("frag2")
    smiles = ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC", "CCCCN", "not a smiles"]
    keys = [f"K{i}" for i in range(len(smiles))]
    prec = 4 * C + 10 * H + O + PROTON
    r = rows([([31.018, 41.039, 45.034, 56.062], [0.4, 1.0, 0.3, 0.6], prec, "[M+H]+"),
              ([29.04, 31.018, 57.07], [1.0, 0.5, 0.2], prec, "[M+H]+")])
    m = MoleculeInput("m", r, keys, smiles)
    out = check_output(s, [m], s.score([m], Context("benchmark", processes=1)))["m"]
    assert out.shape == (6, len(s.columns)) and not np.isinf(out).any()
    col = {c: i for i, c in enumerate(s.columns)}
    assert np.isnan(out[5]).all()  # the unparsable SMILES
    assert out[:4, col["frag2_group_n"]].tolist() == [4, 4, 4, 4] and out[4, col["frag2_group_n"]] == 1
    assert np.isnan(out[4, col["frag2_weighted_gap"]]) and np.isnan(out[4, col["frag2_disc"]]) and out[4, col["frag2_weighted_rank"]] == 1
    perm = [3, 0, 5, 1, 4, 2]
    m2 = MoleculeInput("m", r, [keys[i] for i in perm], [smiles[i] for i in perm])
    out2 = s.score([m2], Context("benchmark", processes=1))["m"]
    np.testing.assert_array_equal(np.nan_to_num(out2, nan=-7.0), np.nan_to_num(out[perm], nan=-7.0))
    empty = s.score([MoleculeInput("e", pd.DataFrame(), keys[:2], smiles[:2])], Context("benchmark"))["e"]
    assert empty.shape == (2, len(s.columns)) and np.isnan(empty[:, col["frag2_disc"]]).all()


def test_losses_and_coverage():
    # phenyl glucoside against a non-glycoside isomer: a peak at the precursor minus a hexose residue is an observed
    # hexose loss, which only the glucoside can account for
    glc, iso = "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(=O)C(O)c1ccccc1"
    s_glc, s_iso = F.structure(glc), F.structure(iso)
    assert s_glc.composition == s_iso.composition
    prec = 256.094688 + PROTON  # C12H16O6 + H+
    sp = F.spectrum_of([prec - 162.052824, 80.0], [1.0, 0.5], prec, "[M+H]+")
    strength = dict(zip(F.LOSSES, F.loss_strengths(sp)))
    assert strength["hexose"] == 1.0 and strength["H2O"] == 0.0
    X = F.molecule_features([s_glc, s_iso], [sp])
    col = {c: i for i, c in enumerate(F.COLUMNS)}
    assert X[0, col["frag2_loss_nb"]] > X[1, col["frag2_loss_nb"]] and X[0, col["frag2_loss"]] == 1.0
    assert X[0, col["frag2_loss_nb_rank"]] == 1 and X[0, col["frag2_loss_nb_gap"]] > 0
    # coverage: the glucoside's aglycone side (phenol, C6H6O + H+ ... as C6H5O + 2H) is matched; the precursor region
    # is never a cleavage
    phenoxy = 6 * C + 5 * H + O
    sp2 = F.spectrum_of([phenoxy + H + PROTON, 60.0], [1.0, 0.2], prec, "[M+H]+")
    cov, cov_w = F.coverage(F._cleave_table([s_glc]), 1, sp2)
    assert 0 < cov[0] <= 1 and 0 < cov_w[0] <= cov[0]


def test_rows_are_not_cleaned_again():
    # two peaks 10 ppm apart: clean.peaks would merge them; the scorer takes the pipeline's cleaned rows as they are
    sp = F.spectrum_of([100.0, 100.001, 150.0], [1.0, 0.9, 0.5], 300.0, "[M+H]+")
    assert sp.mz.tolist() == [100.0, 100.001, 150.0]


def test_feature_cache_reuses_only_identical_inputs(monkeypatch):
    sc = F.Frag2Scorer()
    smiles = ["CCCCO", "CCOCC", "CCC(C)O", "invalid"]
    r = rows([([31.018, 41.039, 45.034, 56.062], [0.4, 1.0, 0.3, 0.6], 75.08, "[M+H]+")])
    m = MoleculeInput("q", r, list("abcd"), smiles)
    ctx = Context("benchmark", processes=1, log=lambda s: None, key="class1")
    calls = []
    original = F.molecule_features

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(F, "molecule_features", counted)
    first = sc.score([m], ctx)["q"]
    # A new visibility condition and a candidate permutation can reuse a full matrix. Returned arrays are independent.
    ctx.key = "class2"
    perm = [2, 3, 0, 1]
    swapped = MoleculeInput("q", r.copy(deep=True), [m.keys[i] for i in perm], [smiles[i] for i in perm])
    second = sc.score([swapped], ctx)["q"]
    np.testing.assert_array_equal(second, first[perm])
    second[:] = 12345
    np.testing.assert_array_equal(sc.score([m], ctx)["q"], first)
    assert len(calls) == 1 and sc.cache_hits == 2

    def check_miss():
        before = len(calls)
        actual = sc.score([m], ctx)["q"]
        assert len(calls) == before + 1
        order = np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable")
        expected = np.empty_like(actual)
        expected[order] = original([sc.structs[m.smiles[i]] for i in order], F.spectra_of(m.rows), F._loss_llr(ctx.extra.get(F.LOSS_OVERRIDE)))
        np.testing.assert_array_equal(actual, expected)

    # Same id and peak count, but different strengths, masses, precursor or adduct, must not reuse an earlier result.
    r.at[0, "ms2_normalized_intensities"] = [0.8, 1.0, 0.3, 0.6]
    check_miss()
    r.at[0, "ms2_mzs"] = [31.02, 41.037, 45.034, 56.062]  # even preserves the sum of m/z values
    check_miss()
    r.at[0, "precursor_mz"] = 85.08
    check_miss()
    r.at[0, "adduct"] = "[M+Na]+"
    check_miss()
    m.smiles = smiles[:-1] + ["CCCCN"]
    check_miss()
    m.smiles, m.keys = m.smiles[:-1], m.keys[:-1]
    check_miss()
    # Per-fold loss values participate in the signature, including changing values at the same override name.
    losses = F._loss_llr().copy()
    monkeypatch.setattr(F, "_loss_llr", lambda path=None: losses)
    ctx.extra[F.LOSS_OVERRIDE] = "fold"
    losses += 0.37
    check_miss()
    losses += 0.19
    check_miss()


@pytest.mark.parametrize("entries, budget", [(1, 10000), (10, 1), (0, 10000)])
def test_feature_cache_is_bounded(entries, budget, monkeypatch):
    monkeypatch.setattr(F, "FEATURE_CACHE_ENTRIES", entries)
    monkeypatch.setattr(F, "FEATURE_CACHE_BYTES", budget)
    sc = F.Frag2Scorer()
    ctx = Context("benchmark", processes=1, log=lambda s: None)
    molecules = [MoleculeInput(mid, pd.DataFrame(), ["key"], ["CCO"]) for mid in ("a", "b", "a")]
    for m in molecules:
        sc.score([m], ctx)
        assert len(sc.features_cache) <= entries
        assert sc.features_cache_bytes <= budget
        assert sc.features_cache_bytes == sum(v[1].nbytes for v in sc.features_cache.values())
    assert sc.cache_hits == 0


@pytest.mark.parametrize("smiles", [[], ["invalid"], ["CCO"], ["CCCCO", "CCOCC", "CCC(C)O", "CCCCN", "invalid", "CCCCO"]])
@pytest.mark.parametrize("adduct", [None, "[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+"])
def test_loss_only_equals_full_features(smiles, adduct):
    structs = [F.structure(s) for s in smiles]
    spectra = [] if adduct is None else [F.spectrum_of([31.018, 41.039, 45.034, 56.062], [0.4, 1.0, 0.3, 0.6], 75.08, adduct)]
    cols = [F.COLUMNS.index(c) for c in F.LOSS_COLUMNS]
    for loss_llr in (F._loss_llr(), np.zeros_like(F._loss_llr()), np.random.default_rng(4).normal(size=F._loss_llr().shape)):
        np.testing.assert_array_equal(F.loss_features(structs, spectra, loss_llr), F.molecule_features(structs, spectra, loss_llr)[:, cols])


def test_loss_structures_match_full_and_leave_full_cache_independent():
    smiles = ["CCCCO", "CCOCC", "invalid", "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "COc1cc(ccc1O)C=CC(=O)O", "", "C1CCCCC1"]
    full = F.structures(smiles)
    short = F.structures(smiles * 30, processes=2, loss_only=True)
    for i, s in enumerate(short):
        ref = full[i % len(smiles)]
        if ref is None:
            assert s is None
        else:
            assert s.composition == ref.composition and not len(s.frag) and not len(s.cleave)
            np.testing.assert_array_equal(s.groups, ref.groups)
    r = rows([([31.018, 41.039, 45.034, 56.062], [0.4, 1.0, 0.3, 0.6], 75.08, "[M+H]+")])
    m = MoleculeInput("q", r, [f"k{i}" for i in range(len(smiles))], smiles)
    sc = F.Frag2Scorer()
    ctx = Context("benchmark", processes=1, log=lambda s: None)
    losses = sc.score_losses([m], ctx)["q"]
    assert not sc.structs
    actual = sc.score([m], ctx)["q"]
    np.testing.assert_array_equal(losses, actual[:, [F.COLUMNS.index(c) for c in F.LOSS_COLUMNS]])
    np.testing.assert_array_equal(actual, F.Frag2Scorer().score([m], ctx)["q"])
    assert len(sc.structs[smiles[0]].frag) > 0
