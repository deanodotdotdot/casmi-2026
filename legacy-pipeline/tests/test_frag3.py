"""predict/scorers/frag3.py and its plumbing (results/rankers/frag3/README.md): the depth-3 ring fragments and the RDA
cuts by hand and against a brute-force enumeration, the NH4+, Na+ and K+ carrier rules, the pairwise loss indicators on a
synthetic spectrum, the top-5 rival fit and the per-fold fit without the test fold, frag2's columns reproduced through
frag3's path, the scorer contract, the fold-table plumbing for two scorers, and (opt-in, real data) the submitted
variant's served lists unchanged."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clean.adducts import K, NA, NH4, PROTON
from predict.fragments import _atom_mass, _components
from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers import frag2 as F2
from predict.scorers import frag3 as F3

H = F2.H_ATOM
C, O = 12.0, 15.99491461957
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"  # quercetin 3-O-glucoside


def near(masses, m, tol=1e-3):
    return bool(np.any(np.abs(np.asarray(masses) - m) <= tol))


@pytest.fixture
def depth3(monkeypatch):
    """Depth 3 on (it is built and read, but not shipped: DEPTH3 is False in the module)."""
    monkeypatch.setattr(F3, "DEPTH3", True)


def test_depth3_by_hand(depth3):
    # cyclohexylmethanol: a ring opening next to the substituted carbon leaves {C1, CH2, OH}; cutting CH2-OH as well
    # leaves C2H3 (C1 keeps its H, CH2 its two), a fragment neither one cut nor two can make
    s = F3.structure3("OCC1CCCCC1")
    kind = dict(zip(np.round(s.extra, 4), s.extra_kind))
    assert kind[round(2 * C + 3 * H, 4)] == 5
    assert not near(s.base.frag, 2 * C + 3 * H)
    assert set(s.extra_kind.tolist()) == {5}  # no aromatic O-ring: no RDA kinds
    # without depth 3 (the shipped setting: it read below the same setting without it) nothing is added
    F3.DEPTH3 = False
    assert len(F3.structure3("OCC1CCCCC1").extra) == 0


def test_rda_by_hand(depth3):
    # quercetin: RDKit aromatizes the 4-pyranone C ring, so frag2 cuts none of its bonds; the RDA rule's 1,3 cleavage
    # gives the A-ring part C7H4O4 (1,3A+ at m/z 153.018) and the B-ring part C8H6O3, both kind 4
    a13, b13 = 7 * C + 4 * H + 4 * O, 8 * C + 6 * H + 3 * O
    s = F3.structure3(QUERCETIN)
    kind = dict(zip(np.round(s.extra, 4), s.extra_kind))
    assert kind[round(a13, 4)] == 4 and kind[round(b13, 4)] == 4
    assert not near(s.base.frag, a13) and not near(s.base.frag, b13)
    assert abs(a13 + PROTON - 153.0182) < 1e-3
    # the 3-O-glucoside: the A part is the same (kind 4); the B part keeps the sugar unless the glycosidic bond is cut too,
    # a depth-3 RDA fragment (kind 6) with O3 left without its hydrogen
    s = F3.structure3(Q3G)
    kind = dict(zip(np.round(s.extra, 4), s.extra_kind))
    assert kind[round(a13, 4)] == 4 and kind[round(b13 - H, 4)] == 6
    rda = F3.rda_bonds(__import__("rdkit.Chem", fromlist=["Chem"]).MolFromSmiles(QUERCETIN))
    assert len(rda) == 4  # the C ring's four Kekule-single bonds outside the ring fusion
    # the shipped setting (no depth 3) keeps the RDA pairs (kind 4) and nothing deeper
    F3.DEPTH3 = False
    s = F3.structure3(Q3G)
    assert set(s.extra_kind.tolist()) == {4} and near(s.extra, a13)


def _brute(smiles):
    """Every component (>= 2 heavy atoms) of the graph minus a disconnecting ring pair (frag2's rule or the RDA rule) and
    one cuttable acyclic bond, by a plain union-find per cut set."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    n = mol.GetNumAtoms()
    mass = np.array([_atom_mass(a) for a in mol.GetAtoms()])
    heavy = np.array([a.GetAtomicNum() > 1 for a in mol.GetAtoms()], int)
    edges, bridge, ring_cut = [], [], set()
    for b in mol.GetBonds():
        e = len(edges)
        edges.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        ok = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        (bridge.append(e) if not b.IsInRing() else ring_cut.add(e)) if ok else None
    hetero = F3.rda_bonds(mol)
    out = set()
    for ring in mol.GetRingInfo().BondRings():
        cut = sorted(e for e in ring if e in ring_cut or e in hetero)
        for x in range(len(cut)):
            for y in range(x + 1, len(cut)):
                if len(set(_components(n, edges, {cut[x], cut[y]}))) == 1:
                    continue
                for j in bridge:
                    lab = np.array(_components(n, edges, {cut[x], cut[y], j}))
                    for c in set(lab.tolist()):
                        if heavy[lab == c].sum() >= 2:
                            out.add(float(np.float32(mass[lab == c].sum())))
    return out


@pytest.mark.parametrize("smi", ["OCC1CCCCC1", "CC(=O)OC1CCC(CO)CC1O", QUERCETIN, Q3G, "OC1C(O)C(CO)OC1Oc1ccccc1CCN"])
def test_depth3_against_brute_force(smi, depth3):
    s = F3.structure3(smi)
    got = set(np.concatenate([s.base.frag, s.extra]).astype(np.float32).astype(float).tolist())
    brute = _brute(smi)
    assert brute <= got  # every brute-force component is a fragment
    deep = set(s.extra[s.extra_kind >= 5].astype(np.float32).astype(float).tolist())
    assert deep <= brute  # and every depth-3 fragment is a brute-force component


def test_carrier_rules(monkeypatch):
    prec = 300.0
    mz, it = [100.0, 150.0, prec - F3.NH3, prec - F3.NH3 - 1.0], [0.5, 1.0, 0.9, 0.2]
    f2 = F2.spectrum_of(mz, it, prec, "[M+NH4]+")
    # the shipped rules (results/rankers/frag3/decisions.json): [M+NH4]+ keeps frag2's region and adds NH4+ as a carrier;
    # [M+Na]+ and [M+K]+ carry the metal only
    sp = F3.spectrum_of3(mz, it, prec, "[M+NH4]+")
    assert sp.mz.tolist() == f2.mz.tolist() and sp.carriers == (PROTON, NH4) and np.allclose(sp.refs, f2.refs)
    assert F3.spectrum_of3(mz, it, prec, "[M+Na]+").carriers == (NA,) and F3.spectrum_of3(mz, it, prec, "[M+K]+").carriers == (K,)
    assert F3.spectrum_of3(mz, it, prec, "[M+H]+").carriers == F2.spectrum_of(mz, it, prec, "[M+H]+").carriers == (PROTON,)
    # the "mh" rule: [M+H]+ (the precursor minus NH3) is the spectrum's precursor, its peak out of the fragment region
    monkeypatch.setattr(F3, "NH4_RULE", "mh")
    monkeypatch.setattr(F3, "NH4_CARRIER", False)
    mh = F3.spectrum_of3(mz, it, prec, "[M+NH4]+")
    assert prec - F3.NH3 in f2.mz.tolist() and prec - F3.NH3 not in mh.mz.tolist()
    assert mh.hi == pytest.approx(prec - F3.NH3 - F2.BELOW_PRECURSOR) and mh.carriers == (PROTON,) and np.allclose(mh.refs, f2.refs)
    monkeypatch.setattr(F3, "NA_CARRIERS", "proton")
    assert F3.spectrum_of3(mz, it, prec, "[M+Na]+").carriers == (PROTON,)
    monkeypatch.setattr(F3, "NA_CARRIERS", "both")
    assert F3.spectrum_of3(mz, it, prec, "[M+Na]+").carriers == F2.spectrum_of(mz, it, prec, "[M+Na]+").carriers
    # an NH4+ carrier explains a fragment ion that kept the ammonium: CH2OH (kind 1 of 1-propanol) + NH4+
    frag = C + 3 * H + O
    sp = F2.Spectrum(np.array([frag + NH4]), np.array([1.0]), np.array([1.0]), (PROTON, NH4), np.array([80.0]), frag, 90.0)
    v = [F3.fragment_view(F3.structure3("CCCO"))]
    E = np.maximum(F2.explain_matrix(F3.ion_table3(v, PROTON), 1, sp), F2.explain_matrix(F3.ion_table3(v, NH4), 1, sp))
    assert E[0, 0] == 1.0 and F2.explain_matrix(F3.ion_table3(v, PROTON), 1, sp)[0, 0] == 0.0


def test_pair_losses_on_a_synthetic_spectrum():
    hexose, c2h4 = 162.052824, F3.C2H4
    prec = 600.0
    peaks = [prec - 2 * hexose, 200.0, 200.0 + hexose, 120.0, 120.0 + c2h4, 90.0]
    sp = F2.spectrum_of(peaks, [1.0, 0.8, 0.5, 0.4, 0.3, 0.2], prec, "[M+H]+")
    st = dict(zip(F3.PAIR_LOSSES, F3.pair_strengths(sp)))
    assert st["di_hex_hex"] == pytest.approx(1.0)  # the reference ion minus two hexoses
    assert st["seq_hexose"] == pytest.approx(sp.rel[list(sp.mz).index(200.0)])  # the lower peak of the 200 / 362.05 pair
    assert st["C2H4"] > 0 and st["seq_pentose"] == 0 and st["fa_C16:0"] == 0
    # what a candidate can lose: a diglucoside the disaccharide unit, a monoglucoside only one hexose, a palmitate ester
    # its acid and its ketene, an n-alkyl chain the C2H4 step
    gent = "OCC1OC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C(O)C(O)C1O"  # a phenyl gentiobioside
    can = {s: dict(zip(F3.PAIR_LOSSES, F3.structure3(s).can_pair)) for s in (gent, "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "CCCCCCCCCCCCCCCC(=O)OCC(O)CO")}
    g, m, p = can.values()
    assert g["di_hex_hex"] == 1 and g["seq_hexose"] == 1
    assert m["di_hex_hex"] == 0 and m["seq_hexose"] == 1 and m["C2H4"] == 0
    assert p["fa_C16:0"] == 1 and p["ketene_C16:0"] == 1 and p["C2H4"] == 1 and p["seq_hexose"] == 0
    # two separate glucosides on one aglycone also account for two hexose losses (two different cleavages)
    di = "OCC1OC(Oc2ccc(OC3OC(CO)C(O)C(O)C3O)cc2)C(O)C(O)C1O"
    assert dict(zip(F3.PAIR_LOSSES, F3.structure3(di).can_pair))["di_hex_hex"] == 1


def _prep_entry(isa, can_l0, obs_l0):
    can1 = np.zeros((len(isa), len(F2.LOSSES)), bool)
    can1[:, 0] = can_l0
    can2 = np.zeros((len(isa), len(F3.PAIR_LOSSES)), bool)
    o1 = np.zeros(len(F2.LOSSES), bool)
    o1[0] = obs_l0
    return {"is_answer": np.asarray(isa, bool), "can": (can1, can2), "obs": (o1, np.zeros(len(F3.PAIR_LOSSES), bool))}


def test_top5_fit_and_the_fold_exclusion():
    from rankers.frag3 import losses as LS
    # the answer first, then seven rivals in S4's order; only the last two rivals can lose H2O (loss 0)
    prep = {"m1": _prep_entry([1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1, 1], True),
            "m2": _prep_entry([0, 1, 0], [0, 1, 0], True),
            "m3": _prep_entry([1, 0], [0, 1], True)}
    c5, used = LS.counts(prep, 0, 5)
    call, _ = LS.counts(prep, 0, None)
    assert used == ["m1", "m2", "m3"]
    # m1's rivals weigh 1/5 each among its first five (none can) against 1/7 each among all seven (two can)
    assert c5[0, 1, 0, 1] == pytest.approx(1.0) and call[0, 1, 0, 1] == pytest.approx(2 / 7 + 1.0)  # m2 none can, m3 its one
    assert c5[0, 1, 1, 1] == call[0, 1, 1, 1] == 2.0  # the answers count one each
    # a fold's table: fitted without the held-out molecule, and different where it carries the signal
    full, fold = LS.fit(prep, 5), LS.fit(prep, 5, molecules={"m1", "m2"})
    assert fold["molecules_used"] == ["m1", "m2"] and "m3" not in fold["molecules_used"]
    assert fold["llr"]["H2O"]["observed"] != full["llr"]["H2O"]["observed"]
    a1, a2 = LS.table_arrays(full)
    assert a1.shape == (len(F2.LOSSES), 2, 2) and a2.shape == (len(F3.PAIR_LOSSES), 2, 2)


def rows(spectra):
    return pd.DataFrame({"ms2_mzs": [s[0] for s in spectra], "ms2_normalized_intensities": [s[1] for s in spectra],
                         "precursor_mz": [s[2] for s in spectra], "adduct": [s[3] for s in spectra]})


def test_frag2_columns_reproduced_through_frag3(monkeypatch):
    # frag3's matching with frag2's fragments and rules gives frag2's explained, weighted, precision and cover_w exactly
    for k, v in {"KINDS_USED": (1, 2, 3), "RING_COVER_IN_COVER": False, "NH4_RULE": "frag2", "NH4_CARRIER": False, "NA_CARRIERS": "both", "K_CARRIERS": "both"}.items():
        monkeypatch.setattr(F3, k, v)
    smiles = ["OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(=O)C(O)c1ccccc1", "CCCCO", QUERCETIN]
    prec = 256.094688 + PROTON
    r = rows([([prec - 162.052824, 95.05, 80.0, 61.03], [1.0, 0.5, 0.3, 0.2], prec, "[M+H]+"),
              ([prec - 18.01, 77.04], [1.0, 0.4], prec + F3.NH3, "[M+NH4]+")])
    st = [F3.structure3(s) for s in smiles]
    X3 = F3.molecule_features3(st, *F3.spectra_of3(r), (None, None))
    X2 = F2.molecule_features([s.base for s in st], F2.spectra_of(r))
    c3, c2 = {c: i for i, c in enumerate(F3.FRAG3_COLUMNS)}, {c: i for i, c in enumerate(F2.COLUMNS)}
    for c in ("explained", "weighted", "precision", "cover_w"):
        np.testing.assert_array_equal(X3[:, c3[f"frag3_{c}"]], X2[:, c2[f"frag2_{c}"]])


def test_scorer_contract_and_order_independence(tmp_path):
    import json
    s = load("frag3")
    smiles = ["OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(=O)C(O)c1ccccc1", "OCC1OC(O)C(O)C(Oc2ccccc2)C1O", "CCCCN", "not a smiles"]
    keys = [f"K{i}" for i in range(len(smiles))]
    prec = 256.094688 + PROTON
    r = rows([([prec - 162.052824, 95.05, 80.0], [1.0, 0.5, 0.3], prec, "[M+H]+"), ([prec - 18.01, 77.04], [1.0, 0.4], prec + F3.NH3, "[M+NH4]+")])
    m = MoleculeInput("m", r, keys, smiles)
    out = check_output(s, [m], s.score([m], Context("benchmark", processes=1)))["m"]
    assert out.shape == (5, len(s.columns)) and not np.isinf(out).any() and np.isnan(out[4]).all()
    perm = [3, 0, 4, 1, 2]
    m2 = MoleculeInput("m", r, [keys[i] for i in perm], [smiles[i] for i in perm])
    out2 = s.score([m2], Context("benchmark", processes=1))["m"]
    np.testing.assert_array_equal(np.nan_to_num(out2, nan=-7.0), np.nan_to_num(out[perm], nan=-7.0))
    empty = s.score([MoleculeInput("e", pd.DataFrame(), keys[:2], smiles[:2])], Context("benchmark"))["e"]
    assert empty.shape == (2, len(s.columns)) and np.isnan(empty).all()  # no spectrum: nothing exists
    # another loss table (the per-fold tables) changes only the loss columns
    shipped = Path(F3.__file__).parent / F3.LOSS_TABLE
    doc = json.loads(shipped.read_text()) if shipped.exists() else None
    if doc is not None:
        for d in (doc["llr"], doc["pair_llr"]):
            for nm in d:
                d[nm]["observed"] = {"can": 1.0, "cannot": -1.0}
        p = tmp_path / "t.json"
        p.write_text(json.dumps(doc))
        out3 = s.score([m], Context("benchmark", processes=1, extra={F3.LOSS_OVERRIDE: str(p)}))["m"]
        diff = {c for j, c in enumerate(s.columns) if not np.array_equal(np.nan_to_num(out3[:, j], nan=-7), np.nan_to_num(out[:, j], nan=-7))}
        from rankers import folds as FO
        assert diff and diff <= set(FO.FOLD_SCORERS["frag3"][0])


def test_fold_plumbing_for_two_scorers():
    from rankers import folds as FO
    from rankers.common import BUILD
    assert FO.FOLD_SCORERS["frag2"] == (FO.LOSS_COLUMNS, FO.HYGIENE) and FO.SCORER == "frag2"
    assert FO.loss_table(3) == FO.HYGIENE / "frag2_losses_fold3.json"  # frag2's default, as before
    assert FO.loss_table(3, "frag3") == BUILD / "frag3" / "frag3_losses_fold3.json"
    assert FO.fold_score_path(2, 1, top=300).name == "scores_t2_top300_fold1.parquet" and FO.fold_score_path(2, 1, top=300).parent.name == "frag2"
    assert FO.fold_score_path(2, 1, True, "resample", 300, scorer="frag3") == BUILD / "frag3" / "scores_t2_retier_resample_top300_fold1.parquet"
    assert FO.loss_override_key("frag2") == F2.LOSS_OVERRIDE and FO.loss_override_key("frag3") == F3.LOSS_OVERRIDE


REAL = os.environ.get("FRAG3_REAL_DATA") == "1"


@pytest.mark.skipif(not REAL, reason="opt-in (FRAG3_REAL_DATA=1; loads the library, the ranker and the scorers): the submitted "
                                     "variant's served lists on a sample against main's end-to-end lists")
def test_submitted_variant_lists_unchanged_on_a_sample():
    """merge_rerank_combined3_regroup_top300's served lists on 8 seeded dev molecules, by this branch's serving code, equal
    the lists of main's pre-push end-to-end run (rankers/frag3/unchanged.py; its record results/rankers/frag3/unchanged_s1.json)."""
    from rankers.frag3.unchanged import check
    doc = check("merge_rerank_combined3_regroup_top300", n=8, conditions=("class2",), log=lambda *_: None)
    assert doc["pass"], doc["conditions"]


def test_parallel_features_equal_the_serial_ones(monkeypatch):
    """The feature step in worker processes (a persistent spawn pool) gives the serial matrices exactly."""
    smiles = ["OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(=O)C(O)c1ccccc1", QUERCETIN, Q3G, "CCCCN", "not a smiles"]
    prec = 256.094688 + PROTON
    r = rows([([prec - 162.052824, 95.05, 80.0, 153.018], [1.0, 0.5, 0.3, 0.6], prec, "[M+H]+"), ([prec - 18.01, 77.04], [1.0, 0.4], prec + F3.NH3, "[M+NH4]+")])
    mols = [MoleculeInput(f"m{i}", r, [f"K{j}" for j in range(len(smiles) - i)], smiles[i:]) for i in range(4)]
    s = F3.Frag3Scorer()
    serial = s.score(mols, Context("benchmark", processes=1))
    monkeypatch.setattr(F3, "PARALLEL_MIN", 2)
    par = F3.Frag3Scorer().score(mols, Context("benchmark", processes=2))
    for m in mols:
        np.testing.assert_array_equal(np.nan_to_num(par[m.molecule_id], nan=-7.0), np.nan_to_num(serial[m.molecule_id], nan=-7.0))


def test_folds_file_naming_a_removed_worktree(monkeypatch, tmp_path):
    """rankers/folds.py folds(): folds_t2.json records its table as an absolute path, which named a worktree since removed
    (benchmark-hygiene); folds() then reads the shared build/merge/ file of the same name, still checked by its md5, and
    raises when the md5 does not match (results/rankers/frag3/README.md, Deviations)."""
    import json
    from rankers import folds as FO
    merge = tmp_path / "merge"
    merge.mkdir()
    (merge / "rerank_t2.parquet").write_bytes(b"the table's bytes")
    doc = {"table": str(tmp_path / "gone-worktree" / "build" / "merge" / "rerank_t2.parquet"), "table_md5": FO.md5(merge / "rerank_t2.parquet"),
           "molecules": 2, "folds": {"0": ["a"], "1": ["b"]}}
    path = tmp_path / "folds_t2.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(FO, "FOLDS_FILE", path)
    monkeypatch.setattr(FO, "MERGE_BUILD", merge)
    FO.folds.cache_clear()
    try:
        assert FO.folds() == {0: ["a"], 1: ["b"]}
        FO.folds.cache_clear()
        (merge / "rerank_t2.parquet").write_bytes(b"another table")
        with pytest.raises(ValueError):
            FO.folds()
    finally:
        FO.folds.cache_clear()


def test_second_iteration_scorers_are_selections_of_frag3():
    """frag3a and frag3r serve FRAG3_COLUMNS selections under their own prefix, computed by frag3's code; frag3's own 17
    columns are those of the first iteration; neither new scorer's frag3a set duplicates a frag2 column."""
    s3, sa, sr = load("frag3"), load("frag3a"), load("frag3r")
    assert len(s3.columns) == 17 and s3.columns == F3.COLUMNS and not any("rda" in c or "loss_nb" in c for c in s3.columns)
    assert sr.columns == tuple("frag3r_" + c[6:] for c in F3.COLUMNS) + ("frag3r_loss_nb", "frag3r_loss_nb_rank", "frag3r_loss_nb_gap")
    assert {c[7:] for c in sa.columns} == {"rda_explained", "rda_explained_rank", "rda_explained_gap", "rda_precision", "rda_cover",
                                           "pair_nb", "pair_nb_rank", "pair_nb_gap", "pair_loss"}
    smiles = [QUERCETIN, "O=C1CC(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c21", "CCCCO", "not a smiles"]  # quercetin, eriodictyol (no aromatic O-ring)
    keys = [f"K{i}" for i in range(len(smiles))]
    a13 = 7 * C + 4 * H + 4 * O + PROTON  # quercetin's 1,3A+, an RDA fragment only quercetin has here
    r = rows([([a13, 137.02, 121.03], [1.0, 0.4, 0.3], 303.0499, "[M+H]+")])
    m = MoleculeInput("m", r, keys, smiles)
    full = {c: v for c, v in zip(F3.FRAG3_COLUMNS, F3.molecule_features3([F3.structure3(x) for x in smiles], *F3.spectra_of3(r)).T)}
    for sc in (s3, sa, sr):
        out = check_output(sc, [m], sc.score([m], Context("benchmark", processes=1)))["m"]
        for j, c in enumerate(sc.columns):
            np.testing.assert_array_equal(np.nan_to_num(out[:, j], nan=-7), np.nan_to_num(full["frag3_" + c.split("_", 1)[1]], nan=-7))
    col = {c: j for j, c in enumerate(sa.columns)}
    out = sa.score([m], Context("benchmark", processes=1))["m"]
    assert out[0, col["frag3a_rda_explained"]] > 0 and out[1, col["frag3a_rda_explained"]] == 0  # the flavanone's ring is cut by frag2's rule
    assert np.isnan(out[1, col["frag3a_rda_precision"]]) and np.isnan(out[3]).all()
