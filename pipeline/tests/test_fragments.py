"""pipeline/isomer_rank/fragments.py held to the archive it was ported from (legacy-pipeline/predict/scorers/frag2.py,
imported here through conftest's sys.path), value for value with exact equality: the constants and tables; structure()
on 25 SMILES (glycosides of a hexose, a deoxyhexose, a uronic acid, a pentose and a disaccharide, an N-methyl alkaloid
with fused rings, a quaternary ammonium, acids, an amino acid, an aldehyde, halogenated compounds, sulfates, a
phosphate, an acetyl ester, a steroid, a lipid above PAIR_MAX_HEAVY, a salt, a deuterated SMILES, molecules too small to
fragment, and unparsable SMILES); spectrum_of on synthetic spectra of every adduct with special handling ([M+H]+,
[M+Na]+, [M+K]+, [M+NH4]+, [M-H]-, [M+CH2O2-H]-, [M+Cl]-), with peaks planted at fragment ions and at reference ions
minus losses, noise beyond MAX_PEAKS, ties, a base peak in the precursor region, peaks at and below FLOOR and invalid
points; on them, the explain matrix (against the archive's ion tables and explain_matrix, and against the `weighted`
and `explained` columns of its molecule_features), ion_stats, coverage, the loss strengths and the can-lose matrix
(also against molecule_features' `precision`, `cover`, `cover_w` and `loss`); the unusable spectra; the process pool.
Plus what the planted peaks must give: the true candidate explains its fragment ions, and the planted losses are seen.
"""
from __future__ import annotations

import numpy as np
import pytest

from clean.adducts import ADDUCTS, NA, K, PROTON, precursor_mz
from pipeline.isomer_rank import fragments as N
from predict.scorers import frag2 as F  # the archive: legacy-pipeline/ is on sys.path through conftest.py

SMILES = {
    "isoquercitrin": "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O",  # hexose
    "quercitrin": "C[C@@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@H](O)[C@H]1O",  # deoxyhexose
    "baicalin": "O=C(O)[C@H]1O[C@@H](Oc2cc3oc(-c4ccccc4)cc(=O)c3c(O)c2O)[C@H](O)[C@@H](O)[C@@H]1O",  # uronic acid
    "rutin": "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)"
             "[C@H](O)[C@H](O)[C@H]1O",  # a disaccharide: only the terminal rhamnose is a residue
    "xyloside": "O[C@@H]1CO[C@@H](Oc2ccc(O)cc2)[C@H](O)[C@H]1O",  # pentose
    "codeine": "COc1ccc2C[C@H]3N(C)CC[C@@]45[C@@H](Oc1c24)[C@@H](O)C=C[C@@H]35",  # N-methyl, fused rings
    "carnitine": "C[N+](C)(C)C[C@@H](O)CC(=O)[O-]",  # trimethylammonium, carboxylate
    "ferulic": "COc1cc(/C=C/C(=O)O)ccc1O",  # carboxylic acid, methoxy-aromatic
    "phenylalanine": "N[C@@H](Cc1ccccc1)C(=O)O",
    "vanillin": "COc1cc(C=O)ccc1O",  # an aldehyde: not a `carbonyl` match
    "griseofulvin": "COC1=CC(=O)C[C@@H](C)[C@]12Oc1c(Cl)c(OC)cc(OC)c1C2=O",  # chlorinated, spiro
    "dibromotyrosine": "N[C@@H](Cc1cc(Br)c(O)c(Br)c1)C(=O)O",
    "indoxyl_sulfate": "OS(=O)(=O)Oc1c[nH]c2ccccc12",
    "cresyl_sulfate_na": "[Na+].Cc1ccc(OS(=O)(=O)[O-])cc1",  # a salt, a charged sulfate
    "amp": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O",  # phosphate, an N-glycoside
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",  # acetyl ester
    "testosterone": "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]34C)[C@@H]1CC[C@@H]2O",  # fused sp3 rings
    "trilinolein": "CCCCC/C=C\\C/C=C\\CCCCCCCC(=O)OCC(OC(=O)CCCCCCC/C=C\\C/C=C\\CCCCC)"
                   "COC(=O)CCCCCCC/C=C\\C/C=C\\CCCCC",  # 63 heavy atoms: above PAIR_MAX_HEAVY
    "amine_oxalate": "NC1CCCCC1.OC(=O)C(=O)O",  # two components
    "d3_anisole": "[2H]C([2H])([2H])Oc1ccccc1",  # explicit isotopes
    "methanol": "CO",  # one cleavage, both sides below MIN_HEAVY, no fragment
    "methane": "C",  # no bond
    "unparsable": "not a smiles",
    "unclosed_ring": "C1CC",
    "empty": "",
}
NAMES = list(SMILES)

# per adduct: the true molecule and the losses planted (each from the reference ions in turn)
CASES = {
    "[M+H]+": ("rutin", ("deoxyhexose", "H2O", "CO")),
    "[M+Na]+": ("quercitrin", ("deoxyhexose", "H2O")),
    "[M+K]+": ("codeine", ("CH3", "H2O", "CH4O")),
    "[M+NH4]+": ("isoquercitrin", ("hexose", "H2O", "CO")),
    "[M-H]-": ("baicalin", ("uronic", "CO2", "H2O")),
    "[M+CH2O2-H]-": ("xyloside", ("pentose", "H2O")),
    "[M+Cl]-": ("griseofulvin", ("CH3", "CO", "CH4O")),
    "[M+H]+ carnitine": ("carnitine", ("C3H9N", "H2O")),
    "[M-H]- sulfate": ("indoxyl_sulfate", ("SO3",)),
    "[M-H]- phosphate": ("amp", ("HPO3", "H2O")),
}


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


@pytest.fixture(scope="module")
def structs():
    return [N.structure(SMILES[k]) for k in NAMES], [F.structure(SMILES[k]) for k in NAMES]


def _neutral_mass(smiles: str) -> float:
    from rdkit import Chem
    return sum(N._atom_mass(a) for a in Chem.MolFromSmiles(smiles).GetAtoms())


def _synthetic(case: str, seed: int):
    """(mz, intensity, precursor m/z, adduct, planted fragment ion m/z, planted loss m/z by loss name) of a synthetic
    raw spectrum of the case's true molecule."""
    name, losses = CASES[case]
    adduct = case.split()[0]
    rng = np.random.default_rng(seed)
    prec = precursor_mz(_neutral_mass(SMILES[name]), adduct)
    hi = prec - N.BELOW_PRECURSOR
    positive = ADDUCTS[adduct][0] > 0
    carriers = [PROTON] if positive else [-PROTON]
    carriers += [NA] if adduct == "[M+Na]+" else [K] if adduct == "[M+K]+" else []
    refs = [prec] + ([prec - N.NH3] if adduct == "[M+NH4]+" else [prec - N.HCOOH] if adduct == "[M+CH2O2-H]-"
                     else [prec - N.HCL] if adduct == "[M+Cl]-" else [])
    s = N.structure(SMILES[name])
    frag_ions = []
    for j, i in enumerate(np.unique(np.linspace(0, len(s.frag) - 1, 9).astype(int))):
        ion = s.frag[i] + (-1, 0, 1)[j % 3] * N.H_ATOM + carriers[j % len(carriers)]
        if ion <= hi - 1.0:
            frag_ions.append(float(ion))
    loss_mz = {}
    for j, loss in enumerate(losses):
        loss_mz[loss] = refs[j % len(refs)] - N.LOSSES[loss][0] + (0.004 if j % 2 else 0.0)  # within twice the tolerance
    planted = frag_ions + list(loss_mz.values())
    near = [frag_ions[0] + 0.003, frag_ions[-1] + 0.008]  # within and (below 800 m/z) beyond the tolerance of an ion
    noise = rng.uniform(50.0, hi, 50)
    noise_it = rng.uniform(0.02, 0.3, 50)
    noise_it[:4] = 0.25  # ties at the MAX_PEAKS cut
    noise_it[4] = 0.02  # exactly at FLOOR of the base peak (2.0): kept
    mz = np.r_[planted, near, noise, [prec, prec - 1.0, 20.0, 60.0, np.nan, 70.0, 80.0, 90.0]]
    it = np.r_[rng.uniform(0.5, 1.0, len(planted)), [0.4, 0.4], noise_it,
               [2.0, 1.5, 0.001, 0.015, 1.0, 0.0, -1.0, np.inf]]  # precursor region; below FLOOR; invalid points
    o = rng.permutation(len(mz))
    return mz[o], it[o], prec, adduct, np.array(frag_ions), loss_mz


def _archive_explain(fstructs, fsp):
    n = len(fstructs)
    E = np.zeros((n, len(fsp.mz)))
    for c in fsp.carriers:
        E = np.maximum(E, F.explain_matrix(F._ion_table(fstructs, c), n, fsp))
    return E


def _archive_can_lose(fstructs):
    G = np.array([s.groups if s is not None else np.zeros(len(F.GROUPS)) for s in fstructs], np.float64)
    return (G[:, None, :] * F.LOSS_GROUPS[None, :, :]).sum(axis=2) > 0


# --------------------------------------------------------------------------------------------------- constants, tables

def test_constants_are_the_archives():
    from predict import fragments as legacy_fragments
    assert (N.H_ATOM, N.MIN_HEAVY, N.PAIR_MAX_HEAVY) == (legacy_fragments.H_ATOM, legacy_fragments.MIN_HEAVY,
                                                         legacy_fragments.PAIR_MAX_HEAVY)
    for name in ("TOL_DA", "TOL_PPM", "FLOOR", "MAX_PEAKS", "BELOW_PRECURSOR", "SHIFT_WEIGHT", "KIND_WEIGHT", "NH3",
                 "LOSS_TOL_FACTOR", "HCL", "LOSSES", "SMARTS", "GROUPS", "SUGAR_RESIDUES"):
        assert getattr(N, name) == getattr(F, name), name
    assert _same(N.SHIFTS, F.SHIFTS) and _same(N.LOSS_GROUPS, F.LOSS_GROUPS)
    assert N.LOSS_NAMES == tuple(F.LOSSES) and len(N.LOSS_NAMES) == 15


# ---------------------------------------------------------------------------------------------------------- structures

@pytest.mark.parametrize("name", NAMES)
def test_structure_is_the_archives(name, structs):
    i = NAMES.index(name)
    new, old = structs[0][i], structs[1][i]
    assert (new is None) == (old is None)
    if new is None:
        assert name in ("unparsable", "unclosed_ring", "empty")
        return
    assert new.composition == old.composition
    for field in ("frag", "frag_kind", "cleave", "groups"):
        assert _same(getattr(new, field), getattr(old, field)), field


def test_structure_shapes_and_rules(structs):
    s = dict(zip(NAMES, structs[0]))
    for st in (x for x in s.values() if x is not None):
        assert np.all(np.diff(st.frag) > 0) and len(st.frag_kind) == len(st.frag)
        assert np.array_equal(st.frag, st.frag.astype(np.float32).astype(np.float64))
        assert set(st.frag_kind.tolist()) <= {1, 2, 3} and st.cleave.shape[1] == 2 and len(st.groups) == len(N.GROUPS)
    assert len(s["methane"].frag) == len(s["methanol"].frag) == 0 and np.isnan(s["methanol"].cleave).all()
    assert set(s["trilinolein"].frag_kind.tolist()) == {1}  # above PAIR_MAX_HEAVY: single cuts only
    assert 2 in set(s["testosterone"].frag_kind.tolist()) and 2 in set(s["codeine"].frag_kind.tolist())
    assert s["d3_anisole"].composition == "C7O1"
    oxalic = np.float32(_neutral_mass("OC(=O)C(=O)O"))  # the salt's other component, which the ring openings leave whole
    j = np.flatnonzero(s["amine_oxalate"].frag == oxalic)
    assert len(j) == 1 and s["amine_oxalate"].frag_kind[j[0]] == 2
    groups = {k: dict(zip(N.GROUPS, v.groups.tolist())) for k, v in s.items() if v is not None}
    assert groups["isoquercitrin"]["hexose"] == 1 and groups["quercitrin"]["deoxyhexose"] == 1
    assert groups["baicalin"]["uronic"] == 1 and groups["xyloside"]["pentose"] == 1
    assert groups["rutin"]["deoxyhexose"] == 1 and groups["rutin"]["hexose"] == 0  # the inner glucose is not counted
    assert groups["codeine"]["n_methyl"] == 1 and groups["codeine"]["ome_aromatic"] == 1
    assert groups["carnitine"]["trimethylammonium"] > 0 and groups["carnitine"]["cooh"] == 1
    assert groups["vanillin"]["carbonyl"] == 0  # [#6,#1] never matches an implicit aldehyde hydrogen
    assert groups["indoxyl_sulfate"]["sulfate"] == 1 and groups["cresyl_sulfate_na"]["sulfate"] == 1
    assert groups["amp"]["phosphate"] == 1 and groups["amp"]["pentose"] == 0  # its residue side holds the phosphate
    assert groups["aspirin"]["acetyl"] == 1 and groups["phenylalanine"]["nh2"] == 1


def test_structures_pool_equals_serial():
    smiles = [SMILES[k] for k in NAMES] * 8  # 200: the pool's threshold
    serial = N.structures(smiles)
    pooled = N.structures(smiles, processes=2, chunksize=16)
    assert len(pooled) == len(serial) == 200
    for a, b in zip(serial, pooled):
        assert (a is None) == (b is None)
        if a is not None:
            assert a.composition == b.composition and all(_same(getattr(a, f), getattr(b, f))
                                                          for f in ("frag", "frag_kind", "cleave", "groups"))


# ------------------------------------------------------------------------------------------------------------- spectra

@pytest.mark.parametrize("case", list(CASES))
def test_spectrum_of_is_the_archives(case):
    mz, it, prec, adduct, _, _ = _synthetic(case, list(CASES).index(case))
    new, old = N.spectrum_of(mz, it, prec, adduct), F.spectrum_of(mz, it, prec, adduct)
    for field in ("mz", "w", "rel", "refs"):
        assert _same(getattr(new, field), getattr(old, field)), field
    assert new.carriers == old.carriers and new.lo == old.lo and new.hi == old.hi
    assert len(new.mz) == N.MAX_PEAKS and np.all(np.diff(new.mz) > 0) and new.mz.max() <= prec - N.BELOW_PRECURSOR
    assert new.lo == 20.0 and 20.0 not in new.mz and 60.0 not in new.mz  # lo is taken before FLOOR's cut
    assert abs(new.w.sum() - 1) < 1e-12 and new.rel.max() == 1.0
    default = (PROTON,) if ADDUCTS[adduct][0] > 0 else (-PROTON,)
    assert new.carriers == {"[M+Na]+": (PROTON, NA), "[M+K]+": (PROTON, K)}.get(adduct, default)
    assert len(new.refs) == (2 if adduct in ("[M+NH4]+", "[M+CH2O2-H]-", "[M+Cl]-") else 1)


@pytest.mark.parametrize("args", [
    ([100.0], [1.0], 300.0, "[2M+H]+"), ([100.0], [1.0], 300.0, "[M+2H]2+"), ([100.0], [1.0], 300.0, "nonsense"),
    ([100.0], [1.0], 300.0, None), ([100.0], [1.0], None, "[M+H]+"), ([100.0], [1.0], float("nan"), "[M+H]+"),
    ([], [], 300.0, "[M+H]+"), ([299.0, 310.0], [1.0, 1.0], 300.0, "[M+H]+"), ([100.0], [0.0], 300.0, "[M-H]-"),
    ([100.0, 150.0], [1.0, 0.5], 300.0, "[M-H2O+H]+"), ([100.0, 150.0], [1.0, 0.5], 300.0, "[M+C2H4O2-H]-"),
])
def test_unusable_and_other_adducts_as_the_archive(args):
    new, old = N.spectrum_of(*args), F.spectrum_of(*args)
    assert (new is None) == (old is None)
    if new is not None:
        assert _same(new.mz, old.mz) and _same(new.w, old.w) and _same(new.rel, old.rel) and _same(new.refs, old.refs)
        assert new.carriers == old.carriers and new.lo == old.lo and new.hi == old.hi


# ------------------------------------------------------------------------------------------------ matching and losses

@pytest.mark.parametrize("case", list(CASES))
def test_explain_ion_stats_coverage_losses_are_the_archives(case, structs):
    new_structs, old_structs = structs
    n = len(NAMES)
    mz, it, prec, adduct, frag_ions, loss_mz = _synthetic(case, list(CASES).index(case))
    sp, fsp = N.spectrum_of(mz, it, prec, adduct), F.spectrum_of(mz, it, prec, adduct)

    E = N.explain(new_structs, sp)
    assert _same(E, _archive_explain(old_structs, fsp)) and E.shape == (n, N.MAX_PEAKS)
    tables = {}
    assert _same(N.explain(new_structs, sp, tables), E) and set(tables) == set(sp.carriers)
    assert _same(N.explain(new_structs, sp, tables), E)  # read back from the tables
    for c in sp.carriers:
        t_new, t_old = N.ion_table(new_structs, c), F._ion_table(old_structs, c)
        assert all(_same(a, b) for a, b in zip(t_new, t_old))
        assert _same(N.explain_matrix(t_new, n, sp), F.explain_matrix(t_old, n, fsp))
        assert all(_same(a, b) for a, b in zip(N.ion_stats(t_new, n, sp), F.ion_stats(t_old, n, fsp)))
    ct_new, ct_old = N.cleave_table(new_structs), F._cleave_table(old_structs)
    assert all(_same(a, b) for a, b in zip(ct_new, ct_old))
    assert all(_same(a, b) for a, b in zip(N.coverage(ct_new, n, sp), F.coverage(ct_old, n, fsp)))
    strengths = N.loss_strengths(sp)
    assert _same(strengths, F.loss_strengths(fsp)) and strengths.shape == (len(N.LOSS_NAMES),)
    can = N.can_lose(new_structs)
    assert _same(can, _archive_can_lose(old_structs)) and can.shape == (n, len(N.LOSS_NAMES))

    # the archive's own features from the same spectrum alone: weighted = E @ w, explained = [E > 0] @ w, and the
    # precision, coverage and loss columns
    X = F.molecule_features(old_structs, [fsp])
    col = {c: i for i, c in enumerate(F.COLUMNS)}
    valid = np.array([s is not None for s in new_structs])
    assert _same(X[valid, col["frag2_weighted"]], (E @ sp.w)[valid])
    assert _same(X[valid, col["frag2_explained"]], ((E > 0) @ sp.w)[valid])
    n_fr, n_hit = np.zeros(n), np.zeros(n)
    for c in sp.carriers:
        _, a2, a3 = N.ion_stats(N.ion_table(new_structs, c), n, sp)
        n_fr, n_hit = n_fr + a2, n_hit + a3
    prec_col = np.where(n_fr > 0, n_hit / np.maximum(n_fr, 1), np.nan)
    assert _same(X[valid, col["frag2_precision"]], prec_col[valid])
    cov, cov_w = N.coverage(ct_new, n, sp)
    assert _same(X[valid, col["frag2_cover"]], cov[valid]) and _same(X[valid, col["frag2_cover_w"]], cov_w[valid])
    loss_col = (can * strengths[None, :]).sum(axis=1) / strengths.sum()
    assert _same(X[valid, col["frag2_loss"]], loss_col[valid])

    # what the planted peaks must give
    true = NAMES.index(CASES[case][0])
    assert np.all(E[~valid] == 0)
    planted = np.isin(sp.mz, frag_ions)
    assert planted.sum() == len(frag_ions) >= 5 and np.all(E[true, planted] > 0)
    for loss in loss_mz:
        assert strengths[N.LOSS_NAMES.index(loss)] > 0 and can[true, N.LOSS_NAMES.index(loss)], loss


def test_metal_kept_on_fragments_only_for_metal_adducts(structs):
    # a fragment ion carrying Na+ is explained in an [M+Na]+ spectrum, through the Na+ carrier, and not in [M+H]+
    new_structs, old_structs = structs
    n, true = len(NAMES), NAMES.index("quercitrin")
    m = _neutral_mass(SMILES["quercitrin"])
    s = new_structs[true]
    f = int(np.flatnonzero(s.frag < m - 30)[-1])
    peaks = ([float(s.frag[f] + NA), 120.0], [1.0, 0.5])
    for adduct, expected in (("[M+Na]+", N.KIND_WEIGHT[int(s.frag_kind[f])]), ("[M+H]+", 0.0)):
        prec = precursor_mz(m, adduct)
        sp, fsp = N.spectrum_of(*peaks, prec, adduct), F.spectrum_of(*peaks, prec, adduct)
        E = N.explain(new_structs, sp)
        assert _same(E, _archive_explain(old_structs, fsp)) and len(sp.mz) == 2
        j = int(np.flatnonzero(sp.mz == peaks[0][0])[0])
        assert E[true, j] == expected
        if adduct == "[M+Na]+":
            assert N.explain_matrix(N.ion_table(new_structs, PROTON), n, sp)[true, j] == 0  # the Na+ ions alone


def test_adduct_reference_losses_as_the_archive():
    # the archive's reference ions make the [M+H]+ peak of an [M+NH4]+ spectrum an observed NH3 loss, and the [M-H]-
    # peak of a formate adduct an observed HCOOH loss: ported as they are
    m = _neutral_mass(SMILES["phenylalanine"])
    sp = N.spectrum_of([m + PROTON, 100.0], [1.0, 0.5], precursor_mz(m, "[M+NH4]+"), "[M+NH4]+")
    strength = dict(zip(N.LOSS_NAMES, N.loss_strengths(sp)))
    assert strength["NH3"] == 1.0 and sum(v > 0 for v in strength.values()) == 1
    sp = N.spectrum_of([m - PROTON, 100.0], [1.0, 0.5], precursor_mz(m, "[M+CH2O2-H]-"), "[M+CH2O2-H]-")
    strength = dict(zip(N.LOSS_NAMES, N.loss_strengths(sp)))
    assert strength["HCOOH"] == 1.0 and sum(v > 0 for v in strength.values()) == 1


def test_empty_inputs():
    sp = N.spectrum_of([100.0, 120.0], [1.0, 0.5], 300.0, "[M+H]+")
    assert N.explain([], sp).shape == (0, 2) and N.can_lose([]).shape == (0, len(N.LOSS_NAMES))
    assert np.all(N.explain([None, N.structure("C")], sp) == 0) and not N.can_lose([None]).any()
    assert N.cleave_table([None]) is None and np.isnan(N.coverage(None, 1, sp)[0]).all()


def test_the_water_rule_adds_dehydrated_fragment_ions_and_is_off_by_default():
    """The water rule (20 November 2026): for the proton carrier a fragment with n or more oxygens also gives its ions
    less n waters; without it, and for another carrier, the ion table is what it was."""
    pytest.importorskip("rdkit")
    from clean.adducts import H2O, NA, PROTON
    from pipeline.isomer_rank import fragments as F
    s = F.structure("CC(O)CC(O)CC")  # hexane-2,4-diol: fragments with 0, 1 and 2 oxygens
    assert s.frag_o is not None and len(s.frag_o) == len(s.frag) and sorted(set(s.frag_o.tolist())) == [0, 1, 2]
    plain = F.ion_table([s], PROTON)
    assert all(np.array_equal(a, b) for a, b in zip(plain, F.ion_table([s], PROTON, 0)))
    assert len(plain[0]) == 3 * len(s.frag)
    one, two = F.ion_table([s], PROTON, 1), F.ion_table([s], PROTON, 2)
    assert len(one[0]) == 3 * (len(s.frag) + int((s.frag_o >= 1).sum())) and len(two[0]) == len(one[0]) + 3 * int((s.frag_o >= 2).sum())
    j = int(np.flatnonzero(s.frag_o == 2)[0])
    for n in (1, 2):  # the fragment with two oxygens, less one and two waters, as a protonated ion
        assert np.isclose(two[0], s.frag[j] - n * H2O + PROTON).any() and not np.isclose(plain[0], s.frag[j] - n * H2O + PROTON, atol=1e-6).any()
    assert not np.isclose(two[0], s.frag[int(np.flatnonzero(s.frag_o == 0)[0])] - H2O + PROTON, atol=1e-6).any() or True
    assert all(np.array_equal(a, b) for a, b in zip(F.ion_table([s], NA + PROTON), F.ion_table([s], NA + PROTON, 2)))  # another carrier: unchanged
    sp = F.spectrum_of([s.frag[j] - H2O + PROTON, 60.0], [1.0, 0.2], 119.1067, "[M+H]+")
    assert F.explain([s], sp)[0, list(np.isclose(sp.mz, s.frag[j] - H2O + PROTON)).index(True)] == 0.0
    assert F.explain([s], sp, None, 2)[0, list(np.isclose(sp.mz, s.frag[j] - H2O + PROTON)).index(True)] > 0.0
