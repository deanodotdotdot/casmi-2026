"""pipeline/formula_rank/score.py: the peak-decomposition scorer. Its pairs stand for exactly the committed scorer's ion space;
its hits agree with the committed scorer's; the deviation term rewards a close match and the chance term a sparse
formula; the repaired chance model never inverts (more explained is never worse); a match across a Dalton's edge keeps the
chance term finite under the default Dalton model; under a window the chance term counts the ions within it exactly and the Dalton model remains the default; PI is a parameter of the likelihood; the density prior is one exact term per formula; the cap and the empty cases give NaN;
the phase search agrees with a brute-force search over the ions, wrap-around included. And pipeline/formula_rank/stage.py,
the scoring stage: a formula scored among a restricted set has its score among all, bit for bit; the scores/v1 contract."""
import numpy as np
import pytest

from clean.adducts import precursor_mz
from pipeline.formula import elements as E
from pipeline.formula_rank import score as S
from pipeline.formula_rank import spectra as SP
from pipeline.formula.rules import mass_of, parse_formula
from predict import formula as F  # the legacy (committed) formula scorer, on sys.path through this directory's conftest.py

W = 5.0  # the window model's width in tolerances (score.py's `window`; the default None is the Dalton model)

PROTON = 1.00727646677


def comp_of(counts) -> str:
    """predict.formula's composition string of counts over the ten elements (elements sorted, H left out)."""
    from pipeline.formula.rules import ELEMENTS
    return "".join(f"{e}{int(counts[ELEMENTS.index(e)])}" for e in sorted(ELEMENTS) if e != "H" and counts[ELEMENTS.index(e)] > 0)


def targets_of(mz, it, mass, adduct="[M+H]+", module=SP):
    """A one-spectrum molecule's Targets: this package's, or the legacy scorer's own (module=F) for its formula_scores."""
    return module.Targets(module.spectra_of_specs([(np.asarray(mz, float), np.asarray(it, float), precursor_mz(mass, adduct), adduct)]))


def test_tables_and_spectra_are_the_legacy_scorers():
    """elements.py and spectra.py are copies of the legacy formula scorer's tables and spectrum conventions: the same
    constants, and the same usable spectra and targets from the same rows."""
    for name in ("MASS", "VALENCE", "HALOGENS", "RATIO", "OTHER"):
        assert getattr(E, name) == getattr(F, name), name
    for name in ("TOL_DA", "TOL_PPM", "FLOOR", "MAX_PEAKS", "BELOW_PRECURSOR", "PI"):
        assert getattr(SP, name) == getattr(F, name), name
    rng = np.random.default_rng(0)
    for adduct in ("[M+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M+NH4]+", "[M+Cl]-", "[2M+H]+", "[M+2H]2+", "nonsense", None):
        mz, it = rng.uniform(50.0, 500.0, 120), rng.uniform(0.0, 1.0, 120)
        it[:3] = 0.0
        specs = [(mz, it, 420.5, adduct), (mz[:5], it[:5], 300.0, adduct), (None, None, 300.0, adduct), (mz, it, float("nan"), adduct)]
        mine, theirs = SP.spectra_of_specs(specs), F.spectra_of_specs(specs)
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2:] == b[2:]
        ta, tb = SP.Targets(mine), F.Targets(theirs)
        assert (ta.n_spectra, ta.n_groups) == (tb.n_spectra, tb.n_groups)
        for name in ("t", "tol", "group", "peak", "r0", "r1", "group_spectrum", "w", "peak_spectrum", "tol_mid", "width"):
            assert np.array_equal(getattr(ta, name), getattr(tb, name)), name
    assert np.array_equal(SP.tolerance([100.0, 499.9, 500.1, 900.0]), F._tol([100.0, 499.9, 500.1, 900.0]))


@pytest.mark.parametrize("formula", ["C8H10N4O2", "C14H9Cl5", "C6H13O9P", "C9H9I2NO3", "C27H44O", "C2H6", "CH4O", "C43H66N12O12S2",
                                     "C14H17ClF8I5N5O2", "C5H3BrCl2F2IN29OP10", "C2H2Cl2F6I3N2"])
def test_pairs_are_the_committed_space(formula):
    counts = parse_formula(formula)
    p = S.pairs(counts)
    mine = S.ions(p)
    space = F._build_space(comp_of(counts), int(counts[1]))
    assert len(mine) == len(space)
    assert np.allclose(mine, space, rtol=0, atol=1e-9)


def test_hits_agree_with_the_committed_scorer_and_the_terms_behave():
    caffeine = parse_formula("C8H10N4O2")
    M = float(mass_of(caffeine[None, :])[0])
    frags = [parse_formula(x) for x in ("C3H4N2", "C4H5N3O", "C6H7N3O", "C7H8N4O")]
    mz = np.array([float(mass_of(f[None, :])[0]) + PROTON for f in frags] + [150.0300])  # four true fragments, one stray peak
    it = np.array([0.5, 1.0, 0.3, 0.8, 0.2])
    tg = targets_of(mz, it, M)
    others = [parse_formula(x) for x in ("C16H20N8O4", "C7H10N6O", "C9H6O4")]
    mine = S.formula_scores(np.stack([caffeine] + others), tg)
    theirs = F.formula_scores([(comp_of(c), int(c[1])) for c in [caffeine] + others], targets_of(mz, it, M, module=F))
    assert np.allclose(mine[:, 0], theirs[:, 0])  # explained: the same hits
    # the chance term: the doubled formula explains the same peaks with a denser space and earns less
    assert mine[1, 1] < mine[0, 1] and mine[1, 2] < mine[0, 2]
    # the deviation term: exact matches earn more than hits alone; the same peaks 4 mDa off (tolerance 5 mDa) earn less
    assert mine[0, 2] > mine[0, 1]
    off = mz.copy()
    off[:4] += 0.004
    shifted = S.formula_scores(caffeine, targets_of(off, it, M))[0]
    assert shifted[0] == pytest.approx(1.0) and shifted[2] < mine[0, 2]
    assert shifted[2] - shifted[1] < mine[0, 2] - mine[0, 1]  # the deviation term's contribution falls when the hits sit off-centre
    # under the default Dalton density the chance term does not move with a 4 mDa shift, so llr_hits is unchanged
    assert S.formula_scores(caffeine, targets_of(off, it, M), window=None)[0, 1] == pytest.approx(S.formula_scores(caffeine, tg, window=None)[0, 1])
    assert shifted[3] > mine[0, 3]  # the deviation diagnostic grows
    # a hit at the window's edge is never worse than a miss: log(PI gamma / q + 1 - PI) >= log(1 - PI)
    assert np.log(S.PI * S._GAMMA0 * np.exp(-0.5 / S.SIGMA_FRACTION ** 2) + 1 - S.PI) >= S._LOG_MISS


def test_the_repaired_chance_model_does_not_invert():
    """The committed llr saturates for a dense formula and then falls as more is explained; the repaired one grows."""
    big = parse_formula("C43H66N12O12S2")
    M = float(mass_of(big[None, :])[0])
    ion = S.ions(S.pairs(big))
    rng = np.random.default_rng(0)
    pick = rng.choice(ion[(ion > 100) & (ion < M - 20)], 30, replace=False)
    it = rng.uniform(0.1, 1, 30)
    full = S.formula_scores(big, targets_of(pick + PROTON, it, M))[0]
    moved = pick + PROTON
    moved[:15] += 0.3
    half = S.formula_scores(big, targets_of(moved, it, M))[0]
    assert full[0] > half[0]
    assert full[1] > half[1] and full[2] > half[2]
    committed_full = F.formula_scores([("C43N12O12S2", 66)], targets_of(pick + PROTON, it, M, module=F))[0, 2]
    committed_half = F.formula_scores([("C43N12O12S2", 66)], targets_of(moved, it, M, module=F))[0, 2]
    assert committed_full < committed_half  # the inversion this module repairs


def test_a_match_across_the_daltons_edge_keeps_the_chance_term_finite():
    """A peak at 23.996 matched by C2 at 24.000 in a formula without an ion in [23, 24): the chance term counts the matched
    ion, so the hit is worth what a hit in a one-ion Dalton is worth, not log(PI / 1e-9)."""
    counts = parse_formula("C28H46O5")
    M = float(mass_of(counts[None, :])[0])
    tg = targets_of([23.9961 + PROTON], [1.0], M)
    best, n_band, n_win = S.match(S.pairs(counts), tg.t, tg.tol, window=W)
    assert np.isfinite(best[0]) and n_band[0] == 0  # the edge case: a hit, and no ion in the peak's own Dalton
    sc = S.formula_scores(counts, tg)[0]  # the default Dalton model
    q = 1.0 - np.exp(-2.0 * tg.tol[0])
    assert sc[0] == pytest.approx(1.0)
    assert sc[1] == pytest.approx(np.log(S.PI / q + 1.0 - S.PI))
    # the window model needs no such repair: the matched ion is within the window, so q >= 1 - exp(-1 / window)
    assert n_win[0] >= 1
    sc = S.formula_scores(counts, tg, window=W)[0]
    assert sc[1] == pytest.approx(np.log(S.PI / (1.0 - np.exp(-n_win[0] / W)) + 1.0 - S.PI))


def test_nan_cases(monkeypatch):
    caffeine = parse_formula("C8H10N4O2")
    M = float(mass_of(caffeine[None, :])[0])
    tg = targets_of([110.0, 138.0662], [1.0, 0.5], M)
    assert np.isnan(S.formula_scores(caffeine, SP.Targets([]))).all()  # no usable spectrum
    assert np.isnan(S.formula_scores(caffeine, SP.spectra_of_specs([(np.array([110.0]), np.array([1.0]), 389.17, "[2M+H]+")]))).all()
    monkeypatch.setattr(S, "MAX_PAIRS", 10)
    assert S.pairs(caffeine) is None
    assert np.isnan(S.formula_scores(caffeine, tg)).all()
    monkeypatch.setattr(S, "MAX_PAIRS", 2_000_000)
    assert S.pairs(np.array([1, 2, 3])) is None and S.pairs(-caffeine) is None
    # a formula without hetero atoms and one without carbon-bound hydrogens still score
    assert np.isfinite(S.formula_scores(parse_formula("C27H44O"), tg)[0, :3]).all()


def test_match_agrees_with_brute_force_including_the_phase_wrap():
    counts = parse_formula("C20H27N3O8S")
    p = S.pairs(counts)
    ion = S.ions(p)
    rng = np.random.default_rng(1)
    t = np.concatenate([rng.choice(ion, 200) + rng.normal(0, 0.003, 200), rng.uniform(50, 450, 200)])
    # targets whose phase lies within tolerance of 0 or of m(H): the window wraps
    ph = ion - np.floor(ion / S.H) * S.H
    t = np.concatenate([t, ion[ph < 0.004][:20] - 0.002, ion[ph > S.H - 0.004][:20] + 0.002])
    tol = np.maximum(SP.TOL_DA, SP.TOL_PPM * 1e-6 * (t + PROTON))
    best, n_band, n_win = S.match(p, t, tol, window=W)
    errors = []
    for i in range(len(t)):
        d = np.abs(ion - t[i])
        ref = d.min() if d.min() <= tol[i] else np.inf
        if np.isfinite(ref):
            assert best[i] == pytest.approx(ref, abs=1e-9)
        else:
            assert not np.isfinite(best[i])
        assert n_win[i] == int((d <= W * tol[i]).sum())  # the window count is exact
        inside = int(((ion >= np.floor(t[i])) & (ion < np.floor(t[i]) + 1)).sum())
        # the Dalton's count is the covering pairs, one ion each, save when the Dalton falls in a progression's gap (a
        # step of 1.008 over a unit interval; the carbon variants of a hetero vector share their phase, so the gaps
        # cluster): an estimate a few percent high
        assert n_band[i] >= inside
        assert n_band[i] - inside <= max(4, 0.12 * inside)
        if inside >= 20:
            errors.append((n_band[i] - inside) / inside)
    assert errors and np.mean(errors) < 0.05


def test_pi_is_a_parameter_of_the_likelihood():
    caffeine = parse_formula("C8H10N4O2")
    M = float(mass_of(caffeine[None, :])[0])
    # a peak at a half-integer mass defect, which no CHNO fragment reaches: every llr is the miss term log(1 - pi)
    tg = targets_of([150.5], [1.0], M)
    for pi in (S.PI, 0.85):
        sc = S.formula_scores(caffeine, tg, pi)[0]
        assert sc[0] == 0 and sc[1] == pytest.approx(np.log(1 - pi)) and sc[2] == pytest.approx(np.log(1 - pi))
    # a true fragment: the hit term log(pi / q + 1 - pi) grows with pi; without `pi` the module's PI is used
    frag = parse_formula("C4H5N3O")
    tg = targets_of([float(mass_of(frag[None, :])[0]) + PROTON], [1.0], M)
    default, low, high = (S.formula_scores(caffeine, tg, *a)[0] for a in ((), (S.PI,), (0.85,)))
    assert default[0] == 1 and np.array_equal(default, low) and high[1] > low[1] and high[2] > low[2]
    hit, q, rel = S.peak_terms(S.pairs(caffeine), tg)
    assert hit.tolist() == [True] and 0 < q[0] < 1 and high[1] == pytest.approx(np.log(0.85 / q[0] + 0.15))


def test_the_window_chance_term_and_the_dalton_default():
    counts = parse_formula("C20H27N3O8S")
    p = S.pairs(counts)
    ion = S.ions(p)
    M = float(mass_of(counts[None, :])[0])
    rng = np.random.default_rng(3)
    mz = np.sort(rng.choice(ion[(ion > 80) & (ion < M - 20)], 25, replace=False)) + PROTON
    mz[::3] += 0.0035  # some hits off-centre, within the 5 mDa tolerance
    tg = targets_of(mz, rng.uniform(0.1, 1, 25), M)
    hit, q, rel = S.peak_terms(p, tg, window=W)
    # q is the Poisson probability from the exact ion count within +-W tolerances, summed over carriers
    lam = np.zeros(len(tg.w))
    for j in range(len(tg.t)):
        lam[tg.peak[j]] += int((np.abs(ion - tg.t[j]) <= W * tg.tol[j]).sum()) / W
    assert np.allclose(q, 1 - np.exp(-lam))
    assert hit.all() and (q >= 1 - np.exp(-1 / W) - 1e-12).all()
    # the default is the Dalton density, which differs
    assert S.CHANCE_WINDOW is None
    hit1, q1, rel1 = S.peak_terms(p, tg)
    assert np.array_equal(hit, hit1) and np.allclose(rel, rel1) and not np.allclose(q, q1)
    sc, sc1 = S.formula_scores(counts, tg, window=W), S.formula_scores(counts, tg)
    assert sc[0, 0] == sc1[0, 0] and sc[0, 1] != sc1[0, 1]
    with pytest.raises(ValueError):
        S.match(p, tg.t, tg.tol, window=S.H / tg.tol.min())  # a window spanning a hydrogen step would wrap onto itself


def test_the_density_prior_is_one_term_per_formula():
    """log_ions and log_pairs are the formula's exactly; `prior` x log_ions comes off llr_hits and llr once, whatever the
    spectrum, and nothing else moves; the default PRIOR is 0 and changes nothing."""
    counts = parse_formula("C20H27N3O8S")
    p = S.pairs(counts)
    M = float(mass_of(counts[None, :])[0])
    rng = np.random.default_rng(5)
    ion = S.ions(p)
    mz = np.sort(rng.choice(ion[(ion > 80) & (ion < M - 20)], 20, replace=False)) + PROTON
    tg = targets_of(np.concatenate([mz, [150.5 + PROTON]]), rng.uniform(0.1, 1, 21), M)
    assert S.PRIOR == 0.0
    base = S.formula_scores(counts, tg)[0]
    assert base[4] == pytest.approx(np.log(len(ion))) and base[5] == pytest.approx(np.log(p.n))
    assert np.array_equal(base, S.formula_scores(counts, tg, prior=0.0)[0], equal_nan=True)
    for prior in (0.5, 1.0, 2.5):
        for window in (None, 5.0):
            sc = S.formula_scores(counts, tg, window=window, prior=prior)[0]
            ref = S.formula_scores(counts, tg, window=window)[0]
            assert sc[1] == pytest.approx(ref[1] - prior * ref[4], rel=0, abs=1e-12)
            assert sc[2] == pytest.approx(ref[2] - prior * ref[4], rel=0, abs=1e-12)
            assert sc[0] == ref[0] and sc[3] == ref[3] and sc[4] == ref[4] and sc[5] == ref[5]
    # a denser formula pays more: more ions, a larger term, the same spectrum
    dense = parse_formula("C17H25N3O5S2Cl2")
    both = S.formula_scores(np.stack([counts, dense]), tg, prior=1.0)
    plain = S.formula_scores(np.stack([counts, dense]), tg)
    assert both[1, 4] > both[0, 4] and (plain[1, 1] - both[1, 1]) > (plain[0, 1] - both[0, 1])
    # the empty case keeps NaN throughout
    assert np.isnan(S.formula_scores(counts, targets_of([], [], M), prior=1.0)).all()


def test_the_compiled_pass_gives_the_reference_scores(monkeypatch):
    """formula_scores runs the compiled pass, which visits a formula's pairs without storing or sorting them;
    reference_scores goes through pairs, match and molecule_scores. The two agree bit for bit: light and heavy formulas,
    halogen-rich ones, every carrier, several spectra, targets whose phase wraps, both chance terms and the prior."""
    assert S.COMPILED
    rng = np.random.default_rng(3)
    tables = [["C8H10N4O2", "C16H20N8O4", "C7H10N6O", "C9H6O4", "CH4", "C2H6"],
              ["C14H9Cl5", "C9H9I2NO3", "C14H17ClF8I5N5O2", "C2H2Cl2F6I3N2", "C5H3BrCl2F2IN29OP10"],
              ["C43H66N12O12S2", "C45H70N10O14S2", "C40H60N4O20P2S", "C30H40Cl2F3N5O12S2", "C27H44O", "C6H13O9P"]]
    compared = 0
    for names in tables:
        counts = np.stack([parse_formula(x) for x in names])
        M = float(mass_of(counts[:1])[0])
        specs = []
        for adduct in ("[M+H]+", "[M+Na]+", "[M-H]-"):
            carrier = PROTON if adduct != "[M-H]-" else -PROTON
            ion = S.ions(S.pairs(counts[0]))
            true = rng.choice(ion[ion < M - 5.0], 12, replace=False) + carrier  # ions of the first formula
            edge = np.round(rng.uniform(40.0, M - 5.0, 6) / S.H) * S.H + rng.uniform(-0.004, 0.004, 6)  # phases near 0 and H
            mz = np.concatenate([true, edge, rng.uniform(40.0, M - 5.0, 25)])
            specs.append((mz, rng.uniform(0.05, 1.0, len(mz)), precursor_mz(M, adduct), adduct))
        tg = SP.Targets(SP.spectra_of_specs(specs))
        assert tg.n_spectra == 3
        for window, prior in ((None, 0.0), (5.0, 0.0), (None, 0.3)):
            ref = S.reference_scores(counts, tg, 0.6, window, prior)
            assert np.isfinite(ref[:, :3]).all() and (ref[:, 0] > 0).any()
            assert np.array_equal(S.formula_scores(counts, tg, 0.6, window, prior), ref)
            compared += len(counts)
        for window in (None, 5.0):
            scan = S.Scan(tg, window)
            for row in counts:  # the three arrays themselves, and the two sizes
                best, n_band, n_win = S.match(S.pairs(row), tg.t, tg.tol, window=window)
                mine = scan.match(row)
                assert np.array_equal(mine[0], best) and np.array_equal(mine[1], n_band)
                assert (mine[2] is None and n_win is None) or np.array_equal(mine[2], n_win)
                p = S.pairs(row)
                assert mine[3] == int((p.hmax - p.hmin + 1).sum()) and mine[4] == p.n
    assert compared == 51
    # the cases without a score agree too: no usable spectrum, bad counts, the cap on hetero vectors and on pairs
    counts = np.stack([parse_formula(x) for x in tables[2]])
    assert np.isnan(S.formula_scores(counts, SP.Targets([]))).all()
    assert np.isnan(S.formula_scores(-counts[:1], tg)).all()
    vectors, n_pairs = 13 * 13 * 3, S.pairs(counts[0]).n  # the first formula's hetero vectors (N12, O12, S2) and pairs
    for cap in (vectors - 1, (vectors + n_pairs) // 2):  # the cap met by the vectors alone, then only by the pairs
        monkeypatch.setattr(S, "MAX_PAIRS", cap)
        ref = S.reference_scores(counts, tg)
        assert np.isnan(ref[0]).all() and np.isfinite(ref[:, :3]).all(axis=1).any()
        assert np.array_equal(S.formula_scores(counts, tg), ref, equal_nan=True)
    monkeypatch.undo()
    with pytest.raises(ValueError):
        S.formula_scores(counts, tg, window=S.H / tg.tol.min())  # a window spanning a hydrogen step, as match()


# ------------------------------------------------------------------------------------------- the scoring stage (scores/v1)

def stage_input(tmp_path):
    """A spectra file and the enumerator's output for it: quinine with three true fragments and a stray peak, rutin's
    [M+Na]+ with one, and a molecule whose only spectrum has no peaks (no usable spectrum)."""
    import pandas as pd
    from pipeline.formula import stage as FS
    quinine, rutin = parse_formula("C20H24N2O2"), parse_formula("C15H10O7")  # rutin's aglycone, quercetin: a small table
    mq, mr = float(mass_of(quinine[None, :])[0]), float(mass_of(rutin[None, :])[0])
    frags = [float(mass_of(parse_formula(x)[None, :])[0]) + PROTON for x in ("C10H9N", "C9H7N", "C11H13NO")]
    rows = [{"molecule_id": "q", "ms2_mzs": frags + [150.03], "ms2_normalized_intensities": [1.0, 0.5, 0.3, 0.2], "adduct": "[M+H]+",
             "precursor_mz": precursor_mz(mq, "[M+H]+")},
            {"molecule_id": "r", "ms2_mzs": [float(mass_of(parse_formula("C15H8O6")[None, :])[0]) + 22.989218], "ms2_normalized_intensities": [1.0],
             "adduct": "[M+Na]+", "precursor_mz": precursor_mz(mr, "[M+Na]+")},
            {"molecule_id": "z", "ms2_mzs": [], "ms2_normalized_intensities": [], "adduct": "[M+H]+", "precursor_mz": precursor_mz(mq, "[M+H]+")}]
    spectra = tmp_path / "spectra.parquet"
    pd.DataFrame(rows).to_parquet(spectra, index=False)
    FS.run(spectra, tmp_path / "formula", processes=1, log=lambda *a: None)
    return spectra, tmp_path / "formula"


def test_restricted_scores_are_the_full_scores_row_for_row(tmp_path, monkeypatch):
    """A formula's score depends only on the formula and the molecule's spectra: scored among a restricted set, in other
    chunks and on other processes, it is bit for bit the score it has among all the formulas."""
    import pyarrow.parquet as pq
    from pipeline.formula.stage import read_formulas
    from pipeline.formula_rank import stage as FR
    spectra, formulas = stage_input(tmp_path)
    full = FR.run(formulas, spectra, tmp_path / "full", processes=1, log=lambda *a: None)
    table = read_formulas(formulas, ["molecule_id", "formula_key"]).to_pandas()
    keys = np.unique(np.r_[table.formula_key.to_numpy()[::3], np.uint64(12345)])  # every third formula, and a key no molecule has
    np.save(tmp_path / "keys.npy", keys)
    monkeypatch.setattr(FR, "CHUNK", 7)
    part = FR.run(formulas, spectra, tmp_path / "part", restrict_to=tmp_path / "keys.npy", processes=2, log=lambda *a: None)
    a, b = FR.read_scores(tmp_path / "full").to_pandas(), FR.read_scores(tmp_path / "part").to_pandas()
    assert len(a) == len(table) and set(zip(b.molecule_id, b.formula_key)) == {(m, k) for m, k in zip(table.molecule_id, table.formula_key) if k in set(keys)}
    both = b.merge(a, on=["molecule_id", "formula_key"], suffixes=("", "_full"))
    assert len(both) == len(b) > 30
    for s in S.SCORES:
        assert np.array_equal(both[s].to_numpy(), both[f"{s}_full"].to_numpy(), equal_nan=True), s
    assert np.isfinite(both[both.molecule_id == "q"].llr).all() and both[both.molecule_id == "z"].llr.isna().all()
    assert full["counts"]["formulas_left_out_by_restriction"] == 0 and part["counts"]["formulas_left_out_by_restriction"] == len(a) - len(b)
    assert part["config"]["restricted"] and part["input"]["restrict_to_sha256"] == FR.sha256(tmp_path / "keys.npy") and not full["config"]["restricted"]
    m = pq.read_table(tmp_path / "part" / "molecules.parquet")
    assert m.schema.equals(FR.MOLECULE_SCHEMA)
    m = m.to_pandas().set_index("molecule_id")
    assert list(m.index) == ["q", "r", "z"] and m.n_spectra_usable.tolist() == [1, 1, 0]
    assert (m.n_scored == b.groupby("molecule_id").size().reindex(m.index, fill_value=0)).all() and m.loc["z", "n_unscored"] == m.loc["z", "n_scored"] > 0
    assert part["counts"]["molecules_without_usable_spectrum"] == 1 and part["counts"]["formulas_unscored_no_usable_spectrum"] == m.loc["z", "n_scored"]


def test_the_scores_contract(tmp_path):
    """scores.parquet: the schema, one row per scored formula, in ORDER (llr descending with NaN last, then the key);
    a restriction file that is not sorted distinct uint64 keys is refused."""
    import pyarrow.parquet as pq
    from pipeline.formula_rank import stage as FR
    spectra, formulas = stage_input(tmp_path)
    rec = FR.run(formulas, spectra, tmp_path / "out", processes=1, log=lambda *a: None)
    t = pq.read_table(tmp_path / "out" / "scores.parquet")
    assert t.schema.equals(FR.SCHEMA) and rec["contract"] == FR.CONTRACT == "scores/v1"
    d = t.to_pandas()
    for m, g in d.groupby("molecule_id", sort=False):
        llr = g.llr.to_numpy()
        fin = llr[np.isfinite(llr)]
        assert (np.diff(fin) <= 0).all() and not np.isfinite(llr[len(fin):]).any()  # descending, NaN last
        ties = g[np.isfinite(g.llr)].groupby("llr").formula_key.apply(lambda k: (k.to_numpy()[1:] > k.to_numpy()[:-1]).all())  # uint64, unsigned
        assert ties.all()
    assert list(d.molecule_id.drop_duplicates()) == sorted(set(d.molecule_id))
    assert rec["counts"]["formulas_scored"] == len(d) == rec["counts"]["formulas_in_table"]
    for bad in (np.array([3, 1, 2], np.uint64), np.array([1, 1], np.uint64), np.array([1.0, 2.0])):
        np.save(tmp_path / "bad.npy", bad)
        with pytest.raises(ValueError):
            FR.run(formulas, spectra, tmp_path / "bad", restrict_to=tmp_path / "bad.npy", processes=1, log=lambda *a: None)
    assert not (tmp_path / "bad" / "record.json").exists()  # a refused run leaves no record
