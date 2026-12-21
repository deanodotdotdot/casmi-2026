"""The formula-level score (predict/formula.py) and the formula order of a merge variant (predict/merge.py step 6c;
results/rankers/formula/README.md): the composition read from the SMILES string against RDKit's, the hydrogens from
the exact mass, the space's bounds, the scores (pure, adduct-aware, independent of the rows' order), the order's z by
rows and by formulas, the side with the order (weight 0 is S4's order exactly, the fill untouched, the detail kept),
the serving path (predict.run) and the table path (benchmark/rerank_features.py's provenance rows) giving one order,
and phase 1's offline re-sort (rankers/formula/phase1.py) reproducing the side's order at every weight."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import NA, PROTON, precursor_mz
from predict import formula as F
from predict import merge as M
from predict import run as predict_run
from predict.submission import read_submission
from tests.test_merge_method import FakeScorer, write_library

PARAMS = M.load_params()
GLYCOSIDE = "OC[C@H]1O[C@@H](Oc2cc(O)c3c(c2)oc(cc3=O)-c2ccc(O)cc2)[C@H](O)[C@@H](O)[C@@H]1O"  # C21H20O10
S_CHAIN = "C=C=C=C=C=C=C=C=C=C=C=CCCCCCCCCCCOOOOOSS"  # C22H24O5S2, 2.0 ppm above the glycoside
S_CHAIN2 = "C=C=C=C=C=C=C=C=C=C=C=CCCCCCCCCCCSSOOOOO"  # the same formula


def fmass(f: dict) -> float:
    return sum(F.MASS[e] * n for e, n in f.items())


M_G = fmass({"C": 21, "H": 20, "O": 10})
M_S = fmass({"C": 22, "H": 24, "O": 5, "S": 2})
ONLY_S = fmass({"C": 2, "H": 4, "S": 1})  # C2H5S+: no subformula of the glycoside's formula is within 5 mDa of it
BOTH = fmass({"C": 15, "H": 10, "O": 5})  # the aglycone, a subformula of both (most fragments of one near-isobaric formula
# map onto subformulae of the other through the swaps that make the precursors isobaric: O4 for S2 and O for CH4)


def peaks_h():
    return np.array([ONLY_S + PROTON, BOTH + PROTON]), np.array([100.0, 60.0])


def test_composition_matches_rdkit():
    from predict.adjust import composition as rd
    smiles = [GLYCOSIDE, S_CHAIN, "c1ccc2[nH]ccc2c1", "C[N+](C)(C)CC(=O)[O-]", "[13CH3]C(=O)O", "[2H]C([2H])([2H])Cl", "Brc1ccc(Cl)cc1I",
              "O=S(=O)(O)c1ccccc1", "[Na+].[Cl-]", "c1ccsc1", "[se]1cccc1", "C[Si](C)(C)O", "OB(O)c1ccccc1", "FC(F)(F)C(=O)O", "[H][H]",
              "c1cc[o+]cc1", "N#N", "P(=O)(O)(O)OC"]
    for s in smiles:
        assert F.composition(s) == rd(s), s
    assert F.composition("") is None and F.composition(None) is None and F.composition("[]") is None


def test_hydrogens_and_formula():
    assert F.hydrogens("C21O10", M_G) == 20 and F.hydrogens("C22O5S2", M_S) == 24
    assert F.hydrogens("C21O10", M_G * (1 + 5e-6)) == 20  # 5 ppm do not move a hydrogen
    assert F.hydrogens("C21Hg1", 400.0) is None and F.hydrogens("C21O10", float("nan")) is None
    assert F.formula_string("C21O10", 20) == "C21O10H20"


def test_space_bounds():
    ions = F._build_space("C2O3", 2)  # heavy sub-vectors C0..2 x O0..3 (not empty), the ratio rule O <= 3 C + 4, H to the RDBE bound + 1
    assert ions is not None and np.all(np.diff(ions) >= 0)
    # C1 O1 (CO): RDBE bound 2 + 2 = 4 hydrogens, min(2, 4) + 1 = 3 -> masses with 0..3 H
    co = 12.0 + F.MASS["O"]
    for h in range(4):
        assert np.isclose(ions, co + h * F.H).any()
    assert not np.isclose(ions, co + 4 * F.H).any()
    # a carbon-free fragment with two nitrogens is outside the ratio rule (N <= 4 C + 1)
    assert not np.isclose(F._build_space("C1N2", 4), 2 * F.MASS["N"] + 2 * F.H).any()
    assert F._build_space("C1Hg1", 2) is None  # an element outside the table


def test_scores_pure_adduct_aware_and_order_invariant():
    mz, it = peaks_h()
    sp_h = F.spectra_of_specs([(mz, it, precursor_mz(M_G, "[M+H]+"), "[M+H]+")])
    sc = F.formula_scores([("C21O10", 20), ("C22O5S2", 24)], sp_h)
    assert sc[1, 0] == pytest.approx(1.0) and sc[0, 0] < 0.6  # the sulfur formula explains both peaks, the glycoside's only the aglycone
    assert sc[1, 2] > sc[0, 2]  # and its likelihood ratio is higher
    again = F.formula_scores([("C21O10", 20), ("C22O5S2", 24)], sp_h)
    assert np.array_equal(sc, again, equal_nan=True)  # pure: the cache changes nothing
    # adduct-aware: glucose's fragments carrying Na+ are explained under [M+Na]+ (the carrier kept on the fragment), and
    # not when the same peaks are read as protonated ions
    glc = fmass({"C": 6, "H": 12, "O": 6})
    mz_na = np.array([fmass({"C": 6, "H": 10, "O": 5}), fmass({"C": 5, "H": 8, "O": 4})]) + NA
    sp_na = F.spectra_of_specs([(mz_na, it, precursor_mz(glc, "[M+Na]+"), "[M+Na]+")])
    sp_wrong = F.spectra_of_specs([(mz_na, it, precursor_mz(glc, "[M+Na]+"), "[M+H]+")])
    assert F.formula_scores([("C6O6", 12)], sp_na)[0, 0] == pytest.approx(1.0)
    assert F.formula_scores([("C6O6", 12)], sp_wrong)[0, 0] == 0.0
    # a dimer or a doubly charged adduct is not used (frag2's rule): no usable spectrum, NaN
    assert np.isnan(F.formula_scores([("C21O10", 20)], F.spectra_of_specs([(mz, it, 865.2, "[2M+H]+")]))).all()
    # the window's evidence does not depend on the rows' order
    comps = ["C21O10", "C22O5S2", "C22O5S2", None, "C21O10"]
    masses = np.array([M_G, M_S, M_S, M_G, M_G + 1e-5])
    a = F.window_table(comps, masses, sp_h, "llr")
    p = np.array([3, 0, 4, 2, 1])
    b = F.window_table([comps[i] for i in p], masses[p], sp_h, "llr")
    for k in ("row_scores", "rank", "gap", "group"):
        assert np.array_equal(a[k][p], b[k], equal_nan=True), k
    assert a["n_close"] == b["n_close"] and a["formulas"] == b["formulas"]
    assert np.isnan(a["row_scores"][3]).all() and a["group"][0] == 2 and a["rank"][0] == 2 and a["rank"][1] == 1
    for by in F.BY:
        assert np.allclose(F.order_term(a["row_scores"][:, 2], a["index"], by)[p], F.order_term(b["row_scores"][:, 2], b["index"], by))


def test_order_term_by_rows_and_formulas():
    v = np.array([1.0, 1.0, 1.0, 0.0, np.nan])
    idx = np.array([0, 0, 0, 1, -1])
    rows = F.order_term(v, idx, "rows")
    assert rows[4] == 0.0 and rows[:4] == pytest.approx(M.standardise(v[:4]))
    forms = F.order_term(v, idx, "formulas")
    assert forms[:3] == pytest.approx([np.sqrt(0.5)] * 3) and forms[3] == pytest.approx(-np.sqrt(0.5)) and forms[4] == 0.0
    with pytest.raises(ValueError):
        F.order_term(v, idx, "molecules")
    assert M.formula_spec({"weight": 0.5}) == ("formula", 0.5, "llr", "rows")
    with pytest.raises(ValueError):
        M.formula_spec({"weight": 0.5, "score": "cosine"})
    with pytest.raises(ValueError):
        M.formula_spec({"weight": 0.5, "extra": 1})


# ------------------------------------------------------------------------------------------------------- the side

ROWS = [("KEY_G", GLYCOSIDE, M_G, "A"), ("KEY_S", S_CHAIN, M_S, "A"), ("KEY_T", S_CHAIN2, M_S, "B"),
        ("KEY_F", "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCO", M_G * (1 + 8e-6), "B")]  # F: tier B, 8 ppm away: only in the 10 ppm fill
COS = {"[M+H]+": {"KEY_G": 0.95, "KEY_S": 0.5, "KEY_T": 0.55, "KEY_F": 0.99}}


class Scorer(FakeScorer):
    def __init__(self):
        super().__init__(ROWS, COS)
        self.pool.mass = self.mass
        self.pool.index = {k: i for i, k in enumerate(self.pool.keys)}


def write_pool(path):
    df = pd.DataFrame(ROWS, columns=["molecule_key", "smiles", "exact_mass", "tier"])
    df["pmid_count"] = np.zeros(len(df), np.int32)
    df["patent_count"] = np.zeros(len(df), np.int32)
    df["n_taxa"] = np.zeros(len(df), np.int32)
    df.sort_values("exact_mass").to_parquet(path, index=False)


def counts():
    keys = [r[0] for r in ROWS]
    return M.PoolCounts(keys, [0] * len(keys), [0] * len(keys), [0] * len(keys))


def query(scorer):
    mz, it = peaks_h()
    s = {"mz": mz, "it": it, "precursor": precursor_mz(M_G, "[M+H]+"), "adduct": "[M+H]+", "instrument": "timsTOF", "energies": [20.0]}
    return M.molecule_query("m", [s], scorer.embed([s]), PARAMS)


def side_of(tmp_path, block, detail=True, params=PARAMS):
    p = M.with_formula_order(params, "merge_prior", block)
    side = M.MergeRanker.for_variant(Scorer(), p, "merge_prior", tmp_path / "pool.parquet", pool_counts=counts(), keep=10 ** 6, detail=detail,
                                     fill_below=10 ** 6)
    return side, p


def test_side_with_the_formula_order(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    scorer = Scorer()
    q = query(scorer)
    assert q.spectra is not None and len(q.spectra) == 1
    plain, _ = side_of(tmp_path, None)
    plain.prepare([q])
    zero, p0 = side_of(tmp_path, {"weight": 0.0, "score": "llr"})
    zero.prepare([q])
    assert zero.spec == M.side_spec(M.variant_config("merge_prior", p0)) and zero.spec[3] == ("formula", 0.0, "llr", "rows")
    assert list(zero.window["m"].keys) == list(plain.window["m"].keys) and np.array_equal(zero.window["m"].scores, plain.window["m"].scores)
    assert list(plain.window["m"].keys) == ["KEY_G", "KEY_S", "KEY_T"]  # S4: the ranker prefers the glycoside
    fd = zero.window["m"].detail["formula"]
    k = list(zero.window["m"].keys)
    assert fd["scores"][k.index("KEY_S"), 0] == pytest.approx(1.0) and fd["group"][k.index("KEY_S")] == 2 and fd["n_formulas"] == 2
    two, p2 = side_of(tmp_path, {"weight": 2.0, "score": "llr"})
    two.prepare([q])
    assert list(two.window["m"].keys) == ["KEY_S", "KEY_T", "KEY_G"]  # the sulfur formula explains the peaks
    # the fill window keeps S4's order and the list keeps the fill after the window
    assert list(two.fill["m"].keys) == list(plain.fill["m"].keys)
    assert two.keys("merge_prior", "m", {}) == ["KEY_S", "KEY_T", "KEY_G", "KEY_F"]
    with pytest.raises(ValueError):  # a variant's list only from the side it needs: merge_rerank has no formula order here
        two.keys("merge_rerank", "m", {})
    by_f, _ = side_of(tmp_path, {"weight": 2.0, "score": "llr", "by": "formulas"})
    by_f.prepare([q])
    assert list(by_f.window["m"].keys)[0] == "KEY_S"
    no_detail, _ = side_of(tmp_path, {"weight": 2.0, "score": "llr"}, detail=False)  # the order does not need the detail
    no_detail.prepare([q])
    assert list(no_detail.window["m"].keys) == list(two.window["m"].keys) and no_detail.window["m"].detail is None


def test_resample_side_passes_the_formula_order(tmp_path):
    from rankers.regroup import ResampleRanker
    write_pool(tmp_path / "pool.parquet")
    scorer = Scorer()
    q = query(scorer)
    p = M.with_formula_order(PARAMS, "merge_prior", {"weight": 2.0, "score": "llr"})
    s = ResampleRanker.for_variant(scorer, p, "merge_prior", tmp_path / "pool.parquet", pool_counts=counts(), keep=10 ** 6, detail=True, fill_below=10 ** 6,
                                   accepted={})
    s.prepare([q])
    assert list(s.window["m"].keys) == ["KEY_S", "KEY_T", "KEY_G"] and "formula" in s.window["m"].detail


def test_serving_and_table_paths_agree(tmp_path):
    """predict.run (serving) with a variant carrying the block, and the table path (with_formula_order, the provenance rows of
    benchmark/rerank_features.py --positions-only), give one order; phase 1's offline re-sort of the weight-0 table gives it too."""
    import json
    from benchmark.rerank_features import provenance_rows, whole_limit
    from predict.rerank import top_keys
    from rankers.formula import phase1
    write_pool(tmp_path / "pool.parquet")
    write_library(tmp_path / "lib.parquet")
    mz, it = peaks_h()
    raw = pa.table({"molecule_id": ["m"], "spectrum_id": ["s1"], "adduct": ["[M+H]+"], "precursor_mz": [precursor_mz(M_G, "[M+H]+")],
                    "ms2_mzs": [list(mz)], "ms2_normalized_intensities": [list(it / it.max())], "instrument_type": ["timsTOF"], "collision_energy_ev": [[20.0]]})
    pq.write_table(raw, tmp_path / "q.parquet")
    block = {"weight": 2.0, "score": "llr"}
    params = M.with_formula_order(PARAMS, "merge_prior", block)
    (tmp_path / "params.json").write_text(json.dumps(params))
    predict_run.predict(tmp_path / "q.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", "merge_prior", tmp_path / "out.csv", cleaned=True,
                        log=lambda s: None, scorer=Scorer(), merge_params=tmp_path / "params.json", pool_counts=None)
    served = read_submission(tmp_path / "out.csv").set_index("molecule_id").loc["m", "smiles"].split(";")
    smiles_of = {r[0]: r[1] for r in ROWS}
    # the table path, at the block's weight and at weight 0
    sc = Scorer()
    spec = {"mz": mz, "it": it / it.max(), "precursor": precursor_mz(M_G, "[M+H]+"), "adduct": "[M+H]+", "instrument": "timsTOF", "energies": [20.0]}
    q = M.molecule_query("m", [spec], sc.embed([spec]), PARAMS)
    tabs = {}
    for w in (2.0, 0.0):
        side, p = side_of(tmp_path, {**block, "weight": w})
        side.prepare([q])
        tops = {"m": top_keys(side, "m", {}, frozenset(), "merge_prior", whole_limit(side, "m", {}))}
        tabs[w] = pd.DataFrame(provenance_rows(side, tops, {"m": {}}, "class2", None))
    assert [smiles_of[k] for k in tabs[2.0].sort_values("position")["candidate_key"]] == served
    assert {"order_score", "hit_mean", "formula_llr", "formula_id"} <= set(tabs[0.0].columns)
    d = tabs[0.0].assign(is_answer=False)
    z = phase1.z_terms(d, "llr", "rows")
    pos = phase1.reorder(d, 2.0, z, PARAMS["cutoff"])
    assert list(d["candidate_key"].to_numpy()[np.argsort(pos)]) == list(tabs[2.0].sort_values("position")["candidate_key"])
    assert (phase1.reorder(d, 0.0, z, PARAMS["cutoff"]) == d["position"].to_numpy()).all()


def test_phase1_reorder_keeps_promoted_hits_and_the_rest():
    d = pd.DataFrame({"molecule_id": ["a"] * 6, "candidate_key": ["H", "W1", "W2", "W3", "X", "F"], "position": [1, 2, 3, 4, 5, 6],
                      "source": ["window", "window", "window", "window", "hit", "fill"], "order_score": [0.1, 3.0, 2.0, 1.0, np.nan, 0.5],
                      "hit_mean": [0.9, np.nan, np.nan, 0.4, 0.4, np.nan]})
    from rankers.formula import phase1
    z = np.array([0.0, -1.0, 0.0, 2.0, 0.0, 0.0])
    pos = phase1.reorder(d, 1.0, z, 0.7)
    # H is a promoted hit (first); W1..W3 re-sorted by 3-1, 2+0, 1+2 = 2, 2, 3 (ties by key); X and F keep their places
    assert dict(zip(d["candidate_key"], pos)) == {"H": 1, "W3": 2, "W1": 3, "W2": 4, "X": 5, "F": 6}


def test_harness_scorer_matches_the_side_and_ignores_the_keys_order(tmp_path):
    """predict/scorers/formula.py: the contract's shape and names, NaN where nothing exists, the same formula scores as the
    side's step 6c for the same molecule, and no dependence on the order of the keys."""
    from predict.rerank import FEATURES
    from predict.scorers import Context, MoleculeInput, check_output, load
    s = load("formula")
    assert not set(s.columns) & set(FEATURES)  # the trees' matrix needs distinct names
    mz, it = peaks_h()
    rows = pd.DataFrame({"molecule_id": ["m"], "spectrum_id": ["s1"], "ms2_mzs": [mz], "ms2_normalized_intensities": [it],
                         "precursor_mz": [precursor_mz(M_G, "[M+H]+")], "adduct": ["[M+H]+"]})
    keys = ["KEY_G", "KEY_S", "KEY_T", "KEY_X"]
    smiles = [GLYCOSIDE, S_CHAIN, S_CHAIN2, "not a [SMILES"]
    out = check_output(s, [MoleculeInput("m", rows, keys, smiles)], s.score([MoleculeInput("m", rows, keys, smiles)], Context("benchmark")))["m"]
    col = {c: i for i, c in enumerate(s.columns)}
    assert np.isnan(out[3]).all()  # the unreadable SMILES
    assert out[1, col["formula_explained"]] == pytest.approx(1.0) and out[1, col["formula_llr_rank"]] == 1 and out[0, col["formula_llr_rank"]] == 2
    assert out[1, col["formula_group_n"]] == 2 and out[0, col["formula_group_n"]] == 1 and out[0, col["formula_n_close"]] >= 1
    assert out[1, col["formula_llr_gap"]] == pytest.approx(out[1, col["formula_llr"]] - out[0, col["formula_llr"]])
    p = [2, 0, 3, 1]
    out_p = s.score([MoleculeInput("m", rows, [keys[i] for i in p], [smiles[i] for i in p])], Context("benchmark"))["m"]
    assert np.array_equal(out[p], out_p, equal_nan=True)
    # the side's step-6c evidence of the same rows (the pool's masses give the same hydrogens as the consensus mass)
    write_pool(tmp_path / "pool.parquet")
    side, _ = side_of(tmp_path, {"weight": 0.0, "score": "llr"})
    side.prepare([query(Scorer())])
    w = side.window["m"]
    fd = w.detail["formula"]
    for j, k in enumerate(w.keys):
        assert np.allclose(fd["scores"][j], out[keys.index(k), 0:3], equal_nan=True), k
    with pytest.raises(ValueError):  # the contract's shape check
        check_output(s, [MoleculeInput("m", rows, keys, smiles)], {"m": np.zeros((2, len(s.columns)))})
    empty = s.score([MoleculeInput("e", pd.DataFrame(), ["KEY_G"], [GLYCOSIDE])], Context("benchmark"))["e"]
    assert np.isnan(empty[0, :8]).all() and empty[0, col["formula_group_n"]] != empty[0, col["formula_group_n"]]  # no spectrum, no mass


def test_phase1_oracle_and_unguarded_best():
    from rankers.formula import phase1
    d = pd.DataFrame({"molecule_id": ["a"] * 5, "candidate_key": ["H", "W1", "W2", "W3", "W4"], "position": [1, 2, 3, 4, 5],
                      "source": ["window"] * 5, "order_score": [0.1, 3.0, 2.0, 1.0, 0.5], "hit_mean": [0.9, np.nan, np.nan, np.nan, np.nan],
                      "formula_id": [0, 1, 0, 1, 0], "is_answer": [False, False, False, False, True]})
    # the answer W4 (formula 0) at 5: promoted H stays first, W2 (formula 0) above it; W1 and W3 (formula 1) go below
    assert phase1.oracle_positions(d, 0.7)["a"] == 3
    an = phase1.anatomy(d, ["a"], 0.7, n=4)
    assert an["answers_below_n"] == 1 and an["oracle"]["4"]["molecules"] == 1 and an["s4"]["4"]["molecules"] == 0
    assert an["below_n_share_of_rows_above_with_the_answers_formula"]["median"] == pytest.approx(2 / 4)
    rows = [{"order": "llr|rows|0.1", "score": "llr", "by": "rows", "weight": 0.1, "regrouped_300": 0.8, "regrouped_100": 0.6},
            {"order": "llr|rows|0.05", "score": "llr", "by": "rows", "weight": 0.05, "regrouped_300": 0.8, "regrouped_100": 0.6},
            {"order": "explained|rows|1", "score": "explained", "by": "rows", "weight": 1.0, "regrouped_300": 0.8, "regrouped_100": 0.7}]
    assert phase1.unguarded_best(rows)["order"] == "explained|rows|1"
