"""pipeline/isomer_rank/analogue.py held to the archive it was ported from (legacy-pipeline/predict/scorers/analogue.py,
imported here through conftest's sys.path), with exact equality (np.array_equal, dtypes and Python types included):

- the constants, and the monomer-adduct rule over every adduct of clean.adducts;
- the kernels on synthetic spectra: the modified cosine and entropy similarity (`_modified_cosine`, `modified_cosine`)
  on unshifted and shifted matches, ties among equal products, a precursor peak inside LOSS_MIN, a peak claimed by both
  the direct and the shifted matching, a shift within the tolerance, empty spectra, and 400 random pairs; the entropy
  weights; `_stable_top` against the full stable sort; the prefilter's entries and the counting sort by bin;
- the index, the search and the analogue list on a small synthetic library (30 spectra of 11 keys, both polarities,
  ten adducts, among them two dimers and a doubly charged ion that must be left out, an empty spectrum, one with every
  peak in the precursor region, the query molecule's own spectra and two of its isomers at its neutral mass, two
  homologues with identical spectra that tie, a molecule outside the phenols' mass window), and a query outside every
  window: built once as a pipeline reference file (`reference.build` on a tiny cleaned table, as test_isomer_rank.py's
  `tiny_reference` does) and once as the archive's Library and AnalogueIndex on the same table. The table is written in
  the reference file's order (key, adduct, observation key), so the two hold the same rows in the same order and must
  agree to the bit: the index arrays, every search result, the analogues in the same order with the same similarities,
  per query molecule with its own hidden spectra (by position, and from a hide file) and at three depths; `_search`
  itself at several EXACT_K cuts, through a tie at the cut. A hidden spectrum must vanish from the results;
- the fingerprints, popcount and Tanimoto against the archive's (and Tanimoto against RDKit's), and the structure table
  built from the tiny table (the first SMILES per key, a key with two SMILES, an unreadable SMILES, a missing key).

Not exact by construction, and so not tested here: on real data the archive's Library holds the table's rows in the
table's order and the reference file sorts them; the module docstring says which tie-breaks that can change.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import predict.scorers.analogue as A  # the archive: legacy-pipeline/ is on sys.path through conftest.py
from clean.adducts import ADDUCTS, precursor_mz
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank import analogue as N
from pipeline.isomer_rank import reference as REF
from predict.search import Library

QUIET = {"log": lambda *a: None}
CH2 = 14.01565


def same(x, y) -> None:
    """Exact equality of two results: arrays by value, dtype and shape; scalars by value and Python type."""
    if isinstance(x, (tuple, list)):
        assert isinstance(y, type(x)) and len(x) == len(y)
        for a, b in zip(x, y):
            same(a, b)
        return
    if isinstance(x, np.ndarray):
        assert isinstance(y, np.ndarray) and x.dtype == y.dtype and x.shape == y.shape, (x.dtype, y.dtype, x.shape, y.shape)
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), (x, y)
        return
    assert type(x) is type(y) and (x == y or (x != x and y != y)), (x, y)


# ---------------------------------------------------------------------------------------------------- the constants

def test_the_constants_and_the_adduct_rule_are_the_archives():
    for name in ("FP_RADIUS", "FP_BITS", "TOL_DA", "BIN_DA", "WINDOW_DA", "PREFILTER_PEAKS", "QUERY_PEAKS", "EXACT_K", "MIN_PREFILTER",
                 "LOSS_MIN", "MIN_MATCHED", "N_ANALOGUES", "ZERO_DA", "SIM", "N_FP_BYTES"):
        same(getattr(N, name), getattr(A, name))
    assert N.COMPILED and A.COMPILED
    names = list(ADDUCTS) + ["[M+X]+", ""]
    same(N.monomer_adducts(names), A._monomer_adducts(names))
    ok, sign, _ = N.monomer_adducts(["[M+H]+", "[M-H]-", "[2M+H]+", "[M+2H]2+", "[M+X]+"])
    assert ok.tolist() == [True, True, False, False, False] and sign.tolist()[:2] == [1, -1]


# ------------------------------------------------------------------------------------------------------ the kernels

def pair_cases() -> dict:
    p = 300.0
    mz = np.array([65.0386, 77.0386, 103.0542, 117.0335, 150.0, 210.5])
    it = np.array([0.6, 1.0, 0.5, 0.4, 0.3, 0.2])
    e = np.zeros(0)
    cases = {
        "identical": (mz, it, p, mz, it, p),
        "shifted by CH2": (mz, it, p, mz + CH2, it, p + CH2),
        "half shifted": (mz, it, p, np.r_[mz[:3], mz[3:] + CH2], it, p + CH2),
        "negative shift": (mz, it, p, mz[:4] - 30.0 + 100.0, it[:4], p - 30.0),
        "ties among equal products": (np.array([100.0, 100.004, 140.0]), np.array([1.0, 1.0, 1.0]), p, np.array([100.002, 140.003]),
                                      np.array([1.0, 1.0]), p),
        # q 114.01565 meets r 100.0 through the shift and q 100.0 meets it directly: r 100.0 is used once
        "a peak claimed by both matchings": (np.array([100.0, 114.01565, 130.0]), np.array([1.0, 0.8, 0.5]), p, np.array([100.0, 116.0]),
                                             np.array([0.9, 0.4]), p - CH2),
        "precursor peak inside LOSS_MIN": (np.r_[mz, p - 10.0, p], np.r_[it, 2.0, 5.0], p, np.r_[mz, p], np.r_[it, 3.0], p),
        "shift within the tolerance": (mz, it, p, mz + 0.005, it, p + 0.005),
        "empty query": (e, e, p, mz, it, p),
        "empty reference": (mz, it, p, e, e, p),
        "everything in the precursor region": (np.array([p - 5.0, p]), np.array([1.0, 1.0]), p, mz, it, p),
        "nothing matches": (mz, it, p, mz + 3.3, it, p + 1.0),
        "a single peak each": (np.array([77.0386]), np.array([1.0]), p, np.array([77.04]), np.array([0.5]), p + 50.0),
    }
    rng = np.random.default_rng(11)
    for n in range(400):
        base = np.sort(rng.uniform(50, 400, 30))
        na, nb = rng.integers(1, 25, 2)
        shift = [0.0, CH2, -CH2, 2 * CH2, rng.uniform(-150, 150), 0.004][n % 6]
        qp = float(rng.uniform(420, 600))
        am = np.sort(rng.choice(base, na, replace=False) + rng.normal(0, 0.003, na))
        pick = rng.choice(base, nb, replace=False)
        moved = rng.random(nb) < 0.5
        bm = np.sort(pick + np.where(moved, shift, 0.0) + rng.normal(0, 0.003, nb))
        if n % 5 == 0:  # a cluster of close peaks: one-to-one matching matters
            am = np.sort(np.r_[am, am[:3] + 0.004])
        ai = rng.choice([0.1, 0.25, 0.5, 1.0], len(am)) if n % 3 == 0 else rng.uniform(0.001, 1, len(am))  # ties
        bi = rng.choice([0.1, 0.25, 0.5, 1.0], len(bm)) if n % 3 == 0 else rng.uniform(0.001, 1, len(bm))
        cases[f"random {n}"] = (am, ai, qp, bm[bm > 0], bi[bm > 0], qp - shift)
    return cases


def test_the_modified_cosine_is_the_archives():
    cases = pair_cases()
    for name, args in cases.items():
        got, want = N.modified_cosine(*args), A.modified_cosine(*args)
        same(got, want)
    # what the cases must give
    assert N.modified_cosine(*cases["identical"]) == pytest.approx((1.0, 1.0, 6))
    assert N.modified_cosine(*cases["shifted by CH2"]) == pytest.approx((1.0, 1.0, 6))
    assert N.modified_cosine(*cases["half shifted"])[2] == 6
    assert N.modified_cosine(*cases["precursor peak inside LOSS_MIN"]) == pytest.approx((1.0, 1.0, 6))
    assert N.modified_cosine(*cases["a peak claimed by both matchings"])[2] == 1
    assert N.modified_cosine(*cases["shift within the tolerance"])[2] == 6  # direct matches only, within TOL_DA
    for name in ("empty query", "empty reference", "everything in the precursor region", "nothing matches"):
        assert N.modified_cosine(*cases[name]) == (0.0, 0.0, 0)
    n_matched = [N.modified_cosine(*a)[2] for k, a in cases.items() if k.startswith("random")]
    assert sum(m > 0 for m in n_matched) > 300


def test_the_raw_kernel_and_the_entropy_weights_are_the_archives():
    for name, (qm, qi, qp, rm, ri, rp) in pair_cases().items():
        if len(qm) == 0 or len(rm) == 0:
            continue
        for v in (qi, ri):
            same(N._entropy_weights(np.asarray(v, float)), A._entropy_weights(np.asarray(v, float)))
        qw, rw = np.sqrt(qi), np.sqrt(ri)
        qw, rw = qw / np.sqrt(qw @ qw), rw / np.sqrt(rw @ rw)
        n = 2 * len(qm) * len(rm)

        def scratch():
            return np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.float64), np.zeros(len(qm), np.bool_), np.zeros(len(rm), np.bool_)

        args = (qm, qw, float(qp), A._entropy_weights(qi), rm, rw, float(rp), A._entropy_weights(ri), A.TOL_DA)
        same(N._modified_cosine(*args, *scratch()), A._modified_cosine(*args, *scratch()))
    # entropy above 3 (no reweighting) and below it; one peak
    flat, steep = np.full(40, 0.5), np.array([1.0, 0.01, 0.02, 0.5])
    for v in (flat, steep, np.array([0.3])):
        same(N._entropy_weights(v), A._entropy_weights(v))
    assert np.allclose(N._entropy_weights(flat), 1 / 40) and N._entropy_weights(steep).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("n,k", [(0, 0), (1, 0), (1, 1), (37, 9), (37, 37), (37, 50), (20000, 10000)])
@pytest.mark.parametrize("kind", ["random", "ties", "flat", "sorted", "reverse"])
def test_stable_top_is_the_archives(n, k, kind):
    rng = np.random.default_rng(321)
    v = rng.random(n).astype(np.float32)
    if kind == "ties":
        v = rng.integers(0, 7, n).astype(np.float32)
    elif kind == "flat":
        v[:] = 0.0
        v[::2] = -0.0
    elif kind in ("sorted", "reverse"):
        v = np.sort(v)[::(-1 if kind == "reverse" else 1)]
    same(N._stable_top(v, k), A._stable_top(v, k))
    np.testing.assert_array_equal(N._stable_top(v, k), np.argsort(-v, kind="mergesort")[:k])


def flat_library(rng, n_rows: int):
    """Random spectra as flat arrays (offsets, m/z ascending, intensities) with precursors: some with more than
    PREFILTER_PEAKS peaks below the cut, some empty, some with every peak in the precursor region, tied intensities."""
    mzs, its, prec = [], [], []
    for r in range(n_rows):
        p = float(rng.uniform(150, 900))
        k = int(rng.choice([0, 1, 5, 20, 45, 80]))
        mz = np.sort(rng.uniform(40, p + 2, k))
        if r % 7 == 3:
            mz = np.sort(rng.uniform(p - 16, p + 1, 4))
        it = rng.choice([0.05, 0.2, 0.5, 1.0], len(mz)) if r % 2 else rng.uniform(0.001, 1, len(mz))
        mzs.append(mz)
        its.append(it)
        prec.append(p)
    off = np.r_[0, np.cumsum([len(v) for v in mzs])].astype(np.int64)
    return off, np.concatenate(mzs), np.concatenate(its), np.array(prec)


def test_the_prefilter_entries_and_the_bins_are_the_archives():
    rng = np.random.default_rng(5)
    off, fm, fi, precursor = flat_library(rng, 120)
    rows = rng.permutation(120)[:90].astype(np.int64)
    prec = precursor[rows].astype(np.float64)
    got = N._prefilter_entries(rows, prec, off, fm, fi, N.PREFILTER_PEAKS, N.BIN_DA, N.LOSS_MIN)
    want = A._prefilter_entries(rows, prec, off, fm, fi, A.PREFILTER_PEAKS, A.BIN_DA, A.LOSS_MIN)
    same(got, want)
    pos, fb, nb, w = got
    assert len(pos) > 0 and np.bincount(pos).max() == N.PREFILTER_PEAKS
    n_bins = int(max(fb.max(), nb.max())) + 2
    fb2 = fb.copy()
    fb2[::5] = -1  # entries without a bin are dropped
    for bins in (fb, nb, fb2):
        same(N._by_bin(bins, pos, w, n_bins), A._by_bin(bins, pos, w, n_bins))


# --------------------------------------------------------------------------------------------- the synthetic library

SMILES = {
    "query": "CCCCc1ccc(O)cc1",        # 4-butylphenol, C10H14O: the first query molecule; its own spectra are in the library
    "iso_ortho": "CCCCc1ccccc1O",      # 2-butylphenol: an isomer, at the query's neutral mass
    "iso_tert": "CC(C)(C)c1ccc(O)cc1",  # 4-tert-butylphenol: another
    "pentyl": "CCCCCc1ccc(O)cc1",      # +CH2: the second query molecule
    "twin_a": "CCCCCc1cccc(O)c1",      # +CH2; its spectrum is twin_b's: a tie on similarity and shift
    "twin_b": "CCCC(C)c1ccc(O)cc1",
    "hexyl": "CCCCCCc1ccc(O)cc1",      # +2 CH2
    "propyl": "CCCc1ccc(O)cc1",        # -CH2
    "glutamic": "NC(CCC(=O)O)C(=O)O",  # unrelated peaks: the third query molecule
    "alanine_l": "C[C@H](N)C(=O)O",    # two SMILES under one key (the stereo is not in the key)
    "alanine_d": "C[C@@H](N)C(=O)O",
    "heavy": "CCCCCCCCCCCCCCCCCCCCCCCC(=O)O",  # 368 Da: outside the phenols' 200 Da window
}
PHENOLS = {"query", "iso_ortho", "iso_tert", "pentyl", "twin_a", "twin_b", "hexyl", "propyl"}
LIBRARY = [  # (molecule, adduct, kind)
    ("query", "[M+H]+", "plain"), ("query", "[M+H]+", "plain"), ("query", "[M+Na]+", "plain"), ("query", "[M-H]-", "plain"),
    ("query", "[M+Cl]-", "plain"), ("query", "[2M+H]+", "plain"), ("query", "[M+2H]2+", "plain"),
    ("iso_ortho", "[M+H]+", "plain"), ("iso_ortho", "[M-H]-", "plain"),
    ("iso_tert", "[M+H]+", "plain"), ("iso_tert", "[M+NH4]+", "plain"),
    ("pentyl", "[M+H]+", "plain"), ("pentyl", "[M+H]+", "noisy"), ("pentyl", "[M-H]-", "plain"), ("pentyl", "[2M-H]-", "plain"),
    ("twin_a", "[M+H]+", "twin"), ("twin_b", "[M+H]+", "twin"),
    ("hexyl", "[M+H]+", "noisy"), ("hexyl", "[M-H]-", "plain"), ("hexyl", "[M+Na]+", "plain"), ("hexyl", "[M-H2O+H]+", "precursor only"),
    ("propyl", "[M+H]+", "plain"), ("propyl", "[M-H]-", "plain"), ("propyl", "[M+K]+", "empty"),
    ("glutamic", "[M+H]+", "plain"), ("glutamic", "[M-H]-", "plain"),
    ("alanine_l", "[M+H]+", "plain"), ("alanine_d", "[M+H]+", "plain"),
    ("heavy", "[M+H]+", "plain"), ("heavy", "[M-H]-", "plain"),
]


def mass(name: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(SMILES[name]))


def spectrum(rng, name: str, adduct: str, kind: str) -> tuple[float, list, list]:
    """(precursor m/z, m/z ascending, intensities) of a synthetic spectrum: for the phenols, fragments of the core
    (unshifted), fragments that keep the chain (shifted by the molecule's mass difference from the query) and a water
    loss (shifted with the precursor); the precursor peak, which the analogue measure must ignore; noise peaks with
    tied intensities."""
    prec = precursor_mz(mass(name), adduct)
    if kind == "empty":
        return prec, [], []
    if kind == "precursor only":
        return prec, [prec - 5.0, prec - 1.003, prec], [0.4, 0.2, 1.0]
    d = mass(name) - mass("query")
    if name in PHENOLS:
        if ADDUCTS[adduct][0] > 0:
            core, chain = [65.0386, 77.0386, 79.0542, 91.0542, 95.0491, 107.0491], [57.0699, 105.0699, 119.0855, 121.0648]
        else:
            core, chain = [65.0029, 92.0257, 93.0335, 106.0419], [91.0553, 105.0335, 117.0335, 131.0491]
        frag = core + [m + d for m in chain] + [prec - 18.0106]
        pattern = [0.6, 1.0, 0.35, 0.8, 0.25, 0.9, 0.3, 0.5, 0.7, 0.45, 0.2, 0.15, 0.4, 0.55, 0.65][:len(frag)]
    elif name == "glutamic":
        frag = [56.0495, 84.0444, 102.0550, 130.0499] if ADDUCTS[adduct][0] > 0 else [58.0055, 84.0455, 102.0561, 128.0353]
        pattern = [0.5, 1.0, 0.6, 0.3]
    elif name.startswith("alanine"):
        frag, pattern = [44.0495, 62.0600], [1.0, 0.2]
    else:
        frag = list(np.sort(rng.uniform(60, prec - 30, 8)))
        pattern = list(rng.uniform(0.1, 1, 8))
    if kind == "twin":
        rng = np.random.default_rng(99)  # the same draws for both twins
    mz = np.array(frag) + (0.0 if kind == "twin" else rng.uniform(-0.003, 0.003, len(frag)))
    it = np.round(np.array(pattern) * rng.uniform(0.7, 1.0, len(frag)), 2)
    n_noise = 60 if kind == "noisy" else int(rng.integers(0, 4))
    noise = rng.uniform(50, prec - 17.5, n_noise)
    mz = np.r_[mz, noise, prec]
    it = np.r_[it, rng.choice([0.05, 0.1, 0.15], n_noise), 0.9]
    o = np.argsort(mz, kind="stable")
    return prec, mz[o].tolist(), np.maximum(it[o], 0.01).tolist()


def obs(i: int) -> str:
    return f"{i:020d}"


def library_rows() -> list[dict]:
    rng = np.random.default_rng(2026)
    rows = []
    for i, (name, adduct, kind) in enumerate(LIBRARY):
        prec, mz, it = spectrum(rng, name, adduct, kind)
        rows.append({"molecule_key": competition_key(SMILES[name]), "normalized_smiles": SMILES[name], "adduct": adduct, "observation_key": obs(i),
                     "precursor_mz": prec, "ms2_mzs": mz, "ms2_normalized_intensities": it, "name": name})
    # the reference file's order, so that the archive's Library (the table's order) holds the same rows in the same order
    return sorted(rows, key=lambda r: (r["molecule_key"], r["adduct"], r["observation_key"]))


QUERIES = [  # (molecule_id, molecule, adduct, kind)
    ("m-query", "query", "[M+H]+", "noisy"), ("m-query", "query", "[M-H]-", "plain"), ("m-query", "query", "[M+Na]+", "plain"),
    ("m-query", "query", "[2M+H]+", "plain"), ("m-query", "query", "[M+2H]2+", "plain"), ("m-query", "query", "[M+H]+", "precursor only"),
    ("m-pentyl", "pentyl", "[M+H]+", "plain"), ("m-pentyl", "pentyl", "[M-H]-", "plain"),
    ("m-glutamic", "glutamic", "[M-H]-", "plain"),
    ("m-dimer-only", "query", "[2M+H]+", "plain"),
    ("m-heavy", "heavy", "[M+H]+", "plain"),
]


def query_table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    recs = []
    for i, (mid, name, adduct, kind) in enumerate(QUERIES):
        prec, mz, it = spectrum(rng, name, adduct, kind)
        recs.append({"molecule_id": mid, "spectrum_id": f"s{i}", "ms2_mzs": mz, "ms2_normalized_intensities": it, "adduct": adduct,
                     "ionization_mode": "positive" if ADDUCTS[adduct][0] > 0 else "negative", "precursor_mz": prec})
    # a molecule of 2,000 Da: no reference spectrum within WINDOW_DA
    recs.append({"molecule_id": "m-far", "spectrum_id": "s-far", "ms2_mzs": [100.0, 200.0, 300.0, 400.0, 500.0], "ms2_normalized_intensities": [1.0] * 5,
                 "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 2001.0})
    return pd.DataFrame(recs)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The synthetic library as a cleaned table, its pipeline reference file and index, and the archive's Library and
    index over the same table; the query spectra; a hide file."""
    d = tmp_path_factory.mktemp("analogue")
    rows = library_rows()
    table = d / "table.parquet"
    pd.DataFrame(rows).drop(columns=["name"]).to_parquet(table, index=False)
    REF.build(table, d / "reference", key_check=0, processes=1, **QUIET)
    ref = REF.Reference(d / "reference")
    lib = Library(table, cache=False)
    assert [k.decode() for k in np.asarray(ref.spectrum_observation_key)] == list(lib.observation_key)  # the same order
    idx = N.AnalogueIndex(ref, **QUIET)
    aidx = A.AnalogueIndex(lib, **QUIET)
    names = np.array([r["name"] for r in rows])
    pos = {n: np.flatnonzero(names == n) for n in SMILES}
    hide = pd.DataFrame({"molecule_id": ["m-query"] * len(pos["query"]) + ["m-pentyl", "m-pentyl", "m-other"],
                         "observation_key": [rows[i]["observation_key"] for i in pos["query"]] + [rows[pos["pentyl"][0]]["observation_key"], "x" * 20, obs(0)]})
    hide.to_parquet(d / "hide.parquet", index=False)
    return {"dir": d, "table": table, "rows": rows, "ref": ref, "lib": lib, "idx": idx, "aidx": aidx, "pos": pos, "queries": query_table(),
            "hide": d / "hide.parquet"}


def archive_scorer(tiny, hidden=None):
    """The archive's search and analogue list over its own index, with the hidden spectra masked out."""
    sc = A.AnalogueScorer()
    sc.index = tiny["aidx"]
    mask = np.ones(tiny["lib"].n, bool)
    if hidden is not None:
        mask[hidden] = False
    sc.vis = sc.index.visible(mask)
    return sc


def test_the_index_is_the_archives(tiny):
    idx, aidx = tiny["idx"], tiny["aidx"]
    assert set(idx.pol) == set(aidx.pol) == {1, -1}
    for s in (1, -1):
        p, q = idx.pol[s], aidx.pol[s]
        for name in ("rows", "mass", "prec", "f", "nl", "n_bins", "entries"):
            same(getattr(p, name), getattr(q, name))
    same(idx.mol_code, aidx.mol_code)
    assert list(idx.mol_keys) == list(aidx.mol_keys)
    # the dimers, the doubly charged ion and the empty spectrum are left out
    rows = tiny["rows"]
    out = [i for i, r in enumerate(rows) if r["adduct"] in ("[2M+H]+", "[2M-H]-", "[M+2H]2+") or not r["ms2_mzs"]]
    assert len(out) == 4 and (idx.sign_of[out] == 0).all() and (idx.where[out] == -1).all()
    usable = len(rows) - 4
    assert len(idx.pol[1].rows) + len(idx.pol[-1].rows) == usable
    assert all(rows[i]["adduct"].endswith("-") for i in idx.pol[-1].rows) and all(rows[i]["adduct"].endswith("+") for i in idx.pol[1].rows)
    # the precursor-only spectrum is indexed with no prefilter entry
    po = [i for i, r in enumerate(rows) if r["name"] == "hexyl" and r["adduct"] == "[M-H2O+H]+"][0]
    assert idx.where[po] >= 0 and idx.where[po] not in idx.pol[1].f[1]


def test_the_query_spectra_are_the_archives(tiny):
    q = tiny["queries"]
    for mid, g in q.groupby("molecule_id", sort=False):
        same(N.query_spectra(g), A.query_spectra(g))
    got = N.molecule_spectra(q)
    assert list(got) == ["m-query", "m-pentyl", "m-glutamic", "m-dimer-only", "m-heavy", "m-far"]
    assert len(got["m-query"]) == 3 and got["m-dimer-only"] == [] and len(got["m-query"][0][0]) > N.QUERY_PEAKS
    assert N.query_spectra(pd.DataFrame()) == [] and N.query_spectra(None) == []
    for mz, it, prec, m, sign in got["m-query"]:
        assert (mz < prec - N.LOSS_MIN).all()
    # the prefilter's query side
    for specs in got.values():
        for mz, it, prec, _, _ in specs:
            same(N.query_bins(mz, it, prec), A.query_bins(mz, it, prec))


HIDDEN_CASES = ("none", "own", "file")


def hidden_of(tiny, case: str) -> dict:
    if case == "none":
        return {}
    if case == "own":  # each query molecule's own reference spectra, by position
        own = {"m-query": "query", "m-pentyl": "pentyl", "m-glutamic": "glutamic", "m-heavy": "heavy"}
        return {m: tiny["pos"][n] for m, n in own.items()}
    hidden, info = N.read_hide(tiny["hide"], tiny["ref"], list(N.molecule_spectra(tiny["queries"])))
    return hidden


@pytest.mark.slow
@pytest.mark.parametrize("case", HIDDEN_CASES)
def test_the_search_and_the_analogues_are_the_archives(tiny, case):
    idx = tiny["idx"]
    hidden = hidden_of(tiny, case)
    q = tiny["queries"]
    n_found = {}
    for mid, g in q.groupby("molecule_id", sort=False):
        sc = archive_scorer(tiny, hidden.get(mid))
        specs = N.query_spectra(g)
        vis = idx.visible(hidden.get(mid))
        got = [idx.search(s, vis) for s in specs]
        want = [sc.search(s) for s in A.query_spectra(g)]
        same(got, want)
        for depth in (None, 1, 3):
            a = idx.analogues(got, depth)
            assert list(a.as_dict().items()) == list(sc.analogues(want, depth).items())
            # every field is the selected spectrum's
            allr = [np.concatenate(v) for v in zip(*got)] if got else None
            for k in range(len(a)):
                j = np.flatnonzero((allr[0] == a.spectrum[k]) & (allr[2] == a.ent[k]))[0]
                assert a.matched[k] == allr[3][j] >= N.MIN_MATCHED and a.cos[k] == allr[1][j] and a.shift[k] == allr[4][j]
                assert idx.mol_code[a.spectrum[k]] == a.key_index[k] and a.key[k] == idx.mol_keys[a.key_index[k]]
            same(a.zero, np.abs(a.shift) <= N.ZERO_DA)
            assert a.key_index.dtype == a.spectrum.dtype == a.matched.dtype == np.int64 and a.sim.dtype == a.shift.dtype == np.float64
        n_found[mid] = len(idx.analogues(got))
        # a hidden spectrum never comes back
        if mid in hidden:
            for r in got:
                assert not np.isin(r[0], hidden[mid]).any()
    # no usable spectrum; peaks that match nothing (the query's random peaks are not its reference's); an empty window
    assert n_found["m-dimer-only"] == n_found["m-heavy"] == n_found["m-far"] == 0
    assert n_found["m-query"] >= 5 and n_found["m-pentyl"] >= 5


def test_what_the_analogues_say(tiny):
    """The query molecule's own spectra come back as zero-shift analogues unless hidden; its isomers stay; the twins
    tie and fall to the key order; hiding one of pentyl's two [M+H]+ spectra leaves pentyl through the other."""
    idx, pos, ref = tiny["idx"], tiny["pos"], tiny["ref"]
    spectra = N.molecule_spectra(tiny["queries"])
    key = {n: competition_key(s) for n, s in SMILES.items()}
    seen = idx.find(spectra)
    a = seen["m-query"]
    assert a.zero[0] and a.sim[0] > 0.9 and set(a.key[a.zero]) == {key["query"], key["iso_ortho"], key["iso_tert"]}
    assert np.isclose(a.shift[list(a.key).index(key["hexyl"])], -2 * CH2, atol=1e-6) and key["glutamic"] not in set(a.key)
    tw = [list(a.key).index(key["twin_a"]), list(a.key).index(key["twin_b"])]
    assert a.sim[tw[0]] == a.sim[tw[1]] and abs(a.shift[tw[0]]) == abs(a.shift[tw[1]])
    assert (tw[0] < tw[1]) == (key["twin_a"] < key["twin_b"])  # the tie falls to the key position
    assert np.isclose(a.shift[tw[0]], -CH2, atol=1e-6)
    hidden, info = N.read_hide(tiny["hide"], ref, list(spectra))
    assert info == {"path": str(tiny["hide"]), "rows": len(pos["query"]) + 3, "rows_kept": len(pos["query"]) + 2, "molecules": 2,
                    "observation_keys_not_in_the_reference": 1, "spectra_hidden": len(pos["query"]) + 1}
    same(hidden["m-query"], pos["query"].astype(np.int64))
    hid = idx.find(spectra, hidden)
    assert key["query"] not in set(hid["m-query"].key)
    assert not np.isin(hid["m-query"].spectrum, pos["query"]).any()
    assert {key["iso_ortho"], key["iso_tert"]} <= set(hid["m-query"].key[hid["m-query"].zero])
    p = hid["m-pentyl"]
    assert key["pentyl"] in set(p.key) and p.spectrum[list(p.key).index(key["pentyl"])] != pos["pentyl"][0]
    # the others are unchanged by another molecule's hide
    assert seen["m-glutamic"].as_dict() == hid["m-glutamic"].as_dict()
    # threads give the same lists
    for processes in (2, 3):
        par = idx.find(spectra, hidden, processes=processes)
        assert all(list(par[m].as_dict().items()) == list(hid[m].as_dict().items()) for m in spectra)
        same(par["m-query"].spectrum, hid["m-query"].spectrum)
    # by polarity (analogue_term's modes `mean`): the pooled lists as find gives them, and each polarity's list from that
    # polarity's query spectra alone, every analogue spectrum of that polarity
    byp = idx.find(spectra, hidden, processes=2, by_polarity=True)
    for m in spectra:
        pooled, parts = byp[m]
        assert list(pooled.as_dict().items()) == list(hid[m].as_dict().items()) and set(parts) == {1, -1}
        for p_, x in parts.items():
            assert (idx.sign_of[x.spectrum] == p_).all()
            alone = idx.find({m: [s for s in spectra[m] if s[4] == p_]}, hidden)[m]
            assert list(x.as_dict().items()) == list(alone.as_dict().items())
    with pytest.raises(ValueError):
        idx.analogues([], 0)
    with pytest.raises(ValueError):
        idx.visible(np.array([ref.n]))
    assert len(idx.analogues([])) == 0 and idx.visible(np.zeros(0, np.int64)) is idx.visible(None)


def test_the_search_kernel_at_every_cut_is_the_archives(tiny):
    """_search itself with a small EXACT_K, through the twins' tie at the cut, with and without the prefilter's bins."""
    idx, aidx, lib = tiny["idx"], tiny["aidx"], tiny["lib"]
    spectra = N.molecule_spectra(tiny["queries"])
    for spec in spectra["m-query"] + spectra["m-pentyl"]:
        mz, it, prec, ms, sign = spec
        p, q = idx.pol[sign], aidx.pol[sign]
        lo, hi = p.window(ms)
        assert (lo, hi) == q.window(ms)
        fb, fw, nb, nw = N.query_bins(mz, it, prec)
        fb_ok, nb_ok = (fb >= 0) & (fb < p.n_bins - 1), (nb >= 0) & (nb < p.n_bins - 1)
        e = np.zeros(0, np.int64)
        bins = {"bins": (fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32)),
                "no bins": (e, e.astype(np.float32), e, e.astype(np.float32))}
        hidden = tiny["pos"]["query"][:1]
        vis, avis = idx.visible(hidden), archive_scorer(tiny, hidden).vis
        for b, min_pre in ((bins["bins"], A.MIN_PREFILTER), (bins["bins"], -1.0), (bins["no bins"], -1.0)):
            for k in (0, 1, 2, 3, 5, 8, hi - lo):
                got = N._search(mz, it, prec, *b, lo, hi, vis[sign], *p.f, *p.nl, p.rows, p.prec, idx.off, idx.fm, idx.fi, k, min_pre, N.TOL_DA, N.LOSS_MIN)
                want = A._search(mz, it, prec, *b, lo, hi, avis[sign], *q.f, *q.nl, q.rows, q.prec, lib.off, lib.fm, lib.fi, k, min_pre, A.TOL_DA,
                                 A.LOSS_MIN)
                same(got, want)
    # the twins tie in the prefilter: the first cut that admits one of them admits the earlier in the index's order only
    mz, it, prec, ms, sign = spectra["m-pentyl"][0]
    p, q = idx.pol[sign], aidx.pol[sign]
    lo, hi = p.window(ms)
    fb, fw, nb, nw = N.query_bins(mz, it, prec)
    fb_ok, nb_ok = (fb >= 0) & (fb < p.n_bins - 1), (nb >= 0) & (nb < p.n_bins - 1)
    b = (fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32))
    twins = sorted(int(idx.where[i]) for i, r in enumerate(tiny["rows"]) if r["name"] in ("twin_a", "twin_b"))  # positions in the index
    assert len(twins) == 2 and lo <= twins[0] < twins[1] < hi
    for k in range(1, hi - lo + 1):
        got = N._search(mz, it, prec, *b, lo, hi, idx.visible()[sign], *p.f, *p.nl, p.rows, p.prec, idx.off, idx.fm, idx.fi, k, A.MIN_PREFILTER,
                        N.TOL_DA, N.LOSS_MIN)
        if np.isin(twins, got[0]).any():
            break
    assert twins[0] in got[0] and twins[1] not in got[0] and len(got[0]) == k
    same(got, A._search(mz, it, prec, *b, lo, hi, aidx.visible(None)[sign], *q.f, *q.nl, q.rows, q.prec, lib.off, lib.fm, lib.fi, k, A.MIN_PREFILTER,
                        A.TOL_DA, A.LOSS_MIN))
    nxt = N._search(mz, it, prec, *b, lo, hi, idx.visible()[sign], *p.f, *p.nl, p.rows, p.prec, idx.off, idx.fm, idx.fi, k + 1, A.MIN_PREFILTER,
                    N.TOL_DA, N.LOSS_MIN)
    assert np.isin(twins, nxt[0]).all()


# ------------------------------------------------------------------------------------------------------ the structures

FP_SMILES = list(SMILES.values()) + ["", "not a smiles", "C1CC", "[Na+].[Cl-]", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "c1ccccc1[N+](=O)[O-]",
                                     "[2H]C([2H])([2H])O", "CC(=O)Oc1ccccc1C(=O)O"]


def test_the_fingerprints_and_tanimoto_are_the_archives(monkeypatch):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    fps = []
    for s in FP_SMILES:
        got, want = N.fingerprint(s), A.fingerprint(s)
        if want is None:
            assert got is None
            continue
        same(got, want)
        fps.append(got)
    assert N.fingerprint("not a smiles") is None and N.fingerprint("") is None and len(fps) == len(FP_SMILES) - 3
    F = np.stack(fps)
    same(N.popcount(F), A.popcount(F))
    same(N.tanimoto(F, F), A.tanimoto(F, F))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ok = [s for s in FP_SMILES if A.fingerprint(s) is not None]
    rd = np.array([[DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(a)), gen.GetFingerprint(Chem.MolFromSmiles(b))) for b in ok] for a in ok])
    assert np.allclose(N.tanimoto(F, F), rd, rtol=0, atol=1e-15)
    rng = np.random.default_rng(17)
    for shape in [(0, 7), (8, 0), (1, 1), (60, 40)]:
        for strided in (False, True):
            a = rng.integers(0, 256, (shape[0], N.N_FP_BYTES * 2), dtype=np.uint8)
            b = rng.integers(0, 256, (shape[1], N.N_FP_BYTES * 2), dtype=np.uint8)
            a, b = (x[:, ::2] if strided else x[:, :N.N_FP_BYTES].copy() for x in (a, b))
            a[:1], b[:1] = 0, 0
            same(N.tanimoto(a, b), A.tanimoto(a, b))
            monkeypatch.setattr(N, "COMPILED", False)
            same(N.tanimoto(a, b), A.tanimoto(a, b))
            monkeypatch.setattr(N, "COMPILED", True)


def test_the_structure_table(tiny, tmp_path):
    rows, ref = tiny["rows"], tiny["ref"]
    out = tmp_path / "structures.parquet"
    rec = N.build_structures(tiny["table"], ref, out, processes=1, **QUIET)
    t = pq.read_table(out).to_pandas()
    keys = [k.decode() for k in ref.keys]
    assert t.molecule_key.tolist() == keys  # every key, sorted as the reference file
    first = {}
    for r in rows:  # the table's order
        first.setdefault(r["molecule_key"], r["normalized_smiles"])
    assert t.smiles.tolist() == [first[k] for k in keys]
    for k, s, fp in zip(t.molecule_key, t.smiles, t.fp):
        same(np.frombuffer(fp, np.uint8), A.fingerprint(s))
    ala = competition_key(SMILES["alanine_l"])
    assert t.set_index("molecule_key").distinct_smiles[ala] == 2 and (t.distinct_smiles == 1).sum() == len(t) - 1
    c = rec["counts"]
    assert c["reference_keys"] == c["written"] == len(keys) == 11 and c["unreadable"] == 0 and c["keys_with_more_than_one_distinct_smiles"] == 1
    assert rec["inputs"]["reference_built_from_this_library"] and json.loads(out.with_suffix(".json").read_text()) == rec
    st = N.Structures(out)
    fp, found = st.of([keys[2], "NOSUCHKEYXXXXX", keys[0]])
    assert found.tolist() == [True, False, True] and not fp[1].any()
    same(fp[0], A.fingerprint(t.smiles[2]))
    # the same table read by the archive's reader
    pq.write_table(pa.table({"molecule_key": t.molecule_key.tolist(), "fp": pa.array(t.fp.tolist(), pa.binary(N.N_FP_BYTES))}), tmp_path / "a.parquet")
    same(N.Structures(tmp_path / "a.parquet").fp, A.Structures(tmp_path / "a.parquet").fp)
    # a key whose first SMILES RDKit cannot read is left out; a table without one of the reference's keys is refused
    glu = competition_key(SMILES["glutamic"])
    bad = pd.concat([pd.DataFrame([{"molecule_key": glu, "normalized_smiles": "C1CC("}]), pd.read_parquet(tiny["table"], columns=["molecule_key", "normalized_smiles"])])
    bad.to_parquet(tmp_path / "bad.parquet", index=False)
    rec2 = N.build_structures(tmp_path / "bad.parquet", ref, tmp_path / "s2.parquet", processes=1, **QUIET)
    assert rec2["counts"]["unreadable"] == 1 and rec2["counts"]["written"] == 10 and rec2["unreadable_examples"][0]["molecule_key"] == glu
    assert not rec2["inputs"]["reference_built_from_this_library"] and glu not in set(pq.read_table(tmp_path / "s2.parquet").column("molecule_key").to_pylist())
    bad[bad.molecule_key != glu].to_parquet(tmp_path / "missing.parquet", index=False)
    with pytest.raises(RuntimeError, match="no SMILES"):
        N.build_structures(tmp_path / "missing.parquet", ref, tmp_path / "s3.parquet", processes=1, **QUIET)
