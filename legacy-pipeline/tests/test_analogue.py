"""The analogue scorer (predict/scorers/analogue.py): the modified cosine and its shift, the prefilter against the exact
search over every row, the Tanimoto, and the scorer's columns on a small library (visibility, order invariance, NaN)."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import predict.scorers.analogue as A
from clean.adducts import precursor_mz
from predict import scorers as S
from predict.search import Library, cosine_exact

SMILES = {"QRY": "CCCCc1ccccc1O", "ANA": "CCCCCc1ccccc1O", "ANB": "CCCCCCc1ccccc1O", "FAR": "NC(CCC(=O)O)C(=O)O", "OTHER": "CC(C)(C)OC(N)=O"}
CH2 = 14.01565


def mass(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles))


def peaks(prec: float, shift: float = 0.0) -> tuple[list, list]:
    """Two fragments that keep the core (unshifted), two that keep the varying part (shifted), a water loss (shifted with
    the precursor) and the precursor peak, which the analogue measure must ignore. No two of them coincide under a shift
    of one or two CH2."""
    mz = [65.0386, 77.0386, 103.0542 + shift, 117.0335 + shift, prec - 18.0106, prec]
    it = [0.6, 1.0, 0.5, 0.4, 0.3, 0.9]
    return mz, it


def write_library(path, hide_obs=()) -> None:
    rows = []
    for key, n_rows in (("ANA", 2), ("ANB", 1), ("FAR", 1)):
        m = mass(SMILES[key])
        p = precursor_mz(m, "[M+H]+")
        for i in range(n_rows):
            if key == "FAR":
                mz, it = [56.0495, 84.0444, 102.0550], [1.0, 0.8, 0.3]
            else:
                mz, it = peaks(p, shift=m - mass(SMILES["QRY"]))
                it = [v * (1.0 - 0.1 * i) for v in it]
            rows.append({"molecule_key": key, "adduct": "[M+H]+", "precursor_mz": p, "ms2_mzs": mz, "ms2_normalized_intensities": it,
                         "observation_key": f"{key}{i}"})
    rows.append({"molecule_key": "DIMER", "adduct": "[2M+H]+", "precursor_mz": 2 * mass(SMILES["QRY"]) + 1.007276,
                 "ms2_mzs": [77.0386, 107.0491], "ms2_normalized_intensities": [1.0, 1.0], "observation_key": "D0"})
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_structures(path) -> None:
    keys = sorted(SMILES)
    pq.write_table(pa.table({"molecule_key": keys, "fp": pa.array([A.fingerprint(SMILES[k]).tobytes() for k in keys], pa.binary(A.N_FP_BYTES))}), path)


@pytest.fixture()
def library(tmp_path, monkeypatch):
    write_library(tmp_path / "lib.parquet")
    write_structures(tmp_path / A.STRUCTURES)
    monkeypatch.setattr(A, "LOCAL_STRUCTURES", tmp_path / A.STRUCTURES)
    return Library(tmp_path / "lib.parquet")


def query_rows() -> pd.DataFrame:
    p = precursor_mz(mass(SMILES["QRY"]), "[M+H]+")
    mz, it = peaks(p)
    return pd.DataFrame({"molecule_id": ["q"], "adduct": ["[M+H]+"], "precursor_mz": [p], "ms2_mzs": [mz], "ms2_normalized_intensities": [it],
                         "ionization_mode": ["positive"]})


def test_modified_cosine_and_shift():
    p = 200.0
    mz, it = np.array([65.0386, 77.0386, 103.0542, 117.0335]), np.array([0.6, 1.0, 0.5, 0.4])
    assert A.modified_cosine(mz, it, p, mz, it, p) == pytest.approx((1.0, 1.0, 4))
    shifted = mz + CH2  # every fragment keeps the modified part: only the shifted matching finds them
    c, e, m = A.modified_cosine(mz, it, p, shifted, it, p + CH2)
    assert c == pytest.approx(1.0) and e == pytest.approx(1.0) and m == 4
    assert cosine_exact(mz, it, shifted, it) == 0.0
    # peaks within LOSS_MIN of the precursor are ignored: a big precursor peak changes nothing
    c2 = A.modified_cosine(np.r_[mz, p], np.r_[it, 5.0], p, mz, it, p)
    assert c2 == pytest.approx((1.0, 1.0, 4))
    # a partial match: two of four fragments
    c3, e3, m3 = A.modified_cosine(mz, it, p, mz[:2], it[:2], p + 30.0)
    w = np.sqrt(it) / np.linalg.norm(np.sqrt(it))
    assert m3 == 2 and c3 == pytest.approx((w[:2] @ w[:2]) / np.linalg.norm(w[:2]))
    assert 0 < e3 < 1


@pytest.mark.parametrize("n,k", [(0, 0), (1, 0), (1, 1), (37, 9), (37, 37), (37, 50), (20000, 10000)])
@pytest.mark.parametrize("kind", ["random", "ties", "flat", "sorted", "reverse"])
def test_stable_top_exact_order(n, k, kind):
    rng = np.random.default_rng(321)
    v = rng.random(n).astype(np.float32)
    if kind == "ties":
        v = rng.integers(0, 7, n).astype(np.float32)
    elif kind == "flat":
        v[:] = 0.0
        v[::2] = -0.0
    elif kind in ("sorted", "reverse"):
        v = np.sort(v)[::(-1 if kind == "reverse" else 1)]
    expected = np.argsort(-v, kind="mergesort")[:k]
    np.testing.assert_array_equal(A._stable_top(v, k), expected)
    if hasattr(A._stable_top, "py_func"):
        np.testing.assert_array_equal(A._stable_top.py_func(v, k), expected)


def test_search_top_cutoff_matches_full_sort(library):
    """Exercise the actual search with a truncation, including a hidden row and tied reference scores."""
    sc = A.AnalogueScorer()
    sc.prepare(S.Context("benchmark", library=library, visible=np.array([True, True, False, True, True]), key="hidden", log=lambda s: None))
    mz, it, prec, mass_, sign = A.query_spectra(query_rows())[0]
    pol = sc.index.pol[sign]
    lo, hi = pol.window(mass_)
    # With empty bins and a negative threshold all visible rows tie, forcing the cutoff to retain the earliest.
    e = np.zeros(0, np.int64)
    args = (mz, it, prec, e, e.astype(np.float32), e, e.astype(np.float32), lo, hi, sc.vis[sign],
            *pol.f, *pol.nl, pol.rows, pol.prec, library.off, library.fm, library.fi)
    all_rows = A._search(*args, hi - lo, -1.0, A.TOL_DA, A.LOSS_MIN)
    for k in (0, 1, 2):
        actual = A._search(*args, k, -1.0, A.TOL_DA, A.LOSS_MIN)
        for x, y in zip(actual, all_rows):
            np.testing.assert_array_equal(x, y[:k])


def test_tanimoto_matches_rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ks = sorted(SMILES)
    fps = np.stack([A.fingerprint(SMILES[k]) for k in ks])
    T = A.tanimoto(fps, fps)
    ref = [[DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(SMILES[a])), gen.GetFingerprint(Chem.MolFromSmiles(SMILES[b])))
            for b in ks] for a in ks]
    assert np.allclose(T, ref) and np.allclose(np.diag(T), 1.0)
    assert A.fingerprint("not a smiles") is None


@pytest.mark.parametrize("shape", [(0, 7), (8, 0), (1, 1), (300, 100)])
@pytest.mark.parametrize("strided", [False, True])
def test_tanimoto_exactly_matches_broadcast_reference(shape, strided, monkeypatch):
    """The faster integer counting must preserve every float64 similarity, including empty fingerprints."""
    rng = np.random.default_rng(17)
    a = rng.integers(0, 256, (shape[0], A.N_FP_BYTES * 2), dtype=np.uint8)
    b = rng.integers(0, 256, (shape[1], A.N_FP_BYTES * 2), dtype=np.uint8)
    a, b = (x[:, ::2] if strided else x[:, :A.N_FP_BYTES].copy() for x in (a, b))
    a[:1], b[:1] = 0, 0
    inter = A.popcount(a[:, None, :] & b[None, :, :])
    union = A.popcount(a)[:, None] + A.popcount(b)[None, :] - inter
    expected = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    np.testing.assert_array_equal(A.tanimoto(a, b), expected)
    monkeypatch.setattr(A, "COMPILED", False)
    np.testing.assert_array_equal(A.tanimoto(a, b), expected)


def test_worker_budget_preserves_all_columns(library, monkeypatch):
    """Searches have independent scratch buffers; using the requested workers must not change order or values."""
    sc = A.AnalogueScorer()
    molecules = [S.MoleculeInput(f"q{i}", query_rows(), list(SMILES), list(SMILES.values())) for i in range(16)]
    ctx = S.Context("benchmark", library=library, visible=None, log=lambda s: None, key="all", processes=1)
    expected = sc.score(molecules, ctx)
    workers = []
    executor = A.ThreadPoolExecutor

    def record_executor(n):
        workers.append(n)
        return executor(n)

    monkeypatch.setattr(A, "ThreadPoolExecutor", record_executor)
    for budget in (4, 12, 20):
        ctx.processes = budget
        actual = sc.score(molecules, ctx)
        for m in molecules:
            np.testing.assert_array_equal(actual[m.molecule_id], expected[m.molecule_id])
    assert workers == [4, 12, 20]  # the requested budget, uncapped


def test_prefilter_finds_what_brute_force_finds(library):
    sc = A.AnalogueScorer()
    sc.prepare(S.Context("benchmark", library=library, visible=None, log=lambda s: None, key="all"))
    assert len(sc.index.pol[1].rows) == 4 and len(sc.index.pol[-1].rows) == 0  # the dimer row is left out
    spec = A.query_spectra(query_rows())[0]
    assert len(spec[0]) == 5  # the precursor peak (within LOSS_MIN of the precursor m/z) is cut
    rows, cos, ent, m, dm = sc.search(spec)
    mz, it, prec, ms, sign = spec
    pol = sc.index.pol[sign]
    lo, hi = pol.window(ms)
    e = np.zeros(0, np.int64)
    pos, bc, be, bm = A._search(mz, it, prec, e, e.astype(np.float32), e, e.astype(np.float32), lo, hi, sc.vis[sign], *pol.f, *pol.nl, pol.rows,
                                pol.prec, library.off, library.fm, library.fi, hi - lo, -1.0, A.TOL_DA, A.LOSS_MIN)
    brute = dict(zip(pol.rows[pos], bc))
    assert {r: c for r, c in zip(rows, cos)} == pytest.approx({r: c for r, c in brute.items() if c > 0})
    for r, c in zip(rows, cos):  # the kernel agrees with the reference measure
        rm, ri = library.peaks(r)
        assert c == pytest.approx(A.modified_cosine(mz, it, prec, rm, ri, library.precursor[r])[0])


def test_scorer_columns(library):
    sc = A.AnalogueScorer()
    col = {c: i for i, c in enumerate(A.COLUMNS)}
    keys = ["QRY", "OTHER", "FAR"]
    m = S.MoleculeInput("q", query_rows(), keys, [SMILES[k] for k in keys])
    ctx = S.Context("benchmark", library=library, visible=None, log=lambda s: None, key="all", processes=2)
    X = S.check_output(sc, [m], sc.score([m], ctx))["q"]
    assert X[0, col["analogue_ap"]] > X[1, col["analogue_ap"]] and X[0, col["analogue_rank"]] == 1
    assert X[0, col["analogue_top_sim"]] == pytest.approx(1.0) and X[0, col["analogue_n"]] == 2  # ANA and ANB; FAR shares no peak
    assert X[0, col["analogue_gap"]] > 0 and X[1, col["analogue_gap"]] < 0
    assert np.isnan(X[0, col["analogue_zero"]])  # no analogue at the query's own mass
    # the order of the keys does not matter
    perm = [2, 0, 1]
    m2 = S.MoleculeInput("q", query_rows(), [keys[i] for i in perm], [SMILES[keys[i]] for i in perm])
    X2 = sc.score([m2], ctx)["q"]
    assert np.allclose(X2, X[perm], equal_nan=True)
    # hiding ANA's rows leaves ANB; hiding both leaves no analogue: NaN except the counts
    hide_a = np.array([k != "ANA" for k in library.molecule_key])
    Xa = sc.score([m], S.Context("benchmark", library=library, visible=hide_a, log=lambda s: None, key="no ANA"))["q"]
    assert Xa[0, col["analogue_n"]] == 1 and Xa[0, col["analogue_ap"]] < X[0, col["analogue_ap"]]
    hide = np.array([k not in ("ANA", "ANB") for k in library.molecule_key])
    Xn = sc.score([m], S.Context("benchmark", library=library, visible=hide, log=lambda s: None, key="none"))["q"]
    assert (Xn[:, col["analogue_n"]] == 0).all() and (Xn[:, col["analogue_n50"]] == 0).all()
    assert np.isnan(np.delete(Xn, [col["analogue_n"], col["analogue_n50"]], axis=1)).all()
    # a molecule without spectra, and a candidate RDKit cannot read
    e = S.MoleculeInput("e", pd.DataFrame(), ["QRY", "BAD"], [SMILES["QRY"], "not a smiles"])
    Xe = sc.score([e, m], ctx)
    assert (Xe["e"][:, col["analogue_n"]] == 0).all()
    mb = S.MoleculeInput("q", query_rows(), ["QRY", "BAD"], [SMILES["QRY"], "not a smiles"])
    Xb = sc.score([mb], ctx)["q"]
    assert not np.isnan(Xb[0, col["analogue_ap"]]) and np.isnan(Xb[1, col["analogue_ap"]]) and np.isnan(Xb[0, col["analogue_rank"]])


def test_zero_shift_analogue(library):
    """With the query molecule's own reference visible, it is a zero-shift analogue of Tanimoto 1 to the right candidate."""
    sc = A.AnalogueScorer()
    col = {c: i for i, c in enumerate(A.COLUMNS)}
    m = S.MoleculeInput("q", query_rows(), ["ANA", "QRY"], [SMILES["ANA"], SMILES["QRY"]])
    rows = query_rows()
    rows["precursor_mz"] = library.precursor[0]  # the query measured as ANA's own spectrum
    rows["ms2_mzs"] = [list(library.peaks(0)[0])]
    rows["ms2_normalized_intensities"] = [list(library.peaks(0)[1])]
    m = S.MoleculeInput("q", rows, ["ANA", "QRY"], [SMILES["ANA"], SMILES["QRY"]])
    X = sc.score([m], S.Context("benchmark", library=library, visible=None, log=lambda s: None, key="all"))["q"]
    assert X[0, col["analogue_zero"]] == pytest.approx(1.0)
    assert X[1, col["analogue_zero"]] < 1.0
