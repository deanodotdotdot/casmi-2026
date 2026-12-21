"""The mist scorer (predict/scorers/mist; results/rankers/mist/README.md): the vendored featurization, the vendored
model's padding mask (batched equals single), the scorer's columns, adducts and order invariance. The model tests use a
randomly initialised ScaledMIST, so they need no checkpoint; one test reads the released checkpoint when it is on disk."""
import numpy as np
import pandas as pd
import pytest
import torch

from predict import scorers as S
from predict.scorers import mist as MS
from predict.scorers.mist import featurize as F
from predict.scorers.mist import model as M

GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"  # C6H12O6, [M+H]+ 181.0707
H, NA = F.ION_MASS["[M+H]+"], F.ION_MASS["[M+Na]+"]


def test_masses_and_vocabulary():
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    assert all(abs(pt.GetMostCommonIsotopeMass(e) - F.MONO_MASSES[i]) < 1e-12 for i, e in enumerate(F.VALID_ELEMENTS))
    assert F.smiles_formula(GLUCOSE) == "C6H12O6"
    assert F.smiles_formula("C[N+](C)(C)C") == "C4H12N"  # charge ignored, hydrogens counted
    assert F.smiles_formula("[Hg]") is None and F.smiles_formula("not a smiles") is None
    assert F.vector_formula(F.formula_vector("C6H12O6")) == "C6H12O6" and F.formula_vector("C6Xx2") is None
    fp = F.fingerprint(GLUCOSE)
    assert fp.shape == (4096,) and fp.dtype == np.uint8 and 10 < fp.sum() < 40


def test_process_peaks():
    # above precursor + 1 dropped, duplicates at four decimals merged (larger intensity), sqrt of max-normalised, sorted
    p = F.process_peaks([50.0, 100.00001, 100.00002, 150.0, 300.0], [0.25, 0.5, 1.0, 0.04, 9.0], 181.07)
    assert p.shape == (3, 2)
    assert np.allclose(p[:, 1], [1.0, 0.5, 0.2]) and np.allclose(p[:, 0], [100.00001, 50.0, 150.0])
    assert F.process_peaks([], [], 100.0).shape == (0, 2)


def test_assign_and_tokens():
    # glucose [M+H]+: 163.0601 = C6H10O5 + H+, 145.0495 = C6H8O4 + H+, 97.0284 = C5H4O2 + H+; 120.0 fits no subformula
    mz = np.array([163.0601, 145.0495, 97.0284, 120.0])
    peaks = np.column_stack([mz, [1.0, 0.8, 0.6, 0.5]])
    vecs, inten, explained = F.assign(peaks, "C6H12O6", "[M+H]+")
    assert [F.vector_formula(v) for v in vecs] == ["C6H10O5", "C6H8O4", "C5H4O2"]
    assert np.isclose(explained, 2.4 / 2.9)
    form, ions, ints, types, n, _ = F.tokens(peaks, "C6H12O6", "[M+H]+")
    assert n == 4 and form.shape == (F.WIDTH, 18) and list(types[:4]) == [0, 0, 0, F.CLS_TYPE] and ints[3] == 1.0
    assert F.vector_formula(form[3]) == "C6H12O6" and (ions[:4] == F.ION_INDEX["[M+H]+"]).all() and not form[4:].any()
    # as a potassium adduct read through the sodium token: assigned with K's mass, every token carries [M+Na]+
    k = F.ION_MASS["[M+K]+"] - H
    _, ions_k, _, _, nk, _ = F.tokens(np.column_stack([mz[:3] + k, [1.0, 0.8, 0.6]]), "C6H12O6", "[M+K]+", "[M+Na]+")
    assert nk == 4 and (ions_k[:4] == F.ION_INDEX["[M+Na]+"]).all()
    # at most ten fragments, the most intense
    many = np.column_stack([np.full(12, 163.0601), np.linspace(1.0, 0.1, 12)])
    assert F.tokens(many, "C6H12O6", "[M+H]+")[4] == F.WIDTH


def random_model(seed: int = 0) -> M.ScaledMIST:
    torch.manual_seed(seed)
    m = M.ScaledMIST(**M.CONFIG)
    for p in m.parameters():  # spread the weights so that a masking error would show
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.05)
    return m.eval()


def test_padding_mask_batched_equals_single():
    model = random_model()
    rng = np.random.default_rng(0)
    rows = []
    for n in (1, 3, 7, 11):
        form = np.zeros((F.WIDTH, 18), np.float32)
        form[:n] = rng.integers(0, 12, size=(n, 18))
        types = np.zeros(F.WIDTH, np.int64)
        types[n - 1] = F.CLS_TYPE
        ints = np.zeros(F.WIDTH, np.float32)
        ints[:n] = rng.random(n)
        rows.append((form, np.zeros(F.WIDTH, np.int64), ints, types, n))

    def batch(rs, width):
        return {"form_vec": torch.from_numpy(np.stack([r[0][:width] for r in rs])), "ion_vec": torch.from_numpy(np.stack([r[1][:width] for r in rs])),
                "intens": torch.from_numpy(np.stack([r[2][:width] for r in rs])), "types": torch.from_numpy(np.stack([r[3][:width] for r in rs])),
                "num_peaks": torch.tensor([r[4] for r in rs])}
    with torch.inference_mode():
        together = model(batch(rows, F.WIDTH)).numpy()
        alone = np.vstack([model(batch([r], r[4])).numpy() for r in rows])
        # the padded tokens are ignored: garbage in them changes nothing
        noisy = [(np.where(np.arange(F.WIDTH)[:, None] < r[4], r[0], 7.0).astype(np.float32), r[1], r[2] + (np.arange(F.WIDTH) >= r[4]), r[3], r[4]) for r in rows]
        garbage = model(batch(noisy, F.WIDTH)).numpy()
    assert np.abs(together - alone).max() < 1e-5
    assert np.abs(together - garbage).max() < 1e-5


def spectrum(adduct: str, mode: str, shift: float) -> dict:
    mz = np.array([163.0601, 145.0495, 97.0284, 85.0284]) - H + shift
    return {"molecule_id": "m", "ms2_mzs": mz, "ms2_normalized_intensities": np.array([1.0, 0.7, 0.4, 0.3]), "adduct": adduct,
            "ionization_mode": mode, "precursor_mz": 180.0634 + shift}


@pytest.fixture
def scorer():
    s = MS.MistScorer()
    s.model, s.threshold, s.threads = random_model(1), 0.5, 1
    return s


CANDIDATES = [GLUCOSE, "OCC(O)C(O)C(O)C(O)C=O", "OCC1(O)OCC(O)C(O)C1O", "CCCCCC(=O)O", "[Hg]", "c1ccccc1O"]


def test_scorer_columns_and_invariance(scorer):
    assert S.load("mist").columns == scorer.columns and all(c.startswith("mist_") for c in scorer.columns)
    rows = pd.DataFrame([spectrum("[M+H]+", "positive", H), spectrum("[M+Na]+", "positive", NA), spectrum("[M-H]-", "negative", -H)])
    keys = [f"K{i}" for i in range(len(CANDIDATES))]
    out = S.check_output(scorer, [S.MoleculeInput("m", rows, keys, CANDIDATES)], scorer.score([S.MoleculeInput("m", rows, keys, CANDIDATES)], None))["m"]
    c = dict(zip(scorer.columns, out.T))
    assert (c["mist_nspec"] == 2).all()  # the negative-mode spectrum is excluded
    assert np.isnan(out[4, :9]).all()  # mercury: outside the vocabulary
    assert not np.isnan(out[[0, 1, 2, 3, 5], :9]).any() and not np.isinf(out).any()
    assert np.isclose(np.nanmin(c["mist_gap"]), 0.0) and np.nanmin(c["mist_rank"]) == 1.0
    # the three hexoses share a formula: their within-formula ranks are 1..3 and their explained share is the same
    assert sorted(c["mist_frank"][:3]) == [1.0, 2.0, 3.0] and np.ptp(c["mist_explained"][:3]) == 0.0
    assert c["mist_frank"][3] == 1.0 and c["mist_fz"][3] == 0.0  # a lone formula
    assert np.all((c["mist_tani"][[0, 1, 2, 3, 5]] >= 0) & (c["mist_tani"][[0, 1, 2, 3, 5]] <= 1))
    # the order of the keys and of the spectra does not matter, nor does the cache
    perm = [5, 2, 0, 4, 1, 3]
    fresh = MS.MistScorer()
    fresh.model, fresh.threshold, fresh.threads = scorer.model, 0.5, 1
    m2 = S.MoleculeInput("m", rows.iloc[::-1].reset_index(drop=True), [keys[i] for i in perm], [CANDIDATES[i] for i in perm])
    out2 = fresh.score([m2], None)["m"]
    assert np.allclose(out2, out[perm], equal_nan=True, rtol=0, atol=1e-12)


def test_scorer_unusable_spectra(scorer):
    neg = pd.DataFrame([spectrum("[M-H]-", "negative", -H), spectrum("[M+Cl]-", "negative", 34.969402)])
    for rows in (neg, pd.DataFrame()):
        out = scorer.score([S.MoleculeInput("m", rows, ["K0", "K1"], CANDIDATES[:2])], None)["m"]
        assert np.isnan(out[:, :9]).all() and (out[:, 9] == 0).all()
    assert scorer.score([S.MoleculeInput("m", neg, [], [])], None)["m"].shape == (0, len(scorer.columns))


def test_adduct_readings(scorer):
    assert set(MS.ADDUCTS) == {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+K]+"}
    assert all(tok in ("[M+H]+", "[M+Na]+") for _, tok in MS.ADDUCTS.values())  # only the trained ion tokens
    nh4 = spectrum("[M+NH4]+", "positive", H)
    nh4["precursor_mz"] = 180.0634 + 18.033823
    s = scorer.spectra(pd.DataFrame([nh4]))
    assert len(s) == 1 and s[0][2:] == ("[M+H]+", "[M+H]+")
    # [M+K]+ only as a fallback: dropped next to another usable spectrum, kept alone
    k = spectrum("[M+K]+", "positive", F.ION_MASS["[M+K]+"])
    assert [x[2] for x in scorer.spectra(pd.DataFrame([k, spectrum("[M+H]+", "positive", H)]))] == ["[M+H]+"]
    assert [x[2:] for x in scorer.spectra(pd.DataFrame([k]))] == [("[M+K]+", "[M+Na]+")]


def test_released_checkpoint_loads_weights_only():
    path = MS.LOCAL / f"{MS.CHECKPOINT}.ckpt"
    if not path.exists():
        pytest.skip("the MIST checkpoint is not on disk")
    model, meta = M.load(path)
    assert meta["checkpoint_kind"] == "mist_ema_release" and sum(p.numel() for p in model.parameters()) == 72296996
