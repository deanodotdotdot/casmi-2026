"""rankers/class3_isdbref: ISDB rows are hidden exactly as library and pool rows are, an answer's own ISDB spectrum never
reaches its relatives, and arm 0 is the channel unchanged."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rankers.class3_isdbref import hiding  # noqa: E402
from rankers.class3_isdbref.tables import analogue_dict, flag_column, isdb_relatives, relatives  # noqa: E402


class TinyRefs:
    """A references.Refs stand-in: a few ISDB rows with peaks, keys, InChIKey blocks and fingerprints."""

    def __init__(self, rows: list[dict]):
        self.n = len(rows)
        self.adducts = ["[M+H]+", "[M-H]-"]
        self.polarity = np.array([r["polarity"] for r in rows])
        self.adduct_code = np.where(self.polarity > 0, 0, 1).astype(np.int64)
        self.precursor = np.array([r["prec"] for r in rows], np.float64)
        lens = [len(r["mz"]) for r in rows]
        self.off = np.r_[0, np.cumsum(lens)].astype(np.int64)
        self.fm = np.concatenate([np.asarray(r["mz"], np.float64) for r in rows])
        self.fi = np.concatenate([np.asarray(r["it"], np.float64) for r in rows])
        self.molecule_key = np.array([r["key"] for r in rows], dtype=object)
        self.key_code = pd.factorize(pd.Series(self.molecule_key, dtype=object))[0].astype(np.int64)
        self.ik14 = np.array([r.get("ik14", r["key"]) for r in rows], dtype=object)
        self.smiles = np.array([r["smiles"] for r in rows], dtype=object)
        self.fp = np.stack([r["fp"] for r in rows]).astype(np.uint8)
        self.key_smiles = {r["key"]: r["smiles"] for r in rows}
        self.key_row = {}
        for i, r in enumerate(rows):
            self.key_row.setdefault(r["key"], i)


def fp_of(bits: list[int]) -> np.ndarray:
    a = np.zeros(2048, np.uint8)
    a[bits] = 1
    return np.packbits(a)


QUERY_MZ = [101.06, 147.04, 163.04, 205.05, 247.06, 289.07]
QUERY_IT = [0.3, 1.0, 0.6, 0.5, 0.4, 0.2]
QUERY_PREC = 331.10  # [M+H]+


def make_refs():
    """The answer's own spectrum (key ANSWER, identical to the query), a tautomer record of it under another metric key
    but the answer's InChIKey block, a close analogue (shifted by CH2, Tanimoto 1 to the answer by construction), and an
    unrelated relative with half the peaks."""
    ans_fp = fp_of(list(range(0, 40)))
    rows = [
        {"key": "ANSWERKEYAAAAA", "polarity": 1, "prec": QUERY_PREC, "mz": QUERY_MZ + [QUERY_PREC], "it": QUERY_IT + [0.1], "smiles": "CCO", "fp": ans_fp},
        {"key": "ANSWERKEYAAAAA", "polarity": -1, "prec": QUERY_PREC - 2 * 1.007276, "mz": [m - 2.0146 for m in QUERY_MZ], "it": QUERY_IT, "smiles": "CCO", "fp": ans_fp},
        {"key": "TAUTOMERKEYBBB", "ik14": "ANSWERIKBLOCKX", "polarity": 1, "prec": QUERY_PREC, "mz": QUERY_MZ, "it": QUERY_IT, "smiles": "CC=O", "fp": ans_fp},
        {"key": "CLOSEANALOGCCC", "polarity": 1, "prec": QUERY_PREC + 14.01565, "mz": QUERY_MZ[:3] + [m + 14.01565 for m in QUERY_MZ[3:]], "it": QUERY_IT,
         "smiles": "CCCO", "fp": fp_of(list(range(0, 38)))},
        {"key": "FARRELATIVEDDD", "polarity": 1, "prec": QUERY_PREC + 30.0106, "mz": QUERY_MZ[:4] + [400.0, 410.0], "it": QUERY_IT,
         "smiles": "CCCCO", "fp": fp_of(list(range(100, 140)))},
    ]
    return TinyRefs(rows), ans_fp


def query_rows():
    return pd.DataFrame({"ms2_mzs": [np.array(QUERY_MZ)], "ms2_normalized_intensities": [np.array(QUERY_IT)], "precursor_mz": [QUERY_PREC],
                         "adduct": ["[M+H]+"]})


def search(refs, visible_of, depth=200):
    from predict.scorers.analogue import AnalogueIndex, query_spectra
    from rankers.class3_isdbref.search import isdb_lists
    index = AnalogueIndex(refs, log=lambda *a: None)
    return isdb_lists(refs, index, {"m1": query_spectra(query_rows())}, visible_of, depth, threads=1)["m1"]


# ------------------------------------------------------------------------------------------------------- hiding

def test_class3_hides_by_metric_key_and_inchikey_block_and_widens_to_the_structure():
    mk = ["K1", "K1", "K2", "K2", "K3", "K4"]
    ik = ["I1", "I1", "IX", "I2", "I3", "I4"]
    h = hiding.class3_hidden_rows(mk, ik, frozenset({"K1", "IX"}))
    # K1 by its metric key (both polarities); K2 by one row's own InChIKey block, then both of its rows
    assert h.tolist() == [True, True, True, True, False, False]
    codes = pd.factorize(pd.Series(mk, dtype=object))[0]
    assert hiding.widen(mk, [False, False, True, False, False, False], codes).tolist() == [False, False, True, True, False, False]


def test_radius_hides_at_threshold_and_never_without_a_fingerprint():
    a = fp_of(list(range(10)))
    rows = np.stack([fp_of(list(range(10))), fp_of(list(range(7)) + [50, 51, 52]), fp_of(list(range(100, 110))), np.zeros(256, np.uint8)])
    # Tanimoto 1, 7/13 = 0.538, 0, 0 (an empty fingerprint)
    assert hiding.radius_hidden_rows(a, rows, 0.7).tolist() == [True, False, False, False]
    assert hiding.radius_hidden_rows(a, rows, 0.5).tolist() == [True, True, False, False]
    assert not hiding.radius_hidden_rows(None, rows, 0.7).any()


def test_answer_own_isdb_spectrum_never_reaches_its_relatives():
    refs, ans_fp = make_refs()
    # without hiding the leak is real: the answer's own spectrum is the best ISDB analogue
    open_ = search(refs, lambda m: np.ones(refs.n, bool))
    assert next(iter(open_)) == "ANSWERKEYAAAAA"
    # class 3: the answer's metric key and its InChIKey block are hidden (its tautomer record too)
    hidden = frozenset({"ANSWERKEYAAAAA", "ANSWERIKBLOCKX"})
    base = hiding.class3_hidden_rows(refs.molecule_key, refs.ik14, hidden)
    exact = search(refs, lambda m: hiding.visible_rows(refs, base))
    assert "ANSWERKEYAAAAA" not in exact and "TAUTOMERKEYBBB" not in exact
    assert "CLOSEANALOGCCC" in exact
    rel = isdb_relatives(exact, [], 10, refs.key_smiles.get)
    assert all(r[0] not in ("ANSWERKEYAAAAA", "TAUTOMERKEYBBB") for r in rel)
    # r0.7: also the close analogue (Tanimoto 0.95 to the answer)
    r07 = search(refs, lambda m: hiding.visible_rows(refs, base, ans_fp, 0.7))
    assert set(r07) <= {"FARRELATIVEDDD"}
    for lst in (exact, r07):
        rels = relatives({}, isdb_relatives(lst, [], 10, refs.key_smiles.get), refs.key_smiles.get)
        assert not {r.key for r in rels} & {"ANSWERKEYAAAAA", "TAUTOMERKEYBBB"}


def test_negative_queries_search_the_negative_rows():
    refs, _ = make_refs()
    q = query_rows()
    q["adduct"] = ["[M-H]-"]
    q["precursor_mz"] = [QUERY_PREC - 2 * 1.007276]
    q["ms2_mzs"] = [np.array([m - 2.0146 for m in QUERY_MZ])]
    from predict.scorers.analogue import AnalogueIndex, query_spectra
    from rankers.class3_isdbref.search import isdb_lists
    index = AnalogueIndex(refs, log=lambda *a: None)
    found = isdb_lists(refs, index, {"m1": query_spectra(q)}, lambda m: np.ones(refs.n, bool), 200, threads=1)["m1"]
    assert list(found) == ["ANSWERKEYAAAAA"]  # the only negative row


# ------------------------------------------------------------------------------------------------------- arm 0

def test_isdb_relatives_skip_measured_keys_and_stop_at_k():
    isdb = {f"K{i}": (0.9 - i / 100, 0.8, 0.9 - i / 100, 14.0) for i in range(30)}
    smiles = {f"K{i}": "C" * (i + 1) for i in range(30) if i != 5}
    rel = isdb_relatives(isdb, {"K0", "K2"}, 10, smiles.get)
    assert [r[0] for r in rel] == ["K1", "K3", "K4", "K6", "K7", "K8", "K9", "K10", "K11", "K12"]
    assert rel[0][1] == "CC" and rel[0][2] == pytest.approx(0.89)


def test_arm0_is_the_channel_unchanged():
    from predict.class3.channel import relatives_of
    measured = {"A": (0.9, 0.8, 0.9, 14.0), "B": (0.7, 0.6, 0.7, 28.0), "C": (0.5, 0.4, 0.5, 2.0)}
    smiles = {"A": "CCO", "C": "CCN"}
    assert [(r.key, r.rank) for r in relatives(measured, [], smiles.get)] == [(r.key, r.rank) for r in relatives_of(measured, smiles.get)]
    assert analogue_dict(measured, []) == measured
    isdb = [("X", "CCCl", 0.6, 0.5, 0.6, 30.0)]
    rels = relatives(measured, isdb, smiles.get)
    assert [(r.key, r.rank) for r in rels] == [("A", 1), ("C", 3), ("X", 101)]
    assert list(analogue_dict(measured, isdb)) == ["A", "B", "C", "X"]
    with pytest.raises(ValueError):
        analogue_dict(measured, [("A", "CCO", 0.6, 0.5, 0.6, 30.0)])


def test_isdb_only_flag():
    from predict.class3.generate import Candidate
    c = [Candidate("C", 1.0, provenance=[(101, "X", ("methylation",), 1)]),
         Candidate("CC", 1.0, provenance=[(101, "X", ("methylation",), 1), (2, "A", ("methylation",), 1)]),
         Candidate("CCC", 1.0, provenance=[(2, "A", ("methylation",), 1)])]
    assert flag_column(c, {"X"}).tolist() == [1.0, 0.0, 0.0]
    assert flag_column(c, set()).tolist() == [0.0, 0.0, 0.0]


# -------------------------------------------------------------------------------------- the inputs, when present

def _inputs() -> bool:
    root = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT))
    return (root / "build" / "benchmark" / "tier1_answers.parquet").exists() and (root / "benchmark" / "frozen").exists()


@pytest.mark.skipif(not _inputs(), reason="the benchmark's answers are not on this machine")
def test_hidden_key_sets_cover_the_pool_hiding():
    from benchmark.conditions import hidden_candidate_keys
    for tier in (1, 2):
        assert set(hidden_candidate_keys(tier, "class3")) <= hiding.hidden_keys(tier)
    assert hiding.hidden_keys(1) != hiding.hidden_keys(2)


@pytest.mark.skipif(not (ROOT / "build" / "isdbref" / "isdb_t1_class3.json").exists(), reason="the ISDB searches have not run here")
def test_search_audits_pass():
    for name in ("isdb_t1_class3", "isdb_t1_r0.7", "isdb_t2_class3"):
        p = ROOT / "build" / "isdbref" / f"{name}.json"
        if p.exists():
            assert json.loads(p.read_text())["audit"]["pass"], name
