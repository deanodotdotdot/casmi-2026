"""Unit and regression tests for Track 1A safer hard-promotion library rule."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score


class _FakeRef:
    """Minimal in-memory Reference duck-type for deterministic library_matches tests."""

    def __init__(self, spectra_rows: list[tuple[int, str, float, list[float], list[float]]]):
        # spectra_rows: (key_idx, adduct, prec_mz, mzs, ints)
        adducts = sorted({r[1] for r in spectra_rows})
        self.adduct_code = {a: i for i, a in enumerate(adducts)}
        self.path = Path("/fake/reference")
        self.record = {
            "version": "1",
            "source": {"path": "fake"},
            "key": {"function": "fake"},
            "counts": {"spectra": len(spectra_rows), "keys": max((r[0] for r in spectra_rows), default=-1) + 1},
            "files": {},
        }
        # Sort rows by (key_idx, adduct_code) to build contiguous groups
        order = sorted(range(len(spectra_rows)), key=lambda i: (spectra_rows[i][0], self.adduct_code[spectra_rows[i][1]]))
        ordered = [spectra_rows[i] for i in order]
        self.n = len(ordered)
        self._group_map: dict[tuple[int, int], tuple[int, int]] = {}
        mzs_all: list[float] = []
        its_all: list[float] = []
        starts = [0]
        precs: list[float] = []
        for idx, (ki, add, pmz, mzs, its) in enumerate(ordered):
            ac = self.adduct_code[add]
            key = (ki, ac)
            if key not in self._group_map:
                self._group_map[key] = (idx, idx + 1)
            else:
                s0, _ = self._group_map[key]
                self._group_map[key] = (s0, idx + 1)
            mzs_all.extend(mzs)
            its_all.extend(its)
            starts.append(len(mzs_all))
            precs.append(float(pmz))
        self.peak_mz = np.asarray(mzs_all, dtype=np.float64)
        self.peak_intensity = np.asarray(its_all, dtype=np.float64)
        self.spectrum_peak_starts = np.asarray(starts, dtype=np.int64)
        self.spectrum_precursor_mz = np.asarray(precs, dtype=np.float64)

    def groups(self, key_idx: np.ndarray, acode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        start = np.zeros(len(key_idx), dtype=np.int64)
        stop = np.zeros(len(key_idx), dtype=np.int64)
        for i, (ki, ac) in enumerate(zip(key_idx.tolist(), acode.tolist())):
            s0, s1 = self._group_map.get((int(ki), int(ac)), (0, 0))
            start[i] = s0
            stop[i] = s1
        return start, stop


def _make_query_spectra(rows: list[tuple[int, str, float, list[float], list[float]]]) -> dict:
    mzs_all: list[float] = []
    its_all: list[float] = []
    off = [0]
    mols, adds, precs = [], [], []
    for mi, add, pmz, mzs, its in rows:
        mols.append(int(mi))
        adds.append(str(add))
        precs.append(float(pmz))
        mzs_all.extend(mzs)
        its_all.extend(its)
        off.append(len(mzs_all))
    return {
        "mol": np.asarray(mols, dtype=np.int64),
        "adduct": adds,
        "off": np.asarray(off, dtype=np.int64),
        "mz": np.asarray(mzs_all, dtype=np.float64),
        "it": np.asarray(its_all, dtype=np.float64),
        "precursor_mz": np.asarray(precs, dtype=np.float64),
    }


def test_config_t1a_options_and_profile() -> None:
    assert "library_cutoff" in CFG.SPEC_BY_KEY
    assert "library_polarity_blend" in CFG.SPEC_BY_KEY
    assert CFG.SPEC_BY_KEY["library_cutoff"].default is None
    assert CFG.SPEC_BY_KEY["library_polarity_blend"].default == 1.0

    # Parse --set overrides (both local and kaggle_mode=True)
    assert CFG.parse_set_override("library_cutoff=0.75") == ("library_cutoff", 0.75)
    assert CFG.parse_set_override("library_polarity_blend=0.75") == ("library_polarity_blend", 0.75)
    assert CFG.parse_set_override("library_cutoff=null") == ("library_cutoff", None)
    assert CFG.parse_set_override("library_cutoff=0.75", kaggle_mode=True) == ("library_cutoff", 0.75)
    assert CFG.parse_set_override("library_polarity_blend=0.75", kaggle_mode=True) == ("library_polarity_blend", 0.75)

    # wave_d_s4_t1a profile loads cleanly and differs from wave_d_s4 ONLY on the 3 Track 1A library knobs
    base = CFG.PipelineConfig.from_profile("wave_d_s4", kaggle_mode=False)
    t1a = CFG.PipelineConfig.from_profile("wave_d_s4_t1a", kaggle_mode=False)
    t1a_kag = CFG.PipelineConfig.from_profile("wave_d_s4_t1a", kaggle_mode=True)
    assert t1a.library_cutoff == 0.75
    assert t1a.library_min_matched == 4
    assert t1a.library_polarity_blend == 0.75
    assert t1a_kag.library_cutoff == 0.75
    assert t1a_kag.library_polarity_blend == 0.75

    # Kaggle stack options MUST preserve library_cutoff and library_polarity_blend (never silently drop them)
    sopts = t1a_kag.to_stack_options()
    assert sopts["library_cutoff"] == 0.75
    assert sopts["library_polarity_blend"] == 0.75
    assert sopts["library_min_matched"] == 4

    # library_record_block accurately reflects active cutoff & polarity_blend
    rec_bl = LM.library_record_block(
        reference="ref", library_mode="fragment_max", library_metric="entropy", library_cross_adduct=True,
        library_min_matched=4, library_cutoff=0.75, library_polarity_blend=0.75, library_tie_band=0.0,
        lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
        listnet_info=None, ln_meta=None,
    )
    assert rec_bl["library_cutoff"] == 0.75
    assert rec_bl["library_polarity_blend"] == 0.75
    assert "blended across polarities" in rec_bl["per_candidate"]
    rec_def = LM.library_record_block(
        reference="ref", library_mode="fragment_max", library_metric="entropy", library_cross_adduct=True,
        library_min_matched=2, library_cutoff=None, library_polarity_blend=1.0, library_tie_band=0.0,
        lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
        listnet_info=None, ln_meta=None,
    )
    assert "library_cutoff" not in rec_def
    assert "library_polarity_blend" not in rec_def

    base_d = base.to_dict(include_defaults=True)
    t1a_d = t1a.to_dict(include_defaults=True)
    changed = {k: (base_d[k], t1a_d[k]) for k in base_d if base_d[k] != t1a_d[k]}
    assert changed == {
        "library_min_matched": (2, 4),
        "library_cutoff": (None, 0.75),
        "library_polarity_blend": (1.0, 0.75),
    }


@pytest.mark.parametrize(
    "bad_dict",
    [
        {"library_mode": "legacy", "library_polarity_blend": 0.75},
        {"library_mode": "continuous", "library_cutoff": 0.75},
        {"library_mode": "fragment_max", "library_cutoff": -0.1},
        {"library_mode": "fragment_max", "library_cutoff": 1.1},
        {"library_mode": "fragment_max", "library_cutoff": True},
        {"library_mode": "fragment_max", "library_polarity_blend": -0.01},
        {"library_mode": "fragment_max", "library_polarity_blend": 1.05},
        {"library_mode": "fragment_max", "library_polarity_blend": False},
    ],
)
def test_config_rejects_invalid_t1a_options(bad_dict: dict) -> None:
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict(bad_dict)


def test_validate_library_options_t1a() -> None:
    res = LM.validate_library_options(
        reference=None,
        hide=None,
        library_mode="fragment_max",
        library_metric="entropy",
        library_min_matched=4,
        library_cutoff=0.75,
        library_polarity_blend=0.75,
        library_tie_band=0.0,
        lib_weight=score.LIB_WEIGHT,
        lib_floor=score.LIB_FLOOR,
        multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
        e180_exclude_keys=None,
        e180_library_policy="off",
        e180_high_gate_cutoff=0.90,
        e180_high_gate_min_matched=4,
    )
    assert res["library_cutoff"] == 0.75
    assert res["library_polarity_blend"] == 0.75
    assert res["library_min_matched"] == 4

    with pytest.raises(ValueError, match="library_polarity_blend"):
        LM.validate_library_options(
            reference=None, hide=None, library_mode="legacy", library_metric="entropy",
            library_min_matched=2, library_cutoff=None, library_polarity_blend=0.75, library_tie_band=0.0,
            lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
            e180_exclude_keys=None, e180_library_policy="off", e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4,
        )
    with pytest.raises(ValueError, match="library_cutoff"):
        LM.validate_library_options(
            reference=None, hide=None, library_mode="continuous", library_metric="entropy",
            library_min_matched=2, library_cutoff=0.75, library_polarity_blend=1.0, library_tie_band=0.0,
            lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
            e180_exclude_keys=None, e180_library_policy="off", e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4,
        )


def test_polarity_blend_catches_contradiction_and_preserves_true_and_single_polarity_hits() -> None:
    # 4-peak fragment spectra for molecule 0 in both polarities (+ and -)
    q_pos_mz = [100.0, 120.0, 140.0, 160.0]
    q_pos_it = [0.25, 0.25, 0.25, 0.25]
    q_neg_mz = [105.0, 125.0, 145.0, 165.0]
    q_neg_it = [0.25, 0.25, 0.25, 0.25]
    q_spec = _make_query_spectra([
        (0, "[M+H]+", 250.0, q_pos_mz, q_pos_it),
        (0, "[M-H]-", 248.0, q_neg_mz, q_neg_it),
    ])

    # Candidate 0 (true hit): matches BOTH pos (~1.0) and neg (~1.0)
    # Candidate 1 (false hit with cross-polarity contradiction): matches pos (~1.0) but contradicts neg (0.0)
    # Candidate 2 (single-polarity ref only): has ONLY pos ref (~1.0), no neg ref -> must NOT be penalized!
    ref = _FakeRef([
        (0, "[M+H]+", 250.0, q_pos_mz, q_pos_it),
        (0, "[M-H]-", 248.0, q_neg_mz, q_neg_it),
        (1, "[M+H]+", 250.0, q_pos_mz, q_pos_it),
        (1, "[M-H]-", 248.0, [201.0, 211.0, 221.0, 231.0], [0.25, 0.25, 0.25, 0.25]),
        (2, "[M+H]+", 250.0, q_pos_mz, q_pos_it),
    ])
    mol = np.array([0, 0, 0], dtype=np.int64)
    key_idx = np.array([0, 1, 2], dtype=np.int64)

    # Legacy default (polarity_blend=1.0): all three score 1.0
    lib_max, _, _, info_max = LM.library_matches(
        ref, mol, key_idx, q_spec, None, log=lambda *a: None,
        metric="entropy", cross_adduct=False, min_matched_peaks=4, polarity_blend=1.0,
    )
    assert np.allclose(lib_max, [1.0, 1.0, 1.0])
    assert "polarity_blend" not in info_max["counts"]

    # Blended (polarity_blend=0.75):
    # - Cand 0 (both agree): 0.75 * 1.0 + 0.25 * 1.0 = 1.0
    # - Cand 1 (contradiction): 0.75 * 1.0 + 0.25 * 0.0 = 0.75 (and if pos were 0.90, 0.675 < 0.75!)
    # - Cand 2 (single polarity only): unchanged at 1.0
    lib_bl, _, _, info_bl = LM.library_matches(
        ref, mol, key_idx, q_spec, None, log=lambda *a: None,
        metric="entropy", cross_adduct=False, min_matched_peaks=4, polarity_blend=0.75,
    )
    assert np.allclose(lib_bl, [1.0, 0.75, 1.0], atol=1e-6)
    assert info_bl["counts"]["polarity_blend"] == 0.75
    assert info_bl["counts"]["candidates_polarity_blended"] == 2


def test_sparse_peak_guard_and_no_score_gating() -> None:
    # 2-peak sparse query spectrum vs 4-peak full spectrum
    q_spec = _make_query_spectra([
        (0, "[M+H]+", 250.0, [100.0, 120.0, 140.0, 160.0], [0.25, 0.25, 0.25, 0.25]),
    ])
    # Cand 0 matches only 2 peaks (sparse hit), Cand 1 matches all 4 peaks (true hit)
    ref = _FakeRef([
        (0, "[M+H]+", 250.0, [100.0, 120.0], [0.5, 0.5]),
        (1, "[M+H]+", 250.0, [100.0, 120.0, 140.0, 160.0], [0.25, 0.25, 0.25, 0.25]),
    ])
    mol = np.array([0, 0], dtype=np.int64)
    key_idx = np.array([0, 1], dtype=np.int64)

    lib_m2, _, _, _ = LM.library_matches(
        ref, mol, key_idx, q_spec, None, log=lambda *a: None,
        metric="entropy", cross_adduct=False, min_matched_peaks=2, polarity_blend=0.75,
    )
    lib_m4, _, _, _ = LM.library_matches(
        ref, mol, key_idx, q_spec, None, log=lambda *a: None,
        metric="entropy", cross_adduct=False, min_matched_peaks=4, polarity_blend=0.75,
    )
    # Under min_matched=4, the 2-peak match is shrunk by 2/4 = 0.5x and drops well below 0.75
    assert lib_m4[0] < 0.5 * lib_m2[0] + 1e-6
    assert lib_m4[0] < 0.75
    assert lib_m4[1] >= 0.99

    # Verify hard S5 promotion with NO candidate-score gating: even with a terrible ranking score (-100),
    # Cand 1 (>= 0.75) is promoted to Rank 1 ahead of Cand 0 (score +100, lib < 0.75).
    perm, promoted = score.order(
        mol,
        np.array([100.0, -100.0]),
        np.array([1, 2]),
        lib_m4,
        cutoff=0.75,
    )
    assert promoted.tolist() == [False, True]
    assert perm.tolist() == [1, 0]
