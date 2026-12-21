"""Unit tests for Experiment 0 (polarity-routed, energy-matched GLACIER + spectral entropy)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.formula_to_isomer import structures as ST
from pipeline.isomer_rank import cosine as COS
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import weights as W


def test_resolve_energy_plan_single_merged_and_null() -> None:
    # Missing / null CEs
    assert SIM.resolve_energy_plan(None, null_policy="35ev") == ((35.0, 1.0),)
    assert SIM.resolve_energy_plan([], null_policy="35ev") == ((35.0, 1.0),)
    assert SIM.resolve_energy_plan(None, null_policy="merge204060") == SIM.ENVEDA_MERGE_WEIGHTS

    # Single energies snap cleanly onto {20, 35, 40, 60, 80}
    assert SIM.resolve_energy_plan([20.0]) == ((20.0, 1.0),)
    assert SIM.resolve_energy_plan([15.0]) == ((20.0, 1.0),)
    assert SIM.resolve_energy_plan([35.0]) == ((35.0, 1.0),)
    assert SIM.resolve_energy_plan([40.0]) == ((40.0, 1.0),)
    assert SIM.resolve_energy_plan([60.0]) == ((60.0, 1.0),)
    assert SIM.resolve_energy_plan([80.0]) == ((80.0, 1.0),)
    assert SIM.resolve_energy_plan([100.0]) == ((80.0, 1.0),)

    # Single-energy interpolation option for off-grid 50 eV
    p50 = SIM.resolve_energy_plan([50.0], single_interp=True)
    assert p50 == ((40.0, 0.5), (60.0, 0.5))

    # Exact Enveda 20/40/60 stepped merge
    assert SIM.resolve_energy_plan([20.0, 40.0, 60.0], merge_mode="bpi") == SIM.ENVEDA_MERGE_WEIGHTS
    # Equal-weighted 20/40/60
    eq = SIM.resolve_energy_plan([20.0, 40.0, 60.0], merge_mode="equal")
    assert [e for e, _ in eq] == [20.0, 40.0, 60.0]
    assert sum(w for _, w in eq) == pytest.approx(1.0)
    assert all(w == pytest.approx(1.0 / 3.0) for _, w in eq)

    # Stepped [20, 50] projects 50 onto (40, 60) and sums to 1.0 with BPI weighting favoring 20 eV
    p2050 = dict(SIM.resolve_energy_plan([20.0, 50.0], merge_mode="bpi"))
    assert set(p2050) == {20.0, 40.0, 60.0}
    assert sum(p2050.values()) == pytest.approx(1.0)
    assert p2050[20.0] > 0.6 and p2050[40.0] == pytest.approx(p2050[60.0])

    # Leading 0.0 eV dropped cleanly in [0, 20, 40, 60, 80]
    p0 = SIM.resolve_energy_plan([0.0, 20.0, 40.0, 60.0, 80.0], merge_mode="bpi")
    p4 = SIM.resolve_energy_plan([20.0, 40.0, 60.0, 80.0], merge_mode="bpi")
    assert p0 == p4 and sum(w for _, w in p0) == pytest.approx(1.0)

    # Booleans are ignored (not cast to 1.0 eV), and duplicate grid energies deduplicate cleanly
    assert SIM.resolve_energy_plan(True, null_policy="35ev") == ((35.0, 1.0),)
    assert SIM.resolve_energy_plan([True, False], null_policy="35ev") == ((35.0, 1.0),)
    assert SIM.resolve_energy_plan([40.0], grid=(40.0, 20.0, 40.0)) == ((40.0, 1.0),)


def test_merge_energy_spectra_and_entropy_similarity_parity() -> None:
    # Single part returns input directly
    mz1 = np.array([100.003, 150.0])
    it1 = np.array([0.5, 1.0])
    mm, ii = SIM.merge_energy_spectra([(mz1, it1, 1.0)])
    assert np.array_equal(mm, mz1) and np.array_equal(ii, it1)

    # Multi-part merges same 0.01 Da bin and normalizes base peak per energy
    mz2 = np.array([100.005, 200.0])
    it2 = np.array([1.0, 0.4])
    mm2, ii2 = SIM.merge_energy_spectra([(mz1, it1, 0.6), (mz2, it2, 0.4)])
    assert len(mm2) == 3
    # Bin at ~100.005 gets 0.6*(0.5/1.0) + 0.4*(1.0/1.0) = 0.7
    idx100 = int(np.argmin(np.abs(mm2 - 100.005)))
    assert ii2[idx100] == pytest.approx(0.7, abs=1e-9)

    # GLACIER entropy_similarity must match cosine.entropy_similarity to 1e-12 for peaks < 666.7 Da (where tol=0.01 Da)
    q_mz = np.array([70.05, 110.07, 145.09, 250.15])
    q_it = np.array([0.05, 0.20, 1.00, 1.00])
    s_mz = np.array([70.052, 110.068, 160.10, 250.15])
    s_it = np.array([0.08, 0.30, 0.90, 1.00])
    cut, mmz, mw = SIM.peaks_of(q_mz, q_it, 250.15, "[M+H]+")
    got = SIM.entropy_similarity(cut, mmz, mw, s_mz, s_it)
    want = COS.entropy_similarity(q_mz, q_it, 250.15, s_mz, s_it, 250.15, tol=SIM.TOL_DA, below_precursor=SIM.BELOW_PRECURSOR)
    assert got == pytest.approx(want, abs=1e-12)

    # Hybrid is exact 0.5*cosine + 0.5*entropy
    c_val = SIM.cosine(cut, mmz, mw, s_mz, s_it)
    h_val = SIM.spectrum_similarity(cut, mmz, mw, s_mz, s_it, metric="hybrid", entropy_weight=0.5)
    assert h_val == pytest.approx(0.5 * c_val + 0.5 * got, abs=1e-12)


def test_polarity_routing_and_energy_matching_isolated_and_exact() -> None:
    """Negative-family spectra must read ONLY neg_sims shifted by -2 protons; positive-family spectra must read
    ONLY pos_sims_by_energy at their matched energy plan; routed_cosines reduces to candidate_cosine when unrouted."""
    # Positive spectrum at 60 eV matches peak 120.0 (only present in pos 60 eV sim!)
    # Negative spectrum matches peak 100.0 - 2*PROTON (only present in neg release sim!)
    c_pos = SIM.comparable(np.array([120.0, 140.0]), np.array([1.0, 0.5]), 200.1, "[M+H]+")
    c_neg = SIM.comparable(np.array([100.0 - 2 * SIM.PROTON, 130.0 - 2 * SIM.PROTON]), np.array([1.0, 0.5]), 198.1, "[M-H]-")
    spectra = {
        0: [(*c_pos, "H", ((60.0, 1.0),))],
        1: [(*c_neg, "N", ((35.0, 1.0),))],
        2: [(*c_pos, "H", ((60.0, 1.0),)), (*c_neg, "N", ((35.0, 1.0),))],
    }
    pos_sims = {
        35.0: {"CCO": (np.array([99.0]), np.array([1.0]))},
        60.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.5]))},
    }
    neg_sims = {
        "CCO": (np.array([100.0, 130.0]), np.array([1.0, 0.5])),
    }
    out = SIM.routed_cosines(
        np.array([0, 1, 2], np.int64),
        np.array(["CCO", "CCO", "CCO"], object),
        spectra, pos_sims, neg_sims, processes=1, metric="cosine",
    )
    assert out.tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-12)

    # When metric_scope="pos_only" with metric="entropy", neg spectrum stays cosine while pos uses entropy
    out_scope = SIM.routed_cosines(
        np.array([0, 1], np.int64),
        np.array(["CCO", "CCO"], object),
        spectra, pos_sims, neg_sims, processes=1, metric="entropy", metric_scope="pos_only",
    )
    assert out_scope.tolist() == pytest.approx([1.0, 1.0], abs=1e-12)

    # Unrouted equivalence: pos_sims={35: neg_sims}, fixed 35 eV, cosine == candidate_cosine
    plain_specs = {0: [c_pos, c_neg]}
    routed_specs = {0: [(*c_pos, "H", ((35.0, 1.0),)), (*c_neg, "N", ((35.0, 1.0),))]}
    v_plain = SIM.cosines(np.array([0]), np.array(["CCO"], object), plain_specs, neg_sims, processes=1)[0]
    v_routed = SIM.routed_cosines(np.array([0]), np.array(["CCO"], object), routed_specs, {35.0: neg_sims}, neg_sims, processes=1)[0]
    assert v_routed == pytest.approx(v_plain, abs=1e-12)


def test_stage_routed_end_to_end_and_default_unchanged(tmp_path: Path, monkeypatch) -> None:
    """stage.run() leaves default legacy path 100% untouched, and opt-in glacier_pos_checkpoint +
    glacier_energy_match + glacier_metric runs cleanly end-to-end against multi-energy stores."""
    pytest.importorskip("rdkit")
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import scorers as SR

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    pd.DataFrame([
        {"molecule_id": "m_pos", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "collision_energy_ev": [60.0], "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg", "spectrum_id": "s2", "adduct": "[M-H]-", "precursor_mz": 198.1,
         "collision_energy_ev": [35.0], "ms2_mzs": [100.0 - 2 * SIM.PROTON, 130.0 - 2 * SIM.PROTON], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    cand_rows = []
    for mid in ("m_neg", "m_pos"):
        for i, (k, s) in enumerate(zip(keys, smis)):
            row = {"molecule_id": mid, "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
                   "formula_llr": 0.0, "key": k, "smiles": s, "pmid_count": np.int32(0), "patent_count": np.int32(0),
                   "n_taxa": np.int32(0), **{f: False for f in SC.ANNOTATION_FLAGS}}
            row["in_coconut"] = True
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m_neg", "status": "ok"}, {"molecule_id": "m_pos", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    # Fake checkpoints (only SHA-256 read since stores cover 100% of SMILES)
    pos_ckpt = tmp_path / "pos.pt"
    pos_ckpt.write_bytes(b"fake-pos-ckpt")
    pos_sha = sha256(pos_ckpt)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    def write_store(d: Path, sha: str, ev: float, inst: str, peaks_by_smi: dict) -> None:
        d.mkdir(parents=True, exist_ok=True)
        t = pa.table({
            "molecule_key": pa.array(keys, pa.string()),
            "smiles": pa.array(smis, pa.string()),
            "glacier_smiles": pa.array(smis, pa.string()),
            "adduct": pa.array(["[M+H]+"] * 2, pa.string()),
            "energy": pa.array([ev] * 2, pa.float64()),
            "instrument": pa.array([inst] * 2, pa.string()),
            "mz": pa.array([np.array(peaks_by_smi[s][0], np.float32) for s in smis], pa.list_(pa.float32())),
            "intensity": pa.array([np.array(peaks_by_smi[s][1], np.float32) for s in smis], pa.list_(pa.float32())),
            "peaks_merged": pa.array([len(peaks_by_smi[s][0]) for s in smis], pa.int32()),
            "error": pa.array([""] * 2, pa.string()),
        }).replace_schema_metadata({"glacier_sha256": sha, "adduct": "[M+H]+", "energy": str(float(ev)), "instrument": inst})
        pq.write_table(t, d / "part-00000.parquet")
        (d / "record.json").write_text(json.dumps({"contract": "simulations/v1", "checkpoint_sha256": sha, "adduct": "[M+H]+", "energy_ev": ev, "instrument": inst}))

    # Release store matches m_neg -> smis[1] (CC(=O)O), and gives 0 to m_pos
    rel_store = tmp_path / "rel_store"
    write_store(rel_store, rel_sha, 35.0, "QTOF", {smis[0]: ([55.0], [1.0]), smis[1]: ([100.0, 130.0], [1.0, 0.5])})
    # Pos 60 eV store matches m_pos -> smis[0] (CCO), and has NO neg match
    pos_root = tmp_path / "pos_stores"
    write_store(pos_root / "timsTOF" / "e60", pos_sha, 60.0, "timsTOF", {smis[0]: ([120.0, 140.0], [1.0, 0.5]), smis[1]: ([55.0], [1.0])})

    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(4, np.float64), np.array([False, False]), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))

    # Default legacy run: m_pos has 0 simulated for both, m_neg prefers smis[1]
    rec_def = IR.run(cand_dir, spec_path, tmp_path / "out_def", reference=None, weights="ranker-glacier",
                     simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None)
    assert "routed" not in rec_def["config"]["simulated"]
    df_def = pd.read_parquet(tmp_path / "out_def" / "ranked.parquet")
    assert df_def[(df_def["molecule_id"] == "m_pos") & (df_def["rank"] == 1)].iloc[0]["simulated"] == 0.0
    assert df_def[(df_def["molecule_id"] == "m_neg") & (df_def["rank"] == 1)].iloc[0]["key"] == keys[1]

    # Opt-in routed + energy-matched + hybrid run: m_pos gets exact match on smis[0] via 60eV timsTOF, m_neg keeps release match on smis[1]!
    pos_cache_dir = tmp_path / "pos_cache"
    rec_rt = IR.run(cand_dir, spec_path, tmp_path / "out_rt", reference=None, weights="ranker-glacier",
                    simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
                    glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[pos_root],
                    glacier_pos_instrument="timsTOF", glacier_pos_cache=pos_cache_dir,
                    glacier_energy_match=True, glacier_metric="hybrid")
    assert rec_rt["config"]["simulated"]["routed"] is True
    assert rec_rt["config"]["simulated"]["metric"] == "hybrid"
    assert rec_rt["config"]["simulated"]["pos_cache"] == str(pos_cache_dir)
    assert rec_rt["config"]["simulated"]["rule"] != SIM.RULE
    assert "polarity-routed" in rec_rt["config"]["simulated"]["rule"]
    assert rec_rt["config"]["simulated"]["glacier"] is None  # nothing simulated; all read from stores
    assert rec_rt["input"]["simulations"]["pos_checkpoint"] == str(pos_ckpt.resolve())
    assert rec_rt["input"]["simulations"]["pos_stores"] == [str(pos_root)]
    assert rec_rt["input"]["simulations"]["pos_cache"] == str(pos_cache_dir)
    df_rt = pd.read_parquet(tmp_path / "out_rt" / "ranked.parquet")
    p_top = df_rt[(df_rt["molecule_id"] == "m_pos") & (df_rt["rank"] == 1)].iloc[0]
    n_top = df_rt[(df_rt["molecule_id"] == "m_neg") & (df_rt["rank"] == 1)].iloc[0]
    assert p_top["key"] == keys[0] and p_top["simulated"] == pytest.approx(W.COMBINER["ranker-glacier"]["c"], abs=1e-6)
    assert n_top["key"] == keys[1] and n_top["simulated"] == pytest.approx(W.COMBINER["ranker-glacier"]["c"], abs=1e-6)


def test_entropy_similarity_high_mz_high_entropy_and_degenerate_inputs() -> None:
    """Verify 15 ppm tolerance crossover above 666.7 Da, S >= 3 unweighted branch, and empty/zero/NaN guards."""
    # At 900 Da, 15 ppm = 0.0135 Da > 0.01 Da, so a 0.012 Da gap MUST match; at 200 Da it must NOT match.
    cut_hi, mmz_hi, mw_hi = SIM.peaks_of(np.array([900.000]), np.array([1.0]), 950.0, "[M+H]+")
    assert SIM.entropy_similarity(cut_hi, mmz_hi, mw_hi, np.array([900.012]), np.array([1.0])) == pytest.approx(1.0, abs=1e-12)
    cut_lo, mmz_lo, mw_lo = SIM.peaks_of(np.array([200.000]), np.array([1.0]), 250.0, "[M+H]+")
    assert SIM.entropy_similarity(cut_lo, mmz_lo, mw_lo, np.array([200.012]), np.array([1.0])) == 0.0

    # High-entropy spectrum (25 equal peaks => S = ln(25) = 3.219 >= 3.0, no power reweighting)
    mzs = np.linspace(60.0, 300.0, 25)
    its = np.ones(25, np.float64)
    cut, mmz, mw = SIM.peaks_of(mzs, its, 400.0, "[M+H]+")
    # Partial match on 10 of 25 peaks must match cosine.entropy_similarity exactly
    got = SIM.entropy_similarity(cut, mmz, mw, mzs[:10], its[:10])
    want = COS.entropy_similarity(mzs, its, 400.0, mzs[:10], its[:10], 400.0, tol=SIM.TOL_DA, below_precursor=SIM.BELOW_PRECURSOR)
    assert got == pytest.approx(want, abs=1e-12)
    assert 0.0 < got < 1.0

    # Degenerate simulated inputs: empty, zero, and NaN intensities must return 0.0 without NaN
    assert SIM.entropy_similarity(cut, mmz, mw, np.array([]), np.array([])) == 0.0
    assert SIM.entropy_similarity(cut, mmz, mw, mzs, np.zeros_like(its)) == 0.0
    assert SIM.entropy_similarity(cut, mmz, mw, mzs, np.full_like(its, np.nan)) == 0.0

    # Invalid entropy_weight rejected cleanly
    for bad_w in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="entropy_weight"):
            SIM.spectrum_similarity(cut, mmz, mw, mzs, its, metric="hybrid", entropy_weight=bad_w)


@pytest.mark.slow
def test_routed_cosines_multiprocessing_fork_and_spawn_parity(monkeypatch) -> None:
    """routed_cosines with processes=2 (>1000 rows) matches single-process for both fork and CUDA spawn paths."""
    c_pos = SIM.comparable(np.array([120.0, 140.0]), np.array([1.0, 0.5]), 200.1, "[M+H]+")
    c_neg = SIM.comparable(np.array([100.0 - 2 * SIM.PROTON, 130.0 - 2 * SIM.PROTON]), np.array([1.0, 0.5]), 198.1, "[M-H]-")
    spectra = {
        0: [(*c_pos, "H", ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162)))],
        1: [(*c_neg, "N", ((35.0, 1.0),))],
    }
    pos_sims = {
        20.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.2])), "CCC": (np.array([80.0]), np.array([1.0]))},
        40.0: {"CCO": (np.array([120.0, 140.0]), np.array([0.8, 1.0])), "CCC": (np.array([80.0]), np.array([1.0]))},
        60.0: {"CCO": (np.array([120.0]), np.array([1.0])), "CCC": (np.array([80.0]), np.array([1.0]))},
    }
    neg_sims = {
        "CCO": (np.array([100.0, 130.0]), np.array([1.0, 0.5])),
        "CCC": (np.array([90.0]), np.array([1.0])),
    }
    n = 1050
    mol = np.array([i % 2 for i in range(n)], np.int64)
    smi = np.array(["CCO" if (i % 3) else "CCC" for i in range(n)], object)

    ref = SIM.routed_cosines(mol, smi, spectra, pos_sims, neg_sims, processes=1, metric="hybrid", entropy_weight=0.4)
    monkeypatch.setattr(SIM, "_cuda_initialized", lambda: False)
    fork_out = SIM.routed_cosines(mol, smi, spectra, pos_sims, neg_sims, processes=2, metric="hybrid", entropy_weight=0.4)
    assert np.allclose(fork_out, ref, atol=1e-12, rtol=0.0)

    monkeypatch.setattr(SIM, "_cuda_initialized", lambda: True)
    spawn_out = SIM.routed_cosines(mol, smi, spectra, pos_sims, neg_sims, processes=2, metric="hybrid", entropy_weight=0.4)
    assert np.allclose(spawn_out, ref, atol=1e-12, rtol=0.0)


def test_query_spectra_routed_without_ce_column_and_null_merge(tmp_path: Path) -> None:
    """Spectra files lacking collision_energy_ev run cleanly and honor null_policy='merge204060'."""
    spec_path = tmp_path / "no_ce.parquet"
    pd.DataFrame([
        {"molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    specs, counts = SIM.query_spectra_routed(spec_path, ["m1"], null_policy="merge204060", energy_match=True)
    assert counts["has_collision_energy_col"] is False
    assert counts["compared_pos"] == 1
    assert specs[0][0][4] == "H"
    assert specs[0][0][5] == SIM.ENVEDA_MERGE_WEIGHTS

    pos_sims = {
        20.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.5]))},
        40.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.5]))},
        60.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.5]))},
    }
    out = SIM.routed_cosines(np.array([0], np.int64), np.array(["CCO"], object), specs, pos_sims, {}, processes=1, metric="entropy")
    assert out[0] == pytest.approx(1.0, abs=1e-12)


def test_routed_pos_simulations_without_pos_checkpoint_and_base_reuse(tmp_path: Path, monkeypatch) -> None:
    """Verify Findings #1 & #2: pos_simulations honored when pos_checkpoint is None, and base-reuse passes full `of` + keeps ext_info."""
    pytest.importorskip("rdkit")
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import scorers as SR

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    pd.DataFrame([
        {"molecule_id": "m_pos", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "collision_energy_ev": [60.0], "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg", "spectrum_id": "s2", "adduct": "[M-H]-", "precursor_mz": 198.1,
         "collision_energy_ev": [35.0], "ms2_mzs": [100.0 - 2 * SIM.PROTON, 130.0 - 2 * SIM.PROTON], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    # m_neg has only smis[1]; m_pos has both smis[0] and smis[1] so base-reuse has a non-empty `extra` ({smis[0]})
    cand_rows = []
    for mid, subset in (("m_neg", [1]), ("m_pos", [0, 1])):
        for r_idx, i in enumerate(subset):
            row = {"molecule_id": mid, "formula_key": np.uint64(1), "formula_rank": np.int32(r_idx + 1),
                   "formula_llr": 0.0, "key": keys[i], "smiles": smis[i], "pmid_count": np.int32(0), "patent_count": np.int32(0),
                   "n_taxa": np.int32(0), **{f: False for f in SC.ANNOTATION_FLAGS}}
            row["in_coconut"] = True
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m_neg", "status": "ok"}, {"molecule_id": "m_pos", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    def write_store(d: Path, ev: float, peaks_by_smi: dict) -> None:
        d.mkdir(parents=True, exist_ok=True)
        ss = list(peaks_by_smi)
        kk = [ST.competition_key(s) for s in ss]
        t = pa.table({
            "molecule_key": pa.array(kk, pa.string()),
            "smiles": pa.array(ss, pa.string()),
            "glacier_smiles": pa.array(ss, pa.string()),
            "adduct": pa.array(["[M+H]+"] * len(ss), pa.string()),
            "energy": pa.array([ev] * len(ss), pa.float64()),
            "instrument": pa.array(["QTOF"] * len(ss), pa.string()),
            "mz": pa.array([np.array(peaks_by_smi[s][0], np.float32) for s in ss], pa.list_(pa.float32())),
            "intensity": pa.array([np.array(peaks_by_smi[s][1], np.float32) for s in ss], pa.list_(pa.float32())),
            "peaks_merged": pa.array([len(peaks_by_smi[s][0]) for s in ss], pa.int32()),
            "error": pa.array([""] * len(ss), pa.string()),
        }).replace_schema_metadata({"glacier_sha256": rel_sha, "adduct": "[M+H]+", "energy": str(float(ev)), "instrument": "QTOF"})
        pq.write_table(t, d / "part-00000.parquet")
        (d / "record.json").write_text(json.dumps({"contract": "simulations/v1", "checkpoint_sha256": rel_sha, "adduct": "[M+H]+", "energy_ev": ev, "instrument": "QTOF"}))

    rel_store = tmp_path / "rel_store"
    write_store(rel_store, 35.0, {smis[1]: ([100.0, 130.0], [1.0, 0.5])})
    pos_only_store = tmp_path / "pos_only_store"
    write_store(pos_only_store / "QTOF" / "e60", 60.0, {smis[0]: ([120.0, 140.0], [1.0, 0.5]), smis[1]: ([55.0], [1.0])})

    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(3, np.float64), np.array([False, False]), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))

    # Case A (Finding #1): pos_checkpoint=None + glacier_pos_simulations=[pos_only_store] MUST read pos_only_store (not silently overwrite with base_stores)
    rec_a = IR.run(cand_dir, spec_path, tmp_path / "out_a", reference=None, weights="ranker-glacier",
                   simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
                   glacier_pos_simulations=[pos_only_store], glacier_energy_match=True)
    assert rec_a["config"]["simulated"]["pos_stores"] == [str(pos_only_store)]
    assert rec_a["config"]["simulated"]["pos_simulations_by_energy"]["60.0"]["from_stores"] == 2
    assert rec_a["config"]["simulated"]["pos_simulations_by_energy"]["60.0"]["simulated"] == 0

    # Case B (Finding #2): base-reuse branch (pos_checkpoint=None, pos_simulations=None, energy_match=False, entropy metric)
    # smis[1] is already in neg_sims from rel_store; extra={smis[0]} triggers simulate_missing with of=2 (not len(extra)=1!)
    fake_ckpt = tmp_path / "base.ckpt"
    fake_ckpt.write_bytes(b"base")
    seen_of: list[int] = []

    def fake_sim_missing(missing, ckpt, expected_sha, **kwargs):
        seen_of.append(int(kwargs["of"]))
        return {s: (np.array([120.0, 140.0], np.float32), np.array([1.0, 0.5], np.float32)) for s in missing}, {"simulated_here": len(missing)}

    monkeypatch.setattr(SIM, "simulate_missing", fake_sim_missing)
    rec_b = IR.run(cand_dir, spec_path, tmp_path / "out_b", reference=None, weights="ranker-glacier",
                   simulations=[rel_store], glacier=fake_ckpt, simulation_cache=False, processes=1, log=lambda *a: None,
                   glacier_metric="entropy")
    assert seen_of == [2]
    p35 = rec_b["config"]["simulated"]["pos_simulations_by_energy"]["35.0"]
    assert p35["reused_base"] is True and p35["reused_from_neg"] == 1
    assert p35["extra"]["simulated"] == 1
    assert rec_b["config"]["simulated"]["glacier"] == str(fake_ckpt)


def test_stage_routed_upfront_validation_and_cli_parsing(tmp_path: Path, monkeypatch) -> None:
    """Verify Finding #3 upfront validation errors and stage.main() CLI wiring for all 10 --glacier-* flags."""
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    pd.DataFrame([{"molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
                   "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]}]).to_parquet(spec_path, index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    with pytest.raises(ValueError, match="glacier_metric"):
        IR.run(cand_dir, spec_path, tmp_path / "o1", reference=None, glacier_metric="bogus")
    with pytest.raises(ValueError, match="glacier_metric_scope"):
        IR.run(cand_dir, spec_path, tmp_path / "o2", reference=None, glacier_metric_scope="bogus")
    with pytest.raises(ValueError, match="glacier_null_energy"):
        IR.run(cand_dir, spec_path, tmp_path / "o3", reference=None, glacier_null_energy="bogus")
    with pytest.raises(ValueError, match="glacier_merge_mode"):
        IR.run(cand_dir, spec_path, tmp_path / "o4", reference=None, glacier_merge_mode="bogus")
    with pytest.raises(ValueError, match="glacier_entropy_weight"):
        IR.run(cand_dir, spec_path, tmp_path / "o5", reference=None, glacier_entropy_weight=float("nan"))
    with pytest.raises(ValueError, match="glacier_entropy_weight"):
        IR.run(cand_dir, spec_path, tmp_path / "o6", reference=None, glacier_entropy_weight=1.5)
    with pytest.raises(FileNotFoundError, match="positive GLACIER checkpoint"):
        IR.run(cand_dir, spec_path, tmp_path / "o7", reference=None, glacier_pos_checkpoint=tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="requires? glacier_energy_match=True"):
        IR.run(cand_dir, spec_path, tmp_path / "o8", reference=None, glacier_null_energy="merge204060")
    with pytest.raises(ValueError, match="requires? glacier_energy_match=True"):
        IR.run(cand_dir, spec_path, tmp_path / "o9", reference=None, glacier_merge_mode="equal")
    with pytest.raises(ValueError, match="routed GLACIER options require"):
        IR.run(cand_dir, spec_path, tmp_path / "o10", reference=None, weights="formula-only", glacier_metric="entropy")

    # CLI wiring check for all 10 --glacier-* flags in stage.main()
    captured: dict = {}

    def fake_run(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(IR, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        [
            "stage.py",
            "--candidates", str(cand_dir),
            "--spectra", str(spec_path),
            "--out", str(tmp_path / "cli_out"),
            "--no-library",
            "--set", "glacier_pos_checkpoint=/tmp/s2.pt",
            "--set", "glacier_pos_simulations=/tmp/st1,/tmp/st2",
            "--set", "glacier_pos_instrument=Orbitrap",
            "--set", "glacier_pos_cache=/tmp/pcache",
            "--set", "glacier_energy_match=true",
            "--set", "glacier_null_energy=merge204060",
            "--set", "glacier_merge_mode=equal",
            "--set", "glacier_metric=hybrid",
            "--set", "glacier_metric_scope=pos_only",
            "--set", "glacier_entropy_weight=0.35",
        ],
    )
    IR.main()
    kw = captured["kwargs"]
    assert kw["glacier_pos_checkpoint"] == "/tmp/s2.pt"
    assert kw["glacier_pos_simulations"] == ["/tmp/st1", "/tmp/st2"]
    assert kw["glacier_pos_instrument"] == "Orbitrap"
    assert kw["glacier_pos_cache"] == "/tmp/pcache"
    assert kw["glacier_energy_match"] is True
    assert kw["glacier_null_energy"] == "merge204060"
    assert kw["glacier_merge_mode"] == "equal"
    assert kw["glacier_metric"] == "hybrid"
    assert kw["glacier_metric_scope"] == "pos_only"
    assert kw["glacier_entropy_weight"] == pytest.approx(0.35)
