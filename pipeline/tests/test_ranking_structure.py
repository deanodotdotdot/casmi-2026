"""Unit and CPU-parity tests for Track 1: Molecule-Grouped Multi-Energy GLACIER Batching."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer import structures as ST
from pipeline.glacier import timstof as T
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import scorers as SR
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import weights as W
from pipeline.paths import INPUTS

S3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
LEGACY_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"

QUIET = dict(log=lambda *a: None)


def _assert_sim_close(got: tuple[np.ndarray, np.ndarray], ref: tuple[np.ndarray, np.ndarray], atol: float = 1e-6) -> None:
    gmz, git = got
    rmz, rit = ref
    assert len(gmz) == len(rmz), f"peak count mismatch: {len(gmz)} vs {len(rmz)}"
    if len(gmz):
        assert np.allclose(gmz, rmz, atol=1e-6, rtol=0.0)
        assert np.allclose(git, rit, atol=atol, rtol=0.0)


@pytest.mark.slow
def test_simulate_missing_multi_cpu_parity_pos_and_neg_and_features_once(monkeypatch) -> None:
    """Exact CPU parity vs single-call simulate_missing for BOTH s3_arm3 multi-energy positive and s2_neg
    multi-adduct/multi-energy negative, AND verifies features_of() is called strictly once per unique valid SMILES."""
    pytest.importorskip("rdkit")
    if not (S3_CKPT.exists() and S2_NEG_CKPT.exists()):
        pytest.skip("installed s3_arm3.pt / s2_neg.pt checkpoints not found")

    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"]  # aspirin, acetaminophen
    orig_features_of = T.features_of
    calls: list[str] = []

    def counting_features_of(s: str, *args, **kwargs):
        calls.append(s)
        return orig_features_of(s, *args, **kwargs)

    monkeypatch.setattr(T, "features_of", counting_features_of)

    # 1. Positive [M+H]+ multi-energy (20, 40, 60 eV) on s3_arm3.pt
    pos_jobs = {
        ("[M+H]+", 20.0, "timsTOF"): smis,
        ("[M+H]+", 40.0, "timsTOF"): smis,
        ("[M+H]+", 60.0, "timsTOF"): smis,
    }
    calls.clear()
    multi_pos, cnt_pos = SIM.simulate_missing_multi(
        pos_jobs, S3_CKPT, None, processes=1, threads=2, device="cpu", **QUIET,
    )
    assert cnt_pos["total_jobs"] == 6
    assert cnt_pos["unique_smiles"] == 2
    assert cnt_pos["settings"] == 3
    assert cnt_pos["raised"] == 0
    assert len(calls) == 2, f"expected features_of() strictly once per unique SMILES (2), got {len(calls)}"

    for (ad, ev, inst), s_list in pos_jobs.items():
        ref_out, _ = SIM.simulate_missing(
            s_list, S3_CKPT, None, processes=1, threads=2, device="cpu",
            adduct=ad, energy=ev, instrument=inst, **QUIET,
        )
        for s in s_list:
            assert len(multi_pos[(ad, ev, inst)][s][0]) > 0
            _assert_sim_close(multi_pos[(ad, ev, inst)][s], ref_out[s], atol=1e-6)

    # 2. Negative multi-adduct & multi-energy on s2_neg.pt
    neg_jobs = {
        ("[M-H]-", 35.0, "timsTOF"): smis,
        ("[M+CH2O2-H]-", 20.0, "timsTOF"): smis,
        ("[M+CH2O2-H]-", 60.0, "timsTOF"): smis,
        ("[M+Cl]-", 40.0, "timsTOF"): [smis[0]],
    }
    calls.clear()
    multi_neg, cnt_neg = SIM.simulate_missing_multi(
        neg_jobs, S2_NEG_CKPT, None, processes=1, threads=2, device="cpu", **QUIET,
    )
    assert cnt_neg["total_jobs"] == 7
    assert cnt_neg["unique_smiles"] == 2
    assert cnt_neg["settings"] == 4
    assert cnt_neg["raised"] == 0
    assert len(calls) == 2, f"expected features_of() strictly once per unique SMILES (2), got {len(calls)}"

    for (ad, ev, inst), s_list in neg_jobs.items():
        ref_out, _ = SIM.simulate_missing(
            s_list, S2_NEG_CKPT, None, processes=1, threads=2, device="cpu",
            adduct=ad, energy=ev, instrument=inst, **QUIET,
        )
        for s in s_list:
            assert len(multi_neg[(ad, ev, inst)][s][0]) > 0
            _assert_sim_close(multi_neg[(ad, ev, inst)][s], ref_out[s], atol=1e-6)

    # 3. Batched GPU-layout execution (_simulate_multi_buckets with batch_size=8):
    #    - bit-for-bit identical to model.predict_mol() on the exact same multi-setting batch;
    #    - cosine >= 0.9999 vs single-call batch_size=1 (matching Graphormer fp32 batch-padding behavior);
    #    - calls features_of() strictly once per unique SMILES even when batch_size=2 splits a molecule across batches!
    model_neg = T.load_checkpoint(S2_NEG_CKPT, threads=2, device="cpu")
    mol_jobs = [
        (smis[0], [("[M-H]-", 35.0, "timsTOF"), ("[M+CH2O2-H]-", 20.0, "timsTOF"), ("[M+CH2O2-H]-", 60.0, "timsTOF"), ("[M+Cl]-", 40.0, "timsTOF")]),
        (smis[1], [("[M-H]-", 35.0, "timsTOF"), ("[M+CH2O2-H]-", 20.0, "timsTOF"), ("[M+CH2O2-H]-", 60.0, "timsTOF")]),
    ]
    calls.clear()
    batched_rows = SIM._simulate_multi_buckets(model_neg, mol_jobs, device="cpu", batch_size=8, is_timstof=True)
    assert len(calls) == 2
    assert len(batched_rows) == 7
    for st, (s, gs, mz, it, merged, err) in batched_rows:
        assert err == "" and len(mz) > 0
        rmz, rit = multi_neg[st][s]
        w = np.sqrt(rit)
        cos_sim = SIM.cosine(1500.0, rmz, w / np.linalg.norm(w), mz, it)
        assert cos_sim >= 0.9999, f"batched vs single cosine drift on {(st, s)}: {cos_sim}"

    # Bit-for-bit match against model.predict_mol() on the exact same multi-setting batch
    batch_items = [
        (T.simulable_smiles(s, st[0]), orig_features_of(T.simulable_smiles(s, st[0])), st)
        for s, sts in mol_jobs for st in sts
    ]
    got_prepared = SIM._run_prepared_multi_batch(model_neg, batch_items, device="cpu", is_timstof=True)
    pm_ref = model_neg.predict_mol(
        [x[0] for x in batch_items], [x[2][1] for x in batch_items],
        [x[2][0] for x in batch_items], "cpu", [x[2][2] for x in batch_items],
    )
    from pipeline.glacier import merge_rows, strongest
    for j, (gmz, git, _) in enumerate(got_prepared):
        spec = pm_ref["spec"][j].detach().cpu().numpy().astype(np.float64)
        rmz, rit = strongest(*merge_rows(spec[:, 0], spec[:, 1], float(model_neg.upper_limit), int(model_neg.num_bins)))
        _assert_sim_close((gmz, git), (rmz, rit), atol=1e-7)

    # Split across small batch_size=2 (4 settings of smis[0] span 2 batches) -> STILL strictly 2 features_of() calls!
    calls.clear()
    split_rows = SIM._simulate_multi_buckets(model_neg, mol_jobs, device="cpu", batch_size=2, is_timstof=True)
    assert len(calls) == 2
    assert len(split_rows) == 7


@pytest.mark.slow
def test_simulate_missing_multi_legacy_checkpoint_parity(monkeypatch) -> None:
    """simulate_missing_multi also matches legacy glacier_msg.ckpt (is_timstof=False) with features_of() called once."""
    pytest.importorskip("rdkit")
    if not LEGACY_CKPT.exists():
        pytest.skip("installed glacier_msg.ckpt not found")

    smis = ["CC(=O)Oc1ccccc1C(=O)O"]
    orig_features_of = T.features_of
    calls: list[str] = []
    monkeypatch.setattr(T, "features_of", lambda s, *a, **k: (calls.append(s), orig_features_of(s, *a, **k))[1])

    jobs = {
        ("[M+H]+", 20.0, "QTOF"): smis,
        ("[M+H]+", 35.0, "QTOF"): smis,
    }
    got, cnt = SIM.simulate_missing_multi(jobs, LEGACY_CKPT, None, processes=1, threads=2, device="cpu", **QUIET)
    assert cnt["total_jobs"] == 2 and cnt["unique_smiles"] == 1 and cnt["raised"] == 0
    assert len(calls) == 1
    for (ad, ev, inst), s_list in jobs.items():
        ref, _ = SIM.simulate_missing(s_list, LEGACY_CKPT, None, processes=1, threads=2, device="cpu", adduct=ad, energy=ev, instrument=inst, **QUIET)
        _assert_sim_close(got[(ad, ev, inst)][smis[0]], ref[smis[0]], atol=1e-6)


def test_simulate_missing_multi_pre_gpu_guards_fallback_and_max_raised_share(tmp_path: Path, monkeypatch) -> None:
    """Pre-GPU guards filter ferrocene / deg>=8 / <3 atoms / 0 bonds BEFORE features_of and GPU;
    single-job fallback isolates failing jobs without recomputing features_of; max_raised_share enforces limit
    after caching non-raised rows."""
    pytest.importorskip("rdkit")
    import torch

    class _StubEnc:
        class _GNF:
            degree_encoder = torch.nn.Embedding(8, 4)

        class _GAB:
            spatial_pos_encoder = torch.nn.Embedding(1025, 2)

        graph_node_feature = _GNF()
        graph_attn_bias = _GAB()

    class _StubModel:
        root_module = _StubEnc()
        own_encoder = False
        adduct_embedder = torch.zeros(14, 2)
        instrument_embedder = torch.zeros(4, 2)
        inten_instruments = ("Orbitrap", "QTOF", "timsTOF")
        upper_limit = 1500.0
        num_bins = 15000

    ferrocene = "C12C3C4C5C1[Fe]23456789C1C6C7C8C91"
    fe_deg8 = "C[Fe](C)(C)(C)(C)(C)(C)C"
    ccl4 = "ClC(Cl)(Cl)Cl"
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    paracetamol = "CC(=O)Nc1ccc(O)cc1"

    feat_calls: list[str] = []
    orig_features_of = T.features_of

    def tracked_features_of(s: str, *a, **k):
        feat_calls.append(s)
        return orig_features_of(s, *a, **k)

    monkeypatch.setattr(T, "features_of", tracked_features_of)

    batch_calls: list[list[tuple[str, tuple[str, float, str]]]] = []

    def fake_run_batch(model, items, device, is_timstof):
        batch_calls.append([(c, st) for c, _, st in items])
        # Trigger a deterministic failure on one specific (molecule, setting) to exercise single-job fallback
        for c, _, st in items:
            if c == T.simulable_smiles(paracetamol, "[M-H]-") and st == ("[M+CH2O2-H]-", 60.0, "timsTOF"):
                raise RuntimeError("injected-bad-job")
        # Return valid synthetic spectra
        return [(np.array([100.0 + st[1]], np.float64), np.array([1.0], np.float64), 1) for _, _, st in items]

    monkeypatch.setattr(SIM, "_run_prepared_multi_batch", fake_run_batch)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # 1. Pre-GPU guards + fallback + strict once-per-SMILES features_of()
    settings_2 = [("[M-H]-", 35.0, "timsTOF"), ("[M+CH2O2-H]-", 60.0, "timsTOF")]
    mol_jobs = [
        (aspirin, settings_2),
        (paracetamol, settings_2),
        (ccl4, [("[M-H]-", 35.0, "timsTOF")]),
        (ferrocene, settings_2),
        (fe_deg8, settings_2),
        ("C", settings_2),
        ("CC", settings_2),
        ("C.C.C", settings_2),
        ("not a smiles", settings_2),
    ]
    rows = SIM._simulate_multi_buckets(_StubModel(), mol_jobs, device="cuda:0", batch_size=8, is_timstof=True)

    # features_of() called strictly once for each of the 3 valid molecules (aspirin, paracetamol, ccl4) — NEVER for bad ones or during fallback!
    assert len(feat_calls) == 3
    by_key = {(st, r[0]): r for st, r in rows}
    # All blocked structures returned empty with no error
    for bad in (ferrocene, fe_deg8, "C", "CC", "C.C.C", "not a smiles"):
        for st in settings_2:
            r = by_key[(st, bad)]
            assert len(r[2]) == 0 and r[5] == ""
    # Valid structures succeeded except the single injected failing job
    assert by_key[(("[M-H]-", 35.0, "timsTOF"), aspirin)][5] == ""
    assert by_key[(("[M+CH2O2-H]-", 60.0, "timsTOF"), aspirin)][5] == ""
    assert by_key[(("[M-H]-", 35.0, "timsTOF"), ccl4)][5] == ""
    assert by_key[(("[M-H]-", 35.0, "timsTOF"), paracetamol)][5] == ""
    assert "injected-bad-job" in by_key[(("[M+CH2O2-H]-", 60.0, "timsTOF"), paracetamol)][5]
    # Verify batch was attempted first (>1 item) and then fell back to 1-item calls
    assert any(len(b) > 1 for b in batch_calls)
    assert any(len(b) == 1 for b in batch_calls)

    # 2. Size-tier separation check: <=60, 61..75, and >75 heavy atoms must NEVER mix in one bucket
    big65 = "C" * 65
    big80 = "C" * 80
    batch_calls.clear()
    feat_calls.clear()
    SIM._simulate_multi_buckets(
        _StubModel(),
        [
            (aspirin, [("[M+H]+", 20.0, "timsTOF"), ("[M+H]+", 40.0, "timsTOF")]),
            (big65, [("[M+H]+", 20.0, "timsTOF"), ("[M+H]+", 40.0, "timsTOF")]),
            (big80, [("[M+H]+", 20.0, "timsTOF"), ("[M+H]+", 40.0, "timsTOF")]),
        ],
        device="cuda:0", batch_size=32, is_timstof=True,
    )
    assert len(feat_calls) == 3
    assert len(batch_calls) == 3  # 3 distinct size tiers -> 3 separate batches!
    assert all(len(b) == 2 for b in batch_calls)

    # 3. max_raised_share & cache persistence in simulate_missing_multi
    fake_ckpt = tmp_path / "fake_ts.pt"
    fake_ckpt.write_bytes(b"fake-ts")
    monkeypatch.setattr(T, "is_timstof_checkpoint", lambda p: True)
    monkeypatch.setattr(T, "load_checkpoint", lambda p, threads=4, device="cpu": _StubModel())

    c1, c2 = tmp_path / "cache_mh35", tmp_path / "cache_fa60"
    jobs_err = {
        ("[M-H]-", 35.0, "timsTOF"): [aspirin, paracetamol],
        ("[M+CH2O2-H]-", 60.0, "timsTOF"): [aspirin, paracetamol],
    }
    # 1 of 4 raised = 25% > 1% -> raises RuntimeError AFTER caching the 3 good rows
    with pytest.raises(RuntimeError, match="raised"):
        SIM.simulate_missing_multi(
            jobs_err, fake_ckpt, None, processes=1, device="cpu",
            caches={("[M-H]-", 35.0, "timsTOF"): c1, ("[M+CH2O2-H]-", 60.0, "timsTOF"): c2},
            max_raised_share=0.01, **QUIET,
        )
    # Non-raised rows were cached before raising!
    got_c1 = SIM.store_lookup([c1], {aspirin, paracetamol}, adduct="[M-H]-", energy=35.0, instrument="timsTOF")
    got_c2 = SIM.store_lookup([c2], {aspirin, paracetamol}, adduct="[M+CH2O2-H]-", energy=60.0, instrument="timsTOF")
    assert set(got_c1) == {aspirin, paracetamol}
    assert set(got_c2) == {aspirin}

    # Same 1 raised job with of_by_setting=100 each (1/200 = 0.5% <= 1%) passes cleanly
    out_ok, cnt_ok = SIM.simulate_missing_multi(
        jobs_err, fake_ckpt, None, processes=1, device="cpu",
        of_by_setting={("[M-H]-", 35.0, "timsTOF"): 100, ("[M+CH2O2-H]-", 60.0, "timsTOF"): 100},
        max_raised_share=0.01, **QUIET,
    )
    assert cnt_ok["raised"] == 1 and cnt_ok["raised_share_of"] == 200
    assert len(out_ok[("[M+CH2O2-H]-", 60.0, "timsTOF")][paracetamol][0]) == 0
    assert len(out_ok[("[M+CH2O2-H]-", 60.0, "timsTOF")][aspirin][0]) == 1


def test_glacier_routed_uses_single_multi_call_per_checkpoint_and_caches(tmp_path: Path, monkeypatch) -> None:
    """scorers.glacier_routed groups multi-energy pos (s3_arm3) and multi-adduct/energy neg (s2_neg) into ONE
    simulate_missing_multi call per checkpoint, writes per-setting cache shards, and hits 100% cache on rerun."""
    pytest.importorskip("rdkit")

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    pd.DataFrame([
        # m_pos with null CE under merge204060 -> needs 3 pos energies (20, 40, 60 eV)
        {"molecule_id": "m_pos", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "collision_energy_ev": None, "instrument_type": "timsTOF",
         "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
        # m_neg_fa with [20, 60] eV formate + m_neg_mh with 35 eV [M-H]- -> needs 3 neg settings
        {"molecule_id": "m_neg_fa", "spectrum_id": "s2", "adduct": "[M+CH2O2-H]-", "precursor_mz": 198.1 + SIM.HCOOH,
         "collision_energy_ev": [20.0, 60.0], "instrument_type": "timsTOF",
         "ms2_mzs": [115.0, 165.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg_mh", "spectrum_id": "s3", "adduct": "[M-H]-", "precursor_mz": 198.1,
         "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
         "ms2_mzs": [110.0, 150.0], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    cand_rows = []
    for mid in ("m_neg_fa", "m_neg_mh", "m_pos"):
        for i, (k, s) in enumerate(zip(keys, smis)):
            row = {"molecule_id": mid, "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
                   "formula_llr": 0.0, "key": k, "smiles": s, "pmid_count": np.int32(0), "patent_count": np.int32(0),
                   "n_taxa": np.int32(0), **{f: False for f in SC.ANNOTATION_FLAGS}}
            row["in_coconut"] = True
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": m, "status": "ok"} for m in ("m_neg_fa", "m_neg_mh", "m_pos")]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    pos_ckpt = tmp_path / "s3_arm3.pt"
    pos_ckpt.write_bytes(b"pos-bytes")
    neg_ckpt = tmp_path / "s2_neg.pt"
    neg_ckpt.write_bytes(b"neg-bytes")

    multi_calls: list[tuple[str, dict]] = []

    def fake_multi(jobs_by_setting, checkpoint, expected_sha256, caches=None, keys=None, **kwargs):
        multi_calls.append((Path(checkpoint).name, {k: sorted(v) for k, v in jobs_by_setting.items()}))
        out = {}
        by_set = {}
        for st, s_list in jobs_by_setting.items():
            ad, ev, inst = st
            out[st] = {s: (np.array([120.0, 140.0]), np.array([1.0, 0.5])) for s in s_list}
            if caches and caches.get(st) is not None:
                rows_c = [(s, s, np.array([120.0, 140.0]), np.array([1.0, 0.5]), 2, "") for s in s_list]
                SIM.append_to_store(caches[st], rows_c, keys=keys or {}, glacier_sha256=expected_sha256, adduct=ad, energy=ev, instrument=inst)
            by_set[f"{ad}|{inst}|{ev:g}"] = {"simulated_here": len(s_list), "empty": 0, "raised": 0, "first_error": None, "cached": len(s_list)}
        return out, {"unique_smiles": len(set().union(*jobs_by_setting.values())), "seconds": 0.1, "by_setting": by_set}

    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(6, np.float64), np.zeros(3, bool), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    monkeypatch.setattr(SIM, "simulate_missing_multi", fake_multi)
    monkeypatch.setattr(SIM, "simulate_missing", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should have used simulate_missing_multi")))

    pos_cache = tmp_path / "pos_cache"
    neg_cache = tmp_path / "neg_cache"
    IR.run(
        cand_dir, spec_path, tmp_path / "out1", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_cache=pos_cache, glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_cache=neg_cache, glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy", glacier_energy_match=True, glacier_null_energy="merge204060",
        glacier_metric="hybrid",
    )
    # Exactly 2 calls total: 1 for s2_neg.pt (3 settings) and 1 for s3_arm3.pt (3 settings)
    assert len(multi_calls) == 2
    by_ckpt = dict(multi_calls)
    assert set(by_ckpt["s2_neg.pt"]) == {("[M-H]-", 35.0, "timsTOF"), ("[M+CH2O2-H]-", 20.0, "timsTOF"), ("[M+CH2O2-H]-", 60.0, "timsTOF")}
    assert set(by_ckpt["s3_arm3.pt"]) == {("[M+H]+", 20.0, "timsTOF"), ("[M+H]+", 40.0, "timsTOF"), ("[M+H]+", 60.0, "timsTOF")}

    # Second run hits 100% cache -> 0 new simulation calls!
    IR.run(
        cand_dir, spec_path, tmp_path / "out2", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_cache=pos_cache, glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_cache=neg_cache, glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy", glacier_energy_match=True, glacier_null_energy="merge204060",
        glacier_metric="hybrid",
    )
    assert len(multi_calls) == 2


@pytest.mark.slow
def test_simulate_missing_multi_multiprocess_cpu_and_multi_gpu_sharding(tmp_path: Path, monkeypatch) -> None:
    """Verify multi-process CPU parity (processes=2), empty-input fast path, upfront setting validation,
    and 2-GPU molecule-grouped round-robin sharding (keeping all settings of a SMILES on the same GPU worker
    with TF32 disabled)."""
    pytest.importorskip("rdkit")
    import torch

    # 1. Empty input fast path (does not even touch checkpoint!)
    out_e, cnt_e = SIM.simulate_missing_multi(
        {("[M+H]+", 20.0, "timsTOF"): [], ("[M+H]+", 40.0, "timsTOF"): []},
        tmp_path / "does_not_exist.pt", None, device="cpu", **QUIET,
    )
    assert out_e == {("[M+H]+", 20.0, "timsTOF"): {}, ("[M+H]+", 40.0, "timsTOF"): {}}
    assert cnt_e["total_jobs"] == 0 and cnt_e["seconds"] == 0.0

    # 2. Upfront setting validation (bad energy, bad adduct)
    fake_ckpt = tmp_path / "fake.pt"
    fake_ckpt.write_bytes(b"fake")
    monkeypatch.setattr(T, "is_timstof_checkpoint", lambda p: True)
    with pytest.raises(ValueError, match="collision energy"):
        SIM.simulate_missing_multi({("[M+H]+", -5.0, "timsTOF"): ["CCO"]}, fake_ckpt, None, device="cpu", **QUIET)
    with pytest.raises(ValueError, match="unsupported"):
        SIM.simulate_missing_multi({("[M+ZZZ]+", 35.0, "timsTOF"): ["CCO"]}, fake_ckpt, None, device="cpu", **QUIET)

    # 3. 2-GPU molecule-grouped sharding & TF32 disabled check (via stubbed spawn Pool)
    captured_args: list[tuple] = []

    class _FakePool:
        def __init__(self, n):
            self.n = n

        def map(self, fn, worker_args):
            assert fn is SIM._simulate_gpu_multi_shard
            captured_args.extend(worker_args)
            res = []
            for ck, dev, shard, bs, th in worker_args:
                chunk = []
                for smi, sts in shard:
                    for st in sts:
                        chunk.append((st, (smi, smi, np.array([100.0]), np.array([1.0]), 1, "")))
                res.append(chunk)
            return res

        def close(self):
            pass

        def join(self):
            pass

    class _FakeCtx:
        def Pool(self, n):
            return _FakePool(n)

    smis_many = [f"{'C' * (3 + (i % 10))}O" if i < 10 else f"C{'C' * (i % 7)}N{'C' * (i // 7)}" for i in range(40)]
    smis_many = list(dict.fromkeys(smis_many))
    jobs_gpu = {
        ("[M+H]+", 20.0, "timsTOF"): smis_many,
        ("[M+H]+", 40.0, "timsTOF"): smis_many,
        ("[M+H]+", 60.0, "timsTOF"): smis_many,
    }
    monkeypatch.setattr(SIM, "_resolve_device", lambda d: "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(SIM.mp, "get_context", lambda name: _FakeCtx())

    out_g, cnt_g = SIM.simulate_missing_multi(jobs_gpu, fake_ckpt, None, device="auto", batch_size=16, **QUIET)
    assert cnt_g["gpus"] == 2
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert len(captured_args) == 2
    # Every SMILES appears in EXACTLY ONE GPU shard with ALL 3 energies attached (zero cross-GPU duplication!)
    shard0_smis = {s for s, _ in captured_args[0][2]}
    shard1_smis = {s for s, _ in captured_args[1][2]}
    assert shard0_smis.isdisjoint(shard1_smis)
    assert shard0_smis | shard1_smis == set(smis_many)
    for _, _, shard, bs, _ in captured_args:
        assert bs == 16
        assert all(len(sts) == 3 for _, sts in shard)
    assert all(len(out_g[st]) == len(smis_many) for st in jobs_gpu)

    # 4. Multi-process CPU (processes=2) matches single-process CPU on real checkpoint when installed
    monkeypatch.undo()
    if S3_CKPT.exists():
        smis_mp = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"]
        jobs_mp = {("[M+H]+", 20.0, "timsTOF"): smis_mp, ("[M+H]+", 60.0, "timsTOF"): smis_mp}
        r1, _ = SIM.simulate_missing_multi(jobs_mp, S3_CKPT, None, processes=1, threads=2, device="cpu", **QUIET)
        r2, _ = SIM.simulate_missing_multi(jobs_mp, S3_CKPT, None, processes=2, threads=2, device="cpu", **QUIET)
        for st in jobs_mp:
            for s in smis_mp:
                _assert_sim_close(r2[st][s], r1[st][s], atol=1e-6)

