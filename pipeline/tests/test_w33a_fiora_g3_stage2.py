"""Unit tests for Wave 33A (`w33a-fiora-g3-stage2-timstof`) Stage-2 Fine-Tune, 50/50 Ensemble & Phase-3 Wiring."""
from __future__ import annotations

import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
import pytest

from pipeline.fiora_g3.chemistry import ADDUCT_TO_ID, INSTRUMENT_TO_ID
from pipeline.fiora_g3.model import FioraG3Config, FioraG3Model, TRACKED_MODULES
from pipeline.results.w33a_fiora_g3_stage2_timstof import colab_run_w33a as CR
from pipeline.results.w33a_fiora_g3_stage2_timstof import eval_w33a_gpu as EV
from pipeline.results.w33a_fiora_g3_stage2_timstof import train_w33a_stage2 as TR


def _tiny_cfg() -> FioraG3Config:
    return FioraG3Config(
        d_model=48,
        d_edge=24,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_film=16,
        d_frag=48,
        n_frag_layers=2,
        n_frag_heads=4,
        d_frag_ff=64,
        max_frags=64,
        max_spd=8,
        dropout=0.0,
    )


def test_w33a_param_groups_cover_all_22_modules_and_boost_small_lookups() -> None:
    """All trainable params are assigned disjointly and slow (45x) / med (16x) lookup tables + Stage-1.5 projections work."""
    m = FioraG3Model(_tiny_cfg())
    groups = TR.build_w33a_param_groups(
        m, lr=1.2e-4, slow_emb_lr_mult=45.0, cond_emb_lr_mult=16.0, cond_mlp_lr_mult=2.5, node_edge_lr_mult=6.0
    )
    by_name = {g["name"]: g for g in groups}
    assert "slow_lookup_emb" in by_name and "med_lookup_emb" in by_name
    assert by_name["slow_lookup_emb"]["lr"] == pytest.approx(1.2e-4 * 45.0)
    assert by_name["slow_lookup_emb"]["weight_decay"] == 0.0
    assert by_name["med_lookup_emb"]["lr"] == pytest.approx(1.2e-4 * 16.0)
    assert by_name["med_lookup_emb"]["weight_decay"] == 0.0

    slow_ids = {id(p) for p in by_name["slow_lookup_emb"]["params"]}
    for pref in TR.SLOW_LOOKUP_PREFIXES:
        matched = [p for n, p in m.named_parameters() if n.startswith(pref)]
        assert matched and all(id(p) in slow_ids for p in matched), f"{pref} missing from slow_lookup_emb"

    med_ids = {id(p) for p in by_name["med_lookup_emb"]["params"]}
    for pref in TR.MED_LOOKUP_PREFIXES:
        matched = [p for n, p in m.named_parameters() if n.startswith(pref)]
        assert matched and all(id(p) in med_ids for p in matched), f"{pref} missing from med_lookup_emb"

    # Stage-1.5 summed-LR projections must clear >= 1.0% on all 3 slow lookup tables EVEN at Ep 1!
    proj = TR.compute_stage15_calibrated_lr_projections()
    for mod in TR.SLOW_LOOKUP_PREFIXES:
        assert proj["modules"][mod]["proj_rel_l2_ep1"] >= 0.012
        assert proj["modules"][mod]["proj_rel_l2_ep_final"] >= 0.024
    for mod in TR.MED_LOOKUP_PREFIXES:
        assert proj["modules"][mod]["proj_rel_l2_ep_final"] >= 0.015

    # All 22 TRACKED_MODULES must exist on model
    assert len(TRACKED_MODULES) == 22


def test_w33a_timstof_hygiene_remaps_gnps_and_preserves_native_enveda_metasci() -> None:
    """Verify missing-CE GNPS `is_timstof_np` -> QTOF remap while Enveda & MetaSci stay native `timsTOF`."""
    n = 6
    sp_a = {
        "mol_idx": np.arange(n, dtype=np.int32),
        "is_e180": np.array([True, False, False, False, False, False]),
        "is_val": np.array([False, False, True, False, False, False]),
        "is_timstof_np": np.array([False, True, True, False, False, False]),
        "ce_known": np.array([True, False, False, True, False, True]),
        "instrument": np.array([1, 1, 1, 2, 1, 3], dtype=np.int8),  # row 4 is stray null-CE timsTOF!
    }
    hyg_a = TR.apply_w25a_timstof_hygiene(sp_a, mode="s2a_leakfree")
    assert hyg_a["remapped_total"] == 3 and hyg_a["remapped_stray_extra"] == 1
    assert hyg_a["remaining_non_e180_stray_timstof"] == 0
    assert sp_a["instrument"][0] == INSTRUMENT_TO_ID["timsTOF"]  # e180 stays timsTOF
    assert sp_a["instrument"][1] == INSTRUMENT_TO_ID["QTOF"]
    assert sp_a["instrument"][4] == INSTRUMENT_TO_ID["QTOF"]

    # Step B preserves Enveda + MetaSci on native timsTOF (id=1)
    sp_b = {
        "mol_idx": np.arange(5, dtype=np.int32),
        "is_e180": np.array([True, False, False, False, False]),
        "is_val": np.array([False, False, False, False, False]),
        "is_enveda_np": np.array([False, True, False, False, False]),
        "is_metasci_timstof": np.array([False, False, True, False, False]),
        "is_timstof_np": np.array([False, False, False, True, False]),
        "ce_known": np.array([True, True, False, False, True]),
        "instrument": np.array([1, 1, 1, 1, 2], dtype=np.int8),
    }
    hyg_b = TR.apply_w25a_timstof_hygiene(sp_b, mode="s2b_fulldata")
    assert hyg_b["remapped_total"] == 1
    assert hyg_b["native_enveda_timstof"] == 1 and hyg_b["native_metasci_timstof"] == 1
    assert sp_b["instrument"][1] == INSTRUMENT_TO_ID["timsTOF"]
    assert sp_b["instrument"][2] == INSTRUMENT_TO_ID["timsTOF"]
    assert sp_b["instrument"][3] == INSTRUMENT_TO_ID["QTOF"]

    # Step A refuses Enveda or MetaSci spectra
    with pytest.raises(AssertionError):
        TR.apply_w25a_timstof_hygiene(sp_b, mode="s2a_leakfree")


def test_w33a_epoch_sampler_and_bounded_sample_weights() -> None:
    """Verify hard `e180 <= 0.25` cap, `~70/30` mixing, and bounded `[0.75, 2.5]` Na/K + >500 Da weights."""
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match="e180_frac"):
        TR.sample_w33a_epoch_indices(
            pool_enveda_np=np.arange(0, 10), pool_metasci_timstof=np.arange(10, 20),
            pool_timstof_np=np.arange(20, 100), pool_new_non_tims=np.arange(100, 300),
            pool_replay_qtof=np.arange(300, 600), pool_replay_other=np.arange(600, 1000),
            pool_e180=np.arange(1000, 2000), epoch_samples=1000, rng=rng, e180_frac=0.30,
        )

    idx, cnt = TR.sample_w33a_epoch_indices(
        pool_enveda_np=np.arange(0, 813),
        pool_metasci_timstof=np.arange(813, 1440),
        pool_timstof_np=np.arange(1440, 15797),
        pool_new_non_tims=np.arange(15797, 101245),
        pool_replay_qtof=np.arange(101245, 200000),
        pool_replay_other=np.arange(200000, 500000),
        pool_e180=np.arange(500000, 1300000),
        epoch_samples=192_000,
        rng=rng,
        e180_frac=0.22,
    )
    assert len(idx) == 192_000
    assert cnt["n_e180"] / cnt["n_total"] <= 0.2201
    assert cnt["n_enveda_np"] == 813 * 4
    assert cnt["n_metasci_timstof"] == int(round(627 * 2.5))

    sp = {
        "mol_idx": np.arange(5, dtype=np.int32),
        "is_e180": np.array([False, False, False, False, True]),
        "instrument": np.array([2, 2, 2, 2, 1], dtype=np.int8),
        "adduct": np.array([
            ADDUCT_TO_ID["[M+H]+"], ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"],
            ADDUCT_TO_ID["[M+H]+"], ADDUCT_TO_ID["[M+Na]+"],
        ], dtype=np.int8),
    }
    w = TR.compute_w33a_sample_weights(sp, np.array([250.0, 350.0, 400.0, 620.0, 320.0], dtype=np.float32), np.ones(5, dtype=bool))
    assert float(w.min()) >= 0.75 and float(w.max()) <= 2.5
    assert float(w[1]) >= 2.0 and float(w[2]) >= 2.0 and float(w[3]) >= 1.35 and float(w[4]) >= 1.5


def test_w33a_spread_ratio_s0_2_did_and_fail_closed_step_a_gate() -> None:
    """Verify two-sided spread ratio (`<= 1.25x`), S0-2 rival exposure DiD (`<= +0.10 z`), and Step A -> B gate."""
    # 1. Two-sided spread ratio catches BOTH >1.25x AND <0.80x!
    df_sr = pd.DataFrame({
        "dataset": ["enveda_natural_products"] * 10,
        "molecule_id": ["m1"] * 10,
        "ref": np.linspace(0.0, 1.0, 10),
        "ok": np.linspace(0.0, 1.1, 10),
        "too_wide": np.linspace(0.0, 1.4, 10),
        "too_narrow": np.linspace(0.0, 0.7, 10),
    })
    assert EV.compute_two_sided_spread_ratio(df_sr, "ok", "ref")["pass_le_1_25"] is True
    assert EV.compute_two_sided_spread_ratio(df_sr, "too_wide", "ref")["pass_le_1_25"] is False
    assert EV.compute_two_sided_spread_ratio(df_sr, "too_narrow", "ref")["pass_le_1_25"] is False

    # 1b. Empty spread ratio fails closed (Opus R2 Note E)
    df_empty = pd.DataFrame({"dataset": [], "molecule_id": [], "ref": [], "ok": []})
    sr_empty = EV.compute_two_sided_spread_ratio(df_empty, "ok", "ref")
    assert sr_empty["n_mols"] == 0 and sr_empty["pass_le_1_25"] is False

    # 2. S0-2 rival exposure DiD catches seen-rival inflation and passes clean scores
    rows = []
    for mi in range(20):
        rows.append({"dataset": "d", "molecule_id": f"m{mi}", "key": f"ANS{mi:011d}", "is_answer": True, "ref": 0.9, "clean": 0.9, "biased": 0.9})
        for ri in range(5):
            rows.append({"dataset": "d", "molecule_id": f"m{mi}", "key": f"SEEN{ri:010d}", "is_answer": False, "ref": 0.3 + 0.02 * ri, "clean": 0.3 + 0.02 * ri, "biased": 0.7 + 0.02 * ri})
        for ri in range(5):
            rows.append({"dataset": "d", "molecule_id": f"m{mi}", "key": f"UNSN{ri:010d}", "is_answer": False, "ref": 0.3 + 0.02 * ri, "clean": 0.3 + 0.02 * ri, "biased": 0.1 + 0.02 * ri})
    df_did = pd.DataFrame(rows)
    seen_set = {f"SEEN{ri:010d}" for ri in range(5)}
    clean_did = EV.compute_s0_2_rival_exposure_did(df_did, "clean", "ref", seen_set, n_boot=200)
    bias_did = EV.compute_s0_2_rival_exposure_did(df_did, "biased", "ref", seen_set, n_boot=200)
    assert clean_did["pass_le_0_10"] is True and abs(clean_did["mean_did_z"]) < 1e-9
    assert bias_did["pass_le_0_10"] is False and bias_did["mean_did_z"] > 1.0

    # 3. Fail-closed Step A -> Step B gate (rejects missing keys, cross-variant/metric cherry-picking, failed parity!)
    def _rep(
        *,
        mh=True, p3=True, par=True, sr_ok=True, did_ok=True,
        s_env_h=0.01, s_env_e=0.01, s_tb_h=0.01, s_tb_e=0.01,
        e_env_h=-0.01, e_env_e=-0.01, e_tb_h=-0.01, e_tb_e=-0.01,
    ):
        return {
            "model_health": {"passed": mh, "returncode": 0 if mh else 1},
            "p3": {"p3_pass": p3},
            "gpu_cpu_parity": {"passed": par},
            "spread_ratio_s2a_vs_s15": {
                k: {"pass_le_1_25": sr_ok, "two_sided_ratio": 1.05 if sr_ok else 1.35}
                for k in EV.REQUIRED_STEP_A_SPREAD_KEYS
            },
            "s0_2_exposure_did_vs_s15": {
                k: {"pass_le_0_10": did_ok, "mean_did_z": 0.01 if did_ok else 0.25}
                for k in EV.REQUIRED_STEP_A_S0_2_KEYS
            },
            "vs_s15_by_variant": {
                "s2a_solo": {"enveda_168": {"hybrid": {"delta": s_env_h}, "entropy": {"delta": s_env_e}}, "timsbench_17": {"hybrid": {"delta": s_tb_h}, "entropy": {"delta": s_tb_e}}},
                "ens50_s15_s2a": {"enveda_168": {"hybrid": {"delta": e_env_h}, "entropy": {"delta": e_env_e}}, "timsbench_17": {"hybrid": {"delta": e_tb_h}, "entropy": {"delta": e_tb_e}}},
            },
        }

    assert EV.check_step_a_to_step_b_gate(_rep())[0] is True
    assert EV.check_step_a_to_step_b_gate(_rep(mh=False))[0] is False
    assert EV.check_step_a_to_step_b_gate(_rep(p3=False))[0] is False
    assert EV.check_step_a_to_step_b_gate(_rep(par=False))[0] is False
    assert EV.check_step_a_to_step_b_gate(_rep(sr_ok=False))[0] is False
    assert EV.check_step_a_to_step_b_gate(_rep(did_ok=False))[0] is False
    # Opus R2 Note D: missing required sections or slices MUST fail closed!
    r_no_par = _rep(); r_no_par.pop("gpu_cpu_parity")
    assert EV.check_step_a_to_step_b_gate(r_no_par)[0] is False
    r_miss_sr = _rep(); r_miss_sr["spread_ratio_s2a_vs_s15"].pop("dev04_all")
    assert EV.check_step_a_to_step_b_gate(r_miss_sr)[0] is False
    r_miss_s02 = _rep(); r_miss_s02["s0_2_exposure_did_vs_s15"].pop("unlocked_new")
    assert EV.check_step_a_to_step_b_gate(r_miss_s02)[0] is False
    # Reject cross-variant cherry-picking (solo gains Enveda only, ens50 gains TIMS only)
    assert EV.check_step_a_to_step_b_gate(_rep(s_env_h=0.02, s_env_e=0.02, s_tb_h=-0.02, s_tb_e=-0.02, e_env_h=-0.02, e_env_e=-0.02, e_tb_h=0.02, e_tb_e=0.02))[0] is False
    # Reject metric cherry-picking (hybrid gains +0.02 while entropy collapses -0.01 > 0.002 tol)
    assert EV.check_step_a_to_step_b_gate(_rep(s_env_h=0.02, s_env_e=-0.01))[0] is False
    # Pass when ens50 holds/gains on BOTH Enveda and TIMS within -0.002 secondary tol
    assert EV.check_step_a_to_step_b_gate(_rep(s_env_h=-0.02, s_env_e=-0.02, s_tb_h=-0.02, s_tb_e=-0.02, e_env_h=0.005, e_env_e=-0.001, e_tb_h=0.0, e_tb_e=0.004))[0] is True
    # Live archived Step-A report must still pass tightened fail-closed gate!
    live_s2a_rep = Path(__file__).resolve().parents[1] / "results" / "w33a_fiora_g3_stage2_timstof" / "eval_s2a_report.json"
    if live_s2a_rep.is_file():
        assert EV.check_step_a_to_step_b_gate(json.loads(live_s2a_rep.read_text(encoding="utf-8")))[0] is True


def test_w33a_colab_pinned_sha256_tamper_cu_ceilings_and_tarball(tmp_path: Path) -> None:
    """Verify pinned SHA-256 tamper rejection, honest timeout-derived CU ceilings, and clean tarball packaging."""
    assert len(CR.EXPECTED_PACK_S2A_SHA256S) == 5
    assert len(CR.EXPECTED_PACK_S2B_SHA256S) == 3
    assert len(CR.EXPECTED_DEV04_BUNDLE_SHA256S) == 7
    assert len(CR.EXPECTED_METASCI45_SHA256S) == 3

    tdir = tmp_path / "tamper"
    tdir.mkdir()
    (tdir / "x.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
        CR.verify_pinned_sha256s(tdir, {"x.bin": "0" * 64}, "test")

    l4_wc = CR.compute_w33a_worst_case_cu(CR.L4_W33A_TIMEOUTS, CR.L4_CU_PER_HR_CLIENT)
    a100_wc = CR.compute_w33a_worst_case_cu(CR.A100_W33A_TIMEOUTS, CR.A100_CU_PER_HR_CLIENT)
    assert CR.A100_W33A_TIMEOUTS["s2a_train"] == 2100 and CR.A100_W33A_TIMEOUTS["s2b_train"] == 2100
    assert CR.A100_W33A_TIMEOUTS["s2a_eval"] == 2400 and CR.A100_W33A_TIMEOUTS["s2b_eval"] == 2400
    assert len(CR.EXPECTED_S2A_BEST_SHA256) == 64
    assert l4_wc["worst_case_cu"] <= CR.L4_W33A_APPROVED_MAX_CU
    assert a100_wc["worst_case_cu"] <= CR.A100_W33A_APPROVED_MAX_CU

    tar_p = CR.build_w33a_code_tar(tmp_path / "code.tar.gz")
    with tarfile.open(tar_p, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pipeline/model_health.py" in names
    assert "pipeline/results/__init__.py" in names
    assert "pipeline/results/w33a_fiora_g3_stage2_timstof/train_w33a_stage2.py" in names
    assert "pipeline/results/w33a_fiora_g3_stage2_timstof/eval_w33a_gpu.py" in names


def test_phase3_prod_scorer_ensemble_v1_default_metric_shared_featurization_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `fiora_g3_ensemble_v1` loading, `default_metric` fallback/metadata, single-ckpt `0.0` parity, and `1x` shared featurization."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from pipeline.fiora_g3 import infer as FG3_INF
    from pipeline.fiora_g3 import prod_scorer as FG3_PROD
    from pipeline.fiora_g3 import scoring as FG3_SC
    from pipeline.fiora_g3.model import save_checkpoint

    cfg = _tiny_cfg()
    torch.manual_seed(101)
    m1 = FioraG3Model(cfg).eval()
    torch.manual_seed(202)
    m2 = FioraG3Model(cfg).eval()

    ckpt1 = tmp_path / "m1_single.pt"
    ckpt2 = tmp_path / "m2_single.pt"
    save_checkpoint(ckpt1, m1, ema_state=m1.state_dict(), meta={"epoch": 7, "global_step": 70})
    save_checkpoint(ckpt2, m2, ema_state=m2.state_dict(), meta={"epoch": 1, "global_step": 10})

    ens_hyb_fallback = tmp_path / "ens50_fallback.pt"
    FG3_INF.build_fiora_g3_ensemble_bundle(
        [ckpt1, ckpt2], ens_hyb_fallback, member_names=["s15", "s2b"], weights=[0.5, 0.5], combine="raw_mean"
    )
    ens_entropy = tmp_path / "ens50_entropy.pt"
    FG3_INF.build_fiora_g3_ensemble_bundle(
        [ckpt1, ckpt2],
        ens_entropy,
        member_names=["s15", "s2b"],
        weights=[0.5, 0.5],
        combine="raw_mean",
        default_metric="entropy",
    )

    # Reject bad default_metric or combine mode
    with pytest.raises(ValueError, match="default_metric"):
        FG3_INF.build_fiora_g3_ensemble_bundle([ckpt1, ckpt2], tmp_path / "bad.pt", default_metric="bogus")
    bad_raw = torch.load(ens_entropy, map_location="cpu", weights_only=True)
    bad_raw["combine"] = "invalid_combine"
    bad_comb_pt = tmp_path / "bad_combine.pt"
    torch.save(bad_raw, bad_comb_pt)
    with pytest.raises(ValueError, match="combine"):
        FG3_PROD._peek_ckpt_meta(bad_comb_pt)

    mols = ["m_mh", "m_na"]
    smis = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "Cc1ccc(O)cc1", "COc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]
    mol_arr = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    rows_arr = np.arange(len(smis), dtype=np.int64)
    short_arr = np.arange(len(smis), dtype=np.int64)

    cand_pq = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"smiles": smis}), preserve_index=False), cand_pq)
    spec_pq = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([
            {
                "molecule_id": "m_mh", "spectrum_id": "s1", "ms2_mzs": [77.039, 105.034],
                "ms2_normalized_intensities": [0.5, 1.0], "adduct": "[M+H]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 123.081, "collision_energy_ev": None,
            },
            {
                "molecule_id": "m_na", "spectrum_id": "s2", "ms2_mzs": [121.029, 163.039],
                "ms2_normalized_intensities": [0.4, 1.0], "adduct": "[M+Na]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 203.032, "collision_energy_ev": 30.0,
            },
        ]), preserve_index=False),
        spec_pq,
    )
    loader = lambda _p, idx: np.array([smis[int(i)] for i in idx], dtype=object)

    # 1. Single checkpoint: `metric=None` defaults strictly to `"hybrid"` with bit-exact 0.0 parity vs explicit `"hybrid"`
    r_s1_auto = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ckpt1, weight=0.18, batch_size=4, processes=1,
    )
    r_s1_exp = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ckpt1, weight=0.18, metric="hybrid", batch_size=4, processes=1,
    )
    assert r_s1_auto["info"]["metric"] == "hybrid"
    assert r_s1_auto["info"]["metric_source"] == "default_fallback"
    assert r_s1_auto["info"]["bundle_format"] == FG3_INF.SINGLE_FORMAT
    assert r_s1_auto["info"]["is_ensemble"] is False and r_s1_auto["info"]["n_members"] == 1
    assert np.array_equal(r_s1_auto["short_fg3"], r_s1_exp["short_fg3"], equal_nan=True)

    # 2. Bundle WITHOUT `default_metric` falls back to `"hybrid"`
    r_ef = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ens_hyb_fallback, weight=0.18, batch_size=4, processes=1,
    )
    assert r_ef["info"]["metric"] == "hybrid" and r_ef["info"]["metric_source"] == "default_fallback"
    assert r_ef["info"]["bundle_format"] == FG3_INF.ENSEMBLE_FORMAT and r_ef["info"]["n_members"] == 2

    # 3. Bundle WITH `"default_metric": "entropy"` resolves `"entropy"`, matches exact 50/50 raw_mean of m1+m2,
    #    preserves stereo P3==0.0 & non_nak exclusion, AND runs `featurize_smiles_map` EXACTLY ONCE across BOTH members!
    r_m1_ent = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ckpt1, weight=0.18, metric="entropy", batch_size=4, processes=1,
    )
    r_m2_ent = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ckpt2, weight=0.18, metric="entropy", batch_size=4, processes=1,
    )

    feat_calls = {"n": 0}
    orig_feat = FG3_INF.featurize_smiles_map

    def _spy_feat(*args, **kwargs):
        feat_calls["n"] += 1
        return orig_feat(*args, **kwargs)

    monkeypatch.setattr(FG3_INF, "featurize_smiles_map", _spy_feat)
    monkeypatch.setattr(FG3_SC, "featurize_smiles_map", _spy_feat)
    monkeypatch.setattr(FG3_PROD, "featurize_smiles_map", _spy_feat)

    r_ens = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ens_entropy, weight=0.18, batch_size=4, processes=1,
    )
    assert feat_calls["n"] == 1, f"Expected exactly 1x shared CPU featurization across 2 ensemble members, got {feat_calls['n']}"
    assert r_ens["info"]["metric"] == "entropy" and r_ens["info"]["metric_source"] == "checkpoint_metadata"
    assert r_ens["info"]["bundle_format"] == FG3_INF.ENSEMBLE_FORMAT
    assert r_ens["info"]["combine"] == "raw_mean" and r_ens["info"]["shared_featurization"] is True
    assert r_ens["info"]["is_ensemble"] is True and r_ens["info"]["n_members"] == 2
    assert r_ens["info"]["n_non_nak_mols"] == 1 and r_ens["info"]["n_nak_excluded_mols"] == 1
    assert np.all(np.isnan(r_ens["short_fg3"][3:]))
    assert r_ens["short_fg3"][0] == r_ens["short_fg3"][1]  # P3 stereo == 0.0
    exp_ens = 0.5 * r_m1_ent["short_fg3"][:3] + 0.5 * r_m2_ent["short_fg3"][:3]
    assert float(np.max(np.abs(r_ens["short_fg3"][:3] - exp_ens))) < 1e-12

    # 4. Explicit caller override still overrides bundle `default_metric`
    r_ens_override = FG3_PROD.score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=loader, checkpoint=ens_entropy, weight=0.18, metric="hybrid", batch_size=4, processes=1,
    )
    assert r_ens_override["info"]["metric"] == "hybrid" and r_ens_override["info"]["metric_source"] == "explicit"
    assert np.array_equal(r_ens_override["short_fg3"], r_ef["short_fg3"], equal_nan=True)


def test_phase3_w33a_profiles_zero_config_growth_and_kaggle_staging(tmp_path: Path) -> None:
    """Verify W33A opt-in profiles, `<1000` config.py line cap, exact parity with W29A except checkpoint, and Kaggle staging."""
    from types import SimpleNamespace
    import pipeline.config as CFG
    from pipeline.deploy import kaggle_upload as KU
    from pipeline.paths import ROOT

    cfg_lines = (ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py grew to {len(cfg_lines)} lines (>= 1000)"

    for w33a_prof, w29a_prof, exp_mv_mode in (
        ("w33a_0508_w30a_fg3s2_r2r3_k1", "w29a_0508_w30a_fg3_r2r3_k1", "v2_u3b2_c1_r2r3_t30_k25"),
        ("w33a_0508_w30a_fg3s2_sufmax_k1", "w29a_0508_w30a_fg3_sufmax_k1", "v2_u3b2_c1_sufmax2_k1"),
    ):
        loc = CFG.PipelineConfig.from_profile(w33a_prof, kaggle_mode=False)
        kag = CFG.PipelineConfig.from_profile(w33a_prof, kaggle_mode=True)
        assert kag.fiora_g3_checkpoint == "fiora_g3_s15_s2_ens50.pt"
        assert str(loc.fiora_g3_checkpoint).endswith("w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt")
        assert loc.fiora_g3_weight == pytest.approx(0.18)
        assert kag.fiora_g3_weight == pytest.approx(0.18)
        assert loc.fiora_v2_weight == pytest.approx(0.14)
        assert loc.mass_vnp_mode == exp_mv_mode
        assert loc.library_promotion_guard is None  # hard S5 intact, NO w22b!

        # Exact 1-variable delta vs merged W29A profile: ONLY `fiora_g3_checkpoint` changed!
        p33 = json.loads((ROOT / "pipeline" / "profiles" / f"{w33a_prof}.json").read_text(encoding="utf-8"))["options"]
        p29 = json.loads((ROOT / "pipeline" / "profiles" / f"{w29a_prof}.json").read_text(encoding="utf-8"))["options"]
        diff_keys = {k for k in (set(p33) | set(p29)) if p33.get(k) != p29.get(k)}
        assert diff_keys == {"fiora_g3_checkpoint"}, f"Unexpected option drift vs {w29a_prof}: {diff_keys}"

    fake_bundle = tmp_path / "fiora_g3_s15_s2_ens50.pt"
    fake_bundle.write_bytes(b"pt")
    assert KU.fiora_g3_bundle_files(SimpleNamespace(fiora_g3_checkpoint=str(fake_bundle))) == [
        f"{fake_bundle}:fiora_g3_s15_s2_ens50.pt"
    ]
