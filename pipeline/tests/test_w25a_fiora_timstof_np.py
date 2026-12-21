"""Unit tests & anti-leakage / gradient-flow invariants for Wave 25A (`w25a-timstof-np-fwd-finetune`)."""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import model_health as MH
from pipeline.fiora_timstof.chemistry import ADDUCTS, CE_KINDS, INSTRUMENTS
from pipeline.fiora_timstof.model import (
    TRACKED_MODULES,
    FioraTimsTOFConfig,
    FioraTimsTOFModel,
    load_checkpoint,
    save_checkpoint,
)
from pipeline.fiora_timstof.pack_builder import _guard_path
from pipeline.fiora_timstof.train_fiora_timstof_np import (
    COLAB_CODE_FILES,
    HOLDOUT_DATASETS,
    TIMSBENCH_DATASETS,
    _guard_no_casmi,
    build_holdout_bundle_tar,
    build_optimizer_param_groups,
    launch_colab_stage1,
    make_w25a_code_tarball,
    sample_stage1_epoch_indices,
    score_holdouts_bundle,
    train_warmstart,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "pipeline" / "results" / "w25a_timstof_np_fwd_finetune" / "pack_manifest.json"
STAGE2_MANIFEST_PATH = ROOT / "pipeline" / "results" / "w25a_timstof_np_fwd_finetune" / "pack_manifest_stage2.json"


def _make_synthetic_pack_and_ckpt(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create a tiny valid Stage-1 pack + synthetic w18b warm-start checkpoint for fast CPU tests."""
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "COc1ccc2c(c1)oc(=O)cc2O",
        "Cc1ccc(O)c(C)c1",
        "O=C(O)c1ccc(O)cc1O",
        "COc1cc(C=CC(=O)O)ccc1O",
        "O=c1cc(-c2ccccc2)oc2ccccc12",
    ]
    mols_df = pd.DataFrame({
        "mol_idx": np.arange(len(smis), dtype=np.int32),
        "canonical_smiles": smis,
        "ik14": [f"SYNTHIK140000{i}" for i in range(len(smis))],
        "murcko": [""] * len(smis),
        "mol_mass": [302.04, 192.04, 122.07, 154.03, 194.06, 222.07],
        "is_val": [False, False, False, False, True, True],
        "is_unlocked_new": [True, True, False, False, True, True],
        "in_pub_np_dev04": [False, True, False, False, False, True],
        "in_gnps_dev04": [True, False, False, False, True, False],
        "has_non_e180": [True, True, True, True, True, True],
        "has_e180": [False, False, False, True, False, False],
        "has_timstof_np": [True, False, False, False, True, False],
    })
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), pack_dir / "molecules.parquet")

    # 20 training spectra + 4 val spectra covering ALL 5 instruments, ALL 3 ce_kinds, multiple adducts
    rows_spec = [
        # (mol_idx, adduct, instrument, ce_kind, ce_ev, is_e180, is_timstof_np, is_new, is_pub, is_val)
        (0, 1, 1, 0, 0.0, False, True, True, False, False),   # timsTOF NP [M+H]+ missing CE
        (0, 3, 1, 0, 0.0, False, True, True, False, False),   # timsTOF NP [M+Na]+ missing CE
        (0, 4, 1, 0, 0.0, False, True, True, False, False),   # timsTOF NP [M+K]+ missing CE
        (1, 1, 3, 1, 30.0, False, False, True, True, False),  # QTOF Public NP [M+H]+ single CE
        (1, 2, 3, 2, 40.0, False, False, True, True, False),  # QTOF Public NP [M-H]- stepped CE
        (1, 8, 2, 1, 25.0, False, False, True, True, False),  # Orbitrap Public NP [M+CH2O2-H]-
        (2, 1, 2, 1, 35.0, False, False, False, False, False),# Orbitrap replay [M+H]+
        (2, 2, 3, 2, 40.0, False, False, False, False, False),# QTOF replay [M-H]-
        (2, 5, 4, 1, 20.0, False, False, False, False, False),# other replay [M+NH4]+
        (2, 6, 0, 0, 0.0, False, False, False, False, False), # unknown inst replay [M-H2O+H]+
        (3, 1, 1, 2, 40.0, True, False, False, False, False), # e180 timsTOF stepped CE
        (3, 2, 1, 1, 30.0, True, False, False, False, False), # e180 timsTOF [M-H]- single CE
        (4, 1, 1, 0, 0.0, False, True, True, False, True),    # val timsTOF NP
        (5, 1, 3, 1, 30.0, False, False, True, True, True),   # val Public NP
    ]
    n_s = len(rows_spec)
    peak_ptr = np.arange(0, (n_s + 1) * 3, 3, dtype=np.int64)
    peak_mz = np.tile(np.array([91.0542, 121.0284, 153.0182], dtype=np.float32), n_s)
    peak_int = np.tile(np.array([0.3, 0.7, 1.0], dtype=np.float16), n_s)
    prec_mz = np.array([mols_df.loc[r[0], "mol_mass"] + 1.007276 for r in rows_spec], dtype=np.float32)

    np.savez_compressed(
        pack_dir / "spectra.npz",
        peak_ptr=peak_ptr,
        peak_mz=peak_mz,
        peak_int=peak_int,
        mol_idx=np.array([r[0] for r in rows_spec], dtype=np.int32),
        adduct=np.array([r[1] for r in rows_spec], dtype=np.int8),
        instrument=np.array([r[2] for r in rows_spec], dtype=np.int8),
        ce_kind=np.array([r[3] for r in rows_spec], dtype=np.int8),
        ce_min=np.array([r[4] * 0.5 if r[3] == 2 else r[4] for r in rows_spec], dtype=np.float32),
        ce_ev=np.array([r[4] for r in rows_spec], dtype=np.float32),
        ce_max=np.array([r[4] * 1.5 if r[3] == 2 else r[4] for r in rows_spec], dtype=np.float32),
        ce_known=np.array([r[3] > 0 for r in rows_spec], dtype=np.bool_),
        prec_mz=prec_mz,
        is_e180=np.array([r[5] for r in rows_spec], dtype=np.bool_),
        is_timstof_np=np.array([r[6] for r in rows_spec], dtype=np.bool_),
        is_unlocked_new=np.array([r[7] for r in rows_spec], dtype=np.bool_),
        is_pub_np_unlocked=np.array([r[8] for r in rows_spec], dtype=np.bool_),
        is_val=np.array([r[9] for r in rows_spec], dtype=np.bool_),
    )

    # Tiny zero-shot MetaSci holdout
    ms_df = pd.DataFrame({
        "mol_idx": np.array([0], dtype=np.int32),
        "canonical_smiles": ["COc1ccc(C=O)cc1O"],
        "ik14": ["METASCIZS00001"],
        "mol_mass": [152.047],
    })
    pq.write_table(pa.Table.from_pandas(ms_df, preserve_index=False), pack_dir / "metasci_zs_molecules.parquet")
    np.savez_compressed(
        pack_dir / "metasci_zs.npz",
        peak_ptr=np.array([0, 3], dtype=np.int64),
        peak_mz=np.array([93.0335, 111.0441, 125.0233], dtype=np.float32),
        peak_int=np.array([0.4, 0.8, 1.0], dtype=np.float16),
        mol_idx=np.array([0], dtype=np.int32),
        adduct=np.array([1], dtype=np.int8),
        instrument=np.array([1], dtype=np.int8),
        ce_kind=np.array([0], dtype=np.int8),
        ce_min=np.array([0.0], dtype=np.float32),
        ce_ev=np.array([0.0], dtype=np.float32),
        ce_max=np.array([0.0], dtype=np.float32),
        ce_known=np.array([False], dtype=np.bool_),
        prec_mz=np.array([153.0546], dtype=np.float32),
    )

    manifest = {
        "schema_version": "w25a_fiora_timstof_np_pack/v1",
        "casmi_files_read": 0,
        "anti_leakage": {
            "final_ik14_overlap_with_enveda_all": 0,
            "final_ik14_overlap_with_timsbench_all": 0,
            "final_ik14_overlap_with_final_slice_t1": 0,
            "final_ik14_overlap_with_exclude_keys": 0,
            "train_val_ik14_overlap": 0,
            "val_vs_w18b_train_ik14_overlap": 0,
            "casmi_files_read": 0,
        },
        "counts": {"unique_molecules": len(smis), "total_spectra": n_s},
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Synthetic small FIORA-timsTOF v2 checkpoint
    torch.manual_seed(7)
    cfg = FioraTimsTOFConfig(
        d_model=48, d_frag=48, n_struct_layers=2, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4, max_frags=64
    )
    model = FioraTimsTOFModel(cfg)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "w18b_synth.pt"
    save_checkpoint(ckpt_path, model, ema_state=ema_sd, meta={"epoch": 28, "global_step": 58002})
    import hashlib
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return pack_dir, ckpt_path, sha


def test_stage1_pack_manifest_zero_leakage() -> None:
    """Committed Stage-1 pack manifest must prove 0 overlap on all holdouts & >4,500 real timsTOF train mols."""
    assert MANIFEST_PATH.is_file(), f"Missing committed Stage-1 pack manifest: {MANIFEST_PATH}"
    man = json.loads(MANIFEST_PATH.read_text())
    assert man["schema_version"] == "w25a_fiora_timstof_np_pack/v1"
    assert man["real_spectra_only"] is True
    assert man["zero_simulated_spectra"] is True
    assert man["zero_nist"] is True
    assert man["casmi_files_read"] == 0

    al = man["anti_leakage"]
    assert al["casmi_files_read"] == 0
    assert al["final_ik14_overlap_with_full_ban"] == 0
    assert al["final_ik14_overlap_with_enveda_all"] == 0
    assert al["final_ik14_overlap_with_timsbench_all"] == 0
    assert al["final_ik14_overlap_with_final_slice_t1"] == 0
    assert al["final_ik14_overlap_with_exclude_keys"] == 0
    assert al["final_ik14_overlap_with_metasci_zs"] == 0
    assert al["train_val_ik14_overlap"] == 0
    assert al["val_vs_w18b_train_ik14_overlap"] == 0

    cnt = man["counts"]
    assert cnt["train_timstof_np_molecules"] >= 4500
    assert cnt["val_timstof_np_molecules"] >= 400
    assert cnt["timstof_non_e180_train_spectra"] >= 10000
    assert cnt["unlocked_new_molecules_total"] >= 8000
    assert cnt["unlocked_pub_np_train_molecules"] >= 2000
    assert man["metasci_zero_shot_holdout"]["n_molecules"] >= 90


def test_stage2_pack_manifest_zero_leakage() -> None:
    """Committed Stage-2 full-data pack manifest must prove 0 overlap on TIMS Bench, final_slice_t1, and non-Enveda exclude_keys."""
    assert STAGE2_MANIFEST_PATH.is_file(), f"Missing committed Stage-2 pack manifest: {STAGE2_MANIFEST_PATH}"
    man = json.loads(STAGE2_MANIFEST_PATH.read_text())
    assert man["schema_version"] == "w25a_fiora_timstof_np_pack/v2_stage2_full_data"
    assert man["real_spectra_only"] is True
    assert man["zero_simulated_spectra"] is True
    assert man["zero_nist"] is True
    assert man["casmi_files_read"] == 0

    al = man["anti_leakage"]
    assert al["casmi_files_read"] == 0
    assert al["final_ik14_overlap_with_stage2_ban"] == 0
    assert al["final_ik14_overlap_with_final_slice_t1"] == 0
    assert al["final_ik14_overlap_with_timsbench_all"] == 0
    assert al["final_ik14_overlap_with_non_enveda_exclude_keys"] == 0
    assert al["train_val_ik14_overlap"] == 0

    cnt = man["counts"]
    assert cnt["unlocked_enveda_np_train_molecules"] >= 170
    assert cnt["unlocked_enveda_np_train_spectra"] >= 700
    assert cnt["unlocked_metasci_train_molecules"] >= 400
    assert cnt["unlocked_metasci_train_spectra"] >= 500
    assert cnt["train_timstof_np_molecules"] >= 5000
    assert cnt["unlocked_pub_np_train_molecules"] >= 3000
    assert man["by_instrument_non_e180"]["timsTOF"] == (
        cnt["unlocked_enveda_np_train_spectra"]
        + cnt["unlocked_metasci_train_spectra"]
        + cnt["timstof_non_e180_gnps_train_spectra"]
    )


def _make_synthetic_dev04_bundle(tmp_path: Path) -> Path:
    """Create a tiny multi-dataset dev04 bundle (Enveda + TIMS Bench + Public NP + GNPS) for holdout-filter & scorer tests."""
    bdir = tmp_path / "dev04_bundle_src"
    bdir.mkdir(parents=True, exist_ok=True)
    mols = pd.DataFrame({
        "dataset": ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"],
        "molecule_id": ["ev_1", "tb_1", "pub_1", "gnps_1"],
        "is_dev04": [True, True, True, True],
    })
    cand = pd.DataFrame({
        "dataset": ["enveda_natural_products", "enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"],
        "molecule_id": ["ev_1", "ev_1", "tb_1", "pub_1", "gnps_1"],
        "key": ["K1", "K2", "K3", "K4", "K5"],
        "orig_row": [0, 1, 0, 0, 0],
        "smiles": [
            "C[C@H](O)c1ccc(OC)cc1",
            "C[C@@H](O)c1ccc(OC)cc1",
            "COc1ccc2c(c1)oc(=O)cc2O",
            "Cc1ccc(O)c(C)c1",
            "O=C(O)c1ccc(O)cc1O",
        ],
    })
    q = pd.DataFrame({
        "dataset": ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"],
        "molecule_id": ["ev_1", "tb_1", "pub_1", "gnps_1"],
        "spectrum_id": ["s1", "s2", "s3", "s4"],
        "ms2_mzs": [[121.0289, 151.0390], [133.0648, 163.0754], [91.0542], [109.0284]],
        "ms2_normalized_intensities": [[0.6, 1.0], [0.5, 1.0], [1.0], [1.0]],
        "adduct": ["[M+H]+", "[M+H]+", "[M+H]+", "[M+H]+"],
        "ionization_mode": ["positive", "positive", "positive", "positive"],
        "instrument_type": ["timsTOF", "timsTOF", "QTOF", "timsTOF"],
        "precursor_mz": [167.0703, 193.0495, 123.0804, 155.0339],
        "collision_energy_ev": [[20.0, 40.0, 60.0], [20.0, 40.0], [30.0], None],
    })
    pq.write_table(pa.Table.from_pandas(mols, preserve_index=False), bdir / "molecules.parquet")
    pq.write_table(pa.Table.from_pandas(cand, preserve_index=False), bdir / "candidates.parquet")
    pq.write_table(pa.Table.from_pandas(q, preserve_index=False), bdir / "queries_up_to_3_spectra.parquet")
    pq.write_table(pa.Table.from_pandas(q, preserve_index=False), bdir / "queries_up_to_16_spectra.parquet")
    btar = tmp_path / "dev04_bundle.tar"
    with tarfile.open(btar, "w") as tf:
        for p in sorted(bdir.iterdir()):
            tf.add(p, arcname=p.name)
    return btar


def test_stage1_sampler_enforces_e180_cap_and_timstof_upweight() -> None:
    """Sampler must allow v2 22% e180 replay, cap e180 <= 25%, and support fractional 1.5x timsTOF NP repeat."""
    rng = np.random.default_rng(123)
    pool_tims = np.arange(0, 100, dtype=np.int64)
    pool_new = np.arange(100, 500, dtype=np.int64)
    pool_qtof = np.arange(500, 1000, dtype=np.int64)
    pool_oth = np.arange(1000, 2000, dtype=np.int64)
    pool_e180 = np.arange(2000, 5000, dtype=np.int64)

    ep_idx, counts = sample_stage1_epoch_indices(
        pool_timstof_np=pool_tims,
        pool_new_non_tims=pool_new,
        pool_replay_qtof=pool_qtof,
        pool_replay_other=pool_oth,
        pool_e180=pool_e180,
        epoch_samples=1600,
        e180_frac=0.22,
        timstof_np_repeat=1.5,
        new_np_share=0.30,
        qtof_replay_share=0.45,
        rng=rng,
    )
    assert len(ep_idx) == counts["n_total"]
    e180_share = counts["n_e180"] / counts["n_total"]
    assert e180_share == pytest.approx(0.22, abs=0.005)
    assert counts["n_timstof_np"] == 150  # exact 1.5x of 100!

    with pytest.raises(ValueError, match="e180_frac"):
        sample_stage1_epoch_indices(
            pool_timstof_np=pool_tims,
            pool_new_non_tims=pool_new,
            pool_replay_qtof=pool_qtof,
            pool_replay_other=pool_oth,
            pool_e180=pool_e180,
            epoch_samples=1000,
            e180_frac=0.30,
            timstof_np_repeat=1.5,
            new_np_share=0.30,
            qtof_replay_share=0.45,
            rng=rng,
        )


def test_warmstart_param_groups_differential_lr() -> None:
    cfg = FioraTimsTOFConfig(d_model=48, d_frag=48, n_struct_layers=1, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg)
    groups = build_optimizer_param_groups(model, lr=1.8e-4, cond_lr_mult=2.5, adduct_lr_mult=5.0)
    assert len(groups) == 3
    by_name = {g["name"]: g for g in groups}
    assert by_name["backbone"]["lr"] == pytest.approx(1.8e-4)
    assert by_name["cond_fast"]["lr"] == pytest.approx(4.5e-4)
    assert by_name["adduct_fast"]["lr"] == pytest.approx(9.0e-4)
    ids_b = {id(p) for p in by_name["backbone"]["params"]}
    ids_c = {id(p) for p in by_name["cond_fast"]["params"]}
    ids_a = {id(p) for p in by_name["adduct_fast"]["params"]}
    assert ids_b.isdisjoint(ids_c) and ids_b.isdisjoint(ids_a) and ids_c.isdisjoint(ids_a)
    assert len(ids_b | ids_c | ids_a) == sum(1 for p in model.parameters() if p.requires_grad)
    # ALL THREE conditioning embedding tables MUST be in adduct_fast so 16/16 model_health passes in 3 epochs!
    assert id(model.cond_enc.adduct_emb.weight) in ids_a
    assert id(model.cond_enc.ce_kind_emb.weight) in ids_a
    assert id(model.cond_enc.instrument_emb.weight) in ids_a


def test_warmstart_gradient_flow_all_conditioning_embeddings_and_p3_invariance(tmp_path: Path) -> None:
    """Stage-1 v2 warm-start must verify SHA-256, remap is_timstof_np -> QTOF while keeping timsTOF grads via e180,
    select on val_non_e180 + val_pub_np, save per-epoch checkpoints with bit-identical best SHA-256, and preserve P3 == 0.0."""
    import hashlib

    pack_dir, ckpt_path, sha = _make_synthetic_pack_and_ckpt(tmp_path)
    out_dir = tmp_path / "run_out"

    summary = train_warmstart(
        pack_dir,
        ckpt_path,
        out_dir,
        epochs=2,
        epoch_samples=48,
        batch_size=24,
        lr=1.5e-3,
        min_lr=5e-4,
        cond_lr_mult=2.5,
        adduct_lr_mult=4.0,
        e180_frac=0.22,
        timstof_np_repeat=1.5,
        timstof_np_inst_remap="QTOF",
        select_mode="non_e180_pub_np",
        save_all_epochs=True,
        seed=20261213,
        n_proc=1,
        device_str="cpu",
        max_steps=4,
        expected_init_sha256=sha,
        strict_health_gate=False,
    )

    assert summary["global_step"] == 4
    assert summary["init_checkpoint_sha256"] == sha
    assert summary["remapped_timstof_np"]["target_inst"] == "QTOF"
    assert summary["remapped_timstof_np"]["train"] == 3
    assert summary["remapped_timstof_np"]["val"] == 1
    assert summary["p3_invariance"]["p3_blind_max_abs"] == 0.0
    assert summary["p3_invariance"]["p3_stereo_max_abs_diff"] == 0.0
    assert np.isfinite(summary["best_select_loss"])
    assert "model_health_passed" in summary
    assert summary["model_health_min_rel_l2"] is not None
    v_b = summary["val_best_stage1"]
    assert v_b["select_loss"] == pytest.approx(0.5 * v_b["val_non_e180"]["loss"] + 0.5 * v_b["val_pub_np"]["loss"], abs=1e-6)
    assert summary["val_epoch0_w18b_baseline"]["val_timstof_np"] is not None
    assert summary["val_epoch0_w18b_baseline"]["val_metasci_zs"] is not None

    # Step-1 gradient flow audit: EVERY tracked module & conditioning table must receive non-zero grads!
    ga = summary["step1_grad_audit"]
    assert ga["zero_grad_modules"] == [], f"Zero-grad modules: {ga['zero_grad_modules']}"
    for mod in TRACKED_MODULES:
        assert ga["module_grad_norms"][mod] > 0.0, f"No grad on {mod}"
    assert ga["instrument_emb_row_grads"]["timsTOF"] > 0.0  # preserved via 22% e180 stepped/single CE!
    assert ga["instrument_emb_row_grads"]["QTOF"] > 0.0
    assert ga["instrument_emb_row_grads"]["Orbitrap"] > 0.0
    assert ga["adduct_emb_row_grads"]["[M+H]+"] > 0.0
    assert ga["ce_kind_emb_row_grads"]["missing"] > 0.0

    # Verify per-epoch & best checkpoints saved with bit-identical best SHA-256!
    b_ep = summary["best_epoch"]
    ep1_pt = out_dir / "fiora_timstof_np_ep1.pt"
    ep2_pt = out_dir / "fiora_timstof_np_ep2.pt"
    best_pt = out_dir / "fiora_timstof_np_best.pt"
    best_rec_p = out_dir / "fiora_timstof_np_best.record.json"
    assert ep1_pt.is_file() and ep2_pt.is_file() and best_pt.is_file() and best_rec_p.is_file()
    best_sha = hashlib.sha256(best_pt.read_bytes()).hexdigest()
    win_sha = hashlib.sha256((out_dir / f"fiora_timstof_np_ep{b_ep}.pt").read_bytes()).hexdigest()
    rec = json.loads(best_rec_p.read_text())
    assert best_sha == win_sha == rec["checkpoint_sha256"]

    loaded_model, loaded_meta = load_checkpoint(best_pt, device="cpu", use_ema=True)
    assert loaded_meta["init_checkpoint_sha256"] == sha
    assert loaded_meta["timstof_np_inst_remap"] == "QTOF"
    assert sum(p.numel() for p in loaded_model.parameters()) == summary["n_params"]
    assert set(rec["expected_modules"]) == set(TRACKED_MODULES)
    assert rec["p3_blind_max_abs"] == 0.0
    assert rec["p3_stereo_max_abs_diff"] == 0.0
    for tab in ("adduct_emb", "instrument_emb", "ce_kind_emb"):
        for k, v in rec["conditioning_norms"][tab].items():
            assert v > 0.0, f"Zero norm on {tab}[{k}]"

    # SHA-256 mismatch must fail loudly
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train_warmstart(
            pack_dir, ckpt_path, tmp_path / "bad_sha", epochs=1, max_steps=1,
            n_proc=1, device_str="cpu", expected_init_sha256="0" * 64, strict_health_gate=False,
        )


def test_holdout_bundle_builder_and_fast_scorer(tmp_path: Path) -> None:
    """Holdout bundle builder must drop non-holdout datasets and fast scorer must assert P3 blind/stereo == 0.0."""
    _, ckpt_path, _ = _make_synthetic_pack_and_ckpt(tmp_path)
    dev04_tar = _make_synthetic_dev04_bundle(tmp_path)
    holdout_tar, info = build_holdout_bundle_tar(dev04_tar, tmp_path / "holdout_bundle.tar")
    assert holdout_tar.is_file()
    assert info["n_molecules"] == 2
    assert info["n_candidate_rows"] == 3
    assert info["casmi_files_read"] == 0

    ep1 = tmp_path / "fiora_timstof_np_ep1.pt"
    ep2 = tmp_path / "fiora_timstof_np_ep2.pt"
    ep1.write_bytes(ckpt_path.read_bytes())
    ep2.write_bytes(ckpt_path.read_bytes())

    ev_out = tmp_path / "eval_out"
    res = score_holdouts_bundle([ep1, ep2], holdout_tar, ev_out, device_str="cpu", batch_size=8, n_proc=1)
    assert set(res["datasets"]) == set(HOLDOUT_DATASETS)
    assert res["casmi_files_read"] == 0
    assert set(res["checkpoints"].keys()) == {"ep1", "ep2"}
    for tag in ("ep1", "ep2"):
        assert res["checkpoints"][tag]["p3_blind_max_abs"] == 0.0
        assert res["checkpoints"][tag]["p3_stereo_max_abs_diff"] == 0.0
        df = pq.read_table(ev_out / f"holdout_scores_{tag}.parquet").to_pandas()
        assert len(df) == 3
        assert set(df["dataset"].unique()) == set(HOLDOUT_DATASETS)
        for col in (
            "fiora_u16_hybrid", "fiora_u16_entropy", "fiora_u16_hybrid_inst_unk", "fiora_u16_hybrid_inst_qtof",
            "fiora_u3_hybrid", "fiora_u3_hybrid_inst_unk", "fiora_u3_hybrid_inst_qtof", "fiora_u3_blind",
        ):
            assert col in df.columns
    # Also test Stage-2 TIMS-Bench-only bundle builder & scorer (zero Enveda rows!)
    tb_tar, tb_info = build_holdout_bundle_tar(dev04_tar, tmp_path / "timsbench_bundle.tar", datasets=TIMSBENCH_DATASETS)
    assert tb_tar.is_file()
    assert tb_info["datasets"] == ["timsbench_plant_standards"]
    assert tb_info["n_molecules"] == 1
    assert tb_info["n_candidate_rows"] == 1
    tb_out = tmp_path / "tb_eval_out"
    tb_res = score_holdouts_bundle([ep1], tb_tar, tb_out, datasets=TIMSBENCH_DATASETS, device_str="cpu", batch_size=8, n_proc=1)
    assert tb_res["datasets"] == ["timsbench_plant_standards"]
    assert tb_res["checkpoints"]["ep1"]["p3_blind_max_abs"] == 0.0
    assert tb_res["checkpoints"]["ep1"]["p3_stereo_max_abs_diff"] == 0.0


def test_stage2_native_enveda_and_metasci_not_remapped_during_train(tmp_path: Path) -> None:
    """In Stage-2 packs, enveda-np-examples and MetaSci must stay native timsTOF while gnps timsTOF remaps to QTOF."""
    pack_dir, ckpt_path, sha = _make_synthetic_pack_and_ckpt(tmp_path)
    z = np.load(pack_dir / "spectra.npz", allow_pickle=False)
    d = {k: np.array(z[k], copy=True) for k in z.files}
    # Tag spectrum 10 (instrument=1, timsTOF) as enveda_np and spectrum 11 (instrument=1) as metasci (both non-e180, non-timstof_np)
    n_s = len(d["mol_idx"])
    is_env = np.zeros(n_s, dtype=np.bool_)
    is_ms = np.zeros(n_s, dtype=np.bool_)
    # Keep row 10 as e180 so e180 pool stays non-empty; add 2 extra native timsTOF spectra (1 enveda, 1 metasci)!
    extra_ptr = np.concatenate([d["peak_ptr"], [d["peak_ptr"][-1] + 3, d["peak_ptr"][-1] + 6]])
    extra_mz = np.concatenate([d["peak_mz"], np.array([91.0542, 121.0284, 153.0182, 91.0542, 121.0284, 153.0182], dtype=np.float32)])
    extra_int = np.concatenate([d["peak_int"], np.array([0.3, 0.7, 1.0, 0.3, 0.7, 1.0], dtype=np.float16)])
    d["peak_ptr"] = extra_ptr
    d["peak_mz"] = extra_mz
    d["peak_int"] = extra_int
    for k, v1, v2 in [
        ("mol_idx", 1, 2),
        ("adduct", 1, 2),
        ("instrument", 1, 1),
        ("ce_kind", 2, 0),
        ("ce_min", 20.0, 0.0),
        ("ce_ev", 40.0, 0.0),
        ("ce_max", 60.0, 0.0),
        ("ce_known", True, False),
        ("prec_mz", 193.05, 121.06),
        ("is_e180", False, False),
        ("is_timstof_np", False, False),
        ("is_unlocked_new", True, True),
        ("is_pub_np_unlocked", False, False),
        ("is_val", False, False),
    ]:
        d[k] = np.concatenate([d[k], np.array([v1, v2], dtype=d[k].dtype)])
    d["is_enveda_np"] = np.concatenate([is_env, np.array([True, False], dtype=np.bool_)])
    d["is_metasci_timstof"] = np.concatenate([is_ms, np.array([False, True], dtype=np.bool_)])
    np.savez_compressed(pack_dir / "spectra.npz", **d)

    out_dir = tmp_path / "stage2_out"
    summary = train_warmstart(
        pack_dir,
        ckpt_path,
        out_dir,
        epochs=1,
        epoch_samples=48,
        batch_size=24,
        lr=1.5e-3,
        min_lr=5e-4,
        cond_lr_mult=2.5,
        adduct_lr_mult=5.0,
        e180_frac=0.22,
        timstof_np_repeat=1.5,
        enveda_np_repeat=4.0,
        metasci_repeat=2.5,
        timstof_np_inst_remap="QTOF",
        seed=20261213,
        n_proc=1,
        device_str="cpu",
        max_steps=2,
        expected_init_sha256=sha,
        strict_health_gate=False,
    )
    assert summary["stage"] == "stage2_full_data_final_finetune"
    assert summary["history"][0]["pool_counts"]["n_enveda_np"] >= 1
    assert summary["history"][0]["pool_counts"]["n_metasci_timstof"] >= 1
    assert summary["remapped_timstof_np"]["train"] == 3  # ONLY gnps timsTOF remapped!
    assert summary["p3_invariance"]["p3_blind_max_abs"] == 0.0
    assert summary["p3_invariance"]["p3_stereo_max_abs_diff"] == 0.0


def test_colab_launcher_dry_run_and_cu_budget_guard(tmp_path: Path) -> None:
    """Stage-1 v2 Colab launcher --dry-run must filter holdout bundle, check +600s overhead CU across A100/L4/T4, and make 0 Colab calls."""
    pack_dir, ckpt_path, sha = _make_synthetic_pack_and_ckpt(tmp_path)
    dev04_tar = _make_synthetic_dev04_bundle(tmp_path)

    def _make_args(**overrides) -> argparse.Namespace:
        base = dict(
            pack=pack_dir,
            init_ckpt=ckpt_path,
            expected_init_sha256=sha,
            out=tmp_path / "colab_out_v2",
            epochs=3,
            epoch_samples=256_000,
            batch_size=256,
            lr=1.8e-4,
            min_lr=2.0e-5,
            cond_lr_mult=2.5,
            adduct_lr_mult=4.0,
            e180_frac=0.22,
            timstof_np_repeat=1.5,
            new_np_share=0.30,
            qtof_replay_share=0.45,
            timstof_np_inst_remap="QTOF",
            select_mode="non_e180_pub_np",
            save_all_epochs=True,
            ema_decay=0.995,
            seed=20261213,
            eval_mode="holdout",
            session="w25a-fiora-timstof-np-v2",
            gpus="A100,L4,T4",
            max_cu_budget=10.0,
            remote_timeout=5400,
            dev04_bundle=dev04_tar,
            dry_run=True,
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    plan = launch_colab_stage1(_make_args())
    assert plan["dry_run"] is True
    assert plan["session"] == "w25a-fiora-timstof-np-v2"
    assert plan["eval_mode"] == "holdout"
    assert plan["gpus"] == ["A100", "L4", "T4"]
    assert plan["holdout_bundle_info"]["n_molecules"] == 2
    assert "--timstof-np-inst-remap QTOF" in plan["remote_command"]
    assert "--e180-frac 0.22" in plan["remote_command"]
    assert "--adduct-lr-mult 4.0" in plan["remote_command"]
    assert "--select-mode non_e180_pub_np" in plan["remote_command"]
    assert "--score-holdouts" in plan["remote_command"]
    for g, exp_job, exp_eff in [("A100", 1800, 2400), ("L4", 3600, 4200), ("T4", 5400, 6000)]:
        chk = plan["cu_checks"][g]
        assert chk["within_budget"] is True
        assert chk["job_timeout_seconds"] == exp_job
        assert chk["session_overhead_seconds"] == 600
        assert chk["effective_timeout_seconds"] == exp_eff
    assert plan["cu_checks"]["A100"]["worst_case_cu"] == pytest.approx(8.0, abs=0.01)
    assert plan["cu_checks"]["L4"]["worst_case_cu"] == pytest.approx(3.19, abs=0.01)
    assert plan["cu_checks"]["T4"]["worst_case_cu"] == pytest.approx(2.0, abs=0.01)
    assert (tmp_path / "colab_out_v2" / "w25a_code.tar.gz").is_file()
    with tarfile.open(tmp_path / "colab_out_v2" / "w25a_code.tar.gz", "r:gz") as tf:
        names = set(tf.getnames())
        extract_dir = tmp_path / "colab_isolated"
        extract_dir.mkdir(parents=True, exist_ok=True)
        tf.extractall(extract_dir)
    for rel in COLAB_CODE_FILES:
        assert rel in names, f"Missing {rel} from Colab code tarball"

    # Verify extracted Colab tarball executes --help cleanly in complete isolation from repo!
    import subprocess
    import sys
    for script_rel in (
        "pipeline/fiora_timstof/train_fiora_timstof_np.py",
        "pipeline/fiora_timstof/eval_gpu.py",
        "pipeline/model_health.py",
    ):
        r = subprocess.run(
            [sys.executable, "-I", str(extract_dir / script_rel), "--help"],
            cwd=str(extract_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode == 0, f"Isolated Colab tarball failed for {script_rel}: {r.stderr}"

    # Budget > 18.0 CU must be rejected
    with pytest.raises(ValueError, match="max_cu_budget"):
        launch_colab_stage1(_make_args(max_cu_budget=25.0))

    # Effective timeout (+600s overhead) exceeding max_cu_budget must be rejected (A100 1800+600=8.0 > 7.0)
    with pytest.raises(ValueError, match="effective timeout"):
        launch_colab_stage1(_make_args(max_cu_budget=7.0))

    # Non-zero Enveda overlap in pack manifest must be rejected before launch
    bad_man = json.loads((pack_dir / "manifest.json").read_text())
    bad_man["anti_leakage"]["final_ik14_overlap_with_enveda_all"] = 1
    (pack_dir / "manifest.json").write_text(json.dumps(bad_man))
    with pytest.raises(AssertionError, match="final_ik14_overlap_with_enveda_all"):
        launch_colab_stage1(_make_args())


def test_casmi_path_guard() -> None:
    with pytest.raises(PermissionError):
        _guard_path(Path("/home/dean/mass-spec/build/evaluation/casmi2022_transfer/answers.parquet"))
    with pytest.raises(PermissionError):
        _guard_path(Path("/tmp/sealed_1_3_test.parquet"))
    with pytest.raises(PermissionError):
        _guard_no_casmi(Path("/tmp/casmi2017_test.parquet"))
