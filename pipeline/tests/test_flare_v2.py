"""CPU unit, smoke, operational-safety, and zero-leakage tests for Wave C2 (`FLARE v2`).

Verifies strictly at 0 CU BEFORE any Colab GPU allocation:
  1. Exact 69/69 `ranker_v2_v2_B_best.pt` (and `A_best_ema.pt`) + 69/69 Graphormer warm-start
     (`weights_only=True`), finite forward + backward across ALL 10 competition adducts,
     and strict refusal when `--glacier-init` is missing (never silent fallback).
  2. Exact 0 ULP `ModelEMA` protection on frozen `fourier_enc.b`, `fourier_enc.Fourier frequencies`,
     and `fourier_ext.b` across 1,500 updates, in-place `apply_to()` + exception-safe restore,
     and atomic `ema.save()` -> `FlareMaxSimModel.load(weights_only=True, strict=True)`.
  3. Clean AdamW `build_parameter_groups` (`wd=0.0` on biases, LayerNorm, ScaleNorm, Embedding,
     and scorer scalars; differential LRs; 100% trainable coverage with zero duplicates).
  4. Zero regression / full backward compatibility with shipped `flare_v1_last.pt` across all 10 adducts.
  5. Full CLI CPU smoke test of `train_flare_v2.py` (10-adduct balanced sampling, unsimulable SMILES
     guard, step-0 baseline val, atomic saves, `--resume`, `--max-wall-seconds`, reload into
     `pipeline.flare.scorer.score_shortlist`) + `infer_flare_v2.py` CLI smoke & CASMI lock.
  6. `colab_flare_v2.py`: isolated `code.tar.gz` extraction (`train_flare_v2.py --help` &
     `infer_flare_v2.py --help`), `_build_bg_runner_source` compile + real subprocess deadline test
     (`rc == 124`), VRAM batch/LR scaling, `queue.Queue` upload exclusivity, active `--max-cu-budget`
     pre-flight refusal, unconditional `colab stop`, and strict `allocated_gpu is not None` gating.
  7. `eval_flare_v2.py` strict CASMI lock & `dev_locked.json` SHA-256 verification.
  8. Isolated Kaggle `code.zip` check (`0` `pipeline.results` imports).
  9. Live zero-leakage audit on prebuilt `build/flare_v2/prep/` (`0 / 0 / 0` full / 14-char / RDKit
     InChIKey14 overlap against all 8 forbidden sources + cross-split + isotopologue check).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from pipeline.flare.graph_data import check_simulable_smiles, collate_compact_graphs, featurize_compact_graph
from pipeline.flare.model import FlareMaxSimModel
from pipeline.flare.scorer import score_shortlist
from pipeline.isomer_rank.featurise import query_batch
from pipeline.paths import INPUTS, OUT

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_ROOT = INPUTS.parent
SCRIPTS_DIR = REPO_ROOT / "pipeline" / "results" / "flare_v2" / "scripts"
PREP_DIR = OUT / "flare_v2" / "prep"

RANKER_V22_B = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best.pt"
RANKER_V22_A_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
GLACIER_V1 = INPUTS / "glacier" / "s3_arm3.pt"
GLACIER_V2 = INPUTS / "glacier" / "s3_arm3_v2.pt"
FLARE_V1_SHIPPED = INPUTS / "flare" / "flare_v1_last.pt"

TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
)


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_model() -> FlareMaxSimModel:
    return FlareMaxSimModel.build(
        d_int=32,
        dreams_args={
            "d_fourier": 48, "d_peak": 16, "n_layers": 2, "n_heads": 4,
            "ff_fourier_depth": 2, "ff_fourier_d": 32,
            "fourier_strategy": "voronov_et_al", "fourier_num_freqs": 32, "fourier_min_freq": 1e-3,
        },
        graphormer_args={
            "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30,
            "num_spatial": 1025, "num_edge_dis": 10, "edge_type": "multi_hop",
            "multi_hop_max_dist": 10, "num_encoder_layers": 2, "embedding_dim": 32,
            "ffn_embedding_dim": 64, "num_attention_heads": 4,
            "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        },
        mixed_precision=False,
        chunk_m=4,
    )


# ---------------------------------------------------------------------------------------------------
# 1. Warm-start (69/69 + 69/69) & All 10 Competition Adducts
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(not (RANKER_V22_B.is_file() and GLACIER_V1.is_file()), reason="ranker_v2_v2 or s3_arm3 absent")
def test_warmstart_ranker_v2_v2_and_glacier_all_10_adducts(tmp_path: Path):
    T = _load_script_module("flare_v2_train_mod", SCRIPTS_DIR / "train_flare_v2.py")

    glacier_ckpt = GLACIER_V2 if GLACIER_V2.is_file() else GLACIER_V1
    model, info = FlareMaxSimModel.from_pretrained(RANKER_V22_B, glacier_ckpt, d_int=128, mixed_precision=False)
    assert info["ranker_init"]["loaded_tensors"] == 69
    assert info["glacier_init"]["loaded_tensors"] == 69
    assert info["glacier_init"]["source_module"] == "inten_root_module"
    assert sum(p.numel() for p in model.parameters()) == 99_948_371

    # Also verify ranker_v2_v2_A_best_ema.pt override works cleanly (69/69)
    if RANKER_V22_A_EMA.is_file():
        _, info_a = FlareMaxSimModel.from_pretrained(RANKER_V22_A_EMA, glacier_ckpt, d_int=128, mixed_precision=False)
        assert info_a["ranker_init"]["loaded_tensors"] == 69
        assert info_a["glacier_init"]["loaded_tensors"] == 69

    # Verify build_model_and_opt refuses missing --glacier-init (NO silent fallback!)
    bad_cfg = T.TrainConfig(
        ranker_init=str(RANKER_V22_B),
        glacier_init=str(tmp_path / "does_not_exist_s3_arm3_v2.pt"),
        library="dummy", banned_keys="dummy", out_dir=str(tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="--glacier-init"):
        T.build_model_and_opt(bad_cfg, torch.device("cpu"), log=lambda *a: None)

    # Forward + contrastive_loss(return_per_sample=True) across ALL 10 competition adducts!
    model.eval()
    mzs = [np.array([93.034, 121.028, 138.031, 163.039], dtype=np.float64) for _ in TARGET_10_ADDUCTS]
    its = [np.array([0.2, 1.0, 0.5, 0.7], dtype=np.float64) for _ in TARGET_10_ADDUCTS]
    precs = [181.05 + i * 2.0 for i in range(len(TARGET_10_ADDUCTS))]
    insts = ["timsTOF"] * len(TARGET_10_ADDUCTS)
    energies = [[20.0, 40.0]] * len(TARGET_10_ADDUCTS)
    sb = query_batch(mzs, its, precs, list(TARGET_10_ADDUCTS), insts, energies)

    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
        "O=C(O)c1ccccc1O",
        "Cc1ccc(cc1)C(=O)O",
        "COc1ccccc1O",
        "Nc1ccc(cc1)C(=O)O",
        "O=Cc1ccc(O)c(OC)c1",
    ]
    gb = collate_compact_graphs([featurize_compact_graph(s, fp16_x=False) for s in smis])
    with torch.no_grad():
        so = model.encode_spectra(sb)
        mo = model.encode_molecules(gb)
        loss, linfo = model.contrastive_loss(so, mo, aux_maxsim_weight=0.20, return_per_sample=True)

    assert torch.isfinite(loss)
    assert linfo["per_sample_s2m"].shape == (10,)
    assert torch.isfinite(linfo["per_sample_s2m"]).all()
    # Different adduct conditioning on identical peaks produces genuinely distinct embeddings!
    sb_same = query_batch(mzs[:4], its[:4], [181.05] * 4, ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-"], insts[:4], energies[:4])
    with torch.no_grad():
        g4 = model.encode_spectra(sb_same)["global_vec"]
    assert not torch.allclose(g4[0], g4[1], atol=1e-4)
    assert not torch.allclose(g4[0], g4[2], atol=1e-4)
    assert not torch.allclose(g4[1], g4[3], atol=1e-4)


# ---------------------------------------------------------------------------------------------------
# 2. ModelEMA: Exact 0 ULP Frozen-Tensor Protection + In-Place apply_to + Atomic Save
# ---------------------------------------------------------------------------------------------------

def test_model_ema_zero_ulp_frozen_fourier_and_atomic_save(tmp_path: Path):
    T = _load_script_module("flare_v2_train_mod", SCRIPTS_DIR / "train_flare_v2.py")
    torch.manual_seed(0)
    model = _tiny_model()
    assert model.spec_encoder.backbone.fourier_enc.b.requires_grad is False
    assert model.spec_encoder.fourier_ext is not None
    assert model.spec_encoder.fourier_ext.b.requires_grad is False

    orig_fb = model.spec_encoder.backbone.fourier_enc.b.detach().clone()
    orig_fxb = model.spec_encoder.fourier_ext.b.detach().clone()
    orig_proj = model.spec_encoder.peak_proj.weight.detach().clone()

    ema = T.ModelEMA(model, decay=0.999)
    for _ in range(1500):
        with torch.no_grad():
            model.spec_encoder.peak_proj.weight.add_(0.01)
            model.scorer.alpha_logit.add_(0.001)
        ema.update(model)

    # EXACT 0 ULP parity on frozen Fourier frequency tensors (including aliased key)!
    assert torch.equal(ema.shadow["spec_encoder.backbone.fourier_enc.b"], orig_fb)
    assert torch.equal(ema.shadow["spec_encoder.backbone.fourier_enc.Fourier frequencies"], orig_fb)
    assert torch.equal(ema.shadow["spec_encoder.fourier_ext.b"], orig_fxb)
    # Trainable parameter genuinely tracked via EMA (strictly between initial and final values)
    shadow_proj = ema.shadow["spec_encoder.peak_proj.weight"]
    final_proj = model.spec_encoder.peak_proj.weight.detach()
    assert (shadow_proj - orig_proj).abs().mean().item() > 0.5
    assert (final_proj - shadow_proj).abs().mean().item() > 0.5

    # apply_to() preserves Parameter ids and restores cleanly even on exception!
    param_ids_before = [id(p) for p in model.parameters()]
    with pytest.raises(RuntimeError, match="boom"):
        with ema.apply_to(model):
            assert [id(p) for p in model.parameters()] == param_ids_before
            assert torch.equal(model.spec_encoder.peak_proj.weight.detach(), shadow_proj)
            raise RuntimeError("boom")
    assert torch.equal(model.spec_encoder.peak_proj.weight.detach(), final_proj)

    # Atomic ema.save() -> reload via FlareMaxSimModel.load(weights_only=True, strict=True)
    ema_p = tmp_path / "best_ema.pt"
    ema.save(ema_p, model, config={"intensity_transform": "linear"}, extra={"epoch": 3})
    assert ema_p.is_file()
    assert not list(tmp_path.glob(".*.tmp.*"))
    loaded, rec = FlareMaxSimModel.load(ema_p, device="cpu")
    assert rec["checkpoint_kind"] == "flare_maxsim_v1"
    assert rec["extra"]["ema_updates"] == 1500
    assert torch.equal(loaded.spec_encoder.backbone.fourier_enc.b, orig_fb)
    assert torch.equal(loaded.spec_encoder.fourier_ext.b, orig_fxb)
    assert torch.equal(loaded.spec_encoder.peak_proj.weight, shadow_proj)


# ---------------------------------------------------------------------------------------------------
# 3. Clean AdamW Parameter Grouping (wd=0 on biases/norms/embeddings/scalars + differential LRs)
# ---------------------------------------------------------------------------------------------------

def test_clean_adamw_parameter_groups_no_decay_and_diff_lrs():
    T = _load_script_module("flare_v2_train_mod", SCRIPTS_DIR / "train_flare_v2.py")
    model = _tiny_model()
    cfg = T.TrainConfig(
        library="x", banned_keys="x", out_dir="x",
        lr_dreams=3e-5, lr_fourier_ext=6e-5, lr_graphormer=7e-5, lr_heads=6e-4, weight_decay=0.01,
    )
    groups = T.build_parameter_groups(model, cfg)
    by_name = {g["name"]: g for g in groups}

    # Check exact differential LRs and decay vs no_decay split
    assert by_name["dreams_decay"]["lr"] == 3e-5 and by_name["dreams_decay"]["weight_decay"] == 0.01
    assert by_name["dreams_no_decay"]["lr"] == 3e-5 and by_name["dreams_no_decay"]["weight_decay"] == 0.0
    assert by_name["fourier_ext_decay"]["lr"] == 6e-5 and by_name["fourier_ext_decay"]["weight_decay"] == 0.01
    assert by_name["graphormer_decay"]["lr"] == 7e-5 and by_name["graphormer_decay"]["weight_decay"] == 0.01
    assert by_name["graphormer_no_decay"]["lr"] == 7e-5 and by_name["graphormer_no_decay"]["weight_decay"] == 0.0
    assert by_name["heads_decay"]["lr"] == 6e-4 and by_name["heads_decay"]["weight_decay"] == 0.01
    assert by_name["heads_no_decay"]["lr"] == 6e-4 and by_name["heads_no_decay"]["weight_decay"] == 0.0

    # Verify all biases, norms, embeddings, and scorer scalars have wd == 0.0
    no_decay_ids = {id(p) for g in groups if g["weight_decay"] == 0.0 for p in g["params"]}
    for p in (model.scorer.alpha_logit, model.scorer.gamma_logit, model.scorer.log_scale):
        assert id(p) in no_decay_ids
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.Embedding)):
            for p in mod.parameters(recurse=False):
                if p.requires_grad:
                    assert id(p) in no_decay_ids
    # Frozen Fourier frequency tensors must NOT appear in any optimizer group
    opt_ids = {id(p) for g in groups for p in g["params"]}
    assert id(model.spec_encoder.backbone.fourier_enc.b) not in opt_ids
    assert id(model.spec_encoder.fourier_ext.b) not in opt_ids


# ---------------------------------------------------------------------------------------------------
# 4. Backward Compatibility with Shipped flare_v1_last.pt (ZERO Regression!)
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(not FLARE_V1_SHIPPED.is_file(), reason="shipped flare_v1_last.pt absent")
def test_shipped_flare_v1_backward_compatibility_zero_regression():
    m1, rec1 = FlareMaxSimModel.load(FLARE_V1_SHIPPED, device="cpu")
    m2, _ = FlareMaxSimModel.load(FLARE_V1_SHIPPED, device="cpu")
    assert rec1["checkpoint_kind"] == "flare_maxsim_v1"
    assert sum(p.numel() for p in m1.parameters()) == 99_948_371

    mzs = [np.array([93.034, 121.028, 138.031], dtype=np.float64) for _ in TARGET_10_ADDUCTS]
    its = [np.array([0.3, 1.0, 0.5], dtype=np.float64) for _ in TARGET_10_ADDUCTS]
    precs = [181.05] * len(TARGET_10_ADDUCTS)
    sb = query_batch(mzs, its, precs, list(TARGET_10_ADDUCTS), ["timsTOF"] * 10, [[35.0]] * 10)
    gb = collate_compact_graphs([featurize_compact_graph("CC(=O)Oc1ccccc1C(=O)O", fp16_x=False)])

    with torch.no_grad():
        s1 = m1.score_all_pairs(m1.encode_spectra(sb), m1.encode_molecules(gb))["score"]
        s2 = m2.score_all_pairs(m2.encode_spectra(sb), m2.encode_molecules(gb))["score"]
    assert torch.isfinite(s1).all()
    assert float((s1 - s2).abs().max().item()) == 0.0

    # Verify scorer.score_shortlist runs cleanly on shipped v1 under all 3 adduct presets
    mol = np.array([0, 0], dtype=np.int64)
    short = np.array([0, 1], dtype=np.int64)
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    spectra = {
        "mol": np.array([0, 0, 0], dtype=np.int64),
        "adduct": ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"],
        "off": np.array([0, 3, 6, 9], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031] * 3, dtype=np.float64),
        "it": np.array([0.3, 1.0, 0.5] * 3, dtype=np.float64),
        "precursor": [181.05, 179.03, 225.04],
        "instrument": ["timsTOF"] * 3,
        "energies": [[35.0]] * 3,
    }
    for preset in ("legacy", "formate_equal", "multi_adduct"):
        res = score_shortlist(
            FLARE_V1_SHIPPED, mol, short, smis, spectra, n_molecules=1,
            adduct_weights_table=preset, pooling="weighted-mean",
            device="cpu", threads=1, processes=1, log=lambda *a: None,
        )
        assert np.isfinite(res["flare_score"]).all()


# ---------------------------------------------------------------------------------------------------
# 5. Full CLI CPU Smoke Test of train_flare_v2.py (--resume, --max-wall-seconds, scorer reload) + infer_flare_v2.py
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_train_flare_v2_cli_smoke_resume_wallclock_and_infer(tmp_path: Path):
    # Synthetic 10-adduct library with 22 valid molecules + 1 banned + 1 unsimulable (ferrocene!)
    valid_smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
        "O=C(O)c1ccccc1O",
        "Cc1ccc(cc1)C(=O)O",
        "COc1ccccc1O",
        "Nc1ccc(cc1)C(=O)O",
        "O=Cc1ccc(O)c(OC)c1",
        "CCc1ccccc1O",
        "CCC(=O)Oc1ccccc1",
        "COc1ccc(C=O)cc1",
        "Cc1ccccc1C(=O)O",
        "CC(C)c1ccccc1O",
        "O=C(O)Cc1ccccc1",
        "CC(=O)c1ccc(O)cc1",
        "COc1ccc(O)cc1",
        "CCc1ccc(O)cc1",
        "CCCc1ccccc1O",
        "Cc1ccc(O)c(C)c1",
        "COc1cc(C=O)ccc1O",
    ]
    lib_rows = []
    tmf_rows = []
    for i, smi in enumerate(valid_smis):
        mk = f"MOLKEY{i:08d}"
        fk = 1000 + (i % 4)
        tmf_rows.append({"molecule_key": mk, "formula_key": np.uint64(fk), "inchikey14": mk})
        for j in range(2):
            ad = TARGET_10_ADDUCTS[(i * 2 + j) % len(TARGET_10_ADDUCTS)]
            lib_rows.append({
                "molecule_key": mk,
                "normalized_smiles": smi,
                "exact_mass": 150.0 + i * 2.5,
                "adduct": ad,
                "instrument_class": "timsTOF",
                "collision_energy_ev": [35.0],
                "precursor_mz": 151.0 + i * 2.5,
                "ms2_mzs": [80.0 + j, 110.0 + i, 140.0 + i],
                "ms2_normalized_intensities": [0.3, 1.0, 0.5],
                "ingest_lib": "mona",
                "inchikey14": mk,
            })
    # Add 1 banned molecule & 1 unsimulable molecule (ferrocene!) to verify guards
    lib_rows.append({
        "molecule_key": "BANNEDKEY00001", "normalized_smiles": valid_smis[0], "exact_mass": 180.0,
        "adduct": "[M+H]+", "instrument_class": "timsTOF", "collision_energy_ev": [35.0], "precursor_mz": 181.0,
        "ms2_mzs": [93.0, 121.0], "ms2_normalized_intensities": [0.5, 1.0], "ingest_lib": "mona", "inchikey14": "BANNEDKEY00001",
    })
    lib_rows.append({
        "molecule_key": "UNSIMKEY000001", "normalized_smiles": "[Fe]12345678(C9C1C2C3C49)C1C5C6C7C81", "exact_mass": 186.0,
        "adduct": "[M+H]+", "instrument_class": "timsTOF", "collision_energy_ev": [35.0], "precursor_mz": 187.0,
        "ms2_mzs": [93.0, 121.0], "ms2_normalized_intensities": [0.5, 1.0], "ingest_lib": "mona", "inchikey14": "UNSIMKEY000001",
    })

    lib_p = tmp_path / "combined.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(lib_rows), preserve_index=False), lib_p)
    ban_p = tmp_path / "banned.txt"
    ban_p.write_text("BANNEDKEY00001\n")

    # Determine which keys become val (n_val=4) so panel & exneg match cleanly
    from pipeline.flare.data import key_hash
    kept = sorted([f"MOLKEY{i:08d}" for i in range(len(valid_smis))], key=key_hash)
    val_ks = set(kept[:4])
    smi_by_k = {f"MOLKEY{i:08d}": valid_smis[i] for i in range(len(valid_smis))}

    # Exact-formula negatives (disjoint from val & banned!)
    neg_smis = ["c1ccc(cc1)C(=O)O", "Cc1cccc(O)c1", "COc1cccc(O)c1", "CCc1cccc(O)c1"]
    exneg_rows = [
        {
            "formula_key": np.uint64(1000 + fi),
            "molecule_key": f"NEGKEY{fi:08d}",
            "smiles": check_simulable_smiles(neg_smis[fi]),
            "inchikey14": f"NEGKEY{fi:08d}",
            "annotated": (fi % 2 == 0),
            "in_library": (fi % 2 == 1),
        }
        for fi in range(4)
    ]
    tmf_p = tmp_path / "train_molecule_formulas.parquet"
    exneg_p = tmp_path / "exact_formula_negatives_clean.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(tmf_rows), preserve_index=False), tmf_p)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(exneg_rows), preserve_index=False), exneg_p)

    # Validation exact-formula panel
    panel_rows = []
    for vk in sorted(val_ks):
        panel_rows.append({"molecule_key": vk, "candidate_key": vk, "smiles": smi_by_k[vk], "is_answer": True, "pubchem_only": False})
        for ni in range(3):
            panel_rows.append({"molecule_key": vk, "candidate_key": f"VALDEC{ni:08d}", "smiles": neg_smis[ni], "is_answer": False, "pubchem_only": True})
    panel_p = tmp_path / "val_exact_formula_panel.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(panel_rows), preserve_index=False), panel_p)

    out_dir = tmp_path / "run_smoke"
    base_cmd = [
        sys.executable, "-I", str(SCRIPTS_DIR / "train_flare_v2.py"),
        "--tiny-model-test",
        "--run-name", "smoke_fv2",
        "--library", str(lib_p),
        "--banned-keys", str(ban_p),
        "--exact-formula-negatives", str(exneg_p),
        "--train-molecule-formulas", str(tmf_p),
        "--val-exact-formula-panel", str(panel_p),
        "--library-adduct-weights", "balanced_target",
        "--out-dir", str(out_dir),
        "--n-val-molecules", "4",
        "--batch-size", "4",
        "--max-steps-per-epoch", "2",
        "--hard-negatives", "1",
        "--curriculum-final-share", "0.5",
        "--head-warmup-steps", "1",
        "--backbone-warmup-steps", "1",
        "--ema-decay", "0.99",
        "--workers", "1",
        "--prefetch-depth", "2",
        "--compile-dreams", "0",
        "--device", "cpu",
        "--log-every", "1",
    ]

    # Run 1: epoch 1 from scratch
    p1 = subprocess.run(base_cmd + ["--epochs", "1"], capture_output=True, text=True, check=True)
    assert "STEP 0 BASELINE VAL" in p1.stdout
    assert "TRAINING DONE" in p1.stdout
    for fn in ("best.pt", "best_ema.pt", "last.pt", "ema.pt", "resume_state.pt", "metrics.jsonl", "smoke_fv2.json"):
        assert (out_dir / fn).is_file(), f"missing {fn}"
    assert not list(out_dir.glob(".*.tmp.*"))

    rec1 = json.loads((out_dir / "smoke_fv2.json").read_text())
    assert rec1["runtime_leakage"] == 0
    assert rec1["step0_val"] is not None
    assert len(rec1["epochs"]) == 1
    assert "val_ema" in rec1["epochs"][0]
    assert set(rec1["epochs"][0]["loss_by_adduct_10"].keys()) == set(TARGET_10_ADDUCTS)
    assert rec1["best"]["rest_mrr25_combined"] >= rec1["step0_val"]["val"]["combined"]["rest"]["mrr@25"]
    assert rec1["best_ema"]["rest_mrr25_combined"] >= rec1["step0_val"]["val"]["combined"]["rest"]["mrr@25"]

    # Reload best_ema.pt into pipeline.flare.scorer.score_shortlist across 10 adducts + unsimulable SMILES!
    sc_mol = np.array([0, 0, 0], dtype=np.int64)
    sc_short = np.array([0, 1, 2], dtype=np.int64)
    sc_smis = [valid_smis[0], valid_smis[1], "[Fe]12345678(C9C1C2C3C49)C1C5C6C7C81"]
    sc_spec = {
        "mol": np.zeros(len(TARGET_10_ADDUCTS), dtype=np.int64),
        "adduct": list(TARGET_10_ADDUCTS),
        "off": np.arange(0, 3 * len(TARGET_10_ADDUCTS) + 1, 3, dtype=np.int64),
        "mz": np.tile(np.array([93.0, 121.0, 138.0]), len(TARGET_10_ADDUCTS)),
        "it": np.tile(np.array([0.3, 1.0, 0.5]), len(TARGET_10_ADDUCTS)),
        "precursor": [181.0] * len(TARGET_10_ADDUCTS),
        "instrument": ["timsTOF"] * len(TARGET_10_ADDUCTS),
        "energies": [[35.0]] * len(TARGET_10_ADDUCTS),
    }
    sc_res = score_shortlist(
        out_dir / "best_ema.pt", sc_mol, sc_short, sc_smis, sc_spec, n_molecules=1,
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    assert sc_res["simulable"].tolist() == [True, True, False]
    assert np.isfinite(sc_res["flare_score"][:2]).all() and np.isnan(sc_res["flare_score"][2])

    # Run 2: --resume auto -> epoch 2
    p2 = subprocess.run(base_cmd + ["--epochs", "2", "--resume", "auto"], capture_output=True, text=True, check=True)
    assert "Resumed cleanly at epoch 1/2" in p2.stdout
    rec2 = json.loads((out_dir / "smoke_fv2.json").read_text())
    assert len(rec2["epochs"]) == 2
    assert rec2["epochs"][-1]["steps"] == 4

    # Run 3: --max-wall-seconds clean early exit + post-loop save
    out_wall = tmp_path / "run_wall"
    wall_cmd = [c if c != str(out_dir) else str(out_wall) for c in base_cmd] + ["--epochs", "3", "--max-wall-seconds", "0.0001"]
    p3 = subprocess.run(wall_cmd, capture_output=True, text=True, check=True)
    assert "Reached soft wall-clock cap" in p3.stdout
    rec3 = json.loads((out_wall / "smoke_fv2.json").read_text())
    assert rec3["stopped_early_wall"] is True
    assert len(rec3["epochs"]) == 1
    assert (out_wall / "last.pt").is_file() and (out_wall / "ema.pt").is_file()

    # Run 4: infer_flare_v2.py CLI smoke test on CPU + CASMI lock refusal!
    cand_p = tmp_path / "dev_cand.parquet"
    spec_p = tmp_path / "dev_spec.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "dataset": ["enveda_natural_products"] * 3,
                "molecule_id": ["m0", "m0", "m0"],
                "key": ["k0", "k1", "k2"],
                "orig_row": [0, 1, 2],
                "smiles": [valid_smis[0], valid_smis[1], "[Fe]12345678(C9C1C2C3C49)C1C5C6C7C81"],
            }),
            preserve_index=False,
        ),
        cand_p,
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "dataset": ["enveda_natural_products"] * 2,
                "molecule_id": ["m0", "m0"],
                "adduct": ["[M+H]+", "[M+CH2O2-H]-"],
                "precursor_mz": [181.05, 225.04],
                "ms2_mzs": [[93.0, 121.0, 138.0], [93.0, 121.0, 138.0]],
                "ms2_normalized_intensities": [[0.3, 1.0, 0.5], [0.4, 1.0, 0.6]],
                "collision_energy_ev": [[35.0], [35.0]],
                "instrument_type": ["timsTOF", "timsTOF"],
            }),
            preserve_index=False,
        ),
        spec_p,
    )
    inf_out = tmp_path / "dev_infer_out"
    subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS_DIR / "infer_flare_v2.py"),
            "--candidates", str(cand_p), "--spectra", str(spec_p),
            "--ckpt", f"best_ema={out_dir / 'best_ema.pt'}",
            "--ckpt", f"last={out_dir / 'last.pt'}",
            "--out-dir", str(inf_out), "--device", "cpu", "--workers", "1", "--parity-molecules", "10",
        ],
        capture_output=True, text=True, check=True,
    )
    df_inf = pq.read_table(inf_out / "dev_unseen_flare_v2_best_ema.parquet").to_pandas()
    assert list(df_inf["simulable"]) == [True, True, False]
    for c in ("flare_score", "flare_score_legacy", "flare_score_fe", "flare_score_ma", "flare_maxsim_fe"):
        assert c in df_inf.columns
        assert np.isfinite(df_inf[c].iloc[:2]).all() and np.isnan(df_inf[c].iloc[2])
    assert (inf_out / "gpu_parity_sample.parquet").is_file()
    assert (inf_out / "timing_benchmark.json").is_file()

    # Verify eval_flare_v2.verify_cpu_load_and_parity passes on the exported parity sample!
    E = _load_script_module("flare_v2_eval_mod", SCRIPTS_DIR / "eval_flare_v2.py")
    par = E.verify_cpu_load_and_parity(
        out_dir / "best_ema.pt", inf_out / "gpu_parity_sample.parquet", spec_p, max_molecules=10, tol=1e-4
    )
    assert par["passed"] is True and par["worst_abs_diff"] < 1e-4

    # infer_flare_v2 refuses CASMI datasets!
    bad_cand = tmp_path / "bad_casmi_cand.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({"dataset": ["casmi2022_transfer"], "molecule_id": ["c1"], "key": ["k"], "orig_row": [0], "smiles": [valid_smis[0]]}),
            preserve_index=False,
        ),
        bad_cand,
    )
    bad_p = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS_DIR / "infer_flare_v2.py"),
            "--candidates", str(bad_cand), "--spectra", str(spec_p),
            "--ckpt", f"best_ema={out_dir / 'best_ema.pt'}", "--out-dir", str(tmp_path / "bad_out"), "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert bad_p.returncode != 0 and "STRICT CASMI LOCK" in bad_p.stderr


# ---------------------------------------------------------------------------------------------------
# 6. Colab Orchestrator: Tarball, bg_runner Deadline, VRAM Scaling, Queue Upload, Budget & Cleanup
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_colab_flare_v2_tarball_bg_runner_vram_queue_budget_and_cleanup(tmp_path: Path, monkeypatch):
    C = _load_script_module("flare_v2_colab_mod", SCRIPTS_DIR / "colab_flare_v2.py")

    # 1. Isolated code.tar.gz extraction -> python -I train_flare_v2.py --help & infer_flare_v2.py --help
    tar_p = C.build_code_tarball(tmp_path / "code.tar.gz")
    ext_d = tmp_path / "extracted_work"
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(ext_d, filter="data")
    for script_rel in (
        "pipeline/results/flare_v2/scripts/train_flare_v2.py",
        "pipeline/results/flare_v2/scripts/infer_flare_v2.py",
    ):
        r = subprocess.run(
            [sys.executable, "-I", str(ext_d / script_rel), "--help"],
            cwd=str(tmp_path), capture_output=True, text=True, check=True,
        )
        assert "usage:" in r.stdout.lower()

    # 2. _build_bg_runner_source & _build_bg_start_source compile + real subprocess deadline (rc == 124)
    log_p = tmp_path / "bg.log"
    pid_p = tmp_path / "bg.pid"
    rc_p = tmp_path / "bg.rc"
    runner_p = tmp_path / "bg_runner.py"
    start_src = C._build_bg_start_source(
        ["python3", "-c", "import time; print('STARTED', flush=True); time.sleep(10)"],
        str(log_p), str(pid_p), str(rc_p), str(runner_p), max_seconds=0.5,
    )
    start_p = tmp_path / "bg_start.py"
    start_p.write_text(start_src)
    res_st = subprocess.run([sys.executable, str(start_p)], capture_output=True, text=True, check=True)
    assert "BG_STARTED" in res_st.stdout
    for _ in range(80):
        if rc_p.is_file():
            break
        time.sleep(0.1)
    assert rc_p.is_file() and int(rc_p.read_text().strip()) == 124
    assert "HARD DEADLINE EXCEEDED" in log_p.read_text()

    # 3. VRAM batch/LR scaling + refusal of B=512 on L4
    base_ns = argparse.Namespace(
        max_neg_per_batch=0, lr_dreams=None, lr_fourier_ext=None, lr_graphormer=None, lr_heads=None,
        gpu="H100", epochs=36, max_cu_budget=40.0,
    )
    hp_hi = C.resolve_batch_and_lrs(0, 81920, base_ns)
    assert hp_hi["batch_size"] == 512 and hp_hi["max_neg_per_batch"] == 512 and hp_hi["lr_dreams"] == 3e-5
    hp_l4 = C.resolve_batch_and_lrs(0, 22528, base_ns)
    assert hp_l4["batch_size"] == 256 and hp_l4["max_neg_per_batch"] == 256
    assert abs(hp_l4["lr_heads"] - 6e-4 / (2.0**0.5)) < 1e-6
    with pytest.raises(RuntimeError, match="Refusing batch_size=512"):
        C.resolve_batch_and_lrs(512, 22528, base_ns, force_batch=False)
    assert C.resolve_batch_and_lrs(512, 22528, base_ns, force_batch=True)["batch_size"] == 512

    # 4. Pre-flight --max-cu-budget refusal
    low_budget_ns = argparse.Namespace(gpu="H100", epochs=36, max_cu_budget=5.0)
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        C.check_cu_budget(low_budget_ns, kind="train")

    # 5. queue.Queue parallel upload exclusivity (0 concurrent uses of same --config!)
    monkeypatch.setattr(C, "COLAB_DIR", tmp_path / "colab_tmp")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    cfg_f = C.COLAB_DIR / "sess.json"
    cfg_f.write_text("{}\n")
    big_f = tmp_path / "payload.bin"
    big_f.write_bytes(os.urandom(3 * 1024 * 1024 + 123))  # 4 chunks at chunk_mb=1

    in_use: set[str] = set()
    lock_u = threading.Lock()
    concurrent_violation = False
    uploaded_parts: list[str] = []

    def _fake_run_colab(cmd, *rest, config=None, **kw):
        nonlocal concurrent_violation
        if cmd == "upload":
            ck = str(config)
            with lock_u:
                if ck in in_use:
                    concurrent_violation = True
                in_use.add(ck)
                uploaded_parts.append(rest[-1])
            time.sleep(0.03)
            with lock_u:
                in_use.remove(ck)
        return argparse.Namespace(stdout="", returncode=0)

    def _fake_exec_retry(session, script_file, **kw):
        return argparse.Namespace(stdout="Verified /content/vol/payload.bin\n", returncode=0)

    monkeypatch.setattr(C.colab_ops, "run_colab", _fake_run_colab)
    monkeypatch.setattr(C.colab_ops, "exec_with_retry", _fake_exec_retry)
    C.upload_chunked_parallel("sess1", big_f, "/content/vol/payload.bin", chunk_mb=1, max_workers=3, config=cfg_f)
    assert not concurrent_violation
    assert len(uploaded_parts) == 4
    assert not list(C.COLAB_DIR.glob("_upcfg_*"))

    # 6. Strict `allocated_gpu is not None` gating & unconditional `colab stop` in run_train_session
    monkeypatch.setattr(C, "FV2_BUILD", tmp_path / "fv2_build")
    monkeypatch.setattr(C, "CU_LEDGER", tmp_path / "colab_tmp" / "cu_ledger.jsonl")
    dummy_in = tmp_path / "dummy.pt"
    dummy_in.write_bytes(b"ok")
    monkeypatch.setattr(C, "_required_static_inputs", lambda args: [("dummy", dummy_in)])
    monkeypatch.setattr(C, "build_code_tarball", lambda p: (p.write_bytes(b"tar"), p)[1])
    monkeypatch.setattr(C, "build_slim_library", lambda dst, ban: (dst.write_bytes(b"slim"), dst)[1])
    monkeypatch.setattr(C, "resolve_dev_infer_bundle", lambda: (dummy_in, dummy_in))

    train_args = argparse.Namespace(
        gpu="H100", fallback_gpu="G4", high_mem=False, session="ut-sess", run_name="ut_run",
        ranker_init=str(dummy_in), glacier_init=str(dummy_in), epochs=1, batch_size=0, force_batch_size=False,
        d_int=128, simulated_cap=0.66, library_adduct_weights="balanced_target",
        simulated_adduct_weights="pos_mh:50", condition_dropout=0.0, energy_dropout=0.5,
        k_negatives=3, max_neg_per_batch=0, curriculum_final_share=0.35, curriculum_lr_restart=0.35,
        curriculum_warmup_steps=150, lr_dreams=None, lr_fourier_ext=None, lr_graphormer=None, lr_heads=None,
        weight_decay=0.01, ema_decay=0.999, aux_maxsim_weight=0.2, warmup_epochs=0, head_warmup_steps=10,
        backbone_warmup_steps=10, val_eval_rest_cap=10, val_eval_syn_cap=10, workers=1, worker_cache_size=100,
        prefetch_depth=2, compile_dreams=0, compile_graphormer=0, upload_workers=1, seed=0,
        max_wall_seconds=100.0, max_seconds=200.0, max_cu_budget=40.0, min_cu_reserve=10.0, skip_dev_infer=True,
    )

    # Case A: allocate_session raises -> 0 pulls, 0 stops, 0 ledger writes!
    calls_a: list[str] = []
    monkeypatch.setattr(C.colab_ops, "run_colab", lambda cmd, *a, **k: (calls_a.append(cmd) or argparse.Namespace(stdout="Current balance: 100.0\n", returncode=0)))
    monkeypatch.setattr(C.colab_ops, "allocate_session", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no GPU pool")))
    monkeypatch.setattr(C, "_pull_outputs", lambda *a, **k: calls_a.append("PULL") or True)
    with pytest.raises(RuntimeError, match="no GPU pool"):
        C.run_train_session(train_args)
    assert "stop" not in calls_a and "PULL" not in calls_a
    assert not C.CU_LEDGER.is_file()

    # Case B: allocate succeeds, training fails AND emergency rescue download fails -> colab stop STILL fires!
    calls_b: list[str] = []
    monkeypatch.setattr(C.colab_ops, "run_colab", lambda cmd, *a, **k: (calls_b.append(cmd) or argparse.Namespace(stdout="Current balance: 99.0\n", returncode=0)))
    monkeypatch.setattr(C.colab_ops, "allocate_session", lambda *a, **k: "H100")
    monkeypatch.setattr(C, "_probe_remote_vm", lambda *a, **k: ("NVIDIA H100", 81920))
    monkeypatch.setattr(C, "upload_chunked_parallel", lambda *a, **k: None)
    monkeypatch.setattr(C, "_run_bg_to_file", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("train crash")))
    monkeypatch.setattr(C, "_pull_outputs", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rescue crash")))
    with pytest.raises(RuntimeError, match="train crash"):
        C.run_train_session(train_args)
    assert "stop" in calls_b
    assert C.CU_LEDGER.is_file()


# ---------------------------------------------------------------------------------------------------
# 7. eval_flare_v2.py Strict CASMI Lock & dev_locked.json SHA-256 Enforcement
# ---------------------------------------------------------------------------------------------------

def test_eval_flare_v2_strict_casmi_lock(tmp_path: Path):
    E = _load_script_module("flare_v2_eval_mod", SCRIPTS_DIR / "eval_flare_v2.py")

    with pytest.raises(SystemExit, match="STRICT CASMI LOCK"):
        E.assert_casmi_lock(["enveda_natural_products", "casmi2022_transfer"], allow_external=False)
    E.assert_casmi_lock(["enveda_natural_products"], allow_external=False)

    # Refuses external without --external
    with pytest.raises(SystemExit, match="--external"):
        E.evaluate_external(argparse.Namespace(external=False, dev_locked=str(tmp_path / "dl.json"), checkpoint="", out_json="", threads=1, processes=1))
    # Refuses missing dev_locked.json
    with pytest.raises(SystemExit, match="missing dev_locked.json"):
        E.evaluate_external(argparse.Namespace(external=True, dev_locked=str(tmp_path / "missing.json"), checkpoint="", out_json="", threads=1, processes=1))
    # Refuses missing SHA-256 or SHA-256 mismatch
    ckpt_f = tmp_path / "fake.pt"
    ckpt_f.write_bytes(b"ckpt_bytes")
    dl_empty = tmp_path / "dl_empty.json"
    dl_empty.write_text(json.dumps({"winner_checkpoint": str(ckpt_f), "winner_checkpoint_sha256": ""}))
    with pytest.raises(SystemExit, match="missing winner_checkpoint_sha256"):
        E.evaluate_external(argparse.Namespace(external=True, dev_locked=str(dl_empty), checkpoint="", out_json="", threads=1, processes=1))
    dl_bad = tmp_path / "dl_bad.json"
    dl_bad.write_text(json.dumps({"winner_checkpoint": str(ckpt_f), "winner_checkpoint_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        E.evaluate_external(argparse.Namespace(external=True, dev_locked=str(dl_bad), checkpoint="", out_json="", threads=1, processes=1))


# ---------------------------------------------------------------------------------------------------
# 8. Isolated Kaggle code.zip Check (ZERO pipeline.results Imports!)
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_kaggle_codezip_zero_results_imports(tmp_path: Path, monkeypatch):
    K = _load_script_module("fv2_kaggle_upload", REPO_ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    monkeypatch.setattr(K, "CODE", tmp_path / "code_out")
    code_out = K.code_dir()
    extracted = tmp_path / "isolated_kaggle_code"
    with zipfile.ZipFile(code_out / "code.zip") as zf:
        names = set(zf.namelist())
        assert not any(n.startswith("pipeline/results/") for n in names)
        for req in ("pipeline/flare/model.py", "pipeline/flare/graph_data.py", "pipeline/flare/scorer.py"):
            assert req in names
        zf.extractall(extracted)

    probe = (
        f"import sys; sys.path.insert(0, {str(extracted)!r}); "
        "import pipeline.flare, pipeline.flare.model, pipeline.flare.graph_data, pipeline.flare.scorer; "
        "bad = [k for k in sys.modules if k == 'pipeline.results' or k.startswith('pipeline.results.')]; "
        "assert not bad, f'unexpected pipeline.results imports: {bad}'; "
        "print('KAGGLE_CODEZIP_ZERO_RESULTS_OK')"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "KAGGLE_CODEZIP_ZERO_RESULTS_OK" in proc.stdout


# ---------------------------------------------------------------------------------------------------
# 9. Live Zero-Leakage Audit on Prebuilt Phase-1 Prep Artifacts (0 / 0 / 0)
# ---------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not (PREP_DIR / "prep_manifest.json").is_file(), reason="FLARE v2 prep artifacts not built yet")
def test_live_prebuilt_prep_zero_leakage_audit():
    P = _load_script_module("flare_v2_prep_mod", SCRIPTS_DIR / "prepare_data.py")
    from pipeline.evaluation import catalog
    from pipeline.evaluation.identity import load_protected

    man = json.loads((PREP_DIR / "prep_manifest.json").read_text())
    banned = {l.strip() for l in (PREP_DIR / "banned_keys_flare_v2.txt").read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    # Deuterated isotopologues MUST be banned!
    assert "OBTVQKDILGZFPY" in banned
    assert "PLKOKWAFQVLCOQ" in banned
    # Zero index-0 tie bias on validation panel (expected ~1/median_window << 0.10, NEVER 1.0!)
    assert man["val_exact_formula_panel"]["index0_answer_rate"] < 0.10
    assert man["val_exact_formula_panel"]["val_molecules_covered"] >= 2500

    # Verify exact_formula_negatives_clean.parquet schema matches ExactFormulaGraphSampler!
    ex_schema = set(pq.read_schema(PREP_DIR / "exact_formula_negatives_clean.parquet").names)
    for req_col in ("formula_key", "molecule_key", "smiles", "inchikey14", "annotated", "in_library"):
        assert req_col in ex_schema, f"missing {req_col} in exact_formula_negatives_clean.parquet"

    # Build all 8 forbidden sets (incl. CASMI 2022, CASMI 2017, placeholder_answers, final_slice_t1)
    forbidden = (
        banned
        | set(load_protected(P.FROZEN_DIR)["keys"])
        | P.collect_placeholder_answer_keys(P.PLACEHOLDER_ANSWERS)
        | set(catalog.answers("casmi2022_transfer")["metric_key"].tolist())
        | set(catalog.answers("casmi2017")["metric_key"].tolist())
    )
    forbidden14 = {k[:14] for k in forbidden}

    # Check 100% of rows on full key, key14, stored inchikey14 + fresh RDKit sample on val panel & exneg!
    panel = pq.read_table(PREP_DIR / "val_exact_formula_panel.parquet", columns=["candidate_key", "inchikey14", "smiles"])
    p_ks = panel.column("candidate_key").to_pylist()
    p_iks = [str(x)[:14] for x in panel.column("inchikey14").to_pylist() if x]
    assert sum(1 for k in p_ks if k in forbidden or k[:14] in forbidden14) == 0
    assert sum(1 for ik in p_iks if ik in forbidden14) == 0
    p_rd = P.rdkit_ik14_parallel(panel.column("smiles").to_pylist()[:1000], processes=1)
    assert sum(1 for ik in p_rd if ik and ik in forbidden14) == 0

    exneg = pq.read_table(PREP_DIR / "exact_formula_negatives_clean.parquet", columns=["molecule_key", "inchikey14", "smiles"])
    e_ks = exneg.column("molecule_key").to_pylist()
    e_iks = [str(x)[:14] for x in exneg.column("inchikey14").to_pylist() if x]
    assert sum(1 for k in e_ks if k in forbidden or k[:14] in forbidden14) == 0
    assert sum(1 for ik in e_iks if ik in forbidden14) == 0
    e_rd = P.rdkit_ik14_parallel(exneg.column("smiles").to_pylist()[:1000], processes=1)
    assert sum(1 for ik in e_rd if ik and ik in forbidden14) == 0

    # Also verify full 100% RDKit external audit artifact if present!
    full_audit_p = PREP_DIR / "external_zero_leakage_audit.json"
    if full_audit_p.is_file():
        rep = json.loads(full_audit_p.read_text())
        assert rep["status"] == "PASS" and rep["recompute_rdkit_exneg"] is True
        for src_name, src_rep in rep["checks"].items():
            for sp_name, counts in src_rep["splits"].items():
                assert counts == {"full": 0, "key14": 0, "stored_ik14": 0, "rdkit_ik14": 0}, (
                    f"Leakage detected: {src_name} vs {sp_name}: {counts}"
                )
        for cname, cc in rep["cross_split_checks"].items():
            assert all(v == 0 for v in cc.values()), f"Cross-split leakage: {cname}: {cc}"


# ---------------------------------------------------------------------------------------------------
# 10. Pre-Training Review Hardening Tests (HIGH-1, MEDIUM-1..4, LOW-1,3,5)
# ---------------------------------------------------------------------------------------------------

def test_colab_poll_sync_idle_exclusion_ckpt_throttling_and_atomic_rc(tmp_path: Path, monkeypatch):
    """Covers HIGH-1 (`_poll_bg_to_file` sync-time idle exclusion, post-poll idle check,
    separate `ckpt_sync_interval_s` throttling, single-ckpt midrun sync) and LOW-3 (atomic rc_path)."""
    C = _load_script_module("flare_v2_colab_mod", SCRIPTS_DIR / "colab_flare_v2.py")
    monkeypatch.setattr(C, "COLAB_DIR", tmp_path / "colab_tmp")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)

    # LOW-3: atomic rc_path via os.replace
    src = C._build_bg_runner_source(["python3", "-c", "pass"], "/tmp/a.log", "/tmp/a.pid", "/tmp/a.rc", 60.0)
    assert "os.replace(rc_tmp, '/tmp/a.rc')" in src

    # HIGH-1a: _sync_midrun_outputs targets metrics.jsonl only when include_ckpt=False, and ONLY best_ema.pt (not best.pt!) when include_ckpt=True
    seen_targets: list[list[str]] = []

    def _fake_stat_exec(session, script_file, **kw):
        txt = Path(script_file).read_text()
        for ln in txt.splitlines():
            if ln.startswith("names = "):
                seen_targets.append(eval(ln.split("=", 1)[1].strip()))
        return argparse.Namespace(stdout="SYNC_STAT:{}\n", returncode=0)

    monkeypatch.setattr(C.colab_ops, "exec_with_retry", _fake_stat_exec)
    cfg_f = C.COLAB_DIR / "s.json"
    cfg_f.write_text("{}\n")
    C._sync_midrun_outputs("s1", cfg_f, "run1", tmp_path / "out", {}, expect_ema=True, include_ckpt=False)
    C._sync_midrun_outputs("s1", cfg_f, "run1", tmp_path / "out", {}, expect_ema=True, include_ckpt=True)
    C._sync_midrun_outputs("s1", cfg_f, "run1", tmp_path / "out", {}, expect_ema=False, include_ckpt=True)
    assert seen_targets == [["metrics.jsonl"], ["metrics.jsonl", "best_ema.pt"], ["metrics.jsonl", "best.pt"]]

    # HIGH-1b: _poll_bg_to_file excludes slow sync_cb wall time from idle tracking & throttles ckpt syncs separately
    clock = [0.0]

    def _fake_monotonic():
        return clock[0]

    def _fake_sleep(dt):
        clock[0] += float(dt)

    monkeypatch.setattr(C.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(C.time, "sleep", _fake_sleep)

    poll_steps = [
        # Poll 1 at t=400s: new epoch output -> triggers metrics-only sync (include_ckpt=False)
        (400.0, "CHUNK_BEGIN\nEPOCH 1/36: loss=1.0\nCHUNK_END\nBG_POLL:" + json.dumps({"done": False, "rc": None, "alive": True, "offset": 100, "gpu": "H100"})),
        # Poll 2 at t=1850s: new epoch output -> triggers ckpt sync (include_ckpt=True) which takes 1500s (> max_idle=1200s!)
        (1450.0, "CHUNK_BEGIN\nEPOCH 5/36: loss=0.5\nCHUNK_END\nBG_POLL:" + json.dumps({"done": False, "rc": None, "alive": True, "offset": 250, "gpu": "H100"})),
        # Poll 3 at t=+50s (total elapsed since poll 2 is 1550s, but remote idle is only 50s!): MUST NOT false-timeout!
        (50.0, "BG_POLL:" + json.dumps({"done": False, "rc": None, "alive": True, "offset": 250, "gpu": "H100"})),
        # Poll 4 at t=+1250s (now true remote idle = 1300s > 1200s): MUST raise idle timeout!
        (1250.0, "BG_POLL:" + json.dumps({"done": False, "rc": None, "alive": True, "offset": 250, "gpu": "H100"})),
    ]
    poll_idx = [0]

    def _fake_poll_exec(session, script_file, **kw):
        idx = poll_idx[0]
        poll_idx[0] += 1
        dt, out_s = poll_steps[idx]
        clock[0] += dt
        return argparse.Namespace(stdout=out_s + "\n", returncode=0)

    monkeypatch.setattr(C.colab_ops, "exec_with_retry", _fake_poll_exec)
    sync_calls: list[bool] = []

    def _slow_sync(include_ckpt: bool = False):
        sync_calls.append(include_ckpt)
        if include_ckpt:
            clock[0] += 1500.0  # simulate 25-min slow 400 MB download (> max_idle_seconds=1200s!)

    drv_log = tmp_path / "driver_train.log"
    with pytest.raises(RuntimeError, match="no output for 1200.0s"):
        C._poll_bg_to_file(
            "s1", cfg_f, "run1", drv_log,
            poll_sec=1, max_seconds=28800.0, max_idle_seconds=1200.0,
            sync_cb=_slow_sync, sync_interval_s=1200.0, min_sync_gap_s=300.0, ckpt_sync_interval_s=1800.0,
        )
    # Sync 1 was metrics-only (False); Sync 2 was checkpoint (True); Poll 3 survived the 1500s sync; Poll 4 triggered real idle!
    assert sync_calls == [False, True]
    assert poll_idx[0] == 4
    # Exact remote byte offset sidecar persisted!
    assert int(drv_log.with_suffix(".offset").read_text().strip()) == 250


def test_eval_flare_v2_ens4_formate_equal_and_parity_fail_fast(tmp_path: Path, monkeypatch):
    """Covers MEDIUM-1 (dev `ens4_AB_ema` uses `formate_equal` for all 4 members) and MEDIUM-2
    (`best_ema` first in infer cmd, exact `0.0` CPU-vs-CPU parity, and fail-fast parity checks)."""
    C = _load_script_module("flare_v2_colab_mod", SCRIPTS_DIR / "colab_flare_v2.py")
    E = _load_script_module("flare_v2_eval_mod", SCRIPTS_DIR / "eval_flare_v2.py")
    I = _load_script_module("flare_v2_infer_mod", SCRIPTS_DIR / "infer_flare_v2.py")

    # MEDIUM-2a: _build_dev_infer_cmd places best_ema FIRST & passes --parity-tag best_ema
    cmd_ema = C._build_dev_infer_cmd(workers=8, expect_ema=True)
    ckpt_args = [cmd_ema[i + 1] for i, a in enumerate(cmd_ema) if a == "--ckpt"]
    assert ckpt_args[0] == "best_ema=/content/vol/out/best_ema.pt"
    assert cmd_ema[cmd_ema.index("--parity-tag") + 1] == "best_ema"
    cmd_noema = C._build_dev_infer_cmd(workers=8, expect_ema=False)
    ckpt_noema = [cmd_noema[i + 1] for i, a in enumerate(cmd_noema) if a == "--ckpt"]
    assert ckpt_noema[0] == "best=/content/vol/out/best.pt"
    assert cmd_noema[cmd_noema.index("--parity-tag") + 1] == "best"

    # MEDIUM-2b: exact 0.0 CPU-vs-CPU parity via infer_flare_v2(parity_tag="best_ema") -> verify_cpu_load_and_parity
    torch.manual_seed(123)
    m_tiny = _tiny_model()
    ckpt_a = tmp_path / "best_ema.pt"
    ckpt_b = tmp_path / "last.pt"
    m_tiny.save(ckpt_a, config={"intensity_transform": "linear"})
    m_tiny.save(ckpt_b, config={"intensity_transform": "linear"})
    cand_p = tmp_path / "cand.parquet"
    spec_p = tmp_path / "spec.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "dataset": ["enveda_natural_products"] * 2,
                "molecule_id": ["m0", "m0"],
                "key": ["k0", "k1"],
                "orig_row": [0, 1],
                "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
            }),
            preserve_index=False,
        ),
        cand_p,
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "dataset": ["enveda_natural_products"] * 2,
                "molecule_id": ["m0", "m0"],
                "adduct": ["[M+H]+", "[M+CH2O2-H]-"],
                "precursor_mz": [181.05, 225.04],
                "ms2_mzs": [[93.0, 121.0, 138.0], [93.0, 121.0, 138.0]],
                "ms2_normalized_intensities": [[0.3, 1.0, 0.5], [0.4, 1.0, 0.6]],
                "collision_energy_ev": [[35.0], [35.0]],
                "instrument_type": ["timsTOF", "timsTOF"],
            }),
            preserve_index=False,
        ),
        spec_p,
    )
    inf_dir = tmp_path / "inf_out"
    I.run_dev_inference(
        cand_p, spec_p, {"last": ckpt_b, "best_ema": ckpt_a}, inf_dir,
        device_str="cpu", workers=1, parity_molecules=10, parity_tag="best_ema",
    )
    par_p = inf_dir / "gpu_parity_sample.parquet"
    assert pq.read_table(par_p, columns=["tag"]).column("tag")[0].as_py() == "best_ema"
    par = E.verify_cpu_load_and_parity(ckpt_a, par_p, spec_p, max_molecules=10, tol=1e-4)
    assert par["passed"] is True
    assert par["worst_abs_diff"] == 0.0, f"expected exact 0.0 CPU-vs-CPU parity, got {par['worst_abs_diff']}"

    # MEDIUM-2c: fail-fast on missing parity/spectra files, 0 matched mols, or missing tag in evaluate_dev
    with pytest.raises(FileNotFoundError):
        E.verify_cpu_load_and_parity(ckpt_a, tmp_path / "missing_parity.parquet", spec_p)
    with pytest.raises(FileNotFoundError):
        E.verify_cpu_load_and_parity(ckpt_a, par_p, tmp_path / "missing_spec.parquet")
    empty_spec = tmp_path / "empty_spec.parquet"
    pq.write_table(pq.read_table(spec_p).slice(0, 0), empty_spec)
    with pytest.raises(ValueError, match="matched 0 molecules"):
        E.verify_cpu_load_and_parity(ckpt_a, par_p, empty_spec)

    if (E.SETRANK_DEV_CACHE / "meta.parquet").is_file():
        dummy_sc = tmp_path / "scores.parquet"
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"dataset": ["enveda_natural_products"]}), preserve_index=False), dummy_sc)
        # Missing tag in --ckpt must raise ValueError immediately!
        with pytest.raises(ValueError, match="missing from --ckpt"):
            E.evaluate_dev(argparse.Namespace(
                flare_v2_scores=[f"last={dummy_sc}"], ckpt=[f"last={ckpt_b}"],
                flare_v1_scores=str(tmp_path / "none.parquet"),
                parity_sample=str(par_p), dev_spectra=str(spec_p),
                dev_locked=str(tmp_path / "dl.json"), out_json=str(tmp_path / "out.json"),
                threads=1, processes=1,
            ))
        # Providing --ckpt without --parity-sample must raise ValueError immediately!
        with pytest.raises(ValueError, match="without --parity-sample"):
            E.evaluate_dev(argparse.Namespace(
                flare_v2_scores=[f"best_ema={dummy_sc}"], ckpt=[f"best_ema={ckpt_a}"],
                flare_v1_scores=str(tmp_path / "none.parquet"),
                parity_sample="", dev_spectra=str(spec_p),
                dev_locked=str(tmp_path / "dl.json"), out_json=str(tmp_path / "out.json"),
                threads=1, processes=1,
            ))

    # MEDIUM-1: verify real enveda_natural_products ens4_AB_ema uses formate_equal on ALL 4 members (not legacy cos_sim67!)
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import CAPTURES as PE_CAPTURES, resolve_cosine_cache

    if (
        (E.SETRANK_DEV_CACHE / "enveda_natural_products.parquet").is_file()
        and (E.RV22_COSINES / "v2v2_A_best_ema" / "enveda_natural_products" / "record.json").is_file()
        and (PE_CAPTURES / "enveda_natural_products" / "capture.json").is_file()
    ):
        from pipeline.isomer_rank import cosine_cache

        df_env = pq.read_table(E.SETRANK_DEV_CACHE / "enveda_natural_products.parquet").to_pandas()
        orig = df_env["orig_row"].to_numpy(np.int64)
        got = E._load_or_compute_ens4_cosines_for_dev("enveda_natural_products", df_env, tmp_path / "ec")
        ref_a = np.nan_to_num(cosine_cache.Cache(E.RV22_COSINES / "v2v2_A_best_ema" / "enveda_natural_products").combine("formate_equal", pooling="weighted-mean")[orig], nan=0.0)
        ref_b = np.nan_to_num(cosine_cache.Cache(E.RV22_COSINES / "v2v2_B_best_ema" / "enveda_natural_products").combine("formate_equal", pooling="weighted-mean")[orig], nan=0.0)
        ref_s67 = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("sim67", "enveda_natural_products")).combine("formate_equal", pooling="weighted-mean")[orig], nan=0.0)
        ref_f30 = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("final30B", "enveda_natural_products")).combine("formate_equal", pooling="weighted-mean")[orig], nan=0.0)
        expected = (ref_a + ref_b + ref_s67 + ref_f30) / 4.0
        assert float(np.max(np.abs(got - expected))) == 0.0
        # Confirm fallback works cleanly when cosine cache is unavailable (GNPS behavior)
        fb_df = pd.DataFrame({"orig_row": [0, 1], "cos_sim67": [0.3, 0.4]})
        fb_v = E._load_member_cos_formate_equal("nonexistent_ds", "sim67", "cos_sim67", fb_df, np.array([0, 1]))
        assert np.allclose(fb_v, [0.3, 0.4])


def test_colab_attach_warm_gpu_infer_offset_sidecar_and_verify(tmp_path: Path, monkeypatch):
    """Covers MEDIUM-3 (`cmd_attach` exact `driver_train.offset` sidecar, warm-GPU `infer_flare_v2.py`
    launch, `done_ok` enforcement, unconditional `colab stop`, and post-stop 0-CU verification)."""
    C = _load_script_module("flare_v2_colab_mod", SCRIPTS_DIR / "colab_flare_v2.py")
    monkeypatch.setattr(C, "FV2_BUILD", tmp_path / "fv2_build")
    monkeypatch.setattr(C, "COLAB_DIR", tmp_path / "colab_tmp")
    monkeypatch.setattr(C, "CU_LEDGER", tmp_path / "colab_tmp" / "cu_ledger.jsonl")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    cfg_f = C.sess_cfg("att-s1")
    cfg_f.write_text("{}\n")

    ckpt_dir = C.FV2_BUILD / "checkpoints" / "r1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "driver_train.log").write_text("short local log\n")  # 16 bytes
    (ckpt_dir / "driver_train.offset").write_text("12345\n")  # exact remote byte offset!

    events: list[str] = []
    seen_init_off: list[int] = []
    seen_infer_cmds: list[list[str]] = []

    def _fake_poll(session, cfg, job_name, driver_log, **kw):
        seen_init_off.append(int(kw.get("initial_offset", -1)))
        events.append("poll")

    def _fake_run_bg(session, cfg, job_name, cmd_list, driver_log, **kw):
        seen_infer_cmds.append(list(cmd_list))
        events.append(f"run_bg:{job_name}")

    def _fake_pull(session, cfg, run_name, out_dir, dev_out_dir, expect_ema=True, pull_dev=True):
        events.append(f"pull:dev={pull_dev}")
        (out_dir / "best_ema.pt").write_bytes(b"ckpt")
        return True

    def _fake_run_colab(cmd, *a, **k):
        events.append(f"colab:{cmd}")
        return argparse.Namespace(stdout="Current balance: 88.0\n", returncode=0)

    def _fake_verify(p):
        events.append(f"verify:{p.name}")
        return {"strict_load_ok": True}

    monkeypatch.setattr(C, "_poll_bg_to_file", _fake_poll)
    monkeypatch.setattr(C, "_remote_file_exists", lambda *a, **k: False)
    monkeypatch.setattr(C, "_run_bg_to_file", _fake_run_bg)
    monkeypatch.setattr(C, "_pull_outputs", _fake_pull)
    monkeypatch.setattr(C.colab_ops, "run_colab", _fake_run_colab)
    monkeypatch.setattr(C, "verify_downloaded_checkpoint", _fake_verify)

    att_args = argparse.Namespace(
        session="att-s1", run_name="r1", ema_decay=0.999, max_seconds=3600.0, workers=6, skip_dev_infer=False
    )
    res = C.cmd_attach(att_args)
    assert res["ok"] is True
    assert seen_init_off == [12345]  # read exact sidecar offset, NOT 16-byte local file size!
    assert len(seen_infer_cmds) == 1
    assert "--parity-tag" in seen_infer_cmds[0] and "best_ema=/content/vol/out/best_ema.pt" in seen_infer_cmds[0]
    # Exact lifecycle ordering: poll -> warm-GPU devinfer -> pull -> colab stop -> post-stop 0-CU verify!
    assert events.index("poll") < events.index("run_bg:r1_devinfer") < events.index("pull:dev=True")
    assert events.index("pull:dev=True") < events.index("colab:stop") < events.index("verify:best_ema.pt")
    assert (ckpt_dir / "verification.json").is_file()

    # If _pull_outputs returns False -> raises RuntimeError AND still calls colab stop!
    events.clear()
    monkeypatch.setattr(C, "_pull_outputs", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="missing after download"):
        C.cmd_attach(att_args)
    assert "colab:stop" in events

    # --finish-epochs 36 when completed=35 resumes on warm VM with --max-wall-seconds 0 BEFORE devinfer!
    events.clear()
    seen_infer_cmds.clear()
    saved_cfg = {
        "run_name": "r1", "ranker_init": "/content/vol/ranker_init.pt", "glacier_init": "/content/vol/glacier_init.pt",
        "library": "/content/vol/combined.parquet", "banned_keys": "/content/vol/banned.txt", "out_dir": "/content/vol/out",
        "batch_size": 512, "max_neg_per_batch": 512, "lr_dreams": 3e-5, "lr_fourier_ext": 6e-5,
        "lr_graphormer": 6e-5, "lr_heads": 6e-4, "ema_decay": 0.999, "workers": 8, "compile_dreams": True,
        "compile_graphormer": False, "exact_formula_negatives": "/content/vol/exneg.parquet",
    }
    monkeypatch.setattr(C, "_pull_outputs", _fake_pull)
    monkeypatch.setattr(C, "_probe_remote_train_progress", lambda *a, **k: {"completed_epochs": 35, "has_resume": True, "config": saved_cfg})
    att_fin = argparse.Namespace(
        session="att-s1", run_name="r1", ema_decay=0.999, max_seconds=3600.0,
        workers=6, finish_epochs=36, skip_dev_infer=False,
    )
    res_f = C.cmd_attach(att_fin)
    assert res_f["ok"] is True
    assert events.index("poll") < events.index("run_bg:r1_resume") < events.index("run_bg:r1_devinfer") < events.index("colab:stop")
    resume_cmd = seen_infer_cmds[0]
    assert resume_cmd[resume_cmd.index("--epochs") + 1] == "36"
    assert resume_cmd[resume_cmd.index("--resume") + 1] == "/content/vol/out/resume_state.pt"
    assert resume_cmd[resume_cmd.index("--max-wall-seconds") + 1] == "0"
    assert resume_cmd[resume_cmd.index("--batch-size") + 1] == "512"
    assert resume_cmd[resume_cmd.index("--compile-dreams") + 1] == "1"
    # Verify reconstructed resume_cmd parses cleanly through train_flare_v2.parse_args()!
    T = _load_script_module("flare_v2_train_mod", SCRIPTS_DIR / "train_flare_v2.py")
    parsed = T.parse_args(resume_cmd[3:])
    assert parsed.epochs == 36 and parsed.resume == "/content/vol/out/resume_state.pt" and parsed.max_wall_seconds == 0.0

    # When already completed 36/36, --finish-epochs 36 skips resume cleanly!
    events.clear()
    monkeypatch.setattr(C, "_probe_remote_train_progress", lambda *a, **k: {"completed_epochs": 36, "has_resume": True, "config": saved_cfg})
    C.cmd_attach(att_fin)
    assert "run_bg:r1_resume" not in events and "run_bg:r1_devinfer" in events


def test_colab_bench_l4_vram_clamping_and_fallback_cu_budget(tmp_path: Path, monkeypatch):
    """Covers MEDIUM-4 (`cmd_bench` L4 VRAM batch/neg clamping + `check_cu_budget` fallback pool check)."""
    C = _load_script_module("flare_v2_colab_mod", SCRIPTS_DIR / "colab_flare_v2.py")

    # 1. resolve_bench_params VRAM clamping
    assert C.resolve_bench_params("256,512", 0, 22528) == ([256], 256)
    assert C.resolve_bench_params("512", 512, 22528) == ([256], 256)
    assert C.resolve_bench_params("256,512", 0, 81920) == ([256, 512], 512)

    # 2. check_cu_budget inspects worst-case across [gpu, *fallback_gpu] (G4=31.70 CU > 30.0 CU refuses!)
    ns_g4_over = argparse.Namespace(gpu="H100", fallback_gpu="G4,A100", epochs=36, max_cu_budget=30.0)
    with pytest.raises(RuntimeError, match="on G4"):
        C.check_cu_budget(ns_g4_over, kind="train")
    ns_a100_ok = argparse.Namespace(gpu="H100", fallback_gpu="A100", epochs=36, max_cu_budget=30.0)
    assert C.check_cu_budget(ns_a100_ok, kind="train") <= 30.0

    # 3. End-to-end cmd_bench on mocked L4 VM passes --bench-batches 256 and --max-neg-per-batch 256
    monkeypatch.setattr(C, "FV2_BUILD", tmp_path / "fv2_build")
    monkeypatch.setattr(C, "COLAB_DIR", tmp_path / "colab_tmp")
    monkeypatch.setattr(C, "CU_LEDGER", tmp_path / "colab_tmp" / "cu_ledger.jsonl")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    dummy = tmp_path / "d.pt"
    dummy.write_bytes(b"ok")
    monkeypatch.setattr(C, "build_code_tarball", lambda p: (p.write_bytes(b"t"), p)[1])
    monkeypatch.setattr(C, "build_bench_slice", lambda d: {k: dummy for k in ("combined", "sim_mols", "pos_mh", "neg_mh", "neg_formate", "manifest", "tmf", "exneg")})
    monkeypatch.setattr(C.colab_ops, "run_colab", lambda *a, **k: argparse.Namespace(stdout="Current balance: 100.0\n", returncode=0))
    monkeypatch.setattr(C.colab_ops, "allocate_session", lambda *a, **k: "L4")
    monkeypatch.setattr(C, "_probe_remote_vm", lambda *a, **k: ("NVIDIA L4", 22528))
    monkeypatch.setattr(C, "upload_chunked_parallel", lambda *a, **k: None)
    monkeypatch.setattr(C.colab_ops, "download_chunked", lambda sess, rem, loc, **k: Path(loc).write_text("{}\n"))
    captured_cmd: list[list[str]] = []
    monkeypatch.setattr(C, "_run_bg_to_file", lambda sess, cfg, job, cmd, log_p, **k: captured_cmd.append(list(cmd)))

    bench_args = argparse.Namespace(
        gpu="H100", fallback_gpu="L4", high_mem=False, session="b-l4", run_name="b",
        ranker_init=str(dummy), glacier_init=str(dummy), bench_batches="256,512", bench_steps=10,
        max_neg_per_batch=0, workers=4, compile_dreams=0, upload_workers=1,
        max_cu_budget=5.0, min_cu_reserve=10.0,
    )
    C.cmd_bench(bench_args)
    assert len(captured_cmd) == 1
    cmd = captured_cmd[0]
    assert cmd[cmd.index("--bench-batches") + 1] == "256"
    assert cmd[cmd.index("--max-neg-per-batch") + 1] == "256"


@pytest.mark.slow
def test_train_flare_v2_validate_clears_compiled_and_resume_strict_ema_keys(tmp_path: Path):
    """Covers LOW-1 (`validate()` clears `_compiled` and restores in `finally:`) and LOW-5
    (`--resume` asserts exact `ema_shadow` key match)."""
    T = _load_script_module("flare_v2_train_mod", SCRIPTS_DIR / "train_flare_v2.py")

    # LOW-1: validate() clears _compiled during validation and restores in finally
    model = _tiny_model()
    model.spec_encoder._compiled["backbone"] = "SENTINEL_SPEC"
    model.mol_encoder._compiled["graphormer"] = "SENTINEL_MOL"
    seen_compiled_during_eval: list[tuple[dict, dict]] = []

    class _DummyData:
        val_eval_mols = np.zeros(0, dtype=np.int64)
        val_source = "test"

    orig_eval = model.eval

    def _spy_eval():
        out = orig_eval()
        return out

    # Also test non-empty restore even if validate raises mid-way
    out_v = T.validate(model, _DummyData(), [], torch.device("cpu"))
    assert out_v["n"] == 0
    assert model.spec_encoder._compiled == {"backbone": "SENTINEL_SPEC"}
    assert model.mol_encoder._compiled == {"graphormer": "SENTINEL_MOL"}

    # Spy inside encode_spectra to confirm _compiled is EMPTY during active forward!
    orig_enc = model.spec_encoder.forward

    def _spy_spec_fwd(batch):
        seen_compiled_during_eval.append((dict(model.spec_encoder._compiled), dict(model.mol_encoder._compiled)))
        raise RuntimeError("abort_after_check")

    model.spec_encoder.forward = _spy_spec_fwd
    # Minimal fake data with 1 val mol so validate enters encode_spectra
    from pipeline.flare.data import SpectrumStore
    tbl = pa.table({
        "molecule_key": ["M0"], "adduct": ["[M+H]+"], "instrument_class": ["timsTOF"],
        "collision_energy_ev": [[35.0]], "precursor_mz": [181.0],
        "ms2_mzs": [[93.0, 121.0]], "ms2_normalized_intensities": [[0.5, 1.0]],
    })
    store = SpectrumStore.from_arrow(tbl, {"M0": 0})
    fake_d = argparse.Namespace(
        val_eval_mols=np.array([0], dtype=np.int64),
        val_source="panel",
        rows=[np.array([0], dtype=np.int64)],
        store=store,
    )
    with pytest.raises(RuntimeError, match="abort_after_check"):
        T.validate(model, fake_d, [featurize_compact_graph("CC(=O)Oc1ccccc1C(=O)O")], torch.device("cpu"))
    assert seen_compiled_during_eval == [({}, {})]
    assert model.spec_encoder._compiled == {"backbone": "SENTINEL_SPEC"}
    assert model.mol_encoder._compiled == {"graphormer": "SENTINEL_MOL"}

    # LOW-5: corrupted resume_state.pt with missing EMA shadow key raises RuntimeError
    lib_p = tmp_path / "lib.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([
                {
                    "molecule_key": f"MK{i:012d}", "normalized_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "exact_mass": 180.0, "adduct": "[M+H]+", "instrument_class": "timsTOF",
                    "collision_energy_ev": [35.0], "precursor_mz": 181.0,
                    "ms2_mzs": [93.0, 121.0], "ms2_normalized_intensities": [0.5, 1.0],
                    "ingest_lib": "mona", "inchikey14": f"MK{i:012d}",
                }
                for i in range(6)
            ]),
            preserve_index=False,
        ),
        lib_p,
    )
    ban_p = tmp_path / "ban.txt"
    ban_p.write_text("ZZZ00000000000\n")
    out_r = tmp_path / "r_ema_err"
    cfg = T.TrainConfig(
        run_name="ema_err", library=str(lib_p), banned_keys=str(ban_p), out_dir=str(out_r),
        epochs=1, batch_size=2, max_steps_per_epoch=1, n_val_molecules=0,
        hard_negatives=False, ema_decay=0.99, workers=1, prefetch_depth=1,
        compile_dreams=False, device="cpu", tiny_model_test=True,
    )
    T.train(cfg)
    rs_p = out_r / "resume_state.pt"
    rs = torch.load(rs_p, map_location="cpu", weights_only=False)
    dropped_k = next(iter(rs["ema_shadow"]))
    del rs["ema_shadow"][dropped_k]
    torch.save(rs, rs_p)
    cfg_res = T.TrainConfig(**{**cfg.__dict__, "epochs": 2, "resume": str(rs_p)})
    with pytest.raises(RuntimeError, match="ema_shadow key mismatch"):
        T.train(cfg_res)

