"""Comprehensive CPU unit & regression tests for Track v3 Dev/External Evaluation & Combiner v3 Harness.

Pure CPU, fast, ZERO Colab GPU allocations, ZERO CASMI data reads:
  1. Hard CASMI lock refusal across ALL 4 scripts (`infer_v3_bundle.py`, `colab_infer_v3_dev.py`,
     `fit_eval_v3_dev.py`, `eval_v3_external_locked.py`), including SHA-256 tamper detection on
     `dev_locked_v3.json`, unauthorized checkpoints, and `--plan` 0-CU dry-run verification.
  2. Exact GLACIER v3 dual-mode composition math (`compose_glacier_pos_neg` + `infer_glaciers`)
     matching production `simulated.candidate_routed_similarity` / `simulated.routed_cosines` to `< 1e-12`!
  3. Combiner v3 invariants (`zero_refit_vp`, `linear_vp`, `context_vp`):
     - `weight >= 0` across all global & regime channels,
     - exact `0%` spectral-to-prior variance shrinkage (`abs(std_new / std_target - 1.0) < 1e-6`),
     - strict zero-leakage exclusion of `fold == 'external_check'` (`0.0` parameter drift under poisoned labels!),
     - full `spectral_combiner_v2.validate_config` & JSON/SHA-256 roundtrip compatibility,
     - Top-3 `build_dev_locked_v3` sealing and byte-level tamper rejection.
  4. End-to-end `infer_v3_bundle.py` schema, row alignment, zero-Inf/NaN, and EXACT production parity:
     - Tiny Hybrid Ranker v3 checkpoint: `< 1e-12` parity vs `contrastive.cosines_of_several` for BOTH `fe` & `ma`!
     - Tiny Conditioned FLARE v3 (`condition_molecule=True, proj_kind="res_ln", attention_mask_mode="key"`) AND
       Unconditioned FLARE: `< 1e-5` parity vs `pipeline.flare.scorer.score_shortlist` across `legacy`, `fe`, `ma`!
     - `combine_ranker_parts` (`zscore_mean` & `calibrated_mean`) and `ExternalScoreStore` incremental merging.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.flare.model import FlareMaxSimModel  # noqa: E402
from pipeline.flare.scorer import score_shortlist as flare_score_shortlist  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    contrastive,
    scorers,
    simulated,
    spectral_combiner_v2 as scv2,
)
from pipeline.isomer_rank.model import (  # noqa: E402
    DreamsBackbone,
    HybridStructureEncoder,
    PairModel,
    SpectrumEncoder,
    backbone_args,
)
from pipeline.results.v3_eval.scripts import (  # noqa: E402
    colab_infer_v3_dev as COLAB_V3,
    eval_v3_external_locked as EXT_V3,
    fit_eval_v3_dev as DEV_V3,
    infer_v3_bundle as IV3,
)

TINY_DREAMS_ARGS = {
    "d_fourier": 32,
    "d_peak": 16,
    "n_layers": 1,
    "n_heads": 2,
    "ff_fourier_depth": 1,
    "ff_fourier_d": 16,
    "fourier_strategy": "voronov_et_al",
    "fourier_num_freqs": 16,
    "fourier_min_freq": 1e-3,
    "dropout": 0.0,
    "att_dropout": 0.0,
    "ff_dropout": 0.0,
    "residual_dropout": 0.0,
    "attention_mask_mode": "key",
}
TINY_GRAPHORMER_ARGS = {
    "num_atom_features": 89,
    "num_degree": 8,
    "num_edge_features": 30,
    "num_spatial": 1025,
    "num_edge_dis": 10,
    "edge_type": "multi_hop",
    "multi_hop_max_dist": 10,
    "num_encoder_layers": 1,
    "embedding_dim": 16,
    "ffn_embedding_dim": 32,
    "num_attention_heads": 2,
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
}

REAL_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "O=C(O)c1ccccc1O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(=O)Nc1ccc(O)cc1",
    "COc1ccc(C=O)cc1O",
    "CC(=O)c1ccc(O)cc1",
]


def _make_tiny_ranker_v3_ckpt(
    path: Path,
    seed: int = 11,
    *,
    strip_stereo: bool = False,
    instrument_vocab_size: int = 7,
) -> Path:
    torch.manual_seed(seed)
    b_ns = backbone_args(TINY_DREAMS_ARGS)
    bb = DreamsBackbone(b_ns)
    spec_enc = SpectrumEncoder(
        bb,
        fourier_periods=(2000.0, 4000.0),
        condition_mode="additive",
        use_instrument_token=True,
        instrument_vocab_size=instrument_vocab_size,
    )
    struct_enc = HybridStructureEncoder(
        out_dim=b_ns.d_model, hidden_fp=32, hidden_maccs=16, hidden_desc=16,
        n_blocks=1, swiglu_hidden=32, dropout=0.0,
    )
    model = PairModel(
        spec_enc, struct_enc, vars(b_ns), mixed_precision=False, strip_stereo=strip_stereo,
    ).eval()
    model.save(
        path,
        config={"run_name": f"tiny_r3_{seed}", "intensity_transform": "linear"},
        calibration={"cosine_mean": 0.10, "cosine_std": 0.05, "within_mol_std": 0.025 + 0.005 * (seed % 3)},
    )
    return path


def _make_tiny_flare_ckpt(
    path: Path,
    *,
    condition_molecule: bool,
    seed: int = 22,
    strip_stereo: bool = False,
    instrument_vocab_size: int = 7,
) -> Path:
    torch.manual_seed(seed)
    model = FlareMaxSimModel.build(
        d_int=16,
        dreams_args=TINY_DREAMS_ARGS,
        graphormer_args=TINY_GRAPHORMER_ARGS,
        fourier_periods=(2000.0, 4000.0),
        condition_mode="additive",
        use_instrument_token=True,
        instrument_vocab_size=instrument_vocab_size,
        attention_mask_mode="key",
        proj_kind="res_ln" if condition_molecule else "linear",
        proj_dropout=0.0,
        condition_molecule=condition_molecule,
        mol_cond_dim=16,
        strip_stereo=strip_stereo,
        mixed_precision=False,
        chunk_m=4,
    ).eval()
    if condition_molecule:
        # Make MoleculeConditioner non-zero so conditioned vs unconditioned path is genuinely exercised!
        with torch.no_grad():
            torch.manual_seed(seed + 100)
            model.mol_encoder.conditioner.in_adduct.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.in_energy.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.in_instrument.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.out_adduct.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.out_energy.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.out_instrument.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.out_film.weight.normal_(0.0, 0.1)
            model.mol_encoder.conditioner.out_film.bias.normal_(0.0, 0.05)
    model.save(path, config={"run_name": f"tiny_fl_{seed}", "intensity_transform": "linear"})
    return path


def _write_synthetic_bundle(tmp_path: Path, dataset_name: str = "enveda_natural_products") -> tuple[Path, Path]:
    cand_rows = [
        {"dataset": dataset_name, "molecule_id": "M0", "key": "K0", "orig_row": 10, "smiles": REAL_SMILES[0], "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M0", "key": "K1", "orig_row": 11, "smiles": REAL_SMILES[1], "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M0", "key": "K_BAD", "orig_row": 12, "smiles": "NOT_A_VALID_SMILES", "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M1", "key": "K2", "orig_row": 20, "smiles": REAL_SMILES[2], "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M1", "key": "K3", "orig_row": 21, "smiles": REAL_SMILES[3], "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M2", "key": "K4", "orig_row": 30, "smiles": REAL_SMILES[4], "in_shortlist": True},
        {"dataset": dataset_name, "molecule_id": "M2", "key": "K5", "orig_row": 31, "smiles": REAL_SMILES[5], "in_shortlist": False},
    ]
    spec_rows = [
        {
            "dataset": dataset_name, "molecule_id": "M0", "adduct": "[M+H]+", "precursor_mz": 181.05,
            "ms2_mzs": [121.0284, 138.0311, 163.0390], "ms2_normalized_intensities": [1.0, 0.5, 0.25],
            "collision_energy_ev": [20.0, 40.0, 60.0], "instrument_type": "timsTOF",
        },
        {
            "dataset": dataset_name, "molecule_id": "M0", "adduct": "[M+CH2O2-H]-", "precursor_mz": 225.04,
            "ms2_mzs": [93.0346, 137.0244, 179.0350], "ms2_normalized_intensities": [0.4, 1.0, 0.7],
            "collision_energy_ev": None, "instrument_type": "timsTOF",
        },
        {
            "dataset": dataset_name, "molecule_id": "M1", "adduct": "[M+Na]+", "precursor_mz": 217.07,
            "ms2_mzs": [138.066, 160.048, 195.088], "ms2_normalized_intensities": [0.8, 1.0, 0.3],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
        {
            "dataset": dataset_name, "molecule_id": "M1", "adduct": "[M-H]-", "precursor_mz": 193.07,
            "ms2_mzs": [110.035, 136.051, 150.067], "ms2_normalized_intensities": [0.5, 1.0, 0.4],
            "collision_energy_ev": [40.0], "instrument_type": "timsTOF",
        },
        {
            "dataset": dataset_name, "molecule_id": "M2", "adduct": "[M+NH4]+", "precursor_mz": 170.08,
            "ms2_mzs": [93.033, 125.023, 153.055], "ms2_normalized_intensities": [0.6, 1.0, 0.8],
            "collision_energy_ev": [20.0], "instrument_type": "timsTOF",
        },
    ]
    cand_p = tmp_path / f"{dataset_name}_cands.parquet"
    spec_p = tmp_path / f"{dataset_name}_specs.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(cand_rows), preserve_index=False), cand_p)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(spec_rows), preserve_index=False), spec_p)
    return cand_p, spec_p


def _make_valid_dev_locked_v3(tmp_path: Path, n_arr: int = 3) -> tuple[Path, list[Path], list[Path]]:
    """Build a valid SHA-256-sealed `dev_locked_v3.json` with minimal torch checkpoint files & valid combiner JSONs."""
    ck_rk = tmp_path / "dummy_r3.pt"
    ck_gp = tmp_path / "dummy_g3p.pt"
    ck_gn = tmp_path / "dummy_g3n.pt"
    ck_fl = tmp_path / "dummy_fl3.pt"
    for p, label in (
        (ck_rk, "ranker-v3"),
        (ck_gp, "glacier-v3-pos"),
        (ck_gn, "glacier-v3-neg"),
        (ck_fl, "flare-v3"),
    ):
        torch.save({"stub": label, "strip_stereo": False}, p)

    comb_paths: list[Path] = []
    arrs: list[dict] = []
    for i in range(n_arr):
        cfg = scv2.validate_config({
            "format_version": scv2.FORMAT_VERSION,
            "family": "linear_vp",
            "channels": ["ranker", "glacier", "flare_v1"],
            "channel_scales": {"ranker": 0.06, "glacier": 0.11, "flare_v1": 0.04},
            "channel_corr": [[1.0, 0.4, 0.6], [0.4, 1.0, 0.4], [0.6, 0.4, 1.0]],
            "target_spectral_std": 3.92,
            "global_weights": {"ranker": 0.25, "glacier": 0.35, "flare_v1": 0.40},
            "global_renorm": 4.5 + 0.1 * i,
            "preserve_shortlist_mean": True,
            "iceberg_backfill_into_glacier": False,
            "iceberg_backfill_scale": 1.0,
            "aprior_weight": 0.0,
            "flare_mode": "combined",
            "flare_v1_adduct_weights": "formate_equal",
            "flare_v2_adduct_weights": None,
            "provenance": {"arr_idx": i},
        })
        cp = tmp_path / f"combiner_v3_arr{i}.json"
        csha = scv2.save_config(cfg, cp)
        comb_paths.append(cp)
        arrs.append({
            "id": f"arr_{i}",
            "rationale": f"Synthetic arrangement {i}",
            "with_s4": True,
            "ranker": {
                "preset": "fe",
                "combine_mode": "zscore_mean",
                "checkpoints": [{"tag": "r3A", "preset": "fe", "path": str(ck_rk.resolve()), "sha256": IV3.file_sha256(ck_rk)}],
            },
            "glacier": {
                "pos_tag": "gp1", "pos_mode": "adduct_energy",
                "pos_checkpoint": str(ck_gp.resolve()), "pos_sha256": IV3.file_sha256(ck_gp),
                "neg_tag": "gn1", "neg_mode": "adduct_energy", "neg_null_energy": "inherit",
                "neg_checkpoint": str(ck_gn.resolve()), "neg_sha256": IV3.file_sha256(ck_gn),
            },
            "flare": {
                "mode": "combined",
                "flare_mode": "combined",
                "flare_v1_adduct_weights": "formate_equal",
                "flare_v2_adduct_weights": None,
                "slots": {
                    "flare_v1": {
                        "adduct_weights": "formate_equal",
                        "scales": [1.0],
                        "checkpoints": [{"tag": "fl3A", "path": str(ck_fl.resolve()), "sha256": IV3.file_sha256(ck_fl)}],
                    }
                },
            },
            "combiner_path": str(cp.resolve()),
            "combiner_sha256": csha,
        })
    locked_p = tmp_path / "dev_locked_v3.json"
    DEV_V3.build_dev_locked_v3(arrs, locked_p, verify_files_on_disk=True)
    return locked_p, comb_paths, [ck_rk, ck_gp, ck_gn, ck_fl]


# ---------------------------------------------------------------------------------------------------
# 1. Hard CASMI Lock & SHA-256 Tamper Detection Across ALL 4 Scripts
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_hard_casmi_lock_refusals_and_tamper_detection(tmp_path: Path) -> None:
    locked_p, comb_paths, ckpts = _make_valid_dev_locked_v3(tmp_path)

    # 1a. infer_v3_bundle lock: refuses any CASMI or non-dev dataset without --allow-external + --dev-locked
    for bad_ds in ("casmi2022_transfer", "casmi2017", "my_CASMI_subset", "unknown_external"):
        with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
            IV3.assert_inference_casmi_lock({bad_ds}, allow_external=False)

    # Refuses --allow-external without --dev-locked
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        IV3.assert_inference_casmi_lock({"casmi2022_transfer"}, allow_external=True, dev_locked_path=None)

    # Passes with valid dev_locked_v3.json & authorized checkpoint
    res_ok = IV3.assert_inference_casmi_lock(
        {"casmi2022_transfer"}, allow_external=True, dev_locked_path=locked_p,
        verify_files_on_disk=True, requested_checkpoints=[ckpts[0]],
    )
    assert res_ok is not None and res_ok["n_arrangements"] == 3

    # Refuses unauthorized checkpoint not listed in dev_locked_v3.json (even in remote mode!)
    rogue = tmp_path / "rogue_ckpt.pt"
    rogue.write_bytes(b"unauthorized-weights")
    with pytest.raises(RuntimeError, match="NOT in verified"):
        IV3.verify_dev_locked_v3(locked_p, verify_files_on_disk=False, requested_checkpoints=[rogue])

    # 1b. fit_eval_v3_dev lock
    for bad_ds in ("casmi2022_transfer", "casmi2017", "foo_casmi", "external_test"):
        with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
            DEV_V3.assert_no_casmi([bad_ds])
    DEV_V3.assert_no_casmi(list(DEV_V3.DEV_DATASETS))

    # 1c. eval_v3_external_locked lock: refuses missing --external or missing --dev-locked
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        EXT_V3.enforce_locked_external_gate(False, locked_p)
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        EXT_V3.enforce_locked_external_gate(True, None)
    assert EXT_V3.enforce_locked_external_gate(True, locked_p)["n_arrangements"] == 3

    # Subprocess CLI refusal check for eval_v3_external_locked.py without --external
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline/results/v3_eval/scripts/eval_v3_external_locked.py"), "--dev-locked", str(locked_p)],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "STRICT CASMI LOCK" in (proc.stdout + proc.stderr)

    # 1d. Tamper detection: casmi_read=True, strict_dev_folds_0_4_only=False, tampered combiner JSON, tampered checkpoint
    raw_doc = json.loads(locked_p.read_text())
    bad_flag_p = tmp_path / "bad_flag_locked.json"
    bad_flag_p.write_text(json.dumps({**raw_doc, "casmi_read": True}))
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        IV3.verify_dev_locked_v3(bad_flag_p)

    bad_dev_p = tmp_path / "bad_dev_locked.json"
    bad_dev_p.write_text(json.dumps({**raw_doc, "strict_dev_folds_0_4_only": False}))
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        IV3.verify_dev_locked_v3(bad_dev_p)

    # Tamper 1 byte in combiner JSON -> SHA-256 mismatch
    orig_comb = comb_paths[0].read_text()
    try:
        comb_paths[0].write_text(orig_comb + " ")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            EXT_V3.enforce_locked_external_gate(True, locked_p)
    finally:
        comb_paths[0].write_text(orig_comb)

    # Tamper 1 byte in checkpoint -> SHA-256 mismatch
    orig_ck = ckpts[0].read_bytes()
    try:
        ckpts[0].write_bytes(orig_ck + b"X")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            IV3.verify_dev_locked_v3(locked_p, verify_files_on_disk=True)
    finally:
        ckpts[0].write_bytes(orig_ck)
    # Restored -> passes again
    IV3.verify_dev_locked_v3(locked_p, verify_files_on_disk=True)


@pytest.mark.slow
def test_colab_launcher_casmi_lock_confirm_gate_and_0cu_plan(tmp_path: Path) -> None:
    cand_dev, spec_dev = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    cand_casmi, spec_casmi = _write_synthetic_bundle(tmp_path, "casmi2022_transfer")
    dummy_ck = tmp_path / "r3.pt"
    dummy_ck.write_bytes(b"ckpt")

    # 1. Refuses CASMI bundle without --external --dev-locked
    ap = COLAB_V3.build_arg_parser()
    args_bad = ap.parse_args([
        "--run-tag", "t1", "--candidates", str(cand_casmi), "--spectra", str(spec_casmi),
        "--ranker", f"r3A={dummy_ck}", "--plan",
    ])
    with pytest.raises(RuntimeError, match="STRICT CASMI LOCK"):
        COLAB_V3.run_plan(args_bad)

    # 2. Refuses live GPU run without --confirm-gpu-spend
    args_noconf = ap.parse_args([
        "--run-tag", "t2", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--ranker", f"r3A={dummy_ck}",
    ])
    with pytest.raises(RuntimeError, match="--confirm-gpu-spend"):
        COLAB_V3.run_colab_inference(args_noconf)

    # 3. 0-CU --plan passes cleanly on dev bundle and builds clean code.zip (NO build/, data/, legacy-pipeline/)
    args_plan = ap.parse_args([
        "--run-tag", "t3", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--ranker", f"r3A={dummy_ck}", "--plan",
    ])
    plan = COLAB_V3.run_plan(args_plan)
    assert plan["mode"] == "plan_0cu"
    assert plan["external"] is False
    assert plan["datasets"] == ["enveda_natural_products"]

    zp = COLAB_V3.build_code_zip(tmp_path / "code.zip")
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        ext_dir = tmp_path / "colab_unpacked"
        zf.extractall(ext_dir)
    assert "pipeline/results/v3_eval/scripts/infer_v3_bundle.py" in names
    assert "pipeline/isomer_rank/contrastive.py" in names
    assert "pipeline/flare/model.py" in names
    assert "pipeline/isomer_rank/simulated.py" in names
    assert not any(n.startswith(("build/", "data/", "legacy-pipeline/")) for n in names)

    # Verify unpacked code.zip runs infer_v3_bundle.py --help standalone with -I (simulating /content/work on Colab!)
    proc = subprocess.run(
        [sys.executable, "-I", str(ext_dir / "pipeline/results/v3_eval/scripts/infer_v3_bundle.py"), "--help"],
        cwd=str(ext_dir),
        capture_output=True, text=True, check=True,
    )
    assert "--allow-external" in proc.stdout and "--glacier-pos" in proc.stdout


# ---------------------------------------------------------------------------------------------------
# 2. Exact GLACIER v3 Dual-Mode Composition Parity (< 1e-12 vs simulated.candidate_routed_similarity)
# ---------------------------------------------------------------------------------------------------

def test_glacier_dual_mode_composition_exact_parity_lt_1e12(tmp_path: Path) -> None:
    """Verify `compose_glacier_pos_neg` reproduces `simulated.routed_cosines` to `< 1e-12` on pos-only,
    neg-only, unequal-count dual-mode, multi-energy merged, adduct-ion-preserved, and uncomparable molecules!"""
    spec_rows = [
        # Mol 0: pos-only (2 pos spectra: [M+H]+ merged + [M+Na]+ 35 eV)
        {"molecule_id": "M0", "adduct": "[M+H]+", "precursor_mz": 200.10, "ms2_mzs": [85.05, 115.07, 150.08], "ms2_normalized_intensities": [0.5, 1.0, 0.3], "collision_energy_ev": None, "instrument_type": "timsTOF"},
        {"molecule_id": "M0", "adduct": "[M+Na]+", "precursor_mz": 222.08, "ms2_mzs": [107.03, 137.05, 172.06], "ms2_normalized_intensities": [0.4, 1.0, 0.6], "collision_energy_ev": [35.0], "instrument_type": "timsTOF"},
        # Mol 1: neg-only (2 neg spectra: [M-H]- 40 eV + [M+CH2O2-H]- null CE)
        {"molecule_id": "M1", "adduct": "[M-H]-", "precursor_mz": 198.08, "ms2_mzs": [83.03, 113.05, 148.06], "ms2_normalized_intensities": [0.7, 1.0, 0.2], "collision_energy_ev": [40.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M1", "adduct": "[M+CH2O2-H]-", "precursor_mz": 244.09, "ms2_mzs": [93.03, 137.02, 198.08], "ms2_normalized_intensities": [0.3, 0.8, 1.0], "collision_energy_ev": None, "instrument_type": "timsTOF"},
        # Mol 2: dual-mode UNEQUAL (2 pos + 1 neg)
        {"molecule_id": "M2", "adduct": "[M+H]+", "precursor_mz": 210.12, "ms2_mzs": [91.05, 121.06, 165.08], "ms2_normalized_intensities": [0.6, 1.0, 0.4], "collision_energy_ev": [20.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M2", "adduct": "[M+NH4]+", "precursor_mz": 227.15, "ms2_mzs": [91.05, 138.09, 210.12], "ms2_normalized_intensities": [0.4, 0.7, 1.0], "collision_energy_ev": [40.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M2", "adduct": "[M-H]-", "precursor_mz": 208.10, "ms2_mzs": [89.03, 119.04, 163.06], "ms2_normalized_intensities": [0.9, 1.0, 0.3], "collision_energy_ev": [40.0], "instrument_type": "timsTOF"},
        # Mol 3: dual-mode UNEQUAL (1 pos + 3 neg including [M+Cl]- and [M+CH2O2-H]-)
        {"molecule_id": "M3", "adduct": "[M+H]+", "precursor_mz": 250.14, "ms2_mzs": [105.07, 149.09, 191.11], "ms2_normalized_intensities": [0.5, 1.0, 0.7], "collision_energy_ev": [20.0, 40.0, 60.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M3", "adduct": "[M-H]-", "precursor_mz": 248.12, "ms2_mzs": [103.05, 147.07, 189.09], "ms2_normalized_intensities": [0.6, 1.0, 0.4], "collision_energy_ev": [20.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M3", "adduct": "[M+Cl]-", "precursor_mz": 284.10, "ms2_mzs": [34.969, 147.07, 248.12], "ms2_normalized_intensities": [0.8, 0.6, 1.0], "collision_energy_ev": [35.0], "instrument_type": "timsTOF"},
        {"molecule_id": "M3", "adduct": "[M+CH2O2-H]-", "precursor_mz": 294.13, "ms2_mzs": [44.998, 147.07, 248.12], "ms2_normalized_intensities": [0.5, 0.7, 1.0], "collision_energy_ev": None, "instrument_type": "timsTOF"},
        # Mol 4: no comparable peaks (empty spectrum -> stays NaN!)
        {"molecule_id": "M4", "adduct": "[M+H]+", "precursor_mz": 180.06, "ms2_mzs": [], "ms2_normalized_intensities": [], "collision_energy_ev": [35.0], "instrument_type": "timsTOF"},
    ]
    sp_p = tmp_path / "dual_specs.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(spec_rows), preserve_index=False), sp_p)
    mols = ["M0", "M1", "M2", "M3", "M4"]

    q_all, _ = simulated.query_spectra_routed(
        sp_p, mols,
        null_policy="merge204060", merge_mode="bpi", energy_match=True,
        neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="adduct_energy",
        neg_null_policy="inherit",
        pos_adducts=("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+"),
        pos_preserve_adduct_ions=True, neg_preserve_adduct_ions=True,
    )
    q_pos = {m: [e for e in es if e[4] == "H"] for m, es in q_all.items() if any(e[4] == "H" for e in es)}
    q_neg = {m: [e for e in es if e[4] == "N"] for m, es in q_all.items() if any(e[4] == "N" for e in es)}

    # Synthetic deterministic simulations for 3 candidates (incl. 1 empty simulation!)
    rng = np.random.default_rng(12345)
    cands_smis = ["SMI_A", "SMI_B", "SMI_EMPTY"]
    pos_sims_by_key: dict[tuple[str, float], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    neg_sims_by_key: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for entries in q_all.values():
        for ent in entries:
            fam, plan = ent[4], ent[5]
            for ev, _ in plan:
                if fam == "H":
                    k = (ent[6], float(ev))
                    if k not in pos_sims_by_key:
                        pos_sims_by_key[k] = {
                            "SMI_A": (np.array([85.051, 91.051, 107.031, 115.070, 121.060, 137.050, 149.091, 165.081, 191.110, 210.120]), rng.uniform(0.1, 1.0, 10)),
                            "SMI_B": (np.array([85.049, 105.071, 138.091, 150.081, 172.061]), rng.uniform(0.1, 1.0, 5)),
                            "SMI_EMPTY": (np.zeros(0), np.zeros(0)),
                        }
                else:
                    k = (ent[6], float(ev), ent[7])
                    if k not in neg_sims_by_key:
                        neg_sims_by_key[k] = {
                            "SMI_A": (np.array([34.969, 44.998, 83.030, 89.031, 103.050, 113.050, 137.020, 147.070, 198.080, 248.120]), rng.uniform(0.1, 1.0, 10)),
                            "SMI_B": (np.array([83.031, 119.041, 148.061, 163.061, 189.091]), rng.uniform(0.1, 1.0, 5)),
                            "SMI_EMPTY": (np.zeros(0), np.zeros(0)),
                        }

    mol_arr = np.repeat(np.arange(len(mols), dtype=np.int64), len(cands_smis))
    smi_arr = np.tile(np.array(cands_smis, dtype=object), len(mols))

    # Direct combined routed_cosines
    g_direct = np.full(len(mol_arr), np.nan, dtype=np.float64)
    has_all = np.array([m in q_all for m in mol_arr.tolist()], dtype=bool)
    g_direct[has_all] = simulated.routed_cosines(
        mol_arr[has_all], smi_arr[has_all], q_all, {}, {},
        neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=pos_sims_by_key,
        metric="hybrid", entropy_weight=0.5, processes=1,
    )

    # Separate pos & neg routed_cosines + compose_glacier_pos_neg
    g_pos = np.full(len(mol_arr), np.nan, dtype=np.float64)
    g_neg = np.full(len(mol_arr), np.nan, dtype=np.float64)
    has_p = np.array([m in q_pos for m in mol_arr.tolist()], dtype=bool)
    has_n = np.array([m in q_neg for m in mol_arr.tolist()], dtype=bool)
    g_pos[has_p] = simulated.routed_cosines(
        mol_arr[has_p], smi_arr[has_p], q_pos, {}, {},
        pos_sims_by_key=pos_sims_by_key, metric="hybrid", entropy_weight=0.5, processes=1,
    )
    g_neg[has_n] = simulated.routed_cosines(
        mol_arr[has_n], smi_arr[has_n], q_neg, {}, {},
        neg_sims_by_key=neg_sims_by_key, metric="hybrid", entropy_weight=0.5, processes=1,
    )
    n_pos_row = np.array([len(q_pos.get(m, ())) for m in mol_arr.tolist()], dtype=np.int16)
    n_neg_row = np.array([len(q_neg.get(m, ())) for m in mol_arr.tolist()], dtype=np.int16)

    g_composed = IV3.compose_glacier_pos_neg(g_pos, n_pos_row, g_neg, n_neg_row)

    assert np.array_equal(np.isnan(g_direct), np.isnan(g_composed))
    fin = np.isfinite(g_direct)
    assert fin.sum() == 12  # M0..M3 x 3 cands (M4 stays NaN)
    max_err = float(np.max(np.abs(g_direct[fin] - g_composed[fin])))
    assert max_err < 1e-12, f"GLACIER dual-mode composition error {max_err} >= 1e-12"
    # Verify SMI_EMPTY scores exact 0.0 on M0..M3
    empty_fin = fin & (smi_arr == "SMI_EMPTY")
    assert np.all(g_composed[empty_fin] == 0.0)


# ---------------------------------------------------------------------------------------------------
# 3. Combiner v3 Invariants: weight >= 0, exact 0% variance lock, zero external_check leakage, scv2 valid
# ---------------------------------------------------------------------------------------------------

def _synthetic_dev_oof_fixture(seed: int = 20261129, n_mols: int = 120, k_per_mol: int = 10):
    rng = np.random.default_rng(seed)
    n_short = n_mols * k_per_mol
    mol_short = np.repeat(np.arange(n_mols, dtype=np.int64), k_per_mol)
    regimes = []
    for i in range(n_mols):
        if i < 55:
            regimes.append("pos_mh")
        elif i < 95:
            regimes.append("neg_mh")
        elif i < 105:
            regimes.append("pos_na_k")
        elif i < 112:
            regimes.append("pos_other")
        else:
            regimes.append("neg_other")
    # Last 10 molecules are fold == 'external_check' (must NEVER enter training or scaling!)
    folds = np.array([str(i % 5) if i < (n_mols - 10) else "external_check" for i in range(n_mols)], dtype=object)
    mol_w = np.where(folds != "external_check", 1.0 / (n_mols - 10), 0.0)

    is_ans = np.zeros(n_short, dtype=bool)
    is_ans[np.arange(0, n_short, k_per_mol)] = True  # cand 0 is true answer
    sig = is_ans.astype(np.float64)

    ch_vals = {
        "ranker": 0.08 * sig + rng.normal(0.0, 0.05, n_short),
        "glacier": 0.14 * sig + rng.normal(0.0, 0.09, n_short),
        "flare_v1": 0.06 * sig + rng.normal(0.0, 0.04, n_short),
        "flare_v2": 0.09 * sig + rng.normal(0.0, 0.04, n_short),
        "iceberg": 0.10 * sig + rng.normal(0.0, 0.08, n_short),
    }
    # Simulate NaN GLACIER on pos_na_k molecules so ICEBERG backfill is exercised
    na_k_rows = np.array([regimes[m] == "pos_na_k" for m in mol_short], dtype=bool)
    ch_vals["glacier"][na_k_rows] = np.nan

    target_sp = 30.0 * ch_vals["ranker"] + np.where(np.isfinite(ch_vals["glacier"]), 17.5 * ch_vals["glacier"], 0.0)
    mean_anchor = target_sp.copy()
    frozen_pf = rng.normal(0.0, 1.5, n_short)
    return mol_short, n_mols, regimes, folds, mol_w, is_ans, ch_vals, target_sp, mean_anchor, frozen_pf


@pytest.mark.parametrize("method", ("zero_refit_vp", "linear_vp", "context_vp"))
def test_combiner_v3_invariants_and_zero_external_check_leakage(tmp_path: Path, method: str) -> None:
    mol_short, n_mols, regimes, folds, mol_w, is_ans, ch_vals, target_sp, mean_anchor, frozen_pf = _synthetic_dev_oof_fixture()
    channels = ["ranker", "glacier", "flare_v1", "flare_v2"]
    frozen_w = {"ranker": 0.20, "glacier": 0.37, "flare_v1": 0.18, "flare_v2": 0.25}

    oof_a, cfg_a, stats_a = DEV_V3.run_oof_cv_combiner_v3(
        method=method,
        mol_short=mol_short,
        n_molecules=n_mols,
        channels=channels,
        channel_values=ch_vals,
        target_spectral_short=target_sp,
        mean_anchor_short=mean_anchor,
        frozen_prior_formula_short=frozen_pf,
        is_answer_short=is_ans,
        regimes=regimes,
        fold_strs=folds,
        mol_sample_weights=mol_w,
        frozen_weights=frozen_w if method == "zero_refit_vp" else None,
        iceberg_backfill=True,
        flare_mode="combined",
        flare_v1_adduct_weights="formate_equal",
        flare_v2_adduct_weights="multi_adduct",
    )

    # 1. Valid spectral_combiner_v2/v1 JSON & roundtrip
    validated = scv2.validate_config(cfg_a)
    saved_p = tmp_path / f"comb_{method}.json"
    sha = scv2.save_config(validated, saved_p)
    reloaded, sha2 = scv2.load_config(saved_p, expected_sha256=sha)
    assert sha == sha2 and reloaded["family"] == validated["family"]

    # 2. All positive evidence weights >= 0
    for ch, wv in validated["global_weights"].items():
        assert wv >= 0.0, f"{method} negative global weight {ch}={wv}"
    for r, rmap in validated["regime_weights"].items():
        for ch, wv in rmap.items():
            assert wv >= 0.0, f"{method} negative regime weight {r}/{ch}={wv}"

    # 3. Exact 0% variance-shrinkage lock (< 1e-6) on dev folds 0-4
    assert abs(stats_a["std_ratio"] - 1.0) < 1e-6
    assert abs(stats_a["shrinkage_pct"]) < 1e-4
    assert np.isfinite(oof_a).all()

    # 4. ZERO LEAKAGE PROOF: violently poison ALL fold=='external_check' rows -> fitted params MUST change by 0.0!
    ext_m = folds == "external_check"
    ext_rows = ext_m[mol_short]
    ch_poison = {k: v.copy() for k, v in ch_vals.items()}
    for k in ch_poison:
        ch_poison[k][ext_rows] = -9999.0 if k == "ranker" else 9999.0
    ans_poison = is_ans.copy()
    ans_poison[ext_rows] = ~ans_poison[ext_rows]
    target_poison = target_sp.copy()
    target_poison[ext_rows] = 1e6

    _, cfg_b, _ = DEV_V3.run_oof_cv_combiner_v3(
        method=method,
        mol_short=mol_short,
        n_molecules=n_mols,
        channels=channels,
        channel_values=ch_poison,
        target_spectral_short=target_poison,
        mean_anchor_short=mean_anchor,
        frozen_prior_formula_short=frozen_pf,
        is_answer_short=ans_poison,
        regimes=regimes,
        fold_strs=folds,
        mol_sample_weights=mol_w,
        frozen_weights=frozen_w if method == "zero_refit_vp" else None,
        iceberg_backfill=True,
        flare_mode="combined",
        flare_v1_adduct_weights="formate_equal",
        flare_v2_adduct_weights="multi_adduct",
    )
    assert cfg_a["global_weights"] == cfg_b["global_weights"]
    assert cfg_a["channel_scales"] == cfg_b["channel_scales"]
    assert cfg_a["global_renorm"] == cfg_b["global_renorm"]
    assert cfg_a["regime_weights"] == cfg_b["regime_weights"]
    assert cfg_a["regime_renorm"] == cfg_b["regime_renorm"]
    assert cfg_a["iceberg_backfill_scale"] == cfg_b["iceberg_backfill_scale"]


def test_combine_ranker_parts_and_external_score_store(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    mol = np.repeat(np.arange(10, dtype=np.int64), 6)
    p1 = rng.normal(0.10, 0.04, len(mol))
    p2 = rng.normal(0.20, 0.08, len(mol))

    # zscore_mean exact parity vs scorers.combine_checkpoint_cosines
    z_got, _ = DEV_V3.combine_ranker_parts([p1, p2], mol, mode="zscore_mean")
    z_ref = scorers.combine_checkpoint_cosines([p1, p2], mol, mode="zscore_mean")
    assert float(np.max(np.abs(z_got - z_ref))) < 1e-12

    # calibrated_mean exact math
    c_got, scales = DEV_V3.combine_ranker_parts([p1, p2], mol, mode="calibrated_mean", stds=[0.04, 0.08])
    ref_s = float(np.median([0.04, 0.08]))
    c_ref = 0.5 * (p1 * (ref_s / 0.04) + p2 * (ref_s / 0.08))
    assert float(np.max(np.abs(c_got - c_ref))) < 1e-12
    assert np.allclose(scales, [ref_s / 0.04, ref_s / 0.08])

    # ExternalScoreStore incremental dir merging & key-mismatch guard
    d1, d2 = tmp_path / "ext_run1", tmp_path / "ext_run2"
    d1.mkdir(); d2.mkdir()
    base_df = pd.DataFrame({
        "dataset": ["casmi2022_transfer"] * 3,
        "molecule_id": ["C0", "C0", "C1"],
        "key": ["KA", "KB", "KC"],
        "orig_row": [100, 101, 200],
        "flare_v3A_score_fe": [0.5, 0.2, 0.7],
    })
    add_df = pd.DataFrame({
        "dataset": ["casmi2022_transfer"] * 3,
        "molecule_id": ["C1", "C0", "C0"],
        "key": ["KC", "KB", "KA"],
        "orig_row": [200, 101, 100],
        "flare_v3B_score_fe": [0.8, 0.3, 0.6],
    })
    pq.write_table(pa.Table.from_pandas(base_df, preserve_index=False), d1 / "flare_v3_scores.parquet")
    pq.write_table(pa.Table.from_pandas(add_df, preserve_index=False), d2 / "flare_v3_scores.parquet")

    store = EXT_V3.ExternalScoreStore([d1, d2])
    got_a = store.lookup_rows("flare", "casmi2022_transfer", "flare_v3A_score_fe", np.array([100, 200]), np.array(["KA", "KC"]))
    got_b = store.lookup_rows("flare", "casmi2022_transfer", "flare_v3B_score_fe", np.array([100, 200]), np.array(["KA", "KC"]))
    assert np.allclose(got_a, [0.5, 0.7])
    assert np.allclose(got_b, [0.6, 0.8])
    with pytest.raises(AssertionError, match="key mismatch"):
        store.lookup_rows("flare", "casmi2022_transfer", "flare_v3A_score_fe", np.array([100]), np.array(["WRONG_KEY"]))

    # Union-merge with overlapping/disjoint orig_rows (e.g. cached shortlist + live shortlist)
    d3 = tmp_path / "ext_run3_live_extra"
    d3.mkdir()
    live_extra_df = pd.DataFrame({
        "dataset": ["casmi2022_transfer"] * 2,
        "molecule_id": ["C0", "C2"],
        "key": ["KA", "KD"],
        "orig_row": [100, 305],
        "flare_v3A_score_fe": [0.5, 0.9],  # matches row 100 exactly, adds row 305
    })
    pq.write_table(pa.Table.from_pandas(live_extra_df, preserve_index=False), d3 / "flare_v3_scores.parquet")
    store_union = EXT_V3.ExternalScoreStore([d1, d2, d3])
    got_u = store_union.lookup_rows(
        "flare", "casmi2022_transfer", "flare_v3A_score_fe",
        np.array([100, 200, 305]), np.array(["KA", "KC", "KD"]),
    )
    assert np.allclose(got_u, [0.5, 0.7, 0.9])

    # Conflicting duplicate cell must raise ValueError
    d_bad = tmp_path / "ext_run_conflict"
    d_bad.mkdir()
    bad_df = live_extra_df.copy()
    bad_df.loc[0, "flare_v3A_score_fe"] = 0.99
    pq.write_table(pa.Table.from_pandas(bad_df, preserve_index=False), d_bad / "flare_v3_scores.parquet")
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        EXT_V3.ExternalScoreStore([d1, d_bad])


# ---------------------------------------------------------------------------------------------------
# 4. End-to-End `infer_v3_bundle.py` Schema, Alignment & Exact Production Parity (Ranker + FLARE + GLACIER)
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_infer_v3_bundle_end_to_end_parity_ranker_flare_glacier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run `infer_v3_bundle.run_v3_inference` end-to-end on CPU with tiny valid Hybrid Ranker v3,
    Conditioned FLARE v3, Unconditioned FLARE, and mocked-sim GLACIER v3 pos+neg checkpoints,
    asserting exact schema, row order, zero Inf/NaN on valid rows, and exact parity with production APIs!"""
    cand_p, spec_p = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    rk_a = _make_tiny_ranker_v3_ckpt(tmp_path / "r3A.pt", seed=11)
    rk_b = _make_tiny_ranker_v3_ckpt(tmp_path / "r3B.pt", seed=12)
    fl_cond = _make_tiny_flare_ckpt(tmp_path / "fl3_cond.pt", condition_molecule=True, seed=21)
    fl_uncond = _make_tiny_flare_ckpt(tmp_path / "fl2_uncond.pt", condition_molecule=False, seed=22)

    # Dummy GLACIER pos & neg files + monkeypatched capabilities & deterministic simulate_missing_multi
    gp_ck = tmp_path / "g3p.pt"
    gn_ck = tmp_path / "g3n.pt"
    gp_ck.write_bytes(b"glacier-v3-pos-mock")
    gn_ck.write_bytes(b"glacier-v3-neg-mock")

    def _mock_caps(path):
        p = Path(path)
        if p.name == "g3p.pt":
            return {
                "is_timstof": True, "adduct_ion_channels": False, "cl_fragment_channel": False,
                "pos_adduct_channels": True,
                "supported_adducts": ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+"),
            }
        return {
            "is_timstof": True, "adduct_ion_channels": True, "cl_fragment_channel": True,
            "pos_adduct_channels": False,
            "supported_adducts": ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"),
        }

    def _mock_sim_multi(jobs_by_setting, checkpoint, expected_sha256, **kwargs):
        out = {}
        for k, smis in jobs_by_setting.items():
            d = {}
            for s in smis:
                if s == "NOT_A_VALID_SMILES":
                    d[s] = (np.zeros(0, np.float64), np.zeros(0, np.float64))
                else:
                    # Deterministic peaks overlapping the synthetic query spectra
                    h = (sum(ord(ch) for ch in f"{s}|{k[0]}|{k[1]}") % 50) * 1e-4
                    d[s] = (
                        np.array([93.034 + h, 110.035 + h, 121.028 + h, 137.024 + h, 138.066 + h, 160.048 + h, 179.035 + h], dtype=np.float64),
                        np.array([0.4, 0.5, 1.0, 0.9, 0.8, 0.7, 0.6], dtype=np.float64),
                    )
            out[k] = d
        return out, {"simulated_here": sum(len(v) for v in jobs_by_setting.values()), "raised": 0, "empty": 0, "seconds": 0.01}

    monkeypatch.setattr(IV3.timstof, "checkpoint_capabilities", _mock_caps)
    monkeypatch.setattr(IV3.simulated, "simulate_missing_multi", _mock_sim_multi)

    out_dir = tmp_path / "out_v3"
    summary = IV3.run_v3_inference(
        cand_p,
        spec_p,
        out_dir,
        ranker_ckpts={"r3A": rk_a, "r3B": rk_b},
        flare_ckpts={"fl3C": fl_cond, "fl2U": fl_uncond},
        glacier_pos_ckpts={"gp1": gp_ck},
        glacier_neg_ckpts={"gn1": gn_ck},
        device_str="cpu",
        workers=1,
        threads=2,
        flare_spec_batch_size=4,
        flare_mol_batch_size=4,
    )

    cand_df = pq.read_table(cand_p).to_pandas()
    valid_row_mask = (cand_df["smiles"] != "NOT_A_VALID_SMILES").to_numpy(bool)

    # 4a. Check Ranker parquet alignment + BIT-FOR-BIT parity vs production contrastive.cosines_of_several!
    rk_df = pq.read_table(out_dir / "ranker_v3_scores.parquet").to_pandas()
    assert len(rk_df) == len(cand_df)
    assert (rk_df["orig_row"].to_numpy() == cand_df["orig_row"].to_numpy()).all()
    assert (rk_df["key"].to_numpy() == cand_df["key"].to_numpy()).all()
    for tag in ("r3A", "r3B"):
        for suf in ("fe", "ma", "legacy"):
            vals = rk_df[f"cos_{tag}_{suf}"].to_numpy(np.float64)
            assert not np.isinf(vals).any()
            assert np.isfinite(vals[valid_row_mask]).all()
            assert np.isnan(vals[~valid_row_mask]).all()

    # Exact parity vs production contrastive.cosines_of_several on BOTH fe and ma
    dm_to_id = {f"enveda_natural_products::{m}": i for i, m in enumerate(sorted(cand_df["molecule_id"].unique()))}
    mol_arr = np.array([dm_to_id[f"enveda_natural_products::{m}"] for m in cand_df["molecule_id"]], dtype=np.int64)
    spec_dict = IV3._prepare_ranker_spectra(pq.read_table(spec_p).to_pandas(), dm_to_id)
    uniq_s = sorted(cand_df["smiles"].unique().tolist())
    s2i = {s: i for i, s in enumerate(uniq_s)}
    kc = np.array([s2i[s] for s in cand_df["smiles"]], dtype=np.int64)
    prod_rks = [contrastive.Ranker(rk_a, threads=2, device="cpu", log=lambda *a: None), contrastive.Ranker(rk_b, threads=2, device="cpu", log=lambda *a: None)]
    for preset_name, suf in (("formate_equal", "fe"), ("multi_adduct", "ma")):
        prod_res = contrastive.cosines_of_several(
            prod_rks, mol_arr, kc, lambda codes: [uniq_s[int(x)] for x in codes],
            spec_dict, len(dm_to_id), weights=preset_name, processes=1, log=lambda *a: None,
        )
        for tag, pr in zip(("r3A", "r3B"), prod_res):
            got = rk_df[f"cos_{tag}_{suf}"].to_numpy(np.float64)
            want = pr["cosine"]
            assert np.array_equal(np.isnan(got), np.isnan(want))
            assert float(np.max(np.abs(got[valid_row_mask] - want[valid_row_mask]))) < 1e-12

    # 4b. Check FLARE parquet alignment + parity vs production pipeline.flare.scorer.score_shortlist!
    fl_df = pq.read_table(out_dir / "flare_v3_scores.parquet").to_pandas()
    assert len(fl_df) == len(cand_df)
    assert (fl_df["orig_row"].to_numpy() == cand_df["orig_row"].to_numpy()).all()
    short_all = np.arange(len(cand_df), dtype=np.int64)
    for tag, ck_p in (("fl3C", fl_cond), ("fl2U", fl_uncond)):
        for preset_name, suf in (("legacy", "legacy"), ("formate_equal", "fe"), ("multi_adduct", "ma")):
            prod_fl = flare_score_shortlist(
                ck_p, mol_arr, short_all, cand_df["smiles"].tolist(), spec_dict, len(dm_to_id),
                adduct_weights_table=preset_name, pooling="weighted-mean", device="cpu", threads=2, processes=1,
                log=lambda *a: None,
            )
            for col_mid, pk_k in (("score", "flare_score"), ("maxsim", "flare_maxsim")):
                got = fl_df[f"flare_{tag}_{col_mid}_{suf}"].to_numpy(np.float64)
                want = prod_fl[pk_k]
                assert not np.isinf(got).any()
                assert np.array_equal(np.isnan(got), np.isnan(want))
                assert float(np.max(np.abs(got[valid_row_mask] - want[valid_row_mask]))) < 1e-5

    # 4c. Check GLACIER parquet alignment + non-NaN pos/neg + composition sanity
    gl_df = pq.read_table(out_dir / "glacier_v3_scores.parquet").to_pandas()
    assert len(gl_df) == len(cand_df)
    assert (gl_df["orig_row"].to_numpy() == cand_df["orig_row"].to_numpy()).all()
    for col in ("g3p_gp1_ae", "g3p_gp1_mh", "g3n_gn1_inh", "g3n_gn1_35ev"):
        assert not np.isinf(gl_df[col].to_numpy(np.float64)).any()
    # M1 has [M+Na]+ (admitted by ae with pos_adduct_channels=True, NOT admitted by mh!)
    m1_rows = (gl_df["molecule_id"] == "M1").to_numpy(bool)
    assert (gl_df.loc[m1_rows, "g3p_gp1_ae_n"] == 1).all()
    assert (gl_df.loc[m1_rows, "g3p_gp1_mh_n"] == 0).all()
    assert np.isfinite(gl_df.loc[m1_rows, "g3p_gp1_ae"]).all()
    assert np.isnan(gl_df.loc[m1_rows, "g3p_gp1_mh"]).all()
    # Compose pos ae + neg inh on dual-mode M0 & M1
    g_comb = IV3.compose_glacier_pos_neg(
        gl_df["g3p_gp1_ae"].to_numpy(), gl_df["g3p_gp1_ae_n"].to_numpy(),
        gl_df["g3n_gn1_inh"].to_numpy(), gl_df["g3n_gn1_inh_n"].to_numpy(),
    )
    assert np.isfinite(g_comb).all()

    # 4d. Check inference_summary.json provenance & calibration fields
    sum_disk = json.loads((out_dir / "inference_summary.json").read_text())
    assert sum_disk["outputs"]["ranker"]["checkpoints"]["r3A"]["calibration_scale"] is not None
    assert sum_disk["outputs"]["ranker"]["checkpoints"]["r3A"]["within_mol_std_fe"] is not None
    assert sum_disk["outputs"]["flare"]["checkpoints"]["fl3C"]["condition_molecule"] is True
    assert sum_disk["outputs"]["flare"]["checkpoints"]["fl2U"]["condition_molecule"] is False
    assert summary["rows"] == len(cand_df)

    # 4e. Verify --shortlist-only masks non-shortlist row (K5) cleanly to NaN while matching shortlist rows bit-for-bit
    out_sl = tmp_path / "out_v3_sl"
    IV3.run_v3_inference(
        cand_p, spec_p, out_sl,
        flare_ckpts={"fl3C": fl_cond},
        glacier_pos_ckpts={"gp1": gp_ck},
        device_str="cpu", workers=1, threads=2, shortlist_only=True,
    )
    fl_sl = pq.read_table(out_sl / "flare_v3_scores.parquet").to_pandas()
    gl_sl = pq.read_table(out_sl / "glacier_v3_scores.parquet").to_pandas()
    in_sl_m = cand_df["in_shortlist"].to_numpy(bool)
    assert np.isnan(fl_sl.loc[~in_sl_m, "flare_fl3C_score_fe"]).all()
    assert np.isnan(gl_sl.loc[~in_sl_m, "g3p_gp1_ae"]).all()
    assert (gl_sl.loc[~in_sl_m, "g3p_gp1_ae_n"] == 0).all()
    fin_sl = in_sl_m & valid_row_mask
    assert float(np.max(np.abs(
        fl_sl.loc[fin_sl, "flare_fl3C_score_fe"].to_numpy() - fl_df.loc[fin_sl, "flare_fl3C_score_fe"].to_numpy()
    ))) < 1e-6


@pytest.mark.slow
def test_colab_external_plan_and_cli_help_flags(tmp_path: Path) -> None:
    """Verify external --plan requires valid dev_locked_v3.json + authorized checkpoints, and CLI --help works with -I."""
    locked_p, _, ckpts = _make_valid_dev_locked_v3(tmp_path, n_arr=2)
    cand_ext, spec_ext = _write_synthetic_bundle(tmp_path, "casmi2022_transfer")
    ap = COLAB_V3.build_arg_parser()

    # Valid external plan with authorized checkpoint passes and forwards --remote-dev-locked
    args_ok = ap.parse_args([
        "--run-tag", "ext1", "--external", "--dev-locked", str(locked_p),
        "--candidates", str(cand_ext), "--spectra", str(spec_ext),
        "--ranker", f"r3A={ckpts[0]}", "--plan",
    ])
    plan = COLAB_V3.run_plan(args_ok)
    assert plan["external"] is True
    assert "--allow-external" in plan["remote_cmd"]
    assert "--remote-dev-locked" in plan["remote_cmd"]

    # External plan with unauthorized checkpoint fails fast
    rogue = tmp_path / "rogue.pt"
    rogue.write_bytes(b"rogue")
    args_rogue = ap.parse_args([
        "--run-tag", "ext2", "--external", "--dev-locked", str(locked_p),
        "--candidates", str(cand_ext), "--spectra", str(spec_ext),
        "--ranker", f"rogue={rogue}", "--plan",
    ])
    with pytest.raises(RuntimeError, match="NOT in verified"):
        COLAB_V3.run_plan(args_rogue)

    # All 4 scripts' --help succeed cleanly under `python -I`
    for rel in (
        "pipeline/results/v3_eval/scripts/infer_v3_bundle.py",
        "pipeline/results/v3_eval/scripts/colab_infer_v3_dev.py",
        "pipeline/results/v3_eval/scripts/fit_eval_v3_dev.py",
        "pipeline/results/v3_eval/scripts/eval_v3_external_locked.py",
    ):
        proc = subprocess.run([sys.executable, "-I", str(ROOT / rel), "--help"], capture_output=True, text=True, check=True)
        assert "usage:" in proc.stdout.lower()


# ---------------------------------------------------------------------------------------------------
# 5. Regression Unit Tests for Independent Reviewer Blockers 1–5 & Warnings W1–W4
# ---------------------------------------------------------------------------------------------------

def test_blocker1_deployable_flare_slots_and_w4_single_slot_v1(tmp_path: Path) -> None:
    """Blocker 1 & W4: reject >1 checkpoint per FLARE slot; symmetric single-slot `flare_v1` zero-refit."""
    locked_p, _, ckpts = _make_valid_dev_locked_v3(tmp_path, n_arr=1)
    doc = json.loads(locked_p.read_text())

    # 1a. Multi-checkpoint-per-slot (2 checkpoints in flare_v1) MUST fail in verify_dev_locked_v3 & build_dev_locked_v3
    bad_multi = json.loads(json.dumps(doc))
    fl_ck = bad_multi["arrangements"][0]["flare"]["slots"]["flare_v1"]["checkpoints"][0]
    bad_multi["arrangements"][0]["flare"]["slots"]["flare_v1"]["checkpoints"] = [fl_ck, dict(fl_ck, tag="fl3B")]
    bad_multi_p = tmp_path / "bad_multi_flare.json"
    bad_multi_p.write_text(json.dumps(bad_multi))
    with pytest.raises(RuntimeError, match="EXACTLY 1 checkpoint per FLARE slot"):
        IV3.verify_dev_locked_v3(bad_multi_p, verify_files_on_disk=True)
    with pytest.raises(ValueError, match="EXACTLY 1 checkpoint per FLARE slot"):
        DEV_V3.build_dev_locked_v3(bad_multi["arrangements"], tmp_path / "bad_build_multi.json", verify_files_on_disk=False)

    # 1b. Unsupported 3rd FLARE slot (`flare_v3`) MUST fail
    bad_slot = json.loads(json.dumps(doc))
    bad_slot["arrangements"][0]["flare"]["slots"]["flare_v3"] = bad_slot["arrangements"][0]["flare"]["slots"]["flare_v1"]
    bad_slot_p = tmp_path / "bad_slot_flare.json"
    bad_slot_p.write_text(json.dumps(bad_slot))
    with pytest.raises(RuntimeError, match="unsupported FLARE slot"):
        IV3.verify_dev_locked_v3(bad_slot_p, verify_files_on_disk=True)

    # 1c. W4: single-slot `flare_v1` zero-refit sums frozen Wave D `flare_v1 + flare_v2` symmetrically with 0% shrinkage!
    mol_short, n_mols, regimes, folds, _mol_w, _is_ans, ch_vals, target_sp, mean_anchor, _frozen_pf = _synthetic_dev_oof_fixture(
        seed=42, n_mols=60, k_per_mol=8,
    )
    is_dev = np.isin(folds, ["0", "1", "2", "3", "4"])
    frozen_wd = {"ranker": 0.20, "glacier": 0.30, "flare_v1": 0.15, "flare_v2": 0.35}
    ch_v1 = {k: ch_vals[k] for k in ("ranker", "glacier", "flare_v1", "iceberg")}
    cfg_v1 = DEV_V3.fit_zero_refit_combiner_v3(
        mol_short, n_mols, ["ranker", "glacier", "flare_v1"], ch_v1,
        target_sp, regimes, is_dev,
        frozen_weights=frozen_wd, flare_v1_adduct_weights="formate_equal", flare_v2_adduct_weights=None,
    )
    assert abs(cfg_v1["global_weights"]["flare_v1"] - 0.50) < 1e-12
    assert cfg_v1["flare_v1_adduct_weights"] == "formate_equal"
    assert cfg_v1["flare_v2_adduct_weights"] is None
    st_v1 = DEV_V3.assert_combiner_invariants(
        cfg_v1, mol_short, n_mols, ch_v1, target_sp, mean_anchor, regimes, is_dev,
    )
    assert abs(st_v1["std_ratio"] - 1.0) < 1e-6


def test_blocker2_uniform_ranker_preset_and_w3_glacier_schema(tmp_path: Path) -> None:
    """Blocker 2 & W3: reject mixed-preset ranker ensembles and ambiguous GLACIER `neg_mode` without `neg_null_energy`."""
    locked_p, _, ckpts = _make_valid_dev_locked_v3(tmp_path, n_arr=1)
    doc = json.loads(locked_p.read_text())

    # 2a. Mixed ranker presets (ensemble 'ma', ckpt 1 'ma', ckpt 2 'fe') MUST fail sealing & verification
    bad_rk = json.loads(json.dumps(doc))
    ck0 = bad_rk["arrangements"][0]["ranker"]["checkpoints"][0]
    bad_rk["arrangements"][0]["ranker"]["preset"] = "ma"
    bad_rk["arrangements"][0]["ranker"]["checkpoints"] = [
        dict(ck0, tag="r3A", preset="ma"),
        dict(ck0, tag="A_ema", preset="fe"),
    ]
    bad_rk_p = tmp_path / "bad_mixed_preset.json"
    bad_rk_p.write_text(json.dumps(bad_rk))
    with pytest.raises(RuntimeError, match="mixes ranker presets"):
        IV3.verify_dev_locked_v3(bad_rk_p, verify_files_on_disk=True)
    with pytest.raises(ValueError, match="mixes ranker presets"):
        DEV_V3.build_dev_locked_v3(bad_rk["arrangements"], tmp_path / "bad_build_rk.json", verify_files_on_disk=False)

    # Also verify _resolve_arrangement_ranker_full rejects mixed preset at external eval time
    dummy_fds = {"ds": "casmi2022_transfer", "rows": np.array([0]), "keys_np": np.array(["K0"]), "mol": np.array([0]), "n_mol": 1, "legacy_cos": {"fe": {}, "ma": {}}}
    with pytest.raises(RuntimeError, match="preset='fe' != ensemble preset='ma'"):
        EXT_V3._resolve_arrangement_ranker_full(bad_rk["arrangements"][0], dummy_fds, score_store=None)

    # 2b. W3: Ambiguous GLACIER neg_mode='inherit' without neg_null_energy MUST fail sealing & verification
    bad_gl = json.loads(json.dumps(doc))
    bad_gl["arrangements"][0]["glacier"]["neg_mode"] = "inherit"
    bad_gl["arrangements"][0]["glacier"].pop("neg_null_energy", None)
    bad_gl_p = tmp_path / "bad_gl_schema.json"
    bad_gl_p.write_text(json.dumps(bad_gl))
    with pytest.raises(RuntimeError, match="neg_null_energy"):
        IV3.verify_dev_locked_v3(bad_gl_p, verify_files_on_disk=True)
    with pytest.raises(ValueError, match="neg_null_energy"):
        DEV_V3.build_dev_locked_v3(bad_gl["arrangements"], tmp_path / "bad_build_gl.json", verify_files_on_disk=False)


def test_blocker3_fill_missing_cosines_and_without_cosine_parity() -> None:
    """Blocker 3: individual NaN takes molecule min (NOT 0.0); whole-molecule-missing sets `without_cosine=True` safely."""
    mol_s, n_mols, regimes, folds, mol_w, is_ans, base_ch, target_sp, _mean_anchor, frozen_pf = _synthetic_dev_oof_fixture(
        seed=777, n_mols=60, k_per_mol=8,
    )
    rk_raw = base_ch["ranker"].copy()

    # Molecule 0: shift cosines positive (> +0.5) and inject ONE unparseable candidate NaN -> must fill with mol-0 min (>0.5), NOT 0.0!
    m0_rows = np.flatnonzero(mol_s == 0)
    rk_raw[m0_rows] = np.linspace(0.55, 0.90, len(m0_rows))
    rk_raw[m0_rows[2]] = np.nan

    # Molecule 1: ALL candidates NaN (whole molecule has no valid spectrum embedding!) -> without_cos[1] == True
    m1_rows = np.flatnonzero(mol_s == 1)
    rk_raw[m1_rows] = np.nan

    rk_filled, without_cos, _ = scorers.fill_missing_cosines(rk_raw, mol_s, n_mols)
    assert not bool(without_cos[0])
    assert bool(without_cos[1])
    assert abs(float(rk_filled[m0_rows[2]]) - 0.55) < 1e-12  # molecule min, NOT 0.0!
    assert np.isnan(rk_filled[m1_rows]).all()

    rk_base = np.where(without_cos[mol_s], 0.0, rk_filled)
    assert np.all(rk_base[m1_rows] == 0.0)
    assert np.isfinite(rk_base).all()

    mean_anchor = 10.0 * rk_base + np.where(np.isfinite(base_ch["glacier"]), 5.0 * base_ch["glacier"], 0.0)
    ch_vals = dict(base_ch)
    ch_vals["ranker"] = rk_filled

    oof_sp, cfg, stats = DEV_V3.run_oof_cv_combiner_v3(
        method="linear_vp",
        mol_short=mol_s,
        n_molecules=n_mols,
        channels=["ranker", "glacier", "flare_v1", "flare_v2"],
        channel_values=ch_vals,
        target_spectral_short=target_sp,
        mean_anchor_short=mean_anchor,
        frozen_prior_formula_short=frozen_pf,
        is_answer_short=is_ans,
        regimes=regimes,
        fold_strs=folds,
        mol_sample_weights=mol_w,
        without_cosine=without_cos,
        iceberg_backfill=True,
        flare_mode="combined",
        flare_v1_adduct_weights="formate_equal",
        flare_v2_adduct_weights="multi_adduct",
    )
    assert np.isfinite(oof_sp).all()
    assert abs(stats["std_ratio"] - 1.0) < 1e-6
    # Molecule 1 (without_cosine=True) must keep exact mean_anchor (no NaN contamination)
    assert np.allclose(oof_sp[m1_rows], mean_anchor[m1_rows], atol=1e-12)


@pytest.mark.slow
def test_blocker4_shortlist_only_rerankers_gnps35ev_and_t4_safety(tmp_path: Path) -> None:
    """Blocker 4: T4 removed from default fallback, T4 clamping, `--gnps-35ev`, `--in-shortlist-dir` + `--shortlist-only-rerankers`."""
    # Build dev bundle WITHOUT in_shortlist column (matching real dev_unseen_candidates.parquet!)
    cand_full, spec_p = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    df_full = pq.read_table(cand_full).to_pandas()
    cand_no_sl = tmp_path / "enveda_no_sl_cands.parquet"
    pq.write_table(pa.Table.from_pandas(df_full.drop(columns=["in_shortlist"]), preserve_index=False), cand_no_sl)

    # Create synthetic SETRANK_DEV_CACHE directory containing <dataset>.parquet with in_shortlist
    sr_dir = tmp_path / "setrank_cache"
    sr_dir.mkdir()
    pq.write_table(
        pa.Table.from_pandas(df_full[["molecule_id", "key", "orig_row", "in_shortlist"]], preserve_index=False),
        sr_dir / "enveda_natural_products.parquet",
    )

    rk_ck = _make_tiny_ranker_v3_ckpt(tmp_path / "b4_r3.pt", seed=31)
    fl_ck = _make_tiny_flare_ckpt(tmp_path / "b4_fl3.pt", condition_molecule=True, seed=32)

    # 4a. Default --fallback-gpu excludes T4; explicit --gpu T4 clamps workers<=2, glacier_score_workers<=2, flare_chunk_smis<=8192
    ap = COLAB_V3.build_arg_parser()
    args_def = ap.parse_args([
        "--run-tag", "b4_def",
        "--candidates", str(cand_no_sl), "--spectra", str(spec_p),
        "--ranker", f"r3A={rk_ck}", "--flare", f"fl3A={fl_ck}",
        "--in-shortlist-dir", str(sr_dir), "--shortlist-only-rerankers", "--gnps-35ev", "--plan",
    ])
    assert "T4" not in str(args_def.fallback_gpu).upper()
    plan_l4 = COLAB_V3.run_plan(args_def)
    assert plan_l4["fallback_gpu"] == "A100"
    assert plan_l4["shortlist_only_rerankers"] is True
    assert plan_l4["active_rerank_rows"] == int(df_full["in_shortlist"].sum())
    assert plan_l4["gnps_35ev"] is True
    assert "--gnps-35ev" in plan_l4["remote_cmd"]
    assert "--shortlist-only-rerankers" in plan_l4["remote_cmd"]
    assert "--in-shortlist-dir" in plan_l4["remote_cmd"]
    assert "--glacier-score-workers" in plan_l4["remote_cmd"]

    args_t4 = ap.parse_args([
        "--run-tag", "b4_t4", "--gpu", "T4",
        "--workers", "8", "--glacier-score-workers", "4", "--flare-chunk-smis", "32768",
        "--candidates", str(cand_no_sl), "--spectra", str(spec_p),
        "--ranker", f"r3A={rk_ck}", "--plan",
    ])
    plan_t4 = COLAB_V3.run_plan(args_t4)
    assert plan_t4["effective_limits"]["t4_clamped"] == 1
    assert plan_t4["effective_limits"]["workers"] <= 2
    assert plan_t4["effective_limits"]["glacier_score_workers"] <= 2
    assert plan_t4["effective_limits"]["flare_chunk_smis"] <= 8192
    cmd_t4 = plan_t4["remote_cmd"]
    assert int(cmd_t4[cmd_t4.index("--workers") + 1]) <= 2
    assert int(cmd_t4[cmd_t4.index("--glacier-score-workers") + 1]) <= 2
    assert int(cmd_t4[cmd_t4.index("--flare-chunk-smis") + 1]) <= 8192

    # 4b. Run infer_v3_bundle with --in-shortlist-dir on cand_no_sl: Ranker scores ALL rows (incl. K5!), FLARE masks K5 to NaN!
    out_dir = tmp_path / "b4_out"
    summ = IV3.run_v3_inference(
        cand_no_sl, spec_p, out_dir,
        ranker_ckpts={"r3A": rk_ck},
        flare_ckpts={"fl3A": fl_ck},
        device_str="cpu", workers=2, glacier_score_workers=4, threads=2,
        shortlist_only=True, in_shortlist_dir=sr_dir,
    )
    assert summ["shortlist_only"] is True
    assert summ["active_rows"] == int(df_full["in_shortlist"].sum())
    rk_df = pq.read_table(out_dir / "ranker_v3_scores.parquet").to_pandas()
    fl_df = pq.read_table(out_dir / "flare_v3_scores.parquet").to_pandas()
    in_sl = df_full["in_shortlist"].to_numpy(bool)
    # Row K5 (in_shortlist=False, valid SMILES): Ranker MUST still score it finite, FLARE MUST mask it to NaN!
    assert np.isfinite(rk_df.loc[~in_sl, "cos_r3A_fe"]).all()
    assert np.isnan(fl_df.loc[~in_sl, "flare_fl3A_score_fe"]).all()
    assert np.isfinite(fl_df.loc[in_sl & (df_full["smiles"] != "NOT_A_VALID_SMILES"), "flare_fl3A_score_fe"]).all()


def test_blocker5_external_glacier_v2_live_shortlist_cache_miss_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker 5: `resolve_glacier_channel_on_shortlist` checks `score_store` first AND falls back to `simulate_missing_multi` on cache misses."""
    from pipeline.glacier import timstof

    # Minimal synthetic spectrum file (1 dual-mode molecule M0 with [M+H]+ and [M-H]-)
    spec_rows = [
        {
            "molecule_id": "M0", "adduct": "[M+H]+", "precursor_mz": 181.05,
            "ms2_mzs": [121.0284, 138.0311, 163.0390], "ms2_normalized_intensities": [1.0, 0.5, 0.25],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
        {
            "molecule_id": "M0", "adduct": "[M-H]-", "precursor_mz": 179.035,
            "ms2_mzs": [93.0346, 137.0244], "ms2_normalized_intensities": [0.5, 1.0],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
    ]
    sp_p = tmp_path / "ext_specs.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(spec_rows), preserve_index=False), sp_p)

    pos_ck = tmp_path / "glacier_v2_pos.pt"
    neg_ck = tmp_path / "glacier_v2_neg.pt"
    pos_ck.write_bytes(b"mock-glacier-v2-pos")
    neg_ck.write_bytes(b"mock-glacier-v2-neg")
    pos_sha = IV3.file_sha256(pos_ck)
    neg_sha = IV3.file_sha256(neg_ck)

    gl_cfg = {
        "pos_tag": "glacier_v2_pos", "pos_mode": "mh",
        "pos_checkpoint": str(pos_ck), "pos_sha256": pos_sha,
        "neg_tag": "glacier_v2_neg", "neg_mode": "adduct_energy", "neg_null_energy": "35ev",
        "neg_checkpoint": str(neg_ck), "neg_sha256": neg_sha,
    }
    mols = ["M0"]
    mol_sl = np.array([0, 0], dtype=np.int64)
    sl_orig = np.array([10, 11], dtype=np.int64)
    sl_keys = np.array(["K0", "K1"], dtype=object)
    sl_smis = np.array([REAL_SMILES[0], REAL_SMILES[1]], dtype=object)

    # 5a. Score store checked FIRST even when BOTH pos & neg are glacier_v2!
    sdir = tmp_path / "pre_scored_v2"
    sdir.mkdir()
    pre_df = pd.DataFrame({
        "dataset": ["casmi2022_transfer", "casmi2022_transfer"],
        "molecule_id": ["M0", "M0"],
        "key": ["K0", "K1"],
        "orig_row": [10, 11],
        "g3p_glacier_v2_pos_mh": [0.80, 0.20],
        "g3p_glacier_v2_pos_mh_n": np.array([1, 1], dtype=np.int16),
        "g3n_glacier_v2_neg_35ev": [0.40, 0.60],
        "g3n_glacier_v2_neg_35ev_n": np.array([1, 1], dtype=np.int16),
    })
    pq.write_table(pa.Table.from_pandas(pre_df, preserve_index=False), sdir / "glacier_v3_scores.parquet")
    store_pre = EXT_V3.ExternalScoreStore([sdir])
    got_pre = EXT_V3.resolve_glacier_channel_on_shortlist(
        gl_cfg, "casmi2022_transfer", sp_p, mols, mol_sl, sl_orig, sl_keys, sl_smis, store_pre,
        processes=1, threads=1, pos_store_paths=[], neg_store_paths=[],
    )
    assert np.allclose(got_pre, [0.60, 0.40], atol=1e-12)

    # 5b. Live-shortlist cache misses (empty v2 stores + empty score_store) MUST call simulate_missing_multi instead of raising AssertionError!
    calls: list[tuple[str, str, int]] = []

    def _fake_caps(_p: Path) -> dict:
        return {"adduct_ion_channels": False, "pos_adduct_channels": False, "supported_adducts": ()}

    def _fake_sim_multi(jobs, ckpt_path, *, expected_sha256=None, **_kw):
        calls.append((Path(ckpt_path).name, str(expected_sha256), sum(len(v) for v in jobs.values())))
        out = {}
        for k, smis in jobs.items():
            if k[0].endswith("+"):
                out[k] = {s: (np.array([121.0284, 138.0311, 163.0390]), np.array([1.0, 0.5, 0.25])) for s in smis}
            else:
                out[k] = {s: (np.array([93.0346, 137.0244]), np.array([0.5, 1.0])) for s in smis}
        return out, {"simulated": sum(len(v) for v in jobs.values())}

    monkeypatch.setattr(timstof, "checkpoint_capabilities", _fake_caps)
    monkeypatch.setattr(simulated, "simulate_missing_multi", _fake_sim_multi)

    got_fb = EXT_V3.resolve_glacier_channel_on_shortlist(
        gl_cfg, "casmi2022_transfer", sp_p, mols, mol_sl, sl_orig, sl_keys, sl_smis, score_store=None,
        processes=1, threads=1, pos_store_paths=[], neg_store_paths=[],
    )
    assert len(calls) == 2
    assert calls[0] == ("glacier_v2_pos.pt", pos_sha, 2)
    assert calls[1] == ("glacier_v2_neg.pt", neg_sha, 2)
    assert np.isfinite(got_fb).all()
    assert np.allclose(got_fb, [1.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# 6. Regression Unit Tests for Stereo-Stripping, Instrument Override, ICEBERG Toggle & Banned-Key Guard
# ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_flare_strip_stereo_bit_identical_graphs_and_scores(tmp_path: Path) -> None:
    """Stereo-stripping produces bit-identical compact graphs & exact (<1e-6) FLARE scores across `@`/`@@`/`/`/`\\`
    while `strip_stereo=False` preserves exact legacy stereo-sensitive behavior."""
    from pipeline.flare.data import featurize_smiles_parallel
    from pipeline.flare.graph_data import CompactGraphCache, featurize_compact_graph
    from pipeline.flare.scorer import score_shortlist_multi

    stereo_groups = [
        # Tetrahedral @ / @@ vs achiral (including reordered atom input)
        ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "O=C(O)[C@@H](N)C", "CC(N)C(=O)O"),
        # Cis / trans / and \ vs achiral
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O", "CC=CC(=O)O"),
        # Multi-chiral molecule where stereochemistry can change canonical symmetry breaking
        ("O=C(O)[C@H](O)[C@@H](O)C(=O)O", "O=C(O)[C@@H](O)[C@H](O)C(=O)O", "O=C(O)[C@H](O)[C@H](O)C(=O)O", "O=C(O)C(O)C(O)C(=O)O"),
        # Combined tetrahedral + E/Z double-bond stereochemistry
        ("C/C=C/[C@H](O)c1ccc(O)cc1", "C/C=C\\[C@@H](O)c1ccc(O)cc1", "CC=CC(O)c1ccc(O)cc1"),
    ]

    cache_ss = CompactGraphCache(strip_stereo=True)
    for grp in stereo_groups:
        achiral = grp[-1]
        g_ref = featurize_compact_graph(achiral, strip_stereo=True)
        assert g_ref is not None
        g_cache_ref = cache_ss.get(achiral)
        assert g_cache_ref is not None
        for smi in grp:
            g_ss = featurize_compact_graph(smi, strip_stereo=True)
            assert g_ss is not None
            assert g_ss["num_atoms"] == g_ref["num_atoms"]
            assert np.array_equal(g_ss["x"], g_ref["x"])
            assert np.array_equal(g_ss["degree"], g_ref["degree"])
            assert np.array_equal(g_ss["spatial_pos"], g_ref["spatial_pos"])
            assert np.array_equal(g_ss["bond_feats"], g_ref["bond_feats"])
            assert np.array_equal(g_ss["path_edge_idx"], g_ref["path_edge_idx"])
            # CompactGraphCache(strip_stereo=True) also returns bit-identical graph
            g_c = cache_ss.get(smi)
            assert g_c is not None and np.array_equal(g_c["x"], g_ref["x"]) and np.array_equal(g_c["bond_feats"], g_ref["bond_feats"])

        # Legacy strip_stereo=False MUST preserve chiral / E-Z feature differences
        g_chiral_legacy = featurize_compact_graph(grp[0], strip_stereo=False)
        g_achiral_legacy = featurize_compact_graph(achiral, strip_stereo=False)
        assert g_chiral_legacy is not None and g_achiral_legacy is not None
        assert not (
            np.array_equal(g_chiral_legacy["x"], g_achiral_legacy["x"])
            and np.array_equal(g_chiral_legacy["bond_feats"], g_achiral_legacy["bond_feats"])
        ), f"Expected legacy strip_stereo=False features to differ for {grp[0]} vs {achiral}"

    # Verify featurize_smiles_parallel(..., strip_stereo=True) produces bit-identical graphs
    flat_smis = [s for grp in stereo_groups for s in grp]
    par_list = featurize_smiles_parallel(flat_smis, processes=1, strip_stereo=True)
    par_graphs = dict(zip(flat_smis, par_list))
    for grp in stereo_groups:
        ref_g = par_graphs[grp[-1]]
        assert ref_g is not None
        for s in grp:
            g_s = par_graphs[s]
            assert g_s is not None
            assert np.array_equal(g_s["x"], ref_g["x"])
            assert np.array_equal(g_s["bond_feats"], ref_g["bond_feats"])

    # End-to-end FLARE v3 (conditioned) scoring: chiral vs achiral gives exact (<1e-6) identical scores under strip_stereo=True
    fl_ck = _make_tiny_flare_ckpt(tmp_path / "fl3_stereo.pt", condition_molecule=True, seed=55)
    pair_smis = [
        "C[C@H](N)C(=O)O", "CC(N)C(=O)O",
        "C/C=C/[C@H](O)c1ccc(O)cc1", "CC=CC(O)c1ccc(O)cc1",
    ]
    cand_df = pd.DataFrame({
        "dataset": ["enveda_natural_products"] * len(pair_smis),
        "molecule_id": ["M0"] * len(pair_smis),
        "key": [f"K{i}" for i in range(len(pair_smis))],
        "orig_row": list(range(len(pair_smis))),
        "smiles": pair_smis,
        "in_shortlist": [True] * len(pair_smis),
    })
    spec_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "M0",
            "adduct": "[M+H]+", "precursor_mz": 181.05,
            "ms2_mzs": [93.034, 121.028, 137.024, 163.039],
            "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.5],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
        {
            "dataset": "enveda_natural_products", "molecule_id": "M0",
            "adduct": "[M-H]-", "precursor_mz": 179.035,
            "ms2_mzs": [91.018, 135.044],
            "ms2_normalized_intensities": [0.6, 1.0],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
        },
    ])
    cand_p = tmp_path / "stereo_cands.parquet"
    spec_p = tmp_path / "stereo_specs.parquet"
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), cand_p)
    pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), spec_p)

    dm_to_id = {"enveda_natural_products::M0": 0}
    spec_dict = IV3._prepare_ranker_spectra(spec_df, dm_to_id)
    mol_arr = np.zeros(len(pair_smis), dtype=np.int64)
    short_arr = np.arange(len(pair_smis), dtype=np.int64)

    res_ss = flare_score_shortlist(
        fl_ck, mol_arr, short_arr, pair_smis, spec_dict, 1,
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        strip_stereo=True, device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    assert res_ss["info"]["strip_stereo"] is True
    for col in ("flare_score", "flare_maxsim"):
        assert abs(float(res_ss[col][0]) - float(res_ss[col][1])) < 1e-6
        assert abs(float(res_ss[col][2]) - float(res_ss[col][3])) < 1e-6

    res_multi_ss = score_shortlist_multi(
        [fl_ck], mol_arr, short_arr, pair_smis, spec_dict, 1,
        adduct_weights_tables=["formate_equal"], pooling="weighted-mean",
        strip_stereo=True, device="cpu", threads=2, processes=1, log=lambda *a: None,
    )[0]
    assert np.allclose(res_multi_ss["flare_score"], res_ss["flare_score"], atol=1e-6)
    assert np.allclose(res_multi_ss["flare_maxsim"], res_ss["flare_maxsim"], atol=1e-6)

    # Legacy strip_stereo=False gives distinct scores for chiral vs achiral
    res_raw = flare_score_shortlist(
        fl_ck, mol_arr, short_arr, pair_smis, spec_dict, 1,
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        strip_stereo=False, device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    assert res_raw["info"]["strip_stereo"] is False
    assert abs(float(res_raw["flare_score"][2]) - float(res_raw["flare_score"][3])) > 1e-6

    # infer_v3_bundle --flare-strip-stereo matches production score_shortlist(..., strip_stereo=True) to <1e-5
    out_ss = tmp_path / "out_ss"
    summ = IV3.run_v3_inference(
        cand_p, spec_p, out_ss, flare_ckpts={"fl3S": fl_ck},
        device_str="cpu", workers=1, threads=2, flare_strip_stereo=True,
    )
    assert summ["flare_strip_stereo"] is True
    assert summ["outputs"]["flare"]["strip_stereo"] is True
    fl_df = pq.read_table(out_ss / "flare_v3_scores.parquet").to_pandas()
    assert abs(float(fl_df["flare_fl3S_score_fe"].iloc[0]) - float(fl_df["flare_fl3S_score_fe"].iloc[1])) < 1e-6
    assert abs(float(fl_df["flare_fl3S_score_fe"].iloc[2]) - float(fl_df["flare_fl3S_score_fe"].iloc[3])) < 1e-6
    assert float(np.max(np.abs(fl_df["flare_fl3S_score_fe"].to_numpy() - res_ss["flare_score"]))) < 1e-5
    assert float(np.max(np.abs(fl_df["flare_fl3S_maxsim_fe"].to_numpy() - res_ss["flare_maxsim"]))) < 1e-5


@pytest.mark.slow
def test_flare_instrument_override_both_encoders_and_unkinst_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`instrument_override='unknown'` overrides BOTH spectrum encoder (`query_batch`) AND `MoleculeConditioner`
    (`_build_spectrum_conditions`), and `infer_v3_bundle --flare-also-unknown-inst` matches production to <1e-5."""
    from pipeline.isomer_rank.featurise import instrument_id

    cand_p, spec_p = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    fl_ck = _make_tiny_flare_ckpt(tmp_path / "fl3_inst.pt", condition_molecule=True, seed=66)
    cand_df = pq.read_table(cand_p).to_pandas()
    spec_df = pq.read_table(spec_p).to_pandas()
    valid_m = (cand_df["smiles"] != "NOT_A_VALID_SMILES").to_numpy(bool)

    dm_to_id = {f"enveda_natural_products::{m}": i for i, m in enumerate(sorted(cand_df["molecule_id"].unique()))}
    mol_arr = np.array([dm_to_id[f"enveda_natural_products::{m}"] for m in cand_df["molecule_id"]], dtype=np.int64)
    short_arr = np.arange(len(cand_df), dtype=np.int64)

    spec_raw = IV3._prepare_ranker_spectra(spec_df, dm_to_id)
    spec_df_unk = spec_df.copy()
    spec_df_unk["instrument_type"] = "unknown"
    spec_unk_true = IV3._prepare_ranker_spectra(spec_df_unk, dm_to_id)

    # Spy on BOTH encode_spectra (query_batch) AND encode_molecules (MoleculeConditioner)
    seen_spec_inst_ids: list[list[int]] = []
    seen_mol_inst_ids: list[list[int]] = []
    orig_enc_spec = FlareMaxSimModel.encode_spectra
    orig_enc_mol = FlareMaxSimModel.encode_molecules

    def _spy_enc_spec(self, batch):
        seen_spec_inst_ids.append(batch.instrument.detach().cpu().tolist())
        return orig_enc_spec(self, batch)

    def _spy_enc_mol(self, graph_batch, *, adduct=None, instrument=None, energy=None):
        if instrument is not None:
            seen_mol_inst_ids.append(instrument.detach().cpu().tolist())
        return orig_enc_mol(self, graph_batch, adduct=adduct, instrument=instrument, energy=energy)

    monkeypatch.setattr(FlareMaxSimModel, "encode_spectra", _spy_enc_spec)
    monkeypatch.setattr(FlareMaxSimModel, "encode_molecules", _spy_enc_mol)

    unk_id = instrument_id("unknown")
    tims_id = instrument_id("timsTOF")

    res_ov_unk = flare_score_shortlist(
        fl_ck, mol_arr, short_arr, cand_df["smiles"].tolist(), spec_raw, len(dm_to_id),
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        strip_stereo=True, instrument_override="unknown",
        device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    assert res_ov_unk["info"]["instrument_override"] == "unknown"
    assert seen_spec_inst_ids and seen_mol_inst_ids
    assert all(i == unk_id for batch_ids in seen_spec_inst_ids for i in batch_ids)
    assert all(i == unk_id for batch_ids in seen_mol_inst_ids for i in batch_ids)

    seen_spec_inst_ids.clear()
    seen_mol_inst_ids.clear()
    res_true_unk = flare_score_shortlist(
        fl_ck, mol_arr, short_arr, cand_df["smiles"].tolist(), spec_unk_true, len(dm_to_id),
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        strip_stereo=True, instrument_override=None,
        device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    # Exact equivalence between overriding timsTOF->unknown and genuine instrument_type='unknown'
    assert float(np.max(np.abs(res_ov_unk["flare_score"][valid_m] - res_true_unk["flare_score"][valid_m]))) < 1e-6
    assert float(np.max(np.abs(res_ov_unk["flare_maxsim"][valid_m] - res_true_unk["flare_maxsim"][valid_m]))) < 1e-6

    seen_spec_inst_ids.clear()
    seen_mol_inst_ids.clear()
    res_raw = flare_score_shortlist(
        fl_ck, mol_arr, short_arr, cand_df["smiles"].tolist(), spec_raw, len(dm_to_id),
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        strip_stereo=True, instrument_override=None,
        device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    assert any(i == tims_id for batch_ids in seen_spec_inst_ids for i in batch_ids)
    assert any(i == tims_id for batch_ids in seen_mol_inst_ids for i in batch_ids)
    # Overriding to 'unknown' MUST actually change scores compared to raw 'timsTOF'
    assert float(np.max(np.abs(res_ov_unk["flare_score"][valid_m] - res_raw["flare_score"][valid_m]))) > 1e-5

    # infer_v3_bundle single-pass `--flare-strip-stereo --flare-also-unknown-inst` produces BOTH raw and unkinst cols
    out_dual = tmp_path / "out_dual_inst"
    summ_dual = IV3.run_v3_inference(
        cand_p, spec_p, out_dual, flare_ckpts={"fl3I": fl_ck},
        device_str="cpu", workers=1, threads=2,
        flare_strip_stereo=True, flare_also_unknown_inst=True,
    )
    assert summ_dual["flare_strip_stereo"] is True
    assert summ_dual["flare_also_unknown_inst"] is True
    assert summ_dual["flare_instrument_override"] is None
    df_dual = pq.read_table(out_dual / "flare_v3_scores.parquet").to_pandas()
    assert float(np.max(np.abs(df_dual["flare_fl3I_score_fe"].to_numpy()[valid_m] - res_raw["flare_score"][valid_m]))) < 1e-5
    assert float(np.max(np.abs(df_dual["flare_fl3I_unkinst_score_fe"].to_numpy()[valid_m] - res_ov_unk["flare_score"][valid_m]))) < 1e-5
    assert float(np.max(np.abs(df_dual["flare_fl3I_unkinst_maxsim_fe"].to_numpy()[valid_m] - res_ov_unk["flare_maxsim"][valid_m]))) < 1e-5

    # Dedicated `--flare-instrument-override unknown` run matches unkinst cols bit-for-bit (<1e-6)
    out_only_unk = tmp_path / "out_only_unk"
    summ_unk = IV3.run_v3_inference(
        cand_p, spec_p, out_only_unk, flare_ckpts={"fl3I": fl_ck},
        device_str="cpu", workers=1, threads=2,
        flare_strip_stereo=True, flare_instrument_override="unknown",
    )
    assert summ_unk["flare_instrument_override"] == "unknown"
    df_unk = pq.read_table(out_only_unk / "flare_v3_scores.parquet").to_pandas()
    assert "flare_fl3I_unkinst_score_fe" not in df_unk.columns
    assert float(np.max(np.abs(
        df_unk["flare_fl3I_score_fe"].to_numpy()[valid_m] - df_dual["flare_fl3I_unkinst_score_fe"].to_numpy()[valid_m]
    ))) < 1e-6


def test_pipeline_config_kaggle_wiring_and_flare_data_missing_keyfile(tmp_path: Path) -> None:
    """Verify `PipelineConfig`, `fusion.validate_fusion_options`, `kaggle_upload.notebook_source`,
    `notebook_stack_options`, and `pipeline/flare/data.py` missing banned-key `FileNotFoundError`."""
    import importlib.util
    from pipeline import config as CFG
    from pipeline.flare import data as flare_data
    from pipeline.isomer_rank import fusion

    # 1. PipelineConfig validation rules
    with pytest.raises(ValueError, match="require --flare"):
        CFG.PipelineConfig.from_dict({"flare_strip_stereo": True})
    with pytest.raises(ValueError, match="require --flare"):
        CFG.PipelineConfig.from_dict({"flare_instrument_override": "unknown"})
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict({"flare_checkpoint": "fl3.pt", "flare_instrument_override": "not_an_inst"})

    # Works with either flare_checkpoint or flare_v2_checkpoint
    for ck_key in ("flare_checkpoint", "flare_v2_checkpoint"):
        pc = CFG.PipelineConfig.from_dict({
            ck_key: "fl3.pt",
            "flare_strip_stereo": True,
            "flare_instrument_override": "unknown",
        })
        assert pc.flare_strip_stereo is True
        assert pc.flare_instrument_override == "unknown"
        assert pc.to_stage_kwargs()["flare_strip_stereo"] is True
        assert pc.to_stage_kwargs()["flare_instrument_override"] == "unknown"
        assert pc.to_run_kwargs()["flare_strip_stereo"] is True
        assert pc.to_run_kwargs()["flare_instrument_override"] == "unknown"
        st_opts = pc.to_stack_options()
        assert st_opts["flare_strip_stereo"] is True
        assert st_opts["flare_instrument_override"] == "unknown"

    # 2. fusion.validate_fusion_options rejects non-default without FLARE
    base_kw = {s.key: s.default for s in CFG.OPTION_SPECS}
    import inspect
    vf_params = set(inspect.signature(fusion.validate_fusion_options).parameters)
    vf_kw = {k: v for k, v in base_kw.items() if k in vf_params}
    with pytest.raises(ValueError, match="flare_strip_stereo"):
        fusion.validate_fusion_options(**{**vf_kw, "flare_strip_stereo": True})
    with pytest.raises(ValueError, match="flare_instrument_override"):
        fusion.validate_fusion_options(**{**vf_kw, "flare_instrument_override": "unknown"})

    # 3. kaggle_upload.notebook_source patches FLARE_STRIP_STEREO & FLARE_INSTRUMENT_OVERRIDE cleanly
    ku_path = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_ku_v3_test", ku_path)
    assert spec is not None and spec.loader is not None
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)

    src = K.notebook_source(
        weights="ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
        stack_options={
            "flare": "flare_v3_A.pt",
            "flare_v2": "flare_v3_B.pt",
            "flare_strip_stereo": True,
            "flare_instrument_override": "unknown",
        },
    )
    assert "FLARE_STRIP_STEREO = True" in src
    assert "FLARE_INSTRUMENT_OVERRIDE = 'unknown'" in src

    # notebook_stack_options resolves module globals back to submission.run kwargs
    fake_ns = {
        "FLARE": "flare_v3_A.pt",
        "FLARE_STRIP_STEREO": True,
        "FLARE_INSTRUMENT_OVERRIDE": "unknown",
    }
    resolved = CFG.notebook_stack_options(
        fake_ns,
        one_fn=lambda n: Path(f"/kaggle/input/{n}"),
        copy_fn=lambda p, _t: p,
    )
    assert resolved["flare_checkpoint"] == Path("/kaggle/input/flare_v3_A.pt")
    assert resolved["flare_strip_stereo"] is True
    assert resolved["flare_instrument_override"] == "unknown"

    # 4. pipeline/flare/data.py raises FileNotFoundError for missing banned-key / registry paths
    missing_f = tmp_path / "does_not_exist_keys.txt"
    with pytest.raises(FileNotFoundError):
        flare_data.read_key_file(missing_f)
    # Missing exclude_keys.txt inside frozen_dir raises FileNotFoundError
    empty_frozen = tmp_path / "empty_frozen"
    empty_frozen.mkdir()
    with pytest.raises(FileNotFoundError):
        flare_data.build_banned_key_set(empty_frozen)
    # Valid exclude files + missing identity_registry_path raises FileNotFoundError (self-contained)
    syn_frozen = tmp_path / "syn_frozen"
    syn_frozen.mkdir()
    (syn_frozen / "exclude_keys.txt").write_text("KEY_A\n")
    (syn_frozen / "exclude_alias_keys.txt").write_text("KEY_B\n")
    (syn_frozen / "final_slice_t1.txt").write_text("M_PROT\n")
    (syn_frozen / "tier1.json").write_text(json.dumps({"molecules": {"M_PROT": {"molecule_key": "KEY_P"}}}))
    (syn_frozen / "alias_keys_t1.json").write_text(json.dumps({"M_PROT": ["KEY_PA"]}))
    with pytest.raises(FileNotFoundError, match="identity_registry"):
        flare_data.build_banned_key_set(
            syn_frozen,
            identity_registry_path=tmp_path / "missing_registry.parquet",
        )


def test_iceberg_backfill_false_locked_schema_store_meta_and_colab_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `iceberg_backfill=False` across `fit_eval_v3_dev`, `verify_dev_locked_v3`, `ExternalScoreStore`,
    `resolve_flare_slot_scores` metadata guards, and `colab_infer_v3_dev.py --plan` FLARE flags."""
    # 1. Combiner v3 OOF CV with iceberg_backfill=False (no 'iceberg' channel passed)
    mol_short, n_mols, regimes, folds, mol_w, is_ans, base_ch, target_sp, mean_anchor, frozen_pf = _synthetic_dev_oof_fixture(
        seed=808, n_mols=60, k_per_mol=8,
    )
    ch_noice = {k: base_ch[k] for k in ("ranker", "glacier", "flare_v1", "flare_v2")}
    frozen_w = {"ranker": 0.25, "glacier": 0.25, "flare_v1": 0.25, "flare_v2": 0.25}
    for meth in ("zero_refit_vp", "linear_vp"):
        oof_sp, cfg_ni, st_ni = DEV_V3.run_oof_cv_combiner_v3(
            method=meth,
            mol_short=mol_short,
            n_molecules=n_mols,
            channels=["ranker", "glacier", "flare_v1", "flare_v2"],
            channel_values=ch_noice,
            target_spectral_short=target_sp,
            mean_anchor_short=mean_anchor,
            frozen_prior_formula_short=frozen_pf,
            is_answer_short=is_ans,
            regimes=regimes,
            fold_strs=folds,
            mol_sample_weights=mol_w,
            frozen_weights=frozen_w if meth == "zero_refit_vp" else None,
            iceberg_backfill=False,
            flare_mode="combined",
            flare_v1_adduct_weights="formate_equal",
            flare_v2_adduct_weights="formate_equal",
        )
        assert cfg_ni["iceberg_backfill_into_glacier"] is False
        assert float(cfg_ni["iceberg_backfill_scale"]) == 1.0
        assert np.isfinite(oof_sp).all()
        assert abs(st_ni["std_ratio"] - 1.0) < 1e-6

    # 2. dev_locked_v3 sealing & verification with iceberg_backfill=False + strip_stereo + instrument_override
    locked_p, _, ckpts = _make_valid_dev_locked_v3(tmp_path, n_arr=1)
    doc = json.loads(locked_p.read_text())
    comb_noice_p = tmp_path / "comb_noice.json"
    comb_noice_sha = scv2.save_config(cfg_ni, comb_noice_p)

    arr_ni = json.loads(json.dumps(doc["arrangements"][0]))
    arr_ni["id"] = "v3_noice_ss_unk"
    arr_ni["iceberg_backfill"] = False
    arr_ni["iceberg"] = None
    arr_ni["combiner_path"] = str(comb_noice_p.resolve())
    arr_ni["combiner_sha256"] = comb_noice_sha
    arr_ni["flare"]["strip_stereo"] = True
    arr_ni["flare"]["instrument_override"] = "unknown"
    arr_ni["flare"]["slots"]["flare_v1"]["strip_stereo"] = True
    arr_ni["flare"]["slots"]["flare_v1"]["instrument_override"] = "unknown"
    arr_ni["flare"]["slots"]["flare_v2"] = {
        "adduct_weights": "formate_equal",
        "scales": [1.0],
        "strip_stereo": True,
        "instrument_override": "unknown",
        "checkpoints": [{"tag": "fl3B", "path": str(ckpts[0].resolve()), "sha256": IV3.file_sha256(ckpts[0])}],
    }
    sealed_ni = tmp_path / "dev_locked_noice.json"
    DEV_V3.build_dev_locked_v3([arr_ni], sealed_ni, verify_files_on_disk=True)
    verified = IV3.verify_dev_locked_v3(sealed_ni, verify_files_on_disk=True)
    assert verified["arrangements"][0]["iceberg_backfill"] is False
    assert verified["arrangements"][0]["iceberg"] is None
    assert verified["arrangements"][0]["flare"]["strip_stereo"] is True
    assert verified["arrangements"][0]["flare"]["instrument_override"] == "unknown"

    # Reject iceberg_backfill=False when iceberg checkpoint is still set
    bad_ice = json.loads(json.dumps(arr_ni))
    bad_ice["iceberg"] = {"checkpoint": str(ckpts[0].resolve()), "sha256": IV3.file_sha256(ckpts[0])}
    with pytest.raises(ValueError, match="iceberg_backfill=False"):
        DEV_V3.build_dev_locked_v3([bad_ice], tmp_path / "bad_ice.json", verify_files_on_disk=False)

    # Reject mismatch between iceberg_backfill=False and combiner iceberg_backfill_into_glacier=True
    cfg_ice_true = dict(cfg_ni, iceberg_backfill_into_glacier=True)
    comb_ice_true_p = tmp_path / "comb_ice_true.json"
    comb_ice_true_sha = scv2.save_config(cfg_ice_true, comb_ice_true_p)
    bad_comb_mismatch = json.loads(json.dumps(arr_ni))
    bad_comb_mismatch["combiner_path"] = str(comb_ice_true_p.resolve())
    bad_comb_mismatch["combiner_sha256"] = comb_ice_true_sha
    bad_comb_p = tmp_path / "bad_ice_comb.json"
    bad_comb_p.write_text(json.dumps({**verified, "arrangements": [bad_comb_mismatch]}))
    with pytest.raises(RuntimeError, match="iceberg_backfill_into_glacier"):
        IV3.verify_dev_locked_v3(bad_comb_p, verify_files_on_disk=True)

    # Reject cross-slot strip_stereo or instrument_override mismatch
    bad_ss = json.loads(json.dumps(arr_ni))
    bad_ss["flare"]["slots"]["flare_v2"]["strip_stereo"] = False
    with pytest.raises(ValueError, match="strip_stereo mismatch"):
        DEV_V3.build_dev_locked_v3([bad_ss], tmp_path / "bad_ss.json", verify_files_on_disk=False)

    bad_inst = json.loads(json.dumps(arr_ni))
    bad_inst["flare"]["slots"]["flare_v2"]["instrument_override"] = None
    with pytest.raises(ValueError, match="instrument_override mismatch"):
        DEV_V3.build_dev_locked_v3([bad_inst], tmp_path / "bad_inst.json", verify_files_on_disk=False)

    # 3. ExternalScoreStore metadata tracking & resolve_flare_slot_scores selection + mismatch guard
    sdir_ss = tmp_path / "ext_fl_ss_dual"
    sdir_ss.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["casmi2022_transfer", "casmi2022_transfer"],
            "molecule_id": ["C0", "C0"],
            "key": ["KA", "KB"],
            "orig_row": [10, 11],
            "flare_fl3A_score_fe": [0.41, 0.22],
            "flare_fl3A_unkinst_score_fe": [0.77, 0.33],
        }), preserve_index=False),
        sdir_ss / "flare_v3_scores.parquet",
    )
    (sdir_ss / "inference_summary.json").write_text(json.dumps({
        "flare_strip_stereo": True,
        "flare_instrument_override": None,
        "flare_also_unknown_inst": True,
        "outputs": {"flare": {"strip_stereo": True, "instrument_override": None, "also_unknown_inst": True}},
    }))
    store = EXT_V3.ExternalScoreStore([sdir_ss])
    assert store.get_flare_col_meta("casmi2022_transfer", "flare_fl3A_score_fe") == {
        "strip_stereo": True, "instrument_override": None,
    }
    assert store.get_flare_col_meta("casmi2022_transfer", "flare_fl3A_unkinst_score_fe") == {
        "strip_stereo": True, "instrument_override": "unknown",
    }

    slot_info_unk = {
        "adduct_weights": "formate_equal", "scales": [1.0],
        "strip_stereo": True, "instrument_override": "unknown",
        "checkpoints": [{"tag": "fl3A", "path": str(ckpts[0]), "sha256": IV3.file_sha256(ckpts[0])}],
    }
    fl_spec_unk = {"mode": "combined", "strip_stereo": True, "instrument_override": "unknown", "slots": {"flare_v1": slot_info_unk}}
    got_unk = EXT_V3.resolve_flare_slot_scores(
        "arr_unk", "flare_v1", slot_info_unk, fl_spec_unk, "casmi2022_transfer",
        np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
        np.array(["CCO", "CCC"]), {}, 1, store, log_fn=lambda *a: None,
    )
    assert np.allclose(got_unk, [0.77, 0.33])

    # Raw arrangement picks base col from the SAME score dir
    slot_info_raw = {**slot_info_unk, "instrument_override": None}
    fl_spec_raw = {"mode": "combined", "strip_stereo": True, "instrument_override": None, "slots": {"flare_v1": slot_info_raw}}
    got_raw = EXT_V3.resolve_flare_slot_scores(
        "arr_raw", "flare_v1", slot_info_raw, fl_spec_raw, "casmi2022_transfer",
        np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
        np.array(["CCO", "CCC"]), {}, 1, store, log_fn=lambda *a: None,
    )
    assert np.allclose(got_raw, [0.41, 0.22])

    # Mismatched strip_stereo=False arrangement against strip_stereo=True score store MUST raise RuntimeError
    slot_info_mismatch = {**slot_info_raw, "strip_stereo": False}
    fl_spec_mismatch = {"mode": "combined", "strip_stereo": False, "instrument_override": None, "slots": {"flare_v1": slot_info_mismatch}}
    with pytest.raises(RuntimeError, match="FLARE metadata mismatch"):
        EXT_V3.resolve_flare_slot_scores(
            "arr_bad", "flare_v1", slot_info_mismatch, fl_spec_mismatch, "casmi2022_transfer",
            np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
            np.array(["CCO", "CCC"]), {}, 1, store, log_fn=lambda *a: None,
        )

    # CPU fallback forwards strip_stereo & instrument_override cleanly
    fb_calls: list[dict] = []

    def _fake_ssm(ckpts_in, mol_in, sl_in, smis_in, spec_in, n_mol_in, **kw):
        fb_calls.append(kw)
        return [{"flare_score": np.array([0.88, 0.11]), "flare_maxsim": np.array([0.88, 0.11])}]

    monkeypatch.setattr(EXT_V3, "score_shortlist_multi", _fake_ssm)
    got_fb = EXT_V3.resolve_flare_slot_scores(
        "arr_unk", "flare_v1", slot_info_unk, fl_spec_unk, "casmi2022_transfer",
        np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
        np.array(["CCO", "CCC"]), {}, 1, score_store=None, log_fn=lambda *a: None,
    )
    assert np.allclose(got_fb, [0.88, 0.11])
    assert fb_calls[0]["strip_stereo"] is True
    assert fb_calls[0]["instrument_override"] == "unknown"

    # 4. colab_infer_v3_dev.py --plan forwards --flare-strip-stereo, --flare-also-unknown-inst, --flare-instrument-override
    cand_dev, spec_dev = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    ap = COLAB_V3.build_arg_parser()
    args_dual = ap.parse_args([
        "--run-tag", "fl3_ss_dual",
        "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl3A={ckpts[0]}",
        "--flare-strip-stereo", "--flare-also-unknown-inst", "--plan",
    ])
    plan_dual = COLAB_V3.run_plan(args_dual)
    assert plan_dual["flare_strip_stereo"] is True
    assert plan_dual["flare_also_unknown_inst"] is True
    assert plan_dual["flare_instrument_override"] is None
    assert "--flare-strip-stereo" in plan_dual["remote_cmd"]
    assert "--flare-also-unknown-inst" in plan_dual["remote_cmd"]

    args_ov = ap.parse_args([
        "--run-tag", "fl3_ss_ov",
        "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl3A={ckpts[0]}",
        "--flare-strip-stereo", "--flare-instrument-override", "unknown", "--plan",
    ])
    plan_ov = COLAB_V3.run_plan(args_ov)
    assert plan_ov["flare_instrument_override"] == "unknown"
    assert "--flare-instrument-override" in plan_ov["remote_cmd"]
    assert plan_ov["remote_cmd"][plan_ov["remote_cmd"].index("--flare-instrument-override") + 1] == "unknown"


def test_w1_w2_three_tag_pairwise_flare_enumeration_and_mixed_stereo_warning() -> None:
    """W1 & W2: 3-tag pairwise 2-slot FLARE enumeration (matching flags only, grouped diag-only ensembles)
    and explicit warning when locked external arrangements mix `flare_strip_stereo=True` and `False`."""
    rng = np.random.default_rng(2026)
    n_mols = 20
    k_per = 5
    n_rows = n_mols * k_per
    sl_mask = np.ones(n_rows, dtype=bool)
    sl_mol_all = np.repeat(np.arange(n_mols, dtype=np.int64), k_per)
    is_dev04 = np.ones(n_mols, dtype=bool)

    tags_ss = ["fl2_ss", "fl3A_ss", "fl3B_ss"]
    all_tags = ["fl_raw"] + tags_ss
    v3_flare: dict[str, np.ndarray] = {}
    for t in all_tags:
        for col_infix in ("", "unkinst_"):
            for col_mid in ("score", "maxsim"):
                for preset in ("fe", "ma"):
                    v3_flare[f"flare_{t}_{col_infix}{col_mid}_{preset}"] = rng.normal(0.0, 1.0, n_rows)

    flare_registry = {
        "fl_raw": {"strip_stereo": False, "instrument_override": None},
        "fl2_ss": {"strip_stereo": True, "instrument_override": None},
        "fl3A_ss": {"strip_stereo": True, "instrument_override": None},
        "fl3B_ss": {"strip_stereo": True, "instrument_override": None},
    }
    base_arrays = {
        f"flare_v2_{cm}_{pr}": rng.normal(0.0, 1.0, n_rows)
        for cm in ("score", "maxsim")
        for pr in ("fe", "ma")
    }
    wd_fl = {"flare_v1": rng.normal(0.0, 1.0, n_rows), "flare_v2": rng.normal(0.0, 1.0, n_rows)}

    cfgs = DEV_V3.build_flare_configs_dev(
        fl3_tags=all_tags,
        v3_flare=v3_flare,
        base_arrays=base_arrays,
        flare_registry=flare_registry,
        wd_fl=wd_fl,
        sl_mask=sl_mask,
        sl_mol_all=sl_mol_all,
        n_mol_all=n_mols,
        is_dev04=is_dev04,
    )

    # W1a: ALL 3 unordered pairs among (fl2_ss, fl3A_ss, fl3B_ss) enumerated as deployable 2-slot configs (raw & unkinst)
    expected_pairs = [("fl2_ss", "fl3A_ss"), ("fl2_ss", "fl3B_ss"), ("fl3A_ss", "fl3B_ss")]
    for t0, t1 in expected_pairs:
        for inst_suf, exp_inst in (("", None), ("_unkinst", "unknown")):
            cname = f"fl3_2slot_{t0}__{t1}_combined_fe{inst_suf}"
            assert cname in cfgs, f"Missing expected 2-slot config {cname}"
            fc = cfgs[cname]
            assert fc["deployable"] is True
            assert fc["strip_stereo"] is True
            assert fc["instrument_override"] == exp_inst
            assert fc["slots"] == {"flare_v1": [t0], "flare_v2": [t1]}

    # W1b: Cross-flag pairs (fl_raw strip_stereo=False with any *_ss strip_stereo=True) MUST NOT be emitted as 2-slot
    for t_ss in tags_ss:
        assert f"fl3_2slot_fl_raw__{t_ss}_combined_fe" not in cfgs
        assert f"fl3_2slot_{t_ss}__fl_raw_combined_fe" not in cfgs

    # W1c: Diagnostic-only multi-ckpt ensemble groups ONLY the matching strip_stereo=True tags and stays deployable=False
    diag_ens = cfgs["fl3_AB_ens_combined_fe"]
    assert diag_ens["deployable"] is False
    assert diag_ens["strip_stereo"] is True
    assert diag_ens["slots"]["flare_v1"] == tags_ss

    # W2: summarize_bundle_flare_flags emits clean flags for uniform stereo-strip, and an explicit warning when mixed
    def _arr_stub(aid: str, ss: bool, inst: str | None) -> dict:
        return {
            "id": aid, "with_s4": True, "iceberg_backfill": True,
            "glacier": {}, "ranker": {},
            "flare": {
                "strip_stereo": ss, "instrument_override": inst,
                "slots": {"flare_v1": {"checkpoints": [{"tag": "fl3A", "path": "/tmp/a.pt"}]}},
            },
        }

    s_uni = EXT_V3.summarize_bundle_flare_flags(
        {"arrangements": [_arr_stub("a1", True, None), _arr_stub("a2", True, "unknown")]},
        "shortlist",
    )
    assert s_uni["flare_strip_stereo_mixed"] is False
    assert s_uni["recommended_colab_flare_flags"] == ["--flare-strip-stereo", "--flare-also-unknown-inst"]
    assert s_uni["warnings"] == []

    s_mix = EXT_V3.summarize_bundle_flare_flags(
        {"arrangements": [_arr_stub("a1", True, None), _arr_stub("a2", False, None)]},
        "shortlist",
    )
    assert s_mix["flare_strip_stereo_mixed"] is True
    assert "--flare-strip-stereo" not in s_mix["recommended_colab_flare_flags"]
    assert len(s_mix["warnings"]) == 1
    assert "mix flare_strip_stereo=True and flare_strip_stereo=False" in s_mix["warnings"][0]


def test_kaggle_staging_dir_and_v3_profiles_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Verify kaggle_upload --staging-dir isolates CODE/RANKER_DATASET/NOTEBOOK and shipped/v3.1 profiles parse cleanly."""
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    # 1. Shipped profiles (`wave_d_s4`, `v3_template`) + temp v3.1 profiles validate cleanly in kaggle_mode
    v31_mixed_p = tmp_path / "v31_mixed_v2.json"
    v31_mixed_p.write_text(json.dumps({
        "name": "v31_mixed_v2",
        "options": {
            "weights": "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
            "flare_checkpoint": "flare_v2_ema.pt",
            "flare_v2_checkpoint": "flare_v31_seedA.pt",
            "flare_mode": "combined",
            "flare_strip_stereo": False,
            "flare_instrument_override": None,
        },
    }))
    v31_unk_p = tmp_path / "v31_unk.json"
    v31_unk_p.write_text(json.dumps({
        "name": "v31_unk",
        "options": {
            "weights": "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
            "flare_checkpoint": "flare_v31_seedA.pt",
            "flare_v2_checkpoint": "flare_v31_seedB.pt",
            "flare_mode": "maxsim",
            "flare_strip_stereo": True,
            "flare_instrument_override": "unknown",
        },
    }))

    for prof_ref, exp_ss, exp_inst, exp_mode, exp_v2 in (
        ("wave_d_s4", False, None, "combined", "flare_v2_ema.pt"),
        ("v3_template", False, None, "combined", None),
        (v31_mixed_p, False, None, "combined", "flare_v31_seedA.pt"),
        (v31_unk_p, True, "unknown", "maxsim", "flare_v31_seedB.pt"),
    ):
        pcfg_k = CFG.PipelineConfig.from_profile(prof_ref, kaggle_mode=True)
        assert pcfg_k.flare_strip_stereo is exp_ss
        assert pcfg_k.flare_instrument_override == exp_inst
        assert pcfg_k.flare_mode == exp_mode
        assert pcfg_k.flare_v2_checkpoint == exp_v2
        stack = pcfg_k.to_stack_options(weights_block=KU.notebook_set(pcfg_k.weights))
        src = KU.notebook_source(pcfg_k.weights, stack_options=stack, commit_smoke_n=12)
        assert f"FLARE_MODE = {exp_mode!r}" in src or f'FLARE_MODE = "{exp_mode}"' in src
        if exp_ss:
            assert "FLARE_STRIP_STEREO = True" in src
        if exp_inst is not None:
            assert f"FLARE_INSTRUMENT_OVERRIDE = {exp_inst!r}" in src

    # 2. --staging-dir CLI option & apply_staging_dir isolate CODE, RANKER_DATASET, NOTEBOOK, AND OBTAINABLE_DATASET
    ap = KU.build_arg_parser()
    a_def = ap.parse_args(["prepare"])
    assert a_def.staging_dir is None
    stg = tmp_path / "stg_a"
    a_stg = ap.parse_args(["prepare", "--staging-dir", str(stg)])
    assert a_stg.staging_dir == str(stg)
    monkeypatch.setattr(KU, "CODE", KU.CODE)
    monkeypatch.setattr(KU, "RANKER_DATASET", KU.RANKER_DATASET)
    monkeypatch.setattr(KU, "NOTEBOOK", KU.NOTEBOOK)
    monkeypatch.setattr(KU, "OBTAINABLE_DATASET", KU.OBTAINABLE_DATASET)
    KU.apply_staging_dir(stg)
    stg_res = stg.resolve()
    assert KU.CODE == stg_res / "code"
    assert KU.RANKER_DATASET == stg_res / "ranker"
    assert KU.NOTEBOOK == stg_res / "notebook"
    assert KU.OBTAINABLE_DATASET == stg_res / "obtainable"


@pytest.mark.slow
def test_v31_mixed_strip_stereo_parity_and_2slot_deployability(tmp_path: Path) -> None:
    """Verify v3.1 (`strip_stereo=True`, `condition_molecule=True`, 8-token inst) works solo AND mixed with
    legacy (`strip_stereo=False`, 7-token inst) across `infer_v3_bundle`, `fit_eval_v3_dev`, `verify_dev_locked_v3`,
    `ExternalScoreStore`, and `resolve_flare_slot_scores` with `< 1e-6` production parity."""
    from pipeline.flare.scorer import score_shortlist_multi

    # Build mixed v3.1 + legacy Ranker and FLARE checkpoints
    rk_v31_p = _make_tiny_ranker_v3_ckpt(tmp_path / "rk_v31.pt", seed=31, strip_stereo=True, instrument_vocab_size=8)
    rk_leg_p = _make_tiny_ranker_v3_ckpt(tmp_path / "rk_leg.pt", seed=32, strip_stereo=False, instrument_vocab_size=7)
    fl_v31_p = _make_tiny_flare_ckpt(
        tmp_path / "fl_v31.pt", condition_molecule=True, seed=41, strip_stereo=True, instrument_vocab_size=8,
    )
    fl_leg_p = _make_tiny_flare_ckpt(
        tmp_path / "fl_leg.pt", condition_molecule=False, seed=42, strip_stereo=False, instrument_vocab_size=7,
    )

    # Candidate table with chiral enantiomer pairs + achiral flat counterparts + bad SMILES
    chiral_smis = [
        ("C[C@@H](O)C(=O)O", "M0", "K0_R", 10),
        ("C[C@H](O)C(=O)O", "M0", "K0_S", 11),
        ("CC(O)C(=O)O", "M0", "K0_FLAT", 12),
        ("C[C@@H](N)Cc1ccccc1", "M1", "K1_R", 20),
        ("C[C@H](N)Cc1ccccc1", "M1", "K1_S", 21),
        ("CC(N)Cc1ccccc1", "M1", "K1_FLAT", 22),
        ("NOT_A_SMILES", "M1", "K1_BAD", 23),
    ]
    cand_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products",
            "molecule_id": m,
            "key": k,
            "orig_row": r,
            "smiles": s,
            "in_shortlist": True,
        }
        for s, m, k, r in chiral_smis
    ])
    mols = ["M0", "M1"]
    row_mol = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    # Multi-adduct, multi-instrument, multi-energy spectra so MoleculeConditioner is exercised
    spec_mzs = [
        np.array([60.02, 75.04, 91.05], dtype=np.float64),
        np.array([58.01, 73.03, 89.02], dtype=np.float64),
        np.array([91.05, 119.08, 136.11], dtype=np.float64),
        np.array([105.07, 134.09, 158.09], dtype=np.float64),
    ]
    spec_its = [
        np.array([0.4, 1.0, 0.5], dtype=np.float64),
        np.array([0.5, 0.9, 1.0], dtype=np.float64),
        np.array([0.8, 1.0, 0.4], dtype=np.float64),
        np.array([0.3, 0.7, 1.0], dtype=np.float64),
    ]
    spec_r = {
        "mol": np.array([0, 0, 1, 1], dtype=np.int64),
        "off": np.r_[0, np.cumsum([len(m) for m in spec_mzs])].astype(np.int64),
        "mz": np.concatenate(spec_mzs),
        "it": np.concatenate(spec_its),
        "precursor": np.array([91.04, 89.02, 136.11, 158.09], dtype=np.float64),
        "adduct": ["[M+H]+", "[M-H]-", "[M+H]+", "[M+Na]+"],
        "instrument": ["timsTOF", "Orbitrap", "timsTOF", "QTOF"],
        "energies": [[20.0], [40.0], [30.0], [50.0]],
    }

    # 1. infer_rankers mixed [v3.1, legacy] parity vs production contrastive.cosines_of_several
    out_dir = tmp_path / "scores_v31_mixed"
    out_dir.mkdir()
    rk_pq, rk_sum = IV3.infer_rankers(
        cand_df, row_mol, len(mols), spec_r,
        {"rk31": rk_v31_p, "rkleg": rk_leg_p},
        out_dir, device_str="cpu", workers=1, threads=1,
    )
    rk_df = pq.read_table(rk_pq).to_pandas()
    assert rk_sum["checkpoints"]["rk31"]["strip_stereo"] is True
    assert rk_sum["checkpoints"]["rk31"]["use_simulated_inst_token"] is True
    assert rk_sum["checkpoints"]["rk31"]["instrument_vocab_size"] == 8
    assert rk_sum["checkpoints"]["rkleg"]["strip_stereo"] is False
    assert rk_sum["checkpoints"]["rkleg"]["use_simulated_inst_token"] is False
    assert rk_sum["checkpoints"]["rkleg"]["instrument_vocab_size"] == 7

    uniq_smis = sorted(set(cand_df["smiles"].tolist()))
    s2i = {s: i for i, s in enumerate(uniq_smis)}
    kc = np.array([s2i[s] for s in cand_df["smiles"].tolist()], dtype=np.int64)
    prod_rks = [
        contrastive.Ranker(rk_v31_p, device="cpu", threads=1, log=lambda *a: None),
        contrastive.Ranker(rk_leg_p, device="cpu", threads=1, log=lambda *a: None),
    ]
    for pname, suf in IV3.PRESET_SUFFIXES:
        prod_out = contrastive.cosines_of_several(
            prod_rks, row_mol, kc, lambda codes: [uniq_smis[int(c)] for c in codes],
            spec_r, len(mols), weights=pname, processes=1, log=lambda *a: None,
        )
        for ti, tag in enumerate(("rk31", "rkleg")):
            got = rk_df[f"cos_{tag}_{suf}"].to_numpy(np.float64)
            ref = prod_out[ti]["cosine"]
            assert np.all(np.isnan(got) == np.isnan(ref))
            fin = np.isfinite(ref)
            assert float(np.max(np.abs(got[fin] - ref[fin]))) < 1e-6
    # Stereo invariance on rk31 (exact 0.0 diff across R/S/flat), stereo sensitivity preserved on rkleg
    assert abs(float(rk_df["cos_rk31_fe"].iloc[0] - rk_df["cos_rk31_fe"].iloc[2])) == 0.0
    assert abs(float(rk_df["cos_rk31_fe"].iloc[1] - rk_df["cos_rk31_fe"].iloc[2])) == 0.0
    assert abs(float(rk_df["cos_rk31_fe"].iloc[3] - rk_df["cos_rk31_fe"].iloc[5])) == 0.0
    assert abs(float(rk_df["cos_rkleg_fe"].iloc[0] - rk_df["cos_rkleg_fe"].iloc[2])) > 1e-6

    # 2. infer_flares mixed [v3.1, legacy] in ONE pass with global strip_stereo=False + also_unknown_inst=True
    fl_pq, fl_sum = IV3.infer_flares(
        cand_df, row_mol, len(mols), spec_r,
        {"fl31": fl_v31_p, "flleg": fl_leg_p},
        out_dir, device=torch.device("cpu"), strip_stereo=False, also_unknown_inst=True, workers=1,
    )
    fl_df = pq.read_table(fl_pq).to_pandas()
    assert fl_sum["strip_stereo"] is False
    assert fl_sum["effective_strip_stereo_by_tag"] == {"fl31": True, "flleg": False}
    assert fl_sum["checkpoints"]["fl31"]["ckpt_strip_stereo"] is True
    assert fl_sum["checkpoints"]["fl31"]["strip_stereo"] is True
    assert fl_sum["checkpoints"]["fl31"]["condition_molecule"] is True
    assert fl_sum["checkpoints"]["fl31"]["use_simulated_inst_token"] is True
    assert fl_sum["checkpoints"]["fl31"]["instrument_vocab_size"] == 8
    assert fl_sum["checkpoints"]["flleg"]["ckpt_strip_stereo"] is False
    assert fl_sum["checkpoints"]["flleg"]["strip_stereo"] is False

    sl_all = np.arange(len(cand_df), dtype=np.int64)
    for inst_ov, infix in ((None, ""), ("unknown", "unkinst_")):
        for pname, suf in IV3.PRESET_SUFFIXES:
            prod_fl = score_shortlist_multi(
                [fl_v31_p, fl_leg_p], row_mol, sl_all, cand_df["smiles"].tolist(), spec_r, len(mols),
                adduct_weights_tables=[pname, pname], pooling="weighted-mean",
                strip_stereo=False, instrument_override=inst_ov,
                device="cpu", threads=1, processes=1, log=lambda *a: None,
            )
            for ti, tag in enumerate(("fl31", "flleg")):
                for col_k, prod_k in (("score", "flare_score"), ("maxsim", "flare_maxsim")):
                    got = fl_df[f"flare_{tag}_{infix}{col_k}_{suf}"].to_numpy(np.float64)
                    ref = prod_fl[ti][prod_k]
                    assert np.all(np.isnan(got) == np.isnan(ref))
                    fin = np.isfinite(ref)
                    assert float(np.max(np.abs(got[fin] - ref[fin]))) < 1e-6

    # Exact 0.0 chiral-vs-achiral diff on fl31, non-zero diff on flleg
    assert abs(float(fl_df["flare_fl31_score_fe"].iloc[0] - fl_df["flare_fl31_score_fe"].iloc[2])) == 0.0
    assert abs(float(fl_df["flare_fl31_score_fe"].iloc[1] - fl_df["flare_fl31_score_fe"].iloc[2])) == 0.0
    assert abs(float(fl_df["flare_fl31_score_fe"].iloc[3] - fl_df["flare_fl31_score_fe"].iloc[5])) == 0.0
    assert abs(float(fl_df["flare_flleg_score_fe"].iloc[0] - fl_df["flare_flleg_score_fe"].iloc[2])) > 1e-6

    # 3. build_flare_configs_dev enumerates mixed legacy v2 + native v3.1 as deployable with global strip_stereo=False
    rng = np.random.default_rng(3101)
    n_r = 40
    sl_m = np.ones(n_r, dtype=bool)
    sl_mol = np.repeat(np.arange(8, dtype=np.int64), 5)
    is_d = np.ones(8, dtype=bool)
    tags_mix = ["fl2_raw", "fl31A", "fl31B", "fl_leg_ss"]
    v3_fl_synth = {
        f"flare_{t}_{inf}{cm}_{pr}": rng.normal(0.0, 1.0, n_r)
        for t in tags_mix for inf in ("", "unkinst_") for cm in ("score", "maxsim") for pr in ("fe", "ma")
    }
    reg_mix = {
        "fl2_raw": {"strip_stereo": False, "ckpt_strip_stereo": False, "instrument_override": None},
        "fl31A": {"strip_stereo": True, "ckpt_strip_stereo": True, "instrument_override": None},
        "fl31B": {"strip_stereo": True, "ckpt_strip_stereo": True, "instrument_override": None},
        "fl_leg_ss": {"strip_stereo": True, "ckpt_strip_stereo": False, "instrument_override": None},
    }
    base_arr = {f"flare_v2_{cm}_{pr}": rng.normal(0.0, 1.0, n_r) for cm in ("score", "maxsim") for pr in ("fe", "ma")}
    wd_fl = {"flare_v1": rng.normal(0.0, 1.0, n_r), "flare_v2": rng.normal(0.0, 1.0, n_r)}
    cfgs_mix = DEV_V3.build_flare_configs_dev(tags_mix, v3_fl_synth, base_arr, reg_mix, wd_fl, sl_m, sl_mol, 8, is_d)

    # fl31A + cached v2 is deployable under global strip_stereo=False (raw inst only)
    c_p2 = cfgs_mix["fl3_fl31A_plus_v2_combined_fe"]
    assert c_p2["deployable"] is True
    assert c_p2["strip_stereo"] is False
    assert c_p2["slot_strip_stereo"] == {"flare_v1": False, "flare_v2": True}
    assert c_p2["slot_ckpt_strip_stereo"] == {"flare_v1": False, "flare_v2": True}
    assert cfgs_mix["fl3_fl31A_plus_v2_combined_fe_unkinst"]["deployable"] is False
    # Legacy override fl_leg_ss + cached v2 stays undeployable!
    assert cfgs_mix["fl3_fl_leg_ss_plus_v2_combined_fe"]["deployable"] is False
    # 2-slot pairs: (fl2_raw, fl31A) -> global False; (fl31A, fl31B) -> global False; (fl31A, fl_leg_ss) -> global True
    c_2s_mix = cfgs_mix["fl3_2slot_fl2_raw__fl31A_combined_fe"]
    assert c_2s_mix["deployable"] is True and c_2s_mix["strip_stereo"] is False
    assert c_2s_mix["slot_strip_stereo"] == {"flare_v1": False, "flare_v2": True}
    c_2s_v31 = cfgs_mix["fl3_2slot_fl31A__fl31B_combined_fe"]
    assert c_2s_v31["deployable"] is True and c_2s_v31["strip_stereo"] is False
    assert c_2s_v31["slot_strip_stereo"] == {"flare_v1": True, "flare_v2": True}
    c_2s_ov = cfgs_mix["fl3_2slot_fl31A__fl_leg_ss_combined_fe"]
    assert c_2s_ov["deployable"] is True and c_2s_ov["strip_stereo"] is True
    # Impossible legacy mixed pair (fl2_raw, fl_leg_ss) MUST NOT be emitted!
    assert "fl3_2slot_fl2_raw__fl_leg_ss_combined_fe" not in cfgs_mix

    # 4. Sealed dev_locked_v3.json + ExternalScoreStore + resolve_flare_slot_scores on the single-pass mixed score dir
    (out_dir / "inference_summary.json").write_text(json.dumps({
        "datasets": ["enveda_natural_products"],
        "flare_strip_stereo": False,
        "flare_instrument_override": None,
        "flare_also_unknown_inst": True,
        "outputs": {"flare": fl_sum, "ranker": rk_sum},
    }))
    store_mix = EXT_V3.ExternalScoreStore([out_dir])
    assert store_mix.get_flare_col_meta("enveda_natural_products", "flare_fl31_score_fe") == {
        "strip_stereo": True, "instrument_override": None,
    }
    assert store_mix.get_flare_col_meta("enveda_natural_products", "flare_flleg_score_fe") == {
        "strip_stereo": False, "instrument_override": None,
    }
    assert store_mix.get_flare_col_meta("enveda_natural_products", "flare_fl31_unkinst_score_fe") == {
        "strip_stereo": True, "instrument_override": "unknown",
    }

    cfg_stub = {
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "glacier", "flare_v1", "flare_v2"],
        "channel_scales": {"ranker": 1.0, "glacier": 1.0, "flare_v1": 1.0, "flare_v2": 1.0},
        "target_spectral_std": 1.0,
        "global_weights": {"ranker": 1.0, "glacier": 0.5, "flare_v1": 0.3, "flare_v2": 0.4},
        "global_renorm": 1.0,
        "regime_weights": {},
        "regime_renorm": {},
        "iceberg_backfill_into_glacier": False,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": "formate_equal",
        "flare_v2_adduct_weights": "formate_equal",
    }
    comb_p = tmp_path / "comb_mix.json"
    comb_sha = scv2.save_config(cfg_stub, comb_p)
    arr_mix = {
        "id": "v31_mixed_2slot",
        "with_s4": True,
        "iceberg_backfill": False,
        "combiner_path": str(comb_p.resolve()),
        "combiner_sha256": comb_sha,
        "ranker": {
            "preset": "fe", "combine_mode": "zscore_mean",
            "checkpoints": [{"tag": "rk31", "path": str(rk_v31_p.resolve()), "sha256": IV3.file_sha256(rk_v31_p), "preset": "fe"}],
        },
        "glacier": {},
        "flare": {
            "mode": "combined", "flare_mode": "combined",
            "strip_stereo": False, "instrument_override": None,
            "slots": {
                "flare_v1": {
                    "adduct_weights": "formate_equal", "scales": [1.0],
                    "ckpt_strip_stereo": False, "strip_stereo": False, "instrument_override": None,
                    "checkpoints": [{"tag": "flleg", "path": str(fl_leg_p.resolve()), "sha256": IV3.file_sha256(fl_leg_p)}],
                },
                "flare_v2": {
                    "adduct_weights": "formate_equal", "scales": [1.0],
                    "ckpt_strip_stereo": True, "strip_stereo": True, "instrument_override": None,
                    "checkpoints": [{"tag": "fl31", "path": str(fl_v31_p.resolve()), "sha256": IV3.file_sha256(fl_v31_p)}],
                },
            },
        },
        "iceberg": None,
    }
    sealed_mix = tmp_path / "dev_locked_v31_mix.json"
    DEV_V3.build_dev_locked_v3([arr_mix], sealed_mix, verify_files_on_disk=True)
    IV3.verify_dev_locked_v3(sealed_mix, verify_files_on_disk=True)

    # Reject invalid ckpt_strip_stereo=True with strip_stereo=False
    bad_override = json.loads(json.dumps(arr_mix))
    bad_override["flare"]["slots"]["flare_v2"]["strip_stereo"] = False
    with pytest.raises(ValueError, match="strip_stereo mismatch"):
        DEV_V3.build_dev_locked_v3([bad_override], tmp_path / "bad_ov.json", verify_files_on_disk=False)

    # Reject invalid mixed legacy slots (ckpt_strip_stereo=False with strip_stereo=True under global False)
    bad_leg_mix = json.loads(json.dumps(arr_mix))
    bad_leg_mix["flare"]["slots"]["flare_v2"]["ckpt_strip_stereo"] = False
    with pytest.raises(ValueError, match="strip_stereo mismatch"):
        DEV_V3.build_dev_locked_v3([bad_leg_mix], tmp_path / "bad_leg.json", verify_files_on_disk=False)

    # resolve_flare_slot_scores resolves BOTH slots from store_mix AND matches CPU fallback to < 1e-6!
    for sname in ("flare_v1", "flare_v2"):
        s_info = arr_mix["flare"]["slots"][sname]
        got_store = EXT_V3.resolve_flare_slot_scores(
            "v31_mixed_2slot", sname, s_info, arr_mix["flare"], "enveda_natural_products",
            row_mol, sl_all, cand_df["orig_row"].to_numpy(np.int64), cand_df["key"].to_numpy(),
            cand_df["smiles"].to_numpy(), spec_r, len(mols), store_mix, threads=1, processes=1, log_fn=lambda *a: None,
        )
        got_cpu = EXT_V3.resolve_flare_slot_scores(
            "v31_mixed_2slot", sname, s_info, arr_mix["flare"], "enveda_natural_products",
            row_mol, sl_all, cand_df["orig_row"].to_numpy(np.int64), cand_df["key"].to_numpy(),
            cand_df["smiles"].to_numpy(), spec_r, len(mols), None, threads=1, processes=1, log_fn=lambda *a: None,
        )
        assert np.all(np.isnan(got_store) == np.isnan(got_cpu))
        fin = np.isfinite(got_cpu)
        assert float(np.max(np.abs(got_store[fin] - got_cpu[fin]))) < 1e-6
    # Verify CPU fallback on flare_v2 (fl31 with global fl_ss=False) STILL gives exact 0.0 chiral-vs-achiral diff!
    v2_cpu = EXT_V3.resolve_flare_slot_scores(
        "v31_mixed_2slot", "flare_v2", arr_mix["flare"]["slots"]["flare_v2"], arr_mix["flare"],
        "enveda_natural_products", row_mol, sl_all, cand_df["orig_row"].to_numpy(np.int64),
        cand_df["key"].to_numpy(), cand_df["smiles"].to_numpy(), spec_r, len(mols),
        None, threads=1, processes=1, log_fn=lambda *a: None,
    )
    assert abs(float(v2_cpu[0] - v2_cpu[2])) == 0.0
    assert abs(float(v2_cpu[3] - v2_cpu[5])) == 0.0


def test_v31_reviewer_blockers_and_warnings_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression tests for Pre-Run Independent Reviewer blockers (#1, #2) & warnings (#3, #4, #5)."""
    cand_dev, spec_dev = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    ck_v31 = tmp_path / "fl_v31_stub.pt"
    ck_leg = tmp_path / "fl_leg_stub.pt"
    torch.save({"strip_stereo": True}, ck_v31)
    torch.save({"strip_stereo": False}, ck_leg)

    # --- Blocker 1: colab_infer_v3_dev --max-cu-budget in --plan & hard pre-allocation enforcement ---
    ap = COLAB_V3.build_arg_parser()
    args_ok = ap.parse_args([
        "--run-tag", "cu_ok", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl31={ck_v31}", "--plan",
    ])
    plan_ok = COLAB_V3.run_plan(args_ok)
    assert plan_ok["cu_budget"]["within_budget"] is True
    assert plan_ok["cu_budget"]["wall_timeout_s"] == 3600.0
    assert plan_ok["cu_budget"]["max_cu_budget"] == 15.0
    assert plan_ok["cu_budget"]["worst_case_cu_by_gpu"]["L4"] == 2.33
    assert plan_ok["cu_budget"]["worst_case_cu_by_gpu"]["A100"] == 12.0
    assert plan_ok["cu_budget"]["worst_case_cu"] == 12.0

    # Refuses worst-case CU > max_cu_budget (e.g. 4h on A100 fallback = 48 CU > 15 CU) BEFORE any Colab call
    args_over = ap.parse_args([
        "--run-tag", "cu_over", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl31={ck_v31}", "--wall-timeout", "14400", "--max-cu-budget", "15.0", "--confirm-gpu-spend",
    ])
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        COLAB_V3.run_colab_inference(args_over)

    # Refuses non-positive budget
    args_zero = ap.parse_args([
        "--run-tag", "cu_zero", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl31={ck_v31}", "--max-cu-budget", "0", "--confirm-gpu-spend",
    ])
    with pytest.raises(RuntimeError, match="--max-cu-budget must be > 0"):
        COLAB_V3.run_colab_inference(args_zero)

    # L4-only with 2h wall timeout (4.66 CU <= 5.0 CU) passes enforce_cu_budget cleanly
    args_l4_only = ap.parse_args([
        "--run-tag", "cu_l4", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl31={ck_v31}", "--gpu", "L4", "--fallback-gpu", "", "--wall-timeout", "7200", "--max-cu-budget", "5.0",
    ])
    chk_l4 = COLAB_V3.enforce_cu_budget(args_l4_only)
    assert chk_l4["within_budget"] is True and chk_l4["worst_case_cu"] == 4.66

    # --- Blocker 2: omitted top-level flare["strip_stereo"] MUST NOT bypass non-native slot strip_stereo=True ---
    locked_p, _, _ = _make_valid_dev_locked_v3(tmp_path, n_arr=1)
    base_doc = json.loads(locked_p.read_text())
    arr_omit_bad = json.loads(json.dumps(base_doc["arrangements"][0]))
    arr_omit_bad["flare"].pop("strip_stereo", None)
    arr_omit_bad["flare"]["slots"]["flare_v1"].pop("ckpt_strip_stereo", None)
    arr_omit_bad["flare"]["slots"]["flare_v1"]["strip_stereo"] = True
    with pytest.raises(ValueError, match="strip_stereo mismatch"):
        DEV_V3.build_dev_locked_v3([arr_omit_bad], tmp_path / "omit_bad_build.json", verify_files_on_disk=False)

    bad_omit_verify_p = tmp_path / "omit_bad_verify.json"
    bad_omit_verify_p.write_text(json.dumps({**base_doc, "arrangements": [arr_omit_bad]}))
    with pytest.raises(RuntimeError, match="arrangement strip_stereo"):
        IV3.verify_dev_locked_v3(bad_omit_verify_p, verify_files_on_disk=False)

    # Native ckpt_strip_stereo=True + strip_stereo=True with omitted top-level strip_stereo STILL passes!
    arr_omit_native = json.loads(json.dumps(base_doc["arrangements"][0]))
    arr_omit_native["flare"].pop("strip_stereo", None)
    arr_omit_native["flare"]["slots"]["flare_v1"]["ckpt_strip_stereo"] = True
    arr_omit_native["flare"]["slots"]["flare_v1"]["strip_stereo"] = True
    arr_omit_native["flare"]["slots"]["flare_v1"]["checkpoints"] = [
        {"tag": "fl31", "path": str(ck_v31.resolve()), "sha256": IV3.file_sha256(ck_v31)}
    ]
    ok_native_p = tmp_path / "omit_native_ok.json"
    DEV_V3.build_dev_locked_v3([arr_omit_native], ok_native_p, verify_files_on_disk=True)
    IV3.verify_dev_locked_v3(ok_native_p, verify_files_on_disk=True)

    # --- Warning 4: verify_dev_locked_v3 cross-checks .pt strip_stereo on disk + CPU fallback assertion ---
    # 4a. Claim ckpt_strip_stereo=True for a legacy strip_stereo=False .pt -> rejected on disk verify!
    arr_lie_true = json.loads(json.dumps(arr_omit_native))
    arr_lie_true["flare"]["slots"]["flare_v1"]["checkpoints"] = [
        {"tag": "fl_leg", "path": str(ck_leg.resolve()), "sha256": IV3.file_sha256(ck_leg)}
    ]
    with pytest.raises(RuntimeError, match="ckpt_strip_stereo=True != checkpoint"):
        DEV_V3.build_dev_locked_v3([arr_lie_true], tmp_path / "lie_true.json", verify_files_on_disk=True)

    # 4b. Claim strip_stereo=False (and omit ckpt_strip_stereo) for a v3.1 strip_stereo=True .pt -> rejected!
    arr_lie_false = json.loads(json.dumps(base_doc["arrangements"][0]))
    arr_lie_false["flare"]["strip_stereo"] = False
    arr_lie_false["flare"]["slots"]["flare_v1"]["strip_stereo"] = False
    arr_lie_false["flare"]["slots"]["flare_v1"].pop("ckpt_strip_stereo", None)
    arr_lie_false["flare"]["slots"]["flare_v1"]["checkpoints"] = [
        {"tag": "fl31", "path": str(ck_v31.resolve()), "sha256": IV3.file_sha256(ck_v31)}
    ]
    with pytest.raises(RuntimeError, match="effective strip_stereo=False != runtime checkpoint_or_override=True"):
        DEV_V3.build_dev_locked_v3([arr_lie_false], tmp_path / "lie_false.json", verify_files_on_disk=True)

    # 4c. resolve_flare_slot_scores CPU fallback rejects mismatched info["strip_stereo"]
    def _fake_ssm_wrong_ss(*_a, **_kw):
        return [{"flare_score": np.array([0.1, 0.2]), "flare_maxsim": np.array([0.1, 0.2]), "info": {"strip_stereo": False}}]

    monkeypatch.setattr(EXT_V3, "score_shortlist_multi", _fake_ssm_wrong_ss)
    slot_expect_true = {
        "adduct_weights": "formate_equal", "scales": [1.0],
        "ckpt_strip_stereo": True, "strip_stereo": True, "instrument_override": None,
        "checkpoints": [{"tag": "fl31", "path": str(ck_v31), "sha256": IV3.file_sha256(ck_v31)}],
    }
    fl_spec_gfalse = {"mode": "combined", "strip_stereo": False, "instrument_override": None, "slots": {"flare_v1": slot_expect_true}}
    with pytest.raises(RuntimeError, match="CPU fallback.*strip_stereo=False != locked slot strip_stereo=True"):
        EXT_V3.resolve_flare_slot_scores(
            "arr_fb_bad", "flare_v1", slot_expect_true, fl_spec_gfalse, "casmi2022_transfer",
            np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
            np.array(["CCO", "CCC"]), {}, 1, score_store=None, log_fn=lambda *a: None,
        )

    # --- Warning 3: ExternalScoreStore anchored unkinst_ suffix + fail-closed on missing metadata (cm is None) ---
    sdir_nometa = tmp_path / "fl_nometa"
    sdir_nometa.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["casmi2022_transfer", "casmi2022_transfer"],
            "molecule_id": ["C0", "C0"],
            "key": ["KA", "KB"],
            "orig_row": [10, 11],
            "flare_fl31_score_fe": [0.5, 0.2],
            "flare_fl31_unkinst_score_fe": [0.6, 0.3],
        }), preserve_index=False),
        sdir_nometa / "flare_v3_scores.parquet",
    )
    store_nometa = EXT_V3.ExternalScoreStore([sdir_nometa])
    assert store_nometa.get_flare_col_meta("casmi2022_transfer", "flare_fl31_score_fe") is None
    for fl_ss_v, fl_inst_v in ((True, None), (True, "unknown"), (False, None)):
        s_inf = {
            "adduct_weights": "formate_equal", "scales": [1.0],
            "strip_stereo": fl_ss_v, "instrument_override": fl_inst_v,
            "checkpoints": [{"tag": "fl31", "path": str(ck_v31), "sha256": IV3.file_sha256(ck_v31)}],
        }
        f_sp = {"mode": "combined", "strip_stereo": fl_ss_v, "instrument_override": fl_inst_v, "slots": {"flare_v1": s_inf}}
        with pytest.raises(RuntimeError, match="FLARE metadata missing"):
            EXT_V3.resolve_flare_slot_scores(
                "arr_nometa", "flare_v1", s_inf, f_sp, "casmi2022_transfer",
                np.array([0, 0]), np.array([0, 1]), np.array([10, 11]), np.array(["KA", "KB"]),
                np.array(["CCO", "CCC"]), {}, 1, store_nometa, log_fn=lambda *a: None,
            )

    # Anchored unkinst_ suffix when checkpoint tag ITSELF contains "_unkinst_"
    sdir_tag = tmp_path / "fl_unkinst_tag_dir"
    sdir_tag.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["casmi2022_transfer"], "molecule_id": ["C0"], "key": ["KA"], "orig_row": [10],
            "flare_fl3_unkinst_tag_score_fe": [0.4],
            "flare_fl3_unkinst_tag_unkinst_score_fe": [0.7],
        }), preserve_index=False),
        sdir_tag / "flare_v3_scores.parquet",
    )
    (sdir_tag / "inference_summary.json").write_text(json.dumps({
        "outputs": {
            "flare": {
                "strip_stereo": False,
                "instrument_override": None,
                "checkpoints": {"fl3_unkinst_tag": {"strip_stereo": True}},
            }
        }
    }))
    store_tag = EXT_V3.ExternalScoreStore([sdir_tag])
    assert store_tag.get_flare_col_meta("casmi2022_transfer", "flare_fl3_unkinst_tag_score_fe") == {
        "strip_stereo": True, "instrument_override": None,
    }
    assert store_tag.get_flare_col_meta("casmi2022_transfer", "flare_fl3_unkinst_tag_unkinst_score_fe") == {
        "strip_stereo": True, "instrument_override": "unknown",
    }

    # --- Warning 5: unconditional Colab stop in finally: when allocate_session raises ---
    import colab_ops

    stop_calls: list[tuple] = []
    status_calls: list[dict] = []
    monkeypatch.setattr(COLAB_V3, "COLAB_DIR", tmp_path / "colab_teardown")
    monkeypatch.setattr(colab_ops, "check_status", lambda **kw: status_calls.append(kw))

    def _boom_alloc(*_a, **_kw):
        raise RuntimeError("simulated_allocate_failure")

    monkeypatch.setattr(colab_ops, "allocate_session", _boom_alloc)
    monkeypatch.setattr(colab_ops, "run_colab", lambda *a, **kw: stop_calls.append(a))

    args_boom = ap.parse_args([
        "--run-tag", "boom_td", "--session", "sess-boom-td",
        "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--flare", f"fl31={ck_v31}", "--out-dir", str(tmp_path / "out_boom"),
        "--confirm-gpu-spend", "--max-cu-budget", "15.0",
    ])
    with pytest.raises(RuntimeError, match="simulated_allocate_failure"):
        COLAB_V3.run_colab_inference(args_boom)
    assert any(c[:3] == ("stop", "-s", "sess-boom-td") for c in stop_calls), f"Expected stop call, got {stop_calls}"
    assert len(status_calls) >= 2


@pytest.mark.slow
def test_v31_targeted_instrument_overrides_multi_pass_parity_and_locks(tmp_path: Path) -> None:
    """Verify multi-override (`timsTOF->QTOF`, `timsTOF->unknown`) single-pass Ranker & FLARE inference,
    exact `< 1e-6` production parity, `fit_eval_v3_dev` discovery/config builders, `dev_locked_v3` sealing,
    `ExternalScoreStore` fail-closed lookup + CPU fallback, and `colab_infer_v3_dev --plan` forwarding."""
    from pipeline.flare.scorer import score_shortlist_multi

    rk_v31_p = _make_tiny_ranker_v3_ckpt(tmp_path / "rk_v31_ov.pt", seed=81, strip_stereo=True, instrument_vocab_size=8)
    # Give instrument embeddings non-zero distinct weights so timsTOF vs QTOF vs unknown produce strong distinct scores
    rk_payload = torch.load(rk_v31_p, map_location="cpu", weights_only=True)
    torch.manual_seed(801)
    rk_payload["state_dict"]["spectrum_encoder.tokens.instrument.weight"].normal_(0.0, 0.3)
    torch.save(rk_payload, rk_v31_p)

    fl_v31_p = _make_tiny_flare_ckpt(
        tmp_path / "fl_v31_ov.pt", condition_molecule=True, seed=82, strip_stereo=True, instrument_vocab_size=8,
    )
    fl_payload = torch.load(fl_v31_p, map_location="cpu", weights_only=True)
    torch.manual_seed(802)
    fl_payload["state_dict"]["spec_encoder.tokens.instrument.weight"].normal_(0.0, 0.3)
    torch.save(fl_payload, fl_v31_p)

    fl_leg_p = _make_tiny_flare_ckpt(
        tmp_path / "fl_leg_ov.pt", condition_molecule=False, seed=83, strip_stereo=False, instrument_vocab_size=7,
    )

    cand_df = pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "M0", "key": "K0", "orig_row": 1, "smiles": REAL_SMILES[0], "in_shortlist": True},
        {"dataset": "enveda_natural_products", "molecule_id": "M0", "key": "K1", "orig_row": 2, "smiles": REAL_SMILES[1], "in_shortlist": True},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K2", "orig_row": 3, "smiles": REAL_SMILES[2], "in_shortlist": True},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K3", "orig_row": 4, "smiles": REAL_SMILES[3], "in_shortlist": True},
    ])
    row_mol = np.array([0, 0, 1, 1], dtype=np.int64)
    # M0 has timsTOF spectrum (remapped by timsTOF->QTOF / timsTOF->unknown); M1 has Orbitrap spectrum (untouched!)
    spec_mzs = [np.array([60.02, 75.04, 91.05]), np.array([91.05, 119.08, 136.11])]
    spec_its = [np.array([0.4, 1.0, 0.5]), np.array([0.8, 1.0, 0.4])]
    spec_r = {
        "mol": np.array([0, 1], dtype=np.int64),
        "off": np.array([0, 3, 6], dtype=np.int64),
        "mz": np.concatenate(spec_mzs),
        "it": np.concatenate(spec_its),
        "precursor": np.array([180.08, 195.09], dtype=np.float64),
        "adduct": ["[M+H]+", "[M+H]+"],
        "instrument": ["timsTOF", "Orbitrap"],
        "energies": [[20.0], [30.0]],
    }

    out_dir = tmp_path / "scores_multi_ov"
    out_dir.mkdir()

    # 1. Single-pass multi-override infer_rankers parity vs production contrastive.cosines_of_several
    rk_pq, rk_sum = IV3.infer_rankers(
        cand_df, row_mol, 2, spec_r, {"r31A": rk_v31_p}, out_dir,
        device_str="cpu", workers=1, threads=1,
        also_inst_overrides="timsTOF->QTOF,timsTOF->unknown",
    )
    rk_df = pq.read_table(rk_pq).to_pandas()
    assert rk_sum["also_inst_overrides"] == ["timsTOF->QTOF", "timsTOF->unknown"]
    assert rk_sum["column_metadata"]["cos_r31A_fe"]["instrument_override"] is None
    assert rk_sum["column_metadata"]["cos_r31A_inst_t2q_fe"]["instrument_override"] == "timsTOF->QTOF"
    assert rk_sum["column_metadata"]["cos_r31A_inst_t2u_fe"]["instrument_override"] == "timsTOF->unknown"

    uniq_smis = sorted(set(cand_df["smiles"].tolist()))
    s2i = {s: i for i, s in enumerate(uniq_smis)}
    kc = np.array([s2i[s] for s in cand_df["smiles"].tolist()], dtype=np.int64)
    prod_r = [contrastive.Ranker(rk_v31_p, device="cpu", threads=1, log=lambda *a: None)]
    for ov, col_inf in ((None, ""), ("timsTOF->QTOF", "inst_t2q_"), ("timsTOF->unknown", "inst_t2u_")):
        ref_r = contrastive.cosines_of_several(
            prod_r, row_mol, kc, lambda codes: [uniq_smis[int(c)] for c in codes],
            spec_r, 2, weights="formate_equal", processes=1, log=lambda *a: None, instrument_override=ov,
        )[0]["cosine"]
        got_r = rk_df[f"cos_r31A_{col_inf}fe"].to_numpy(np.float64)
        assert float(np.max(np.abs(got_r - ref_r))) < 1e-6
    # Orbitrap M1 rows (2, 3) untouched across native vs timsTOF->QTOF vs timsTOF->unknown; timsTOF M0 rows (0, 1) shift!
    assert np.allclose(rk_df["cos_r31A_fe"].to_numpy()[2:], rk_df["cos_r31A_inst_t2q_fe"].to_numpy()[2:], atol=1e-12)
    assert np.allclose(rk_df["cos_r31A_fe"].to_numpy()[2:], rk_df["cos_r31A_inst_t2u_fe"].to_numpy()[2:], atol=1e-12)
    assert float(np.max(np.abs(rk_df["cos_r31A_fe"].to_numpy()[:2] - rk_df["cos_r31A_inst_t2q_fe"].to_numpy()[:2]))) > 1e-5

    # 2. Single-pass multi-override infer_flares parity vs production score_shortlist_multi
    fl_pq, fl_sum = IV3.infer_flares(
        cand_df, row_mol, 2, spec_r, {"fl31A": fl_v31_p, "flleg": fl_leg_p}, out_dir,
        device=torch.device("cpu"), strip_stereo=False,
        also_inst_overrides="timsTOF->QTOF,timsTOF->unknown", workers=1,
    )
    fl_df = pq.read_table(fl_pq).to_pandas()
    assert fl_sum["also_inst_overrides"] == ["timsTOF->QTOF", "timsTOF->unknown"]
    assert fl_sum["column_metadata"]["flare_fl31A_inst_t2q_score_fe"] == {
        "tag": "fl31A", "strip_stereo": True, "instrument_override": "timsTOF->QTOF",
    }
    assert fl_sum["column_metadata"]["flare_flleg_inst_t2q_score_fe"] == {
        "tag": "flleg", "strip_stereo": False, "instrument_override": "timsTOF->QTOF",
    }
    sl_all = np.arange(4, dtype=np.int64)
    for ov, col_inf in ((None, ""), ("timsTOF->QTOF", "inst_t2q_"), ("timsTOF->unknown", "inst_t2u_")):
        ref_fl = score_shortlist_multi(
            [fl_v31_p], row_mol, sl_all, cand_df["smiles"].tolist(), spec_r, 2,
            adduct_weights_tables=["formate_equal"], strip_stereo=False, instrument_override=ov,
            device="cpu", threads=1, processes=1, log=lambda *a: None,
        )[0]["flare_score"]
        got_fl = fl_df[f"flare_fl31A_{col_inf}score_fe"].to_numpy(np.float64)
        assert float(np.max(np.abs(got_fl - ref_fl))) < 1e-6
    # Orbitrap M1 rows untouched; timsTOF M0 rows shift!
    assert np.allclose(fl_df["flare_fl31A_score_fe"].to_numpy()[2:], fl_df["flare_fl31A_inst_t2q_score_fe"].to_numpy()[2:], atol=1e-6)
    assert float(np.max(np.abs(fl_df["flare_fl31A_score_fe"].to_numpy()[:2] - fl_df["flare_fl31A_inst_t2q_score_fe"].to_numpy()[:2]))) > 1e-5

    # 3. fit_eval_v3_dev tag discovery + build_ranker_configs_dev + build_flare_configs_dev (with v2_inst_invariant=True)
    rng = np.random.default_rng(8088)
    n_r = 40
    mol_all = np.repeat(np.arange(8, dtype=np.int64), 5)
    sl_m = np.ones(n_r, dtype=bool)
    is_d = np.ones(8, dtype=bool)
    v3_rk_syn: dict[str, np.ndarray] = {}
    for t in ("r31A", "r31B"):
        for inf in ("", "inst_t2q_", "inst_t2u_"):
            for pr in ("fe", "ma"):
                v3_rk_syn[f"cos_{t}_{inf}{pr}"] = rng.normal(0.0, 1.0, n_r)
    base_rk = {
        k: rng.normal(0.0, 1.0, n_r)
        for k in ("cos_ens4_zscore_mean", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
    }
    rk_arrs, rk_specs = DEV_V3.build_ranker_configs_dev(
        ["r31A", "r31B"], v3_rk_syn, base_rk,
        {"r31A": {"calibration_within_mol_std": 0.05}, "r31B": {"calibration_within_mol_std": 0.05}},
        mol_all, 8, is_d,
    )
    assert rk_specs["r3_pure_fe_inst_t2q__zscore_mean"]["instrument_override"] == "timsTOF->QTOF"
    assert rk_specs["r3_v2AB_fe_inst_t2q__zscore_mean"]["instrument_override"] == "timsTOF->QTOF"
    assert rk_specs["r3_ens4_fe_inst_t2q__zscore_mean"]["instrument_override"] == "timsTOF->QTOF"
    assert rk_specs["r3_ens4_fe_inst_t2u__zscore_mean"]["instrument_override"] == "timsTOF->unknown"
    assert rk_specs["r3_ens4_fe__zscore_mean"]["instrument_override"] is None
    assert len(rk_specs["r3_ens4_fe_inst_t2q__zscore_mean"]["tags"]) == 6

    v3_fl_syn = {
        f"flare_{t}_{inf}{cm}_{pr}": rng.normal(0.0, 1.0, n_r)
        for t in ("fl31A", "fl31B", "fl2_ss")
        for inf in ("", "inst_t2q_", "inst_t2u_")
        for cm in ("score", "maxsim")
        for pr in ("fe", "ma")
    }
    fl_reg = {
        "fl31A": {"strip_stereo": True, "ckpt_strip_stereo": True, "instrument_override": None},
        "fl31B": {"strip_stereo": True, "ckpt_strip_stereo": True, "instrument_override": None},
        "fl2_ss": {"strip_stereo": True, "ckpt_strip_stereo": False, "instrument_override": None},
    }
    base_fl = {f"flare_v2_{cm}_{pr}": rng.normal(0.0, 1.0, n_r) for cm in ("score", "maxsim") for pr in ("fe", "ma")}
    wd_fl = {"flare_v1": rng.normal(0.0, 1.0, n_r), "flare_v2": rng.normal(0.0, 1.0, n_r)}
    fl_cfgs = DEV_V3.build_flare_configs_dev(
        ["fl31A", "fl31B", "fl2_ss"], v3_fl_syn, base_fl, fl_reg, wd_fl, sl_m, mol_all, 8, is_d,
        v2_inst_invariant=True,
    )
    assert fl_cfgs["fl3_fl31A_plus_v2_combined_fe_inst_t2q"]["deployable"] is True
    assert fl_cfgs["fl3_fl31A_plus_v2_combined_fe_inst_t2q"]["instrument_override"] == "timsTOF->QTOF"
    assert fl_cfgs["fl3_fl31A_plus_v2_combined_fe_inst_t2q"]["strip_stereo"] is False
    assert fl_cfgs["fl3_2slot_fl31A__fl31B_combined_fe_inst_t2q"]["deployable"] is True
    assert fl_cfgs["fl3_2slot_fl31A__fl2_ss_combined_fe_inst_t2q"]["deployable"] is True
    assert fl_cfgs["fl3_2slot_fl31A__fl2_ss_combined_fe_inst_t2q"]["strip_stereo"] is True

    # 4. dev_locked_v3 + ExternalScoreStore + resolve_flare_slot_scores + _resolve_arrangement_ranker_full + fail-closed guards
    (out_dir / "inference_summary.json").write_text(json.dumps({
        "datasets": ["enveda_natural_products"],
        "ranker_instrument_override": None,
        "ranker_also_inst_overrides": ["timsTOF->QTOF", "timsTOF->unknown"],
        "flare_strip_stereo": False,
        "flare_instrument_override": None,
        "flare_also_inst_overrides": ["timsTOF->QTOF", "timsTOF->unknown"],
        "outputs": {"ranker": rk_sum, "flare": fl_sum},
    }))
    store = EXT_V3.ExternalScoreStore([out_dir])
    assert store.get_ranker_col_meta("enveda_natural_products", "cos_r31A_fe") == {"instrument_override": None}
    assert store.get_ranker_col_meta("enveda_natural_products", "cos_r31A_inst_t2q_fe") == {"instrument_override": "timsTOF->QTOF"}
    assert store.get_flare_col_meta("enveda_natural_products", "flare_fl31A_inst_t2q_score_fe") == {
        "strip_stereo": True, "instrument_override": "timsTOF->QTOF",
    }

    comb_p = tmp_path / "comb_ov.json"
    comb_sha = scv2.save_config({
        "format_version": scv2.FORMAT_VERSION, "family": "linear_vp",
        "channels": ["ranker", "glacier", "flare_v1", "flare_v2"],
        "channel_scales": {"ranker": 1.0, "glacier": 1.0, "flare_v1": 1.0, "flare_v2": 1.0},
        "target_spectral_std": 1.0,
        "global_weights": {"ranker": 1.0, "glacier": 0.5, "flare_v1": 0.3, "flare_v2": 0.4},
        "global_renorm": 1.0, "regime_weights": {}, "regime_renorm": {},
        "iceberg_backfill_into_glacier": False,
        "flare_mode": "combined", "flare_v1_adduct_weights": "formate_equal", "flare_v2_adduct_weights": "formate_equal",
    }, comb_p)
    arr_ov = {
        "id": "v31_t2q_locked", "with_s4": True, "iceberg_backfill": False,
        "combiner_path": str(comb_p.resolve()), "combiner_sha256": comb_sha,
        "ranker": {
            "preset": "fe", "combine_mode": "zscore_mean", "instrument_override": "timsTOF->QTOF",
            "checkpoints": [{
                "tag": "r31A", "path": str(rk_v31_p.resolve()), "sha256": IV3.file_sha256(rk_v31_p),
                "preset": "fe", "instrument_override": "timsTOF->QTOF",
            }],
        },
        "glacier": {},
        "flare": {
            "mode": "combined", "flare_mode": "combined",
            "strip_stereo": False, "instrument_override": "timsTOF->QTOF",
            "slots": {
                "flare_v1": {
                    "adduct_weights": "formate_equal", "scales": [1.0],
                    "ckpt_strip_stereo": False, "strip_stereo": False, "instrument_override": "timsTOF->QTOF",
                    "checkpoints": [{"tag": "flleg", "path": str(fl_leg_p.resolve()), "sha256": IV3.file_sha256(fl_leg_p)}],
                },
                "flare_v2": {
                    "adduct_weights": "formate_equal", "scales": [1.0],
                    "ckpt_strip_stereo": True, "strip_stereo": True, "instrument_override": "timsTOF->QTOF",
                    "checkpoints": [{"tag": "fl31A", "path": str(fl_v31_p.resolve()), "sha256": IV3.file_sha256(fl_v31_p)}],
                },
            },
        },
        "iceberg": None,
    }
    sealed_ov = tmp_path / "dev_locked_t2q.json"
    DEV_V3.build_dev_locked_v3([arr_ov], sealed_ov, verify_files_on_disk=True)
    IV3.verify_dev_locked_v3(sealed_ov, verify_files_on_disk=True)

    # Reject invalid / mixed ranker instrument_override in build_dev_locked_v3 & verify_dev_locked_v3
    bad_rk_mix = json.loads(json.dumps(arr_ov))
    bad_rk_mix["ranker"]["checkpoints"][0]["instrument_override"] = "timsTOF->unknown"
    with pytest.raises(ValueError, match="mixes ranker instrument_override"):
        DEV_V3.build_dev_locked_v3([bad_rk_mix], tmp_path / "bad_rk_ov.json", verify_files_on_disk=False)

    # Resolve FLARE timsTOF->QTOF slot from store AND verify < 1e-6 parity with CPU fallback!
    fl_store_v = EXT_V3.resolve_flare_slot_scores(
        "v31_t2q_locked", "flare_v2", arr_ov["flare"]["slots"]["flare_v2"], arr_ov["flare"],
        "enveda_natural_products", row_mol, sl_all, cand_df["orig_row"].to_numpy(np.int64),
        cand_df["key"].to_numpy(), cand_df["smiles"].to_numpy(), spec_r, 2, store,
        threads=1, processes=1, log_fn=lambda *a: None,
    )
    fl_cpu_v = EXT_V3.resolve_flare_slot_scores(
        "v31_t2q_locked", "flare_v2", arr_ov["flare"]["slots"]["flare_v2"], arr_ov["flare"],
        "enveda_natural_products", row_mol, sl_all, cand_df["orig_row"].to_numpy(np.int64),
        cand_df["key"].to_numpy(), cand_df["smiles"].to_numpy(), spec_r, 2, None,
        threads=1, processes=1, log_fn=lambda *a: None,
    )
    assert float(np.max(np.abs(fl_store_v - fl_cpu_v))) < 1e-6

    # Resolve Ranker timsTOF->QTOF from store, AND reject missing metadata on metadata-less store!
    fds_stub = {
        "ds": "enveda_natural_products", "rows": cand_df["orig_row"].to_numpy(np.int64),
        "keys_np": cand_df["key"].to_numpy(), "mol": row_mol, "n_mol": 2, "legacy_cos": {},
    }
    rk_got, _ = EXT_V3._resolve_arrangement_ranker_full(arr_ov, fds_stub, store)
    assert np.allclose(rk_got, rk_df["cos_r31A_inst_t2q_fe"].to_numpy(np.float64), atol=1e-12)

    nometa_dir = tmp_path / "rk_nometa"
    nometa_dir.mkdir()
    pq.write_table(pq.read_table(rk_pq), nometa_dir / "ranker_v3_scores.parquet")
    store_rk_nometa = EXT_V3.ExternalScoreStore([nometa_dir])
    with pytest.raises(RuntimeError, match="Ranker metadata missing"):
        EXT_V3._resolve_arrangement_ranker_full(arr_ov, fds_stub, store_rk_nometa)

    # 5. colab_infer_v3_dev --plan forwards --ranker-also-inst-overrides & --flare-also-inst-overrides
    cand_dev, spec_dev = _write_synthetic_bundle(tmp_path, "enveda_natural_products")
    ap = COLAB_V3.build_arg_parser()
    args_ov = ap.parse_args([
        "--run-tag", "v31_multi_ov", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--ranker", f"r31A={rk_v31_p}", "--flare", f"fl31A={fl_v31_p}",
        "--ranker-instrument-override", "timsTOF->QTOF",
        "--ranker-also-inst-overrides", "timsTOF->unknown",
        "--flare-also-inst-overrides", "timsTOF->QTOF,timsTOF->unknown",
        "--plan",
    ])
    plan_ov = COLAB_V3.run_plan(args_ov)
    assert plan_ov["ranker_instrument_override"] == "timsTOF->QTOF"
    assert plan_ov["ranker_also_inst_overrides"] == ["timsTOF->unknown"]
    assert plan_ov["flare_also_inst_overrides"] == ["timsTOF->QTOF", "timsTOF->unknown"]
    assert "--ranker-instrument-override" in plan_ov["remote_cmd"]
    assert "--ranker-also-inst-overrides" in plan_ov["remote_cmd"]
    assert "--flare-also-inst-overrides" in plan_ov["remote_cmd"]

    # 6. W1, W2, W4 regression checks:
    # W1: shared live_cpu_cache across 2 distinct datasets with different row counts MUST NOT collide on shape!
    ds1_dir, ds2_dir = tmp_path / "ds1_cands", tmp_path / "ds2_cands"
    ds1_dir.mkdir()
    ds2_dir.mkdir()
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"smiles": [REAL_SMILES[0], REAL_SMILES[1]]}), preserve_index=False), ds1_dir / "candidates.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"smiles": [REAL_SMILES[0], REAL_SMILES[1], REAL_SMILES[2]]}), preserve_index=False), ds2_dir / "candidates.parquet")

    def _write_stage_spec_pq(p: Path, mol_ids: list[str], insts: list[str]) -> None:
        pq.write_table(
            pa.Table.from_pandas(
                pd.DataFrame({
                    "molecule_id": mol_ids,
                    "adduct": ["[M+H]+"] * len(mol_ids),
                    "precursor_mz": [180.08] * len(mol_ids),
                    "ms2_mzs": [[60.02, 91.05]] * len(mol_ids),
                    "ms2_normalized_intensities": [[0.5, 1.0]] * len(mol_ids),
                    "instrument_type": insts,
                    "collision_energy_ev": [[20.0]] * len(mol_ids),
                }),
                preserve_index=False,
            ),
            p,
        )

    sp1_p, sp2_p = tmp_path / "sp1.parquet", tmp_path / "sp2.parquet"
    _write_stage_spec_pq(sp1_p, ["M0"], ["timsTOF"])
    _write_stage_spec_pq(sp2_p, ["M0", "M1"], ["timsTOF", "Orbitrap"])
    shared_cpu_cache: dict = {}
    fds_ds1 = {
        "ds": "casmi2022_transfer", "cand_dir": ds1_dir, "spec_path": sp1_p, "mols": ["M0"],
        "rows": np.array([0, 1], dtype=np.int64), "keys_np": np.array(["K0", "K1"]),
        "mol": np.array([0, 0], dtype=np.int64), "n_mol": 1, "legacy_cos": {},
    }
    fds_ds2 = {
        "ds": "casmi2017", "cand_dir": ds2_dir, "spec_path": sp2_p, "mols": ["M0", "M1"],
        "rows": np.array([0, 1, 2], dtype=np.int64), "keys_np": np.array(["K0", "K1", "K2"]),
        "mol": np.array([0, 0, 1], dtype=np.int64), "n_mol": 2, "legacy_cos": {},
    }
    cos_ds1, _ = EXT_V3._resolve_arrangement_ranker_full(arr_ov, fds_ds1, None, live_cpu_cache=shared_cpu_cache, processes=1, threads=1)
    cos_ds2, _ = EXT_V3._resolve_arrangement_ranker_full(arr_ov, fds_ds2, None, live_cpu_cache=shared_cpu_cache, processes=1, threads=1)
    assert cos_ds1.shape == (2,) and cos_ds2.shape == (3,)
    assert ("casmi2022_transfer", str(rk_v31_p.resolve()), "fe", "timsTOF->QTOF") in shared_cpu_cache
    assert ("casmi2017", str(rk_v31_p.resolve()), "fe", "timsTOF->QTOF") in shared_cpu_cache

    # W2: invalid --ranker-also-inst-overrides fails fast inside validate_launch_inputs BEFORE allocate_session!
    args_bad_ov = ap.parse_args([
        "--run-tag", "bad_also_ov", "--candidates", str(cand_dev), "--spectra", str(spec_dev),
        "--ranker", f"r31A={rk_v31_p}",
        "--ranker-also-inst-overrides", "timsTOF->QTOF,not_a_valid_override",
        "--confirm-gpu-spend",
    ])
    with pytest.raises(ValueError, match="instrument_override"):
        COLAB_V3.run_colab_inference(args_bad_ov)

    # W4: contrastive.cosines refuses query_vectors + instrument_override; _discover_tags strips _inst_{t2q,t2u}_
    with pytest.raises(ValueError, match="cannot be combined with precomputed query_vectors"):
        contrastive.cosines(
            prod_r[0], row_mol, kc, lambda codes: [uniq_smis[int(c)] for c in codes],
            spec_r, 2, query_vectors=np.zeros((2, 48), dtype=np.float32),
            instrument_override="timsTOF->QTOF", processes=1, log=lambda *a: None,
        )

    import re as _re
    from pipeline.isomer_rank.featurise import INSTRUMENT_OVERRIDE_SLUGS as _SLUGS
    _sp = "|".join(_re.escape(s) for s in _SLUGS.values())
    assert DEV_V3._discover_tags(
        {"cos_r31A_fe": np.zeros(1), "cos_r31A_inst_t2q_fe": np.zeros(1), "cos_r31A_inst_t2u_ma": np.zeros(1), "cos_r31B_inst_t2q_fe": np.zeros(1)},
        rf"^cos_(.+?)(?:_inst_(?:{_sp}))?_(?:fe|ma|legacy)$",
    ) == ["r31A", "r31B"]
    assert DEV_V3._discover_tags(
        {"flare_fl31A_score_fe": np.zeros(1), "flare_fl31A_inst_t2q_score_fe": np.zeros(1), "flare_fl31A_inst_t2u_maxsim_ma": np.zeros(1), "flare_fl31B_unkinst_score_fe": np.zeros(1)},
        rf"^flare_(.+?)(?:_unkinst|_inst_(?:{_sp}))?_(?:score|maxsim)_(?:fe|ma)$",
    ) == ["fl31A", "fl31B"]


def test_pre_external_schema_hardening_b1_b2_b3_and_w_new_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed pre-external lock hardening for B1 (combine_mode), B2 (glacier tags), B3 (iceberg spec), and W-new-3."""
    locked_p, comb_paths, ckpts = _make_valid_dev_locked_v3(tmp_path, n_arr=1)
    doc = json.loads(locked_p.read_text())

    # --- B1: ranker.combine_mode required whenever rk_ckpts is non-empty ---
    for label, rk_patch in (
        ("missing", lambda rk: rk.pop("combine_mode", None)),
        ("typo_combine", lambda rk: (rk.pop("combine_mode", None), rk.__setitem__("combine", "zscore_mean"))),
        ("invalid_val", lambda rk: rk.__setitem__("combine_mode", "weighted_mean")),
    ):
        bad_doc = json.loads(json.dumps(doc))
        rk_patch(bad_doc["arrangements"][0]["ranker"])
        bad_p = tmp_path / f"bad_b1_{label}.json"
        bad_p.write_text(json.dumps(bad_doc))
        with pytest.raises(RuntimeError, match="combine_mode"):
            IV3.verify_dev_locked_v3(bad_p, verify_files_on_disk=True)
        out_b = tmp_path / f"bad_b1_build_{label}.json"
        with pytest.raises(ValueError, match="combine_mode"):
            DEV_V3.build_dev_locked_v3(bad_doc["arrangements"], out_b, verify_files_on_disk=False)
        assert not out_b.exists()

    for valid_cm in ("mean", "zscore_mean", "calibrated_mean"):
        ok_doc = json.loads(json.dumps(doc))
        ok_doc["arrangements"][0]["ranker"]["combine_mode"] = valid_cm
        ok_p = tmp_path / f"ok_b1_{valid_cm}.json"
        DEV_V3.build_dev_locked_v3(ok_doc["arrangements"], ok_p, verify_files_on_disk=True)
        IV3.verify_dev_locked_v3(ok_p, verify_files_on_disk=True)

    # --- B2: glacier.pos_tag / glacier.neg_tag required as non-empty strings when checkpoints are set ---
    for tag_key in ("pos_tag", "neg_tag"):
        for bad_val_label, bad_val in (("missing", None), ("blank", "   "), ("non_str", 42)):
            bad_doc = json.loads(json.dumps(doc))
            if bad_val is None:
                bad_doc["arrangements"][0]["glacier"].pop(tag_key, None)
            else:
                bad_doc["arrangements"][0]["glacier"][tag_key] = bad_val
            bad_p = tmp_path / f"bad_b2_{tag_key}_{bad_val_label}.json"
            bad_p.write_text(json.dumps(bad_doc))
            with pytest.raises(RuntimeError, match=tag_key):
                IV3.verify_dev_locked_v3(bad_p, verify_files_on_disk=True)
            out_b = tmp_path / f"bad_b2_build_{tag_key}_{bad_val_label}.json"
            with pytest.raises(ValueError, match=tag_key):
                DEV_V3.build_dev_locked_v3(bad_doc["arrangements"], out_b, verify_files_on_disk=False)
            assert not out_b.exists()

    # --- B3: iceberg_backfill=True or combiner iceberg_backfill_into_glacier=True requires complete iceberg spec ---
    ck_ice = tmp_path / "iceberg_stub.pt"
    torch.save({"stub": "iceberg"}, ck_ice)
    ice_sha = IV3.file_sha256(ck_ice)
    full_ice_spec = {
        "mode": "backfill",
        "checkpoint": str(ck_ice.resolve()),
        "sha256": ice_sha,
        **DEV_V3.ICEBERG_LOCKED_SETTINGS,
    }

    comb_cfg_orig, _ = scv2.load_config(comb_paths[0])
    comb_ice_cfg = scv2.validate_config(dict(comb_cfg_orig, iceberg_backfill_into_glacier=True))
    comb_ice_p = tmp_path / "combiner_ice_true.json"
    comb_ice_sha = scv2.save_config(comb_ice_cfg, comb_ice_p)

    arr_ice_base = json.loads(json.dumps(doc["arrangements"][0]))
    arr_ice_base["id"] = "arr_ice_on"
    arr_ice_base["iceberg_backfill"] = True
    arr_ice_base["combiner_path"] = str(comb_ice_p.resolve())
    arr_ice_base["combiner_sha256"] = comb_ice_sha
    arr_ice_base["iceberg"] = dict(full_ice_spec)

    # 3a. Valid complete iceberg spec seals, registers in locked_checkpoint_sha256s, and verifies on disk
    sealed_ice_p = tmp_path / "dev_locked_ice_ok.json"
    sealed_ice = DEV_V3.build_dev_locked_v3([arr_ice_base], sealed_ice_p, verify_files_on_disk=True)
    assert sealed_ice["locked_checkpoint_sha256s"][str(ck_ice.resolve())] == ice_sha
    IV3.verify_dev_locked_v3(sealed_ice_p, verify_files_on_disk=True)

    # 3b. Missing / empty / incomplete iceberg spec fails closed with RuntimeError in build, verify, AND external eval
    bad_ice_specs: list[tuple[str, object]] = [
        ("none", None),
        ("empty_dict", {}),
        ("no_ckpt", {k: v for k, v in full_ice_spec.items() if k != "checkpoint"}),
        ("bad_sha", dict(full_ice_spec, sha256="deadbeef")),
        ("missing_setting", {k: v for k, v in full_ice_spec.items() if k != "iceberg_instrument"}),
    ]
    dummy_spec_p = tmp_path / "dummy_spec.parquet"
    for label, bad_spec in bad_ice_specs:
        bad_arr = json.loads(json.dumps(arr_ice_base))
        bad_arr["iceberg"] = bad_spec
        out_b = tmp_path / f"bad_b3_build_{label}.json"
        with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
            DEV_V3.build_dev_locked_v3([bad_arr], out_b, verify_files_on_disk=False)
        assert not out_b.exists()

        bad_doc = json.loads(json.dumps(sealed_ice))
        bad_doc["arrangements"][0]["iceberg"] = bad_spec
        bad_v = tmp_path / f"bad_b3_verify_{label}.json"
        bad_v.write_text(json.dumps(bad_doc))
        with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
            IV3.verify_dev_locked_v3(bad_v, verify_files_on_disk=False)
        with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
            IV3.verify_dev_locked_v3(bad_v, verify_files_on_disk=True)

        with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
            EXT_V3._resolve_arrangement_iceberg_backfill(
                bad_arr, comb_ice_cfg, dummy_spec_p, ["M0"],
                np.array([0, 0], dtype=np.int64), np.array([0, 1], dtype=np.int64),
                np.array(["CCO", "CCC"]), np.array([0.1, np.nan]), 2,
            )

    # 3c. Omitting arr["iceberg_backfill"] when loaded combiner JSON has iceberg_backfill_into_glacier=True still fails closed
    arr_omit_bf = json.loads(json.dumps(arr_ice_base))
    arr_omit_bf.pop("iceberg_backfill", None)
    arr_omit_bf["iceberg"] = None
    with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
        DEV_V3.build_dev_locked_v3([arr_omit_bf], tmp_path / "bad_b3_omit_build.json", verify_files_on_disk=True)
    bad_omit_doc = json.loads(json.dumps(sealed_ice))
    bad_omit_doc["arrangements"][0].pop("iceberg_backfill", None)
    bad_omit_doc["arrangements"][0]["iceberg"] = None
    bad_omit_p = tmp_path / "bad_b3_omit_verify.json"
    bad_omit_p.write_text(json.dumps(bad_omit_doc))
    with pytest.raises(RuntimeError, match="STRICT DEPLOYABILITY LOCK"):
        IV3.verify_dev_locked_v3(bad_omit_p, verify_files_on_disk=True)

    # 3d. Iceberg checkpoint omitted from locked_checkpoint_sha256s fails closed even with verify_files_on_disk=False
    bad_unreg_doc = json.loads(json.dumps(sealed_ice))
    bad_unreg_doc["locked_checkpoint_sha256s"].pop(str(ck_ice.resolve()))
    bad_unreg_p = tmp_path / "bad_b3_unreg.json"
    bad_unreg_p.write_text(json.dumps(bad_unreg_doc))
    with pytest.raises(RuntimeError, match="locked_checkpoint_sha256s"):
        IV3.verify_dev_locked_v3(bad_unreg_p, verify_files_on_disk=False)

    # 3e. External eval helper calls ice_scorer.score_shortlist when enabled and skips cleanly when disabled
    called_ice: list[dict] = []

    def _fake_ice_score(ckpt_p, spec_p, mols, row_mol, sl_idx, smis, **kwargs):
        called_ice.append({"ckpt": str(ckpt_p), "kwargs": kwargs})
        return np.array([0.42, 0.77], dtype=np.float64), {}

    monkeypatch.setattr(EXT_V3.ice_scorer, "score_shortlist", _fake_ice_score)
    got_ice = EXT_V3._resolve_arrangement_iceberg_backfill(
        arr_ice_base, comb_ice_cfg, dummy_spec_p, ["M0"],
        np.array([0, 0], dtype=np.int64), np.array([0, 1], dtype=np.int64),
        np.array(["CCO", "CCC"]), np.array([0.1, np.nan]), 2,
    )
    assert got_ice is not None and np.allclose(got_ice, [0.42, 0.77])
    assert len(called_ice) == 1 and called_ice[0]["ckpt"] == str(ck_ice.resolve())
    assert called_ice[0]["kwargs"]["instrument"] == "timsTOF"

    arr_ice_off = json.loads(json.dumps(arr_ice_base))
    arr_ice_off["iceberg_backfill"] = False
    arr_ice_off["iceberg"] = None
    assert EXT_V3._resolve_arrangement_iceberg_backfill(
        arr_ice_off, comb_cfg_orig, dummy_spec_p, ["M0"],
        np.array([0, 0], dtype=np.int64), np.array([0, 1], dtype=np.int64),
        np.array(["CCO", "CCC"]), np.array([0.1, 0.2]), 2,
    ) is None
    assert len(called_ice) == 1

    # 3f. On-disk tampering of iceberg checkpoint file triggers SHA-256 mismatch
    ck_ice.write_bytes(ck_ice.read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        IV3.verify_dev_locked_v3(sealed_ice_p, verify_files_on_disk=True)

    # --- W-new-3: summarize_bundle_flare_flags(..., "ranker") ignores legacy-only arrangements' rk_inst ---
    legacy_only_arr = {
        "id": "legacy_ens4", "with_s4": True, "iceberg_backfill": True, "glacier": {}, "flare": {},
        "ranker": {
            "instrument_override": None,
            "checkpoints": [
                {"tag": "A_ema", "path": "/tmp/A_ema.pt"},
                {"tag": "B_ema", "path": "/tmp/B_ema.pt"},
            ],
        },
    }
    v31_t2q_arr = {
        "id": "v31_t2q", "with_s4": True, "iceberg_backfill": True, "glacier": {}, "flare": {},
        "ranker": {
            "instrument_override": "timsTOF->QTOF",
            "checkpoints": [
                {"tag": "A_ema", "path": "/tmp/A_ema.pt"},
                {"tag": "r31A", "path": "/tmp/r31A.pt"},
                {"tag": "r31B", "path": "/tmp/r31B.pt"},
            ],
        },
    }
    s_rk = EXT_V3.summarize_bundle_flare_flags({"arrangements": [legacy_only_arr, v31_t2q_arr]}, "ranker")
    assert s_rk["ranker_instrument_override_values"] == ["timsTOF->QTOF"]
    assert s_rk["recommended_colab_ranker_flags"] == ["--ranker-instrument-override", "timsTOF->QTOF"]
    assert sorted(s_rk["recommended_colab_checkpoints"]["ranker"].keys()) == ["r31A", "r31B"]

    # Non-legacy arrangement with native (None) + non-legacy with timsTOF->QTOF STILL emits --ranker-also-inst-overrides
    v31_native_arr = json.loads(json.dumps(v31_t2q_arr))
    v31_native_arr["id"] = "v31_native"
    v31_native_arr["ranker"]["instrument_override"] = None
    s_rk_both = EXT_V3.summarize_bundle_flare_flags({"arrangements": [v31_native_arr, v31_t2q_arr]}, "ranker")
    assert s_rk_both["ranker_instrument_override_values"] == [None, "timsTOF->QTOF"]
    assert s_rk_both["recommended_colab_ranker_flags"] == ["--ranker-also-inst-overrides", "timsTOF->QTOF"]









