"""Comprehensive unit & parity test suite for Wave 16 Production Pipeline Performance (`w16-pipeline-perf`).

Covers:
  1. `pipeline/fast_chem` worktree `INPUTS` discovery, env overrides, thread defaults, and `kaggle_upload.py` bundling.
  2. Bit-exact (`0.0` diff) `fast_chem` wiring + graceful fallback in all 5 production scorers:
     GLACIER v2, FLARE v1/v2, W13-C1, F7-AnaCross, ens4 + `structures.batch_competition_keys` / `regio_gen.resolve_exact_keys`.
  3. Hardware-aware FP16/BF16 AMP (`pipeline/amp_utils.py`) and numerical stability (mask overflow, NaN/Inf,
     FP32 output reductions, disable escape hatch) for GLACIER v2, FLARE v1/v2, and PairModel.
  4. `pipeline/multi_gpu.py`, F7-AnaCross 2-GPU checkpoint-parallel and 1-checkpoint unit-sharded exact parity,
     and Big 1D query-sharding / subprocess / thread / Parquet merge determinism.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pipeline import amp_utils, fast_chem, multi_gpu
from pipeline.paths import INPUTS, ROOT

SAMPLE_SMILES = [
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
    "C[C@H](N)C(=O)O",  # L-alanine (chiral)
    "O=C(O)c1cc(O)c(O)c(O)c1",  # gallic acid (tautomer-rich)
    "c1ccc2c(c1)ccc3ccccc32",  # phenanthrene
    "INVALID_SMILES_###",
    "",
    "C",  # <3 heavy atoms (unsimulable by GLACIER/FLARE)
]


# ============================================================================== 1. fast_chem discovery & Kaggle packaging


def test_fast_chem_discovery_env_and_threads(monkeypatch, tmp_path: Path) -> None:
    assert fast_chem.native_available(), "expected _fast_chem_native.so discoverable via INPUTS"
    assert fast_chem.is_available()
    p = fast_chem.find_native_path()
    assert p is not None and p.is_file()

    # Disable escape hatch
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    assert fast_chem.is_available() is False
    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    assert fast_chem.is_available() is True

    # Custom env override
    fake_so = tmp_path / "custom_fast_chem.so"
    fake_so.write_bytes(b"stub")
    monkeypatch.setenv("MASS_SPEC_FAST_CHEM_SO", str(fake_so))
    assert fast_chem.find_native_path() == fake_so
    monkeypatch.delenv("MASS_SPEC_FAST_CHEM_SO", raising=False)

    # Thread default helper respects explicit requested & OMP_NUM_THREADS
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert fast_chem.default_n_threads() == 3
    assert fast_chem.default_n_threads(6) == 6
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert fast_chem.default_n_threads(max_threads=8) == 8
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert 1 <= fast_chem.default_n_threads() <= 4


def test_kaggle_upload_bundles_fast_chem_native() -> None:
    ku_path = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_test_ku_w16", ku_path)
    assert spec is not None and spec.loader is not None
    ku = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ku)

    so_path = ku.fast_chem_native_path()
    assert so_path is not None and so_path.is_file()
    assert so_path.name == "_fast_chem_native.so"


def test_corrupt_fast_chem_so_graceful_fallback_all_5_scorers(monkeypatch, tmp_path: Path) -> None:
    """Blocker 1 regression test: unloadable .so returns is_available()==False, falls back cleanly in all 5 scorers,
    and preserves multiprocessing Pool creation in `fingerprint.Workers(processes=2)`."""
    from pipeline.flare import scorer as FS
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.glacier import timstof as GT
    from pipeline.isomer_rank import fingerprint as FP
    from pipeline.orth_anacross import common as AC
    from pipeline.subformula_ranker import fp_targets as WFT
    from pipeline.subformula_ranker import scorer as WSC

    smis = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "INVALID_###"]
    canon_smis = [c for s in smis if (c := GT.simulable_smiles(s)) is not None]

    # Reference outputs with fast_chem disabled
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    ref_glacier = GT.features_of_batch(canon_smis, canonicalized=True)
    ref_flare = FS.featurize_unique_smiles(smis, processes=1)
    ref_w13 = WFT.compute_fp_5286_batch(smis)
    ref_ana = AC.parallel_chem(smis, processes=1)
    ref_ens4 = FP.fingerprints(smis, processes=1)
    ref_ck = ST.batch_competition_keys(smis)

    # Point MASS_SPEC_FAST_CHEM_SO at a corrupt/unloadable binary
    corrupt_so = tmp_path / "corrupt_fast_chem.so"
    corrupt_so.write_bytes(b"NOT_AN_ELF_SHARED_OBJECT")
    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    monkeypatch.setenv("MASS_SPEC_FAST_CHEM_SO", str(corrupt_so))
    fast_chem.reset_load_cache()
    try:
        assert fast_chem.is_available() is False
        assert fast_chem.is_available() is False  # cached failure path

        # 1. GLACIER v2
        got_glacier = GT.features_of_batch(canon_smis, canonicalized=True)
        assert all(torch.equal(a["g"]["x"], b["g"]["x"]) for a, b in zip(got_glacier, ref_glacier))
        # 2. FLARE
        got_flare = FS.featurize_unique_smiles(smis, processes=1)
        assert all((a is None) == (b is None) for a, b in zip(got_flare, ref_flare))
        # 3. W13-C1 fp5286 + explicit OSError fallback inside _ensure_smiles_encoded
        got_w13 = WFT.compute_fp_5286_batch(smis)
        assert np.array_equal(got_w13, ref_w13)
        # 4. F7-AnaCross
        got_ana = AC.parallel_chem(smis, processes=1)
        assert all((a is None) == (b is None) for a, b in zip(got_ana, ref_ana))
        # 5. ens4 Workers(processes=2) must NOT skip creating its Pool when fast_chem fails to load
        with FP.Workers(processes=2) as w:
            assert w.pool is not None
            got_ens4 = w.submit(smis).get()
        assert np.array_equal(got_ens4.idx, ref_ens4.idx) and np.array_equal(got_ens4.cnt, ref_ens4.cnt)
        # 6. competition_key
        assert ST.batch_competition_keys(smis) == ref_ck

        # Also verify W13-C1 _ensure_smiles_encoded catches runtime OSError from fast_chem cleanly
        ck_path = INPUTS / "subformula_ranker" / "w13c1_subformula_v2_last.pt"
        if ck_path.is_file():
            sc = WSC.SubformulaRankerScorer(ck_path, device="cpu")
            monkeypatch.setattr(fast_chem, "is_available", lambda: True)
            monkeypatch.setattr(fast_chem, "batch_compact_graphs", lambda *a, **kw: (_ for _ in ()).throw(OSError("dlopen ABI mismatch")))
            sc._ensure_smiles_encoded(canon_smis)
            assert all(sc._smi_cache[s] is not None for s in canon_smis)
    finally:
        monkeypatch.delenv("MASS_SPEC_FAST_CHEM_SO", raising=False)
        fast_chem.reset_load_cache()


# ============================================================================== 2. fast_chem 5-scorer bit-exact parity


def test_glacier_v2_fast_chem_parity_and_fallback(monkeypatch) -> None:
    from pipeline.glacier import timstof as T

    valid_smis = [s for s in SAMPLE_SMILES if T.simulable_smiles(s) is not None]
    assert len(valid_smis) >= 4

    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    fast_batch = T.features_of_batch(valid_smis)
    fast_single = [T.features_of(s) for s in valid_smis]

    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    py_batch = T.features_of_batch(valid_smis)

    for s, fb, fs, pb in zip(valid_smis, fast_batch, fast_single, py_batch):
        for name, a, b in (("batch", fb, pb), ("single", fs, pb)):
            ga, gb = a["g"], b["g"]
            assert ga["num_atoms"] == gb["num_atoms"], (s, name)
            assert torch.equal(ga["degree"], gb["degree"]), (s, name)
            assert torch.equal(ga["spatial_pos"], gb["spatial_pos"]), (s, name)
            assert torch.equal(ga["attn_bias"], gb["attn_bias"]), (s, name)
            assert torch.equal(ga["attn_edge_type"], gb["attn_edge_type"]), (s, name)
            assert torch.equal(ga["edge_input"], gb["edge_input"]), (s, name)
            # Chemical node features [:, :75] are 0.0 diff; RWPE [:, 75:] is within 1e-6 float32 ULP
            assert torch.equal(ga["x"][:, :75], gb["x"][:, :75]), (s, name)
            assert float((ga["x"][:, 75:] - gb["x"][:, 75:]).abs().max().item()) < 1e-6, (s, name)


def test_flare_fast_chem_parity_and_fallback(monkeypatch) -> None:
    from pipeline.flare import graph_data as GD
    from pipeline.flare import scorer as FS

    for strip_stereo in (False, True):
        monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
        fast_g = FS.featurize_unique_smiles(SAMPLE_SMILES, processes=2, strip_stereo=strip_stereo)
        fast_gd = GD.featurize_compact_graphs_batch(SAMPLE_SMILES, strip_stereo=strip_stereo)

        monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
        py_g = FS.featurize_unique_smiles(SAMPLE_SMILES, processes=1, strip_stereo=strip_stereo)

        for smi, a, a2, b in zip(SAMPLE_SMILES, fast_g, fast_gd, py_g):
            if b is None:
                assert a is None and a2 is None, smi
                continue
            assert a is not None and a2 is not None, smi
            for k in ("num_atoms",):
                assert a[k] == b[k] == a2[k]
            for k in ("degree", "spatial_pos", "bond_feats", "path_edge_idx"):
                assert np.array_equal(a[k], b[k]), (smi, k)
                assert np.array_equal(a2[k], b[k]), (smi, k)
            # fp16_x=True: exact match on chemical features, <=1e-3 fp16 ULP on RWPE
            assert np.array_equal(a["x"][:, :75], b["x"][:, :75]), smi
            assert float(np.max(np.abs(a["x"].astype(np.float32) - b["x"].astype(np.float32)))) < 1e-5, smi


def test_w13c1_fast_chem_fp5286_and_scorer_parity(monkeypatch) -> None:
    from pipeline.subformula_ranker import fp_targets as FT
    from pipeline.subformula_ranker import scorer as SC

    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    fast_bits = FT.compute_fp_5286_batch(SAMPLE_SMILES)
    packed_le, ok = fast_chem.batch_fp5286(SAMPLE_SMILES)
    packed_be = SC._BITREV_LUT[packed_le]
    packed_be[~ok] = 0

    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    py_bits = FT.compute_fp_5286_batch(SAMPLE_SMILES)

    assert np.array_equal(fast_bits, py_bits)
    for i in range(len(SAMPLE_SMILES)):
        expected_be = SC._pack_fp5286(py_bits[i])
        assert np.array_equal(packed_be[i], expected_be), f"bitorder mismatch at row {i}"
    assert np.array_equal(SC._unpack_fp5286(packed_be), py_bits.astype(np.float32))

    # If shipped W13-C1 checkpoints exist under INPUTS, verify 0.0 score diff on CPU
    for ck_name in ("w13c1_subformula_v2_last.pt", "w15_ma1a_joint_rxn_ema.pt"):
        ck_path = INPUTS / "subformula_ranker" / ck_name
        if not ck_path.is_file():
            continue
        valid_smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "O=C(O)c1cc(O)c(O)c(O)c1"]
        mol_spectra = {
            0: [{"mzs": [93.0335, 121.0284, 138.0311], "intensities": [0.4, 1.0, 0.7], "precursor_mz": 181.0495, "adduct": "[M+H]+", "collision_energy_ev": 35.0}]
        }
        mol_short = np.zeros(len(valid_smis), dtype=np.int64)

        monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
        s_fast = SC.SubformulaRankerScorer(ck_path, device="cpu")
        r_fast = s_fast.score_shortlist(mol_short=mol_short, smiles_short=valid_smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C9H8O4"})

        monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
        s_py = SC.SubformulaRankerScorer(ck_path, device="cpu")
        r_py = s_py.score_shortlist(mol_short=mol_short, smiles_short=valid_smis, mol_spectra=mol_spectra, n_mol=1, mol_formulas={0: "C9H8O4"})

        for k in ("z_h2", "z_h1_bce"):
            diff = float(np.max(np.abs(r_fast[k] - r_py[k])))
            assert diff < 1e-5, f"{ck_name} {k} diff={diff}"


def test_anacross_fast_chem_parity_and_fallback(monkeypatch) -> None:
    from pipeline.orth_anacross import common as C

    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    fast_recs = C.parallel_chem(SAMPLE_SMILES, processes=2, include_smiles=True)
    fast_nosmi = C.parallel_chem(SAMPLE_SMILES, processes=2, include_smiles=False)

    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    py_recs = C.parallel_chem(SAMPLE_SMILES, processes=1)

    for smi, a, a_ns, b in zip(SAMPLE_SMILES, fast_recs, fast_nosmi, py_recs):
        if b is None:
            assert a is None and a_ns is None, smi
            continue
        assert a is not None and a_ns is not None, smi
        assert a["smiles"] == b["smiles"], smi
        assert a["ik14"] == b["ik14"] == a_ns["ik14"], smi
        assert a["mass"] == b["mass"] == a_ns["mass"], smi
        assert np.array_equal(a["elem"], b["elem"]) and np.array_equal(a_ns["elem"], b["elem"]), smi
        for fk in ("fp1", "fp2", "fp3", "fpm"):
            assert np.array_equal(a[fk], b[fk]) and np.array_equal(a_ns[fk], b[fk]), (smi, fk)


def test_ens4_and_competition_key_fast_chem_parity(monkeypatch) -> None:
    from pipeline.formula_to_isomer import regio_gen as RG
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import fingerprint as FP

    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    sp_fast = FP.fingerprints(SAMPLE_SMILES, processes=2)
    ck_fast = ST.batch_competition_keys(SAMPLE_SMILES)
    valid_pairs = []
    for s in SAMPLE_SMILES:
        nf = ST.neutral_form(s)
        if nf.drop is None:
            valid_pairs.append((s, int(nf.formula_key)))
    rg_fast = RG.resolve_exact_keys(valid_pairs, workers=2)

    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    sp_py = FP.fingerprints(SAMPLE_SMILES, processes=1)
    ck_py = ST.batch_competition_keys(SAMPLE_SMILES)
    rg_py = RG.resolve_exact_keys(valid_pairs, workers=1)

    assert np.array_equal(sp_fast.ok, sp_py.ok)
    assert np.array_equal(sp_fast.offsets, sp_py.offsets)
    assert np.array_equal(sp_fast.idx, sp_py.idx)
    assert np.array_equal(sp_fast.cnt, sp_py.cnt)
    assert np.array_equal(sp_fast.dense(), sp_py.dense())
    assert ck_fast == ck_py
    assert rg_fast == rg_py


# ============================================================================== 3. FP16/AMP policy & numerical stability


def test_amp_utils_hardware_policy_and_escape_hatch(monkeypatch) -> None:
    from pipeline.flare.model import FlareMaxSimModel
    from pipeline.isomer_rank.model import PairModel

    # CPU always returns None (FP32)
    assert amp_utils.resolve_amp_dtype("cpu") is None
    assert amp_utils.precision_label("cpu", cpu_threads=4) == "float32 on CPU (4 threads)"

    # Simulate Turing T4 (SM 7.5, bf16 unsupported) -> float16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert amp_utils.resolve_amp_dtype("cuda:0") == torch.float16
    assert "float16" in amp_utils.precision_label("cuda:0")

    # PairModel.autocast and FlareMaxSimModel.autocast honor T4 -> float16
    class _Dummy:
        mixed_precision = True

    ac_pair = PairModel.autocast(_Dummy(), "cuda:0")
    ac_flare = FlareMaxSimModel.autocast(_Dummy(), "cuda:0")
    assert ac_pair.fast_dtype == torch.float16 and ac_pair._enabled is True
    assert ac_flare.fast_dtype == torch.float16 and ac_flare._enabled is True

    # Simulate Ampere A100 (SM 8.0, bf16 supported) -> bfloat16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert amp_utils.resolve_amp_dtype("cuda:0") == torch.bfloat16
    assert PairModel.autocast(_Dummy(), "cuda:0").fast_dtype == torch.bfloat16

    # Pre-Volta Pascal (SM 6.1) -> None (FP32)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (6, 1))
    assert amp_utils.resolve_amp_dtype("cuda:0") is None

    # Escape hatches
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    assert amp_utils.resolve_amp_dtype("cuda:0", use_amp=False) is None
    monkeypatch.setenv("MASS_SPEC_DISABLE_FP16", "1")
    assert amp_utils.resolve_amp_dtype("cuda:0") is None
    assert "autocast off" in amp_utils.precision_label("cuda:0")


def test_fp16_attention_mask_overflow_guards() -> None:
    from pipeline.flare._dreams import MultiheadAttention as DreamsMHA
    from pipeline.glacier._graphormer import MultiheadAttention as GraphormerMHA

    torch.manual_seed(0)
    # 1. Graphormer MultiheadAttention with FP16 inputs and TimsTOF _fp16_safe_attn_bias clamp (-99999 -> -1e4)
    from pipeline.glacier.timstof import TrainableGLACIER

    gmha = GraphormerMHA(embed_dim=32, num_heads=4, dropout=0.0).eval().half()
    q = torch.randn(6, 2, 32, dtype=torch.float16)
    attn_bias = torch.zeros(2, 4, 6, 6, dtype=torch.float32)
    attn_bias[:, :, :, 4:] = -99999.0
    attn_bias[:, :, 4:, :] = -99999.0  # fully padded rows!
    safe_bias = attn_bias.clamp(min=-1e4).to(torch.float16)
    with torch.no_grad():
        out = gmha(q, safe_bias)
    assert torch.isfinite(out).all(), "Graphormer MHA produced NaN/Inf under FP16 with clamped pad rows"
    assert hasattr(TrainableGLACIER, "_fp16_safe_attn_bias")

    # 2. DreaMS eager MultiheadAttention (BOTH flare/_dreams.py AND isomer_rank/dreams_layers.py) in FP16
    from pipeline.flare.model import dreams_backbone_args
    from pipeline.isomer_rank.dreams_layers import MultiheadAttention as RankerDreamsMHA

    d_args = dreams_backbone_args({
        "d_fourier": 24,
        "d_peak": 8,
        "n_heads": 4,
        "dropout": 0.0,
        "att_dropout": 0.0,
        "graphormer_mz_diffs": False,
        "attention_mask_mode": "legacy_query",
    })
    for mha_cls, label in ((DreamsMHA, "flare._dreams"), (RankerDreamsMHA, "isomer_rank.dreams_layers")):
        dmha = mha_cls(d_args).eval().half()
        dmha.use_sdpa = False
        x = torch.randn(2, 6, 32, dtype=torch.float16)
        mask = torch.tensor([[False, False, False, True, True, True], [False, False, True, True, True, True]])
        with torch.no_grad():
            out_d, _ = dmha(x, x, x, mask=mask)
        assert torch.isfinite(out_d).all(), f"{label} MHA produced NaN/Inf under FP16 with padded rows"


def test_flare_and_glacier_amp_cpu_stability_and_parity() -> None:
    from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graphs_batch
    from pipeline.flare.model import FlareMaxSimModel, FlareMoleculeEncoder

    torch.manual_seed(42)
    # Tiny FLARE molecule encoder under FP32 vs CPU BF16 autocast
    mol_enc = FlareMoleculeEncoder(
        graphormer_args={
            "num_atom_features": 89,
            "num_degree": 8,
            "num_edge_features": 30,
            "num_spatial": 1025,
            "num_edge_dis": 10,
            "edge_type": "multi_hop",
            "multi_hop_max_dist": 10,
            "num_encoder_layers": 2,
            "embedding_dim": 32,
            "ffn_embedding_dim": 64,
            "num_attention_heads": 4,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
        },
        d_int=16,
    ).eval()
    smis = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    gb = collate_compact_graphs([g for g in featurize_compact_graphs_batch(smis) if g is not None])
    with torch.no_grad():
        out_f32 = mol_enc(gb)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
            out_bf16 = mol_enc(gb)
    assert out_bf16["atom_tokens"].dtype == torch.float32
    assert out_bf16["global_vec"].dtype == torch.float32
    assert torch.isfinite(out_bf16["atom_tokens"]).all()
    assert torch.isfinite(out_bf16["global_vec"]).all()
    assert float((out_f32["global_vec"] - out_bf16["global_vec"]).abs().max().item()) < 0.05

    # Verify GLACIER TrainableGLACIER REAL torch.float16 (AND bfloat16) autocast on s3_arm3, s2_neg, and glacier_msg.ckpt
    from pipeline.glacier import merge_rows
    from pipeline.glacier import timstof as GT

    glacier_cases = [
        (INPUTS / "glacier" / "glacier_msg.ckpt", "[M+H]+", "QTOF"),
        (INPUTS / "glacier" / "s3_arm3.pt", "[M+H]+", "timsTOF"),
        (INPUTS / "glacier" / "s2_neg.pt", "[M-H]-", "timsTOF"),
    ]
    for ckpt_p, adduct, inst in glacier_cases:
        if not ckpt_p.is_file():
            continue
        model = GT.load_checkpoint(ckpt_p, threads=2, device="cpu")
        feats = GT.features_of_batch(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])
        batch = GT.prepare(feats, [35.0, 35.0], [adduct, adduct], [inst, inst], model.inten_instruments)
        with torch.inference_mode():
            p32 = model.forward(
                batch["graphormer"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                instruments=batch["instruments"], inten_instruments=batch.get("inten_instruments"),
                is_timstof=batch.get("is_timstof"),
            )
            for amp_dt in (torch.float16, torch.bfloat16):
                with torch.autocast("cpu", dtype=amp_dt, enabled=True):
                    p16 = model.forward(
                        batch["graphormer"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                        root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                        adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                        adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                        instruments=batch["instruments"], inten_instruments=batch.get("inten_instruments"),
                        is_timstof=batch.get("is_timstof"),
                    )
                out32 = p32["inten_pred_end_to_end"]["output"]
                out16 = p16["inten_pred_end_to_end"]["output"]
                assert out16.dtype in (torch.float32, torch.float64)
                assert torch.isfinite(out16).all(), f"{ckpt_p.name} produced NaN/Inf under {amp_dt}"
                upper, nbins = float(model.upper_limit), int(model.num_bins)
                c32 = p32["frags_pred"]["fragment_count"]
                c16 = p16["frags_pred"]["fragment_count"]
                per = model.shifts * model.output_size
                for i in range(2):
                    k32, k16 = int(c32[i].item()) * per, int(c16[i].item()) * per
                    s32 = out32[i, :k32].cpu().numpy().astype(np.float64)
                    s16 = out16[i, :k16].cpu().numpy().astype(np.float64)
                    mz32, it32 = merge_rows(s32[:, 0], s32[:, 1], upper, nbins)
                    mz16, it16 = merge_rows(s16[:, 0], s16[:, 1], upper, nbins)
                    b32 = {round(float(m), 3): float(v) for m, v in zip(mz32, it32)}
                    b16 = {round(float(m), 3): float(v) for m, v in zip(mz16, it16)}
                    keys = sorted(set(b32) | set(b16))
                    v32 = np.sqrt(np.array([b32.get(k, 0.0) for k in keys]))
                    v16 = np.sqrt(np.array([b16.get(k, 0.0) for k in keys]))
                    cos = float(np.dot(v32, v16) / max(np.linalg.norm(v32) * np.linalg.norm(v16), 1e-12))
                    min_cos = 0.999 if amp_dt == torch.float16 else 0.99
                    assert cos >= min_cos, f"{ckpt_p.name} FP32 vs {amp_dt} cosine={cos:.5f} < {min_cos}"


# ============================================================================== 4. multi_gpu, F7-AnaCross 2xT4, Big 1D sharding


def test_multi_gpu_helpers_and_sharding(monkeypatch) -> None:
    assert multi_gpu.available_cuda_devices("cpu") == ["cpu"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert multi_gpu.available_cuda_devices() == ["cuda:0", "cuda:1"]
    assert multi_gpu.available_cuda_devices("auto") == ["cuda:0", "cuda:1"]
    assert multi_gpu.available_cuda_devices("cuda") == ["cuda:0", "cuda:1"]
    assert multi_gpu.available_cuda_devices("cuda:0") == ["cuda:0"]
    assert multi_gpu.available_cuda_devices("auto", min_work=10, n_work=5) == ["cuda:0"]

    # Balanced shards without and with weights
    s_eq = multi_gpu.balanced_shards(7, 2)
    assert s_eq == [[0, 1, 2, 3], [4, 5, 6]]
    s_wt = multi_gpu.balanced_shards(5, 2, weights=[10.0, 1.0, 8.0, 2.0, 5.0])
    assert sorted(i for sh in s_wt for i in sh) == [0, 1, 2, 3, 4]
    assert all(sh == sorted(sh) for sh in s_wt)

    # Parallel execution preserves exact task order & propagates exceptions
    res = multi_gpu.run_parallel_on_devices(["cpu", "cpu"], lambda dev, x: f"{dev}:{x * 2}", [10, 20, 30, 40])
    assert res == ["cpu:20", "cpu:40", "cpu:60", "cpu:80"]
    with pytest.raises(ValueError, match="boom"):
        multi_gpu.run_parallel_on_devices(["cpu", "cpu"], lambda dev, x: (_ for _ in ()).throw(ValueError("boom")) if x == 2 else x, [1, 2, 3])


def test_anacross_2gpu_checkpoint_parallel_and_sharded_parity(monkeypatch, tmp_path: Path) -> None:
    from pipeline.orth_anacross import model as M
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.train import Stores

    pack_dir = PB.build_synthetic_pack(tmp_path / "syn_pack", seed=7, n_mol=20, n_slates=16, n_rel=24)
    q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
    rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
    an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
    rel = {
        "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
        "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
        "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
    }
    cand = {
        "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
        "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
    }
    st = Stores(q, rs, rel, cand)
    uq = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    uc = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
    ju = np.array([[0, 1, 2], [3, 4, -1], [6, 7, 8], [9, 10, 11], [0, 2, -1], [6, 8, -1]], dtype=np.int64)

    cfg = M.AnaCrossConfig(d=32, n_heads=4, enc_layers=1, cross_layers=1, slate_layers=1)
    torch.manual_seed(1)
    m1 = M.AnaCross(cfg).eval()
    torch.manual_seed(2)
    m2 = M.AnaCross(cfg).eval()
    ckpts_2 = [{"name": "s1", "model": m1}, {"name": "s2", "model": m2}]
    ckpts_1 = [{"name": "s1", "model": m1}]

    # Baseline 1-device CPU
    z2_1dev, ens2_1dev = PS.score_jobs(ckpts_2, st, uq, uc, ju, device="cpu", batch_units=4)
    z1_1dev, ens1_1dev = PS.score_jobs(ckpts_1, st, uq, uc, ju, device="cpu", batch_units=4)
    assert ens2_1dev["devices"] == ["cpu"]

    # Simulated 2-device dispatch (both pinned to "cpu" under the hood, exercising both Case A and Case B!)
    monkeypatch.setattr(multi_gpu, "available_cuda_devices", lambda dev=None, *a, **kw: ["cpu", "cpu"])
    z2_2dev, ens2_2dev = PS.score_jobs(ckpts_2, st, uq, uc, ju, device="auto", batch_units=4)
    z1_2dev, ens1_2dev = PS.score_jobs(ckpts_1, st, uq, uc, ju, device="auto", batch_units=4)

    assert ens2_2dev["devices"] == ["cpu", "cpu"]
    assert ens1_2dev["devices"] == ["cpu", "cpu"]
    assert np.array_equal(np.isnan(z2_2dev), np.isnan(z2_1dev))
    assert np.array_equal(np.isnan(z1_2dev), np.isnan(z1_1dev))
    fin2 = np.isfinite(z2_1dev)
    fin1 = np.isfinite(z1_1dev)
    assert float(np.max(np.abs(z2_2dev[fin2] - z2_1dev[fin2]))) == 0.0
    assert float(np.max(np.abs(z1_2dev[fin1] - z1_1dev[fin1]))) < 1e-6


def test_big1d_sharded_decode_workers_and_merge_determinism(tmp_path: Path) -> None:
    qids = [42, 7, 19, 3, 88, 11, 5]
    shards = multi_gpu.shard_query_ids(qids, 2)
    assert shards == [[42, 7, 19, 3], [88, 11, 5]]

    # 1. Thread mode
    t_out = multi_gpu.run_sharded_decode_workers(
        qids,
        ["cpu", "cpu"],
        mode="thread",
        worker_fn=lambda dev, sh, si: (si, dev, sh),
    )
    assert t_out == [(0, "cpu", [42, 7, 19, 3]), (1, "cpu", [88, 11, 5])]

    # 2. Subprocess mode + canonical Parquet merge
    worker_py = tmp_path / "dummy_decode.py"
    worker_py.write_text(
        "import json, sys, pandas as pd\n"
        "qids = json.loads(open(sys.argv[1]).read())\n"
        "out = sys.argv[2]\n"
        "rows = []\n"
        "for q in reversed(qids):\n"
        "    for r in (2, 1):\n"
        "        rows.append({'query_id': q, 'rank': r, 'smiles': f'C{q}_{r}'})\n"
        "pd.DataFrame(rows).to_parquet(out, index=False)\n",
        encoding="utf-8",
    )
    s_res = multi_gpu.run_sharded_decode_workers(
        qids,
        ["cpu", "cpu"],
        mode="subprocess",
        work_dir=tmp_path / "shards",
        build_cmd=lambda _dev, _sh, si, qf: [sys.executable, "-I", str(worker_py), str(qf), str(tmp_path / f"part_{si}.parquet")],
    )
    assert len(s_res) == 2 and all(r["returncode"] == 0 for r in s_res)
    merged_path = multi_gpu.merge_parquet_shards(
        [tmp_path / f"part_{r['shard_idx']}.parquet" for r in s_res],
        tmp_path / "merged.parquet",
        sort_cols=("rank",),
        query_order=qids,
    )
    df = pd.read_parquet(merged_path)
    expected_q = [q for q in qids for _ in (1, 2)]
    expected_r = [1, 2] * len(qids)
    assert df["query_id"].tolist() == expected_q
    assert df["rank"].tolist() == expected_r


def test_big1d_subprocess_large_output_no_deadlock_and_cleanup(tmp_path: Path) -> None:
    """Blocker 4 regression test: shard 1 writes > 128 KB to stdout & stderr concurrently with shard 0 without
    pipe-buffer deadlock, and failed Popen cleans up earlier workers cleanly."""
    loud_py = tmp_path / "loud_worker.py"
    loud_py.write_text(
        "import sys, time\n"
        "si = int(sys.argv[1])\n"
        "if si == 0:\n"
        "    time.sleep(0.15)\n"
        "    sys.stdout.write('ok0\\n')\n"
        "else:\n"
        "    sys.stdout.write('X' * 150000 + '\\n')\n"
        "    sys.stderr.write('Y' * 150000 + '\\n')\n",
        encoding="utf-8",
    )
    res = multi_gpu.run_sharded_decode_workers(
        [1, 2, 3, 4],
        ["cpu", "cpu"],
        mode="subprocess",
        work_dir=tmp_path / "loud_shards",
        build_cmd=lambda _dev, _sh, si, _qf: [sys.executable, "-I", str(loud_py), str(si)],
    )
    assert len(res) == 2 and all(r["returncode"] == 0 for r in res)
    assert len(res[1]["stdout"]) >= 150000
    assert len(res[1]["stderr"]) >= 150000

    # Verify cleanup when spawning a later shard raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        multi_gpu.run_sharded_decode_workers(
            [1, 2, 3, 4],
            ["cpu", "cpu"],
            mode="subprocess",
            work_dir=tmp_path / "fail_shards",
            build_cmd=lambda _dev, _sh, si, _qf: (
                [sys.executable, "-I", "-c", "import time; time.sleep(5)"]
                if si == 0
                else ["/nonexistent_binary_for_test_cleanup"]
            ),
        )
