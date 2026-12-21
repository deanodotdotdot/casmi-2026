"""Comprehensive CPU unit & regression tests for Track B (`v3.1` Clean Training Fixes).

Covers every multi-reviewer training audit fix across Ranker v3.1 and FLARE v3.1:
  1. Stereo-shortcut elimination (`@`, `@@`, `/`, `\\`) in Ranker v3.1 (descriptors + fingerprints +
     PairModel checkpoint metadata + contrastive.cosines / cosines_of_several mixed legacy+v3.1).
  2. HybridFeatureCache stereo schema versioning (`strip_stereo` / `hybrid_v1_nostereo`), fail-fast
     mismatch rejection in load/lookup/train/colab plan, and chiral vs achiral parity on hit & miss.
  3. Stereo-shortcut elimination in FLARE v3.1 (graph_data + FlareMaxSimModel metadata + scorer +
     score_shortlist_multi mixed legacy+v3.1 + PipelineConfig validation).
  4. Simulated-`timsTOF` instrument-token isolation (`INSTRUMENT_VOCAB_V31[7] = "simulated_timsTOF"`):
     100% pure real `timsTOF`, 0% simulated pollution in `timsTOF` or `unknown`, `condition_dropout`
     preservation of index 7, backward compatibility with legacy 4/7-token checkpoints, 7->8 warm-start,
     and runtime `instrument_override`.
  5. Null / stepped collision energy train-inference alignment AND gradient-flow verification on EVERY
     conditioning table row in both Ranker v3.1 and FLARE v3.1.
  6. Fail-closed banned-key safeguards (`FileNotFoundError` on missing files, dynamic `identity_registry`
     resolution via `catalog`, and `verify_banned_keys_cover_holdouts` completeness enforcement).
  7. Hard-failing Mandatory ML/DL Model-Health Gates (`HealthGateError`, `<1%` movement, `5%` scalar
     clamp headroom, step-0 revert prevention, per-row embedding norm check, and checkpoint quarantine).
  8. Colab launcher empirical runtime/CU calibration, L4 RAM-safe worker caps, and matched-hyperparameter
     replicate parity across A100 and L4.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline.config import FLARE_INSTRUMENTS, PipelineConfig
from pipeline.flare import data as flare_data
from pipeline.flare import graph_data as gd
from pipeline.flare import scorer as flare_scorer
from pipeline.flare.model import FlareMaxSimModel, FlareSpectrumEncoder
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank import featurise as feat
from pipeline.isomer_rank import fingerprint as fp
from pipeline.isomer_rank import hybrid_cache as hc
from pipeline.isomer_rank.model import (
    DreamsBackbone,
    HybridStructureEncoder,
    PairModel,
    SpectrumEncoder,
    backbone_args,
)
from pipeline.results.flare_v3.scripts import colab_flare_v3, train_flare_v3
from pipeline.results.ranker_v3.scripts import (
    build_hybrid_cache,
    colab_ranker_v3,
    train_ranker_v3,
)

pytestmark = pytest.mark.slow

# Diverse chiral (tetrahedral @/@@ + E/Z alkene //\\) and matching achiral SMILES pairs
STEREO_PAIRS: list[tuple[str, str]] = [
    ("C[C@H](N)C(=O)O", "CC(N)C(=O)O"),                                     # L-alanine vs achiral
    ("C[C@@H](N)C(=O)O", "CC(N)C(=O)O"),                                    # D-alanine vs achiral
    ("C/C=C/C(=O)O", "CC=CC(=O)O"),                                         # (E)-crotonic acid vs achiral
    ("C/C=C\\C(=O)O", "CC=CC(=O)O"),                                        # (Z)-isocrotonic acid vs achiral
    ("O=C(O)[C@H](O)[C@@H](O)C(=O)O", "O=C(O)C(O)C(O)C(=O)O"),             # multi-chiral tartaric acid
    ("COc1ccc(/C=C/C(=O)O[C@H]2CC[C@@H](O)CC2)cc1", "COc1ccc(C=CC(=O)OC2CCC(O)CC2)cc1"),  # mixed E/Z + chiral
]

TINY_DREAMS_ARGS = {
    "d_fourier": 48,
    "d_peak": 16,
    "n_layers": 2,
    "n_heads": 4,
    "ff_fourier_depth": 1,
    "ff_fourier_d": 32,
    "ff_peak_depth": 1,
    "dropout": 0.0,
    "att_dropout": 0.0,
    "ff_dropout": 0.0,
    "residual_dropout": 0.0,
    "attention_mask_mode": "key",
}

TINY_GRAPHORMER_ARGS = {
    "num_encoder_layers": 2,
    "embedding_dim": 64,
    "ffn_embedding_dim": 128,
    "num_attention_heads": 4,
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
}

CLEAN_TEST_SMILES: list[str] = [
    "O=C(O)c1ccccc1O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CC(=O)Nc1ccc(O)cc1",
    "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "COc1cc(C=O)ccc1O",
    "O=C(O)C=Cc1ccc(O)c(O)c1",
    "COc1cc(C=CC(=O)O)ccc1O",
    "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=C(O)C(N)Cc1ccccc1",
    "O=C(O)C(N)Cc1ccc(O)cc1",
    "O=C(O)C(N)Cc1c[nH]c2ccccc12",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
]


def _make_tiny_pair_model(
    *,
    strip_stereo: bool = False,
    instrument_vocab_size: int = 8,
    structure_kind: str = "hybrid",
    seed: int = 123,
) -> PairModel:
    torch.manual_seed(seed)
    bb = DreamsBackbone(backbone_args(TINY_DREAMS_ARGS))
    se = SpectrumEncoder(
        bb,
        condition_mode="additive",
        use_instrument_token=True,
        instrument_vocab_size=instrument_vocab_size,
        fourier_periods=(2000.0, 4000.0),
    )
    if structure_kind == "hybrid":
        st = HybridStructureEncoder(
            out_dim=64,
            hidden_fp=64,
            hidden_maccs=16,
            hidden_desc=16,
            n_blocks=1,
            swiglu_hidden=64,
            dropout=0.0,
        )
    else:
        from pipeline.isomer_rank.model import FingerprintEncoder

        st = FingerprintEncoder(out_dim=64, hidden=64, dropout=0.0)
    model = PairModel(
        se,
        st,
        vars(backbone_args(TINY_DREAMS_ARGS)),
        mixed_precision=False,
        strip_stereo=strip_stereo,
    )
    # Give conditioning embeddings non-zero distinct weights so instrument/adduct differences are measurable
    with torch.no_grad():
        se.tokens.adduct.weight.normal_(0.0, 0.2)
        if se.tokens.instrument is not None:
            se.tokens.instrument.weight.normal_(0.0, 0.2)
        se.tokens.energy.weight.normal_(0.0, 0.2)
    return model


def _make_tiny_flare_model(
    *,
    strip_stereo: bool = False,
    instrument_vocab_size: int = 8,
    condition_molecule: bool = True,
    seed: int = 123,
) -> FlareMaxSimModel:
    torch.manual_seed(seed)
    model = FlareMaxSimModel.build(
        dreams_args=TINY_DREAMS_ARGS,
        graphormer_args=TINY_GRAPHORMER_ARGS,
        d_int=32,
        proj_kind="res_ln",
        proj_dropout=0.0,
        attention_mask_mode="key",
        use_instrument_token=True,
        instrument_vocab_size=instrument_vocab_size,
        condition_molecule=condition_molecule,
        mol_cond_dim=16,
        strip_stereo=strip_stereo,
        max_scale=400.0,
    )
    with torch.no_grad():
        model.spec_encoder.tokens.adduct.weight.normal_(0.0, 0.2)
        if model.spec_encoder.tokens.instrument is not None:
            model.spec_encoder.tokens.instrument.weight.normal_(0.0, 0.2)
        model.spec_encoder.tokens.energy.weight.normal_(0.0, 0.2)
    return model


def _dummy_spectra_dict(n: int = 2, instrument: str = "timsTOF") -> dict:
    mzs = [np.array([91.05, 119.05, 147.04], dtype=np.float32) for _ in range(n)]
    its = [np.array([0.4, 1.0, 0.6], dtype=np.float32) for _ in range(n)]
    off = np.array([0] + [3 * (i + 1) for i in range(n)], dtype=np.int64)
    return {
        "mol": np.arange(n, dtype=np.int64),
        "off": off,
        "mz": np.concatenate(mzs),
        "it": np.concatenate(its),
        "precursor": np.full(n, 180.08, dtype=np.float64),
        "adduct": ["[M+H]+"] * n,
        "instrument": [instrument] * n,
        "energies": [[20.0, 40.0]] * n,
    }


def _make_synthetic_parquet_env(tmp_path: Path, *, include_stereo_in_sim: bool = True) -> dict[str, Path]:
    rng = np.random.default_rng(31337)
    keys = [f"V31MOLKEY{i:04d}-UHFFFAOYSA-N" for i in range(14)]
    smis = CLEAN_TEST_SMILES[:14]
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("\n".join(keys[:2]) + "\n")

    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    insts = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    lib_rows = []
    for i, (k, s) in enumerate(zip(keys, smis)):
        for j in range(2):
            lib_rows.append(
                {
                    "molecule_key": k,
                    "normalized_smiles": s,
                    "exact_mass": 150.0 + 10.0 * i,
                    "adduct": adducts[(i + j) % len(adducts)],
                    "instrument_class": insts[(i + j) % len(insts)],
                    "collision_energy_ev": None if (i + j) % 3 == 0 else ([20.0, 40.0] if j == 0 else [50.0]),
                    "precursor_mz": 151.0 + 10.0 * i,
                    "ms2_mzs": np.sort(rng.uniform(75.0, 260.0, 8)).astype(np.float32).tolist(),
                    "ms2_normalized_intensities": rng.uniform(0.15, 1.0, 8).astype(np.float32).tolist(),
                    "ingest_lib": "mona",
                    "inchikey14": k[:14],
                }
            )
    lib_p = tmp_path / "combined.parquet"
    pq.write_table(pa.Table.from_pylist(lib_rows), lib_p)

    # Simulated spectra labelled "timsTOF" in parquet (as GLACIER sim_factory writes them!)
    sim_dir = tmp_path / "sim_store"
    sim_dir.mkdir()
    sim_keys = [f"V31SIMKEY{i:04d}-UHFFFAOYSA-N" for i in range(4)]
    sim_smis = [p[0] for p in STEREO_PAIRS[:4]] if include_stereo_in_sim else [p[1] for p in STEREO_PAIRS[:4]]
    sim_mol_p = sim_dir / "simulated_molecules.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"molecule_key": k, "smiles": s, "exact_mass": 140.0 + 15.0 * i}
                for i, (k, s) in enumerate(zip(sim_keys, sim_smis))
            ]
        ),
        sim_mol_p,
    )
    sim_spec_rows = []
    for i, k in enumerate(sim_keys):
        sim_spec_rows.append(
            {
                "molecule_key": k,
                "adduct": "[M+H]+",
                "instrument_class": "timsTOF",  # must be re-tagged to SIMULATED_INSTRUMENT_ID=7!
                "collision_energy_ev": [20.0, 40.0],
                "precursor_mz": 141.0 + 15.0 * i,
                "ms2_mzs": np.sort(rng.uniform(70.0, 220.0, 8)).astype(np.float32).tolist(),
                "ms2_normalized_intensities": rng.uniform(0.1, 1.0, 8).astype(np.float32).tolist(),
            }
        )
    sim_spec_p = sim_dir / "pos_mh.parquet"
    pq.write_table(pa.Table.from_pylist(sim_spec_rows), sim_spec_p)
    sim_man_p = sim_dir / "manifest.json"
    sim_man_p.write_text(
        json.dumps(
            {
                "molecules_table": {"path": str(sim_mol_p)},
                "datasets": {"pos_mh": {"path": str(sim_spec_p)}},
            }
        )
    )

    # Validation panel with chiral decoys + achiral answers
    val_rows = []
    for i, (k, s) in enumerate(zip(keys[2:], smis[2:])):
        val_rows.append({"molecule_key": k, "candidate_key": k, "smiles": s, "is_answer": True})
        val_rows.append(
            {
                "molecule_key": k,
                "candidate_key": f"V31VALDEC{i:04d}-UHFFFAOYSA-N",
                "smiles": STEREO_PAIRS[i % len(STEREO_PAIRS)][0],
                "is_answer": False,
            }
        )
    val_p = tmp_path / "val_panel.parquet"
    pq.write_table(pa.Table.from_pylist(val_rows), val_p)

    return {
        "library": lib_p,
        "banned": banned_p,
        "sim_manifest": sim_man_p,
        "val_panel": val_p,
    }


# ---------------------------------------------------------------------------------------------------
# 1. Ranker v3.1 Stereo-Invariance (Descriptors, Fingerprints, Checkpoint Metadata & Contrastive Scorer)
# ---------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_ranker_v31_stereo_invariance_and_legacy_parity(tmp_path: Path):
    chiral_list = [c for c, _ in STEREO_PAIRS]
    achiral_list = [a for _, a in STEREO_PAIRS]

    # Helper canonicalization removes @, @@, /, \ identically
    for c, a in STEREO_PAIRS:
        sc = fp.strip_stereo_smiles(c)
        sa = fp.strip_stereo_smiles(a)
        assert sc == sa and sc != ""
        assert "@" not in sc and "/" not in sc and "\\" not in sc

    # Sparse Morgan fingerprints: bit-identical when strip_stereo=True
    sp_c = fp.fingerprints(chiral_list, processes=1, strip_stereo=True)
    sp_a = fp.fingerprints(achiral_list, processes=1, strip_stereo=True)
    assert np.array_equal(sp_c.ok, sp_a.ok) and sp_c.ok.all()
    assert np.array_equal(sp_c.offsets, sp_a.offsets)
    assert np.array_equal(sp_c.idx, sp_a.idx)
    assert np.array_equal(sp_c.cnt, sp_a.cnt)

    # Hybrid features: bit-identical when strip_stereo=True AND stereo-mark descriptors explicitly zeroed
    hy_c_strip = fp.hybrid_fingerprints(chiral_list, processes=1, strip_stereo=True)
    hy_a_strip = fp.hybrid_fingerprints(achiral_list, processes=1, strip_stereo=True)
    assert np.array_equal(hy_c_strip.dense(), hy_a_strip.dense())
    assert np.all(hy_c_strip.desc[:, 27] == 0.0), "n_unspec descriptor (col 27) must be 0 when strip_stereo=True"
    assert np.all(hy_c_strip.desc[:, 28] == 0.0), "spec_stereo_frac descriptor (col 28) must be 0 when strip_stereo=True"

    # Legacy strip_stereo=False preserves stereo-mark sensitivity on chiral SMILES
    hy_c_leg = fp.hybrid_fingerprints(chiral_list, processes=1, strip_stereo=False)
    hy_a_leg = fp.hybrid_fingerprints(achiral_list, processes=1, strip_stereo=False)
    assert not np.array_equal(hy_c_leg.desc, hy_a_leg.desc), "legacy strip_stereo=False must keep legacy chiral descriptors"
    assert float(hy_c_leg.desc[0, 28]) > 0.0 and float(hy_a_leg.desc[0, 28]) == 0.0

    # PairModel checkpoint roundtrip + contrastive.cosines automatic metadata honoring + mixed ensemble parity
    m_v31 = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=11)
    m_leg = _make_tiny_pair_model(strip_stereo=False, instrument_vocab_size=7, seed=22)
    p_v31 = tmp_path / "ranker_v31.pt"
    p_leg = tmp_path / "ranker_legacy.pt"
    m_v31.save(p_v31, config={"run_name": "v31"})
    m_leg.save(p_leg, config={"run_name": "leg"})

    # Strip new metadata keys from legacy checkpoint to simulate an old checkpoint on disk
    raw_leg = torch.load(p_leg, map_location="cpu", weights_only=True)
    raw_leg.pop("strip_stereo", None)
    raw_leg.pop("instrument_vocab_size", None)
    raw_leg.pop("use_simulated_inst_token", None)
    torch.save(raw_leg, p_leg)

    rk_v31 = contrastive.Ranker(p_v31, device="cpu", log=lambda *_: None)
    rk_leg = contrastive.Ranker(p_leg, device="cpu", log=lambda *_: None)
    assert rk_v31.strip_stereo is True and rk_v31.instrument_vocab_size == 8 and rk_v31.use_simulated_inst_token is True
    assert rk_leg.strip_stereo is False and rk_leg.instrument_vocab_size == 7 and rk_leg.use_simulated_inst_token is False

    spec = _dummy_spectra_dict(n=1)
    cand_smis = [STEREO_PAIRS[0][0], STEREO_PAIRS[0][1], STEREO_PAIRS[5][0], STEREO_PAIRS[5][1]]
    mol_idx = np.zeros(len(cand_smis), dtype=np.int64)
    key_codes = np.arange(len(cand_smis), dtype=np.int64)
    smi_fn = lambda codes: [cand_smis[int(c)] for c in codes]

    res_v31 = contrastive.cosines(rk_v31, mol_idx, key_codes, smi_fn, spec, n_molecules=1, processes=1, prefetch=False, log=lambda *_: None)
    assert abs(float(res_v31["cosine"][0] - res_v31["cosine"][1])) == 0.0
    assert abs(float(res_v31["cosine"][2] - res_v31["cosine"][3])) == 0.0

    # Legacy checkpoint keeps stereo-sensitive score unless caller explicitly passes strip_stereo=True
    res_leg = contrastive.cosines(rk_leg, mol_idx, key_codes, smi_fn, spec, n_molecules=1, processes=1, prefetch=False, log=lambda *_: None)
    assert abs(float(res_leg["cosine"][0] - res_leg["cosine"][1])) > 1e-6
    res_leg_forced = contrastive.cosines(
        rk_leg, mol_idx, key_codes, smi_fn, spec, n_molecules=1, processes=1, prefetch=False, strip_stereo=True, log=lambda *_: None
    )
    assert abs(float(res_leg_forced["cosine"][0] - res_leg_forced["cosine"][1])) == 0.0

    # Mixed [legacy, v3.1] ensemble via cosines_of_several matches individual cosines bit-for-bit
    res_mix = contrastive.cosines_of_several(
        [rk_leg, rk_v31], mol_idx, key_codes, smi_fn, spec, n_molecules=1, processes=1, log=lambda *_: None
    )
    assert np.allclose(res_mix[0]["cosine"], res_leg["cosine"], atol=1e-6)
    assert np.allclose(res_mix[1]["cosine"], res_v31["cosine"], atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# 2. Ranker v3.1 HybridFeatureCache Schema & Mismatch Safety
# ---------------------------------------------------------------------------------------------------


def test_ranker_v31_hybrid_cache_stereo_safety(tmp_path: Path):
    # Save a legacy unstripped cache AND strip "strip_stereo" from a copy's header to simulate an older file
    smis = [p[1] for p in STEREO_PAIRS]  # achiral SMILES in cache
    legacy_p = tmp_path / "legacy_unstripped.v1.zst"
    hc.save_hybrid_cache(legacy_p, smis, fp.hybrid_fingerprints(smis, processes=1, strip_stereo=False), strip_stereo=False)

    # Create an untagged legacy cache (no "strip_stereo" key in JSON header)
    untagged_p = tmp_path / "untagged_legacy.v1.zst"
    raw = legacy_p.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[8:16])
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    hdr.pop("strip_stereo", None)
    hdr.pop("feature_schema", None)
    new_hdr = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    untagged_p.write_bytes(raw[:8] + struct.pack("<Q", len(new_hdr)) + new_hdr + raw[16 + hlen :])

    # Loading either unstripped or untagged cache with expected_strip_stereo=True MUST fail fast!
    for bad_p in (legacy_p, untagged_p):
        with pytest.raises(ValueError, match="stereo-stripping mismatch"):
            hc.HybridFeatureCache.load(bad_p, expected_strip_stereo=True)
        with pytest.raises(ValueError, match="stereo-stripping mismatch"):
            colab_ranker_v3.resolve_local_hybrid_cache(str(bad_p), expected_strip_stereo=True)

    loaded_leg = hc.HybridFeatureCache.load(legacy_p, expected_strip_stereo=False)
    assert loaded_leg.strip_stereo is False
    with pytest.raises(ValueError, match="strip_stereo=True"):
        loaded_leg.lookup(smis, strip_stereo=True, fallback_processes=1)

    # train_ranker_v3 must refuse stale non-stripped cache when cfg.strip_stereo=True
    env = _make_synthetic_parquet_env(tmp_path)
    bad_cfg = train_ranker_v3.TrainConfig(
        run_name="rk_bad_cache",
        library=str(env["library"]),
        banned_keys=str(env["banned"]),
        hybrid_cache=str(legacy_p),
        out_dir=str(tmp_path / "out_bad_cache"),
        strip_stereo=True,
        processes=1,
        device="cpu",
        tiny_model_test=True,
    )
    with pytest.raises(ValueError, match="stereo-stripping mismatch"):
        train_ranker_v3.train(bad_cfg)

    # Build a clean v3.1 stereo-stripped cache via build_hybrid_cache
    comb_p = tmp_path / "c_src.parquet"
    pq.write_table(pa.table({"normalized_smiles": smis}), comb_p)
    v31_cache_p = tmp_path / "v31_nostereo.v1.zst"
    sidecar = build_hybrid_cache.build_cache(
        combined=str(comb_p),
        out=v31_cache_p,
        processes=1,
        strip_stereo=True,
        log=lambda *_: None,
    )
    assert sidecar["strip_stereo"] is True
    hdr_v31 = hc.read_hybrid_cache_header(v31_cache_p)
    assert hdr_v31["strip_stereo"] is True and hdr_v31["feature_schema"] == "hybrid_v1_nostereo"

    v31_cache = hc.HybridFeatureCache.load(v31_cache_p, expected_strip_stereo=True)
    # Query achiral (100% cache hit) vs chiral (100% live miss fallback): MUST be bit-identical!
    got_achiral = v31_cache.lookup([p[1] for p in STEREO_PAIRS], strip_stereo=True, fallback_processes=1)
    got_chiral = v31_cache.lookup([p[0] for p in STEREO_PAIRS], strip_stereo=True, fallback_processes=1)
    assert np.array_equal(got_achiral.dense(), got_chiral.dense())


# ---------------------------------------------------------------------------------------------------
# 3. FLARE v3.1 Stereo-Invariance, Scorer Metadata, Mixed Ensemble & PipelineConfig
# ---------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_flare_v31_stereo_invariance_scorer_and_config(tmp_path: Path):
    # Graph featurization: bit-identical across both canonicalized=False and canonicalized=True when strip_stereo=True
    for canon in (False, True):
        for chiral, achiral in STEREO_PAIRS:
            gc = gd.featurize_compact_graph(chiral, canonicalized=canon, strip_stereo=True)
            ga = gd.featurize_compact_graph(achiral, canonicalized=canon, strip_stereo=True)
            assert gc is not None and ga is not None
            assert gc["num_atoms"] == ga["num_atoms"]
            for k in ("x", "degree", "spatial_pos", "bond_feats", "path_edge_idx"):
                assert np.array_equal(gc[k], ga[k]), f"FLARE graph mismatch on {k} for {chiral} vs {achiral} (canon={canon})"

    # Legacy strip_stereo=False preserves chirality/bond-stereo bits in _features.py
    gc_leg = gd.featurize_compact_graph(STEREO_PAIRS[0][0], strip_stereo=False)
    ga_leg = gd.featurize_compact_graph(STEREO_PAIRS[0][1], strip_stereo=False)
    assert gc_leg is not None and ga_leg is not None
    assert not np.array_equal(gc_leg["x"], ga_leg["x"]), "legacy FLARE features should retain chiral atom bits"

    # Model save/load + flare.scorer.score_shortlist + score_shortlist_multi mixed legacy+v3.1
    f_v31 = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, seed=31)
    f_leg = _make_tiny_flare_model(strip_stereo=False, instrument_vocab_size=7, seed=41)
    p_v31 = tmp_path / "flare_v31.pt"
    p_leg = tmp_path / "flare_legacy.pt"
    f_v31.save(p_v31, config={"run_name": "fv31"})
    f_leg.save(p_leg, config={"run_name": "fleg"})

    # Simulate pre-v3.1 checkpoint without strip_stereo / instrument_vocab_size keys
    raw_leg = torch.load(p_leg, map_location="cpu", weights_only=True)
    raw_leg.pop("strip_stereo", None)
    raw_leg.pop("instrument_vocab_size", None)
    raw_leg.pop("use_simulated_inst_token", None)
    torch.save(raw_leg, p_leg)

    m_v31_ld, _ = FlareMaxSimModel.load(p_v31, device="cpu")
    m_leg_ld, _ = FlareMaxSimModel.load(p_leg, device="cpu")
    assert m_v31_ld.strip_stereo is True and m_v31_ld.instrument_vocab_size == 8
    assert m_leg_ld.strip_stereo is False and m_leg_ld.instrument_vocab_size == 7

    spec = _dummy_spectra_dict(n=1, instrument="timsTOF")
    cand_smis = [STEREO_PAIRS[0][0], STEREO_PAIRS[0][1], STEREO_PAIRS[5][0], STEREO_PAIRS[5][1]]
    mol_idx = np.zeros(len(cand_smis), dtype=np.int64)
    key_codes = np.arange(len(cand_smis), dtype=np.int64)

    out_v31 = flare_scorer.score_shortlist(
        p_v31, mol_idx, key_codes, cand_smis, spec, n_molecules=1, device="cpu", processes=1, log=lambda *_: None
    )
    assert out_v31["info"]["strip_stereo"] is True
    assert abs(float(out_v31["flare_score"][0] - out_v31["flare_score"][1])) == 0.0
    assert abs(float(out_v31["flare_score"][2] - out_v31["flare_score"][3])) == 0.0

    # Legacy checkpoint keeps chiral diff unless caller passes strip_stereo=True
    out_leg = flare_scorer.score_shortlist(
        p_leg, mol_idx, key_codes, cand_smis, spec, n_molecules=1, device="cpu", processes=1, log=lambda *_: None
    )
    assert out_leg["info"]["strip_stereo"] is False
    assert abs(float(out_leg["flare_score"][0] - out_leg["flare_score"][1])) > 1e-6

    out_leg_forced = flare_scorer.score_shortlist(
        p_leg, mol_idx, key_codes, cand_smis, spec, n_molecules=1, device="cpu", processes=1, strip_stereo=True, log=lambda *_: None
    )
    assert out_leg_forced["info"]["strip_stereo"] is True
    assert abs(float(out_leg_forced["flare_score"][0] - out_leg_forced["flare_score"][1])) == 0.0

    # Mixed [legacy, v3.1] score_shortlist_multi honors each checkpoint's own strip_stereo independently!
    out_mix = flare_scorer.score_shortlist_multi(
        [p_leg, p_v31], mol_idx, key_codes, cand_smis, spec, n_molecules=1, device="cpu", processes=1, log=lambda *_: None
    )
    assert np.allclose(out_mix[0]["flare_score"], out_leg["flare_score"], atol=1e-6)
    assert np.allclose(out_mix[1]["flare_score"], out_v31["flare_score"], atol=1e-6)

    # PipelineConfig single-source-of-truth option validation
    with pytest.raises(ValueError, match="require --flare"):
        PipelineConfig(flare_strip_stereo=True).validate(resolve_paths=False)
    cfg_ok = PipelineConfig(
        flare_checkpoint="dummy_flare.pt", flare_strip_stereo=True, flare_instrument_override="unknown"
    ).validate(resolve_paths=False)
    assert cfg_ok.flare_strip_stereo is True and cfg_ok.flare_instrument_override == "unknown"
    assert set(FLARE_INSTRUMENTS) == {
        "unknown", "timsTOF", "Orbitrap", "QTOF", "timsTOF->QTOF", "timsTOF->unknown",
    }
    assert feat.VALID_INSTRUMENT_OVERRIDES == FLARE_INSTRUMENTS
    with pytest.raises(ValueError, match="flare_instrument_override"):
        PipelineConfig(
            flare_checkpoint="dummy_flare.pt", flare_instrument_override="invalid_instrument"
        ).validate(resolve_paths=False)


# ---------------------------------------------------------------------------------------------------
# 4. Simulated-timsTOF Instrument-Token Isolation (FLARE v3.1 + Ranker v3.1) & Backward Compatibility
# ---------------------------------------------------------------------------------------------------


def test_simulated_instrument_token_isolation_and_compat(tmp_path: Path):
    assert feat.SIMULATED_INSTRUMENT_ID == 7
    assert feat.INSTRUMENT_VOCAB_V31[7] == "simulated_timsTOF"
    assert feat.VOCAB_SIZES["instrument"] == 7 and feat.VOCAB_SIZES_V31["instrument"] == 8
    assert feat.instrument_id("simulated_timsTOF", allow_simulated=False) == feat.UNKNOWN_ID["instrument"]
    assert feat.instrument_id("simulated_timsTOF", allow_simulated=True) == 7

    # drop_conditions preserves index 7 while dropping real instruments (0, 1, 2) to unknown (6)
    rng = np.random.default_rng(99)
    n = 400
    ad = np.zeros(n, dtype=np.int64)
    inst = np.array([0] * 100 + [1] * 100 + [7] * 200, dtype=np.int64)
    en = np.zeros((n, feat.N_ENERGY_BINS + 1), dtype=np.uint8)
    en[:, 4] = 1
    _, inst_d, _ = flare_data.drop_conditions(
        ad, inst, en, p=0.5, rng=rng, p_energy=0.5, preserve_instrument_ids=(feat.SIMULATED_INSTRUMENT_ID,)
    )
    assert np.all(inst_d[200:] == 7), "simulated_timsTOF (7) must NEVER be dropped to unknown (6)!"
    real_dropped = int((inst_d[:200] == feat.UNKNOWN_ID["instrument"]).sum())
    assert 60 <= real_dropped <= 140, f"expected ~100 dropped real rows at p=0.5, got {real_dropped}"

    # End-to-end check on BOTH FlareV3TrainingData AND RankerV3TrainingData
    env = _make_synthetic_parquet_env(tmp_path, include_stereo_in_sim=True)

    f_cfg = train_flare_v3.TrainConfig(
        run_name="fv31_iso",
        library=str(env["library"]),
        banned_keys=str(env["banned"]),
        simulated_manifests=str(env["sim_manifest"]),
        val_exact_formula_panel=str(env["val_panel"]),
        out_dir=str(tmp_path / "out_f_iso"),
        n_val_molecules=2,
        strip_stereo=True,
        use_instrument_token=True,
        use_simulated_inst_token=True,
        verify_sim_simulable=False,
        workers=1,
    )
    f_data = train_flare_v3.FlareV3TrainingData(f_cfg, log=lambda *_: None)
    assert f_data.n_library_train > 0 and f_data.n_train > f_data.n_library_train
    real_rows_f = np.concatenate([r for r in f_data.rows[: f_data.n_library_train] if len(r)])
    sim_rows_f = np.concatenate([r for r in f_data.rows[f_data.n_library_train : f_data.n_train] if len(r)])
    assert np.all(f_data.store.instrument[sim_rows_f] == 7), "100% of FLARE simulated rows must use token 7!"
    assert np.all(f_data.store.instrument[real_rows_f] != 7), "0% of FLARE real rows may use token 7!"
    assert not any("@" in s or "/" in s or "\\" in s for s in f_data.smiles), "FLARE train SMILES must be stereo-stripped!"
    assert not any("@" in s or "/" in s or "\\" in s for s in f_data.val_cand_smiles), "FLARE val cands must be stereo-stripped!"

    r_cfg = train_ranker_v3.TrainConfig(
        run_name="rv31_iso",
        library=str(env["library"]),
        banned_keys=str(env["banned"]),
        simulated_manifests=str(env["sim_manifest"]),
        val_exact_formula_panel=str(env["val_panel"]),
        out_dir=str(tmp_path / "out_r_iso"),
        n_val_molecules=2,
        strip_stereo=True,
        use_instrument_token=True,
        use_simulated_inst_token=True,
        processes=1,
    )
    r_data = train_ranker_v3.RankerV3TrainingData(r_cfg, log=lambda *_: None)
    real_rows_r = np.concatenate([r for r in r_data.rows[: r_data.n_library_train] if len(r)])
    sim_rows_r = np.concatenate([r for r in r_data.rows[r_data.n_library_train : r_data.n_train] if len(r)])
    assert np.all(r_data.store.instrument[sim_rows_r] == 7), "100% of Ranker simulated rows must use token 7!"
    assert np.all(r_data.store.instrument[real_rows_r] != 7), "0% of Ranker real rows may use token 7!"

    # Warm-start 7-token Ranker checkpoint -> 8-token FLARE v3.1 SpectrumEncoder cleanly zero-extends row 7
    rk7 = _make_tiny_pair_model(strip_stereo=False, instrument_vocab_size=7, seed=7)
    rk7_p = tmp_path / "rk7.pt"
    rk7.save(rk7_p)
    f8 = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, seed=8)
    f8.spec_encoder.init_from_ranker_checkpoint(rk7_p)
    src_w = rk7.spectrum_encoder.tokens.instrument.weight.detach()
    dst_w = f8.spec_encoder.tokens.instrument.weight.detach()
    assert dst_w.shape == (8, src_w.shape[1])
    assert torch.allclose(dst_w[:7], src_w, atol=1e-6)
    assert float(dst_w[7].abs().max().item()) == 0.0

    # Runtime instrument_override works cleanly and rejects invalid names
    f8_p = tmp_path / "f8_ov.pt"
    f8.save(f8_p)
    spec = _dummy_spectra_dict(n=1, instrument="timsTOF")
    cands = [CLEAN_TEST_SMILES[0], CLEAN_TEST_SMILES[1]]
    m_idx = np.zeros(2, dtype=np.int64)
    k_cod = np.arange(2, dtype=np.int64)
    s_tims = flare_scorer.score_shortlist(
        f8_p, m_idx, k_cod, cands, spec, n_molecules=1, device="cpu", processes=1, instrument_override="timsTOF", log=lambda *_: None
    )
    s_unk = flare_scorer.score_shortlist(
        f8_p, m_idx, k_cod, cands, spec, n_molecules=1, device="cpu", processes=1, instrument_override="unknown", log=lambda *_: None
    )
    assert not np.allclose(s_tims["flare_score"], s_unk["flare_score"])
    with pytest.raises(ValueError, match="instrument_override"):
        flare_scorer.score_shortlist(
            f8_p, m_idx, k_cod, cands, spec, n_molecules=1, device="cpu", processes=1, instrument_override="bogus", log=lambda *_: None
        )


# ---------------------------------------------------------------------------------------------------
# 5. Null / Stepped CE Train-Inference Alignment & Conditioning Gradient Flow (Ranker + FLARE)
# ---------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_null_stepped_ce_alignment_and_conditioning_gradient_flow():
    # Null, empty, NaN, scalar, single-element, stepped collision energies
    ce_cases = [None, [], [float("nan")], 20.0, [20.0], [20.0, 40.0, 60.0]]
    expected_emh = [feat.energy_multihot(c) for c in ce_cases]
    assert expected_emh[0][feat.ENERGY_UNKNOWN] == 1.0 and expected_emh[0].sum() == 1.0
    assert np.array_equal(expected_emh[0], expected_emh[1])
    assert np.array_equal(expected_emh[0], expected_emh[2])
    assert np.array_equal(expected_emh[3], expected_emh[4])
    assert expected_emh[5].sum() == 3.0 and expected_emh[5][feat.ENERGY_UNKNOWN] == 0.0

    # SpectrumStore.from_arrow vs contrastive query_batch vs flare.scorer._build_spectrum_conditions
    list_ce_cases = [None, [], [float("nan")], [20.0], [20.0, 40.0, 60.0]]
    n = len(list_ce_cases)
    tbl = pa.Table.from_pylist(
        [
            {
                "molecule_key": f"CEKEY{i}",
                "adduct": "[M+H]+",
                "instrument_class": "timsTOF",
                "collision_energy_ev": list_ce_cases[i],
                "precursor_mz": 180.0,
                "ms2_mzs": [90.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
            for i in range(n)
        ]
    )
    st = flare_data.SpectrumStore.from_arrow(tbl, {f"CEKEY{i}": i for i in range(n)})
    qb = feat.query_batch(
        [np.array([90.0, 120.0], np.float32)] * n,
        [np.array([0.5, 1.0], np.float32)] * n,
        [180.0] * n,
        ["[M+H]+"] * n,
        ["timsTOF"] * n,
        list_ce_cases,
    )
    scid, _, _, u_en = flare_scorer._build_spectrum_conditions(["[M+H]+"] * n, ["timsTOF"] * n, list_ce_cases)
    for i in range(n):
        ref = feat.energy_multihot(list_ce_cases[i])
        assert np.array_equal(st.energy[i], ref)
        assert np.array_equal(qb.energy[i].numpy(), ref)
        assert np.array_equal(u_en[scid[i]].numpy(), ref)

    # Gradient flow across ALL conditioning tables (adduct incl. unknown, instrument incl. 0/1/2/6/7, energy incl. unknown/single/stepped)
    ad_ids = torch.tensor(
        [
            feat.adduct_id("[M+H]+"),
            feat.adduct_id("[M-H]-"),
            feat.adduct_id("[M+CH2O2-H]-"),
            feat.adduct_id("[M+Na]+"),
            feat.UNKNOWN_ID["adduct"],
        ],
        dtype=torch.long,
    )
    in_ids = torch.tensor([0, 1, 2, feat.UNKNOWN_ID["instrument"], feat.SIMULATED_INSTRUMENT_ID], dtype=torch.long)
    en_mat = torch.from_numpy(
        np.stack(
            [
                feat.energy_multihot(None),
                feat.energy_multihot([20.0]),
                feat.energy_multihot([40.0]),
                feat.energy_multihot([20.0, 40.0, 60.0]),
                feat.energy_multihot(None),
            ]
        )
    )
    touched_en_cols = sorted(np.flatnonzero(en_mat.numpy().any(axis=0)).tolist())
    assert feat.ENERGY_UNKNOWN in touched_en_cols

    # Ranker v3.1 gradient flow (1 step)
    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=101)
    rk.train()
    B = len(ad_ids)
    spec_arr = np.zeros((B, feat.N_PEAKS + 1, 2), dtype=np.float32)
    spec_arr[:, 0, 0] = 210.0
    spec_arr[:, 0, 1] = feat.PRECURSOR_INTENSITY
    for i in range(B):
        spec_arr[i, 1:7, 0] = np.linspace(80.0 + 3.0 * i, 200.0, 6)
        spec_arr[i, 1:7, 1] = np.linspace(0.25, 1.0, 6)
    spec_batch = feat.Batch(
        spec=torch.from_numpy(spec_arr),
        adduct=ad_ids,
        instrument=in_ids,
        energy=en_mat.float(),
    )
    mol_x = torch.from_numpy(fp.hybrid_fingerprints(CLEAN_TEST_SMILES[:B], processes=1, strip_stereo=True).dense())
    z_s = rk.encode_spectra(spec_batch)
    z_m = rk.encode_structures(mol_x)
    loss_rk, _ = train_ranker_v3.symmetric_infonce(z_s, z_m, torch.tensor(0.05))
    loss_rk.backward()

    for name, w, idxs in (
        ("ranker.adduct", rk.spectrum_encoder.tokens.adduct.weight, ad_ids.tolist()),
        ("ranker.instrument", rk.spectrum_encoder.tokens.instrument.weight, in_ids.tolist()),
        ("ranker.energy", rk.spectrum_encoder.tokens.energy.weight, touched_en_cols),
    ):
        assert w.grad is not None and torch.isfinite(w.grad).all(), f"{name} missing/non-finite grad"
        for idx in set(idxs):
            gn = float(w.grad[idx].norm().item())
            assert gn > 0.0, f"{name}[{idx}] received zero gradient!"

    # FLARE v3.1 gradient flow (2 steps so zero-init output FiLM linear layer becomes non-zero after step 1 and propagates to out_* tables on step 2!)
    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=202)
    fl.train()
    opt = torch.optim.AdamW(fl.parameters(), lr=1e-2)
    gb = gd.collate_compact_graphs([gd.featurize_compact_graph(s, strip_stereo=True) for s in CLEAN_TEST_SMILES[:B]])
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        so = fl.encode_spectra(spec_batch)
        mo = fl.encode_molecules(gb, adduct=ad_ids, instrument=in_ids, energy=en_mat.float())
        loss_fl, _ = fl.contrastive_loss(so, mo, mask_mismatched_conditions=False)
        loss_fl.backward()
        if step_i == 0:
            opt.step()

    mc = fl.mol_encoder.conditioner
    assert mc is not None
    for name, w, idxs in (
        ("flare.spec.adduct", fl.spec_encoder.tokens.adduct.weight, ad_ids.tolist()),
        ("flare.spec.instrument", fl.spec_encoder.tokens.instrument.weight, in_ids.tolist()),
        ("flare.spec.energy", fl.spec_encoder.tokens.energy.weight, touched_en_cols),
        ("flare.mol.in_adduct", mc.in_adduct.weight, ad_ids.tolist()),
        ("flare.mol.in_instrument", mc.in_instrument.weight, in_ids.tolist()),
        ("flare.mol.in_energy", mc.in_energy.weight, touched_en_cols),
        ("flare.mol.out_adduct", mc.out_adduct.weight, ad_ids.tolist()),
        ("flare.mol.out_instrument", mc.out_instrument.weight, in_ids.tolist()),
        ("flare.mol.out_energy", mc.out_energy.weight, touched_en_cols),
    ):
        assert w.grad is not None and torch.isfinite(w.grad).all(), f"{name} missing/non-finite grad"
        for idx in set(idxs):
            gn = float(w.grad[idx].norm().item())
            assert gn > 0.0, f"{name}[{idx}] received zero gradient!"


# ---------------------------------------------------------------------------------------------------
# 6. Fail-Closed Banned-Key Safeguards
# ---------------------------------------------------------------------------------------------------


def test_banned_key_safeguards_fail_closed(tmp_path: Path):
    # Missing key file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Required key exclusion file not found"):
        flare_data.read_key_file(tmp_path / "does_not_exist.txt", required=True)

    # build_banned_key_set fails closed if ANY holdout file or identity_registry is missing
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "exclude_keys.txt").write_text("EXCLKEY0000001-UHFFFAOYSA-N\n")
    (frozen / "exclude_alias_keys.txt").write_text("ALIASKEY000001-UHFFFAOYSA-N\n")
    (frozen / "final_slice_t1.txt").write_text("t1_id_0001\n")
    (frozen / "tier1.json").write_text(
        json.dumps({"molecules": {"t1_id_0001": {"molecule_key": "FINALSLICE0001-UHFFFAOYSA-N"}}})
    )
    (frozen / "alias_keys_t1.json").write_text(json.dumps({}))

    # Missing identity_registry.parquet -> MUST raise FileNotFoundError (never silently skip!)
    with pytest.raises(FileNotFoundError, match="identity_registry.parquet not found"):
        flare_data.build_banned_key_set(frozen, tmp_path / "missing_registry.parquet", require_identity_registry=True)

    # Missing final_slice_t1.txt -> MUST raise FileNotFoundError!
    reg_p = tmp_path / "identity_registry.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"key": "CASMI22KEY0001-UHFFFAOYSA-N", "datasets": "casmi2022_transfer", "protected_group": False},
                {"key": "CASMI17KEY0001-UHFFFAOYSA-N", "datasets": "casmi2017", "protected_group": False},
                {"key": "ENVEDAKEY00001-UHFFFAOYSA-N", "datasets": "enveda_natural_products", "protected_group": True},
                {"key": "TIMSKEY0000001-UHFFFAOYSA-N", "datasets": "timsbench_plant_standards", "protected_group": True},
            ]
        ),
        reg_p,
    )
    (frozen / "final_slice_t1.txt").unlink()
    with pytest.raises(FileNotFoundError, match="final_slice_t1.txt"):
        flare_data.build_banned_key_set(frozen, reg_p, require_identity_registry=True)

    # Restore final_slice_t1.txt -> succeeds and verify_banned_keys_cover_holdouts enforces 100% coverage!
    (frozen / "final_slice_t1.txt").write_text("t1_id_0001\n")
    full_banned, counts = flare_data.build_banned_key_set(frozen, reg_p, require_identity_registry=True)
    assert counts["protected_final_slice_t1"] == 1 and counts["identity_registry_banned"] == 4
    cov = flare_data.verify_banned_keys_cover_holdouts(full_banned, frozen_dir=frozen, identity_registry_path=reg_p)
    assert cov["missing_full"] == 0 and cov["missing_14"] == 0

    # Drop a single CASMI 2022 key -> MUST raise RuntimeError!
    incomplete = set(full_banned) - {"CASMI22KEY0001-UHFFFAOYSA-N", "CASMI22KEY0001"}
    with pytest.raises(RuntimeError, match="incomplete against holdouts"):
        flare_data.verify_banned_keys_cover_holdouts(incomplete, frozen_dir=frozen, identity_registry_path=reg_p)

    # Drop final_slice_t1 key -> MUST raise RuntimeError!
    incomplete2 = set(full_banned) - {"FINALSLICE0001-UHFFFAOYSA-N"}
    with pytest.raises(RuntimeError, match="incomplete against holdouts"):
        flare_data.verify_banned_keys_cover_holdouts(incomplete2, frozen_dir=frozen, identity_registry_path=reg_p)

    # Dynamic resolve_identity_registry_path fails closed on missing eval root
    with pytest.raises(FileNotFoundError):
        flare_data.resolve_identity_registry_path(tmp_path / "no_eval_root")

    # If the real repo's banned_keys_flare_v2.txt and evaluation index exist, verify 0 holdout gaps!
    real_banned = colab_flare_v3.DEFAULT_BANNED
    if real_banned.is_file():
        audit = colab_flare_v3.verify_local_banned_keys(real_banned)
        if audit["holdouts_verified"]:
            assert audit["missing_full"] == 0 and audit["missing_14"] == 0

    # Explicit missing prep paths fail fast in both trainers
    env = _make_synthetic_parquet_env(tmp_path)
    with pytest.raises(FileNotFoundError):
        train_ranker_v3.RankerV3TrainingData(
            train_ranker_v3.TrainConfig(
                library=str(env["library"]),
                banned_keys=str(tmp_path / "missing_banned.txt"),
                processes=1,
            ),
            log=lambda *_: None,
        )
    with pytest.raises(FileNotFoundError):
        train_flare_v3.FlareV3TrainingData(
            train_flare_v3.TrainConfig(
                library=str(env["library"]),
                banned_keys=str(env["banned"]),
                val_exact_formula_panel=str(tmp_path / "missing_val_panel.parquet"),
                workers=1,
            ),
            log=lambda *_: None,
        )


# ---------------------------------------------------------------------------------------------------
# 7. Hard-Failing ML/DL Health Gates (Direct Unit + End-to-End Quarantine on BOTH Trainers)
# ---------------------------------------------------------------------------------------------------


def test_health_gates_direct_checks_ranker_and_flare():
    # --- Ranker v3.1 health gate ---
    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=55)
    r_cfg = train_ranker_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    healthy_mv_r = {
        "dreams_layer_1": {"rel_l2": 0.05},
        "structure_encoder": {"rel_l2": 0.12},
        "probe_adduct_unknown_l2": 0.25,
        "probe_instrument_unknown_l2": 0.20,
    }
    ok_temp = train_ranker_v3.Temperature(0.025, learn=True, min_temp=0.003, max_temp=0.5)
    hg_ok = train_ranker_v3.evaluate_ranker_health_gate(rk, ok_temp, healthy_mv_r, best_epoch=8, completed_epochs=10, cfg=r_cfg)
    assert hg_ok["health_gate_passed"] is True and hg_ok["health_gate_failures"] == []

    # <1% movement on unfrozen DreaMS + structure_encoder
    bad_mv_r = dict(healthy_mv_r, dreams_layer_1={"rel_l2": 0.005}, structure_encoder={"rel_l2": 0.002})
    hg_mv = train_ranker_v3.evaluate_ranker_health_gate(rk, ok_temp, bad_mv_r, best_epoch=8, completed_epochs=10, cfg=r_cfg)
    assert not hg_mv["health_gate_passed"]
    assert "unfrozen_moved_ge_1pct" in hg_mv["health_gate_failures"]
    assert "structure_encoder_moved_ge_1pct" in hg_mv["health_gate_failures"]

    # Scalar within 5% of floor OR ceiling
    for bad_t in (0.00305, 0.485):
        hg_t = train_ranker_v3.evaluate_ranker_health_gate(
            rk, train_ranker_v3.Temperature(bad_t, learn=True, min_temp=0.003, max_temp=0.5),
            healthy_mv_r, best_epoch=8, completed_epochs=10, cfg=r_cfg,
        )
        assert "scalar_unclamped" in hg_t["health_gate_failures"]

    # Single dead row in instrument embedding (while table norm >> 0!) MUST be caught!
    with torch.no_grad():
        rk.spectrum_encoder.tokens.instrument.weight[7].zero_()
    hg_dead_r = train_ranker_v3.evaluate_ranker_health_gate(rk, ok_temp, healthy_mv_r, best_epoch=8, completed_epochs=10, cfg=r_cfg)
    assert not hg_dead_r["health_gate_passed"]
    assert "conditioning_rows_live" in hg_dead_r["health_gate_failures"]
    assert hg_dead_r["conditioning_row_checks"]["tokens.instrument"]["dead_rows"] == [7]

    # --- FLARE v3.1 health gate ---
    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=66)
    with torch.no_grad():
        # Populate conditioner rows & healthy scalars away from bounds
        mc = fl.mol_encoder.conditioner
        assert mc is not None
        for emb in (mc.in_adduct, mc.in_energy, mc.in_instrument, mc.out_adduct, mc.out_energy, mc.out_instrument):
            emb.weight.normal_(0.0, 0.15)
        fl.scorer.log_scale.fill_(math.log(50.0))
        fl.scorer.alpha_logit.fill_(0.0)   # alpha = 0.50
        fl.scorer.gamma_logit.fill_(0.0)   # gamma = 0.50 * max_gamma
    f_cfg = train_flare_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    healthy_mv_f = {
        "dreams_layer_1": {"rel_l2": 0.08},
        "graphormer_input": {"rel_l2": 0.05},
        "graphormer_layer_0": {"rel_l2": 0.06},
        "graphormer_layer_1": {"rel_l2": 0.07},
        "heads": {"rel_l2": 0.30},
        "mol_conditioner": {"rel_l2": 0.45},
        "probe_adduct_unknown_l2": 0.20,
        "probe_instrument_unknown_l2": 0.18,
    }
    hg_f_ok = train_flare_v3.evaluate_flare_health_gate(fl, healthy_mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert hg_f_ok["health_gate_passed"] is True and hg_f_ok["health_gate_failures"] == []

    # Test clamped scale, alpha, gamma independently
    with torch.no_grad():
        fl.scorer.log_scale.fill_(math.log(390.0))  # 97.5% of 400 -> clamped!
    hg_sc = train_flare_v3.evaluate_flare_health_gate(fl, healthy_mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert "scalar_unclamped" in hg_sc["health_gate_failures"] and hg_sc["scalar_headroom"]["scale_clamped"]
    with torch.no_grad():
        fl.scorer.log_scale.fill_(math.log(50.0))
        fl.scorer.alpha_logit.fill_(4.0)  # sigmoid(4) = 0.982 >= 0.95 -> clamped!
    hg_al = train_flare_v3.evaluate_flare_health_gate(fl, healthy_mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert "scalar_unclamped" in hg_al["health_gate_failures"] and hg_al["scalar_headroom"]["alpha_clamped"]
    with torch.no_grad():
        fl.scorer.alpha_logit.fill_(0.0)
        fl.scorer.gamma_logit.fill_(-4.0)  # sigmoid(-4) = 0.018 <= 0.05 -> clamped!
    hg_ga = train_flare_v3.evaluate_flare_health_gate(fl, healthy_mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert "scalar_unclamped" in hg_ga["health_gate_failures"] and hg_ga["scalar_headroom"]["gamma_clamped"]

    # Single dead row in molecule conditioner table MUST be caught!
    with torch.no_grad():
        fl.scorer.gamma_logit.fill_(0.0)
        fl.mol_encoder.conditioner.in_instrument.weight[6].zero_()
    hg_dead_f = train_flare_v3.evaluate_flare_health_gate(fl, healthy_mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert not hg_dead_f["health_gate_passed"]
    assert "conditioning_rows_live" in hg_dead_f["health_gate_failures"]
    assert hg_dead_f["conditioning_row_checks"]["mol.conditioner.in_instrument"]["dead_rows"] == [6]


@pytest.mark.slow
def test_strict_health_gate_raises_and_quarantines_checkpoints(tmp_path: Path):
    env = _make_synthetic_parquet_env(tmp_path)

    # 1. Ranker v3.1 strict failure on zero-LR (no-op movement < 1%) -> raises HealthGateError + quarantines best*.pt
    r_out = tmp_path / "rk_strict_fail"
    r_cfg = train_ranker_v3.TrainConfig(
        run_name="rk_strict_fail",
        library=str(env["library"]),
        banned_keys=str(env["banned"]),
        out_dir=str(r_out),
        epochs=1,
        batch_size=4,
        n_val_molecules=2,
        unfreeze_top_layers=2,
        head_warmup_steps=0,
        lr_pretrained_top=1e-9,
        lr_new=1e-9,
        min_epochs_for_health_gate=1,
        strict_health_gate=True,
        processes=1,
        mixed_precision=False,
        compile_model=False,
        device="cpu",
        tiny_model_test=True,
    )
    with pytest.raises(train_ranker_v3.HealthGateError, match="health gate FAILED"):
        train_ranker_v3.train(r_cfg)
    assert not (r_out / "best.pt").exists()
    assert not (r_out / "best_ema.pt").exists()
    assert (r_out / "best.FAILED_HEALTH_GATE.pt").is_file()
    assert (r_out / "best_ema.FAILED_HEALTH_GATE.pt").is_file()
    r_rec = json.loads((r_out / "rk_strict_fail.json").read_text())
    assert r_rec["health_gate_passed"] is False and len(r_rec["health_gate_failures"]) > 0

    # 2. FLARE v3.1 strict failure on near-zero LR -> raises HealthGateError + quarantines best*.pt
    f_out = tmp_path / "fl_strict_fail"
    f_cfg = train_flare_v3.TrainConfig(
        run_name="fl_strict_fail",
        ranker_init="",
        glacier_init="",
        library=str(env["library"]),
        banned_keys=str(env["banned"]),
        out_dir=str(f_out),
        d_int=64,
        epochs=1,
        batch_size=4,
        grad_accum=2,
        n_val_molecules=2,
        unfreeze_top_layers=2,
        head_warmup_steps=0,
        lr_dreams_top=1e-9,
        lr_graphormer=1e-9,
        lr_mol_cond=1e-9,
        lr_heads=1e-9,
        min_epochs_for_health_gate=1,
        strict_health_gate=True,
        workers=1,
        prefetch_depth=2,
        mixed_precision=False,
        compile_dreams=False,
        device="cpu",
        tiny_model_test=True,
    )
    with pytest.raises(train_flare_v3.HealthGateError, match="health gate FAILED"):
        train_flare_v3.train(f_cfg)
    assert not (f_out / "best.pt").exists()
    assert not (f_out / "best_ema.pt").exists()
    assert (f_out / "best.FAILED_HEALTH_GATE.pt").is_file()
    assert (f_out / "best_ema.FAILED_HEALTH_GATE.pt").is_file()
    f_rec = json.loads((f_out / "fl_strict_fail.json").read_text())
    assert f_rec["health_gate_passed"] is False and len(f_rec["health_gate_failures"]) > 0


# ---------------------------------------------------------------------------------------------------
# 8. Colab Launcher Empirical Calibration, RAM Safety & Matched-Hyperparameter Replicate Parity
# ---------------------------------------------------------------------------------------------------


def test_colab_v31_launcher_calibration_ram_safety_and_replicate_parity():
    # Ranker v3.1: A100 vs L4 produce identical eff_batch_size=512 and identical LRs
    rp_a100 = colab_ranker_v3.resolve_vram_profile("A100", 0)
    rp_l4 = colab_ranker_v3.resolve_vram_profile("L4", 0)
    assert rp_a100["batch_size"] == 512 and rp_a100["grad_accum"] == 1 and rp_a100["eff_batch_size"] == 512
    assert rp_l4["batch_size"] == 256 and rp_l4["grad_accum"] == 2 and rp_l4["eff_batch_size"] == 512
    for lr_k in ("lr_pretrained_top", "lr_cond_tokens", "lr_fourier_ext", "lr_new"):
        assert rp_a100[lr_k] == rp_l4[lr_k], f"Ranker replicate mismatch on {lr_k}"

    # FLARE v3.1: A100 vs L4 produce identical eff_bs=256 and identical LRs, AND L4 clamps RAM-safe workers
    fp_a100 = colab_flare_v3.resolve_vram_profile("A100", 0, 0, 0, 16)
    fp_l4 = colab_flare_v3.resolve_vram_profile("L4", 0, 0, 0, 16)
    assert fp_a100["effective_batch_size"] == 256 and fp_l4["effective_batch_size"] == 256
    for lr_k in ("lr_dreams_top", "lr_graphormer", "lr_mol_cond", "lr_heads"):
        assert fp_a100[lr_k] == fp_l4[lr_k], f"FLARE replicate mismatch on {lr_k}"
    assert fp_l4["workers"] == 4 and fp_l4["worker_cache_size"] == 15000 and fp_l4["prefetch_depth"] == 6
    assert fp_a100["workers"] == 0 and fp_a100["worker_cache_size"] == 80000 and fp_a100["prefetch_depth"] == 16

    # Empirical FLARE v3.1 default 14-epoch runtime/CU & wall-clock headroom (auto wall cap <= 22h!)
    fa_def = colab_flare_v3.parse_args(["plan"])
    assert fa_def.epochs == 14 and fa_def.strip_stereo == 1 and fa_def.use_simulated_inst_token == 1 and fa_def.strict_health_gate == 1
    assert fa_def.unfreeze_top_layers == -1 and fa_def.val_in_neg_pool_frac == 0.5 and fa_def.val_select_metric == "in_neg_pool"
    assert colab_flare_v3.RESUME_SYNC_INTERVAL_S == 7200.0
    l4_hrs, l4_cu = colab_flare_v3.estimate_run_cu("L4", 14)
    a100_hrs, a100_cu = colab_flare_v3.estimate_run_cu("A100", 16)
    assert 15.0 <= l4_hrs <= 18.0 and 33.0 <= l4_cu <= 45.0
    assert colab_flare_v3.resolve_wall_seconds("L4", 14, 0.0) == 22.0 * 3600.0
    assert 13.0 <= a100_hrs <= 19.0 and 170.0 <= a100_cu <= 210.0
    assert colab_flare_v3.resolve_wall_seconds("A100", 16, 0.0) <= 22.0 * 3600.0

    # Verify remote train commands emit all v3.1 clean-train flags & distinct seeds cleanly
    cmd_f_a = colab_flare_v3.build_remote_train_cmd(
        colab_flare_v3.parse_args(["plan", "--seed", "42", "--run-name", "flare_v31_seedA"]),
        fp_l4,
        "/content/data/sim_0.json",
        wall_seconds=79200.0,
    )
    cmd_f_b = colab_flare_v3.build_remote_train_cmd(
        colab_flare_v3.parse_args(["plan", "--seed", "101", "--run-name", "flare_v31_seedB"]),
        fp_l4,
        "/content/data/sim_0.json",
        wall_seconds=79200.0,
    )
    for flag in (
        "--strip-stereo", "--use-simulated-inst-token", "--strict-health-gate",
        "--val-in-neg-pool-frac", "--val-select-metric",
        "--workers", "--worker-cache-size", "--prefetch-depth",
    ):
        assert flag in cmd_f_a and flag in cmd_f_b
    assert cmd_f_a[cmd_f_a.index("--unfreeze-top-layers") + 1] == "-1"
    assert cmd_f_a[cmd_f_a.index("--val-in-neg-pool-frac") + 1] == "0.5"
    assert cmd_f_a[cmd_f_a.index("--val-select-metric") + 1] == "in_neg_pool"
    assert cmd_f_a[cmd_f_a.index("--seed") + 1] == "42"
    assert cmd_f_b[cmd_f_b.index("--seed") + 1] == "101"

    cmd_r = colab_ranker_v3.build_remote_train_cmd(
        colab_ranker_v3.parse_args(["plan", "--seed", "42", "--run-name", "ranker_v31_seedA"]),
        rp_l4,
        "/content/data/sim_0.json",
        wall_seconds=38000.0,
    )
    for flag in (
        "--strip-stereo", "--use-simulated-inst-token", "--strict-health-gate",
        "--val-in-neg-pool-frac", "--val-select-metric", "--grad-accum",
    ):
        assert flag in cmd_r
    assert cmd_r[cmd_r.index("--unfreeze-top-layers") + 1] == "-1"
    assert cmd_r[cmd_r.index("--val-in-neg-pool-frac") + 1] == "0.5"
    assert cmd_r[cmd_r.index("--val-select-metric") + 1] == "in_neg_pool"
    assert cmd_r[cmd_r.index("--grad-accum") + 1] == "2"
    assert cmd_r[cmd_r.index("--seed") + 1] == "42"


# ---------------------------------------------------------------------------------------------------
# 9. Pre-Train Audit Regression Tests (Blockers 1, 2, 3 & Warnings 1, 3)
# ---------------------------------------------------------------------------------------------------


def test_blocker1_rare_adduct_no_false_positive_and_frozen_out_film_caught(tmp_path: Path):
    """Blocker 1:
      (a) Ultra-rare 1-molecule adduct (<100 mols, downweighted 0.1 under balanced_target) on a >=100-mol
          dataset is excluded from fatal Gate #2 checks and reported only in informational metadata.
      (b) A dead TARGET_10 adduct row OR an unmoved/frozen MoleculeConditioner.out_* row (initialized with
          non-zero normal_(0, 0.02)!) DOES fail Gate #2 via per-row delta checks against step-0 snapshot.
    """
    rng = np.random.default_rng(1234)
    n_mols = 112  # >= 100 train molecules after 2 banned + 2 val -> 108 train mols!
    keys = [f"B1MOLKEY{i:05d}-UHFFFAOYSA-N" for i in range(n_mols)]
    banned_p = tmp_path / "banned_b1.txt"
    banned_p.write_text("\n".join(keys[:2]) + "\n")

    rare_adduct = "[3M+NH4]+"
    rare_aid = feat.ADDUCT_VOCAB.index(rare_adduct)
    mid_rare_adduct = "[2M+NH4]+"  # non-TARGET_10 with 108 mols (< 200 threshold!)
    mid_rare_aid = feat.ADDUCT_VOCAB.index(mid_rare_adduct)
    mh_aid = feat.ADDUCT_VOCAB.index("[M+H]+")
    neg_aid = feat.ADDUCT_VOCAB.index("[M-H]-")
    unk_aid = int(feat.UNKNOWN_ID["adduct"])

    rows = []
    for i, k in enumerate(keys):
        smi = CLEAN_TEST_SMILES[i % len(CLEAN_TEST_SMILES)]
        # Every molecule has [M+H]+, [M-H]-, and non-TARGET_10 [2M+NH4]+ (108 train mols < 200);
        # molecule index 5 ALSO has ultra-rare 1-molecule [3M+NH4]+.
        ad_list = ["[M+H]+", "[M-H]-", mid_rare_adduct] + ([rare_adduct] if i == 5 else [])
        for j, ad_s in enumerate(ad_list):
            rows.append(
                {
                    "molecule_key": k,
                    "normalized_smiles": smi,
                    "exact_mass": 150.0 + (i % 10),
                    "adduct": ad_s,
                    "instrument_class": "timsTOF" if j == 0 else "Orbitrap",
                    "collision_energy_ev": [20.0] if j == 0 else [40.0],
                    "precursor_mz": 151.0 + (i % 10),
                    "ms2_mzs": [90.1, 118.2, 145.3],
                    "ms2_normalized_intensities": [0.4, 1.0, 0.6],
                    "ingest_lib": "mona",
                    "inchikey14": k[:14],
                }
            )
    lib_p = tmp_path / "combined_112.parquet"
    pq.write_table(pa.Table.from_pylist(rows), lib_p)

    # Verify BOTH FlareV3TrainingData and RankerV3TrainingData separate core vs rare adducts cleanly
    f_data = train_flare_v3.FlareV3TrainingData(
        train_flare_v3.TrainConfig(
            run_name="b1_f",
            library=str(lib_p),
            banned_keys=str(banned_p),
            n_val_molecules=2,
            library_adduct_weights="balanced_target",
            workers=1,
        ),
        log=lambda *_: None,
    )
    assert f_data.n_train >= 100
    assert mh_aid in f_data.active_conditioning_rows["adduct"]
    assert neg_aid in f_data.active_conditioning_rows["adduct"]
    assert unk_aid in f_data.active_conditioning_rows["adduct"]
    assert rare_aid not in f_data.active_conditioning_rows["adduct"]
    assert mid_rare_aid not in f_data.active_conditioning_rows["adduct"]
    assert rare_aid in f_data.informational_rare_conditioning_rows["adduct"]
    assert mid_rare_aid in f_data.informational_rare_conditioning_rows["adduct"]
    assert f_data.informational_rare_conditioning_rows["adduct_mol_counts"][rare_adduct] == 1
    assert f_data.informational_rare_conditioning_rows["adduct_mol_counts"][mid_rare_adduct] == f_data.n_train

    r_data = train_ranker_v3.RankerV3TrainingData(
        train_ranker_v3.TrainConfig(
            run_name="b1_r",
            library=str(lib_p),
            banned_keys=str(banned_p),
            n_val_molecules=2,
            library_adduct_weights="balanced_target",
            processes=1,
        ),
        log=lambda *_: None,
    )
    assert r_data.n_train >= 100
    assert rare_aid not in r_data.active_conditioning_rows["adduct"]
    assert mid_rare_aid not in r_data.active_conditioning_rows["adduct"]
    assert rare_aid in r_data.informational_rare_conditioning_rows["adduct"]
    assert mid_rare_aid in r_data.informational_rare_conditioning_rows["adduct"]

    # Build a FLARE model, snapshot step-0 conditioning weights via MovementTracker, then simulate training
    # where ALL active rows move, EXCEPT leave ultra-rare [3M+NH4]+ at 0.0 / unmoved!
    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=77)
    tracker = train_flare_v3.MovementTracker(fl)
    with torch.no_grad():
        # Move every active row away from step-0, keep ultra-rare adduct row completely untouched / zeroed!
        for tname, (kind, p) in train_flare_v3._flare_conditioning_tables(fl).items():
            for r in f_data.active_conditioning_rows[kind]:
                p[r].add_(0.25)
        fl.spec_encoder.tokens.adduct.weight[rare_aid].zero_()
        fl.scorer.log_scale.fill_(math.log(50.0))
        fl.scorer.alpha_logit.fill_(0.0)
        fl.scorer.gamma_logit.fill_(0.0)

    f_cfg = train_flare_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    healthy_mv_f = {
        "dreams_layer_1": {"rel_l2": 0.08},
        "graphormer_input": {"rel_l2": 0.05},
        "graphormer_layer_0": {"rel_l2": 0.06},
        "graphormer_layer_1": {"rel_l2": 0.07},
        "heads": {"rel_l2": 0.30},
        "mol_conditioner": {"rel_l2": 0.45},
        "probe_adduct_unknown_l2": 0.25,
        "probe_instrument_unknown_l2": 0.25,
    }
    # (a) Ultra-rare 1-mol adduct zeroed/unmoved -> Gate #2 PASSES and logs it under informational_rare_row_checks!
    hg_pass = train_flare_v3.evaluate_flare_health_gate(
        fl,
        healthy_mv_f,
        best_epoch=8,
        completed_epochs=10,
        cfg=f_cfg,
        active_rows=f_data.active_conditioning_rows,
        cond_init_weights=tracker.cond_init_weights,
        rare_rows=f_data.informational_rare_conditioning_rows,
    )
    assert hg_pass["health_gate_passed"] is True, f"rare adduct caused false failure: {hg_pass}"
    assert rare_aid in hg_pass["informational_rare_row_checks"]["spec.tokens.adduct"]["dead_rows"]

    # (b1) Freeze (revert to step-0 non-zero normal_(0, 0.02) init!) ONE active row in mol.conditioner.out_adduct!
    #      Its L2 norm is >> 1e-6, so norm-only checks missed it — delta check MUST catch it!
    with torch.no_grad():
        init_out_ad = tracker.cond_init_weights["mol.conditioner.out_adduct"]
        fl.mol_encoder.conditioner.out_adduct.weight[mh_aid].copy_(init_out_ad[mh_aid])
        assert float(fl.mol_encoder.conditioner.out_adduct.weight[mh_aid].norm().item()) > 1e-3
    hg_frozen_out = train_flare_v3.evaluate_flare_health_gate(
        fl,
        healthy_mv_f,
        best_epoch=8,
        completed_epochs=10,
        cfg=f_cfg,
        active_rows=f_data.active_conditioning_rows,
        cond_init_weights=tracker.cond_init_weights,
        rare_rows=f_data.informational_rare_conditioning_rows,
    )
    assert not hg_frozen_out["health_gate_passed"]
    assert "conditioning_rows_live" in hg_frozen_out["health_gate_failures"]
    assert hg_frozen_out["conditioning_row_checks"]["mol.conditioner.out_adduct"]["unmoved_rows"] == [mh_aid]

    # (b2) Dead TARGET_10 row in Ranker also caught cleanly while rare adduct is informational only
    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=88)
    r_tracker = train_ranker_v3.RankerMovementTracker(rk)
    with torch.no_grad():
        for _, (kind, p) in train_ranker_v3._ranker_conditioning_tables(rk).items():
            for r in r_data.active_conditioning_rows[kind]:
                p[r].add_(0.25)
        rk.spectrum_encoder.tokens.adduct.weight[rare_aid].zero_()
    r_cfg = train_ranker_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    ok_temp = train_ranker_v3.Temperature(0.025, learn=True, min_temp=0.003, max_temp=0.5)
    healthy_mv_r = {
        "dreams_layer_1": {"rel_l2": 0.05},
        "structure_encoder": {"rel_l2": 0.12},
        "probe_adduct_unknown_l2": 0.25,
        "probe_instrument_unknown_l2": 0.25,
    }
    hg_r_pass = train_ranker_v3.evaluate_ranker_health_gate(
        rk,
        ok_temp,
        healthy_mv_r,
        best_epoch=8,
        completed_epochs=10,
        cfg=r_cfg,
        active_rows=r_data.active_conditioning_rows,
        cond_init_weights=r_tracker.cond_init_weights,
        rare_rows=r_data.informational_rare_conditioning_rows,
    )
    assert hg_r_pass["health_gate_passed"] is True
    assert rare_aid in hg_r_pass["informational_rare_row_checks"]["tokens.adduct"]["dead_rows"]

    with torch.no_grad():
        rk.spectrum_encoder.tokens.adduct.weight[neg_aid].zero_()
    hg_r_dead = train_ranker_v3.evaluate_ranker_health_gate(
        rk,
        ok_temp,
        healthy_mv_r,
        best_epoch=8,
        completed_epochs=10,
        cfg=r_cfg,
        active_rows=r_data.active_conditioning_rows,
        cond_init_weights=r_tracker.cond_init_weights,
        rare_rows=r_data.informational_rare_conditioning_rows,
    )
    assert not hg_r_dead["health_gate_passed"]
    assert "conditioning_rows_live" in hg_r_dead["health_gate_failures"]
    assert neg_aid in hg_r_dead["conditioning_row_checks"]["tokens.adduct"]["dead_rows"]


def test_blocker2_colab_resume_staging_and_local_quarantine_on_remote_health_gate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Blocker 2:
      1. `--resume auto` stages existing local `best_ema.pt`, `best_ema.record.json`, `best.pt`,
         `best.record.json`, and `metrics.jsonl` into `/content/work/out/{run_name}/` so resumed runs
         that don't beat an earlier epoch's `best_ema` succeed cleanly and preserve full `metrics.jsonl`.
      2. When a remote run fails strict health gate after a mid-run sync downloaded `best_ema.pt`,
         the launcher's `finally:` block pulls `{run_name}.json` and quarantines stale local `best*.pt`
         to `best*.FAILED_HEALTH_GATE.pt`, while NOT falsely quarantining on an early-epoch preemption!
    """
    import argparse
    import shutil
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as fv2

    env = _make_synthetic_parquet_env(tmp_path)
    dummy_files = {}
    for name in ("ranker_init.pt", "glacier_init.pt", "neg.parquet", "tmf.parquet", "ssl_model.ckpt"):
        p = tmp_path / name
        p.write_bytes(b"dummy")
        dummy_files[name] = p

    for label, mod, build_attr, extra_args in (
        (
            "flare",
            colab_flare_v3,
            "FV3_BUILD",
            [
                "--ranker-init", str(dummy_files["ranker_init.pt"]),
                "--glacier-init", str(dummy_files["glacier_init.pt"]),
            ],
        ),
        (
            "ranker",
            colab_ranker_v3,
            "RV3_BUILD",
            ["--dreams-checkpoint", str(dummy_files["ssl_model.ckpt"])],
        ),
    ):
        work_sub = tmp_path / f"b2_{label}"
        colab_dir = work_sub / "colab"
        build_dir = work_sub / "build"
        remote_root = work_sub / "remote"
        colab_dir.mkdir(parents=True)
        (remote_root / "content" / "data").mkdir(parents=True)

        monkeypatch.setattr(mod, "COLAB_DIR", colab_dir)
        monkeypatch.setattr(mod, "CU_LEDGER", colab_dir / "cu_ledger.jsonl")
        monkeypatch.setattr(mod, build_attr, build_dir)
        monkeypatch.setattr(mod, "verify_local_banned_keys", lambda p: {"path": str(p), "n_keys": 2, "holdouts_verified": True})
        monkeypatch.setattr(fv2, "COLAB_DIR", colab_dir)
        monkeypatch.setattr(fv2.colab_ops.C, "COLAB_DIR", colab_dir)
        monkeypatch.setattr(fv2.colab_ops, "run_colab", lambda *a, **k: argparse.Namespace(stdout="Current balance: 100.0\n", stderr="", returncode=0))
        monkeypatch.setattr(fv2.colab_ops, "allocate_session", lambda *a, **k: "L4")
        monkeypatch.setattr(fv2, "upload_chunked_parallel", lambda *a, **k: None)
        monkeypatch.setattr(FlareMaxSimModel, "load", classmethod(lambda cls, p, device="cpu": (None, {})))
        monkeypatch.setattr(PairModel, "load", classmethod(lambda cls, p, device="cpu": (None, {})))

        def _map_rem(rp: str, _rr: Path = remote_root) -> Path:
            return _rr / rp.lstrip("/")

        seen_setup: list[str] = []
        seen_uploads: list[list[tuple[Path, str]]] = []

        def _fake_exec(session: str, script_path: Path, **kw):
            txt = Path(script_path).read_text()
            if "_setup_" in Path(script_path).name:
                seen_setup.append(txt)
                return argparse.Namespace(stdout="SETUP_OK\n", stderr="", returncode=0)
            return argparse.Namespace(stdout="EX_BATCH:[]\n", stderr="", returncode=0)

        def _fake_upload_batch(session: str, uploads: list[tuple[Path, str]], **kw):
            seen_uploads.append(list(uploads))
            for lp, rp in uploads:
                dst = _map_rem(rp)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lp, dst)

        def _fake_remote_existing(session: str, cfg_p: Path, rem_dir: str, files: list[str]) -> set[str]:
            d = _map_rem(rem_dir)
            return {fn for fn in files if (d / fn).is_file()}

        def _fake_download(session: str, rem_p: str, loc_p: Path, **kw):
            loc_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_map_rem(rem_p), loc_p)

        monkeypatch.setattr(fv2.colab_ops, "exec_with_retry", _fake_exec)
        monkeypatch.setattr(fv2, "upload_batch_parallel", _fake_upload_batch)
        monkeypatch.setattr(mod, "_remote_existing_files", _fake_remote_existing)
        monkeypatch.setattr(fv2, "download_chunked_parallel", _fake_download)

        # --- Case 1: --resume auto where post-resume epochs do NOT beat earlier best_ema.pt ---
        run_res = f"res_{label}"
        out_res = build_dir / run_res
        out_res.mkdir(parents=True)
        (out_res / "resume_state.pt").write_bytes(b"res_ep10")
        (out_res / "best_ema.pt").write_bytes(b"prior_best_ema_ep8")
        (out_res / "best_ema.record.json").write_text('{"epoch": 8}\n')
        (out_res / "best.pt").write_bytes(b"prior_best_ep8")
        (out_res / "best.record.json").write_text('{"epoch": 8}\n')
        (out_res / "metrics.jsonl").write_text('{"event": "epoch", "epoch": 1}\n{"event": "epoch", "epoch": 8}\n')

        def _fake_bg_resume(session: str, cfg_p: Path, job: str, cmd: list[str], log_p: Path, **kw):
            rem_out = _map_rem(f"/content/work/out/{run_res}")
            # Assert carry files were staged into /content/work/out/{run_res} BEFORE training started!
            assert (rem_out / "best_ema.pt").read_bytes() == b"prior_best_ema_ep8"
            assert (rem_out / "metrics.jsonl").is_file()
            # Simulate post-resume epoch 11..14 appending to metrics.jsonl WITHOUT overwriting best_ema.pt!
            with open(rem_out / "metrics.jsonl", "a") as mf:
                mf.write('{"event": "epoch", "epoch": 14}\n')
            (rem_out / f"{run_res}.json").write_text(json.dumps({"health_gate_passed": True, "health_gate_terminal_failure": False}))

        monkeypatch.setattr(fv2, "_run_bg_to_file", _fake_bg_resume)
        args_res = mod.parse_args([
            "train", "--confirm-gpu-spend", "--gpu", "L4", "--fallback-gpu", "", "--max-cu-budget", "50.0",
            "--run-name", run_res, "-s", f"sess-res-{label}", "--resume", "auto",
            "--library", str(env["library"]), "--banned-keys", str(env["banned"]),
            "--val-exact-formula-panel", str(env["val_panel"]),
            "--exact-formula-negatives", str(dummy_files["neg.parquet"]),
            "--train-molecule-formulas", str(dummy_files["tmf.parquet"]),
            "--simulated-manifests", "", *extra_args,
        ])
        mod._stage_and_run_colab(args_res, "train")
        assert f"/content/work/out/{run_res}" in seen_setup[-1]
        up_remotes = {rp for _, rp in seen_uploads[-1]}
        for fn in ("best_ema.pt", "best_ema.record.json", "best.pt", "best.record.json", "metrics.jsonl"):
            assert f"/content/work/out/{run_res}/{fn}" in up_remotes
        # Local metrics.jsonl must preserve BOTH pre-resume (epoch 1, 8) and post-resume (epoch 14) lines!
        m_lines = (out_res / "metrics.jsonl").read_text().splitlines()
        assert len(m_lines) == 3 and '"epoch": 1' in m_lines[0] and '"epoch": 14' in m_lines[2]
        assert (out_res / "best_ema.pt").read_bytes() == b"prior_best_ema_ep8"

        # --- Case 2: Remote HealthGateError after mid-run sync -> local stale best*.pt quarantined & forensic ckpt pulled! ---
        run_fail = f"hgfail_{label}"
        out_fail = build_dir / run_fail

        def _fake_bg_hg_fail(session: str, cfg_p: Path, job: str, cmd: list[str], log_p: Path, **kw):
            # Simulate earlier periodic mid-run sync writing stale best_ema.pt / best.pt locally
            out_fail.mkdir(parents=True, exist_ok=True)
            (out_fail / "best_ema.pt").write_bytes(b"stale_midrun_ema")
            (out_fail / "best.pt").write_bytes(b"stale_midrun_best")
            rem_out = _map_rem(f"/content/work/out/{run_fail}")
            rem_out.mkdir(parents=True, exist_ok=True)
            # Remote trainer quarantined best_ema.pt -> best_ema.FAILED_HEALTH_GATE.pt and wrote failing record JSON
            (rem_out / "best_ema.FAILED_HEALTH_GATE.pt").write_bytes(b"remote_forensic_failed_ema")
            (rem_out / "train.log").write_text("remote failure trace\n")
            (rem_out / "metrics.jsonl").write_text('{"event": "epoch", "epoch": 14}\n')
            (rem_out / f"{run_fail}.json").write_text(
                json.dumps(
                    {
                        "health_gate_passed": False,
                        "health_gate_terminal_failure": True,
                        "health_gate_failures": ["conditioning_rows_live"],
                        "health_gate": {"enforced": True, "health_gate_passed": False},
                    }
                )
            )
            raise RuntimeError("remote exited non-zero: HealthGateError")

        monkeypatch.setattr(fv2, "_run_bg_to_file", _fake_bg_hg_fail)
        args_fail = mod.parse_args([
            "train", "--confirm-gpu-spend", "--gpu", "L4", "--fallback-gpu", "", "--max-cu-budget", "50.0",
            "--run-name", run_fail, "-s", f"sess-fail-{label}",
            "--library", str(env["library"]), "--banned-keys", str(env["banned"]),
            "--val-exact-formula-panel", str(env["val_panel"]),
            "--exact-formula-negatives", str(dummy_files["neg.parquet"]),
            "--train-molecule-formulas", str(dummy_files["tmf.parquet"]),
            "--simulated-manifests", "", *extra_args,
        ])
        with pytest.raises(RuntimeError, match="HealthGateError"):
            mod._stage_and_run_colab(args_fail, "train")
        assert not (out_fail / "best_ema.pt").exists(), f"{label}: stale local best_ema.pt MUST be quarantined!"
        assert not (out_fail / "best.pt").exists(), f"{label}: stale local best.pt MUST be quarantined!"
        assert (out_fail / "best_ema.FAILED_HEALTH_GATE.pt").read_bytes() == b"remote_forensic_failed_ema"
        assert (out_fail / "best.FAILED_HEALTH_GATE.pt").read_bytes() == b"stale_midrun_best"
        assert (out_fail / "train.log").is_file()

    # --- Case 3: Early-epoch VM preemption (enforced=False, terminal_failure=False) must NOT quarantine! ---
    preempt_dir = tmp_path / "preempt_ep1"
    preempt_dir.mkdir()
    (preempt_dir / "best_ema.pt").write_bytes(b"ep1_ema")
    (preempt_dir / "preempt_run.json").write_text(
        json.dumps(
            {
                "health_gate_passed": False,
                "health_gate_terminal_failure": False,
                "health_gate": {"enforced": False, "health_gate_passed": False},
            }
        )
    )
    assert colab_flare_v3._quarantine_local_if_health_gate_failed(preempt_dir, "preempt_run", strict_health_gate=True) == []
    assert (preempt_dir / "best_ema.pt").is_file()


def test_blocker3_and_warning3_fail_closed_banned_keys_and_sim_molecules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Blocker 3 + Warning 3:
      - `verify_local_banned_keys` ALWAYS raises `FileNotFoundError` if `final_slice_t1.txt` or
        `evaluation/index.json` is missing (never silently skips!).
      - Missing `simulated_molecules.parquet` in a manifest raises `FileNotFoundError` in BOTH
        `FlareV3TrainingData` and `RankerV3TrainingData` (never silently `continue`!).
    """
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("SOMEKEY0000001-UHFFFAOYSA-N\n")

    for mod in (colab_flare_v3, colab_ranker_v3):
        # Case A: evaluation/index.json missing
        fake_root_a = tmp_path / f"root_a_{mod.__name__}"
        fake_inputs_a = fake_root_a / "build"
        (fake_root_a / "legacy-pipeline" / "benchmark" / "frozen").mkdir(parents=True)
        (fake_root_a / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt").write_text("id1\n")
        fake_inputs_a.mkdir(parents=True)
        monkeypatch.setattr(mod, "INPUTS", fake_inputs_a)
        with pytest.raises(FileNotFoundError, match="evaluation catalog index not found"):
            mod.verify_local_banned_keys(banned_p)

        # Case B: evaluation/index.json present, final_slice_t1.txt missing
        fake_root_b = tmp_path / f"root_b_{mod.__name__}"
        fake_inputs_b = fake_root_b / "build"
        (fake_inputs_b / "evaluation").mkdir(parents=True)
        (fake_inputs_b / "evaluation" / "index.json").write_text("{}\n")
        monkeypatch.setattr(mod, "INPUTS", fake_inputs_b)
        with pytest.raises(FileNotFoundError, match="final_slice_t1.txt"):
            mod.verify_local_banned_keys(banned_p)

    # Warning 3: missing simulated_molecules.parquet raises FileNotFoundError in BOTH trainers!
    env = _make_synthetic_parquet_env(tmp_path)
    broken_sim_dir = tmp_path / "broken_sim"
    broken_sim_dir.mkdir()
    dummy_ds = broken_sim_dir / "pos_mh.parquet"
    pq.write_table(pa.table({"molecule_key": ["K1"]}), dummy_ds)
    broken_man = broken_sim_dir / "manifest.json"
    broken_man.write_text(
        json.dumps(
            {
                "molecules_table": {"path": str(broken_sim_dir / "missing_mols.parquet")},
                "datasets": {"pos_mh": {"path": str(dummy_ds)}},
            }
        )
    )
    with pytest.raises(FileNotFoundError, match="Simulated molecules table not found"):
        train_flare_v3.FlareV3TrainingData(
            train_flare_v3.TrainConfig(
                library=str(env["library"]),
                banned_keys=str(env["banned"]),
                simulated_manifests=str(broken_man),
                n_val_molecules=2,
                workers=1,
            ),
            log=lambda *_: None,
        )
    with pytest.raises(FileNotFoundError, match="Simulated molecules table not found"):
        train_ranker_v3.RankerV3TrainingData(
            train_ranker_v3.TrainConfig(
                library=str(env["library"]),
                banned_keys=str(env["banned"]),
                simulated_manifests=str(broken_man),
                n_val_molecules=2,
                processes=1,
            ),
            log=lambda *_: None,
        )



# ---------------------------------------------------------------------------------------------------
# 10. External-Reviewer Patch Regression Tests (Items #2, #3, #5, #6, #7, #8)
# ---------------------------------------------------------------------------------------------------


def test_item2_dreams_final_norm_exempt_from_gate1_floor():
    """Item #2: `dreams_final_norm` (1D LayerNorm scale/bias ~1K params) is logged and explicitly exempt from
    Gate #1's >= 1% dense-matrix floor, while unfrozen DreaMS transformer layers & heads remain strictly enforced."""
    # Ranker v3.1
    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=102)
    with torch.no_grad():
        rk.spectrum_encoder.tokens.adduct.weight.fill_(0.25)
        rk.spectrum_encoder.tokens.instrument.weight.fill_(0.25)
        rk.spectrum_encoder.tokens.energy.weight.fill_(0.25)
    r_cfg = train_ranker_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    ok_temp = train_ranker_v3.Temperature(0.025, learn=True, min_temp=0.003, max_temp=0.5)
    mv_r = {
        "dreams_layer_1": {"rel_l2": 0.05},
        "dreams_final_norm": {"rel_l2": 0.0025},  # < 1% — MUST be exempt!
        "structure_encoder": {"rel_l2": 0.12},
        "probe_adduct_unknown_l2": 0.25,
        "probe_instrument_unknown_l2": 0.25,
    }
    hg_r = train_ranker_v3.evaluate_ranker_health_gate(rk, ok_temp, mv_r, best_epoch=8, completed_epochs=10, cfg=r_cfg)
    assert hg_r["health_gate_passed"] is True, f"dreams_final_norm < 1% caused false failure: {hg_r}"
    assert hg_r["dreams_final_norm_rel_l2"] == pytest.approx(0.0025)
    assert "dreams_final_norm" in hg_r["gate1_1pct_exempt_buckets"]

    # Unfrozen DreaMS layer < 1% MUST still fail Gate #1!
    mv_r_bad = {**mv_r, "dreams_layer_1": {"rel_l2": 0.0025}}
    hg_r_bad = train_ranker_v3.evaluate_ranker_health_gate(rk, ok_temp, mv_r_bad, best_epoch=8, completed_epochs=10, cfg=r_cfg)
    assert hg_r_bad["health_gate_passed"] is False
    assert "unfrozen_moved_ge_1pct" in hg_r_bad["health_gate_failures"]

    # FLARE v3.1
    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=103)
    with torch.no_grad():
        fl.spec_encoder.tokens.adduct.weight.fill_(0.25)
        fl.spec_encoder.tokens.instrument.weight.fill_(0.25)
        fl.spec_encoder.tokens.energy.weight.fill_(0.25)
        fl.mol_encoder.conditioner.in_adduct.weight.fill_(0.25)
        fl.mol_encoder.conditioner.in_instrument.weight.fill_(0.25)
        fl.mol_encoder.conditioner.in_energy.weight.fill_(0.25)
        fl.mol_encoder.conditioner.out_adduct.weight.fill_(0.25)
        fl.mol_encoder.conditioner.out_instrument.weight.fill_(0.25)
        fl.mol_encoder.conditioner.out_energy.weight.fill_(0.25)
        fl.scorer.log_scale.fill_(math.log(50.0))
        fl.scorer.alpha_logit.fill_(0.0)
        fl.scorer.gamma_logit.fill_(0.0)
    f_cfg = train_flare_v3.TrainConfig(unfreeze_top_layers=1, use_instrument_token=True, min_epochs_for_health_gate=5)
    mv_f = {
        "dreams_layer_1": {"rel_l2": 0.08},
        "dreams_final_norm": {"rel_l2": 0.0031},  # < 1% — MUST be exempt!
        "graphormer_input": {"rel_l2": 0.05},
        "graphormer_layer_0": {"rel_l2": 0.06},
        "graphormer_layer_1": {"rel_l2": 0.07},
        "heads": {"rel_l2": 0.30},
        "mol_conditioner": {"rel_l2": 0.45},
        "probe_adduct_unknown_l2": 0.25,
        "probe_instrument_unknown_l2": 0.25,
    }
    hg_f = train_flare_v3.evaluate_flare_health_gate(fl, mv_f, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert hg_f["health_gate_passed"] is True, f"FLARE dreams_final_norm < 1% caused false failure: {hg_f}"
    assert hg_f["dreams_final_norm_rel_l2"] == pytest.approx(0.0031)
    assert "dreams_final_norm" in hg_f["gate1_1pct_exempt_buckets"]

    mv_f_bad = {**mv_f, "dreams_layer_1": {"rel_l2": 0.0031}}
    hg_f_bad = train_flare_v3.evaluate_flare_health_gate(fl, mv_f_bad, best_epoch=8, completed_epochs=10, cfg=f_cfg)
    assert hg_f_bad["health_gate_passed"] is False
    assert "unfrozen_moved_ge_1pct" in hg_f_bad["health_gate_failures"]


def test_item3_split_val_neg_pool_and_in_pool_checkpoint_selection(tmp_path: Path):
    """Item #3 (including Blockers 1 & 2 and Warnings 1–3):
      - Production-faithful `exact_formula_negatives` parquet has ZERO `val_keys` (pre-stripped like
        `exact_formula_negatives_clean.parquet`), yet `val_in_neg_pool` molecules ARE injected into
        `exact_sampler` (`ann_rows`, `annotated=True, in_library=False`) while remaining 100% excluded
        from positive training rows.
      - Validation molecules with `inchikey14 != molecule_key[:14]` and sibling aliases sharing an
        `inchikey14` are grouped into connected components so NO alias ever splits across `in` vs `out`,
        and BOTH `k[:14]` and `inchikey14` are excluded for `val_out_neg_pool` (and banned keys).
      - `validate()` logs `val_mrr_all`, `val_mrr_in_neg_pool`, `val_mrr_out_neg_pool`, and `val_mrr_neg_pool_gap`.
      - Checkpoint selector picks `in_neg_pool` when `exact_sampler` is active & `frac > 0`, and falls back
        to `all` when `frac == 0.0` OR `has_exact_sampler=False`.
      - `_build_slim_library_from` preserves `inchikey14` so Colab sees identical alias metadata.
    """
    from pipeline.flare.data import ExactFormulaGraphSampler, key_hash

    n_mols = 24
    keys = [f"SPLITV{i:08d}-UHFFFAOYSA-N" for i in range(n_mols)]
    banned_keys = set(keys[:4])
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("\n".join(sorted(banned_keys)) + "\n")

    # Determine which 8 keys become val_keys under key_hash so we can plant an inchikey14 != k[:14] alias pair INSIDE val!
    clean_ordered = sorted(keys[4:], key=key_hash)
    expected_val = clean_ordered[:8]
    expected_val_set = set(expected_val)
    # Give expected_val[0] and expected_val[1] (which have DIFFERENT k[:14]!) the SAME shared alias inchikey14,
    # AND give expected_val[2] an inchikey14 != k[:14] so we verify both alias-component grouping & ik14 exclusion!
    shared_alias_ik14 = "ALIASSHARED001"
    solo_alias_ik14 = "ALIASSOLO00002"
    ik14_map = {k: k[:14] for k in keys}
    ik14_map[expected_val[0]] = shared_alias_ik14
    ik14_map[expected_val[1]] = shared_alias_ik14
    ik14_map[expected_val[2]] = solo_alias_ik14

    lib_rows = []
    tmf_rows = []
    neg_rows = []
    panel_rows = []
    for i, k in enumerate(keys):
        smi = CLEAN_TEST_SMILES[i % len(CLEAN_TEST_SMILES)]
        ik14 = ik14_map[k]
        lib_rows.append(
            {
                "molecule_key": k,
                "normalized_smiles": smi,
                "exact_mass": 150.0,
                "adduct": "[M+H]+",
                "instrument_class": "timsTOF",
                "collision_energy_ev": [20.0],
                "precursor_mz": 151.0,
                "ms2_mzs": [80.0 + (i % 5), 120.0 + (i % 7)],
                "ms2_normalized_intensities": [0.5, 1.0],
                "ingest_lib": "mona",
                "inchikey14": ik14,
            }
        )
        tmf_rows.append({"molecule_key": k, "formula_key": 101, "inchikey14": ik14})
        # Production-faithful pre-stripped exact_formula_negatives: ZERO val_keys in raw parquet!
        # (Includes train keys + banned keys to prove banned keys are still stripped!)
        if k not in expected_val_set:
            neg_rows.append(
                {
                    "formula_key": 101,
                    "molecule_key": k,
                    "inchikey14": ik14,
                    "smiles": smi,
                    "annotated": True,
                    "in_library": True,
                }
            )
    # Add 4 extra decoy-only candidates plus a decoy carrying each val alias inchikey14 (different molecule_key!)
    # to prove val_out_neg_pool excludes by inchikey14 too!
    for j in range(4):
        dk = f"DECOYX{j:08d}-UHFFFAOYSA-N"
        neg_rows.append(
            {
                "formula_key": 101,
                "molecule_key": dk,
                "inchikey14": dk[:14],
                "smiles": CLEAN_TEST_SMILES[(j + 3) % len(CLEAN_TEST_SMILES)],
                "annotated": False,
                "in_library": False,
            }
        )
    for tag, alias_ik in (("SHARED", shared_alias_ik14), ("SOLO", solo_alias_ik14)):
        neg_rows.append(
            {
                "formula_key": 101,
                "molecule_key": f"EXTALIAS{tag:06s}-UHFFFAOYSA-N",
                "inchikey14": alias_ik,
                "smiles": CLEAN_TEST_SMILES[0],
                "annotated": False,
                "in_library": False,
            }
        )

    for i, k in enumerate(keys[4:]):
        smi = CLEAN_TEST_SMILES[i % len(CLEAN_TEST_SMILES)]
        panel_rows.append({"molecule_key": k, "candidate_key": k, "smiles": smi, "is_answer": True})
        for j in range(3):
            dk = f"DECOYX{j:08d}-UHFFFAOYSA-N"
            panel_rows.append(
                {
                    "molecule_key": k,
                    "candidate_key": dk,
                    "smiles": CLEAN_TEST_SMILES[(j + 3) % len(CLEAN_TEST_SMILES)],
                    "is_answer": False,
                }
            )

    lib_p = tmp_path / "lib.parquet"
    tmf_p = tmp_path / "tmf.parquet"
    neg_p = tmp_path / "neg.parquet"
    val_p = tmp_path / "val_panel.parquet"
    pq.write_table(pa.Table.from_pylist(lib_rows), lib_p)
    pq.write_table(pa.Table.from_pylist(tmf_rows), tmf_p)
    pq.write_table(pa.Table.from_pylist(neg_rows), neg_p)
    pq.write_table(pa.Table.from_pylist(panel_rows), val_p)

    # Verify _build_slim_library_from preserves inchikey14 column (so Colab sees identical alias metadata!)
    slim_p = colab_flare_v3._build_slim_library_from(lib_p, tmp_path / "slim.parquet", banned_p)
    assert "inchikey14" in set(pq.read_schema(slim_p).names)

    # --- Ranker v3.1 ---
    r_cfg = train_ranker_v3.TrainConfig(
        run_name="item3_r",
        library=str(lib_p),
        banned_keys=str(banned_p),
        exact_formula_negatives=str(neg_p),
        train_molecule_formulas=str(tmf_p),
        val_exact_formula_panel=str(val_p),
        n_val_molecules=8,
        val_in_neg_pool_frac=0.5,
        val_select_metric="in_neg_pool",
        processes=1,
        seed=7,
    )
    r_data = train_ranker_v3.RankerV3TrainingData(r_cfg, log=lambda *_: None)
    assert len(r_data.val_in_neg_pool_keys) > 0 and len(r_data.val_out_neg_pool_keys) > 0
    assert r_data.val_in_neg_pool_keys.isdisjoint(r_data.val_out_neg_pool_keys)
    assert r_data.val_in_neg_pool_v14.isdisjoint(r_data.val_out_neg_pool_v14)
    # Blocker 2: Alias siblings expected_val[0] & expected_val[1] MUST land on the SAME side!
    assert (expected_val[0] in r_data.val_in_neg_pool_keys) == (expected_val[1] in r_data.val_in_neg_pool_keys)
    # Train positives strictly disjoint from ALL val molecules (both in_neg_pool and out_neg_pool)!
    train_key_set = set(r_data.molecules[: r_data.n_train])
    assert train_key_set.isdisjoint(r_data.val_in_neg_pool_keys)
    assert train_key_set.isdisjoint(r_data.val_out_neg_pool_keys)
    # Blocker 1: Even though raw neg_p had ZERO val_keys, val_in_neg_pool IS injected into exact_sampler!
    assert r_data.exact_sampler is not None
    r_split_audit = r_data.leakage_audit["val_neg_pool_split"]
    assert r_split_audit["n_val_in_neg_pool_shared_formula"] == len(r_data.val_in_neg_pool_keys)
    assert r_split_audit["n_val_in_neg_pool_in_sampler"] == len(r_data.val_in_neg_pool_keys)
    assert r_split_audit["n_val_in_neg_pool_injected"] > 0
    r_neg_keys = set(r_data.exact_sampler.keys)
    r_neg_v14 = set(r_data.exact_sampler.keys14) | {x for x in r_data.exact_sampler.ik14s if x}
    assert r_neg_keys.isdisjoint(r_data.val_out_neg_pool_keys)
    assert r_neg_v14.isdisjoint(r_data.val_out_neg_pool_v14)
    assert r_neg_keys.isdisjoint(banned_keys)
    # Every injected val_in_neg_pool row sits in ann_rows (annotated=True, in_library=False), NOT lib_rows!
    r_ann_keys = {r_data.exact_sampler.keys[int(idx)] for idx in r_data.exact_sampler.ann_rows.tolist()}
    r_lib_keys = {r_data.exact_sampler.keys[int(idx)] for idx in r_data.exact_sampler.lib_rows.tolist()}
    assert (r_data.val_in_neg_pool_keys & r_neg_keys).issubset(r_ann_keys)
    assert r_data.val_in_neg_pool_keys.isdisjoint(r_lib_keys)

    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=11)
    r_val, _ = train_ranker_v3.validate(rk, r_data, torch.device("cpu"), batch_size=16)
    for k_m in ("val_mrr_all", "val_mrr_in_neg_pool", "val_mrr_out_neg_pool", "val_mrr_neg_pool_gap"):
        assert k_m in r_val and math.isfinite(float(r_val[k_m]))
    assert r_val["rest_in_neg_pool"]["n"] > 0 and r_val["rest_out_neg_pool"]["n"] > 0
    fake_r_val = {
        "rest": {"n": 8, "mrr@25": 0.55},
        "rest_in_neg_pool": {"n": 4, "mrr@25": 0.42},
        "rest_out_neg_pool": {"n": 4, "mrr@25": 0.68},
    }
    assert train_ranker_v3._select_ranker_val_mrr(fake_r_val, r_cfg, has_exact_sampler=True) == (0.42, "in_neg_pool")
    assert train_ranker_v3._select_ranker_val_mrr(fake_r_val, r_cfg, has_exact_sampler=False) == (0.55, "all")
    r_cfg_leg = train_ranker_v3.TrainConfig(val_in_neg_pool_frac=0.0, val_select_metric="in_neg_pool")
    assert train_ranker_v3._select_ranker_val_mrr(fake_r_val, r_cfg_leg, has_exact_sampler=True) == (0.55, "all")

    # --- FLARE v3.1 ---
    f_cfg = train_flare_v3.TrainConfig(
        run_name="item3_f",
        library=str(lib_p),
        banned_keys=str(banned_p),
        exact_formula_negatives=str(neg_p),
        train_molecule_formulas=str(tmf_p),
        val_exact_formula_panel=str(val_p),
        n_val_molecules=8,
        val_in_neg_pool_frac=0.5,
        val_select_metric="in_neg_pool",
        workers=1,
        seed=7,
    )
    f_data = train_flare_v3.FlareV3TrainingData(f_cfg, log=lambda *_: None)
    assert f_data.val_in_neg_pool_keys == r_data.val_in_neg_pool_keys
    assert f_data.val_out_neg_pool_keys == r_data.val_out_neg_pool_keys
    assert f_data.val_in_neg_pool_v14.isdisjoint(f_data.val_out_neg_pool_v14)
    assert (expected_val[0] in f_data.val_in_neg_pool_keys) == (expected_val[1] in f_data.val_in_neg_pool_keys)
    f_train_key_set = set(f_data.molecules[: f_data.n_train])
    assert f_train_key_set.isdisjoint(f_data.val_in_neg_pool_keys)
    assert f_train_key_set.isdisjoint(f_data.val_out_neg_pool_keys)
    assert f_data.exact_sampler is not None
    f_split_audit = f_data.leakage_audit["val_neg_pool_split"]
    assert f_split_audit["n_val_in_neg_pool_shared_formula"] == len(f_data.val_in_neg_pool_keys)
    assert f_split_audit["n_val_in_neg_pool_in_sampler"] == len(f_data.val_in_neg_pool_keys)
    assert f_split_audit["n_val_in_neg_pool_injected"] > 0
    f_neg_keys = set(f_data.exact_sampler.keys)
    f_neg_v14 = set(f_data.exact_sampler.keys14) | {x for x in f_data.exact_sampler.ik14s if x}
    assert f_neg_keys.isdisjoint(f_data.val_out_neg_pool_keys)
    assert f_neg_v14.isdisjoint(f_data.val_out_neg_pool_v14)
    assert f_neg_keys.isdisjoint(banned_keys)

    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=12)
    f_val_graphs = [
        g for g in train_flare_v3.featurize_smiles_parallel(
            f_data.val_cand_smiles, processes=1, canonicalized=True, strip_stereo=True, log=lambda *_: None
        )
        if g is not None
    ]
    f_val = train_flare_v3.validate(fl, f_data, f_val_graphs, torch.device("cpu"), spec_batch_size=16, mol_batch_size=16)
    for k_m in ("val_mrr_all", "val_mrr_in_neg_pool", "val_mrr_out_neg_pool", "val_mrr_neg_pool_gap"):
        assert k_m in f_val and math.isfinite(float(f_val[k_m]))
    assert f_val["combined"]["rest_in_neg_pool"]["n"] > 0 and f_val["combined"]["rest_out_neg_pool"]["n"] > 0
    fake_f_val = {
        "combined": {
            "rest": {"n": 8, "mrr@25": 0.55},
            "rest_in_neg_pool": {"n": 4, "mrr@25": 0.41},
            "rest_out_neg_pool": {"n": 4, "mrr@25": 0.69},
        }
    }
    assert train_flare_v3._select_flare_val_mrr(fake_f_val, f_cfg, has_exact_sampler=True) == (0.41, "in_neg_pool")
    assert train_flare_v3._select_flare_val_mrr(fake_f_val, f_cfg, has_exact_sampler=False) == (0.55, "all")
    f_cfg_leg = train_flare_v3.TrainConfig(val_in_neg_pool_frac=0.0, val_select_metric="in_neg_pool")
    assert train_flare_v3._select_flare_val_mrr(fake_f_val, f_cfg_leg, has_exact_sampler=True) == (0.55, "all")

    # Fail-closed guard: passing a banned key inside extra_negatives MUST raise RuntimeError!
    banned_k0 = sorted(banned_keys)[0]
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE VIOLATION"):
        ExactFormulaGraphSampler.load(
            neg_p,
            tmf_p,
            f_data.molecules[: f_data.n_train],
            banned_keys,
            {k[:14] for k in banned_keys},
            log=lambda *_: None,
            extra_negatives=[(101, banned_k0, banned_k0[:14], CLEAN_TEST_SMILES[0])],
            strip_stereo=True,
        )


@pytest.mark.slow
def test_item5_epoch1_fast_fail_health_probe_catches_nan_clamped_and_frozen(tmp_path: Path):
    """Item #5: Epoch-1 fast-fail sanity probe catches NaN weights, clamped scalars, and frozen models
    immediately after epoch 1 (stopping BEFORE epochs 2..5 and quarantining best*.pt) on BOTH Ranker & FLARE."""
    # --- Unit checks on evaluate_ranker_epoch1_sanity & evaluate_flare_epoch1_sanity ---
    rk = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=151)
    r_cfg = train_ranker_v3.TrainConfig(epochs=10, min_epochs_for_health_gate=5, unfreeze_top_layers=1)
    ok_temp = train_ranker_v3.Temperature(0.025, learn=True, min_temp=0.003, max_temp=0.5)
    mv_r_ok = {"dreams_layer_1": {"rel_l2": 0.02}, "structure_encoder": {"rel_l2": 0.10}}
    p_r_ok = train_ranker_v3.evaluate_ranker_epoch1_sanity(rk, ok_temp, mv_r_ok, r_cfg)
    assert p_r_ok["passed"] is True and p_r_ok["enforced"] is True

    # Clamped temperature -> FAIL
    bad_temp = train_ranker_v3.Temperature(0.00305, learn=True, min_temp=0.003, max_temp=0.5)
    p_r_clamp = train_ranker_v3.evaluate_ranker_epoch1_sanity(rk, bad_temp, mv_r_ok, r_cfg)
    assert p_r_clamp["passed"] is False and "scalars_unclamped" in p_r_clamp["failures"]

    # Frozen weights -> FAIL
    mv_r_frz = {"dreams_layer_1": {"rel_l2": 0.0}, "structure_encoder": {"rel_l2": 1e-6}}
    p_r_frz = train_ranker_v3.evaluate_ranker_epoch1_sanity(rk, ok_temp, mv_r_frz, r_cfg)
    assert p_r_frz["passed"] is False
    assert "structure_encoder_moved_gt_1e4" in p_r_frz["failures"]
    assert "top_dreams_moved_gt_1e4" in p_r_frz["failures"]

    # NaN weight -> fatal_nonfinite=True
    with torch.no_grad():
        rk.structure_encoder.out_proj.weight[0, 0] = float("nan")
    p_r_nan = train_ranker_v3.evaluate_ranker_epoch1_sanity(rk, ok_temp, mv_r_ok, r_cfg)
    assert p_r_nan["passed"] is False and p_r_nan["fatal_nonfinite"] is True

    # FLARE unit checks
    fl = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=152)
    f_cfg = train_flare_v3.TrainConfig(epochs=10, min_epochs_for_health_gate=5, unfreeze_top_layers=1)
    with torch.no_grad():
        fl.scorer.log_scale.fill_(math.log(30.0))
        fl.scorer.alpha_logit.fill_(0.0)
        fl.scorer.gamma_logit.fill_(0.0)
    mv_f_ok = {"dreams_layer_1": {"rel_l2": 0.03}, "heads": {"rel_l2": 0.20}, "mol_conditioner": {"rel_l2": 0.25}}
    p_f_ok = train_flare_v3.evaluate_flare_epoch1_sanity(fl, mv_f_ok, f_cfg)
    assert p_f_ok["passed"] is True and p_f_ok["enforced"] is True

    with torch.no_grad():
        fl.scorer.log_scale.fill_(math.log(399.0))
    p_f_clamp = train_flare_v3.evaluate_flare_epoch1_sanity(fl, mv_f_ok, f_cfg)
    assert p_f_clamp["passed"] is False and "scalars_unclamped" in p_f_clamp["failures"]

    with torch.no_grad():
        fl.scorer.log_scale.fill_(math.log(30.0))
        fl.scorer.alpha_logit.fill_(float("nan"))
    p_f_nan = train_flare_v3.evaluate_flare_epoch1_sanity(fl, mv_f_ok, f_cfg)
    assert p_f_nan["passed"] is False and p_f_nan["fatal_nonfinite"] is True

    # --- End-to-end fast-fail after epoch 1 (lr=0 frozen optimizer!) on BOTH Ranker & FLARE ---
    env = _make_synthetic_parquet_env(tmp_path)

    r_out = tmp_path / "ep1_fastfail_ranker"
    with pytest.raises(train_ranker_v3.HealthGateError, match="epoch-1 fast-fail"):
        train_ranker_v3.train(
            train_ranker_v3.TrainConfig(
                run_name="ep1_ff_r",
                library=str(env["library"]),
                banned_keys=str(env["banned"]),
                val_exact_formula_panel=str(env["val_panel"]),
                out_dir=str(r_out),
                epochs=5,
                min_epochs_for_health_gate=5,
                strict_health_gate=True,
                batch_size=4,
                max_steps_per_epoch=2,
                n_val_molecules=4,
                unfreeze_top_layers=1,
                lr_pretrained_top=0.0,
                lr_new=0.0,
                lr_cond_tokens=0.0,
                lr_fourier_ext=0.0,
                device="cpu",
                compile_model=False,
                processes=1,
                prefetch_batches=False,
                tiny_model_test=True,
                seed=19,
            )
        )
    r_rec = json.loads((r_out / "ep1_ff_r.json").read_text())
    assert len(r_rec["epochs"]) == 1, "MUST stop immediately after epoch 1, not run epochs 2..5!"
    assert r_rec["epoch1_sanity"]["passed"] is False
    assert r_rec["health_gate_terminal_failure"] is True
    assert not (r_out / "best_ema.pt").exists()
    assert (r_out / "best_ema.FAILED_HEALTH_GATE.pt").is_file()
    assert '"event": "epoch1_sanity"' in (r_out / "metrics.jsonl").read_text()

    f_out = tmp_path / "ep1_fastfail_flare"
    with pytest.raises(train_flare_v3.HealthGateError, match="epoch-1 fast-fail"):
        train_flare_v3.train(
            train_flare_v3.TrainConfig(
                run_name="ep1_ff_f",
                library=str(env["library"]),
                banned_keys=str(env["banned"]),
                val_exact_formula_panel=str(env["val_panel"]),
                out_dir=str(f_out),
                epochs=5,
                min_epochs_for_health_gate=5,
                strict_health_gate=True,
                batch_size=4,
                grad_accum=1,
                max_steps_per_epoch=2,
                n_val_molecules=4,
                unfreeze_top_layers=1,
                lr_dreams_top=0.0,
                lr_graphormer=0.0,
                lr_mol_cond=0.0,
                lr_heads=0.0,
                lr_cond_tokens=0.0,
                lr_fourier_ext=0.0,
                device="cpu",
                compile_dreams=False,
                compile_graphormer=False,
                workers=1,
                tiny_model_test=True,
                seed=21,
            )
        )
    f_rec = json.loads((f_out / "ep1_ff_f.json").read_text())
    assert len(f_rec["epochs"]) == 1, "FLARE MUST stop immediately after epoch 1, not run epochs 2..5!"
    assert f_rec["epoch1_sanity"]["passed"] is False
    assert f_rec["health_gate_terminal_failure"] is True
    assert not (f_out / "best_ema.pt").exists()
    assert (f_out / "best_ema.FAILED_HEALTH_GATE.pt").is_file()
    assert '"event": "epoch1_sanity"' in (f_out / "metrics.jsonl").read_text()


def test_item6_resume_auto_refuses_silent_clobber_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Item #6: Starting a fresh run (including `--resume auto` when `resume_state.pt` is absent) refuses
    with `FileExistsError` BEFORE VM allocation if `best_ema.pt` / `best.pt` / `metrics.jsonl` already exist,
    unless `--overwrite` is explicitly passed or `resume_state.pt` exists."""
    env = _make_synthetic_parquet_env(tmp_path)
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"x")

    for label, mod, build_attr, extra_args in (
        ("flare", colab_flare_v3, "FV3_BUILD", ["--ranker-init", str(dummy), "--glacier-init", str(dummy)]),
        ("ranker", colab_ranker_v3, "RV3_BUILD", ["--dreams-checkpoint", str(dummy)]),
    ):
        build_dir = tmp_path / f"i6_{label}"
        run_name = f"existing_{label}"
        out_dir = build_dir / run_name
        out_dir.mkdir(parents=True)
        (out_dir / "best_ema.pt").write_bytes(b"precious_prior_best")

        monkeypatch.setattr(mod, build_attr, build_dir)
        monkeypatch.setattr(mod, "verify_local_banned_keys", lambda p: {"path": str(p), "n_keys": 2, "holdouts_verified": True})

        # 1. --resume auto with NO resume_state.pt and NO --overwrite -> FileExistsError before any Colab call!
        args_auto = mod.parse_args([
            "train", "--confirm-gpu-spend", "--gpu", "L4", "--fallback-gpu", "", "--max-cu-budget", "50.0",
            "--run-name", run_name, "-s", f"sess-i6-{label}", "--resume", "auto",
            "--library", str(env["library"]), "--banned-keys", str(env["banned"]),
            "--val-exact-formula-panel", str(env["val_panel"]),
            "--exact-formula-negatives", str(dummy), "--train-molecule-formulas", str(dummy),
            "--simulated-manifests", "", *extra_args,
        ])
        with pytest.raises(FileExistsError, match="Pass --overwrite"):
            mod._stage_and_run_colab(args_auto, "train")

        # 2. Default --resume "" without --overwrite -> also raises FileExistsError!
        args_def = mod.parse_args([
            "train", "--confirm-gpu-spend", "--gpu", "L4", "--fallback-gpu", "", "--max-cu-budget", "50.0",
            "--run-name", run_name, "-s", f"sess-i6-def-{label}",
            "--library", str(env["library"]), "--banned-keys", str(env["banned"]),
            "--val-exact-formula-panel", str(env["val_panel"]),
            "--exact-formula-negatives", str(dummy), "--train-molecule-formulas", str(dummy),
            "--simulated-manifests", "", *extra_args,
        ])
        with pytest.raises(FileExistsError, match="Pass --overwrite"):
            mod._stage_and_run_colab(args_def, "train")

        # 3. With --overwrite -> check_no_silent_clobber allows fresh start; with resume_state.pt -> allowed!
        mod.check_no_silent_clobber(out_dir, None, overwrite=True, kind="train")
        mod.check_no_silent_clobber(out_dir, out_dir / "resume_state.pt", overwrite=False, kind="train")
        assert (out_dir / "best_ema.pt").read_bytes() == b"precious_prior_best"


def test_item7_pinned_default_banned_keys_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Item #7: `verify_local_banned_keys` returns verified SHA-256 and raises `RuntimeError` if the default
    `banned_keys_flare_v2.txt` hash mismatches `DEFAULT_BANNED_KEYS_SHA256`."""
    real_default = colab_flare_v3.DEFAULT_BANNED
    if real_default.is_file():
        for mod in (colab_flare_v3, colab_ranker_v3):
            res = mod.verify_local_banned_keys(real_default)
            assert res["sha256"] == colab_flare_v3.DEFAULT_BANNED_KEYS_SHA256
            assert res["default_sha256_verified"] is True

    # Tampered default file (even if non-empty) MUST raise RuntimeError immediately!
    tampered = tmp_path / "banned_keys_flare_v2.txt"
    tampered.write_text("TAMPEREDKEY001-UHFFFAOYSA-N\n")
    for mod in (colab_flare_v3, colab_ranker_v3):
        monkeypatch.setattr(mod, "DEFAULT_BANNED", tampered)
        with pytest.raises(RuntimeError, match="Default banned-keys SHA-256 mismatch"):
            mod.verify_local_banned_keys(tampered)


def test_item8_flare_l4_wall_cap_22h_and_honest_cu_rates():
    """Item #8: FLARE L4 auto wall-timeout is capped at <= 22.0 h (`79200.0 s`) so VMs exit & sync cleanly
    before Colab's ~24 h hard cutoff, and both launchers use realistic conservative A100/H100 CU rates."""
    assert colab_flare_v3.MAX_AUTO_WALL_SECONDS == 22.0 * 3600.0
    assert colab_flare_v3.resolve_wall_seconds("L4", 14, 0.0) <= 22.0 * 3600.0
    assert colab_flare_v3.resolve_wall_seconds("L4", 14, 0.0) == 22.0 * 3600.0
    assert colab_flare_v3.resolve_wall_seconds("L4", 30, 0.0) == 22.0 * 3600.0
    assert colab_flare_v3.resolve_wall_seconds("A100", 14, 0.0) < 22.0 * 3600.0
    assert colab_ranker_v3.resolve_wall_seconds("L4", 30, 0.0) < 22.0 * 3600.0

    for mod in (colab_flare_v3, colab_ranker_v3):
        assert mod.APPROX_CU_PER_HR["A100"] == 12.0
        assert mod.APPROX_CU_PER_HR["H100"] == 18.0
        assert mod.APPROX_CU_PER_HR["L4"] == 2.33
        assert mod.parse_args(["plan"]).unfreeze_top_layers == -1


# ---------------------------------------------------------------------------------------------------
# 10. Step 5 — FLARE eval_dev.py & infer_dev.py v3.1 (strip_stereo + condition_molecule) Parity Tests
# ---------------------------------------------------------------------------------------------------


def test_flare_eval_dev_and_infer_dev_v31_conditioned_and_mixed_strip_stereo_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Verify `pipeline/flare/infer_dev.py` and `pipeline/flare/eval_dev.py` honor per-checkpoint
    `model.strip_stereo` (including mixed `[v3.1, legacy]` in ONE run) AND `model.is_molecule_conditioned`,
    matching production `pipeline/flare/scorer.py` to `< 1e-6` with exact `0.0` chiral-vs-achiral diff on v3.1."""
    from pipeline.flare import eval_dev as flare_eval_dev
    from pipeline.flare import infer_dev as flare_infer_dev
    from pipeline.flare.scorer import score_shortlist_multi
    import pandas as pd

    # Build v3.1 conditioned+stereo-stripped checkpoint with non-zero MoleculeConditioner weights
    fl_v31 = _make_tiny_flare_model(
        strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=310,
    ).eval()
    with torch.no_grad():
        torch.manual_seed(311)
        mc = fl_v31.mol_encoder.conditioner
        assert mc is not None
        for emb in (mc.in_adduct, mc.in_energy, mc.in_instrument, mc.out_adduct, mc.out_energy, mc.out_instrument):
            emb.weight.normal_(0.0, 0.25)
        mc.out_film.weight.normal_(0.0, 0.2)
        mc.out_film.bias.normal_(0.0, 0.1)
    ckpt_v31 = tmp_path / "flare_v31.pt"
    fl_v31.save(ckpt_v31, config={"run_name": "tiny_fl31", "intensity_transform": "linear"})

    # Build legacy unconditioned, stereo-sensitive, 7-token checkpoint
    fl_leg = _make_tiny_flare_model(
        strip_stereo=False, instrument_vocab_size=7, condition_molecule=False, seed=312,
    ).eval()
    ckpt_leg = tmp_path / "flare_leg.pt"
    fl_leg.save(ckpt_leg, config={"run_name": "tiny_fl_leg", "intensity_transform": "linear"})

    # Synthetic dev candidates with chiral enantiomers + stereo-free counterparts + invalid SMILES
    cand_df = pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "M0", "key": "K0_R", "orig_row": 1, "smiles": "C[C@@H](O)C(=O)O"},
        {"dataset": "enveda_natural_products", "molecule_id": "M0", "key": "K0_S", "orig_row": 2, "smiles": "C[C@H](O)C(=O)O"},
        {"dataset": "enveda_natural_products", "molecule_id": "M0", "key": "K0_F", "orig_row": 3, "smiles": "CC(O)C(=O)O"},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K1_R", "orig_row": 4, "smiles": "C[C@@H](N)Cc1ccccc1"},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K1_S", "orig_row": 5, "smiles": "C[C@H](N)Cc1ccccc1"},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K1_F", "orig_row": 6, "smiles": "CC(N)Cc1ccccc1"},
        {"dataset": "enveda_natural_products", "molecule_id": "M1", "key": "K1_BAD", "orig_row": 7, "smiles": "INVALID_SMILES"},
    ])
    cand_p = tmp_path / "dev_candidates.parquet"
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), cand_p)

    # Multi-adduct, multi-instrument, multi-energy spectra (exercises MoleculeConditioner grouping)
    spec_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "M0",
            "ms2_mzs": [60.02, 75.04, 91.05], "ms2_normalized_intensities": [0.4, 1.0, 0.5],
            "precursor_mz": 91.04, "adduct": "[M+H]+", "instrument_type": "timsTOF", "collision_energy_ev": 20.0,
        },
        {
            "dataset": "enveda_natural_products", "molecule_id": "M0",
            "ms2_mzs": [58.01, 73.03, 89.02], "ms2_normalized_intensities": [0.5, 0.9, 1.0],
            "precursor_mz": 89.02, "adduct": "[M-H]-", "instrument_type": "Orbitrap", "collision_energy_ev": 40.0,
        },
        {
            "dataset": "enveda_natural_products", "molecule_id": "M1",
            "ms2_mzs": [91.05, 119.08, 136.11], "ms2_normalized_intensities": [0.8, 1.0, 0.4],
            "precursor_mz": 136.11, "adduct": "[M+H]+", "instrument_type": "timsTOF", "collision_energy_ev": 30.0,
        },
        {
            "dataset": "enveda_natural_products", "molecule_id": "M1",
            "ms2_mzs": [105.07, 134.09, 158.09], "ms2_normalized_intensities": [0.3, 0.7, 1.0],
            "precursor_mz": 158.09, "adduct": "[M+Na]+", "instrument_type": "QTOF", "collision_energy_ev": 50.0,
        },
    ])
    spec_p = tmp_path / "dev_spectra.parquet"
    pq.write_table(pa.Table.from_pandas(spec_df, preserve_index=False), spec_p)

    # 1. Run infer_dev.run_dev_inference with BOTH v3.1 and legacy checkpoints in ONE mixed pass
    out_dir = tmp_path / "infer_dev_out"
    summary = flare_infer_dev.run_dev_inference(
        cand_p, spec_p, {"fl31": ckpt_v31, "fl_leg": ckpt_leg}, out_dir,
        device_str="cpu", workers=1, parity_molecules=32,
    )
    assert summary["checkpoints"]["fl31"]["strip_stereo"] is True
    assert summary["checkpoints"]["fl31"]["condition_molecule"] is True
    assert summary["checkpoints"]["fl31"]["use_simulated_inst_token"] is True
    assert summary["checkpoints"]["fl_leg"]["strip_stereo"] is False
    assert summary["checkpoints"]["fl_leg"]["condition_molecule"] is False
    assert summary["checkpoints"]["fl_leg"]["use_simulated_inst_token"] is False

    df_v31 = pq.read_table(out_dir / "dev_unseen_flare_fl31.parquet").to_pandas()
    df_leg = pq.read_table(out_dir / "dev_unseen_flare_fl_leg.parquet").to_pandas()

    # Stereo invariance on v3.1 (< 1e-6, allowing <=1 float32 ULP across SIMD batch rows), stereo sensitivity preserved on legacy!
    for col in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
        assert abs(float(df_v31[col].iloc[0] - df_v31[col].iloc[2])) < 1e-6
        assert abs(float(df_v31[col].iloc[1] - df_v31[col].iloc[2])) < 1e-6
        assert abs(float(df_v31[col].iloc[3] - df_v31[col].iloc[5])) < 1e-6
        assert abs(float(df_v31[col].iloc[4] - df_v31[col].iloc[5])) < 1e-6
    assert abs(float(df_leg["flare_score"].iloc[0] - df_leg["flare_score"].iloc[2])) > 1e-6
    assert bool(df_v31["simulable"].iloc[6]) is False and np.isnan(df_v31["flare_score"].iloc[6])
    assert bool(df_leg["simulable"].iloc[6]) is False and np.isnan(df_leg["flare_score"].iloc[6])

    # 2. Verify < 1e-6 parity against production pipeline/flare/scorer.py::score_shortlist_multi
    mzs_l = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_mzs"].tolist()]
    its_l = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_normalized_intensities"].tolist()]
    off = np.r_[0, np.cumsum([len(m) for m in mzs_l])].astype(np.int64)
    spec_r = {
        "mol": np.array([0, 0, 1, 1], dtype=np.int64),
        "off": off,
        "mz": np.concatenate(mzs_l),
        "it": np.concatenate(its_l),
        "precursor": spec_df["precursor_mz"].to_numpy(np.float64),
        "adduct": spec_df["adduct"].tolist(),
        "instrument": spec_df["instrument_type"].tolist(),
        "energies": [[float(e)] for e in spec_df["collision_energy_ev"].tolist()],
    }
    mol_arr = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    sl_idx = np.arange(len(cand_df), dtype=np.int64)
    prod = score_shortlist_multi(
        [ckpt_v31, ckpt_leg], mol_arr, sl_idx, cand_df["smiles"].tolist(), spec_r, 2,
        adduct_weights_tables=["legacy", "legacy"], pooling="weighted-mean",
        strip_stereo=False, device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    for df_got, prod_ref in ((df_v31, prod[0]), (df_leg, prod[1])):
        for col in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
            g = df_got[col].to_numpy(np.float64)
            r = np.asarray(prod_ref[col], dtype=np.float64)
            assert np.all(np.isnan(g) == np.isnan(r))
            fin = np.isfinite(r)
            assert float(np.max(np.abs(g[fin] - r[fin]))) < 1e-6

    # 3. Verify eval_dev.verify_cpu_load_and_parity on BOTH v3.1 (conditioned+strip_stereo) and legacy!
    par_v31 = flare_eval_dev.verify_cpu_load_and_parity(
        ckpt_v31, out_dir / "gpu_parity_sample.parquet", spec_p, n_check=32,
    )
    assert par_v31["strict_load_ok"] is True
    assert par_v31["strip_stereo"] is True
    assert par_v31["condition_molecule"] is True
    assert par_v31["use_simulated_inst_token"] is True
    assert par_v31["parity_rows_checked"] == 6
    assert max(par_v31["max_abs_diff"].values()) < 1e-5

    # Build a legacy parity parquet and verify legacy unconditioned path in eval_dev too
    leg_par_p = tmp_path / "leg_parity.parquet"
    leg_par_df = df_leg[df_leg["simulable"]].copy()
    leg_par_df["smiles"] = cand_df.loc[df_leg["simulable"], "smiles"].tolist()
    pq.write_table(pa.Table.from_pandas(leg_par_df, preserve_index=False), leg_par_p)
    par_leg = flare_eval_dev.verify_cpu_load_and_parity(ckpt_leg, leg_par_p, spec_p, n_check=32)
    assert par_leg["strict_load_ok"] is True
    assert par_leg["strip_stereo"] is False
    assert par_leg["condition_molecule"] is False
    assert par_leg["use_simulated_inst_token"] is False
    # Unconditioned infer_dev stores atom_tokens in fp16 while eval_dev evaluates directly in fp32 (< 1e-4; global is exact fp32)
    assert par_leg["max_abs_diff"]["flare_global"] < 1e-6
    assert max(par_leg["max_abs_diff"].values()) < 1e-4

    # 4. Warning #7 regression: infer_dev.py masks spectra whose peak_tokens (pt) OR peak_weights (pw) are non-finite even if pg is finite!
    orig_load = flare_infer_dev.FlareMaxSimModel.load

    def _load_with_bad_pt(cls, path, device="cpu"):
        m, rec = orig_load(path, device=device)
        orig_enc = m.encode_spectra

        def _poisoned_enc(qb):
            out = dict(orig_enc(qb))
            # Poison spectrum 0's peak_tokens with NaN while keeping global_vec finite!
            pt_bad = out["peak_tokens"].clone()
            pt_bad[0, 0, 0] = float("nan")
            out["peak_tokens"] = pt_bad
            return out

        m.encode_spectra = _poisoned_enc  # type: ignore[method-assign]
        return m, rec

    monkeypatch.setattr(flare_infer_dev.FlareMaxSimModel, "load", classmethod(_load_with_bad_pt))
    out_nan = tmp_path / "infer_dev_nan_guard"
    flare_infer_dev.run_dev_inference(cand_p, spec_p, {"fl31": ckpt_v31}, out_nan, device_str="cpu", workers=1)
    df_nan = pq.read_table(out_nan / "dev_unseen_flare_fl31.parquet").to_pandas()
    # M0 has 2 spectra (spec 0 poisoned in pt, spec 1 healthy) -> masked cleanly, all simulable M0 rows remain finite!
    assert np.isfinite(df_nan.loc[df_nan["simulable"], "flare_score"].to_numpy()).all()


# ---------------------------------------------------------------------------------------------------
# 11. Targeted Instrument Remapping (`timsTOF->QTOF`, `timsTOF->unknown`) Across Ranker, FLARE & Config
# ---------------------------------------------------------------------------------------------------


def test_targeted_instrument_override_ranker_flare_and_config_roundtrip(tmp_path: Path):
    """Verify `apply_instrument_override` remaps ONLY the targeted source instrument while preserving others,
    and verify end-to-end Ranker, FLARE, `combiner`, `scorers`, `PipelineConfig`, and `kaggle_upload` wiring."""
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU
    from pipeline.flare.scorer import score_shortlist_multi
    from pipeline.isomer_rank import combiner, contrastive, scorers

    # 1. apply_instrument_override unit checks
    sample_insts = ["timsTOF", "Bruker timsTOF Pro", "Orbitrap", "LC-ESI-QTOF", "QTOF", None, "unknown"]
    assert feat.apply_instrument_override(sample_insts, None) == sample_insts
    assert feat.apply_instrument_override(sample_insts, "") == sample_insts
    assert feat.apply_instrument_override(sample_insts, "timsTOF->QTOF") == [
        "QTOF", "QTOF", "Orbitrap", "LC-ESI-QTOF", "QTOF", None, "unknown",
    ]
    assert feat.apply_instrument_override(sample_insts, "timsTOF->unknown") == [
        "unknown", "unknown", "Orbitrap", "LC-ESI-QTOF", "QTOF", None, "unknown",
    ]
    assert feat.apply_instrument_override(sample_insts, "unknown") == ["unknown"] * len(sample_insts)
    for bad in ("timsTOF->FT-ICR", "bogus", "QTOF->Orbitrap"):
        with pytest.raises(ValueError, match="instrument_override"):
            feat.apply_instrument_override(sample_insts, bad)

    # 2. PipelineConfig + notebook_source + notebook_stack_options roundtrip
    w_name = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
    pcfg = CFG.PipelineConfig.from_dict(
        {
            "weights": w_name,
            "ranker_instrument_override": "timsTOF->QTOF",
            "flare_checkpoint": "flare_v31_seedA.pt",
            "flare_instrument_override": "timsTOF->unknown",
        },
        kaggle_mode=True,
    )
    assert pcfg.ranker_instrument_override == "timsTOF->QTOF"
    assert pcfg.flare_instrument_override == "timsTOF->unknown"
    assert pcfg.to_stage_kwargs()["ranker_instrument_override"] == "timsTOF->QTOF"
    assert pcfg.to_run_kwargs()["ranker_instrument_override"] == "timsTOF->QTOF"
    stack = pcfg.to_stack_options(weights_block=KU.notebook_set(w_name))
    assert stack["ranker_instrument_override"] == "timsTOF->QTOF"
    assert stack["flare_instrument_override"] == "timsTOF->unknown"
    src = KU.notebook_source(w_name, stack_options=stack, commit_smoke_n=12)
    assert "RANKER_INSTRUMENT_OVERRIDE = 'timsTOF->QTOF'" in src
    assert "FLARE_INSTRUMENT_OVERRIDE = 'timsTOF->unknown'" in src

    resolved = CFG.notebook_stack_options(
        {
            "FLARE": "flare_v31_seedA.pt",
            "RANKER_INSTRUMENT_OVERRIDE": "timsTOF->QTOF",
            "FLARE_INSTRUMENT_OVERRIDE": "timsTOF->unknown",
        },
        one_fn=lambda n: Path(f"/kaggle/input/{n}"),
        copy_fn=lambda p, _t: p,
    )
    assert resolved["ranker_instrument_override"] == "timsTOF->QTOF"
    assert resolved["flare_instrument_override"] == "timsTOF->unknown"

    with pytest.raises(ValueError, match="ranker_instrument_override"):
        CFG.PipelineConfig.from_dict({"ranker_instrument_override": "bad_override"})
    with pytest.raises(ValueError, match="--ranker-instrument-override requires a weight set with the ranker"):
        CFG.PipelineConfig(ranker_instrument_override="timsTOF->QTOF").validate(weights_block={"a": 1.0}, resolve_paths=False)

    # combiner.configure stores ranker_instrument_override and scorers.ranker_cosine refuses cache + override
    cfg_c = combiner.configure(w_name, ["M0"], 1.0, log=lambda *a: None, ranker_instrument_override="timsTOF->QTOF")
    assert cfg_c.ranker["instrument_override"] == "timsTOF->QTOF"
    assert cfg_c.describe()["ranker_instrument_override"] == "timsTOF->QTOF"
    with pytest.raises(ValueError, match="cannot be used with precomputed dev cosine"):
        scorers.ranker_cosine(
            cfg_c.ranker, tmp_path, tmp_path / "s.parquet", ["M0"],
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
            tmp_path, [tmp_path / "c0", tmp_path / "c1", tmp_path / "c2", tmp_path / "c3"], 1, 1, lambda *a: None,
        )

    # 3. Ranker mixed [v3.1 inst-conditioned, legacy no-inst-token] targeted remapping
    rk_inst = _make_tiny_pair_model(strip_stereo=True, instrument_vocab_size=8, seed=701).eval()
    rk_inst_p = tmp_path / "rk_v31_inst.pt"
    rk_inst.save(rk_inst_p, config={"intensity_transform": "linear"})

    torch.manual_seed(702)
    bb_leg = DreamsBackbone(backbone_args(TINY_DREAMS_ARGS))
    se_leg = SpectrumEncoder(bb_leg, condition_mode="additive", use_instrument_token=False, fourier_periods=(2000.0, 4000.0))
    st_leg = HybridStructureEncoder(out_dim=64, hidden_fp=64, hidden_maccs=16, hidden_desc=16, n_blocks=1, swiglu_hidden=64, dropout=0.0)
    rk_noinst = PairModel(se_leg, st_leg, vars(backbone_args(TINY_DREAMS_ARGS)), mixed_precision=False, strip_stereo=False).eval()
    rk_noinst_p = tmp_path / "rk_leg_noinst.pt"
    rk_noinst.save(rk_noinst_p, config={"intensity_transform": "linear"})

    # 2 molecules: M0 is timsTOF, M1 is Orbitrap
    smis = ["O=C(O)c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    kc = np.array([0, 1, 0, 1], dtype=np.int64)
    spec_mix = {
        "mol": np.array([0, 1], dtype=np.int64),
        "off": np.array([0, 3, 6], dtype=np.int64),
        "mz": np.array([91.05, 119.05, 147.04, 91.05, 119.05, 147.04], dtype=np.float64),
        "it": np.array([0.4, 1.0, 0.6, 0.5, 0.9, 0.7], dtype=np.float64),
        "precursor": np.array([180.08, 180.08], dtype=np.float64),
        "adduct": ["[M+H]+", "[M+H]+"],
        "instrument": ["timsTOF", "Orbitrap"],
        "energies": [[20.0], [30.0]],
    }
    spec_qtof_m0 = {**spec_mix, "instrument": ["QTOF", "Orbitrap"]}

    r_list = [
        contrastive.Ranker(rk_inst_p, device="cpu", threads=1, log=lambda *a: None),
        contrastive.Ranker(rk_noinst_p, device="cpu", threads=1, log=lambda *a: None),
    ]
    out_nat = contrastive.cosines_of_several(r_list, mol_arr, kc, lambda c: [smis[int(i)] for i in c], spec_mix, 2, processes=1, log=lambda *a: None)
    out_t2q = contrastive.cosines_of_several(
        r_list, mol_arr, kc, lambda c: [smis[int(i)] for i in c], spec_mix, 2, processes=1, log=lambda *a: None,
        instrument_override="timsTOF->QTOF",
    )
    out_ref = contrastive.cosines_of_several(r_list, mol_arr, kc, lambda c: [smis[int(i)] for i in c], spec_qtof_m0, 2, processes=1, log=lambda *a: None)

    # v3.1 inst-conditioned: M0 (timsTOF) changes to exact QTOF; M1 (Orbitrap) is 100% untouched!
    assert np.max(np.abs(out_t2q[0]["cosine"] - out_ref[0]["cosine"])) < 1e-6
    assert np.max(np.abs(out_t2q[0]["cosine"][:2] - out_nat[0]["cosine"][:2])) > 1e-5
    assert np.max(np.abs(out_t2q[0]["cosine"][2:] - out_nat[0]["cosine"][2:])) == 0.0
    # Legacy no-inst-token: 100% invariant on BOTH M0 and M1!
    assert np.max(np.abs(out_t2q[1]["cosine"] - out_nat[1]["cosine"])) == 0.0

    # 4. FLARE v3.1 conditioned targeted remapping (BOTH spectrum encoder AND MoleculeConditioner!)
    fl_v31 = _make_tiny_flare_model(strip_stereo=True, instrument_vocab_size=8, condition_molecule=True, seed=703).eval()
    with torch.no_grad():
        torch.manual_seed(704)
        mc = fl_v31.mol_encoder.conditioner
        assert mc is not None
        for emb in (mc.in_adduct, mc.in_energy, mc.in_instrument, mc.out_adduct, mc.out_energy, mc.out_instrument):
            emb.weight.normal_(0.0, 0.25)
        mc.out_film.weight.normal_(0.0, 0.2)
    fl_p = tmp_path / "fl_v31_inst.pt"
    fl_v31.save(fl_p, config={"intensity_transform": "linear"})

    sl_all = np.arange(4, dtype=np.int64)
    sl_smis = [smis[i] for i in kc.tolist()]
    fl_nat = score_shortlist_multi([fl_p], mol_arr, sl_all, sl_smis, spec_mix, 2, device="cpu", threads=1, processes=1, log=lambda *a: None)[0]
    fl_t2q = score_shortlist_multi(
        [fl_p], mol_arr, sl_all, sl_smis, spec_mix, 2, instrument_override="timsTOF->QTOF",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )[0]
    fl_ref = score_shortlist_multi([fl_p], mol_arr, sl_all, sl_smis, spec_qtof_m0, 2, device="cpu", threads=1, processes=1, log=lambda *a: None)[0]
    assert fl_t2q["info"]["instrument_override"] == "timsTOF->QTOF"
    assert np.max(np.abs(fl_t2q["flare_score"] - fl_ref["flare_score"])) < 1e-6
    assert np.max(np.abs(fl_t2q["flare_score"][:2] - fl_nat["flare_score"][:2])) > 1e-5
    assert np.max(np.abs(fl_t2q["flare_score"][2:] - fl_nat["flare_score"][2:])) < 1e-6


def test_flare_cache_isolates_strip_stereo_and_targeted_instrument_override(tmp_path: Path):
    """FLARE disk cache preserves default keys while strictly isolating strip_stereo=True and timsTOF->QTOF."""
    from pipeline.flare.scorer import _resolve_flare_cache_ctx

    base_kw = dict(
        ckpt_sha="a" * 64,
        spectra_path=None,
        spectra_sha256="b" * 64,
        molecules=["m0"],
        flare_mode="combined",
        adduct_weights_table="formate_equal",
        pooling="weighted-mean",
        cache_dir=tmp_path / "fl_cache",
        shared_cache_dirs=[],
        extra_cache_sig=None,
    )
    c_default = _resolve_flare_cache_ctx(**base_kw, strip_stereo=False, instrument_override=None)
    c_ss = _resolve_flare_cache_ctx(**base_kw, strip_stereo=True, instrument_override=None)
    c_t2q = _resolve_flare_cache_ctx(**base_kw, strip_stereo=False, instrument_override="timsTOF->QTOF")
    c_both = _resolve_flare_cache_ctx(**base_kw, strip_stereo=True, instrument_override="timsTOF->QTOF")
    assert c_default is not None and c_ss is not None and c_t2q is not None and c_both is not None
    # Default extra_sig omits strip_stereo so pre-existing warmed cache buckets on main keep identical keys
    assert "strip_stereo" not in c_default["meta"]["extra_sig"]
    assert c_ss["meta"]["extra_sig"]["strip_stereo"] is True
    assert c_t2q["meta"]["extra_sig"]["instrument_override"] == "timsTOF->QTOF"
    assert len({c_default["key"], c_ss["key"], c_t2q["key"], c_both["key"]}) == 4




