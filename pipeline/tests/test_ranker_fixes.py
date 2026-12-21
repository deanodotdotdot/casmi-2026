"""Comprehensive CPU unit tests for the Ranker-v2 trainer, validation, optimization, observability,
and ADDUCT_WEIGHTS bug fixes (`exp-ranker-fixes`).

Covers:
1. Deterministic multi-spectrum `validate()`: exact 0.0 diff across epochs/RNG seeds, multi-spectrum pooling,
   per-adduct MRR@25 (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`), `pos_only` vs `neg_only` polarity slices,
   `gain_over_blind` (including spectrum-blind zero-gain sanity check), and exact-formula PubChem-inclusive
   validation panel (both Schema A explicit panel and Schema B formula table).
2. Proper AdamW parameter groups: `weight_decay == 0.0` on EVERY LayerNorm, ScaleNorm, bias/biases,
   ConditionTokens embedding table, and `Temperature.log_t`; `FourierExtension` uses `lr_fourier_ext`;
   every trainable parameter appears in exact 1 group (no missing or duplicated parameters); frozen backbone
   parameters are untouched during warmup and `Temperature.log_t` has zero weight-decay pull.
3. LR schedule: step-0 linear warmup ramps smoothly near 0 -> 1 AND DreaMS backbone unfreeze warmup ramps
   `pretrained_*` smoothly near 0 -> 1 over `unfreeze_warmup_steps` while `new_*` / `fourier_ext_*` follow
   smooth continuous cosine decay.
4. `condition_dropout = 0.0` default: zero adducts are dropped to `unknown` during batch collation.
5. Full observability + EMA + late-curriculum checkpoint retention: 3-step/epoch synthetic CPU training smoke test
   verifying pre-clip per-module grad norms, captured `clip_grad_norm_`, `clip_rate`, `fourier_ext_rms / ff_fourier_rms`
   ratio, `update_to_weight_ratio`, `s2t`/`t2s` directional InfoNCE losses, per-adduct train losses, `metrics.jsonl`,
   EMA checkpoint save + `strict=True` round-trip under both trainer and production `PairModel.load`, and
   `save_curriculum_epochs` / `keep_last_k` retention; plus `colab_ranker_v2.build_train_cmd()` CLI forwarding.
6. `ADDUCT_WEIGHTS` preset `"formate_equal"` vs `"legacy"` exact pooling behavior, `combiner.configure` +
   `scorers.ranker_cosine` resolution, backward compatibility, and installed checkpoints `strict=True` check.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
RANKER_V2_PARENT = REPO_ROOT / "pipeline" / "results" / "ranker_v2"

from pipeline.isomer_rank import combiner, contrastive, cosine_cache, scorers, stage  # noqa: E402
from pipeline.isomer_rank.model import PairModel as InferencePairModel  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

# Populated inside module-scoped fixture so sibling tests never see sys.modules["ranker*"] contaminated.
DreamsBackbone = backbone_args = None
ADDUCT_VOCAB = N_PEAKS = UNKNOWN_ID = Batch = SpectrumStore = None
Temperature = info_nce = None
FingerprintEncoder = PairModel = SpectrumEncoder = apply_regime = cosine_decay = curriculum_restart = None
Config = Data = ModelEMA = OBSERVABILITY_MODULES = TRACKED_ADDUCTS = ValExactFormulaPanel = None
_blind_vector = _json_safe = _pool_embeddings = _rank_candidates = set_train_mode = None
group_learning_rates = make_config = module_parameters = parameter_groups = parameter_rms_norms = None
parse_overrides = resolve_lr_warmup_steps = resolve_unfreeze_warmup_steps = step_lr_multiplier = None
train = validate = None


@pytest.fixture(scope="module", autouse=True)
def _isolate_ranker_v2_imports():
    saved_path = list(sys.path)
    saved_modules = {k: v for k, v in sys.modules.items() if k == "ranker" or k.startswith("ranker.")}
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(RANKER_V2_PARENT))
    try:
        from ranker.backbone import DreamsBackbone as _DB, backbone_args as _ba
        from ranker.data import ADDUCT_VOCAB as _AV, N_PEAKS as _NP, UNKNOWN_ID as _UID, Batch as _Batch, SpectrumStore as _SS
        from ranker.loss import Temperature as _Temp, info_nce as _ince
        from ranker.model import (
            FingerprintEncoder as _FE,
            PairModel as _PM,
            SpectrumEncoder as _SE,
            apply_regime as _ar,
            cosine_decay as _cd,
            curriculum_restart as _cr,
        )
        from ranker.train import (
            OBSERVABILITY_MODULES as _OM,
            TRACKED_ADDUCTS as _TA,
            Config as _Cfg,
            Data as _Data,
            ModelEMA as _EMA,
            ValExactFormulaPanel as _VEP,
            _blind_vector as _bv,
            _json_safe as _js,
            _pool_embeddings as _pe,
            _rank_candidates as _rc,
            group_learning_rates as _glr,
            make_config as _mc,
            module_parameters as _mp,
            parameter_groups as _pg,
            parameter_rms_norms as _prms,
            parse_overrides as _po,
            resolve_lr_warmup_steps as _rlw,
            resolve_unfreeze_warmup_steps as _ruw,
            set_train_mode as _stm,
            step_lr_multiplier as _slm,
            train as _tr,
            validate as _val,
        )

        globals().update(
            DreamsBackbone=_DB,
            backbone_args=_ba,
            ADDUCT_VOCAB=_AV,
            N_PEAKS=_NP,
            UNKNOWN_ID=_UID,
            Batch=_Batch,
            SpectrumStore=_SS,
            Temperature=_Temp,
            info_nce=_ince,
            FingerprintEncoder=_FE,
            PairModel=_PM,
            SpectrumEncoder=_SE,
            apply_regime=_ar,
            cosine_decay=_cd,
            curriculum_restart=_cr,
            Config=_Cfg,
            Data=_Data,
            ModelEMA=_EMA,
            OBSERVABILITY_MODULES=_OM,
            TRACKED_ADDUCTS=_TA,
            ValExactFormulaPanel=_VEP,
            _blind_vector=_bv,
            _json_safe=_js,
            _pool_embeddings=_pe,
            _rank_candidates=_rc,
            group_learning_rates=_glr,
            make_config=_mc,
            module_parameters=_mp,
            parameter_groups=_pg,
            parameter_rms_norms=_prms,
            parse_overrides=_po,
            resolve_lr_warmup_steps=_rlw,
            resolve_unfreeze_warmup_steps=_ruw,
            set_train_mode=_stm,
            step_lr_multiplier=_slm,
            train=_tr,
            validate=_val,
        )
        yield
    finally:
        for k in [m for m in list(sys.modules) if m == "ranker" or m.startswith("ranker.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


TINY_BACKBONE_ARGS = {
    "d_fourier": 32,
    "d_peak": 16,
    "d_mz_token": 0,
    "n_layers": 2,
    "n_heads": 4,
    "fourier_strategy": "voronov_et_al",
    "fourier_num_freqs": 32,
    "fourier_min_freq": 1e-3,
    "fourier_trainable": False,
    "ff_fourier_depth": 2,
    "ff_fourier_d": 32,
    "ff_peak_depth": 1,
    "dropout": 0.0,
    "att_dropout": 0.0,
    "ff_dropout": 0.0,
    "residual_dropout": 0.0,
    "no_ffs_bias": False,
    "no_transformer_bias": False,  # include transformer biases too so no-decay covers them
    "pre_norm": True,
    "scnorm": False,
    "attn_mech": "dot-product",
    "charge_feature": False,
    "graphormer_mz_diffs": True,
    "graphormer_parametrized": False,
    "vanilla_transformer": False,
    "max_mz": 1000.0,
    "prec_intens": 1.1,
    "max_tbxic_stdev": 1e-4,
}


def _make_tiny_model(
    seed: int = 0,
    use_instrument_token: bool = False,
    learn_temperature: bool = False,
    fourier_periods=(2000.0, 4000.0),
    backbone_override: dict | None = None,
) -> PairModel:
    torch.manual_seed(seed)
    bb_args = dict(TINY_BACKBONE_ARGS)
    if backbone_override:
        bb_args.update(backbone_override)
    bb = DreamsBackbone(backbone_args(bb_args))
    enc = SpectrumEncoder(bb, fourier_periods=fourier_periods, condition_mode="additive", use_instrument_token=use_instrument_token)
    struct = FingerprintEncoder(out_dim=bb.d_model)
    return PairModel(
        enc, struct, Temperature(0.05, learn=learn_temperature), dict(vars(bb.args)), mixed_precision=False
    )


def _build_rich_synthetic_dataset(tmp_path: Path) -> dict[str, Path]:
    """Synthetic dataset with multi-adduct spectra ([M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Na]+),
    pos_only, neg_only, and dual-polarity validation molecules, plus exact-formula PubChem-inclusive validation panels."""
    smiles_pool = [
        "CCO", "CCC", "CCCC", "CC(C)O", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
        "CC(=O)OC", "CCC(=O)O", "CCCCO", "CC(C)CO", "c1ccncc1", "CC(=O)N", "CCNCC", "CCOCC",
        "C1CCCCC1", "C1CCCC1", "CC1CCCCC1", "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(=O)c1ccccc1",
        "COc1ccccc1", "CCOc1ccccc1", "CCOC(=O)C", "CCC(=O)OC", "CCCC(=O)O", "CCCCC", "CCCCCC", "CC(C)CC",
        "CC(C)(C)O", "CC(O)CC", "CCC(O)C", "CC(=O)CC", "CCC(=O)CC", "c1ccc(C)cc1C", "c1ccc(Cl)cc1", "c1ccc(F)cc1",
        "CC(N)C(=O)O", "NCC(=O)O", "CCC(=O)N", "CCCC(=O)N", "c1ccc(OC)cc1", "c1ccc(CC)cc1",
    ]
    n_lib = 30
    lib_keys = [f"LIBMOL{i:08d}" for i in range(n_lib)]
    pool_extra_keys = [f"POOLMO{i:08d}" for i in range(8)]
    pubchem_decoy_keys = [f"PUBDEC{i:08d}" for i in range(6)]

    # Assign diverse adduct patterns across molecules so validation always has pos_only, neg_only, dual, and all 4 tracked adducts
    adduct_patterns = [
        ["[M+H]+", "[M+Na]+"],                         # pos_only
        ["[M-H]-", "[M+CH2O2-H]-"],                    # neg_only
        ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"],  # dual with all 4 tracked adducts
        ["[M+H]+", "[M-H]-"],                          # dual
    ]

    l_k, l_s, l_a, l_i, l_ce, l_p, l_mz, l_it, l_ing = [], [], [], [], [], [], [], [], []
    for idx, k in enumerate(lib_keys):
        pat = adduct_patterns[idx % len(adduct_patterns)]
        for rep, ad in enumerate(pat):
            l_k.append(k)
            l_s.append(smiles_pool[idx])
            l_a.append(ad)
            l_i.append("timsTOF")
            l_ce.append([20.0 + 15.0 * rep])
            l_p.append(150.0 + idx * 0.0001 + rep * 0.05)
            l_mz.append([50.0 + idx + rep * 3.0, 80.0 + idx + rep * 2.0, 110.0 + idx + rep])
            l_it.append([0.2 + 0.1 * rep, 0.6, 1.0])
            l_ing.append("mona" if idx % 3 else "enveda-180")
    lib_path = tmp_path / "combined.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(l_k, pa.string()),
            "normalized_smiles": pa.array(l_s, pa.string()),
            "adduct": pa.array(l_a, pa.string()),
            "instrument_class": pa.array(l_i, pa.string()),
            "collision_energy_ev": pa.array(l_ce, pa.list_(pa.float64())),
            "precursor_mz": pa.array(l_p, pa.float64()),
            "ms2_mzs": pa.array(l_mz, pa.list_(pa.float32())),
            "ms2_normalized_intensities": pa.array(l_it, pa.list_(pa.float32())),
            "ingest_lib": pa.array(l_ing, pa.string()),
        }),
        lib_path,
    )

    all_pool_keys = lib_keys + pool_extra_keys
    pool_path = tmp_path / "pool.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(all_pool_keys, pa.string()),
            "smiles": pa.array(smiles_pool[: len(all_pool_keys)], pa.string()),
            "exact_mass": pa.array([150.0 + 1e-5 * i for i in range(len(all_pool_keys))], pa.float64()),
            "tier": pa.array(["A"] * len(all_pool_keys), pa.string()),
        }),
        pool_path,
    )

    # Exact-formula validation panel (Schema A: explicit per-molecule panel with PubChem-only decoys NOT in pool_A)
    p_mk, p_ck, p_smi, p_ans, p_pub = [], [], [], [], []
    for idx, k in enumerate(lib_keys):
        # Answer itself (annotated)
        p_mk.append(k); p_ck.append(k); p_smi.append(smiles_pool[idx]); p_ans.append(True); p_pub.append(False)
        # 2 annotated decoys + 3 PubChem-only decoys (novel keys outside pool_A)
        for j in range(2):
            dk = lib_keys[(idx + j + 1) % n_lib]
            p_mk.append(k); p_ck.append(dk); p_smi.append(smiles_pool[(idx + j + 1) % n_lib]); p_ans.append(False); p_pub.append(False)
        for j, pk in enumerate(pubchem_decoy_keys[:3]):
            p_mk.append(k); p_ck.append(pk); p_smi.append(smiles_pool[len(all_pool_keys) + j]); p_ans.append(False); p_pub.append(True)
    panel_a_path = tmp_path / "val_panel_schema_a.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(p_mk, pa.string()),
            "candidate_key": pa.array(p_ck, pa.string()),
            "smiles": pa.array(p_smi, pa.string()),
            "is_answer": pa.array(p_ans, pa.bool_()),
            "pubchem_only": pa.array(p_pub, pa.bool_()),
        }),
        panel_a_path,
    )

    # Exact-formula validation panel (Schema B: formula_key table)
    f_fk, f_mk, f_smi, f_ann = [], [], [], []
    for idx, k in enumerate(lib_keys):
        f_fk.append(1001 + (idx % 3))
        f_mk.append(k)
        f_smi.append(smiles_pool[idx])
        f_ann.append(True)
    for j, pk in enumerate(pubchem_decoy_keys):
        f_fk.append(1001 + (j % 3))
        f_mk.append(pk)
        f_smi.append(smiles_pool[len(all_pool_keys) + j])
        f_ann.append(False)
    panel_b_path = tmp_path / "val_panel_schema_b.parquet"
    pq.write_table(
        pa.table({
            "formula_key": pa.array(f_fk, pa.uint64()),
            "molecule_key": pa.array(f_mk, pa.string()),
            "smiles": pa.array(f_smi, pa.string()),
            "annotated": pa.array(f_ann, pa.bool_()),
        }),
        panel_b_path,
    )

    ex_path = tmp_path / "exclude.txt"
    ex_path.write_text("EXCLUDED000001\n")
    return {
        "library": lib_path,
        "pool": pool_path,
        "exclude": ex_path,
        "panel_a": panel_a_path,
        "panel_b": panel_b_path,
    }


# ---------------------------------------------------------------------------------------------------------------
# 1. Deterministic multi-spectrum validate(), per-adduct, polarity, gain_over_blind, exact-formula panel
# ---------------------------------------------------------------------------------------------------------------


def test_validate_deterministic_pooled_zero_diff_adducts_blind_and_exact_panel(tmp_path: Path) -> None:
    ds = _build_rich_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        n_val_molecules=12,
        n_train_molecules=18,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        val_exact_formula_panel=str(ds["panel_a"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        results_dir=str(tmp_path / "results"),
    )
    data = Data(cfg, log=lambda *_: None)
    model = _make_tiny_model(seed=13)
    with torch.no_grad():
        model.spectrum_encoder.tokens.adduct.weight.normal_(0.0, 0.2)

    # Default mode must be deterministic_pooled
    assert cfg.val_mode == "deterministic_pooled"

    # Running validate() across 2 different epochs / RNG seeds MUST produce exact 0.0 diff!
    val_ep0 = validate(model, data, np.random.default_rng(1000), torch.device("cpu"), val_mode="deterministic_pooled")
    val_ep1 = validate(model, data, np.random.default_rng(9999), torch.device("cpu"), val_mode="deterministic_pooled")
    assert val_ep0 == val_ep1
    assert abs(val_ep0["mrr@25"] - val_ep1["mrr@25"]) == 0.0
    assert abs(val_ep0["gain_over_blind"] - val_ep1["gain_over_blind"]) == 0.0
    assert abs(val_ep0["exact_formula_panel"]["mrr@25"] - val_ep1["exact_formula_panel"]["mrr@25"]) == 0.0

    # Multi-spectrum pooling: MUST evaluate ALL spectra of all validation molecules (> n_val)
    expected_val_specs = sum(len(data.rows[m]) for m in range(data.n_train, data.n_train + data.n_val))
    assert expected_val_specs > data.n_val
    assert val_ep0["spectra_evaluated"] == expected_val_specs

    # Per-adduct MRR@25 slices present and populated for all 4 tracked adducts
    for ad in TRACKED_ADDUCTS:
        assert ad in val_ep0["by_adduct"]
        ad_entry = val_ep0["by_adduct"][ad]
        assert ad_entry["n"] > 0
        assert ad_entry["gain_over_blind"] == pytest.approx(ad_entry["mrr@25"] - ad_entry["blind_mrr@25"])

    # Polarity slices pos_only, neg_only, dual populated and partition all val molecules
    pol = val_ep0["by_polarity"]
    assert pol["pos_only"]["n"] > 0 and pol["neg_only"]["n"] > 0 and pol["dual"]["n"] > 0
    assert pol["pos_only"]["n"] + pol["neg_only"]["n"] + pol["dual"]["n"] == data.n_val
    assert val_ep0["gain_over_blind"] == pytest.approx(val_ep0["mrr@25"] - val_ep0["blind_mrr@25"])

    # Exact-formula PubChem-inclusive validation panel metrics (Schema A)
    ep = val_ep0["exact_formula_panel"]
    assert ep["n"] == data.n_val
    assert ep["answer_absent"] == 0
    assert ep["pubchem_only_share"] == pytest.approx(0.5)  # 3 PubChem-only out of 6 candidates per molecule
    assert ep["gain_over_blind"] == pytest.approx(ep["mrr@25"] - ep["blind_mrr@25"])
    assert set(ep["groups"]) == {"rest", "enveda180"}
    assert set(ep["by_adduct"]) == set(TRACKED_ADDUCTS)
    assert set(ep["by_polarity"]) == {"pos_only", "neg_only", "dual"}

    # Schema B formula-table panel also loads and evaluates cleanly
    panel_b = ValExactFormulaPanel.load(
        ds["panel_b"],
        data.molecules[data.n_train:],
        data.library_fps,
        data.pool_fps,
        fingerprints_dir=str(tmp_path / "fps_b"),
        processes=1,
        log=lambda *_: None,
    )
    val_b = validate(model, data, None, torch.device("cpu"), val_mode="deterministic_pooled", val_exact_panel=panel_b)
    assert val_b["exact_formula_panel"]["n"] == data.n_val
    assert val_b["exact_formula_panel"]["pubchem_only_share"] > 0.0

    # Legacy opt-in mode evaluates exactly 1 spectrum per molecule
    val_leg = validate(model, data, np.random.default_rng(7), torch.device("cpu"), val_mode="legacy_single")
    assert val_leg["val_mode"] == "legacy_single"
    assert val_leg["spectra_evaluated"] == data.n_val

    # Spectrum-blind encoder sanity check: if every spectrum maps to the SAME constant unit vector,
    # then mol_spec[j] == blind_vec so gain_over_blind MUST be identically 0.0!
    class _ConstantSpecModel(nn.Module):
        def __init__(self, inner: PairModel):
            super().__init__()
            self.inner = inner

        def autocast(self, device):
            return self.inner.autocast(device)

        def encode_spectra(self, batch: Batch) -> torch.Tensor:
            v = torch.zeros((batch.spec.shape[0], self.inner.spectrum_encoder.d_model), dtype=torch.float32)
            v[:, 0] = 1.0
            return v

        def encode_structures(self, features: torch.Tensor) -> torch.Tensor:
            return self.inner.encode_structures(features)

    val_blind = validate(_ConstantSpecModel(model), data, None, torch.device("cpu"), val_mode="deterministic_pooled")
    assert val_blind["gain_over_blind"] == 0.0
    assert val_blind["groups"]["rest"]["gain_over_blind"] == 0.0
    assert val_blind["exact_formula_panel"]["gain_over_blind"] == 0.0


# ---------------------------------------------------------------------------------------------------------------
# 2. Proper AdamW parameter groups (zero weight decay on norms/biases/embeddings/temperature + bounded FourierExt LR)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backbone_init", ["dreams", "scratch"])
@pytest.mark.parametrize("regime", ["all", "lower_frozen", "frozen"])
@pytest.mark.parametrize("learn_temperature", [True, False])
def test_parameter_groups_exact_partition_and_zero_weight_decay(
    backbone_init: str, regime: str, learn_temperature: bool
) -> None:
    model = _make_tiny_model(
        seed=5,
        use_instrument_token=True,
        learn_temperature=learn_temperature,
        fourier_periods=(2000.0, 4000.0),
    )
    apply_regime(model.spectrum_encoder, regime)
    cfg = make_config(
        "E2",
        regime=regime,
        backbone_init=backbone_init,
        lr_pretrained=1e-5,
        lr_new=1e-3,
        lr_fourier_ext=1e-4,
        lr_scratch=2e-4,
        weight_decay=0.01,
        learn_temperature=learn_temperature,
        use_instrument_token=True,
    )
    groups = parameter_groups(model, cfg)

    # 1. Exact 1-to-1 partition of all trainable parameters (no missing, no duplicates)
    group_by_pid: dict[int, dict] = {}
    for g in groups:
        for p in g["params"]:
            pid = id(p)
            assert pid not in group_by_pid, f"duplicate parameter in group {g['name']}"
            group_by_pid[pid] = g

    trainable_pids = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(group_by_pid.keys()) == trainable_pids

    # 2. Check weight_decay == 0.0 on EVERY LayerNorm, bias/biases, ConditionTokens embedding, and Temperature.log_t
    for _, mod in model.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            if id(p) not in group_by_pid:
                continue
            g = group_by_pid[id(p)]
            if isinstance(mod, (nn.LayerNorm, nn.Embedding)) or pname in ("bias", "biases", "log_t"):
                assert g["weight_decay"] == 0.0, f"expected 0 weight decay on {type(mod).__name__}.{pname}, got {g}"
                assert g["name"].endswith("_no_decay")
            elif isinstance(mod, nn.Linear) and pname == "weight":
                assert g["weight_decay"] == pytest.approx(cfg.weight_decay)
                assert g["name"].endswith("_decay")

    # 3. FourierExtension.proj.weight MUST use lr_fourier_ext (1e-4), NOT lr_new (1e-3)!
    fx_g = group_by_pid[id(model.spectrum_encoder.fourier_ext.proj.weight)]
    assert fx_g["name"] == "fourier_ext_decay"
    assert fx_g["lr"] == pytest.approx(1e-4)
    assert fx_g["weight_decay"] == pytest.approx(cfg.weight_decay)

    # 4. ConditionTokens embeddings MUST be in new_no_decay with weight_decay == 0.0
    for tbl in model.spectrum_encoder.tokens.tables():
        tg = group_by_pid[id(tbl.weight)]
        assert tg["name"] == "new_no_decay"
        assert tg["weight_decay"] == 0.0
        assert tg["lr"] == pytest.approx(cfg.lr_new)

    # 5. Temperature.log_t (when learnable) MUST be in new_no_decay with weight_decay == 0.0
    if learn_temperature:
        lt_g = group_by_pid[id(model.temperature.log_t)]
        assert lt_g["name"] == "new_no_decay"
        assert lt_g["weight_decay"] == 0.0
    else:
        assert id(model.temperature.log_t) not in group_by_pid


def test_adamw_frozen_warmup_and_temperature_zero_weight_decay_drift() -> None:
    """Verify frozen backbone stays bit-identical during warmup and Temperature.log_t suffers zero weight-decay pull."""
    model = _make_tiny_model(seed=11, learn_temperature=True)
    cfg = make_config("E2", regime="all", backbone_init="dreams", learn_temperature=True, weight_decay=0.1)
    # Apply warmup freezing BEFORE building optimizer (exactly as train() does!)
    apply_regime(model.spectrum_encoder, "frozen")
    groups = parameter_groups(model, cfg)
    # Backbone params are pre-registered in pretrained_* so they train once unfrozen
    names = {g["name"] for g in groups}
    assert {"pretrained_decay", "pretrained_no_decay", "fourier_ext_decay", "new_decay", "new_no_decay"} <= names

    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    bb_before = {k: v.detach().clone() for k, v in model.spectrum_encoder.backbone.state_dict().items()}
    log_t_before = model.temperature.log_t.detach().clone()

    # Run a step with gradient on new params + zero gradient on log_t (and None grad on frozen backbone)
    model.temperature.log_t.grad = torch.zeros_like(model.temperature.log_t)
    for p in model.structure_encoder.parameters():
        p.grad = torch.ones_like(p) * 0.01
    opt.step()

    # Frozen backbone weights MUST be bit-for-bit unchanged
    for k, v in model.spectrum_encoder.backbone.state_dict().items():
        assert torch.equal(v, bb_before[k]), f"frozen backbone param {k} drifted during warmup!"
    # Temperature.log_t with zero grad MUST NOT be pulled toward 0.0 (T=1.0) by weight_decay=0.1!
    assert torch.equal(model.temperature.log_t, log_t_before)


# ---------------------------------------------------------------------------------------------------------------
# 3. LR schedule: step-0 warmup AND dedicated DreaMS unfreeze warmup
# ---------------------------------------------------------------------------------------------------------------


def test_lr_schedule_step0_warmup_and_unfreeze_warmup() -> None:
    steps_per_epoch = 20
    epochs = 5
    total_steps = steps_per_epoch * epochs  # 100
    cfg = make_config(
        "E2",
        regime="all",
        backbone_init="dreams",
        hard_negatives=True,
        curriculum_final_share=0.2,  # curriculum starts at step 80
        curriculum_lr_restart=0.3,
        curriculum_warmup_steps=5,
        warmup_epochs=1,  # unfreeze at step 20 (epoch 2)
        lr_warmup_epochs=0.5,  # 10 steps step-0 warmup
        unfreeze_warmup_epochs=1.0,  # 20 steps unfreeze warmup strictly on pretrained_*
        lr_pretrained=1e-5,
        lr_fourier_ext=1e-4,
        lr_new=1e-3,
    )
    curr_start = 80
    curr_warmup = 5
    init_warmup = resolve_lr_warmup_steps(cfg, steps_per_epoch, total_steps, curr_start)
    unfreeze_step = cfg.warmup_epochs * steps_per_epoch  # 20
    unfreeze_warmup = resolve_unfreeze_warmup_steps(cfg, steps_per_epoch, unfreeze_step, total_steps)
    assert init_warmup == 10
    assert unfreeze_step == 20
    assert unfreeze_warmup == 20

    new_lrs, fx_lrs, pre_lrs = [], [], []
    for s in range(total_steps):
        mult = step_lr_multiplier(cfg, s, total_steps, curr_start, curr_warmup, init_warmup)
        rates = group_learning_rates(
            cfg, s, mult, scratch_warmup=0,
            unfreeze_step=unfreeze_step, unfreeze_warmup=unfreeze_warmup, init_warmup=init_warmup,
        )
        new_lrs.append(rates["new_decay"])
        fx_lrs.append(rates["fourier_ext_decay"])
        pre_lrs.append(rates["pretrained_decay"])
        assert rates["new_decay"] == rates["new_no_decay"]
        assert rates["pretrained_decay"] == rates["pretrained_no_decay"]
        assert rates["fourier_ext_decay"] == rates["fourier_ext_no_decay"]

    # 1. Step-0 warmup ramps linearly from near 0 -> 1 over steps 0..9
    assert new_lrs[0] == pytest.approx(cfg.lr_new * (1.0 / 10.0))
    assert new_lrs[4] == pytest.approx(cfg.lr_new * (5.0 / 10.0))
    assert new_lrs[9] == pytest.approx(cfg.lr_new * 1.0)
    assert fx_lrs[0] == pytest.approx(cfg.lr_fourier_ext * (1.0 / 10.0))
    assert all(new_lrs[i] < new_lrs[i + 1] for i in range(9))

    # 2. While frozen (steps 0..19), pretrained_* LR is 0.0
    assert all(r == 0.0 for r in pre_lrs[:unfreeze_step])

    # 3. At unfreeze_step=20, pretrained_* ramps smoothly from near 0 -> cosine envelope over 20 steps,
    #    while new_* continues smooth cosine decay with NO jump/reset at step 20!
    assert new_lrs[19] > new_lrs[20] > new_lrs[21]  # smooth cosine decay across unfreeze boundary
    assert abs(new_lrs[20] - new_lrs[19]) < 0.02 * cfg.lr_new
    mult_20 = step_lr_multiplier(cfg, 20, total_steps, curr_start, curr_warmup, init_warmup)
    mult_39 = step_lr_multiplier(cfg, 39, total_steps, curr_start, curr_warmup, init_warmup)
    assert pre_lrs[20] == pytest.approx(cfg.lr_pretrained * mult_20 * (1.0 / 20.0))
    assert pre_lrs[39] == pytest.approx(cfg.lr_pretrained * mult_39 * 1.0)
    assert all(pre_lrs[i] < pre_lrs[i + 1] for i in range(20, 39))

    # 4. After unfreeze warmup (step 40..79), pretrained_* tracks exact cosine decay ratio lr_pretrained / lr_new
    for s in range(40, curr_start):
        assert pre_lrs[s] / new_lrs[s] == pytest.approx(cfg.lr_pretrained / cfg.lr_new)
        assert fx_lrs[s] / new_lrs[s] == pytest.approx(cfg.lr_fourier_ext / cfg.lr_new)

    # 5. Curriculum restart at step 80 ramps to 0.3 of peak over 5 steps
    assert new_lrs[80] == pytest.approx(cfg.lr_new * 0.3 * (1.0 / 5.0))
    assert new_lrs[84] == pytest.approx(cfg.lr_new * 0.3)


# ---------------------------------------------------------------------------------------------------------------
# 4. condition_dropout = 0.0 default (zero adducts dropped to unknown during batch collation)
# ---------------------------------------------------------------------------------------------------------------


def test_condition_dropout_default_zero_preserves_all_adducts() -> None:
    cfg = Config()
    assert cfg.condition_dropout == 0.0
    assert make_config("E2").condition_dropout == 0.0
    assert cfg.lr_fourier_ext == 1e-4

    # Build a small store with known adducts and verify 0 adducts become unknown under default condition_dropout=0.0
    n = 32
    adduct_ids = np.array([ADDUCT_VOCAB.index(TRACKED_ADDUCTS[i % len(TRACKED_ADDUCTS)]) for i in range(n)], dtype=np.int64)
    energy = np.zeros((n, 31), dtype=np.uint8)
    energy[:, 4] = 1
    store = SpectrumStore(
        mz=np.full(n, 100.0, dtype=np.float32),
        it=np.ones(n, dtype=np.float32),
        offsets=np.arange(n + 1, dtype=np.int64),
        precursor=np.full(n, 200.0, dtype=np.float64),
        adduct=adduct_ids,
        instrument=np.zeros(n, dtype=np.int64),
        energy=energy,
        molecule=np.arange(n, dtype=np.int64),
    )
    rng = np.random.default_rng(42)
    rows = np.arange(n, dtype=np.int64)
    energy_dropped_any = False
    for _ in range(50):
        b = store.batch(rows, condition_dropout=cfg.condition_dropout, rng=rng, energy_dropout=cfg.energy_dropout)
        assert not (b.adduct == UNKNOWN_ID["adduct"]).any(), "adduct was dropped despite condition_dropout=0.0!"
        assert np.array_equal(b.adduct.numpy(), adduct_ids)
        if (b.energy[:, -1] == 1.0).any():
            energy_dropped_any = True
    assert energy_dropped_any, "energy_dropout=0.5 should still drop energy bins"


# ---------------------------------------------------------------------------------------------------------------
# 5. Full observability, EMA strict=True round-trip, curriculum/last-K retention, & Colab CLI forwarding
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_observability_ema_checkpoint_retention_and_strict_roundtrip(tmp_path: Path) -> None:
    ds = _build_rich_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        run_name="obs_ema_smoke",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        epochs=3,
        max_steps_per_epoch=3,
        batch_size=6,
        n_val_molecules=8,
        n_train_molecules=22,
        hard_negatives=True,
        k_negatives=4,
        curriculum_final_share=0.5,  # active in epochs 2 & 3 (steps >= 4 out of 9)
        ppm=500000.0,
        device="cpu",
        processes=1,
        log_every=2,
        seed=3,
        learn_temperature=True,
        ema_decay=0.9,
        save_curriculum_epochs=True,
        keep_last_k=1,
        val_exact_formula_panel=str(ds["panel_a"]),
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        results_dir=str(tmp_path / "results"),
    )
    logs: list[str] = []
    rec = train(cfg, log=logs.append)
    ckpt_dir = tmp_path / "ckpts" / "obs_ema_smoke"

    assert len(rec["epochs"]) == 3
    # 1. Verify metrics.jsonl contains both step and epoch events with complete observability
    jsonl_path = ckpt_dir / "metrics.jsonl"
    assert jsonl_path.is_file()
    events = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    step_events = [e for e in events if e["event"] == "step"]
    epoch_events = [e for e in events if e["event"] == "epoch"]
    assert len(step_events) >= 3
    assert len(epoch_events) == 3

    for ep in rec["epochs"]:
        obs = ep["observability"]
        # Directional s2t & t2s losses average to total loss
        assert np.isfinite(obs["loss_s2t"]) and np.isfinite(obs["loss_t2s"])
        assert 0.5 * (obs["loss_s2t"] + obs["loss_t2s"]) == pytest.approx(ep["loss"], rel=1e-4)
        # Captured total pre-clip grad norm and clip rate
        assert obs["grad_norm_total"]["mean"] > 0.0 and obs["grad_norm_total"]["max"] >= obs["grad_norm_total"]["mean"]
        assert 0.0 <= obs["clip_rate"] <= 1.0
        # Per-module pre-clip grad norms and update-to-weight ratios for all 5 components
        for mod_name in OBSERVABILITY_MODULES:
            assert mod_name in obs["grad_norm_by_module"]
            assert obs["grad_norm_by_module"][mod_name]["mean"] >= 0.0
            assert np.isfinite(obs["grad_norm_by_module"][mod_name]["max"])
            assert mod_name in obs["update_to_weight_ratio"]
            assert np.isfinite(obs["update_to_weight_ratio"][mod_name]["mean"])
        # Parameter RMS norms including explicit fourier_ext_rms / ff_fourier_rms ratio
        prms = obs["param_rms"]
        assert prms["ff_fourier_rms"] > 0.0
        assert prms["fourier_ext_rms"] >= 0.0
        assert prms["fourier_ext_to_ff_fourier_ratio"] == pytest.approx(prms["fourier_ext_rms"] / prms["ff_fourier_rms"])
        # Per-adduct training losses
        assert set(obs["loss_by_adduct"].keys()) == set(TRACKED_ADDUCTS)
        assert sum(v["n"] for v in obs["loss_by_adduct"].values()) > 0
        # Validation logged exact-formula panel, per-adduct, polarity, and gain_over_blind
        assert "exact_formula_panel" in ep["val"]
        assert "gain_over_blind" in ep["val"]

    # 2. Verify parameter_rms_norms catches a 14x FourierExtension blowup cleanly
    m_blow = _make_tiny_model(seed=0)
    with torch.no_grad():
        ff_rms = float(torch.sqrt((m_blow.spectrum_encoder.backbone.ff_fourier.ff[0].weight ** 2).mean()).item())
        m_blow.spectrum_encoder.fourier_ext.proj.weight.fill_(14.3 * ff_rms)
    rms_blow = parameter_rms_norms(m_blow)
    assert rms_blow["fourier_ext_to_ff_fourier_ratio"] == pytest.approx(14.3, rel=1e-4)

    # 3. Verify EMA checkpoint exists, differs from raw last.pt, and loads with strict=True under BOTH loaders!
    ema_path = ckpt_dir / "ema.pt"
    last_path = ckpt_dir / "last.pt"
    assert ema_path.is_file() and last_path.is_file()
    ema_tr, ema_meta = PairModel.load(ema_path, device="cpu")
    ema_inf, _ = InferencePairModel.load(ema_path, device="cpu")
    last_tr, _ = PairModel.load(last_path, device="cpu")
    assert ema_meta["extra"]["ema_decay"] == pytest.approx(0.9)
    assert ema_meta["extra"]["ema_updates"] == 9  # 3 epochs * 3 steps

    # EMA weights must differ from raw last.pt weights (genuine exponential average)
    diff_last_ema = (ema_tr.structure_encoder.net[0].weight - last_tr.structure_encoder.net[0].weight).abs().max().item()
    assert diff_last_ema > 1e-6

    # Trainer PairModel and production InferencePairModel must match identically on ema.pt!
    x_fp = torch.randn(4, 4096)
    with torch.no_grad():
        assert (ema_tr.encode_structures(x_fp) - ema_inf.encode_structures(x_fp)).abs().max().item() < 1e-5

    # 4. Verify late-curriculum checkpoint retention & keep_last_k pruning:
    #    Epoch 1 had no curriculum steps and keep_last_k=1 -> epoch_001.pt was pruned!
    #    Epochs 2 and 3 ran curriculum steps -> BOTH epoch_002.pt and epoch_003.pt are preserved!
    assert not (ckpt_dir / "epoch_001.pt").exists()
    assert (ckpt_dir / "epoch_002.pt").is_file()
    assert (ckpt_dir / "epoch_003.pt").is_file()
    ep2_inf, _ = InferencePairModel.load(ckpt_dir / "epoch_002.pt", device="cpu")
    assert ep2_inf is not None


def test_colab_ranker_v2_forwards_all_new_cli_flags(tmp_path: Path) -> None:
    """Verify colab_ranker_v2.build_train_cmd forwards all new optimization/validation/EMA flags cleanly."""
    script_path = REPO_ROOT / "pipeline" / "results" / "ranker_v2" / "scripts" / "colab_ranker_v2.py"
    spec = importlib.util.spec_from_file_location("colab_ranker_v2_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = argparse.Namespace(
        arm_a_name="test_arm_a",
        arm_b_name="test_arm_b",
        epochs=30,
        batch_size=256,
        patience=1000,
        seed=7,
        simulated_cap=0.6666667,
        curriculum_final_share=0.25,
        k_negatives=16,
        curriculum_lr_restart=0.3,
        negative_library_share=0.5,
        exact_pubchem_share=0.5,
        lr_pretrained=2e-5,
        lr_new=8e-4,
        lr_fourier_ext=5e-5,
        weight_decay=0.02,
        temperature=0.07,
        learn_temperature=True,
        condition_dropout=0.0,
        warmup_steps=500,
        lr_warmup_epochs=0.5,
        unfreeze_warmup_steps=1000,
        unfreeze_warmup_epochs=1.0,
        val_mode="deterministic_pooled",
        val_exact_formula_panel=str(tmp_path / "panel.parquet"),
        ema_decay=0.999,
        save_curriculum_epochs=True,
        keep_last_k=4,
        processes=12,
    )
    run_name, cmd = mod.build_train_cmd("A", args)
    assert run_name == "test_arm_a"
    set_idx = cmd.index("--set")
    set_pairs = cmd[set_idx + 1:]
    parsed = parse_overrides(set_pairs)
    assert parsed["lr_pretrained"] == pytest.approx(2e-5)
    assert parsed["lr_new"] == pytest.approx(8e-4)
    assert parsed["lr_fourier_ext"] == pytest.approx(5e-5)
    assert parsed["weight_decay"] == pytest.approx(0.02)
    assert parsed["temperature"] == pytest.approx(0.07)
    assert parsed["learn_temperature"] is True
    assert parsed["condition_dropout"] == 0.0
    assert parsed["lr_warmup_steps"] == 500
    assert parsed["unfreeze_warmup_steps"] == 1000
    assert parsed["val_mode"] == "deterministic_pooled"
    assert parsed["val_exact_formula_panel"] == "/content/vol/val_exact_formula_panel.parquet"
    assert parsed["ema_decay"] == pytest.approx(0.999)
    assert parsed["save_curriculum_epochs"] is True
    assert parsed["keep_last_k"] == 4


# ---------------------------------------------------------------------------------------------------------------
# 6. ADDUCT_WEIGHTS preset `"formate_equal"` vs `"legacy"` & backward compatibility
# ---------------------------------------------------------------------------------------------------------------


def test_adduct_weights_formate_equal_vs_legacy_and_backward_compat(tmp_path: Path) -> None:
    # 1. `"legacy"` MUST remain untouched with [M+CH2O2-H]- == 0.3
    assert contrastive.ADDUCT_WEIGHTS["[M+CH2O2-H]-"] == 0.3
    assert contrastive.ADDUCT_WEIGHTS_TABLES["legacy"] == contrastive.ADDUCT_WEIGHTS

    # 2. `"formate_equal"` raises [M+CH2O2-H]- from 0.3 -> 1.0 while preserving every other adduct
    fe = contrastive.ADDUCT_WEIGHTS_TABLES["formate_equal"]
    assert fe["[M+CH2O2-H]-"] == 1.0
    assert fe["[M+H]+"] == 1.0 and fe["[M-H]-"] == 1.0
    for k, v in contrastive.ADDUCT_WEIGHTS.items():
        if k != "[M+CH2O2-H]-":
            assert fe[k] == v

    # 3. Default resolution & unknown preset guard
    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+Unknown]+"]
    w_none = contrastive.adduct_weights(adducts)
    w_leg = contrastive.adduct_weights(adducts, "legacy")
    w_fe = contrastive.adduct_weights(adducts, "formate_equal")
    assert np.array_equal(w_none, w_leg)
    assert np.allclose(w_leg, [1.0, 1.0, 0.3, 0.2, 1.0])
    assert np.allclose(w_fe, [1.0, 1.0, 1.0, 0.2, 1.0])
    with pytest.raises(ValueError, match="unknown adduct_weights preset"):
        contrastive.resolve_adduct_weights("not_a_preset")

    # 4. Exact pooling behavior: molecule with 1 [M+H]+ spectrum (cos=[0.4, 0.6]) and 1 [M+CH2O2-H]- spectrum (cos=[0.9, 0.2])
    #    Under legacy (w=[1.0, 0.3]): cand0 = (0.4 + 0.27)/1.3 = 0.51538, cand1 = (0.6 + 0.06)/1.3 = 0.50769 -> close
    #    Under formate_equal (w=[1.0, 1.0]): cand0 = 0.65, cand1 = 0.40 -> formate spectrum carries full equal weight!
    sims = np.array([[0.4, 0.6], [0.9, 0.2]], dtype=np.float32)
    m_leg = contrastive.weighted_mean(sims, contrastive.adduct_weights(["[M+H]+", "[M+CH2O2-H]-"], "legacy"))
    m_fe = contrastive.weighted_mean(sims, contrastive.adduct_weights(["[M+H]+", "[M+CH2O2-H]-"], "formate_equal"))
    assert m_leg[0] == pytest.approx((1.0 * 0.4 + 0.3 * 0.9) / 1.3, abs=1e-6)
    assert m_fe[0] == pytest.approx((1.0 * 0.4 + 1.0 * 0.9) / 2.0, abs=1e-6)
    assert m_fe[0] > m_leg[0]

    # 5. Cache.combine("formate_equal") vs Cache.combine("legacy") and combiner.configure override
    cdir = tmp_path / "mini_cache"
    cdir.mkdir()
    # 1 molecule, 2 candidates, 2 spectra ([M+H]+, [M+CH2O2-H]-)
    pair_cos = np.array([0.4, 0.9, 0.6, 0.2], dtype=np.float32)
    np.save(cdir / "pair_cosine.npy", pair_cos)
    np.save(cdir / "cosine.npy", m_leg)
    np.save(cdir / "blind.npy", np.zeros(2, dtype=np.float32))
    np.save(cdir / "query_vectors.npy", np.ones((2, 4), dtype=np.float32))
    np.save(cdir / "row_mol.npy", np.array([0, 0], dtype=np.int64))
    np.save(cdir / "mean_query.npy", np.ones(4, dtype=np.float32))
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["M0", "M0"], pa.string()),
            "mol": pa.array([0, 0], pa.int64()),
            "adduct": pa.array(["[M+H]+", "[M+CH2O2-H]-"], pa.string()),
            "n_peaks": pa.array([5, 5], pa.int64()),
        }),
        cdir / "spectra.parquet",
    )
    (cdir / "record.json").write_text(json.dumps({
        "candidates": {"rows": 2, "molecules": 1, "sha256": "abc", "path": "x"},
        "spectra": {"sha256": "def", "path": "y", "counts": {}},
        "ranker": {"sha256": "r1"},
        "counts": {"pairs": 4},
    }))
    cache = cosine_cache.Cache(cdir)
    assert np.allclose(cache.combine(), m_leg)
    assert np.allclose(cache.combine("legacy"), m_leg)
    assert np.allclose(cache.combine("formate_equal"), m_fe)

    # 6. combiner.configure preserves default "legacy" on shipped sets and supports "formate_equal" override
    cfg_default = combiner.configure(None, ["M0"], 1.0 / 3.0, log=lambda *_: None)
    assert cfg_default.ranker["adduct_weights"] == "legacy"
    cfg_fe = combiner.configure(None, ["M0"], 1.0 / 3.0, log=lambda *_: None, adduct_weights="formate_equal")
    assert cfg_fe.ranker["adduct_weights"] == "formate_equal"
    assert cfg_fe.ranker["adduct_weights_table"] is None
    with pytest.raises(ValueError, match="unknown adduct_weights preset"):
        combiner.configure(None, ["M0"], 1.0 / 3.0, log=lambda *_: None, adduct_weights="bogus")


@pytest.mark.slow
def test_existing_installed_checkpoints_load_strict() -> None:
    """Verify existing installed checkpoints (sim67, final30B, sim67_timstof, v2_A_clean) load cleanly with strict=True."""
    ckpts = [
        INPUTS / "isomer_rank" / "ranker" / "sim67.pt",
        INPUTS / "isomer_rank" / "ranker" / "final30B.pt",
        INPUTS / "isomer_rank" / "ranker" / "sim67_timstof.pt",
        INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt",
        INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt",
    ]
    found = [p for p in ckpts if p.is_file()]
    if not found:
        pytest.skip("no installed checkpoints available on this machine")
    x = torch.zeros((2, 4096), dtype=torch.float32)
    x[0, 10] = 1.0
    x[1, 20] = 1.0
    for p in found:
        m, rec = InferencePairModel.load(p, device="cpu")
        assert rec.get("backbone_args") is not None
        with torch.no_grad():
            e = m.encode_structures(x)
        assert e.shape == (2, m.spectrum_encoder.d_model)
        assert torch.isfinite(e).all()
        assert torch.allclose(e.norm(dim=-1), torch.ones(2), atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# 7. Independent review regression tests (NaN/zero-norm pooling, mode restore, LR boundaries, early stop, JSON,
#    Colab EMA download, Schema B nulls/order, end-to-end cached stage.run with formate_equal)
# ---------------------------------------------------------------------------------------------------------------


def test_validate_restores_mode_handles_nan_zero_norm_and_empty_slices(tmp_path: Path) -> None:
    ds = _build_rich_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        n_val_molecules=10,
        n_train_molecules=20,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        val_exact_formula_panel=str(ds["panel_a"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
    )
    data = Data(cfg, log=lambda *_: None)
    model = _make_tiny_model(seed=21)

    # 1. Mixed train/eval mode (frozen backbone in eval, rest in train) MUST be preserved by validate()
    set_train_mode(model, "frozen")
    assert model.training is True
    assert model.spectrum_encoder.backbone.training is False
    assert model.structure_encoder.training is True
    validate(model, data, None, torch.device("cpu"), val_mode="deterministic_pooled")
    assert model.training is True
    assert model.spectrum_encoder.backbone.training is False
    assert model.structure_encoder.training is True

    # 2. _pool_embeddings & _blind_vector reject zero-norm, NaN, Inf, and cancelling vectors
    embs = torch.tensor(
        [
            [3.0, 0.0, 0.0],              # mol 0: non-unit + zero row -> unit [1, 0, 0]
            [0.0, 0.0, 0.0],
            [float("nan"), 1.0, 0.0],     # mol 1: NaN + Inf -> invalid
            [float("inf"), 0.0, 0.0],
            [1.0, 0.0, 0.0],              # mol 2: cancelling pair -> zero mean -> invalid
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],              # mol 3: zero only -> invalid
        ],
        dtype=torch.float32,
    )
    pooled, valid = _pool_embeddings(embs, np.array([0, 2, 4, 6, 7], dtype=np.int64))
    assert valid.tolist() == [True, False, False, False]
    assert torch.allclose(pooled[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(pooled[2], torch.zeros(3))
    bvec, bok = _blind_vector(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]), np.array([True, True]))
    assert bok is False and torch.allclose(bvec, torch.zeros(2))

    # 3. _rank_candidates: invalid query or NaN answer MUST return (0.0, 0), and NaN non-answer must NOT beat answer
    cmat = torch.tensor([[float("nan"), 0.0], [1.0, 0.0], [0.5, 0.0]], dtype=torch.float32)
    qvec = torch.tensor([1.0, 0.0], dtype=torch.float32)
    # Invalid query with answer at index 0 MUST return (0.0, 0), never rank 1!
    assert _rank_candidates(torch.ones((3, 2)), torch.zeros(2), np.array([True, False, False]), is_valid=False) == (0.0, 0)
    # NaN non-answer at index 0 must be demoted below finite answer at index 1
    assert _rank_candidates(cmat, qvec, np.array([False, True, False]), is_valid=True) == (1.0, 1)
    # NaN answer at index 0 MUST NOT claim rank 1
    assert _rank_candidates(cmat, qvec, np.array([True, False, False]), is_valid=True) == (0.0, 0)

    # 4. Broken all-NaN spectrum encoder MUST score MRR@25 == 0.0 (even on Schema A where answer is at index 0!)
    class _NaNSpecModel(nn.Module):
        def __init__(self, inner: PairModel):
            super().__init__()
            self.inner = inner

        def autocast(self, device):
            return self.inner.autocast(device)

        def encode_spectra(self, batch: Batch) -> torch.Tensor:
            return torch.full((batch.spec.shape[0], self.inner.spectrum_encoder.d_model), float("nan"), dtype=torch.float32)

        def encode_structures(self, features: torch.Tensor) -> torch.Tensor:
            return self.inner.encode_structures(features)

    val_nan = validate(_NaNSpecModel(model), data, None, torch.device("cpu"), val_mode="deterministic_pooled")
    assert val_nan["mrr@25"] == 0.0 and val_nan["hit@1"] == 0.0 and val_nan["blind_mrr@25"] == 0.0
    assert val_nan["exact_formula_panel"]["mrr@25"] == 0.0
    assert val_nan["exact_formula_panel"]["blind_mrr@25"] == 0.0

    # 5. Empty exact-formula panel (0 val molecules matched) still returns well-formed n=0 summary
    empty_panel_path = tmp_path / "empty_panel.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(["NONEXISTENT_KEY"], pa.string()),
            "candidate_key": pa.array(["NONEXISTENT_KEY"], pa.string()),
            "smiles": pa.array(["CCO"], pa.string()),
            "is_answer": pa.array([True], pa.bool_()),
            "pubchem_only": pa.array([False], pa.bool_()),
        }),
        empty_panel_path,
    )
    empty_panel = ValExactFormulaPanel.load(
        empty_panel_path, data.molecules[data.n_train:], data.library_fps, data.pool_fps, log=lambda *_: None
    )
    val_empty_p = validate(model, data, None, torch.device("cpu"), val_exact_panel=empty_panel)
    assert val_empty_p["exact_formula_panel"]["n"] == 0
    assert val_empty_p["exact_formula_panel"]["mrr@25"] == 0.0


def test_val_exact_formula_panel_schema_b_nulls_dups_and_no_index0_bias(tmp_path: Path) -> None:
    ds = _build_rich_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        n_val_molecules=4,
        n_train_molecules=26,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
    )
    data = Data(cfg, log=lambda *_: None)
    val_keys = data.molecules[data.n_train:]
    vk0 = val_keys[0]

    # train_formulas_path supplies vk0's formula_key=777 while vk0 is absent from the panel table itself;
    # panel also contains null formula_key rows and a duplicate candidate row whose flags must merge cleanly.
    tmf_path = tmp_path / "tmf_with_null.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array([vk0, val_keys[1]], pa.string()),
            "formula_key": pa.array([777, None], pa.int64()),
            "inchikey14": pa.array([vk0[:14], None], pa.string()),
        }),
        tmf_path,
    )
    panel_path = tmp_path / "schema_b_edge.parquet"
    pq.write_table(
        pa.table({
            "formula_key": pa.array([777, 777, 777, None, 0], pa.int64()),
            "molecule_key": pa.array(["AAA_DECOY_1", "AAA_DECOY_1", "BBB_DECOY_2", "NULL_FK", "ZERO_FK"], pa.string()),
            "smiles": pa.array(["CCO", "CCO", "CCC", "CCCC", "CCCCC"], pa.string()),
            "annotated": pa.array([False, True, None, True, False], pa.bool_()),
        }),
        panel_path,
    )
    panel = ValExactFormulaPanel.load(
        panel_path,
        val_keys,
        data.library_fps,
        data.pool_fps,
        fingerprints_dir=str(tmp_path / "fps_edge"),
        processes=1,
        train_formulas_path=str(tmf_path),
        log=lambda *_: None,
    )
    assert panel.val_positions.tolist() == [0]
    a, b = int(panel.offsets[0]), int(panel.offsets[1])
    keys_for_0 = [panel.cand_keys[i] for i in panel.cand_idx[a:b]]
    # Sorted alphabetically: AAA_DECOY_1, BBB_DECOY_2, then LIBMOL... (injected answer is NOT forced to index 0!)
    assert keys_for_0 == sorted(["AAA_DECOY_1", "BBB_DECOY_2", vk0])
    assert keys_for_0[0] == "AAA_DECOY_1"
    assert panel.is_answer[a:b].tolist() == [k == vk0 for k in keys_for_0]
    # Duplicate AAA_DECOY_1 had annotated=False and annotated=True -> merged pubchem_only must be False
    assert panel.is_pubchem_only[a] is np.bool_(False)


def test_parameter_groups_scnorm_trainable_fourier_and_lr_schedule_boundaries(tmp_path: Path) -> None:
    # 1. ScaleNorm + fourier_trainable=True: ScaleNorm.scale and Fourier b MUST have weight_decay == 0.0
    model = _make_tiny_model(
        seed=9,
        learn_temperature=True,
        fourier_periods=(2000.0, 4000.0),
        backbone_override={"scnorm": True, "fourier_trainable": True},
    )
    apply_regime(model.spectrum_encoder, "all")
    cfg = make_config("E2", regime="all", backbone_init="dreams", learn_temperature=True, weight_decay=0.05)
    groups = parameter_groups(model, cfg)
    group_by_pid = {id(p): g for g in groups for p in g["params"]}
    trainable_pids = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(group_by_pid.keys()) == trainable_pids

    for sc in model.spectrum_encoder.backbone.transformer_encoder.scales:
        assert group_by_pid[id(sc.scale)]["weight_decay"] == 0.0
    assert group_by_pid[id(model.spectrum_encoder.backbone.fourier_enc.b)]["weight_decay"] == 0.0
    assert group_by_pid[id(model.spectrum_encoder.fourier_ext.b)]["weight_decay"] == 0.0
    assert group_by_pid[id(model.spectrum_encoder.fourier_ext.b)]["lr"] == pytest.approx(cfg.lr_fourier_ext)

    # 2. LR schedule boundaries: step=0, warmup=0, freeze_epochs=0, step >= total_steps, curriculum_final_share=0.0
    assert cosine_decay(0, 100, warmup=0) == pytest.approx(1.0)
    assert cosine_decay(100, 100, warmup=0) == 0.0
    assert cosine_decay(10, 10, warmup=10) == 0.0
    assert cosine_decay(15, 10, warmup=10) == 0.0
    assert curriculum_restart(100, 100, start=100, restart=0.3, warmup=1) == 0.0
    assert curriculum_restart(100, 100, start=95, restart=0.3, warmup=5) == 0.0
    assert curriculum_restart(105, 100, start=80, restart=0.3, warmup=20) == 0.0
    assert curriculum_restart(0, 100, start=80, restart=0.3, warmup=5, initial_warmup=0) == pytest.approx(1.0)

    # freeze_epochs=0 (unfreeze_step=0), warmup_steps=0, unfreeze_warmup_steps=0
    cfg_nowarm = make_config("E2", warmup_epochs=0, lr_warmup_steps=0, unfreeze_warmup_steps=0)
    assert resolve_lr_warmup_steps(cfg_nowarm, 20, 100, 80) == 0
    assert resolve_unfreeze_warmup_steps(cfg_nowarm, 20, 0, 100) == 0
    r0 = group_learning_rates(cfg_nowarm, step=0, lr_mult=1.0, unfreeze_step=0, unfreeze_warmup=0, init_warmup=0)
    assert r0["pretrained_decay"] == pytest.approx(cfg_nowarm.lr_pretrained)
    assert r0["fourier_ext_decay"] == pytest.approx(cfg_nowarm.lr_fourier_ext)
    assert r0["new_decay"] == pytest.approx(cfg_nowarm.lr_new)

    # Negative warmup settings must raise ValueError immediately
    for bad_kw in (
        {"warmup_epochs": -1},
        {"lr_warmup_epochs": -0.5},
        {"unfreeze_warmup_epochs": -1.0},
        {"lr_warmup_steps": -2},
        {"unfreeze_warmup_steps": -3},
    ):
        with pytest.raises(ValueError):
            train(make_config("E0", **bad_kw))


@pytest.mark.slow
def test_info_nce_details_parity_json_safe_and_early_stop_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. info_nce return_details=True numerical parity & zero autograd graph retention
    torch.manual_seed(0)
    spec = torch.nn.functional.normalize(torch.randn(8, 16, requires_grad=True), dim=-1)
    struct = torch.nn.functional.normalize(torch.randn(8, 16, requires_grad=True), dim=-1)
    negs = torch.nn.functional.normalize(torch.randn(5, 16), dim=-1)
    loss_plain = info_nce(spec, struct, 0.05, negatives=negs, return_details=False)
    loss_det, det = info_nce(spec, struct, 0.05, negatives=negs, return_details=True)
    assert torch.allclose(loss_plain, loss_det, atol=1e-6)
    assert torch.allclose(det["per_sample"].mean(), loss_det.detach(), atol=1e-6)
    assert torch.allclose(0.5 * (det["s2t"] + det["t2s"]), loss_det.detach(), atol=1e-6)
    for k in ("s2t", "t2s", "per_sample"):
        assert det[k].requires_grad is False and det[k].grad_fn is None

    # 2. _json_safe converts NaN/Inf/numpy cleanly for strict RFC 8259 allow_nan=False JSON
    dirty = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "np_nan": np.float64("nan"),
        "np_int": np.int64(7),
        "nested": [1.5, float("nan"), {"x": np.bool_(True)}],
    }
    encoded = json.dumps(_json_safe(dirty), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["nan"] is None and decoded["inf"] is None and decoded["ninf"] is None and decoded["np_nan"] is None
    assert decoded["np_int"] == 7 and decoded["nested"] == [1.5, None, {"x": True}]

    # 3. Early stop MUST still emit the final epoch to metrics.jsonl and populate record["checkpoints"]
    ds = _build_rich_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E1",
        run_name="early_stop_test",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        epochs=4,
        patience=1,
        max_steps_per_epoch=2,
        batch_size=6,
        n_val_molecules=6,
        n_train_molecules=24,
        ppm=500000.0,
        device="cpu",
        processes=1,
        log_every=2,
        seed=5,
        ema_decay=0.9,
        keep_last_k=1,
        defer_loss_sync=True,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        results_dir=str(tmp_path / "results"),
    )
    import ranker.train as rt
    real_validate = rt.validate
    calls = {"n": 0}

    def _declining_validate(*args, **kwargs):
        out = real_validate(*args, **kwargs)
        calls["n"] += 1
        # Force epoch 1 > epoch 2 so early stop triggers deterministically at epoch 2
        val_mrr = 0.8 if calls["n"] == 1 else 0.1
        out["mrr@25"] = val_mrr
        out["groups"]["rest"]["mrr@25"] = val_mrr
        return out

    monkeypatch.setattr(rt, "validate", _declining_validate)
    rec = train(cfg, log=lambda *_: None)
    assert len(rec["epochs"]) == 2
    ckpt_dir = tmp_path / "ckpts" / "early_stop_test"
    events = [json.loads(line) for line in (ckpt_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    epoch_events = [e for e in events if e["event"] == "epoch"]
    assert [e["epoch"] for e in epoch_events] == [1, 2]
    assert rec["checkpoints"]["epochs"] == [str(ckpt_dir / "epoch_002.pt")]
    assert not (ckpt_dir / "epoch_001.pt").exists()
    assert (ckpt_dir / "epoch_002.pt").is_file()
    # u2w must be populated even with defer_loss_sync=True
    assert rec["epochs"][0]["observability"]["update_to_weight_ratio"]["fp_encoder"]["mean"] > 0.0
    # ema.pt loads cleanly and marks raw-model validation metadata
    _, ema_meta = PairModel.load(ckpt_dir / "ema.pt", device="cpu")
    assert ema_meta["extra"]["val_is_raw_model"] is True


def test_colab_ranker_v2_pull_outputs_ema_guard_and_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script_path = REPO_ROOT / "pipeline" / "results" / "ranker_v2" / "scripts" / "colab_ranker_v2.py"
    spec = importlib.util.spec_from_file_location("colab_ranker_v2_mod_2", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    requested: list[str] = []

    def _fake_download(session, remote, local, chunk_mb=30, config=None):
        requested.append(remote)
        if remote.endswith("/ema.pt") and not getattr(_fake_download, "allow_ema", False):
            raise FileNotFoundError(remote)
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_bytes(b"ok")

    monkeypatch.setattr(mod.colab_ops, "download_chunked", _fake_download)

    # expect_ema=False MUST NOT attempt to download ema.pt
    out1 = tmp_path / "run_no_ema"
    ok1 = mod.pull_ranker_outputs("s1", tmp_path / "cfg.json", "r1", out1, extra_ckpts=False, expect_ema=False)
    assert ok1 is True
    assert not any(r.endswith("/ema.pt") for r in requested)

    # expect_ema=True MUST attempt ema.pt and return False if ema.pt fails to download
    requested.clear()
    _fake_download.allow_ema = False
    out2 = tmp_path / "run_missing_ema"
    ok2 = mod.pull_ranker_outputs("s1", tmp_path / "cfg.json", "r2", out2, extra_ckpts=False, expect_ema=True)
    assert any(r.endswith("/ema.pt") for r in requested)
    assert ok2 is False

    # expect_ema=True succeeds and writes ema.sha256 when ema.pt is present
    requested.clear()
    _fake_download.allow_ema = True
    out3 = tmp_path / "run_with_ema"
    ok3 = mod.pull_ranker_outputs("s1", tmp_path / "cfg.json", "r3", out3, extra_ckpts=False, expect_ema=True)
    assert ok3 is True
    assert (out3 / "ema.sha256").is_file()


def test_stage_run_adduct_weights_formate_equal_recomputes_cache_and_records_provenance(tmp_path: Path) -> None:
    """End-to-end check: stage.run(..., cosines=cache, adduct_weights='formate_equal') recomputes from
    pair_cosine.npy rather than returning stale legacy cosine.npy, and logs non-default provenance in record.json."""
    from pipeline.formula_rank.stage import sha256 as _sha256

    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    spec_path = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["M0", "M0"], pa.string()),
            "adduct": pa.array(["[M+H]+", "[M+CH2O2-H]-"], pa.string()),
            "precursor_mz": pa.array([151.0, 195.0], pa.float64()),
            "ms2_mzs": pa.array([[50.0, 80.0], [60.0, 90.0]], pa.list_(pa.float64())),
            "ms2_normalized_intensities": pa.array([[0.5, 1.0], [0.4, 1.0]], pa.list_(pa.float64())),
        }),
        spec_path,
    )
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["M0", "M0"], pa.string()),
            "formula_key": pa.array([1, 1], pa.uint64()),
            "formula_rank": pa.array([1, 1], pa.int32()),
            "formula_llr": pa.array([0.0, 0.0], pa.float64()),
            "key": pa.array(["K0", "K1"], pa.string()),
            "smiles": pa.array(["CCO", "CCC"], pa.string()),
            "pmid_count": pa.array([0, 0], pa.int64()),
            "patent_count": pa.array([0, 0], pa.int64()),
            "n_taxa": pa.array([0, 0], pa.int64()),
            **{f: pa.array([True, True], pa.bool_()) for f in stage.score.ANNOTATION_FLAGS},
        }),
        cand_dir / "candidates.parquet",
    )
    pq.write_table(
        pa.table({"molecule_id": pa.array(["M0"], pa.string()), "status": pa.array(["ok"], pa.string())}),
        cand_dir / "molecules.parquet",
    )
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "input": {"spectra": str(spec_path), "spectra_sha256": _sha256(spec_path)},
        "config": {"top": 10},
        "index": {"name": "test"},
    }))

    # Cache holds stale legacy cosine.npy where K1 > K0 under legacy (0.5077 vs 0.5154? wait: pick values that flip order!)
    # K0: [M+H]+=0.30, [M+CH2O2-H]-=0.90 -> legacy=(0.30 + 0.27)/1.3=0.4385; formate_equal=(0.30 + 0.90)/2=0.6000
    # K1: [M+H]+=0.55, [M+CH2O2-H]-=0.20 -> legacy=(0.55 + 0.06)/1.3=0.4692; formate_equal=(0.55 + 0.20)/2=0.3750
    cdir = tmp_path / "cos_cache"
    cdir.mkdir()
    pair_cos = np.array([0.30, 0.90, 0.55, 0.20], dtype=np.float32)
    legacy_cos = contrastive.weighted_mean(
        np.array([[0.30, 0.55], [0.90, 0.20]], dtype=np.float32),
        contrastive.adduct_weights(["[M+H]+", "[M+CH2O2-H]-"], "legacy"),
    )
    np.save(cdir / "pair_cosine.npy", pair_cos)
    np.save(cdir / "cosine.npy", legacy_cos)
    np.save(cdir / "blind.npy", np.zeros(2, dtype=np.float32))
    np.save(cdir / "query_vectors.npy", np.ones((2, 4), dtype=np.float32))
    np.save(cdir / "row_mol.npy", np.array([0, 0], dtype=np.int64))
    np.save(cdir / "mean_query.npy", np.ones(4, dtype=np.float32))
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["M0", "M0"], pa.string()),
            "mol": pa.array([0, 0], pa.int64()),
            "adduct": pa.array(["[M+H]+", "[M+CH2O2-H]-"], pa.string()),
            "n_peaks": pa.array([2, 2], pa.int64()),
        }),
        cdir / "spectra.parquet",
    )
    (cdir / "record.json").write_text(json.dumps({
        "candidates": {"rows": 2, "molecules": 1, "sha256": _sha256(cand_dir / "candidates.parquet"), "path": str(cand_dir)},
        "spectra": {"sha256": _sha256(spec_path), "path": str(spec_path), "counts": {}},
        "ranker": {"sha256": "deadbeef" * 8},
        "counts": {"pairs": 4},
    }))

    out_leg = tmp_path / "out_legacy"
    rec_leg = stage.run(
        cand_dir, spec_path, out_leg, reference=None, weights="ranker",
        cosines=cdir, allow_custom_ranker=True, log=lambda *_: None,
    )
    out_fe = tmp_path / "out_formate_equal"
    rec_fe = stage.run(
        cand_dir, spec_path, out_fe, reference=None, weights="ranker",
        cosines=cdir, allow_custom_ranker=True, adduct_weights="formate_equal", log=lambda *_: None,
    )

    r_leg = pq.read_table(out_leg / "ranked.parquet").to_pandas()
    r_fe = pq.read_table(out_fe / "ranked.parquet").to_pandas()
    # Under legacy K1 wins (0.4692 > 0.4385); under formate_equal K0 MUST win (0.6000 > 0.3750)!
    assert r_leg.key.tolist() == ["K1", "K0"]
    assert r_fe.key.tolist() == ["K0", "K1"]
    b_w = float(combiner.resolve("ranker")["b"])
    assert r_fe.loc[r_fe.key == "K0", "spectral"].iloc[0] == pytest.approx(b_w * 0.60, rel=1e-5)
    assert r_fe.loc[r_fe.key == "K1", "spectral"].iloc[0] == pytest.approx(b_w * 0.375, rel=1e-5)

    # Provenance checks in record.json
    assert rec_leg["config"]["spectral"]["adduct_weights"] == "legacy"
    assert "adduct_weights" not in rec_leg["config"]["configuration"]
    assert "adduct_weights_asked" not in rec_leg["config"]["weights"]
    assert rec_fe["config"]["spectral"]["adduct_weights"] == "formate_equal"
    assert rec_fe["config"]["configuration"]["adduct_weights"] == "formate_equal"
    assert rec_fe["config"]["weights"]["adduct_weights_asked"] == {"run": "formate_equal", "set": "legacy"}
