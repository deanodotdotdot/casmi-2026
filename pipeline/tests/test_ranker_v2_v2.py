"""Comprehensive Phase-1 CPU unit, leakage, EMA, adduct-balancing, and compatibility tests for Wave C1 (`Ranker-v2 v2`).

Verifies (0 CU, CPU-only):
  1. Zero-leakage enforcement (`strict_exclude_14=True`): full key + 14-char prefix + alias exclusion across
     library train, library val, simulated train, pool_A windows, exact_formula_negatives, and val_exact_formula_panel;
     fail-loud RuntimeError on injected banned or val keys.
  2. Real Phase-1 prebuilt prep artifacts (`build/ranker_v2_v2/prep/`) external zero-leakage audit:
     exact 0 overlap (full, key14, ik14) against exclude_keys.txt, exclude_alias_keys.txt, final_slice_t1.txt,
     all unseen dev answers, CASMI 2022 answers, and CASMI 2017 answers.
  3. Real-library 10-adduct balanced sampling (`library_adduct_weights="balanced_target"`): boosts all rare target
     adducts ([M+Na]+, [M+K]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Cl]-, [M-H2O-H]-, [M+CH2O2-H]-) when co-present
     with [M+H]+ / dimers while preserving 100% of dimer-only molecules.
  4. End-to-end CPU training smoke test with ALL v2 upgrades enabled:
     - finite forward+backward losses & grads,
     - ModelEMA fused `_foreach` parity + `apply_to()` in-place weight swap & exception-safe restoration (preserving `id(p)`),
     - per-epoch EMA validation + `best_ema.pt` selection on `exact_formula_panel`,
     - extended 10-adduct tracking in `obs["loss_by_adduct_extended"]` & `val["by_adduct_extended"]`,
     - `weights_only=True, strict=True` checkpoint reload under BOTH trainer `PairModel.load` and production
       `pipeline.isomer_rank.model.PairModel.load` + `contrastive.Ranker` inference parity.
  5. Full-size DreaMS architecture (`7` layers, `d_model=1024`, `106,125,255` params) checkpoint save/reload
     verifying exact `69/69` `FlareSpectrumEncoder.init_from_ranker_checkpoint` warm-start compatibility AND
     `contrastive.Ranker` inference parity across all 10 target adducts!
  6. `ADDUCT_WEIGHTS_TABLES["multi_adduct"]` + untouched `"legacy"` / `"formate_equal"` backward compatibility.
  7. `colab_ranker_v2_v2.py` VRAM-aware batch/LR scaling (`H100`/`G4`/`A100` -> `B=512`, `L4` -> `B=256`),
     Arm A & Arm B CLI forwarding, and `eval_ranker_v2_v2.py` CASMI lock.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
RANKER_V2_PARENT = REPO_ROOT / "pipeline" / "results" / "ranker_v2"
RV22_SCRIPTS = REPO_ROOT / "pipeline" / "results" / "ranker_v2_v2" / "scripts"
PREP_DIR = REPO_ROOT / "build" / "ranker_v2_v2" / "prep"

from pipeline.flare.model import DEFAULT_DREAMS_ARGS, DreamsBackbone as FlareDreamsBackbone, FlareSpectrumEncoder  # noqa: E402
from pipeline.isomer_rank import combiner, contrastive, cosine_cache  # noqa: E402
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402
from pipeline.isomer_rank.model import PairModel as InferencePairModel  # noqa: E402

# Populated inside module-scoped fixture so sibling tests never see sys.modules["ranker*"] contaminated.
DreamsBackbone = backbone_args = None
ADDUCT_VOCAB = LIBRARY_ADDUCT_PRESETS = MoleculeSampler = SpectrumStore = None
build_row_sampling_cdfs = molecule_split = parse_library_adduct_weights = None
Temperature = None
FingerprintEncoder = PairModel = SpectrumEncoder = None
EXTENDED_ADDUCTS = SELECTION_SOURCES = Config = Data = ModelEMA = None
make_config = parse_overrides = selection_metric = train = validate = None


@pytest.fixture(scope="module", autouse=True)
def _isolate_ranker_imports():
    saved_path = list(sys.path)
    saved_modules = {k: v for k, v in sys.modules.items() if k == "ranker" or k.startswith("ranker.")}
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(RANKER_V2_PARENT))
    try:
        from ranker.backbone import DreamsBackbone as _DB, backbone_args as _ba
        from ranker.data import (
            ADDUCT_VOCAB as _AV,
            LIBRARY_ADDUCT_PRESETS as _LAP,
            MoleculeSampler as _MS,
            SpectrumStore as _SS,
            build_row_sampling_cdfs as _brc,
            molecule_split as _msplit,
            parse_library_adduct_weights as _plaw,
        )
        from ranker.loss import Temperature as _Temp
        from ranker.model import FingerprintEncoder as _FE, PairModel as _PM, SpectrumEncoder as _SE
        from ranker.train import (
            EXTENDED_ADDUCTS as _EA,
            SELECTION_SOURCES as _SELS,
            Config as _Cfg,
            Data as _Data,
            ModelEMA as _EMA,
            make_config as _mc,
            parse_overrides as _po,
            selection_metric as _sm,
            train as _tr,
            validate as _val,
        )

        globals().update(
            DreamsBackbone=_DB,
            backbone_args=_ba,
            ADDUCT_VOCAB=_AV,
            LIBRARY_ADDUCT_PRESETS=_LAP,
            MoleculeSampler=_MS,
            SpectrumStore=_SS,
            build_row_sampling_cdfs=_brc,
            molecule_split=_msplit,
            parse_library_adduct_weights=_plaw,
            Temperature=_Temp,
            FingerprintEncoder=_FE,
            PairModel=_PM,
            SpectrumEncoder=_SE,
            EXTENDED_ADDUCTS=_EA,
            SELECTION_SOURCES=_SELS,
            Config=_Cfg,
            Data=_Data,
            ModelEMA=_EMA,
            make_config=_mc,
            parse_overrides=_po,
            selection_metric=_sm,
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
    "no_transformer_bias": True,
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


def _load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_10_adduct_synthetic_dataset(tmp_path: Path) -> dict[str, Path]:
    """Synthetic dataset spanning ALL 10 target adducts + dimers + banned 14-char alias + exact-formula negs & val panel."""
    smiles_pool = [
        "CCO", "CCC", "CCCC", "CC(C)O", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
        "CC(=O)OC", "CCC(=O)O", "CCCCO", "CC(C)CO", "c1ccncc1", "CC(=O)N", "CCNCC", "CCOCC",
        "C1CCCCC1", "C1CCCC1", "CC1CCCCC1", "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(=O)c1ccccc1",
        "COc1ccccc1", "CCOc1ccccc1", "CCOC(=O)C", "CCC(=O)OC", "CCCC(=O)O", "CCCCC", "CCCCCC", "CC(C)CC",
        "CC(C)(C)O", "CC(O)CC", "CCC(O)C", "CC(=O)CC", "CCC(=O)CC", "c1ccc(C)cc1C", "c1ccc(Cl)cc1", "c1ccc(F)cc1",
        "CC(N)C(=O)O", "NCC(=O)O", "CCC(=O)N", "CCCC(=O)N", "c1ccc(OC)cc1", "c1ccc(CC)cc1",
        "c1ccc(Br)cc1", "c1ccc(I)cc1", "CC(=O)NCC", "CCC(=O)NC",
    ]
    n_clean_lib = 28
    clean_keys = [f"CLNMOL{i:08d}" for i in range(n_clean_lib)]
    # Add 2 banned keys: one exact match, one sharing ONLY 14-char prefix with an extended suffix!
    banned_exact = "BANEXACT000001"
    banned_pref14 = "BANPREF0000002"
    banned_pref14_variant = f"{banned_pref14}-UHFFFAOYSA-N"

    all_lib_keys = clean_keys + [banned_exact, banned_pref14_variant]
    sim_clean_keys = [f"SIMMOL{i:08d}" for i in range(6)]
    sim_banned_key = f"{banned_pref14}-ALTSTEREO"
    pub_decoy_keys = [f"PUBDEC{i:08d}" for i in range(6)]

    # Distribute ALL 10 target adducts + dimers across molecules
    adduct_bundles = [
        ["[M+H]+", "[M+H]+", "[M+Na]+", "[2M+Na]+"],
        ["[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"],
        ["[M+H]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"],
        ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"],
    ]

    l_k, l_s, l_a, l_i, l_ce, l_p, l_mz, l_it, l_ing = [], [], [], [], [], [], [], [], []
    for idx, k in enumerate(all_lib_keys):
        pat = adduct_bundles[idx % len(adduct_bundles)]
        for rep, ad in enumerate(pat):
            l_k.append(k)
            l_s.append(smiles_pool[idx])
            l_a.append(ad)
            l_i.append("timsTOF")
            l_ce.append([20.0 + 10.0 * rep])
            l_p.append(180.0 + idx * 0.0001 + rep * 0.02)
            l_mz.append([55.0 + idx + rep * 2.0, 90.0 + idx + rep, 130.0 + idx])
            l_it.append([0.25, 0.65, 1.0])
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

    # Simulated table (contains clean sim molecules + 1 banned 14-char variant that MUST be excluded!)
    all_sim_keys = sim_clean_keys + [sim_banned_key]
    sim_mol_path = tmp_path / "simulated_molecules.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(all_sim_keys, pa.string()),
            "smiles": pa.array(smiles_pool[len(all_lib_keys) : len(all_lib_keys) + len(all_sim_keys)], pa.string()),
        }),
        sim_mol_path,
    )
    sim_spec_path = tmp_path / "sim_pos_mh.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(all_sim_keys, pa.string()),
            "adduct": pa.array(["[M+H]+"] * len(all_sim_keys), pa.string()),
            "instrument_class": pa.array(["timsTOF"] * len(all_sim_keys), pa.string()),
            "collision_energy_ev": pa.array([[20.0, 40.0]] * len(all_sim_keys), pa.list_(pa.float64())),
            "precursor_mz": pa.array([180.0 + 0.0001 * i for i in range(len(all_sim_keys))], pa.float64()),
            "ms2_mzs": pa.array([[60.0 + i, 100.0 + i] for i in range(len(all_sim_keys))], pa.list_(pa.float32())),
            "ms2_normalized_intensities": pa.array([[0.4, 1.0] for _ in all_sim_keys], pa.list_(pa.float32())),
        }),
        sim_spec_path,
    )

    # Pool includes clean lib, banned keys, and sim keys
    pool_keys = all_lib_keys + all_sim_keys
    pool_path = tmp_path / "pool.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(pool_keys, pa.string()),
            "smiles": pa.array(smiles_pool[: len(pool_keys)], pa.string()),
            "exact_mass": pa.array([180.0 + 1e-5 * i for i in range(len(pool_keys))], pa.float64()),
            "tier": pa.array(["A"] * len(pool_keys), pa.string()),
        }),
        pool_path,
    )

    ex_path = tmp_path / "banned.txt"
    ex_path.write_text(f"{banned_exact}\n{banned_pref14}\n")

    # Determine exact clean train/val split to build clean exact-formula negatives & val panel
    banned_set = {banned_exact, banned_pref14}
    banned14 = {k[:14] for k in banned_set}
    tr_k, va_k = molecule_split(all_lib_keys, banned_set, n_val=8, n_train=None, exclude_14=banned14)
    assert banned_exact not in tr_k and banned_exact not in va_k
    assert banned_pref14_variant not in tr_k and banned_pref14_variant not in va_k

    # Train molecule formulas (all clean train + sim + val)
    key_to_smi = dict(zip(pool_keys, smiles_pool[: len(pool_keys)]))
    for j, pk in enumerate(pub_decoy_keys):
        key_to_smi[pk] = smiles_pool[len(pool_keys) + j]

    tmf_keys = tr_k + sim_clean_keys + va_k
    tmf_path = tmp_path / "train_molecule_formulas.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(tmf_keys, pa.string()),
            "formula_key": pa.array([1001 + (i % 3) for i in range(len(tmf_keys))], pa.uint64()),
            "inchikey14": pa.array([k[:14] for k in tmf_keys], pa.string()),
        }),
        tmf_path,
    )

    # Clean exact-formula negatives (0 banned, 0 val)
    ef_fk, ef_mk, ef_ik, ef_smi, ef_ann, ef_lib = [], [], [], [], [], []
    for i, k in enumerate(tr_k):
        ef_fk.append(1001 + (i % 3)); ef_mk.append(k); ef_ik.append(k[:14])
        ef_smi.append(key_to_smi[k]); ef_ann.append(True); ef_lib.append(True)
    for j, pk in enumerate(pub_decoy_keys):
        ef_fk.append(1001 + (j % 3)); ef_mk.append(pk); ef_ik.append(pk[:14])
        ef_smi.append(key_to_smi[pk]); ef_ann.append(False); ef_lib.append(False)
    exneg_path = tmp_path / "exact_formula_negatives_clean.parquet"
    pq.write_table(
        pa.table({
            "formula_key": pa.array(ef_fk, pa.uint64()),
            "molecule_key": pa.array(ef_mk, pa.string()),
            "inchikey14": pa.array(ef_ik, pa.string()),
            "smiles": pa.array(ef_smi, pa.string()),
            "annotated": pa.array(ef_ann, pa.bool_()),
            "in_library": pa.array(ef_lib, pa.bool_()),
        }),
        exneg_path,
    )

    # Schema A exact-formula validation panel (0 banned)
    p_mk, p_ck, p_smi, p_ans, p_pub = [], [], [], [], []
    for idx, vk in enumerate(va_k):
        cands = [(vk, True, False)]
        for j in range(2):
            dk = tr_k[(idx + j) % len(tr_k)]
            cands.append((dk, False, False))
        for pk in pub_decoy_keys[:3]:
            cands.append((pk, False, True))
        for ck, ans, pub in sorted(cands, key=lambda x: x[0]):
            p_mk.append(vk); p_ck.append(ck); p_smi.append(key_to_smi[ck]); p_ans.append(ans); p_pub.append(pub)
    panel_path = tmp_path / "val_exact_formula_panel.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(p_mk, pa.string()),
            "candidate_key": pa.array(p_ck, pa.string()),
            "smiles": pa.array(p_smi, pa.string()),
            "is_answer": pa.array(p_ans, pa.bool_()),
            "pubchem_only": pa.array(p_pub, pa.bool_()),
        }),
        panel_path,
    )

    return {
        "library": lib_path,
        "pool": pool_path,
        "exclude": ex_path,
        "sim_mols": sim_mol_path,
        "sim_spec": sim_spec_path,
        "tmf": tmf_path,
        "exneg": exneg_path,
        "panel": panel_path,
        "banned_exact": banned_exact,
        "banned_pref14": banned_pref14,
        "banned_pref14_variant": banned_pref14_variant,
        "sim_banned_key": sim_banned_key,
        "val_keys": va_k,
    }


# ---------------------------------------------------------------------------------------------------------------
# 1. Zero-leakage enforcement (full + 14-char prefix) & fail-loud checks
# ---------------------------------------------------------------------------------------------------------------


def test_strict_exclude_14_enforces_zero_leakage_across_all_splits(tmp_path: Path) -> None:
    ds = _build_10_adduct_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        strict_exclude_14=True,
        n_val_molecules=8,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        simulated=str(ds["sim_spec"]),
        simulated_molecules=str(ds["sim_mols"]),
        exact_formula_negatives=str(ds["exneg"]),
        train_molecule_formulas=str(ds["tmf"]),
        val_exact_formula_panel=str(ds["panel"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
    )
    data = Data(cfg, log=lambda *_: None)

    # Neither exact banned key NOR 14-char-prefix variants may enter library train, val, or simulated train!
    for bad in (ds["banned_exact"], ds["banned_pref14"], ds["banned_pref14_variant"], ds["sim_banned_key"]):
        assert bad not in data.molecules
        assert all(k[:14] != bad[:14] for k in data.molecules)

    # Zero-leakage audit recorded cleanly
    audit = data.source_counts["zero_leakage_audit"]
    assert audit["molecules_leaked"] == 0
    assert audit["pool_window_negatives_leaked"] == 0
    assert audit["val_exact_panel_leaked"] == 0
    assert audit["exact_formula_leaked"] == 0

    # Injecting a validation key into exact_formula_negatives MUST fail loudly under strict_exclude_14=True!
    bad_exneg = tmp_path / "bad_exneg_val_leak.parquet"
    t_old = pq.read_table(ds["exneg"])
    vk0 = ds["val_keys"][0]
    t_bad = pa.concat_tables([
        t_old,
        pa.table({
            "formula_key": pa.array([1001], pa.uint64()),
            "molecule_key": pa.array([vk0], pa.string()),
            "inchikey14": pa.array([vk0[:14]], pa.string()),
            "smiles": pa.array(["CCO"], pa.string()),
            "annotated": pa.array([True], pa.bool_()),
            "in_library": pa.array([True], pa.bool_()),
        }),
    ])
    pq.write_table(t_bad, bad_exneg)
    cfg_bad = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        strict_exclude_14=True,
        n_val_molecules=8,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        exact_formula_negatives=str(bad_exneg),
        train_molecule_formulas=str(ds["tmf"]),
        fingerprints_dir=str(tmp_path / "fps_bad"),
        pool_cache_dir=str(tmp_path / "cache_bad"),
    )
    with pytest.raises(RuntimeError, match="validation targets"):
        Data(cfg_bad, log=lambda *_: None)


def test_prebuilt_phase1_prep_zero_leakage_audit() -> None:
    """Verify real prebuilt Phase-1 prep assets have exact 0 overlap against CASMI 2022/2017,
    final_slice_t1.txt, exclude_keys.txt, exclude_alias_keys.txt, and all unseen dev answers!"""
    if not (PREP_DIR / "prep_manifest.json").is_file():
        pytest.skip("Phase-1 prep assets not built in this checkout")
    prep_mod = _load_script_module(RV22_SCRIPTS / "prepare_data.py", "rv22_prepare_data")
    rep = prep_mod.audit_external_zero_leakage(PREP_DIR)
    assert rep["status"] == "PASS"
    for src_name, src_info in rep["checks"].items():
        assert src_info["source_keys"] > 0, f"empty audit source {src_name}"
        for sp_name, counts in src_info["splits"].items():
            assert counts == {"full": 0, "key14": 0, "ik14": 0}, f"leakage in {src_name} vs {sp_name}: {counts}"


# ---------------------------------------------------------------------------------------------------------------
# 2. Real-library 10-adduct balanced sampling
# ---------------------------------------------------------------------------------------------------------------


def test_library_adduct_weights_balanced_target_boosts_rare_adducts() -> None:
    w_map = parse_library_adduct_weights("balanced_target")
    assert w_map is not None
    assert w_map[ADDUCT_VOCAB.index("[M+Na]+")] > w_map[ADDUCT_VOCAB.index("[M+H]+")]
    assert w_map[ADDUCT_VOCAB.index("[M+K]+")] > w_map[ADDUCT_VOCAB.index("[M+H]+")]
    assert w_map[ADDUCT_VOCAB.index("[M-H2O+H]+")] > w_map[ADDUCT_VOCAB.index("[M+H]+")]
    assert w_map[ADDUCT_VOCAB.index("[2M+Na]+")] < w_map[ADDUCT_VOCAB.index("[M+H]+")]

    # Molecule 0 has 8x [M+H]+, 1x [M+Na]+, 1x [2M+Na]+; Molecule 1 has ONLY [2M+Na]+ (must be preserved!)
    row_adducts = np.array(
        [ADDUCT_VOCAB.index("[M+H]+")] * 8
        + [ADDUCT_VOCAB.index("[M+Na]+"), ADDUCT_VOCAB.index("[2M+Na]+")]
        + [ADDUCT_VOCAB.index("[2M+Na]+")],
        dtype=np.int64,
    )
    rows_by_mol = [np.arange(0, 10, dtype=np.int64), np.array([10], dtype=np.int64)]
    cdfs = build_row_sampling_cdfs(rows_by_mol, row_adducts, w_map, len(ADDUCT_VOCAB))

    sampler_bal = MoleculeSampler(rows_by_mol, batch_size=2, rng=np.random.default_rng(7), row_sampling=cdfs)
    sampler_uni = MoleculeSampler(rows_by_mol, batch_size=2, rng=np.random.default_rng(7), row_sampling=None)
    c_bal, c_uni = Counter(), Counter()
    mol1_draws = 0
    for _ in range(1500):
        for mols, rows in sampler_bal.epoch():
            for m, r in zip(mols.tolist(), rows.tolist()):
                if m == 0:
                    c_bal[ADDUCT_VOCAB[row_adducts[r]]] += 1
                else:
                    assert r == 10
                    mol1_draws += 1
        for mols, rows in sampler_uni.epoch():
            for m, r in zip(mols.tolist(), rows.tolist()):
                if m == 0:
                    c_uni[ADDUCT_VOCAB[row_adducts[r]]] += 1
    assert mol1_draws == 1500
    # Under uniform: [M+Na]+ is ~10% (1/10); under balanced_target: weight 5 / (1 + 5 + 0.1) = 82%!
    assert c_uni["[M+Na]+"] / 1500 < 0.16
    assert c_bal["[M+Na]+"] / 1500 > 0.75
    assert c_bal["[2M+Na]+"] < c_uni["[2M+Na]+"]


# ---------------------------------------------------------------------------------------------------------------
# 3. End-to-end CPU smoke test: EMA foreach + apply_to, exact_formula_panel selection, 10 adducts, strict reload
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_ranker_v2_v2_full_cpu_smoke_ema_exact_selection_and_strict_reload(tmp_path: Path) -> None:
    ds = _build_10_adduct_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        run_name="v2_v2_cpu_smoke",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        epochs=3,
        max_steps_per_epoch=3,
        batch_size=6,
        n_val_molecules=8,
        strict_exclude_14=True,
        library_adduct_weights="balanced_target",
        track_extended_adducts=True,
        simulated=str(ds["sim_spec"]),
        simulated_molecules=str(ds["sim_mols"]),
        simulated_cap=0.35,
        hard_negatives=True,
        k_negatives=4,
        curriculum_final_share=0.5,
        exact_formula_negatives=str(ds["exneg"]),
        train_molecule_formulas=str(ds["tmf"]),
        val_exact_formula_panel=str(ds["panel"]),
        selection_source="exact_formula_panel",
        ema_decay=0.9,
        validate_ema=True,
        condition_dropout=0.0,
        ppm=500000.0,
        device="cpu",
        processes=1,
        log_every=2,
        seed=17,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps"),
        pool_cache_dir=str(tmp_path / "cache"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        results_dir=str(tmp_path / "results"),
    )
    rec = train(cfg, log=lambda *_: None)
    ckpt_dir = tmp_path / "ckpts" / "v2_v2_cpu_smoke"

    assert len(rec["epochs"]) == 3
    assert rec["best"]["selection"].startswith("exact_formula_panel.")
    assert rec["best_ema"]["selection"].startswith("exact_formula_panel.")
    assert rec["data"]["zero_leakage_audit"]["molecules_leaked"] == 0
    assert rec["data"]["library_adduct_weights"] == "balanced_target"

    # Extended 10-adduct observability present in both training obs and raw/EMA validation!
    ep_last = rec["epochs"][-1]
    assert np.isfinite(ep_last["loss"])
    assert set(ep_last["observability"]["loss_by_adduct_extended"].keys()) == set(EXTENDED_ADDUCTS)
    assert set(ep_last["val"]["by_adduct_extended"].keys()) == set(EXTENDED_ADDUCTS)
    assert set(ep_last["val"]["exact_formula_panel"]["by_adduct_extended"].keys()) == set(EXTENDED_ADDUCTS)
    assert "val_ema" in ep_last
    assert "exact_formula_panel" in ep_last["val_ema"]

    # All 4 checkpoints exist, load strict=True under BOTH trainer and production loaders, and match contrastive.Ranker!
    for fn in ("best.pt", "last.pt", "ema.pt", "best_ema.pt"):
        p = ckpt_dir / fn
        assert p.is_file(), f"missing checkpoint {fn}"
        m_tr, meta_tr = PairModel.load(p, device="cpu")
        m_inf, _ = InferencePairModel.load(p, device="cpu")
        ranker = contrastive.Ranker(p, threads=1, device="cpu", log=lambda *_: None)
        if fn in ("ema.pt", "best_ema.pt"):
            assert meta_tr["extra"]["val_is_raw_model"] is False
            assert meta_tr["extra"]["ema_decay"] == pytest.approx(0.9)
        fp = np.random.default_rng(0).uniform(0, 1, size=(3, 4096)).astype(np.float32)
        with torch.no_grad():
            e_tr = m_tr.encode_structures(torch.from_numpy(fp)).numpy()
            e_inf = m_inf.encode_structures(torch.from_numpy(fp)).numpy()
        assert np.allclose(e_tr, e_inf, atol=1e-5)
        e_rk = ranker.embed_dense(fp)
        assert np.allclose(e_rk, e_inf.astype(np.float16).astype(np.float32), atol=1e-5)

    # Verify ModelEMA.apply_to preserves Parameter object identity AND restores weights on exception!
    m_test, _ = PairModel.load(ckpt_dir / "last.pt", device="cpu")
    ema_test = ModelEMA(m_test, decay=0.9)
    with torch.no_grad():
        for p in m_test.structure_encoder.parameters():
            p.add_(0.25)
    ema_test.update(m_test)
    orig_ids = [id(p) for p in m_test.parameters()]
    orig_w = m_test.structure_encoder.net[0].weight.detach().clone()
    with pytest.raises(RuntimeError, match="boom"):
        with ema_test.apply_to(m_test):
            assert [id(p) for p in m_test.parameters()] == orig_ids
            assert not torch.equal(m_test.structure_encoder.net[0].weight, orig_w)
            raise RuntimeError("boom")
    assert torch.equal(m_test.structure_encoder.net[0].weight, orig_w)


# ---------------------------------------------------------------------------------------------------------------
# 4. Full-size DreaMS architecture 69/69 FLARE v2 warm-start & contrastive.Ranker parity
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_full_dreams_architecture_69_of_69_flare_warmstart_and_contrastive_parity(tmp_path: Path) -> None:
    """Verify full-scale (7-layer, d_model=1024, 106.1M param) Ranker-v2 v2 checkpoint saves & reloads with
    strict=True in InferencePairModel, exact 69/69 tensors in FlareSpectrumEncoder, and contrastive.Ranker parity."""
    torch.manual_seed(0)
    bb = DreamsBackbone(backbone_args(DEFAULT_DREAMS_ARGS))
    enc = SpectrumEncoder(bb, fourier_periods=(2000.0, 4000.0), condition_mode="additive", use_instrument_token=False)
    struct = FingerprintEncoder(out_dim=bb.d_model)
    model = PairModel(enc, struct, Temperature(0.05, learn=False), dict(vars(bb.args)), mixed_precision=True)
    ema = ModelEMA(model, decay=0.999)
    ema.update(model)

    raw_p = tmp_path / "full_last.pt"
    ema_p = tmp_path / "full_best_ema.pt"
    cfg_d = {"structure_encoder": "fingerprint", "intensity_transform": "linear", "mixed_precision": True, "temperature": 0.05}
    model.save(raw_p, cfg_d, {"epoch": 1})
    ema.save(ema_p, model, cfg_d, {"epoch": 1, "val_is_raw_model": False})

    # Build a 10-adduct test batch covering every target adduct
    mzs = [[80.05, 115.08, 150.10] for _ in EXTENDED_ADDUCTS]
    its = [[0.2, 0.7, 1.0] for _ in EXTENDED_ADDUCTS]
    precs = [260.15 + i * 3.0 for i in range(len(EXTENDED_ADDUCTS))]
    insts = ["timsTOF"] * len(EXTENDED_ADDUCTS)
    ens = [[20.0, 40.0]] * len(EXTENDED_ADDUCTS)
    b = query_batch(mzs, its, precs, list(EXTENDED_ADDUCTS), insts, ens, intensity_transform="linear")

    for ckpt_p in (raw_p, ema_p):
        m_inf, rec = InferencePairModel.load(ckpt_p, device="cpu")
        assert sum(p.numel() for p in m_inf.parameters()) == 106_125_255
        ranker = contrastive.Ranker(ckpt_p, threads=2, device="cpu", log=lambda *_: None)
        q_rk = ranker.embed_spectra(mzs, its, precs, list(EXTENDED_ADDUCTS), insts, ens)
        with torch.no_grad():
            q_inf = m_inf.encode_spectra(b).numpy()
        assert q_rk.shape == (10, 1024) and np.isfinite(q_rk).all()
        assert np.max(np.abs(q_rk - q_inf)) < 1e-5

        # Exact 69/69 tensor warm-start into FLARE v2 FlareSpectrumEncoder!
        f_bb = FlareDreamsBackbone(rec["backbone_args"])
        f_enc = FlareSpectrumEncoder(
            f_bb, d_int=128,
            fourier_periods=tuple(rec["fourier_periods"]),
            condition_mode=rec["condition_mode"],
            use_instrument_token=bool(rec["use_instrument_token"]),
        )
        info = f_enc.init_from_ranker_checkpoint(ckpt_p)
        assert info["loaded_tensors"] == 69
        with torch.no_grad():
            f_out = f_enc(b)
        assert f_out["peak_tokens"].shape[0] == 10 and f_out["peak_tokens"].shape[-1] == 128
        assert torch.isfinite(f_out["peak_tokens"]).all() and torch.isfinite(f_out["global_vec"]).all()


# ---------------------------------------------------------------------------------------------------------------
# 5. ADDUCT_WEIGHTS_TABLES["multi_adduct"] & backward compatibility
# ---------------------------------------------------------------------------------------------------------------


def test_adduct_weights_multi_adduct_and_legacy_parity() -> None:
    assert contrastive.ADDUCT_WEIGHTS["[M+CH2O2-H]-"] == 0.3
    assert contrastive.ADDUCT_WEIGHTS["[M+Na]+"] == 0.2
    assert contrastive.ADDUCT_WEIGHTS_TABLES["legacy"] == contrastive.ADDUCT_WEIGHTS
    assert contrastive.ADDUCT_WEIGHTS_TABLES["formate_equal"]["[M+CH2O2-H]-"] == 1.0
    assert contrastive.ADDUCT_WEIGHTS_TABLES["formate_equal"]["[M+Na]+"] == 0.2

    ma = contrastive.resolve_adduct_weights("multi_adduct")
    assert ma["[M+H]+"] == 1.0 and ma["[M-H]-"] == 1.0 and ma["[M+CH2O2-H]-"] == 1.0
    assert ma["[M+Na]+"] > contrastive.ADDUCT_WEIGHTS["[M+Na]+"]
    assert ma["[M+K]+"] > contrastive.ADDUCT_WEIGHTS["[M+K]+"]
    assert ma["[M+NH4]+"] > contrastive.ADDUCT_WEIGHTS["[M+NH4]+"]
    assert ma["[M-H2O+H]+"] > contrastive.ADDUCT_WEIGHTS["[M-H2O+H]+"]
    assert ma["[M+Cl]-"] > contrastive.ADDUCT_WEIGHTS["[M+Cl]-"]

    cfg_ma = combiner.configure(None, ["M0"], 1.0 / 3.0, log=lambda *_: None, adduct_weights="multi_adduct")
    assert cfg_ma.ranker["adduct_weights"] == "multi_adduct"


# ---------------------------------------------------------------------------------------------------------------
# 6. Colab orchestrator VRAM scaling, CLI forwarding, and eval CASMI lock
# ---------------------------------------------------------------------------------------------------------------


def test_colab_orchestrator_vram_scaling_cmd_builder_and_eval_casmi_lock() -> None:
    colab_mod = _load_script_module(RV22_SCRIPTS / "colab_ranker_v2_v2.py", "rv22_colab")
    eval_mod = _load_script_module(RV22_SCRIPTS / "eval_ranker_v2_v2.py", "rv22_eval")

    base_args = argparse.Namespace(
        arm_a_name="ranker_v2_v2_main",
        arm_b_name="ranker_v2_v2_lt35",
        epochs=30,
        batch_size=0,
        force_batch_size=False,
        patience=1000,
        seed=0,
        simulated_cap=0.6666667,
        simulated_adduct_weights="pos_mh:50,neg_mh:35,neg_formate:15",
        library_adduct_weights="balanced_target",
        curriculum_final_share=0.30,
        arm_b_curriculum_share=0.35,
        k_negatives=16,
        curriculum_lr_restart=0.30,
        curriculum_warmup_steps=150,
        negative_library_share=0.50,
        exact_pubchem_share=0.50,
        lr_pretrained=None,
        lr_new=None,
        lr_fourier_ext=None,
        weight_decay=0.01,
        temperature=0.05,
        learn_temperature=False,
        condition_dropout=0.0,
        energy_dropout=0.5,
        lr_warmup_epochs=0.5,
        unfreeze_warmup_epochs=1.0,
        selection_source="exact_formula_panel",
        ema_decay=0.999,
        save_curriculum_epochs=False,
        keep_last_k=0,
        processes=12,
    )

    # H100 (80 GB) / G4 (96 GB) / A100 (40 GB) -> auto B=512 with sqrt(2)-scaled LRs
    hp_h100 = colab_mod.resolve_batch_and_lrs(0, 81920, base_args)
    assert hp_h100["batch_size"] == 512
    assert hp_h100["lr_pretrained"] == pytest.approx(1e-5 * (2.0**0.5), rel=1e-4)
    assert hp_h100["lr_fourier_ext"] == pytest.approx(1e-4 * (2.0**0.5), rel=1e-4)
    assert hp_h100["lr_new"] == pytest.approx(1e-3 * (2.0**0.5), rel=1e-4)

    # L4 fallback (22 GB) -> auto B=256 with baseline LRs, and explicit B=512 refuses without force!
    hp_l4 = colab_mod.resolve_batch_and_lrs(0, 22528, base_args)
    assert hp_l4["batch_size"] == 256
    assert hp_l4["lr_pretrained"] == pytest.approx(1e-5)
    with pytest.raises(RuntimeError, match="Refusing batch_size=512"):
        colab_mod.resolve_batch_and_lrs(512, 22528, base_args, force_batch=False)

    # Arm A and Arm B CLI commands parse cleanly through ranker.train.parse_overrides
    for arm, exp_lt, exp_cs, exp_seed in (("A", False, 0.30, 0), ("B", True, 0.35, 1)):
        rn, cmd = colab_mod.build_train_cmd(arm, base_args, hp_h100)
        assert "--batch-size" in cmd and cmd[cmd.index("--batch-size") + 1] == "512"
        parsed = parse_overrides(cmd[cmd.index("--set") + 1 :])
        assert parsed["strict_exclude_14"] is True
        assert parsed["library_adduct_weights"] == "balanced_target"
        assert parsed["track_extended_adducts"] is True
        assert parsed["selection_source"] == "exact_formula_panel"
        assert parsed["ema_decay"] == pytest.approx(0.999)
        assert parsed["validate_ema"] is True
        assert parsed["condition_dropout"] == 0.0
        assert parsed["learn_temperature"] is exp_lt
        assert parsed["curriculum_final_share"] == pytest.approx(exp_cs)
        assert parsed["seed"] == exp_seed

    # CASMI lock in eval script MUST refuse CASMI without --external!
    with pytest.raises(SystemExit, match="refusing to read external dataset"):
        eval_mod.ERV2._resolve_datasets(["casmi2022_transfer"], include_external=False)
    with pytest.raises(SystemExit, match="refusing to read external dataset"):
        eval_mod.ERV2._resolve_datasets(["casmi2017"], include_external=False)


def test_slim_library_prefilter_preserves_exact_train_val_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify build_slim_library banned-filtering yields bit-identical train_keys and val_keys as unfiltered library."""
    colab_mod = _load_script_module(RV22_SCRIPTS / "colab_ranker_v2_v2.py", "rv22_colab_slim")
    ds = _build_10_adduct_synthetic_dataset(tmp_path)
    monkeypatch.setattr(colab_mod, "DEFAULT_COMBINED", ds["library"])
    slim_p = colab_mod.build_slim_library(tmp_path / "slim.parquet", ds["exclude"])

    banned = {l.strip() for l in ds["exclude"].read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    full_ks = pq.read_table(ds["library"], columns=["molecule_key"]).column("molecule_key").to_pylist()
    slim_ks = pq.read_table(slim_p, columns=["molecule_key"]).column("molecule_key").to_pylist()
    assert all(k not in banned and k[:14] not in banned14 for k in slim_ks)
    assert molecule_split(full_ks, banned, 8, None, exclude_14=banned14) == molecule_split(
        slim_ks, banned, 8, None, exclude_14=banned14
    )


# ---------------------------------------------------------------------------------------------------------------
# 7. Round-1 Independent Review Regression Tests (#1, #2, #3, #4, #5, #6, #7, #8, #10)
# ---------------------------------------------------------------------------------------------------------------


def test_build_bench_slice_preserves_val_keys_and_exact_formula_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test (#1): build_bench_slice() keeps exact val_keys so ExactFormulaSampler.load has 0 val collisions."""
    colab_mod = _load_script_module(RV22_SCRIPTS / "colab_ranker_v2_v2.py", "rv22_colab_bench")
    ds = _build_10_adduct_synthetic_dataset(tmp_path)
    monkeypatch.setattr(colab_mod, "DEFAULT_COMBINED", ds["library"])
    monkeypatch.setattr(colab_mod, "DEFAULT_BANNED", ds["exclude"])
    monkeypatch.setattr(colab_mod, "DEFAULT_SIM_MOLS", ds["sim_mols"])
    monkeypatch.setattr(colab_mod, "DEFAULT_POS_MH", ds["sim_spec"])
    monkeypatch.setattr(colab_mod, "DEFAULT_NEG_MH", ds["sim_spec"])
    monkeypatch.setattr(colab_mod, "DEFAULT_NEG_FORMATE", ds["sim_spec"])
    monkeypatch.setattr(colab_mod, "DEFAULT_TMF", ds["tmf"])
    monkeypatch.setattr(colab_mod, "DEFAULT_EXACT_NEG_CLEAN", ds["exneg"])

    bf = colab_mod.build_bench_slice(tmp_path / "bench_slice", n_real=12, n_sim=4, n_val=8)
    banned = {l.strip() for l in ds["exclude"].read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    bench_ks = pq.read_table(bf["combined"], columns=["molecule_key"]).column("molecule_key").to_pylist()
    _, bench_va = molecule_split(bench_ks, banned, 8, None, exclude_14=banned14)
    assert bench_va == ds["val_keys"]

    # Data() with strict_exclude_14 + ExactFormulaSampler + ValExactFormulaPanel loads with 0 collisions!
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        strict_exclude_14=True,
        n_val_molecules=8,
        ppm=500000.0,
        device="cpu",
        processes=1,
        library=str(bf["combined"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        exact_formula_negatives=str(bf["exneg"]),
        train_molecule_formulas=str(bf["tmf"]),
        val_exact_formula_panel=str(ds["panel"]),
        fingerprints_dir=str(tmp_path / "fps_bench"),
        pool_cache_dir=str(tmp_path / "cache_bench"),
    )
    data = Data(cfg, log=lambda *_: None)
    assert data.molecules[data.n_train :] == ds["val_keys"]
    assert data.exact_sampler is not None
    assert data.val_exact_panel is not None
    assert data.val_exact_panel.summary()["val_molecules_covered"] == len(ds["val_keys"])

    # Also verify bench_remote.py exits non-zero if any requested batch size returns status="error"!
    bench_mod = _load_script_module(RV22_SCRIPTS / "bench_remote.py", "rv22_bench_remote")
    monkeypatch.setattr(
        bench_mod,
        "bench_one_batch_size",
        lambda bs, a, dev: (_ for _ in ()).throw(RuntimeError("synthetic OOM")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_remote.py",
            "--batch-sizes", "256",
            "--dreams-checkpoint", "x", "--library", "x", "--pool-a", "x",
            "--banned-keys", "x", "--simulated-manifest", "x", "--simulated-molecules", "x",
            "--exact-formula-negatives", "x", "--train-molecule-formulas", "x",
            "--fingerprints-dir", "x", "--out-dir", str(tmp_path / "bench_err_out"), "--device", "cpu",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        bench_mod.main()
    assert exc.value.code == 1
    rep = json.loads((tmp_path / "bench_err_out" / "bench_results.json").read_text())
    assert rep["runs"][0]["status"] == "error"


@pytest.mark.slow
def test_model_ema_zero_ulp_drift_on_frozen_fourier_and_temperature(tmp_path: Path) -> None:
    """Regression test (#2 & #8): frozen Fourier frequencies & fixed temperature stay 0 ULP exact after 1,500 EMA updates;
    PairModel.save and ModelEMA.save are atomic with no leftover .tmp files."""
    torch.manual_seed(42)
    bb = DreamsBackbone(backbone_args(TINY_BACKBONE_ARGS))
    enc = SpectrumEncoder(bb, fourier_periods=(2000.0, 4000.0), condition_mode="additive", use_instrument_token=False)
    struct = FingerprintEncoder(out_dim=bb.d_model)
    model = PairModel(enc, struct, Temperature(0.05, learn=False), dict(vars(bb.args)), mixed_precision=False)

    assert not model.spectrum_encoder.backbone.fourier_enc.b.requires_grad
    assert not model.spectrum_encoder.fourier_ext.b.requires_grad
    assert not model.temperature.log_t.requires_grad

    orig_fb = model.spectrum_encoder.backbone.fourier_enc.b.detach().clone()
    orig_fxb = model.spectrum_encoder.fourier_ext.b.detach().clone()
    orig_logt = model.temperature.log_t.detach().clone()
    orig_struct_w = model.structure_encoder.net[0].weight.detach().clone()

    ema = ModelEMA(model, decay=0.999)
    for step in range(1500):
        with torch.no_grad():
            model.structure_encoder.net[0].weight.add_(0.001)
        ema.update(model)

    # Frozen parameters MUST stay bit-exact (0 ULP drift!)
    assert torch.equal(ema.shadow["spectrum_encoder.backbone.fourier_enc.b"], orig_fb)
    assert torch.equal(ema.shadow["spectrum_encoder.fourier_ext.b"], orig_fxb)
    assert torch.equal(ema.shadow["temperature.log_t"], orig_logt)
    # Trainable parameters MUST have moved smoothly via EMA
    assert not torch.equal(ema.shadow["structure_encoder.net.0.weight"], orig_struct_w)
    assert not torch.equal(ema.shadow["structure_encoder.net.0.weight"], model.structure_encoder.net[0].weight)

    # Atomic save leaves zero temporary files behind and reloads bit-exact frozen tensors
    raw_p = tmp_path / "raw.pt"
    ema_p = tmp_path / "ema.pt"
    cfg_d = {"structure_encoder": "fingerprint", "intensity_transform": "linear", "mixed_precision": False, "temperature": 0.05}
    model.save(raw_p, cfg_d)
    ema.save(ema_p, model, cfg_d)
    assert [p.name for p in tmp_path.glob("*.tmp.*")] == []
    _, rec_raw = PairModel.load(raw_p, device="cpu")
    m_ema, rec_ema = PairModel.load(ema_p, device="cpu")
    assert torch.equal(m_ema.spectrum_encoder.backbone.fourier_enc.b, orig_fb)
    assert torch.equal(m_ema.spectrum_encoder.fourier_ext.b, orig_fxb)
    assert torch.equal(m_ema.temperature.log_t, orig_logt)
    assert rec_ema["fourier_periods"] == rec_raw["fourier_periods"]
    assert rec_ema["fourier_periods"] == pytest.approx([2000.0, 4000.0], rel=1e-6)


def test_eval_wave1_stack_forwards_non_legacy_adduct_weights_to_cache_combine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test (#3 & #10): eval-wave1-stack wires non-legacy adduct weights all the way to Cache.combine()
    and redirects ERV2.RV2_BUILD cleanly."""
    eval_mod = _load_script_module(RV22_SCRIPTS / "eval_ranker_v2_v2.py", "rv22_eval_w1")
    captured: dict = {}

    class _SpyCache:
        def combine(self, table, pooling=None):
            captured["combine_table"] = table
            captured["combine_pooling"] = pooling
            return np.zeros(2, dtype=np.float64)

    def _fake_erv2_w1(args):
        cfg = eval_mod.ERV2.combiner.configure(eval_mod.ERV2.DEFAULT_SET, ["M0"], 1.0 / 3.0, log=lambda *_: None)
        table = eval_mod.ERV2._resolve_ranker_adduct_table(cfg)
        _SpyCache().combine(table, pooling=cfg.ranker["pooling"])
        captured["adduct_weights"] = cfg.ranker.get("adduct_weights")
        captured["rv2_build"] = eval_mod.ERV2.RV2_BUILD
        # Fallback resolution through ERV2.resolve_cosine_cache must not recurse infinitely
        captured["fallback_path"] = eval_mod.ERV2.resolve_cosine_cache("__nonexistent_ranker__", "enveda_natural_products")

    monkeypatch.setattr(eval_mod.ERV2, "cmd_eval_wave1_stack", _fake_erv2_w1)
    args = argparse.Namespace(tag="t_w1", adduct_weights="multi_adduct")
    eval_mod.cmd_eval_wave1_stack(args)

    assert captured["adduct_weights"] == "multi_adduct"
    assert captured["combine_table"] == contrastive.ADDUCT_WEIGHTS_TABLES["multi_adduct"]
    assert captured["combine_table"] != contrastive.ADDUCT_WEIGHTS_TABLES["legacy"]
    assert captured["rv2_build"] == eval_mod.RV22_BUILD
    assert captured["fallback_path"] == eval_mod.COSINES_ROOT / "__nonexistent_ranker__" / "enveda_natural_products"

    # Direct eval_ranker_v2 fallback path when adduct_weights_table is absent (only adduct_weights preset set)
    cfg_fb = combiner.configure(None, ["M0"], 1.0 / 3.0, log=lambda *_: None, adduct_weights="formate_equal")
    assert cfg_fb.ranker.get("adduct_weights_table") is None
    assert eval_mod.ERV2._resolve_ranker_adduct_table(cfg_fb) == contrastive.ADDUCT_WEIGHTS_TABLES["formate_equal"]


def test_pool_a_training_windows_exclude_val_keys_while_val_windows_stay_intact(tmp_path: Path) -> None:
    """Regression test (#7): under strict_exclude_14=True, training pool_A negative draws never contain val_keys
    (or their 14-char prefixes) while validation windows retain their own answers."""
    from ranker.negatives import Curriculum

    ds = _build_10_adduct_synthetic_dataset(tmp_path)
    cfg = make_config(
        "E2",
        backbone_init="scratch",
        backbone_args_override=TINY_BACKBONE_ARGS,
        strict_exclude_14=True,
        hard_negatives=True,
        n_val_molecules=8,
        ppm=10_000_000.0,
        device="cpu",
        processes=1,
        library=str(ds["library"]),
        pool=str(ds["pool"]),
        exclude_keys=str(ds["exclude"]),
        fingerprints_dir=str(tmp_path / "fps_pool_val"),
        pool_cache_dir=str(tmp_path / "cache_pool_val"),
    )
    data = Data(cfg, log=lambda *_: None)
    val_set = set(data.molecules[data.n_train :])
    val14 = {k[:14] for k in val_set}
    assert len(val_set) == 8

    # 1. Every training window's negatives MUST have 0 overlap with val_keys and val14
    for i in range(data.n_train):
        neg_rows = data.windows.negatives_of(i)
        for r in neg_rows.tolist():
            k = data.pool.keys[r]
            assert k not in val_set and k[:14] not in val14

    # 2. Curriculum.sample() across all training molecules draws 0 val keys
    curr = Curriculum(k=16, final_share=1.0, total_steps=10, library_share=0.5)
    drawn = curr.sample(data.windows, np.arange(data.n_train), np.random.default_rng(0), data.pool.keys)
    assert len(drawn) > 0
    for r in drawn.tolist():
        k = data.pool.keys[r]
        assert k not in val_set and k[:14] not in val14

    # 3. Every validation molecule's window MUST still contain its own answer (is_self)
    for j in range(data.n_train, data.n_train + data.n_val):
        is_self, _ = data.windows.flags_of(j)
        assert bool(is_self.any()), f"validation window {j} lost its own answer"
    assert data.source_counts["zero_leakage_audit"]["pool_window_val_leaked"] == 0


def test_colab_safety_queue_exclusivity_budget_cap_and_unconditional_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test (#5 & #6): upload_chunked_parallel never shares a --config concurrently,
    check_cu_budget blocks over-budget launches pre-VM, and run_one_arm unconditionally stops the VM."""
    import threading
    import time

    colab_mod = _load_script_module(RV22_SCRIPTS / "colab_ranker_v2_v2.py", "rv22_colab_safety")
    monkeypatch.setattr(colab_mod, "COLAB_DIR", tmp_path / "colab")
    monkeypatch.setattr(colab_mod, "RV22_BUILD", tmp_path / "rv22")
    (tmp_path / "colab").mkdir(parents=True, exist_ok=True)

    # 1. Queue exclusivity in upload_chunked_parallel
    big_file = tmp_path / "big.bin"
    big_file.write_bytes(b"A" * (5 * 1024 * 1024))  # 5 MB -> 5 chunks at chunk_mb=1
    cfg_file = tmp_path / "sess.json"
    cfg_file.write_text("{}")

    in_use: set[str] = set()
    lock = threading.Lock()
    races: list[str] = []

    def _fake_run_colab(*c_args, **c_kwargs):
        if c_args and c_args[0] == "upload":
            cpath = str(c_kwargs["config"])
            with lock:
                if cpath in in_use:
                    races.append(cpath)
                in_use.add(cpath)
            try:
                time.sleep(0.03)
            finally:
                with lock:
                    in_use.discard(cpath)
        return argparse.Namespace(stdout="", returncode=0)

    monkeypatch.setattr(colab_mod.colab_ops, "run_colab", _fake_run_colab)
    monkeypatch.setattr(colab_mod.colab_ops, "exec_with_retry", lambda *a, **kw: argparse.Namespace(stdout="Verified /r"))
    colab_mod.upload_chunked_parallel("s-test", big_file, "/r/big.bin", chunk_mb=1, max_workers=2, config=cfg_file)
    assert races == [], f"Concurrent --config race detected: {races}"

    # 2. Pre-flight CU budget enforcement
    budget_args = argparse.Namespace(gpu="H100", epochs=30, max_cu_budget=10.0)
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        colab_mod.check_cu_budget(["A"], budget_args, kind="train")
    ok_args = argparse.Namespace(gpu="H100", epochs=30, max_cu_budget=35.0)
    assert colab_mod.check_cu_budget(["A"], ok_args, kind="train") <= 35.0

    # 3. Unconditional colab stop even when BOTH training and emergency _pull_outputs raise!
    stop_calls: list[tuple] = []

    def _fake_run_colab_stop(*c_args, **c_kwargs):
        if c_args and c_args[0] == "stop":
            stop_calls.append(c_args)
        return argparse.Namespace(stdout="", returncode=0)

    monkeypatch.setattr(colab_mod.colab_ops, "run_colab", _fake_run_colab_stop)
    monkeypatch.setattr(colab_mod.colab_ops, "allocate_session", lambda *a, **kw: "H100")
    monkeypatch.setattr(colab_mod, "_probe_remote_vm", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("probe boom")))
    monkeypatch.setattr(colab_mod, "_pull_outputs", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("rescue boom")))

    arm_args = argparse.Namespace(
        gpu="H100", fallback_gpu="", high_mem=False, arm_a_name="armA", arm_b_name="armB",
        ema_decay=0.999, save_curriculum_epochs=False, keep_last_k=0,
    )
    released = {"n": 0}
    with pytest.raises(RuntimeError, match="probe boom"):
        colab_mod.run_one_arm(
            "A", "sess-stop-test", tmp_path / "code.tgz", tmp_path / "d.ckpt", tmp_path / "s.pq",
            lambda: released.__setitem__("n", released["n"] + 1), arm_args,
        )
    assert released["n"] == 1
    assert len(stop_calls) == 1 and "sess-stop-test" in stop_calls[0]


def test_bg_runner_compiles_cleanly_and_enforces_hard_deadline(tmp_path: Path) -> None:
    """Regression test (#11): `_build_bg_start_source` emits syntactically valid `_bg_<job>.py` (zero escaping bugs)
    and kills a hanging subprocess on hard deadline with `rc == 124` and `HARD DEADLINE EXCEEDED` in the log."""
    import subprocess
    import time

    colab_mod = _load_script_module(RV22_SCRIPTS / "colab_ranker_v2_v2.py", "rv22_colab_bgrunner")
    log_p = tmp_path / "_bg_dead.log"
    pid_p = tmp_path / "_bg_dead.pid"
    rc_p = tmp_path / "_bg_dead.rc"
    runner_p = tmp_path / "_bg_dead.py"

    cmd = ["python3", "-c", "import time; print('SLEEPING', flush=True); time.sleep(30)"]
    start_py = colab_mod._build_bg_start_source(cmd, str(log_p), str(pid_p), str(rc_p), str(runner_p), max_seconds=0.5)
    compile(start_py, str(tmp_path / "start.py"), "exec")

    res = subprocess.run([sys.executable, "-c", start_py], capture_output=True, text=True, check=True, timeout=10)
    assert "BG_STARTED" in res.stdout
    assert runner_p.is_file()
    # Emitted runner file MUST compile cleanly with zero SyntaxError!
    compile(runner_p.read_text(), str(runner_p), "exec")

    deadline = time.monotonic() + 10.0
    while not rc_p.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert rc_p.is_file(), "runner did not finish and write rc file before timeout"
    assert int(rc_p.read_text().strip()) == 124
    log_text = log_p.read_text()
    assert "SLEEPING" in log_text
    assert "HARD DEADLINE EXCEEDED" in log_text



