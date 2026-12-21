"""Unit & contract tests for W18B DreaMS-Ana v2 default-OFF production module (`pipeline/dreams_ana/`).

Verifies:
  1. Config option parity, validation rules, default-OFF defaults, and `notebook.py` constants.
  2. Exact P3 stereo invariance (`0` diffs across inverted chiral SMILES).
  3. Exact `ΔFormula` 0/1/2-step curated biosynthetic shift classification + mass tolerance.
  4. Zero `uint8` overflow in BOTH Numba and pure-Python fallback `chemistry.py` count kernels.
  5. Fail-closed deterministic offline scale validation (`component_stds`, `pos_pair_std`, `neg_pair_std`, `final_std`).
  6. Exact P3 blind abstention, hide/self-key masking, and `LogSumExp` + dual-polarity scoring.
  7. Zero batch-size dependence (1-mol vs 3-mol exact invariance) and exact `pos_pair_std`/`neg_pair_std` rescaling.
  8. Full ON-mode `apply_mode_dreams_ana` with integer `short` indices, real `smiles_of(path, rows)` signature,
     `candidates` dir & direct `.parquet` handling, `col['smiles']` guard, and NaN `prior`/`score` preservation.
  9. Exact variance lock (`stdR == 1.0`) on 2-row and numerically degenerate shortlists without crashing.
 10. Kaggle `/kaggle/input/**` asset path resolution & `notebook.stage_dreams_ana_assets` staging.
 11. Safe `weights_only=True` refusal of unexpected pickled globals.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import pipeline.config as CFG
from pipeline.deploy import notebook as NB
from pipeline.dreams_ana import chemistry as CHM
from pipeline.dreams_ana import models as MDL
from pipeline.dreams_ana import prod_scorer as PS
from pipeline.orth_anacross.prod_scorer import blend as variance_locked_blend

DREAMS_ANA_KEYS = (
    "dreams_ana_config",
    "dreams_ana_weight",
)

DEFAULT_SCALES = {
    "component_stds": {
        "real_pos": 0.05,
        "coc_pos": 0.04,
        "real_neg": 0.06,
        "coc_neg": 0.03,
    },
    "pos_pair_std": 0.90,
    "neg_pair_std": 0.85,
    "final_std": 0.95,
}


def _make_mini_pool(ref_smis: list[str], emb_f: np.ndarray, ref_pos: list[int] | None = None) -> dict[str, np.ndarray]:
    ref_chems = CHM.compute_stereo_free_chem(ref_smis)
    r_keys = np.array([c.ik14 for c in ref_chems], dtype="S14")
    r_mass = np.array([c.exact_mass for c in ref_chems], dtype=np.float32)
    emb_u = emb_f.astype(np.float32)
    emb_u /= np.maximum(np.linalg.norm(emb_u, axis=1, keepdims=True), 1e-8)
    mx = np.max(np.abs(emb_u), axis=1, keepdims=True)
    sc = (mx / 127.0).astype(np.float16).ravel()
    emb_i8 = np.clip(np.round(emb_u / np.maximum(sc.astype(np.float32)[:, None], 1e-8)), -127, 127).astype(np.int8)
    out = {
        "emb": emb_i8,
        "scale": sc,
        "neutral_mass": r_mass,
        "molecule_key": r_keys,
        "ik14": r_keys,
        "smiles": np.array(ref_smis, dtype="S128"),
    }
    if ref_pos is not None:
        out["ref_pos"] = np.array(ref_pos, dtype=np.int64)
    return out


def _save_index_npz(path: Path, meta: dict, pools: dict[str, dict[str, np.ndarray]]) -> None:
    payload: dict[str, np.ndarray] = {"meta_json": np.array([json.dumps(meta)])}
    for pname, pdict in pools.items():
        for k, v in pdict.items():
            payload[f"{pname}__{k}"] = v
    np.savez(path, **payload)


def test_config_option_specs_and_validation() -> None:
    specs = {k: CFG.SPEC_BY_KEY[k] for k in DREAMS_ANA_KEYS}
    assert specs["dreams_ana_config"].default is None
    assert specs["dreams_ana_weight"].default == 0.0
    assert specs["dreams_ana_weight"].min_val == 0.0

    # Invalid configs must fail closed
    for bad in (
        {"dreams_ana_weight": 0.2},
        {"dreams_ana_weight": -0.1, "dreams_ana_config": "cfg.json"},
        {"dreams_ana_weight": 6.0, "dreams_ana_config": "cfg.json"},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad, resolve_paths=False)

    ok = CFG.PipelineConfig.from_dict(
        {
            "dreams_ana_config": "dreams_ana_v2.json",
            "dreams_ana_weight": 0.20,
        },
        resolve_paths=False,
    )
    assert ok.dreams_ana_weight == 0.20
    assert ok.dreams_ana_config == "dreams_ana_v2.json"


def test_p3_stereo_invariance_exact_zero() -> None:
    chiral_smis = [
        "C[C@H](O)C(=O)O",
        "CC(=O)O[C@H]1CC[C@@]2(C)[C@H](CC[C@]3(C)[C@@H]2CC=C2[C@@H]4CC(C)(C)CC[C@]4(C(=O)O)CC[C@]23C)C1(C)C",
        "OC[C@H]1O[C@@H](Oc2cc(O)c3c(=O)cc(-c4ccc(O)c(O)c4)oc3c2)[C@H](O)[C@@H](O)[C@@H]1O",
        "C/C=C/C(=O)O[C@@H](C)CC",
        "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    ]
    flipped = []
    for s in chiral_smis:
        t = s.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")
        t = t.replace("/", "\x01").replace("\\", "/").replace("\x01", "\\")
        flipped.append(t)

    a = CHM.compute_stereo_free_chem(chiral_smis)
    b = CHM.compute_stereo_free_chem(flipped)
    for ra, rb in zip(a, b):
        assert ra is not None and rb is not None
        assert np.array_equal(ra.ids, rb.ids)
        assert np.array_equal(ra.cnts, rb.cnts)
        assert ra.count_sum == rb.count_sum
        assert np.array_equal(ra.fvec, rb.fvec)
        assert ra.exact_mass == rb.exact_mass
        assert ra.ik14 == rb.ik14


def test_delta_formula_tiers_and_mass_tolerance() -> None:
    smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",       # 0: Quercetin C15H10O7
        "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",          # 1: Kaempferol C15H10O6 (diff +O -> 1-step)
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",          # 2: Isorhamnetin C16H12O7 (diff -CH2 -> 1-step)
        "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12",         # 3: Morin C15H10O7 (diff 0 -> tier 0)
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1",           # 4: Kaempferol-3'-Me C16H12O6 (diff -CH2 + O -> 2-step)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                       # 5: Caffeine C8H10N4O2 (unrelated -> tier 3)
    ]
    chems = CHM.compute_stereo_free_chem(smis)
    q = chems[0]
    assert q is not None
    assert CHM.delta_formula_tier(q, chems[3], q.exact_mass) == 0  # ΔF = 0
    assert CHM.delta_formula_tier(q, chems[1], q.exact_mass) == 1  # +O 1-step
    assert CHM.delta_formula_tier(q, chems[2], q.exact_mass) == 1  # -CH2 1-step
    assert CHM.delta_formula_tier(q, chems[4], q.exact_mass) == 2  # -CH2 + O 2-step
    assert CHM.delta_formula_tier(q, chems[5], q.exact_mass) == 3  # unrelated
    assert CHM.delta_formula_tier(q, chems[1], q.exact_mass + 0.05) == 3


def test_chemistry_uint8_no_overflow_with_and_without_numba() -> None:
    # 12 shared keys with uint8 counts up to 255 -> inter_c = 2800 >> 255!
    a_ids = np.arange(1, 15, dtype=np.uint32)
    b_ids = np.arange(3, 17, dtype=np.uint32)
    a_cnts = np.array([255] * 14, dtype=np.uint8)
    b_cnts = np.array([255, 250, 240, 255, 200, 255, 255, 180, 255, 255, 255, 255, 100, 50], dtype=np.uint8)
    sum_a = int(a_cnts.astype(np.int64).sum())
    sum_b = int(b_cnts.astype(np.int64).sum())

    # Exact analytical reference
    shared_b_cnts = b_cnts[:12].astype(np.int64)
    exp_inter_c = int(np.minimum(255, shared_b_cnts).sum())
    exp_cm3 = exp_inter_c / (sum_a + sum_b - exp_inter_c)
    exp_um3 = 12 / (14 + 14 - 12)
    assert exp_inter_c > 2500  # strictly forces multi-wrap if uint8 arithmetic occurs

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u_py, c_py = CHM._pair_um3_cm3_kernel_py(a_ids, a_cnts, sum_a, b_ids, b_cnts, sum_b)
        u_jit, c_jit = CHM._pair_um3_cm3_kernel(a_ids, a_cnts, sum_a, b_ids, b_cnts, sum_b)

    assert abs(u_py - exp_um3) < 1e-12
    assert abs(c_py - exp_cm3) < 1e-12
    assert abs(u_jit - exp_um3) < 1e-12
    assert abs(c_jit - exp_cm3) < 1e-12


def test_missing_offline_scales_fail_closed() -> None:
    ref_smis = ["O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"]
    pool = _make_mini_pool(ref_smis, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    pools = {"real_pos": pool, "coc_pos": pool, "real_neg": pool, "coc_neg": pool}

    bad_metas = [
        {},
        {"component_stds": DEFAULT_SCALES["component_stds"], "pos_pair_std": 1.0, "neg_pair_std": 1.0},  # missing final_std
        {"component_stds": DEFAULT_SCALES["component_stds"], "neg_pair_std": 1.0, "final_std": 1.0},  # missing pos_pair_std
        {"component_stds": DEFAULT_SCALES["component_stds"], "pos_pair_std": 1.0, "final_std": 1.0},  # missing neg_pair_std
        {"component_stds": {"real_pos": 0.1}, "pos_pair_std": 1.0, "neg_pair_std": 1.0, "final_std": 1.0},  # missing coc_pos etc.
        {"component_stds": {**DEFAULT_SCALES["component_stds"], "real_pos": 0.0}, "pos_pair_std": 1.0, "neg_pair_std": 1.0, "final_std": 1.0},
        {"component_stds": DEFAULT_SCALES["component_stds"], "pos_pair_std": float("nan"), "neg_pair_std": 1.0, "final_std": 1.0},
        {"component_stds": DEFAULT_SCALES["component_stds"], "pos_pair_std": True, "neg_pair_std": 1.0, "final_std": 1.0},
    ]
    for bm in bad_metas:
        idx = PS.ReferenceIndex({"meta": bm, **pools})
        with pytest.raises(ValueError):
            PS.validate_index_scales(idx)
        with pytest.raises(ValueError):
            PS.score_molecules_with_index(
                index=idx, scans=[], q_dreams_emb=None, q_ms2ds_emb=None,
                mol_shortlist_rows={}, keys_arr=np.array([], dtype=object),
                fks_arr=np.array([], dtype=np.uint64), smiles_by_row={},
                hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=0,
            )


def test_end_to_end_scoring_masking_blind_and_variance_lock(tmp_path: Path) -> None:
    ref_smis = [
        "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",          # Kaempferol (1-step from Quercetin)
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",          # Isorhamnetin (1-step from Quercetin)
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",       # Quercetin itself (MUST be excluded!)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                       # Caffeine (unrelated)
    ]
    r_emb_f = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.95, 0.31, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    pool_dict = _make_mini_pool(ref_smis, r_emb_f, ref_pos=[10, 11, 12, 13])
    idx = PS.ReferenceIndex({
        "meta": DEFAULT_SCALES,
        "real_pos": pool_dict,
        "coc_pos": pool_dict,
        "real_neg": pool_dict,
        "coc_neg": pool_dict,
    })

    cand_smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",       # Quercetin C15H10O7
        "O=C(O)c1cc(O)cc(O)c1-c1ccc(O)c(O)c1C=O",           # Different C15H10O7 isomer
        "O=C1CC(=O)c2c(O)cc(O)cc2C1=Cc1ccc(O)cc1",          # Another distant isomer
    ]
    c_chems = CHM.compute_stereo_free_chem(cand_smis)
    keys_arr = np.array([c.ik14 for c in c_chems], dtype=object)
    fks_arr = np.array([12345, 12345, 12345], dtype=np.uint64)
    smiles_by_row = {i: s for i, s in enumerate(cand_smis)}

    # 1. Empty scans -> exact P3 blind 0.0!
    pot_b, cov_b, _ = PS.score_molecules_with_index(
        index=idx, scans=[], q_dreams_emb=None, q_ms2ds_emb=None,
        mol_shortlist_rows={"m1": np.array([0, 1, 2])}, keys_arr=keys_arr, fks_arr=fks_arr,
        smiles_by_row=smiles_by_row, hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=3,
    )
    assert np.all(pot_b == 0.0) and not cov_b.any()

    # 2. Multi-scan pos + neg -> Quercetin ranks #1 via Kaempferol + Isorhamnetin (even with self masked!)
    q_mass = c_chems[0].exact_mass
    scans = [
        {"molecule_id": "m1", "polarity": 1, "precursor_mz": q_mass + 1.007276, "neutral_mass": q_mass, "mz": np.array([153.0]), "it": np.array([1.0])},
        {"molecule_id": "m1", "polarity": 1, "precursor_mz": q_mass + 1.007276, "neutral_mass": q_mass, "mz": np.array([153.0]), "it": np.array([1.0])},
        {"molecule_id": "m1", "polarity": -1, "precursor_mz": q_mass - 1.007276, "neutral_mass": q_mass, "mz": np.array([151.0]), "it": np.array([1.0])},
    ]
    q_d = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0.9, 0.4, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    q_d /= np.linalg.norm(q_d, axis=1, keepdims=True)
    q_m = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)

    pot, cov, info = PS.score_molecules_with_index(
        index=idx, scans=scans, q_dreams_emb=q_d, q_ms2ds_emb=q_m,
        mol_shortlist_rows={"m1": np.array([0, 1, 2])}, keys_arr=keys_arr, fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol={"m1": {12}},
        hidden_keys_by_mol={"m1": frozenset({c_chems[0].ik14})},
        n_total_rows=3,
    )
    assert cov.all() and info["n_covered_mols"] == 1
    assert abs(float(pot.mean())) < 1e-12
    assert pot[0] > pot[1] and pot[0] > pot[2]

    # 3. Exact variance lock (stdR == 1.0, 0% prior shrinkage)
    sp_base = np.array([0.4, 0.6, -0.2], dtype=np.float64)
    sp_new, bstats = variance_locked_blend(sp_base, pot, np.zeros(3, dtype=np.int64), 0.20, mode="raw", covered=cov)
    assert bstats["max_abs_std_ratio_err"] < 1e-10
    assert abs(float(np.std(sp_new)) - float(np.std(sp_base))) < 1e-12
    assert abs(float(np.mean(sp_new)) - float(np.mean(sp_base))) < 1e-12

    # 4. Default-OFF call returns exact unchanged copy
    score_orig = np.array([1.2, 1.4, 0.5], dtype=np.float64)
    score_off, info_off, dt_off = PS.apply_mode_dreams_ana(
        opts={"dreams_ana_weight": 0.0, "dreams_ana_config": None},
        mode_reference=SimpleNamespace(), mode_hide=None,
        score=score_orig, prior=np.zeros(3), mol=np.zeros(3, dtype=np.int64),
        rows=np.arange(3), keys=keys_arr, col={"formula_key": fks_arr},
        short=np.arange(3, dtype=np.int64), molecules=["m1"], n_mol=1,
        candidates=tmp_path / "c.parquet", spectra=tmp_path / "s.parquet",
    )
    assert info_off["active"] is False and dt_off == 0.0
    assert np.array_equal(score_orig, score_off)


def test_zero_batch_size_dependence_and_pair_scaling() -> None:
    ref_smis = [
        "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",          # Kaempferol
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",          # Isorhamnetin
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                       # Caffeine
        "CC(=O)Oc1ccccc1C(=O)O",                            # Aspirin
    ]
    r_emb = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0.8, 0.6, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=np.float32)
    pool = _make_mini_pool(ref_smis, r_emb)
    idx = PS.ReferenceIndex({
        "meta": DEFAULT_SCALES,
        "real_pos": pool,
        "coc_pos": pool,
        "real_neg": pool,
        "coc_neg": pool,
    })

    cand_m1 = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "O=C(O)c1cc(O)cc(O)c1-c1ccc(O)c(O)c1C=O",
        "O=C1CC(=O)c2c(O)cc(O)cc2C1=Cc1ccc(O)cc1",
    ]
    cand_m2 = [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2CC",
        "CCn1cnc2c1c(=O)n(C)c(=O)n2C",
    ]
    cand_m3 = [
        "CC(=O)Oc1ccccc1C(=O)OC",
        "COC(=O)c1ccccc1OC(=O)C",
    ]
    all_smis = cand_m1 + cand_m2 + cand_m3
    chems = CHM.compute_stereo_free_chem(all_smis)
    keys_all = np.array([c.ik14 for c in chems], dtype=object)
    fks_all = np.array([101, 101, 101, 202, 202, 303, 303], dtype=np.uint64)
    smi_by_row = {i: s for i, s in enumerate(all_smis)}

    m1_mass = chems[0].exact_mass
    m2_mass = chems[3].exact_mass
    m3_mass = chems[5].exact_mass

    # Score m1 ALONE (1-molecule batch, pos + neg)
    scans_1 = [
        {"molecule_id": "m1", "polarity": 1, "precursor_mz": m1_mass + 1.007276, "neutral_mass": m1_mass, "mz": np.array([153.0]), "it": np.array([1.0])},
        {"molecule_id": "m1", "polarity": -1, "precursor_mz": m1_mass - 1.007276, "neutral_mass": m1_mass, "mz": np.array([151.0]), "it": np.array([1.0])},
    ]
    qd_1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    qm_1 = np.array([[0.8, 0.6, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    pot_1, cov_1, _ = PS.score_molecules_with_index(
        index=idx, scans=scans_1, q_dreams_emb=qd_1, q_ms2ds_emb=qm_1,
        mol_shortlist_rows={"m1": np.array([0, 1, 2], dtype=np.int64)},
        keys_arr=keys_all[:3], fks_arr=fks_all[:3],
        smiles_by_row={i: smi_by_row[i] for i in range(3)},
        hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=3,
    )

    # Score m1 INSIDE a 3-molecule batch (m1 dual, m2 pos-only, m3 neg-only)
    scans_3 = scans_1 + [
        {"molecule_id": "m2", "polarity": 1, "precursor_mz": m2_mass + 1.007276, "neutral_mass": m2_mass, "mz": np.array([120.0]), "it": np.array([1.0])},
        {"molecule_id": "m3", "polarity": -1, "precursor_mz": m3_mass - 1.007276, "neutral_mass": m3_mass, "mz": np.array([140.0]), "it": np.array([1.0])},
    ]
    qd_3 = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]], dtype=np.float32)
    qm_3 = np.array([[0.8, 0.6, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
    pot_3, cov_3, _ = PS.score_molecules_with_index(
        index=idx, scans=scans_3, q_dreams_emb=qd_3, q_ms2ds_emb=qm_3,
        mol_shortlist_rows={
            "m1": np.array([0, 1, 2], dtype=np.int64),
            "m2": np.array([3, 4], dtype=np.int64),
            "m3": np.array([5, 6], dtype=np.int64),
        },
        keys_arr=keys_all, fks_arr=fks_all, smiles_by_row=smi_by_row,
        hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=7,
    )
    assert np.array_equal(cov_1, cov_3[:3])
    assert np.max(np.abs(pot_1 - pot_3[:3])) < 1e-14  # ZERO batch-size dependence!

    # Verify pos-only molecule does NOT get shrunk by (1 - dual_neg_weight) = 0.85!
    pot_pos_w0, _, _ = PS.score_molecules_with_index(
        index=idx, scans=[scans_1[0]], q_dreams_emb=qd_1, q_ms2ds_emb=None,
        mol_shortlist_rows={"m1": np.array([0, 1, 2], dtype=np.int64)},
        keys_arr=keys_all[:3], fks_arr=fks_all[:3],
        smiles_by_row={i: smi_by_row[i] for i in range(3)},
        hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=3,
        dual_neg_weight=0.0,
    )
    pot_pos_w15, _, _ = PS.score_molecules_with_index(
        index=idx, scans=[scans_1[0]], q_dreams_emb=qd_1, q_ms2ds_emb=None,
        mol_shortlist_rows={"m1": np.array([0, 1, 2], dtype=np.int64)},
        keys_arr=keys_all[:3], fks_arr=fks_all[:3],
        smiles_by_row={i: smi_by_row[i] for i in range(3)},
        hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=3,
        dual_neg_weight=0.15,
    )
    assert np.max(np.abs(pot_pos_w0 - pot_pos_w15)) < 1e-14

    # Verify pos_pair_std rescales positive pair BEFORE final_std division
    idx_2x = PS.ReferenceIndex({
        "meta": {**DEFAULT_SCALES, "pos_pair_std": 2.0 * DEFAULT_SCALES["pos_pair_std"]},
        "real_pos": pool, "coc_pos": pool, "real_neg": pool, "coc_neg": pool,
    })
    pot_pos_2x, _, _ = PS.score_molecules_with_index(
        index=idx_2x, scans=[scans_1[0]], q_dreams_emb=qd_1, q_ms2ds_emb=None,
        mol_shortlist_rows={"m1": np.array([0, 1, 2], dtype=np.int64)},
        keys_arr=keys_all[:3], fks_arr=fks_all[:3],
        smiles_by_row={i: smi_by_row[i] for i in range(3)},
        hidden_pos_by_mol={}, hidden_keys_by_mol={}, n_total_rows=3,
    )
    assert np.max(np.abs(pot_pos_2x - 0.5 * pot_pos_w15)) < 1e-14


def test_apply_mode_dreams_ana_on_mode_integer_short_smiles_loader_and_nan(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # 1. Save tiny real DreaMS + MS2DS2 checkpoints (weights_only=True compatible!)
    tiny_d_args = {
        "d_fourier": 12, "d_peak": 4, "d_mz_token": 0, "n_layers": 1, "n_heads": 2,
        "ff_fourier_depth": 1, "ff_fourier_d": 8, "ff_peak_depth": 1,
        "dropout": 0.0, "att_dropout": 0.0, "ff_dropout": 0.0, "residual_dropout": 0.0,
        "no_ffs_bias": False, "no_transformer_bias": True, "pre_norm": True, "scnorm": False,
        "attn_mech": "dot-product", "charge_feature": False, "graphormer_mz_diffs": True,
        "graphormer_parametrized": False, "vanilla_transformer": False,
        "max_mz": 1000.0, "prec_intens": 1.1, "max_tbxic_stdev": 1e-4, "attention_mask_mode": "legacy_query",
    }
    d_model = MDL.DreamsEmbeddingModel(tiny_d_args).eval()
    d_ckpt = tmp_path / "dreams_tiny.ckpt"
    torch.save({"hyper_parameters": {"args": tiny_d_args}, "state_dict": d_model.state_dict()}, d_ckpt)

    ms_settings = {
        "min_mz": 10.0, "max_mz": 510.0, "mz_bin_width": 10.0, "intensity_scaling": 0.5,
        "base_dims": [16], "embedding_dim": 16, "activation_function": "relu",
        "additional_metadata": [
            ["CategoricalToBinary", {"metadata_field": "ionmode"}],
            ["StandardScaler", {"metadata_field": "precursor_mz", "mean": 300.0, "standard_deviation": 100.0}],
        ],
    }
    m_model = MDL.MS2DS2Encoder(ms_settings).eval()
    m_ckpt = tmp_path / "ms2ds_tiny.pt"
    m_set = tmp_path / "ms2ds_settings.json"
    torch.save({"state_dict": m_model.state_dict()}, m_ckpt)
    m_set.write_text(json.dumps(ms_settings), encoding="utf-8")

    # 2. Write spectra.parquet for m1 (pos+neg) and m2 (empty/no scans -> uncovered!)
    cand_smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",       # row 0 (m1, shortlisted)
        "CCC",                                              # row 1 (m1, NOT shortlisted)
        "O=C(O)c1cc(O)cc(O)c1-c1ccc(O)c(O)c1C=O",           # row 2 (m1, shortlisted, NaN prior!)
        "CCCC",                                             # row 3 (m1, NOT shortlisted)
        "O=C1CC(=O)c2c(O)cc(O)cc2C1=Cc1ccc(O)cc1",          # row 4 (m1, shortlisted)
        "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12",         # row 5 (m1, shortlisted, NaN score -> stays NaN!)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                       # row 6 (m2, shortlisted, NO scans -> uncovered NaN score!)
    ]
    c_chems = CHM.compute_stereo_free_chem(cand_smis)
    q_mass = c_chems[0].exact_mass
    spec_tbl = pa.table({
        "molecule_id": ["m1", "m1"],
        "adduct": ["[M+H]+", "[M-H]-"],
        "precursor_mz": [q_mass + 1.007276, q_mass - 1.007276],
        "ms2_mzs": [[153.02, 229.05], [151.00, 179.00]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.7]],
    })
    spec_path = tmp_path / "spectra.parquet"
    pq.write_table(spec_tbl, spec_path)

    # Embed the query spectra to craft aligned reference embeddings in the mini index
    q_d_emb = MDL.embed_dreams_spectra(d_model, [(np.array([153.02, 229.05]), np.array([1.0, 0.5]), q_mass + 1.007276)], torch.device("cpu"))
    q_m_emb = MDL.embed_ms2ds_spectra(m_model, ms_settings, [(np.array([151.00, 179.00]), np.array([1.0, 0.7]), q_mass - 1.007276, -1)], torch.device("cpu"))

    ref_smis = [
        "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",          # Kaempferol (1-step from Quercetin)
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",          # Isorhamnetin (1-step from Quercetin)
    ]
    d_refs = np.vstack([q_d_emb[0], q_d_emb[0] * 0.9 + 0.1])
    m_refs = np.vstack([q_m_emb[0], q_m_emb[0] * 0.9 + 0.1])
    idx_path = tmp_path / "mini_index.npz"
    _save_index_npz(
        idx_path,
        DEFAULT_SCALES,
        {
            "real_pos": _make_mini_pool(ref_smis, d_refs, ref_pos=[0, 1]),
            "coc_pos": _make_mini_pool(ref_smis, d_refs),
            "real_neg": _make_mini_pool(ref_smis, m_refs, ref_pos=[2, 3]),
            "coc_neg": _make_mini_pool(ref_smis, m_refs),
        },
    )

    cfg_path = tmp_path / "dreams_ana_v2.json"
    cfg_path.write_text(json.dumps({
        "index": idx_path.name,
        "dreams_ckpt": d_ckpt.name,
        "ms2ds_ckpt": m_ckpt.name,
        "ms2ds_settings": m_set.name,
    }), encoding="utf-8")

    # 3. Real candidates.parquet + smiles_loader with exact smiles_of(path, rows) signature!
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    cand_pq = cand_dir / "candidates.parquet"
    # Shuffle source row ids (`rows = [100, 101, 102, 103, 104, 105, 106]`) to test `rows[sl_idx]` mapping!
    pq.write_table(pa.table({"smiles": ["X"] * 100 + cand_smis}), cand_pq)

    loader_calls: list[tuple[Path, np.ndarray]] = []

    def _real_sig_smiles_loader(path: Path, row_ids: np.ndarray) -> np.ndarray:
        assert path.is_file(), f"expected parquet file path, got {path}"
        assert np.all(row_ids[:-1] <= row_ids[1:]), "smiles_of requires sorted row indices!"
        loader_calls.append((path, row_ids.copy()))
        tbl = pq.read_table(path, columns=["smiles"]).column("smiles").to_pylist()
        return np.array([tbl[int(r)] for r in row_ids], dtype=object)

    # Integer shortlist array (NOT boolean mask!)
    short_int = np.array([0, 2, 4, 5, 6], dtype=np.int64)
    rows_arr = np.arange(100, 107, dtype=np.int64)
    mol_arr = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int64)
    keys_pa = pa.array([c.ik14 for c in c_chems])
    fks_arr = np.array([999, 999, 999, 999, 999, 999, 888], dtype=np.uint64)
    score_in = np.array([1.0, -5.0, 1.4, -7.0, 0.6, np.nan, np.nan], dtype=np.float64)
    prior_in = np.array([0.2, 0.1, np.nan, 0.3, 0.1, 0.2, np.nan], dtype=np.float64)

    cache: dict = {}
    score_out, info, dt = PS.apply_mode_dreams_ana(
        opts={"dreams_ana_weight": 0.20, "dreams_ana_config": str(cfg_path)},
        mode_reference=SimpleNamespace(),
        mode_hide=None,
        score=score_in,
        prior=prior_in,
        mol=mol_arr,
        rows=rows_arr,
        keys=keys_pa,
        col={"formula_key": fks_arr},
        short=short_int,
        molecules=["m1", "m2"],
        n_mol=2,
        candidates=cand_dir,
        spectra=spec_path,
        smiles_loader=_real_sig_smiles_loader,
        cache=cache,
        log=lambda _: None,
    )

    assert info["active"] is True and info["n_covered_mols"] == 1 and dt >= 0.0
    assert len(loader_calls) == 1
    assert loader_calls[0][0] == cand_pq
    assert np.array_equal(loader_calls[0][1], np.array([100, 102, 104, 105, 106], dtype=np.int64))

    # Non-shortlisted rows [1, 3] are bit-exact unchanged!
    assert score_out[1] == score_in[1] and score_out[3] == score_in[3]
    # Finite shortlisted rows [0, 2, 4] (including row 2 with NaN prior!) were blended cleanly with finite outputs!
    assert np.all(np.isfinite(score_out[[0, 2, 4]]))
    assert not np.array_equal(score_out[[0, 2, 4]], score_in[[0, 2, 4]])
    # Row 5 (NaN score in covered mol) and Row 6 (NaN score in uncovered mol) MUST remain NaN (NEVER clobbered to 0.0!)
    assert np.isnan(score_out[5])
    assert np.isnan(score_out[6])
    # Exact variance lock telemetry
    assert info["blend_stats"]["max_abs_std_ratio_err"] < 1e-12
    assert info["blend_stats"]["molecules_blended"] == 1

    # Also verify direct .parquet `candidates` path AND `col['smiles']` guard (loader NOT called when smiles in col)
    loader_calls.clear()
    score_out_direct, _, _ = PS.apply_mode_dreams_ana(
        opts={"dreams_ana_weight": 0.20, "dreams_ana_config": str(cfg_path)},
        mode_reference=SimpleNamespace(), mode_hide=None,
        score=score_in, prior=prior_in, mol=mol_arr, rows=rows_arr,
        keys=keys_pa, col={"formula_key": fks_arr}, short=short_int,
        molecules=["m1", "m2"], n_mol=2, candidates=cand_pq, spectra=spec_path,
        smiles_loader=_real_sig_smiles_loader, cache={}, log=lambda _: None,
    )
    assert len(loader_calls) == 1 and loader_calls[0][0] == cand_pq
    np.testing.assert_allclose(score_out_direct[[0, 2, 4]], score_out[[0, 2, 4]], rtol=0, atol=1e-14)

    loader_calls.clear()
    score_out_col, _, _ = PS.apply_mode_dreams_ana(
        opts={"dreams_ana_weight": 0.20, "dreams_ana_config": str(cfg_path)},
        mode_reference=SimpleNamespace(), mode_hide=None,
        score=score_in, prior=prior_in, mol=mol_arr, rows=rows_arr,
        keys=keys_pa, col={"formula_key": fks_arr, "smiles": np.array(cand_smis, dtype=object)},
        short=short_int, molecules=["m1", "m2"], n_mol=2, candidates=cand_dir, spectra=spec_path,
        smiles_loader=_real_sig_smiles_loader, cache={}, log=lambda _: None,
    )
    assert len(loader_calls) == 0  # Guarded when col already has 'smiles'!
    np.testing.assert_allclose(score_out_col[[0, 2, 4]], score_out[[0, 2, 4]], rtol=0, atol=1e-14)


def test_variance_lock_degenerate_and_two_row_shortlist() -> None:
    # 1. Normal 2-row shortlists -> exact stdR == 1.0 to machine precision (< 1e-12)
    sp_norm = np.array([2.0, 2.001, -0.5, 0.5], dtype=np.float64)
    pot = np.array([-0.4, 0.4, 1.0, -1.0], dtype=np.float64)
    mol = np.array([0, 0, 1, 1], dtype=np.int64)
    cov = np.array([True, True, True, True], dtype=bool)
    sp_new, st = PS.variance_lock_blend_exact(sp_norm, pot, mol, 0.20, covered=cov)
    assert st["max_abs_std_ratio_err"] < 1e-12
    assert st["molecules_blended"] == 2
    assert st["molecules_reverted_degenerate"] == 0

    # 2. Large-offset 2-row shortlist (half-ULP at 1e6 is ~1.16e-7) -> never crashes, stays strictly bounded
    sp_big = np.array([1e6, 1e6 + 1e-3, -0.5, 0.5], dtype=np.float64)
    sp_big_new, st_big = PS.variance_lock_blend_exact(sp_big, pot, mol, 0.20, covered=cov)
    assert np.all(np.isfinite(sp_big_new))
    assert st_big["max_abs_std_ratio_err"] < 1e-6
    assert st_big["molecules_blended"] == 2

    # 3. Extreme IEEE-754 degenerate molecule (mean=1e15, std=5e-6) -> never crashes, reverts safely with stdR==1.0!
    sp_deg = np.array([1e15, 1e15 + 1e-5], dtype=np.float64)
    pot_deg = np.array([1.0, -1.0], dtype=np.float64)
    sp_deg_new, st_deg = PS.variance_lock_blend_exact(sp_deg, pot_deg, np.array([0, 0]), 0.20, covered=np.array([True, True]))
    assert np.all(np.isfinite(sp_deg_new))
    assert st_deg["max_abs_std_ratio_err"] <= 1e-6


def test_kaggle_path_resolution_and_notebook_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate Kaggle: config copied to /tmp/dreams_ana/, while index & ckpts sit under /kaggle/input/my-ds/
    kaggle_in = tmp_path / "kaggle_input"
    ds_dir = kaggle_in / "dreams-ana-v2-assets"
    ds_dir.mkdir(parents=True)
    idx_file = ds_dir / "dreams_ana_v2_index.npz"
    d_ckpt = ds_dir / "dreams_fp16.pt"
    idx_file.write_bytes(b"idx")
    d_ckpt.write_bytes(b"ckpt")

    tmp_da = tmp_path / "tmp_dreams_ana"
    tmp_da.mkdir()
    cfg_file = tmp_da / "dreams_ana_v2.json"
    cfg_file.write_text(json.dumps({
        "index": "dreams_ana_v2_index.npz",
        "dreams_ckpt": "$INPUTS/w18b_c2a_dreams_ana_v2/dreams_fp16.pt",
    }), encoding="utf-8")

    monkeypatch.setattr(PS, "DEFAULT_SEARCH_ROOTS", (tmp_da, kaggle_in))
    assert PS.resolve_dreams_asset("dreams_ana_v2_index.npz", tmp_da, allow_dir=True) == idx_file
    assert PS.resolve_dreams_asset("$INPUTS/w18b_c2a_dreams_ana_v2/dreams_fp16.pt", tmp_da) == d_ckpt

    with pytest.raises(FileNotFoundError):
        PS.resolve_dreams_asset("does_not_exist.npz", tmp_da)

    # Ambiguous file in two Kaggle input datasets must fail closed
    ds_dup = kaggle_in / "dup-ds"
    ds_dup.mkdir()
    (ds_dup / "dreams_fp16.pt").write_bytes(b"dup")
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        PS.resolve_dreams_asset("dreams_fp16.pt", tmp_da)
    (ds_dup / "dreams_fp16.pt").unlink()

    # Test notebook.stage_dreams_ana_assets copies referenced assets cleanly
    staged_dst = tmp_path / "staged"

    def _fake_find(name: str) -> list[Path]:
        return sorted(kaggle_in.rglob(name))

    def _fake_copy(src: Path, tag: str) -> Path:
        d = staged_dst / tag
        d.mkdir(parents=True, exist_ok=True)
        out = d / src.name
        out.write_bytes(src.read_bytes())
        return out

    staged = NB.stage_dreams_ana_assets(cfg_file, find_fn=_fake_find, copy_fn=_fake_copy)
    assert [p.name for p in staged] == ["dreams_ana_v2_index.npz", "dreams_fp16.pt"]
    assert all(p.is_file() for p in staged)


def test_safe_loader_rejects_unsafe_pickle(tmp_path: Path) -> None:
    import pickle

    class _BadObj:
        def __reduce__(self):
            import os
            return (os.system, ("echo bad",))

    bad_path = tmp_path / "evil.pt"
    bad_path.write_bytes(pickle.dumps(_BadObj()))
    with pytest.raises(Exception):
        MDL.read_dreams_ckpt_safe(bad_path)
    with pytest.raises(Exception):
        MDL.load_ms2ds_model(bad_path, tmp_path / "missing.json", device=SimpleNamespace(type="cpu"))


def test_offline_scales_embedded_and_config_fallback_and_bytes_meta(tmp_path: Path) -> None:
    ref_smis = ["O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"]
    pool = _make_mini_pool(ref_smis, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    pools = {"real_pos": pool, "coc_pos": pool, "real_neg": pool, "coc_neg": pool}

    # 1. Embedded scales in bytes-encoded meta_json load cleanly with allow_pickle=False
    idx_bytes_path = tmp_path / "bytes_meta.npz"
    payload = {"meta_json": np.array([json.dumps(DEFAULT_SCALES).encode("utf-8")])}
    for pname, pdict in pools.items():
        for k, v in pdict.items():
            payload[f"{pname}__{k}"] = v
    np.savez(idx_bytes_path, **payload)
    idx_loaded = PS.ReferenceIndex.load(idx_bytes_path)
    cs, ps, ns, fs = PS.validate_index_scales(idx_loaded)
    assert cs == DEFAULT_SCALES["component_stds"] and (ps, ns, fs) == (0.90, 0.85, 0.95)

    # 2. Empty index.meta falls back cleanly to config.json offline_scales when provided
    idx_empty_meta = PS.ReferenceIndex({"meta": {}, **pools})
    with pytest.raises(ValueError):
        PS.validate_index_scales(idx_empty_meta)
    cs2, ps2, ns2, fs2 = PS.validate_index_scales(idx_empty_meta, fallback_scales=DEFAULT_SCALES)
    assert cs2 == DEFAULT_SCALES["component_stds"] and (ps2, ns2, fs2) == (0.90, 0.85, 0.95)

    # 3. index.meta takes precedence over fallback_scales, AND invalid index.meta still fails closed!
    override_meta = {**DEFAULT_SCALES, "final_std": 2.0}
    _, _, _, fs3 = PS.validate_index_scales(PS.ReferenceIndex({"meta": override_meta, **pools}), fallback_scales=DEFAULT_SCALES)
    assert fs3 == 2.0
    corrupt_meta = {**DEFAULT_SCALES, "pos_pair_std": float("nan")}
    with pytest.raises(ValueError):
        PS.validate_index_scales(PS.ReferenceIndex({"meta": corrupt_meta, **pools}), fallback_scales=DEFAULT_SCALES)

    # 4. Query-batched topk_search matches single-shot topk_search bit-for-bit
    rng = np.random.default_rng(7)
    r_emb = rng.normal(size=(12, 8)).astype(np.float32)
    q_emb = rng.normal(size=(5, 8)).astype(np.float32)
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    smis12 = ["CCO", "CCC", "CCCC", "CCCO", "CC(=O)O", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "CC(C)O", "CC(C)C", "CCOCC"]
    big_pool = _make_mini_pool(smis12, r_emb)
    idx_q = PS.ReferenceIndex({"meta": DEFAULT_SCALES, "real_pos": big_pool})
    qm = np.full(5, 80.0, dtype=np.float32)
    i_all, s_all = idx_q.topk_search("real_pos", q_emb, qm, mass_window_da=200.0, k=4)
    for row_i in range(5):
        i_one, s_one = idx_q.topk_search("real_pos", q_emb[row_i : row_i + 1], qm[row_i : row_i + 1], mass_window_da=200.0, k=4)
        assert np.array_equal(i_all[row_i : row_i + 1], i_one)
        np.testing.assert_allclose(s_all[row_i : row_i + 1], s_one, rtol=0, atol=1e-6)


def test_kaggle_upload_dreams_ana_bundling_and_notebook_staging_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    ku_path = Path(__file__).resolve().parents[1] / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_test_ku_dreams_ana", ku_path)
    assert spec is not None and spec.loader is not None
    ku = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ku)

    # 1. Valid 5-file bundle resolves cleanly via both prod_scorer.bundle_files and kaggle_upload.dreams_ana_bundle_files
    pack = tmp_path / "pack"
    pack.mkdir()
    idx_f = pack / "dreams_ana_v2_index_694k.npz"
    d_f = pack / "embedding_model.ckpt"
    m_f = pack / "ms2deepscore_v4.pt"
    s_f = pack / "ms2ds_v4_settings.json"
    for f in (idx_f, d_f, m_f, s_f):
        f.write_bytes(f.name.encode("utf-8"))
    cfg_f = pack / "dreams_ana_v2_config.json"
    cfg_f.write_text(json.dumps({
        "index": idx_f.name,
        "dreams_ckpt": d_f.name,
        "ms2ds_ckpt": m_f.name,
        "ms2ds_settings": s_f.name,
        "offline_scales": DEFAULT_SCALES,
    }), encoding="utf-8")

    p_files = PS.bundle_files(cfg_f)
    assert [p.name for p in p_files] == [
        "dreams_ana_v2_config.json",
        "dreams_ana_v2_index_694k.npz",
        "embedding_model.ckpt",
        "ms2deepscore_v4.pt",
        "ms2ds_v4_settings.json",
    ]
    pcfg = CFG.PipelineConfig(dreams_ana_config=str(cfg_f), dreams_ana_weight=0.20)
    ku_specs = ku.dreams_ana_bundle_files(pcfg)
    assert ku_specs == [f"{f}:{f.name}" for f in (cfg_f, idx_f, d_f, m_f, s_f)]
    assert ku.dreams_ana_bundle_files(CFG.PipelineConfig()) == []

    # 2. Refuses missing asset, directory index, and disallowed NIST/CASMI filenames
    dir_idx = pack / "dir_index"
    dir_idx.mkdir()
    bad_dir_cfg = pack / "bad_dir.json"
    bad_dir_cfg.write_text(json.dumps({"index": str(dir_idx)}), encoding="utf-8")
    with pytest.raises(SystemExit):
        ku.dreams_ana_bundle_files(CFG.PipelineConfig(dreams_ana_config=str(bad_dir_cfg)))

    nist_f = pack / "nist23_index.npz"
    nist_f.write_bytes(b"bad")
    bad_nist_cfg = pack / "bad_nist.json"
    bad_nist_cfg.write_text(json.dumps({"index": nist_f.name}), encoding="utf-8")
    with pytest.raises(SystemExit, match="disallowed"):
        ku.dreams_ana_bundle_files(CFG.PipelineConfig(dreams_ana_config=str(bad_nist_cfg)))
    with pytest.raises(ValueError, match="disallowed"):
        PS.bundle_files(bad_nist_cfg)

    casmi_f = pack / "casmi2022_index.npz"
    casmi_f.write_bytes(b"bad")
    bad_casmi_cfg = pack / "bad_casmi.json"
    bad_casmi_cfg.write_text(json.dumps({"index": casmi_f.name}), encoding="utf-8")
    with pytest.raises(SystemExit, match="disallowed"):
        ku.dreams_ana_bundle_files(CFG.PipelineConfig(dreams_ana_config=str(bad_casmi_cfg)))

    # 3. notebook.stage_dreams_ana_assets fails fast when a referenced asset is missing or duplicated
    tmp_da = tmp_path / "tmp_da"
    tmp_da.mkdir()
    missing_cfg = tmp_da / "cfg_miss.json"
    missing_cfg.write_text(json.dumps({"index": "missing_694k.npz"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="expected exactly one"):
        NB.stage_dreams_ana_assets(missing_cfg, find_fn=lambda _: [], copy_fn=lambda src, tag: src)
    with pytest.raises(SystemExit, match="expected exactly one"):
        NB.stage_dreams_ana_assets(missing_cfg, find_fn=lambda _: [idx_f, d_f], copy_fn=lambda src, tag: src)
