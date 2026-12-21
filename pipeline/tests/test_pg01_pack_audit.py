"""Unit, integrity, and zero-leakage tests for PG-01 pack shortcut audit & Tanimoto hard negatives."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from pipeline.flare import _dreams as flare_dreams
from pipeline.flare import model as flare_model
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import dreams_layers as ranker_dreams
from pipeline.paths import INPUTS, OUT, ROOT
from pipeline.results.pregate_pg01_pack_audit.build_hard_negatives_v2 import (
    CAP_CHO,
    CAP_OTHER,
    build_tanimoto_v2_csr,
    stratify_query_negatives,
    tanimoto_uint64_row_vs_mat,
)
from pipeline.results.pregate_pg01_pack_audit.sim_augment import (
    RealSpectrumTemplate,
    SimAugmentConfig,
    augment_sim_batch_from_templates,
    augment_sim_with_real_template,
    extract_real_template,
    extract_spectrum_features,
)

pytestmark = pytest.mark.slow

AUDIT_DIR = ROOT / "pipeline" / "results" / "pregate_pg01_pack_audit"


def _resolve_v2_npz() -> Path | None:
    for base in (OUT, INPUTS):
        cand = base / "w13_unified_timstof_pack" / "formula_hard_negatives_tanimoto_v2_csr.npz"
        if cand.is_file():
            return cand
    return None


def _sample_template(n_peaks: int = 24, prec_ratio: float = 0.0, ce_ev: float = 40.0, stepped: bool = False) -> RealSpectrumTemplate:
    s = np.geomspace(0.002, 1.0, n_peaks, dtype=np.float32)
    s[-1] = 1.0
    return RealSpectrumTemplate(sorted_inten=s, prec_ratio=prec_ratio, ce_ev=ce_ev, is_stepped_ce=stepped)


# ============================================================================== Unit tests (always run)


def test_attention_mask_mode_contract() -> None:
    """Confirm valid mode is 'key' (not 'key_padding') while default stays 'legacy_query'."""
    assert flare_model.DEFAULT_DREAMS_ARGS["attention_mask_mode"] == "legacy_query"
    assert flare_dreams.ATTENTION_MASK_MODES == ("legacy_query", "key")
    assert ranker_dreams.ATTENTION_MASK_MODES == ("legacy_query", "key")
    assert flare_dreams._validate_attention_mask_mode("key") == "key"
    with pytest.raises(ValueError, match="unknown attention_mask_mode"):
        flare_dreams._validate_attention_mask_mode("key_padding")


def test_sim_augment_deterministic_normalized_sorted_and_safe() -> None:
    cfg = SimAugmentConfig()
    tpl = _sample_template(n_peaks=30, prec_ratio=0.25, ce_ev=20.0, stepped=False)
    mz = np.linspace(60.0, 350.0, 100, dtype=np.float32)
    inten = np.geomspace(1e-5, 1.0, 100, dtype=np.float32)

    m1, i1, c1, s1 = augment_sim_with_real_template(mz, inten, 351.15, 40.0, True, tpl, np.random.default_rng(123), cfg)
    m2, i2, c2, s2 = augment_sim_with_real_template(mz, inten, 351.15, 40.0, True, tpl, np.random.default_rng(123), cfg)
    assert np.array_equal(m1, m2)
    assert np.array_equal(i1, i2)
    assert c1 == c2 == 20.0 and s1 == s2 is False

    assert len(m1) == 30
    assert np.all(np.diff(m1) >= 0.0)
    assert np.isclose(float(i1.max()), 1.0, atol=1e-5)
    assert float(i1.min()) >= cfg.hard_floor - 1e-6

    # Empty / NaN / non-positive safety
    me, ie, ce, se = augment_sim_with_real_template(
        [float("nan"), -1.0, 100.0], [1.0, 1.0, 0.0], 200.0, 40.0, True, tpl, np.random.default_rng(7), cfg
    )
    assert len(me) == 0 and len(ie) == 0 and ce == -1.0 and se is False


def test_sim_augment_preserves_fragment_rank_order() -> None:
    """With zero jitter and a no-precursor template, relative intensity order of fragments is preserved."""
    tpl = _sample_template(n_peaks=5, prec_ratio=0.0, ce_ev=30.0, stepped=False)
    cfg = SimAugmentConfig(
        interior_log_jitter_std=0.0,
        min_peak_upward_jitter_std=0.0,
        mz_jitter_ppm=0.0,
    )
    mz = np.array([100.0, 150.0, 200.0, 250.0, 300.0], dtype=np.float32)
    inten = np.array([0.05, 1.0, 0.20, 0.60, 0.10], dtype=np.float32)
    m_out, i_out, c_out, s_out = augment_sim_with_real_template(
        mz, inten, 400.0, 40.0, True, tpl, np.random.default_rng(1), cfg
    )
    assert np.array_equal(m_out, mz)
    assert np.array_equal(np.argsort(i_out), np.argsort(inten))
    assert c_out == 30.0 and s_out is False


def test_extract_real_template_and_batch_feature_extractor() -> None:
    cfg = SimAugmentConfig()
    cfg2 = SimAugmentConfig.from_dict(cfg.to_dict())
    assert cfg2 == cfg

    tpl = extract_real_template(
        [100.0, 200.0, 300.0], [10.0, 50.0, 100.0], precursor_mz=300.0, ce_ev=40.0, is_stepped_ce=True, cfg=cfg
    )
    assert len(tpl.sorted_inten) == 3
    assert np.isclose(tpl.prec_ratio, 1.0, atol=1e-5)
    assert tpl.ce_ev == 40.0 and tpl.is_stepped_ce is True

    mzs = [np.array([100.0, 200.0, 300.0], dtype=np.float32)] * 3
    intens = [np.array([0.01, 0.5, 1.0], dtype=np.float32)] * 3
    aug_m, aug_i, aug_c, aug_s = augment_sim_batch_from_templates(
        mzs, intens, [300.0, 300.0, 300.0], [40.0, 40.0, 40.0], [True, True, True], [tpl, tpl, tpl], seed=99, cfg=cfg
    )
    X, names = extract_spectrum_features(
        aug_m, aug_i, [300.0, 300.0, 300.0], aug_c, aug_s, ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"], include_adduct=True
    )
    assert X.shape == (3, len(names))
    assert np.all(np.isfinite(X))


def test_tanimoto_uint64_matches_naive_bitwise() -> None:
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=(12, 4096), dtype=np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="big")
    m64 = packed.view(np.uint64)
    pcs = np.bitwise_count(m64).sum(axis=1, dtype=np.int32)

    got = tanimoto_uint64_row_vs_mat(m64[0], int(pcs[0]), m64, pcs)
    inter = (bits & bits[0]).sum(axis=1)
    union = (bits | bits[0]).sum(axis=1)
    exp = inter / np.maximum(union, 1)
    assert np.allclose(got, exp, atol=1e-6)


def test_stratify_query_negatives_enforces_50pct_close_and_self_exclusion() -> None:
    rng = np.random.default_rng(7)
    pool = np.arange(100, 160, dtype=np.int32)
    t = np.zeros(len(pool), dtype=np.float32)
    t[0] = 1.0  # self
    t[1:11] = np.linspace(0.46, 0.90, 10)
    t[11:21] = np.linspace(0.31, 0.44, 10)
    t[21:58] = np.linspace(0.05, 0.29, 37)
    t[58:60] = np.array([0.96, 0.99], dtype=np.float32)

    sel_m, sel_q8, sel_tf = stratify_query_negatives(100, pool, t, cap=32, rng=rng)
    assert 100 not in sel_m
    assert len(sel_m) <= 32
    assert np.all(sel_tf < 0.95)
    assert float(((sel_tf >= 0.45) & (sel_tf < 0.95)).mean()) >= 0.50

    t2 = np.zeros(len(pool), dtype=np.float32)
    t2[0] = 1.0
    t2[1:41] = np.linspace(0.46, 0.92, 40)
    t2[41:] = 0.15
    sel_m2, _, sel_tf2 = stratify_query_negatives(100, pool, t2, cap=32, rng=rng)
    assert len(sel_m2) == 32
    assert float(((sel_tf2 >= 0.45) & (sel_tf2 < 0.95)).mean()) >= 0.50


def test_refuses_writing_v2_npz_to_main_build() -> None:
    with pytest.raises(RuntimeError, match="Refusing to write inside main checkout build"):
        build_tanimoto_v2_csr(out_npz=INPUTS / "w13_unified_timstof_pack" / "should_never_write.npz")


# ============================================================================== Built artifact tests


def test_sim_augmentation_spec_json_valid() -> None:
    spec_path = AUDIT_DIR / "sim_augmentation_spec.json"
    if not spec_path.is_file():
        pytest.skip("sim_augmentation_spec.json not yet generated")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["casmi_files_read"] == 0
    assert spec["attention_mask_mode"] == "key"
    cfg = SimAugmentConfig.from_dict(spec["sim_augment_config"])
    assert cfg.hard_floor == 0.001
    if "verified_domain_auc" in spec:
        assert spec["verified_domain_auc"]["augmented_sim_vs_real_hgbc_auc"] < 0.60
        assert spec["verified_domain_auc"]["augmented_sim_vs_real_logistic_auc"] < 0.60
        assert spec["verified_domain_auc"]["target_auc_lt_060_passed"] is True


@pytest.mark.slow
def test_built_hard_negatives_v2_csr_integrity_and_zero_leakage() -> None:
    npz_path = _resolve_v2_npz()
    pack_dir = INPUTS / "w13_unified_timstof_pack"
    if npz_path is None or not (pack_dir / "molecules.parquet").is_file():
        pytest.skip("formula_hard_negatives_tanimoto_v2_csr.npz or w13 pack not present")

    npz = np.load(npz_path)
    for k in ("query_mol_indices", "query_formula_keys", "query_is_cho", "indptr", "mol_indices", "tanimoto_q8", "cap_cho", "cap_other"):
        assert k in npz.files
    assert int(npz["cap_cho"]) == CAP_CHO
    assert int(npz["cap_other"]) == CAP_OTHER

    q_mols = npz["query_mol_indices"]
    q_cho = npz["query_is_cho"]
    indptr = npz["indptr"]
    mol_indices = npz["mol_indices"]
    tani_q8 = npz["tanimoto_q8"]

    assert len(indptr) == len(q_mols) + 1
    assert indptr[0] == 0 and int(indptr[-1]) == len(mol_indices)
    assert len(tani_q8) == len(mol_indices)
    lens = np.diff(indptr)
    assert int(lens[q_cho].max()) <= CAP_CHO
    assert int(lens[~q_cho].max()) <= CAP_OTHER

    mols = pq.read_table(pack_dir / "molecules.parquet", columns=["ik14"])
    ik14s = mols["ik14"].to_pylist()
    assert int(mol_indices.min()) >= 0
    assert int(mol_indices.max()) < len(ik14s)

    # Zero-leakage verification against all 15,330 collect_banned_keys()
    banned, ban_stats = collect_banned_keys()
    assert ban_stats["casmi_files_read"] == 0
    banned_full = set(banned)
    banned14 = {k[:14] for k in banned if k}
    uniq_negs = np.unique(mol_indices)
    leaks = sum(1 for midx in uniq_negs.tolist() if (ik14s[midx] in banned_full or ik14s[midx][:14] in banned14))
    assert leaks == 0

    # Sample check: no self-loops, exact Tanimoto parity with morgan4096_packed.npy, and >= 50% close whenever any close exists
    morgan = np.load(pack_dir / "morgan4096_packed.npy", mmap_mode="r")
    m64 = morgan.view(np.uint64)
    rng = np.random.default_rng(20261204)
    sample_rows = rng.choice(len(q_mols), size=min(500, len(q_mols)), replace=False)
    for r in sample_rows.tolist():
        s0, s1 = int(indptr[r]), int(indptr[r + 1])
        if s1 == s0:
            continue
        q = int(q_mols[r])
        negs = mol_indices[s0:s1]
        assert q not in negs
        q_pc = int(np.bitwise_count(m64[q]).sum())
        neg_pcs = np.bitwise_count(m64[negs]).sum(axis=1, dtype=np.int32)
        t_exact = tanimoto_uint64_row_vs_mat(m64[q], q_pc, m64[negs], neg_pcs)
        t_stored = tani_q8[s0:s1].astype(np.float32) / 255.0
        assert np.all(np.abs(t_stored - t_exact) <= (0.5 / 255.0 + 1e-4))
        n_close = int(((t_exact >= 0.45) & (t_exact < 0.95)).sum())
        if n_close > 0:
            assert (n_close / len(negs)) >= 0.50
