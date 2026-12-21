"""Unit, bit-exact parity, thread-determinism, fallback, and GPU-guard tests for `w16-perf-tier1-cpp`."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import torch

from pipeline import fast_chem
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank.fingerprint import fingerprint as ref_ens4_fingerprint
from pipeline.isomer_rank.fingerprint import fingerprints as ref_ens4_batch
from pipeline.isomer_rank.model import FingerprintEncoder
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.fp_targets import compute_fp_5286, compute_fp_5286_batch, pack_bits_5286
from pipeline.subformula_ranker.scorer import _pack_fp5286, _unpack_fp5286
from pipeline.tier1_fast import (
    ALL_UNARY_MOVES,
    Tier1FastScorer,
    default_ens4_paths,
    mutate_and_featurize,
    mutate_seeds,
    python_batch_mutate,
    select_union_75_25,
)

# Diverse chemistry seeds that trigger all 9 exact-formula unary moves:
# relocate, flip_ester, flip_amide, carbonyl_shift, alkene_shift,
# ring_hetero_swap, cyclize_unsat, ring_open_to_unsat, ring_resize_56.
OPERATOR_TEST_SEEDS: list[str] = [
    "CCCC(=O)OCC",                     # flip_ester, relocate, cyclize_unsat
    "CCCC(=O)NCC",                     # flip_amide (asymmetric propyl vs ethyl), relocate, cyclize_unsat
    "CCCC(=O)CC",                      # carbonyl_shift, relocate, cyclize_unsat
    "CCC=CCC",                         # alkene_shift, relocate, cyclize_unsat
    "c1ccncc1C",                       # ring_hetero_swap, relocate
    "C1CCOC1C",                        # ring_hetero_swap, ring_open_to_unsat, ring_resize_56 (5->6)
    "C1CCCCC1O",                       # ring_open_to_unsat, ring_resize_56 (6->5), relocate
    "C1CCC2CCCCCC2C1",                 # ring_resize_56 (fused 5+7 <-> 6+6), ring_open_to_unsat
    "CC12CCC(CC1)CC2",                 # fused 6+6 ring_resize_56
    "CC(=O)OC1CC(C)CCC1=O",            # multi-functional NP-like
    "CC(C)=CCC/C(C)=C/CO",             # stereo + alkene + cyclize_unsat
    "N[C@@H](Cc1ccccc1)C(=O)O",        # stereo amino acid
    "",                                # empty invalid
    "not_a_smiles!!!",                 # invalid
    "CC.OO",                           # disconnected (must be skipped)
]


def _load_real_dev04_smiles(limit: int = 1200) -> list[str]:
    p = INPUTS / "dev04_cube" / "base_candidates.parquet"
    if not p.is_file():
        pytest.skip(f"dev04_cube not present at {p}")
    t = pq.read_table(p, columns=["dataset", "smiles"])
    out: list[str] = []
    seen: set[str] = set()
    for ds, smi in zip(t["dataset"].to_pylist(), t["smiles"].to_pylist()):
        if "casmi" in str(ds).lower():
            continue
        if smi and smi not in seen:
            seen.add(smi)
            out.append(smi)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# 1. C++20/OpenMP Exact-Formula Graph Mutator Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not fast_chem.has_tier1_native(), reason="Tier-1 native ABI not built")
def test_cpp_mutator_all_9_operators_formula_validity_and_determinism() -> None:
    """Every single one of the 9 C++ moves preserves exact formula, validity, stereo-freedom,
    matches Python reference, and is 100% deterministic across 1, 4, and 8 OpenMP threads."""
    seed_forms: list[str] = []
    for s in OPERATOR_TEST_SEEDS:
        m = Chem.MolFromSmiles(s) if s else None
        seed_forms.append(CalcMolFormula(m) if (m is not None and len(Chem.GetMolFrags(m)) == 1) else "")

    for mv in ALL_UNARY_MOVES:
        r1 = fast_chem.batch_mutate(OPERATOR_TEST_SEEDS, moves=[mv], max_products_per_seed=200, n_threads=1)
        r4 = fast_chem.batch_mutate(OPERATOR_TEST_SEEDS, moves=[mv], max_products_per_seed=200, n_threads=4)
        r8 = fast_chem.batch_mutate(OPERATOR_TEST_SEEDS, moves=[mv], max_products_per_seed=200, n_threads=8)
        rpy = python_batch_mutate(OPERATOR_TEST_SEEDS, moves=[mv], max_products_per_seed=200)

        assert len(r8["smiles"]) > 0, f"Move {mv!r} produced 0 products on OPERATOR_TEST_SEEDS"
        # Thread-count determinism: 1 == 4 == 8
        assert r1["smiles"] == r4["smiles"] == r8["smiles"], f"Thread mismatch on {mv!r}"
        assert np.array_equal(r1["seed_idx"], r4["seed_idx"]) and np.array_equal(r1["seed_idx"], r8["seed_idx"])
        assert np.array_equal(r1["move_id"], r4["move_id"]) and np.array_equal(r1["move_id"], r8["move_id"])

        # Exact parity with Python reference
        assert set(r8["smiles"]) == set(rpy["smiles"]), f"C++ vs Python set mismatch on {mv!r}"
        assert r8["smiles"] == sorted(r8["smiles"]), f"Output not sorted for {mv!r}"
        assert len(r8["smiles"]) == len(set(r8["smiles"])), f"Duplicate SMILES in {mv!r}"

        # Exact formula, validity, single-component, stereo-free
        for smi, si, mname in zip(r8["smiles"], r8["seed_idx"], r8["moves"]):
            assert mname == mv
            assert "." not in smi and "@" not in smi and "/" not in smi and "\\" not in smi
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None, f"Invalid SMILES {smi!r} from {mv!r}"
            assert len(Chem.GetMolFrags(mol)) == 1
            assert CalcMolFormula(mol) == seed_forms[int(si)], (
                f"Formula mismatch on {mv!r}: {CalcMolFormula(mol)} != {seed_forms[int(si)]}"
            )
            assert Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True) == smi


@pytest.mark.skipif(not fast_chem.has_tier1_native(), reason="Tier-1 native ABI not built")
def test_cpp_mutator_combined_thread_determinism() -> None:
    r1 = mutate_seeds(OPERATOR_TEST_SEEDS, max_products_per_seed=300, n_threads=1)
    r4 = mutate_seeds(OPERATOR_TEST_SEEDS, max_products_per_seed=300, n_threads=4)
    r8 = mutate_seeds(OPERATOR_TEST_SEEDS, max_products_per_seed=300, n_threads=8)
    assert len(r8["smiles"]) > 100
    assert r1["smiles"] == r4["smiles"] == r8["smiles"]
    assert np.array_equal(r1["seed_idx"], r4["seed_idx"])
    assert np.array_equal(r1["seed_idx"], r8["seed_idx"])
    assert np.array_equal(r1["move_id"], r8["move_id"])


# ---------------------------------------------------------------------------
# 2. Fused C++ Featurizer Bit-Exact Parity (>= 1,000 real dev04 + mutated mols)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not fast_chem.has_tier1_native(), reason="Tier-1 native ABI not built")
def test_fused_featurizer_bit_exact_on_real_dev04_and_mutated() -> None:
    dev_smis = _load_real_dev04_smiles(limit=1000)
    # Also mutate 10 real dev04 seeds and verify fused mutate+featurize bit-exactness
    mut_f = mutate_and_featurize(
        dev_smis[:10],
        max_products_per_seed=80,
        include_compkey=True,
        n_threads=4,
    )
    mut_smis = mut_f["smiles"]
    assert len(mut_smis) >= 100

    # Verify thread-count determinism on fused mutate_and_featurize
    mut_f1 = mutate_and_featurize(dev_smis[:10], max_products_per_seed=80, include_compkey=True, n_threads=1)
    mut_f8 = mutate_and_featurize(dev_smis[:10], max_products_per_seed=80, include_compkey=True, n_threads=8)
    assert mut_f1["smiles"] == mut_f["smiles"] == mut_f8["smiles"]
    assert mut_f1["competition_keys"] == mut_f["competition_keys"] == mut_f8["competition_keys"]
    for k in range(3):
        assert np.array_equal(mut_f1["ens4"][k], mut_f["ens4"][k])
        assert np.array_equal(mut_f1["ens4"][k], mut_f8["ens4"][k])
    assert np.array_equal(mut_f1["fp5286"][0], mut_f["fp5286"][0])
    assert np.array_equal(mut_f1["fp5286"][0], mut_f8["fp5286"][0])

    # Check fused mutate_and_featurize outputs match Python references 100% bit-for-bit
    m_lens, m_idx, m_cnt = mut_f["ens4"]
    m_offs = np.r_[0, np.cumsum(np.maximum(m_lens, 0))]
    m_fp, m_ok = mut_f["fp5286"]
    for i, s in enumerate(mut_smis):
        r_e = ref_ens4_fingerprint(s)
        assert r_e is not None
        assert np.array_equal(r_e[0], m_idx[m_offs[i] : m_offs[i + 1]])
        assert np.array_equal(r_e[1], m_cnt[m_offs[i] : m_offs[i + 1]])
        assert bool(m_ok[i])
        assert np.array_equal(pack_bits_5286(compute_fp_5286(s)), m_fp[i])
        assert mut_f["competition_keys"][i] == competition_key(s)

    # Check batch_tier1_featurize on >= 1,000 real dev04 molecules (including stereo SMILES)
    t1_1 = fast_chem.batch_tier1_featurize(dev_smis, include_compkey=False, n_threads=1)
    t1_8 = fast_chem.batch_tier1_featurize(dev_smis, include_compkey=False, n_threads=8)
    for k in range(3):
        assert np.array_equal(t1_1["ens4"][k], t1_8["ens4"][k])
    assert np.array_equal(t1_1["fp5286"][0], t1_8["fp5286"][0])
    assert np.array_equal(t1_1["fp5286"][1], t1_8["fp5286"][1])

    lens, idx, cnt = t1_8["ens4"]
    offs = np.r_[0, np.cumsum(np.maximum(lens, 0))]
    fp_packed, _fp_ok = t1_8["fp5286"]
    for i, s in enumerate(dev_smis):
        r_e = ref_ens4_fingerprint(s)
        if r_e is None:
            assert lens[i] == -1
        else:
            assert np.array_equal(r_e[0], idx[offs[i] : offs[i + 1]])
            assert np.array_equal(r_e[1], cnt[offs[i] : offs[i + 1]])
        assert np.array_equal(pack_bits_5286(compute_fp_5286(s)), fp_packed[i])


# ---------------------------------------------------------------------------
# 3. Tier1FastScorer Bit-Exact Parity (0.0 diff) & union_75_25
# ---------------------------------------------------------------------------


def test_tier1_fast_scorer_bit_exact_against_production_ens4_and_h1() -> None:
    """Verify exact 0.0 bit diff against reference `ens4` (all 4 checkpoints) and `W13-C1 h1_bce`."""
    paths = default_ens4_paths()
    if not all(p.is_file() for p in paths):
        pytest.skip("Production ens4 checkpoints not installed in RANKER_DIR")

    dev_smis = _load_real_dev04_smiles(limit=256)
    test_smis = dev_smis + ["", "bad_smiles!!!"]

    rng = np.random.default_rng(1234)
    q_vecs = []
    for _ in range(4):
        v = rng.standard_normal((3, 1024)).astype(np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        q_vecs.append(v)
    w_add = np.array([1.0, 0.4, 0.2], dtype=np.float32)
    h1_logits = rng.standard_normal(5286).astype(np.float64)

    # Reference ens4
    sp = ref_ens4_batch(test_smis, processes=1)
    dense_all = sp.dense(0, len(sp))
    ref_parts = []
    for k, p in enumerate(paths):
        rk = contrastive.Ranker(p, threads=4, log=lambda *a: None, device="cpu")
        emb = rk.embed_dense(dense_all)
        emb[~sp.ok] = np.nan
        sims = q_vecs[k] @ emb.T
        ref_parts.append(contrastive.weighted_mean(sims, w_add, capped=False))
    ref_ens4 = np.mean(np.stack(ref_parts, axis=0), axis=0)

    # Reference W13-C1 h1_bce
    fp_u8 = compute_fp_5286_batch(test_smis, n_threads=4)
    ok_ref = np.array([Chem.MolFromSmiles(s) is not None if s else False for s in test_smis], dtype=bool)
    ref_h1 = np.full(len(test_smis), np.nan, dtype=np.float64)
    packed_be = np.stack([_pack_fp5286(fp_u8[i]) for i in np.flatnonzero(ok_ref)], axis=0)
    ref_h1[ok_ref] = _unpack_fp5286(packed_be).astype(np.float64) @ h1_logits

    # Tier1FastScorer (bit_exact=True, native enabled)
    scorer = Tier1FastScorer(device="cpu", bit_exact=True, n_threads=4, torch_threads=4)
    got = scorer.score_smiles(test_smis, q_vecs, h1_logits, adduct_weights=w_add, top_k=40, return_per_ranker=True)

    # NaN mask must match identically and finite values must have 0.0 exact bit diff
    assert np.array_equal(np.isnan(got["ens4"]), np.isnan(ref_ens4))
    assert np.array_equal(got["ens4"][ok_ref], ref_ens4[ok_ref])
    assert float(np.max(np.abs(got["ens4"][ok_ref] - ref_ens4[ok_ref]))) == 0.0

    assert np.array_equal(np.isnan(got["h1_bce"]), np.isnan(ref_h1))
    assert np.array_equal(got["h1_bce"][ok_ref], ref_h1[ok_ref])
    assert float(np.max(np.abs(got["h1_bce"][ok_ref] - ref_h1[ok_ref]))) == 0.0

    # union_75_25 checks
    u = got["union_75_25"]
    assert len(u["selected"]) == 40
    assert len(u["ens4_indices"]) == 30
    assert len(u["h1_indices"]) == 10
    assert len(set(u["ens4_indices"].tolist()) & set(u["h1_indices"].tolist())) == 0
    assert all(ok_ref[idx] for idx in u["selected"])

    # Also test fast bit-scan mode (bit_exact=False)
    scorer_fast = Tier1FastScorer(device="cpu", bit_exact=False, n_threads=4, torch_threads=4)
    got_fast = scorer_fast.score_smiles(test_smis, q_vecs, h1_logits, adduct_weights=w_add, top_k=40)
    assert np.array_equal(got_fast["ens4"][ok_ref], ref_ens4[ok_ref])
    assert float(np.max(np.abs(got_fast["h1_bce"][ok_ref] - ref_h1[ok_ref]))) <= 1e-12


def test_select_union_75_25_edge_cases() -> None:
    e = np.array([0.9, 0.8, 0.7, 0.1, np.nan, 0.2], dtype=np.float64)
    h = np.array([10.0, 9.0, 1.0, 8.0, 100.0, np.nan], dtype=np.float64)
    u = select_union_75_25(e, h, top_k=4, ens4_frac=0.75)
    assert list(u["ens4_indices"]) == [0, 1, 2]
    assert list(u["h1_indices"]) == [4]  # idx 4 has highest finite h1 (100.0) and was not taken by ens4
    assert list(u["selected"]) == [0, 1, 2, 4]

    # Empty & zero top_k
    u0 = select_union_75_25(e, h, top_k=0)
    assert len(u0["selected"]) == 0


# ---------------------------------------------------------------------------
# 4. Graceful Fallback when Native `.so` is Disabled (`MASS_SPEC_DISABLE_FAST_CHEM=1`)
# ---------------------------------------------------------------------------


def test_graceful_fallback_when_native_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """With MASS_SPEC_DISABLE_FAST_CHEM=1, mutate, featurize, and Tier1FastScorer all run cleanly
    and produce bit-identical outputs to the native path."""
    smis = OPERATOR_TEST_SEEDS[:8]
    torch.manual_seed(7)
    encs = [FingerprintEncoder(in_dim=4096, hidden=64, out_dim=32).eval() for _ in range(4)]
    rng = np.random.default_rng(7)
    q_vecs = [rng.standard_normal((2, 32)).astype(np.float32) for _ in range(4)]
    h1_logits = rng.standard_normal(5286).astype(np.float64)

    # Native path (if available)
    scorer_native = Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=True, n_threads=4)
    res_native = scorer_native.mutate_and_score(smis, q_vecs, h1_logits, max_products_per_seed=50, top_k=20)

    # Force native disabled
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    fast_chem.reset_load_cache()
    try:
        assert not fast_chem.is_available()
        assert not fast_chem.has_tier1_native()

        scorer_fb = Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=True, n_threads=4)
        res_fb = scorer_fb.mutate_and_score(smis, q_vecs, h1_logits, max_products_per_seed=50, top_k=20)

        assert res_fb["smiles"] == res_native["smiles"]
        assert np.array_equal(res_fb["ens4"], res_native["ens4"])
        assert np.array_equal(res_fb["h1_bce"], res_native["h1_bce"])
        assert np.array_equal(res_fb["union_75_25"]["selected"], res_native["union_75_25"]["selected"])
    finally:
        monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
        fast_chem.reset_load_cache()


# ---------------------------------------------------------------------------
# 5. GPU / CUDA Device Path, TF32 Guard, and Chunked Matmul Tests
# ---------------------------------------------------------------------------


def test_chunked_batch_size_invariance_and_cuda_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify fast-mode chunked batching, strict bit_exact=True batch-size & precision guards,
    8,193-row H1 chunk-boundary exact equality, and CUDA determinism/workspace guard."""
    smis = OPERATOR_TEST_SEEDS[:10]
    torch.manual_seed(99)
    encs = [FingerprintEncoder(in_dim=4096, hidden=64, out_dim=32).eval() for _ in range(4)]
    rng = np.random.default_rng(99)
    q_vecs = [rng.standard_normal((2, 32)).astype(np.float32) for _ in range(4)]
    h1_logits = rng.standard_normal(5286).astype(np.float64)

    # Finding #2: bit_exact=True must reject incompatible struct_batch_size or cuda_precision
    with pytest.raises(ValueError, match="struct_batch_size"):
        Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=True, struct_batch_size=3)
    with pytest.raises(ValueError, match="cuda_precision"):
        Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=True, cuda_precision="fp16")

    # Fast mode (bit_exact=False) allows custom struct_batch_size and stays well within 1e-3
    s_full = Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=True, struct_batch_size=4096)
    s_chunk = Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=False, struct_batch_size=3)
    r_full = s_full.score_smiles(smis, q_vecs, h1_logits, top_k=5)
    r_chunk = s_chunk.score_smiles(smis, q_vecs, h1_logits, top_k=5)
    assert float(np.max(np.abs(r_chunk["ens4"] - r_full["ens4"]))) <= 1e-5
    assert float(np.max(np.abs(r_chunk["h1_bce"] - r_full["h1_bce"]))) <= 1e-12

    # Finding #1: exact equality across 8,193-row H1 chunk boundary in bit_exact=True mode
    fp_small, ok_small = fast_chem.batch_fp5286(smis[:8], n_threads=2)
    rep = (8193 // 8) + 1
    fp_8193 = np.tile(fp_small, (rep, 1))[:8193]
    ok_8193 = np.tile(ok_small, rep)[:8193]
    from pipeline.subformula_ranker.fp_targets import unpack_bits_5286

    ref_h1_8193 = unpack_bits_5286(fp_8193).astype(np.float64) @ h1_logits
    got_h1_8193 = s_full.score_h1_from_packed(fp_8193, ok_8193, h1_logits)
    assert np.array_equal(got_h1_8193, ref_h1_8193)
    assert float(np.max(np.abs(got_h1_8193 - ref_h1_8193))) == 0.0

    # Finding #6: strict CUDA helper must reject unset CUBLAS_WORKSPACE_CONFIG
    from pipeline.tier1_fast.scorer import _configure_cuda_strict_exact

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        _configure_cuda_strict_exact()

    # Guarded CUDA check: either test real CUDA or confirm clean RuntimeError on CPU-only host
    if torch.cuda.is_available():
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        s_gpu = Tier1FastScorer(structure_encoders=encs, device="cuda", bit_exact=True)
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert s_gpu._pin_x is not None and s_gpu._pin_x.is_pinned()
        assert s_gpu._gpu_x is not None and s_gpu._gpu_x.device.type == "cuda"
        r_gpu = s_gpu.score_smiles(smis, q_vecs, h1_logits, top_k=5)
        assert float(np.max(np.abs(r_gpu["ens4"] - r_full["ens4"]))) <= 1e-5
        assert float(np.max(np.abs(r_gpu["h1_bce"] - r_full["h1_bce"]))) <= 1e-12
    else:
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            Tier1FastScorer(structure_encoders=encs, device="cuda")

    # Finding #9: ensure_export_header never writes into external RDKit header directory
    from pipeline.fast_chem import build_native

    fake_ext = tmp_path / "external_rdkit_ro"
    (fake_ext / "Code").mkdir(parents=True)
    (fake_ext / "Code" / "dummy.h").write_text("RDKIT_TEST_EXPORT void foo();\n")
    local_gen = tmp_path / "local_gen_inc"
    out_inc = build_native.ensure_export_header(fake_ext, gen_inc=local_gen)
    assert out_inc == local_gen
    assert (local_gen / "RDGeneral" / "export.h").is_file()
    assert not (fake_ext / "gen_inc").exists()


def test_review_fixes_mixed_flips_cap1_limits_and_dlopen_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression tests for review findings #3 (mixed ester/amide cap=1), #4 (native error codes),
    and #5 (zero/negative mutation limits) across native, disabled-native, and failed-dlopen."""
    mixed_seed = ["CCNC(=O)CCOC(=O)CC"]

    # Native C++ result (ester before amide)
    nat = fast_chem.batch_mutate(
        mixed_seed, moves=["flip_ester", "flip_amide"], max_products_per_seed=1, n_threads=4
    )
    assert nat["smiles"] == ["CCNC(=O)CCC(=O)OCC"]
    assert nat["moves"] == ["flip_ester"]

    # Zero-valued limits match identically in native C++ and Python fallback
    for kw in ({"carbonyl_reach": 0}, {"max_ring": 0}, {"max_group": 0}):
        mv = "carbonyl_shift" if "carbonyl_reach" in kw else ("ring_hetero_swap" if "max_ring" in kw else "relocate")
        r_nat = fast_chem.batch_mutate(OPERATOR_TEST_SEEDS[:8], moves=[mv], **kw, n_threads=4)
        r_py = python_batch_mutate(OPERATOR_TEST_SEEDS[:8], moves=[mv], **kw)
        assert r_nat["smiles"] == r_py["smiles"] == []

    # Negative limits raise ValueError before backend dispatch
    for kw in ({"carbonyl_reach": -1}, {"max_ring": -1}, {"max_group": -1}):
        with pytest.raises(ValueError):
            fast_chem.batch_mutate(mixed_seed, **kw)
        with pytest.raises(ValueError):
            python_batch_mutate(mixed_seed, **kw)

    # Disabled-native fallback matches cap=1 identically
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    fast_chem.reset_load_cache()
    try:
        dis = fast_chem.batch_mutate(
            mixed_seed, moves=["flip_ester", "flip_amide"], max_products_per_seed=1, n_threads=4
        )
        assert dis["smiles"] == nat["smiles"]
        assert dis["moves"] == nat["moves"]
    finally:
        monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
        fast_chem.reset_load_cache()

    # Failed dlopen fallback matches cap=1 identically
    bogus_so = tmp_path / "broken_native.so"
    bogus_so.write_bytes(b"NOT_AN_ELF_SHARED_OBJECT")
    monkeypatch.setenv("MASS_SPEC_FAST_CHEM_SO", str(bogus_so))
    fast_chem.reset_load_cache()
    try:
        assert not fast_chem.is_available()
        fail_dl = fast_chem.batch_mutate(
            mixed_seed, moves=["flip_ester", "flip_amide"], max_products_per_seed=1, n_threads=4
        )
        assert fail_dl["smiles"] == nat["smiles"]
        assert fail_dl["moves"] == nat["moves"]
    finally:
        monkeypatch.delenv("MASS_SPEC_FAST_CHEM_SO", raising=False)
        fast_chem.reset_load_cache()

    # Native error-code checker maps OOM / invalid arg / overflow cleanly (Finding #4)
    with pytest.raises(MemoryError):
        fast_chem._check_native_rc(-12, "fc_batch_mutate")
    with pytest.raises(ValueError):
        fast_chem._check_native_rc(-22, "fc_batch_mutate")
    with pytest.raises(OverflowError):
        fast_chem._check_native_rc(-75, "fc_batch_mutate")
    with pytest.raises(RuntimeError):
        fast_chem._check_native_rc(-1, "fc_batch_mutate")

    # Round-2 #3: C int32 upper-bound validation prevents silent wrap across native, fused, and Python
    for bad_kw in (
        {"max_products_per_seed": 2**31},
        {"max_products_per_seed": 2**32 + 1},
        {"max_group": 2**31},
        {"max_ring": 2**31},
        {"carbonyl_reach": 2**31},
    ):
        with pytest.raises(OverflowError):
            fast_chem.batch_mutate(mixed_seed, **bad_kw)
        with pytest.raises(OverflowError):
            fast_chem.batch_mutate_and_featurize(mixed_seed, **bad_kw)
        with pytest.raises(OverflowError):
            python_batch_mutate(mixed_seed, **bad_kw)


@pytest.mark.skipif(not fast_chem.has_tier1_native(), reason="Tier-1 native ABI not built")
def test_round2_native_oom_propagates_memory_error_without_sigabrt() -> None:
    """Round-2 #1: restricted address-space OOM in `batch_ens4_fingerprints` and `batch_mutate`
    must raise `MemoryError` (never SIGABRT -6 and never silently return 0 products)."""
    code = (
        "import resource, sys\n"
        "from pipeline import fast_chem\n"
        "fast_chem.load_native()\n"
        "smis_100k = ['CCO'] * 100000\n"
        "# Read current VmSize and allow only ~2 MiB headroom\n"
        "vm_kb = 0\n"
        "for ln in open('/proc/self/status'):\n"
        "    if ln.startswith('VmSize:'):\n"
        "        vm_kb = int(ln.split()[1]); break\n"
        "lim = (vm_kb + 2048) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_AS, (lim, lim))\n"
        "got_mem = False\n"
        "try:\n"
        "    fast_chem.batch_ens4_fingerprints(smis_100k, n_threads=1)\n"
        "except MemoryError:\n"
        "    got_mem = True\n"
        "assert got_mem, 'Expected MemoryError on OOM in batch_ens4_fingerprints'\n"
        "print('OOM_ENS4_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "OOM_ENS4_OK" in proc.stdout

    # Round-3 #1: polycarbonyl tautomer OOM in fused batch_tier1_featurize must raise MemoryError
    # rather than silently falling back to a wrong competition_key with rc=0!
    code_taut = (
        "import resource\n"
        "from pipeline import fast_chem\n"
        "fast_chem.load_native()\n"
        "smi = 'C=C(O)' + 'CC(=O)' * 10 + 'C'\n"
        "# Warm up thread-local tautomer engine & InChI tables first\n"
        "fast_chem.batch_tier1_featurize(['CCO'], include_compkey=True, n_threads=1)\n"
        "vm_kb = 0\n"
        "for ln in open('/proc/self/status'):\n"
        "    if ln.startswith('VmSize:'):\n"
        "        vm_kb = int(ln.split()[1]); break\n"
        "lim = (vm_kb + 1024) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_AS, (lim, lim))\n"
        "got_mem = False\n"
        "try:\n"
        "    fast_chem.batch_tier1_featurize([smi], include_compkey=True, n_threads=1)\n"
        "except MemoryError:\n"
        "    got_mem = True\n"
        "assert got_mem, 'Expected MemoryError on tautomer OOM in batch_tier1_featurize'\n"
        "print('OOM_FUSED_TAUT_OK')\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", code_taut],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"rc={proc2.returncode} stdout={proc2.stdout!r} stderr={proc2.stderr!r}"
    assert "OOM_FUSED_TAUT_OK" in proc2.stdout


def test_round3_gpu_benchmark_provenance_fail_closed(tmp_path: Path) -> None:
    """Round-3 #2: bench_tier1_gpu provenance validation must fail closed on missing sidecar,
    all-zero SHA-256, or tampered encoder tensors."""
    import importlib.util
    import json

    script_path = Path(__file__).resolve().parents[1] / "results" / "w16_perf_tier1_cpp" / "bench_tier1_gpu.py"
    spec = importlib.util.spec_from_file_location("bench_tier1_gpu_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    feats = tmp_path / "feats.npz"
    feats.write_bytes(b"dummy_feats")
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"dummy_weights")
    missing_prov = tmp_path / "missing_prov.json"

    # 1. Missing provenance sidecar must fail closed
    with pytest.raises(FileNotFoundError):
        mod._validate_provenance(feats, weights, missing_prov)

    # 2. All-zero source SHA-256 must fail closed
    bad_prov = tmp_path / "bad_prov.json"
    bad_prov.write_text(
        json.dumps(
            {
                "feats_npz_sha256": mod._sha256_file(feats),
                "weights_pt_sha256": mod._sha256_file(weights),
                "smiles_sha256": "a" * 64,
                "source_parquet_sha256": "b" * 64,
                "source_checkpoints": [
                    {"name": name, "sha256": "0" * 64, "weight_sha256": "c" * 64}
                    for name in mod.ENS4_RANKER_FILES
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="all-zeros"):
        mod._validate_provenance(feats, weights, bad_prov)

    # 3. _load_encoders must reject mismatched tensor weights even when checkpoint names match
    fake_enc = FingerprintEncoder(in_dim=4096, hidden=2048, out_dim=1024)
    fake_sds = [
        {"name": name, "source_sha256": "a" * 64, "state_dict": fake_enc.state_dict()}
        for name in mod.ENS4_RANKER_FILES
    ]
    torch.save(fake_sds, weights)
    with pytest.raises(ValueError, match="Tensor digest mismatch"):
        mod._load_encoders(weights, "cpu", expected_weight_shas=["d" * 64] * len(mod.ENS4_RANKER_FILES))


def test_gpu_microbenchmark_script_dry_run() -> None:
    """Verify the Colab L4 GPU micro-benchmark script parses and passes `--dry-run` cleanly on CPU."""
    script = Path(__file__).resolve().parents[1] / "results" / "w16_perf_tier1_cpp" / "bench_tier1_gpu.py"
    if not script.is_file():
        pytest.skip("bench_tier1_gpu.py not yet created")
    proc = subprocess.run(
        [sys.executable, "-I", str(script), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY_RUN_OK" in proc.stdout
