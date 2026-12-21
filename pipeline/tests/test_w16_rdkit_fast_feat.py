"""Unit and bit-exact parity tests for `pipeline.fast_chem` (w16-rdkit-fast-feat)."""
from __future__ import annotations

import numpy as np
import pytest

from pipeline.fast_chem import (
    batch_anacross_chem,
    batch_compact_graphs,
    batch_competition_keys,
    batch_ens4_fingerprints,
    batch_featurize_all,
    batch_fp5286,
    native_available,
)
from pipeline.flare.graph_data import featurize_compact_graph
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank.fingerprint import fingerprint as ens4_fingerprint
from pipeline.orth_anacross.common import chem_record as anacross_chem_record
from pipeline.subformula_ranker.fp_targets import compute_fp_5286, pack_bits_5286

pytestmark = pytest.mark.skipif(
    not native_available(),
    reason="Native `_fast_chem_native.so` not built",
)

TEST_SMILES: list[str] = [
    "",
    "not_a_smiles!!!",
    "C(C)(C)(C)(C)C",
    "C",
    "CO",
    "CC(=O)[O-].[Na+]",
    "C(C(=O)[O-])[NH3+]",
    "C[N+](C)(C)CC(=O)[O-]",
    "C[N+](C)(C)C",
    "CC(=O)CC(=O)C",
    "CC(=O)C=C(O)C",
    "O=c1cccc[nH]1",
    "Oc1ccccn1",
    "Cc1c[nH]cn1",
    "Cc1nc[nH]c1",
    "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    "[13CH3][2H]",
    "[13c]1ccccc1",
    "CC1(C)CCCC(C)(C)N1[O]",
    "N[C@@H](C)C(=O)O",
    "N[C@H](C)C(=O)O",
    "C/C=C/C",
    "C/C=C\\C",
    "c1cc2ccc3cccc4ccc(c1)c2c34",
    "FC(Cl)(Br)I",
    "COP(=O)(OC)OC",
    "CP(=O)(O)O",
    "C[N+](=O)[O-]",
    "C=[N+]([O-])O",
    "CC(=NO)C",
    "NC(=N)N",
    "CC(N)C(=O)NC(C)C(=O)NC(C)C(=O)O",
    "OB(O)c1ccccc1",
    "C[Si](C)(C)O",
    "C[Se]C",
]


def test_empty_batch() -> None:
    assert batch_competition_keys([]) == []
    lens, idx, cnt = batch_ens4_fingerprints([])
    assert len(lens) == 0 and len(idx) == 0 and len(cnt) == 0
    packed, ok = batch_fp5286([])
    assert packed.shape == (0, 661) and ok.shape == (0,)
    ana = batch_anacross_chem([])
    assert len(ana["ok"]) == 0
    assert batch_compact_graphs([]) == []
    out = batch_featurize_all([])
    assert out["graphs"] == [] and out["competition_keys"] == []


def test_competition_key_bit_exact() -> None:
    got_1c = batch_competition_keys(TEST_SMILES, n_threads=1)
    got_4c = batch_competition_keys(TEST_SMILES, n_threads=4)
    assert got_1c == got_4c
    for s, g in zip(TEST_SMILES, got_4c):
        assert g == competition_key(s), f"competition_key mismatch for {s!r}: {g} != {competition_key(s)}"


def test_ens4_bit_exact() -> None:
    lens, idx, cnt = batch_ens4_fingerprints(TEST_SMILES, n_threads=4)
    offs = np.r_[0, np.cumsum(np.maximum(lens, 0))]
    for i, s in enumerate(TEST_SMILES):
        ref = ens4_fingerprint(s)
        if ref is None:
            assert lens[i] == -1
        else:
            ri, rc = ref
            assert np.array_equal(ri, idx[offs[i] : offs[i + 1]])
            assert np.array_equal(rc, cnt[offs[i] : offs[i + 1]])


def test_fp5286_bit_exact() -> None:
    packed, _ok = batch_fp5286(TEST_SMILES, n_threads=4)
    for i, s in enumerate(TEST_SMILES):
        ref = pack_bits_5286(compute_fp_5286(s))
        assert np.array_equal(ref, packed[i]), f"fp5286 mismatch for {s!r}"


def test_anacross_bit_exact() -> None:
    got = batch_anacross_chem(TEST_SMILES, n_threads=4)
    for i, s in enumerate(TEST_SMILES):
        ref = anacross_chem_record(s)
        if ref is None:
            assert not got["ok"][i]
        else:
            assert got["ok"][i]
            assert got["ik14"][i] == ref["ik14"]
            assert got["mass"][i] == ref["mass"]
            assert np.array_equal(got["elem"][i], ref["elem"])
            for k in ("fp1", "fp2", "fp3", "fpm"):
                assert np.array_equal(got[k][i], ref[k])


def test_compact_graphs_bit_exact() -> None:
    got = batch_compact_graphs(TEST_SMILES, fp16_x=False, n_threads=4)
    for s, gg in zip(TEST_SMILES, got):
        rg = featurize_compact_graph(s, fp16_x=False)
        if rg is None:
            assert gg is None, f"Expected None graph for {s!r}"
        else:
            assert gg is not None, f"Unexpected None graph for {s!r}"
            assert gg["num_atoms"] == rg["num_atoms"]
            assert np.array_equal(gg["x"][:, :75], rg["x"][:, :75])
            assert float(np.max(np.abs(gg["x"][:, 75:] - rg["x"][:, 75:]))) <= 1e-6
            assert np.array_equal(gg["degree"], rg["degree"])
            assert np.array_equal(gg["spatial_pos"], rg["spatial_pos"])
            assert np.array_equal(gg["bond_feats"], rg["bond_feats"])
            assert np.array_equal(gg["path_edge_idx"], rg["path_edge_idx"])


def test_batch_featurize_all_matches_individual() -> None:
    all_out = batch_featurize_all(TEST_SMILES, fp16_x=False, include_compkey=True, n_threads=4)
    assert all_out["competition_keys"] == batch_competition_keys(TEST_SMILES, n_threads=4)
    lens_a, idx_a, cnt_a = all_out["ens4"]
    lens_b, idx_b, cnt_b = batch_ens4_fingerprints(TEST_SMILES, n_threads=4)
    assert np.array_equal(lens_a, lens_b)
    assert np.array_equal(idx_a, idx_b)
    assert np.array_equal(cnt_a, cnt_b)
    fp_a, ok_a = all_out["fp5286"]
    fp_b, ok_b = batch_fp5286(TEST_SMILES, n_threads=4)
    assert np.array_equal(fp_a, fp_b)
    assert np.array_equal(ok_a, ok_b)

    # Also check include_compkey=False scoring-only mode
    sc_out = batch_featurize_all(TEST_SMILES, fp16_x=False, include_compkey=False, n_threads=4)
    assert all(k is None for k in sc_out["competition_keys"])
    assert np.array_equal(sc_out["fp5286"][0], fp_a)


def test_r1_blocker1_phosphonic_all_single_bonds() -> None:
    """Blocker 1: all-single-bond P-O molecules must not bypass 'phosphonic acid f'."""
    cases = [
        "CCCCOCC(C)OCC(C)OCC(C)OP(O)OC(C)COC(C)COC(C)COCCCC",
        "OP(O)O",
        "CP(O)O",
        "COP(O)OC",
        "CCOP(O)OCC",
        "C1OP(O)OC1",
    ]
    got = batch_competition_keys(cases, n_threads=4)
    for s, g in zip(cases, got):
        assert g == competition_key(s), f"Blocker 1 mismatch for {s}: {g} != {competition_key(s)}"


def test_r1_blocker2_sulfinic_seleninic_isocyanide_prefilters() -> None:
    """Blocker 2: formamidinesulfinic / seleninic / isocyanide / 1,5-1,11 prefilters."""
    cases = [
        "OC(C)=S(=O)=O",
        "NC(C)=S(=O)=O",
        "NC(N)=[Se](=O)=O",
        "OC(O)=S(=O)=O",
        "[C-]#[N+]C",
        "C#N",
    ]
    got = batch_competition_keys(cases, n_threads=4)
    for s, g in zip(cases, got):
        assert g == competition_key(s), f"Blocker 2 mismatch for {s}: {g} != {competition_key(s)}"


def test_r1_blocker3_explicit_isotopic_hydrogens() -> None:
    """Blocker 3: getTotalNumHs(includeNeighbors=True) on explicit/isotopic H in MACCS & 1,3-het shift."""
    cases = [
        "[2H]OC",
        "[2H]C([2H])=O",
        "[2H]OC(=N)C",
        "[1H]OC(=O)C",
        "[3H]NC(=O)C",
        "[2H]C([2H])([2H])O",
    ]
    got_ck = batch_competition_keys(cases, n_threads=4)
    got_fp, _ok = batch_fp5286(cases, n_threads=4)
    for i, s in enumerate(cases):
        assert got_ck[i] == competition_key(s), f"Blocker 3 compkey mismatch for {s}"
        ref_fp = pack_bits_5286(compute_fp_5286(s))
        assert np.array_equal(got_fp[i], ref_fp), f"Blocker 3 fp5286 mismatch for {s}"


def test_r1_blocker4_openmp_exception_and_negative_hop_resilience() -> None:
    """Blocker 4 & polish: invalid/malformed inputs & negative multi_hop_max_dist never crash OpenMP."""
    cases = [None, "", "invalid_smiles", "C(C)(C)(C)(C)C", "c1cccc1", "CC(=O)O"]
    out = batch_featurize_all(cases, multi_hop_max_dist=-3, n_threads=4)
    assert len(out["graphs"]) == len(cases)
    assert out["graphs"][-1] is not None
    assert out["graphs"][-1]["path_edge_idx"].shape[2] == 0
    assert out["competition_keys"][-1] == competition_key("CC(=O)O")
    assert all(k is None for k in out["competition_keys"][:-1])

