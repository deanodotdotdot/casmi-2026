"""Unit tests for Wave 16 Wall #1 Track W1-A (`pipeline/glacier_search/`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.glacier_search import analyze_w1a as AN
from pipeline.glacier_search import common as C
from pipeline.glacier_search import launch_colab_w1a as L
from pipeline.glacier_search import operators as OP
from pipeline.glacier_search import remote_search as RS

pytestmark = pytest.mark.slow


# --------------------------------------------------------------------------- 1. Evolutionary operators
def test_unary_operators_preserve_exact_formula_and_validity():
    from rdkit import Chem

    # Diverse test molecules exercising all local & ring-topology moves
    seeds = [
        "CC(=O)OC1CCC(C=C)C1O",      # ester + alkene + 5-ring + OH
        "CC(=O)NC1CCCCC1C(=O)C",     # amide + ketone + 6-ring
        "O=CCCCC(C)O",               # hydroxyaldehyde (cyclize_unsat)
        "Cc1ccoc1CCC(=O)O",          # heteroaromatic ring + acid
        "C1CCC2CCCCC2C1",            # decalin (6+6 fused -> 5+7)
    ]
    for raw in seeds:
        mol = OP.prepare(raw)
        assert mol is not None
        want = OP.mol_formula(mol)
        prods = OP.expand_parent(raw, max_products=300)
        assert len(prods) > 0
        seen = set()
        for smi, op in prods:
            assert op in OP.ALL_UNARY_MOVES
            assert smi not in seen
            seen.add(smi)
            assert "." not in smi
            assert not any(tok in smi for tok in C.STEREO_TOKENS)
            m2 = Chem.MolFromSmiles(smi)
            assert m2 is not None
            assert len(Chem.GetMolFrags(m2)) == 1
            assert OP.mol_formula(m2) == want


def test_ring_topology_moves_fire_and_preserve_formula():
    # 1. cyclize_unsat: 5-hydroxypentanal -> 2-hydroxytetrahydropyran (C5H10O2)
    m_open = OP.prepare("O=CCCCCO")
    want = OP.mol_formula(m_open)
    cyc = list(OP.cyclize_unsat(m_open, want))
    assert len(cyc) > 0
    assert any(smi == OP.prepare("OC1CCCCO1") and False or smi == "OC1CCCCO1" for smi, op in cyc)
    assert all(op == "cyclize_unsat" for _, op in cyc)

    # 2. ring_open_to_unsat: 2-hydroxytetrahydropyran -> open chain C5H10O2
    m_ring = OP.prepare("OC1CCCCO1")
    opened = list(OP.ring_open_to_unsat(m_ring, want))
    assert len(opened) > 0
    assert any(smi == "O=CCCCCO" for smi, op in opened)

    # 3. ring_resize_56: methylcyclopentane <-> cyclohexane (C6H12)
    m_mcp = OP.prepare("CC1CCCC1")
    want6 = OP.mol_formula(m_mcp)
    res_exp = list(OP.ring_resize_56(m_mcp, want6))
    assert any(smi == "C1CCCCC1" for smi, op in res_exp)

    m_chx = OP.prepare("C1CCCCC1")
    res_con = list(OP.ring_resize_56(m_chx, want6))
    assert any(smi == "CC1CCCC1" for smi, op in res_con)

    # 4. fused 6+6 -> 5+7 bond shift (decalin C10H18)
    m_dec = OP.prepare("C1CCC2CCCCC2C1")
    res_fused = list(OP.ring_resize_56(m_dec, OP.mol_formula(m_dec)))
    assert len(res_fused) > 0


def test_crossover_exact_formula_combines_distinct_elites():
    # Winner 1: ethyl benzoate (C9H10O2) = phenyl-C(=O)-O-ethyl
    # Winner 2: propyl ... wait: pick two isomers with C9H10O2 that share complementary halves!
    # Winner 1: phenyl-CH2-O-C(=O)-CH3 (benzyl acetate, C9H10O2)
    # Winner 2: 4-methylphenyl-O-C(=O)-CH3? That's also C9H10O2!
    # Even simpler:
    #   Winner 1: CCOC(=O)c1ccccc1 (ethyl benzoate, C9H10O2) -> halves: [1*]CC (C2H5) + [1*]OC(=O)c1ccccc1 (C7H5O2)
    #   Winner 2: CCc1ccc(C(=O)O)cc1? Better: COC(=O)Cc1ccccc1 (methyl phenylacetate, C9H10O2)
    #   Wait: let's construct exact complementary isomers:
    #     W1 = CCC(=O)Oc1ccccc1 (phenyl propionate, C9H10O2): cut at C-O -> [1*]C(=O)CC (C3H5O) + [1*]Oc1ccccc1 (C6H5O)
    #     W2 = CC(=O)OCc1ccccc1 (benzyl acetate, C9H10O2): cut at O-C -> [1*]C(=O)C (C2H3O) + [1*]OCc1ccccc1 (C7H7O)
    #     W3 = Cc1ccccc1OC(=O)CC (o-tolyl propionate, C10H12O2) vs Cc1ccc(C)cc1OC(=O)C (C10H12O2)
    #   Let's use C10H12O2:
    #     W1 = CCC(=O)Oc1ccccc1C (o-tolyl propionate): [1*]C(=O)CC (C3H5O) + [1*]Oc1ccccc1C (C7H7O)
    #     W2 = CC(=O)OCCc1ccccc1 (phenethyl acetate): [1*]C(=O)C (C2H3O) + [1*]OCCc1ccccc1 (C8H9O)
    #     W3 = CCC(=O)OCc1ccccc1 (benzyl propionate, C10H12O2): [1*]C(=O)CC (C3H5O) + [1*]OCc1ccccc1 (C7H7O)
    #   Cutting W1 gives [1*]Oc1ccccc1C (C7H7O) and cutting W3 gives [1*]C(=O)CC (C3H5O), wait W1 already has C(=O)CC.
    #   Use W1 = CC(C)C(=O)Oc1ccccc1 (phenyl isobutyrate, C10H12O2): [1*]C(=O)C(C)C (C4H7O) + [1*]Oc1ccccc1 (C6H5O)
    #   Use W2 = CCCC(=O)Oc1ccc(O)cc1? No, same formula C10H12O2:
    #   W2 = CCCC(=O)Oc1ccccc1 (phenyl butyrate, C10H12O2): [1*]C(=O)CCC (C4H7O) + [1*]Oc1ccccc1 (C6H5O)
    #   W3 = CCC(=O)Oc1ccccc1C (o-tolyl propionate, C10H12O2)
    #   W4 = CC(=O)OC(C)c1ccccc1 (1-phenylethyl acetate, C10H12O2): [1*]OC(=O)C (C2H3O2) + [1*]C(C)c1ccccc1 (C8H9)
    #   W5 = COC(=O)CCc1ccccc1 (methyl 3-phenylpropanoate, C10H12O2): [1*]C(=O)OC (C2H3O2) + [1*]CCc1ccccc1 (C8H9)
    #   Crossover of W4 + W5 joins [1*]OC(=O)C (from W4) + [1*]CCc1ccccc1 (from W5) -> phenethyl acetate (C10H12O2)!
    elites = [
        "CC(=O)OC(C)c1ccccc1",
        "COC(=O)CCc1ccccc1",
    ]
    want = "C10H12O2"
    xprods = OP.crossover_exact_formula(elites, want)
    assert len(xprods) > 0
    for smi, op in xprods:
        assert op == "crossover_exact_formula"
        assert C.mol_formula(smi) == want
    # Specifically verify phenethyl acetate (CC(=O)OCCc1ccccc1) was created by combining W4's acetoxy + W5's phenethyl!
    expected = C.canonical_nostereo_smiles("CC(=O)OCCc1ccccc1")
    assert any(smi == expected for smi, _ in xprods)


def test_filter_and_dedup_excludes_seen_excluded_and_protected():
    smis = [("CCO", "relocate"), ("CCO", "alkene_shift"), ("CCC", "relocate"), ("CCCC", "relocate")]
    keys = C.batch_competition_keys([s for s, _ in smis], n_threads=2)
    k_cco, _, k_ccc, k_cccc = keys
    kept = OP.filter_and_dedup_candidates(
        smis,
        seen_keys={k_ccc},
        excluded_keys={k_cccc},
        protected_keys=set(),
        n_threads=2,
    )
    assert len(kept) == 1
    assert kept[0][0] == "CCO"
    assert kept[0][1] == k_cco

    # Protected key exclusion
    kept2 = OP.filter_and_dedup_candidates(
        smis,
        seen_keys=set(),
        excluded_keys=set(),
        protected_keys={k_cco},
        n_threads=2,
    )
    assert all(k != k_cco for _, k, _ in kept2)


# --------------------------------------------------------------------------- 2. Tier-1 & Tier-2 scoring helpers
def test_select_tier1_top_k_modes():
    e = np.array([1.0, 5.0, 2.0, np.nan, 4.0, 3.0])
    h = np.array([10.0, 1.0, 9.0, 8.0, 2.0, np.nan])
    for mode in ("union_75_25", "blend_85_15", "blend_50_50", "ens4_only"):
        idx = RS.select_tier1_top_k(e, h, 4, mode=mode)
        assert len(idx) == 4
        assert len(set(idx.tolist())) == 4
    # In union_75_25 with k=4: top 3 of ens4 = [1, 4, 5], plus top 1 unseen of h1 = [0]
    idx_u = RS.select_tier1_top_k(e, h, 4, mode="union_75_25")
    assert set(idx_u.tolist()) == {1, 4, 5, 0}


def test_compute_tier2_score_nan_safe():
    gl = np.array([0.8, 0.2, np.nan, 0.5])
    h2 = np.array([1.0, 0.0, 2.0, np.nan])
    t2 = RS.compute_tier2_score(gl, h2)
    assert np.all(np.isfinite(t2))
    assert t2[0] > t2[1]


# --------------------------------------------------------------------------- 3. Launcher safety gates
def test_launcher_session_and_pack_guards(tmp_path: Path):
    assert L.check_session("w16-w1a-glacier-search") == "w16-w1a-glacier-search"
    assert L.check_session("w16-w1a-glacier-search-r2") == "w16-w1a-glacier-search-r2"
    with pytest.raises(SystemExit):
        L.check_session("w16-haystack-recog")
    with pytest.raises(SystemExit):
        L.check_session("w16-w1b-core-3piece")
    with pytest.raises(SystemExit):
        L.check_session("arbitrary-session")

    # Pack with contains_answers=True must be rejected
    pack = tmp_path / "pack"
    pack.mkdir()
    pd.DataFrame({"query_id": [1], "dataset": ["d"], "molecule_id": ["m"]}).to_parquet(pack / "queries.parquet")
    pd.DataFrame({"query_id": [1], "key": ["k"], "smiles": ["CCO"]}).to_parquet(pack / "seeds_round0.parquet")
    uploads = tmp_path / "uploads.json"
    uploads.write_text("[]")
    (pack / "plan.json").write_text(json.dumps({"contains_answers": True}))
    with pytest.raises(SystemExit, match="contains_answers"):
        L.check_pack(pack, uploads)

    # Pack with forbidden column must be rejected
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False}))
    pd.DataFrame({"query_id": [1], "truth_smiles": ["CCO"]}).to_parquet(pack / "queries.parquet")
    with pytest.raises(SystemExit, match="forbidden label columns"):
        L.check_pack(pack, uploads)


def test_launcher_transient_error_fail_closed():
    assert L._is_transient_alloc_error(RuntimeError("Could not allocate Colab session: 503"))
    assert L._is_transient_alloc_error(RuntimeError("503 Service Unavailable"))
    assert not L._is_transient_alloc_error(RuntimeError("Remote job failed with exit code 1"))
    assert not L._is_transient_alloc_error(RuntimeError("Upload failed: connection reset"))
    assert not L._is_transient_alloc_error(RuntimeError("Could not allocate\nRemote job failed"))


def test_launcher_ladder_margins():
    plan = {"n_total_queries": 144}
    lad = L.ladder(plan, ["A100", "L4"], cap=L.CU_CAP_DEFAULT, prior_cu=0.0)
    assert len(lad) == 2
    for entry in lad:
        assert entry["try"] is True
        assert entry["budget_margin"] >= L.TIMEOUT_MARGIN
        assert entry["projected_cu"] <= L.CU_CAP_DEFAULT


# --------------------------------------------------------------------------- 4. Analyzer
def test_analyzer_rounds_rescues_and_blind_control():
    truth_df = pd.DataFrame(
        [
            {
                "query_id": 1,
                "dataset": "enveda_natural_products",
                "molecule_id": "m1",
                "stratum": "enveda",
                "is_formula_wall_4_10": False,
                "truth_key": "TRUTHKEY111111",
                "truth_smiles_canon": "CCO",
            }
        ]
    )
    scored_df = pd.DataFrame(
        [
            # Round 0 miss
            {
                "query_id": 1,
                "dataset": "enveda_natural_products",
                "molecule_id": "m1",
                "is_blind_control": False,
                "key": "DECOY000000001",
                "smiles": "COC",
                "formula": "C2H6O",
                "formula_key": 1,
                "round_found": 0,
                "operator": "seed:z9_a1_brics",
                "parent_key": "",
                "ens4": 0.1,
                "w13c1_h1_bce": 0.1,
                "glacier_v2": 0.30,
                "w13c1_h2": 0.2,
                "tier2_score": 0.1,
            },
            # Round 2 rescue via cyclize_unsat!
            {
                "query_id": 1,
                "dataset": "enveda_natural_products",
                "molecule_id": "m1",
                "is_blind_control": False,
                "key": "TRUTHKEY111111",
                "smiles": "CCO",
                "formula": "C2H6O",
                "formula_key": 1,
                "round_found": 2,
                "operator": "cyclize_unsat",
                "parent_key": "DECOY000000001",
                "ens4": 0.5,
                "w13c1_h1_bce": 0.4,
                "glacier_v2": 0.85,
                "w13c1_h2": 0.9,
                "tier2_score": 1.2,
            },
            # Blind control query (no rescue)
            {
                "query_id": 10001,
                "dataset": "enveda_natural_products",
                "molecule_id": "blind__m1",
                "is_blind_control": True,
                "key": "DECOY000000001",
                "smiles": "COC",
                "formula": "C2H6O",
                "formula_key": 1,
                "round_found": 0,
                "operator": "seed:z9_a1_brics",
                "parent_key": "",
                "ens4": 0.1,
                "w13c1_h1_bce": 0.1,
                "glacier_v2": 0.20,
                "w13c1_h2": 0.1,
                "tier2_score": 0.1,
            },
        ]
    )
    bmap = [{"blind_query_id": 10001, "target_query_id": 1}]
    res = AN.analyze_results(scored_df, truth_df, blind_map=bmap, n_rounds=3)
    assert res["monotonic_best_glacier_v2"] is True
    assert res["rounds"]["round_0"]["all"]["hit@1"] == 0
    assert res["rounds"]["round_1"]["all"]["hit@1"] == 0
    assert res["rounds"]["round_2"]["all"]["hit@1"] == 1
    assert res["rounds"]["round_3"]["enveda"]["hit@1"] == 1
    assert res["operator_attribution_rescues"] == {"cyclize_unsat": 1}
    assert res["spectrum_blind_control"]["n_blind_queries_checked"] == 1
    assert res["spectrum_blind_control"]["n_blind_rescues"] == 0


# --------------------------------------------------------------------------- 5. Round-2 audit blocker regression tests
def test_per_query_cache_cleared():
    class _DummyEns4:
        def __init__(self):
            self._s_vecs = {"CCO": [np.zeros(4)], "CCC": [np.ones(4)]}

        def clear_per_query_cache(self):
            self._s_vecs.clear()

    class _DummyGlacier:
        def __init__(self):
            self._pos_cache = {35.0: {"CCO": (np.zeros(1), np.zeros(1))}}
            self._neg_cache = {("[M-H]-", 35.0, "timsTOF"): {"CCO": (np.zeros(1), np.zeros(1))}}

        def clear_per_query_cache(self):
            self._pos_cache.clear()
            self._neg_cache.clear()

    class _DummyW13:
        def __init__(self):
            self._smi_cache = {"CCO": (np.zeros((2, 4)), np.zeros(4), np.zeros(661, dtype=np.uint8))}

    class _DummyFastH1:
        def __init__(self):
            self._fp_cache = {"CCO": np.zeros(5286, dtype=np.float32)}

        def clear_per_query_cache(self):
            self._fp_cache.clear()

    e, g, w, f = _DummyEns4(), _DummyGlacier(), _DummyW13(), _DummyFastH1()
    RS.clear_all_per_query_caches(e, g, w, f)
    assert len(e._s_vecs) == 0
    assert len(g._pos_cache) == 0
    assert len(g._neg_cache) == 0
    assert len(w._smi_cache) == 0
    assert len(f._fp_cache) == 0


def test_lazy_compkey_after_tier1():
    smis = [f"SMI_{i}" for i in range(500)]
    order = np.arange(500, dtype=np.int64)
    call_counts = {"n_total": 0}

    def _fake_key_fn(batch):
        call_counts["n_total"] += len(batch)
        return [f"KEY_{s}" for s in batch]

    # Mark top 5 as excluded/seen/protected, ask for keep_k=20
    acc_idx, acc_keys, n_checked = RS.select_finalists_lazy_compkey(
        smis,
        order,
        keep_k=20,
        seen_keys={"KEY_SMI_0", "KEY_SMI_1"},
        excluded_keys={"KEY_SMI_2", "KEY_SMI_3"},
        protected_keys={"KEY_SMI_4"},
        batch_size=64,
        key_fn=_fake_key_fn,
    )
    assert len(acc_idx) == 20
    assert len(acc_keys) == 20
    assert acc_idx[0] == 5
    assert acc_idx[-1] == 24
    # Must have evaluated ONLY 1 batch of 64 (NOT all 500!)
    assert n_checked == 64
    assert call_counts["n_total"] == 64


@pytest.mark.slow
def test_load_index_db_keys_uint64():
    # Large uint64 value (> 2**63 - 1) plus a real formula_key must not overflow Arrow int64
    fk_real = C.formula_key_of("C15H10O6")
    fk_high_u64 = (1 << 63) + 12345
    keys = C.load_index_db_keys([fk_real, fk_high_u64])
    assert isinstance(keys, set)
    assert len(keys) > 0
    rows = C.load_index_db_rows([fk_real, fk_high_u64])
    assert len(rows) > 0
    assert all(len(t) == 3 for t in rows[:5])


@pytest.mark.slow
def test_fast_h1_pool_uses_spawn_context(monkeypatch):
    import pipeline.fast_chem as fc
    from pipeline.glacier_search.fast_h1 import FastW13H1Scorer, batch_fp5286_float32

    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    fc.reset_load_cache()
    dummy_scorer = object()
    fh1 = FastW13H1Scorer(scorer=dummy_scorer, n_threads=2, use_mp_fallback=True)
    try:
        assert fh1._pool is not None
        assert fh1._pool._mp_context.get_start_method() == "spawn"
        smis = ["CCO", "CCC", "CCCC", "c1ccccc1"] * 10
        bits, ok = batch_fp5286_float32(smis, n_threads=2, pool=fh1._pool)
        assert bits.shape == (40, 5286)
        assert bool(ok.all())
        keys = RS._batch_compkeys_with_pool(smis[:12], n_threads=2, pool=fh1._pool)
        assert len(keys) == 12
        assert all(isinstance(k, str) and len(k) == 14 for k in keys)
    finally:
        fh1.close()
        assert fh1._pool is None
        monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
        fc.reset_load_cache()

