"""Unit and invariant tests for Track 3.5 deeper grounded generation & unified allocator."""
from __future__ import annotations

import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from pipeline.formula import rules
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import deep_reach_stage as DRS


def _make_known_rows(n: int = 10, *, promoted_ranks: set[int] | None = None) -> list[dict]:
    prom = promoted_ranks or set()
    rows = []
    for i in range(1, n + 1):
        sp = 30.0 - 2.0 * i
        prior = -3.0 - 0.5 * i
        fm = -0.25
        frag = 0.4
        ana = 0.2
        rows.append({
            "molecule_id": "mol-1",
            "rank": i,
            "key": f"KNOWNKEY{i:06d}",
            "smiles": "COc1ccc(C(=O)O)cc1",
            "formula_key": 12345,
            "formula_rank": 1,
            "score": prior + fm + (sp + frag + ana),
            "prior": prior,
            "formula": fm,
            "spectral": sp + frag + ana,
            "fragment": frag,
            "analogue": ana,
            "promoted": i in prom,
            "source": "index",
            "simulated": 0.5,
        })
    return rows


# ---------------------------------------------------------------------------
# 1. Two-step biosynthetic catalog & formula conservation
# ---------------------------------------------------------------------------

def test_two_step_catalog_nonempty_and_nonzero_deltas():
    assert len(DRG.TWO_STEP_DELTAS) >= 50
    for d12, pairs in DRG.TWO_STEP_BY_DELTA.items():
        assert any(x != 0 for x in d12), f"zero delta must not appear in TWO_STEP_BY_DELTA: {d12}"
        assert len(pairs) >= 1
        for d1, d2 in pairs:
            assert tuple(a + b for a, b in zip(d1, d2)) == d12
            assert d1 in DRG.CORE_2STEP_BY_DELTA
            assert d2 in DRG.CORE_2STEP_BY_DELTA


@pytest.mark.slow
def test_two_step_worker_formula_conservation_and_dedup():
    # Quercetin -> di-O-methylation (+C2H4) via (+CH2, +CH2)
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    nf_p = structures.neutral_form(quercetin)
    assert nf_p.drop is None
    p_counts = rules.unpack_keys([int(nf_p.formula_key)])[0]
    d_ch2 = VNG._delta(C=1, H=2)
    d12 = DRG._add_deltas(d_ch2, d_ch2)
    t_counts = p_counts + np.asarray(d12, dtype=np.int64)
    tfk = int(rules.pack_keys(t_counts)[0])

    parents = [{
        "target_fkey": tfk,
        "delta": d12,
        "parent_key": "REFJWTPEDVJJIY",
        "parent_smiles": quercetin,
        "parent_is_np": True,
        "modcos": 0.85,
        "n_matched": 6,
    }]
    mid, rows = DRG._generate_2step_for_molecule_worker(("m1", parents, {tfk: set()}, set(), 12, 4, 4))
    assert mid == "m1"
    assert len(rows) > 0
    for r in rows:
        nf = structures.neutral_form(r["smiles"])
        assert nf.drop is None
        assert int(nf.formula_key) == tfk
        assert r["key"] == structures.competition_key(r["smiles"])
        assert "+" in r["best_reaction"]

    # Condition A exclusion: exclude first generated key -> must disappear
    excl_key = rows[0]["key"]
    _, rows_excl = DRG._generate_2step_for_molecule_worker(("m1", parents, {tfk: {excl_key}}, set(), 12, 4, 4))
    assert excl_key not in {r["key"] for r in rows_excl}

    # Condition B exemption: exempt excl_key via deleted_keys -> must reappear
    _, rows_cond_b = DRG._generate_2step_for_molecule_worker(("m1", parents, {tfk: {excl_key}}, {excl_key}, 12, 4, 4))
    assert excl_key in {r["key"] for r in rows_cond_b}


# ---------------------------------------------------------------------------
# 2. Paired functional-group swap: exact formula + Murcko scaffold invariance
# ---------------------------------------------------------------------------

def test_paired_fg_swap_preserves_formula_and_murcko_scaffold():
    # Flavone with OMe + OH + Me substituents
    smi = "COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1C"
    prep = RG._prepare_seed(smi)
    assert prep is not None
    mol, kmol, fstr, chg, sr, bm, sy = prep
    seed_scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), canonical=True)
    seed_nf = structures.neutral_form(smi)

    out = DRG.gen_paired_fg_swap(mol, kmol, fstr, chg, sr, bm, sy, cap=30)
    assert len(out) > 0
    for csmi in out:
        cmol = Chem.MolFromSmiles(csmi)
        assert cmol is not None
        assert RG.is_simulable_mol(cmol)
        nf = structures.neutral_form(csmi)
        assert nf.drop is None
        assert int(nf.formula_key) == int(seed_nf.formula_key)
        cscaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(cmol), canonical=True)
        assert cscaf == seed_scaf


# ---------------------------------------------------------------------------
# 3. Unified Admission Policy: zero-harm, H_top1==0, kmax<=2, prior==0, sp_plus_f parity
# ---------------------------------------------------------------------------

def test_policy_validation_rejects_unsafe_params():
    with pytest.raises(ValueError, match="kmax"):
        DRS.UnifiedAdmissionPolicy(kmax=3).validate()
    with pytest.raises(ValueError, match="kmax"):
        DRS.UnifiedAdmissionPolicy(kmax=0).validate()
    with pytest.raises(ValueError, match="protect_top_m"):
        DRS.UnifiedAdmissionPolicy(protect_top_m=1).validate()
    with pytest.raises(ValueError, match="min_place"):
        DRS.UnifiedAdmissionPolicy(min_place=2).validate()
    with pytest.raises(ValueError, match="ordering weights"):
        DRS.UnifiedAdmissionPolicy(route_weight=-0.5).validate()


def test_admit_unified_guarantees_zero_top1_harm_and_protects_promoted():
    known = _make_known_rows(10, promoted_ranks={1, 4, 5})
    # Give generated candidates arbitrarily huge sp_plus_f and parent_modcos
    novels = [
        {
            "molecule_id": "mol-1",
            "key": f"NOVELKEY{i:06d}",
            "smiles": "COc1ccc(O)cc1",
            "formula_key": 12345,
            "has_vnp1": True,
            "has_vnp2": False,
            "has_regio": False,
            "parent_modcos": 0.99,
            "parent_n_matched": 8,
            "n_routes": 5,
            "sp_plus_f": 100.0 - i,
            "sp_neural": 100.25 - i,
            "formula": -0.25,
        }
        for i in range(5)
    ]
    pol = DRS.UnifiedAdmissionPolicy(kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True)
    merged = DRS.admit_unified_candidates(known, novels, pol, top_k=25)

    # Ranks 1..3 (min_place=4) MUST be untouched knowns -> H_top1 == 0.0000
    assert merged[0]["key"] == "KNOWNKEY000001"
    assert merged[1]["key"] == "KNOWNKEY000002"
    assert merged[2]["key"] == "KNOWNKEY000003"
    # Library-promoted knowns (ranks 4 & 5) MUST remain strictly ahead of all generated candidates
    assert merged[3]["key"] == "KNOWNKEY000004"
    assert merged[4]["key"] == "KNOWNKEY000005"

    gen_rows = [r for r in merged if r["is_generated"]]
    assert len(gen_rows) == 2  # hard kmax=2 cap
    for gr in gen_rows:
        assert gr["prior"] == 0.0
        assert gr["promoted"] is False
        assert gr["rank"] >= 6


def test_modcos_and_route_weight_never_boost_placement_against_knowns():
    known = _make_known_rows(10)
    # Known rank 4 has sp_plus_f = (30 - 8) - 0.25 = 21.75
    # Known rank 5 has sp_plus_f = (30 - 10) - 0.25 = 19.75
    # Novel candidate has sp_plus_f = 21.0 (beats rank 5 + margin=1.0? 21.0 > 19.75+1.0=20.75 -> YES;
    # beats rank 4 + margin=1.0? 21.0 > 21.75+1.0=22.75 -> NO!)
    # Even with huge parent_modcos=0.99 and n_routes=50, it MUST NOT pass rank 4!
    novel = [{
        "molecule_id": "mol-1",
        "key": "NOVELKEY000001",
        "smiles": "COc1ccc(O)cc1",
        "formula_key": 12345,
        "has_vnp1": True,
        "has_vnp2": True,
        "has_regio": True,
        "parent_modcos": 0.99,
        "parent_n_matched": 10,
        "n_routes": 50,
        "sp_plus_f": 21.0,
        "sp_neural": 21.25,
        "formula": -0.25,
    }]
    pol = DRS.UnifiedAdmissionPolicy(
        kmax=1, protect_top_m=2, min_place=4,
        vnp1_sp_margin=-10.0, sp_slot_margin=1.0,
        modcos_tier_weight=100.0, route_weight=50.0, multi_source_bonus=50.0,
    )
    merged = DRS.admit_unified_candidates(known, novel, pol, top_k=25)
    ranks = {r["key"]: r["rank"] for r in merged}
    assert ranks["KNOWNKEY000004"] == 4
    assert ranks["NOVELKEY000001"] == 5
    assert ranks["KNOWNKEY000005"] == 6
    # Verify raw score stored on generated candidate is NOT inflated by modcos/route_weight
    g_row = [r for r in merged if r["key"] == "NOVELKEY000001"][0]
    assert math.isclose(g_row["score"], 21.0, abs_tol=1e-12)
    assert g_row["prior"] == 0.0


def test_known_pure_sp_plus_f_parity():
    row = {
        "score": 29.647560,
        "prior": -3.792891,
        "formula": -0.253810,
        "spectral": 33.694261,
        "fragment": 0.850724,
        "analogue": 2.295599,
    }
    expected = (33.694261 - 0.850724 - 2.295599) + (-0.253810)
    assert math.isclose(DRS.known_pure_sp_plus_f(row), expected, abs_tol=1e-12)


def test_merge_three_sources_preserves_multi_source_convergence():
    v1 = {"m1": [{"molecule_id": "m1", "key": "K1", "smiles": "CCO", "formula_key": 1, "parent_modcos": 0.8, "parent_n_matched": 4, "n_routes": 1, "best_reaction": "o_methylation"}]}
    v2 = {"m1": [{"molecule_id": "m1", "key": "K1", "smiles": "CCO", "formula_key": 1, "parent_modcos": 0.7, "parent_n_matched": 3, "n_routes": 2, "best_reaction": "a+b"}]}
    rg = {"m1": [{"molecule_id": "m1", "key": "K1", "smiles": "CCO", "formula_key": 1, "n_routes": 3, "min_seed_rank": 1, "regio_subfamily": "regio_base"}]}
    merged = DRG.merge_three_sources(["m1"], v1, v2, rg)
    assert len(merged["m1"]) == 1
    r = merged["m1"][0]
    assert r["has_vnp1"] and r["has_vnp2"] and r["has_regio"]
    assert r["n_routes"] == 6
    assert math.isclose(r["parent_modcos"], 0.8)
    assert r["min_seed_rank"] == 1


# ---------------------------------------------------------------------------
# Wiring tests: PipelineConfig, profiles, mutual exclusion, live post-stage, CASMI lock
# ---------------------------------------------------------------------------


def test_config_deep_reach_options_and_mutual_exclusion():
    import pipeline.config as CFG

    # Default off
    default_cfg = CFG.PipelineConfig().validate()
    assert default_cfg.deep_reach is False
    assert default_cfg.virtual_np_kmax == 0

    # Extra deep_reach_* knobs require deep_reach=True
    with pytest.raises(ValueError, match="require --deep-reach"):
        CFG.PipelineConfig(deep_reach=False, deep_reach_kmax=1).validate()

    # Mutual exclusion with virtual_np_kmax > 0
    with pytest.raises(ValueError, match="mutually exclusive"):
        CFG.PipelineConfig(deep_reach=True, virtual_np_kmax=1).validate()

    # Bounds checks
    with pytest.raises(ValueError):
        CFG.PipelineConfig(deep_reach=True, deep_reach_kmax=3).validate()
    with pytest.raises(ValueError):
        CFG.PipelineConfig(deep_reach=True, deep_reach_min_place=2).validate()

    # Valid enabled config
    ok_cfg = CFG.PipelineConfig(deep_reach=True, deep_reach_kmax=2, deep_reach_min_place=4).validate()
    assert ok_cfg.deep_reach is True
    assert ok_cfg.deep_reach_kmax == 2
    assert ok_cfg.to_stage_kwargs()["deep_reach"] is True


def test_deep_reach_profiles_load_cleanly():
    import pipeline.config as CFG

    for pname, expect_bdn in (
        ("wave_d_s4_t1a_deep_reach", False),
        ("wave_d_s4_t1a_v2_t1c_deep_reach", True),
    ):
        for kmode in (False, True):
            pcfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=kmode)
            assert pcfg.deep_reach is True
            assert pcfg.virtual_np_kmax == 0
            assert pcfg.deep_reach_kmax == 2
            assert pcfg.deep_reach_min_place == 4
            assert pcfg.batch_delta_net is expect_bdn


def test_stage_run_rejects_deep_reach_with_virtual_np(tmp_path):
    from pipeline.isomer_rank import stage as rank_stage

    with pytest.raises(ValueError, match="mutually exclusive"):
        rank_stage.run(
            tmp_path / "cands",
            tmp_path / "spec.parquet",
            tmp_path / "out",
            deep_reach=True,
            virtual_np_kmax=1,
        )


def test_apply_deep_reach_post_stage_live_mock(tmp_path):
    import json
    import pyarrow as pa
    from pipeline.formula.rules import KEY_LAYOUT
    from pipeline.formula_to_isomer.index import INDEX_FILE, KEYS_FILE, RECORD_FILE, SCHEMA, STARTS_FILE
    from pipeline.isomer_rank import combiner
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    # Build a minimal valid formula_to_isomer index in tmp_path
    idx_dir = tmp_path / "mini_index"
    idx_dir.mkdir()
    # Known seed: ortho-cresol (Cc1ccccc1O), formula C7H8O
    fk = int(structures.neutral_form("Cc1ccccc1O").formula_key)
    cols_idx = {}
    for field in SCHEMA:
        if field.name == "key":
            cols_idx[field.name] = pa.array(["KNOWNSEED00001"], field.type)
        elif field.name == "smiles":
            cols_idx[field.name] = pa.array(["Cc1ccccc1O"], field.type)
        elif pa.types.is_boolean(field.type):
            cols_idx[field.name] = pa.array([False], field.type)
        elif pa.types.is_integer(field.type):
            cols_idx[field.name] = pa.array([0], field.type)
        elif pa.types.is_floating(field.type):
            cols_idx[field.name] = pa.array([0.0], field.type)
        else:
            cols_idx[field.name] = pa.array([""], field.type)
    idx_tbl = pa.table(cols_idx, schema=SCHEMA)
    with pa.OSFile(str(idx_dir / INDEX_FILE), "wb") as sink:
        with pa.ipc.new_file(sink, SCHEMA) as writer:
            writer.write_table(idx_tbl)
    np.save(idx_dir / KEYS_FILE, np.array([fk], dtype=np.uint64))
    np.save(idx_dir / STARTS_FILE, np.array([0, 1], dtype=np.int64))
    (idx_dir / RECORD_FILE).write_text(json.dumps({"versions": {"key_layout": KEY_LAYOUT}}), encoding="utf-8")

    # 6 known ranked rows for m1 (only rank 1 is Cc1ccccc1O, ranks 2..6 are simple placeholders)
    mids = ["m1"] * 6
    ranks = [1, 2, 3, 4, 5, 6]
    keys_list = ["KNOWNSEED00001", "KNOWNKEY000002", "KNOWNKEY000003", "KNOWNKEY000004", "KNOWNKEY000005", "KNOWNKEY000006"]
    smiles_list = ["Cc1ccccc1O", "CCO", "CCC", "CCCC", "CCCCC", "CCCCCC"]
    scores_list = [30.0, 28.0, 26.0, 20.0, 18.0, 16.0]
    ranked = pa.table(
        {
            "molecule_id": pa.array(mids, pa.string()),
            "rank": pa.array(ranks, pa.int32()),
            "key": pa.array(keys_list, pa.string()),
            "smiles": pa.array(smiles_list, pa.string()),
            "formula_key": pa.array([fk] * 6, pa.uint64()),
            "formula_rank": pa.array([1] * 6, pa.int32()),
            "score": pa.array(scores_list, pa.float64()),
            "prior": pa.array([0.0] * 6, pa.float64()),
            "formula": pa.array([0.0] * 6, pa.float64()),
            "spectral": pa.array(scores_list, pa.float64()),
            "fragment": pa.array([0.0] * 6, pa.float64()),
            "analogue": pa.array([0.0] * 6, pa.float64()),
            "library_cosine": pa.array([float("nan")] * 6, pa.float64()),
            "library_spectra": pa.array([0] * 6, pa.int32()),
            "promoted": pa.array([False] * 6, pa.bool_()),
            "source": pa.array(["index"] * 6, pa.string()),
            "simulated": pa.array([float("nan")] * 6, pa.float64()),
        },
        schema=RANKED_SCHEMA,
    )
    mt = pa.table(
        {
            "molecule_id": pa.array(["m1"], pa.string()),
            "status": pa.array(["ranked"], pa.string()),
            "isomer_status": pa.array(["ok"], pa.string()),
            "n_candidates": pa.array([6], pa.int32()),
            "n_guesses": pa.array([6], pa.int32()),
            "n_spectra": pa.array([1], pa.int32()),
            "n_with_reference": pa.array([0], pa.int32()),
            "n_promoted": pa.array([0], pa.int32()),
        },
        schema=MOLECULE_SCHEMA,
    )

    def _mock_scorer(flat_novels, *, rk_stats=None, comb_offsets=None):
        # High pure-spectral score (35.0) so novel regioisomer beats rank 4 (20.0) + margin (1.0)
        return np.full(len(flat_novels), 35.0, dtype=np.float64), np.full(len(flat_novels), 0.75, dtype=np.float64)

    cfg = combiner.configure("formula-only", ["m1"], 1.0 / 3.0, log=lambda *_: None)
    opts = {
        "deep_reach": True,
        "deep_reach_kmax": 2,
        "deep_reach_min_place": 4,
        "deep_reach_min_vnp1_modcos": 0.65,
        "deep_reach_min_vnp2_modcos": 0.68,
        "deep_reach_vnp1_sp_margin": -2.0,
        "deep_reach_vnp2_sp_margin": -1.0,
        "deep_reach_regio_sp_margin": 1.5,
        "deep_reach_sp_slot_margin": 1.0,
    }
    new_ranked, new_mt, tel = DRS.apply_deep_reach_post_stage(
        ranked=ranked,
        mt=mt,
        molecules=["m1"],
        mol=np.zeros(6, dtype=np.int64),
        keys=pa.array(keys_list, pa.string()),
        col={"formula_key": np.full(6, fk, np.uint64), "formula_rank": np.ones(6, np.int64)},
        kept=np.arange(6, dtype=np.int64),
        s={"spectral": np.array(scores_list, np.float64), "formula": np.zeros(6, np.float64)},
        term=np.zeros(6, np.float64),
        short=None,
        spec={},
        spectra_path=tmp_path / "unused.parquet",
        c_record={},
        cfg=cfg,
        opts=opts,
        reference=None,
        mode_hide=None,
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        cv2_new_sp_short=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=None,
        raw_glacier_before_iceberg=None,
        raw_fl_v1_short=None,
        raw_fl_v2_short=None,
        raw_ice_short=None,
        eff_neg_null_energy="35ev",
        keep=25,
        processes=1,
        index_path=idx_dir,
        virtual_scorer_fn=_mock_scorer,
        log=lambda *_: None,
    )
    assert new_ranked.schema == RANKED_SCHEMA
    assert new_mt.schema == MOLECULE_SCHEMA
    df = new_ranked.to_pandas()
    gen = df[df["source"].str.startswith("deep_reach")]
    assert 1 <= len(gen) <= 2
    assert int(gen["rank"].min()) >= 4
    assert (gen["prior"] == 0.0).all()
    assert (~gen["promoted"]).all()
    # Ranks 1..3 untouched
    assert df[df["rank"] <= 3]["key"].tolist() == keys_list[:3]
    assert tel["enabled"] is True
    assert tel["n_admitted"] == len(gen)


def test_eval_casmi_lao_strict_lock(tmp_path):
    from pipeline.results.track3_deep_reach import eval_casmi_lao as ECL

    pass_rec = tmp_path / "pass.md"
    pass_rec.write_text("Pre-CASMI review\nVERDICT: PASS\n", encoding="utf-8")
    blocked_rec = tmp_path / "blocked.md"
    blocked_rec.write_text("VERDICT: BLOCKED\n", encoding="utf-8")

    # Refuses CASMI without --casmi-locked
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        ECL.enforce_strict_casmi_lock(["casmi2022_transfer"], casmi_locked=False, reviewer_pass_record=pass_rec)
    # Refuses CASMI without PASS record
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        ECL.enforce_strict_casmi_lock(["casmi2022_transfer"], casmi_locked=True, reviewer_pass_record=None)
    # Refuses CASMI with BLOCKED record
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        ECL.enforce_strict_casmi_lock(["casmi2017"], casmi_locked=True, reviewer_pass_record=blocked_rec)
    # Accepts CASMI only with BOTH --casmi-locked AND valid PASS record
    ECL.enforce_strict_casmi_lock(["casmi2022_transfer", "casmi2017"], casmi_locked=True, reviewer_pass_record=pass_rec)

