"""Unit tests for Track O1 live wiring of W1-A v2 search (`pipeline.c3_placer.live_glacier_search`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pipeline.c3_placer import episodes as EP
from pipeline.c3_placer import features as FE
from pipeline.c3_placer import live_glacier_search as LGS
from pipeline.c3_placer import live_stage as LS
from pipeline.c3_placer import model as M
from pipeline.c3_placer import placement as P
from pipeline.formula import rules
from pipeline.glacier_search import adaptive_router as AR
from pipeline.paths import ROOT

POLICY_PATH = ROOT / "pipeline" / "results" / "w16_o5_adaptive_routing" / "routing_policy_v1.json"
CFG_RANK13 = ROOT / "pipeline" / "results" / "w16_o1_live_w1a_sub" / "c3_placer_sub2_w1a_r1_rank13.json"
CFG_RANK23 = ROOT / "pipeline" / "results" / "w16_o1_live_w1a_sub" / "c3_placer_sub2_w1a_r1_rank23.json"


def _fk_of(formula: str) -> int:
    counts = rules.parse_formula(formula)
    assert counts is not None
    return int(rules.pack_keys(np.asarray([counts], dtype=np.int64))[0])


class _FakeScorerBundle:
    """Deterministic lightweight Tier-1 + Tier-2 scorer for unit tests (zero model weights)."""

    def __init__(self, *, fail_mol: str | None = None, step_clock=None, step_clock_t1=None) -> None:
        self.fail_mol = fail_mol
        self.step_clock = step_clock
        self.step_clock_t1 = step_clock_t1
        self.scored_mols: list[str] = []
        self.cleared_count = 0

    def score_tier1(self, mid: str, smiles, formula_strs):
        if mid == self.fail_mol:
            raise RuntimeError(f"injected failure on {mid}")
        if self.step_clock_t1 is not None:
            self.step_clock_t1(len(smiles))
        n = len(smiles)
        e = np.array([float(len(s) % 17) / 17.0 for s in smiles], dtype=np.float64)
        h = np.array([float(sum(ord(c) for c in s) % 23) / 23.0 for s in smiles], dtype=np.float64)
        return e, h

    def score_tier2(self, mid: str, smiles):
        if mid == self.fail_mol:
            raise RuntimeError(f"injected failure on {mid}")
        self.scored_mols.append(mid)
        if self.step_clock is not None:
            self.step_clock(len(smiles))
        gl = np.array([0.5 + 0.01 * (sum(ord(c) for c in s) % 31) for s in smiles], dtype=np.float64)
        h2 = np.array([0.4 + 0.01 * (len(s) % 19) for s in smiles], dtype=np.float64)
        h1 = np.array([0.2 + 0.01 * (i % 13) for i in range(len(smiles))], dtype=np.float64)
        return gl, h2, h1

    def clear_per_query_cache(self) -> None:
        self.cleared_count += 1


class _FakeIdx:
    def __init__(self, keys_by_fk: dict[int, list[str]]) -> None:
        self.keys_by_fk = keys_by_fk

    def entries(self, fk: int):
        return {"key": pa.array(self.keys_by_fk.get(int(fk), []), type=pa.string())}


def _make_frame_and_pre(mid: str, fk: int, smi: str, key: str, *, score: float, margin: float, promoted: bool,
                        glacier_v2: float, flare_v2: float):
    pre_rows = [
        {"molecule_id": mid, "rank": 1, "key": key, "smiles": smi, "formula_key": fk, "formula_rank": 1,
         "score": score, "formula": 0.0, "promoted": promoted, "simulated": glacier_v2},
        {"molecule_id": mid, "rank": 2, "key": key + "_2", "smiles": smi, "formula_key": fk, "formula_rank": 1,
         "score": score - margin, "formula": 0.0, "promoted": False, "simulated": glacier_v2 - 0.1},
    ]
    df = pd.DataFrame([
        {"cand": 0, "key": key, "formula_key": fk, "formula_llr": -0.1, "prior": 0.0, "in_shortlist": True,
         "lib": np.nan, "glacier_v2": glacier_v2, "flare_v1": 0.5, "flare_v2": flare_v2, "iceberg_bf": np.nan,
         "cos_ens4": 0.5},
        {"cand": 1, "key": key + "_2", "formula_key": fk, "formula_llr": -0.1, "prior": 0.0, "in_shortlist": True,
         "lib": np.nan, "glacier_v2": glacier_v2 - 0.1, "flare_v1": 0.4, "flare_v2": flare_v2 - 0.1,
         "iceberg_bf": np.nan, "cos_ens4": 0.4},
    ])
    return df, pre_rows


# ----------------------------------------------------------------------------- 1. Routing & hard safety gate


def test_routing_tier0_skip_and_promoted_hard_gate(tmp_path):
    fk = _fk_of("C10H12O2")
    # m_prom: promoted=True -> MUST be Tier 0 SKIP even with low score
    df_p, pre_p = _make_frame_and_pre("m_prom", fk, "CC(=O)OCc1ccccc1", "KEY_PROM",
                                      score=5.0, margin=0.1, promoted=True, glacier_v2=0.2, flare_v2=0.5)
    # m_hi: high-confidence DB hit -> Tier 0 SKIP
    df_h, pre_h = _make_frame_and_pre("m_hi", fk, "CC(=O)OCc1ccccc1", "KEY_HI",
                                      score=35.0, margin=8.0, promoted=False, glacier_v2=0.92, flare_v2=0.95)
    # m_low: low-confidence DB hit -> Tier 2 DEEP
    df_l, pre_l = _make_frame_and_pre("m_low", fk, "CC(=O)OCc1ccccc1", "KEY_LOW",
                                      score=10.0, margin=0.1, promoted=False, glacier_v2=0.25, flare_v2=0.70)
    # m_empty: empty DB -> Tier 2 DEEP
    df_e = pd.DataFrame(columns=["cand", "key", "formula_key", "formula_llr", "prior", "in_shortlist",
                                 "lib", "glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "cos_ens4"])

    policy, _ = LGS.load_routing_policy(POLICY_PATH)
    _, decs = LGS.route_live_batch(
        ["m_prom", "m_hi", "m_low", "m_empty"],
        {"m_prom": pre_p, "m_hi": pre_h, "m_low": pre_l, "m_empty": []},
        {"m_prom": df_p, "m_hi": df_h, "m_low": df_l, "m_empty": df_e},
        policy,
    )
    by_id = {d.query_id: d for d in decs}
    assert by_id["m_prom"].tier == AR.TIER_SKIP
    assert by_id["m_prom"].reason == "hard_gate_promoted"
    assert by_id["m_hi"].tier == AR.TIER_SKIP
    assert by_id["m_low"].tier == AR.TIER_DEEP
    assert by_id["m_empty"].tier == AR.TIER_DEEP

    # Run generate() with only promoted + high-confidence -> ZERO search rows, ZERO scorer calls
    fake_bundle = _FakeScorerBundle()
    rows, info = LGS.generate(
        {"routing_policy_file": str(POLICY_PATH), "budget_minutes": 10.0},
        molecules=["m_prom", "m_hi"],
        frames={"m_prom": df_p, "m_hi": df_h},
        pre={"m_prom": pre_p, "m_hi": pre_h},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=fake_bundle,
    )
    assert rows == {}
    assert info["routed_executed"] == 0
    assert info["tier_counts"]["SKIP"] == 2
    assert fake_bundle.scored_mols == []


# ----------------------------------------------------------------------------- 2. Budget scaling & deadline enforcement


def test_budget_scaling_n400_and_n4000():
    # Simulate N=400 and N=4,000 mixed batches under 150 min budget
    for n_total in (400, 4000):
        decs = []
        for i in range(n_total):
            r = i % 4
            if r == 0:
                t = AR.TIER_DEEP
                u = 0.85
            elif r == 1:
                t = AR.TIER_STANDARD
                u = 0.55
            else:
                t = AR.TIER_SKIP
                u = 0.1
            decs.append(AR.RouteDecision(f"q{i:04d}", t, AR.TIER_NAMES[t], 1.0 - 2.0 * u, u, "sim"))
        bcfg = AR.BudgetConfig(
            target_minutes=150.0,
            ms_per_candidate=18.0,
            fixed_query_overhead_s=2.0,
            tier2_multiplier=600.0 / 270.0,
            min_cands_routed=40,
            max_cands_per_query=600,
        )
        plan = AR.allocate_batch_budgets(decs, bcfg)
        assert plan.projected_total_minutes <= 150.0 + 1e-6
        assert plan.n_queries == n_total
        assert plan.n_deep > 0
        if n_total == 4000:
            # Must scale widths down cleanly rather than blowing budget
            assert plan.tier2_cands <= 600
            assert plan.projected_total_minutes <= 150.0


def test_wall_clock_deadline_early_stop(tmp_path):
    fk = _fk_of("C10H12O2")
    mids = [f"m{i}" for i in range(4)]
    frames, pre = {}, {}
    for m in mids:
        df, pr = _make_frame_and_pre(m, fk, "CC(=O)OCc1ccccc1", f"K_{m}",
                                     score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
        frames[m] = df
        pre[m] = pr

    now = [0.0]

    def _step(_n_cands: int) -> None:
        # Advance clock past the 1-minute budget after the first molecule finishes
        now[0] += 120.0

    fake_bundle = _FakeScorerBundle(step_clock=_step)
    rows, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
            "deep": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "standard": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
        },
        molecules=mids,
        frames=frames,
        pre=pre,
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=fake_bundle,
        _clock=lambda: now[0],
    )
    assert info["routed_executed"] == 1
    assert info["stopped_by_deadline"] >= 3
    assert len(rows) <= 1


# ----------------------------------------------------------------------------- 3. BRICS recombination & exclusions


def test_brics_recombination_and_emulate_exclusion(tmp_path):
    # Two esters: propyl benzoate (C10H12O2) and methyl phenylacetate (C9H10O2)
    # Recombining phenyl-C(=O)- + -OCH3 -> methyl benzoate (C8H8O2)!
    fk_target = _fk_of("C8H8O2")
    parents = [
        {"parent_rank": 1, "parent_key": "PAR1", "parent_smiles": "CCCOC(=O)c1ccccc1",
         "parent_modcos": 0.82, "parent_n_matched": 12},
        {"parent_rank": 2, "parent_key": "PAR2", "parent_smiles": "COC(=O)Cc1ccccc1",
         "parent_modcos": 0.77, "parent_n_matched": 10},
    ]
    recomb = LGS.brics_exact_formula_recombine(parents, [(fk_target, -0.2)], max_per_formula=100)
    smis = {r["smiles"] for r in recomb}
    assert "COC(=O)c1ccccc1" in smis  # methyl benzoate exact formula C8H8O2!

    # Now verify full-index exclusion & emulate delete_known
    mb_key = LGS.batch_competition_keys(["COC(=O)c1ccccc1"], n_threads=1)[0]
    assert mb_key

    df, pre_rows = _make_frame_and_pre("m1", fk_target, "O=Cc1ccc(O)cc1", "KEY_SHORT",
                                       score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    shared_parents = {
        "parent_top_by_mol": {
            "m1": [
                {"rank": 1, "parent_ik14": "PAR1", "parent_smiles": "CCCOC(=O)c1ccccc1",
                 "parent_formula_key": _fk_of("C10H12O2"), "score_modcos": 0.82, "n_matched": 12, "score_hybrid": 0.8},
                {"rank": 2, "parent_ik14": "PAR2", "parent_smiles": "COC(=O)Cc1ccccc1",
                 "parent_formula_key": _fk_of("C9H10O2"), "score_modcos": 0.77, "n_matched": 10, "score_hybrid": 0.75},
            ]
        }
    }
    # Without delete_known: mb_key is in index -> MUST be excluded
    rows_excl, _ = LGS.generate(
        {"routing_policy_file": str(POLICY_PATH), "budget_minutes": 10.0,
         "deep": {"r0_keep": 20, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                  "top_formulas": 1, "k_parents": 10, "top_k": 12}},
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({fk_target: [mb_key]})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        shared_ctx=shared_parents,
        _scorer_bundle=_FakeScorerBundle(),
    )
    assert mb_key not in {r["key"] for r in rows_excl.get("m1", [])}

    # With emulate_file delete_known=[mb_key]: mb_key is now allowed!
    emu_path = tmp_path / "emulate.json"
    emu_path.write_text(json.dumps({"m1": {"delete_known": [mb_key], "exclude_parent": []}}))
    rows_del, info_del = LGS.generate(
        {"routing_policy_file": str(POLICY_PATH), "budget_minutes": 10.0, "emulate_file": str(emu_path),
         "deep": {"r0_keep": 20, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                  "top_formulas": 1, "k_parents": 10, "top_k": 12}},
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({fk_target: [mb_key]})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        shared_ctx=shared_parents,
        _scorer_bundle=_FakeScorerBundle(),
    )
    assert info_del["reused_parent_retrieval"] is True
    assert mb_key in {r["key"] for r in rows_del.get("m1", [])}


# ----------------------------------------------------------------------------- 4. Native vs Python fallback parity


def test_native_vs_python_fallback_parity():
    smis = ["COC(=O)c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "COc1ccc(C=O)cc1"]
    native_keys = LGS.batch_competition_keys(smis, n_threads=2)

    # Run in subprocess with MASS_SPEC_DISABLE_FAST_CHEM=1 to verify pure-Python fallback
    code = (
        "import json; from pipeline import fast_chem; "
        "from pipeline.c3_placer import live_glacier_search as LGS; "
        "from pipeline.tier1_fast import mutator as T1M; "
        "assert not fast_chem.is_available(); "
        f"ks = LGS.batch_competition_keys({smis!r}, n_threads=1); "
        "m = T1M.mutate_seeds(['COC(=O)c1ccccc1'], max_products_per_seed=20, n_threads=1); "
        "print(json.dumps({'keys': ks, 'n_mut': len(m['smiles'])}))"
    )
    env = {**os.environ, "MASS_SPEC_DISABLE_FAST_CHEM": "1", "PYTHONPATH": str(ROOT)}
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    res = json.loads(out.strip())
    assert res["keys"] == native_keys
    assert res["n_mut"] > 0


# ----------------------------------------------------------------------------- 5. Per-molecule isolation & fail_open


def test_per_molecule_isolation(tmp_path):
    fk = _fk_of("C10H12O2")
    df1, pre1 = _make_frame_and_pre("m_fail", fk, "CC(=O)OCc1ccccc1", "K1",
                                    score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    df2, pre2 = _make_frame_and_pre("m_ok", fk, "CC(=O)OCc1ccccc1", "K2",
                                    score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    bundle = _FakeScorerBundle(fail_mol="m_fail")
    rows, info = LGS.generate(
        {"routing_policy_file": str(POLICY_PATH), "budget_minutes": 10.0,
         "deep": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                  "top_formulas": 1, "k_parents": 10, "top_k": 6}},
        molecules=["m_fail", "m_ok"],
        frames={"m_fail": df1, "m_ok": df2},
        pre={"m_fail": pre1, "m_ok": pre2},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=bundle,
    )
    assert "m_fail" in info["molecules_skipped"]
    assert "m_fail" not in rows
    assert len(rows.get("m_ok", [])) > 0
    assert bundle.cleared_count >= 2


# ----------------------------------------------------------------------------- 6. Bundle files & Kaggle dry-run


def test_bundle_files_and_kaggle_dry_run():
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    for cfg_path in (CFG_RANK13, CFG_RANK23):
        files = LS.bundle_files(cfg_path)
        names = [f.name for f in files]
        assert len(names) == len(set(names))
        assert cfg_path.name in names
        assert "c3_placer_gpu_p2_twohop_v2.pt" in names
        assert "w15_ma1a_joint_rxn_ema.pt" in names
        assert "routing_policy_v1.json" in names

    for prof in ("w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23"):
        pcfg = CFG.PipelineConfig.from_profile(prof)
        bfiles = KU.c3_placer_bundle_files(pcfg)
        bnames = [spec.split(":", 1)[1] for spec in bfiles]
        assert len(bnames) == len(set(bnames))
        assert "routing_policy_v1.json" in bnames
        assert "c3_placer_gpu_p2_twohop_v2.pt" in bnames
        assert "w15_ma1a_joint_rxn_ema.pt" in bnames
        assert KU.fast_chem_native_path() is not None
        # Verify notebook_source rendering with c3_placer_config stack option (NO upload!)
        src = KU.notebook_source(
            weights=pcfg.weights,
            stack_options={"c3_placer_config": Path(pcfg.c3_placer_config).name},
        )
        assert Path(pcfg.c3_placer_config).name in src


# ----------------------------------------------------------------------------- 7. C3Placer episode integration


def test_c3_placer_other_episode_and_pool_integration(tmp_path):
    fk = _fk_of("C8H8O2")
    df, pre_rows = _make_frame_and_pre("m1", fk, "O=Cc1ccc(O)cc1", "K_KNOWN_1",
                                       score=12.0, margin=0.2, promoted=False, glacier_v2=0.4, flare_v2=0.7)
    rep, raw_sp = LS.build_rep("m1", df, pre_rows, pre_rows, [], np.array([1.0, 0.8]))
    other_rows = [
        {"key": "K_OTHER_1", "smiles": "COC(=O)c1ccccc1", "formula_key": fk, "formula_rank": 1,
         "formula_llr": -0.1, "sp_neural": 2.5, "glacier_v2": 0.78, "flare_v1": 0.7, "flare_v2": 0.88,
         "iceberg_bf": np.nan, "ranker_z": 1.8, "edit_hops": 2.0, "n_routes": 2.0,
         "parent_modcos": 0.82, "parent_n_matched": 12.0, "min_parent_rank": 1.0,
         "gen_h2": 0.85, "gen_h1_z": 1.2},
    ]
    q, c = EP.build_episode(
        rep, condition=LS.LIVE_CONDITION, episode_id="live:m1", cluster_id="m1", fold="live",
        raw_sp=raw_sp, w13c1={}, w13c1_novel={}, other_pools={"other": other_rows},
        query_meta={"neutral_mass": 136.05, "n_spectra": 2.0, "has_pos": True, "has_neg": False},
        m_reach=12, m_other=12, n_known=5, reach_order="sp_neural",
    )
    cands = pd.DataFrame(c)
    cands["dataset"] = "live"
    cands["molecule_id"] = "m1"
    queries = pd.DataFrame([q])
    assert "other" in set(cands["source"])

    # Run through real checkpoint forward pass + placement + generated_pool_table
    cfg = LS.load_config(CFG_RANK13)
    model, _ = M.load_checkpoint(cfg["checkpoint"])
    import torch

    with torch.no_grad():
        batch = FE.collate(queries, cands)
        out = model(batch)
        probs = torch.softmax(out["logits"], -1)[0, 1 : 1 + len(batch["keys"][0])].numpy()
        adm = float(torch.sigmoid(out["admit"])[0])
    assert np.all(np.isfinite(probs))
    assert 0.0 <= adm <= 1.0

    prob_map = dict(zip(batch["keys"][0], probs.tolist()))
    fin = P.place(rep["base"], prob_map, ["K_OTHER_1"], cfg["policy"], promoted_keys=[], p_admit=adm)
    assert len(fin) >= 2

    ep_rows = [
        {"molecule_id": "m1", "key": "K_OTHER_1", "smiles": "COC(=O)c1ccccc1", "source": "other",
         "p_live": prob_map["K_OTHER_1"], "sp_neural": 2.5, "is_novel": True}
    ]
    tbl, st = LS.generated_pool_table(
        ep_rows, molecules=["m1"], frames={"m1": df}, episode_mols={"m1"},
        novels_by_mol={}, plug={"other": {"m1": other_rows}},
    )
    assert st["rows"] == 1
    assert tbl.column("source").to_pylist() == ["other"]
    pool_path = LS.write_generated_pool(tmp_path, tbl)
    assert pool_path.is_file()


# ----------------------------------------------------------------------------- 8. Default-OFF config parity


def test_other_disabled_excluded_from_active_generators(tmp_path):
    raw = json.loads(CFG_RANK13.read_text())
    raw["generators"]["other"]["enabled"] = False
    p = tmp_path / "cfg_other_off.json"
    p.write_text(json.dumps(raw))
    loaded = LS.load_config(p)
    assert "twohop" in loaded["generators"]
    assert "other" not in loaded["generators"]


# ----------------------------------------------------------------------------- 9. Review r1 regression tests (7 fixes)


def test_kaggle_ens4_path_resolution_without_inputs(tmp_path, monkeypatch):
    """Fix #1: resolve_ens4_paths finds all 4 checkpoints in Kaggle ranker dir even when local RANKER_DIR is absent."""
    from pipeline.tier1_fast import scorer as T1S

    fake_ranker_dir = tmp_path / "kaggle_ranker"
    fake_ranker_dir.mkdir()
    for name in T1S.ENS4_RANKER_FILES:
        (fake_ranker_dir / name).write_bytes(b"stub")
    sub_ckpt = fake_ranker_dir / "w13c1_subformula_v2_last.pt"
    sub_ckpt.write_bytes(b"stub")

    # Point default_ens4_paths to a nonexistent directory so local fallback cannot mask a bug
    missing_dir = tmp_path / "nonexistent_ranker"
    monkeypatch.setattr(T1S, "default_ens4_paths", lambda folder=None: tuple(missing_dir / n for n in T1S.ENS4_RANKER_FILES))

    resolved = LGS.resolve_ens4_paths({"subformula_ranker_file": str(sub_ckpt)})
    assert len(resolved) == len(T1S.ENS4_RANKER_FILES)
    assert all(p.parent == fake_ranker_dir and p.is_file() for p in resolved)

    resolved2 = LGS.resolve_ens4_paths({"ranker": str(fake_ranker_dir)})
    assert resolved2 == resolved


def test_inner_loop_deadline_no_overrun(tmp_path):
    """Fix #2: 120s budget with 60s/chunk stops mid-molecule at <= 120s (never overruns to 240s)."""
    fk = _fk_of("C10H12O2")
    df, pr = _make_frame_and_pre("m0", fk, "CC(=O)OCc1ccccc1", "K_m0",
                                 score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    now = [0.0]

    def _step(_n_cands: int) -> None:
        now[0] += 60.0

    fake_bundle = _FakeScorerBundle(step_clock=_step)
    rows, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "policy_name": "r50",
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
            "score_chunk_size": 4,
            "deep": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "standard": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
        },
        molecules=["m0"],
        frames={"m0": df},
        pre={"m0": pr},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=fake_bundle,
        _clock=lambda: now[0],
    )
    assert now[0] <= 120.0
    assert info["stopped_by_deadline"] >= 1


def test_spec_cache_cleared_between_molecules():
    """Fix #3: clear_per_query_cache clears FastW13H1Scorer._spec_cache as well as _fp_cache."""
    class _DummyGlacier:
        def clear_per_query_cache(self):
            pass

    class _DummyFastH1:
        def __init__(self):
            self._fp_cache = {"CCO": np.zeros(1)}
            self._spec_cache = {("m1", "C2H6O"): {"mean_fp_logits": np.zeros(1)}}

        def clear_per_query_cache(self):
            self._fp_cache.clear()

    class _DummyW13:
        def __init__(self):
            self._smi_cache = {"CCO": 1}

    b = object.__new__(LGS._LiveTier1AndTier2Bundle)
    b.glacier = _DummyGlacier()
    b.fast_h1 = _DummyFastH1()
    b.w13 = _DummyW13()
    b.clear_per_query_cache()
    assert len(b.fast_h1._fp_cache) == 0
    assert len(b.fast_h1._spec_cache) == 0
    assert len(b.w13._smi_cache) == 0


def test_t4_sm75_selects_fp16_never_emulated_bf16(monkeypatch):
    """Fix #4: T4 SM 7.5 selects 'fp16' even when torch.cuda.is_bf16_supported() returns True (emulated)."""
    import torch

    monkeypatch.delenv("MASS_SPEC_BIT_EXACT", raising=False)
    monkeypatch.delenv("MASS_SPEC_DISABLE_FP16", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **kw: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    assert LGS.resolve_tier1_cuda_precision("cuda") == "fp16"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    assert LGS.resolve_tier1_cuda_precision("cuda") == "bf16"


def test_unknown_routing_policy_name_raises():
    """Fix #5: unknown policy_name raises ValueError (zero silent fallback); r50 loads cleanly."""
    pol, src = LGS.load_routing_policy(POLICY_PATH, policy_name="r50")
    assert "r50" in pol.name
    assert "r50" in src
    with pytest.raises(ValueError, match="Unknown routing policy_name"):
        LGS.load_routing_policy(POLICY_PATH, policy_name="r65")


def test_halogen_formula_hill_order_brics():
    """Fix #7: _fstr uses RDKit Hill order (C8H7FO2, not C8H7O2F) so halogenated BRICS recombination works."""
    fk = _fk_of("C8H7FO2")
    assert LGS._fstr(fk) == "C8H7FO2"
    parents = [
        {"parent_rank": 1, "parent_key": "P1", "parent_smiles": "CCCOC(=O)c1ccc(F)cc1",
         "parent_modcos": 0.85, "parent_n_matched": 12},
        {"parent_rank": 2, "parent_key": "P2", "parent_smiles": "COC(=O)Cc1ccccc1",
         "parent_modcos": 0.78, "parent_n_matched": 10},
    ]
    recomb = LGS.brics_exact_formula_recombine(parents, [(fk, -0.1)], max_per_formula=100)
    smis = {r["smiles"] for r in recomb}
    assert "COC(=O)c1ccc(F)cc1" in smis  # methyl 4-fluorobenzoate (C8H7FO2)!


# ----------------------------------------------------------------------------- 10. Review r2 regression tests


def test_deadline_10s_setup_plus_60s_chunks_never_overruns(tmp_path):
    """r2 Fix #1a: 10s setup + 60s/chunk under 120s budget MUST stop at <= 120s (never 130s or 240s)."""
    fk = _fk_of("C10H12O2")
    df, pr = _make_frame_and_pre("m0", fk, "CC(=O)OCc1ccccc1", "K_m0",
                                 score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    now = [0.0]
    calls = [0]

    def _clock() -> float:
        # Simulate 10s spent during initial setup/routing before first scoring chunk
        if calls[0] == 1:
            now[0] = 10.0
        calls[0] += 1
        return now[0]

    def _step(_n_cands: int) -> None:
        now[0] += 60.0

    fake_bundle = _FakeScorerBundle(step_clock=_step)
    _, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "policy_name": "r50",
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
            "score_chunk_size": 4,
            "deep": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "standard": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
        },
        molecules=["m0"],
        frames={"m0": df},
        pre={"m0": pr},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=fake_bundle,
        _clock=_clock,
    )
    assert now[0] <= 120.0, f"Overran 120s budget: elapsed={now[0]}s"
    assert info["stopped_by_deadline"] >= 1


def test_deadline_slow_setup_and_brics_stops_early(tmp_path):
    """r2 Fix #1b: deadline expiry during setup or BRICS seed assembly stops immediately with 0 scorer calls."""
    fk = _fk_of("C8H8O2")
    df, pr = _make_frame_and_pre("m0", fk, "O=Cc1ccc(O)cc1", "K_m0",
                                 score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
    now = [0.0]
    ticks = [0]

    def _clock() -> float:
        ticks[0] += 1
        # Expire deadline during initial setup (second clock read)
        if ticks[0] >= 2:
            now[0] = 200.0
        return now[0]

    fake_bundle = _FakeScorerBundle()
    rows, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "policy_name": "r50",
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
        },
        molecules=["m0"],
        frames={"m0": df},
        pre={"m0": pr},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=fake_bundle,
        _clock=_clock,
    )
    assert rows == {}
    assert fake_bundle.scored_mols == []
    assert info["stopped_by_deadline"] >= 1

    # Also verify brics_exact_formula_recombine respects an already-expired deadline
    dl_expired = AR.WallClockDeadlineController(target_minutes=1.0, hard_stop_margin_s=5.0, clock=lambda: 100.0, start_monotonic_s=0.0)
    parents = [
        {"parent_rank": 1, "parent_key": "P1", "parent_smiles": "CCCOC(=O)c1ccccc1", "parent_modcos": 0.8, "parent_n_matched": 10},
        {"parent_rank": 2, "parent_key": "P2", "parent_smiles": "COC(=O)Cc1ccccc1", "parent_modcos": 0.8, "parent_n_matched": 10},
    ]
    assert LGS.brics_exact_formula_recombine(parents, [(fk, -0.1)], deadline=dl_expired) == []


def test_rank23_replay_rejects_missing_columns_or_nan_admit(tmp_path):
    """r2 Fix #2: _rank23_replay_from_debug raises ValueError on missing base_json/p_admit_live or NaN admit."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_live_verification",
        ROOT / "pipeline/results/w16_o1_live_w1a_sub/run_live_verification.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    pol = LS.load_config(CFG_RANK23)["policy"]
    ranked_p = tmp_path / "ranked.parquet"
    pd.DataFrame([{"molecule_id": "m1", "rank": 1, "key": "K1", "source": "known"}]).to_parquet(ranked_p, index=False)

    cands_df = pd.DataFrame([
        {"episode_id": "live:m1", "key": "K1", "source": "known", "is_novel": False, "p_live": 0.6},
        {"episode_id": "live:m1", "key": "K2", "source": "other", "is_novel": True, "p_live": 0.4},
    ])
    cands_df.to_parquet(tmp_path / "cands.parquet", index=False)

    # Missing base_json -> ValueError
    pd.DataFrame([
        {"episode_id": "live:m1", "molecule_id": "m1", "promoted_json": "[]", "p_admit_live": 0.5}
    ]).to_parquet(tmp_path / "queries.parquet", index=False)
    with pytest.raises(ValueError, match="base_json"):
        mod._rank23_replay_from_debug(tmp_path, ranked_p, {"m1": "K1"}, ["m1"], pol)

    # Missing p_admit_live -> ValueError
    pd.DataFrame([
        {"episode_id": "live:m1", "molecule_id": "m1", "base_json": '["K1"]', "promoted_json": "[]"}
    ]).to_parquet(tmp_path / "queries.parquet", index=False)
    with pytest.raises(ValueError, match="p_admit_live"):
        mod._rank23_replay_from_debug(tmp_path, ranked_p, {"m1": "K1"}, ["m1"], pol)

    # Non-finite p_admit_live -> ValueError
    pd.DataFrame([
        {"episode_id": "live:m1", "molecule_id": "m1", "base_json": '["K1"]', "promoted_json": "[]", "p_admit_live": float("nan")}
    ]).to_parquet(tmp_path / "queries.parquet", index=False)
    with pytest.raises(ValueError, match="non-finite p_admit_live"):
        mod._rank23_replay_from_debug(tmp_path, ranked_p, {"m1": "K1"}, ["m1"], pol)

    # None p_admit_live -> ValueError (not TypeError)
    pd.DataFrame([
        {"episode_id": "live:m1", "molecule_id": "m1", "base_json": '["K1"]', "promoted_json": "[]", "p_admit_live": None}
    ]).to_parquet(tmp_path / "queries.parquet", index=False)
    with pytest.raises(ValueError, match="p_admit_live"):
        mod._rank23_replay_from_debug(tmp_path, ranked_p, {"m1": "K1"}, ["m1"], pol)


# ----------------------------------------------------------------------------- 11. Review r3 deadline regression tests


def test_r3_deadline_all_four_overrun_cases_bounded_le_120s(tmp_path):
    """r3 Fix #1: all 4 exact fake-clock cases from rev_code_opus_r3.txt finish <= 120s under 120s budget."""
    fk = _fk_of("C10H12O2")

    def _run_case(*, n_mols: int, chunk_size: int, step_fn) -> float:
        mids = [f"m{i}" for i in range(n_mols)]
        frames, pre = {}, {}
        for m in mids:
            df, pr = _make_frame_and_pre(m, fk, "CC(=O)OCc1ccccc1", f"K_{m}",
                                         score=8.0, margin=0.05, promoted=False, glacier_v2=0.2, flare_v2=0.6)
            frames[m] = df
            pre[m] = pr
        now = [0.0]
        calls = [0]

        def _clock() -> float:
            if calls[0] == 1:
                now[0] = 10.0  # 10s setup
            calls[0] += 1
            return now[0]

        bundle = _FakeScorerBundle(step_clock=lambda n: step_fn(now, n))
        LGS.generate(
            {
                "routing_policy_file": str(POLICY_PATH),
                "policy_name": "r50",
                "budget_minutes": 2.0,
                "hard_stop_margin_s": 5.0,
                "min_cands_routed": 10,
                "score_chunk_size": chunk_size,
                "deep": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
                "standard": {"r0_keep": 20, "r1_keep": 20, "parents_per_round": 4, "parents_top": 2,
                             "top_formulas": 1, "k_parents": 10, "top_k": 5},
            },
            molecules=mids,
            frames=frames,
            pre=pre,
            capture={"idx": _FakeIdx({})},
            opts={},
            spectra_path=tmp_path / "missing.parquet",
            processes=1,
            device="cpu",
            log=lambda *_: None,
            _scorer_bundle=bundle,
            _clock=_clock,
        )
        return now[0]

    # (a) 2 molecules, every Tier-2 chunk costs 60s
    el_a = _run_case(n_mols=2, chunk_size=4, step_fn=lambda now, _n: now.__setitem__(0, now[0] + 60.0))
    assert el_a <= 120.0, f"Case (a) overran: {el_a}s"

    # (b) 1 molecule, default chunk_size=64, every chunk costs 60s
    el_b = _run_case(n_mols=1, chunk_size=64, step_fn=lambda now, _n: now.__setitem__(0, now[0] + 60.0))
    assert el_b <= 120.0, f"Case (b) overran: {el_b}s"

    # (c) Tier-1 chunk then Tier-2 chunk, 60s each, helpers called directly on shared deadline
    now_c = [10.0]
    dl_c = AR.WallClockDeadlineController(
        target_minutes=2.0, hard_stop_margin_s=5.0, clock=lambda: now_c[0], start_monotonic_s=0.0
    )
    bundle_c = _FakeScorerBundle(
        step_clock=lambda _n: now_c.__setitem__(0, now_c[0] + 60.0),
        step_clock_t1=lambda _n: now_c.__setitem__(0, now_c[0] + 60.0),
    )
    smis = ["CC(=O)OCc1ccccc1"] * 10
    fstrs = ["C10H12O2"] * 10
    _, _, stop1 = LGS._score_tier1_chunked(bundle_c, "m0", smis, fstrs, deadline=dl_c, chunk_size=64)
    assert stop1 is True
    _, _, _, n_sc2, stop2 = LGS._score_tier2_chunked(bundle_c, "m0", smis, deadline=dl_c, chunk_size=64)
    assert stop2 is True
    assert n_sc2 == 0
    assert now_c[0] <= 120.0, f"Case (c) overran: {now_c[0]}s"

    # (d) 1 molecule, chunk_size=64, 15s per candidate
    el_d = _run_case(n_mols=1, chunk_size=64, step_fn=lambda now, n: now.__setitem__(0, now[0] + 15.0 * n))
    assert el_d <= 120.0, f"Case (d) overran: {el_d}s"
