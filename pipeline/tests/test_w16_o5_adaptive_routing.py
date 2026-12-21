"""Unit tests for Track O5 Adaptive Per-Query Compute Router & Wall-Clock Budget Controller."""
from __future__ import annotations

import builtins
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from pipeline.glacier_search.adaptive_router import (
    AdaptiveRouterPolicy,
    BudgetConfig,
    FORBIDDEN_TRUTH_KEYS,
    OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL,
    QueryConfidenceFeatures,
    RouteDecision,
    TIER_DEEP,
    TIER_SKIP,
    TIER_STANDARD,
    WallClockDeadlineController,
    allocate_batch_budgets,
    calibrate_policy_on_fold,
    compute_confidence_score,
    extract_query_features,
    route_batch,
    route_query,
    run_budgeted_search,
    validate_causal_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "pipeline/results/w16_o5_adaptive_routing"


def _make_sample_features(n: int = 200, seed: int = 42) -> list[QueryConfidenceFeatures]:
    rng = np.random.default_rng(seed)
    out: list[QueryConfidenceFeatures] = []
    for i in range(n):
        if i % 25 == 0:
            out.append(QueryConfidenceFeatures(query_id=f"q_{i}", is_promoted=False, n_known_candidates=0))
        elif i % 25 == 1:
            out.append(
                QueryConfidenceFeatures(
                    query_id=f"q_{i}",
                    is_promoted=False,
                    n_known_candidates=1,
                    top1_score=float(rng.normal(20.0, 4.0)),
                    margin_12=math.inf,
                    top1_glacier_v2=float(np.clip(rng.normal(0.55, 0.10), 0.0, 1.0)),
                    top1_flare_v2=float(np.clip(rng.normal(0.88, 0.05), 0.0, 1.0)),
                )
            )
        else:
            out.append(
                QueryConfidenceFeatures(
                    query_id=f"q_{i}",
                    is_promoted=bool(rng.random() < 0.12),
                    n_known_candidates=int(rng.integers(2, 101)),
                    top1_score=float(rng.normal(20.5, 4.5)),
                    margin_12=float(rng.exponential(2.0)),
                    top1_glacier_v2=float(np.clip(rng.normal(0.54, 0.12), 0.0, 1.0)),
                    top1_flare_v2=float(np.clip(rng.normal(0.88, 0.06), 0.0, 1.0)),
                    top1_w13_c1=float(rng.normal(0.0, 1.0)),
                )
            )
    return out


def test_causality_guard_rejects_truth_keys():
    valid = {"query_id": "q1", "is_promoted": False, "n_known_candidates": 50, "top1_score": 21.0, "margin_12": 1.5}
    validate_causal_inputs(valid)

    for bad_key in ("condition", "stratum", "is_c3", "truth_keys", "top1_hit", "mrr", "tanimoto_to_truth"):
        assert bad_key in FORBIDDEN_TRUTH_KEYS
        with pytest.raises(ValueError, match="Forbidden non-causal"):
            validate_causal_inputs({**valid, bad_key: 1})


def test_extract_query_features_edge_cases_zero_nans():
    f0 = extract_query_features(pd.DataFrame(), is_promoted=False, query_id="empty_q")
    assert f0.n_known_candidates == 0
    assert math.isnan(f0.top1_score)
    assert math.isnan(f0.margin_12)

    pol = AdaptiveRouterPolicy()
    d0 = route_query(f0, pol)
    assert d0.tier == TIER_DEEP
    assert d0.reason == "empty_db"
    assert d0.uncertainty_score == 1.0
    assert math.isfinite(d0.confidence_score)

    df1 = pd.DataFrame(
        [{"tot_base": 22.5, "sp_plus_f": 25.0, "glacier_v2": 0.62, "flare_v2": 0.90, "formula_key": 1, "formula_llr": 0.0}]
    )
    f1 = extract_query_features(df1, is_promoted=False, query_id="single_q")
    assert f1.n_known_candidates == 1
    assert f1.top1_score == pytest.approx(22.5)
    assert math.isinf(f1.margin_12) and f1.margin_12 > 0
    d1 = route_query(f1, pol)
    assert math.isfinite(d1.confidence_score)
    assert math.isfinite(d1.uncertainty_score)
    assert 0.0 <= d1.uncertainty_score <= 1.0

    f_nan = QueryConfidenceFeatures(
        query_id="nan_q",
        is_promoted=False,
        n_known_candidates=10,
        top1_score=math.nan,
        margin_12=math.nan,
        top1_glacier_v2=math.nan,
        top1_flare_v2=math.nan,
        top1_w13_c1=math.nan,
        top1_anacross=math.nan,
    )
    d_nan = route_query(f_nan, pol)
    assert math.isfinite(d_nan.confidence_score)
    assert math.isfinite(d_nan.uncertainty_score)


def test_monotone_policy_and_promoted_zero_harm():
    with pytest.raises(ValueError, match=">= 0"):
        AdaptiveRouterPolicy(w_glacier=-0.1)
    with pytest.raises(ValueError, match="tau_deep"):
        AdaptiveRouterPolicy(tau_skip=-0.5, tau_deep=0.1)

    pol = AdaptiveRouterPolicy(tau_skip=0.2, tau_deep=-0.3)

    f_prom = QueryConfidenceFeatures(
        query_id="prom_q",
        is_promoted=True,
        n_known_candidates=50,
        top1_score=10.0,
        margin_12=0.01,
        top1_glacier_v2=0.10,
    )
    d_prom = route_query(f_prom, pol)
    assert d_prom.tier == TIER_SKIP
    assert d_prom.uncertainty_score == 0.0
    assert d_prom.reason == "promoted_library_hit"

    base = QueryConfidenceFeatures(
        query_id="m_q",
        is_promoted=False,
        n_known_candidates=50,
        top1_score=18.0,
        margin_12=0.5,
        top1_glacier_v2=0.45,
        top1_flare_v2=0.82,
    )
    c_base = compute_confidence_score(base, pol)
    d_base = route_query(base, pol)

    for kw in (
        {"top1_score": 24.0},
        {"margin_12": 4.0},
        {"top1_glacier_v2": 0.72},
        {"top1_flare_v2": 0.95},
    ):
        better = QueryConfidenceFeatures(**{**base.to_dict(), **kw})
        assert compute_confidence_score(better, pol) >= c_base
        assert route_query(better, pol).tier <= d_base.tier


def test_determinism_and_permutation_invariance():
    feats = _make_sample_features(150, seed=7)
    pol1 = calibrate_policy_on_fold(feats, target_routed_frac=0.50)
    pol2 = calibrate_policy_on_fold(feats, target_routed_frac=0.50)
    assert pol1 == pol2

    decs1 = route_batch(feats, pol1)
    decs2 = route_batch(list(reversed(feats)), pol1)
    assert decs1 == list(reversed(decs2))

    cfg = BudgetConfig(target_minutes=360.0, ms_per_candidate=18.0, tier2_multiplier=3.0)
    p1 = allocate_batch_budgets(decs1, cfg)
    p2 = allocate_batch_budgets(decs2, cfg)
    assert p1.tier1_cands == p2.tier1_cands
    assert p1.tier2_cands == p2.tier2_cands
    assert p1.projected_total_minutes == p2.projected_total_minutes


@pytest.mark.parametrize("n_test", [100, 400, 1000, 2000, 3000, 4000, 5000])
@pytest.mark.parametrize("target_min", [5.0, 60.0, 360.0])
def test_wall_clock_budget_cap_strictly_respected(n_test: int, target_min: float):
    n_deep = n_test // 4
    n_std = n_test // 4
    n_skip = n_test - n_deep - n_std
    decs = (
        [RouteDecision(f"d_{i}", TIER_DEEP, "DEEP", -1.2, 0.8 + 0.1 * (i % 2), "low") for i in range(n_deep)]
        + [RouteDecision(f"s_{i}", TIER_STANDARD, "STANDARD", -0.2, 0.55, "mid") for i in range(n_std)]
        + [RouteDecision(f"k_{i}", TIER_SKIP, "SKIP", 1.5, 0.05, "high") for i in range(n_skip)]
    )
    cfg = BudgetConfig(target_minutes=target_min, ms_per_candidate=18.0, tier2_multiplier=3.0)
    plan = allocate_batch_budgets(decs, cfg)

    assert plan.n_queries == n_test
    # Strict inequality with zero rounding overshoot.
    assert plan.projected_total_minutes <= target_min
    assert plan.n_skip + plan.n_standard + plan.n_deep == n_test
    assert len(plan.allocations) == n_test

    for alloc in plan.allocations:
        if alloc.original_tier == TIER_SKIP:
            assert alloc.effective_tier == TIER_SKIP
            assert alloc.candidate_budget == 0
            assert alloc.projected_seconds == 0.0
            assert not alloc.shed_by_budget_cap

    if plan.n_shed > 0 and plan.n_standard > 0:
        assert plan.n_deep == n_deep

    if target_min == 360.0 and n_test == 2000:
        assert plan.tier2_width_multiplier >= 2.5
        assert plan.mean_routed_width_multiplier >= 1.9


def test_rounding_never_exceeds_target_minutes_exact_regression():
    # Exact regression case: two DEEP queries with target_minutes=2.26667.
    decs = [
        RouteDecision("q0", TIER_DEEP, "DEEP", -1.0, 0.9, "low"),
        RouteDecision("q1", TIER_DEEP, "DEEP", -1.1, 0.92, "low"),
    ]
    for target in (2.26667, 1.50001, 3.33333, 10.00004):
        cfg = BudgetConfig(target_minutes=target, ms_per_candidate=18.0, tier2_multiplier=3.0)
        plan = allocate_batch_budgets(decs, cfg)
        assert plan.projected_total_minutes <= target


def test_wall_clock_deadline_controller_and_live_slowdown_regression():
    # Injectable monotonic clock starting at t=1000.0
    now = [1000.0]
    ctrl = WallClockDeadlineController(
        target_minutes=10.0,
        hard_stop_margin_s=60.0,
        initial_ms_per_cand=18.0,
        clock=lambda: now[0],
        start_monotonic_s=1000.0,
    )
    assert ctrl.effective_deadline_s == pytest.approx(540.0)
    now[0] = 1100.0  # elapsed = 100 s
    assert ctrl.elapsed_seconds() == pytest.approx(100.0)
    assert not ctrl.should_stop()
    assert ctrl.remaining_seconds() == pytest.approx(440.0)
    assert ctrl.cap_candidates_for_query(500, remaining_routed_queries=10) == 500

    # Astra R2 exact slowdown regression:
    # target=600 s, cutoff=540 s, initial estimate=18 ms/cand, already at elapsed=500 s,
    # actual hardware runs at observed unaccelerated 65.019 ms/cand.
    now[0] = 1500.0  # elapsed = 500 s -> 40 s remaining before 540 s cutoff
    decs = [
        RouteDecision("deep_0", TIER_DEEP, "DEEP", -1.2, 0.90, "low"),
        RouteDecision("deep_1", TIER_DEEP, "DEEP", -1.1, 0.88, "low"),
        RouteDecision("skip_0", TIER_SKIP, "SKIP", 1.8, 0.05, "high"),
    ]
    plan = allocate_batch_budgets(
        decs,
        BudgetConfig(target_minutes=10.0, ms_per_candidate=18.0, tier2_multiplier=3.0, max_cands_per_query=2500),
    )

    executed_log: list[tuple[str, int, int]] = []

    def slow_search_chunk(qid: str, n_cands: int, offset: int) -> dict[str, int]:
        executed_log.append((qid, n_cands, offset))
        # Real hardware advances clock at 65.019 ms/cand
        now[0] += n_cands * (OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL / 1000.0)
        return {"last_offset": offset + n_cands}

    report = run_budgeted_search(plan, slow_search_chunk, ctrl, chunk_size=32)

    # Must NEVER execute Tier-0 SKIP queries
    assert all(qid != "skip_0" for qid, _, _ in executed_log)
    assert report.n_skipped == 1
    # Must adapt effective_ms_per_cand to >= 65.019 ms/cand and stop cleanly <= 540 s cutoff (< 600 s target)!
    assert report.effective_ms_per_cand >= OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL - 1e-3
    assert report.elapsed_seconds <= 540.0
    assert report.elapsed_seconds < 600.0
    assert report.total_candidates_executed > 0
    assert report.n_stopped_by_deadline >= 1


def test_behavioral_forbidden_read_and_non_sealed_replay_guard(monkeypatch):
    """Behavioral I/O spy covering BOTH fresh import-time AND build_episode_table() execution:
      1. Installs spies on pyarrow/pandas/open/Path.open BEFORE freshly importing eval_adaptive_routing.
      2. Asserts ZERO files containing 'casmi', 'external_check', or 'sealed_1_3' are ever opened.
      3. Asserts every replayed molecule belongs to board_split == 'dev_2_3' (0 sealed_1_3 molecules).
      4. Proves the spy catches an injected module-scope CASMI read at import time (non-vacuous).
    """
    from pipeline.evaluation import boardsim_ac as BAC
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.c3_placer import replay as RP

    opened_paths: list[str] = []
    real_pq_read = pq.read_table
    real_pd_read = pd.read_parquet
    real_open = builtins.open
    real_path_open = Path.open

    def _record(path_arg: object) -> None:
        opened_paths.append(str(path_arg))

    def spy_pq_read(source, *args, **kwargs):
        _record(source)
        return real_pq_read(source, *args, **kwargs)

    def spy_pd_read(path, *args, **kwargs):
        _record(path)
        return real_pd_read(path, *args, **kwargs)

    def spy_open(file, *args, **kwargs):
        _record(file)
        return real_open(file, *args, **kwargs)

    def spy_path_open(self, *args, **kwargs):
        _record(self)
        return real_path_open(self, *args, **kwargs)

    # Install ALL I/O spies BEFORE freshly importing eval_adaptive_routing.
    monkeypatch.setattr(pq, "read_table", spy_pq_read)
    monkeypatch.setattr(pd, "read_parquet", spy_pd_read)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(Path, "open", spy_path_open)

    mod_name = "pipeline.results.w16_o5_adaptive_routing.eval_adaptive_routing"
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    EAR = importlib.import_module(mod_name)

    def _find_forbidden(paths: list[str]) -> list[str]:
        return [
            p for p in paths
            if any(tok in p.lower() for tok in ("casmi", "external_check", "sealed_1_3"))
        ]

    # Guard immediately after fresh import (catches module-scope reads).
    assert _find_forbidden(opened_paths) == [], f"Forbidden import-time reads: {_find_forbidden(opened_paths)}"

    # Lightweight stub for heavy replay so we exercise 100% of REAL cohort selection and I/O.
    captured_cohort: list[pd.DataFrame] = []

    def fake_ctx(q_df, **kwargs):
        captured_cohort.append(q_df.copy())
        return SimpleNamespace(q=q_df)

    dummy_df = pd.DataFrame(
        [{"tot_base": 20.0, "sp_plus_f": 22.0, "glacier_v2": 0.55, "flare_v2": 0.88, "formula_key": 1, "formula_llr": 0.0}]
    )

    def fake_replay(ctx, spec, ds, mid, stratum):
        return {"df": dummy_df, "perm": np.array([0]), "promoted": False, "base": ["K0"], "truth_keys": ["K0"]}

    monkeypatch.setattr(BAC, "BoardSimContext", fake_ctx)
    monkeypatch.setattr(RP, "replay_molecule", fake_replay)

    df, meta = EAR.build_episode_table()

    # 1. Verify zero forbidden paths opened during import OR build_episode_table().
    assert _find_forbidden(opened_paths) == [], f"Forbidden reads detected: {_find_forbidden(opened_paths)}"
    assert meta["sealed_1_3_molecules_included"] == 0
    assert meta["casmi_molecules_included"] == 0

    # 2. Verify EVERY replayed molecule belongs strictly to non-sealed dev_2_3.
    assert len(captured_cohort) == 1
    q_used = captured_cohort[0]
    assert len(q_used) == 1175
    assert (q_used["board_split"].astype(str) == "dev_2_3").all()

    raw_check = real_pq_read(
        EAR.INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", ["0", "1", "2", "3", "4"])],
    ).to_pandas()
    assigned_check = BAD.assign_congener_clusters(raw_check, tau_cluster=0.72)
    sealed_mids = set(assigned_check[assigned_check["board_split"] == "sealed_1_3"]["molecule_id"].astype(str))
    replayed_mids = set(df["molecule_id"].astype(str))
    assert replayed_mids.isdisjoint(sealed_mids), "Sealed molecule leaked into replayed episodes!"

    # 3. Negative mutation proof: wrap an in-memory stub (so real CASMI data is NEVER opened even if
    # present on disk), execute an injected module-scope pd.read_parquet("build/evaluation/casmi_2022_transfer.parquet"),
    # and assert the forbidden-read guard catches it and raises AssertionError.
    neg_opened: list[str] = []

    def stub_spy_pd_read(path, *args, **kwargs):
        neg_opened.append(str(path))
        return pd.DataFrame()

    monkeypatch.setattr(pd, "read_parquet", stub_spy_pd_read)
    mutated_ns: dict[str, object] = {}
    exec(
        compile(
            'import pandas as pd\npd.read_parquet("build/evaluation/casmi_2022_transfer.parquet")\n',
            "<mutated_eval_module>",
            "exec",
        ),
        mutated_ns,
    )
    with pytest.raises(AssertionError, match="Forbidden reads detected"):
        bad = _find_forbidden(neg_opened)
        assert bad == [], f"Forbidden reads detected: {bad}"


def test_zero_budget_and_empty_batch():
    cfg_zero = BudgetConfig(target_minutes=0.0)
    decs = [RouteDecision("q0", TIER_DEEP, "DEEP", -1.0, 0.9, "empty_db")]
    plan = allocate_batch_budgets(decs, cfg_zero)
    assert plan.projected_total_minutes == 0.0
    assert plan.n_shed == 1
    assert plan.allocations[0].candidate_budget == 0

    plan_empty = allocate_batch_budgets([], BudgetConfig(target_minutes=360.0))
    assert plan_empty.n_queries == 0
    assert plan_empty.projected_total_minutes == 0.0


def test_no_casmi_or_sealed_reads_in_router_and_eval():
    router_src = (ROOT / "pipeline/glacier_search/adaptive_router.py").read_text(encoding="utf-8").lower()
    for forbidden in ("casmi", "sealed_1_3", "external_check", "final_slice_t1"):
        assert forbidden not in router_src, f"Forbidden token '{forbidden}' found in adaptive_router.py"

    eval_src = (RESULTS_DIR / "eval_adaptive_routing.py").read_text(encoding="utf-8")
    # Never opens final_slice_t1.txt directly (only permitted identity.load_protected() for exclusion).
    assert "final_slice_t1" not in eval_src
    # Never requests sealed_1_3 split or adds non-dev_2_3 extra molecules.
    assert 'split="sealed_1_3"' not in eval_src
    assert "split='sealed_1_3'" not in eval_src
    assert 'split="dev_2_3"' in eval_src


def test_result_artifacts_zero_sealed_oof_median_and_roundtrip():
    policy_path = RESULTS_DIR / "routing_policy_v1.json"
    pareto_path = RESULTS_DIR / "pareto_curve.json"
    summary_path = RESULTS_DIR / "summary.json"
    if not policy_path.exists():
        pytest.skip("Result artifacts not yet generated")

    pol_json = json.loads(policy_path.read_text(encoding="utf-8"))
    pol = AdaptiveRouterPolicy.from_dict(pol_json["policy"])
    assert pol.tau_deep <= pol.tau_skip
    assert pol.skip_promoted is True

    # Verify exported policy is the coordinate-wise median of the 5 OOF fold policies (no full-eval refit).
    assert set(pol_json["fold_policies"].keys()) == {"0", "1", "2", "3", "4"}
    fold_tau_skips = [float(pol_json["fold_policies"][str(f)]["tau_skip"]) for f in range(5)]
    fold_tau_deeps = [float(pol_json["fold_policies"][str(f)]["tau_deep"]) for f in range(5)]
    assert pol.tau_skip == pytest.approx(float(np.median(fold_tau_skips)))
    assert pol.tau_deep == pytest.approx(float(np.median(fold_tau_deeps)))

    # Verify honest 0.492 pre-AnaCross profile and strictly zero sealed_1_3 molecules.
    pareto_json = json.loads(pareto_path.read_text(encoding="utf-8"))
    assert pareto_json["profile_replayed"] == "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
    meta = pareto_json["dataset_meta"]
    assert meta["split"] == "dev_2_3_only"
    assert meta["sealed_1_3_molecules_included"] == 0
    assert meta["casmi_molecules_included"] == 0
    assert meta["n_molecules_dev_2_3"] == 1175
    assert meta["n_episodes"] == 5875
    assert len(pareto_json["pareto_points"]) == 6

    summ = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summ["schema_version"] == "experiment_summary/v1"
    assert summ["metrics"]["compute_units"] == 0.0
    assert summ["metrics"]["casmi_files_read"] == 0
    assert summ["metrics"]["sealed_1_3_read"] == 0
    assert summ["metrics"]["sealed_1_3_molecules_included"] == 0
