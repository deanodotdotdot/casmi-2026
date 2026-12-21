"""Unit and invariant tests for `w16-w1a-v2-search` (`v2_engine`, `v2_remote`, `launch_colab_v2`, `analyze_v2`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.glacier_search import analyze_v2 as A2
from pipeline.glacier_search import common as C
from pipeline.glacier_search import launch_colab_v2 as L2
from pipeline.glacier_search import operators as OP
from pipeline.glacier_search import v2_engine as E
from pipeline.tier1_fast.mutator import ALL_UNARY_MOVES, mutate_seeds
from pipeline.tier1_fast.scorer import select_union_75_25

pytestmark = pytest.mark.slow


def test_mutator_and_crossover_exact_formula_and_zero_stereo() -> None:
    """C++20/OpenMP unary mutator + exact-formula crossover preserve exact formula and emit zero stereo tokens."""
    seeds = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # C9H8O4 (aspirin)
        "COC(=O)C1=CC=CC=C1OC(=O)C",  # C10H10O4
        "CC(=O)C1=CC=C(OC(=O)C)C=C1",  # C10H10O3
    ]
    res = mutate_seeds(seeds, moves=ALL_UNARY_MOVES, max_products_per_seed=50, dedup_across_seeds=True, n_threads=2)
    assert len(res["smiles"]) > 0
    for smi, s_idx in zip(res["smiles"], res["seed_idx"]):
        assert not any(tok in smi for tok in C.STEREO_TOKENS), f"stereo token in {smi}"
        assert C.mol_formula(smi) == C.mol_formula(seeds[int(s_idx)])

    # Exact-formula crossover on two C9H8O4 isomers
    isomers = ["CC(=O)OC1=CC=CC=C1C(=O)O", "COC(=O)C1=CC=C(O)C=C1C=O"]
    want_f = C.mol_formula(isomers[0])
    assert want_f == C.mol_formula(isomers[1])
    xprods = OP.crossover_exact_formula(isomers, want_f, max_products=40)
    for smi, op_name in xprods:
        assert op_name == "crossover_exact_formula"
        assert not any(tok in smi for tok in C.STEREO_TOKENS)
        assert C.mol_formula(smi) == want_f


def test_select_union_75_25_deterministic_and_nan_safe() -> None:
    """`select_union_75_25` picks Top-75% ens4 + Top-25% remaining h1_bce, skipping NaNs deterministically."""
    ens4 = np.array([0.9, 0.8, 0.7, 0.1, 0.2, np.nan, 0.3, 0.4])
    h1 = np.array([0.1, 0.2, 0.3, 0.99, 0.95, 1.0, 0.4, 0.5])
    out = select_union_75_25(ens4, h1, top_k=4, ens4_frac=0.75)
    assert list(out["ens4_indices"]) == [0, 1, 2]
    assert list(out["h1_indices"]) == [5]  # index 5 has highest h1 (1.0) and wasn't picked by ens4
    assert list(out["selected"]) == [0, 1, 2, 5]


def test_select_diverse_parents_enforces_tanimoto_diversity() -> None:
    """Diversity parent selector keeps top-K and fills remaining slots with Tanimoto < 0.75 molecules."""
    # Pool: 0 and 1 are identical/very close, 2 is identical to 0, 3 is structurally distinct
    pool = [
        {"smiles": "CCCCCCCCCC(=O)O"},
        {"smiles": "CCCCCCCCCC(=O)O"},
        {"smiles": "CCCCCCCCCCC(=O)O"},
        {"smiles": "c1ccc2c(c1)ccc1ccccc12"},  # phenanthrene, very distinct from fatty acid
    ]
    scores = np.array([10.0, 9.0, 8.0, 5.0])
    chosen = E.select_diverse_parents(pool, scores, n_total=2, n_top=1, diversity_tanimoto=0.75)
    assert chosen[0] == 0
    assert chosen[1] == 3  # skips near-duplicates 1 & 2, picks diverse 3


def test_compute_guide_score_modes_and_validation() -> None:
    """`fast_3verif`, `glacier_h2`, and `custom` guide modes work and reject negative weights."""
    n = 12
    rng = np.random.default_rng(42)
    ens4 = rng.normal(0.3, 0.06, size=n)
    gl = rng.normal(0.5, 0.11, size=n)
    f2 = rng.normal(0.4, 0.04, size=n)
    h2 = rng.normal(0.2, 0.5, size=n)
    h1 = rng.normal(0.1, 0.5, size=n)

    g_fast = E.compute_guide_score(ens4, gl, f2, h2, h1, guide_mode="fast_3verif")
    assert g_fast.shape == (n,)
    assert np.all(np.isfinite(g_fast))
    assert float(np.std(g_fast)) > 0.0

    g_v1 = E.compute_guide_score(ens4, gl, f2, h2, h1, guide_mode="glacier_h2")
    assert g_v1.shape == (n,)
    assert np.all(np.isfinite(g_v1))

    g_cust = E.compute_guide_score(
        ens4, gl, f2, h2, h1, guide_mode="custom", custom_weights={"glacier_v2": 0.5, "flare_v2": 0.5}
    )
    assert g_cust.shape == (n,)
    assert np.all(np.isfinite(g_cust))

    with pytest.raises(ValueError, match=">= 0"):
        E.compute_guide_score(ens4, gl, f2, h2, h1, guide_mode="custom", custom_weights={"glacier_v2": -0.1})


def test_compute_0494_stack_scores_exact_variance_lock() -> None:
    """`compute_0494_stack_scores` enforces exact `stdR == 1.0` (0% prior shrinkage) and keeps abstaining rows intact."""
    rng = np.random.default_rng(7)
    n_per_mol = 20
    n_mol = 3
    n = n_per_mol * n_mol
    mol_codes = np.repeat(np.arange(n_mol, dtype=np.int64), n_per_mol)

    ens4 = rng.normal(0.3, 0.067, size=n)
    gl = rng.normal(0.5, 0.113, size=n)
    f1 = rng.normal(0.4, 0.046, size=n)
    f2 = rng.normal(0.4, 0.039, size=n)
    h2 = rng.normal(0.0, 1.0, size=n)
    h1 = rng.normal(0.0, 1.0, size=n)
    ana_pot = rng.normal(0.0, 0.5, size=n)
    ana_cov = np.ones(n, dtype=bool)
    # Make molecule 2 partially abstaining (first 5 rows uncovered)
    ana_cov[2 * n_per_mol : 2 * n_per_mol + 5] = False
    ana_pot[~ana_cov] = 0.0

    out = E.compute_0494_stack_scores(
        mol_codes,
        n_mol,
        ens4=ens4,
        glacier_v2=gl,
        flare_v1=f1,
        flare_v2=f2,
        w13_h2=h2,
        w13_h1_bce=h1,
        anacross_pot=ana_pot,
        anacross_covered=ana_cov,
        w13_weight=0.015,
        w13_h1_frac=0.25,
        anacross_weight=0.25,
    )
    assert out["w13_stats"]["max_abs_std_ratio_err"] <= 1e-9
    assert out["anacross_stats"]["max_abs_std_ratio_err"] <= 1e-9
    # Abstaining rows must keep score_0492 bit-exactly
    np.testing.assert_array_equal(out["score_0494"][~ana_cov], out["score_0492"][~ana_cov])
    # Per-molecule std ratio == 1.0
    for mi in range(n_mol):
        mask = mol_codes == mi
        s0 = float(np.std(out["sp_cv2"][mask]))
        s1 = float(np.std(out["score_0492"][mask]))
        s2 = float(np.std(out["score_0494"][mask]))
        assert abs(s1 / s0 - 1.0) <= 1e-9
        assert abs(s2 / s1 - 1.0) <= 1e-9


def test_read_guard_refuses_locked_paths(tmp_path: Path) -> None:
    """ReadGuard blocks CASMI, sealed_1_3, external_check, and direct final_slice_t1.txt reads."""
    rg = E.ReadGuard(allow_protected_file=False)
    for bad in (
        "/tmp/casmi2022/data.parquet",
        "/tmp/boardsim/sealed_1_3/eval.parquet",
        "/tmp/results/external_check/out.json",
        "/tmp/frozen/final_slice_t1.txt",
    ):
        with pytest.raises(PermissionError):
            rg.check(bad)
    ok_file = tmp_path / "ok.txt"
    ok_file.write_text("ok")
    assert rg.check(ok_file) == ok_file
    assert rg.summary()["casmi_files_read"] == 0
    assert rg.summary()["sealed_1_3_read"] == 0


def test_check_pack_refuses_labels_and_anacross_leaks(tmp_path: Path) -> None:
    """`launch_colab_v2.check_pack` rejects packs with answers, forbidden label columns, or AnaCross leaks."""
    pack = tmp_path / "pack"
    pack.mkdir()
    up = tmp_path / "uploads.json"
    up.write_text("[]")
    pd.DataFrame({"query_id": [1], "dataset": ["d"], "molecule_id": ["m"]}).to_parquet(pack / "queries.parquet")
    pd.DataFrame({"query_id": [1], "smiles": ["CCO"], "key": ["LFQSCWFLJHTTHZ"]}).to_parquet(pack / "seeds_round0.parquet")

    # 1. Refuses contains_answers != False
    (pack / "plan.json").write_text(json.dumps({"contains_answers": True}))
    with pytest.raises(SystemExit, match="contains_answers"):
        L2.check_pack(pack, up)

    # 2. Refuses anacross_4way_audit n_leaks != 0
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False, "anacross_4way_audit": {"checked": True, "n_leaks": 1}}))
    with pytest.raises(SystemExit, match="leaks"):
        L2.check_pack(pack, up)

    # 3. Refuses forbidden label column
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False, "anacross_4way_audit": {"checked": True, "n_leaks": 0}}))
    pd.DataFrame({"query_id": [1], "truth_key": ["ABC"]}).to_parquet(pack / "queries.parquet")
    with pytest.raises(SystemExit, match="forbidden label"):
        L2.check_pack(pack, up)


def test_launcher_session_and_gpu_gates() -> None:
    """Launcher enforces session isolation and refuses GPU allocation without --confirm-gpu-spend."""
    assert L2.check_session("w16-w1a-v2-search") == "w16-w1a-v2-search"
    assert L2.check_session("w16-w1a-v2-search-r2") == "w16-w1a-v2-search-r2"
    with pytest.raises(SystemExit, match="peer"):
        L2.check_session("w16-w1a-glacier-search")
    with pytest.raises(SystemExit, match="refusing session"):
        L2.check_session("other-session")
    with pytest.raises(SystemExit, match="reviewer-pass-record"):
        L2.check_review(None)


def test_analyze_v2_paired_and_integrity() -> None:
    """`analyze_v2_results` computes paired lifts, cluster CIs, blind control, and 0-violation integrity."""
    truth = pd.DataFrame(
        [
            {"query_id": 1, "dataset": "enveda_natural_products", "molecule_id": "m1", "truth_key": "KEY_TRUTH_1", "truth_smiles_canon": "CCO", "stratum": "enveda", "is_formula_wall_4_10": False},
            {"query_id": 2, "dataset": "gnps_timstof_stress", "molecule_id": "m2", "truth_key": "KEY_TRUTH_2", "truth_smiles_canon": "CCC", "stratum": "boardsim_t_lt_0.60", "is_formula_wall_4_10": True},
        ]
    )
    v2 = pd.DataFrame(
        [
            {"query_id": 1, "dataset": "enveda_natural_products", "molecule_id": "m1", "is_blind_control": False, "key": "KEY_TRUTH_1", "smiles": "CCO", "formula": "C2H6O", "formula_key": 1, "round_found": 1, "operator": "relocate", "glacier_v2": 0.9, "score_0494": 2.0, "guide_score": 2.0, "score_0492": 1.9},
            {"query_id": 1, "dataset": "enveda_natural_products", "molecule_id": "m1", "is_blind_control": False, "key": "KEY_DECOY_1", "smiles": "COC", "formula": "C2H6O", "formula_key": 1, "round_found": 0, "operator": "seed:z9", "glacier_v2": 0.4, "score_0494": 0.5, "guide_score": 0.5, "score_0492": 0.5},
            {"query_id": 2, "dataset": "gnps_timstof_stress", "molecule_id": "m2", "is_blind_control": False, "key": "KEY_DECOY_2", "smiles": "CCC", "formula": "C3H8", "formula_key": 2, "round_found": 0, "operator": "seed:z9", "glacier_v2": 0.3, "score_0494": 0.1, "guide_score": 0.1, "score_0492": 0.1},
            {"query_id": 1001, "dataset": "enveda_natural_products", "molecule_id": "m1", "is_blind_control": True, "key": "KEY_BLIND_1", "smiles": "COC", "formula": "C2H6O", "formula_key": 1, "round_found": 1, "operator": "relocate", "glacier_v2": 0.2, "score_0494": 0.1, "guide_score": 0.1, "score_0492": 0.1},
        ]
    )
    v1 = pd.DataFrame(
        [
            {"query_id": 1, "is_blind_control": False, "key": "KEY_DECOY_1", "round_found": 0, "operator": "seed:z9", "glacier_v2": 0.4, "tier2_score": 0.5},
            {"query_id": 2, "is_blind_control": False, "key": "KEY_DECOY_2", "round_found": 0, "operator": "seed:z9", "glacier_v2": 0.3, "tier2_score": 0.1},
        ]
    )
    bmap = [{"blind_query_id": 1001, "target_query_id": 1}]
    res = A2.analyze_v2_results(v2, truth, v1_df=v1, blind_map=bmap, n_rounds=2, rank_col="score_0494")
    assert res["integrity"]["total_violations"] == 0
    assert res["n_missing_queries"] == 0
    assert res["strata"]["all_124"]["hit@1"] == 1
    assert res["strata"]["all_124"]["hit@all"] == 1
    assert res["strata"]["all_124"]["vs_v1_paired"]["gained_hit@all"] == 1
    assert res["strata"]["all_124"]["vs_v1_paired"]["lost_hit@all"] == 0
    assert res["spectrum_blind_control"]["n_blind_search_rescues_r1_2"] == 0


def test_analyze_v2_missing_query_denominator_regression() -> None:
    """Finding #7 regression: 2-query cohort with 1 missing query must fail by default and report 50% (1/2) with allow_partial."""
    truth = pd.DataFrame(
        [
            {"query_id": 1, "dataset": "enveda_natural_products", "molecule_id": "m1", "truth_key": "KEY_TRUTH_1", "truth_smiles_canon": "CCO", "stratum": "enveda", "is_formula_wall_4_10": False},
            {"query_id": 2, "dataset": "enveda_natural_products", "molecule_id": "m2", "truth_key": "KEY_TRUTH_2", "truth_smiles_canon": "CCC", "stratum": "enveda", "is_formula_wall_4_10": False},
        ]
    )
    # Only query 1 is present in scored output (query 2 missing!)
    v2_partial = pd.DataFrame(
        [
            {"query_id": 1, "dataset": "enveda_natural_products", "molecule_id": "m1", "is_blind_control": False, "key": "KEY_TRUTH_1", "smiles": "CCO", "formula": "C2H6O", "formula_key": 1, "round_found": 1, "operator": "relocate", "glacier_v2": 0.9, "score_0494": 2.0, "guide_score": 2.0, "score_0492": 1.9},
        ]
    )
    with pytest.raises(RuntimeError, match="Incomplete cohort output"):
        A2.analyze_v2_results(v2_partial, truth, n_rounds=2, rank_col="score_0494", allow_partial=False)

    res = A2.analyze_v2_results(v2_partial, truth, n_rounds=2, rank_col="score_0494", allow_partial=True)
    assert res["n_cohort_queries"] == 2
    assert res["n_queries_present"] == 1
    assert res["n_missing_queries"] == 1
    assert res["missing_query_ids"] == [2]
    assert res["strata"]["all_124"]["n"] == 2
    assert res["strata"]["all_124"]["hit@all"] == 1
    assert res["strata"]["all_124"]["hit@all_rate"] == 0.5


def test_parity_channel_fail_closed_on_nan_or_drift() -> None:
    """Finding #6 regression: all-NaN, partial-NaN, or tolerance breach MUST return pass=False."""
    from pipeline.glacier_search import v2_remote as R2

    # All-NaN must fail closed!
    st_all_nan = R2.evaluate_parity_channel(np.array([np.nan, np.nan]), np.array([0.5, 0.6]), tol=1e-3)
    assert st_all_nan["pass"] is False
    assert st_all_nan["n_finite"] == 0

    # Partial-NaN must fail closed!
    st_part_nan = R2.evaluate_parity_channel(np.array([0.5, np.nan]), np.array([0.5, 0.6]), tol=1e-3)
    assert st_part_nan["pass"] is False
    assert st_part_nan["n_nonfinite"] == 1

    # Tolerance breach must fail closed!
    st_drift = R2.evaluate_parity_channel(np.array([0.5, 0.61]), np.array([0.5, 0.6]), tol=1e-3)
    assert st_drift["pass"] is False

    # Exact match passes
    st_ok = R2.evaluate_parity_channel(np.array([0.5, 0.6]), np.array([0.5, 0.6]), tol=1e-3)
    assert st_ok["pass"] is True
    assert st_ok["max_abs_diff"] == 0.0


def test_resume_fingerprint_invalidates_on_option_or_row_change(tmp_path: Path) -> None:
    """Finding #3 regression: changing any option or row set invalidates cached checkpoints."""
    from pipeline.glacier_search import v2_remote as R2

    pack = tmp_path / "pack"
    pack.mkdir()
    for fn in ("plan.json", "excluded_keys.parquet", "seeds_round0.parquet", "protected_keys.txt",
               "anacross_excluded_ref_keys.parquet", "anacross_hides.parquet"):
        (pack / fn).write_text("v1")

    kw = dict(
        rounds=2, r0_budget=250, parents_per_round=32, parents_top=24, diversity_tanimoto=0.75,
        round_budget=350, guide_mode="fast_3verif", guide_w13_weight=0.015, guide_weights=None,
        max_products_per_parent=300, crossover_parents=28, max_crossover_products=300,
        crossover_budget_s=0.30, rerank_top_k=0, skip_anacross=False,
    )
    fp1 = R2.compute_run_fingerprint(pack, **kw)
    fp2 = R2.compute_run_fingerprint(pack, **{**kw, "round_budget": 400})
    fp3 = R2.compute_run_fingerprint(pack, **{**kw, "guide_mode": "custom", "guide_weights": {"glacier_v2": 1.0}})
    assert fp1 != fp2
    assert fp1 != fp3

    meta = tmp_path / "q_1.meta.json"
    R2._write_meta(meta, fp1, {"rows_sha256": "abc"})
    assert R2._meta_matches(meta, fp1, "abc") is True
    assert R2._meta_matches(meta, fp2, "abc") is False
    assert R2._meta_matches(meta, fp1, "def") is False


def test_custom_guide_weights_parsing_and_remote_cmd() -> None:
    """Finding #8 regression: `custom` guide mode parses JSON & k=v, forwards to remote_command, rejects invalid."""
    gw1 = E.parse_guide_weights('{"glacier_v2": 0.6, "flare_v2": 0.4}')
    gw2 = E.parse_guide_weights("glacier_v2=0.6,flare_v2=0.4")
    assert gw1 == gw2 == {"glacier_v2": 0.6, "flare_v2": 0.4}

    cmd = L2.remote_command(1800, False, guide_mode="custom", guide_weights=gw1)
    assert "--guide-mode custom" in cmd
    assert "--guide-weights" in cmd

    with pytest.raises(ValueError, match="requires non-empty guide_weights"):
        L2.remote_command(1800, False, guide_mode="custom", guide_weights=None)
    with pytest.raises(ValueError, match=">= 0"):
        E.parse_guide_weights("glacier_v2=-0.5")
    with pytest.raises(ValueError, match="Unknown guide channel"):
        E.parse_guide_weights("bad_channel=1.0")


def test_download_sha256_verification_fail_closed(tmp_path: Path) -> None:
    """Finding #4 regression: `verify_downloaded_outputs` validates out.tgz + extracted parquets and fails closed on tampering."""
    import tarfile

    out_dir = tmp_path / "run_out"
    stage_out = tmp_path / "stage" / "out"
    stage_out.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    pq_file = stage_out / "all_scored_v2.parquet"
    pq_file.write_bytes(b"parquet-bytes-ok")
    st_obj = {
        "complete": True,
        "output_sha256": {"all_scored_v2.parquet": C.sha256_file(pq_file)},
    }
    (stage_out / "status.json").write_text(json.dumps(st_obj))

    tgz = out_dir / "out.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(stage_out, arcname="out")
    (out_dir / "out.tgz.sha256").write_text(C.sha256_file(tgz) + "\n")

    st = L2.verify_downloaded_outputs(out_dir)
    assert st["complete"] is True

    # Tamper with out.tgz.sha256 -> must fail closed!
    (out_dir / "out.tgz.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        L2.verify_downloaded_outputs(out_dir)


def test_launcher_mocked_colab_job_control_flow_and_finally_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding #1, #2, #4 regression: end-to-end launch uses real `colab_job` APIs, checks run_id,
    fails nonzero on failed shutdown, and fails nonzero on download_error even with valid stale local out.tgz."""
    import re
    import tarfile
    from pipeline import colab_job as CJ

    pack = tmp_path / "pack"
    pack.mkdir()
    pd.DataFrame({"query_id": [1], "dataset": ["d"], "molecule_id": ["m"]}).to_parquet(pack / "queries.parquet")
    pd.DataFrame({"query_id": [1], "smiles": ["CCO"], "key": ["LFQSCWFLJHTTHZ"]}).to_parquet(pack / "seeds_round0.parquet")
    (pack / "plan.json").write_text(
        json.dumps({"contains_answers": False, "n_total_queries": 2, "anacross_4way_audit": {"checked": True, "n_leaks": 0}})
    )
    up = tmp_path / "uploads.json"
    up.write_text("[]")
    out_dir = tmp_path / "colab_out"

    calls: list[str] = []

    def _make_archive(run_id_val: str) -> None:
        stage = tmp_path / "remote_stage" / "out"
        stage.mkdir(parents=True, exist_ok=True)
        pq = stage / "all_scored_v2.parquet"
        pq.write_bytes(b"ok")
        (stage / "status.json").write_text(
            json.dumps({"complete": True, "run_id": run_id_val, "output_sha256": {"all_scored_v2.parquet": C.sha256_file(pq)}})
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        tgz = out_dir / "out.tgz"
        with tarfile.open(tgz, "w:gz") as tf:
            tf.add(stage, arcname="out")
        (out_dir / "out.tgz.sha256").write_text(C.sha256_file(tgz) + "\n")

    def _fake_run_colab_job(**kwargs):
        calls.append(f"run:{kwargs['gpu']}:dry={kwargs['dry_run']}")
        m = re.search(r"--run-id\s+([^\s'\"\\]+)", kwargs["remote_cmd"])
        assert m is not None, "remote_cmd must pass --run-id"
        _make_archive(m.group(1))
        return {"status": "ok", "gpu": kwargs["gpu"]}

    monkeypatch.setattr(CJ, "run_colab_job", _fake_run_colab_job)
    monkeypatch.setattr(L2, "stop_colab_session", lambda s, _m: (calls.append(f"stop:{s}"), True)[1])
    monkeypatch.setattr(CJ, "read_cumulative_cu", lambda _p: 0.0)
    monkeypatch.setattr(L2, "check_review", lambda _p: {"commit": "a" * 40, "record": "ok", "sha256": "b" * 64})
    monkeypatch.setattr(L2, "start_watchdog", lambda *a, **k: None)
    monkeypatch.setattr(L2, "RESULTS_V2", tmp_path / "results")

    base_argv = [
        "--confirm-gpu-spend",
        "--reviewer-pass-record",
        str(tmp_path / "pass.txt"),
        "--pack",
        str(pack),
        "--uploads",
        str(up),
        "--out-dir",
        str(out_dir),
        "--gpus",
        "L4",
    ]
    assert L2.main(base_argv) == 0
    assert calls == ["run:L4:dry=False", "stop:w16-w1a-v2-search"]

    # Finding #2 regression: failed stop_colab_session MUST return nonzero!
    monkeypatch.setattr(L2, "stop_colab_session", lambda _s, _m: False)
    assert L2.main(base_argv) != 0

    # Finding #4 regression: download_error with valid pre-existing local out.tgz MUST return nonzero!
    monkeypatch.setattr(L2, "stop_colab_session", lambda _s, _m: True)
    monkeypatch.setattr(CJ, "run_colab_job", lambda **kwargs: {"status": "download_error", "gpu": kwargs["gpu"]})
    assert L2.main(base_argv) != 0


@pytest.mark.slow
def test_isolated_job_code_tarball_imports_and_combiner(tmp_path: Path) -> None:
    """Round-2 Finding #1 regression: `job_code.tar.gz` must include `combiner_v2.json` and ALL transitive imports."""
    import os
    import subprocess
    import sys
    import tarfile
    from pipeline import colab_job as CJ

    tar_path = tmp_path / "job_code.tar.gz"
    CJ.build_job_code_tarball(
        tar_path,
        extra_include_files=L2.CODE_FILES,
        extra_include_dirs=L2.CODE_DIRS,
    )
    ext = tmp_path / "extracted"
    ext.mkdir()
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(ext, filter="data")

    assert (ext / "pipeline/results/combiner_v2/combiner_v2.json").is_file()
    assert (ext / "pipeline/gpu_accel.py").is_file()
    assert (ext / "pipeline/evaluation/orthogonal_scorecard.py").is_file()

    # Clean subprocess with ONLY PYTHONPATH=<extracted_dir> importing all critical runtime modules
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(ext)
    code = (
        "import pipeline.glacier_search.v2_remote, "
        "pipeline.gpu_accel, "
        "pipeline.orth_anacross.prod_scorer, "
        "pipeline.evaluation.orthogonal_scorecard, "
        "pipeline.tier1_fast.scorer, "
        "pipeline.tier1_fast.mutator; "
        "print('ISOLATED_TARBALL_IMPORTS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Isolated tarball import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "ISOLATED_TARBALL_IMPORTS_OK" in proc.stdout


def test_run_fingerprint_includes_queries_spectra_and_combiner(tmp_path: Path) -> None:
    """Round-2 Finding #3 regression: changing queries.parquet, spectra*.parquet, or combiner_v2.json changes fingerprint."""
    from pipeline.glacier_search import v2_remote as R2

    pack = tmp_path / "pack"
    pack.mkdir()
    for fn in ("plan.json", "queries.parquet", "spectra3_enveda.parquet", "excluded_keys.parquet",
               "seeds_round0.parquet", "protected_keys.txt", "anacross_excluded_ref_keys.parquet",
               "anacross_hides.parquet"):
        (pack / fn).write_text("v1")
    comb = tmp_path / "combiner_v2.json"
    comb.write_text('{"v": 1}')

    kw = dict(
        rounds=2, r0_budget=250, parents_per_round=32, parents_top=24, diversity_tanimoto=0.75,
        round_budget=350, guide_mode="fast_3verif", guide_w13_weight=0.015, guide_weights=None,
        max_products_per_parent=300, crossover_parents=28, max_crossover_products=300,
        crossover_budget_s=0.30, rerank_top_k=0, skip_anacross=False, combiner_path=comb,
    )
    fp0 = R2.compute_run_fingerprint(pack, **kw)

    (pack / "queries.parquet").write_text("v2")
    fp_q = R2.compute_run_fingerprint(pack, **kw)
    assert fp_q != fp0

    (pack / "spectra3_enveda.parquet").write_text("v2")
    fp_sp = R2.compute_run_fingerprint(pack, **kw)
    assert fp_sp != fp_q

    comb.write_text('{"v": 2}')
    fp_c = R2.compute_run_fingerprint(pack, **kw)
    assert fp_c != fp_sp

    # Round-3 Finding #1 regression: plan.json-referenced non-spectra*.parquet file (e.g. s3.parquet)
    (pack / "plan.json").write_text(json.dumps({"spectra3_files": {"d": "s3.parquet"}, "spectra16_files": {"d": "s16.parquet"}}))
    (pack / "s3.parquet").write_text("s3_v1")
    (pack / "s16.parquet").write_text("s16_v1")
    fp_s3_1 = R2.compute_run_fingerprint(pack, **kw)
    (pack / "s3.parquet").write_text("s3_v2")
    fp_s3_2 = R2.compute_run_fingerprint(pack, **kw)
    assert fp_s3_2 != fp_s3_1

    # Verify ALL production pipeline/**/*.py modules (including isomer_rank/model.py & subformula_ranker/model.py) are hashed
    prod_files = set(R2._collect_production_code_files(R2.ROOT))
    for req_dep in (
        "pipeline/isomer_rank/model.py",
        "pipeline/subformula_ranker/model.py",
        "pipeline/glacier_search/remote_search.py",
        "pipeline/glacier_search/v2_engine.py",
        "pipeline/glacier_search/v2_remote.py",
        "pipeline/flare/model.py",
        "pipeline/orth_anacross/prod_scorer.py",
        "pipeline/gpu_accel.py",
    ):
        assert req_dep in prod_files
    assert not any(f.startswith(("pipeline/results/", "pipeline/tests/", "pipeline/docs/")) for f in prod_files)

    # Round-4 regression: mutating isomer_rank/model.py or subformula_ranker/model.py changes run_fingerprint!
    fake_root = tmp_path / "fake_repo"
    m_ir = fake_root / "pipeline" / "isomer_rank" / "model.py"
    m_sr = fake_root / "pipeline" / "subformula_ranker" / "model.py"
    m_ir.parent.mkdir(parents=True)
    m_sr.parent.mkdir(parents=True)
    m_ir.write_text("# v1\n")
    m_sr.write_text("# v1\n")
    fp_m0 = R2.compute_run_fingerprint(pack, **{**kw, "code_root": fake_root})
    m_ir.write_text("# v2\n")
    fp_m1 = R2.compute_run_fingerprint(pack, **{**kw, "code_root": fake_root})
    assert fp_m1 != fp_m0
    m_sr.write_text("# v2\n")
    fp_m2 = R2.compute_run_fingerprint(pack, **{**kw, "code_root": fake_root})
    assert fp_m2 != fp_m1


@pytest.mark.slow
def test_empty_cohort_zero_queries_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-3 Finding #2 regression: 0-query cohort MUST return complete=False, parity_failed=True, and nonzero exit."""
    import argparse
    from pipeline.glacier_search import v2_remote as R2

    pack = tmp_path / "pack"
    pack.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    out = tmp_path / "out"

    pd.DataFrame(columns=["query_id", "dataset", "molecule_id", "is_blind_control"]).to_parquet(pack / "queries.parquet")
    pd.DataFrame(columns=["query_id", "smiles", "key", "formula", "formula_key", "seed_source"]).to_parquet(pack / "seeds_round0.parquet")
    pd.DataFrame([{"query_id": 1, "key": "EX1"}]).to_parquet(pack / "excluded_keys.parquet")
    (pack / "protected_keys.txt").write_text("PROT1\n")
    (pack / "plan.json").write_text(
        json.dumps({"contains_answers": False, "spectra3_files": {}, "spectra16_files": {}, "file_table": []})
    )

    class _Dummy:
        n_sims_run = 0
        _smi_cache: dict = {}
        def __init__(self, *a, **k): pass
        def close(self): pass

    monkeypatch.setattr(E, "ensure_native_fast_chem", lambda **k: {"native_available": False})
    monkeypatch.setattr(E, "V2Tier1Engine", _Dummy)
    monkeypatch.setattr(R2, "PersistentGlacierV2Scorer", _Dummy)
    monkeypatch.setattr(E, "PersistentFlareScorer", _Dummy)
    import pipeline.subformula_ranker.scorer as sr_mod
    monkeypatch.setattr(sr_mod, "SubformulaRankerScorer", _Dummy)

    ns = argparse.Namespace(
        pack=pack, inputs=inputs, out=out, device="cpu", threads=1, glacier_batch_size=8,
        rounds=2, r0_budget=10, parents_per_round=4, parents_top=3, diversity_tanimoto=0.75,
        round_budget=10, guide_mode="fast_3verif", guide_w13_weight=0.015, guide_weights=None,
        guide_custom_weights=None, max_products_per_parent=10, crossover_parents=2,
        max_crossover_products=10, crossover_budget_s=0.1, rerank_top_k=0, parity_n=10,
        skip_anacross=True, no_auto_build_native=True, limit_queries=0, budget_seconds=0, run_id="test_zero_q",
    )
    st = R2.run_v2_search(ns)
    assert st["total_queries"] == 0
    assert st["complete"] is False
    assert st["parity_failed"] is True
    assert st["parity_check"]["all_pass"] is False

    rc = R2.main(["--pack", str(pack), "--inputs", str(inputs), "--out", str(out), "--device", "cpu", "--skip-anacross", "--no-auto-build-native"])
    assert rc != 0


@pytest.mark.slow
def test_pre_cuda_spawn_pool_exact_parity_with_native_and_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-6 Findings #1 & #2: PreCudaSpawnPool enforces 1-thread workers (eager barrier + parent env restore)
    and matches native/Python bit-for-bit on mutate, tier1, compkey, FLARE, GLACIER, W13-C1, and AnaCross."""
    import os
    from pipeline import fast_chem as fc
    from pipeline.tier1_fast.mutator import ALL_UNARY_MOVES, python_batch_mutate

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")

    seeds = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",
        "COC(=O)C1=CC=CC=C1OC(=O)C",
        "CC(=O)C1=CC=C(OC(=O)C)C=C1",
    ]
    ref_mut = python_batch_mutate(seeds, moves=ALL_UNARY_MOVES, max_products_per_seed=30, dedup_across_seeds=True, sort_output=True)
    smis20 = ref_mut["smiles"][:20]
    ref_ck = E._worker_compkey_chunk(smis20)
    ref_t1 = fc.batch_tier1_featurize(ref_mut["smiles"][:40], include_compkey=False, n_threads=1)
    ref_fl = E._worker_flare_graphs_chunk((smis20, False))
    ref_gl = E._worker_glacier_features_chunk((smis20[:8], True))
    ref_w13 = E._worker_w13c1_smiles_chunk(smis20[:8])
    ref_ana = dict(E._worker_anacross_chem_chunk(smis20[:8]))

    with E.PreCudaSpawnPool(max_workers=2) as pool:
        # Finding #1 (R7): parent env restored, ALL max_workers distinct PIDs started at barrier with 1 thread!
        assert os.environ.get("OMP_NUM_THREADS") == "4"
        assert os.environ.get("OPENBLAS_NUM_THREADS") == "4"
        assert len(pool.worker_probe) == 2
        assert len({pr["pid"] for pr in pool.worker_probe}) == 2
        for pr in pool.worker_probe:
            assert pr["omp_env"] == "1"
            assert pr["openblas_env"] == "1"
            assert pr["mkl_env"] == "1"
            assert pr["numexpr_env"] == "1"
            assert pr["torch_threads"] == 1
            assert pr["blas_threads"] in (None, 1)

        # R7 validation rejects duplicate PIDs, >1 torch_threads, >1 blas_threads, or None blas_threads under threadpoolctl
        good_p = {"pid": 101, "omp_env": "1", "openblas_env": "1", "mkl_env": "1", "numexpr_env": "1",
                  "torch_threads": 1, "blas_threads": 1, "threadpoolctl_available": True}
        with pytest.raises(RuntimeError, match="distinct worker PIDs"):
            E.validate_worker_probe([good_p, dict(good_p)], expected_workers=2)
        with pytest.raises(RuntimeError, match="torch_threads"):
            E.validate_worker_probe([{**good_p, "torch_threads": 4}], expected_workers=1)
        with pytest.raises(RuntimeError, match="blas_threads"):
            E.validate_worker_probe([{**good_p, "blas_threads": 8}], expected_workers=1)
        with pytest.raises(RuntimeError, match="failed to report blas_threads"):
            E.validate_worker_probe([{**good_p, "blas_threads": None, "threadpoolctl_available": True}], expected_workers=1)
        # Round-8 regression: blas_threads=None MUST raise even when threadpoolctl_available=False!
        with pytest.raises(RuntimeError, match="failed to report blas_threads"):
            E.validate_worker_probe([{**good_p, "blas_threads": None, "threadpoolctl_available": False}], expected_workers=1)
        assert "threadpoolctl" in L2.remote_setup_script([])

        got_mut = pool.mutate_seeds(seeds, moves=ALL_UNARY_MOVES, max_products_per_seed=30, dedup_across_seeds=True, sort_output=True)
        assert got_mut["smiles"] == ref_mut["smiles"]
        np.testing.assert_array_equal(got_mut["seed_idx"], ref_mut["seed_idx"])
        np.testing.assert_array_equal(got_mut["move_id"], ref_mut["move_id"])

        assert pool.batch_competition_keys(smis20) == ref_ck

        got_t1 = pool.featurize_tier1(ref_mut["smiles"][:40])
        for a_arr, b_arr in zip(got_t1["ens4"], ref_t1["ens4"]):
            np.testing.assert_array_equal(a_arr, b_arr)
        np.testing.assert_array_equal(got_t1["fp5286"][0], ref_t1["fp5286"][0])
        np.testing.assert_array_equal(got_t1["fp5286"][1], ref_t1["fp5286"][1])

        got_fl = pool.featurize_flare_graphs(smis20, strip_stereo=False)
        assert [None if g is None else g["num_atoms"] for g in got_fl] == [None if r is None else r["num_atoms"] for r in ref_fl]

        # Finding #2: GLACIER, W13-C1, and AnaCross chemistry fallback exact parity
        got_gl = pool.featurize_glacier_smiles(smis20[:8], compact_edge_input=True)
        assert [g["g"]["num_atoms"] for g in got_gl] == [r["g"]["num_atoms"] for r in ref_gl]

        got_w13 = pool.featurize_w13c1_smiles(smis20[:8])
        assert len(got_w13) == len(ref_w13)
        for (gs, gg, gfp), (rs, rg, rfp) in zip(got_w13, ref_w13):
            assert gs == rs
            assert (gg is None) == (rg is None)
            if gfp is not None and rfp is not None:
                np.testing.assert_array_equal(gfp, rfp)

        got_ana = pool.featurize_anacross_chem(smis20[:8])
        assert set(got_ana.keys()) == set(ref_ana.keys())
        for smi in smis20[:8]:
            assert got_ana[smi]["ik14"] == ref_ana[smi]["ik14"]


def test_pre_cuda_pool_created_before_torch_cuda_and_multi_width_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-6 Findings #3 & #4: reject full_0494 alias, verify w2000 preset, atomic_dump_json, and pre-CUDA init order."""
    import argparse
    import torch
    from pipeline.glacier_search import v2_remote as R2

    # 1. Verify multi-width presets (default, wide, w2000) & explicit overrides
    w_wide = R2.resolve_width_config(argparse.Namespace(width_preset="wide"))
    assert w_wide == {"r0_keep": 350, "r1_keep": 500, "r2_keep": 500, "parents_per_round": 48, "parents_top": 36}
    w_2000 = R2.resolve_width_config(argparse.Namespace(width_preset="w2000"))
    assert w_2000 == {"r0_keep": 400, "r1_keep": 800, "r2_keep": 800, "parents_per_round": 64, "parents_top": 48}
    w_ov = R2.resolve_width_config(argparse.Namespace(width_preset="default", r0_keep=300, r1_keep=400, r2_keep=600, parents_per_round=40))
    assert w_ov == {"r0_keep": 300, "r1_keep": 400, "r2_keep": 600, "parents_per_round": 40, "parents_top": 24}

    # 2. Finding #3: full_0494 alias MUST be rejected with ValueError!
    with pytest.raises(ValueError, match="Unsupported guide_mode"):
        L2.remote_command(1800, False, guide_mode="full_0494")
    with pytest.raises(ValueError, match="Unsupported guide_mode"):
        E.compute_guide_score(np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([0.1, 0.2]), guide_mode="full_0494")

    cmd = L2.remote_command(
        1800, False, r0_budget=400, r1_keep=800, r2_keep=800, parents_per_round=64,
        guide_mode="fast_3verif", processes=10, remote="/content/w16_w1a_v2_search_w2000",
    )
    assert "--processes 10" in cmd
    assert "--r0-keep 400 --r1-keep 800 --r2-keep 800" in cmd
    assert "--guide-mode fast_3verif" in cmd
    assert "/content/w16_w1a_v2_search_w2000/pack" in cmd

    # 3. Finding #4: atomic_dump_json leaves zero .tmp files
    jpath = tmp_path / "sub" / "rec.json"
    E.atomic_dump_json(jpath, {"ok": True})
    assert json.loads(jpath.read_text()) == {"ok": True}
    assert not list(jpath.parent.glob("*.tmp"))

    # 4. Verify PreCudaSpawnPool creation order strictly precedes torch.cuda.is_available()!
    events: list[str] = []

    class _OrderPool:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers
            self.worker_probe = []
            events.append("spawn_pool_init")
        def close(self):
            events.append("spawn_pool_close")

    orig_cuda_avail = torch.cuda.is_available
    monkeypatch.setattr(E, "ensure_native_fast_chem", lambda **k: {"native_available": False, "tier1_native": False})
    monkeypatch.setattr(E, "PreCudaSpawnPool", _OrderPool)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: (events.append("cuda_check"), False)[1])

    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False, "file_table": []}))
    (pack / "excluded_keys.parquet").write_text("x")
    ns = argparse.Namespace(
        pack=pack, inputs=tmp_path, out=tmp_path / "out", device=None, threads=2, processes=2,
        glacier_batch_size=8, width_preset="default", rounds=2, r0_budget=None, r0_keep=10,
        r1_keep=10, r2_keep=10, round_budget=None, parents_per_round=4, parents_top=3,
        diversity_tanimoto=0.75, guide_mode="fast_3verif", guide_w13_weight=0.015,
        guide_weights=None, guide_custom_weights=None, max_products_per_parent=10,
        crossover_parents=2, max_crossover_products=10, crossover_budget_s=0.1,
        rerank_top_k=0, parity_n=0, skip_anacross=True, no_auto_build_native=True,
        limit_queries=0, budget_seconds=0, run_id="order_test",
    )
    with pytest.raises(Exception):
        R2.run_v2_search(ns)
    monkeypatch.setattr(torch.cuda, "is_available", orig_cuda_avail)
    assert events[0] == "spawn_pool_init"
    assert events[-1] == "spawn_pool_close"
    if "cuda_check" in events:
        assert events.index("spawn_pool_init") < events.index("cuda_check")


def test_cuda_ens4_parity_tolerance_rejects_5e4_drift() -> None:
    """Round-2 Finding #5 regression: 5e-4 ens4 drift fails tight 1e-4 parity tolerance."""
    from pipeline.glacier_search import v2_remote as R2

    assert R2.ENS4_PARITY_TOL == 1e-4
    st = R2.evaluate_parity_channel(np.array([0.5005, 0.4000]), np.array([0.5000, 0.4000]), tol=R2.ENS4_PARITY_TOL)
    assert st["pass"] is False


@pytest.mark.slow
def test_empty_output_fails_closed_parity_and_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-2 Finding #6 regression: 1 processed query with 0 candidate rows MUST fail closed (complete=False, all_pass=False)."""
    import argparse
    from pipeline.glacier_search import v2_remote as R2

    pack = tmp_path / "pack"
    pack.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    out = tmp_path / "out"

    pd.DataFrame([{"query_id": 1, "dataset": "d", "molecule_id": "m1", "is_blind_control": False}]).to_parquet(pack / "queries.parquet")
    pd.DataFrame(columns=["query_id", "smiles", "key", "formula", "formula_key", "seed_source"]).to_parquet(pack / "seeds_round0.parquet")
    pd.DataFrame([{"query_id": 1, "key": "EX1"}]).to_parquet(pack / "excluded_keys.parquet")
    (pack / "protected_keys.txt").write_text("PROT1\n")
    (pack / "plan.json").write_text(
        json.dumps({"contains_answers": False, "spectra3_files": {"d": "s3.parquet"}, "spectra16_files": {"d": "s16.parquet"}, "file_table": []})
    )
    (pack / "s3.parquet").write_bytes(b"")
    (pack / "s16.parquet").write_bytes(b"")

    class _DummyEngine:
        def __init__(self, *a, **k): pass
        def precompute_ens4_queries(self, *a, **k): pass

    class _DummyGlacier:
        n_sims_run = 0
        def __init__(self, *a, **k): pass
        def load_routed_spectra(self, *a, **k): pass
        def clear_per_query_cache(self): pass

    class _DummyFlare:
        def __init__(self, *a, **k): pass
        def precompute_query_spectra(self, *a, **k): pass
        def clear_per_query_cache(self): pass
        def close(self): pass

    class _DummyW13:
        _smi_cache: dict = {}
        def __init__(self, *a, **k): pass

    monkeypatch.setattr(E, "ensure_native_fast_chem", lambda **k: {"native_available": False})
    monkeypatch.setattr(E, "V2Tier1Engine", _DummyEngine)
    monkeypatch.setattr(R2, "PersistentGlacierV2Scorer", _DummyGlacier)
    monkeypatch.setattr(E, "PersistentFlareScorer", _DummyFlare)
    import pipeline.subformula_ranker.scorer as sr_mod
    import pipeline.c3_placer.gpu_score as gs_mod
    monkeypatch.setattr(sr_mod, "SubformulaRankerScorer", _DummyW13)
    monkeypatch.setattr(gs_mod, "load_query_spectra", lambda *a, **k: {})

    ns = argparse.Namespace(
        pack=pack, inputs=inputs, out=out, device="cpu", threads=1, glacier_batch_size=8,
        rounds=2, r0_budget=10, parents_per_round=4, parents_top=3, diversity_tanimoto=0.75,
        round_budget=10, guide_mode="fast_3verif", guide_w13_weight=0.015, guide_weights=None,
        guide_custom_weights=None, max_products_per_parent=10, crossover_parents=2,
        max_crossover_products=10, crossover_budget_s=0.1, rerank_top_k=0, parity_n=10,
        skip_anacross=True, no_auto_build_native=True, limit_queries=0, budget_seconds=0, run_id="test_empty",
    )
    st = R2.run_v2_search(ns)
    assert st["done_queries"] == 1
    assert st["total_scored_rows"] == 0
    assert st["complete"] is False
    assert st["parity_failed"] is True
    assert st["parity_check"]["all_pass"] is False


def test_committed_dryrun_and_smoke_artifacts_if_present() -> None:
    """When dry-run / CPU smoke / benchmark artifacts exist in results dir, verify all invariants hold."""
    res_dir = Path("pipeline/results/w16_w1a_v2_search")
    dry_p = res_dir / "colab_dryrun_v2.json"
    if dry_p.is_file():
        dry = json.loads(dry_p.read_text())
        assert dry["dry_run"] is True
        assert dry["compute_units_spent"] == 0.0
        assert dry["contains_answers"] is False
        assert dry["anacross_4way_audit"]["n_leaks"] == 0

    smoke_p = res_dir / "cpu_smoke_v2.json"
    if smoke_p.is_file():
        sm = json.loads(smoke_p.read_text())
        assert sm["integrity"]["total_violations"] == 0
        assert sm["n_queries_analyzed"] >= 2

    bench_p = res_dir / "cpu_speedup_bench.json"
    if bench_p.is_file():
        b = json.loads(bench_p.read_text())
        assert b["v2_integrity"]["n_stereo_violations"] == 0
        assert b["v2_integrity"]["n_formula_violations"] == 0
        assert b["v2_integrity"]["n_leak_violations"] == 0
        assert b["speedups"]["total_x"] > 1.0


def test_write_partial_snapshot_atomic_and_excludes_tmp(tmp_path: Path) -> None:
    """R10: immediate out_partial.tgz snapshot writes atomically, includes out/*, excludes *.tmp."""
    import tarfile
    from pipeline.glacier_search import v2_remote as R2

    out_dir = tmp_path / "out"
    (out_dir / "queries").mkdir(parents=True)
    (out_dir / "queries" / "q_1.parquet").write_bytes(b"pq1")
    (out_dir / "search_all_scored.parquet").write_bytes(b"search_all")
    (out_dir / "flare_v1_scores.parquet.tmp").write_bytes(b"stale_tmp")
    tgz = tmp_path / "out_partial.tgz"

    got = R2._write_partial_snapshot(out_dir, tgz, label="Phase 1 (1/1)")
    assert got == tgz
    assert tgz.is_file()
    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp" in p.name]
    assert leftovers == []
    with tarfile.open(tgz, "r:gz") as tf:
        names = set(tf.getnames())
    assert "out/queries/q_1.parquet" in names
    assert "out/search_all_scored.parquet" in names
    assert not any(n.endswith(".tmp") for n in names)


def test_resume_phase1_fingerprint_opt_in_and_fail_closed_default(tmp_path: Path) -> None:
    """R10: Phase-1 checkpoint resume is fail-closed by default and accepts explicit 64-hex --resume-phase1-fingerprint."""
    from pipeline.glacier_search import v2_remote as R2

    fp_old = "c21be1b2067ed5bca6138f16cb2bb432a061bc109e0e2abac049786a336537db"
    fp_new = "a" * 64
    meta_p = tmp_path / "q_101.meta.json"
    R2._write_meta(meta_p, fp_old, {"query_id": 101, "n_rows": 950})

    # Fail-closed by default
    assert R2._meta_matches(meta_p, fp_new) is False
    assert R2._meta_matches(meta_p, fp_old) is True
    # Opt-in compatible Phase-1 fingerprint
    assert R2._meta_matches(meta_p, fp_new, accepted_fps=frozenset({fp_new, fp_old})) is True
    # Validation rejects malformed hex
    assert R2._validate_sha256_hex(fp_old) == fp_old
    assert R2._validate_sha256_hex(None) is None
    with pytest.raises(ValueError, match="64-char hex"):
        R2._validate_sha256_hex("not-a-sha")


def test_remote_command_includes_partial_tgz_and_resume_p1_fp() -> None:
    """R10: launch_colab_v2.remote_command forwards --partial-tgz and validated --resume-phase1-fingerprint."""
    from pipeline.glacier_search import launch_colab_v2 as L

    fp_old = "c21be1b2067ed5bca6138f16cb2bb432a061bc109e0e2abac049786a336537db"
    cmd = L.remote_command(
        3600,
        True,
        guide_mode="glacier_h2",
        processes=10,
        resume_phase1_fingerprint=fp_old,
        remote="/content/test_sess",
    )
    assert "--partial-tgz /content/test_sess/out_partial.tgz" in cmd
    assert f"--resume-phase1-fingerprint {fp_old}" in cmd
    assert "--processes 10" in cmd
    with pytest.raises(ValueError, match="64-char hex"):
        L.remote_command(3600, True, resume_phase1_fingerprint="bad_fp")


def test_anacross_builder_uses_processes_and_prepopulates_rel_chem_without_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10: _run_anacross_phase2 passes processes to Builder, logs [AnaCross ctx ...], pre-populates rel_chem via
    PreCudaSpawnPool, and sets B.n_proc=1 before B.stores() so no post-CUDA ProcessPoolExecutor can spawn."""
    from pipeline.glacier_search import common as C
    from pipeline.glacier_search import v2_engine as E
    from pipeline.glacier_search import v2_remote as R2
    from pipeline import fast_chem as fc
    from pipeline.isomer_rank import reference as ref_mod
    from pipeline.orth_anacross import common as AC
    from pipeline.orth_anacross import contexts as ctx_mod
    from pipeline.orth_anacross import prod_scorer as AP
    from pipeline.orth_anacross import scoring as SC

    pack = tmp_path / "pack"
    inputs = tmp_path / "inputs"
    out = tmp_path / "out"
    pack.mkdir()
    out.mkdir()
    for rel in (E.ANACROSS_REF_STRUCTS_REL, E.ANACROSS_REF_META_REL, E.ANACROSS_SEED1_REL, E.ANACROSS_SEED2_REL):
        p = inputs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")
    (inputs / "isomer_rank" / "reference").mkdir(parents=True, exist_ok=True)
    (pack / "s3.parquet").write_bytes(b"")
    pd.DataFrame([{"query_id": 1, "name": "EX1"}]).to_parquet(pack / "anacross_excluded_ref_keys.parquet", index=False)
    pd.DataFrame([{"query_id": 1, "ref_pos": 0}]).to_parquet(pack / "anacross_hides.parquet", index=False)

    all_df = pd.DataFrame(
        [
            {"query_id": 1, "dataset": "d", "molecule_id": "m1", "smiles": "CCO", "key": "K1", "formula_key": "C2H6O"},
            {"query_id": 1, "dataset": "d", "molecule_id": "m1", "smiles": "COC", "key": "K2", "formula_key": "C2H6O"},
        ]
    )
    plan = {"spectra3_files": {"d": "s3.parquet"}}

    class _FakeRS:
        smiles = np.array(["CCCO", "CCC(=O)O"], dtype=object)

    fake_ref_side = {
        "rs": _FakeRS(),
        "rsp": object(),
        "ref_kidx": np.array([0, 1], dtype=np.int64),
        "allowed": np.array([True, True]),
        "rel_chem": {0: {"smiles": "CCCO", "ik14": "IK0"}},
    }
    captured: dict[str, Any] = {"logs": [], "pool_calls": []}

    class _FakePool:
        max_workers = 7

        def featurize_anacross_chem(self, smis: list[str], log=None) -> dict[str, Any]:
            captured["pool_calls"].append(list(smis))
            return {
                s: {
                    "smiles": s,
                    "ik14": f"IK_{s}",
                    "mass": 46.0,
                    "fp1": np.zeros(32, dtype=np.uint64),
                    "fp2": np.zeros(32, dtype=np.uint64),
                    "fp3": np.zeros(32, dtype=np.uint64),
                    "fpm": np.zeros(32, dtype=np.uint64),
                    "elem": np.zeros(8, dtype=np.int16),
                }
                for s in smis
            }

    class _FakeBuilder:
        def __init__(self, rs, rsp, ref_kidx, allowed, nc, node_smiles, n_proc):
            captured["builder_init_n_proc"] = n_proc
            self.n_proc = n_proc
            self.contexts: list[dict[str, Any]] = []
            self.jobs: list[list[int]] = []
            self.rel_rows: list[tuple[int, int, int, int, bool]] = []

        def add_context(self, cond, nodes, excl_f, hidden, queries, meta):
            ci = len(self.contexts)
            self.contexts.append({"nodes": list(nodes), **meta})
            self.jobs.append([0, 1])
            # Row 0 already cached; row 1 uncached -> must be pre-populated via PreCudaSpawnPool!
            self.rel_rows.append((0, 0, -1, 1, False))
            self.rel_rows.append((1, 0, -1, 1, False))
            return ci

        def stores(self, qspecs, chem_cache=None):
            captured["stores_n_proc"] = self.n_proc
            captured["stores_rel_chem_keys"] = sorted(chem_cache.keys()) if chem_cache is not None else []
            return object(), {}

        def unit_arrays(self):
            return np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64), np.zeros((1, 2), dtype=np.int64)

    monkeypatch.setattr(fc, "is_available", lambda: False)
    monkeypatch.setattr(C, "log", lambda msg: captured["logs"].append(str(msg)))
    monkeypatch.setattr(ref_mod, "Reference", lambda *a, **k: object())
    monkeypatch.setattr(AP, "load_reference_side", lambda *a, **k: fake_ref_side)
    monkeypatch.setattr(AP, "read_query_spectra", lambda *a, **k: {"m1": [{"mz": np.array([100.0])}]})
    monkeypatch.setattr(AC, "ChemTable", lambda recs: type("_NC", (), {"ik14": np.array([r["ik14"] for r in recs], dtype=object)})())
    monkeypatch.setattr(ctx_mod, "Builder", _FakeBuilder)
    monkeypatch.setattr(ctx_mod, "potentials", lambda B, z, cids: {ci: [np.array([0.2, 0.8], dtype=np.float64)] for ci in cids})
    monkeypatch.setattr(SC, "load_model", lambda ck, dev: object())
    monkeypatch.setattr(SC, "score_bundle", lambda *a, **k: np.array([0.5], dtype=np.float64))
    monkeypatch.setattr(SC, "ensemble_z", lambda zs, n_real_jobs: (np.array([0.5], dtype=np.float64), None, None))

    pot, cov, _, meta = R2._run_anacross_phase2(
        all_df,
        pack,
        plan,
        inputs,
        out,
        E.ReadGuard(allow_protected_file=False),
        run_fp="b" * 64,
        rows_sha="c" * 64,
        device="cpu",
        threads=4,
        processes=10,
        mp_pool=_FakePool(),
    )
    assert captured["builder_init_n_proc"] == 10
    assert captured["stores_n_proc"] == 1
    assert captured["stores_rel_chem_keys"] == [0, 1]
    assert ["CCC(=O)O"] in captured["pool_calls"]
    assert any("[AnaCross ctx 1/1]" in ln for ln in captured["logs"])
    assert cov.all() and meta["rows_covered"] == 2


def _make_valid_phase1_df(qid: int = 7, dataset: str = "d", mol_id: str = "m1", n_rows: int = 2) -> pd.DataFrame:
    rows = []
    for i in range(n_rows):
        rows.append(
            {
                "query_id": int(qid),
                "dataset": str(dataset),
                "molecule_id": str(mol_id),
                "is_blind_control": False,
                "key": f"KEY{i}",
                "smiles": "CCO" if i % 2 == 0 else "COC",
                "formula": "C2H6O",
                "formula_key": 123,
                "round_found": 0,
                "operator": "seed",
                "parent_key": "",
                "cos_A_ema": 0.5,
                "cos_B_ema": 0.5,
                "cos_sim67": 0.5,
                "cos_final30B": 0.5,
                "ens4": 0.5,
                "w13c1_h1_bce": -0.2,
                "glacier_v2": 0.6,
                "flare_v2": 0.4,
                "w13c1_h2": 0.3,
                "guide_score": 0.6,
            }
        )
    return pd.DataFrame(rows)


def test_resume_manifest_rejects_rounds_mismatch_and_non_whitelisted_override(tmp_path: Path) -> None:
    """R10 Finding 1: --resume-phase1-fingerprint MUST fail closed if rounds=1 vs 2, missing manifest, or non-whitelisted code override."""
    from pipeline.glacier_search import common as C
    from pipeline.glacier_search import v2_remote as R2

    code_root = tmp_path / "code"
    (code_root / "pipeline" / "glacier_search").mkdir(parents=True)
    (code_root / "pipeline" / "results" / "combiner_v2").mkdir(parents=True)
    v2r = code_root / "pipeline" / "glacier_search" / "v2_remote.py"
    v2e = code_root / "pipeline" / "glacier_search" / "v2_engine.py"
    comb = code_root / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
    v2r.write_text("# v2_remote v1\n")
    v2e.write_text("# v2_engine v1\n")
    comb.write_text('{"weights": {}}\n')
    old_v2r_sha = C.sha256_file(v2r)

    pack = tmp_path / "pack"
    pack.mkdir()
    pd.DataFrame([{"query_id": 7, "dataset": "d", "molecule_id": "m1", "is_blind_control": False}]).to_parquet(
        pack / "queries.parquet", index=False
    )
    pd.DataFrame([{"query_id": 7, "key": "EX"}]).to_parquet(pack / "excluded_keys.parquet", index=False)
    pd.DataFrame(columns=["query_id", "smiles", "key"]).to_parquet(pack / "seeds_round0.parquet", index=False)
    (pack / "protected_keys.txt").write_text("PROT\n")
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False, "spectra3_files": {}, "spectra16_files": {}}))

    p1_r2 = R2.phase1_options_dict(
        rounds=2, r0_budget=250, parents_per_round=32, parents_top=24, diversity_tanimoto=0.75,
        round_budget=350, r1_keep=350, r2_keep=350, guide_mode="glacier_h2", guide_w13_weight=0.015,
        guide_weights=None, max_products_per_parent=300, crossover_parents=28,
        max_crossover_products=300, crossover_budget_s=0.30,
    )
    fp_kw_r2 = {**p1_r2, "rerank_top_k": 0, "skip_anacross": True}
    old_fp = R2.compute_run_fingerprint(pack, **fp_kw_r2, combiner_path=comb, code_root=code_root)

    # Simulate Phase-2-only edit to whitelisted v2_remote.py
    v2r.write_text("# v2_remote v2 (multithreaded anacross)\n")
    new_fp = R2.compute_run_fingerprint(pack, **fp_kw_r2, combiner_path=comb, code_root=code_root)
    assert new_fp != old_fp

    res_dir = tmp_path / "resume_out"
    (res_dir / "queries").mkdir(parents=True)
    df7 = _make_valid_phase1_df(qid=7, dataset="d", mol_id="m1", n_rows=2)
    df7.to_parquet(res_dir / "queries" / "q_7.parquet", index=False)
    R2._write_meta(res_dir / "queries" / "q_7.meta.json", old_fp, {"query_id": 7, "n_rows": 2})

    overrides = {"pipeline/glacier_search/v2_remote.py": old_v2r_sha}
    man = R2.build_resume_manifest(
        res_dir,
        pack,
        resume_phase1_fingerprint=old_fp,
        p1_options=p1_r2,
        fingerprint_kwargs=fp_kw_r2,
        code_sha_overrides=overrides,
        combiner_path=comb,
        code_root=code_root,
    )
    man_path = res_dir / "resume_manifest.json"
    man_path.write_text(json.dumps(man))

    # Matching rounds=2 passes verification
    c_sha_r2 = R2.compute_phase1_contract_sha256(pack, p1_options=p1_r2, skip_anacross=True, combiner_path=comb, code_root=code_root)
    got_man = R2.verify_resume_manifest(
        man_path,
        pack=pack,
        expected_resume_fp=old_fp,
        expected_p1_options=p1_r2,
        expected_p1_contract_sha=c_sha_r2,
        fingerprint_kwargs=fp_kw_r2,
        combiner_path=comb,
        code_root=code_root,
    )
    assert got_man["n_queries"] == 1

    # Changing rounds=2 -> rounds=1 MUST be rejected by BOTH verify_resume_manifest AND build_resume_manifest!
    p1_r1 = {**p1_r2, "rounds": 1}
    fp_kw_r1 = {**p1_r1, "rerank_top_k": 0, "skip_anacross": True}
    c_sha_r1 = R2.compute_phase1_contract_sha256(pack, p1_options=p1_r1, skip_anacross=True, combiner_path=comb, code_root=code_root)
    with pytest.raises(RuntimeError, match="Phase-1 options mismatch"):
        R2.verify_resume_manifest(
            man_path,
            pack=pack,
            expected_resume_fp=old_fp,
            expected_p1_options=p1_r1,
            expected_p1_contract_sha=c_sha_r1,
            fingerprint_kwargs=fp_kw_r1,
            combiner_path=comb,
            code_root=code_root,
        )
    with pytest.raises(RuntimeError, match="contract mismatch"):
        R2.build_resume_manifest(
            res_dir,
            pack,
            resume_phase1_fingerprint=old_fp,
            p1_options=p1_r1,
            fingerprint_kwargs=fp_kw_r1,
            code_sha_overrides=overrides,
            combiner_path=comb,
            code_root=code_root,
        )

    # Missing manifest MUST be rejected!
    with pytest.raises(RuntimeError, match="requires a verified resume manifest"):
        R2.verify_resume_manifest(
            tmp_path / "does_not_exist.json",
            pack=pack,
            expected_resume_fp=old_fp,
            expected_p1_options=p1_r2,
            expected_p1_contract_sha=c_sha_r2,
            fingerprint_kwargs=fp_kw_r2,
            combiner_path=comb,
            code_root=code_root,
        )

    # Non-whitelisted file override (v2_engine.py) MUST be rejected!
    with pytest.raises(ValueError, match="non-whitelisted"):
        R2.compute_run_fingerprint(
            pack,
            **fp_kw_r2,
            combiner_path=comb,
            code_root=code_root,
            code_sha_overrides={"pipeline/glacier_search/v2_engine.py": C.sha256_file(v2e)},
        )


def test_validate_resumed_query_checkpoint_rejects_tampered_bad_qid_rowcount_schema_nan(tmp_path: Path) -> None:
    """R10 Finding 2: validate_resumed_query_checkpoint rejects checksum tampering, bad query_id, bad n_rows, missing cols, and NaN scores."""
    from pipeline.glacier_search import common as C
    from pipeline.glacier_search import v2_remote as R2

    fp = "a" * 64
    qdir = tmp_path / "queries"
    qdir.mkdir()
    pq_p = qdir / "q_7.parquet"
    meta_p = qdir / "q_7.meta.json"
    df_ok = _make_valid_phase1_df(qid=7, dataset="d", mol_id="m1", n_rows=2)
    df_ok.to_parquet(pq_p, index=False)
    R2._write_meta(meta_p, fp, {"query_id": 7, "n_rows": 2})

    manifest_files = {
        "queries/q_7.parquet": {"sha256": C.sha256_file(pq_p), "bytes": pq_p.stat().st_size, "query_id": 7, "n_rows": 2},
        "queries/q_7.meta.json": {"sha256": C.sha256_file(meta_p), "bytes": meta_p.stat().st_size, "query_id": 7, "n_rows": 2},
    }
    loaded = R2.validate_resumed_query_checkpoint(
        pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
        accepted_fps={fp}, manifest_files=manifest_files, strict_manifest=True,
    )
    assert len(loaded) == 2

    # 1. Tampered parquet (checksum mismatch vs manifest)
    df_tampered = df_ok.copy()
    df_tampered.loc[0, "glacier_v2"] = 0.999
    df_tampered.to_parquet(pq_p, index=False)
    with pytest.raises(RuntimeError, match="checksum/size mismatch"):
        R2.validate_resumed_query_checkpoint(
            pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp}, manifest_files=manifest_files, strict_manifest=True,
        )

    # 2. Wrong query_id inside parquet
    df_bad_q = df_ok.copy()
    df_bad_q["query_id"] = 999
    df_bad_q.to_parquet(pq_p, index=False)
    with pytest.raises(RuntimeError, match="wrong query_id"):
        R2.validate_resumed_query_checkpoint(
            pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 3. Row count mismatch vs meta['n_rows']
    df_ok.iloc[:1].to_parquet(pq_p, index=False)
    with pytest.raises(RuntimeError, match="rows != meta"):
        R2.validate_resumed_query_checkpoint(
            pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 4. Missing required schema column
    df_ok.drop(columns=["glacier_v2"]).to_parquet(pq_p, index=False)
    with pytest.raises(RuntimeError, match="missing required Phase-1 columns"):
        R2.validate_resumed_query_checkpoint(
            pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 5. Non-finite (NaN) score value
    df_nan = df_ok.copy()
    df_nan.loc[1, "glacier_v2"] = float("nan")
    df_nan.to_parquet(pq_p, index=False)
    with pytest.raises(RuntimeError, match="non-finite values"):
        R2.validate_resumed_query_checkpoint(
            pq_p, meta_p, expected_qid=7, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 6. R11: Fractional float query_id (101.9) and string query_id ('101') MUST be rejected!
    pq_101 = qdir / "q_101.parquet"
    meta_101 = qdir / "q_101.meta.json"
    df_101 = _make_valid_phase1_df(qid=101, dataset="d", mol_id="m1", n_rows=2)
    R2._write_meta(meta_101, fp, {"query_id": 101, "n_rows": 2})

    df_flt_q = df_101.copy()
    df_flt_q["query_id"] = 101.9
    df_flt_q.to_parquet(pq_101, index=False)
    with pytest.raises(RuntimeError, match="must be integer dtype"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=101, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    df_str_q = df_101.copy()
    df_str_q["query_id"] = "101"
    df_str_q.to_parquet(pq_101, index=False)
    with pytest.raises(RuntimeError, match="must be integer dtype"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=101, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 7. R11: Fractional meta n_rows (2.9) and fractional/string/bool meta query_id MUST be rejected!
    df_101.to_parquet(pq_101, index=False)
    R2._write_meta(meta_101, fp, {"query_id": 101, "n_rows": 2.9})
    with pytest.raises(RuntimeError, match="non-int n_rows"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=101, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    R2._write_meta(meta_101, fp, {"query_id": 101.9, "n_rows": 2})
    with pytest.raises(RuntimeError, match="exact-int query_id"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=101, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    R2._write_meta(meta_101, fp, {"query_id": True, "n_rows": 2})
    with pytest.raises(RuntimeError, match="exact-int query_id"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=1, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )

    # 8. R11: Non-numeric score column (string '0.6') MUST be rejected!
    R2._write_meta(meta_101, fp, {"query_id": 101, "n_rows": 2})
    df_str_sc = df_101.copy()
    df_str_sc["glacier_v2"] = "0.6"
    df_str_sc.to_parquet(pq_101, index=False)
    with pytest.raises(RuntimeError, match="must be numeric dtype"):
        R2.validate_resumed_query_checkpoint(
            pq_101, meta_101, expected_qid=101, expected_dataset="d", expected_molecule_id="m1",
            accepted_fps={fp},
        )


def test_empty_zero_row_query_checkpoint_roundtrips_and_resumes_cleanly(tmp_path: Path) -> None:
    """R12: 0-seed query produces an explicitly typed empty DataFrame that round-trips through parquet & strict resume."""
    from pipeline.glacier_search import common as C
    from pipeline.glacier_search import v2_remote as R2

    fp = "e" * 64
    empty_df, _ = R2.run_one_query_v2(
        {"query_id": 42, "dataset": "d", "molecule_id": "m_empty", "is_blind_control": False},
        pd.DataFrame(columns=["query_id", "smiles", "key", "formula", "formula_key", "seed_source"]),
        excluded_keys=set(),
        protected_keys=set(),
        specs16=[],
        tier1_engine=None,  # type: ignore[arg-type]
        glacier_scorer=None,  # type: ignore[arg-type]
        flare_v2_scorer=None,  # type: ignore[arg-type]
        w13_scorer=None,
        combiner_v2_cfg={},
    )
    assert len(empty_df) == 0
    assert pd.api.types.is_integer_dtype(empty_df["query_id"].dtype)

    qdir = tmp_path / "queries"
    qdir.mkdir()
    pq_p = qdir / "q_42.parquet"
    meta_p = qdir / "q_42.meta.json"
    empty_df.to_parquet(pq_p, index=False)
    R2._write_meta(meta_p, fp, {"query_id": 42, "n_rows": 0, "parquet_sha256": C.sha256_file(pq_p)})

    manifest_files = {
        "queries/q_42.parquet": {"sha256": C.sha256_file(pq_p), "bytes": pq_p.stat().st_size, "query_id": 42, "n_rows": 0},
        "queries/q_42.meta.json": {"sha256": C.sha256_file(meta_p), "bytes": meta_p.stat().st_size, "query_id": 42, "n_rows": 0},
    }
    reloaded = R2.validate_resumed_query_checkpoint(
        pq_p,
        meta_p,
        expected_qid=42,
        expected_dataset="d",
        expected_molecule_id="m_empty",
        accepted_fps={fp},
        manifest_files=manifest_files,
        strict_manifest=True,
    )
    assert len(reloaded) == 0
    assert list(reloaded.columns) == list(R2.REQUIRED_PHASE1_QUERY_COLS)
    assert pd.api.types.is_integer_dtype(reloaded["query_id"].dtype)
