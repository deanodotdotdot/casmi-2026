"""Unit tests for the reusable fast local live-smoke harness (`scripts/fast_live_smoke.py`)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.paths import ROOT


def _load_smoke_mod():
    spec = importlib.util.spec_from_file_location("fast_live_smoke", ROOT / "scripts/fast_live_smoke.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_guardrail_blocks_large_cohorts_and_multi_run_grinds() -> None:
    mod = _load_smoke_mod()
    # Allowed on CPU: <=3 mols/ds and <=5 runs
    mod.enforce_cpu_guardrail(n_tims=3, n_enveda=0, n_jobs=3, allow_slow_cpu=False, has_cuda=False)
    mod.enforce_cpu_guardrail(n_tims=3, n_enveda=2, n_jobs=5, allow_slow_cpu=False, has_cuda=False)

    # Blocked on CPU: 17 TIMS Bench or 12 Enveda molecules
    with pytest.raises(ValueError, match="fast local verification cap"):
        mod.enforce_cpu_guardrail(n_tims=17, n_enveda=0, n_jobs=2, allow_slow_cpu=False, has_cuda=False)
    with pytest.raises(ValueError, match="fast local verification cap"):
        mod.enforce_cpu_guardrail(n_tims=3, n_enveda=12, n_jobs=2, allow_slow_cpu=False, has_cuda=False)

    # Blocked on CPU: 11 runs
    with pytest.raises(ValueError, match="fast local verification cap"):
        mod.enforce_cpu_guardrail(n_tims=3, n_enveda=3, n_jobs=11, allow_slow_cpu=False, has_cuda=False)

    # Allowed when CUDA is present or explicitly overridden
    mod.enforce_cpu_guardrail(n_tims=17, n_enveda=12, n_jobs=11, allow_slow_cpu=False, has_cuda=True)
    mod.enforce_cpu_guardrail(n_tims=17, n_enveda=12, n_jobs=11, allow_slow_cpu=True, has_cuda=False)


def test_plan_jobs_reuses_parity_branch_as_baseline(tmp_path: Path) -> None:
    mod = _load_smoke_mod()
    jobs = mod.plan_jobs(
        repo_root=ROOT,
        main_repo=ROOT,
        trees_root=tmp_path / "trees",
        datasets=["timsbench_plant_standards"],
        conditions=("A_noref",),
        profile="w16_sub2_w1a_search",
        base_profile="w16_sub1_c3_placer_twohop",
        check_off_parity=True,
        extra_sets=[],
    )
    roles = [j["role"] for j in jobs]
    # parity_main + parity_branch (reused as base!) + cand = 3 runs total, not 4
    assert roles == ["parity_main", "parity_branch", "cand"]


def test_dry_run_cli_and_compare_ranked_dirs(tmp_path: Path, capsys) -> None:
    mod = _load_smoke_mod()
    rc = mod.main([
        "--profile", "w16_sub2_w1a_search",
        "--base-profile", "w16_sub1_c3_placer_twohop",
        "--out", str(tmp_path / "smoke"),
        "--n-tims", "3",
        "--n-enveda", "0",
        "--check-off-parity",
        "--dry-run",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_jobs"] == 3
    assert payload["n_tims"] == 3

    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir(); b_dir.mkdir()
    df = pd.DataFrame({
        "molecule_id": ["m1", "m1"],
        "rank": [1, 2],
        "key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        "score": [1.5, np.nan],
        "source": ["db", "reach"],
    })
    df.to_parquet(a_dir / "ranked.parquet", index=False)
    df.to_parquet(b_dir / "ranked.parquet", index=False)
    assert mod.compare_ranked_dirs(a_dir, b_dir)["all_equal"] is True

    df2 = df.copy()
    df2.loc[0, "score"] = 1.5001
    df2.to_parquet(b_dir / "ranked.parquet", index=False)
    cmp = mod.compare_ranked_dirs(a_dir, b_dir)
    assert cmp["all_equal"] is False
    assert cmp["max_abs_diff"] == pytest.approx(1e-4, rel=1e-3)
