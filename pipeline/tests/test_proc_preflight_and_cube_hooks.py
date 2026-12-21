"""Unit tests for `pipeline/evaluation/cube_hooks.py` and `scripts/preflight_branch.py`."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipeline.evaluation import cube_hooks as CH
from pipeline.paths import ROOT

PREFLIGHT_SCRIPT = ROOT / "scripts" / "preflight_branch.py"


# ==============================================================================
# 1. `pipeline/evaluation/cube_hooks.py` tests
# ==============================================================================


def test_shortlist_mask_integer_indices_vs_buggy_bool_cast() -> None:
    """`judge.py:743` passes integer indices including 0; bool-casting them is a bug."""
    n = 10
    ctx = {"short": np.array([0, 2, 5, 9], dtype=np.int64)}
    mask = CH.shortlist_mask(n, ctx)
    expected = np.array([True, False, True, False, False, True, False, False, False, True])
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, expected)
    assert np.array_equal(CH.shortlist_indices(n, ctx), np.array([0, 2, 5, 9]))


def test_shortlist_mask_boolean_empty_and_candidate_fallback() -> None:
    n = 5
    bool_mask = np.array([False, True, False, True, False], dtype=bool)
    out = CH.shortlist_mask(n, {"short": bool_mask})
    assert np.array_equal(out, bool_mask)
    assert out is not bool_mask

    # Empty integer array and empty list
    assert np.array_equal(CH.shortlist_mask(n, {"short": np.array([], dtype=np.int64)}), np.zeros(n, dtype=bool))
    assert np.array_equal(CH.shortlist_mask(n, {"short": []}), np.zeros(n, dtype=bool))
    assert np.array_equal(CH.shortlist_mask(0, {"short": []}), np.zeros(0, dtype=bool))

    # Fallback to candidates["in_shortlist"]
    cand = pd.DataFrame({"in_shortlist": [1, 0, 1, 0, 0]})
    assert np.array_equal(
        CH.shortlist_mask(n, {"candidates": cand}),
        np.array([True, False, True, False, False]),
    )


def test_shortlist_mask_validation_errors() -> None:
    with pytest.raises(ValueError):
        CH.shortlist_mask(-1, {"short": []})
    with pytest.raises(IndexError):
        CH.shortlist_mask(5, {"short": np.array([0, 5], dtype=np.int64)})
    with pytest.raises(IndexError):
        CH.shortlist_mask(5, {"short": np.array([-1, 2], dtype=np.int64)})
    with pytest.raises(ValueError):
        CH.shortlist_mask(5, {"short": np.array([True, False], dtype=bool)})
    with pytest.raises(TypeError):
        CH.shortlist_mask(5, {"short": np.array([0.0, 1.0], dtype=np.float64)})
    with pytest.raises(KeyError):
        CH.shortlist_mask(5, {})


def test_shortlist_zscore_finite_and_per_molecule() -> None:
    raw = np.array([1.0, 3.0, 5.0, np.nan, 10.0, 20.0, 7.0, 4.0, 4.0], dtype=np.float64)
    mol_short = np.array([0, 0, 0, 0, 1, 1, 2, 3, 3], dtype=np.int64)
    z = CH.shortlist_zscore(raw, mol_short, n_mol=4)
    assert np.all(np.isfinite(z))
    # Molecule 0: [1, 3, 5] -> [-1.2247, 0, +1.2247], NaN -> 0
    assert np.isclose(z[0], -np.sqrt(1.5))
    assert np.isclose(z[1], 0.0)
    assert np.isclose(z[2], np.sqrt(1.5))
    assert z[3] == 0.0
    # Molecule 1: [10, 20] -> [-1, +1]
    assert np.allclose(z[4:6], [-1.0, 1.0])
    # Molecule 2 (single candidate) and Molecule 3 (constant) -> 0.0
    assert z[6] == 0.0
    assert np.allclose(z[7:9], [0.0, 0.0])


def test_apply_variance_locked_channel_blend_exact_std_and_noop() -> None:
    rng = np.random.default_rng(42)
    mol_short = np.repeat(np.arange(4, dtype=np.int64), 6)
    sp_base = rng.normal(loc=2.5, scale=1.7, size=len(mol_short))
    z1 = CH.shortlist_zscore(rng.normal(size=len(mol_short)), mol_short, n_mol=4)
    z2 = CH.shortlist_zscore(rng.normal(size=len(mol_short)), mol_short, n_mol=4)

    # Default-OFF weight=0.0 is bit-exact no-op
    sp_noop, st_noop = CH.apply_variance_locked_channel_blend(
        sp_base, z1, mol_short, n_mol=4, weight=0.0, z_secondary=z2, secondary_frac=0.25
    )
    assert st_noop["noop"] is True
    assert float(np.max(np.abs(sp_noop - sp_base))) == 0.0

    # Active blend preserves exact per-molecule mean and std (stdR == 1.0)
    sp_new, stats = CH.apply_variance_locked_channel_blend(
        sp_base, z1, mol_short, n_mol=4, weight=0.20, z_secondary=z2, secondary_frac=0.25
    )
    assert stats["molecules_blended"] == 4
    assert stats["max_abs_std_ratio_err"] < 1e-10
    assert abs(stats["mean_std_ratio"] - 1.0) < 1e-8
    for mi in range(4):
        idx = mol_short == mi
        assert np.isclose(np.mean(sp_new[idx]), np.mean(sp_base[idx]), atol=1e-12)
        assert np.isclose(np.std(sp_new[idx]), np.std(sp_base[idx]), rtol=1e-12, atol=1e-12)
    assert not np.allclose(sp_new, sp_base)

    # Negative weight rejected
    with pytest.raises(ValueError):
        CH.apply_variance_locked_channel_blend(sp_base, z1, mol_short, n_mol=4, weight=-0.05)


def test_apply_conditional_pubchem_blend_and_casmi_guard() -> None:
    # 2 molecules x 4 shortlisted candidates each:
    # mol 0: top1 is annotated (is_pub=False) -> gets w_base=0.015
    # mol 1: top1 is PubChem-only (is_pub=True) -> gets w_pub=0.25
    mol_short = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    sp_base = np.array([4.0, 2.0, 1.0, 0.5, 4.0, 2.0, 1.0, 0.5], dtype=np.float64)
    base_score = sp_base.copy()
    is_pub = np.array([False, True, True, True, True, False, False, False], dtype=bool)
    raw_h2 = np.array([0.1, 0.9, 0.4, 0.2, 0.1, 0.9, 0.4, 0.2], dtype=np.float64)
    raw_h1 = np.array([0.2, 0.8, 0.3, 0.1, 0.2, 0.8, 0.3, 0.1], dtype=np.float64)

    sp_cond, stats = CH.apply_conditional_pubchem_blend(
        sp_base,
        raw_h2,
        mol_short,
        n_mol=2,
        base_score=base_score,
        is_pubchem_only=is_pub,
        raw_secondary=raw_h1,
        mode="mol_top1_pubchem",
        w_base=0.015,
        w_pub=0.25,
        secondary_frac=0.25,
    )
    assert stats["molecules_blended"] == 2
    assert stats["molecules_elevated"] == 1
    assert stats["max_abs_std_ratio_err"] < 1e-10
    # Mol 1 (elevated) moved more than mol 0 (base)
    diff_m0 = float(np.max(np.abs(sp_cond[:4] - sp_base[:4])))
    diff_m1 = float(np.max(np.abs(sp_cond[4:] - sp_base[4:])))
    assert diff_m1 > 5.0 * diff_m0

    # Zero weights -> bit-exact no-op
    sp_zero, st_zero = CH.apply_conditional_pubchem_blend(
        sp_base,
        raw_h2,
        mol_short,
        n_mol=2,
        base_score=base_score,
        is_pubchem_only=is_pub,
        mode="mol_top1_pubchem",
        w_base=0.0,
        w_pub=0.0,
    )
    assert st_zero["noop"] is True
    assert float(np.max(np.abs(sp_zero - sp_base))) == 0.0

    # CASMI lock helper
    CH.assert_no_casmi_dataset("enveda_0_4")
    with pytest.raises(PermissionError):
        CH.assert_no_casmi_dataset("casmi_2022_transfer")


def test_apply_conditional_pubchem_blend_elevated_count_excludes_skipped_mols() -> None:
    """Molecules skipped because std(sp_base)==0 or z==0 must not increment molecules_elevated."""
    mol_short = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    # mol 0: constant sp_base (skipped); mol 1: non-constant sp_base (blended)
    sp_base = np.array([2.0, 2.0, 2.0, 4.0, 2.0, 1.0], dtype=np.float64)
    is_pub = np.array([True, True, True, True, False, False], dtype=bool)
    raw = np.array([0.1, 0.5, 0.9, 0.1, 0.5, 0.9], dtype=np.float64)

    _, stats = CH.apply_conditional_pubchem_blend(
        sp_base,
        raw,
        mol_short,
        n_mol=2,
        base_score=sp_base,
        is_pubchem_only=is_pub,
        mode="mol_top1_pubchem",
        w_base=0.015,
        w_pub=0.25,
    )
    assert stats["molecules_blended"] == 1
    assert stats["molecules_elevated"] == 1


def test_extract_shortlist_spectral_base_matches_judge_parity() -> None:
    """`extract_shortlist_spectral_base` must reproduce `judge.py:671,693,746` to < 1e-12."""
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import combiner

    a_default = float(combiner.resolve(J.ENS4_WEIGHT_SET)["a"])
    assert a_default > 0.0

    cand = pd.DataFrame(
        {
            "prior": [1.5, -0.5, 0.2, 2.0],
            "formula_llr_fix3": [3.0, -1.0, 0.5, 4.0],
            "formula_llr_legacy": [1.0, 2.0, -3.0, 0.0],
        }
    )
    sp_true = np.array([5.2, -1.3, 0.8, 3.1], dtype=np.float64)
    sl_idx = np.array([0, 2, 3], dtype=np.int64)

    # 1. Omitted weight_set defaults to ENS4 and use_fix3_formula defaults to True
    tot_fix3 = cand["prior"].to_numpy() + a_default * cand["formula_llr_fix3"].to_numpy() + sp_true
    rec_fix3 = CH.extract_shortlist_spectral_base(tot_fix3, {"candidates": cand, "spec": {}}, sl_idx)
    assert float(np.max(np.abs(rec_fix3 - sp_true[sl_idx]))) < 1e-12

    # 2. Explicit use_fix3_formula=False reads formula_llr_legacy
    tot_leg = cand["prior"].to_numpy() + a_default * cand["formula_llr_legacy"].to_numpy() + sp_true
    rec_leg = CH.extract_shortlist_spectral_base(
        tot_leg,
        {"candidates": cand, "spec": {"use_fix3_formula": False}},
        sl_idx,
    )
    assert float(np.max(np.abs(rec_leg - sp_true[sl_idx]))) < 1e-12


# ==============================================================================
# 2. `scripts/preflight_branch.py` synthetic git fixture tests
# ==============================================================================


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_synthetic_repo(tmp_path: Path) -> tuple[Path, str]:
    """Create a minimal git repo with `main` branch and existing `graveyard.jsonl`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test Agent")

    (repo / "pipeline" / "docs").mkdir(parents=True)
    (repo / "pipeline" / "results" / "existing_exp").mkdir(parents=True)
    (repo / "pipeline" / "results" / "existing_exp" / "README.md").write_text("# Existing\n", encoding="utf-8")
    existing_gy = {
        "id": "existing-deadend-01dec",
        "date": "2026-12-01",
        "track": "track3",
        "idea": "Existing dead end",
        "verdict": "DROP",
        "evidence": "np_0_4 -0.002",
        "why_failed": "No signal",
        "rule": "Do not repeat",
        "ref": "pipeline/results/existing_exp/README.md",
    }
    (repo / "pipeline" / "docs" / "graveyard.jsonl").write_text(json.dumps(existing_gy) + "\n", encoding="utf-8")
    (repo / "README.md").write_text("# Synthetic Repo\n", encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial main commit")
    main_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "exp-feature")
    return repo, main_sha


def _run_preflight_cli(repo: Path, *extra_args: str) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, str(PREFLIGHT_SCRIPT), "--repo-root", str(repo), "--base", "main", "--json", *extra_args],
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip(), f"empty stdout; stderr={proc.stderr}"
    return proc.returncode, json.loads(proc.stdout)


def _check_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in report["checks"]}


def test_preflight_clean_passing_branch(tmp_path: Path) -> None:
    repo, _ = _init_synthetic_repo(tmp_path)
    exp_dir = repo / "pipeline" / "results" / "exp_clean"
    exp_dir.mkdir(parents=True)
    (exp_dir / "hook.py").write_text(
        "from pipeline.evaluation.cube_hooks import shortlist_mask, assert_no_casmi_dataset\n"
        "from pipeline.evaluation import identity\n"
        "def run(ds, ctx):\n"
        "    assert_no_casmi_dataset(ds)\n"
        "    # casmi-exclusion-only: answer keys ONLY, never read spectra\n"
        "    _ = catalog.answers('casmi2022')\n"
        "    prot = identity.load_protected()  # resolves final_slice_t1.txt\n"
        "    mask = shortlist_mask(len(ctx['candidates']), ctx)\n"
        "    return mask, prot\n",
        encoding="utf-8",
    )
    valid_gy = {
        "id": "exp-clean-06dec",
        "date": "2026-12-06",
        "track": "track3",
        "idea": "Clean test",
        "verdict": "DROP",
        "evidence": "np_0_4 +0.0000",
        "why_failed": "Flat",
        "rule": "Keep clean",
        "ref": "pipeline/results/exp_clean/README.md",
    }
    (exp_dir / "README.md").write_text(
        "# Clean Exp\n\n"
        "Evaluated with `judge.py cube --tier dev04` (incremental delta vs 0.492 full-stack baseline).\n"
        "Script: `pipeline/results/exp_clean/hook.py`.\n\n"
        "## Proposed graveyard.jsonl\n\n"
        "```json\n"
        + json.dumps(valid_gy)
        + "\n```\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add experiment code and README")
    branch_sha = _git(repo, "rev-parse", "--short", "HEAD")

    summary = {
        "schema_version": "experiment_summary/v1",
        "id": "exp_clean",
        "date_utc": "2026-12-06T03:00:00Z",
        "branch": "exp-feature",
        "track": "track3",
        "title": "Clean experiment",
        "verdict": "DROP",
        "hypothesis": "Test hypothesis",
        "outcome": "Flat",
        "metrics": {"np_0_4_noref_delta": 0.0},
        "record_path": "pipeline/results/exp_clean/README.md",
        "commit": branch_sha,
        "merged": False,
        "graveyard_id": "exp-clean-06dec",
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add valid summary.json")

    rc, report = _run_preflight_cli(repo)
    assert rc == 0, json.dumps(report, indent=2)
    assert report["passed"] is True


def test_preflight_flags_raw_final_slice_and_short_bool_cast_and_casmi_read(tmp_path: Path) -> None:
    repo, _ = _init_synthetic_repo(tmp_path)
    exp_dir = repo / "pipeline" / "results" / "exp_bad"
    exp_dir.mkdir(parents=True)
    (exp_dir / "bad_script.py").write_text(
        "import numpy as np\n"
        "keys = open('legacy-pipeline/benchmark/frozen/final_slice_t1.txt').read().splitlines()\n"
        "specs = catalog.spectra('casmi_2022_transfer')\n"
        "short = np.asarray(ctx['short'], dtype=bool)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add buggy dev script")

    rc, report = _run_preflight_cli(repo)
    assert rc == 1
    cm = _check_map(report)
    assert cm["final_slice_t1_protected"]["passed"] is False
    assert cm["no_forbidden_casmi_reads"]["passed"] is False
    assert cm["no_shortlist_bool_cast"]["passed"] is False
    assert "shortlist_mask" in cm["no_shortlist_bool_cast"]["errors"][0]


def test_preflight_flags_bad_graveyard_stale_summary_and_missing_judge_framing(tmp_path: Path) -> None:
    repo, main_sha = _init_synthetic_repo(tmp_path)
    exp_dir = repo / "pipeline" / "results" / "exp_bad_meta"
    exp_dir.mkdir(parents=True)

    # Missing incremental/full-stack framing + bad 8-key graveyard JSON (missing `rule` + extra key)
    bad_gy = {
        "id": "existing-deadend-01dec",  # duplicate!
        "date": "2026-12-06",
        "track": "track3",
        "idea": "Bad",
        "verdict": "DROP",
        "evidence": "flat",
        "why_failed": "flat",
        "extra_key": "nope",
        "ref": "pipeline/results/does_not_exist/README.md",
    }
    (exp_dir / "README.md").write_text(
        "# Bad Meta\n\nRan `judge.py cube --tier dev04` and got +0.001.\n\n"
        "## Graveyard\n\n"
        + json.dumps(bad_gy)
        + "\n",
        encoding="utf-8",
    )
    # Stale commit pointing at main merge-base!
    summary = {
        "schema_version": "experiment_summary/v1",
        "id": "exp_bad_meta",
        "date_utc": "2026-12-06",
        "branch": "exp-feature",
        "track": "track3",
        "title": "Bad meta",
        "verdict": "DROP",
        "hypothesis": "H",
        "outcome": "O",
        "metrics": {"np_0_4": 0.0},
        "record_path": "pipeline/results/exp_bad_meta/README.md",
        "commit": main_sha[:8],
        "merged": False,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add stale summary and bad graveyard")

    rc, report = _run_preflight_cli(repo)
    assert rc == 1
    cm = _check_map(report)
    assert cm["summary_json_valid"]["passed"] is False
    assert "merge-base" in cm["summary_json_valid"]["errors"][0]
    assert cm["graveyard_schema_valid"]["passed"] is False
    assert any("missing required graveyard keys" in e for e in cm["graveyard_schema_valid"]["errors"])
    assert any("duplicate graveyard id" in e for e in cm["graveyard_schema_valid"]["errors"])
    assert cm["readme_judge_baseline_framing"]["passed"] is False


def test_preflight_production_diff_requires_parity_and_invariance_tests(tmp_path: Path) -> None:
    repo, _ = _init_synthetic_repo(tmp_path)
    prod_dir = repo / "pipeline" / "isomer_rank"
    prod_dir.mkdir(parents=True)
    (prod_dir / "new_layer.py").write_text("def score(x, weight=0.0):\n    return x\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Touch production inference without tests")

    rc, report = _run_preflight_cli(repo)
    assert rc == 1
    cm = _check_map(report)
    assert cm["production_invariance_and_parity"]["passed"] is False
    assert any("parity" in e for e in cm["production_invariance_and_parity"]["errors"])

    # Now add a parity + default-OFF bit-exact invariance test and re-run
    test_dir = repo / "pipeline" / "tests"
    test_dir.mkdir(parents=True)
    (test_dir / "test_new_layer_parity.py").write_text(
        "import numpy as np\n"
        "def test_live_vs_cached_parity_and_default_off_invariance():\n"
        "    a = np.array([1.0, 2.0, 3.0])\n"
        "    b = a.copy()\n"
        "    max_abs_diff = float(np.max(np.abs(a - b)))\n"
        "    assert max_abs_diff == 0.0\n"
        "    assert np.allclose(a, b, atol=1e-6)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add parity and default-off invariance test")

    # Static check passes cleanly
    rc2, report2 = _run_preflight_cli(repo)
    assert rc2 == 0, json.dumps(report2, indent=2)
    assert _check_map(report2)["production_invariance_and_parity"]["passed"] is True
    assert "Statically verified" in _check_map(report2)["production_invariance_and_parity"]["summary"]

    # --run-invariance executes pytest and passes
    rc_run, report_run = _run_preflight_cli(repo, "--run-invariance")
    assert rc_run == 0, json.dumps(report_run, indent=2)
    assert "executed" in _check_map(report_run)["production_invariance_and_parity"]["summary"]

    # Also verify --skip-invariance flag works cleanly
    rc3, report3 = _run_preflight_cli(repo, "--skip-invariance")
    assert rc3 == 0
    assert _check_map(report3)["production_invariance_and_parity"]["warnings"]


def test_preflight_no_false_positives_on_exclusions_docstrings_pass_records_and_non_result_readmes(
    tmp_path: Path,
) -> None:
    repo, _ = _init_synthetic_repo(tmp_path)

    # Already-archived README with existing graveyard line on main
    arch_dir = repo / "pipeline" / "results" / "existing_exp"
    existing_gy = {
        "id": "existing-deadend-01dec",
        "date": "2026-12-01",
        "track": "track3",
        "idea": "Existing dead end",
        "verdict": "DROP",
        "evidence": "np_0_4 -0.002",
        "why_failed": "No signal",
        "rule": "Do not repeat",
        "ref": "pipeline/results/existing_exp/README.md",
    }
    _git(repo, "checkout", "main")
    (arch_dir / "README.md").write_text(
        "# Existing\n\n" + json.dumps(existing_gy) + "\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add existing README with graveyard line on main")
    _git(repo, "checkout", "exp-feature")
    _git(repo, "rebase", "main")

    # 1. Edit unrelated prose in already-archived README (must NOT trigger duplicate graveyard id!)
    (arch_dir / "README.md").write_text(
        "# Existing\n\nClarified wording.\n\n" + json.dumps(existing_gy) + "\n", encoding="utf-8"
    )
    # 2. Non-result README citing judge.py without incremental framing (must NOT fail!)
    (repo / "pipeline" / "README.md").write_text(
        "# Pipeline\n\nRun `judge.py` to evaluate.\n", encoding="utf-8"
    )
    # 3. Dev script with docstrings, exclusion filters (!= "external_check", assert not, collect_banned_keys)
    exp_dir = repo / "pipeline" / "results" / "exp_safe"
    exp_dir.mkdir(parents=True)
    (exp_dir / "safe_dev.py").write_text(
        '"""Never read casmi2022, external_check, or final_slice_t1.txt directly."""\n'
        "def filter_dev(df):\n"
        "    banned = collect_banned_keys()\n"
        "    assert not (df['fold'] == 'external_check').any()\n"
        "    return df[df['fold'] != 'external_check'], banned\n",
        encoding="utf-8",
    )
    # 4. Post-PASS locked CASMI script accompanied by rev_exp_pass.json
    locked_dir = repo / "pipeline" / "results" / "exp_locked"
    locked_dir.mkdir(parents=True)
    (locked_dir / "rev_exp_pass.json").write_text('{"verdict": "PASS"}\n', encoding="utf-8")
    (locked_dir / "run_locked_casmi.py").write_text(
        "ds = 'casmi_2022_transfer'\n", encoding="utf-8"
    )

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add safe exclusions, docstrings, pass-gated casmi script, and non-result README")

    rc, report = _run_preflight_cli(repo)
    assert rc == 0, json.dumps(report, indent=2)


def test_preflight_catches_expanded_production_paths(tmp_path: Path) -> None:
    repo, _ = _init_synthetic_repo(tmp_path)
    (repo / "pipeline" / "profiles").mkdir(parents=True, exist_ok=True)
    (repo / "pipeline" / "profiles" / "new_prof.json").write_text("{}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add profile without parity/invariance test")

    rc, report = _run_preflight_cli(repo)
    assert rc == 1
    assert _check_map(report)["production_invariance_and_parity"]["passed"] is False
