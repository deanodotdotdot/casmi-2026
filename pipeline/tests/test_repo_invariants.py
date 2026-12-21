"""Fast (<3s) repository invariant test suite.

Guards three high-value structural invariants without touching `build/` or external CASMI data:
  (a) Config <-> Notebook parity: every `OptionSpec` in `pipeline/config.py` with `notebook_const`
      exists at module level in `pipeline/deploy/notebook.py` with an exact matching default, and
      every profile JSON in `pipeline/profiles/*.json` loads cleanly and round-trips through
      `kaggle_upload.notebook_source(...)` + `notebook.stack_options()` with zero dropped options.
  (b) Zero forbidden imports in production code: AST-scans every `.py` file under `pipeline/`
      (excluding `pipeline/results/`, `pipeline/tests/`, `pipeline/docs/`) and asserts zero
      `Import` or `ImportFrom` statements referencing `pipeline.results`, `legacy_pipeline`, or
      `legacy-pipeline` (keeping offline Kaggle `code.zip` clean).
  (c) CASMI lock enforcement on dataset names and resolved paths: verifies `judge.py`,
      `dev04_cube.py`, `frozen_baselines.py`, and `colab_batch_score.py` refuse CASMI dataset
      names and resolved CASMI file/dir paths (including symlink and relative aliases) unless
      `--casmi-locked` + a valid reviewer PASS record are supplied.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

import pipeline.config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import ROOT

NOTEBOOK_PATH = ROOT / "pipeline" / "deploy" / "notebook.py"
KAGGLE_UPLOAD_PATH = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
PROFILES_DIR = ROOT / "pipeline" / "profiles"

_EXCLUDED_PROD_PREFIXES = (
    "pipeline/results/",
    "pipeline/tests/",
    "pipeline/docs/",
)
_FORBIDDEN_IMPORT_PREFIXES = (
    "pipeline.results",
    "legacy_pipeline",
    "legacy-pipeline",
)


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location("_inv_kaggle_upload", KAGGLE_UPLOAD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_module_level_constants(path: Path) -> dict[str, Any]:
    """AST-parse top-level simple assignments `NAME = <literal>` in `path` without executing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        consts[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            try:
                consts[node.target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return consts


# ============================================================================== (a) Config <-> Notebook parity


def test_config_notebook_const_parity_ast() -> None:
    """Every OptionSpec with `notebook_const` must exist at module level in `notebook.py` with exact matching default."""
    nb_consts = _parse_module_level_constants(NOTEBOOK_PATH)
    missing: list[str] = []
    mismatched: list[str] = []

    for spec in CFG.OPTION_SPECS:
        if spec.notebook_const is None:
            continue
        const = spec.notebook_const
        expected = spec.eff_notebook_default
        if const not in nb_consts:
            missing.append(f"{const} (for config key {spec.key!r}, expected {expected!r})")
            continue
        actual = nb_consts[const]
        if CFG.value_changed(actual, expected):
            mismatched.append(
                f"{const}: notebook.py has {actual!r} ({type(actual).__name__}), "
                f"config.py expects {expected!r} ({type(expected).__name__})"
            )

    assert not missing, "Missing module-level constants in notebook.py:\n  " + "\n  ".join(missing)
    assert not mismatched, "Default mismatches between config.py and notebook.py:\n  " + "\n  ".join(mismatched)


def test_all_profiles_load_and_roundtrip_through_notebook_source() -> None:
    """Every profile JSON in `pipeline/profiles/*.json` loads cleanly and round-trips through
    `kaggle_upload.notebook_source(...)` + `notebook.stack_options()` with zero dropped options."""
    profile_files = sorted(PROFILES_DIR.glob("*.json"))
    assert profile_files, f"no profile JSON files found in {PROFILES_DIR}"
    ku = _load_kaggle_upload()

    def _fake_one(name: str) -> Path:
        return Path("/fake_kaggle_input") / name

    def _fake_copy(src: Path, tag: str) -> Path:
        return Path("/fake_tmp") / tag / src.name

    for pf in profile_files:
        # 1. Loads cleanly in both local and kaggle modes
        pcfg_local = CFG.PipelineConfig.from_profile(pf.stem, kaggle_mode=False)
        pcfg_kaggle = CFG.PipelineConfig.from_profile(pf.stem, kaggle_mode=True)
        assert pcfg_local.weights == pcfg_kaggle.weights

        stack_in = pcfg_kaggle.to_stack_options()
        # 2. Patches notebook.py cleanly via kaggle_upload.notebook_source
        patched_src = ku.notebook_source(pcfg_kaggle.weights, stack_options=stack_in or None)
        ns: dict[str, Any] = {}
        exec(compile(patched_src, f"<profile:{pf.stem}>", "exec"), ns)

        assert ns["WEIGHTS"] == pcfg_kaggle.weights
        # 3. Round-trips through notebook.stack_options() with zero dropped options
        stack_out = ns["stack_options"](one_fn=_fake_one, copy_fn=_fake_copy)
        expected_keys = {CFG.SPEC_BY_STACK_KEY[k].key for k in stack_in}
        assert set(stack_out.keys()) == expected_keys, (
            f"profile {pf.name}: round-trip key mismatch: "
            f"dropped={sorted(expected_keys - set(stack_out))}, "
            f"extra={sorted(set(stack_out) - expected_keys)}"
        )
        for stack_k, raw_val in stack_in.items():
            spec = CFG.SPEC_BY_STACK_KEY[stack_k]
            out_val = stack_out[spec.key]
            if spec.kaggle_filename and isinstance(raw_val, list):  # a path_list option: one file name per entry
                assert [Path(v).name for v in out_val] == raw_val, (
                    f"profile {pf.name}: {spec.key} filename mismatch ({out_val!r} vs {raw_val!r})"
                )
            elif spec.kaggle_filename:
                assert Path(out_val).name == raw_val, (
                    f"profile {pf.name}: {spec.key} filename mismatch ({out_val!r} vs {raw_val!r})"
                )
            else:
                assert not CFG.value_changed(out_val, raw_val), (
                    f"profile {pf.name}: {spec.key} value mismatch ({out_val!r} vs {raw_val!r})"
                )


# ============================================================================== (b) Zero forbidden imports in production code


def _scan_forbidden_imports(py_file: Path) -> list[str]:
    """Return any forbidden Import / ImportFrom references found in `py_file` via AST (including relative imports)."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(p + ".") for p in _FORBIDDEN_IMPORT_PREFIXES):
                    hits.append(f"L{node.lineno}: import {name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0:
                if any(mod == p or mod.startswith(p + ".") for p in _FORBIDDEN_IMPORT_PREFIXES):
                    hits.append(f"L{node.lineno}: from {mod} import ...")
                elif mod == "pipeline":
                    for alias in node.names:
                        if alias.name == "results":
                            hits.append(f"L{node.lineno}: from pipeline import results")
            else:
                # Relative imports inside `pipeline/` referencing `results` (e.g. `from .results import ...`,
                # `from ..results.foo import ...`, `from .. import results`)
                if mod == "results" or mod.startswith("results."):
                    hits.append(f"L{node.lineno}: from {'.' * node.level}{mod} import ...")
                elif mod == "":
                    for alias in node.names:
                        if alias.name == "results":
                            hits.append(f"L{node.lineno}: from {'.' * node.level} import results")
    return hits


def test_zero_forbidden_imports_in_production_pipeline() -> None:
    """AST-scan every `.py` under `pipeline/` (excluding results/, tests/, docs/) for forbidden imports."""
    prod_files = sorted(
        p for p in (ROOT / "pipeline").rglob("*.py")
        if not p.relative_to(ROOT).as_posix().startswith(_EXCLUDED_PROD_PREFIXES)
    )
    assert prod_files, "expected production .py files under pipeline/"
    violations: list[str] = []
    for py_file in prod_files:
        rel = py_file.relative_to(ROOT).as_posix()
        for hit in _scan_forbidden_imports(py_file):
            violations.append(f"{rel}:{hit}")
    assert not violations, "Forbidden imports in production pipeline code:\n  " + "\n  ".join(violations)


# ============================================================================== (c) CASMI lock enforcement on resolved paths


def _write_pass_record(path: Path, text: str = "Verdict: PASS\n") -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_casmi_lock_judge_and_dev04_cube(tmp_path: Path) -> None:
    """`judge.enforce_casmi_guard` and `dev04_cube.assert_no_casmi` strictly guard CASMI datasets."""
    pass_rec = _write_pass_record(tmp_path / "pass.md", "Pre-run review\nVerdict: PASS\n")
    blocked_rec = _write_pass_record(tmp_path / "blocked.md", "Verdict: BLOCKED\n")
    empty_rec = _write_pass_record(tmp_path / "empty.md", "   \n")

    # judge.enforce_casmi_guard refuses CASMI without flag, without record, or with BLOCKED/empty record
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi_2022_transfer"], casmi_locked=False, reviewer_pass_record=pass_rec)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi_2017"], casmi_locked=True, reviewer_pass_record=None)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi_2022_transfer"], casmi_locked=True, reviewer_pass_record=tmp_path / "missing.md")
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi_2022_transfer"], casmi_locked=True, reviewer_pass_record=blocked_rec)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        J.enforce_casmi_guard(["casmi_2022_transfer"], casmi_locked=True, reviewer_pass_record=empty_rec)
    # Refuses mixing CASMI and dev datasets even with flag + PASS record
    with pytest.raises(ValueError, match="cannot mix CASMI"):
        J.enforce_casmi_guard(["casmi_2022_transfer", "enveda_np"], casmi_locked=True, reviewer_pass_record=pass_rec)
    # Allows CASMI only when both --casmi-locked AND valid PASS record are supplied
    J.enforce_casmi_guard(["casmi_2022_transfer", "casmi_2017"], casmi_locked=True, reviewer_pass_record=pass_rec)

    # dev04_cube.assert_no_casmi unconditionally refuses CASMI and unknown datasets
    for bad in ("casmi_2022_transfer", "casmi_2017", "CASMI_2022", "/tmp/casmi_2022/spectra.parquet", "unknown_set"):
        with pytest.raises(ValueError, match="STRICT CASMI LOCK"):
            DC.assert_no_casmi([bad])
    DC.assert_no_casmi(list(DC.DEV_DATASETS))


def test_casmi_lock_frozen_baselines(tmp_path: Path) -> None:
    """`frozen_baselines` refuses CASMI datasets by name, manifest flag, path, or symlink alias unless unlocked."""
    pass_rec = _write_pass_record(tmp_path / "pass.md", "Verdict: PASS\n")

    # 1. build_from_cube unconditionally refuses CASMI
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB.build_from_cube("wave_d_s4_t1a", datasets=["casmi_2022_transfer"], out_root=tmp_path / "fb_out")

    # 2. _verify_entry_files refuses CASMI by is_casmi flag, rel_dir, or registered_from path
    prof_dir = tmp_path / "fb" / "wave_d_s4_t1a"
    entry_dir = prof_dir / "alias_ds" / "noref"
    entry_dir.mkdir(parents=True)
    for fname in ("ranked.parquet", "molecules.parquet"):
        (entry_dir / fname).write_bytes(b"stub")
    stub_files = {
        "ranked.parquet": {"sha256": "0" * 64, "rel_dir": "alias_ds/noref", "rel_path": "alias_ds/noref/ranked.parquet"},
        "molecules.parquet": {"sha256": "0" * 64, "rel_dir": "alias_ds/noref", "rel_path": "alias_ds/noref/molecules.parquet"},
    }

    # Alias dataset name with CASMI in registered_from path must still be refused without unlock
    entry_via_reg = {"rel_dir": "alias_ds/noref", "is_casmi": False, "registered_from": "/data/casmi_2022_transfer/noref", "files": stub_files}
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB._verify_entry_files(prof_dir, entry_via_reg, dataset="alias_ds", mode="noref", verify_hashes=False, casmi_locked=False)

    # Alias dataset name with is_casmi=True flag must be refused without unlock, and accepted with unlock + PASS
    entry_flagged = {"rel_dir": "alias_ds/noref", "is_casmi": True, "files": stub_files}
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        FB._verify_entry_files(prof_dir, entry_flagged, dataset="alias_ds", mode="noref", verify_hashes=False, casmi_locked=False)
    resolved = FB._verify_entry_files(
        prof_dir, entry_flagged, dataset="alias_ds", mode="noref", verify_hashes=False,
        casmi_locked=True, reviewer_pass_record=pass_rec,
    )
    assert resolved == entry_dir.resolve()

    # Symlinked entry dir pointing to a CASMI directory is refused outright
    casmi_real = tmp_path / "casmi_2022_transfer" / "noref"
    casmi_real.mkdir(parents=True)
    sym_parent = prof_dir / "sym_ds"
    sym_parent.mkdir(parents=True)
    (sym_parent / "noref").symlink_to(casmi_real)
    entry_sym = {"rel_dir": "sym_ds/noref", "is_casmi": False, "files": stub_files}
    with pytest.raises(ValueError, match="must not be a symlink"):
        FB._verify_entry_files(prof_dir, entry_sym, dataset="sym_ds", mode="noref", verify_hashes=False, casmi_locked=False)


def test_casmi_lock_colab_batch_score_resolved_paths(tmp_path: Path, monkeypatch) -> None:
    """`colab_batch_score.enforce_casmi_lock` refuses CASMI dataset names and resolved symlink/relative aliases."""
    pass_rec = _write_pass_record(tmp_path / "pass.md", "Reviewer audit\nStatus: PASS\n")
    blocked_rec = _write_pass_record(tmp_path / "blocked.md", "Status: BLOCKED\n")

    casmi_dir = tmp_path / "hidden_casmi_2022_transfer"
    casmi_dir.mkdir()
    casmi_spec = casmi_dir / "spectra.parquet"
    casmi_cands = casmi_dir / "candidates.parquet"
    casmi_spec.write_bytes(b"stub")
    casmi_cands.write_bytes(b"stub")

    # Symlink alias with innocuous name pointing to CASMI file
    alias_dir = tmp_path / "innocuous"
    alias_dir.mkdir()
    sym_spec = alias_dir / "dev_spectra.parquet"
    sym_cands = alias_dir / "dev_cands.parquet"
    sym_spec.symlink_to(casmi_spec)
    sym_cands.symlink_to(casmi_cands)

    # Relative path traversal alias (`../hidden_casmi_2022_transfer/spectra.parquet`)
    monkeypatch.chdir(alias_dir)
    rel_alias = Path("..") / "hidden_casmi_2022_transfer" / "spectra.parquet"

    # 1. Dataset name refused without lock
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(dataset="casmi_2022_transfer", casmi_locked=False, reviewer_pass_record=pass_rec)

    # 2. Symlink alias to CASMI spectra refused without lock
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(spectra_path=sym_spec, casmi_locked=False, reviewer_pass_record=pass_rec)

    # 3. Symlink alias to CASMI candidates refused without lock or with BLOCKED record
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(candidates_path=sym_cands, casmi_locked=False, reviewer_pass_record=pass_rec)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(candidates_path=sym_cands, casmi_locked=True, reviewer_pass_record=blocked_rec)

    # 4. Relative path alias to CASMI refused without lock
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        CBS.enforce_casmi_lock(spectra_path=rel_alias, casmi_locked=False, reviewer_pass_record=pass_rec)

    # 5. Allowed ONLY when BOTH casmi_locked=True AND valid PASS record are supplied
    CBS.enforce_casmi_lock(
        dataset="casmi_2022_transfer",
        spectra_path=sym_spec,
        candidates_path=sym_cands,
        casmi_locked=True,
        reviewer_pass_record=pass_rec,
    )


# ============================================================================== (d) Structured experiment summaries


def test_experiment_summaries_valid_and_sync_markers(tmp_path: Path) -> None:
    """All discovered `pipeline/results/*/summary.json` records validate cleanly, and `sync_marked_section`
    never clobbers hand-written Markdown outside the auto-summary markers."""
    from pipeline.results import summary_registry as SR

    discovered = SR.discover_summaries()
    assert len(discovered) >= 3, f"expected >= 3 validated sprint summaries, found {len(discovered)}"
    for path, data in discovered:
        errs = SR.validate_summary(data, root=ROOT, check_paths=True)
        assert not errs, f"{path} failed validation: {errs}"

    summaries = [d for _, d in discovered]
    hist_md = SR.render_history_markdown(summaries)
    road_md = SR.render_roadmap_rows(summaries)
    assert "track1a_library_rule" in hist_md and "track2a_virtual_np" in hist_md and "track2b_regio_v2" in hist_md
    assert "| `track1a_library_rule` |" in road_md

    # Refuses to modify a doc without markers
    no_markers = tmp_path / "plain.md"
    no_markers.write_text("# Hand-written doc\nKeep me.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected exactly one"):
        SR.sync_marked_section(no_markers, road_md)
    assert no_markers.read_text(encoding="utf-8") == "# Hand-written doc\nKeep me.\n"

    # Updates ONLY inside markers and is idempotent on second call
    marked = tmp_path / "marked.md"
    marked.write_text(f"# Top\n{SR.BEGIN_MARKER}\nold\n{SR.END_MARKER}\n# Bottom\n", encoding="utf-8")
    assert SR.sync_marked_section(marked, road_md) is True
    after = marked.read_text(encoding="utf-8")
    assert after.startswith("# Top\n") and after.endswith("\n# Bottom\n")
    assert "| `track1a_library_rule` |" in after
    assert SR.sync_marked_section(marked, road_md) is False

    # Atomic write safety: if os.replace fails, original content is preserved and temp file is cleaned up
    orig_replace = SR.os.replace
    replace_calls: list[tuple[str, Path]] = []

    def _failing_replace(src, dst):
        replace_calls.append((str(src), Path(dst)))
        raise OSError("simulated atomic replace failure")

    SR.os.replace = _failing_replace
    try:
        with pytest.raises(OSError, match="simulated atomic replace failure"):
            SR.sync_marked_section(marked, "updated-body\n")
    finally:
        SR.os.replace = orig_replace

    assert len(replace_calls) == 1
    assert not Path(replace_calls[0][0]).exists(), "temp file was not cleaned up after replace failure"
    assert marked.read_text(encoding="utf-8") == after, "original file was corrupted on failed atomic write"

    # Relative forbidden import scanner check
    bad_rel = tmp_path / "bad_rel.py"
    bad_rel.write_text("from .results import summary_registry\nfrom .. import results\n", encoding="utf-8")
    rel_hits = _scan_forbidden_imports(bad_rel)
    assert len(rel_hits) == 2, f"expected 2 relative forbidden import hits, got {rel_hits}"

