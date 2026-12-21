"""Tests for declarative `PipelineConfig` & `--profile` / `--set KEY=VALUE` CLI wiring,
deleted legacy per-option CLI flags, modular `isomer_rank` split, parallel CPU worker sharding
in `ICEBERG`, reviewer-note fixes, and `pair_model` dead-code retirement.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import config as CFG
from pipeline import run as pipeline_run
from pipeline import submission as pipeline_sub
from pipeline.iceberg import _model as IM
from pipeline.iceberg import scorer as IC
from pipeline.isomer_rank import fusion, library_match, stage
from pipeline.paths import INPUTS, ROOT


def _load_kaggle_upload():
    p = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_kaggle_upload_profiles_test", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _count_help_flags(script_rel: str) -> tuple[int, list[str]]:
    res = subprocess.run(
        [sys.executable, "-I", str(ROOT / script_rel), "--help"],
        capture_output=True, text=True, check=True,
    )
    # Count unique `--<flag>` tokens documented in the `options:` section (excluding prose mentions in description)
    opts_part = res.stdout.split("options:", 1)[-1]
    flags = sorted(set(re.findall(r"(?m)^\s*(?:-\w,\s*)?(--[a-z0-9][a-z0-9-]*)", opts_part)))
    return len(flags), flags


def _tiny_iceberg_checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(1234)
    gen = IM.IcebergGen(
        hidden_size=32, layers=2, dropout=0.0, pe_embed_k=14, max_broken=6,
        embed_adduct=True, embed_collision=True, embed_instrument=True,
        embed_elem_group=True, encode_forms=True, add_hs=True, timstof_conditioning=True,
    )
    inten = IM.IcebergInten(
        hidden_size=32, gnn_layers=2, mlp_layers=1, frag_set_layers=1, dropout=0.0,
        pe_embed_k=0, embed_adduct=True, embed_collision=True, embed_instrument=True,
        embed_elem_group=True, encode_forms=True, add_hs=True,
        include_unshifted_mz=True, timstof_conditioning=True, allow_root_adduct_loss=True,
    )
    joint = IM.IcebergJoint(gen, inten).eval()
    ckpt = tmp_path / "tiny_iceberg.pt"
    joint.save(ckpt, extra={"stage": "unit_test"})
    return ckpt


# --------------------------------------------------------------------------------------------- 1. PipelineConfig registry & validation


def test_config_registry_completeness_compactness_and_stdlib_hygiene() -> None:
    """OPTION_SPECS is unique, complete, <1000 lines, and imports only stdlib + pipeline.paths."""
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py has {cfg_lines} lines (target < 1000)"

    keys = [s.key for s in CFG.OPTION_SPECS]
    assert len(keys) == len(set(keys))
    assert {s.category for s in CFG.OPTION_SPECS} == set(CFG.CATEGORIES)

    nb_consts = [s.notebook_const for s in CFG.OPTION_SPECS if s.notebook_const is not None]
    assert len(nb_consts) == len(set(nb_consts))
    stack_keys = [s.eff_stack_key for s in CFG.OPTION_SPECS if s.notebook_const is not None]
    assert len(stack_keys) == len(set(stack_keys))
    assert len(CFG.STACK_SPECS) == len(nb_consts)

    # AST check: pipeline/config.py imports only stdlib + pipeline.paths
    tree = ast.parse((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pipeline") or alias.name == "pipeline.paths"
                assert alias.name.split(".")[0] not in ("numpy", "torch", "pyarrow", "pandas", "rdkit", "scipy", "numba")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pipeline") or node.module == "pipeline.paths"
            assert node.module.split(".")[0] not in ("numpy", "torch", "pyarrow", "pandas", "rdkit", "scipy", "numba")

    # Isolated `python -I` import confirms heavy runtime deps stay unloaded
    probe = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import pipeline.config as C; "
        "heavy = {'numpy', 'torch', 'pyarrow', 'pandas', 'rdkit', 'scipy', 'numba'}; "
        "assert not (heavy & set(sys.modules)); "
        "print(len(C.OPTION_SPECS))"
    )
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
    assert int(res.stdout.strip()) == len(CFG.OPTION_SPECS)


def test_config_strict_validation_and_json_roundtrip(tmp_path: Path) -> None:
    """Strict validation rejects unknown keys, invalid choices, bool-as-number, out-of-range, bad combos, and unsafe Kaggle names."""
    with pytest.raises(ValueError, match="unknown"):
        CFG.PipelineConfig.from_dict({"does_not_exist": 1})
    with pytest.raises(ValueError, match="unknown"):
        CFG.validate_stack_options({"bogus_opt": True})

    for bad in (
        {"glacier_metric": "l1"},
        {"glacier_metric": None},
        {"library_mode": "invalid"},
        {"ranker_combine": "median"},
        {"formula_rank_mode": "unknown"},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad)

    for bad in (
        {"ppm": 0.0},
        {"ppm": -2.0},
        {"ppm": True},
        {"timstof_ppm_offset": False},
        {"timstof_ppm_offset": 150.0},
        {"glacier_entropy_weight": 1.2},
        {"glacier_batch_size": 0},
        {"glacier_batch_size": True},
        {"shortlist_size": 10},
        {"iceberg_checkpoint": "ice.pt", "iceberg_weight": 0.0},
        {"iceberg_checkpoint": "ice.pt", "iceberg_max_nodes": True},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad)
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict({"top_high_mw": 50}, kaggle_mode=True)

    for bad in (
        {"glacier_neg_mode": "adduct_energy"},
        {"glacier_pos_mode": "adduct_energy"},
        {"glacier_null_energy": "merge204060"},
        {"glacier_entropy_weight": 0.3},
        {"high_mw_threshold": 600.0},
        {"e180_library_policy": "high_gate", "e180_exclude_keys": "keys.npy"},
        {"flare_checkpoint": "fl.pt", "listnet_model": "wave2_listnet_v2clean"},
        {"meta_reranker": "mr.json", "library_mode": "continuous"},
        {"iceberg_checkpoint": "ice.pt", "iceberg_null_energy": "merge204060"},
        {"shortlist_adaptive_threshold": 500},
        {"npflag_shortlist_scale": 0.5},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad)

    # Weight-set compatibility (including commit 4526b610 fix #6 for ranker_combine)
    K = _load_kaggle_upload()
    with pytest.raises(ValueError, match="ranker"):
        CFG.PipelineConfig.from_dict({"ranker_combine": "mean"}, weights_block=K.notebook_set("formula-only"))
    for bad_rc in ("zscore_mean", "calibrated_mean"):
        with pytest.raises(ValueError, match="multi-checkpoint"):
            CFG.PipelineConfig.from_dict({"ranker_combine": bad_rc}, weights_block=K.notebook_set("ranker"))
    w_ens4 = K.notebook_set("ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable")
    for ok_rc in ("mean", "zscore_mean", "calibrated_mean"):
        assert CFG.PipelineConfig.from_dict({"ranker_combine": ok_rc}, weights_block=w_ens4).ranker_combine == ok_rc

    # Safe Kaggle filenames, None rejection on ppm, & symbolic root traversal guards
    with pytest.raises(ValueError):
        CFG.validate_stack_options({"ppm": None})
    with pytest.raises(SystemExit):
        K.validate_stack_options({"ppm": None})
    for unsafe in ("../evil.pt", "subdir/model.pt", "model*.pt", "$INPUTS/../escape.pt", "$ROOT/a/../b.pt"):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict({"glacier_pos_checkpoint": unsafe}, kaggle_mode=True)
    assert CFG.PipelineConfig.from_dict({"glacier_pos_checkpoint": "$INPUTS/glacier/s3_arm3_v2.pt"}, kaggle_mode=False).glacier_pos_checkpoint == str(INPUTS / "glacier" / "s3_arm3_v2.pt")
    assert CFG.PipelineConfig.from_dict({"glacier_pos_checkpoint": "$INPUTS/glacier/s3_arm3_v2.pt"}, kaggle_mode=True).glacier_pos_checkpoint == "s3_arm3_v2.pt"

    # JSON round-trip + explicit file path loading
    orig = CFG.PipelineConfig.from_dict({
        "weights": "formula-only",
        "ppm": 15.0,
        "timstof_ppm_offset": 1.45,
        "formula_rank_mode": "window5_prior_ppm",
        "top_high_mw": 250,
        "library_mode": "fragment_max",
        "library_metric": "entropy",
    }, profile_name="custom_rt")
    text = orig.to_json()
    assert CFG.PipelineConfig.from_json(text) == orig
    prof_file = tmp_path / "custom_rt.json"
    prof_file.write_text(text, encoding="utf-8")
    assert CFG.PipelineConfig.from_profile(prof_file) == orig


def test_all_shipped_profiles_load_local_and_kaggle_mode() -> None:
    """All shipped profiles load and validate in both local and Kaggle modes."""
    K = _load_kaggle_upload()
    assert {"legacy_0425", "wave_d", "wave_d_s4", "v3_template", "v31_r6_fl31B_v2_t2q"} <= set(CFG.available_profiles())

    leg = CFG.PipelineConfig.from_profile("legacy_0425")
    assert leg.to_dict() == {}
    assert leg.to_stack_options() == {}

    for pname in ("wave_d", "wave_d_s4", "v3_template", "v31_r6_fl31B_v2_t2q"):
        loc = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False)
        kag = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        assert loc.weights is not None
        wb = K.notebook_set(loc.weights)
        stack = kag.to_stack_options(weights_block=wb)
        assert stack == CFG.validate_stack_options(stack, weights_block=wb)
        for v in loc.to_dict().values():
            if isinstance(v, str):
                assert not v.startswith(("$INPUTS", "$ROOT", "$OUT"))
        for k, v in stack.items():
            if CFG.SPEC_BY_STACK_KEY[k].kaggle_filename and isinstance(v, str):
                assert "/" not in v and "\\" not in v

    s4 = CFG.PipelineConfig.from_profile("wave_d_s4")
    assert (s4.ppm, s4.timstof_ppm_offset, s4.formula_rank_mode, s4.top_high_mw) == (15.0, 1.45, "window5_prior_ppm", 250)
    assert (s4.loss_weight_floor, s4.fragment_rules_v2, s4.ranker_combine) == (0.0, True, "zscore_mean")
    assert (s4.npflag_before_shortlist, s4.npobt_before_shortlist, s4.glacier_batch_size) == (True, True, 64)
    assert (s4.e180_library_policy, s4.e180_high_gate_cutoff, s4.e180_high_gate_min_matched) == ("high_gate", 0.90, 4)


# --------------------------------------------------------------------------------------------- 2. Lean CLI surface, --set parsing, & legacy flag deletion


def test_help_flag_counts_and_deleted_legacy_flags_rejected(capsys) -> None:
    """All 4 CLI scripts have crisp `--help` surfaces under caps and reject deleted legacy per-option flags (with allow_abbrev=False)."""
    caps = {
        "pipeline/run.py": 22,
        "pipeline/submission.py": 22,
        "pipeline/isomer_rank/stage.py": 25,
        "pipeline/deploy/kaggle_upload.py": 35,  # +1 for --queued-alert-seconds, +1 for --notebook-variant
    }
    for script, cap in caps.items():
        n, flags = _count_help_flags(script)
        assert n <= cap, f"{script} --help has {n} flags (cap <= {cap}): {flags}"
        assert "--profile" in flags and "--set" in flags
        for retired in ("--glacier-pos", "--flare", "--flare-checkpoint", "--library-mode", "--e180-library-policy", "--loss-weight-floor", "--ppm"):
            assert retired not in flags, f"{script} still exposes retired flag {retired}"

    # Passing deleted legacy flags (including prefixes of --*-file staging flags!) fails cleanly in-process with exit code 2
    K = _load_kaggle_upload()
    cases = (
        (stage.build_arg_parser(), ["--candidates", "c", "--spectra", "s", "--out", "o", "--glacier-pos", "foo.pt"]),
        (stage.build_arg_parser(), ["--candidates", "c", "--spectra", "s", "--out", "o", "--loss-weight-floor", "0.0"]),
        (pipeline_run.build_arg_parser(), ["--spectra", "s", "--out", "o", "--spectra-state", "raw", "--ppm", "15"]),
        (pipeline_sub.build_arg_parser(), ["--spectra", "s", "--out", "o", "--library-mode", "fragment_max"]),
        (K.build_arg_parser(), ["notebook", "--glacier-pos", "foo.pt"]),
        (K.build_arg_parser(), ["notebook", "--flare", "flare.pt"]),
        (K.build_arg_parser(), ["notebook", "--iceberg", "ice.pt"]),
        (K.build_arg_parser(), ["notebook", "--e180-exclude-keys", "keys.npy"]),
        (K.build_arg_parser(), ["notebook", "--library-mode", "fragment_max"]),
    )
    for parser, argv in cases:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(argv)
        assert exc_info.value.code == 2
        assert "unrecognized arguments" in capsys.readouterr().err


def test_set_override_parser_types_precedence_and_fail_fast() -> None:
    """`--set KEY=VALUE` parses bool/int/float/none/str/list strictly and fails fast on bad keys/syntax/types."""
    parsed = CFG.parse_set_overrides([
        "fragment_rules_v2=true",
        "glacier_energy_match=1",
        "library_cross_adduct=0",
        "npobt_before_shortlist=false",
        "glacier_batch_size=64",
        "ppm=12.5",
        "loss_weight_floor=none",
        "shortlist_size=null",
        "glacier_pos_simulations=/a,/b",
        "glacier_neg_simulations=[\"/c\", \"/d\"]",
        "glacier_pos=pos.pt",  # stack-key alias resolves to canonical glacier_pos_checkpoint
        "glacier_batch_size=32",  # later --set wins
    ])
    assert parsed == {
        "fragment_rules_v2": True,
        "glacier_energy_match": True,
        "library_cross_adduct": False,
        "npobt_before_shortlist": False,
        "glacier_batch_size": 32,
        "ppm": 12.5,
        "loss_weight_floor": None,
        "shortlist_size": None,
        "glacier_pos_simulations": ["/a", "/b"],
        "glacier_neg_simulations": ["/c", "/d"],
        "glacier_pos_checkpoint": "pos.pt",
    }

    for bad in (
        "noequals",
        "bogus=1",
        "fragment_rules_v2=maybe",
        "glacier_batch_size=abc",
        "glacier_batch_size=1.5",
        "ppm=nan",
        "ppm=true",
        "glacier_pos_simulations=[bad_json",
    ):
        with pytest.raises(ValueError):
            CFG.parse_set_override(bad)
    # Non-Kaggle option rejected in kaggle_mode
    with pytest.raises(ValueError, match="not a Kaggle"):
        CFG.parse_set_override("glacier_pos_cache=/tmp/c", kaggle_mode=True)


def test_profile_and_set_override_precedence_across_all_entrypoints(tmp_path: Path, monkeypatch) -> None:
    """`--profile` + repeatable `--set KEY=VALUE` overrides work uniformly across stage.py, run.py, submission.py, kaggle_upload.py."""
    # stage.py parser
    st_args = stage.build_arg_parser().parse_args([
        "--candidates", "c", "--spectra", "s", "--out", "o",
        "--profile", "wave_d_s4",
        "--set", "fragment_rules_v2=false",
        "--set", "ranker_combine=mean",
        "--set", "glacier_batch_size=32",
    ])
    st_cfg = CFG.PipelineConfig.from_args(st_args)
    assert st_cfg.fragment_rules_v2 is False
    assert st_cfg.ranker_combine == "mean"
    assert st_cfg.glacier_batch_size == 32
    assert st_cfg.loss_weight_floor == 0.0
    assert st_cfg.e180_library_policy == "high_gate"

    # run.py & submission.py parsers
    for mod, req in (
        (pipeline_run, ["--spectra", "s", "--out", "o", "--spectra-state", "cleaned"]),
        (pipeline_sub, ["--spectra", "s", "--out", "o"]),
    ):
        args = mod.build_arg_parser().parse_args([
            *req, "--profile", "wave_d_s4",
            "--set", "ppm=10.0",
            "--set", "npobt_before_shortlist=false",
            "--set", "fragment_rules_v2=false",
        ])
        cfg = CFG.PipelineConfig.from_args(args)
        assert cfg.ppm == 10.0
        assert cfg.npobt_before_shortlist is False
        assert cfg.fragment_rules_v2 is False
        assert cfg.timstof_ppm_offset == 1.45
        assert cfg.top_high_mw == 250
        assert cfg.to_formula_kwargs() == {"ppm": 10.0, "timstof_ppm_offset": 1.45}
        assert cfg.to_formula_rank_kwargs() == {"formula_rank_mode": "window5_prior_ppm"}
        assert cfg.to_isomer_kwargs() == {"top_high_mw": 250}

    # run._split_stage_options validates upfront and splits cleanly across all 4 stages
    eff_w, f_kw, fr_kw, iso_kw, ir_kw = pipeline_run._split_stage_options(
        "wave_d_s4", None, {"ppm": 10.0, "fragment_rules_v2": False},
    )
    assert eff_w == CFG.PipelineConfig.from_profile("wave_d_s4").weights
    assert f_kw == {"ppm": 10.0, "timstof_ppm_offset": 1.45}
    assert fr_kw == {"formula_rank_mode": "window5_prior_ppm"}
    assert iso_kw == {"top_high_mw": 250}
    assert "fragment_rules_v2" not in ir_kw
    assert ir_kw["loss_weight_floor"] == 0.0 and ir_kw["glacier_batch_size"] == 64
    with pytest.raises(ValueError, match="glacier-neg"):
        pipeline_run._split_stage_options(None, None, {"glacier_neg_mode": "adduct_energy"})

    # kaggle_upload.py notebook byte-exact legacy default + --profile + --set patching + exec verification
    K = _load_kaggle_upload()
    raw_nb = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text(encoding="utf-8")
    assert K.notebook_source(None) == raw_nb

    for pname in ("wave_d", "wave_d_s4"):
        captured: dict = {}
        monkeypatch.setattr(
            K, "push_notebook",
            lambda wait, w, seed, share, gpu=False, np_scores_dataset=None, stack_options=None, commit_smoke_n=None:
                captured.update({"weights": w, "stack_options": stack_options, "gpu": gpu}),
        )
        argv = ["kaggle_upload.py", "notebook", "--profile", pname, "--gpu"]
        if pname == "wave_d_s4":
            argv += ["--set", "fragment_rules_v2=false", "--set", "glacier_batch_size=96"]
        monkeypatch.setattr(sys, "argv", argv)
        K.main()
        assert captured["gpu"] is True
        assert captured["weights"] == CFG.PipelineConfig.from_profile(pname).weights
        sopts = captured["stack_options"]
        assert sopts["glacier_pos"] == "s3_arm3_v2.pt"
        assert sopts["glacier_neg"] == "s3_neg_v2.pt"
        assert sopts["flare"] == "flare_v1_last.pt"
        assert sopts["flare_v2"] == "flare_v2_ema.pt"
        assert sopts["iceberg"] == "iceberg_timstof_inten_best.pt"
        assert sopts["spectral_combiner_v2"] == "combiner_v2.json"
        if pname == "wave_d_s4":
            assert "fragment_rules_v2" not in sopts
            assert sopts["glacier_batch_size"] == 96
            assert sopts["e180_exclude_keys"] == "e180_only_keys.npy"
            assert sopts["e180_library_policy"] == "high_gate"
            assert sopts["ppm"] == 15.0

        patched = K.notebook_source(captured["weights"], stack_options=sopts)
        ns: dict = {}
        exec(compile(patched, f"nb_{pname}.py", "exec"), ns)
        resolved = ns["stack_options"](one_fn=lambda name: tmp_path / name, copy_fn=lambda src, tag: tmp_path / tag / src.name)
        assert resolved["glacier_pos_checkpoint"] == tmp_path / "glacier_pos" / "s3_arm3_v2.pt"
        assert resolved["glacier_neg_checkpoint"] == tmp_path / "glacier_neg" / "s3_neg_v2.pt"
        assert resolved["flare_checkpoint"] == tmp_path / "flare" / "flare_v1_last.pt"
        assert resolved["flare_v2_checkpoint"] == tmp_path / "flare_v2" / "flare_v2_ema.pt"
        assert resolved["iceberg_checkpoint"] == tmp_path / "iceberg" / "iceberg_timstof_inten_best.pt"
        assert resolved["spectral_combiner_v2"] == tmp_path / "spectral_combiner_v2" / "combiner_v2.json"
        assert resolved["library_mode"] == "fragment_max"
        if pname == "wave_d_s4":
            assert resolved["glacier_batch_size"] == 96
            assert resolved["ppm"] == 15.0
            assert resolved["e180_exclude_keys"] == tmp_path / "e180_exclude_keys" / "e180_only_keys.npy"


def test_kaggle_code_zip_bundles_config_profiles_modules_with_zero_results_imports(tmp_path: Path, monkeypatch) -> None:
    """code_dir() bundles config.py, profiles/*.json, library_match.py, fusion.py with ZERO pipeline.results imports."""
    K = _load_kaggle_upload()
    monkeypatch.setattr(K, "CODE", tmp_path / "code")
    out = K.code_dir()
    with zipfile.ZipFile(out / "code.zip", "r") as zf:
        names = set(zf.namelist())
        for expected in (
            "pipeline/config.py",
            "pipeline/profiles/legacy_0425.json",
            "pipeline/profiles/wave_d.json",
            "pipeline/profiles/wave_d_s4.json",
            "pipeline/profiles/v3_template.json",
            "pipeline/isomer_rank/library_match.py",
            "pipeline/isomer_rank/fusion.py",
            "pipeline/isomer_rank/stage.py",
            "pipeline/iceberg/scorer.py",
        ):
            assert expected in names, f"missing {expected} from code.zip"

        for fname in sorted(names):
            assert not fname.startswith(("pipeline/pair_model/", "pipeline/tests/", "pipeline/results/", "pipeline/deploy/"))
            if not fname.endswith(".py"):
                continue
            tree = ast.parse(zf.read(fname).decode("utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(("pipeline.results", "pipeline.pair_model")), f"{fname} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(("pipeline.results", "pipeline.pair_model")), f"{fname} imports {node.module}"


# --------------------------------------------------------------------------------------------- 3. Modular split, reviewer note #1, & smoke run


def test_stage_modular_split_e180_off_guard_and_profile_smoke(tmp_path: Path) -> None:
    """stage.py is <900 lines, preserves re-exports, skips missing e180 file when policy=off, and runs with `profile=`."""
    n_lines = len((ROOT / "pipeline" / "isomer_rank" / "stage.py").read_text(encoding="utf-8").splitlines())
    assert n_lines < 900, f"stage.py has {n_lines} lines (target < 900)"

    assert stage.library_cosines is library_match.library_cosines
    assert stage.library_matches is library_match.library_matches
    assert stage.read_hide is library_match.read_hide
    assert stage.RANKED_SCHEMA == fusion.RANKED_SCHEMA
    assert stage.MOLECULE_SCHEMA == fusion.MOLECULE_SCHEMA
    for helper in ("share_args", "obtainable_args", "weights_args", "cache_args", "cache_choice"):
        assert callable(getattr(stage, helper))

    # Reviewer note #1: `--profile wave_d_s4 --set e180_library_policy=off` skips missing e180_exclude_keys file check
    missing_e180 = tmp_path / "nonexistent_e180.npy"
    lv = library_match.validate_library_options(
        reference=None, hide=None, library_mode="fragment_max", library_metric="entropy",
        library_min_matched=2, library_tie_band=0.0, lib_weight=25.0, lib_floor=0.45,
        multi_adduct_bonus=2.0, e180_exclude_keys=missing_e180, e180_library_policy="off",
        e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4,
    )
    assert lv["eff_e180_policy"] == "off"
    with pytest.raises(FileNotFoundError):
        library_match.validate_library_options(
            reference=None, hide=None, library_mode="fragment_max", library_metric="entropy",
            library_min_matched=2, library_tie_band=0.0, lib_weight=25.0, lib_floor=0.45,
            multi_adduct_bonus=2.0, e180_exclude_keys=missing_e180, e180_library_policy="high_gate",
            e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4,
        )

    # Minimal synthetic smoke run through stage.run(..., profile=prof_path)
    spectra_path = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m1"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [181.05],
            "ms2_mzs": [[121.03, 139.04]],
            "ms2_normalized_intensities": [[0.8, 1.0]],
        }),
        spectra_path,
    )
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    from pipeline.formula_rank.stage import sha256
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 20},
        "input": {"spectra": str(spectra_path), "spectra_sha256": sha256(spectra_path)},
    }))
    pq.write_table(pa.table({"molecule_id": ["m1"], "status": ["ok"]}), cand_dir / "molecules.parquet")
    pq.write_table(
        pa.table({
            "molecule_id": ["m1", "m1"],
            "formula_key": pa.array([1, 1], pa.uint64()),
            "formula_rank": pa.array([1, 1], pa.int32()),
            "formula_llr": pa.array([1.0, 1.0], pa.float64()),
            "key": ["K1AAAAAAAAAAAA", "K2BBBBBBBBBBBB"],
            "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"],
            "pmid_count": pa.array([50, 1], pa.int32()),
            "patent_count": pa.array([10, 0], pa.int32()),
            "n_taxa": pa.array([2, 0], pa.int32()),
            **{f: pa.array([True, False], pa.bool_()) for f in stage.score.ANNOTATION_FLAGS},
        }),
        cand_dir / "candidates.parquet",
    )

    prof = tmp_path / "smoke_profile.json"
    prof.write_text(json.dumps({
        "schema_version": CFG.PROFILE_SCHEMA_VERSION,
        "name": "smoke_formula_only",
        "options": {
            "weights": "formula-only",
            "library_mode": "fragment_max",
            "library_metric": "cosine",
            "e180_exclude_keys": str(missing_e180),
            "e180_library_policy": "high_gate",
        },
    }))
    # Disabling e180_library_policy=off on top of a profile with missing e180_exclude_keys runs cleanly!
    rec = stage.run(
        cand_dir, spectra_path, tmp_path / "out_prof", reference=None,
        profile=prof, e180_library_policy="off", log=lambda *a: None,
    )
    assert rec["config"]["weights_set"] == "formula-only"
    assert rec["counts"]["rows_written"] == 2


# --------------------------------------------------------------------------------------------- 4. ICEBERG parallel CPU worker sharding


def test_iceberg_parallel_cpu_sharding_parity_and_guards(tmp_path: Path, monkeypatch) -> None:
    """ICEBERG multi-worker CPU sharding matches single-process FP32 output (<=1e-6) in exact input order and guards `_can_spawn`."""
    ckpt = _tiny_iceberg_checkpoint(tmp_path)
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O", "COc1ccc(C(=O)O)cc1", "O=Cc1ccc(O)c(OC)c1",
        "COc1cc(CC=C)ccc1O", "C=CCc1ccc(OC)cc1", "O=C1Oc2ccccc2C=C1", "O=c1ccc2cc(O)ccc2o1",
        "COc1cc2ccc(=O)oc2cc1O", "CN1CCC[C@H]1c1cccnc1", "O=C(O)CC(O)(CC(=O)O)C(=O)O",
        "O=C(O)[C@H](O)[C@@H](O)C(=O)O", "O=C(O)C[C@H](O)C(=O)O", "N[C@@H](Cc1ccccc1)C(=O)O",
        "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O", "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "OC[C@H]1O[C@@](O)(CO)[C@@H](O)[C@@H]1O",
        "CC(C)=CCC/C(C)=C/CO", "CC(C)=CCCC(C)(O)C=C", "CC1=CCC(C(C)(C)O)CC1",
        "CC(C)C1CCC(C)CC1O", "CC1=CC(=O)CC(C)(C)C1", "O=C(O)/C=C/c1ccc(O)c(O)c1",
        "COc1cc(/C=C/C(=O)O)ccc1O", "O=C(O)c1cc(O)c(O)c(O)c1", "O=C(O)c1ccc(O)c(O)c1",
        "C.CC", "[Na+].[Cl-]",
    ]
    jobs = {("[M+H]+", 35.0, "timsTOF"): list(smis), ("[M+Na]+", 35.0, "timsTOF"): list(smis[:16])}

    assert IC._resolve_cpu_workers(32, 4) == 4
    assert IC._resolve_cpu_workers(12, 8) == 1
    assert IC._resolve_cpu_workers(64, 1) == 1

    res1, cnt1 = IC.simulate_missing_multi(jobs, ckpt, max_nodes=24, device="cpu", threads=1, processes=1, log=lambda *a: None)
    assert cnt1["workers"] == 1

    spec_p = tmp_path / "ice_spec.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1"],
            "adduct": ["[M+H]+", "[M+Na]+"],
            "precursor_mz": [250.1, 272.1],
            "ms2_mzs": [[100.05, 139.04, 163.04], [110.05, 149.04, 173.04]],
            "ms2_normalized_intensities": [[0.5, 1.0, 0.4], [0.6, 1.0, 0.3]],
        }),
        spec_p,
    )
    mol_arr = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    short_arr = np.arange(32, dtype=np.int64)
    sc1, info1 = IC.score_shortlist(ckpt, spec_p, ["m0", "m1"], mol_arr, short_arr, smis, mode="ensemble", max_nodes=24, device="cpu", threads=1, processes=1, log=lambda *a: None)
    assert info1["sim_counts"]["workers"] == 1

    if IC._can_spawn():
        res4, cnt4 = IC.simulate_missing_multi(jobs, ckpt, max_nodes=24, device="cpu", processes=4, log=lambda *a: None)
        assert cnt4["workers"] == 4 and cnt4["raised"] == 0
        for st, want_order in jobs.items():
            assert list(res4[st].keys()) == want_order and list(res1[st].keys()) == want_order
            for s in want_order:
                mz1, it1 = res1[st][s]
                mz4, it4 = res4[st][s]
                assert len(mz1) == len(mz4)
                if s in ("C.CC", "[Na+].[Cl-]"):
                    assert len(mz4) == 0
                elif len(mz1):
                    assert float(np.max(np.abs(mz1 - mz4))) == 0.0
                    assert float(np.max(np.abs(it1 - it4))) <= 1e-6
        sc4, info4 = IC.score_shortlist(ckpt, spec_p, ["m0", "m1"], mol_arr, short_arr, smis, mode="ensemble", max_nodes=24, device="cpu", processes=4, log=lambda *a: None)
        assert info4["sim_counts"]["workers"] == 4
        np.testing.assert_allclose(sc4, sc1, atol=1e-6, equal_nan=True)
    else:
        # Under pytest-xdist (execnet `-c`), `__main__.__file__` is absent so `_can_spawn()` rightly returns False.
        # Verify real 4-worker `spawn` execution and parity in a file-backed subprocess so coverage is identical.
        assert os.environ.get("PYTEST_XDIST_WORKER"), "_can_spawn() unexpectedly False outside pytest-xdist"
        helper = tmp_path / "iceberg_spawn_check.py"
        out_npz = tmp_path / "iceberg_spawn_out.npz"
        helper.write_text(
            "import json, sys, numpy as np\n"
            "from pathlib import Path\n"
            "if __name__ == '__main__':\n"
            "    sys.path.insert(0, sys.argv[1])\n"
            "    from pipeline.iceberg import scorer as IC\n"
            "    ckpt, spec_p, out_p = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])\n"
            "    smis = json.loads(sys.argv[5])\n"
            "    jobs = {('[M+H]+', 35.0, 'timsTOF'): list(smis), ('[M+Na]+', 35.0, 'timsTOF'): list(smis[:16])}\n"
            "    assert IC._can_spawn()\n"
            "    res4, cnt4 = IC.simulate_missing_multi(jobs, ckpt, max_nodes=24, device='cpu', processes=4, log=lambda *a: None)\n"
            "    assert cnt4['workers'] == 4 and cnt4['raised'] == 0\n"
            "    assert list(res4[('[M+H]+', 35.0, 'timsTOF')].keys()) == list(smis)\n"
            "    assert list(res4[('[M+Na]+', 35.0, 'timsTOF')].keys()) == list(smis[:16])\n"
            "    mol_arr = np.array([0] * 16 + [1] * 16, dtype=np.int64)\n"
            "    short_arr = np.arange(32, dtype=np.int64)\n"
            "    sc4, info4 = IC.score_shortlist(ckpt, spec_p, ['m0', 'm1'], mol_arr, short_arr, smis, mode='ensemble', max_nodes=24, device='cpu', processes=4, log=lambda *a: None)\n"
            "    assert info4['sim_counts']['workers'] == 4\n"
            "    payload = {'sc4': sc4}\n"
            "    for i, s in enumerate(smis):\n"
            "        payload[f'h_mz_{i}'], payload[f'h_it_{i}'] = res4[('[M+H]+', 35.0, 'timsTOF')][s]\n"
            "    for i, s in enumerate(smis[:16]):\n"
            "        payload[f'na_mz_{i}'], payload[f'na_it_{i}'] = res4[('[M+Na]+', 35.0, 'timsTOF')][s]\n"
            "    np.savez(out_p, **payload)\n",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(helper), str(ROOT), str(ckpt), str(spec_p), str(out_npz), json.dumps(smis)],
            check=True,
            timeout=60,
        )
        with np.load(out_npz) as dat:
            np.testing.assert_allclose(dat["sc4"], sc1, atol=1e-6, equal_nan=True)
            for prefix, st, want_order in (("h", ("[M+H]+", 35.0, "timsTOF"), smis), ("na", ("[M+Na]+", 35.0, "timsTOF"), smis[:16])):
                assert list(res1[st].keys()) == want_order
                for i, s in enumerate(want_order):
                    mz1, it1 = res1[st][s]
                    mz4, it4 = dat[f"{prefix}_mz_{i}"], dat[f"{prefix}_it_{i}"]
                    assert len(mz1) == len(mz4)
                    if s in ("C.CC", "[Na+].[Cl-]"):
                        assert len(mz4) == 0
                    elif len(mz1):
                        assert float(np.max(np.abs(mz1 - mz4))) == 0.0
                        assert float(np.max(np.abs(it1 - it4))) <= 1e-6

    monkeypatch.setattr(IC, "_can_spawn", lambda: False)
    res_fb, cnt_fb = IC.simulate_missing_multi(
        {("[M+H]+", 35.0, "timsTOF"): list(smis)}, ckpt, max_nodes=24, device="cpu", processes=4, log=lambda *a: None,
    )
    assert cnt_fb["workers"] == 1
    for s in smis:
        np.testing.assert_allclose(res_fb[("[M+H]+", 35.0, "timsTOF")][s][1], res1[("[M+H]+", 35.0, "timsTOF")][s][1], atol=1e-6)
    monkeypatch.undo()


# --------------------------------------------------------------------------------------------- 5. Dead-code retirement


def test_pair_model_retired_and_historical_records_preserved() -> None:
    """Stopped `pipeline/pair_model/` runtime code is retired while historical docs & results remain intact."""
    assert not (ROOT / "pipeline" / "pair_model").exists()
    assert not (ROOT / "pipeline" / "tests" / "test_pair_model.py").exists()
    assert (ROOT / "pipeline" / "results" / "pair_model").is_dir()
    assert (ROOT / "pipeline" / "docs" / "archive" / "pair-model.md").is_file()
    for p in (ROOT / "pipeline").rglob("*.py"):
        if "results/" in str(p.relative_to(ROOT)) or p.name == "test_pipeline_profiles.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "pair_model" not in alias.name, f"stale pair_model import in {p}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "pair_model" not in node.module, f"stale pair_model import in {p}: {node.module}"


def test_v31_r6_weight_sets_multi_dir_resolution_and_kaggle_staging(tmp_path: Path, monkeypatch) -> None:
    """Verify v3.1 r6 weight sets, split OUT/INPUTS ranker resolution, profile wiring, and Kaggle staging."""
    import hashlib
    import pipeline.isomer_rank as IR
    from pipeline.isomer_rank import combiner as CB, scorers as SR, weights as W

    K = _load_kaggle_upload()
    base_name = "ranker-mean-of-six-r6-v31"
    full_name = "ranker-mean-of-six-r6-v31-glacier-fragments-water-substructure-npshare-before-obtainable"
    e4_full_name = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"

    assert base_name in W.COMBINER and full_name in W.COMBINER
    b6 = W.COMBINER[base_name]
    f6 = W.COMBINER[full_name]
    f4 = W.COMBINER[e4_full_name]

    assert b6["ranker_files"] == [
        "sim67.pt",
        "final30B.pt",
        "ranker_v2_v2_A_best_ema.pt",
        "ranker_v2_v2_B_best_ema.pt",
        "ranker_v31_seedA_best_ema.pt",
        "ranker_v31_seedB_best_ema.pt",
    ]
    assert len(b6["ranker_sha256s"]) == 6
    assert SR.ensemble_sha256(b6["ranker_sha256s"]) == b6["ranker_sha256"]
    assert (b6["adduct_weights"], b6["ranker_combine"], b6["pooling"]) == ("formate_equal", "zscore_mean", "weighted-mean")
    assert f6["extends"] == base_name and f6["fitted_on"]["ranker_sha256"] == b6["ranker_sha256"]
    for k in ("a", "lambda", "b", "c", "f", "l", "an", "np_annotated", "np_pubchem_only", "npflag", "npobt", "shortlist", "fragment_water"):
        assert CB.resolve(full_name)[k] == CB.resolve(e4_full_name)[k], f"frozen weight mismatch on {k}"

    # Profile validation in both local & Kaggle modes + notebook_source patching
    loc = CFG.PipelineConfig.from_profile("v31_r6_fl31B_v2_t2q", kaggle_mode=False)
    kag = CFG.PipelineConfig.from_profile("v31_r6_fl31B_v2_t2q", kaggle_mode=True)
    assert loc.weights == full_name
    assert loc.ranker_combine == "zscore_mean"
    assert loc.ranker_instrument_override == "timsTOF->QTOF"
    assert loc.flare_mode == "combined"
    assert loc.flare_adduct_weights == "formate_equal"
    assert loc.flare_v2_adduct_weights == "formate_equal"
    assert loc.flare_strip_stereo is False
    assert loc.flare_instrument_override == "timsTOF->QTOF"
    assert Path(loc.spectral_combiner_v2).is_file()

    w_blk = K.notebook_set(full_name)
    stack = kag.to_stack_options(weights_block=w_blk)
    assert stack["ranker_combine"] == "zscore_mean"
    assert stack["ranker_instrument_override"] == "timsTOF->QTOF"
    assert stack["flare"] == "flare_v2_ema.pt"
    assert stack["flare_v2"] == "flare_v31_seedB_best_ema.pt"
    assert stack["flare_instrument_override"] == "timsTOF->QTOF"
    assert stack["spectral_combiner_v2"] == "combiner_v31_r6_fl31B_v2_t2q_zref.json"
    assert "flare_strip_stereo" not in stack  # stays False so slot 1=False, slot 2=native True

    src = K.notebook_source(full_name, stack_options=stack)
    assert f"WEIGHTS = {full_name!r}" in src
    assert "RANKER_INSTRUMENT_OVERRIDE = 'timsTOF->QTOF'" in src
    assert "FLARE_INSTRUMENT_OVERRIDE = 'timsTOF->QTOF'" in src
    assert "FLARE = 'flare_v2_ema.pt'" in src
    assert "FLARE_V2 = 'flare_v31_seedB_best_ema.pt'" in src
    assert "FLARE_STRIP_STEREO = False" in src

    # Multi-directory ranker checkpoint resolution: OUT/isomer_rank/ranker + INPUTS/isomer_rank/ranker vs custom folder
    fake_shared = tmp_path / "shared_build"
    fake_out = tmp_path / "worktree_build"
    (fake_shared / "isomer_rank" / "ranker").mkdir(parents=True)
    (fake_out / "isomer_rank" / "ranker").mkdir(parents=True)
    (fake_shared / "isomer_rank" / "ranker" / "sim67.pt").write_bytes(b"legacy")
    (fake_out / "isomer_rank" / "ranker" / "ranker_v31_seedA_best_ema.pt").write_bytes(b"v31A")
    custom_dir = tmp_path / "kaggle_tmp_ranker"
    custom_dir.mkdir()
    (custom_dir / "sim67.pt").write_bytes(b"custom_legacy")

    monkeypatch.setattr(IR, "RANKER_DIR", fake_shared / "isomer_rank" / "ranker")
    monkeypatch.setattr(IR, "BUILD", fake_out / "isomer_rank")
    assert SR.resolve_ranker_checkpoint("sim67.pt") == fake_shared / "isomer_rank" / "ranker" / "sim67.pt"
    assert SR.resolve_ranker_checkpoint("ranker_v31_seedA_best_ema.pt") == fake_out / "isomer_rank" / "ranker" / "ranker_v31_seedA_best_ema.pt"
    assert SR.resolve_ranker_checkpoint("sim67.pt", custom_dir) == custom_dir / "sim67.pt"
    # Custom folder MUST NOT fall back to worktree OUT
    assert SR.resolve_ranker_checkpoint("ranker_v31_seedA_best_ema.pt", custom_dir) == custom_dir / "ranker_v31_seedA_best_ema.pt"
    assert not SR.resolve_ranker_checkpoint("ranker_v31_seedA_best_ema.pt", custom_dir).exists()

    # kaggle_upload.ranker_dir automatically finds split legacy (INPUTS) + v3.1 (OUT) checkpoints & checks all 6 SHAs
    stub_in = tmp_path / "ku_inputs"
    stub_out = tmp_path / "ku_out"
    (stub_in / "isomer_rank" / "ranker").mkdir(parents=True)
    (stub_out / "isomer_rank" / "ranker").mkdir(parents=True)
    (stub_in / "kaggle" / "wheels").mkdir(parents=True)
    for py in K.RDKIT_PYTHONS:
        tag = f"cp{py.replace('.', '')}"
        (stub_in / "kaggle" / "wheels" / f"rdkit-{K.RDKIT_VERSION}-{tag}-{tag}-manylinux_2_28_x86_64.whl").write_bytes(b"whl")
    stub_shas = {}
    for idx, fn in enumerate(b6["ranker_files"]):
        dst_dir = (stub_in if idx < 4 else stub_out) / "isomer_rank" / "ranker"
        p = dst_dir / fn
        p.write_bytes(f"stub-ckpt-{fn}".encode())
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        stub_shas[fn] = h
        if idx == 0:
            (dst_dir / K.record_name(fn)).write_text(json.dumps({"copy": {"sha256": h}}))
    gpos = tmp_path / "s3_arm3_v2.pt"
    gneg = tmp_path / "s3_neg_v2.pt"
    fl1 = tmp_path / "flare_v2_ema.pt"
    fl2 = tmp_path / "flare_v31_seedB_best_ema.pt"
    ice = tmp_path / "iceberg_timstof_inten_best.pt"
    for fp in (gpos, gneg, fl1, fl2, ice):
        fp.write_bytes(fp.name.encode())

    monkeypatch.setattr(K, "INPUTS", stub_in)
    monkeypatch.setattr(K, "OUT", stub_out)
    monkeypatch.setattr(K, "RANKER", stub_in / "isomer_rank" / "ranker")
    monkeypatch.setattr(K, "WHEELS", stub_in / "kaggle" / "wheels")
    K.apply_staging_dir(tmp_path / "stg_v31")
    patched_w = dict(w_blk, ranker_sha256s=[stub_shas[f] for f in b6["ranker_files"]])
    monkeypatch.setattr(K, "notebook_set", lambda _w: patched_w)
    rdir = K.ranker_dir(
        full_name,
        glacier_pos_file=f"{gpos}:s3_arm3_v2.pt",
        glacier_neg_file=f"{gneg}:s3_neg_v2.pt",
        flare_file=f"{fl1}:flare_v2_ema.pt",
        flare_v2_file=f"{fl2}:flare_v31_seedB_best_ema.pt",
        iceberg_file=f"{ice}:iceberg_timstof_inten_best.pt",
        spectral_combiner_v2_file=f"{loc.spectral_combiner_v2}:combiner_v31_r6_fl31B_v2_t2q_zref.json",
        omit_legacy_glacier=True,
    )
    manifest = json.loads((rdir / "ranker_manifest.json").read_text())["files"]
    for req in (
        *b6["ranker_files"],
        "s3_arm3_v2.pt", "s3_neg_v2.pt",
        "flare_v2_ema.pt", "flare_v31_seedB_best_ema.pt",
        "iceberg_timstof_inten_best.pt", "combiner_v31_r6_fl31B_v2_t2q_zref.json",
    ):
        assert req in manifest, f"missing {req} from ranker_manifest.json"
        assert (rdir / req).is_file() and not (rdir / req).is_symlink()
    assert "glacier_msg.ckpt" not in manifest
