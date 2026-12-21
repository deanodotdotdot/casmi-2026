"""Unit and regression tests for W12 Idea #22 isolated-fallback formula rescue wiring
(`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`)."""
from __future__ import annotations

import ast
import builtins
import importlib.util
from pathlib import Path
from unittest.mock import patch
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import config as CFG
from pipeline.formula_to_isomer import formula_rescue_gen as FRG
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import ROOT

pytestmark = pytest.mark.slow

FB_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"
FB_PROFILES = frozenset({FB_PROFILE, "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal", "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1", "w14_fast_armA", "w14_fast_armB", "w14_fast_bundle", "w15_ma1a_0492", "w15_ma1a_cv2_0492", "w15_0492_anacross", "w15_ma1a_cv2_anacross_0492", "w15_0492_cv2_oof_anacross", "w16_sub1_c3_placer", "w16_sub1_c3_placer_twohop", "w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23", "w17_sub_coconut_enz", "w17_sub_bioactive_enz", "w17_sub_bioactive_rank23", "w17_sub_w1a_rank23", "w18_c2a_full16_lse", "w18b_0494_idf_modcos_ana", "w18c_grand3_lse_dreams_idf", "w18b_0494_fiora_v2", "w18_0500_lse_fiora_v2", "w18_0500_lse_fiora_k1idf", "w18_0500_lse_fiora_k1idf_t27", "w19a_0501_mass_vnp", "w19a_w18e_mass_vnp", "w20c_0501_mass_vnp_v2", "w20c_w18e_mass_vnp_v2", "w20c_0501_mass_vnp_v2_calr1", "w22b_0501_libguard", "w22b_0506_libguard_mvnp_v2", "w22b_0506_libguard_mvnp_v2_calr1", "w24b_0506_libguard_mvnp_v2_u2", "w24b_0506_libguard_mvnp_v2_u2_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1", "w26c_0501_mvnp_v2_u2_sufmax_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "w27a_0506_libguard_mvnp_c1_sufmax2_flag", "w27a_0506_libguard_mvnp_c1_sufmax2_frnt", "w27a_0506_libguard_mvnp_c1_sufmax2_t275", "w27a_0506_libguard_mvnp_c1_sufmax2_k1", "w27a_0501_mvnp_c1_sufmax2_frnt", "w25a_0501_fiora_ens50", "w25a_0508_w27a_fiora_ens50_frnt", "w30a_0508_w25a_w27a_u3_frnt", "w30a_0508_w25a_w27a_u3_flag", "w30a_0501_w27a_u3_frnt", "w29a_0508_w30a_fg3_r2r3_k1", "w29a_0508_w30a_fg3_sufmax_k1", "w33a_0508_w30a_fg3s2_r2r3_k1", "w33a_0508_w30a_fg3s2_sufmax_k1", "w30a_0508_r2r3_k1", "w30a_0508_r2r3_k1", "w36a_0508_w20c_gslot_fg3s2_rx", "w36a_0508_w30a_gslot_fg3s2_rx", "w36a_0510_w30a_gslot_3fam_sdhyb", "w36a_0510_w30a_gslot_3fam_sdent", "w36a_0510_w30a_gslot_fg040_rx035"})
P59_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59"


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location(
        "_test_w12_fb_ku", ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_defaults_legacy_bit_exact_and_profile_parity() -> None:
    """`deep_reach_formula_rescue` defaults False in all legacy profiles and True in FB_PROFILE."""
    cfg_lines = (ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py has {len(cfg_lines)} lines (>= 1000)"

    for name in CFG.available_profiles():
        pcfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=False)
        if name in FB_PROFILES:
            assert pcfg.deep_reach_formula_rescue is True
            assert pcfg.deep_reach_formula_rescue_min_modcos == pytest.approx(0.68)
            assert pcfg.deep_reach_formula_rescue_cap == 16
            assert pcfg.deep_reach_formula_rescue_min_place == 4
        else:
            assert pcfg.deep_reach_formula_rescue is False, f"Unexpected True in {name}"

    p59 = CFG.PipelineConfig.from_profile(P59_PROFILE).to_stage_kwargs(include_defaults=True)
    fb = CFG.PipelineConfig.from_profile(FB_PROFILE).to_stage_kwargs(include_defaults=True)
    diff = {k for k in set(p59) | set(fb) if CFG.value_changed(p59.get(k), fb.get(k))}
    assert diff == {"deep_reach_formula_rescue"}, f"Unexpected diff vs p59: {diff}"


def test_kaggle_notebook_source_roundtrip_and_flag_cap() -> None:
    """Notebook source injects DEEP_REACH_FORMULA_RESCUE=True for FB_PROFILE with zero new CLI flags."""
    ku = _load_kaggle_upload()
    pcfg = CFG.PipelineConfig.from_profile(FB_PROFILE, kaggle_mode=True)
    src = ku.notebook_source(pcfg.weights, stack_options=pcfg.to_stack_options())
    assert "DEEP_REACH_FORMULA_RESCUE = True" in src
    assert "DEEP_REACH_FORMULA_RESCUE_MIN_MODCOS = 0.68" in src
    assert "DEEP_REACH_FORMULA_RESCUE_CAP = 16" in src
    assert "DEEP_REACH_FORMULA_RESCUE_MIN_PLACE = 4" in src

    pcfg_off = CFG.PipelineConfig.from_profile(P59_PROFILE, kaggle_mode=True)
    src_off = ku.notebook_source(pcfg_off.weights, stack_options=pcfg_off.to_stack_options())
    assert "DEEP_REACH_FORMULA_RESCUE = False" in src_off


def test_formula_rescue_config_validation_and_noop() -> None:
    cfg_off = FRG.FormulaRescueConfig(enabled=False)
    cfg_off.validate()
    base = {"m1": [{"key": "K1", "smiles": "CCO"}]}
    out = FRG.merge_rescue_into_pool(base, {"m1": [{"key": "K2", "smiles": "CCCO"}]}, cfg_off)
    assert out == base

    with pytest.raises(ValueError):
        FRG.FormulaRescueConfig(enabled=True, rank_lo=2).validate()
    with pytest.raises(ValueError):
        FRG.FormulaRescueConfig(enabled=True, min_modcos=1.5).validate()

    # condition_safe_formula_ranking excludes formulas with 0 remaining structures
    fks = np.array([10, 20, 30], dtype=np.uint64)
    llrs = np.array([5.0, 4.0, 3.0], dtype=np.float64)
    n_iso = np.array([1, 2, 1], dtype=np.int64)
    n_del = np.array([1, 0, 0], dtype=np.int64)
    assert FRG.condition_safe_formula_ranking(fks, llrs, n_iso, n_del) == [20, 30]


class _DummySpecialist:
    feature_schema = LIR.FEATURE_SCHEMA_V1

    def __init__(self, prob: float = 0.99):
        self._prob = prob

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._prob, dtype=np.float64)


def _known_rows(mid: str, *, promoted: bool = False, n: int = 10) -> list[dict]:
    return [
        {
            "molecule_id": mid,
            "rank": i,
            "key": f"K_{mid}_{i}",
            "smiles": "CCO",
            "formula_key": 100 + i,
            "formula_rank": i,
            "score": 10.0 - 0.5 * i,
            "prior": 0.0,
            "formula": 0.0,
            "spectral": 10.0 - 0.5 * i,
            "sp_plus_f": 10.0 - 0.5 * i,
            "fragment": 0.0,
            "analogue": 0.0,
            "promoted": (promoted and i == 1),
            "is_generated": False,
            "source": "index",
        }
        for i in range(1, n + 1)
    ]


def test_formula_rescue_fallback_strict_zero_displacement_and_h_top1_guard(tmp_path: Path) -> None:
    """Verify `_apply_formula_rescue_fallback`:
      1. Skips promoted queries (`m_prom`).
      2. Skips queries with `n_live_admitted >= 2` (`m_full`).
      3. Preserves already-admitted live generated candidates (`m_one` keeps its live gen + adds at most 1).
      4. NEVER promotes a fallback candidate to Place 1 (`m_zero`, even with prob=0.99 & huge sp_plus_f).
    """
    mols = ["m_prom", "m_full", "m_one", "m_zero"]
    known_by_mol = {
        "m_prom": _known_rows("m_prom", promoted=True),
        "m_full": _known_rows("m_full"),
        "m_one": _known_rows("m_one"),
        "m_zero": _known_rows("m_zero"),
    }
    known_keys = {m: {r["key"] for r in rows} for m, rows in known_by_mol.items()}

    def _live_gen(mid: str, k: str, rnk: int) -> dict:
        return {
            "molecule_id": mid,
            "rank": rnk,
            "key": k,
            "smiles": "CCCO",
            "formula_key": 200,
            "formula_rank": 1,
            "score": 9.2,
            "prior": 0.0,
            "formula": 0.0,
            "spectral": 9.2,
            "sp_plus_f": 9.2,
            "fragment": 0.0,
            "analogue": 0.0,
            "promoted": False,
            "is_generated": True,
            "source": "local_spec_vnp1",
            "specialist_prob": 0.85,
        }

    admitted_by_mol = {
        "m_prom": list(known_by_mol["m_prom"]),
        "m_full": known_by_mol["m_full"][:3] + [_live_gen("m_full", "LG1", 4), _live_gen("m_full", "LG2", 5)] + known_by_mol["m_full"][3:8],
        "m_one": known_by_mol["m_one"][:3] + [_live_gen("m_one", "LG_ONE", 4)] + known_by_mol["m_one"][3:9],
        "m_zero": list(known_by_mol["m_zero"]),
    }

    fake_rescue_pool = {
        "m_one": [
            {"molecule_id": "m_one", "key": "RESC_1A", "smiles": "CCCCO", "formula_key": 301, "families": ["vnp1"], "parent_key": "P1", "parent_modcos": 0.85, "parent_n_matched": 6, "n_routes": 1, "best_reaction": "r1"},
            {"molecule_id": "m_one", "key": "RESC_1B", "smiles": "CCCCCO", "formula_key": 302, "families": ["vnp1"], "parent_key": "P1", "parent_modcos": 0.80, "parent_n_matched": 5, "n_routes": 1, "best_reaction": "r1"},
        ],
        "m_zero": [
            {"molecule_id": "m_zero", "key": "RESC_0A", "smiles": "CCCCO", "formula_key": 301, "families": ["vnp1"], "parent_key": "P1", "parent_modcos": 0.90, "parent_n_matched": 8, "n_routes": 2, "best_reaction": "r1"},
        ],
    }

    def _fake_stage1(chunk, *args, **kwargs):
        # Verify m_prom and m_full are NEVER even passed to Stage-1!
        assert "m_prom" not in chunk
        assert "m_full" not in chunk
        return {m: fake_rescue_pool.get(m, []) for m in chunk}, {}

    def _fake_scorer(flat_fb, **kwargs):
        n = len(flat_fb)
        # Huge spectral score (+25.0) to stress-test Place-1 protection!
        sp = np.full(n, 25.0, dtype=np.float64)
        gl = np.full(n, 0.9, dtype=np.float64)
        det = {k: np.full(n, 0.9, dtype=np.float64) for k in ("rk_v", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")}
        return sp, gl, det

    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tier1_prob=0.96, tier1_margin=2.5,
    )

    with (
        patch("pipeline.isomer_rank.virtual_np_stage.load_flat_spectra", return_value={}),
        patch("pipeline.formula_to_isomer.glyco_recomb.detect_ms2_conjugate_evidence", return_value={}),
        patch("pipeline.formula_to_isomer.formula_rescue_gen.run_formula_rescue_stage1", side_effect=_fake_stage1),
    ):
        stats = DRS._apply_formula_rescue_fallback(
            molecules=mols,
            admitted_by_mol=admitted_by_mol,
            known_rows_by_mol=known_by_mol,
            known_keys_by_mol=known_keys,
            merged_by_mol={m: [] for m in mols},
            top_formulas={m: [101, 102] for m in mols},
            mol_fk_to_f={},
            known_ch_max={m: {"max_known_rk_v": 0.5, "max_known_glacier_v2": 0.5, "max_known_flare_v1": 0.5, "max_known_flare_v2": 0.5} for m in mols},
            ranked_cols={"formula": [], "formula_rank": []},
            mol_to_ridx={m: [] for m in mols},
            idx=None,  # type: ignore[arg-type]
            ref=object(),  # type: ignore[arg-type]
            pidx=object(),
            spectra_path=tmp_path / "dummy.parquet",
            c_record=None,
            mode_hide=None,
            excluded_parent_keys_by_mol=None,
            min_modcos=0.68,
            cap_per_mol=16,
            min_place=4,
            top_k_window=10,
            specialist_model=_DummySpecialist(0.99),
            specialist_policy=pol,
            cfg={},
            opts={"ppm": 10.0},
            ranker=None,
            glacier=None,
            combiner_v2_cfg=None,
            rk_stats=None,
            comb_offsets=None,
            eff_neg_null_energy="35ev",
            threads=1,
            processes=1,
            virtual_scorer_fn=_fake_scorer,
        )

    assert stats["n_fb_mols"] == 2  # only m_one and m_zero
    assert stats["n_admitted"] == 2  # 1 added to m_one (rem_slots=1), 1 added to m_zero

    # m_one: LG_ONE preserved with is_generated=True, total generated == 2 (not 3!), Place 1 untouched
    gens_one = [r for r in admitted_by_mol["m_one"] if r.get("is_generated")]
    assert len(gens_one) == 2
    assert any(r["key"] == "LG_ONE" and r["source"] == "local_spec_vnp1" for r in gens_one)
    assert admitted_by_mol["m_one"][0]["key"] == "K_m_one_1"

    # m_zero: Place 1 NEVER displaced even with prob=0.99 & sp=25.0 (tier1_prob=None on fallback!)
    assert admitted_by_mol["m_zero"][0]["key"] == "K_m_zero_1"
    assert admitted_by_mol["m_zero"][0]["is_generated"] is False
    gens_zero = [r for r in admitted_by_mol["m_zero"] if r.get("is_generated")]
    assert len(gens_zero) == 1 and gens_zero[0]["key"] == "RESC_0A"
    assert gens_zero[0]["rank"] >= 2


def _find_undefined_names(path: Path) -> list[tuple[int, str]]:
    """Scope-aware AST check for undefined `Name(Load)` references in a Python source file."""
    builtin_names = set(dir(builtins)) | {
        "__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__",
    }
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    class _StripAnnotations(ast.NodeTransformer):
        def visit_arg(self, node: ast.arg) -> ast.arg:
            node.annotation = None
            return self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            node.returns = None
            return self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
            node.returns = None
            return self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
            node.annotation = ast.Constant(value=None)
            return self.generic_visit(node)

    tree = _StripAnnotations().visit(tree)

    def _collect_assigned(node: ast.AST) -> set[str]:
        names: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if child is not node:
                    names.add(child.name)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                names.add(child.id)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            elif isinstance(child, ast.arg):
                names.add(child.arg)
            elif isinstance(child, ast.Global):
                names.update(child.names)
        return names

    undefined: list[tuple[int, str]] = []

    def _visit(node: ast.AST, env: set[str]) -> None:
        if isinstance(node, ast.Module):
            mod_env = env | _collect_assigned(node)
            for stmt in node.body:
                _visit(stmt, mod_env)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _visit(dec, env)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                _visit(d, env)
            fn_env = env | _collect_assigned(node)
            for stmt in node.body:
                _visit(stmt, fn_env)
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _visit(dec, env)
            for b in node.bases:
                _visit(b, env)
            for kw in node.keywords:
                _visit(kw.value, env)
            cls_env = env | _collect_assigned(node)
            for stmt in node.body:
                _visit(stmt, cls_env)
        elif isinstance(node, ast.Lambda):
            l_env = env | {
                a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            }
            if node.args.vararg:
                l_env.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_env.add(node.args.kwarg.arg)
            _visit(node.body, l_env)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_env = set(env)
            for gen in node.generators:
                _visit(gen.iter, c_env)
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name):
                        c_env.add(n.id)
                for cond in gen.ifs:
                    _visit(cond, c_env)
            if isinstance(node, ast.DictComp):
                _visit(node.key, c_env)
                _visit(node.value, c_env)
            else:
                _visit(node.elt, c_env)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in env:
                undefined.append((node.lineno, node.id))
        else:
            for child in ast.iter_child_nodes(node):
                _visit(child, env)

    _visit(tree, builtin_names)
    return undefined


def test_ast_no_undefined_names_in_fallback_modules() -> None:
    """AST invariant: zero undefined names in deep_reach_stage, predicted_parent_index, formula_rescue_gen."""
    targets = (
        ROOT / "pipeline" / "isomer_rank" / "deep_reach_stage.py",
        ROOT / "pipeline" / "formula_to_isomer" / "predicted_parent_index.py",
        ROOT / "pipeline" / "formula_to_isomer" / "formula_rescue_gen.py",
    )
    for fp in targets:
        undef = _find_undefined_names(fp)
        assert undef == [], f"Undefined name(s) in {fp.name}: {undef}"


def test_formula_rescue_fallback_live_dispatch_virtual_scorer_none(tmp_path: Path) -> None:
    """Exercise `_apply_formula_rescue_fallback` with `virtual_scorer_fn=None` and non-string Arrow `molecule_id`."""
    mols = ["101"]
    known_by_mol = {"101": _known_rows("101")}
    known_keys = {"101": {r["key"] for r in known_by_mol["101"]}}
    admitted_by_mol = {"101": list(known_by_mol["101"])}

    # Write a formula_rank dir whose scores.parquet has int64 molecule_id to verify Arrow-type-safe filtering
    fr_dir = tmp_path / "formula_rank"
    fr_dir.mkdir()
    (fr_dir / "record.json").write_text('{"input": {}}', encoding="utf-8")
    pq.write_table(
        pa.table({
            "molecule_id": pa.array([101, 101], type=pa.int64()),
            "formula_key": pa.array([101, 301], type=pa.uint64()),
            "llr": pa.array([5.0, 3.0], type=pa.float64()),
        }),
        fr_dir / "scores.parquet",
    )

    class _DummyIndex:
        def spans(self, fk: np.ndarray) -> np.ndarray:
            return np.tile(np.array([[0, 2]], dtype=np.int64), (len(fk), 1))

    fake_pool = {
        "101": [
            {
                "molecule_id": "101",
                "key": "RESC_LIVE_1",
                "smiles": "CCCCO",
                "formula_key": 999999,  # rescued novel formula not in mol_fk_to_f
                "families": ["vnp1"],
                "parent_key": "P1",
                "parent_modcos": 0.88,
                "parent_n_matched": 6,
                "n_routes": 1,
                "best_reaction": "r1",
            }
        ]
    }
    captured_kwargs: dict = {}

    def _mock_runtime_scorer(**kwargs):
        captured_kwargs.update(kwargs)
        n = len(kwargs["virt_rows"])
        sp = np.full(n, 20.0, dtype=np.float64)
        gl = np.full(n, 0.85, dtype=np.float64)
        det = {k: np.full(n, 0.85, dtype=np.float64) for k in ("rk_v", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")}
        return sp, gl, det

    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    )

    with (
        patch("pipeline.isomer_rank.virtual_np_stage.load_flat_spectra", return_value={}),
        patch("pipeline.formula_to_isomer.glyco_recomb.detect_ms2_conjugate_evidence", return_value={}),
        patch("pipeline.formula_to_isomer.formula_rescue_gen.run_formula_rescue_stage1", return_value=(fake_pool, {})),
        patch("pipeline.isomer_rank.virtual_np_stage._score_virtual_candidates_runtime", side_effect=_mock_runtime_scorer),
    ):
        stats = DRS._apply_formula_rescue_fallback(
            molecules=mols,
            admitted_by_mol=admitted_by_mol,
            known_rows_by_mol=known_by_mol,
            known_keys_by_mol=known_keys,
            merged_by_mol={"101": []},
            top_formulas={"101": [101]},
            mol_fk_to_f={},
            known_ch_max={"101": {"max_known_rk_v": 0.5, "max_known_glacier_v2": 0.5, "max_known_flare_v1": 0.5, "max_known_flare_v2": 0.5}},
            ranked_cols={"formula": [0.2], "formula_rank": [1]},
            mol_to_ridx={"101": [0]},
            idx=_DummyIndex(),  # type: ignore[arg-type]
            ref=object(),  # type: ignore[arg-type]
            pidx=object(),
            spectra_path=tmp_path / "dummy.parquet",
            c_record={"input": {"scores": str(fr_dir)}},
            mode_hide=None,
            excluded_parent_keys_by_mol=None,
            min_modcos=0.68,
            cap_per_mol=16,
            min_place=4,
            top_k_window=10,
            specialist_model=_DummySpecialist(0.95),
            specialist_policy=pol,
            cfg={"marker": "cfg_obj"},
            opts={"ppm": 10.0},
            ranker="rk_obj",
            glacier="gl_obj",
            combiner_v2_cfg={"marker": "cv2"},
            rk_stats=[{"b_mean": 0.0}],
            comb_offsets=np.zeros(1),
            eff_neg_null_energy="35ev",
            threads=2,
            processes=3,
            virtual_scorer_fn=None,
        )

    assert stats["n_fb_mols"] == 1
    assert stats["n_scored"] == 1
    assert stats["n_admitted"] == 1
    assert captured_kwargs["molecules"] == ["101"]
    assert captured_kwargs["return_details"] is True
    assert captured_kwargs["ranker"] == "rk_obj"
    assert captured_kwargs["glacier"] == "gl_obj"
    assert captured_kwargs["threads"] == 2
    assert captured_kwargs["processes"] == 3


def test_predicted_parent_fallback_live_dispatch_short_indices_and_pp_idx_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `_apply_predicted_parent_fallback` with `virtual_scorer_fn=None`:
    verifies `flare_scorer.score_shortlist` gets integer `short` indices (even for len==1!)
    and `pp_idx` is released before `generate_predicted_parent_candidates` / live scoring."""
    from pipeline.formula_to_isomer import predicted_parent_index as PPI
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank import stage as ir_stage
    from pipeline.isomer_rank import virtual_np_stage as VNS

    mols = ["m1"]
    known_by_mol = {"m1": _known_rows("m1")}
    known_keys = {"m1": {r["key"] for r in known_by_mol["m1"]}}
    admitted_by_mol = {"m1": list(known_by_mol["m1"])}

    fake_ckpt = tmp_path / "flare_v2_ema.pt"
    fake_ckpt.write_bytes(b"stub")

    pp_refs: list[weakref.ReferenceType] = []
    pp_alive_during_gen: list[bool] = []
    flare_short_seen: list[np.ndarray] = []
    runtime_kwargs: dict = {}

    class _FakePPIdx:
        def __init__(self, *args, **kwargs):
            pp_refs.append(weakref.ref(self))

    def _fake_find(*args, **kwargs):
        return {"m1": [{"parent_ik14": "PK1"}]}, {"molecules_with_grounded_parent": 1}

    def _fake_gen(parents_fb, **kwargs):
        pp_alive_during_gen.append(pp_refs[0]() is not None)
        return {
            "m1": [{
                "molecule_id": "m1",
                "key": "P59_CAND_1",
                "smiles": "CCCCO",
                "formula_key": 101,
                "parent_modcos": 0.82,
                "parent_n_matched": 6,
                "best_parent_key": "PK1",
                "best_reaction": "methylation",
            }]
        }, {}

    def _fake_flare(ckpt, vmol, short, vsmis, *args, **kwargs):
        flare_short_seen.append(np.asarray(short))
        assert np.issubdtype(np.asarray(short).dtype, np.integer), f"Expected integer short indices, got {np.asarray(short).dtype}"
        assert np.array_equal(short, np.arange(len(vsmis), dtype=np.int64))
        return {"flare_score": np.full(len(vsmis), 0.75, dtype=np.float64)}

    def _mock_runtime_scorer(**kwargs):
        runtime_kwargs.update(kwargs)
        n = len(kwargs["virt_rows"])
        sp = np.full(n, 20.0, dtype=np.float64)
        gl = np.full(n, 0.85, dtype=np.float64)
        det = {k: np.full(n, 0.85, dtype=np.float64) for k in ("rk_v", "flare_v1", "flare_v2", "iceberg_bf", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")}
        return sp, gl, det

    monkeypatch.setattr(PPI, "PredictedParentIndex", _FakePPIdx)
    monkeypatch.setattr(VNS, "load_flat_spectra", lambda *a, **k: {})
    monkeypatch.setattr(PPI, "find_predicted_grounded_parents", _fake_find)
    monkeypatch.setattr(PPI, "generate_predicted_parent_candidates", _fake_gen)
    monkeypatch.setattr(ir_stage, "resolve", lambda p: p)
    monkeypatch.setattr(ir_stage, "read_spectra", lambda *a, **k: {})
    monkeypatch.setattr(flare_scorer, "score_shortlist", _fake_flare)
    monkeypatch.setattr(VNS, "_score_virtual_candidates_runtime", _mock_runtime_scorer)

    pol = DRS._build_predicted_parent_fallback_policy(4)
    stats = DRS._apply_predicted_parent_fallback(
        molecules=mols,
        admitted_by_mol=admitted_by_mol,
        known_rows_by_mol=known_by_mol,
        known_keys_by_mol=known_keys,
        merged_by_mol={"m1": []},
        top_formulas={"m1": [101]},
        mol_fk_to_f={("m1", 101): (0.1, 1)},
        known_ch_max={"m1": {"max_known_rk_v": 0.5, "max_known_glacier_v2": 0.5, "max_known_flare_v1": 0.5, "max_known_flare_v2": 0.5}},
        ranked_cols={"formula": [0.1], "formula_rank": [1]},
        mol_to_ridx={"m1": [0]},
        idx=None,  # type: ignore[arg-type]
        spectra_path=tmp_path / "dummy.parquet",
        excluded_parent_keys_by_mol=None,
        predicted_parent_store=tmp_path / "store.parquet",
        min_modcos=0.60,
        top_k_per_mol=20,
        min_place=4,
        top_k_window=10,
        specialist_model=_DummySpecialist(0.95),
        specialist_policy=pol,
        cfg={},
        opts={"flare_v2_checkpoint": str(fake_ckpt)},
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        rk_stats=None,
        comb_offsets=None,
        eff_neg_null_energy="35ev",
        threads=1,
        processes=1,
        virtual_scorer_fn=None,
    )

    assert stats["n_fb_mols"] == 1
    assert stats["n_grounded_mols"] == 1
    assert stats["n_prefiltered"] == 1
    assert stats["n_scored"] == 1
    assert stats["n_admitted"] == 1
    assert pp_alive_during_gen == [False], "pp_idx must be freed before candidate generation and neural scoring"
    assert len(flare_short_seen) == 1
    assert runtime_kwargs["return_details"] is True
