"""Unit and E2E tests for Wave 14 T33 (`w14-fast-bundle`: T07 + T08 + T27 + T15 production wiring & hygiene fixes)."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload as KU
from pipeline.deploy import notebook as NB
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import identity as eval_identity
from pipeline.isomer_rank import combiner as CMB
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import fusion as FUS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import specialist_multicond as SMC
from pipeline.isomer_rank import stage as IR
from pipeline.paths import INPUTS
from pipeline.results.w14_t33_fast_bundle import t33_cube_hook as T33_HOOK


def test_t33_option_specs_default_off_and_validation() -> None:
    """All 8 new T33 OPTION_SPECS keys exist, default-OFF, match notebook.py, and validate cross-option rules."""
    new_keys = (
        "w13c1_use_per_candidate_formula",
        "w13c1_infer_missing_adduct",
        "w13c1_cond_weight_mode",
        "w13c1_weight",
        "w13c1_weight_pubchem",
        "extlib_gapfill_parquet",
        "extlib_gapfill_cutoff",
        "extlib_gapfill_min_matched",
    )
    bare = CFG.PipelineConfig().validate(resolve_paths=False)
    for k in new_keys:
        assert k in CFG.SPEC_BY_KEY
        spec = CFG.SPEC_BY_KEY[k]
        assert spec.notebook_const is not None
        assert hasattr(NB, spec.notebook_const)
        assert getattr(NB, spec.notebook_const) == spec.eff_notebook_default
        assert getattr(bare, k) == spec.default

    # Cross-option validation checks
    with pytest.raises(ValueError, match="require subformula_ranker_file"):
        CFG.PipelineConfig(w13c1_use_per_candidate_formula=True).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="requires w13c1_weight_pubchem"):
        CFG.PipelineConfig(
            subformula_ranker_file="ckpt.pt",
            w13c1_cond_weight_mode="mol_top1_pubchem",
        ).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="requires w13c1_cond_weight_mode"):
        CFG.PipelineConfig(
            subformula_ranker_file="ckpt.pt",
            w13c1_weight_pubchem=0.25,
        ).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="requires --library-mode fragment_max"):
        CFG.PipelineConfig(
            extlib_gapfill_parquet="extlib_gapfill_0iso.parquet",
            library_mode="legacy",
        ).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="require --extlib-gapfill-parquet"):
        CFG.PipelineConfig(extlib_gapfill_cutoff=0.85).validate(resolve_paths=False)

    # Valid combined config passes Kaggle mode validation cleanly (unified deep_reach_multicond_specialist_dir)
    valid = CFG.PipelineConfig(
        ppm=15.0,
        subformula_ranker_file="w13c1_subformula_v2_last.pt",
        subformula_ranker_weight=0.02,
        w13c1_use_per_candidate_formula=True,
        w13c1_infer_missing_adduct=True,
        w13c1_cond_weight_mode="mol_top1_pubchem",
        w13c1_weight=0.02,
        w13c1_weight_pubchem=0.35,
        library_mode="fragment_max",
        extlib_gapfill_parquet="extlib_gapfill_0iso.parquet",
        extlib_gapfill_cutoff=0.82,
        extlib_gapfill_min_matched=4,
        deep_reach=True,
        deep_reach_multicond_specialist_dir="specialist_v3_armA_htop1_zero_nonsealed",
    ).validate(kaggle_mode=True, resolve_paths=False)
    st = valid.to_stack_options()
    assert st["w13c1_use_per_candidate_formula"] is True
    assert st["w13c1_infer_missing_adduct"] is True
    assert st["w13c1_cond_weight_mode"] == "mol_top1_pubchem"
    assert st["w13c1_weight"] == 0.02
    assert st["w13c1_weight_pubchem"] == 0.35
    assert st["extlib_gapfill_parquet"] == "extlib_gapfill_0iso.parquet"
    assert st["deep_reach_multicond_specialist_dir"] == "specialist_v3_armA_htop1_zero_nonsealed"


def test_boardsim_ac_data_load_final_slice_t1_keys_uses_load_protected() -> None:
    """`boardsim_ac_data.load_final_slice_t1_keys()` must resolve all 579 protected keys via `load_protected()`."""
    keys = BAD.load_final_slice_t1_keys()
    prot = eval_identity.load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")
    expected = frozenset(str(k) for k in prot["keys"])
    assert keys == expected
    assert len(keys) == 579
    assert not any(k.startswith("b1_") for k in keys)


def test_boardsim_ac_mol_top1_pubchem_shortlist_only() -> None:
    """`boardsim_ac.py` computes `mol_top1_pubchem` strictly over `in_shortlist`, matching `conditional_blend.py`."""
    src = inspect.getsource(BAC._prepare_molecule_stage1_stage2)
    assert "sl_idx = np.flatnonzero(sl_mask)" in src
    assert 'tot_sl = df["tot_base"].to_numpy(dtype=np.float64)[sl_idx]' in src


def test_ctx_short_integer_index_and_bool_mask_parity() -> None:
    """Shortlist index resolution handles `judge.py:743` integer indices (including 0) identically to bool masks."""
    cand = pd.DataFrame({
        "key": ["A", "B", "C", "D", "E"],
        "in_shortlist": [True, False, True, False, True],
    })
    idx_int = np.array([0, 2, 4], dtype=np.int64)
    idx_bool = np.array([True, False, True, False, True], dtype=bool)
    assert np.array_equal(T33_HOOK._shortlist_indices(cand, idx_int), np.array([0, 2, 4]))
    assert np.array_equal(T33_HOOK._shortlist_indices(cand, idx_bool), np.array([0, 2, 4]))


def test_fusion_extlib_gapfill_fires_only_on_unpromoted_molecule(tmp_path: Path) -> None:
    """End-to-end `fusion.finalize_and_write_mode` test for T27 `extlib_gapfill`:
    - Mol 0 ALREADY has a primary library promotion -> `extlib_gapfill` skips Mol 0 completely.
    - Mol 1 has ZERO primary library promotion -> `extlib_gapfill` queries & promotes candidate B1 to rank 1."""
    peaks_mz_0 = [100.0, 125.0, 150.0, 175.0, 200.0]
    peaks_it_0 = [0.4, 0.6, 0.8, 1.0, 0.5]
    peaks_mz_1 = [110.0, 135.0, 160.0, 185.0, 210.0]
    peaks_it_1 = [0.5, 0.7, 0.9, 1.0, 0.4]

    # Primary reference has ONLY Mol 0 candidate A0 (not Mol 1)
    prim_pq = tmp_path / "primary_ref.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(["K00000000000A0"], pa.string()),
            "adduct": pa.array(["[M+H]+"], pa.string()),
            "observation_key": pa.array(["PRIM0000000000000001"], pa.string()),
            "precursor_mz": pa.array([300.1], pa.float64()),
            "ms2_mzs": pa.array([peaks_mz_0], pa.list_(pa.float64())),
            "ms2_normalized_intensities": pa.array([peaks_it_0], pa.list_(pa.float64())),
        }),
        prim_pq,
    )
    prim_ref = REF.Reference.from_parquet(prim_pq)

    # Extlib gap-fill has BOTH Mol 0 candidate A1 (would match if not gated!) AND Mol 1 candidate B1
    ext_pq = tmp_path / "extlib_gapfill.parquet"
    pq.write_table(
        pa.table({
            "molecule_key": pa.array(["K00000000000A1", "K00000000000B1"], pa.string()),
            "adduct": pa.array(["[M+H]+", "[M+H]+"], pa.string()),
            "observation_key": pa.array(["EXTL0000000000000001", "EXTL0000000000000002"], pa.string()),
            "precursor_mz": pa.array([300.1, 310.1], pa.float64()),
            "ms2_mzs": pa.array([peaks_mz_0, peaks_mz_1], pa.list_(pa.float64())),
            "ms2_normalized_intensities": pa.array([peaks_it_0, peaks_it_1], pa.list_(pa.float64())),
        }),
        ext_pq,
    )
    ext_ref = REF.Reference.from_parquet(ext_pq)

    # Candidates table (4 rows: A0, A1 for mol0; B0, B1 for mol1)
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(["mol0", "mol0", "mol1", "mol1"], pa.string()),
            "key": pa.array(["K00000000000A0", "K00000000000A1", "K00000000000B0", "K00000000000B1"], pa.string()),
            "smiles": pa.array(["CCO", "COC", "CCCO", "CCOC"], pa.string()),
            "formula_key": pa.array([1, 1, 2, 2], pa.uint64()),
            "formula_rank": pa.array([1, 1, 1, 1], pa.int32()),
        }),
        cand_dir / "candidates.parquet",
    )

    spec = {
        "mol": np.array([0, 1], dtype=np.int64),
        "adduct": np.array(["[M+H]+", "[M+H]+"], dtype=object),
        "off": np.array([0, 5, 10], dtype=np.int64),
        "mz": np.array(peaks_mz_0 + peaks_mz_1, dtype=np.float64),
        "it": np.array(peaks_it_0 + peaks_it_1, dtype=np.float64),
        "precursor_mz": np.array([300.1, 310.1], dtype=np.float64),
        "counts": {"rows": 2},
    }
    mol = np.array([0, 0, 1, 1], dtype=np.int64)
    rows = np.array([0, 1, 2, 3], dtype=np.int64)
    keys = pa.array(["K00000000000A0", "K00000000000A1", "K00000000000B0", "K00000000000B1"], pa.string())
    col = {
        "formula_key": np.array([1, 1, 2, 2], dtype=np.uint64),
        "formula_rank": np.array([1, 1, 1, 1], dtype=np.int32),
    }
    # B0 has higher base score than B1, so B1 can only reach rank 1 via extlib_gapfill promotion
    base_score = np.array([2.0, 5.0, 5.0, 1.0], dtype=np.float64)
    s = {
        "score": base_score,
        "prior": np.zeros(4),
        "formula": np.zeros(4),
        "spectral": base_score.copy(),
        "fragment": None,
        "analogue": None,
        "simulated": None,
    }
    cfg = CMB.configure("formula-only", ["mol0", "mol1"], 0.5)
    opts = CFG.PipelineConfig(
        library_mode="fragment_max",
        library_metric="entropy",
        library_min_matched=4,
        library_cutoff=0.75,
        extlib_gapfill_parquet=str(ext_pq),
        extlib_gapfill_cutoff=0.82,
        extlib_gapfill_min_matched=4,
    ).validate(resolve_paths=False).to_stage_kwargs(include_defaults=True)

    fctx = {
        "meta_reranker_cfg": None,
        "meta_reranker_path": None,
        "meta_reranker_sha": None,
        "listnet_cfg": None,
        "listnet_source": None,
        "combiner_v2_cfg": None,
    }
    mols_tbl = pd.DataFrame({
        "molecule_id": ["mol0", "mol1"],
        "status": ["full", "full"],
        "n_candidates": [2, 2],
    })

    out_dir = tmp_path / "out_extlib"
    rec = FUS.finalize_and_write_mode(
        target_out=out_dir,
        mode_reference=prim_ref,
        mode_hide=None,
        base_score=base_score,
        s=s,
        term=np.zeros(4),
        contract="ranked/v4",
        version="4",
        outputs=("ranked.parquet", "molecules.parquet", "record.json"),
        cfg=cfg,
        opts=opts,
        fctx=fctx,
        eff_e180_policy="off",
        q=1.0 / 3.0,
        annotated_first=False,
        cutoff=0.75,
        keep=25,
        candidates=cand_dir,
        c_record={"config": {"top": 25}},
        spectra=tmp_path / "spec.parquet",
        spectra_sha256="0" * 64,
        chain_sha256=None,
        weights_file=None,
        cosines=None,
        ranker=None,
        molecules=["mol0", "mol1"],
        mols=mols_tbl,
        mol=mol,
        rows=rows,
        keys=keys,
        col=col,
        n_mol=2,
        short=None,
        first=None,
        spec=spec,
        scores={},
        cos=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=None,
        raw_glacier_before_iceberg=None,
        rich_out=None,
        raw_fl_v1_short=None,
        raw_fl_v2_short=None,
        raw_ice_short=None,
        without_cosine=np.zeros(2, dtype=bool),
        prior=np.zeros(4),
        w_info={},
        sim_info=None,
        spectral_info=None,
        frag_info=None,
        ana_info=None,
        np_info=None,
        share_info=None,
        flag_info=None,
        emb_info=None,
        batch_info=None,
        flare_info=None,
        iceberg_info=None,
        combiner_v2_info=None,
        aprior_info=None,
        with_candidates=["mol0", "mol1"],
        duplicates=0,
        ann=np.zeros(4, dtype=bool),
        base_timing={},
        t0=0.0,
        smiles_loader=IR.smiles_of,
        plain_fn=IR.plain,
        kw_for_fn=IR._kw_for,
        extlib_ref=ext_ref,
        extlib_load_info=ext_ref.extra_parquet_info,
        log=lambda *_: None,
    )

    egf = rec["input"]["extlib_gapfill"]
    # Mol 0 had primary promotion -> only Mol 1's candidate B1 was queried & promoted
    assert egf["candidates_queried"] == 1
    assert egf["candidates_promoted"] == 1
    assert egf["molecules_promoted"] == 1

    rk_df = pq.read_table(out_dir / "ranked.parquet").to_pandas()
    m0_top = rk_df[(rk_df["molecule_id"] == "mol0") & (rk_df["rank"] == 1)].iloc[0]
    m1_top = rk_df[(rk_df["molecule_id"] == "mol1") & (rk_df["rank"] == 1)].iloc[0]
    assert m0_top["key"] == "K00000000000A0" and bool(m0_top["promoted"]) is True
    assert m1_top["key"] == "K00000000000B1" and bool(m1_top["promoted"]) is True


def test_apply_deep_reach_post_stage_multicond_n40_live_vs_offline_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real E2E `apply_deep_reach_post_stage` test with `N = 40 > 25` candidates and `deep_reach_multicond_specialist_dir`
    (Arm A `v3_multicond_w13c1`, `bayes_allocator=None`): verifies zero crashes AND exact `max|dX| < 1e-12` /
    `max|dp| < 1e-12` parity against offline `specialist_multicond.build_known_context(top25)`."""
    armA_dir = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
    if not armA_dir.is_dir():
        pytest.skip("T15 installed Arm A artifact not present in INPUTS")

    n_cands = 40
    keys_list = [f"K{i:013d}" for i in range(n_cands)]
    sp_vals = np.linspace(8.0, 2.0, n_cands, dtype=np.float64)
    gl_vals = np.linspace(0.80, 0.20, n_cands, dtype=np.float64)
    rk_vals = np.linspace(0.75, 0.15, n_cands, dtype=np.float64)
    f1_vals = np.linspace(0.70, 0.10, n_cands, dtype=np.float64)
    f2_vals = np.linspace(0.72, 0.12, n_cands, dtype=np.float64)
    ice_vals = np.linspace(0.65, 0.05, n_cands, dtype=np.float64)
    h2_vals = np.linspace(3.0, -1.0, n_cands, dtype=np.float64)
    h1_vals = np.linspace(20.0, 5.0, n_cands, dtype=np.float64)

    ranked = pa.table(
        {
            "molecule_id": pa.array(["mol0"] * n_cands, pa.string()),
            "rank": pa.array(np.arange(1, n_cands + 1, dtype=np.int32), pa.int32()),
            "key": pa.array(keys_list, pa.string()),
            "smiles": pa.array(["CCO"] * n_cands, pa.string()),
            "formula_key": pa.array([101] * n_cands, pa.uint64()),
            "formula_rank": pa.array([1] * n_cands, pa.int32()),
            "score": pa.array(sp_vals, pa.float64()),
            "prior": pa.array(np.full(n_cands, -2.0), pa.float64()),
            "formula": pa.array(np.zeros(n_cands), pa.float64()),
            "spectral": pa.array(sp_vals, pa.float64()),
            "fragment": pa.array([None] * n_cands, pa.float64()),
            "analogue": pa.array([None] * n_cands, pa.float64()),
            "library_cosine": pa.array(np.full(n_cands, np.nan), pa.float64()),
            "library_spectra": pa.array(np.zeros(n_cands, dtype=np.int32), pa.int32()),
            "promoted": pa.array([False] * n_cands, pa.bool_()),
            "source": pa.array(["index"] * n_cands, pa.string()),
            "simulated": pa.array(gl_vals, pa.float64()),
        },
        schema=FUS.RANKED_SCHEMA,
    )
    mt = pa.table(
        {
            "molecule_id": pa.array(["mol0"], pa.string()),
            "isomer_status": pa.array(["full"], pa.string()),
            "status": pa.array(["ranked"], pa.string()),
            "n_spectra": pa.array([1], pa.int32()),
            "n_candidates": pa.array([n_cands], pa.int64()),
            "n_with_reference": pa.array([0], pa.int64()),
            "n_promoted": pa.array([0], pa.int32()),
            "n_guesses": pa.array([25], pa.int32()),
        },
        schema=FUS.MOLECULE_SCHEMA,
    )

    fake_novel = {
        "molecule_id": "mol0",
        "key": "G0000000000001",
        "smiles": "COc1ccc(CC(=O)O)cc1",
        "formula_key": 101,
        "formula_rank": 1,
        "parent_modcos": 0.85,
        "parent_n_matched": 9,
        "best_parent_key": "P0000000000001",
        "n_routes": 2,
        "min_seed_rank": 1,
        "sources": ["vnp_1step", "mmp_edit"],
        "best_parent_key": "P0000000000001",
        "best_parent_smiles": "Cc1ccc(CC(=O)O)cc1",
        "source": "vnp_1step",
        "primary_source": "vnp_1step",
        "rk_v": 0.81,
        "flare_v1": 0.77,
        "flare_v2": 0.83,
        "iceberg_bf": 0.79,
    }

    # Stub index + generators + Stage-2 scorer so apply_deep_reach_post_stage runs live end-to-end
    from pipeline.formula_to_isomer import regio_gen as RG
    from pipeline.isomer_rank import deep_reach_wide as DRW

    class _DummyIndex:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(DRS, "Index", _DummyIndex)
    monkeypatch.setattr(DRW, "generate_raw_regio_swap_candidates", lambda *_a, **_kw: ({"mol0": [dict(fake_novel)]}, {}))
    monkeypatch.setattr(
        RG,
        "resolve_exact_keys",
        lambda pairs, **_kw: {(s, fk): f"G{i:013d}" for i, (s, fk) in enumerate(pairs, start=1)},
    )

    captured: dict[str, np.ndarray] = {}
    orig_predict = SMC.MultiCondSpecialist.predict_proba

    def _spy_predict(self, X):
        captured["X_live"] = np.asarray(X, dtype=np.float64).copy()
        out = orig_predict(self, X)
        captured["p_live"] = np.asarray(out, dtype=np.float64).copy()
        return out

    monkeypatch.setattr(SMC.MultiCondSpecialist, "predict_proba", _spy_predict)

    def _mock_scorer(vrows, **_kw):
        for r in vrows:
            r["rk_v"] = 0.81
            r["flare_v1"] = 0.77
            r["flare_v2"] = 0.83
            r["iceberg_bf"] = 0.79
        n = len(vrows)
        return np.full(n, 9.5, dtype=np.float64), np.full(n, 0.88, dtype=np.float64)

    short_idx = np.arange(n_cands, dtype=np.int64)
    opts = {
        "deep_reach": True,
        "deep_reach_kmax": 2,
        "deep_reach_min_place": 4,
        "deep_reach_vnp1_cap": 0,
        "deep_reach_vnp2_cap": 0,
        "deep_reach_regio_cap": 4,
        "deep_reach_stage1_mode": "flare_v2",
        "deep_reach_multicond_specialist_dir": str(armA_dir),
        "deep_reach_bayes_allocator_file": None,
    }
    new_ranked, _, tel = DRS.apply_deep_reach_post_stage(
        ranked=ranked,
        mt=mt,
        molecules=["mol0"],
        mol=np.zeros(n_cands, dtype=np.int64),
        keys=pa.array(keys_list, pa.string()),
        col={"formula_key": np.full(n_cands, 101, dtype=np.uint64), "formula_rank": np.ones(n_cands, dtype=np.int32)},
        kept=np.arange(n_cands, dtype=np.int64),
        s={"score": sp_vals, "formula": np.zeros(n_cands), "spectral": sp_vals, "w13c1_h2": h2_vals, "w13c1_h1_bce": h1_vals},
        term=np.zeros(n_cands),
        short=short_idx,
        spec={},
        spectra_path=tmp_path / "s.parquet",
        c_record={"config": {"top": 25}},
        cfg=CMB.configure("formula-only", ["mol0"], 0.5),
        opts=opts,
        reference=None,
        mode_hide=None,
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        cv2_new_sp_short=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=rk_vals,
        raw_glacier_before_iceberg=gl_vals,
        raw_fl_v1_short=f1_vals,
        raw_fl_v2_short=f2_vals,
        raw_ice_short=ice_vals,
        eff_neg_null_energy="35ev",
        keep=40,
        ann=np.ones(n_cands, dtype=bool),
        virtual_scorer_fn=_mock_scorer,
        log=lambda *_: None,
    )
    assert tel["multicond_specialist_enabled"] is True
    assert "X_live" in captured and "p_live" in captured

    # Exact offline reference over strictly top-25 known rows (NOT all 40!)
    sp_off, _, _ = SMC.load_multicond_specialist(armA_dir)
    known_top25 = [
        {
            "key": keys_list[i],
            "rank": i + 1,
            "sp_plus_f": float(sp_vals[i]),
            "promoted": False,
            "glacier_v2": float(gl_vals[i]),
            "cos_ens4": float(rk_vals[i]),
            "flare_v1": float(f1_vals[i]),
            "flare_v2": float(f2_vals[i]),
            "iceberg_bf": float(ice_vals[i]),
        }
        for i in range(25)
    ]
    sl_df = pd.DataFrame({
        "key": keys_list,
        "in_shortlist": [True] * n_cands,
        "w13c1_h2": h2_vals,
        "w13c1_h1_bce": h1_vals,
    })
    k_ctx_off = SMC.build_known_context(known_top25, shortlist_df=sl_df, include_w13c1=True)
    nov_off = [{
        "molecule_id": "mol0",
        "key": "G0000000000001",
        "smiles": fake_novel["smiles"],
        "formula_key": 101,
        "formula_rank": 1,
        "has_vnp1": False,
        "has_vnp2": False,
        "has_regio": True,
        "sources": ["regio_swap"],
        "parent_modcos": 0.85,
        "parent_n_matched": 9,
        "best_parent_key": "P0000000000001",
        "n_routes": 2,
        "min_seed_rank": 1,
        "rk_v": 0.81,
        "flare_v1": 0.77,
        "flare_v2": 0.83,
        "iceberg_bf": 0.79,
        "sp_neural": 9.5,
        "glacier_v2": 0.88,
        "formula": 0.0,
        "sp_plus_f": 9.5,
    }]
    X_off = SMC.extract_multicond_features(nov_off, k_ctx_off, schema=sp_off.feature_schema)
    p_off = orig_predict(sp_off, X_off)

    diff = np.abs(captured["X_live"] - X_off)
    fnames = SMC.FEATURES_BY_SCHEMA[sp_off.feature_schema]
    bad = [(fnames[j], float(captured["X_live"][0, j]), float(X_off[0, j])) for j in range(diff.shape[1]) if diff[0, j] > 1e-12]
    assert not bad, f"Live vs offline feature mismatch: {bad}"
    assert float(np.max(np.abs(captured["p_live"] - p_off))) < 1e-12
    assert new_ranked.num_rows >= 25


def test_kaggle_upload_bundles_extlib_and_multicond_zero_joblib(tmp_path: Path) -> None:
    """`kaggle_upload` bundles `extlib_gapfill_0iso.parquet` + `multicond_*.json` (zero joblib), and `notebook_stack_options` resolves them."""
    extlib_src = tmp_path / "extlib_gapfill_0iso.parquet"
    extlib_src.write_bytes(b"PAR1dummy")
    sp_src = tmp_path / "mc_dir"
    sp_src.mkdir()
    for fn in ("monotone_logistic.json", "monotone_hgbr.json", "specialist.record.json"):
        (sp_src / fn).write_text(json.dumps({"ok": fn}) + "\n", encoding="utf-8")

    bundled = KU.multicond_specialist_bundle_files(sp_src)
    assert set(bundled.keys()) == {
        "multicond_monotone_logistic.json",
        "multicond_monotone_hgbr.json",
        "multicond_specialist.record.json",
    }
    assert not any(k.endswith(".joblib") for k in bundled)

    fake_input = tmp_path / "kaggle_input"
    fake_input.mkdir()
    (fake_input / "extlib_gapfill_0iso.parquet").write_bytes(b"PAR1dummy")
    for k, src in bundled.items():
        (fake_input / k).write_bytes(src.read_bytes())

    def _one(name: str) -> Path:
        p = fake_input / name
        if not p.exists():
            raise SystemExit(f"missing {name}")
        return p

    def _copy(src: Path, tag: str) -> Path:
        dst_dir = tmp_path / "tmp_copy" / tag
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        dst.write_bytes(src.read_bytes())
        return dst

    ns = {
        "EXTLIB_GAPFILL_PARQUET": "extlib_gapfill_0iso.parquet",
        "EXTLIB_GAPFILL_CUTOFF": 0.82,
        "EXTLIB_GAPFILL_MIN_MATCHED": 4,
        "DEEP_REACH_MULTICOND_SPECIALIST_DIR": "specialist_v3_armA_htop1_zero_nonsealed",
    }
    opts = CFG.notebook_stack_options(ns, one_fn=_one, copy_fn=_copy)
    assert Path(opts["extlib_gapfill_parquet"]).name == "extlib_gapfill_0iso.parquet"
    sp_out_dir = Path(opts["deep_reach_multicond_specialist_dir"])
    assert (sp_out_dir / "monotone_logistic.json").is_file()
    assert (sp_out_dir / "monotone_hgbr.json").is_file()
    assert (sp_out_dir / "specialist.record.json").is_file()


def test_w14_fast_profiles_valid_and_bare_default_untouched() -> None:
    """`w14_fast_armA`, `w14_fast_armB`, `w14_fast_bundle` validate cleanly in local & Kaggle modes."""
    for pname in ("w14_fast_armA", "w14_fast_armB", "w14_fast_bundle"):
        lcfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False, resolve_paths=True)
        kcfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True, resolve_paths=False)
        assert lcfg.w13c1_use_per_candidate_formula is True
        assert lcfg.w13c1_infer_missing_adduct is True
        assert lcfg.w13c1_cond_weight_mode == "mol_top1_pubchem"
        assert lcfg.extlib_gapfill_parquet is not None
        assert lcfg.deep_reach_multicond_specialist_dir is not None
        assert lcfg.deep_reach_bayes_allocator_file is None
        st = kcfg.to_stack_options()
        assert st["extlib_gapfill_parquet"] == "extlib_gapfill_0iso.parquet"
        assert "deep_reach_multicond_specialist_dir" in st
