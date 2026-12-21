"""Unit & invariant tests for widened FLARE v2 + ens4 Stage-1 pre-filtering (`deep_reach_wide.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.isomer_rank import deep_reach_wide as DRW


def test_wide_stage1_config_validation() -> None:
    cfg = DRW.WideStage1Config()
    cfg.validate()

    with pytest.raises(ValueError):
        DRW.WideStage1Config(vnp1_cap=-1).validate()
    with pytest.raises(ValueError):
        DRW.WideStage1Config(regio_cap=True).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DRW.WideStage1Config(total_cap_per_mol=0).validate()
    with pytest.raises(ValueError):
        DRW.WideStage1Config(min_gen_vnp1_modcos=1.5).validate()
    with pytest.raises(ValueError):
        DRW.WideStage1Config(flare_weight=-0.1).validate()
    with pytest.raises(ValueError):
        DRW.WideStage1Config(ens4_weight=float("nan")).validate()


def test_flare_v2_plus_ens4_recovers_candidate_dropped_by_ens4_only() -> None:
    """Verify FLARE v2 + ens4 promotes a strong-FLARE candidate that ens4-only drops below cap=2."""
    rows = [
        {"key": "K1", "smiles": "S1", "formula_key": 100, "n_routes": 1},
        {"key": "K2", "smiles": "S2", "formula_key": 100, "n_routes": 1},
        {"key": "K_TRUE", "smiles": "S_TRUE", "formula_key": 100, "n_routes": 1},
        {"key": "K4", "smiles": "S4", "formula_key": 100, "n_routes": 1},
    ]
    # ens4 puts K_TRUE at rank 3 (would be dropped at cap=2)
    ens4 = {"S1": 1.20, "S2": 1.10, "S_TRUE": 1.05, "S4": 0.10}
    # FLARE v2 strongly prefers S_TRUE
    flare2 = {"S1": 0.25, "S2": 0.24, "S_TRUE": 0.85, "S4": 0.20}

    cfg_ens_only = DRW.WideStage1Config(regio_cap=2, use_flare_v2=False)
    out_ens = DRW.score_and_select_pool_for_mol(
        rows, source=DRW.SOURCE_REGIO_SWAP, cap=2, ens4_scores=ens4, flare2_scores=flare2, cfg=cfg_ens_only, buffer_extra=0
    )
    assert [r["key"] for r in out_ens] == ["K1", "K2"]

    cfg_flare = DRW.WideStage1Config(regio_cap=2, use_flare_v2=True, flare_weight=0.55, ens4_weight=0.45)
    out_fl = DRW.score_and_select_pool_for_mol(
        rows, source=DRW.SOURCE_REGIO_SWAP, cap=2, ens4_scores=ens4, flare2_scores=flare2, cfg=cfg_flare, buffer_extra=0
    )
    assert out_fl[0]["key"] == "K_TRUE"
    assert len(out_fl) == 2


def test_score_and_select_monotonicity_and_regio_floor() -> None:
    rows = [
        {"key": "A", "smiles": "SA", "formula_key": 1, "n_routes": 1},
        {"key": "B", "smiles": "SB", "formula_key": 1, "n_routes": 1},
        {"key": "C", "smiles": "SC", "formula_key": 1, "n_routes": 1},
    ]
    ens4 = {"SA": 0.5, "SB": 0.0, "SC": -1.0}
    fl2 = {"SA": 0.6, "SB": 0.5, "SC": 0.4}
    cfg = DRW.WideStage1Config(regio_cap=3, min_regio_rk_vs_top=-0.5, use_flare_v2=True)

    # max_known_rk=0.5 -> floor=0.0 -> SC (-1.0) is filtered out for regio_swap
    out_rg = DRW.score_and_select_pool_for_mol(
        rows, source=DRW.SOURCE_REGIO_SWAP, cap=3, ens4_scores=ens4, flare2_scores=fl2, cfg=cfg, max_known_rk=0.5, buffer_extra=0
    )
    assert [r["key"] for r in out_rg] == ["A", "B"]

    # Same floor does NOT filter vnp_1step
    out_v1 = DRW.score_and_select_pool_for_mol(
        rows, source=DRW.SOURCE_VNP_1STEP, cap=3, ens4_scores=ens4, flare2_scores=fl2, cfg=cfg, max_known_rk=0.5, buffer_extra=0
    )
    assert [r["key"] for r in out_v1] == ["A", "B", "C"]
    assert out_v1[0]["stage1_pf_score"] >= out_v1[1]["stage1_pf_score"] >= out_v1[2]["stage1_pf_score"]


def test_merge_three_sources_preserves_multisource_provenance() -> None:
    v1 = {"m1": [{"key": "K_SHARED", "smiles": "CCO", "formula_key": 1, "parent_modcos": 0.72, "parent_n_matched": 5, "n_routes": 2, "stage1_pf_score": 1.1}]}
    v2 = {"m1": [{"key": "K_V2", "smiles": "CCC", "formula_key": 1, "parent_modcos": 0.65, "parent_n_matched": 3, "n_routes": 1, "stage1_pf_score": 0.8}]}
    rg = {"m1": [{"key": "K_SHARED", "smiles": "CCO", "formula_key": 1, "n_routes": 3, "min_seed_rank": 2, "regio_subfamily": "regio_base", "stage1_pf_score": 1.4}]}

    merged = DRW.merge_three_sources(["m1"], v1, v2, rg)["m1"]
    by_k = {r["key"]: r for r in merged}
    assert set(by_k) == {"K_SHARED", "K_V2"}
    sh = by_k["K_SHARED"]
    assert sh["has_vnp1"] is True
    assert sh["has_regio"] is True
    assert sh["has_vnp2"] is False
    assert sh["n_routes"] == 5
    assert sh["parent_modcos"] == pytest.approx(0.72)
    assert sh["stage1_pf_score"] == pytest.approx(1.4)
    assert sh["min_seed_rank"] == 2


def test_deduplicate_against_score_cache() -> None:
    unique_pairs = [
        {"molecule_id": "m1", "key": "K1", "smiles": "CCO"},
        {"molecule_id": "m1", "key": "K2", "smiles": "CCC"},
        {"molecule_id": "m1", "key": "K2", "smiles": "CCC"},  # duplicate in input
        {"molecule_id": "m2", "key": "K3", "smiles": "CCN"},
    ]
    existing = {("m1", "K1"), ("m2", "K999")}
    net_new, n_reused = DRW.deduplicate_against_score_cache(unique_pairs, existing)
    assert n_reused == 1
    assert [(r["molecule_id"], r["key"]) for r in net_new] == [("m1", "K2"), ("m2", "K3")]


def test_gen_paired_fg_swap_preserves_formula_and_murcko_scaffold() -> None:
    # 5,7-dihydroxy-4'-methoxyflavone (acacetin) — classic plant natural product
    smi = "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1"
    prep = RG._prepare_seed(smi)
    assert prep is not None
    mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks = prep
    seed_scaf = DRW._murcko_scaffold_smiles(mol)

    prods = DRW.gen_paired_fg_swap(mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks, cap=12)
    assert len(prods) > 0
    for psmi in prods:
        pmol = Chem.MolFromSmiles(psmi)
        assert pmol is not None
        assert rdMolDescriptors.CalcMolFormula(pmol) == formula_str
        assert DRW._murcko_scaffold_smiles(pmol) == seed_scaf


def test_casmi_lock_refuses_casmi_datasets(tmp_path: Path) -> None:
    cfg = DRW.WideStage1Config()
    for bad_ds in ("casmi_2022_transfer", "casmi_2017"):
        with pytest.raises(PermissionError, match="CASMI"):
            DRW.run_dev04_wide_plan(
                tmp_path / "out",
                cfg,
                datasets=(bad_ds,),
                score_mode="plan",
            )


def test_no_hardcoded_sibling_worktree_paths() -> None:
    src = Path(DRW.__file__).read_text(encoding="utf-8")
    assert "mass-spec-exp-" not in src
