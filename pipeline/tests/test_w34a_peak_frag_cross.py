"""Unit tests for Wave 34A (`PeakFragCross`): physics matcher, invariance, gradients, health, and launch plan."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w34a_peak_frag_cross import build_w34a_train_pack as PACK  # noqa: E402
from pipeline.results.w34a_peak_frag_cross import colab_run_w34a as COLAB  # noqa: E402
from pipeline.results.w34a_peak_frag_cross import eval_peak_frag_cross as EVAL  # noqa: E402
from pipeline.results.w34a_peak_frag_cross import train_peak_frag_cross as TRAIN  # noqa: E402
from pipeline.results.w34a_peak_frag_cross.fragment_match import (  # noqa: E402
    ATOM_MATCH_DIM,
    BOND_MATCH_DIM,
    CSRGraphStore,
    GLOB_MATCH_DIM,
    MAX_PEAKS,
    PA_BIAS_DIM,
    PEAK_MATCH_DIM,
    PeakFragmentMatcher,
    collate_graphs,
    featurize_compact_graph,
    prepare_query_peaks,
)
from pipeline.results.w34a_peak_frag_cross.model_peak_frag_cross import (  # noqa: E402
    PeakFragCross,
    PeakFragCrossConfig,
    compute_health_record,
    load_checkpoint,
    save_checkpoint,
    snapshot_module_weights,
)


def _sample_batch(smiles_list: list[str], *, blank_peaks: bool = False) -> dict[str, torch.Tensor]:
    gs = [featurize_compact_graph(s) for s in smiles_list]
    assert all(g is not None for g in gs)
    b = collate_graphs(gs)
    B = len(gs)
    qmz = np.full((B, MAX_PEAKS), 1e9, dtype=np.float32)
    qin = np.zeros((B, MAX_PEAKS), dtype=np.float32)
    qmk = np.zeros((B, MAX_PEAKS), dtype=np.bool_)
    if not blank_peaks:
        for i, g in enumerate(gs):
            assert g is not None
            # Include real fragment ion masses + neutral losses for realistic matching
            fms = g.frag_mass[: min(8, g.n_frags)] + 1.007276
            ints = np.linspace(0.3, 1.0, len(fms), dtype=np.float32)
            a, c, d = prepare_query_peaks(fms, ints, max_peaks=MAX_PEAKS)
            qmz[i], qin[i], qmk[i] = a, c, d
    b["q_mz"] = torch.from_numpy(qmz)
    b["q_int"] = torch.from_numpy(qin)
    b["q_mask"] = torch.from_numpy(qmk)
    b["adduct_id"] = torch.tensor([i % 11 for i in range(B)], dtype=torch.long)
    b["inst_id"] = torch.tensor([i % 5 for i in range(B)], dtype=torch.long)
    b["ce_kind"] = torch.tensor([i % 3 for i in range(B)], dtype=torch.long)
    b["ce_cont"] = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0] if (i % 3 == 0) else [0.1, 0.3, 0.6, 1.0] for i in range(B)],
        dtype=torch.float32,
    )
    b["prec_mz"] = torch.tensor([float(g.mol_mass) + 1.007276 for g in gs], dtype=torch.float32)
    return b


def test_compact_graph_stereo_bit_exact_and_csr_roundtrip(tmp_path: Path) -> None:
    """Chiral enantiomers and flat SMILES must produce bit-exact graphs and lossless CSR roundtrips."""
    g_r = featurize_compact_graph("O=C(O)[C@@H](N)Cc1ccc(O)cc1")
    g_s = featurize_compact_graph("O=C(O)[C@H](N)Cc1ccc(O)cc1")
    g_f = featurize_compact_graph("O=C(O)C(N)Cc1ccc(O)cc1")
    assert g_r is not None and g_s is not None and g_f is not None
    assert g_r.canonical_smiles == g_s.canonical_smiles == g_f.canonical_smiles
    for attr in ("atom_cat", "atom_cont", "bond_u", "bond_v", "bond_cat", "frag_type", "frag_mask_lo", "frag_mass", "frag_elem"):
        assert np.array_equal(getattr(g_r, attr), getattr(g_s, attr))
        assert np.array_equal(getattr(g_r, attr), getattr(g_f, attr))

    # CSR save/load zero-pickle roundtrip
    st = CSRGraphStore([g_r, None, g_f])
    p = tmp_path / "csr_test.npz"
    st.save_npz(p)
    st2 = CSRGraphStore.load_npz(p)
    assert st2.n_mols == 3
    assert st2.valid.tolist() == [True, False, True]
    col1 = st.collate_indices([0, 2])
    col2 = st2.collate_indices([0, 2])
    for k in col1:
        assert torch.equal(col1[k], col2[k])


def test_matcher_shapes_and_exact_zero_on_empty_spectrum() -> None:
    """PeakFragmentMatcher must return exact shapes and exact 0.0 everywhere on empty query spectra."""
    matcher = PeakFragmentMatcher()
    smis = ["COc1ccc(C=O)cc1O", "O=C(O)c1ccc(O)c(O)c1"]
    b_real = _sample_batch(smis, blank_peaks=False)
    out = matcher(
        mol_mass=b_real["mol_mass"], atom_mask=b_real["atom_mask"], bond_mask=b_real["bond_mask"],
        frag_type=b_real["frag_type"], frag_atom_mask=b_real["frag_atom_mask"],
        frag_cut_b1=b_real["frag_cut_b1"], frag_cut_b2=b_real["frag_cut_b2"],
        frag_mass=b_real["frag_mass"], frag_elem=b_real["frag_elem"], frag_valid=b_real["frag_valid"],
        adduct_id=b_real["adduct_id"], prec_mz=b_real["prec_mz"],
        q_mz=b_real["q_mz"], q_int=b_real["q_int"], q_mask=b_real["q_mask"],
    )
    assert out["atom_match"].shape[-1] == ATOM_MATCH_DIM
    assert out["bond_match"].shape[-1] == BOND_MATCH_DIM
    assert out["peak_match"].shape[-1] == PEAK_MATCH_DIM
    assert out["pa_bias_feat"].shape[-1] == PA_BIAS_DIM
    assert out["glob_match"].shape[-1] == GLOB_MATCH_DIM
    assert float(out["glob_match"][:, 0].max()) > 0.5  # exact 5-ppm fragment ion match!

    b_blk = _sample_batch(smis, blank_peaks=True)
    out_blk = matcher(
        mol_mass=b_blk["mol_mass"], atom_mask=b_blk["atom_mask"], bond_mask=b_blk["bond_mask"],
        frag_type=b_blk["frag_type"], frag_atom_mask=b_blk["frag_atom_mask"],
        frag_cut_b1=b_blk["frag_cut_b1"], frag_cut_b2=b_blk["frag_cut_b2"],
        frag_mass=b_blk["frag_mass"], frag_elem=b_blk["frag_elem"], frag_valid=b_blk["frag_valid"],
        adduct_id=b_blk["adduct_id"], prec_mz=b_blk["prec_mz"],
        q_mz=b_blk["q_mz"], q_int=b_blk["q_int"], q_mask=b_blk["q_mask"],
    )
    for k in ("atom_match", "bond_match", "peak_match", "pa_bias_feat", "glob_match", "has_peaks"):
        assert float(out_blk[k].abs().max()) == 0.0


def test_model_p3_blind_zero_p3_stereo_zero_and_conditioning_gradients(tmp_path: Path) -> None:
    """Verify P3 blind == 0.0, P3 stereo == 0.0, ALL conditioning grads non-zero, weights_only=True, and health."""
    torch.manual_seed(0)
    cfg = PeakFragCrossConfig(d_model=48, n_heads=4, n_gine_layers=2, n_peak_layers=1, n_cross_layers=1)
    model = PeakFragCross(cfg)
    init_snaps = snapshot_module_weights(model)

    # 1. Exact P3 blind == 0.0
    model.eval()
    b_blk = _sample_batch(["COc1ccc(C=O)cc1O", "c1ccc2c(c1)ccc1ccccc12"], blank_peaks=True)
    with torch.no_grad():
        assert float(model(b_blk)["score"].abs().max()) == 0.0

    # 2. Exact P3 stereo == 0.0 (aligned batch positions)
    b_raw = _sample_batch(["C[C@H](O)c1ccc(O)cc1", "O=C(O)[C@@H](N)Cc1ccc(O)cc1"], blank_peaks=False)
    b_str = _sample_batch(["CC(O)c1ccc(O)cc1", "O=C(O)C(N)Cc1ccc(O)cc1"], blank_peaks=False)
    with torch.no_grad():
        diff_st = float((model(b_raw)["score"] - model(b_str)["score"]).abs().max())
    assert diff_st == 0.0

    # 3. Gradient flow to EVERY conditioning embedding (adduct, instrument, ce_kind, unknown/missing, ce_cont)
    smis11 = ["COc1ccc(C=O)cc1O"] * 11
    b_all = _sample_batch(smis11, blank_peaks=False)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    for step in range(4):
        opt.zero_grad()
        sc = model(b_all)["score"]
        target = torch.linspace(-1.0, 1.0, len(smis11))
        loss = torch.nn.functional.mse_loss(sc, target)
        loss.backward()
        if step == 0:
            # Verify EVERY single conditioning embedding token received non-zero gradient!
            for tid in range(11):
                assert float(model.adduct_emb.weight.grad[tid].norm()) > 0.0
            for tid in range(5):
                assert float(model.inst_emb.weight.grad[tid].norm()) > 0.0
            for tid in range(3):
                assert float(model.ce_kind_emb.weight.grad[tid].norm()) > 0.0
            assert float(model.ce_cont_proj[0].weight.grad.norm()) > 0.0
            assert float(model.raw_glob_gate.grad.abs()) > 0.0
            assert float(model.raw_pa_bias_scale.grad.abs()) > 0.0
        opt.step()

    # 4. model_health.py PASS + weights_only=True checkpoint roundtrip
    rec = compute_health_record(model, init_snaps)
    assert MH.check_record(rec) == []

    ckpt_p = tmp_path / "pfc_test.pt"
    save_checkpoint(ckpt_p, model, epoch=1, global_step=4, metrics={"val_mrr16": 0.5})
    model2, meta2 = load_checkpoint(ckpt_p, map_location="cpu")
    assert meta2["epoch"] == 1
    model.eval()
    model2.eval()
    with torch.no_grad():
        assert float((model(b_raw)["score"] - model2(b_raw)["score"]).abs().max()) == 0.0


def test_colab_cu_budget_and_committed_records() -> None:
    """Verify honest timeout-derived CU ceilings stay under caps and committed Phase-1 records are clean."""
    l4_b = COLAB.compute_worst_case_cu(COLAB.L4_TIMEOUTS, 2.73)
    a100_b = COLAB.compute_worst_case_cu(COLAB.A100_TIMEOUTS, 12.0)
    assert l4_b["worst_case_cu"] <= COLAB.L4_MAX_CU_CAP
    assert a100_b["worst_case_cu"] <= COLAB.A100_MAX_CU_CAP

    res_dir = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross"
    for fn in ("pack_manifest.json", "colab_launch_plan.json", "cpu_smoke.record.json", "cpu_smoke_eval.json"):
        p = res_dir / fn
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            if "casmi_files_read" in d:
                assert d["casmi_files_read"] == 0
            if fn == "cpu_smoke.record.json":
                assert MH.check_record(d) == []
            if fn == "cpu_smoke_eval.json":
                assert d["p3_pass"] is True
                assert d["parity_pass"] is True
            if fn == "pack_manifest.json":
                for k, v in d["anti_leakage"].items():
                    if "overlap" in k:
                        assert int(v) == 0


def test_b1_answers_parquet_schema_and_fail_loud() -> None:
    """Opus B1: real `answers.parquet` (`plain_ik14`, `metric_key`) must extract all keys and fail loudly on 0 keys."""
    tbl = pa.table(
        {
            "molecule_id": ["m1", "m2"],
            "plain_ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "metric_key": ["CCCCCCCCCCCCCC-UHFFFAOYSA-N", "BBBBBBBBBBBBBB-UHFFFAOYSA-N"],
        }
    )
    keys = PACK.extract_answer_ik14s_from_table(tbl, source_label="synthetic_answers.parquet")
    assert keys == {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"}

    bad_tbl = pa.table({"unrelated_col": ["foo", "bar"]})
    with pytest.raises(RuntimeError, match="B1 FAIL-CLOSED: extracted 0 answer IK14s"):
        PACK.extract_answer_ik14s_from_table(bad_tbl, source_label="bad_answers.parquet")

    pm_path = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross" / "pack_manifest.json"
    if pm_path.is_file():
        d = json.loads(pm_path.read_text(encoding="utf-8"))
        per_ds = d["anti_leakage"]["per_dataset_ban_counts"]
        for ds in (
            "enveda_natural_products",
            "timsbench_plant_standards",
            "public_natural_products",
            "gnps_timstof_stress",
            "dev04_bundle_answers",
            "metasci_all",
        ):
            assert int(per_ds[ds]) > 0, f"Dataset {ds} ban count must be > 0!"
        assert int(d["anti_leakage"]["dev04_eval_ik14"]) >= 10000
        assert int(d["anti_leakage"]["ext_decoys_overlap_with_dev04_eval"]) == 0
        assert int(d["anti_leakage"]["ext_decoys_recomputed_ik14_overlap"]) == 0
        assert int(d["anti_leakage"]["ext_decoys_recomputed_ik14_overlap_with_dev04_eval"]) == 0
        assert int(d["anti_leakage"]["train_val_recomputed_ik14_overlap"]) == 0
        assert int(d["anti_leakage"]["val_slates_duplicate_stored_or_recomputed_ik14"]) == 0

    # Verify RDKit smiles_ik14 helper directly (tautomer/enantiomer check)
    v_ok, v_chg, v_siks = PACK._check_formal_charge_and_ik14_chunk(["COc1ccc(C=O)cc1O", "C[N+](C)(C)CC(=O)[O-]", "not_a_smiles"])
    assert v_ok.tolist() == [True, True, False]
    assert v_chg.tolist() == [False, True, False]
    assert len(v_siks[0]) == 14 and len(v_siks[1]) == 14 and v_siks[2] == ""

    # When built pack is present, verify `smiles_ik14` exists, is unique, and excludes known Public NP answers
    ext_p = ROOT / "build" / "w34a_peak_frag_cross" / "pack" / "ext_decoys.parquet"
    if ext_p.is_file():
        edf = pd.read_parquet(ext_p, columns=["ik14", "smiles_ik14"])
        assert len(edf) == edf["ik14"].nunique()
        assert len(edf) == edf["smiles_ik14"].nunique()
        assert not (set(edf["smiles_ik14"]) & {"PGIOBGCIEGZHJH", "VYEBKSHVYPDMQQ"})


def test_b2_distribution_balance_and_same_precursor_shuffled_control() -> None:
    """Opus B2: bio/charge distribution matched per slate AND same-precursor shuffled-spectrum control deranges."""
    # Synthetic exact same-formula derangement test
    val_spec_ids = np.array([10, 20, 30, 40], dtype=np.int32)
    val_fks = np.array([111, 111, 222, 222], dtype=np.uint64)
    val_cand_ids = np.array([[1, 5, 6], [2, 5, 6], [3, 7, 8], [4, 7, 8]], dtype=np.int32)
    spec_npz = {
        "prec_mz": np.full(50, 300.1234, dtype=np.float32),
        "adduct": np.zeros(50, dtype=np.int8),
    }
    shuf_specs, ok, stats = TRAIN.build_same_precursor_shuffled_specs(val_spec_ids, val_fks, val_cand_ids, spec_npz, seed=42)
    assert ok.all()
    assert stats["n_exact_fk"] == 4
    # Must be strict derangement within each exact formula group (10<->20, 30<->40)
    assert shuf_specs.tolist() == [20, 10, 40, 30]

    pm_path = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross" / "pack_manifest.json"
    if pm_path.is_file():
        d = json.loads(pm_path.read_text(encoding="utf-8"))
        b2 = d["distribution_balance_b2"]
        assert float(b2["ext_decoy_bio_coconut_pct"]) == 100.0
        assert abs(float(b2["val_slate_pos_bio_coconut_pct"]) - float(b2["val_slate_ext_decoy_bio_coconut_pct"])) <= 1.0
        assert abs(float(b2["val_slate_pos_formal_charge_pct"]) - float(b2["val_slate_ext_decoy_formal_charge_pct"])) <= 0.1
        assert b2["bio_and_charge_matching_enforced_per_slate"] is True
        assert b2["exact_same_formula_only_no_mass_fallback"] is True


def test_b3_tie_safe_mrr_bit_exact_stereo_and_honest_cu_plan() -> None:
    """Opus B3 & Cleanups #2/#3/#5: pessimistic tie-safe MRR, bit-exact CPU stereo, fail-closed health & CU overheads."""
    # All-equal tied scores MUST get pessimistic rank 1/16 (0.0625), NEVER answer-favorable 1.0!
    tied_df = pd.DataFrame(
        {
            "molecule_id": ["m0"] * 16,
            "is_answer": [True] + [False] * 15,
            "score": [0.0] * 16,
        }
    )
    res_tied = EVAL.compute_mrr25_by_group(tied_df, "score")
    assert res_tied["mrr25"] == round(1.0 / 16.0, 5)
    assert res_tied["r1"] == 0.0

    # Committed CPU smoke eval must verify B3 bit-exact stereo + shuffled-spectrum control + fail-closed health
    ev_p = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross" / "cpu_smoke_eval.json"
    if ev_p.is_file():
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
        assert ev["p3_stereo_graph_bit_exact"] is True
        assert ev["p3_stereo_matcher_bit_exact"] is True
        assert ev["p3_stereo_max_abs_diff"] == 0.0
        assert ev["p3_blind_max_abs"] == 0.0
        assert ev["model_health_pass"] is True
        assert ev["shuffled_spectrum_control"]["passed"] is True

    # Committed launch plan must include setup/upload/unpack overheads and fail-closed Phase-0 gates
    plan_p = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross" / "colab_launch_plan.json"
    if plan_p.is_file():
        pl = json.loads(plan_p.read_text(encoding="utf-8"))
        assert pl["phase0_kill_gate"]["require_model_health_pass_fail_closed"] is True
        assert float(pl["phase0_kill_gate"]["max_val_shuf_mrr16"]) == 0.3
        for gpu in ("L4", "A100"):
            b = pl["cu_budget"][gpu]
            assert b["setup_overhead_s"] >= 300
            assert b["upload_overhead_s"] >= 120
            assert b["unpack_overhead_s"] >= 120
            assert b["worst_case_cu"] <= b["approved_cap_cu"]

