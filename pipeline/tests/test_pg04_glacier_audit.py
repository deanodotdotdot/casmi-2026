"""Unit tests for PG-04 GLACIER v2 fragment-enumerator vs root_token pooling audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "pipeline" / "results" / "pregate_pg04_glacier_audit"
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

import audit_glacier_enum_vs_pool as pg04  # noqa: E402
from pipeline.results import summary_registry  # noqa: E402


def test_has_valid_m2_subformula_pos_and_neg() -> None:
    # Aspirin: C9H8O4 (exact neutral mass 180.042259)
    parent = pg04.parse_formula("C9H8O4")
    # Salicylic acid [C7H6O3 + H]+ = 139.03897
    assert pg04.has_valid_m2_subformula(139.03897, parent, "[M+H]+")
    # Acetyl cation [C2H3O]+ = 43.01784 (C2H2O + H+)
    assert pg04.has_valid_m2_subformula(43.01784, parent, "[M+H]+")
    # Deprotonated salicylate [C7H5O3]- = 137.02442
    assert pg04.has_valid_m2_subformula(137.02442, parent, "[M-H]-")
    # Impossible mass: above precursor
    assert not pg04.has_valid_m2_subformula(250.1000, parent, "[M+H]+")
    # Impossible mass defect for CHO: e.g., 120.5000 Da (half-integer mass impossible for C/H/O)
    assert not pg04.has_valid_m2_subformula(120.5000, parent, "[M+H]+")
    assert not pg04.has_valid_m2_subformula(120.5000, parent, "[M-H]-")


def test_enumerate_component_masses_aspirin() -> None:
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    m_atom_pos, m_bond_pos = pg04._enumerate_component_masses_for_mol(smiles, "[M+H]+", ("H2O", "2H2O"))
    m_atom_neg, m_bond_neg = pg04._enumerate_component_masses_for_mol(smiles, "[M-H]-", ("H2O", "2H2O", "CO2", "CO"))
    assert len(m_atom_pos) > 10 and len(m_bond_pos) > 10
    assert len(m_atom_neg) > 10 and len(m_bond_neg) > 10
    assert np.all(m_atom_pos > 1.0) and np.all(m_bond_pos > 1.0)
    assert np.all(m_atom_neg > 1.0) and np.all(m_bond_neg > 1.0)
    # Salicylic acid loss of ketene (C2H2O) -> C7H7O3+ = 139.03897 should be reachable by bond cut
    assert np.min(np.abs(m_bond_pos - 139.03897)) < 0.005
    # Salicylate anion C7H5O3- = 137.02442 should be reachable in negative mode
    assert np.min(np.abs(m_bond_neg - 137.02442)) < 0.005
    # Decarboxylated anion C6H5O- = 93.03459 should be reachable via CO2 loss in negative mode
    assert np.min(np.abs(m_bond_neg - 93.03459)) < 0.005


def test_cosine_and_matching_helpers() -> None:
    mz = np.array([100.0, 150.0, 200.0, 250.0])
    it = np.array([0.2, 1.0, 0.5, 0.1])
    a = pg04.prep(mz, it, cut=300.0)
    assert a is not None
    cos_self, h_self, sa, sb = pg04.compare(a, a)
    assert cos_self == pytest.approx(1.0, abs=1e-6)
    assert h_self == pytest.approx(1.0, abs=1e-6)
    assert sa == pytest.approx(1.0, abs=1e-6)
    assert sb == pytest.approx(1.0, abs=1e-6)
    assert pg04.matched_mask(a, a).all()


def test_pg04_gate_and_report_artifacts() -> None:
    gate_path = AUDIT_DIR / "glacier_v3_gate.json"
    report_path = AUDIT_DIR / "audit_report.json"
    summary_path = AUDIT_DIR / "summary.json"
    assert gate_path.is_file(), f"missing {gate_path}"
    assert report_path.is_file(), f"missing {report_path}"
    assert summary_path.is_file(), f"missing {summary_path}"

    gate = json.loads(gate_path.read_text())
    assert gate["schema_version"] == "glacier_v3_gate/v1"
    assert gate["experiment"] == "PG-04"
    assert gate["recommendation"] in {
        "PROPOSER_OR_DAG_EXPANSION_PLUS_PART2",
        "PART2_FRAGMENT_SUBGRAPH_ATTENTION_ALONE",
        "PROPOSER_OR_DAG_EXPANSION_ALONE",
        "NO_GO_NEITHER_BOTTLENECK_DOMINANT",
    }
    total_hook_pairs = 0
    for pol in ("pos", "neg"):
        entry = gate["per_polarity"][pol]
        b = entry["specific_intensity_buckets_5mDa"]
        bucket_sum = b["not_proposed"] + b["under_floor"] + b["predicted_also_by_isomer"] + b["predicted_only_by_own"]
        assert bucket_sum == pytest.approx(1.0, abs=0.01)

        dec = entry["not_proposed_absolute_decomposition"]
        dec_sum = (
            dec["subformula_impossible_noise"]
            + dec["proposer_recall_gap_k1_3"]
            + dec["grammar_cap_bond_cut_or_depth"]
            + dec["missing_rearrangement_or_multibond"]
        )
        assert dec_sum == pytest.approx(b["not_proposed"], abs=0.01)

        hk = entry["root_token_collision_hook"]
        assert hk["n_pairs"] >= 100
        total_hook_pairs += hk["n_pairs"]
        for k in ("diff_subgraph_token_in_cos_median", "diff_subgraph_post_decoder_cos_median", "diff_subgraph_hidden_cos_median"):
            assert -1.0 <= float(hk[k]) <= 1.0
    assert total_hook_pairs >= 200

    # Ensure zero CASMI leakage in report
    report_text = report_path.read_text().lower()
    assert "casmi" not in report_text

    # Validate summary.json against experiment_summary/v1
    summary = json.loads(summary_path.read_text())
    errors = summary_registry.validate_summary(summary, root=ROOT, check_paths=True)
    assert errors == [], f"summary.json validation errors: {errors}"
