"""Unit tests for PG-06 (`exp-pg06-reach-v4-funnel-oracle`) waterfall oracle & ROI diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.results import summary_registry as SR
from pipeline.results.pregate_pg06_reach_funnel_oracle import bucket3_smirks_oracle as B3
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C


def test_casmi_lock_enforced() -> None:
    C.ensure_non_casmi("enveda_natural_products")
    C.ensure_non_casmi("timsbench_plant_standards")
    for bad in ("casmi2022_transfer", "casmi2017", "CASMI_test"):
        with pytest.raises((PermissionError, RuntimeError)):
            C.ensure_non_casmi(bad)


def test_morgan4096_stereo_stripped_and_tanimoto_parity() -> None:
    # Enantiomers must map to identical stereo-stripped Morgan-4096 FPs
    s1 = "C[C@H](O)c1ccccc1"
    s2 = "C[C@@H](O)c1ccccc1"
    s3 = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
    s4 = "COc1ccc(CC=C(C)C)cc1O"  # prenylated phenol

    fps = C.smiles_to_morgan4096_packed([s1, s2, s3, s4], n_workers=1)
    assert fps.shape == (4, 512)
    assert fps.dtype == np.uint8
    assert np.array_equal(fps[0], fps[1]), "Stereo-stripped Morgan-4096 must be invariant to chirality"

    # Compare vectorized Tanimoto against RDKit DataStructs.TanimotoSimilarity
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=4096, includeChirality=False, countSimulation=False
    )
    rd_fps = []
    for smi in (s1, s2, s3, s4):
        m = Chem.MolFromSmiles(smi)
        Chem.RemoveStereochemistry(m)
        rd_fps.append(gen.GetFingerprint(m))

    vec = C.tanimoto_vector_numpy(fps[0], fps)
    for j in range(4):
        ref_t = float(DataStructs.TanimotoSimilarity(rd_fps[0], rd_fps[j]))
        assert abs(float(vec[j]) - ref_t) < 1e-6

    # Strict self-exclusion in topk_tanimoto_packed
    idx, sim = C.topk_tanimoto_packed(fps[:1], fps, [[0, 1]], top_k=2)
    assert idx.shape == (1, 2)
    assert 0 not in idx[0].tolist()
    assert 1 not in idx[0].tolist()
    assert sim[0, 0] >= sim[0, 1]


def test_expanded_smirks_compile_and_conserve_formula() -> None:
    assert len(B3.EXPANDED_BIOSYNTHETIC_REACTIONS) >= 20
    for rxn in B3.EXPANDED_BIOSYNTHETIC_REACTIONS:
        assert len(rxn.delta) == len(rules.ELEMENTS)
        cr = AllChem.ReactionFromSmarts(rxn.smirks)
        cr.Initialize()
        assert cr.GetNumReactantTemplates() == 1

    # Spot-check representative reactions from each of the 5 expanded biosynthetic classes
    cases = [
        ("prenyl_phenol_to_chromene", "Oc1ccccc1CC=C(C)C"),
        ("baeyer_villiger_ketone", "CC(=O)c1ccccc1"),
        ("c_hexosylation_arom", "Oc1ccccc1"),
        ("epoxide_to_vicinal_diol", "CC1OC1C"),
        ("o_methylenedioxy_formation", "Oc1ccccc1O"),
        ("oxidative_decarboxylation_alpha_oh", "OC(C(=O)O)c1ccccc1"),
    ]
    by_name = {r.name: r for r in B3.EXPANDED_BIOSYNTHETIC_REACTIONS}
    for rname, psmi in cases:
        rxn = by_name[rname]
        pmol = VNG._prepare_parent_mol(psmi)
        assert pmol is not None
        pc = VNG._mol_neutral_counts(pmol)
        assert pc is not None
        tc = pc + np.asarray(rxn.delta, dtype=np.int64)
        prods = B3.apply_rxn_exact(pmol, rxn, tc, max_products=8)
        assert len(prods) >= 1, f"Expected >=1 valid product for {rname} on {psmi}"


def test_two_hop_oracle_recovery_and_self_exclusion() -> None:
    # Target: 4-methoxyphenol (COc1ccc(O)cc1) from benzene (c1ccccc1) via 2 hops:
    #   hop 1: hydroxylation (+O) -> phenol; hop 2: methoxylation (+CH2O) -> 4-methoxyphenol
    target_smi = "COc1ccc(O)cc1"
    parent_smi = "c1ccccc1"
    tmol = VNG._prepare_parent_mol(target_smi)
    pmol = VNG._prepare_parent_mol(parent_smi)
    assert tmol is not None and pmol is not None
    tc = VNG._mol_neutral_counts(tmol)
    pc = VNG._mol_neutral_counts(pmol)
    assert tc is not None and pc is not None

    target_ik14 = structures.competition_key(target_smi)[:14]
    parent_ik14 = structures.competition_key(parent_smi)[:14]

    # 1. Self-IK14 parent must be strictly skipped -> 0 candidates, 0 hits
    res_self = B3._eval_one_target_worker({
        "molecule_id": "test_self",
        "dataset": "enveda_natural_products",
        "target_counts": tc.tolist(),
        "truth_ik14s": [target_ik14],
        "parents": [{"parent_ik14": target_ik14, "parent_smiles": target_smi, "parent_counts": tc.tolist(), "tanimoto": 1.0}],
    })
    assert res_self["curated_2hop"]["hit_ik14"] is False
    assert res_self["curated_2hop"]["n_unique_ik14"] == 0

    # 2. 2-hop from benzene must recover 4-methoxyphenol (not reachable in 1 hop)
    res_2h = B3._eval_one_target_worker({
        "molecule_id": "test_2hop",
        "dataset": "enveda_natural_products",
        "target_counts": tc.tolist(),
        "truth_ik14s": [target_ik14],
        "parents": [{"parent_ik14": parent_ik14, "parent_smiles": parent_smi, "parent_counts": pc.tolist(), "tanimoto": 0.4}],
    })
    assert res_2h["curated_1hop"]["hit_ik14"] is False
    assert res_2h["curated_2hop"]["hit_ik14"] is True
    assert res_2h["curated_2hop"]["hit_route"]["hops"] == 2


def test_pg06_artifacts_and_summary_valid() -> None:
    res_dir = ROOT / "pipeline/results/pregate_pg06_reach_funnel_oracle"
    required = [
        "bucket1_parent_proximity.json",
        "bucket2_parent_retrieval_rank.json",
        "bucket3_smirks_oracle.json",
        "bucket4_survival_curve.json",
        "roi_report.json",
        "summary.json",
        "README.md",
    ]
    for fn in required:
        p = res_dir / fn
        assert p.is_file(), f"Missing PG-06 output artifact: {p}"
        if fn.endswith(".json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            if fn != "summary.json":
                assert data.get("casmi_files_read") == 0, f"{fn} must record casmi_files_read == 0"

    summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    errs = SR.validate_summary(summary, root=ROOT, check_paths=True)
    assert errs == [], f"summary.json validation errors: {errs}"
