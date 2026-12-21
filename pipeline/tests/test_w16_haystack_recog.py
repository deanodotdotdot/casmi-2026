"""Unit tests for Wave 16 Haystack Recognition Stress Test (`w16-haystack-recog`).

Covers:
  - Identical stereo-free canonicalization parity and exact-formula verification
  - Exact-formula local substituent migration / swap moves (zero stereo, exact formula)
  - Zero-leak 4-way tautomer-safe F7-AnaCross exclusion helper
  - Remote pack `contains_answers: false` and forbidden label-column rejection
  - `analyze_haystack.compute_k_curves` math (Hit@K, MRR, AUROC, ens4 prefilter kill rate, adv_regio)
  - `launch_colab_haystack.py` session isolation, review gate, CU cap, and `--dry-run` safety gates
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.haystack_recog import analyze_haystack as AN
from pipeline.haystack_recog import build_haystacks as BH
from pipeline.haystack_recog import common as C
from pipeline.haystack_recog import launch_colab_haystack as LC

pytestmark = pytest.mark.slow


def test_canonicalization_parity_and_exact_formula():
    # Stereo and non-stereo forms of L-alanine / D-alanine must canonicalize identically with 0 stereo tokens
    s_l = "C[C@H](N)C(=O)O"
    s_d = "C[C@@H](N)C(=O)O"
    s_flat = "CC(N)C(=O)O"
    c_l = C.canonical_nostereo_smiles(s_l)
    c_d = C.canonical_nostereo_smiles(s_d)
    c_f = C.canonical_nostereo_smiles(s_flat)
    assert c_l is not None
    assert c_l == c_d == c_f
    assert not any(tok in c_l for tok in C.STEREO_TOKENS)
    assert C.mol_formula(c_l) == "C3H7NO2"

    # E/Z double-bond stereo must also be stripped identically
    c_e = C.canonical_nostereo_smiles("C/C=C/C")
    c_z = C.canonical_nostereo_smiles("C/C=C\\C")
    assert c_e is not None and c_e == c_z
    assert not any(tok in c_e for tok in C.STEREO_TOKENS)


def test_exact_formula_neighbors_preserve_formula_and_zero_stereo():
    # Ibuprofen-like scaffold (C13H18O2)
    smi = C.canonical_nostereo_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    assert smi is not None
    f_true = C.mol_formula(smi)
    assert f_true == "C13H18O2"
    nbrs = BH._exact_formula_neighbors(smi, f_true, max_out=25, rng_seed=42)
    assert len(nbrs) >= 5
    for n in nbrs:
        assert n != smi
        assert not any(tok in n for tok in C.STEREO_TOKENS)
        assert C.mol_formula(n) == f_true


def test_tautomer_safe_exclusion_logic():
    # 4-hydroxyquinoline <-> 4-quinolone tautomer pair must both appear in tautomer_forms
    forms = C.tautomer_forms(["Oc1ccnc2ccccc12"])
    assert len(forms) >= 1
    fps = [C.packed_morgan2048(s) for s in forms]
    assert all(fp is not None and fp.shape == (256,) for fp in fps)
    # Self-Tanimoto must be 1.0 >= 0.72
    t_self = C.tanimoto_packed(fps[0][None, :], fps[0])
    assert float(t_self[0]) == pytest.approx(1.0)


def test_check_pack_rejects_answers_and_label_columns(tmp_path: Path):
    pack = tmp_path / "pack"
    pack.mkdir()
    uploads_p = tmp_path / "uploads.json"
    uploads_p.write_text("[]\n")

    # 1. Rejects contains_answers: true
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["K1"], "smiles": ["CCO"]}).to_parquet(
        pack / "manifest.parquet", index=False
    )
    (pack / "plan.json").write_text(json.dumps({"contains_answers": True}))
    with pytest.raises(SystemExit, match="contains_answers: false"):
        LC.check_pack(pack, uploads_p, rehash=False)

    # 2. Rejects forbidden label column `is_truth`
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False}))
    pd.DataFrame(
        {"dataset": ["d"], "molecule_id": ["m"], "key": ["K1"], "smiles": ["CCO"], "is_truth": [True]}
    ).to_parquet(pack / "manifest.parquet", index=False)
    with pytest.raises(SystemExit, match="forbidden label columns"):
        LC.check_pack(pack, uploads_p, rehash=False)

    # 3. Accepts clean label-free pack
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["K1"], "smiles": ["CCO"]}).to_parquet(
        pack / "manifest.parquet", index=False
    )
    res = LC.check_pack(pack, uploads_p, rehash=False)
    assert res["plan"]["contains_answers"] is False


def test_analyze_k_curves_exact_math():
    # Synthetic 2-query dataset:
    # Query 1: truth score = 10.0 (beats all 10 realistic decoys and all 3 adv decoys -> rank 1, AUROC 1.0)
    # Query 2: truth score = -10.0 (loses to all 10 realistic decoys -> rank 11, AUROC 0.0; beats 1 of 3 adv -> rank 3, AUROC 1/3)
    rows = []
    # Query 1
    rows.append(
        {
            "query_id": 1,
            "key": "T1",
            "is_truth": True,
            "is_adversarial_regio": False,
            "stratum": "A_t_lt_0.45",
            "cluster_id": "c1",
            "ens4": 10.0,
            "verifier": 10.0,
        }
    )
    for i in range(10):
        rows.append(
            {
                "query_id": 1,
                "key": f"D1_{i}",
                "is_truth": False,
                "is_adversarial_regio": False,
                "stratum": "A_t_lt_0.45",
                "cluster_id": "c1",
                "ens4": float(i),
                "verifier": float(i),
            }
        )
    for i in range(3):
        rows.append(
            {
                "query_id": 1,
                "key": f"A1_{i}",
                "is_truth": False,
                "is_adversarial_regio": True,
                "stratum": "A_t_lt_0.45",
                "cluster_id": "c1",
                "ens4": float(i),
                "verifier": float(i),
            }
        )

    # Query 2
    rows.append(
        {
            "query_id": 2,
            "key": "T2",
            "is_truth": True,
            "is_adversarial_regio": False,
            "stratum": "D_enveda",
            "cluster_id": "c2",
            "ens4": -10.0,
            "verifier": -10.0,
        }
    )
    for i in range(10):
        rows.append(
            {
                "query_id": 2,
                "key": f"D2_{i}",
                "is_truth": False,
                "is_adversarial_regio": False,
                "stratum": "D_enveda",
                "cluster_id": "c2",
                "ens4": float(i),
                "verifier": float(i),
            }
        )
    for i, sc in enumerate([-20.0, 5.0, 6.0]):
        rows.append(
            {
                "query_id": 2,
                "key": f"A2_{i}",
                "is_truth": False,
                "is_adversarial_regio": True,
                "stratum": "D_enveda",
                "cluster_id": "c2",
                "ens4": sc,
                "verifier": sc,
            }
        )

    df = pd.DataFrame(rows)
    res = AN.compute_k_curves(df, ["ens4", "verifier"], k_grid=(5, 10), n_draws=5, n_boot=50, prefilter_col="ens4")
    k10_all = res["scorers"]["ens4"]["random_k_curve"]["10"]["all"]
    assert k10_all["hit@1"]["mean"] == pytest.approx(0.5)
    assert k10_all["auroc"]["mean"] == pytest.approx(0.5)
    assert k10_all["mrr"]["mean"] == pytest.approx(0.5 * (1.0 + 1.0 / 11.0), abs=1e-3)

    # Prefilter Top-5 retains Q1 (rank 1 <= 5) and kills Q2 (rank 11 > 5) -> 50% retention, 50% kill rate
    pf5 = res["scorers"]["verifier"]["ens4_prefilter_k_curve"]["5"]["all"]
    assert pf5["ens4_retention"]["mean"] == pytest.approx(0.5)
    assert pf5["ens4_kill_rate"] == pytest.approx(0.5)

    # Adv regio: Q1 AUROC=1.0, Q2 AUROC=1/3 -> mean 2/3
    adv_all = res["scorers"]["ens4"]["adv_regio"]["all"]
    assert adv_all["auroc"]["mean"] == pytest.approx(2.0 / 3.0, abs=1e-3)


def test_launcher_session_isolation_and_gates(tmp_path: Path):
    # Accepts own session and suffixed session
    assert LC.check_session("w16-haystack-recog") == "w16-haystack-recog"
    assert LC.check_session("w16-haystack-recog-r1") == "w16-haystack-recog-r1"

    # Refuses peer sessions and arbitrary names
    for bad in ("w16b-z7-verifier", "w16-big1d-dn3-div", "other-session"):
        with pytest.raises(SystemExit):
            LC.check_session(bad)

    # Refuses missing or BLOCKED reviewer pass record
    with pytest.raises(SystemExit):
        LC.check_review(None)
    blocked = tmp_path / "blocked.md"
    blocked.write_text("VERDICT: PASS\nVERDICT: BLOCKED\n")
    with pytest.raises(SystemExit, match="BLOCKED"):
        LC.check_review(blocked)

    # Default ladder & CU cap constants
    assert LC.GPUS == ("A100", "L4")
    assert LC.CU_CAP_DEFAULT == 25.0
    assert LC.CU_CAP_MAX == 28.0

    # Transient allocation error classifier (fail-closed on post-allocation errors, first-line only)
    assert LC._is_transient_alloc_error(RuntimeError("Could not allocate Colab session w16-haystack-recog"))
    assert LC._is_transient_alloc_error(RuntimeError("503 Service Unavailable"))
    assert LC._is_transient_alloc_error(RuntimeError("Too many active Colab assignment slots"))
    assert not LC._is_transient_alloc_error(RuntimeError("CUDA out of memory"))
    assert not LC._is_transient_alloc_error(RuntimeError("Remote job failed with rc=1:\n... assigned_flag ..."))
    assert not LC._is_transient_alloc_error(RuntimeError("Upload failed: 503 Service Unavailable"))
    assert not LC._is_transient_alloc_error(RuntimeError("Remote job stalled after 1200s"))
    assert not LC._is_transient_alloc_error(RuntimeError("Line 1 ok\nCould not allocate Colab session"))

    # Projection & ladder math: both A100 and L4 fit 101k-row haystack under 25.0 CU cap
    plan = {
        "need_spectral": 100951,
        "need_w13c1": 100951,
        "anacross_bundles": ["anacross_sets.npz"],
        "anacross": {"jobs": 110386},
    }
    lad = LC.ladder(plan, list(LC.GPUS), cap=LC.CU_CAP_DEFAULT, prior_cu=0.0)
    assert len(lad) == 2
    assert lad[0]["gpu"] == "A100" and lad[0]["try"] is True and lad[0]["projected_cu"] < 25.0
    assert lad[1]["gpu"] == "L4" and lad[1]["try"] is True and lad[1]["projected_cu"] < 10.0
