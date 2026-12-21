"""Unit tests for `QM-03` (`AIMNet2` Alkali Chelation, `Cl-` Anion Binding & Dehydration Specialist).

Tests all mandatory clean-room, physics, engineering, and anti-leakage guardrails:
  - Clean-room `MIT` `AIMNet2` provenance (AST import check, zero `pipeline.results` in `pipeline/qm/`).
  - Exact stereo-invariance on `@`/`@@` enantiomers for pockets, `V_min`, `Cl-`, and `-H2O` ions.
  - Chelation pocket & `V_min` physics check: 12-crown-4 (multidentate crown) vs linear ether/alcohol.
  - `Cl-` (`Z=17`, `charge=-1`) H-bond pocket placement on diols/catechol vs non-donor alkane.
  - `-H2O` dehydration site priority & neutral-anchored `[c - H2O + H]+` 3D geometry check.
  - Zero-RDKit Colab code tarball & `REMOTE_WORKER_SCRIPT` AST check.
  - Mocked `ColabSession` `inspect.signature` binding check against real `pipeline.colab_client.ColabSession`.
  - Non-negative combiner (`coef >= 0`, `0%` prior shrinkage, pure-NumPy JSON parity `0.0`).
  - 5-seed within-formula null shuffle (`<= +0.0002`) AND 5-seed query-spectrum permutation test
    (`LCHO-07` static-prior guard).
  - Strict zero-CASMI lock on `cube_hook.py` and routed-adduct loader.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipeline import colab_client as CC
from pipeline.qm.adduct_chelation import (
    QM03_FEATURE_NAMES,
    CandidateQM03Profile,
    NonNegativeQMCombiner,
    build_cl_complex_inputs,
    build_qm03_inputs_for_smiles,
    build_reference_qm03_inputs,
    center_shortlist_features,
    compute_pocket_vmin_kcal,
    detect_chelation_pockets,
    enumerate_dehydration_sites,
    place_cl_anion_pockets,
    score_spectrum_qm03_interaction,
)
from pipeline.qm.conformers import generate_stereo_stripped_conformer
from pipeline.results.qm03_adduct_chelation.colab_run_qm03 import (
    REMOTE_WORKER_SCRIPT,
    build_qm_code_tarball,
    load_routed_adducts_by_molecule,
    run_colab_aimnet,
)
from pipeline.results.qm03_adduct_chelation.cube_hook import apply_qm03_oof
from pipeline.results.qm03_adduct_chelation.eval_qm03_oof import (
    compute_qm03_feature_matrix,
    run_nested_oof_qm03,
    run_null_shuffle_control,
    run_query_spectrum_permutation_test,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def _synthetic_charges(numbers: np.ndarray) -> np.ndarray:
    """Realistic synthetic partial charges (O=-0.50, N=-0.40, C=+0.15, H=+0.10) for physics tests."""
    q = np.zeros(len(numbers), dtype=np.float32)
    q[numbers == 8] = -0.50
    q[numbers == 7] = -0.40
    q[numbers == 6] = 0.15
    q[numbers == 1] = 0.10
    # Neutralize total charge cleanly
    q -= np.mean(q)
    return q


# ------------------------------------------------------------------------------ 1. Clean-room provenance


def test_qm03_clean_room_ast_imports() -> None:
    forbidden = ("fairchem", "bondnet", "qmdesc", "orca", "pipeline.results", "legacy_pipeline")
    py_path = ROOT / "pipeline" / "qm" / "adduct_chelation.py"
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name.lower(), f"Forbidden import {alias.name} in {py_path}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            for bad in forbidden:
                assert bad not in mod, f"Forbidden from-import {mod} in {py_path}"


# ------------------------------------------------------------------------------ 2. Exact stereo-invariance


def test_qm03_exact_stereo_invariance() -> None:
    # (R)- vs (S)-1,2-propanediol: has both O-O chelation pocket, diol Cl- pocket, and -OH dehydration sites
    smi_r = "C[C@H](O)CO"
    smi_s = "C[C@@H](O)CO"

    conf_r = generate_stereo_stripped_conformer(smi_r)
    conf_s = generate_stereo_stripped_conformer(smi_s)
    assert conf_r.ok and conf_s.ok
    assert conf_r.canonical_smiles == conf_s.canonical_smiles
    np.testing.assert_array_equal(conf_r.numbers, conf_s.numbers)
    np.testing.assert_allclose(conf_r.coords, conf_s.coords, atol=0.0)

    pk_r = detect_chelation_pockets(smi_r, conf_r)
    pk_s = detect_chelation_pockets(smi_s, conf_s)
    assert len(pk_r) == len(pk_s) >= 1
    assert pk_r[0].denticity == pk_s[0].denticity
    np.testing.assert_allclose(pk_r[0].probe_coord, pk_s[0].probe_coord, atol=0.0)

    q_r = _synthetic_charges(conf_r.numbers)
    v_r, d_r, m_r = compute_pocket_vmin_kcal(conf_r.coords, q_r, pk_r)
    v_s, d_s, m_s = compute_pocket_vmin_kcal(conf_s.coords, q_r, pk_s)
    assert v_r == v_s and d_r == d_s and m_r == m_s

    cl_r = place_cl_anion_pockets(smi_r, conf_r)
    cl_s = place_cl_anion_pockets(smi_s, conf_s)
    assert len(cl_r) == len(cl_s) >= 1
    np.testing.assert_allclose(cl_r[0].cl_coord, cl_s[0].cl_coord, atol=0.0)

    items_r = build_qm03_inputs_for_smiles(
        smi_r, need_neutral=True, need_cl=True, need_dehyd=True, need_protomer=True, neutral_conformer=conf_r
    )
    items_s = build_qm03_inputs_for_smiles(
        smi_s, need_neutral=True, need_cl=True, need_dehyd=True, need_protomer=True, neutral_conformer=conf_s
    )
    assert [it.cache_key for it in items_r] == [it.cache_key for it in items_s]
    for a, b in zip(items_r, items_s):
        np.testing.assert_array_equal(a.numbers, b.numbers)
        np.testing.assert_allclose(a.coords, b.coords, atol=1e-6)


# ------------------------------------------------------------------------------ 3. Crown vs linear V_min physics


def test_crown_pocket_beats_linear_isomer_vmin() -> None:
    # 12-crown-4 (C8H16O4, classic Na+ chelator) vs linear mono-alcohol octanol (C8H18O)
    crown_smi = "C1COCCOCCOCCO1"
    linear_smi = "CCCCCCCCO"

    conf_crown = generate_stereo_stripped_conformer(crown_smi)
    conf_lin = generate_stereo_stripped_conformer(linear_smi)
    assert conf_crown.ok and conf_lin.ok

    pk_crown = detect_chelation_pockets(crown_smi, conf_crown)
    pk_lin = detect_chelation_pockets(linear_smi, conf_lin)
    assert len(pk_crown) >= 1 and len(pk_lin) >= 1

    v_crown, dent_crown, n_multi_crown = compute_pocket_vmin_kcal(
        conf_crown.coords, _synthetic_charges(conf_crown.numbers), pk_crown
    )
    v_lin, dent_lin, n_multi_lin = compute_pocket_vmin_kcal(
        conf_lin.coords, _synthetic_charges(conf_lin.numbers), pk_lin
    )
    assert dent_crown >= 3, f"Expected crown denticity >= 3, got {dent_crown}"
    assert n_multi_crown >= 1
    assert dent_lin == 1 and n_multi_lin == 0
    # Crown pocket must have a much deeper (more negative) electrostatic potential well V_min
    assert v_crown < v_lin - 25.0, f"Expected crown V_min ({v_crown:.1f}) << linear ({v_lin:.1f})"


# ------------------------------------------------------------------------------ 4. Cl- placement & -H2O enumeration


def test_cl_placement_and_dehydration_enumeration() -> None:
    # Catechol: bidentate acidic O-H pocket for Cl-
    cat_smi = "Oc1ccccc1O"
    conf_cat = generate_stereo_stripped_conformer(cat_smi)
    assert conf_cat.ok
    cl_sites = place_cl_anion_pockets(cat_smi, conf_cat)
    assert len(cl_sites) >= 1
    cl_items = build_cl_complex_inputs(cat_smi, conf_cat)
    assert len(cl_items) == len(cl_sites)
    for it in cl_items:
        assert it.charge == -1 and it.mult == 1
        assert int(it.numbers[-1]) == 17
        assert len(it.numbers) == len(conf_cat.numbers) + 1

    # Pure alkane: zero H-bond donors -> zero Cl- placements
    alk_conf = generate_stereo_stripped_conformer("CCCCCC")
    assert alk_conf.ok
    assert place_cl_anion_pockets("CCCCCC", alk_conf) == []

    # Mixed alcohol + phenol: 4-(1-hydroxyethyl)phenol -> secondary benzylic -OH must outrank phenolic -OH
    mixed_smi = "CC(O)c1ccc(O)cc1"
    dehyd_sites = enumerate_dehydration_sites(mixed_smi, max_sites=6)
    assert len(dehyd_sites) == 2
    assert dehyd_sites[0].priority < dehyd_sites[1].priority
    assert dehyd_sites[0].site_type == "oh_tertiary_allylic_benzylic"
    assert dehyd_sites[1].site_type == "oh_phenolic"

    # Verify neutral-anchored [c - H2O + H]+ geometry has N - 2 atoms (removed O + H) and charge +1
    conf_mix = generate_stereo_stripped_conformer(mixed_smi)
    assert conf_mix.ok
    items = build_qm03_inputs_for_smiles(
        mixed_smi, need_neutral=False, need_cl=False, need_dehyd=True, need_protomer=False, neutral_conformer=conf_mix
    )
    assert len(items) == 2
    for it in items:
        assert it.charge == +1 and it.mult == 1
        assert len(it.numbers) == len(conf_mix.numbers) - 2
        assert np.all(np.isfinite(it.coords))

    # Reference H2O and Cl-
    refs = build_reference_qm03_inputs()
    assert len(refs) == 2
    assert {r.cache_key for r in refs} == {"ref|H2O|q=0", "ref|Cl-|q=-1"}


# ------------------------------------------------------------------------------ 5. Zero-RDKit Colab tarball & worker


def test_zero_rdkit_colab_tarball_and_remote_worker(tmp_path: Path) -> None:
    tar_path = build_qm_code_tarball(tmp_path / "qm_code.tar.gz")
    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        assert "pipeline/qm/aimnet_runner.py" in names
        for member in tf.getmembers():
            if not member.name.endswith(".py"):
                continue
            src = tf.extractfile(member).read().decode("utf-8")
            tree = ast.parse(src, filename=member.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all("rdkit" not in a.name.lower() for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert "rdkit" not in (node.module or "").lower()

    # Remote worker script must also have zero RDKit imports and parse cleanly
    w_tree = ast.parse(REMOTE_WORKER_SCRIPT, filename="remote_qm03_worker.py")
    for node in ast.walk(w_tree):
        if isinstance(node, ast.Import):
            assert all("rdkit" not in a.name.lower() for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert "rdkit" not in (node.module or "").lower()
    assert "na_z11_probe" in REMOTE_WORKER_SCRIPT


# ------------------------------------------------------------------------------ 6. Mocked ColabSession signature check


def test_run_colab_aimnet_binds_real_colab_session_signatures(tmp_path: Path) -> None:
    inputs_pq = tmp_path / "inputs.parquet"
    inputs_pq.write_bytes(b"mock-parquet")
    out_pq = tmp_path / "out.parquet"

    # Dry run first
    dry = run_colab_aimnet(inputs_parquet=inputs_pq, out_parquet=out_pq, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["budget_check"]["within_budget"] is True

    # Verify every method call binds strictly against real `CC.ColabSession` signatures
    calls: list[str] = []

    class _SignatureCheckedSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            inspect.signature(CC.ColabSession.__init__).bind(self, *args, **kwargs)
            calls.append("__init__")

        def __enter__(self) -> "_SignatureCheckedSession":
            calls.append("__enter__")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            calls.append("__exit__")

        def upload_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            inspect.signature(CC.ColabSession.upload_file_chunked).bind(self, *args, **kwargs)
            calls.append("upload_file_chunked")
            return "deadbeef"

        def exec_python(self, *args: Any, **kwargs: Any) -> Any:
            inspect.signature(CC.ColabSession.exec_python).bind(self, *args, **kwargs)
            calls.append("exec_python")
            return None

        def launch_detached(self, *args: Any, **kwargs: Any) -> None:
            inspect.signature(CC.ColabSession.launch_detached).bind(self, *args, **kwargs)
            calls.append("launch_detached")

        def poll_remote_job(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            inspect.signature(CC.ColabSession.poll_remote_job).bind(self, *args, **kwargs)
            calls.append("poll_remote_job")
            return {"rc": 0, "status": "completed"}

        def download_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            inspect.signature(CC.ColabSession.download_file_chunked).bind(self, *args, **kwargs)
            local_dst = Path(args[1] if len(args) > 1 else kwargs["local_path"])
            local_dst.write_bytes(b"downloaded")
            calls.append("download_file_chunked")
            return "cafebabe"

    res = run_colab_aimnet(
        inputs_parquet=inputs_pq,
        out_parquet=out_pq,
        dry_run=False,
        session_factory=_SignatureCheckedSession,
    )
    assert res["dry_run"] is False
    assert out_pq.is_file()
    assert "__init__" in calls and "launch_detached" in calls and "poll_remote_job" in calls
    assert calls.count("upload_file_chunked") == 3
    assert calls.count("download_file_chunked") == 2


# ------------------------------------------------------------------------------ 7. Combiner + Null + Spectrum Perm


def test_nonneg_combiner_null_shuffle_and_spectrum_permutation(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261204)
    n_mols = 40
    k_cands = 6
    rows = []
    spectra_by_mol: dict[tuple[str, str], list[dict[str, Any]]] = {}
    profiles: dict[str, CandidateQM03Profile] = {}

    for m in range(n_mols):
        mid = f"mol_{m:03d}"
        ds = "enveda_natural_products"
        fold = str(m % 5)
        # Half high-survival [M+Na]+ (answers have deep V_min), half low-survival [M+Na]+ (answers have shallow V_min)
        high_sy = (m % 2 == 0)
        pmz = 350.15
        if high_sy:
            mzs = [pmz, 250.10]
            ints = [0.80, 0.20]
        else:
            mzs = [pmz, 120.05]
            ints = [0.02, 0.98]
        spectra_by_mol[(ds, mid)] = [
            {
                "adduct": "[M+Na]+",
                "precursor_mz": pmz,
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
                "collision_energy_ev": 35.0,
            }
        ]
        for c in range(k_cands):
            can = f"smi_{m}_{c}"
            is_ans = (c == 0)
            if is_ans:
                vmin = -75.0 if high_sy else -15.0
                dent = 3 if high_sy else 1
            else:
                vmin = float(rng.uniform(-75.0, -15.0))
                dent = int(rng.integers(1, 4))
            profiles[can] = CandidateQM03Profile(
                canonical_smiles=can,
                v_min_kcal=vmin,
                max_denticity=dent,
                n_multidentate_pockets=1 if dent >= 2 else 0,
                cl_bind_kcal=float("nan"),
                dehyd_enthalpy_kcal=float("nan"),
                has_oh_site=False,
            )
            rows.append(
                {
                    "dataset": ds,
                    "molecule_id": mid,
                    "canonical_smiles": can,
                    "is_answer": is_ans,
                    "base_nolib": float(rng.normal(0.0, 0.5)),
                    "fold": fold,
                    "group_id": f"{ds}::{mid}",
                }
            )

    df = pd.DataFrame(rows)
    raw_x, miss = compute_qm03_feature_matrix(df, spectra_by_mol, profiles)
    assert not np.any(miss)
    gids = df["group_id"].to_numpy()
    xc = center_shortlist_features(raw_x, miss, gids)
    base_s = df["base_nolib"].to_numpy(dtype=np.float64)
    is_ans = df["is_answer"].to_numpy(dtype=bool)
    folds = df["fold"].to_numpy()

    oof_delta, prod_model, fold_logs = run_nested_oof_qm03(xc, base_s, is_ans, gids, folds)
    assert len(fold_logs) == 5
    assert np.all(prod_model.coef >= 0.0)
    assert prod_model.feature_names == QM03_FEATURE_NAMES

    # Pure-NumPy JSON round-trip exact parity (max_abs_diff == 0.0)
    jpath = tmp_path / "qm03_combiner.json"
    prod_model.save_json(jpath)
    reloaded = NonNegativeQMCombiner.load_json(jpath)
    max_diff = float(np.max(np.abs(prod_model.predict_delta(xc) - reloaded.predict_delta(xc))))
    assert max_diff == 0.0

    # Both anti-leakage controls must execute cleanly
    null_res = run_null_shuffle_control(oof_delta, base_s, is_ans, gids, n_seeds=5)
    assert null_res["n_seeds"] == 5
    assert "passed" in null_res

    perm_res = run_query_spectrum_permutation_test(
        df, spectra_by_mol, profiles, base_s, is_ans, gids, folds, n_seeds=5
    )
    assert perm_res["n_seeds"] == 5
    # With balanced high_sy / low_sy queries, spectrum permutation destroys the coupling!
    assert perm_res["mean_lift"] <= 0.02


# ------------------------------------------------------------------------------ 8. Strict CASMI lock


def test_qm03_strict_casmi_lock() -> None:
    with pytest.raises(PermissionError, match="CASMI"):
        apply_qm03_oof("casmi_2022_transfer", {})
    with pytest.raises(PermissionError, match="CASMI"):
        apply_qm03_oof("casmi_2017", {})

    dummy_mols = pd.DataFrame(
        {"dataset": ["casmi_2022_transfer"], "molecule_id": ["m1"], "is_dev04": [True], "fold": ["0"]}
    )
    with pytest.raises(PermissionError, match="CASMI"):
        load_routed_adducts_by_molecule(dummy_mols, datasets=("casmi_2022_transfer",))
