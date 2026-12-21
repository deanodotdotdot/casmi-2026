"""Unit tests for `QM-01` (`AIMNet2` Mobile-Proton & Deprotonation-Site Boltzmann Specialist).

Tests all mandatory clean-room & scientific guardrails:
  - Clean-room `MIT` `AIMNet2` provenance (no `UMA`, `fairchem`, `bondnet`, `ORCA`, `qmdesc`,
    no `pipeline.results` imports in `pipeline/qm/`).
  - Exact stereo-invariance on `@`/`@@` enantiomers & epimers.
  - Strict `3.0 s` conformer timeout guard + neutral `0.0` shortlist-mean imputation + `qm_missing`.
  - Reusable conformer & `AIMNet2` cache parquet round-trip.
  - Protomer (`+1`) & deprotomer (`-1`) chemistry on flavones, salicylates, and alkaloids.
  - CE-scaled Boltzmann occupancies (`k_B T_eff in [1.5, 6.0]`) & proton-lock gap `dE_gap`.
  - Batched `AIMNet2` runner & 5-mol smoke-check parity with deterministic mock calculator.
  - Explicit `(Observed MS2 Spectrum Peaks x Candidate QM)` coupling (`0%` static prior).
  - Strictly non-negative (`coef >= 0`) CLL combiner + exact pure-NumPy JSON parity (`0` `.joblib`).
  - Both 5-seed shuffled-score null control and 5-seed query-spectrum permutation test.
  - Strict zero-CASMI lock on shortlist extraction and `cube_hook.py`.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
import torch

from pipeline.qm import EV_TO_KCAL_MOL
from pipeline.qm.aimnet_runner import (
    QMInputItem,
    evaluate_aimnet_batch,
    load_aimnet_cache,
    run_aimnet_smoke_check,
    save_aimnet_cache,
    validate_aimnet_model_name,
)
from pipeline.qm.conformers import (
    assert_no_casmi_datasets,
    extract_dev04_top25_smiles,
    generate_conformers_batch,
    generate_stereo_stripped_conformer,
    load_conformer_cache,
    save_conformer_cache,
    strip_stereo_smiles,
)
from pipeline.qm.mobile_proton import (
    QM01_FEATURE_NAMES,
    NonNegativeQMCombiner,
    build_candidate_cleavage_graph,
    build_qm01_inputs_for_smiles,
    center_shortlist_features,
    compute_boltzmann_occupancies,
    effective_kbt_kcal,
    enumerate_deprotonation_sites,
    enumerate_protonation_sites,
    score_spectrum_qm_interaction,
)
from pipeline.results.qm01_mobile_proton.colab_run_qm01 import run_colab_aimnet
from pipeline.results.qm01_mobile_proton.cube_hook import apply_qm01_oof
from pipeline.results.qm01_mobile_proton.eval_qm01_oof import (
    run_null_shuffle_control,
    run_query_spectrum_permutation_test,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def _mock_aimnet_calculator(data: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Deterministic mock `AIMNet2` calculator supporting Mode 1 (`mol_idx`) and Mode 0 dense."""
    coords = data["coord"]
    nums = data["numbers"]
    chg = data["charge"]

    def _atom_charges(z_t: torch.Tensor) -> torch.Tensor:
        en = torch.zeros_like(z_t, dtype=torch.float32)
        en = torch.where(z_t == 8, torch.full_like(en, -0.45), en)
        en = torch.where(z_t == 7, torch.full_like(en, -0.35), en)
        en = torch.where(z_t == 16, torch.full_like(en, -0.15), en)
        en = torch.where(z_t == 6, torch.full_like(en, 0.10), en)
        en = torch.where(z_t == 1, torch.full_like(en, 0.20), en)
        return en

    if "mol_idx" in data:
        mol_idx = data["mol_idx"].to(torch.long)
        bsz = int(chg.reshape(-1).shape[0])
        r_norm = torch.sqrt((coords * coords).sum(dim=-1) + 1e-6)
        per_atom = -0.5 * nums.to(torch.float32) - 0.01 * r_norm
        e_ev = torch.zeros((bsz,), dtype=torch.float32)
        e_ev.scatter_add_(0, mol_idx, per_atom)
        e_ev = e_ev + 0.15 * chg.reshape(-1).to(torch.float32)
        return {"energy": e_ev, "charges": _atom_charges(nums)}

    if coords.ndim == 2:
        coords = coords.unsqueeze(0)
        nums = nums.unsqueeze(0)
    if chg.ndim == 0:
        chg = chg.unsqueeze(0)

    r_norm = torch.sqrt((coords * coords).sum(dim=-1) + 1e-6)
    e_ev = -0.5 * nums.to(torch.float32).sum(dim=1) - 0.01 * r_norm.sum(dim=1) + 0.15 * chg.to(torch.float32)
    return {"energy": e_ev, "charges": _atom_charges(nums)}


# ------------------------------------------------------------------------------ 1. Clean-room provenance


def test_clean_room_aimnet_allowlist_and_ast_imports() -> None:
    assert validate_aimnet_model_name("aimnet2") == "aimnet2"
    assert validate_aimnet_model_name("aimnet2_2025") == "aimnet2_2025"
    assert validate_aimnet_model_name("aimnet2-nse") == "aimnet2-nse"
    for bad in ("uma", "fairchem", "bondnet", "orca", "qmdesc", "aimnet2_custom"):
        with pytest.raises(ValueError):
            validate_aimnet_model_name(bad)

    forbidden = ("fairchem", "bondnet", "qmdesc", "orca", "pipeline.results", "legacy_pipeline")
    for py_path in sorted((ROOT / "pipeline" / "qm").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{py_path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{py_path} imports forbidden {node.module}"


# ------------------------------------------------------------------------------ 2. Stereo-invariance firewall


@pytest.mark.parametrize(
    ("smi_a", "smi_b"),
    [
        ("N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"),  # L- vs D-alanine
        ("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),  # (R)/(S) ibuprofen
        (
            "O[C@@H]1Cc2c(O)cc(O)cc2O[C@@H]1c1ccc(O)c(O)c1",
            "O[C@H]1Cc2c(O)cc(O)cc2O[C@@H]1c1ccc(O)c(O)c1",
        ),  # catechin vs epicatechin epimers
    ],
)
def test_exact_stereo_invariance(smi_a: str, smi_b: str) -> None:
    assert strip_stereo_smiles(smi_a) == strip_stereo_smiles(smi_b)
    ca = generate_stereo_stripped_conformer(smi_a)
    cb = generate_stereo_stripped_conformer(smi_b)
    assert ca.ok and cb.ok
    assert ca.canonical_smiles == cb.canonical_smiles
    assert np.array_equal(ca.numbers, cb.numbers)
    assert np.array_equal(ca.coords, cb.coords)
    assert ca.mmff_energy == cb.mmff_energy
    assert enumerate_protonation_sites(smi_a) == enumerate_protonation_sites(smi_b)
    assert enumerate_deprotonation_sites(smi_a) == enumerate_deprotonation_sites(smi_b)


# ------------------------------------------------------------------------------ 3. Timeout & missing mask


def test_conformer_timeout_and_missing_imputation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Immediate timeout guard (timeout_s <= 0) returns timed_out=True without raising
    res = generate_stereo_stripped_conformer("O=c1cc(-c2ccccc2)oc2ccccc12", timeout_s=0.0)
    assert not res.ok
    assert res.timed_out

    # Simulate a slow embedder exceeding a short timeout via SIGALRM
    import time as _time
    import pipeline.qm.conformers as conf_mod

    def _slow_embed(*args: Any, **kwargs: Any):
        _time.sleep(0.5)
        raise RuntimeError("should have timed out")

    monkeypatch.setattr(conf_mod, "_embed_and_minimize_mol", _slow_embed)
    res2 = generate_stereo_stripped_conformer("CCO", timeout_s=0.05)
    assert not res2.ok
    assert res2.timed_out

    # Shortlist-mean imputation + centering sets missing rows to exact 0.0
    raw = np.array(
        [
            [1.0, 2.0],
            [3.0, 6.0],
            [999.0, -999.0],  # missing -> must become 0.0
        ],
        dtype=np.float64,
    )
    missing = np.array([False, False, True])
    gids = np.array(["q1", "q1", "q1"])
    centered = center_shortlist_features(raw, missing, gids)
    assert np.allclose(centered[0], [-1.0, -2.0])
    assert np.allclose(centered[1], [1.0, 2.0])
    assert np.allclose(centered[2], [0.0, 0.0])


# ------------------------------------------------------------------------------ 4. Cache round-trip


def test_conformer_and_aimnet_cache_roundtrip(tmp_path: Path) -> None:
    smiles = ["CCO", "c1ccccc1O", "O=C(O)c1ccccc1O"]
    confs = generate_conformers_batch(smiles, n_workers=1)
    assert len(confs) == 3 and all(c.ok for c in confs)

    conf_pq = tmp_path / "conformers.parquet"
    conf_meta = tmp_path / "conformers.meta.json"
    save_conformer_cache(confs, conf_pq, meta_json=conf_meta, scope="unit_test")
    loaded_confs = load_conformer_cache(conf_pq)
    assert len(loaded_confs) == 3
    for c in confs:
        lc = loaded_confs[c.canonical_smiles]
        assert lc.ok
        assert np.array_equal(c.numbers, lc.numbers)
        assert np.allclose(c.coords, lc.coords)

    items = [
        QMInputItem(
            cache_key=f"{c.canonical_smiles}|q=0|s=-1",
            canonical_smiles=c.canonical_smiles,
            site_idx=-1,
            charge=0,
            mult=1,
            numbers=c.numbers,
            coords=c.coords,
        )
        for c in confs
    ]
    outs = evaluate_aimnet_batch(items, calculator=_mock_aimnet_calculator, model_name="aimnet2", batch_size=2)
    assert all(o.ok for o in outs)

    aim_pq = tmp_path / "aimnet.parquet"
    save_aimnet_cache(outs, aim_pq, meta_json=tmp_path / "aimnet.meta.json")
    loaded_aim = load_aimnet_cache(aim_pq)
    for o in outs:
        lo = loaded_aim[o.cache_key]
        assert lo.ok
        assert abs(lo.energy_kcal - o.energy_kcal) < 1e-6
        assert np.allclose(lo.charges, o.charges)


# ------------------------------------------------------------------------------ 5. Protomer & deprotomer chemistry


def test_protomer_and_deprotomer_chemistry_on_natural_products() -> None:
    # Apigenin (flavone), salicylic acid (salicylate), nicotine (alkaloid)
    apigenin = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    salicylic = "O=C(O)c1ccccc1O"
    nicotine = "CN1CCC[C@H]1c1cccnc1"

    for smi in (apigenin, salicylic, nicotine):
        pos_sites = enumerate_protonation_sites(smi, max_sites=10)
        assert 1 <= len(pos_sites) <= 10
        for s in pos_sites:
            m = Chem.MolFromSmiles(s.ion_smiles)
            assert m is not None, f"Invalid protomer SMILES {s.ion_smiles}"
            assert Chem.GetFormalCharge(m) == +1

    # Nicotine should prioritize basic nitrogens first
    nic_pos = enumerate_protonation_sites(nicotine, max_sites=10)
    assert nic_pos[0].site_type == "N_basic"

    # Apigenin and salicylic acid have acidic O-H deprotonation sites
    for smi in (apigenin, salicylic):
        neg_sites = enumerate_deprotonation_sites(smi, max_sites=10)
        assert 1 <= len(neg_sites) <= 10
        assert neg_sites[0].site_type == "OH_acidic"
        for s in neg_sites:
            m = Chem.MolFromSmiles(s.ion_smiles)
            assert m is not None, f"Invalid deprotomer SMILES {s.ion_smiles}"
            assert Chem.GetFormalCharge(m) == -1

    # Full QMInputItem generation for salicylic acid
    qm_items = build_qm01_inputs_for_smiles(salicylic, max_sites=5)
    charges = {it.charge for it in qm_items}
    assert charges == {0, +1, -1}


# ------------------------------------------------------------------------------ 6. Boltzmann scaling


def test_boltzmann_ce_scaling_and_proton_lock_gap() -> None:
    assert effective_kbt_kcal(5.0) == 1.5
    assert effective_kbt_kcal(100.0) == 6.0
    assert 1.5 < effective_kbt_kcal(35.0) < 6.0

    site_e = {0: -100.0, 1: -95.0, 2: -90.0}
    b_low = compute_boltzmann_occupancies(site_e, ce_ev=10.0)
    b_high = compute_boltzmann_occupancies(site_e, ce_ev=80.0)
    assert abs(sum(b_low.site_occupancies.values()) - 1.0) < 1e-12
    assert abs(b_low.proton_lock_gap_kcal - 5.0) < 1e-12
    # Higher CE -> higher kBT -> more delocalized (higher entropy, lower max occupancy)
    assert b_high.entropy_nats > b_low.entropy_nats
    assert b_high.site_occupancies[0] < b_low.site_occupancies[0]


# ------------------------------------------------------------------------------ 7. Smoke check parity


def test_aimnet_smoke_check_with_mock_calculator() -> None:
    # Verify aimnet_runner.py has zero RDKit imports (safe on lean Colab VM)
    runner_tree = ast.parse(
        (ROOT / "pipeline" / "qm" / "aimnet_runner.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(runner_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("rdkit")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("rdkit")

    report = run_aimnet_smoke_check("aimnet2", calculator=_mock_aimnet_calculator)
    assert report["n_smoke_mols"] == 5
    assert report["mol_idx_batch_supported"] is True
    assert report["exact_len_batch_supported"] is True
    assert report["recommended_batch_mode"] == "mol_idx"
    assert report["mol_idx_max_energy_diff_kcal"] < 1e-4


def test_neutral_anchored_ion_backbone_consistency_and_stereo_invariance() -> None:
    # Enantiomers produce bit-identical neutral-anchored protomers and deprotomers
    smi_r = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
    smi_s = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"
    items_r = build_qm01_inputs_for_smiles(smi_r, max_sites=5)
    items_s = build_qm01_inputs_for_smiles(smi_s, max_sites=5)
    assert len(items_r) == len(items_s) and len(items_r) >= 3
    for ir, is_ in zip(items_r, items_s):
        assert ir.cache_key == is_.cache_key
        assert np.array_equal(ir.numbers, is_.numbers)
        assert np.allclose(ir.coords, is_.coords)

    # Heavy-atom backbone stays anchored to the neutral conformer (no random ETKDGv3 jump)
    neutral = [it for it in items_r if it.charge == 0][0]
    n_heavy = int(np.sum(neutral.numbers > 1))
    for ion in items_r:
        if ion.charge == +1:
            assert len(ion.numbers) == len(neutral.numbers) + 1
        elif ion.charge == -1:
            assert len(ion.numbers) == len(neutral.numbers) - 1
        else:
            continue
        rmsd_heavy = float(np.sqrt(np.mean(np.sum((ion.coords[:n_heavy] - neutral.coords[:n_heavy]) ** 2, axis=1))))
        assert rmsd_heavy < 0.8, f"Ion {ion.cache_key} drifted too far from neutral backbone: {rmsd_heavy:.3f} A"


def test_mocked_run_colab_session_signatures_and_cleanup(tmp_path: Path) -> None:
    import inspect
    from pipeline import colab_client as CC

    inputs_pq = tmp_path / "inputs.parquet"
    pd.DataFrame([{"cache_key": "k0"}]).to_parquet(inputs_pq)
    out_pq = tmp_path / "out.parquet"

    calls: list[str] = []

    class _SpyColabSession:
        def __init__(self, session: str, out_dir: Path, *, gpus=(), ledger_path=None):
            # Validate __init__ args bind cleanly against real CC.ColabSession.__init__
            inspect.signature(CC.ColabSession.__init__).bind(
                None, session, out_dir, gpus=gpus, ledger_path=ledger_path
            )
            calls.append(f"init:{session}:{gpus}")
            self.stopped = False

        def __enter__(self):
            calls.append("enter")
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.stopped = True
            calls.append("exit_stop")

        def upload_file_chunked(self, local_path: Path, remote_path: str, **kw: Any) -> str:
            inspect.signature(CC.ColabSession.upload_file_chunked).bind(
                None, local_path, remote_path, **kw
            )
            calls.append(f"upload:{remote_path}")
            return "sha"

        def exec_python(self, code: str, **kw: Any) -> Any:
            inspect.signature(CC.ColabSession.exec_python).bind(None, code, **kw)
            calls.append("exec_python")
            return None

        def launch_detached(self, remote_cmd: str, **kw: Any) -> str:
            inspect.signature(CC.ColabSession.launch_detached).bind(None, remote_cmd, **kw)
            calls.append("launch_detached")
            return kw.get("job_prefix", "")

        def poll_remote_job(self, **kw: Any) -> dict[str, Any]:
            inspect.signature(CC.ColabSession.poll_remote_job).bind(None, **kw)
            calls.append("poll_remote_job")
            return {"rc": 0, "status": "done"}

        def download_file_chunked(self, remote_path: str, local_path: Path, **kw: Any) -> str:
            inspect.signature(CC.ColabSession.download_file_chunked).bind(
                None, remote_path, local_path, **kw
            )
            local_path.write_bytes(b"ok")
            calls.append(f"download:{remote_path}")
            return "sha"

    res = run_colab_aimnet(
        inputs_parquet=inputs_pq,
        out_parquet=out_pq,
        model_name="aimnet2",
        dry_run=False,
        session_factory=_SpyColabSession,
    )
    assert res["dry_run"] is False
    assert out_pq.is_file()
    assert calls[0].startswith("init:qm01-aimnet2-l4:")
    assert "enter" in calls and "exit_stop" in calls
    assert "exec_python" in calls and "launch_detached" in calls and "poll_remote_job" in calls
    assert any(c.startswith("download:/content/qm01_aimnet_out.parquet") for c in calls)


# ------------------------------------------------------------------------------ 8. Spectrum x QM coupling


def test_spectrum_qm_coupling_regioisomer_and_lock_sy() -> None:
    # Ethyl benzoate: C(=O)OCC ester cleavage gives benzoyl fragment (C7H5O+, m/z 105.0335)
    smi = "CCOC(=O)c1ccccc1"
    graph = build_candidate_cleavage_graph(smi)
    assert graph is not None
    assert len(graph.one_bond_cleavages) > 0

    mol = Chem.MolFromSmiles(graph.canonical_smiles)
    assert mol is not None
    # Identify the ester carbonyl/alkoxy oxygens vs distal phenyl carbons
    o_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8]
    c_ring = [a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum() == 6]
    assert o_indices and c_ring

    # Observed spectrum with strong benzoyl fragment at m/z 105.0335 and low precursor SY
    spec_frag = [
        {
            "adduct": "[M+H]+",
            "precursor_mz": 151.0754,
            "collision_energy_ev": [35.0],
            "ms2_mzs": np.array([105.0335, 151.0754]),
            "ms2_normalized_intensities": np.array([0.90, 0.10]),
        }
    ]
    q_neutral = np.zeros(graph.n_heavy, dtype=np.float32)
    for idx in o_indices:
        q_neutral[idx] = -0.5

    # Case A: proton localized on ester oxygen (adjacent to cleaved C-O bond) + mobile (small gap)
    e_on_ester = {o_indices[0]: -50.0, c_ring[-1]: -49.0}
    # Case B: proton locked far away on distal ring carbon (large gap)
    e_far_locked = {c_ring[-1]: -50.0, o_indices[0]: -20.0}

    f_a, miss_a = score_spectrum_qm_interaction(
        graph, spec_frag, neutral_charges=q_neutral, pos_site_energies_kcal=e_on_ester
    )
    f_b, miss_b = score_spectrum_qm_interaction(
        graph, spec_frag, neutral_charges=q_neutral, pos_site_energies_kcal=e_far_locked
    )
    assert not miss_a and not miss_b
    # Ester-protonated candidate strictly outscores distally locked candidate on heterolytic cleavage
    assert f_a[0] > f_b[0]  # qm_heterolytic_boltz_int
    assert f_a[2] > f_b[2]  # qm_heterolytic_joint_int
    # Low-SY spectrum favors mobile proton (f_a[5] > f_b[5])
    assert f_a[5] > f_b[5]

    # Flip spectrum to high precursor survival (SY = 0.95): locked proton now wins lock_sy_consistency!
    spec_high_sy = [
        {
            "adduct": "[M+H]+",
            "precursor_mz": 151.0754,
            "collision_energy_ev": [15.0],
            "ms2_mzs": np.array([105.0335, 151.0754]),
            "ms2_normalized_intensities": np.array([0.05, 0.95]),
        }
    ]
    f_a_hi, _ = score_spectrum_qm_interaction(
        graph, spec_high_sy, neutral_charges=q_neutral, pos_site_energies_kcal=e_on_ester
    )
    f_b_hi, _ = score_spectrum_qm_interaction(
        graph, spec_high_sy, neutral_charges=q_neutral, pos_site_energies_kcal=e_far_locked
    )
    assert f_b_hi[5] > f_a_hi[5]


# ------------------------------------------------------------------------------ 9. Non-negative combiner & JSON parity


def test_nonnegative_combiner_and_json_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_q = 40
    k = 6
    x = rng.normal(size=(n_q * k, len(QM01_FEATURE_NAMES)))
    base = rng.normal(scale=0.5, size=n_q * k)
    is_ans = np.zeros(n_q * k, dtype=bool)
    gids = np.repeat(np.arange(n_q), k)

    # Make feature 0 positively informative and feature 1 strictly ANTI-informative
    for q in range(n_q):
        is_ans[q * k] = True
        x[q * k, 0] += 2.5
        x[q * k, 1] -= 2.5

    x_c = center_shortlist_features(x, np.zeros(len(x), dtype=bool), gids)
    comb = NonNegativeQMCombiner.fit(x_c, base, is_ans, gids, l2_reg=0.5)
    assert np.all(comb.coef >= 0.0)
    assert comb.coef[0] > 0.1
    assert comb.coef[1] == 0.0  # anti-correlated feature strictly clamped to 0.0!

    # Reject negative coefficients on direct construction
    with pytest.raises(ValueError):
        NonNegativeQMCombiner(
            feature_names=QM01_FEATURE_NAMES,
            coef=np.array([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            scale=np.ones(len(QM01_FEATURE_NAMES)),
        )

    # Pure-NumPy JSON round-trip exact parity
    p = tmp_path / "qm01_combiner.json"
    comb.save_json(p)
    reloaded = NonNegativeQMCombiner.load_json(p)
    diff = float(np.max(np.abs(comb.predict_delta(x_c) - reloaded.predict_delta(x_c))))
    assert diff == 0.0


# ------------------------------------------------------------------------------ 10. Anti-leakage controls


def test_null_shuffle_and_query_spectrum_permutation_controls() -> None:
    rng = np.random.default_rng(123)
    smiles_pool = ["CCOC(=O)c1ccccc1", "COC(=O)Cc1ccccc1", "O=C(O)c1ccccc1O", "O=C(O)c1ccc(O)cc1"]
    rows = []
    spectra_by_mol: dict[tuple[str, str], list[dict[str, Any]]] = {}
    neutral_q: dict[str, np.ndarray] = {}
    pos_e: dict[str, dict[int, float]] = {}
    neg_e: dict[str, dict[int, float]] = {}

    for smi in smiles_pool:
        can = strip_stereo_smiles(smi)
        assert can is not None
        g = build_candidate_cleavage_graph(can)
        assert g is not None
        neutral_q[can] = np.linspace(-0.3, 0.3, g.n_heavy, dtype=np.float32)
        pos_e[can] = {0: -10.0, 1: -8.0}
        neg_e[can] = {0: -10.0}

    for q in range(15):
        mid = f"mol_{q}"
        fold = str(q % 5)
        spectra_by_mol[("enveda_natural_products", mid)] = [
            {
                "adduct": "[M+H]+",
                "precursor_mz": 151.0754,
                "collision_energy_ev": [35.0],
                "ms2_mzs": np.array([105.0335, 121.0284, 151.0754]),
                "ms2_normalized_intensities": rng.uniform(0.1, 1.0, size=3),
            }
        ]
        for j, smi in enumerate(smiles_pool):
            rows.append(
                {
                    "dataset": "enveda_natural_products",
                    "molecule_id": mid,
                    "key": f"K{j}",
                    "orig_row": j,
                    "smiles": smi,
                    "canonical_smiles": strip_stereo_smiles(smi),
                    "is_answer": j == (q % len(smiles_pool)),
                    "fold": fold,
                }
            )
    df = pd.DataFrame(rows)
    base_s = rng.normal(scale=1.0, size=len(df))
    is_ans = df["is_answer"].to_numpy(dtype=bool)
    gids = (df["dataset"] + "::" + df["molecule_id"]).to_numpy()
    folds = df["fold"].to_numpy()

    null_res = run_null_shuffle_control(
        rng.normal(scale=0.05, size=len(df)), base_s, is_ans, gids, n_seeds=5
    )
    assert null_res["n_seeds"] == 5

    perm_res = run_query_spectrum_permutation_test(
        df, spectra_by_mol, neutral_q, pos_e, neg_e, base_s, is_ans, gids, folds, n_seeds=5
    )
    assert perm_res["n_seeds"] == 5


# ------------------------------------------------------------------------------ 11. Zero CASMI lock & Colab dry-run


def test_strict_casmi_locks_and_colab_dry_run(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        assert_no_casmi_datasets(["casmi_2022_transfer"])
    with pytest.raises(PermissionError):
        apply_qm01_oof("casmi_2022_transfer", {})

    mols = pd.DataFrame(
        [
            {"dataset": "enveda_natural_products", "molecule_id": "m1", "is_dev04": True, "fold": "0", "element_class": "CHO"},
            {"dataset": "enveda_natural_products", "molecule_id": "m_ext", "is_dev04": True, "fold": "external_check", "element_class": "CHO"},
        ]
    )
    cands = pd.DataFrame(
        [
            {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0, "smiles": "CCO"},
            {"dataset": "enveda_natural_products", "molecule_id": "m_ext", "key": "K2", "orig_row": 0, "smiles": "CCC"},
        ]
    )
    uniq, sl = extract_dev04_top25_smiles(mols, cands, np.array([1.0, 1.0]), scope="fast_kill")
    assert uniq == ["CCO"]
    assert list(sl["molecule_id"]) == ["m1"]

    # Colab runner dry-run validates budget without touching Colab CLI
    dry = run_colab_aimnet(
        inputs_parquet=tmp_path / "in.parquet",
        out_parquet=tmp_path / "out.parquet",
        model_name="aimnet2",
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["budget_check"]["within_budget"] is True
