"""Pure-RDKit unit tests for the opt-in `pipeline.subdag_fwd` inference library (Wave 35A)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import pipeline.subdag_fwd as SF
from pipeline.subdag_fwd import infer as SFI
from pipeline.subdag_fwd import model as SFM
from pipeline.subdag_fwd import prod_scorer as SFP


def _tiny_cfg() -> SF.SubDAGConfig:
    return SF.SubDAGConfig(
        d_model=32,
        d_edge=24,
        n_mpnn_layers=2,
        n_mpnn_heads=4,
        d_ff=48,
        d_film=16,
        d_frag=32,
        d_dag_edge=24,
        n_dag_layers=2,
        d_frag_ff=48,
        dropout=0.0,
        max_atoms=64,
        max_frags=64,
        max_dag_edges=128,
    )


def _save_tiny_ckpt(path: Path, seed: int, *, default_metric: str | None = None) -> Path:
    torch.manual_seed(seed)
    cfg = _tiny_cfg()
    mdl = SF.SubDAGModel(cfg).eval()
    SF.save_checkpoint(
        path,
        mdl,
        epoch=1,
        global_step=10,
        ema_state=mdl.state_dict(),
        extra=({"default_metric": default_metric} if default_metric is not None else None),
    )
    return path


def _sample_queries() -> tuple[list[str], list[str], dict[str, list[dict]]]:
    mols = ["M1", "M1", "M2", "M2"]
    smis = [
        "C[C@@H](O)C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "C[C@H](N)C(=O)O",
        "CC(C)CC1=CC=C(C=C1)[C@@H](C)C(=O)O",
    ]
    q_by_mol = {
        "M1": [
            {
                "mz": [73.0284, 91.0390, 121.0284, 139.0390],
                "inten": [0.4, 0.9, 1.0, 0.5],
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": 181.0495,
                "ce_ev": 30.0,
            }
        ],
        "M2": [
            {
                "mz": [88.0393, 119.0855, 161.0961, 207.1380],
                "inten": [0.3, 0.8, 1.0, 0.6],
                "adduct": "[M+Na]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "precursor_mz": 229.1199,
                "ce_ev": None,
            }
        ],
    }
    return mols, smis, q_by_mol


def test_pure_rdkit_stereo_invariance_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """`featurize_subdag` under `MASS_SPEC_DISABLE_FAST_CHEM=1` produces bit-identical tensors for stereoisomers."""
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    pairs = [
        ("C[C@@H](O)C(=O)O", "C[C@H](O)C(=O)O"),
        ("CC(C)C[C@H](NC(=O)[C@@H](N)Cc1ccccc1)C(=O)O", "CC(C)C[C@@H](NC(=O)[C@H](N)Cc1ccccc1)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
    ]
    for s1, s2 in pairs:
        assert SF.strip_stereo(s1) == SF.strip_stereo(s2)
        g1 = SF.featurize_subdag(s1, max_frags=64)
        g2 = SF.featurize_subdag(s2, max_frags=64)
        assert g1 is not None and g2 is not None
        b1 = SF.collate_subdag_graphs(
            [g1], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[35.0], ce_knowns=[True]
        )
        b2 = SF.collate_subdag_graphs(
            [g2], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[35.0], ce_knowns=[True]
        )
        for k, v1 in b1.items():
            if isinstance(v1, torch.Tensor):
                assert torch.equal(v1, b2[k]), f"Stereoisomer tensor mismatch on {k}"


def test_hardware_bf16_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native BF16 requires `sm_80+`; Turing Tesla T4 (`sm_75`) and CPU strictly fall back to FP32."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (7, 5))
    assert SF.is_bf16_amp_supported("cuda:0") is False
    assert SF.is_bf16_amp_supported(0) is False
    assert SF.is_bf16_amp_supported("cpu") is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (8, 0))
    assert SF.is_bf16_amp_supported("cuda:0") is True
    assert SF.is_bf16_amp_supported(0) is True

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (8, 9))
    assert SF.is_bf16_amp_supported(torch.device("cuda:0")) is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert SF.is_bf16_amp_supported("cuda:0") is False


def test_bundle_roundtrip_kaggle_path_shared_feat_and_weight_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `weights_only=True` bundle IO, Kaggle `/casmi_2026_weights/` path, `1x` featurization, `raw_mean`, and bad-weight rejection."""
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    kaggle_dir = tmp_path / "kaggle_input" / "casmi_2026_weights"
    c1 = _save_tiny_ckpt(kaggle_dir / "member1.pt", seed=11)
    c2 = _save_tiny_ckpt(kaggle_dir / "member2.pt", seed=22)
    ens_path = kaggle_dir / "subdag_v5_s1_s2_ens50.pt"
    man = SF.build_subdag_ensemble_bundle(
        [c1, c2],
        ens_path,
        member_names=["s1", "s2"],
        weights=[0.5, 0.5],
        default_metric="entropy",
        manifest_out=kaggle_dir / "manifest.json",
    )
    assert man["format"] == SF.ENSEMBLE_FORMAT
    assert man["weights_only_roundtrip_exact"] is True
    assert man["default_metric"] == "entropy"

    # Reject NaN, negative, inf, zero-sum weights in both load_subdag_bundle and _peek_ckpt_meta
    raw = torch.load(ens_path, map_location="cpu", weights_only=True)
    for bad_w in ([float("nan"), 1.0], [1.5, -0.5], [float("inf"), 1.0], [0.0, 0.0]):
        bad_p = tmp_path / f"bad_{len(str(bad_w))}.pt"
        bad_raw = dict(raw)
        bad_raw["weights"] = bad_w
        torch.save(bad_raw, bad_p)
        with pytest.raises(ValueError, match="Invalid weights"):
            SF.load_subdag_bundle(bad_p, device="cpu")
        with pytest.raises(ValueError, match="Invalid weights"):
            SFP._peek_ckpt_meta(bad_p)

    # 1x shared featurization across 2 ensemble members + exact 0.0 diff vs manual raw_mean
    mols, smis, q_by_mol = _sample_queries()
    h1 = SF.load_subdag_bundle(c1, device="cpu")
    h2 = SF.load_subdag_bundle(c2, device="cpu")
    hens = SF.load_subdag_bundle(ens_path, device="cpu")
    assert hens.is_ensemble is True
    assert hens.default_metric == "entropy"
    assert hens.default_metric_explicit is True

    calls: list[str] = []
    orig_feat = SFI.featurize_subdag

    def _counting_feat(s: str, max_frags: int = SF.MAX_FRAGS):
        calls.append(s)
        return orig_feat(s, max_frags=max_frags)

    monkeypatch.setattr(SFI, "featurize_subdag", _counting_feat)
    out_ens = SF.score_subdag_bundle_queries(hens, mols, smis, q_by_mol, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    uniq_strip = {SF.strip_stereo(s) for s in smis}
    assert len(calls) == len(uniq_strip), f"Expected 1x featurization ({len(uniq_strip)}), got {len(calls)}"

    monkeypatch.setattr(SFI, "featurize_subdag", orig_feat)
    out1 = SF.score_subdag_bundle_queries(h1, mols, smis, q_by_mol, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    out2 = SF.score_subdag_bundle_queries(h2, mols, smis, q_by_mol, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    for k in ("hybrid", "entropy", "cosine"):
        assert float(np.max(np.abs(out_ens[k] - 0.5 * (out1[k] + out2[k])))) < 1e-12

    # P3 check on bundle
    p3_rep = SF.run_bundle_p3_and_parity(hens, mols, smis, q_by_mol, device="cpu", use_amp=False, n_check=4, batch_size=4)
    assert p3_rep["p3"]["p3_pass"] is True
    assert p3_rep["p3"]["p3_blind_max_abs"] == 0.0
    assert p3_rep["p3"]["p3_stereo_max_abs_diff"] == 0.0
    assert p3_rep["gpu_cpu_parity"]["passed"] is True


def test_prod_scorer_sharding_routing_noop_and_variance_locked_blend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `score_queries_subdag` multi-device sharding, `score_shortlist_subdag` no-op & routing, and `stdR == 1.0` blend."""
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    c1 = _save_tiny_ckpt(tmp_path / "solo.pt", seed=31)
    c2 = _save_tiny_ckpt(tmp_path / "solo2.pt", seed=32)
    ens = tmp_path / "ens50.pt"
    SF.build_subdag_ensemble_bundle([c1, c2], ens, default_metric="entropy")

    mols, smis, q_by_mol = _sample_queries()

    # Metric resolution & multi-device 1x-featurization parity
    s_single, n_single, info_single = SF.score_queries_subdag(ens, mols, smis, q_by_mol, batch_size=4, n_proc=1, devices=["cpu"])
    assert info_single["metric"] == "entropy"
    assert info_single["metric_source"] == "checkpoint_metadata"
    assert info_single["bundle_format"] == SF.ENSEMBLE_FORMAT

    shard_calls: list[str] = []
    orig_feat = SFI.featurize_subdag

    def _count_shard_feat(s: str, max_frags: int = SF.MAX_FRAGS):
        shard_calls.append(s)
        return orig_feat(s, max_frags=max_frags)

    monkeypatch.setattr(SFI, "featurize_subdag", _count_shard_feat)
    s_sharded, n_sharded, info_sharded = SF.score_queries_subdag(
        ens, mols, smis, q_by_mol, batch_size=4, n_proc=1, devices=["cpu", "cpu"]
    )
    monkeypatch.setattr(SFI, "featurize_subdag", orig_feat)
    assert len(shard_calls) == len({SF.strip_stereo(s) for s in smis}), (
        f"Expected 1x shared featurization across 2 shards, got {len(shard_calls)}"
    )
    assert float(np.max(np.abs(s_single - s_sharded))) < 1e-6
    assert np.array_equal(n_single, n_sharded)
    assert info_sharded["shared_featurization"] is True

    # Single checkpoint default fallback vs explicit override
    _, _, info_solo_def = SF.score_queries_subdag(c1, mols, smis, q_by_mol, batch_size=4, n_proc=1, devices=["cpu"])
    assert info_solo_def["metric"] == "hybrid"
    assert info_solo_def["metric_source"] == "default_fallback"
    assert info_solo_def["bundle_format"] == SF.SINGLE_FORMAT

    _, _, info_solo_exp = SF.score_queries_subdag(c1, mols, smis, q_by_mol, metric="entropy", batch_size=4, n_proc=1, devices=["cpu"])
    assert info_solo_exp["metric"] == "entropy"
    assert info_solo_exp["metric_source"] == "explicit"

    # Build minimal spectra parquet & test score_shortlist_subdag
    spec_path = tmp_path / "spectra.parquet"
    tbl = pa.table({
        "molecule_id": ["M1", "M2"],
        "spectrum_id": ["S1", "S2"],
        "ms2_mzs": [q_by_mol["M1"][0]["mz"], q_by_mol["M2"][0]["mz"]],
        "ms2_normalized_intensities": [q_by_mol["M1"][0]["inten"], q_by_mol["M2"][0]["inten"]],
        "adduct": ["[M+H]+", "[M+Na]+"],
        "ionization_mode": ["positive", "positive"],
        "instrument_type": ["timsTOF", "timsTOF"],
        "precursor_mz": [181.0495, 229.1199],
        "collision_energy_ev": [30.0, None],
    })
    pq.write_table(tbl, spec_path)

    cand_arr = np.array(smis, dtype=object)
    smiles_loader = lambda _p, idx: cand_arr[idx]
    mol_idx = np.array([0, 0, 1, 1], dtype=np.int64)
    row_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    short = np.array([0, 1, 2, 3], dtype=np.int64)

    # Strict no-op when checkpoint=None or weight=0.0
    noop_res = SF.score_shortlist_subdag(
        candidates=tmp_path,
        spectra=spec_path,
        molecules=["M1", "M2"],
        mol=mol_idx,
        rows=row_idx,
        short=short,
        smiles_loader=smiles_loader,
        checkpoint=None,
        weight=0.25,
    )
    assert noop_res["info"]["active"] is False
    assert np.all(np.isnan(noop_res["short_subdag"]))

    # routing="all" scores BOTH M1 ([M+H]+) and M2 ([M+Na]+)
    res_all = SF.score_shortlist_subdag(
        candidates=tmp_path,
        spectra=spec_path,
        molecules=["M1", "M2"],
        mol=mol_idx,
        rows=row_idx,
        short=short,
        smiles_loader=smiles_loader,
        checkpoint=ens,
        weight=0.20,
        routing="all",
        batch_size=4,
        processes=1,
        devices=["cpu"],
    )
    assert res_all["info"]["n_active_mols"] == 2
    assert res_all["info"]["n_scored_rows"] == 4
    assert np.all(np.isfinite(res_all["short_subdag"]))

    # routing="non_nak" excludes M2 ([M+Na]+) cleanly
    res_nn = SF.score_shortlist_subdag(
        candidates=tmp_path,
        spectra=spec_path,
        molecules=["M1", "M2"],
        mol=mol_idx,
        rows=row_idx,
        short=short,
        smiles_loader=smiles_loader,
        checkpoint=ens,
        weight=0.20,
        routing="non_nak",
        batch_size=4,
        processes=1,
        devices=["cpu"],
    )
    assert res_nn["info"]["n_active_mols"] == 1
    assert np.all(np.isfinite(res_nn["short_subdag"][:2]))
    assert np.all(np.isnan(res_nn["short_subdag"][2:]))

    # Variance-locked blend (`stdR == 1.0`, `0%` prior shrinkage)
    base = np.array([1.2, 2.7, -0.4, 0.9], dtype=np.float64)
    blended, bstats = SF.blend_subdag_into_scores(
        base,
        res_all["short_subdag"],
        mol_idx,
        2,
        weight=0.25,
        active_mol_mask=res_nn["active_mol_mask"],
    )
    assert bstats["n_blended"] == 1
    assert bstats["n_skipped_masked"] == 1
    assert bstats["prior_shrinkage_pct"] == 0.0
    assert bstats["max_abs_std_ratio_err"] < 1e-12
    assert np.array_equal(blended[2:], base[2:])  # Masked molecule bit-exact unchanged


def test_exact_parity_with_w35a_results_scorer(tmp_path: Path) -> None:
    """`pipeline.subdag_fwd` reproduces `pipeline.results.w35a_subdag_fwd_v5.scoring_subdag` bit-for-bit."""
    from pipeline.results.w35a_subdag_fwd_v5 import scoring_subdag as W35S

    c1 = _save_tiny_ckpt(tmp_path / "m1.pt", seed=41)
    c2 = _save_tiny_ckpt(tmp_path / "m2.pt", seed=42)
    ens = tmp_path / "ens.pt"
    SF.build_subdag_ensemble_bundle([c1, c2], ens, default_metric="entropy")

    mols, smis, q_by_mol = _sample_queries()
    h_prod = SF.load_subdag_bundle(ens, device="cpu")
    h_res = W35S.load_subdag_bundle(ens, device="cpu")

    o_prod = SF.score_subdag_bundle_queries(h_prod, mols, smis, q_by_mol, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    o_res = W35S.score_subdag_bundle_queries(h_res, mols, smis, q_by_mol, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    for k in ("hybrid", "entropy", "cosine"):
        assert float(np.max(np.abs(o_prod[k] - o_res[k]))) == 0.0
    assert np.array_equal(o_prod["n_scored_spectra"], o_res["n_scored_spectra"])
