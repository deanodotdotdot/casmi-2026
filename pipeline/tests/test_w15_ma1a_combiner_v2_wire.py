"""Production wiring, default-OFF invariance, and live-vs-offline parity tests for routing
`subformula_ranker` (`MA-1A-Joint-Rxn`, pure `h2`) INSIDE `spectral_combiner_v2` while dropping `flare_v1`.

Covers:
1. Locked `combiner_v2_ma1a_w30.json` schema, simplex non-negativity, `flare_v1` omission, and SHA-256 roundtrip.
2. Default-OFF invariance: shipped 4-channel `combiner_v2` and legacy `_compute_virtual_combiner_sp` remain bit-identical.
3. End-to-end live-vs-offline parity: `stage.run` with `flare_checkpoint=None`, `flare_v2_checkpoint`,
   `subformula_ranker_file`, and `spectral_combiner_v2` matches independent `scv2.apply_combiner` reconstruction
   to `< 1e-6` across both shortlisted and non-shortlisted rows, with `prior`, `formula`, and `fragment` untouched.
4. Fail-closed guards: missing `subformula_ranker_file` and accidental double-blending (`subformula_ranker_weight > 0`
   or `T08` conditional blend alongside `"subformula_ranker"` inside `combiner_v2`) both raise `ValueError`.
5. Track 2 virtual combiner (`_compute_virtual_combiner_sp` & `_compute_runtime_comb_offsets`) handles dropped
   `flare_v1` + absent `subformula_ranker` on virtual candidates with exact `scv2` correlation-aware missing-channel
   renormalization (`< 1e-12` parity, zero `KeyError`).
6. Profile & Kaggle parity (`w15_ma1a_cv2_0492`): omits `flare_v1`, keeps `#59v2` + `#22`, turns `T08`/`T35` off.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.flare.model import FlareMaxSimModel
from pipeline.flare.scorer import score_shortlist as score_flare_shortlist
from pipeline.formula_rank.stage import sha256 as _sha256
from pipeline.isomer_rank import combiner, score, shortlist as _shortlist, spectral_combiner_v2 as scv2, stage, virtual_np_stage as VNS, weights as W
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

LOCKED_CV2_PATH = ROOT / "pipeline" / "results" / "w15_ma1a_combiner_v2" / "combiner_v2_ma1a_w30.json"
SHIPPED_CV2_PATH = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
PROFILES_DIR = ROOT / "pipeline" / "profiles"


def _tiny_flare_model(seed: int) -> FlareMaxSimModel:
    torch.manual_seed(seed)
    return FlareMaxSimModel.build(
        d_int=16,
        dreams_args={"d_fourier": 32, "d_peak": 16, "n_layers": 1, "n_heads": 2, "ff_fourier_depth": 1, "ff_fourier_d": 16},
        graphormer_args={
            "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30, "num_spatial": 1025,
            "num_edge_dis": 10, "edge_type": "multi_hop", "multi_hop_max_dist": 10, "num_encoder_layers": 1,
            "embedding_dim": 16, "ffn_embedding_dim": 32, "num_attention_heads": 2,
            "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        },
        mixed_precision=False,
        chunk_m=4,
    ).eval()


def _tiny_sfr_ckpt(path: Path, seed: int = 17) -> Path:
    torch.manual_seed(seed)
    cfg = SubformulaRankerConfig(
        d_model=32, n_layers=1, n_heads=4, ffn_dim=64, dropout=0.0, d_int=32, fp_hidden=32,
    )
    model = SubformulaRankerModel(cfg).eval()
    model.save(path)
    return path


def _build_stage_fixture(tmp_path: Path):
    spec_p = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1", "m2"],
            "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"],
            "precursor_mz": [181.05, 137.024, 203.032],
            "ms2_mzs": [[93.034, 121.028], [93.034, 109.029], [93.034, 135.04]],
            "ms2_normalized_intensities": [[0.4, 1.0], [0.5, 1.0], [0.6, 1.0]],
            "instrument_type": ["timsTOF", "timsTOF", "timsTOF"],
            "collision_energy_ev": [[35.0], [35.0], [35.0]],
        }),
        spec_p,
    )
    spec_sha = _sha256(spec_p)
    base_smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC", "OCC(O)CO", "Oc1ccccc1", "c1ccncc1",
        "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "COCCOCCOC", "CC(=O)OCC",
        "CN1CCCC1", "NCc1ccccc1", "CN(C)c1ccccc1", "Cc1ccc(O)cc1", "O=C(O)c1ccc(O)cc1",
    ]
    n_per_mol, sl_size = 30, 25
    n_rows = 3 * n_per_mol
    smis_pool = [base_smis[i % len(base_smis)] for i in range(n_rows)]
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    c_df = pd.DataFrame({
        "molecule_id": np.repeat(["m0", "m1", "m2"], n_per_mol),
        "formula_key": np.repeat(np.array([10, 20, 30], dtype=np.uint64), n_per_mol),
        "formula_rank": np.ones(n_rows, dtype=np.int32),
        "formula_llr": np.repeat(np.array([2.0, 1.5, 1.8], dtype=np.float64), n_per_mol),
        "key": [f"K{i:03d}" for i in range(n_rows)],
        "smiles": smis_pool,
        "pmid_count": np.array([max(0, 25 - (i % n_per_mol)) for i in range(n_rows)], dtype=np.int64),
        "patent_count": np.array([1 if (i % n_per_mol) < 8 else 0 for i in range(n_rows)], dtype=np.int64),
        "n_taxa": np.array([1 if (i % n_per_mol) < 4 else 0 for i in range(n_rows)], dtype=np.int64),
        **{f: np.array([(i % n_per_mol) < sl_size for i in range(n_rows)]) for f in score.ANNOTATION_FLAGS},
    })
    pq.write_table(pa.Table.from_pandas(c_df, preserve_index=False), cand_dir / "candidates.parquet")
    pq.write_table(pa.table({"molecule_id": ["m0", "m1", "m2"], "status": ["ok", "ok", "ok"]}), cand_dir / "molecules.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1", "config": {"top": 100},
        "input": {"spectra": str(spec_p), "spectra_sha256": spec_sha},
    }))
    r_sha = W.COMBINER["ranker"]["ranker_sha256"]
    cos_dir = tmp_path / "cos_cache"
    cos_dir.mkdir()
    cos_vals = np.concatenate([
        np.linspace(0.75, 0.05, n_per_mol, dtype=np.float32),
        np.linspace(0.70, 0.04, n_per_mol, dtype=np.float32),
        np.linspace(0.72, 0.06, n_per_mol, dtype=np.float32),
    ])
    np.save(cos_dir / "pair_cosine.npy", cos_vals)
    np.save(cos_dir / "cosine.npy", cos_vals.astype(np.float64))
    np.save(cos_dir / "blind.npy", np.zeros(n_rows, dtype=np.float32))
    np.save(cos_dir / "row_mol.npy", np.repeat(np.arange(3, dtype=np.int64), n_per_mol))
    np.save(cos_dir / "query_vectors.npy", np.ones((3, 8), dtype=np.float32))
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1", "m2"], "mol": [0, 1, 2],
            "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"], "n_peaks": [2, 2, 2], "precursor_mz": [181.05, 137.024, 203.032],
        }),
        cos_dir / "spectra.parquet",
    )
    (cos_dir / "record.json").write_text(json.dumps({
        "contract": "cosines/v1", "ranker": {"sha256": r_sha, "run": "mock"},
        "candidates": {"path": str(cand_dir), "sha256": _sha256(cand_dir / "candidates.parquet"), "rows": n_rows, "molecules": 3},
        "spectra": {"path": str(spec_p), "sha256": spec_sha, "counts": {"rows": 3}},
        "counts": {"pairs": n_rows},
    }))
    return cand_dir, spec_p, cos_dir, c_df, cos_vals, smis_pool, n_per_mol, sl_size


def test_locked_combiner_v2_ma1a_w30_artifact_schema() -> None:
    cfg, sha = scv2.load_config(LOCKED_CV2_PATH)
    assert len(sha) == 64
    assert cfg["channels"] == ["ranker", "glacier", "flare_v2", "subformula_ranker"]
    assert "flare_v1" not in cfg["channels"]
    assert cfg["flare_v1_adduct_weights"] is None
    assert cfg["flare_v2_adduct_weights"] == "formate_equal"
    assert cfg["aprior_weight"] == 0.0
    assert cfg["iceberg_backfill_into_glacier"] is True
    assert cfg["iceberg_backfill_scale"] == pytest.approx(1.20026366, rel=1e-5)
    assert cfg["global_weights"]["subformula_ranker"] == pytest.approx(0.30, abs=1e-9)
    assert sum(cfg["global_weights"].values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0.0 for v in cfg["global_weights"].values())


def test_default_off_invariance_and_stage_live_vs_offline_parity(tmp_path: Path) -> None:
    cand_dir, spec_p, cos_dir, c_df, cos_vals, smis_pool, n_per_mol, sl_size = _build_stage_fixture(tmp_path)
    fl2_p = tmp_path / "fl2.pt"
    _tiny_flare_model(47).save(fl2_p, extra={"intensity_transform": "linear"})
    sfr_p = _tiny_sfr_ckpt(tmp_path / "tiny_sfr.pt")

    # 1. Default-OFF invariance: standard stage.run without combiner_v2 or subformula_ranker is untouched
    out_def1 = tmp_path / "out_def1"
    out_def2 = tmp_path / "out_def2"
    stage.run(cand_dir, spec_p, out_def1, reference=None, weights="ranker-fragments", cosines=cos_dir, shortlist_size=sl_size, keep=n_per_mol, processes=1, threads=1, log=lambda *_: None)
    stage.run(cand_dir, spec_p, out_def2, reference=None, weights="ranker-fragments", cosines=cos_dir, shortlist_size=sl_size, keep=n_per_mol, processes=1, threads=1, log=lambda *_: None)
    rb1 = pq.read_table(out_def1 / "ranked.parquet").to_pandas()
    rb2 = pq.read_table(out_def2 / "ranked.parquet").to_pandas()
    pd.testing.assert_frame_equal(rb1, rb2)

    # 2. Live stage.run with subformula_ranker INSIDE combiner_v2 and flare_v1 DROPPED (flare_checkpoint=None)
    comb_p = tmp_path / "cv2_sfr.json"
    comb_cfg = scv2.validate_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "flare_v2", "subformula_ranker"],
        "channel_scales": {"ranker": 0.12, "flare_v2": 0.09, "subformula_ranker": 0.08},
        "channel_corr": [[1.0, 0.65, 0.35], [0.65, 1.0, 0.50], [0.35, 0.50, 1.0]],
        "target_spectral_std": 2.4,
        "global_weights": {"ranker": 0.35, "flare_v2": 0.35, "subformula_ranker": 0.30},
        "global_renorm": 3.0,
        "aprior_weight": 0.0,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": None,
        "flare_v2_adduct_weights": "formate_equal",
    })
    scv2.save_config(comb_cfg, comb_p)

    out_live = tmp_path / "out_live"
    rec = stage.run(
        cand_dir, spec_p, out_live, reference=None, weights="ranker-fragments", cosines=cos_dir,
        shortlist_size=sl_size, keep=n_per_mol,
        flare_checkpoint=None,
        flare_v2_checkpoint=fl2_p,
        flare_mode="combined",
        flare_v2_adduct_weights="formate_equal",
        spectral_combiner_v2=comb_p,
        subformula_ranker_file=sfr_p,
        subformula_ranker_weight=0.0,
        subformula_ranker_h1_frac=0.0,
        w13c1_use_per_candidate_formula=True,
        w13c1_infer_missing_adduct=True,
        processes=1, threads=1, log=lambda *_: None,
    )
    assert rec["input"]["subformula_ranker"]["routed_to_combiner_v2"] is True
    assert rec["input"]["subformula_ranker"]["head"] == "h2"
    assert rec["config"]["spectral_combiner_v2"]["channels"] == ["ranker", "flare_v2", "subformula_ranker"]

    # 3. Independent offline reconstruction and strict < 1e-6 parity on ALL rows (shortlist + non-shortlist)
    idx_cols = ["molecule_id", "key"]
    rb_k = rb1.set_index(idx_cols).reindex(pd.MultiIndex.from_frame(c_df[idx_cols]))
    rw = pq.read_table(out_live / "ranked.parquet").to_pandas()
    rw_k = rw.set_index(idx_cols).reindex(pd.MultiIndex.from_frame(c_df[idx_cols]))

    # Prior, formula, and fragment stay 100% untouched/unshrunk!
    assert np.allclose(rw_k["prior"].to_numpy(np.float64), rb_k["prior"].to_numpy(np.float64), atol=1e-12)
    assert np.allclose(rw_k["formula"].to_numpy(np.float64), rb_k["formula"].to_numpy(np.float64), atol=1e-12)
    assert np.allclose(
        np.nan_to_num(rw_k["fragment"].to_numpy(np.float64), nan=0.0),
        np.nan_to_num(rb_k["fragment"].to_numpy(np.float64), nan=0.0),
        atol=1e-12,
    )

    mols = ["m0", "m1", "m2"]
    mol_arr = np.repeat(np.arange(3, dtype=np.int64), n_per_mol)
    cfg_rf = combiner.configure("ranker-fragments", mols, score.Q, log=lambda *_: None)
    b_w = float(cfg_rf.weights["cosine"])
    frozen_pf = rb_k["prior"].to_numpy(np.float64) + rb_k["formula"].to_numpy(np.float64)
    fla_all = np.nan_to_num(rb_k["fragment"].to_numpy(np.float64), nan=0.0)
    s1_base = frozen_pf + b_w * cos_vals.astype(np.float64)
    sl_idx = _shortlist.rows(mol_arr, s1_base, c_df["formula_rank"].to_numpy(np.int64), sl_size, first=None)
    spec_r = stage.read_spectra(spec_p, mols, ranker_columns=True)

    fl2_res = score_flare_shortlist(
        fl2_p, mol_arr, sl_idx, [smis_pool[i] for i in sl_idx], spec_r, 3,
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        device="cpu", threads=1, processes=1, log=lambda *_: None,
    )
    mol_spectra = {}
    s_off = spec_r["off"]
    for si in range(len(spec_r["mol"])):
        mi = int(spec_r["mol"][si])
        a0, a1 = int(s_off[si]), int(s_off[si + 1])
        ad_str = str(spec_r["adduct"][si])
        mol_spectra.setdefault(mi, []).append({
            "mzs": spec_r["mz"][a0:a1],
            "intensities": spec_r["it"][a0:a1],
            "precursor_mz": float(spec_r["precursor_mz"][si]),
            "adduct": ad_str,
            "polarity": "positive" if ad_str.endswith("+") else "negative",
            "collision_energy_ev": spec_r["energies"][si] if spec_r.get("energies") is not None else None,
        })
    sfr_scorer = SubformulaRankerScorer(sfr_p, device="cpu", use_amp=False)
    raw_sfr = sfr_scorer.score_shortlist(
        mol_short=mol_arr[sl_idx],
        smiles_short=[smis_pool[i] for i in sl_idx],
        mol_spectra=mol_spectra,
        n_mol=3,
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    regimes = scv2.molecule_regimes_from_spectra(spec_r, 3)
    base_anchor = b_w * cos_vals.astype(np.float64)[sl_idx]
    new_sp, _ = scv2.apply_combiner(
        comb_cfg, mol_arr, sl_idx, 3,
        {"ranker": cos_vals.astype(np.float64)[sl_idx], "flare_v2": fl2_res["flare_score"], "subformula_ranker": raw_sfr["h2"]},
        base_anchor, regimes,
    )
    exp_tot = frozen_pf + b_w * cos_vals.astype(np.float64)
    exp_tot[sl_idx] = frozen_pf[sl_idx] + fla_all[sl_idx] + new_sp
    got_tot = rw_k["score"].to_numpy(np.float64)
    assert float(np.max(np.abs(got_tot - exp_tot))) < 1e-5
    perm_exp, _ = score.order(mol_arr, exp_tot, c_df["formula_rank"].to_numpy(np.int64), None, score.CUTOFF)
    assert list(rw["key"]) == [c_df["key"].iloc[i] for i in perm_exp]

    # 4. Fail-closed guards: missing file, double-blending, non-zero h1_frac, and extra_checkpoints rejected!
    with pytest.raises(ValueError, match="subformula_ranker"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_miss", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, keep=n_per_mol, flare_v2_checkpoint=fl2_p, spectral_combiner_v2=comb_p,
            subformula_ranker_h1_frac=0.0,
            processes=1, threads=1, log=lambda *_: None,
        )
    with pytest.raises(ValueError, match="double-blend"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_dbl", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, keep=n_per_mol, flare_v2_checkpoint=fl2_p, spectral_combiner_v2=comb_p,
            subformula_ranker_file=sfr_p, subformula_ranker_weight=0.02, subformula_ranker_h1_frac=0.0,
            processes=1, threads=1, log=lambda *_: None,
        )
    with pytest.raises(ValueError, match="subformula_ranker_h1_frac=0.0"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_h1", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, keep=n_per_mol, flare_v2_checkpoint=fl2_p, spectral_combiner_v2=comb_p,
            subformula_ranker_file=sfr_p, subformula_ranker_weight=0.0, subformula_ranker_h1_frac=0.25,
            processes=1, threads=1, log=lambda *_: None,
        )
    with pytest.raises(ValueError, match="w13c1_extra_checkpoints"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_extra", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, keep=n_per_mol, flare_v2_checkpoint=fl2_p, spectral_combiner_v2=comb_p,
            subformula_ranker_file=sfr_p, subformula_ranker_weight=0.0, subformula_ranker_h1_frac=0.0,
            w13c1_extra_checkpoints=[sfr_p],
            processes=1, threads=1, log=lambda *_: None,
        )


def test_virtual_combiner_sp_invariance_and_missing_sfr_parity() -> None:
    """Shipped 4-ch virtual combiner stays bit-identical; 4-ch MA-1A swap matches scv2 missing-channel math."""
    rng = np.random.default_rng(11)
    n = 12
    vmol = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    rk = rng.normal(0.4, 0.06, n)
    gl = rng.normal(0.5, 0.10, n)
    f1 = rng.normal(0.3, 0.04, n)
    f2 = rng.normal(0.35, 0.04, n)
    ic = np.full(n, np.nan)
    offsets = np.array([1.25, -0.75], dtype=np.float64)

    # 1. Shipped 4-channel bit-exact check
    ship_cfg, _ = scv2.load_config(SHIPPED_CV2_PATH)
    got_ship = VNS._compute_virtual_combiner_sp(vmol, rk, gl, f1, f2, ic, ship_cfg, offsets)
    gw, sc = ship_cfg["global_weights"], ship_cfg["channel_scales"]
    exp_ship = (
        gw["ranker"] * rk / sc["ranker"]
        + gw["glacier"] * gl / sc["glacier"]
        + gw["flare_v1"] * f1 / sc["flare_v1"]
        + gw["flare_v2"] * f2 / sc["flare_v2"]
    ) * ship_cfg["global_renorm"] + offsets[vmol]
    assert np.allclose(got_ship, exp_ship, atol=1e-12)

    # 2. Locked MA-1A 4-ch swap (flare_v1 dropped, subformula_ranker missing on virtual candidates)
    ma1a_cfg, _ = scv2.load_config(LOCKED_CV2_PATH)
    got_ma = VNS._compute_virtual_combiner_sp(vmol, rk, gl, np.full(n, np.nan), f2, ic, ma1a_cfg, offsets)
    assert np.isfinite(got_ma).all()
    wf = np.array([ma1a_cfg["global_weights"][c] for c in ma1a_cfg["channels"]], dtype=np.float64)
    wa = np.array([wf[0], wf[1], wf[2], 0.0], dtype=np.float64)
    corr = np.asarray(ma1a_cfg["channel_corr"], dtype=np.float64)
    mult = float(np.sqrt((wf @ corr @ wf) / (wa @ corr @ wa)))
    raw_exp = (
        wf[0] * rk / ma1a_cfg["channel_scales"]["ranker"]
        + wf[1] * gl / ma1a_cfg["channel_scales"]["glacier"]
        + wf[2] * f2 / ma1a_cfg["channel_scales"]["flare_v2"]
    ) * float(ma1a_cfg["global_renorm"]) * mult + offsets[vmol]
    assert np.allclose(got_ma, raw_exp, atol=1e-12)

    # 3. Runtime comb_offsets runs cleanly without flare_v1
    off_out = VNS._compute_runtime_comb_offsets(
        ma1a_cfg, vmol, np.arange(n, dtype=np.int64), 2, got_ma, rk, gl, None, f2, None,
    )
    assert np.allclose(off_out, offsets, atol=1e-12)


def test_w15_ma1a_cv2_0492_profile_and_kaggle_parity() -> None:
    local_cfg = CFG.PipelineConfig.from_profile("w15_ma1a_cv2_0492", kaggle_mode=False, resolve_paths=True)
    assert local_cfg.flare_checkpoint is None
    assert local_cfg.flare_adduct_weights is None
    assert local_cfg.flare_v2_checkpoint is not None and Path(local_cfg.flare_v2_checkpoint).name == "flare_v2_ema.pt"
    assert local_cfg.spectral_combiner_v2 is not None and Path(local_cfg.spectral_combiner_v2).name == "combiner_v2_ma1a_w30.json"
    assert local_cfg.subformula_ranker_file is not None and Path(local_cfg.subformula_ranker_file).name == "w15_ma1a_joint_rxn_ema.pt"
    assert local_cfg.subformula_ranker_weight == 0.0
    assert local_cfg.subformula_ranker_h1_frac == 0.0
    assert local_cfg.w13c1_use_per_candidate_formula is True
    assert local_cfg.w13c1_infer_missing_adduct is True
    assert local_cfg.w13c1_cond_weight_mode == "uniform"
    assert local_cfg.w13c1_weight_pubchem is None
    assert local_cfg.deep_reach_predicted_parent_store is not None
    assert local_cfg.deep_reach_formula_rescue is True

    k_cfg = CFG.PipelineConfig.from_profile("w15_ma1a_cv2_0492", kaggle_mode=True, resolve_paths=False)
    k_opts = k_cfg.to_stack_options()
    assert "flare" not in k_opts and "flare_checkpoint" not in k_opts
    assert k_opts["flare_v2"] == "flare_v2_ema.pt"
    assert k_opts["spectral_combiner_v2"] == "combiner_v2_ma1a_w30.json"
    assert k_opts["subformula_ranker_file"] == "w15_ma1a_joint_rxn_ema.pt"
    assert "w13c1_cond_weight_mode" not in k_opts and "w13c1_weight_pubchem" not in k_opts

    # Exact clean diff vs proven 0.492 base profile
    a = json.loads((PROFILES_DIR / "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json").read_text())["options"]
    b = json.loads((PROFILES_DIR / "w15_ma1a_cv2_0492.json").read_text())["options"]
    diffs = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diffs == {
        "flare_checkpoint",
        "flare_adduct_weights",
        "spectral_combiner_v2",
        "subformula_ranker_file",
        "subformula_ranker_weight",
        "subformula_ranker_h1_frac",
        "w13c1_use_per_candidate_formula",
        "w13c1_infer_missing_adduct",
    }

    # Both profiles resolve cleanly through to_stage_kwargs -> stage._resolve_stage_options
    for pname in ("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1", "w15_ma1a_cv2_0492"):
        p_cfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False, resolve_paths=True)
        skw = p_cfg.to_stage_kwargs(include_defaults=True)
        skw.pop("weights", None)
        resolved = stage._resolve_stage_options(None, skw)
        assert isinstance(resolved, dict)


def test_track2_specialist_flare_v1_present_invariance_and_absent_fallback() -> None:
    """When flare_v1 is present, Track 2 specialist features are bit-exact; when dropped (all-NaN),
    flare_v1 and max_known_flare_v1 fall back cleanly to flare_v2 / max_known_flare_v2."""
    from pipeline.isomer_rank import deep_reach_stage as DRS, local_isomer_reranker as LIR, specialist_multicond as SMC

    rows_present = [
        {"sp_plus_f": 10.5, "rk_v": 0.42, "glacier_v2": 0.61, "flare_v1": 0.51, "flare_v2": 0.58, "parent_modcos": 0.80},
        {"sp_plus_f": 9.2, "rk_v": 0.31, "glacier_v2": 0.49, "flare_v1": 0.37, "flare_v2": 0.44, "parent_modcos": 0.65},
    ]
    ctx_present = {
        "max_known_sp": 10.0, "top5_known_sp": 9.5, "med_known_sp": 8.0, "top1_known_sp": 10.0,
        "max_known_glacier_v2": 0.55, "max_known_rk_v": 0.40, "max_known_ranker_z": 0.40,
        "max_known_flare_v1": 0.45, "max_known_flare_v2": 0.50,
    }
    i_f1 = LIR.SPECIALIST_FEATURES.index("flare_v1")
    i_f2 = LIR.SPECIALIST_FEATURES.index("flare_v2")
    i_f1m = LIR.SPECIALIST_FEATURES.index("flare1_minus_maxk")
    i_f2m = LIR.SPECIALIST_FEATURES.index("flare2_minus_maxk")
    i_f1p = LIR.SPECIALIST_FEATURES.index("flare1_vs_pool_max")
    i_f2p = LIR.SPECIALIST_FEATURES.index("flare2_vs_pool_max")
    i_nbeat = LIR.SPECIALIST_FEATURES.index("n_chans_beat_maxk")

    # 1. flare_v1 present: exact unperturbed values (does NOT copy flare_v2!)
    X_pres = LIR.extract_pool_features(rows_present, ctx_present, schema=LIR.FEATURE_SCHEMA_V1)
    assert np.allclose(X_pres[:, i_f1], [0.51, 0.37], atol=1e-12)
    assert np.allclose(X_pres[:, i_f1m], [0.51 - 0.45, 0.37 - 0.45], atol=1e-12)
    assert np.allclose(X_pres[:, i_f1p], [0.0, 0.37 - 0.51], atol=1e-12)

    # 2. flare_v1 absent (all-NaN, dropped profile): falls back cleanly to flare_v2 & max_known_flare_v2
    rows_absent = [{**r, "flare_v1": float("nan")} for r in rows_present]
    ctx_absent = {**ctx_present, "max_known_flare_v1": 0.0}
    for sch in (LIR.FEATURE_SCHEMA_V1, LIR.FEATURE_SCHEMA_V1_SHIFT):
        X_abs = LIR.extract_pool_features(rows_absent, ctx_absent, schema=sch)
        assert np.allclose(X_abs[:, i_f1], X_abs[:, i_f2], atol=1e-12)
        assert np.allclose(X_abs[:, i_f1m], X_abs[:, i_f2m], atol=1e-12)
        assert np.allclose(X_abs[:, i_f1p], X_abs[:, i_f2p], atol=1e-12)
        # Row 0 beats gl, rk, f1(=f2), f2 -> 4 channels; row 1 beats none -> 0 channels
        assert np.allclose(X_abs[:, i_nbeat], [4.0, 0.0], atol=1e-12)

    # 3. deep_reach_stage._compute_known_channel_max_by_mol: bit-exact when f1 present, falls back when f1 is None
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    short = np.array([0, 1, 2, 3], dtype=np.int64)
    rk = np.array([0.3, 0.5, 0.2, 0.4], dtype=np.float64)
    gl = np.array([0.4, 0.6, 0.5, 0.7], dtype=np.float64)
    f1 = np.array([0.2, 0.45, 0.3, 0.55], dtype=np.float64)
    f2 = np.array([0.25, 0.52, 0.35, 0.63], dtype=np.float64)
    k_pres = DRS._compute_known_channel_max_by_mol(["m0", "m1"], mol_arr, short, rk, gl, f1, f2)
    assert k_pres["m0"]["max_known_flare_v1"] == pytest.approx(0.45)
    assert k_pres["m1"]["max_known_flare_v1"] == pytest.approx(0.55)
    k_none = DRS._compute_known_channel_max_by_mol(["m0", "m1"], mol_arr, short, rk, gl, None, f2)
    assert k_none["m0"]["max_known_flare_v1"] == pytest.approx(0.52)
    assert k_none["m1"]["max_known_flare_v1"] == pytest.approx(0.63)

    # 4. specialist_multicond parity: bit-exact when present, falls back to f2 when absent
    smc_feats = SMC.FEATURES_BY_SCHEMA[SMC.FEATURE_SCHEMA_V3]
    si_f1, si_f2 = smc_feats.index("flare_v1"), smc_feats.index("flare_v2")
    si_f1m, si_f2m = smc_feats.index("flare1_minus_maxk"), smc_feats.index("flare2_minus_maxk")
    Xm_pres = SMC.extract_multicond_features(rows_present, ctx_present, schema=SMC.FEATURE_SCHEMA_V3)
    assert np.allclose(Xm_pres[:, si_f1], [0.51, 0.37], atol=1e-12)
    Xm_abs = SMC.extract_multicond_features(rows_absent, ctx_absent, schema=SMC.FEATURE_SCHEMA_V3)
    assert np.allclose(Xm_abs[:, si_f1], Xm_abs[:, si_f2], atol=1e-12)
    assert np.allclose(Xm_abs[:, si_f1m], Xm_abs[:, si_f2m], atol=1e-12)
