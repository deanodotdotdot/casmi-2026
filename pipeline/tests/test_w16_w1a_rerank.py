"""Unit & regression tests for Stage A `w16-w1a-rerank` (covering all 9 Round-1 audit findings)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline import colab_job as CJ
from pipeline.glacier_search import analyze_rerank as AR
from pipeline.glacier_search import common as C
from pipeline.glacier_search import launch_colab_rerank as L
from pipeline.glacier_search import rerank_pack as RP
from pipeline.glacier_search import rerank_remote as RR
from pipeline.haystack_recog import analyze_haystack as AH
from pipeline.orth_anacross import common as OC

pytestmark = pytest.mark.slow


# -------------------------------------------------------------------------------------- Finding #1: Isolated tarball import test
@pytest.mark.slow
def test_isolated_code_tarball_imports_all_required_modules(tmp_path: Path) -> None:
    """Finding #1: Extract the actual `job_code.tar.gz` into an isolated dir (WITHOUT the repo on PYTHONPATH)
    and verify all transitive remote imports succeed with zero ModuleNotFoundError."""
    tar_path = tmp_path / "job_code.tar.gz"
    default_files = list(CJ.DEFAULT_CODE_FILES) if hasattr(CJ, "DEFAULT_CODE_FILES") else []
    default_dirs = list(CJ.DEFAULT_CODE_DIRS) if hasattr(CJ, "DEFAULT_CODE_DIRS") else []
    import inspect

    sig = inspect.signature(CJ.build_code_tarball)
    inc_files = tuple(dict.fromkeys((*sig.parameters["include_files"].default, *L.CODE_FILES)))
    inc_dirs = tuple(dict.fromkeys((*sig.parameters["include_dirs"].default, *L.CODE_DIRS)))
    CJ.build_code_tarball(tar_path, include_files=inc_files, include_dirs=inc_dirs)

    ext_dir = tmp_path / "isolated_code"
    ext_dir.mkdir()
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(ext_dir, filter="data")

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(ext_dir)
    code = (
        "from pathlib import Path; "
        "import pipeline.glacier_search.rerank_remote, "
        "pipeline.gpu_accel, "
        "pipeline.amp_utils, "
        "pipeline.multi_gpu, "
        "pipeline.orth_anacross.prod_scorer, "
        "pipeline.evaluation.orthogonal_scorecard; "
        "from pipeline.isomer_rank import spectral_combiner_v2 as SCV2; "
        "cfg, dig = SCV2.load_config(Path('pipeline/results/combiner_v2/combiner_v2.json')); "
        "assert 'global_weights' in cfg and len(dig) == 64; "
        "print('ISOLATED_IMPORTS_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ext_dir)!r}); {code}"],
        cwd=str(ext_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATED_IMPORTS_OK" in proc.stdout


# -------------------------------------------------------------------------------------- Finding #2: True packed-NPZ 4-way leak audit
def test_packed_npz_leak_audit_maps_rel_idh_and_detects_tanimoto_leaks(tmp_path: Path) -> None:
    """Finding #2: Map `cand__rel_idx -> rel__idh -> ref_structs` and verify 0-leak pass & T>=0.72 fail."""
    smi_truth = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
    smi_safe = "CCCCCCCCCCCCCCCC"  # hexadecane (T ~ 0)
    smi_leak = "CC(=O)Oc1ccccc1C(=O)O"  # identical to truth (T = 1.0)

    fp_safe = C.packed_morgan2048(smi_safe)
    fp_leak = C.packed_morgan2048(smi_leak)
    assert fp_safe is not None and fp_leak is not None

    rs_path = tmp_path / "ref_structs.parquet"
    pd.DataFrame(
        {
            "key": ["KEY_SAFE_00001", "KEY_LEAK_00002"],
            "ik14": ["IKSAFE00000001", "IKLEAK00000002"],
            "fp": [fp_safe.tobytes(), fp_leak.tobytes()],
        }
    ).to_parquet(rs_path, index=False)
    taut_fp_path = tmp_path / "ref_taut_fp.npy"
    np.save(taut_fp_path, np.stack([fp_safe, fp_leak], axis=0))

    rel_idh = np.array(
        [
            [int(OC.h64("KEY_SAFE_00001"[:14])), int(OC.h64("IKSAFE00000001"))],
            [int(OC.h64("KEY_LEAK_00002"[:14])), int(OC.h64("IKLEAK00000002"))],
        ],
        dtype=np.int64,
    )
    recon = tmp_path / "anacross.recon.json"
    recon.write_text(
        json.dumps(
            {
                "refs": [[0, 0, 0, 0]],
                "contexts": [{"episode_id": "ds:m1:B_tier3b:cum_r0", "slates": [[0]]}],
            }
        )
    )
    npz_clean = tmp_path / "clean.npz"
    np.savez(
        npz_clean,
        job_units=np.array([[0, -1]], dtype=np.int64),
        unit_c=np.array([0], dtype=np.int64),
        cand__rel_idx=np.array([[0, -1]], dtype=np.int32),
        rel__idh=rel_idh,
    )
    forms = {("ds", "m1"): C.tautomer_forms([smi_truth])}
    excl = {("ds", "m1"): {"KEY_LEAK_00002"}}

    res_ok = RP.audit_anacross_zero_leaks(
        npz_clean, recon, forms, excl, ref_structs_path=rs_path, ref_taut_fp_path=taut_fp_path
    )
    assert res_ok["passed"] is True
    assert res_ok["leaks"] == 0
    assert res_ok["n_query_ref_pairs_checked"] == 1
    assert res_ok["max_T_four_way"] < 0.72

    npz_bad = tmp_path / "bad.npz"
    np.savez(
        npz_bad,
        job_units=np.array([[0, -1]], dtype=np.int64),
        unit_c=np.array([0], dtype=np.int64),
        cand__rel_idx=np.array([[0, 1]], dtype=np.int32),
        rel__idh=rel_idh,
    )
    res_bad = RP.audit_anacross_zero_leaks(
        npz_bad, recon, forms, excl, ref_structs_path=rs_path, ref_taut_fp_path=taut_fp_path
    )
    assert res_bad["passed"] is False
    assert res_bad["leaks"] >= 1
    assert res_bad["max_T_four_way"] >= 0.72


# -------------------------------------------------------------------------------------- Finding #3: AnaCross uses prod_scorer with use_amp=False
def test_anacross_remote_uses_prod_scorer_not_legacy_scoring_bundle(tmp_path: Path) -> None:
    """Finding #3: Verify `rerank_remote.run_stage_anacross` invokes `prod_scorer.score_jobs(..., use_amp=False)`
    and NEVER calls legacy `scoring.score_bundle`."""
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC

    pack = tmp_path / "pack"
    inputs = tmp_path / "inputs"
    out = tmp_path / "out"
    pack.mkdir()
    (inputs / "orth_anacross").mkdir(parents=True)
    for rel in RR.ANACROSS_RELS:
        (inputs / rel).write_bytes(b"dummy")
    (pack / "anacross_sets.npz").write_bytes(b"dummy")

    calls: list[dict] = []

    def _fake_score_jobs(ckpts, st, uq, uc, ju, *, device=None, use_amp=True, **kw):
        calls.append({"use_amp": use_amp, "device": device, "n_ckpts": len(ckpts)})
        return np.zeros(ju.shape, dtype=np.float32), {"dtype": "torch.float32"}

    def _forbid_legacy(*args, **kwargs):
        raise AssertionError("Legacy scoring.score_bundle must NOT be called!")

    fake_ju = np.array([[0, 1], [0, -1]], dtype=np.int64)
    with (
        patch.object(SC, "bundle_identity", return_value={"bundle_digest": "abc123", "n_real_jobs": 2}),
        patch.object(SC, "load_bundle", return_value=(object(), np.zeros(2), np.zeros(2), fake_ju, {})),
        patch.object(SC, "score_bundle", side_effect=_forbid_legacy),
        patch.object(PS, "load_checkpoints", return_value=[{"model": object()}, {"model": object()}]),
        patch.object(PS, "score_jobs", side_effect=_fake_score_jobs),
    ):
        info = RR.run_stage_anacross(
            {"anacross_bundles": ["anacross_sets.npz"]},
            pack,
            inputs,
            out,
            device="cpu",
            deadline=None,
        )
    assert info["complete"] is True
    assert info["use_amp"] is False
    assert info["scorer"] == "prod_scorer.score_jobs"
    assert len(calls) == 2
    assert all(c["use_amp"] is False for c in calls)


# -------------------------------------------------------------------------------------- Finding #4: Cumulative-round AnaCross isolation
def test_cumulative_round_isolation_detects_future_round_leak(tmp_path: Path) -> None:
    """Finding #4: `cum_r0` must contain ZERO `round_found > 0` nodes; `cum_r1` ZERO `> 1`; `cum_r2` ZERO `> 2`."""
    pool = pd.DataFrame(
        {
            "dataset": ["ds", "ds"],
            "molecule_id": ["m1", "m1"],
            "smiles": ["CCO", "CCC"],
            "round_found": [0, 3],
        }
    )
    recon = tmp_path / "recon.json"
    # Clean: cum_r0 has only node 0 (round 0), cum_r3 has nodes 0 and 1
    recon.write_text(
        json.dumps(
            {
                "node_smiles": ["CCO", "CCC"],
                "contexts": [
                    {"episode_id": "ds:m1:B_tier3b:cum_r0", "nodes": [0]},
                    {"episode_id": "ds:m1:B_tier3b:cum_r3", "nodes": [0, 1]},
                ],
            }
        )
    )
    assert RP.verify_cumulative_round_isolation(recon, pool)["passed"] is True

    # Leaked: cum_r0 includes node 1 (round 3)!
    recon.write_text(
        json.dumps(
            {
                "node_smiles": ["CCO", "CCC"],
                "contexts": [{"episode_id": "ds:m1:B_tier3b:cum_r0", "nodes": [0, 1]}],
            }
        )
    )
    bad = RP.verify_cumulative_round_isolation(recon, pool)
    assert bad["passed"] is False
    assert bad["violations"] == 1


# -------------------------------------------------------------------------------------- Finding #5: Class 3B 4-way known-DB filtering
def test_filter_known_db_class3b_removes_high_tanimoto_relatives() -> None:
    """Finding #5: Exact 4-way T < 0.72 filter removes truth key AND high-Tanimoto relatives."""
    truth_smi = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
    kn = pd.DataFrame(
        {
            "key": ["TRUTH_KEY", "REL_KEY", "SAFE_KEY"],
            "smiles": [
                truth_smi,
                "CC(=O)Oc1ccccc1C(=O)O",  # T = 1.0 relative under different key
                "CCCCCCCCCCCCCCCC",  # T ~ 0 safe decoy
            ],
        }
    )
    filt = RP.filter_known_db_class3b(kn, C.tautomer_forms([truth_smi]), "TRUTH_KEY", tau=0.72)
    assert list(filt["key"]) == ["SAFE_KEY"]


# -------------------------------------------------------------------------------------- Finding #6: Blind H2H uses donor_query_id on BOTH sides
def test_blind_h2h_records_donor_matched_spectrum_and_shortlist() -> None:
    """Finding #6: Verify blind head-to-head logic strictly pairs donor_query_id on both sides."""
    src = Path(AR.__file__).read_text()
    assert '"known_db_source_query_id": dqid' in src
    assert '"spectrum_source_query_id": dqid' in src
    assert 'bm["donor_molecule_id"]' in src


# -------------------------------------------------------------------------------------- Finding #7: Fail-closed parity gate
def test_parity_gate_fails_closed_on_sign_flip_drop_truncation_and_missing_anacross(tmp_path: Path) -> None:
    """Finding #7: Flipped H1 sign, single-channel drop, 5-row truncation, and missing AnaCross ALL fail closed."""
    rng = np.random.default_rng(7)
    n = 20
    base = pd.DataFrame(
        {
            "dataset": ["d"] * n,
            "molecule_id": ["m"] * n,
            "key": [f"k{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["dev04_full"] * n,
            "ref_w13c1_h2": rng.uniform(0.1, 0.9, n),
            "ref_w13c1_h1_bce": rng.uniform(-200.0, -50.0, n),
            "ref_glacier_v2": rng.uniform(0.1, 0.9, n),
            "ref_flare_v1": rng.uniform(0.1, 0.9, n),
            "ref_flare_v2": rng.uniform(0.1, 0.9, n),
            "ref_cos_A_ema": rng.uniform(0.2, 0.8, n),
            "ref_cos_B_ema": rng.uniform(0.2, 0.8, n),
            "ref_cos_sim67": rng.uniform(0.2, 0.8, n),
            "ref_cos_final30B": rng.uniform(0.2, 0.8, n),
        }
    )
    good = base[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    for col in RR.REQUIRED_PARITY_CHANNELS:
        good[col] = base[f"ref_{col}"] + 1e-4

    # Clean without AnaCross requirement passes (min_parity_rows=20 for smoke)
    assert RR.compute_parity_report(base, good, require_anacross=False, min_parity_rows=20)["passed"] is True

    # (a) Flipped H1 sign -> MUST fail
    flipped = good.copy()
    flipped["w13c1_h1_bce"] = -base["ref_w13c1_h1_bce"]
    rep_flip = RR.compute_parity_report(base, flipped, require_anacross=False, min_parity_rows=20)
    assert rep_flip["passed"] is False
    assert rep_flip["channels"]["w13c1_h1_bce"]["passed"] is False

    # (b) Single-channel drop -> MUST fail
    dropped = good.drop(columns=["flare_v1"])
    rep_drop = RR.compute_parity_report(base, dropped, require_anacross=False, min_parity_rows=20)
    assert rep_drop["passed"] is False
    assert rep_drop["channels"]["flare_v1"]["passed"] is False

    # (c) 5-row truncation -> MUST fail
    trunc = good.iloc[:5].copy()
    rep_trunc = RR.compute_parity_report(base, trunc, require_anacross=False, min_parity_rows=20)
    assert rep_trunc["passed"] is False

    # (d) Missing AnaCross outputs when required -> MUST fail
    rep_ana = RR.compute_parity_report(
        base, good, anacross_dir=tmp_path / "missing", pack_dir=tmp_path, require_anacross=True, min_parity_rows=20
    )
    assert rep_ana["passed"] is False
    assert rep_ana["anacross"]["passed"] is False

    # (e) Round-2 Finding #3: 5-row manifest (< min_parity_rows=20) -> MUST fail
    rep_5 = RR.compute_parity_report(base.iloc[:5].copy(), good.iloc[:5].copy(), require_anacross=False, min_parity_rows=20)
    assert rep_5["passed"] is False

    # (f) Round-2 Finding #3: Duplicate-substituted parity rows -> MUST fail
    dup_sub = pd.concat([good.iloc[:19], good.iloc[:1]], ignore_index=True)
    rep_dup = RR.compute_parity_report(base, dup_sub, require_anacross=False, min_parity_rows=20)
    assert rep_dup["passed"] is False
    assert rep_dup["n_duplicate_identities"] == 1


def test_parity_gate_fails_closed_on_gnps_glacier_corruption_to_minus_100() -> None:
    """Post-GPU Finding #2: Corrupting GNPS `glacier_v2` scores to -100 while Enveda rows are clean
    MUST fail closed (`passed == False`, `glacier_v2.passed == False`)."""
    rng = np.random.default_rng(11)
    n_ev, n_gnps = 25, 25
    n = n_ev + n_gnps
    ds = ["enveda_natural_products"] * n_ev + ["gnps_timstof_stress"] * n_gnps
    base = pd.DataFrame(
        {
            "dataset": ds,
            "molecule_id": [f"m{i}" for i in range(n)],
            "key": [f"k{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["dev04_full"] * n,
            "ref_w13c1_h2": rng.uniform(0.1, 0.9, n),
            "ref_w13c1_h1_bce": rng.uniform(-200.0, -50.0, n),
            "ref_glacier_v2": rng.uniform(0.1, 0.9, n),
            "ref_flare_v1": rng.uniform(0.1, 0.9, n),
            "ref_flare_v2": rng.uniform(0.1, 0.9, n),
            "ref_cos_A_ema": rng.uniform(0.2, 0.8, n),
            "ref_cos_B_ema": rng.uniform(0.2, 0.8, n),
            "ref_cos_sim67": rng.uniform(0.2, 0.8, n),
            "ref_cos_final30B": rng.uniform(0.2, 0.8, n),
        }
    )
    corrupted = base[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    for col in RR.REQUIRED_PARITY_CHANNELS:
        corrupted[col] = base[f"ref_{col}"] + 1e-4
    # Corrupt ONLY GNPS glacier_v2 rows to -100.0 (Enveda rows remain clean!)
    corrupted.loc[corrupted["dataset"] == "gnps_timstof_stress", "glacier_v2"] = -100.0
    rep = RR.compute_parity_report(base, corrupted, require_anacross=False, min_parity_rows=20)
    assert rep["passed"] is False
    assert rep["channels"]["glacier_v2"]["passed"] is False


def test_rerank_remote_parity_passes_300_with_wired_merge204060_pack_refs() -> None:
    """Post-GPU Round-2 Item #1: Verify `build_parity_rows` wires `merge204060` GNPS references cleanly
    and `rerank_remote.compute_parity_report` passes 300/300 on saved L4 outputs without stale 35ev refs."""
    gnps_ov_path = RP.WORK / "gnps_known_glacier_merge204060.parquet"
    l4_out = RP.WORK / "colab_w16-w1a-rerank" / "out"
    pack_dir = RP.PACK_DEFAULT
    if not (gnps_ov_path.is_file() and (l4_out / "all_reranked.parquet").is_file() and (pack_dir / "manifest.parquet").is_file()):
        pytest.skip("Saved L4 outputs or gnps_known_glacier_merge204060.parquet not present")

    gdf = pd.read_parquet(gnps_ov_path)
    ov = {
        (str(r.dataset), str(r.molecule_id), str(r.key)): float(r.glacier_v2_merge204060)
        for r in gdf.itertuples(index=False)
        if np.isfinite(r.glacier_v2_merge204060)
    }
    man = pd.read_parquet(pack_dir / "manifest.parquet")
    rr = pd.read_parquet(l4_out / "all_reranked.parquet")

    # Rewire parity rows through RP.build_parity_rows using exact same 124 real mids & pool exclusions
    truth = pd.read_parquet(RP.W1A_TRUTH)
    truth_keys_by_mid = {str(m): {str(k)} for m, k in zip(truth["molecule_id"], truth["truth_key"])}
    man_pool = man[man["parity_kind"] == ""]
    real_mids = set(man_pool.loc[~man_pool["is_blind_control"], "molecule_id"].astype(str))
    par_wired = RP.build_parity_rows(
        real_mids, truth_keys_by_mid, exclude=set(RP.row_ident(man_pool)), n=300, seed=0, gnps_glacier_overrides=ov
    )
    man_wired = pd.concat([man_pool, par_wired], ignore_index=True)

    # Fresh remote parity check WITHOUT extra overrides now passes 300/300 directly!
    rep = RR.compute_parity_report(
        man_wired,
        rr,
        anacross_dir=l4_out / "anacross",
        pack_dir=pack_dir,
        require_anacross=True,
        min_parity_rows=200,
    )
    assert rep["passed"] is True, rep
    assert rep["n_parity_rows"] == 300
    assert rep["channels"]["glacier_v2"]["passed"] is True
    assert rep["channels"]["glacier_v2"]["pearson_r"] > 0.999


def test_partial_gnps_glacier_override_raises_value_error(tmp_path: Path) -> None:
    """Post-GPU Round-2 Item #2: A partial 3-row GNPS override (or NaN override) MUST fail closed
    with ValueError instead of silently falling back to 35ev."""
    n = 5
    ds = ["gnps_timstof_stress"] * n
    mids = ["gm1"] * n
    keys = [f"GK{i}" for i in range(n)]
    bc = pd.DataFrame(
        {
            "dataset": ds,
            "molecule_id": mids,
            "key": keys,
            "smiles": ["CCCCCCCCCCCCCCCC"] * n,
            "formula_key": np.array([100] * n, dtype=np.uint64),
            "in_shortlist": [True] * n,
            "is_answer": [False] * n,
        }
    )
    t07 = pd.DataFrame({"dataset": ds, "molecule_id": mids, "key": keys, "h2": [0.2] * n, "h1_bce": [-80.0] * n})
    gl = pd.DataFrame({"dataset": ds, "molecule_id": mids, "key": keys, "g2_hybrid": [0.2] * n})
    fl = pd.DataFrame({"dataset": ds, "molecule_id": mids, "key": keys, "flare_v1_score_legacy": [0.2] * n, "flare_v2_score_fe": [0.2] * n})
    rk = pd.DataFrame({"dataset": ds, "molecule_id": mids, "key": keys, "cos_A_ema": [0.2] * n, "cos_B_ema": [0.2] * n, "cos_sim67": [0.2] * n, "cos_final30B": [0.2] * n})
    ib = pd.DataFrame({"dataset": ds, "molecule_id": mids, "key": keys, "iceberg_hybrid": [np.nan] * n})

    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    bc.to_parquet(tmp_path / "base_candidates.parquet", index=False)
    t07.to_parquet(tmp_path / "t07.parquet", index=False)
    gl.to_parquet(ch_dir / "glacier_v2.parquet", index=False)
    fl.to_parquet(ch_dir / "flare_v1_v2.parquet", index=False)
    rk.to_parquet(ch_dir / "ranker_ens4.parquet", index=False)
    ib.to_parquet(ch_dir / "iceberg_backfill.parquet", index=False)

    truth_df = pd.DataFrame(
        {
            "query_id": [1],
            "dataset": ["gnps_timstof_stress"],
            "molecule_id": ["gm1"],
            "stratum": ["boardsim_t_lt_0.60"],
            "cluster_id": ["cl1"],
            "truth_key": ["TKEY"],
            "truth_smiles_canon": ["CCO"],
            "in_dev_2_3": [True],
            "is_formula_wall_4_10": [False],
        }
    )
    real_r2 = pd.DataFrame(
        {
            "query_id": [1],
            "key": ["TKEY"],
            "smiles": ["CCO"],
            "formula_key": np.array([100], dtype=np.uint64),
            "cos_A_ema": [0.9],
            "cos_B_ema": [0.9],
            "cos_sim67": [0.9],
            "cos_final30B": [0.9],
            "glacier_v2": [0.9],
            "flare_v1": [0.9],
            "flare_v2": [0.9],
            "iceberg_bf": [np.nan],
            "w13c1_h2": [0.9],
            "w13c1_h1_bce": [-5.0],
        }
    )
    empty_ana = pd.DataFrame(columns=["episode_id", "canon_smiles", "formula_key", "anacross_pot"])
    # Partial 3-row override out of 5 GNPS rows -> MUST raise ValueError!
    partial_ov = {("gnps_timstof_stress", "gm1", f"GK{i}"): 0.25 for i in range(3)}
    with (
        patch.object(RP, "DEV04_BASE_CANDS", tmp_path / "base_candidates.parquet"),
        patch.object(RP, "T07_W13C1_PATH", tmp_path / "t07.parquet"),
        patch.object(RP, "DEV04_CHANNELS", ch_dir),
    ):
        with pytest.raises(ValueError, match="Incomplete or non-finite glacier_known_overrides"):
            AR.compute_known_db_head_to_head(
                real_r2, pd.DataFrame(), empty_ana, {}, truth_df, [], {}, AH.profile_weights(),
                n_boot=50, seed=0, glacier_known_overrides=partial_ov,
            )
        # Non-finite override on 1 of 5 rows -> MUST also raise ValueError!
        nan_ov = {("gnps_timstof_stress", "gm1", f"GK{i}"): (np.nan if i == 4 else 0.25) for i in range(5)}
        with pytest.raises(ValueError, match="Incomplete or non-finite glacier_known_overrides"):
            AR.compute_known_db_head_to_head(
                real_r2, pd.DataFrame(), empty_ana, {}, truth_df, [], {}, AH.profile_weights(),
                n_boot=50, seed=0, glacier_known_overrides=nan_ov,
            )


# -------------------------------------------------------------------------------------- Finding #8: uint64 formula_key (no int64 overflow)
def test_formula_key_uint64_no_overflow_including_high_carbon_formulas() -> None:
    """Finding #8: Formulas with packed uint64 > int64 max (e.g. C69+) never overflow signed int64."""
    formulas = ["C45H57N3O9", "C69H110O6"]
    fks = RP.exact_uint64_formula_keys(formulas)
    assert fks.dtype == np.uint64
    assert int(fks[1]) > (2**63 - 1)


# -------------------------------------------------------------------------------------- Finding #9: Bootstrap CIs
def test_cluster_bootstrap_joint_resampling_and_paired_drift_cis() -> None:
    """Round-2 Finding #6: When A and B have identical values on identical shared clusters,
    joint cluster resampling yields 0.0 on EVERY draw (`ci95 == [0.0, 0.0]`)."""
    vals = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    clusters = np.array(["c1", "c2", "c3", "c4", "c5", "c6"])
    same = AR._joint_cluster_diff_ci(vals, clusters, vals.copy(), clusters.copy(), n_boot=300, seed=0)
    assert same["delta_rate"] == 0.0
    assert same["ci95"] == [0.0, 0.0]
    assert same["n_shared_clusters"] == 6

    vb = np.zeros_like(vals)
    diff = AR._joint_cluster_diff_ci(vals, clusters, vb, clusters, n_boot=300, seed=0)
    assert diff["delta_rate"] == 0.5
    assert diff["ci95"][0] <= diff["delta_rate"] <= diff["ci95"][1]


# -------------------------------------------------------------------------------------- Round-2 Finding #1: Launcher download_error & force_stop failure
def test_launcher_fails_on_download_error_and_failed_force_stop(tmp_path: Path) -> None:
    """Round-2 Finding #1: Launcher must fail on status='download_error' even with pre-existing out.tgz,
    AND must fail when force_stop_session returns False."""
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "plan.json").write_text(
        json.dumps(
            {
                "contains_answers": False,
                "anacross_leak_audit": {"leaks": 0},
                "manifest_rows": 100,
                "n_queries": 2,
            }
        )
    )
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["k"]}).to_parquet(pack / "manifest.parquet", index=False)
    uploads = tmp_path / "uploads.json"
    uploads.write_text("[]\n")
    out_dir = tmp_path / "colab_out"
    out_dir.mkdir()
    # Create a pre-existing local out.tgz that must NOT be trusted on download_error!
    (out_dir / "out.tgz").write_bytes(b"stale-archive")
    rec_out = tmp_path / "rec.json"

    argv = [
        "--pack", str(pack),
        "--uploads", str(uploads),
        "--out-dir", str(out_dir),
        "--record-out", str(rec_out),
        "--confirm-gpu-spend",
        "--reviewer-pass-record", str(tmp_path / "rev.txt"),
        "--gpus", "L4",
    ]

    # Case A: download_error with pre-existing local out.tgz -> MUST raise SystemExit!
    with (
        patch.object(L, "check_review", return_value={"commit": "abc12345"}),
        patch.object(L, "start_watchdog", return_value=None),
        patch.object(L, "cancel_watchdog"),
        patch.object(CJ, "run_colab_job", return_value={"status": "download_error"}),
        patch.object(CJ, "force_stop_session", return_value=True),
    ):
        with pytest.raises(SystemExit, match="download_error"):
            L.main(argv)

    # Case B: force_stop_session returns False -> MUST raise SystemExit and record stop_ok=False!
    with (
        patch.object(L, "check_review", return_value={"commit": "abc12345"}),
        patch.object(L, "start_watchdog", return_value=None),
        patch.object(L, "cancel_watchdog"),
        patch.object(CJ, "run_colab_job", return_value={"status": "ok"}),
        patch.object(CJ, "force_stop_session", return_value=False),
    ):
        with pytest.raises(SystemExit, match="force_stop_session failed"):
            L.main(argv)
    rec = json.loads(rec_out.read_text())
    assert rec["stop_ok"] is False


# -------------------------------------------------------------------------------------- Round-2 Finding #2: Safe fingerprint-validated resume
def test_validated_stage_cache_invalidates_parity_only_tampered_and_nan_pool(tmp_path: Path) -> None:
    """Round-2 Finding #2: Parity-only, fingerprint-mismatched, and NaN-pool stage caches MUST be invalidated."""
    expected = pd.DataFrame(
        {
            "dataset": ["d", "d"],
            "molecule_id": ["m1", "m2"],
            "key": ["k_pool", "k_par"],
            "smiles": ["CCO", "CCC"],
            "parity_kind": ["", "dev04_full"],
        }
    )
    fp = "deadbeef" * 8
    dst = tmp_path / "w13c1.parquet"
    meta = tmp_path / "w13c1.meta.json"

    # 1. Valid cache -> resumes cleanly
    good_df = expected.assign(w13c1_h2=[0.5, 0.6], w13c1_h1_bce=[-10.0, -20.0])
    good_df.to_parquet(dst, index=False)
    RR._write_stage_meta(
        meta,
        {
            "run_fingerprint": fp,
            "n_rows": 2,
            "keys_sha256": RR._stage_keys_sha256(good_df),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    assert RR._try_load_validated_stage_cache("w13c1", dst, meta, expected, ("w13c1_h2", "w13c1_h1_bce"), fp) is not None

    # 1b. Round-3 Fix #1: Tampering with a single finite score (0.5 -> 0.99) without updating parquet_sha256 -> invalidated!
    tampered = good_df.copy()
    tampered.loc[0, "w13c1_h2"] = 0.99
    tampered.to_parquet(dst, index=False)
    assert RR._try_load_validated_stage_cache("w13c1", dst, meta, expected, ("w13c1_h2", "w13c1_h1_bce"), fp) is None

    # Restore good_df for remaining checks
    good_df.to_parquet(dst, index=False)

    # 2. Tampered run_fingerprint -> invalidated
    assert RR._try_load_validated_stage_cache("w13c1", dst, meta, expected, ("w13c1_h2", "w13c1_h1_bce"), "other_fp") is None

    # 3. Parity-only cache (missing pool row) -> invalidated
    par_only = good_df[good_df["parity_kind"] == "dev04_full"].copy()
    par_only.to_parquet(dst, index=False)
    RR._write_stage_meta(
        meta,
        {
            "run_fingerprint": fp,
            "n_rows": 1,
            "keys_sha256": RR._stage_keys_sha256(par_only),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    assert RR._try_load_validated_stage_cache("w13c1", dst, meta, expected, ("w13c1_h2", "w13c1_h1_bce"), fp) is None

    # 4. NaN pool row (valid parity row) -> invalidated
    nan_pool = good_df.copy()
    nan_pool.loc[0, "w13c1_h2"] = np.nan
    nan_pool.to_parquet(dst, index=False)
    RR._write_stage_meta(
        meta,
        {
            "run_fingerprint": fp,
            "n_rows": 2,
            "keys_sha256": RR._stage_keys_sha256(nan_pool),
            "parquet_sha256": C.sha256_file(dst),
        },
    )
    assert RR._try_load_validated_stage_cache("w13c1", dst, meta, expected, ("w13c1_h2", "w13c1_h1_bce"), fp) is None


# -------------------------------------------------------------------------------------- Round-3 Fix #2: Full blind denominator in H2H
def test_blind_h2h_keeps_all_declared_blind_controls_in_denominator(tmp_path: Path) -> None:
    """Round-3 Fix #2: 1 of 2 blind controls with candidates beating Top-1 + 1 missing candidates
    MUST give n_blind_checked=2, fp_top1.rate=0.5 (NOT 1.0!), and propagate to real_minus_blind_top1."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    bc = pd.DataFrame(
        {
            "dataset": ["enveda_natural_products", "enveda_natural_products"],
            "molecule_id": ["m1", "m2"],
            "key": ["KN1", "KN2"],
            "smiles": ["CCCCCCCCCCCCCCCC", "CCCCCCCCCCCCCCC"],
            "formula_key": np.array([100, 100], dtype=np.uint64),
            "in_shortlist": [True, True],
            "is_answer": [False, False],
        }
    )
    t07 = pd.DataFrame({"dataset": ["enveda_natural_products"] * 2, "molecule_id": ["m1", "m2"], "key": ["KN1", "KN2"], "h2": [0.1, 0.1], "h1_bce": [-90.0, -90.0]})
    gl = pd.DataFrame({"dataset": ["enveda_natural_products"] * 2, "molecule_id": ["m1", "m2"], "key": ["KN1", "KN2"], "g2_hybrid": [0.1, 0.1]})
    fl = pd.DataFrame({"dataset": ["enveda_natural_products"] * 2, "molecule_id": ["m1", "m2"], "key": ["KN1", "KN2"], "flare_v1_score_legacy": [0.1, 0.1], "flare_v2_score_fe": [0.1, 0.1]})
    rk = pd.DataFrame({"dataset": ["enveda_natural_products"] * 2, "molecule_id": ["m1", "m2"], "key": ["KN1", "KN2"], "cos_A_ema": [0.1, 0.1], "cos_B_ema": [0.1, 0.1], "cos_sim67": [0.1, 0.1], "cos_final30B": [0.1, 0.1]})
    ib = pd.DataFrame({"dataset": ["enveda_natural_products"] * 2, "molecule_id": ["m1", "m2"], "key": ["KN1", "KN2"], "iceberg_hybrid": [np.nan, np.nan]})

    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    bc.to_parquet(tmp_path / "base_candidates.parquet", index=False)
    t07.to_parquet(tmp_path / "t07.parquet", index=False)
    gl.to_parquet(ch_dir / "glacier_v2.parquet", index=False)
    fl.to_parquet(ch_dir / "flare_v1_v2.parquet", index=False)
    rk.to_parquet(ch_dir / "ranker_ens4.parquet", index=False)
    ib.to_parquet(ch_dir / "iceberg_backfill.parquet", index=False)

    truth_df = pd.DataFrame(
        {
            "query_id": [1, 2],
            "dataset": ["enveda_natural_products", "enveda_natural_products"],
            "molecule_id": ["m1", "m2"],
            "stratum": ["enveda", "enveda"],
            "cluster_id": ["cl1", "cl2"],
            "truth_key": ["T1", "T2"],
            "truth_smiles_canon": ["CCO", "CCC"],
            "in_dev_2_3": [True, True],
            "is_formula_wall_4_10": [False, False],
        }
    )
    blind_map = [
        {"blind_query_id": 101, "blind_molecule_id": "blind__m2", "target_query_id": 2, "donor_query_id": 1, "donor_molecule_id": "m1"},
        {"blind_query_id": 102, "blind_molecule_id": "blind__m1", "target_query_id": 1, "donor_query_id": 2, "donor_molecule_id": "m2"},
    ]
    # Real: 2 queries, both beat known Top-1 (real rate = 1.0)
    real_r2 = pd.DataFrame(
        {
            "query_id": [1, 2],
            "key": ["T1", "T2"],
            "smiles": ["CCO", "CCC"],
            "formula_key": np.array([100, 100], dtype=np.uint64),
            "cos_A_ema": [0.95, 0.95],
            "cos_B_ema": [0.95, 0.95],
            "cos_sim67": [0.95, 0.95],
            "cos_final30B": [0.95, 0.95],
            "glacier_v2": [0.95, 0.95],
            "flare_v1": [0.95, 0.95],
            "flare_v2": [0.95, 0.95],
            "iceberg_bf": [np.nan, np.nan],
            "w13c1_h2": [0.95, 0.95],
            "w13c1_h1_bce": [-5.0, -5.0],
        }
    )
    # Blind: ONLY blind_query_id=101 has a candidate (which beats known Top-1); 102 is MISSING!
    blind_r2 = real_r2.iloc[:1].copy()
    blind_r2["query_id"] = 101
    blind_r2["key"] = "B1"

    empty_ana = pd.DataFrame(columns=["episode_id", "canon_smiles", "formula_key", "anacross_pot"])
    with (
        patch.object(RP, "DEV04_BASE_CANDS", tmp_path / "base_candidates.parquet"),
        patch.object(RP, "T07_W13C1_PATH", tmp_path / "t07.parquet"),
        patch.object(RP, "DEV04_CHANNELS", ch_dir),
    ):
        res = AR.compute_known_db_head_to_head(
            real_r2, blind_r2, empty_ana, {}, truth_df, blind_map, {}, AH.profile_weights(), n_boot=100, seed=0
        )
    bfp = res["blind_20_control_fp"]
    assert bfp["n_blind_checked"] == 2
    assert bfp["fp_top1"]["count"] == 1
    assert bfp["fp_top1"]["rate"] == 0.5
    # Real any_novel_beats_known_top1 rate = 1.0, blind fp_top1 rate = 0.5 -> delta_rate = 0.5 (NOT 0.0!)
    assert bfp["real_minus_blind_top1"]["delta_rate"] == 0.5


# -------------------------------------------------------------------------------------- Round-2 Finding #5: Full cohort denominator with missing query
def test_analyze_rerank_uses_full_declared_cohort_denominator_on_missing_query() -> None:
    """Round-2 Finding #5: A 2-query declared cohort with 1 missing query MUST report denominator 2 (NOT 1)
    and raise SystemExit unless allow_partial=True."""
    truth_df = pd.DataFrame(
        {
            "query_id": [1, 2],
            "dataset": ["enveda_natural_products", "enveda_natural_products"],
            "molecule_id": ["m1", "m2"],
            "stratum": ["enveda", "enveda"],
            "cluster_id": ["cl1", "cl2"],
            "truth_key": ["TKEY1", "TKEY2"],
            "truth_smiles_canon": ["CCO", "CCC"],
            "in_dev_2_3": [True, True],
            "is_formula_wall_4_10": [False, False],
        }
    )
    # Only query_id=1 is present (query_id=2 is missing!)
    df_only_q1 = pd.DataFrame(
        {
            "query_id": [1, 1],
            "dataset": ["enveda_natural_products", "enveda_natural_products"],
            "molecule_id": ["m1", "m1"],
            "is_blind_control": [False, False],
            "key": ["TKEY1", "DKEY1"],
            "smiles": ["CCO", "CO"],
            "formula_key": np.array([100, 100], dtype=np.uint64),
            "round_found": [0, 0],
            "cos_A_ema": [0.9, 0.2],
            "cos_B_ema": [0.9, 0.2],
            "cos_sim67": [0.9, 0.2],
            "cos_final30B": [0.9, 0.2],
            "glacier_v2": [0.9, 0.2],
            "flare_v1": [0.9, 0.2],
            "flare_v2": [0.9, 0.2],
            "iceberg_bf": [np.nan, np.nan],
            "w13c1_h2": [0.9, 0.2],
            "w13c1_h1_bce": [-10.0, -80.0],
            "w1a_tier2_score": [1.0, -1.0],
        }
    )
    empty_ana = pd.DataFrame(columns=["episode_id", "canon_smiles", "formula_key", "anacross_pot"])
    with pytest.raises(SystemExit, match="Incomplete cohort"):
        AR.analyze_rerank(df_only_q1, empty_ana, truth_df, n_rounds=0, n_boot=50, allow_partial=False)

    res = AR.analyze_rerank(df_only_q1, empty_ana, truth_df, n_rounds=0, n_boot=50, allow_partial=True)
    assert res["n_real_queries_declared"] == 2
    assert res["n_real_queries_present"] == 1
    assert res["n_missing_queries"] == 1
    assert res["missing_query_ids"] == [2]
    # Denominator in R0 all_124 MUST be 2 (NOT 1!), so 1 hit / 2 = 0.5
    r0_all = res["rounds"]["R0"]["scorers"]["full_0494_verifier"]["all_124"]
    assert r0_all["n"] == 2
    assert r0_all["hit@1"]["count"] == 1
    assert r0_all["hit@1"]["rate"] == 0.5


# -------------------------------------------------------------------------------------- Round-2 Finding #7: RemoteReadGuard
def test_remote_read_guard_blocks_all_io_entry_points(tmp_path: Path) -> None:
    """Round-2 Finding #7: RemoteReadGuard intercepts open, Path.read_text/read_bytes, pq, pd, and np.load."""
    receipt = tmp_path / "remote_guard.json"
    bad_p = Path("/tmp/evaluation/casmi_2022/forbidden.parquet")
    with RR.RemoteReadGuard(receipt) as rg:
        with pytest.raises(PermissionError):
            bad_p.read_text()
        with pytest.raises(PermissionError):
            bad_p.read_bytes()
        with pytest.raises(PermissionError):
            np.load(bad_p)
        with pytest.raises(PermissionError):
            pd.read_parquet(bad_p)
        with pytest.raises(PermissionError):
            rg._check_path("/tmp/sealed_1_3/secret.parquet", "pq.ParquetFile")
    data = json.loads(receipt.read_text())
    assert data["casmi_reads"] == 0
    assert data["n_denied"] >= 5


# -------------------------------------------------------------------------------------- ReadGuard, Formula Parity, Session Isolation, Artifacts
def test_read_guard_blocks_locked_paths_and_writes_receipt(tmp_path: Path) -> None:
    receipt = tmp_path / "guard.json"
    with RP.ReadGuard(receipt, script_name="unit_test") as rg:
        for bad in (
            "/tmp/evaluation/casmi_2022/queries.parquet",
            "/tmp/sealed_1_3/hidden.parquet",
            "/tmp/external_check/scores.parquet",
            "/tmp/frozen/final_slice_t1.txt",
        ):
            with pytest.raises(PermissionError):
                rg._check_path(bad)
    data = json.loads(receipt.read_text())
    assert data["casmi_reads"] == 0
    assert data["n_denied"] == 4


def test_check_pack_refuses_answers_and_forbidden_cols_and_recon_inside(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    uploads = tmp_path / "uploads.json"
    uploads.write_text("[]\n")

    (pack / "plan.json").write_text(json.dumps({"contains_answers": True, "anacross_leak_audit": {"leaks": 0}}))
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["k"]}).to_parquet(pack / "manifest.parquet", index=False)
    with pytest.raises(SystemExit):
        L.check_pack(pack, uploads, rehash=False)

    (pack / "plan.json").write_text(json.dumps({"contains_answers": False, "anacross_leak_audit": {"leaks": 0}}))
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["k"], "is_truth": [True]}).to_parquet(
        pack / "manifest.parquet", index=False
    )
    with pytest.raises(SystemExit):
        L.check_pack(pack, uploads, rehash=False)

    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["k"]}).to_parquet(pack / "manifest.parquet", index=False)
    (pack / "anacross_sets.recon.json").write_text("{}")
    with pytest.raises(SystemExit):
        L.check_pack(pack, uploads, rehash=False)

    (pack / "anacross_sets.recon.json").unlink()
    res = L.check_pack(pack, uploads, rehash=False)
    assert res["plan"]["contains_answers"] is False


def test_exact_0494_formula_parity_against_haystack_recog() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for qid in (10, 20):
        for j in range(15):
            rows.append(
                {
                    "query_id": qid,
                    "key": f"K{qid}_{j:03d}",
                    "cos_A_ema": float(rng.normal(0.4, 0.1)),
                    "cos_B_ema": float(rng.normal(0.4, 0.1)),
                    "cos_sim67": float(rng.normal(0.4, 0.1)),
                    "cos_final30B": float(rng.normal(0.4, 0.1)),
                    "glacier_v2": float(rng.uniform(0.1, 0.9)),
                    "flare_v1": float(rng.uniform(0.1, 0.9)),
                    "flare_v2": float(rng.uniform(0.1, 0.9)),
                    "iceberg_bf": np.nan,
                    "w13c1_h2": float(rng.normal(0.5, 0.2)),
                    "w13c1_h1_bce": float(rng.normal(-50.0, 15.0)),
                    "anacross_pot": float(rng.normal(0.0, 0.5)),
                    "w1a_tier2_score": float(rng.normal(0.0, 1.0)),
                }
            )
    df = pd.DataFrame(rows)
    ref_df, _ = AH.compute_verifier_scores(df)
    new_df, info = AR.compute_all_verifier_channels(df)

    assert np.allclose(new_df["ens4"].to_numpy(), ref_df["ens4"].to_numpy(), atol=1e-12, rtol=0.0)
    assert np.allclose(new_df["combiner_v2"].to_numpy(), ref_df["sp"].to_numpy(), atol=1e-12, rtol=0.0)
    assert np.allclose(new_df["combiner_v2_w13c1"].to_numpy(), ref_df["sp_w13"].to_numpy(), atol=1e-12, rtol=0.0)
    assert np.allclose(new_df["full_0494_verifier"].to_numpy(), ref_df["verifier"].to_numpy(), atol=1e-12, rtol=0.0)
    assert info["profile"] == AH.PROFILE


def test_launcher_session_isolation() -> None:
    assert L.check_session("w16-w1a-rerank") == "w16-w1a-rerank"
    assert L.check_session("w16-w1a-rerank-r2") == "w16-w1a-rerank-r2"
    for bad in ("w16-w1a-glacier-search", "w16-w1a-v2-search", "w16-haystack-recog", "random-session"):
        with pytest.raises(SystemExit):
            L.check_session(bad)


def test_remote_stage_resume_returns_existing_parquet(tmp_path: Path) -> None:
    df_saved = pd.DataFrame(
        {
            "dataset": ["d"],
            "molecule_id": ["m"],
            "key": ["k"],
            "smiles": ["CCO"],
            "parity_kind": [""],
            "need_w13c1": [True],
            "w13c1_h2": [0.5],
            "w13c1_h1_bce": [-10.0],
        }
    )
    fp = "abcd1234" * 8
    df_saved.to_parquet(tmp_path / "w13c1.parquet", index=False)
    RR._write_stage_meta(
        tmp_path / "w13c1.meta.json",
        {
            "run_fingerprint": fp,
            "n_rows": 1,
            "keys_sha256": RR._stage_keys_sha256(df_saved),
            "parquet_sha256": C.sha256_file(tmp_path / "w13c1.parquet"),
        },
    )
    res, st = RR.run_stage_w13c1(df_saved, {}, tmp_path, tmp_path, device="cpu", run_fingerprint=fp)
    assert st["resumed"] is True
    assert len(res) == 1


def test_committed_smoke_and_dryrun_receipts_if_present() -> None:
    smoke_path = RP.RESULTS / "cpu_smoke_rerank.json"
    if smoke_path.is_file():
        sm = json.loads(smoke_path.read_text())
        assert sm["parity_dev04"]["passed"] is True
        assert sm["causal_cumulative_round_anacross"] is True
        assert sm["known_db_head_to_head_r0_r2"]["scorer"] == "full_0494_verifier"
        assert sm["known_db_head_to_head_r0_r2"]["class3b_4way_t_lt_072"] is True
        assert "cross_round_drift" in sm

    dry_path = RP.RESULTS / "colab_dryrun_rerank.json"
    if dry_path.is_file():
        dr = json.loads(dry_path.read_text())
        assert dr["status"] == "dry_run_ok"
        assert dr["contains_answers"] is False
        assert dr["anacross_leak_audit"]["leaks"] == 0
        assert dr["anacross_leak_audit"]["max_T_four_way"] < 0.72
        assert dr["session"] == "w16-w1a-rerank"

    for rg_name in ("pack_smoke_read_guard.json", "analyze_smoke_read_guard.json", "pack_read_guard.json"):
        rg_path = RP.RESULTS / rg_name
        if rg_path.is_file():
            rg = json.loads(rg_path.read_text())
            assert rg["casmi_reads"] == 0
            assert rg["n_denied"] == 0
